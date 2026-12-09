"""Stage a second pretraining corpus (DCLM or FineWeb-Edu) in ClimbMix's on-disk layout.

The second-corpus runs (DCLM and FineWeb-Edu) train on four shards (three train, one val) of a
HuggingFace dataset, rewritten so the loader (`anchor_norm/gpt/datasets.py`) reads them with
`ANCHOR_NORM_DATA_DIR` pointed at the output directory and nothing else changed: a `text`
column only, 1,024 rows per row group, ZSTD, and the validation split is the last file in
sort order. The tokenizer stays the ClimbMix one.

  * Shards: `data/train-<i>-of-00100.parquet` for each i in `--train` (default 0,1,2: ~3B
    tokens, room for a d12 run's 1.32B), plus `--val` (default 99), which sorts last. Both
    datasets are globally shuffled, so any shard is a sample.
  * Dataset revisions are pinned to the ones the reported runs used (see CORPORA).
  * Null documents are dropped (a null would stop the tokenizer); the reported shards had none.
  * The output directory gets the shards, STATS (rows and text bytes per shard), SOURCE (the
    dataset and its revision) and MANIFEST (sha256 per shard). Nothing is overwritten.

    uv run python -m scripts.prepare_corpus --corpus dclm --out /data/dclm-100bt
    uv run python -m scripts.prepare_corpus --corpus fineweb-edu --out /data/fineweb-edu-100bt

Downloads go through `huggingface_hub` when it is installed (`uv pip install huggingface_hub`),
else through plain HTTPS from the dataset's resolve URL. Each shard is ~2 GB raw.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import os
import shutil
import sys
import urllib.request

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

# name -> (HuggingFace dataset, pinned dataset revision)
CORPORA = {
    "dclm": ("HuggingFaceFW/dclm_100BT-shuffled", "2fa015e4044ec442a0734e89658cdcc538d10dd4"),
    "fineweb-edu": ("HuggingFaceFW/fineweb_edu_100BT-shuffled", "be6b2a50d3a9c60d330c45384e80c7863cd3a25d"),
}
ROWS_PER_GROUP = 1024
SCHEMA = pa.schema([("text", pa.string())])     # the ClimbMix parquet schema


def shard_name(i: int) -> str:
    return f"data/train-{i:05d}-of-00100.parquet"


def download(dataset: str, revision: str, filename: str, raw_dir: str) -> str:
    """Fetch `filename` of `dataset` at `revision` into `raw_dir`; return the local path."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        hf_hub_download = None
    if hf_hub_download is not None:
        return hf_hub_download(dataset, filename, repo_type="dataset", revision=revision, local_dir=raw_dir)
    dst = os.path.join(raw_dir, filename)
    if os.path.exists(dst):
        return dst
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    url = f"https://huggingface.co/datasets/{dataset}/resolve/{revision}/{filename}"
    with urllib.request.urlopen(url) as r, open(dst + ".part", "wb") as f:
        shutil.copyfileobj(r, f, length=16 << 20)
    os.replace(dst + ".part", dst)
    return dst


def rewrite(src: str, dst: str) -> str:
    """Rewrite `src` to `dst` in the ClimbMix layout, one 1,024-row batch at a time.

    Returns the STATS line for the shard."""
    pf = pq.ParquetFile(src)
    rows = nbytes = dropped = 0
    with pq.ParquetWriter(dst + ".tmp", SCHEMA, compression="zstd") as w:
        for b in pf.iter_batches(batch_size=ROWS_PER_GROUP, columns=["text"]):
            keep = b.filter(pc.is_valid(b.column(0)))
            dropped += b.num_rows - keep.num_rows
            w.write_table(pa.Table.from_batches([keep], schema=keep.schema).cast(SCHEMA),
                          row_group_size=ROWS_PER_GROUP)
            rows += keep.num_rows
            nbytes += pc.sum(pc.binary_length(keep.column(0))).as_py() or 0
    os.replace(dst + ".tmp", dst)
    md = pq.ParquetFile(dst).metadata
    line = (f"{os.path.basename(dst)} rows {rows} text_bytes {nbytes} row_groups {md.num_row_groups} "
            f"null_dropped {dropped} source_rows {pf.metadata.num_rows} "
            f"source_row_groups {pf.metadata.num_row_groups}")
    assert rows + dropped == pf.metadata.num_rows and md.num_rows == rows, line
    return line


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(16 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description="Stage DCLM / FineWeb-Edu in ClimbMix's parquet layout")
    parser.add_argument("--corpus", required=True, choices=sorted(CORPORA))
    parser.add_argument("--out", required=True, help="output directory (point ANCHOR_NORM_DATA_DIR here)")
    parser.add_argument("--train", default="0,1,2", help="train shard indices (default 0,1,2)")
    parser.add_argument("--val", type=int, default=99, help="val shard index; must sort last (default 99)")
    parser.add_argument("--stage", default="", help="download dir (default: <out>/.raw, removed when done)")
    args = parser.parse_args()

    dataset, revision = CORPORA[args.corpus]
    train = [int(i) for i in args.train.split(",") if i.strip()]
    assert all(i < args.val for i in train), "the val shard must sort after every train shard"
    files = [shard_name(i) for i in train + [args.val]]
    out = os.path.abspath(args.out)
    stage = os.path.abspath(args.stage or os.path.join(out, ".raw"))
    os.makedirs(out, exist_ok=True)
    clash = [n for n in [os.path.basename(f) for f in files] + ["STATS", "SOURCE", "MANIFEST"]
             if os.path.exists(os.path.join(out, n))]
    if clash:
        sys.exit(f"{out} already holds {clash}; not overwriting")

    stats = []
    for f in files:
        print(f"[{args.corpus}] downloading {f} at {revision[:8]}", flush=True)
        src = download(dataset, revision, f, stage)
        line = rewrite(src, os.path.join(out, os.path.basename(f)))
        stats.append(line)
        print(line, flush=True)
        os.remove(src)
    if not args.stage:
        shutil.rmtree(stage, ignore_errors=True)

    with open(os.path.join(out, "STATS"), "w") as fh:
        fh.write("\n".join(stats) + "\n")
    with open(os.path.join(out, "SOURCE"), "w") as fh:
        fh.write(f"dataset {dataset}\nrevision {revision}\n"
                 f"prepared {datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')} "
                 f"by scripts/prepare_corpus.py\n"
                 f"train {' '.join(map(str, train))}; val {args.val} (the last file in sort order)\n"
                 f"layout: text column only, {ROWS_PER_GROUP} rows per row group, zstd\n")
    with open(os.path.join(out, "MANIFEST"), "w") as fh:
        for f in files:
            name = os.path.basename(f)
            fh.write(f"{sha256(os.path.join(out, name))}  {name}\n")
    print(f"[{args.corpus}] done: {len(files)} shards in {out}; train with ANCHOR_NORM_DATA_DIR={out}")


if __name__ == "__main__":
    main()
