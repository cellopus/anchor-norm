"""Sink probe: residual-stream magnitude statistics of one public HF checkpoint.

The paper's phenomenon claim — per-token RMSNorm leaves residual magnitude
free, so the optimizer parks a massive-activation "sink" at the structurally
privileged position 0 — is shown in this repo on the d8–d20 models trained here.
This probe measures the same statistics on public pretrained checkpoints
(Pythia / OLMo-1 / OLMo-2 / OLMo-3 / Qwen3 and others, loaded from local disk),
including their intermediate training checkpoints, so the sink account can be
checked on public models:

  * per-layer position-0 RMS vs content-median RMS (the magnitude sink),
  * cross-sample CV of position-0 RMS (is the public-model sink an emergent,
    content-independent anchor?),
  * the induced gain g_t = rms(x_t)/rms(x_0) quantiles and the fraction of
    tokens within one nat (the A=1 bound's head-room in public models),
  * per-layer max-|activation| (the per-tensor quantization proxy),
  * which (position, token) holds the per-sample RMS maximum at mid-depth.

Forward pass only, no custom attention: everything is read from
``output_hidden_states``. The text is the ClimbMix validation set —
identical raw text for every model, tokenized by the model's own tokenizer,
packed into full-length ``[B, T]`` blocks exactly as in pretraining (EOS-joined
stream, chunked; position 0 is arbitrary stream content unless ``--pos0 sep``).

    uv run python -m scripts.wild_sink_probe \
        --model /path/to/Pythia-160M-Base \
        --context 2048 --gpu 0 \
        --out data/wild_sink/Pythia-160M-Base.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

DEFAULT_DATA_DIR = os.environ.get(
    "ANCHOR_NORM_DATA_DIR", os.path.expanduser("~/.cache/anchor_norm/climbmix-400b-parquets"))

# Positions treated as "content" (past any early privileged positions).
CONTENT_MIN_POS = 64
# Fixed positions at which the mean RMS profile is recorded.
PROFILE_POSITIONS = [0, 1, 2, 3, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2047]


def iter_val_texts(data_dir: str):
    """Yield raw documents from the validation set (the last parquet file — same
    split rule as ``anchor_norm.gpt.datasets.ClimbMixDataset``)."""
    import pyarrow.parquet as pq
    files = sorted(f for f in os.listdir(data_dir)
                   if f.endswith(".parquet") and not f.endswith(".tmp"))
    if not files:
        raise FileNotFoundError(f"no parquet files under {data_dir}")
    pf = pq.ParquetFile(os.path.join(data_dir, files[-1]))
    for rg in range(pf.num_row_groups):
        yield from pf.read_row_group(rg).column("text").to_pylist()


def pack_blocks(tokenizer, texts, num_blocks: int, seq_len: int,
                pos0: str) -> torch.Tensor:
    """Concatenate tokenized documents (EOS-joined) into ``[num_blocks,
    seq_len]`` blocks. ``pos0='packed'`` chunks the stream as in pretraining
    (position 0 is arbitrary content); ``pos0='sep'`` forces the separator
    token at position 0 of every block (BOS-like anchoring)."""
    sep = tokenizer.eos_token_id
    if sep is None:
        sep = tokenizer.bos_token_id
    body = seq_len - 1 if pos0 == "sep" else seq_len
    buf: list[int] = []
    need = num_blocks * body
    for text in texts:
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        buf.extend(ids)
        if sep is not None:
            buf.append(sep)
        if len(buf) >= need:
            break
    if len(buf) < need:
        raise RuntimeError(f"corpus too small: {len(buf)} < {need} tokens")
    blocks = torch.tensor(buf[:need], dtype=torch.long).view(num_blocks, body)
    if pos0 == "sep":
        if sep is None:
            raise RuntimeError("--pos0 sep requires a tokenizer eos/bos token")
        lead = torch.full((num_blocks, 1), sep, dtype=torch.long)
        blocks = torch.cat([lead, blocks], dim=1)
    return blocks


def quantiles(x: torch.Tensor, qs: list[float]) -> list[float]:
    return [float(v) for v in torch.quantile(x.float().flatten(), torch.tensor(qs))]


def main() -> int:
    p = argparse.ArgumentParser(description="sink probe (one public checkpoint)")
    p.add_argument("--model", required=True, help="path to a local HF checkpoint dir")
    p.add_argument("--context", type=int, default=2048,
                   help="probe context T (kept at 2048 across families for comparability)")
    p.add_argument("--device-batch-size", type=int, default=4)
    p.add_argument("--probe-batches", type=int, default=8)
    p.add_argument("--gpu", type=str, default="0", help="CUDA device index, or 'cpu'")
    p.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    p.add_argument("--pos0", choices=("packed", "sep"), default="packed")
    p.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    p.add_argument("--out", default="", help="output JSON (default: print summary only)")
    a = p.parse_args()

    device = "cpu" if a.gpu == "cpu" else f"cuda:{a.gpu}"
    dtype = torch.bfloat16 if (a.dtype == "bf16" and device != "cpu") else torch.float32

    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(a.model)
    try:
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype)
    except ValueError:
        # Multimodal wrappers (Ministral-3's Mistral3Config) have no causal-LM
        # mapping. AutoModel loads the same weights; the probe only reads hidden
        # states, so the missing lm_head is irrelevant. Text-only checkpoints never
        # take this path.
        model = AutoModel.from_pretrained(a.model, dtype=dtype)
    model.to(device).eval()
    # Composite configs (Gemma-3's Gemma3Config) keep the transformer's own
    # sizes under `text_config`; `get_text_config()` returns the config itself
    # for every text-only model, so this is a no-op outside the multimodal path.
    cfg = model.config.get_text_config()
    L = cfg.num_hidden_layers
    T = a.context
    print(f"[wild-sink] {a.model}  type={cfg.model_type}  L={L} "
          f"C={cfg.hidden_size}  T={T}  dtype={dtype}  ({time.time()-t0:.1f}s load)")

    num_blocks = a.probe_batches * a.device_batch_size
    blocks = pack_blocks(tokenizer, iter_val_texts(a.data_dir), num_blocks, T, a.pos0)
    print(f"[wild-sink] packed {blocks.numel():,} tokens into {num_blocks} blocks "
          f"(pos0={a.pos0})")

    # rms_all[l] collects per-sample per-position RMS rows [N, T] (fp32, CPU);
    # amax_all[l] collects per-sample max-|activation| [N].
    rms_all: list[list[torch.Tensor]] = [[] for _ in range(L + 1)]
    amax_all: list[list[torch.Tensor]] = [[] for _ in range(L + 1)]
    with torch.no_grad():
        for bi in range(a.probe_batches):
            ids = blocks[bi * a.device_batch_size:(bi + 1) * a.device_batch_size]
            ids = ids.to(device)
            out = model(input_ids=ids, output_hidden_states=True, use_cache=False)
            hs = out.hidden_states
            assert len(hs) == L + 1, f"expected {L + 1} hidden states, got {len(hs)}"
            for l, x in enumerate(hs):
                xf = x.float()
                rms_all[l].append(xf.pow(2).mean(-1).sqrt().cpu())
                amax_all[l].append(xf.abs().amax(dim=(1, 2)).cpu())
            del out, hs
            print(f"[wild-sink] batch {bi + 1}/{a.probe_batches} ({time.time()-t0:.0f}s)")

    layers = []
    for l in range(L + 1):
        r = torch.cat(rms_all[l], dim=0)          # [N, T]
        amax = torch.cat(amax_all[l], dim=0)      # [N]
        r0 = r[:, 0]
        content = r[:, CONTENT_MIN_POS:]
        med = float(content.median())
        g = r[:, 1:] / r[:, :1]                    # g_t = rms(x_t)/rms(x_0), t >= 1
        gq = quantiles(g, [0.01, 0.50, 0.95, 0.99])
        argmax = r.argmax(dim=1)                   # [N] per-sample sink position
        layers.append({
            "rms0_mean": float(r0.mean()),
            "rms0_cv": float(r0.std(unbiased=False) / r0.mean()),
            "rms_content_med": med,
            "rms_content_p99": quantiles(content, [0.99])[0],
            "rms_max_mean": float(r.amax(dim=1).mean()),
            "sink_ratio_bos": float(r0.mean()) / med,
            "sink_ratio_max": float(r.amax(dim=1).mean()) / med,
            "argmax_frac_pos0": float((argmax == 0).float().mean()),
            "argmax_frac_pos_lt4": float((argmax < 4).float().mean()),
            "g_p01": gq[0], "g_p50": gq[1], "g_p95": gq[2], "g_p99": gq[3],
            "g_max": float(g.max()), "g_min": float(g.min()),
            "g_frac_1nat": float((g.log().abs() <= 1).float().mean()),
            "rms0_over_max_mean": float((r0 / r.amax(dim=1)).mean()),
            "amax_mean": float(amax.mean()),
            "profile": [float(r[:, t].mean()) for t in PROFILE_POSITIONS if t < T],
        })

    # Which token / position holds the per-sample RMS max at mid-depth?
    l_mid = max(1, (2 * L) // 3)
    r_mid = torch.cat(rms_all[l_mid], dim=0)
    argmax_mid = r_mid.argmax(dim=1)
    tok_counts: dict[int, int] = {}
    pos_hist = {"0": 0, "1-3": 0, "4-15": 0, "16-63": 0, ">=64": 0}
    for n in range(argmax_mid.shape[0]):
        pos = int(argmax_mid[n])
        tid = int(blocks[n, pos])
        tok_counts[tid] = tok_counts.get(tid, 0) + 1
        key = ("0" if pos == 0 else "1-3" if pos < 4 else "4-15" if pos < 16
               else "16-63" if pos < 64 else ">=64")
        pos_hist[key] += 1
    sink_tokens = [
        {"token_id": tid, "count": c, "token": tokenizer.decode([tid])}
        for tid, c in sorted(tok_counts.items(), key=lambda kv: -kv[1])[:10]
    ]

    # Peak over block-input layers only: the last hidden_states entry is the
    # post-final-norm stream (per-token normalized, ratio ~1 by construction).
    peak = max(layers[:L], key=lambda d: d["sink_ratio_bos"])
    peak_l = layers.index(peak)
    out_doc = {
        "meta": {
            "model": a.model,
            "model_type": cfg.model_type,
            "num_layers": L,
            "hidden_size": cfg.hidden_size,
            "context": T,
            "pos0": a.pos0,
            "dtype": str(dtype),
            "num_samples": num_blocks,
            "tokens_probed": int(blocks.numel()),
            "corpus": a.data_dir,
            "content_min_pos": CONTENT_MIN_POS,
            "profile_positions": [t for t in PROFILE_POSITIONS if t < T],
            "mid_layer": l_mid,
        },
        "model": {
            "sink_ratio_bos_peak": peak["sink_ratio_bos"],
            "sink_ratio_bos_peak_layer": peak_l,
            "sink_ratio_max_peak": max(d["sink_ratio_max"] for d in layers[:L]),
            "rms0_cv_at_peak": peak["rms0_cv"],
            "g_frac_1nat_min": min(d["g_frac_1nat"] for d in layers[:L]),
            "argmax_frac_pos0_mid": layers[l_mid]["argmax_frac_pos0"],
            "sink_pos_hist_mid": pos_hist,
            "sink_tokens_mid": sink_tokens,
        },
        "layers": layers,
    }
    m = out_doc["model"]
    print(f"[wild-sink] peak sink_ratio_bos={m['sink_ratio_bos_peak']:.1f} @L{peak_l}"
          f"  rms0_cv@peak={m['rms0_cv_at_peak']:.3f}"
          f"  argmax@pos0(mid)={m['argmax_frac_pos0_mid']:.2f}"
          f"  min g_frac_1nat={m['g_frac_1nat_min']:.3f}")
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(out_doc, open(a.out, "w"), indent=1)
        print(f"[wild-sink] wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
