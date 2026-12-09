"""Survey runner for the public-model attention-mass probe (``scripts.wild_sink_attn``).

Reuses ``scripts.wild_sink_fleet.enumerate_models`` so the cohorts, paths and
names are identical to the magnitude survey: every attention JSON joins its
magnitude JSON on ``name``.

Default scope is **finals only** (``rev in {main, base}``): the dissociation test
asks whether the write-norm families, which carry no magnitude sink, still carry
a functional valve. ``--ladders`` adds the intermediate training revisions for
the temporal axis (does the valve appear before the magnitude in public models,
as it does in the models trained here?).

    uv run python -m scripts.wild_attn_fleet --run --gpus 0,1
    uv run python -m scripts.wild_attn_fleet --score
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time

from scripts.wild_sink_fleet import (REPO, enumerate_models, is_final, legacy_index,
                                    result_path, rev_tokens_b)

OUTDIR = os.path.join(REPO, "data", "wild_attn")
MAGDIR = os.path.join(REPO, "data", "wild_sink")
LOGDIR = os.path.join(
    os.environ.get("ANCHOR_NORM_MODEL_DIR", os.path.expanduser("~/.cache/anchor_norm/models")),
    "wild_attn_logs")

# Models needing more than one 80GB card for weights + one attention matrix.
BIG_DEVICE_MAP = 25.0
# Remote-code architectures.
REMOTE_CODE = ("deepseek2",)


def select(entries: list[dict], ladders: bool, only: list[str],
           skip: list[str] | None = None) -> list[dict]:
    # Release suffixes vary by family (Base / pt / Base-2512 / v0.3); `is_final`
    # is the shared predicate, so this filter agrees with the magnitude survey.
    out = [e for e in entries if ladders or is_final(e["rev"])]
    if only:
        out = [e for e in out if any(k in e["name"] for k in only)]
    if skip:
        out = [e for e in out if not any(k in e["name"] for k in skip)]
    return out


def attn_result(entry: dict, pos0: str) -> str | None:
    """This checkpoint's attention result for `pos0`, or None if it has not been probed.

    The packed survey goes through the shared resolver; a ``--pos0 sep`` re-probe is the
    ``<name>-sep.json`` file next to it.
    """
    if pos0 == "packed":
        return result_path(entry, legacy_index(OUTDIR), OUTDIR)
    path = os.path.join(OUTDIR, f"{entry['name']}-{pos0}.json")
    return path if os.path.exists(path) else None


def run_fleet(entries: list[dict], gpus: list[str], sequences: int,
              pos0: str, context: int) -> None:
    os.makedirs(OUTDIR, exist_ok=True)
    os.makedirs(LOGDIR, exist_ok=True)
    suffix = "" if pos0 == "packed" else f"-{pos0}"
    todo = [e for e in entries if attn_result(e, pos0) is None]
    todo.sort(key=lambda e: (e["size_b"], rev_tokens_b(e["rev"])))
    print(f"[attn-survey] {len(entries)} checkpoints, {len(todo)} to run, gpus={gpus}, "
          f"pos0={pos0}, T={context}, sequences={sequences}")
    lock = threading.Lock()
    failures: list[str] = []

    def worker(gpu: str) -> None:
        while True:
            with lock:
                if not todo:
                    return
                e = todo.pop(0)
            out = os.path.join(OUTDIR, e["name"] + suffix + ".json")
            log = os.path.join(LOGDIR, e["name"] + suffix + ".log")
            cmd = [sys.executable, "-m", "scripts.wild_sink_attn",
                   "--model", e["path"], "--gpu", gpu,
                   "--sequences", str(sequences), "--context", str(context),
                   "--pos0", pos0, "--out", out]
            # The 32B pair does not fit weights + an attention matrix on one card.
            if e["size_b"] >= BIG_DEVICE_MAP:
                cmd += ["--device-map", "auto"]
            if e["family"] in REMOTE_CODE:
                cmd += ["--trust-remote-code"]
            t0 = time.time()
            with open(log, "w") as lf:
                rc = subprocess.run(cmd, cwd=REPO, stdout=lf, stderr=subprocess.STDOUT).returncode
            tag = "ok " if rc == 0 else "FAIL"
            print(f"[attn-survey:{gpu}] {tag} {e['name']} ({time.time()-t0:.0f}s)")
            if rc != 0:
                with lock:
                    failures.append(e["name"])

    threads = [threading.Thread(target=worker, args=(g,)) for g in gpus]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if failures:
        print(f"[attn-survey] {len(failures)} failed: {', '.join(failures)}")
    else:
        print("[attn-survey] all checkpoints probed")


def score(entries: list[dict], pos0: str) -> None:
    """Join each attention JSON to its magnitude JSON: the dissociation table."""
    rows = []
    for e in entries:
        ap = attn_result(e, pos0)
        mp = result_path(e, legacy_index(MAGDIR), MAGDIR)
        if ap is None or mp is None:
            continue
        if not os.path.exists(ap):
            continue
        a = json.load(open(ap))
        row = {
            "name": e["name"], "cohort": e["cohort"], "family": e["family"],
            "size_b": e["size_b"], "rev": e["rev"],
            "mass_mean": a["model"]["sink_mass_mean"],
            "mass_max": a["model"]["sink_mass_max"],
            "mass_headmax": a["model"]["sink_mass_headmax_mean"],
            "valve_max": max(d["mass_at_argmax"] for d in a["layers"]),
            "argmax_pos0_frac": a["model"]["argmax_key_frac_pos0"],
            "sink": None,
        }
        if os.path.exists(mp):
            row["sink"] = json.load(open(mp))["model"]["sink_ratio_bos_peak"]
        rows.append(row)
    rows.sort(key=lambda r: (r["cohort"], r["family"], r["size_b"]))
    hdr = (f"{'model':<26}{'cohort':<10}{'mag sink':>9}{'mass_mean':>10}"
           f"{'mass_max':>9}{'headmax':>9}{'valve_max':>10}{'argmx@0':>8}")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        sink = f"{r['sink']:.1f}x" if r["sink"] is not None else "--"
        print(f"{r['name']:<26}{r['cohort']:<10}{sink:>9}{r['mass_mean']:>10.4f}"
              f"{r['mass_max']:>9.4f}{r['mass_headmax']:>9.4f}"
              f"{r['valve_max']:>10.4f}{r['argmax_pos0_frac']:>8.2f}")
    for cohort in sorted({r["cohort"] for r in rows}):
        sub = [r for r in rows if r["cohort"] == cohort]
        sinks = [r["sink"] for r in sub if r["sink"] is not None]
        print(f"\n[{cohort}] n={len(sub)}  "
              f"magnitude sink {min(sinks):.1f}--{max(sinks):.1f}x  "
              if sinks else f"\n[{cohort}] n={len(sub)}  ")
        print(f"    valve_max {min(r['valve_max'] for r in sub):.3f}"
              f"--{max(r['valve_max'] for r in sub):.3f}   "
              f"mass_max {min(r['mass_max'] for r in sub):.3f}"
              f"--{max(r['mass_max'] for r in sub):.3f}")


def main() -> int:
    p = argparse.ArgumentParser(description="public-model attention-mass survey")
    p.add_argument("--run", action="store_true")
    p.add_argument("--score", action="store_true")
    p.add_argument("--gpus", default="0,1")
    p.add_argument("--sequences", type=int, default=4)
    p.add_argument("--context", type=int, default=2048)
    p.add_argument("--pos0", choices=("packed", "sep"), default="packed")
    p.add_argument("--ladders", action="store_true",
                   help="include intermediate training revisions (temporal axis)")
    p.add_argument("--only", nargs="*", default=[],
                   help="substring filters on the checkpoint name")
    p.add_argument("--skip", nargs="*", default=[],
                   help="substring filters to exclude (e.g. 32b, which needs both cards)")
    a = p.parse_args()

    entries = select(enumerate_models(), a.ladders, a.only, a.skip)
    if a.run:
        run_fleet(entries, a.gpus.split(","), a.sequences, a.pos0, a.context)
    if a.score or not a.run:
        score(entries, a.pos0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
