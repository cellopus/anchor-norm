"""Sink survey runner: enumerate every public checkpoint on local disk
(final + intermediate training revisions) and run ``scripts.wild_sink_probe``
on each, then score the results.

Cohorts are **derived per checkpoint** by ``scripts.wild_inventory`` from its own
weights (norm-parameter names) rather than declared in a table here, so they are
measurements, not assertions. The main axis is norm *placement*, with QK norm as a
control:

  * ``pre_noqk``     — pre-norm, no QK norm: Pythia, OLMo-1, Mistral, SmolLM
  * ``pre_qk``       — pre-norm, learnable RMS QK norm: Qwen3
  * ``post_qk``      — reordered write-norm + QK norm: OLMo-2, OLMo-3
  * ``sandwich_*``   — pre-norm on the read and a norm on the write: Gemma-2/3,
                       a third cell besides pre and write.

    uv run python -m scripts.wild_inventory --json              # refresh cohorts
    uv run python -m scripts.wild_sink_fleet --run --gpus 0,1   # probe all
    uv run python -m scripts.wild_sink_fleet --score            # summary table
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Public checkpoints, as <family>/<model> folders.
STORE = os.environ.get("ANCHOR_NORM_HF_DIR", os.path.expanduser("~/.cache/anchor_norm/hf_models"))
OUTDIR = os.path.join(REPO, "data", "wild_sink")
LOGDIR = os.path.join(
    os.environ.get("ANCHOR_NORM_MODEL_DIR", os.path.expanduser("~/.cache/anchor_norm/models")),
    "wild_sink_logs")


# Excluded from the survey. TinyLlama's training provenance is confounded
# (mid-run data-mixture changes and restarts), so its revisions are not
# comparable across the token ladder; the magnitude/function dissociation
# does not depend on it.
EXCLUDED_FAMILIES = {"tinyllama"}

INVENTORY = os.path.join(REPO, "data", "wild_inventory.json")


def enumerate_models() -> list[dict]:
    """One entry per checkpoint: name, path, family, cohort, size_b, rev.

    Reads ``scripts.wild_inventory``'s JSON rather than pattern-matching directory
    names: the inventory walks the ``<family>/<model>/`` folders under
    ``$ANCHOR_NORM_HF_DIR`` and *derives* cohort membership (norm placement, QK norm)
    from each checkpoint's own weights, so no hand-maintained table is needed.
    Regenerate with ``uv run python -m scripts.wild_inventory --json``.
    """
    if not os.path.exists(INVENTORY):
        raise SystemExit(
            f"missing {INVENTORY}\nrun: uv run python -m scripts.wild_inventory --json")
    models = json.load(open(INVENTORY))["models"]
    entries = []
    for m in models:
        if m["family"] in EXCLUDED_FAMILIES:
            continue
        entries.append({
            "name": m["name"], "path": m["path"],
            "family": m["family"], "cohort": cohort_of(m),
            "size_b": m["params_text"] / 1e9, "rev": m["rev"], "size": m["size"],
            "norm_placement": m["norm_placement"], "qk_norm": m["qk_norm"],
            "sliding_window": m["sliding_window"],
        })
    return entries


def cohort_of(m: dict) -> str:
    """Study cohort from the derived axes: norm placement × QK norm.

    ``sandwich`` (Gemma-2/3 — pre-norm on the read *and* a norm on the write) is
    a cell the original pre/write dichotomy did not cover.
    """
    placement = m["norm_placement"]
    if placement == "sandwich":
        return "sandwich" + ("_qk" if m["qk_norm"] else "_noqk")
    if placement == "write":
        return "post_qk" if m["qk_norm"] else "post_noqk"
    return "pre_qk" if m["qk_norm"] else "pre_noqk"


def runtime_knobs(size_b: float) -> tuple[int, int]:
    """(device_batch_size, probe_batches) keeping 32 samples per checkpoint."""
    if size_b <= 3:
        return 4, 8
    if size_b <= 8:
        return 2, 16
    return 1, 32


def rev_tokens_b(rev: str) -> float:
    """Numeric training-token budget for sorting/plotting (a final = inf)."""
    if rev.lower() in FINAL_REVS:
        return float("inf")
    try:
        return float(rev.rstrip("Bb"))
    except ValueError:
        return float("inf")


# Revision labels that mean "the released final", across naming conventions.
FINAL_REVS = {"main", "base", "final", "pt", "v0.3", "2512", "2501"}


def is_final(rev: str) -> bool:
    """True for a released final rather than a token-ladder revision.

    Release suffixes vary (`Base`, `pt`, `Base-2512`, `v0.3`); ladder revisions
    are always a bare token count (`128B`). Anything not parseable as a token
    count is treated as a final.
    """
    head = rev.lower().split("-")[0]
    return head in FINAL_REVS or not re.fullmatch(r"[0-9.]+b", head)


def _key(family: str, size: str, rev: str) -> tuple[str, str, str]:
    size = size.lower().replace(".0", "")
    return family.lower(), size, ("final" if is_final(rev) else rev.upper())


def legacy_index(outdir: str) -> dict[tuple[str, str, str], str]:
    """Map (family, size, revision) -> result file saved under the short name form.

    Earlier versions of the probe wrote result files with short names such as
    ``pythia-410m-main.json`` instead of the checkpoint name (``Pythia-410M-Base``).
    This index lets the survey find those stored results, so ``--run`` does not
    probe those checkpoints again.
    """
    index: dict[tuple[str, str, str], str] = {}
    if not os.path.isdir(outdir):
        return index
    for fn in os.listdir(outdir):
        if not fn.endswith(".json") or fn.startswith("inhouse-"):
            continue
        # ``-sep`` files are the ``--pos0 sep`` re-probe (a separator forced at position 0), not
        # the packed survey. The regex would read "main-sep" as a final revision and map both files
        # to one key, letting os.listdir order choose between them. The survey is packed only.
        if fn.endswith("-sep.json"):
            continue
        m = re.fullmatch(r"([a-z0-9]+)-([0-9.]+[mb])-(.+)\.json", fn)
        if m:
            index[_key(*m.groups())] = os.path.join(outdir, fn)
    return index


def result_path(entry: dict, index: dict, outdir: str | None = None) -> str | None:
    """Existing result for this checkpoint under either name form.

    ``outdir`` selects which probe's results to look in (the magnitude survey's
    by default; the attention survey passes its own), so both surveys share one
    resolver and cannot disagree about what has already been probed.
    """
    new = os.path.join(outdir or OUTDIR, entry["name"] + ".json")
    if os.path.exists(new):
        return new
    return index.get(_key(entry["family"], entry["size"], entry["rev"]))


def run_fleet(entries: list[dict], gpus: list[str]) -> None:
    os.makedirs(OUTDIR, exist_ok=True)
    os.makedirs(LOGDIR, exist_ok=True)
    index = legacy_index(OUTDIR)
    todo = [e for e in entries if result_path(e, index) is None]
    # Small models first so results accumulate early; big loads last.
    todo.sort(key=lambda e: (e["size_b"], rev_tokens_b(e["rev"])))
    print(f"[survey] {len(entries)} checkpoints, {len(todo)} to run, "
          f"gpus={gpus}")
    lock = threading.Lock()
    failures: list[str] = []

    def worker(gpu: str) -> None:
        while True:
            with lock:
                if not todo:
                    return
                e = todo.pop(0)
            dbs, pb = runtime_knobs(e["size_b"])
            out = os.path.join(OUTDIR, e["name"] + ".json")
            log = os.path.join(LOGDIR, e["name"] + ".log")
            cmd = [sys.executable, "-m", "scripts.wild_sink_probe",
                   "--model", e["path"], "--gpu", gpu,
                   "--device-batch-size", str(dbs), "--probe-batches", str(pb),
                   "--out", out]
            t0 = time.time()
            with open(log, "w") as lf:
                rc = subprocess.run(cmd, cwd=REPO, stdout=lf,
                                    stderr=subprocess.STDOUT).returncode
            status = "ok" if rc == 0 else f"FAIL rc={rc}"
            print(f"[survey][gpu{gpu}] {e['name']}: {status} "
                  f"({time.time() - t0:.0f}s, {len(todo)} left)", flush=True)
            if rc != 0:
                with lock:
                    failures.append(e["name"])

    threads = [threading.Thread(target=worker, args=(g,)) for g in gpus]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(f"[survey] done; {len(failures)} failures: {failures}")


def score(entries: list[dict]) -> None:
    index = legacy_index(OUTDIR)
    rows = []
    for e in entries:
        path = result_path(e, index)
        if path is None:
            continue
        d = json.load(open(path))
        m = d["model"]
        rows.append((e, m))
    rows.sort(key=lambda r: (r[0]["cohort"], r[0]["family"], r[0]["size_b"],
                             rev_tokens_b(r[0]["rev"])))
    hdr = (f"{'name':<24} {'cohort':<9} {'sinkBOS':>8} {'@L':>4} "
           f"{'sinkMAX':>8} {'cv@pk':>6} {'amax0mid':>8} {'1nat_min':>8}")
    print(hdr)
    print("-" * len(hdr))
    for e, m in rows:
        print(f"{e['name']:<24} {e['cohort']:<9} "
              f"{m['sink_ratio_bos_peak']:>8.1f} {m['sink_ratio_bos_peak_layer']:>4d} "
              f"{m['sink_ratio_max_peak']:>8.1f} {m['rms0_cv_at_peak']:>6.3f} "
              f"{m['argmax_frac_pos0_mid']:>8.2f} {m['g_frac_1nat_min']:>8.3f}")
    print(f"\n[score] {len(rows)}/{len(entries)} checkpoints probed")


def main() -> int:
    p = argparse.ArgumentParser(description="public-model sink survey runner")
    p.add_argument("--run", action="store_true")
    p.add_argument("--score", action="store_true")
    p.add_argument("--gpus", default="0,1")
    p.add_argument("--list", action="store_true")
    a = p.parse_args()
    entries = enumerate_models()
    if a.list:
        for e in entries:
            print(f"{e['name']:<24} {e['cohort']:<9} {e['path']}")
        print(f"[survey] {len(entries)} checkpoints")
    if a.run:
        run_fleet(entries, a.gpus.split(","))
    if a.score:
        score(entries)
    return 0


if __name__ == "__main__":
    sys.exit(main())
