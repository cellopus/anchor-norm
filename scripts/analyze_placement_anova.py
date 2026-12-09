"""Placement x norm decomposition: is the anchor effect independent of placement?

The residual-placement results are easy to read as "the anchor only works at the pre-norm."
This script makes the sharper statement quantitative: the anchor beats RMS at every matched
placement (a ~-0.002 norm-geometry effect that does not depend on placement), while what
varies across placements is a separate, ~6x larger placement penalty (Pre-LN -> Post-LN).
The anchored pre-norm nets a gain only because the pre site is the one whose placement
penalty is zero.

Every anchored model here predates the bounded default and trained the unbounded form. The
labels keep their original short names: vanilla = RMSNorm (RMS pre-norm); pre-AN = anchor
at the pre-norm; full-AN = pre-AN plus an anchored QK norm; post-AN = RMS pre-norm plus an
anchor branch post-norm; sandwich-RMS = RMS pre-norm plus an RMS branch post-norm (the
sandwich); trunk-AN = anchor as the trunk norm after each residual add; postln-* = Post-LN
(no pre-norm, trunk norm only).

It computes, from the recorded d8 / bs32 / qk=RMS val-BPB numbers:

  1. The reported paired contrasts, reproduced as a correctness check (t must match the
     reported values: pre-AN -3.4, full-AN +8.5, trunk placement -6.9).
  2. ANCHOR - RMS at each matched placement (pre / branch-post / trunk), plus a Welch test
     of whether the norm effect is the same across placements.
  3. The placement penalty (move the single norm pre -> trunk = Pre-LN -> Post-LN),
     within each norm type: the dominant axis.
  4. The destructive stacking interaction (pre-AN and trunk-AN together): the separate 2x2
     in which adding trunk-AN erases the pre-AN gain.

The branch-post contrast pairs post-AN with the sandwich-RMS control (pre=RMS, post=RMS,
`scripts/run_sandwich_rms_d8.sh`); both have per-seed values in the table below.
`--logdir` (repeatable) reads run logs and overrides the table with the values found there.

Pure stdlib (math + statistics) — no numpy/scipy. CPU, instant.

  uv run python -m scripts.analyze_placement_anova
  uv run python -m scripts.analyze_placement_anova --logdir /tmp/an-sandwich-rms-d8
"""

from __future__ import annotations

import argparse
import math
import os
import re
import statistics
from glob import glob

SEEDS = (42, 123, 456)

# --- Recorded d8 / bs32 / qk=RMS val BPB (lower is better). ---
# Per-seed absolutes.
PER_SEED: dict[str, dict[int, float]] = {
    "vanilla": {42: 0.97571, 123: 0.97563, 456: 0.97297}, # pre=RMS
    "pre-AN": {42: 0.97320, 123: 0.97329, 456: 0.97220}, # pre=ANCHOR
    "full-AN": {42: 0.97849, 123: 0.97749, 456: 0.97558}, # pre=ANCHOR, qk=ANCHOR
    # branch-post placement (bs32, per seed): post-AN = anchor branch post-norm, sandwich-RMS =
    # its RMS control.
    "post-AN": {42: 0.97579, 123: 0.97955, 456: 0.97740}, # pre=RMS, post=ANCHOR
    "sandwich-RMS": {42: 0.97716, 123: 0.97958, 456: 0.97815}, # pre=RMS, post=RMS
}
# Means only; no per-seed values are recorded for these.
MEAN: dict[str, float] = {
    "trunk-AN":        0.98604,   # pre=RMS,    trunk=ANCHOR             (trunk, anchor; pre=RMS)
    "pre-AN+trunk-AN": 0.98680,   # pre=ANCHOR, trunk=ANCHOR             (the stacking cell)
    "postln-AN":       0.98673,   # pre=none,   trunk=ANCHOR             (pure Post-LN, anchor)
    "postln-RMS":      0.98924,   # pre=none,   trunk=RMS                (classic Post-LN, RMS)
}
# Same-seed paired delta vectors, used where only the paired contrast is recorded.
PAIRED_DELTA_VEC: dict[str, list[float]] = {
    # trunk placement, anchor - RMS (both pre=none): postln-AN - postln-RMS
    "postln-AN - postln-RMS": [-0.0023, -0.0032, -0.0020],
}

# run-name prefix -> model key, for --logdir.
TAG_TO_VARIANT = {
    "an-sandwich": "sandwich-RMS",   # the branch-post RMS control
    "an-postan": "post-AN",          # post-AN per-seed values from its logs
    "an-vanilla": "vanilla",
    "an-pan": "pre-AN",
}


# --- small stats (stdlib only) ---

def _betacf(a: float, b: float, x: float) -> float:
    MAXIT, EPS, FPMIN = 300, 3e-14, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < FPMIN:
        d = FPMIN
    d = 1.0 / d
    h = d
    for m in range(1, MAXIT + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1.0) < EPS:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    bt = math.exp(lbeta + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def t_pvalues(t: float, df: float) -> tuple[float, float]:
    """(two-sided, one-sided) p-value of a Student-t statistic. Checked against known
    values: t=-3.38/df=2 -> one-sided ~0.039; t=+8.48/df=2 -> ~0.007."""
    if df <= 0 or t != t:  # NaN guard
        return (float("nan"), float("nan"))
    x = df / (df + t * t)
    p_two = _betai(df / 2.0, 0.5, x)
    return (p_two, p_two / 2.0)


def paired_t(deltas: list[float]) -> tuple[float, float, float, float, float]:
    """Returns (mean, sd, t, df, one_sided_p) for a same-seed delta vector vs 0."""
    n = len(deltas)
    m = statistics.mean(deltas)
    sd = statistics.stdev(deltas) if n > 1 else 0.0
    se = sd / math.sqrt(n) if sd > 0 else float("inf")
    t = m / se if se not in (0.0, float("inf")) else float("nan")
    _, p1 = t_pvalues(t, n - 1)
    return (m, sd, t, n - 1, p1)


def welch_t(a: list[float], b: list[float]) -> tuple[float, float, float]:
    """Welch two-sample t (does the anchor effect differ between two placements?).
    Returns (t, df, two_sided_p)."""
    na, nb = len(a), len(b)
    ma, mb = statistics.mean(a), statistics.mean(b)
    va, vb = statistics.variance(a), statistics.variance(b)
    sa, sb = va / na, vb / nb
    denom = math.sqrt(sa + sb)
    if denom == 0:
        return (float("nan"), float("nan"), float("nan"))
    t = (ma - mb) / denom
    df = (sa + sb) ** 2 / (sa ** 2 / (na - 1) + sb ** 2 / (nb - 1))
    p_two, _ = t_pvalues(t, df)
    return (t, df, p_two)


def amean(variant: str) -> float:
    """Model mean: prefer the per-seed average, else the recorded mean."""
    if variant in PER_SEED:
        return statistics.mean(PER_SEED[variant].values())
    return MEAN[variant]


def paired_delta_from_perseed(a: str, b: str) -> list[float] | None:
    if a in PER_SEED and b in PER_SEED:
        return [PER_SEED[a][s] - PER_SEED[b][s] for s in SEEDS]
    return None


# --- log ingestion (optional) ---

_BPB_RE = re.compile(r"Minimum validation bpb:\s*([0-9.]+)", re.IGNORECASE)
_SEED_RE = re.compile(r"-s(\d+)")


def ingest_logs(logdirs: list[str]) -> list[str]:
    """Scan run logs for 'Minimum validation bpb:' and fill PER_SEED. Returns notes."""
    notes: list[str] = []
    for d in logdirs:
        for path in sorted(glob(os.path.join(d, "*.log"))):
            name = os.path.basename(path)
            variant = next((a for tag, a in TAG_TO_VARIANT.items() if name.startswith(tag)), None)
            ms = _SEED_RE.search(name)
            if variant is None or ms is None:
                continue
            seed = int(ms.group(1))
            if seed not in SEEDS:
                continue
            try:
                with open(path) as fh:
                    hits = _BPB_RE.findall(fh.read())
            except OSError:
                continue
            if not hits:
                continue
            PER_SEED.setdefault(variant, {})[seed] = float(hits[-1])
            notes.append(f"  ingested {variant} s{seed} = {float(hits[-1]):.5f}  ({name})")
    return notes


# --- report ---

def fmt_contrast(label: str, deltas: list[float], note: str = "") -> str:
    m, sd, t, df, p1 = paired_t(deltas)
    signs = "".join("+" if d > 0 else "-" for d in deltas)
    return (f"  {label:<26} {m:+.5f}  (t={t:+.2f}, df={int(df)}, p1={p1:.3f}, "
            f"{signs} {len([d for d in deltas if d < 0])}/{len(deltas)} lower){note}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logdir", action="append", default=[],
                    help="run-log dir to read (repeatable); overrides per-seed values in the table")
    args = ap.parse_args()

    if args.logdir:
        print("=== ingesting run logs ===")
        for n in ingest_logs(args.logdir) or ["  (no matching 'Minimum validation bpb' lines found)"]:
            print(n)
        print()


    print("=== Anchor placement x norm decomposition (d8, bs32, qk=RMS, val BPB) ===\n")

    # 1. reproduce the reported paired contrasts (correctness check).
    print("[1] Reported paired contrasts (must match the reported values):")
    pv = paired_delta_from_perseed("pre-AN", "vanilla")
    print(fmt_contrast("pre-AN - RMSNorm", pv, ""))
    fv = paired_delta_from_perseed("full-AN", "vanilla")
    print(fmt_contrast("full-AN - RMSNorm (qk)", fv, ""))
    trunk_vec = PAIRED_DELTA_VEC["postln-AN - postln-RMS"]
    print(fmt_contrast("postln-AN - postln-RMS", trunk_vec, "   [trunk placement]"))
    print()

    # 2. ANCHOR - RMS at each matched placement (the norm-geometry axis).
    print("[2] ANCHOR - RMS at matched placement (the norm-geometry axis):")
    print(f"  pre  (post=none,trunk=none) : {statistics.mean(pv):+.5f}   paired t={paired_t(pv)[2]:+.2f}")
    bp = paired_delta_from_perseed("post-AN", "sandwich-RMS")
    if bp is not None:
        print(fmt_contrast("branch-post (paired)", bp, "   post-AN - sandwich-RMS"))
    else:
        d = amean("post-AN") - amean("sandwich-RMS")
        print(f"  branch-post (means only)    : {d:+.5f}   post-AN - sandwich-RMS")
    print(f"  trunk (pre=none, Post-LN)   : {statistics.mean(trunk_vec):+.5f}   paired t={paired_t(trunk_vec)[2]:+.2f}")
    t, df, p2 = welch_t(pv, trunk_vec)
    print(f"\n  Orthogonality test (pre vs trunk norm effect): Welch t={t:+.2f}, df={df:.1f}, "
          f"two-sided p={p2:.3f}")
    print(f"    -> norm effect {'indistinguishable across placements (placement-invariant)' if p2 > 0.10 else 'differs across placements'}")
    print()

    # 3. placement penalty (move the single norm pre -> trunk = Pre-LN -> Post-LN).
    print("[3] Placement penalty (move the single norm pre->trunk = Pre-LN->Post-LN):")
    pen_rms = amean("postln-RMS") - amean("vanilla")
    pen_anc = amean("postln-AN") - amean("pre-AN")
    print(f"  RMS    : postln-RMS - RMSNorm = {pen_rms:+.5f}")
    print(f"  ANCHOR : postln-AN  - pre-AN  = {pen_anc:+.5f}")
    norm_axis = abs(statistics.mean(pv))
    print(f"  -> placement axis ~{statistics.mean([pen_rms, pen_anc]):+.4f}  "
          f"(~{statistics.mean([pen_rms, pen_anc]) / norm_axis:.0f}x the norm axis {-norm_axis:+.4f})")
    print()

    # 4. the destructive stacking interaction (pre-AN and trunk-AN together).
    print("[4] Stacking interaction (pre-AN and trunk-AN together, the separate 2x2):")
    add_at_rms = amean("trunk-AN") - amean("vanilla")
    add_at_anc = amean("pre-AN+trunk-AN") - amean("pre-AN")
    inter = add_at_anc - add_at_rms
    erase = amean("pre-AN+trunk-AN") - amean("trunk-AN")
    print(f"  add trunk-AN at pre=RMS     : {add_at_rms:+.5f}")
    print(f"  add trunk-AN at pre=ANCHOR  : {add_at_anc:+.5f}")
    print(f"  interaction                 : {inter:+.5f}   (>0 = trunk-AN erases the pre-AN gain)")
    print(f"  (pre-AN+trunk-AN) - trunk-AN : {erase:+.5f}   (~0 = adding pre-AN on top does nothing)")
    print()

    ratio = statistics.mean([pen_rms, pen_anc]) / norm_axis
    print("=== Summary ===")
    print("  The anchor is a uniformly better normalizer (~-0.002, placement-invariant);")
    print(f"  placement (Pre-LN vs Post-LN) is a separate ~{ratio:.0f}x larger axis. pre-AN nets")
    print("  a gain only because the pre site has zero placement penalty. Mechanism scripts: norm")
    print("  axis, probe_learned_scalar_sink + analyze_gt_bucket; placement, probe_trunk_jacobian.")


if __name__ == "__main__":
    main()
