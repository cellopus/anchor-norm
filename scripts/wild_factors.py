"""Separate the architecture factors behind the sink in public models.

A *cohort* label (`pre_noqk`, `post_qk`, …) bundles several architectural choices
and cannot say which one does the work: "pre-norm" can be read as the *read*-side
norm when the acting factor is the *write*-side norm.

This script separates five factors and reports each against both sink measures
(magnitude `sink_ratio_bos`, valve `sink_mass`):

  1. **qk_norm**    — learnable RMS norm on Q/K
  2. **read_norm**  — a norm on the sublayer *input* (pre-norm)
  3. **write_norm** — a norm on the sublayer *output*, before the residual add
  4. **local**      — sliding-window vs full attention, **per layer**
  5. **nope**       — RoPE absent, **per layer** (SmolLM3 drops it every 4th)

Factors 1–3 vary only *between* models, so they are reported as a 2×2×2 cross-
model table and are observational: the public-model survey occupies 5 of 8 cells and
cannot separate write_norm from qk_norm (every write-norm family ships QK norm).
Where a model trained in this repo fills a cell, the printed notes give its result,
because there the remaining architecture, data and schedule are held fixed.

Factors 4–5 vary *within* a model, which makes them identifiable with no
cross-model confound at all: the same weights, data and training produce both
layer kinds. This is the strongest evidence in the file and is reported first.

**The probe context matters.** A sliding window only restricts a layer
if it is smaller than the probe context. Gemma-2 and OLMo-3 use w=4096 against a
2048-token probe, so their "sliding" layers are full attention *as probed*; only
Gemma-3 (512/1024) is genuinely local at 2048. Models failing that test are
excluded from the local/full contrast rather than silently reported as null.

    uv run python -m scripts.wild_factors                 # all sections
    uv run python -m scripts.wild_factors --section layer # within-model only
"""

from __future__ import annotations

import argparse
import json
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.wild_sink_fleet import (enumerate_models, is_final, legacy_index,
                                     result_path)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAGDIR = os.path.join(REPO, "data", "wild_sink")
ATTNDIR = os.path.join(REPO, "data", "wild_attn")
INVENTORY = os.path.join(REPO, "data", "wild_inventory.json")


def load() -> list[dict]:
    """Finals joined across inventory + magnitude probe + attention probe."""
    inv = {m["name"]: m for m in json.load(open(INVENTORY))["models"]}
    mag_idx, attn_idx = legacy_index(MAGDIR), legacy_index(ATTNDIR)
    rows = []
    for e in enumerate_models():
        if not is_final(e["rev"]):
            continue
        m = inv.get(e["name"])
        if m is None:
            continue
        mp = result_path(e, mag_idx, MAGDIR)
        ap = result_path(e, attn_idx, ATTNDIR)
        row = dict(m)
        row["cohort"] = e["cohort"]
        if mp:
            d = json.load(open(mp))
            row["mag_peak"] = d["model"]["sink_ratio_bos_peak"]
            row["mag_layers"] = [l["sink_ratio_bos"] for l in d["layers"]]
        if ap:
            d = json.load(open(ap))
            row["valve_layers"] = d.get("sink_mass")
            row["valve_max"] = d["model"].get("sink_mass_max")
            row["token_top1_x"] = d["model"].get("token_sink_top1_over_uniform")
            row["token_top10_share"] = d["model"].get("token_top10_total_share")
        rows.append(row)
    return rows


def fmt(v, spec=".3f", na="—"):
    return na if v is None else format(v, spec)


# --------------------------------------------------------------- within-model

def section_layer(rows: list[dict]) -> None:
    """Factors 4-5: identified within a model, no cross-model confound."""
    print("=" * 78)
    print("WITHIN-MODEL FACTORS (same weights, same data — no confound)")
    print("=" * 78)

    print("\n--- factor 4: local (sliding-window) vs full attention layers ---")
    eligible = [r for r in rows if r.get("local_effective") and r.get("valve_layers")]
    skipped = [r for r in rows
               if r.get("n_local") and not r.get("local_effective")]
    if skipped:
        print(f"  excluded (window >= probe context 2048, so 'sliding' layers are "
              f"full as probed): {', '.join(sorted(r['name'] for r in skipped))}")
    if not eligible:
        print("  no eligible models")
    for r in eligible:
        types, valve = r["layer_types"], r["valve_layers"]
        n = min(len(types), len(valve))
        loc = [valve[i] for i in range(n) if types[i] == "local"]
        ful = [valve[i] for i in range(n) if types[i] == "full"]
        if not loc or not ful:
            continue
        print(f"  {r['name']:<20} w={r['sliding_window']:<5} "
              f"local n={len(loc):<3} mean {st.mean(loc):.5f}  |  "
              f"full n={len(ful):<3} mean {st.mean(ful):.5f}  |  "
              f"ratio {st.mean(ful) / max(st.mean(loc), 1e-12):.2f}x")
    if eligible:
        print("  NOTE: pos-0 mass in a local layer is bounded by the window — queries")
        print("        beyond it cannot reach position 0 (verified: mass@key0 == 0).")
        print("        A null here means the full layers also decline the sink.")

    print("\n--- factor 5: NoPE vs RoPE layers ---")
    for r in rows:
        if not r.get("rope_layers") or not r.get("valve_layers"):
            continue
        rope, valve = r["rope_layers"], r["valve_layers"]
        n = min(len(rope), len(valve))
        nope = [valve[i] for i in range(n) if not rope[i]]
        with_ = [valve[i] for i in range(n) if rope[i]]
        if not nope or not with_:
            continue
        print(f"  {r['name']:<20} NoPE n={len(nope):<3} mean {st.mean(nope):.5f}  |  "
              f"RoPE n={len(with_):<3} mean {st.mean(with_):.5f}  |  "
              f"ratio {st.mean(nope) / max(st.mean(with_), 1e-12):.2f}x")
        # Magnitude is a property of the residual stream, not of one layer's
        # attention, so it is reported but not attributed to the layer kind.
        if r.get("mag_layers"):
            mag = r["mag_layers"]
            k = min(len(rope), len(mag))
            mn = [mag[i] for i in range(k) if not rope[i]]
            mr = [mag[i] for i in range(k) if rope[i]]
            if mn and mr:
                print(f"  {'':<20} (residual magnitude at those block inputs: "
                      f"NoPE {st.mean(mn):.1f}x vs RoPE {st.mean(mr):.1f}x)")


# --------------------------------------------------------------- cross-model

def section_cross(rows: list[dict]) -> None:
    """Factors 1-3: only vary between models, so observational and rank-deficient."""
    print("\n" + "=" * 78)
    print("CROSS-MODEL FACTORS (observational — cells are confounded with family)")
    print("=" * 78)
    cells: dict[tuple, list] = {}
    for r in rows:
        if "mag_peak" not in r:
            continue
        cells.setdefault((r["read_norm"], r["write_norm"], r["qk_norm"]), []).append(r)
    print(f"\n{'read':>5}{'write':>6}{'qk':>4}{'n':>4}  {'magnitude sink':<24}"
          f"{'valve_max':<18}families")
    for read in (True, False):
        for write in (True, False):
            for qk in (True, False):
                v = cells.get((read, write, qk), [])
                if not v:
                    print(f"{int(read):>5}{int(write):>6}{int(qk):>4}{0:>4}  "
                          f"{'— cell empty —':<24}")
                    continue
                mags = [x["mag_peak"] for x in v]
                valves = [x["valve_max"] for x in v if x.get("valve_max") is not None]
                fams = sorted({x["family"] for x in v})
                print(f"{int(read):>5}{int(write):>6}{int(qk):>4}{len(v):>4}  "
                      f"{f'{st.median(mags):.1f}x ({min(mags):.1f}-{max(mags):.1f})':<24}"
                      f"{(f'{st.median(valves):.3f}' if valves else '—'):<18}"
                      f"{', '.join(fams)}")

    print("\n  Marginals (median magnitude sink), each confounded with the others:")
    for name, key in (("qk_norm", "qk_norm"), ("read_norm", "read_norm"),
                      ("write_norm", "write_norm")):
        for val in (True, False):
            v = [r["mag_peak"] for r in rows if "mag_peak" in r and r[key] is val]
            if v:
                print(f"    {name:<11} = {int(val)}   n={len(v):<3} "
                      f"median {st.median(v):>7.1f}x")

    print("\n  Identification: write_norm and qk_norm cannot be separated in public models;")
    print("  every write-norm family (OLMo-2/3) also ships QK norm, and the")
    print("  read=0/write=1/qk=0 cell is empty. The controlled test in this repo separates")
    print("  read from write causally (d8, 3 seeds, pre=RMS fixed, post in {None,RMS}:")
    print("  21.9x -> 2.1x). The qk contrast needs `an-sand-rmsrms-noqk` vs")
    print("  `an-sandwich`.")


def section_carrier(rows: list[dict]) -> None:
    """Where demand goes when the structural host is unavailable."""
    print("\n" + "=" * 78)
    print("HOST: structural (pos-0) vs semantic (token) carrier")
    print("=" * 78)
    print(f"\n{'model':<22}{'local/L':>9}{'valve_max':>11}{'tok top1 x-unif':>17}"
          f"{'top10 share':>13}")
    for r in sorted(rows, key=lambda x: -(x.get("valve_max") or 0)):
        if r.get("valve_max") is None:
            continue
        frac = (f"{r['n_local']}/{r['num_layers']}"
                if r.get("n_local") else f"0/{r['num_layers']}")
        print(f"{r['name']:<22}{frac:>9}{r['valve_max']:>11.4f}"
              f"{fmt(r.get('token_top1_x'), '.1f'):>17}"
              f"{fmt(r.get('token_top10_share'), '.3f'):>13}")


def main() -> int:
    p = argparse.ArgumentParser(description="deconvolute sink factors")
    p.add_argument("--section", choices=("all", "layer", "cross", "carrier"),
                   default="all")
    a = p.parse_args()
    rows = load()
    print(f"[factors] {len(rows)} finals; "
          f"{sum(1 for r in rows if 'mag_peak' in r)} with magnitude, "
          f"{sum(1 for r in rows if r.get('valve_layers'))} with attention\n")
    if a.section in ("all", "layer"):
        section_layer(rows)
    if a.section in ("all", "cross"):
        section_cross(rows)
    if a.section in ("all", "carrier"):
        section_carrier(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
