"""Join the public-model magnitude and attention probes: does the magnitude sink
dissociate from the functional attention sink in public models?

In the models trained here the two dissociate under intervention: AnchorNorm cuts the
magnitude sink ~16x while pos-0 attention mass is unchanged. This script asks whether
that separation is visible across public families, by joining the magnitude results
(``data/wild_sink/*.json``, from ``wild_sink_probe``) to the attention results
(``data/wild_attn/*.json``, from ``wild_sink_attn``).

Two axes matter and are reported separately:

  * **norm placement at the read** — ``pre`` (per-token norm before the sublayer,
    magnitude erased and therefore free) vs ``write`` (OLMo-2/3, norm on the
    sublayer output, so the sublayer reads raw magnitude);
  * **QK norm** — with QK norm the score path cannot see key magnitude, so any
    pos-0 attention mass is directional/functional rather than a mechanical
    consequence of a large key. Without it the two channels are confounded.

Abstention *shape* is reported alongside mass, because parking mass on one key
and spreading it thinly are both ways to abstain and only the first reads as a
"sink": ``ent_norm`` is attention entropy over the causally visible keys
normalized by its maximum (1.0 = uniform), ``top1`` the mean per-query peak.

**Read the token table before drawing conclusions from position-indexed mass or
from entropy.** Both are blind to a valve carried by token *identity*: mass
spread over ~300 occurrences of ``' the'`` leaves every individual position
unremarkable and every per-query distribution looking diffuse, while the token
type absorbs a quarter of all attention. The write-norm families read as
"no valve" on position-0 mass (0.005-0.066) and "diffuse" on entropy (0.47-0.53),
yet concentrate 3-5x their frequency share onto a handful of token types --
the largest token-level concentration in the survey. The valve is universal; only
its carrier moves.

    uv run python -m scripts.wild_dissociation
    uv run python -m scripts.wild_dissociation --pos0 sep
"""

from __future__ import annotations

import argparse
import glob
import json
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ATTN = os.path.join(REPO, "data", "wild_attn")
MAG = os.path.join(REPO, "data", "wild_sink")

# family -> (norm placement at the read, has learnable QK norm), keyed by the lowercase family
# prefix of the result file name. Only these prefixes are classified: results saved under a
# release name (Gemma-*, SmolLM*, Ministral-*, OLMo2-*, ...) print place "?" and stay out of
# the cohort summary, while the Spearman line covers every public final.
FAMILY = {
    "pythia": ("pre", False),
    "olmo1": ("pre", False),
    "tinyllama": ("pre", False),
    "mistral": ("pre", False),
    "deepseek2": ("pre", False),
    "qwen3": ("pre", True),
    "olmo2": ("write", True),
    "olmo3": ("write", True),
}
# Models trained here, overlaid on the table: the matched causal comparison the public-model
# survey cannot run. The `ainf` tags trained the default A=1 (their launcher passed no
# --anchor-bound), so they are an AnchorNorm replicate, not the unbounded model.
INHOUSE = [
    ("an-r26-van-d12", "pre", True), ("an-r26-a1t-d12", "priced", True),
    ("an-r26-ainf-d12", "priced", True),
    ("an-r26-van-d20", "pre", True), ("an-r26-a1t-d20", "priced", True),
]


def load_wild(pos0: str) -> list[dict]:
    suffix = "" if pos0 == "packed" else f"-{pos0}"
    rows = []
    for ap in sorted(glob.glob(os.path.join(ATTN, "*.json"))):
        name = os.path.basename(ap)[:-5]
        if suffix:
            if not name.endswith(suffix):
                continue
            name = name[: -len(suffix)]
        elif name.endswith("-sep"):
            continue
        fam = name.split("-")[0]
        place, qk = FAMILY.get(fam, ("?", False))
        a = json.load(open(ap))
        m = a["model"]
        mp = os.path.join(MAG, name + ".json")
        mag = (json.load(open(mp))["model"]["sink_ratio_bos_peak"]
               if os.path.exists(mp) else None)
        rows.append({
            "name": name, "family": fam, "place": place, "qk": qk,
            "mag": mag,
            "mass": m["sink_mass_mean"],
            "mass_max": m["sink_mass_max"],
            "valve": max(l["mass_at_argmax"] for l in a["layers"]),
            "ent_norm": m.get("entropy_norm_mean"),
            "top1": m.get("top1_mean"),
            "argmax0": m["argmax_key_frac_pos0"],
            "over_uniform": m.get("sink_mass_over_uniform"),
            "toks": a.get("token_sinks") or {},
            "tok10_share": m.get("token_top10_total_share"),
            # What those same ten token types would absorb on frequency alone:
            # uniform attention gives every key 1/T, so a token type's share is
            # just its share of the probed tokens. The ratio is the real signal.
            "tok10_freq": (
                sum(t["count"] for t in (a.get("token_sinks") or {}).get("by_total", []))
                / max(a["meta"]["tokens_probed"], 1)
                if a.get("token_sinks") else None),
        })
    return rows


def load_inhouse() -> list[dict]:
    """Final-revision magnitude + attention mass for the matched models trained here."""
    best: dict[str, tuple] = {}
    for f in glob.glob(os.path.join(MAG, "inhouse-*.json")):
        d = json.load(open(f))
        mm = d.get("model", {})
        if "sink_mass_mean" not in mm:
            continue
        tag, step = d["meta"]["model"], d["meta"]["step"]
        base = tag.rsplit("-s", 1)[0]
        if base not in best or step > best[base][0]:
            best[base] = (step, [])
        if step == best[base][0]:
            best[base][1].append((mm["sink_ratio_bos_peak"], mm["sink_mass_mean"],
                                  mm["sink_mass_max"]))
    rows = []
    for base, place, qk in INHOUSE:
        if base not in best:
            continue
        vals = best[base][1]
        n = len(vals)
        rows.append({
            "name": f"{base} (n={n})", "family": "inhouse", "place": place, "qk": qk,
            "mag": sum(v[0] for v in vals) / n,
            "mass": sum(v[1] for v in vals) / n,
            "mass_max": sum(v[2] for v in vals) / n,
            "valve": None, "ent_norm": None, "top1": None, "argmax0": 1.0,
        })
    return rows


def fmt(v, spec: str) -> str:
    return "--" if v is None else format(v, spec)


def edges(pos0: str) -> None:
    """Structural vs semantic: is a leading position a sink because of *where*
    it is, or because of *what token* happens to sit there?

    ``cv`` is the coefficient of variation of distant-query mass across probed
    sequences, each of which carries a different token at that position. Low cv
    with high mass = structural (the position draws attention regardless of its
    content). High cv = semantic (the value tracks the token).
    """
    suffix = "" if pos0 == "packed" else f"-{pos0}"
    for ap in sorted(glob.glob(os.path.join(ATTN, "*.json"))):
        name = os.path.basename(ap)[:-5]
        if suffix and not name.endswith(suffix):
            continue
        if not suffix and name.endswith("-sep"):
            continue
        d = json.load(open(ap))
        e = d.get("edge_profile") or {}
        if not e:
            continue
        print(f"\n{name}  (distant-query mass, queries >= k+{e['far_gap']})")
        lead = e["leading"]
        base = sorted(r["mass_mean"] for r in lead[1:])[len(lead[1:]) // 2]
        cells = []
        for r in lead:
            cv = f"{r['mass_cv']:.2f}" if r["mass_cv"] is not None else "  -- "
            rel = r["mass_mean"] / base if base else float("nan")
            cells.append(f"    p{r['pos']:<2} {r['mass_mean']:.5f} ({rel:6.1f}x med) cv={cv}"
                         f"  {[t[:9] for t in r['tokens'][:4]]}")
        print("\n".join(cells))
        tail = e["trailing"]
        tm = sum(r["mass_mean"] for r in tail) / len(tail)
        print(f"    last-{len(tail)} mean raw mass {tm:.6f}"
              f"   (leading p0 {lead[0]['mass_mean']:.5f})")
        for t in (d.get("token_by_position") or [])[:4]:
            parts = []
            for b in t["buckets"]:
                v = "--" if b["mass"] is None else f"{b['mass']:.5f}"
                parts.append(f"{b['range']}={v}(n{b['n']})")
            print(f"    token {t['token']!r:<14} " + " ".join(parts))


def main() -> int:
    p = argparse.ArgumentParser(description="public-model magnitude/function dissociation")
    p.add_argument("--pos0", choices=("packed", "sep"), default="packed")
    p.add_argument("--no-inhouse", action="store_true")
    p.add_argument("--edges", action="store_true",
                   help="structural-vs-semantic sweep over leading/trailing positions")
    a = p.parse_args()
    if a.edges:
        edges(a.pos0)
        return 0

    rows = load_wild(a.pos0)
    if not rows:
        raise SystemExit(f"no attention JSONs for pos0={a.pos0} under {ATTN}")
    rows.sort(key=lambda r: (r["place"] != "pre", not r["qk"], r["family"], r["name"]))
    inh = [] if a.no_inhouse else load_inhouse()

    hdr = (f"{'model':<20}{'read':<7}{'QK':<4}{'mag sink':>9}{'pos0':>8}"
           f"{'valve':>8}{'ent_nrm':>8}{'top1':>7}{'argmx@0':>8}")
    print(f"pos0 mode: {a.pos0}   (valve = max over layers of the most-attended key's mass)")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(f"{r['name']:<20}{r['place']:<7}{'y' if r['qk'] else 'n':<4}"
              f"{fmt(r['mag'], '8.1f')+'x':>9}{r['mass']:>8.3f}"
              f"{fmt(r['valve'], '8.3f')}{fmt(r['ent_norm'], '8.3f')}"
              f"{fmt(r['top1'], '7.3f')}{r['argmax0']:>8.2f}")
    if inh:
        print("-" * len(hdr))
        for r in inh:
            print(f"{r['name']:<20}{r['place']:<7}{'y' if r['qk'] else 'n':<4}"
                  f"{fmt(r['mag'], '8.1f')+'x':>9}{r['mass']:>8.3f}"
                  f"{fmt(r['valve'], '8.3f')}{fmt(r['ent_norm'], '8.3f')}"
                  f"{fmt(r['top1'], '7.3f')}{r['argmax0']:>8.2f}")

    if any(r["toks"] for r in rows):
        print("\ntoken sinks — attention attributed to token identity, position 0 excluded")
        print("  'share' = fraction of all attention mass the top-10 token types absorb;")
        print("  per-token: total share, and (mass per occurrence / uniform 1/T share).")
        print(f"\n  {'model':<20}{'top10':>7}{'byfreq':>7}{'ratio':>7}   top absorbing token types")
        for r in rows:
            tb = r["toks"].get("by_total") if r["toks"] else None
            if not tb:
                continue
            top = ", ".join(f"{t['token']!r} {t['mass_total']:.1%}({t['over_uniform']:.0f}x)"
                            for t in tb[:4])
            share = f"{r['tok10_share']:.1%}" if r["tok10_share"] is not None else "--"
            freq = f"{r['tok10_freq']:.1%}" if r["tok10_freq"] else "--"
            ratio = (f"{r['tok10_share']/r['tok10_freq']:.1f}x"
                     if r["tok10_freq"] else "--")
            print(f"  {r['name']:<20}{share:>7}{freq:>7}{ratio:>7}   {top}")

    print("\ncohort summary (public models only)")
    for place in ("pre", "write"):
        for qk in (True, False):
            sub = [r for r in rows if r["place"] == place and r["qk"] == qk]
            if not sub:
                continue
            mags = [r["mag"] for r in sub if r["mag"] is not None]
            print(f"  read={place:<6} QK={'y' if qk else 'n'}  n={len(sub):<3} "
                  f"mag {min(mags):7.1f}-{max(mags):7.1f}x   "
                  f"pos0 {min(r['mass'] for r in sub):.3f}-{max(r['mass'] for r in sub):.3f}   "
                  f"valve {min(r['valve'] for r in sub):.3f}-{max(r['valve'] for r in sub):.3f}   "
                  f"ent_nrm {min(r['ent_norm'] for r in sub):.3f}-{max(r['ent_norm'] for r in sub):.3f}")

    # Rank correlation between magnitude sink and attention mass across the survey.
    pairs = [(r["mag"], r["mass"]) for r in rows if r["mag"] is not None]
    if len(pairs) > 2:
        def rank(xs):
            order = sorted(range(len(xs)), key=lambda i: xs[i])
            rk = [0.0] * len(xs)
            for pos, i in enumerate(order):
                rk[i] = pos
            return rk
        rx, ry = rank([p[0] for p in pairs]), rank([p[1] for p in pairs])
        n = len(pairs)
        mx, my = sum(rx) / n, sum(ry) / n
        num = sum((rx[i] - mx) * (ry[i] - my) for i in range(n))
        den = (sum((v - mx) ** 2 for v in rx) * sum((v - my) ** 2 for v in ry)) ** 0.5
        print(f"\n  Spearman(magnitude sink, pos-0 mass) over {n} public finals = "
              f"{num / den:+.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
