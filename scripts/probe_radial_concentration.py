"""Radial concentration probe: a test of the radial/angular two-bus picture.

The two-bus picture says anchored and RMSNorm models differ *only* on the radial bus
ρ = (r_1,…,r_T), r_t = ‖x_t‖, and makes three falsifiable predictions about the
trained residual stream (forward-only, on existing checkpoints):

  (a) the cross-token radial spread CV(ρ^ℓ) = std_t(r_t)/mean_t(r_t) decreases
      with depth ℓ (residual accumulation → random-walk concentration onto a
      shell), at a rate CV ~ ℓ^{-α}, α ∈ [1/2, 1] (α is empirical — fit here);
  (b) the effective rank of the token matrix is higher under the anchor than RMS
      (RMS buys a free magnitude sink that collapses rank; the anchor prices
      magnitude → no sink → the natural concentration is high-rank);
  (c) the anchor−RMS *effect size* at a site tracks CV at that site — emitted
      as per-layer CV to correlate against the margins.

For each (depth, model) it loads the matched seeds, replicates GPT.forward, and at
every block input records, averaged over batch then over seeds:

  - cv_rho     : cross-token CV over content tokens (t=1..T): the radial bus.
                 Excludes the BOS anchor (the divisor / sink) so this is the
                 content shell's spread, the quantity the picture says concentrates.
  - cv_rho_all : same but including BOS; exposes the RMSNorm sink (one token at
                 r~1900 makes this explode while cv_rho stays moderate).
  - eff_rank   : participation ratio PR = (Σσ²)²/Σσ⁴ of the raw content-token
                 matrix [Tc, C] (uncentered, so a magnitude sink collapses it),
                 and eff_rank_frac = PR / min(Tc, C).
  - anchor_rms : the BOS gauge magnitude (sink size); g_med the median gain.

Then it fits log CV(ℓ) = log c − α·log ℓ over the blocks and prints α, R², and
the anchored-vs-RMSNorm rank/CV gaps per depth.

CPU, forward-only, so it never touches the GPUs:

  uv run python -m scripts.probe_radial_concentration
  uv run python -m scripts.probe_radial_concentration --depths d8,d12 --batch 8
"""

import argparse
import math

import torch

from anchor_norm.gpt.models import GPT

DEVICE = "cpu"

# (depth, model label) -> tag template (seed substituted). Matched seeds 42/123/456.
# Labels are read back by make_figures. The d8, d12 and d16 anchored models predate the
# bounded default and are unbounded: pre-AN anchors both pre-norms; attn-only / mlp-only
# anchor only the attention / MLP pre-norm.
GROUPS: dict[str, dict[str, str]] = {
    "d8": {
        "vanilla":     "an-vanilla-d8-bs32-s{s}",
        "pre-AN":      "an-pan-d8-bs32-s{s}",
        "attn-only":   "an-attnAN-d8-bs32-s{s}",
        "mlp-only":    "an-mlpAN-d8-bs32-s{s}",
    },
    "d12": {
        "vanilla":     "an-vanilla-d12-bs32-s{s}",
        "pre-AN":      "an-pan-d12-bs32-s{s}",
    },
    # Does the sink stay small under AnchorNorm (A=1) as well as under the unbounded
    # model? RMSNorm / AnchorNorm / unbounded at d12.
    "d12r20": {
        "vanilla":     "an-r20d-van-d12-s{s}",
        "tanh-A1":     "an-r20d-a1t-d12-s{s}",
        "unbounded":   "an-r20d-ainf-d12-s{s}",
    },
    "d16": {
        "vanilla":     "an-vanilla-d16-bs16-s{s}",
        "pre-AN":      "an-pan-d16-bs16-s{s}",
    },
    # Tanh budget sweep (the A family at d8, bs16, 3 seeds): eff_rank vs A. A=0 (RMSNorm),
    # A=1 and A=∞ come from the budget grid (`r20g` tags), A∈{0.5,1.5,2} from the tanh
    # sweep (`r20t` tags). The labels are the A value; make_figures.fig_family reads them
    # to plot effective rank against A in Figure 4.
    "d8sweep": {
        "0":    "an-r20g-van-d8-bs16-s{s}",
        "0.5":  "an-r20t-tanhA05-d8-bs16-s{s}",
        "1":    "an-r20g-a1t-d8-bs16-s{s}",
        "1.5":  "an-r20t-tanhA15-d8-bs16-s{s}",
        "2":    "an-r20t-tanhA20-d8-bs16-s{s}",
        "inf":  "an-r20g-ainf-d8-bs16-s{s}",
    },
    # d20 (0.48B): RMSNorm (A=0) vs AnchorNorm (A=1), matched over 3 seeds. Effective rank
    # at the deepest depth checks the rank collapse under RMSNorm there. There is no
    # A sweep at d20.
    "d20": {
        "vanilla":   "an-vanilla-d20-s{s}",
        "tanh-A1":   "an-a1t-d20-s{s}",
    },
}


def layer_radial_stats(x: torch.Tensor, content: slice, anchor_index: int = 0) -> dict:
    """x: [B, T, C] block input. Radial-bus + rank stats for one layer."""
    xf = x.float()
    rms = xf.pow(2).mean(dim=-1).sqrt()                  # [B, T]  r_t = ‖x_t‖/√C
    a = rms[:, anchor_index]                             # [B]
    rc = rms[:, content]                                 # [B, Tc] content radii
    cv_c = (rc.std(dim=1) / rc.mean(dim=1)).mean()       # cross-token CV, content
    cv_all = (rms.std(dim=1) / rms.mean(dim=1)).mean()   # cross-token CV, incl. BOS
    g = rc / a[:, None]                                  # induced gain g_t

    # effective rank (participation ratio) of the raw content-token matrix, per seq
    prs = []
    Xc = xf[:, content]                                  # [B, Tc, C]
    for b in range(Xc.shape[0]):
        sv = torch.linalg.svdvals(Xc[b])                 # [min(Tc,C)]
        s2 = sv.pow(2)
        prs.append((s2.sum().pow(2) / s2.pow(2).sum()).item())
    pr = sum(prs) / len(prs)
    denom = min(Xc.shape[1], Xc.shape[2])

    return {
        "cv_rho": cv_c.item(),
        "cv_rho_all": cv_all.item(),
        "eff_rank": pr,
        "eff_rank_frac": pr / denom,
        "anchor_rms": a.mean().item(),
        "g_med": g.median().item(),
    }


@torch.no_grad()
def probe_gpt_radial(model: GPT, ids: torch.Tensor) -> list[dict]:
    """Replicates GPT.forward, recording radial stats at every block input."""
    cfg = model.config
    x = model.wte(ids)
    content = slice(1, ids.shape[1])
    rows = [layer_radial_stats(x, content)]              # row 0 = embedding (A_0 = 0)
    for i in range(cfg.num_layers):
        x = model.blocks(
            x, layer_idx=i, norm_factory=model.norm_factory,
            norm_factory_attn=model.norm_factory_attn, pe_cache=model.pe_cache,
            pos_start=0, kv_cache=None,
        )
        rows.append(layer_radial_stats(x, content))      # row i+1 = after i+1 blocks
    return rows


def mean_rows(all_rows: list[list[dict]]) -> list[dict]:
    """Average matched per-layer dicts across seeds."""
    keys = all_rows[0][0].keys()
    out = []
    for layer in range(len(all_rows[0])):
        out.append({k: sum(r[layer][k] for r in all_rows) / len(all_rows) for k in keys})
    return out


def fit_alpha(rows: list[dict], key: str = "cv_rho") -> tuple[float, float, float]:
    """Fit log CV(ℓ) = log c − α·log ℓ over blocks ℓ=1..L. Returns (alpha, c, R²)."""
    xs, ys = [], []
    for ell in range(1, len(rows)):                      # skip ℓ=0 embedding (A_0=0)
        v = rows[ell][key]
        if v > 0:
            xs.append(math.log(ell))
            ys.append(math.log(v))
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    alpha = -slope
    intercept = my - slope * mx
    ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    ss_tot = sum((y - my) ** 2 for y in ys)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return alpha, math.exp(intercept), r2


def report(name: str, rows: list[dict]) -> None:
    print(f"\n### {name}")
    print(f"{'ℓ':>3} {'cv_rho':>9} {'cv_all':>9} {'eff_rank':>9} {'rank_frac':>10} "
          f"{'anchor_rms':>11} {'g_med':>8}")
    for i, r in enumerate(rows):
        print(f"{i:>3} {r['cv_rho']:>9.4f} {r['cv_rho_all']:>9.4f} {r['eff_rank']:>9.2f} "
              f"{r['eff_rank_frac']:>10.4f} {r['anchor_rms']:>11.3f} {r['g_med']:>8.3f}")
    a, _, r2 = fit_alpha(rows, "cv_rho")
    print(f"    CV(ρ) ~ ℓ^-α  →  α = {a:.3f}  (R² = {r2:.3f})  "
          f"[theory: α ∈ [0.5, 1], CV ↓ with depth]")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--depths", default="d8,d12,d16")
    ap.add_argument("--seeds", default="42,123,456")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--device", default=DEVICE)
    ap.add_argument("--step", type=int, default=None)
    ap.add_argument("--json", default="", help="dump per-(depth,model) per-layer summary to this JSON (for make_figures)")
    args = ap.parse_args()

    depths = args.depths.split(",")
    seeds = [int(s) for s in args.seeds.split(",")]
    torch.manual_seed(0)

    from anchor_norm.gpt.configs import TokenizerConfig
    from anchor_norm.gpt.datasets import BestFitPackingLoader, ClimbMixDataset
    from anchor_norm.gpt.tokenizer import RustBPETokenizer

    tokenizer = RustBPETokenizer.from_directory(TokenizerConfig())
    ds = ClimbMixDataset(tokenizer, "val")

    # cache one val batch per seq_len (shared across models of equal seq_len)
    batch_cache: dict[int, torch.Tensor] = {}

    def get_batch(seq_len: int) -> torch.Tensor:
        if seq_len not in batch_cache:
            ids, _, _ = next(iter(BestFitPackingLoader(ds, args.batch, seq_len, device=args.device)))
            assert (ids[:, 0] == tokenizer.get_bos_token_id()).all(), "anchor is not BOS"
            batch_cache[seq_len] = ids
        return batch_cache[seq_len]

    summary: dict[str, dict[str, list[dict]]] = {}
    for depth in depths:
        variants = GROUPS[depth]
        summary[depth] = {}
        for variant, tmpl in variants.items():
            per_seed = []
            for s in seeds:
                tag = tmpl.format(s=s)
                try:
                    model, _, _ = GPT.load(tag, args.step, args.device)
                except FileNotFoundError:
                    print(f"  [skip] {tag} not found")
                    continue
                model = model.float().eval()
                ids = get_batch(model.config.seq_len)
                per_seed.append(probe_gpt_radial(model, ids))
            if not per_seed:
                continue
            rows = mean_rows(per_seed)
            summary[depth][variant] = rows
            report(f"{depth} / {variant}  (n_seeds={len(per_seed)}, "
                   f"pre={model.config.pre_norm})", rows)

    # cross-model comparison per depth: anchored vs RMSNorm rank & CV at the final block
    print("\n\n========== Summary: anchored vs RMSNorm (last block input) ==========")
    print(f"{'depth':>6} {'model':>10} {'α(CV)':>7} {'CV_last':>8} {'rank_last':>10} "
          f"{'rankfrac':>9} {'anchorRMS_last':>15}")
    for depth, variants in summary.items():
        for variant, rows in variants.items():
            a, _, _ = fit_alpha(rows, "cv_rho")
            last = rows[-1]
            print(f"{depth:>6} {variant:>10} {a:>7.3f} {last['cv_rho']:>8.4f} "
                  f"{last['eff_rank']:>10.2f} {last['eff_rank_frac']:>9.4f} "
                  f"{last['anchor_rms']:>15.3f}")
    print("\nPredictions: (a) α>0 & CV↓ with ℓ in every model; (b) eff_rank larger for "
          "the anchored model than RMSNorm, gap widening with depth; (c) RMSNorm anchor_rms "
          ">> anchored (the priced-out sink).")

    if args.json:
        import json
        import os
        alpha = {d: {a: fit_alpha(rows, "cv_rho")[0] for a, rows in variants.items()}
                 for d, variants in summary.items()}
        os.makedirs(os.path.dirname(args.json) or ".", exist_ok=True)
        with open(args.json, "w") as f:
            json.dump({"seeds": seeds, "summary": summary, "alpha": alpha}, f, indent=1)
        print(f"\n[json] wrote {args.json}")


if __name__ == "__main__":
    main()
