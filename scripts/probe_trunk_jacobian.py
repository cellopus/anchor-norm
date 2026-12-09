"""Forward magnitude bound vs backward Jacobian at the trunk norm.

A scalar trunk norm has a near-identity backward Jacobian, which might be expected to make
Post-LN stable. Training says otherwise: trunk-AN (the anchor as the trunk norm, a scalar
divisor) is the less stable model, while trunk-RMS (a per-token divisor, a far-from-identity
Jacobian) is stable to 4x LR. This probe makes that quantitative: it shows the two candidate
stability mechanisms point opposite ways, so stability is governed by the forward per-token
magnitude bound, not the backward Jacobian.

The trunk-AN training runs predate the bounded default and used the unbounded anchor, so
this probe uses the unbounded `anchor_norm` as well.

For a synthetic post-add residual y (anchor token at position 0; content tokens spanning a
range of magnitudes, some > the anchor) it measures, for each trunk norm:

  Forward  — per-token output RMS. trunk-RMS pins every token to RMS 1 (L2 norm sqrt(C), a
             hard per-token clamp); trunk-AN pins only the anchor, leaving content tokens
             unbounded (o_t = y_t / rms(y_0)). The unbounded forward magnitude is what ReLU²
             then squares into overflow.
  Backward — how close the Jacobian d(o)/d(y) is to a scalar multiple of identity:
             dev = ||J - a*I||_F / ||J||_F and the effective rank of (J - a*I). trunk-AN's
             correction is rank-~1 (anchor-only coupling) => clean/near-identity; trunk-RMS
             removes each token's radial direction => a high-rank (per-token) projection.

The result: trunk-AN = clean backward Jacobian + no forward bound (-> unstable);
trunk-RMS = messy backward Jacobian + a forward bound (-> stable). This is an analytic
property of the norm, so the probe runs on synthetic input (no checkpoint needed); float64.

  uv run python -m scripts.probe_trunk_jacobian
"""

import torch
import torch.nn.functional as F

from anchor_norm.core.norms import anchor_norm

torch.set_default_dtype(torch.float64)

T, C, B = 8, 16, 4
EPS = 1e-6


def trunk_anchor(y):
    return anchor_norm(y, eps=EPS, anchor_index=0)


def trunk_rms(y):
    return F.rms_norm(y, (y.size(-1),))


def make_residual(seed: int = 0):
    """Anchor (pos 0) at RMS≈1; content tokens spanning RMS in [0.5, 4] (some > anchor)."""
    g = torch.Generator().manual_seed(seed)
    y = torch.randn(B, T, C, generator=g)
    y = F.rms_norm(y, (C,))                      # every token RMS ~1
    scales = torch.linspace(0.5, 4.0, T)         # per-token target RMS
    scales[0] = 1.0                              # anchor pinned to ~1
    return y * scales[None, :, None]


def forward_stats(norm, y) -> dict:
    o = norm(y)
    rms = o.float().pow(2).mean(-1).sqrt()       # [B, T]
    content = rms[:, 1:]
    return {
        "anchor_out_rms": rms[:, 0].mean().item(),
        "content_med_rms": content.median().item(),
        "content_max_rms": content.max().item(),
    }


def jacobian_stats(norm, y_single) -> dict:
    """y_single: [T, C]. Jacobian d(o)/d(y) flattened to [TC, TC]; structure of the
    correction R = J - a*I (a = best scalar-identity fit). The discriminator is the
    rank of R, not its Frobenius size: trunk-AN's correction is ~rank-1 (anchor-only
    coupling) so its energy concentrates in one singular value; trunk-RMS removes each
    token's radial direction -> energy spread across many SVs. Reported as the top-1
    singular-energy fraction and the participation ratio (a noise-robust effective rank)."""
    J = torch.autograd.functional.jacobian(norm, y_single).reshape(T * C, T * C)
    I = torch.eye(T * C, dtype=J.dtype)
    alpha = torch.trace(J) / (T * C)             # best scalar-identity fit
    R = J - alpha * I
    sv = torch.linalg.svdvals(R)
    energy = (sv ** 2).sum()
    top1 = (sv[0] ** 2 / energy).item() if energy > 0 else 0.0
    part_rank = (energy ** 2 / (sv ** 4).sum()).item() if energy > 0 else 0.0
    return {
        "alpha": alpha.item(),
        "dev_from_scaled_I": (R.norm() / J.norm()).item(),
        "top1_energy": top1,          # ~1.0 => rank-1 correction (near-identity)
        "part_rank": part_rank,       # participation ratio = effective rank of R
    }


def main() -> None:
    y = make_residual()
    y1 = y[0].clone().requires_grad_(False)      # one sample for the Jacobian
    norms = {"trunk-RMS (per-token)": trunk_rms, "trunk-AN (scalar)": trunk_anchor}

    print(f"=== Trunk norm: forward bound vs backward Jacobian (T={T}, C={C}) ===\n")
    print(f"{'norm':<22} {'anchor_out':>11} {'content_med':>12} {'content_max':>12} "
          f"{'J_top1_energy':>14} {'J_part_rank':>12}")
    rows = {}
    for name, norm in norms.items():
        fs = forward_stats(norm, y)
        js = jacobian_stats(norm, y1)
        rows[name] = {**fs, **js}
        print(f"{name:<22} {fs['anchor_out_rms']:>11.3f} {fs['content_med_rms']:>12.3f} "
              f"{fs['content_max_rms']:>12.3f} {js['top1_energy']:>14.3f} "
              f"{js['part_rank']:>12.2f}")

    an, rms = rows["trunk-AN (scalar)"], rows["trunk-RMS (per-token)"]
    print("\n=== Summary ===")
    print(f"  Forward bound : trunk-RMS clamps every token to RMS≈1 (content_max={rms['content_max_rms']:.2f}); "
          f"trunk-AN leaves content unbounded (content_max={an['content_max_rms']:.2f} = the input spread).")
    print(f"  Backward Jac  : trunk-AN's correction is ~rank-1 / near-identity "
          f"(top1_energy={an['top1_energy']:.3f}, part_rank={an['part_rank']:.2f}); "
          f"trunk-RMS is high-rank (top1_energy={rms['top1_energy']:.3f}, part_rank={rms['part_rank']:.2f}).")
    cleaner = "trunk-AN" if an["part_rank"] < rms["part_rank"] else "trunk-RMS"
    print(f"  => The model with a cleaner (near-identity, low-rank) backward Jacobian ({cleaner})")
    print("     is the one that breaks in training (trunk-AN destabilizes at 1.5x LR,")
    print("     trunk-RMS stable to 4x). Stability tracks the forward per-token bound, not the")
    print("     backward Jacobian — the unbounded content magnitude is what ReLU² squares into")
    print("     overflow (the ReLU control, run_b_trunk_frontier_relu_d8.sh, tests this).")


if __name__ == "__main__":
    main()
