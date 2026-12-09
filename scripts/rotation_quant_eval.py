"""Rotation-based PTQ (QuaRot / SpinQuant style) on RMSNorm vs AnchorNorm checkpoints.

How does AnchorNorm compare with, and combine with, rotation-based quantization? Rotations
remove *channel* outliers: an orthogonal map spreads one channel's spike over all channels.
They cannot remove a *token* outlier, because they preserve each token's norm, so a per-tensor
activation scale still spans the cross-token range (the sink). AnchorNorm removes the token
outlier. This measures both, alone and together.

Both pre-norms here are parameter-free and rotation-equivariant: rms(xQ) = rms(x) per token,
so rmsnorm(xQ) = rmsnorm(x)Q, and the anchor gain rms(x_t)/rms(x_0) is unchanged. A residual
rotation therefore folds into the weights exactly, for both models, with no gain to absorb:

  residual  R [C, C]   wte <- wte R;  w_qkv, w_fc <- R^T W;  w_o, w_proj <- W R;  lm_head <- W R
  heads     Rh [D, D]  V columns of w_qkv <- V_h Rh per head;  w_o rows <- Rh^T rows (attention
                       is linear in V, and QK norm only sees Q and K)
  MLP       Rm [4C,4C] online: the down-projection input h <- h Rm (through the MLP's
                       hidden-activation hook, with `@`, so the quantization hook does not
                       treat it as a linear), w_proj <- Rm^T w_proj

All three are random orthogonal matrices (QR of a Gaussian, seeded); QuaRot uses Hadamard
matrices for speed, which C = 1280 does not admit directly, and SpinQuant starts from random
rotations. The rotated fp16 model is its own reference (bf16 rounding of the folded weights).
The fold assumes a pointwise MLP (w_fc, w_proj), no value norm and no post-norm;
`rotate_model` asserts these.
Same eval protocol as scripts/quant_eval.py; static schemes calibrate on train-split batches.
Needs CUDA (the `*_int8` schemes run real int8 GEMMs).

    uv run python -m scripts.rotation_quant_eval --model-tags an-vanilla-d20-s42,an-a1t-d20-s42 \\
        --labels an-van-d20-s42,an-a1t-d20-s42 --diagnose --out rot.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

from anchor_norm.core.quant import SCHEMES, quantized_linears, static_act_calibrate
from anchor_norm.gpt.configs import HardwareConfig, TokenizerConfig
from anchor_norm.gpt.datasets import ClimbMixDataset
from anchor_norm.gpt.evaluations import evaluate_loss_metrics
from anchor_norm.gpt.models import GPT
from anchor_norm.gpt.tokenizer import RustBPETokenizer
from scripts.quant_eval import materialize_batches

DEFAULT_SCHEMES = ("fp16,w8a8_pertensor,w8a8_pertensor_static_int8,w8a8_pertoken_int8,"
                   "w4a4_pertensor,w4a4_pertoken")


def random_orthogonal(n: int, gen: torch.Generator) -> torch.Tensor:
    q, r = torch.linalg.qr(torch.randn(n, n, generator=gen, dtype=torch.float64))
    return (q * torch.sign(torch.diagonal(r))).float()        # Haar-distributed


@torch.no_grad()
def rotate_model(model, seed: int) -> None:
    """Fold residual, head and MLP rotations into `model` in place (see module docstring)."""
    cfg = model.config
    C, H, D = cfg.dim_embd, cfg.num_heads, cfg.dim_head
    attn, mlp = model.blocks.attns, model.blocks.mlps
    assert not mlp.gated, "the fold is written for the pointwise MLP (w_fc, w_proj), not a gated one"
    assert cfg.v_norm is None and cfg.post_norm is None, (
        "the fold assumes no value norm and no post-norm (the online MLP rotation uses the "
        "MLP's hidden-activation hook)")
    assert cfg.head_out_norm != "rms_learned", (
        "a learned per-dimension head norm does not commute with the head rotation")
    gen = torch.Generator().manual_seed(seed)
    dev = model.wte.weight.device
    R = random_orthogonal(C, gen).to(dev)
    Rh = random_orthogonal(D, gen).to(dev)
    Rm = random_orthogonal(mlp.w_proj.shape[1], gen).to(dev)

    def put(p, value):
        p.copy_(value.to(p.dtype))

    put(model.wte.weight, model.wte.weight.float() @ R)
    put(model.lm_head.weight, model.lm_head.weight.float() @ R)
    for i in range(cfg.num_layers):
        w = R.t() @ attn.w_qkv[i].float()                      # [C, 3C], columns [3][H][D]
        v = w[:, 2 * C:].view(C, H, D)
        w[:, 2 * C:] = torch.einsum("chd,de->che", v, Rh).reshape(C, C)
        put(attn.w_qkv[i], w)
        wo = attn.w_o[i].float().view(H, D, C)                 # rows [H][D]
        wo = torch.einsum("ed,hdc->hec", Rh.t(), wo).reshape(C, C)
        put(attn.w_o[i], wo @ R)
        put(mlp.w_fc[i], R.t() @ mlp.w_fc[i].float())
        put(mlp.w_proj[i], Rm.t() @ mlp.w_proj[i].float() @ R)
    # The MLP reads its hidden-activation hook (`hidden_norm`) from the MLP-side factory; the
    # attention factory (if the model has a separate one) never calls it, so setting it there
    # too is harmless.
    Rm_b = Rm.to(model.wte.weight.dtype)
    for f in (model.norm_factory, model.norm_factory_attn):
        if f is not None:
            f.hidden_norm = lambda h, Rm_b=Rm_b: h @ Rm_b


def main():
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    parser = argparse.ArgumentParser(description="Rotation-based PTQ vs AnchorNorm")
    parser.add_argument("--model-tags", required=True)
    parser.add_argument("--labels", default="")
    parser.add_argument("--schemes", default=DEFAULT_SCHEMES)
    parser.add_argument("--rotation-seed", type=int, default=0)
    parser.add_argument("--device-batch-size", type=int, default=4)
    parser.add_argument("--split-tokens", type=int, default=4 * 524288)
    parser.add_argument("--calib-steps", type=int, default=16)
    parser.add_argument("--diagnose", action="store_true",
                        help="record the max |activation| entering any linear (fp16, both variants)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    tags = [t.strip() for t in args.model_tags.split(",") if t.strip()]
    labels = [s.strip() for s in args.labels.split(",") if s.strip()] or tags
    assert len(labels) == len(tags), "--labels must match --model-tags in length"
    schemes = [s.strip() for s in args.schemes.split(",") if s.strip()]
    if "fp16" not in schemes:
        schemes = ["fp16"] + schemes
    unknown = [s for s in schemes if s not in SCHEMES]
    if unknown:
        parser.error(f"Unknown schemes: {unknown}. Known: {sorted(SCHEMES)}")
    hw = HardwareConfig.init("cuda")
    tokconfig = TokenizerConfig()
    tokenizer = RustBPETokenizer.from_directory(tokconfig)
    token_bytes = RustBPETokenizer.load_token_bytes(tokconfig, device=hw.device)

    payload = {"tags": tags, "labels": labels, "schemes": schemes, "rotation_seed": args.rotation_seed,
               "bpb": {}, "act_amax": {}}
    batches = calib = None
    for tag, label in zip(tags, labels):
        payload["bpb"][label] = {}
        for rotated in (False, True):
            model, _opt, meta = GPT.load(tag, None, hw.device)
            model.eval()
            if batches is None:
                sl = meta["model_config"]["seq_len"]
                batches, steps, ntok = materialize_batches(
                    ClimbMixDataset, tokenizer, hw.device, args.device_batch_size, sl, "val", args.split_tokens)
                calib, _, _ = materialize_batches(
                    ClimbMixDataset, tokenizer, hw.device, args.device_batch_size, sl, "train",
                    args.calib_steps * args.device_batch_size * sl)
                payload["tokens"] = ntok
                hw.print0(f"=== rotation PTQ | {ntok:,} val tokens, {len(calib)} train calibration batches ===")
            if rotated:
                rotate_model(model, args.rotation_seed)
            variant = "rotated" if rotated else "plain"
            res = payload["bpb"][label][variant] = {}
            for scheme in schemes:
                cfg = SCHEMES[scheme]
                act_scales = static_act_calibrate(model, calib, len(calib)) if cfg.needs_act_scales else None
                stats = {"act_amax": 0.0, "n_ops": 0} if (args.diagnose and scheme == "fp16") else None
                t0 = time.time()
                with quantized_linears(cfg, stats=stats, act_scales=act_scales):
                    res[scheme] = evaluate_loss_metrics(model, batches, steps, token_bytes)["bpb"]
                if stats is not None:
                    payload["act_amax"].setdefault(label, {})[variant] = stats["act_amax"]
                d = "" if scheme == "fp16" else f"  Δ {res[scheme] - res['fp16']:+.5f}"
                hw.print0(f"[{label}] {variant:<7} {scheme:<28} bpb {res[scheme]:.6f}{d}  ({time.time() - t0:.0f}s)")
            os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            del model
            torch.cuda.empty_cache()

    hw.print0("\nΔ bpb vs each variant's own fp16:")
    for label in labels:
        for variant in ("plain", "rotated"):
            r = payload["bpb"][label][variant]
            hw.print0(f"  {label:<18} {variant:<7} " + "  ".join(
                f"{s} {r[s] - r['fp16']:+.4f}" for s in schemes if s != "fp16") + f"   (fp16 {r['fp16']:.4f})")
    hw.print0(f"Wrote {args.out}")
    hw.cleanup()


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
