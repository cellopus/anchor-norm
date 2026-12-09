"""Naive INT8: does AnchorNorm quantize better after training?

Eval-only (no training, no model changes). Loads saved checkpoints (by default the
d12 RMSNorm / unbounded pair, run tags `an-vanilla-d12-bs32-s42` and
`an-pan-d12-bs32-s42`, which keep their original short names) and measures val BPB
under a sweep of naive, outlier-unaware post-training-quantization schemes
(symmetric fake-quant of the linears, or real int8 GEMMs for the `*_int8` schemes;
see `anchor_norm/core/quant.py`).

What it tests: the RMSNorm model grows a massive BOS activation (~1900x), so
per-tensor activation quantization degrades it sharply (the outlier inflates the
shared scale and crushes every other token), while an AnchorNorm model, which has
no such outlier, barely moves. The per-tensor vs per-token gap and the RMSNorm vs
AnchorNorm gap are the measures (Figure 5, Table 3).

Every scheme and every model sees the same eval batches (materialized once), so
the comparison is paired token for token. Single GPU; no torchrun needed. The static
per-tensor schemes (`*_static*`) calibrate one activation range per linear site on
`--calib-steps` batches of `--static-calib-split` (default: train, so the range is not
fitted to the evaluated tokens).

Examples:
    uv run python -m scripts.quant_eval
    uv run python -m scripts.quant_eval --schemes all --diagnose
    uv run python -m scripts.quant_eval \
        --model-tags an-vanilla-d12-bs32-s42,an-pan-d12-bs32-s42 --diagnose
    uv run python -m scripts.quant_eval --model-tags an-a1t-d20-s42 --device-batch-size 4
    # deployed INT8 (Table 3): static scales, real int8 kernels
    uv run python -m scripts.quant_eval --model-tags an-vanilla-d20-s42,an-a1t-d20-s42 \
        --diagnose --device-batch-size 4 \
        --schemes fp16,w8a8_pertensor_static,w8a8_pertensor_static_int8,w8a8_pertoken_int8
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

from anchor_norm.gpt.configs import (
    MODEL_DIR,
    HardwareConfig,
    TokenizerConfig,
)
from anchor_norm.core.quant import (DEFAULT_SCHEMES, SCHEMES, awq_calibrate, quantized_linears,
                                    smoothquant_calibrate, static_act_calibrate)
from anchor_norm.gpt.datasets import (
    BestFitPackingLoader,
    ClimbMixDataset,
)
from anchor_norm.gpt.evaluations import evaluate_loss_metrics
from anchor_norm.gpt.models import GPT
from anchor_norm.gpt.tokenizer import RustBPETokenizer

# Dataset → (streaming class, tokenizer dir). Mirrors scripts.base_eval; kept local
# so the import direction stays one-way (base_eval does not import this script).
DATASETS = {
    "climbmix":  (ClimbMixDataset,  None),
}

DEFAULT_TAGS = "an-vanilla-d12-bs32-s42,an-pan-d12-bs32-s42"


def label_for(tag: str) -> str:
    """Column label inferred from a run tag (falls back to the tag).

    The labels follow the tags' original short names: 'vanilla' is RMSNorm, 'pre-AN'
    the anchored pre-norm (`pan`; the unbounded model in these runs) and 'full-AN' the
    anchored pre-norm plus an anchored QK norm. They also name the default output JSON.
    """
    for needle, label in (("vanilla", "vanilla"), ("pan", "pre-AN"), ("full", "full-AN")):
        if needle in tag:
            return label
    return tag


def materialize_batches(dataset_cls, tokenizer, device, batch_size, seq_len, split, split_tokens,
                        packing="bestfit"):
    """Pull a fixed list of eval batches once so every (model, scheme) sees the
    same tokens — a paired comparison. Returns (batches, steps, actual_tokens)."""
    tokens_per_step = batch_size * seq_len
    steps = max(1, split_tokens // tokens_per_step)
    dataset = dataset_cls(tokenizer, split)
    loader = BestFitPackingLoader(
        dataset, batch_size=batch_size, seq_len=seq_len, device=str(device), packing=packing
    )
    it = iter(loader)
    # Clone: the loader yields views into a reused buffer, so accumulating the
    # raw yields would give `steps` aliases of the last batch (i.e. evaluate one
    # batch `steps` times) instead of `steps` distinct ones.
    batches = []
    for _ in range(steps):
        x, y, state = next(it)
        batches.append((x.clone(), y.clone(), state))
    return batches, steps, steps * tokens_per_step


def main():
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass

    parser = argparse.ArgumentParser(description="Post-training quantization eval (val BPB)")
    parser.add_argument("--model-tags", default=DEFAULT_TAGS,
                        help="comma-separated checkpoint tags (default: the d12 RMSNorm / "
                             "unbounded pair)")
    parser.add_argument("--labels", default="",
                        help="comma-separated column labels matching --model-tags "
                             "(default: inferred from each tag)")
    parser.add_argument("--step", type=int, default=None, help="step to load (default: latest)")
    parser.add_argument("--dataset", default="climbmix", choices=sorted(DATASETS),
                        help="BPB corpus + tokenizer")
    parser.add_argument("--split", default="val", choices=("train", "val"))
    parser.add_argument("--packing", default="bestfit", choices=("bestfit", "stream"),
                        help="eval-input packing; must match the packing the model was "
                             "trained with ('stream' for the no-BOS models)")
    parser.add_argument("--schemes", default=",".join(DEFAULT_SCHEMES),
                        help=f"comma-separated scheme names, or 'all'. Known: {sorted(SCHEMES)}")
    parser.add_argument("--device-batch-size", type=int, default=8,
                        help="sequences per forward pass")
    parser.add_argument("--split-tokens", type=int, default=4 * 524288,
                        help="tokens evaluated (rounded down to whole batches); a relative "
                             "comparison needs far fewer than a full BPB eval")
    parser.add_argument("--diagnose", action="store_true",
                        help="also report max |activation| entering any linear per model "
                             "(the magnitude that drives per-tensor degradation)")
    parser.add_argument("--calib-steps", type=int, default=16,
                        help="calibration batches for SmoothQuant / AWQ schemes (*_sq, *_awq; "
                             "taken from the eval batches) and for the static per-tensor schemes "
                             "(*_static*; drawn from --static-calib-split)")
    parser.add_argument("--static-calib-split", default="train", choices=("train", "val"),
                        help="split the static per-tensor schemes (*_static*) calibrate their "
                             "activation ranges on; 'train' keeps the range off the evaluated tokens")
    parser.add_argument("--device-type", default="", help="cuda|cpu (empty = autodetect)")
    parser.add_argument("--out", default="", help="output JSON path (default: under $MODEL_DIR/quant_eval)")
    args = parser.parse_args()

    tags = [t.strip() for t in args.model_tags.split(",") if t.strip()]
    labels = [s.strip() for s in args.labels.split(",") if s.strip()] or [label_for(t) for t in tags]
    assert len(labels) == len(tags), "--labels must match --model-tags in length"

    if args.schemes.strip() == "all":
        scheme_names = list(SCHEMES)
    else:
        scheme_names = [s.strip() for s in args.schemes.split(",") if s.strip()]
    # Always evaluate fp16 first so every Δ has a reference.
    if "fp16" not in scheme_names:
        scheme_names = ["fp16"] + scheme_names
    unknown = [s for s in scheme_names if s not in SCHEMES]
    if unknown:
        parser.error(f"Unknown schemes: {unknown}. Known: {sorted(SCHEMES)}")

    hw = HardwareConfig.init(args.device_type)

    dataset_cls, tok_dir = DATASETS[args.dataset]
    tokconfig = TokenizerConfig(tokenizer_dir=tok_dir)
    tokenizer = RustBPETokenizer.from_directory(tokconfig)
    token_bytes = RustBPETokenizer.load_token_bytes(tokconfig, device=hw.device)

    # results[label][scheme] = bpb ; act_amax[label] = max |activation| (if --diagnose)
    results: dict[str, dict[str, float]] = {}
    act_amax: dict[str, float] = {}
    steps_used = batches = tokens_used = seq_len = None
    static_batches = None
    model_steps: dict[str, int] = {}

    for tag, label in zip(tags, labels):
        model, _opt, meta = GPT.load(tag, args.step, hw.device)
        model.eval()
        sl = meta["model_config"]["seq_len"]
        model_steps[label] = meta["step"]

        if batches is None:
            seq_len = sl
            batches, steps_used, tokens_used = materialize_batches(
                dataset_cls, tokenizer, hw.device,
                args.device_batch_size, seq_len, args.split, args.split_tokens,
                packing=args.packing,
            )
            hw.print0(
                f"=== post-training quantization | dataset={args.dataset} split={args.split} | "
                f"{tokens_used:,} tokens ({steps_used} batches x {args.device_batch_size} x {seq_len}) ==="
            )
        else:
            assert sl == seq_len, (
                f"{tag}: seq_len {sl} != {seq_len}; all tags must share seq_len for a paired comparison"
            )

        hw.print0(f"\n[{label}] {tag} @ step {meta['step']} (pre_norm={meta['model_config']['pre_norm']})")
        results[label] = {}
        for scheme in scheme_names:
            cfg = SCHEMES[scheme]
            stats = {"act_amax": 0.0, "n_ops": 0} if (args.diagnose and scheme == "fp16") else None
            # SmoothQuant (*_sq) and AWQ (*_awq) schemes both need a calibration pass to estimate
            # their per-input-channel scale map; both feed the same quantized_linears(smooth=...)
            # transform (X←X/s, W←s·W). SmoothQuant balances act/weight (W8A8); AWQ protects weights
            # weight-only via the average activation magnitude.
            calib_n = min(args.calib_steps, steps_used)
            # Static per-tensor schemes: one max-calibrated activation range per linear site,
            # from held-out batches materialized once and shared by every model.
            act_scales = None
            if cfg.needs_act_scales:
                if static_batches is None:
                    static_batches, _, n_cal = materialize_batches(
                        dataset_cls, tokenizer, hw.device, args.device_batch_size, seq_len,
                        args.static_calib_split, args.calib_steps * args.device_batch_size * seq_len,
                        packing=args.packing,
                    )
                    hw.print0(f"  (static ranges: {n_cal:,} {args.static_calib_split} tokens)")
                act_scales = static_act_calibrate(model, static_batches, len(static_batches))
            if cfg.smooth:
                smooth = smoothquant_calibrate(model, batches, calib_n, cfg.smooth_alpha)
            elif cfg.awq:
                smooth = awq_calibrate(model, batches, calib_n, cfg.awq_alpha)
            else:
                smooth = None
            t0 = time.time()
            with quantized_linears(cfg, stats=stats, smooth=smooth, act_scales=act_scales):
                metrics = evaluate_loss_metrics(model, batches, steps_used, token_bytes)
            results[label][scheme] = metrics["bpb"]
            if stats is not None:
                act_amax[label] = stats["act_amax"]
            hw.print0(f"  {scheme:<16} bpb {metrics['bpb']:.6f}   ({time.time()-t0:.1f}s)")

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # --- comparison table (rows = schemes, columns = models; Δ vs each fp16) ---
    hw.print0("\n" + "=" * (20 + 20 * len(labels)))
    header = f"{'scheme':<18}" + "".join(f"{lab + ' bpb':>13}{'Δ':>11}" for lab in labels)
    hw.print0(header)
    for scheme in scheme_names:
        row = f"{scheme:<18}"
        for lab in labels:
            bpb = results[lab][scheme]
            base = results[lab]["fp16"]
            delta = "—" if scheme == "fp16" else f"{bpb - base:+.5f}"
            row += f"{bpb:>13.6f}{delta:>11}"
        hw.print0(row)

    if args.diagnose and act_amax:
        hw.print0("\nmax |activation| entering any linear (drives per-tensor scale):")
        for lab in labels:
            hw.print0(f"  {lab:<10} {act_amax.get(lab, float('nan')):.2f}")

    # --- summary: per non-fp16 scheme, the per-model Δ and the spread ratio ---
    hw.print0("\nsummary (Δ vs fp16; ratio = worst/best across models):")
    for scheme in scheme_names:
        if scheme == "fp16":
            continue
        deltas = {lab: results[lab][scheme] - results[lab]["fp16"] for lab in labels}
        parts = "  ".join(f"{lab} {d:+.5f}" for lab, d in deltas.items())
        line = f"  {scheme:<16} {parts}"
        pos = [d for d in deltas.values() if d > 1e-9]
        if len(labels) >= 2 and len(pos) == len(labels):
            ratio = max(deltas.values()) / min(deltas.values())
            line += f"   ({ratio:.1f}x)"
        hw.print0(line)

    # --- persist ---
    out_path = args.out or os.path.join(
        MODEL_DIR, "quant_eval", f"{'_'.join(labels)}.json"
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    payload = {
        "tags": tags,
        "labels": labels,
        "steps": model_steps,
        "dataset": args.dataset,
        "split": args.split,
        "tokens": tokens_used,
        "device_batch_size": args.device_batch_size,
        "schemes": scheme_names,
        "calib_steps": args.calib_steps,
        "static_calib_split": args.static_calib_split,
        "bpb": results,
        "act_amax": act_amax,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    hw.print0(f"\nWrote {out_path}")

    hw.cleanup()
    return results


if __name__ == "__main__":
    main()
    # Force exit as in base_eval: results are printed and the JSON is written by
    # here, so nothing is left to clean up. Guards against a teardown stall in the
    # tokenizer, pyarrow or CUDA.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
