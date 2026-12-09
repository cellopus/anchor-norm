"""CORE (DCLM in-context-learning) accuracy under post-training W8A8 quantization.

Downstream accuracy of the INT8 models, not only val bpb (`scripts/quant_eval.py`). This runs
`scripts.base_eval.evaluate_core` inside `quantized_linears` for each scheme, so every linear in
every CORE forward is quantized as in the bpb harness. Use the `*_int8` schemes to score on real
int8 kernels. Static per-tensor schemes calibrate their activation ranges on held-out train-split
batches, as quant_eval does.

Every (model, scheme) cell sees the same examples (`--max-per-task` truncates after the fixed
seed-1337 shuffle), so the comparison is paired. The JSON is rewritten after every cell, so a
partial run keeps what it finished.

    uv run python -m scripts.quant_core_eval --model-tags an-vanilla-d20-s42,an-a1t-d20-s42 \\
        --schemes fp16,w8a8_pertensor_int8,w8a8_pertensor_static_int8,w8a8_pertoken_int8 \\
        --out core_int8_d20_s42.json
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
from anchor_norm.gpt.models import GPT
from anchor_norm.gpt.tokenizer import RustBPETokenizer
from scripts.base_eval import evaluate_core
from scripts.quant_eval import materialize_batches


def main():
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass

    parser = argparse.ArgumentParser(description="CORE under W8A8 quantization")
    parser.add_argument("--model-tags", required=True, help="comma-separated checkpoint tags")
    parser.add_argument("--labels", default="", help="comma-separated labels (default: the tags)")
    parser.add_argument("--step", type=int, default=None, help="step to load (default: latest)")
    parser.add_argument("--schemes", default="fp16,w8a8_pertensor_int8,w8a8_pertensor_static_int8,"
                                             "w8a8_pertoken_int8")
    parser.add_argument("--max-per-task", type=int, default=-1, help="examples per task (-1 = all)")
    parser.add_argument("--calib-steps", type=int, default=16,
                        help="train-split batches the static schemes calibrate on")
    parser.add_argument("--device-batch-size", type=int, default=4, help="calibration batch size")
    parser.add_argument("--device-type", default="", help="cuda|cpu (empty = autodetect)")
    parser.add_argument("--out", required=True, help="output JSON path")
    args = parser.parse_args()

    tags = [t.strip() for t in args.model_tags.split(",") if t.strip()]
    labels = [s.strip() for s in args.labels.split(",") if s.strip()] or tags
    assert len(labels) == len(tags), "--labels must match --model-tags in length"
    schemes = [s.strip() for s in args.schemes.split(",") if s.strip()]
    unknown = [s for s in schemes if s not in SCHEMES]
    if unknown:
        parser.error(f"Unknown schemes: {unknown}. Known: {sorted(SCHEMES)}")

    hw = HardwareConfig.init(args.device_type)
    tokconfig = TokenizerConfig()
    tokenizer = RustBPETokenizer.from_directory(tokconfig)

    payload = {"tags": tags, "labels": labels, "schemes": schemes, "max_per_task": args.max_per_task,
               "calib_steps": args.calib_steps, "static_calib_split": "train", "core": {}}
    calib = None
    for tag, label in zip(tags, labels):
        model, _opt, meta = GPT.load(tag, args.step, hw.device)
        model.eval()
        payload.setdefault("steps", {})[label] = meta["step"]
        payload["core"][label] = {}
        for scheme in schemes:
            cfg = SCHEMES[scheme]
            act_scales = None
            if cfg.needs_act_scales:
                if calib is None:
                    seq_len = meta["model_config"]["seq_len"]
                    calib, _, _ = materialize_batches(
                        ClimbMixDataset, tokenizer, hw.device, args.device_batch_size, seq_len,
                        "train", args.calib_steps * args.device_batch_size * seq_len)
                act_scales = static_act_calibrate(model, calib, len(calib))
            t0 = time.time()
            hw.print0(f"\n[{label}] {scheme}")
            with quantized_linears(cfg, act_scales=act_scales):
                res = evaluate_core(model, tokenizer, hw, max_per_task=args.max_per_task)
            payload["core"][label][scheme] = res
            hw.print0(f"[{label}] {scheme} CORE {res['core_metric']:.4f} ({time.time() - t0:.0f}s)")
            os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    hw.print0("\nCORE metric (Δ vs fp16):")
    for label in labels:
        row = payload["core"][label]
        base = row.get("fp16", {}).get("core_metric")
        parts = []
        for scheme in schemes:
            c = row[scheme]["core_metric"]
            parts.append(f"{scheme} {c:.4f}" + ("" if base is None or scheme == "fp16" else f" ({c - base:+.4f})"))
        hw.print0(f"  {label:<18} " + "  ".join(parts))
    hw.print0(f"\nWrote {args.out}")
    hw.cleanup()


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
