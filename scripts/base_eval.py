# Evaluation-flow structure adapted from nanochat by Andrej Karpathy (MIT license):
#   https://github.com/karpathy/nanochat/blob/master/scripts/base_eval.py
"""
Evaluation for anchor_norm base models, run on one GPU.

Modes (comma-separated via --eval):
  core : DCLM CORE benchmark (ICL accuracy across tasks, centered over the random
         baseline). Reads the extracted eval bundle from `configs.EVAL_DIR`.
         Dataset-agnostic.
  bpb  : tokenizer-independent bits-per-byte on the chosen `--dataset` (its
         train / val splits), via `BestFitPackingLoader`.
  ppl  : canonical perplexity (exp of mean per-token cross-entropy) on the same
         splits. Tokenizer-dependent — only comparable across runs sharing a
         tokenizer. Shares its forward pass with `bpb` when both are requested.

`--dataset` picks the BPB / PPL corpus (and the tokenizer that goes with it):
  climbmix : ClimbMix-400B text (default).

Examples:
    python -m scripts.base_eval --model-tag d12
    python -m scripts.base_eval --model-tag d12 --eval bpb,ppl --device-batch-size=16 --split-tokens=52428800
    python -m scripts.base_eval --model-tag d12 --step 2000 --max-per-task 100
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time

import yaml

from anchor_norm.gpt.configs import (
    EVAL_DIR,
    MODEL_DIR,
    HardwareConfig,
    TokenizerConfig,
)
from anchor_norm.gpt.datasets import (
    BestFitPackingLoader,
    ClimbMixDataset,
)
from anchor_norm.gpt.evaluations import evaluate_loss_metrics, evaluate_task
from anchor_norm.gpt.models import GPT
from anchor_norm.gpt.tokenizer import RustBPETokenizer


# Dataset registry: each entry pairs a streaming dataset class with the
# tokenizer dir its vocab lives in. Mirrors `scripts/base_train.DATASET_REGISTRY`;
# the dict is not shared, to keep the import direction one-way (base_train
# imports from base_eval, not the reverse).
DATASET_REGISTRY = {
    "climbmix":  {"cls": ClimbMixDataset,  "tokenizer_dir": None},
}


# -----------------------------------------------------------------------------
# CORE evaluation

def evaluate_core(model, tokenizer, hw: HardwareConfig, *, max_per_task: int = -1, seed: int = 1337) -> dict:
    """
    Run the CORE benchmark. Returns:
      - `results`: raw per-task accuracy
      - `centered_results`: (acc - 0.01*baseline) / (1 - 0.01*baseline), per task
      - `core_metric`: mean of centered_results across tasks

    `seed` controls per-task data shuffling before `max_per_task` truncation —
    use it to get bootstrap-style variance estimates when subsetting tasks.
    With `max_per_task=-1` the seed has no effect (full data is used).
    """
    config_path = os.path.join(EVAL_DIR, "core.yaml")
    data_base_path = os.path.join(EVAL_DIR, "eval_data")
    eval_meta_data = os.path.join(EVAL_DIR, "eval_meta_data.csv")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    tasks = cfg["icl_tasks"]

    random_baselines: dict[str, float] = {}
    with open(eval_meta_data, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            random_baselines[row["Eval Task"]] = float(row["Random baseline"])

    results: dict[str, float] = {}
    centered_results: dict[str, float] = {}
    for task in tasks:
        t0 = time.time()
        label = task["label"]
        task_meta = {
            "task_type": task["icl_task_type"],
            "num_fewshot": task["num_fewshot"][0],
            "continuation_delimiter": task.get("continuation_delimiter", " "),
        }
        hw.print0(f"Evaluating: {label} ({task_meta['num_fewshot']}-shot, {task_meta['task_type']})... ", end="")

        with open(os.path.join(data_base_path, task["dataset_uri"]), "r", encoding="utf-8") as f:
            data = [json.loads(line.strip()) for line in f]
        rng = random.Random(seed)
        rng.shuffle(data)
        if max_per_task > 0:
            data = data[:max_per_task]

        acc = evaluate_task(model, tokenizer, data, hw.device, task_meta)
        results[label] = acc
        baseline = random_baselines[label]
        centered = (acc - 0.01 * baseline) / (1.0 - 0.01 * baseline)
        centered_results[label] = centered
        hw.print0(f"acc: {acc:.4f} | centered: {centered:.4f} | t: {time.time()-t0:.2f}s")

    core_metric = sum(centered_results.values()) / len(centered_results)
    return {
        "results": results,
        "centered_results": centered_results,
        "core_metric": core_metric,
    }


# -----------------------------------------------------------------------------
# Main

def main():
    # Flush every line as it is produced. Redirected to a file, stdout is
    # block-buffered, which hides CORE's slow per-task progress (full CORE takes
    # about 20 min, and several tasks take 1-3 min each), so a working run would
    # show an empty log.
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass

    parser = argparse.ArgumentParser(description="Base model evaluation (CORE, BPB, PPL)")
    parser.add_argument("--model-tag", required=True, help="checkpoint subdirectory name (e.g. d12)")
    parser.add_argument("--step", type=int, default=None, help="step to load (default: latest)")
    parser.add_argument("--dataset", type=str, default="climbmix",
                        choices=sorted(DATASET_REGISTRY),
                        help="BPB/PPL corpus + tokenizer (ClimbMix text)")
    parser.add_argument("--eval", default="core,bpb,ppl", help="comma-separated: core,bpb,ppl")
    parser.add_argument("--device-batch-size", type=int, default=8,
                        help="sequences per device per forward pass (BPB / PPL)")
    parser.add_argument("--split-tokens", type=int, default=20 * 524288,
                        help="tokens evaluated on each split (train and val) for BPB / PPL, "
                             "rounded down to a multiple of device_batch_size x seq_len")
    parser.add_argument("--max-per-task", type=int, default=-1, help="examples per CORE task (-1 = all)")
    parser.add_argument("--device-type", type=str, default="", help="cuda|cpu (empty = autodetect)")
    args = parser.parse_args()

    eval_modes = {m.strip() for m in args.eval.split(",")}
    valid_modes = {"core", "bpb", "ppl"}
    invalid = eval_modes - valid_modes
    if invalid:
        parser.error(f"Invalid eval modes: {invalid}. Valid: {valid_modes}")

    hw = HardwareConfig.init(args.device_type)

    model, _opt_state, meta = GPT.load(args.model_tag, args.step, hw.device)
    model.eval()
    sequence_len = meta["model_config"]["seq_len"]
    hw.print0(f"Loaded {args.model_tag} @ step {meta['step']} (seq_len={sequence_len})")

    dataset_entry = DATASET_REGISTRY[args.dataset]
    dataset_cls = dataset_entry["cls"]
    tokconfig = TokenizerConfig(tokenizer_dir=dataset_entry["tokenizer_dir"])
    tokenizer = RustBPETokenizer.from_directory(tokconfig)
    hw.print0(f"Dataset: {args.dataset} ({dataset_cls.__name__})")
    hw.print0(f"Tokenizer: {tokconfig.file_path}")
    # token_bytes is needed for BPB. It is loaded for PPL too (even when PPL is
    # requested alone), so both metrics always use the same valid-token mask
    # (zero-byte tokens such as <|bos|> are excluded) and PPL does not depend on
    # whether BPB was requested.
    needs_token_bytes = "bpb" in eval_modes or "ppl" in eval_modes
    token_bytes = (
        RustBPETokenizer.load_token_bytes(tokconfig, device=hw.device)
        if needs_token_bytes else None
    )

    core_results = None
    loss_results: dict[str, dict[str, float]] = {}  # split -> {"bpb": ..., "ppl": ...}

    # --- BPB / PPL (shared forward pass) ---
    if "bpb" in eval_modes or "ppl" in eval_modes:
        metric_label = "/".join(m.upper() for m in ("bpb", "ppl") if m in eval_modes)
        device_batch_size = args.device_batch_size
        tokens_per_step = device_batch_size * sequence_len
        split_tokens = (args.split_tokens // tokens_per_step) * tokens_per_step
        hw.print0(
            f"\n=== {metric_label} (device_batch_size={device_batch_size}, "
            f"split_tokens={split_tokens:,}) ==="
        )
        if split_tokens != args.split_tokens:
            hw.print0(
                f"Adjusted split_tokens to {split_tokens:,} "
                f"(rounded down to multiple of {tokens_per_step:,})"
            )
        steps = split_tokens // tokens_per_step

        for split in ("train", "val"):
            dataset = dataset_cls(tokenizer, split)
            loader = BestFitPackingLoader(
                dataset,
                batch_size=device_batch_size,
                seq_len=sequence_len,
                device=str(hw.device),
            )
            metrics = evaluate_loss_metrics(model, loader, steps, token_bytes)
            loss_results[split] = metrics
            parts = []
            if "bpb" in eval_modes:
                parts.append(f"bpb: {metrics['bpb']:.6f}")
            if "ppl" in eval_modes:
                parts.append(f"ppl: {metrics['ppl']:.4f}")
            parts.append(f"loss: {metrics['loss']:.6f}")
            hw.print0(f"{split} | " + " | ".join(parts))

    # --- CORE ---
    if "core" in eval_modes:
        hw.print0("\n=== CORE ===")
        core_results = evaluate_core(model, tokenizer, hw, max_per_task=args.max_per_task)
        hw.print0(f"CORE metric: {core_results['core_metric']:.4f}")

        # CSV summary
        csv_path = os.path.join(
            MODEL_DIR, "base_eval", f"{args.model_tag}_{meta['step']:06d}.csv"
        )
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            f.write(f"{'Task':<35}, {'Accuracy':<10}, {'Centered':<10}\n")
            for label, acc in core_results["results"].items():
                c = core_results["centered_results"][label]
                f.write(f"{label:<35}, {acc:<10.6f}, {c:<10.6f}\n")
            f.write(f"{'CORE':<35}, {'':<10}, {core_results['core_metric']:<10.6f}\n")
        hw.print0(f"CSV written to: {csv_path}")

    hw.cleanup()
    return core_results, loss_results


if __name__ == "__main__":
    main()
    # Force exit. By the time main() returns, all results are printed and the CSV
    # is closed, so nothing is left to clean up; os._exit guards against a teardown
    # stall in the tokenizer, pyarrow or CUDA. Flush first, since os._exit skips
    # buffer flushes and atexit handlers.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
