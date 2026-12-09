# Training-loop structure adapted from nanochat by Andrej Karpathy (MIT license):
#   https://github.com/karpathy/nanochat/blob/master/scripts/base_train.py
#   (muP/Chinchilla auto-sizing, three-stage LR schedule, Muon momentum warmup,
#    gradient-accumulation prefetch, debiased EMA loss reporting)
"""
Base-model pretraining for anchor_norm (single GPU, or one node with torchrun).

Run as:
    python -m scripts.base_train --depth=12 --device-batch-size=32 --run-name=d12
    OMP_NUM_THREADS=1 torchrun --nproc-per-node=2 -m scripts.base_train --depth=12 --run-name=d12

The normalization flags (--pre-norm, --qk-norm, --anchor-bound, ...) select the variant;
the default is AnchorNorm (--pre-norm anchor, budget A = 1) and --pre-norm rms is the
RMSNorm baseline. The loop follows the nanochat script it is adapted from:

  * muP + Chinchilla auto-sizing: the training horizon is `target_param_data_ratio
    * num_scaling_params`, the batch size scales as `B ∝ D^0.383` (Power Lines)
    from a d12 reference model built on the meta device, and LR / weight decay follow
    the T_epoch framework of https://arxiv.org/abs/2405.13698.
  * Three-stage LR schedule (linear warmup → constant → linear warmdown).
  * Muon momentum warms 0.85 → 0.97, then decays 0.97 → 0.90 during warmdown.
  * The Muon (matrix) weight decay follows a cosine-to-zero schedule; its base value is 0.
    The embedding / head AdamW decay is constant and set by --wd-scale (0 by default).
  * Gradient accumulation with CPU-side prefetch: `next(train_loader)` is called
    after `loss.backward()`, so the CPU tokenizes the next batch while the GPU runs
    the backward pass.
  * The model is always torch.compile'd. --fused-loss moves the softcap + cross-entropy
    into the compiled forward.
  * A step whose loss is non-finite on any rank is skipped on every rank (the schedules
    still advance), and the skips are counted in the log.
  * Debiased EMA training loss; MFU %, tok/s, ETA; wandb is off when --run-name is
    'dummy' (the default).
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import argparse
import gc
import json
import math
import time
from dataclasses import asdict

import torch
import torch.distributed as dist
import torch.nn.functional as F
import wandb

from anchor_norm.gpt.configs import (
    BudgetConfig,
    DummyWandb,
    GPTConfig,
    HardwareConfig,
    OptimizerConfig,
    TokenizerConfig,
)
from anchor_norm.gpt.datasets import (
    BestFitPackingLoader,
    ClimbMixDataset,
)
from anchor_norm.gpt.evaluations import evaluate_loss_metrics
from anchor_norm.gpt.models import GPT
from anchor_norm.core.optimizer import create_optimizer
from anchor_norm.gpt.tokenizer import RustBPETokenizer

from scripts.base_eval import evaluate_core


# Dataset registry: each entry pairs a streaming dataset class with the
# tokenizer dir its vocab lives in.
DATASET_REGISTRY = {
    "climbmix":  {"cls": ClimbMixDataset,  "tokenizer_dir": None},
}


def _format_dataloader_state(state: dict) -> str:
    """Compact one-line string for the dataloader cursor."""
    return (
        f"{state.get('epoch', 1)} "
        f"pq: {state.get('pq_idx', 0)} "
        f"rg: {state.get('rg_idx')}"
    )


# -----------------------------------------------------------------------------
# CLI

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Pretrain an anchor_norm base model")

    # --- Model config ---
    parser.add_argument("--depth", type=int, default=12)
    parser.add_argument("--aspect-ratio", type=int, default=64, help="model_dim = depth * aspect_ratio")
    parser.add_argument("--head-dim", type=int, default=128, help="head_dim = model_dim / num_heads")
    parser.add_argument("--mlp-ratio", type=int, default=4,
                        help="MLP hidden width = dim_embd * mlp_ratio (default 4).")
    parser.add_argument("--mlp-activation", type=str, default="relu2",
                        choices=("relu2", "relu", "gelu", "swiglu", "reglu", "geglu"),
                        help="MLP feed-forward activation. 'relu2' = ReLU² (Primer; the "
                             "default and the main results): degree 2, so it squares the "
                             "per-token magnitude AnchorNorm keeps. 'relu'/'gelu' = degree-1 "
                             "pointwise activations (does the AnchorNorm margin survive a "
                             "standard activation, and does dropping the square remove the "
                             "overflow fragility?). 'swiglu' = the gated MLP, hidden width "
                             "scaled by 2/3 to keep the parameter count about matched. "
                             "'reglu'/'geglu' = the same gated structure with a ReLU / GELU "
                             "gate: reglu is gated and exactly positively homogeneous, geglu "
                             "is gated and not, so relu2, swiglu, reglu and geglu separate "
                             "gating from homogeneity as the source of the margin.")
    parser.add_argument("--fused-loss", action="store_true",
                        help="compute softcap + cross-entropy inside the compiled model (GPT.forward "
                             "targets=), so the fp32 [B*T, V] logits are never kept for backward: "
                             "faster and less memory, same math up to fusion order (the loss "
                             "matches the eager path to ~2e-6). Off = the eager loss. The 0.78B "
                             "(d24) runs used it.")
    parser.add_argument("--matmul-precision", type=str, default="highest",
                        choices=["highest", "high", "medium"],
                        help="torch.set_float32_matmul_precision for the remaining fp32 "
                             "matmuls (the model computes in bf16). Default 'highest' (full "
                             "fp32); 'high' enables TF32.")

    # --- pre-sublayer normalization: the variable the study compares ---
    parser.add_argument("--pre-norm", type=str, default="anchor",
                        choices=("none", "rms", "anchor", "learned_scalar", "anchor_detached"),
                        help="pre-attention / pre-MLP normalization, the variable under "
                             "study. 'rms' = per-token RMSNorm (the baseline); 'anchor' = "
                             "AnchorNorm (divide every token by the first (anchor) token's RMS, "
                             "so each token's magnitude relative to the anchor reaches the "
                             "sublayer; strictly causal, parameter-free; bounded by "
                             "--anchor-bound); 'none' = no pre-norm (the sublayer reads the raw "
                             "residual stream), which with --trunk-norm gives a Post-LN block "
                             "(norm only after the residual add). Controls: 'learned_scalar' = "
                             "RMS pre-norm followed by a learned per-layer divisor exp(c_log) "
                             "(prices magnitude with a free scalar that is not tied to the "
                             "anchor; adds 2·num_layers scalars); 'anchor_detached' = AnchorNorm "
                             "with the divisor stop-gradiented (the divisor is still recomputed "
                             "every forward but passes no gradient; parameter-free; respects "
                             "--anchor-bound). The two controls apply to both sublayers and need "
                             "--pre-norm-attn/--pre-norm-mlp left at 'inherit'. Default 'anchor'.")
    parser.add_argument("--post-norm", type=str, default="none",
                        choices=("none", "rms", "anchor"),
                        help="residual-branch post-norm, applied to the sublayer output inside "
                             "the residual (default 'none' = plain Pre-LN). 'rms' = an RMS "
                             "post-norm on each branch (sandwich, with an RMS pre-norm); "
                             "'anchor' = the anchor as the branch post-norm.")
    parser.add_argument("--trunk-norm", type=str, default="none",
                        choices=("none", "rms", "anchor"),
                        help="residual-trunk norm, applied to the residual stream after each "
                             "add (default 'none' = Pre-LN). Setting it turns the block into "
                             "Post-LN: 'rms' = classic Post-LN, 'anchor' = the anchor as the "
                             "trunk norm. Not normally combined with --post-norm. "
                             "--trunk-norm-mid/--trunk-norm-egress override it per add.")
    parser.add_argument("--qk-norm", type=str, default="rms",
                        choices=("none", "rms", "anchor"),
                        help="QK normalization over the head-dim axis. 'none' = no QK norm "
                             "(raw Q/K into SDPA); 'rms' = the standard RMS QK norm (default, "
                             "used by every model in the main comparison); 'anchor' = an "
                             "anchored QK norm (each head's Q/K divided by the anchor token's "
                             "per-head RMS; respects --anchor-bound). --pre-norm anchor "
                             "--qk-norm anchor anchors both.")
    parser.add_argument("--pre-norm-attn", type=str, default="inherit",
                        choices=("inherit", "rms", "anchor"),
                        help="per-sublayer override: pre-norm for the attention sublayer "
                             "only. 'inherit' (default) = use --pre-norm. With --pre-norm-mlp "
                             "it splits AnchorNorm by sublayer: attention-only (--pre-norm-attn "
                             "anchor --pre-norm-mlp rms) vs MLP-only (the reverse).")
    parser.add_argument("--pre-norm-mlp", type=str, default="inherit",
                        choices=("inherit", "rms", "anchor"),
                        help="per-sublayer override: pre-norm for the MLP sublayer only. "
                             "'inherit' (default) = use --pre-norm. See --pre-norm-attn.")
    # --- the remaining normalization sites ---
    parser.add_argument("--v-norm", type=str, default="none",
                        choices=("none", "rms", "anchor"),
                        help="attention value norm, applied to V over the head-dim axis "
                             "before SDPA. 'none' (default) = raw V. 'anchor' respects "
                             "--anchor-bound. Comparing 'anchor' with 'rms' tests anchoring on "
                             "the value path, where attention mixes tokens, against the score "
                             "path (--qk-norm anchor).")
    parser.add_argument("--trunk-norm-mid", type=str, default="inherit",
                        choices=("inherit", "none", "rms", "anchor"),
                        help="trunk norm after the attention add (between the two sublayers). "
                             "'inherit' (default) = use --trunk-norm. With --trunk-norm-egress "
                             "it places a trunk norm after one residual add only.")
    parser.add_argument("--trunk-norm-egress", type=str, default="inherit",
                        choices=("inherit", "none", "rms", "anchor"),
                        help="trunk norm after the MLP add (block exit). 'inherit' "
                             "(default) = use --trunk-norm.")
    parser.add_argument("--anchor-index", type=int, default=0,
                        help="anchor position for the anchored norms. 0 (default) = <|bos|>, the "
                             "only strictly causal choice. k>0 is a diagnostic that anchors on a "
                             "content token; it leaks token k's magnitude into the positions "
                             "before k, so it is not deployable.")
    parser.add_argument("--anchor-bound", type=float, default=1.0,
                        help="budget A (nats) bounding the anchored gain "
                             "g_t = rms(x_t)/rms(x_0). Default 1.0 (with the tanh form, g in "
                             "[1/e, e]): AnchorNorm. inf = the unbounded form x_t / rms(x_0) "
                             "with any --anchor-bound-form; A -> 0 approaches RMSNorm. Applies "
                             "to every anchored site.")
    parser.add_argument("--anchor-bound-form", type=str, default="tanh",
                        choices=["clip", "onesided", "tanh"],
                        help="companding form of the bounded gain: tanh (default; smooth "
                             "exp(A*tanh(log g / A))), clip (symmetric hard bound "
                             "[e^-A, e^A]), onesided (upper cap min(g, e^A)). See --anchor-bound.")
    parser.add_argument("--head-out-norm", type=str, default="none",
                        choices=("none", "rms", "rms_learned"),
                        help="head-wise RMSNorm on the value aggregate (Li et al., "
                             "arXiv:2605.06611): normalize each head's SDPA output over the "
                             "head-dim axis before the output projection. It sits between "
                             "--v-norm (before aggregation) and --post-norm (after w_o). 'rms' "
                             "is parameter-free; 'rms_learned' adds the paper's learnable "
                             "per-dim scale shared across heads.")
    parser.add_argument("--anchor-ref", type=str, default="bos",
                        choices=["bos", "mean", "median", "prefix"],
                        help="the reference magnitude g_t divides by. 'bos' (default) = the "
                             "anchor token's RMS (strictly causal). 'mean'/'median' = mean / "
                             "median of the per-token RMS over the whole sequence (sees future "
                             "tokens, so a diagnostic, like --anchor-index>0). 'prefix' = causal "
                             "running mean of the per-token RMS. Residual sites only; an "
                             "anchored QK or V norm always uses the anchor token.")

    # --- Dataset / tokenizer / context length ---
    parser.add_argument("--dataset", type=str, default="climbmix",
                        choices=sorted(DATASET_REGISTRY),
                        help="pretraining corpus (ClimbMix text)")
    parser.add_argument("--packing", type=str, default="bestfit", choices=("bestfit", "stream"),
                        help="sequence packing: 'bestfit' (default; BOS-aligned, every row starts "
                             "with BOS) or 'stream' (contiguous chunks, so position 0 holds "
                             "arbitrary content — decouples the position from the BOS token)")
    parser.add_argument("--vocab-size-kb", type=int, default=32, help="vocab_size = vocab_size_kb * 1024")
    parser.add_argument("--seq-len", type=int, default=2048,
                        help="training sequence length T (also threaded into BudgetConfig.target_seq_len "
                             "so Chinchilla grad-accum bookkeeping stays consistent)")
    parser.add_argument("--base-rope", type=float, default=100000.0,
                        help="RoPE base frequency (default 100000); smaller values rotate Q/K phases "
                             "faster across positions, larger values keep more channels coherent at "
                             "long distance. Threads into GPTConfig.base_rope and the RoPECache buffers.")

    # --- Horizon and throughput ---
    parser.add_argument("--target-param-data-ratio", type=float, default=12.0,
                        help="training tokens per scaling parameter (default 12); sets the "
                             "horizon unless --num-iterations is given")
    parser.add_argument("--num-iterations", type=int, default=-1,
                        help="explicit target_steps override: fixes the optimizer step count "
                             "regardless of --target-param-data-ratio (which would otherwise "
                             "set the horizon from num_scaling_params). Use it to give variants "
                             "with slightly different parameter counts the same number of steps. "
                             "-1 = let Chinchilla scaling set the step count.")
    parser.add_argument("--device-batch-size", type=int, default=32, help="sequences per device per forward/backward")
    parser.add_argument("--seed", type=int, default=42,
                        help="seed for weight init (torch.manual_seed before init_weights). "
                             "42 (default) is the seed of every single-seed run. The data stream "
                             "is deterministic, so the seed varies only the weight init; the "
                             "seed-to-seed spread is the noise floor of the comparisons.")
    parser.add_argument("--muon-momentum-warmup-steps", type=int, default=None,
                        help="override OptimizerConfig.muon_momentum_warmup_steps "
                             "(default 400). Clamped to end before warmdown_start when the run "
                             "is too short for it.")
    parser.add_argument("--lr-mult", type=float, default=1.0,
                        help="extra multiplier on all learning rates, folded into lr_scale "
                             "(the embedding / unembedding / matrix LRs scale together). 1.0 "
                             "(default) = the Chinchilla-derived LR. Used for the learning-rate "
                             "sweeps.")
    parser.add_argument("--wd-scale", type=float, default=0.0,
                        help="weight-decay scale on the embedding and unembedding AdamW decay "
                             "(matrix weight decay is 0). 0 (default) = no decay. This matches "
                             "the reported runs, whose embedding / head decay rounded away in "
                             "the bf16 parameters and so had no effect. A positive value turns "
                             "decay on at that scale (1 = the recipe's nominal decay). -1 = the "
                             "derived scale (lr_scale over the parameter ratio to the d12 "
                             "reference at the run's aspect ratio).")

    # --- Checkpointing / I/O ---
    parser.add_argument("--resume-from-step", type=int, default=-1,
                        help="continue the run (its --model-tag, else --run-name) from this "
                             "step's checkpoint (0 = latest). Architecture flags are ignored and "
                             "taken from the checkpoint; the world size must match.")
    parser.add_argument("--save-every", type=int, default=-1, help="save every N steps (-1 = only at end)")
    parser.add_argument("--save-steps", type=str, default="",
                        help="comma-separated steps to checkpoint at, in addition to "
                             "--save-every. A log-spaced grid gives constant relative "
                             "resolution: the sink forms early, so a fixed stride spends most "
                             "checkpoints on the plateau and under-resolves the rise.")
    parser.add_argument("--model-tag", type=str, default=None, help="override checkpoint subdir (default: run name)")

    # --- Logging / runtime ---
    parser.add_argument("--wandb-project", type=str, default="anchor-norm", help="wandb project name")
    parser.add_argument("--run-name", type=str, default="dummy",
                        help="wandb run name and default checkpoint tag ('dummy', the default, disables wandb)")

    # --- Training-loop eval cadence ---
    parser.add_argument("--eval-every", type=int, default=200, help="val bpb every N steps (<=0 = never, except at last step)")
    parser.add_argument("--eval-steps", type=int, default=20,
                        help="val batches per rank for each val bpb eval (each batch is "
                             "device_batch_size x seq_len tokens)")
    parser.add_argument("--core-metric-every", type=int, default=-1, help="CORE metric every N steps (<=0 = never, except at last step)")
    parser.add_argument("--core-metric-max-per-task", type=int, default=500)
    return parser


# -----------------------------------------------------------------------------
# Main

def main():
    args = build_parser().parse_args()
    
    # --- hardware initialization ---
    hw = HardwareConfig.init()
    device = hw.device  # short alias: used dozens of times below
    synchronize = torch.cuda.synchronize if hw.device_type == "cuda" else lambda: None
    get_max_memory = torch.cuda.max_memory_allocated if hw.device_type == "cuda" else (lambda: 0)
    if hw.device_type == "cuda":
        hw.print0(f"GPU: {hw.gpu_name} | Peak FLOPS (bf16): {hw.peak_flops:.2e}")

    # --- fp32 matmul precision (--matmul-precision); the model itself computes in bf16 ---
    torch.set_float32_matmul_precision(args.matmul_precision)

    # --- dataset + tokenizer config ---
    dataset_entry = DATASET_REGISTRY[args.dataset]
    dataset_cls = dataset_entry["cls"]
    tok_config = TokenizerConfig(
        vocab_size=args.vocab_size_kb * 1024,
        tokenizer_dir=dataset_entry["tokenizer_dir"],
    )
    tokenizer = RustBPETokenizer.from_directory(tok_config)
    token_bytes = RustBPETokenizer.load_token_bytes(tok_config, device=device)
    vocab_size = tokenizer.get_vocab_size()     # short alias: used dozens of times below
    hw.print0(f"Dataset: {args.dataset} ({dataset_cls.__name__})")
    hw.print0(f"Tokenizer: {tok_config.file_path}")
    hw.print0(f"Vocab size: {vocab_size:,}")
    
    model_tag = args.model_tag if args.model_tag is not None else args.run_name

    # Modes:
    #   fresh       — random init, fresh optimizer, fresh schedule.
    #   resume      — same run continued: model + optimizer + loop state + dataloader.
    #                 Architecture flags ignored; taken from the checkpoint.
    resume_mode = args.resume_from_step >= 0
    loaded_meta: dict | None = None
    loaded_opt_state: dict | None = None

    if resume_mode:
        load_tag = model_tag
        load_step = args.resume_from_step if args.resume_from_step > 0 else None
        hw.print0(f"Loading checkpoint: tag={load_tag!r}, step={load_step}")
        model, loaded_opt_state, loaded_meta = GPT.load(load_tag, load_step, device, rank=hw.rank)
        model_config = model.config  # architecture is dictated by the checkpoint
        # A multi-GPU checkpoint holds one optimizer shard and one loader cursor per rank.
        ckpt_world_size = loaded_meta.get("world_size", 1)
        assert ckpt_world_size == hw.world_size, (
            f"checkpoint was written at world size {ckpt_world_size}; resume needs the same, "
            f"not {hw.world_size}"
        )
        hw.print0(f"Loaded {load_tag} @ step {loaded_meta['step']}")
    else:
        # Map the CLI norm choices onto the GPTConfig string vocabulary.
        _NORM_ARG_TO_CFG = {
            "rms": "RMS",
            "anchor": "ANCHOR",
            "none": None,
            # the two controls, valid for --pre-norm only (the other norm flags' argparse
            # `choices` exclude them, so they cannot reach post/trunk/qk/v).
            "learned_scalar": "LEARNED_SCALAR",
            "anchor_detached": "ANCHOR_DETACHED",
        }
        # Per-sublayer pre-norm: "inherit" maps to the "INHERIT" sentinel
        # (fall back to pre_norm in the model), else RMS/ANCHOR.
        _PRE_SITE_ARG_TO_CFG = {"inherit": "INHERIT", "rms": "RMS", "anchor": "ANCHOR"}
        # per-sublayer post / per-add trunk override: like above but also allows
        # "none" (the default post/trunk geometry is None = identity).
        _SITE_ARG_TO_CFG = {"inherit": "INHERIT", "none": None, "rms": "RMS", "anchor": "ANCHOR"}
        model_config = GPTConfig(
            vocab_size=vocab_size,
            num_layers=args.depth,
            dim_embd=args.depth * args.aspect_ratio,
            dim_head=args.head_dim,
            mlp_ratio=args.mlp_ratio,
            seq_len=args.seq_len,
            base_rope=args.base_rope,
            pre_norm=_NORM_ARG_TO_CFG[args.pre_norm],
            pre_norm_attn=_PRE_SITE_ARG_TO_CFG[args.pre_norm_attn],
            pre_norm_mlp=_PRE_SITE_ARG_TO_CFG[args.pre_norm_mlp],
            post_norm=_NORM_ARG_TO_CFG[args.post_norm],
            trunk_norm=_NORM_ARG_TO_CFG[args.trunk_norm],
            trunk_norm_mid=_SITE_ARG_TO_CFG[args.trunk_norm_mid],
            trunk_norm_egress=_SITE_ARG_TO_CFG[args.trunk_norm_egress],
            qk_norm=_NORM_ARG_TO_CFG[args.qk_norm],
            v_norm=_NORM_ARG_TO_CFG[args.v_norm],
            anchor_index=args.anchor_index,
            anchor_bound=args.anchor_bound,
            anchor_bound_form=args.anchor_bound_form,
            anchor_ref=args.anchor_ref,
            head_out_norm=args.head_out_norm,
            mlp_activation=args.mlp_activation,
        )
        with torch.device("meta"):
            model = GPT(model_config)
        # Seed before init_weights so every DDP rank starts with identical weights.
        model.to_empty(device=device)
        torch.manual_seed(args.seed)
        model.init_weights()
        model.to(torch.bfloat16)
    
    # Stacked weights mean Dynamo legitimately specializes GPTBlocks.forward once
    # per layer_idx; default cache_size_limit=8 fills at d8. 64 covers up to d30+.
    # dynamic=True uses symbolic shapes so shape variation (e.g. varying T across
    # eval / train call sites) doesn't trigger per-shape recompiles.
    torch._dynamo.config.cache_size_limit = 64
    model = torch.compile(model, dynamic=True)

    save_steps = {int(s) for s in args.save_steps.split(",") if s.strip()}
    if save_steps:
        hw.print0(f"[checkpoint] explicit grid: {len(save_steps)} steps "
                  f"({min(save_steps)}..{max(save_steps)})")

    hw.print0(f"Model config:\n{json.dumps(asdict(model_config), indent=2)}")
    
    hw.print0("Parameter counts:")
    for key, value in model.num_parameters().items():
        hw.print0(f"  {key:<24s}: {value:,}")


    # --- budget config ---
    # Derive aspect_ratio from the model itself so a resumed run uses the
    # checkpoint's actual shape rather than whatever was passed on the CLI.
    aspect_ratio = model_config.dim_embd // model_config.num_layers
    budget_config = BudgetConfig(
        device_batch_size=args.device_batch_size,
        device_world_size=hw.world_size,
        num_ref_params=GPT(GPTConfig.ref_config(aspect_ratio)).num_scaling_params(),
        num_scaling_params=model.num_scaling_params(),
        target_param_data_ratio=args.target_param_data_ratio,
        target_seq_len=model_config.seq_len,
    )
    # Step lock: override target_steps after Chinchilla resolves it, so variants with
    # slightly different parameter counts train for the same number of optimizer steps.
    if args.num_iterations > 0:
        budget_config.target_steps = args.num_iterations
        budget_config.target_tokens = budget_config.target_steps * budget_config.num_scaling_tokens_per_step
        budget_config.target_flops = budget_config.target_tokens * budget_config.num_scaling_params * 6.0
        budget_config.num_iters = budget_config.num_iters_per_step * budget_config.target_steps
        hw.print0(
            f"--num-iterations override: target_steps={budget_config.target_steps:,} "
            f"(Chinchilla-derived value replaced)"
        )

    if args.wd_scale >= 0:
        budget_config.wd_scale = args.wd_scale
        hw.print0(f"--wd-scale: wd_scale={budget_config.wd_scale:.4f} (derived value replaced"
                  f"{'; no decay' if args.wd_scale == 0 else ''})")

    hw.print0(f"Budget config:\n{json.dumps(asdict(budget_config), indent=2)}")


    # --- optimizer ---
    optimizer_kwargs = dict(
        lr_scale=budget_config.lr_scale * args.lr_mult,
        wd_scale=budget_config.wd_scale,
    )
    if args.lr_mult != 1.0:
        hw.print0(f"--lr-mult {args.lr_mult}: LR presets scaled by {args.lr_mult}× "
                  f"(effective lr_scale={budget_config.lr_scale * args.lr_mult:.4f})")
    if args.muon_momentum_warmup_steps is not None:
        optimizer_kwargs["muon_momentum_warmup_steps"] = args.muon_momentum_warmup_steps
    optimizer_config = OptimizerConfig(**optimizer_kwargs)
    optimizer = create_optimizer(model, optimizer_config, distributed=hw.ddp)
    hw.print0(f"Optimizer config:\n{json.dumps(asdict(optimizer_config), indent=2)}")

    # A resumed run restores the optimizer state saved with the checkpoint.
    if resume_mode and loaded_opt_state is not None:
        optimizer.load_state_dict(loaded_opt_state)
        hw.print0("Loaded optimizer state from checkpoint")


    # --- wandb ---
    user_config = {
        "model": asdict(model_config),
        "budget": asdict(budget_config),
        "optimizer": asdict(optimizer_config),
    }
    use_dummy_wandb = args.run_name == "dummy" or not hw.is_master
    wandb_run = DummyWandb() if use_dummy_wandb else wandb.init(
        project=args.wandb_project, name=args.run_name, config=user_config,
    )

    # x-axis: consumed tokens in millions ("Mtok"), not raw optimizer step. One step
    # consumes `num_scaling_tokens_per_step` tokens, so this normalizes the horizon
    # across model scale / device-batch-size / world-size — runs become comparable
    # token-for-token instead of step-for-step. All metrics chart against it.
    wandb_run.define_metric("mtokens")
    wandb_run.define_metric("*", step_metric="mtokens")


    # --- dataloaders ---
    # DDP sharding: each rank consumes a disjoint stride of parquet row-groups.
    train_dataset = dataset_cls(
        tokenizer, "train", start=hw.rank, step=hw.world_size,
    )
    # Resume: rewind the dataset stream to where the checkpoint was taken. A multi-GPU
    # checkpoint stores one cursor per rank, a single-GPU checkpoint stores one.
    if resume_mode and loaded_meta is not None and "dataloader_state_dicts" in loaded_meta:
        train_dataset.load_state_dict(loaded_meta["dataloader_state_dicts"][hw.rank])
        hw.print0(f"Restored dataloader states: {loaded_meta['dataloader_state_dicts']}")
    elif resume_mode and loaded_meta is not None and "dataloader_state_dict" in loaded_meta:
        train_dataset.load_state_dict(loaded_meta["dataloader_state_dict"])
        hw.print0(f"Restored dataloader state: {loaded_meta['dataloader_state_dict']}")
    train_loader = iter(BestFitPackingLoader(
        train_dataset,
        batch_size=budget_config.device_batch_size,
        seq_len=model_config.seq_len,
        device=str(device),
        packing=args.packing,
    ))

    def create_val_loader():
        # get the val dataset per request
        val_dataset = dataset_cls(
            tokenizer, "val", start=hw.rank, step=hw.world_size,
        )
        return iter(BestFitPackingLoader(
            val_dataset,
            batch_size=budget_config.device_batch_size,
            seq_len=model_config.seq_len,
            device=str(device),
            packing=args.packing,
        ))

    x, y, dataloader_state_dict = next(train_loader)  # kick off the first batch


    # --- scheduler configuration ---
    # One step = one optimizer step = several micro-batches per device (gradient accumulation).
    num_steps = budget_config.target_steps  
    
    warmup_steps = optimizer_config.warmup_steps
    mom_warmup = optimizer_config.muon_momentum_warmup_steps
    final_lr_frac = optimizer_config.final_lr_frac
    warmdown_steps = round(optimizer_config.warmdown_ratio * num_steps)
    warmdown_start = num_steps - warmdown_steps
    # The Muon momentum warmup must finish before warmdown begins. The configured
    # value (OptimizerConfig.muon_momentum_warmup_steps / --muon-momentum-warmup-steps,
    # default 400) can exceed warmdown_start on short horizons. It is clamped to fit
    # rather than asserted, so any --num-iterations works; it is reduced only when it
    # cannot fit.
    mom_warmup_max = max(1, warmdown_start - 1)
    if mom_warmup > mom_warmup_max:
        hw.print0(
            f"WARNING: muon_momentum_warmup_steps ({mom_warmup}) does not fit before "
            f"warmdown_start ({warmdown_start}); clamping to {mom_warmup_max} for this "
            f"{num_steps}-step run."
        )
        mom_warmup = mom_warmup_max


    def lr_multiplier(step: int) -> float:
        """Linear warmup → constant 1.0 → linear warmdown to `final_lr_frac`."""
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        if step <= warmdown_start:
            return 1.0
        progress = (num_steps - step) / warmdown_steps
        return progress * 1.0 + (1 - progress) * final_lr_frac

    def muon_momentum(step: int) -> float:
        """0.85 -> 0.97 over first `muon_momentum_warmup_steps`, then 0.97 -> 0.90 during warmdown."""
        if step < mom_warmup:
            f = step / mom_warmup
            return (1 - f) * 0.85 + f * 0.97
        if step >= warmdown_start:
            progress = (step - warmdown_start) / warmdown_steps
            return 0.97 * (1 - progress) + 0.90 * progress
        return 0.97

    def wd_multiplier(step: int) -> float:
        """Cosine decay to zero over training."""
        return 0.5 * (1 + math.cos(math.pi * step / num_steps))

    # --- grad-accum bookkeeping ---
    num_iters_per_step = budget_config.num_iters_per_step
    num_tokens_per_step = budget_config.num_scaling_tokens_per_step
    num_flops_per_token = model.estimate_flops()

    # --- loop state ---
    step = 0
    val_bpb: float | None = None
    min_val_bpb = float("inf")
    smooth_train_loss = 0.0
    total_training_time = 0.0
    num_skipped_steps = 0   # optimizer steps dropped by the non-finite guard

    if resume_mode and loaded_meta is not None:
        step = int(loaded_meta.get("step", 0))
        val_bpb = loaded_meta.get("val_bpb")
        loop_state = loaded_meta.get("loop_state", {}) or {}
        min_val_bpb = loop_state.get("min_val_bpb", min_val_bpb)
        smooth_train_loss = loop_state.get("smooth_train_loss", smooth_train_loss)
        total_training_time = loop_state.get("total_training_time", total_training_time)
        num_skipped_steps = loop_state.get("num_skipped_steps", num_skipped_steps)
        hw.print0(
            f"Resuming at step {step}/{num_steps} "
            f"(min_val_bpb={min_val_bpb:.4f}, time={total_training_time/60:.1f}m)"
        )
        if step >= num_steps:
            hw.print0(
                f"Run is already complete at step {step}/{num_steps}; exiting without re-saving."
            )
            wandb_run.finish()
            hw.cleanup()
            return

    results: dict = {}
    mfu = 0.0
    first_iter = True

    # --- training loop ---
    while True:
        last_step = step == num_steps
        
        flops_so_far = num_flops_per_token * num_tokens_per_step * step

        # periodic val loss metrics (BPB + canonical PPL share one forward pass)
        if last_step or (args.eval_every > 0 and step % args.eval_every == 0 and step > 0):
            model.eval()
            val_loader = create_val_loader()
            val_metrics = evaluate_loss_metrics(model, val_loader, args.eval_steps, token_bytes)
            val_bpb = val_metrics["bpb"]
            val_ppl = val_metrics["ppl"]
            hw.print0(
                f"Step {step:05d} | val bpb: {val_bpb:.6f} | val ppl: {val_ppl:.4f} | "
                f"val loss: {val_metrics['loss']:.6f}"
            )
            min_val_bpb = min(min_val_bpb, val_bpb)
            wandb_run.log({
                "mtokens": num_tokens_per_step * step / 1e6,
                "step": step,
                "total_training_flops": flops_so_far,
                "total_training_time": total_training_time,
                "val/bpb": val_bpb,
                "val/ppl": val_ppl,
                "val/loss": val_metrics["loss"],
            })
            model.train()

        # periodic CORE metric
        if last_step or (args.core_metric_every > 0 and step % args.core_metric_every == 0 and step > 0):
            model.eval()
            results = evaluate_core(
                model, tokenizer, hw, max_per_task=args.core_metric_max_per_task,
            )
            hw.print0(f"Step {step:05d} | CORE metric: {results['core_metric']:.4f}")
            wandb_run.log({
                "mtokens": num_tokens_per_step * step / 1e6,
                "step": step,
                "total_training_flops": flops_so_far,
                "core_metric": results["core_metric"],
                "centered_results": results["centered_results"],
            })
            model.train()

        # save checkpoint: at the end of the run, every save_every steps, or on the
        # explicit --save-steps grid
        if (last_step
                or (args.save_every > 0 and step % args.save_every == 0 and step > 0)
                or step in save_steps):
            ckpt_meta = {
                "step": step,
                "dataset": args.dataset,
                "val_bpb": val_bpb,
                "user_config": user_config,
                "dataloader_state_dict": dataloader_state_dict,
                "loop_state": {
                    "min_val_bpb": min_val_bpb,
                    "smooth_train_loss": smooth_train_loss,
                    "total_training_time": total_training_time,
                    "num_skipped_steps": num_skipped_steps,
                },
            }
            if hw.world_size > 1:
                # Every rank streams its own stride of row-groups, so resume needs each cursor.
                states = [None] * hw.world_size
                dist.all_gather_object(states, dataloader_state_dict)
                ckpt_meta["dataloader_state_dicts"] = states
            model.save(model_tag, step, optimizer.state_dict(), ckpt_meta,
                       rank=hw.rank, world_size=hw.world_size)

        if last_step:
            break

        # --- one optimization step (with grad accumulation + prefetch) ---
        synchronize()
        t0 = time.time()
        nonfinite = torch.zeros((), device=device)   # >0 if any micro-batch loss is non-finite
        for _ in range(num_iters_per_step):
            if args.fused_loss:
                loss = model(x, targets=y)
            else:
                logits = model(x)
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), ignore_index=-1, reduction="mean")
            train_loss = loss.detach()   # for logging
            nonfinite += (~torch.isfinite(train_loss)).to(nonfinite.dtype)
            (loss / num_iters_per_step).backward()
            # Prefetch next batch while the backward pass is still in flight on GPU.
            x, y, dataloader_state_dict = next(train_loader)

        # apply per-step hyperparameter schedules to all groups
        lrm = lr_multiplier(step)
        mom = muon_momentum(step)
        wdm = wd_multiplier(step)
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * lrm
            if group.get("kind") == "muon":
                group["momentum"] = mom
                group["weight_decay"] = wdm * optimizer_config.matrix_weight_decay

        # Non-finite guard. A single overflow/NaN micro-batch (e.g. an AnchorNorm
        # magnitude spike amplified by the ReLU² MLP squaring) must not be applied:
        # NaN gradients would poison every weight via optimizer.step() and the run
        # never recovers. Detect on the raw loss and agree across ranks — all must
        # skip or all must step, or DistMuonAdamW's collectives desync/deadlock —
        # then drop just the corrupt update. The LR/momentum/wd schedules already
        # advanced, so the training horizon is unchanged; only this step's weight
        # update is discarded and training continues from the last good weights.
        if hw.world_size > 1:
            dist.all_reduce(nonfinite, op=dist.ReduceOp.MAX)
        skip_update = nonfinite.item() > 0
        if skip_update:
            optimizer.zero_grad(set_to_none=True)
            num_skipped_steps += 1
        else:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        train_loss_f = train_loss.item()  # CPU-GPU sync
        synchronize()
        dt = time.time() - t0

        # --- logging ---
        ema_beta = 0.9
        # Only fold finite, applied steps into the EMA so one bad batch can't
        # corrupt the smoothed loss; on a skip the displayed loss holds flat.
        if not skip_update and math.isfinite(train_loss_f):
            smooth_train_loss = ema_beta * smooth_train_loss + (1 - ema_beta) * train_loss_f
        debiased = smooth_train_loss / (1 - ema_beta ** (step + 1))
        pct = 100 * step / num_steps
        tok_per_sec = int(num_tokens_per_step / dt)
        flops_per_sec = num_flops_per_token * num_tokens_per_step / dt
        mfu = 100 * flops_per_sec / (hw.peak_flops * hw.world_size)
        if step > 10:
            total_training_time += dt

        steps_done = step - 10
        if steps_done > 0:
            eta_s = (num_steps - step) * (total_training_time / steps_done)
            eta_str = f" | eta: {eta_s / 60:.1f}m"
        else:
            eta_str = ""
        epoch = _format_dataloader_state(dataloader_state_dict)
        skip_str = f" | SKIP(non-finite) skipped={num_skipped_steps}" if skip_update else ""
        hw.print0(
            f"step {step:05d}/{num_steps:05d} ({pct:.2f}%) | "
            f"loss: {debiased:.6f} | lrm: {lrm:.2f} | dt: {dt*1000:.2f}ms | "
            f"tok/sec: {tok_per_sec:,} | bf16_mfu: {mfu:.2f}% | "
            f"epoch: {epoch} | time: {total_training_time/60:.2f}m{eta_str}{skip_str}"
        )
        if step % 100 == 0:
            wandb_run.log({
                "mtokens": num_tokens_per_step * step / 1e6,
                "step": step,
                "total_training_flops": flops_so_far,
                "total_training_time": total_training_time,
                "train/loss": debiased,
                "train/lrm": lrm,
                "train/dt": dt,
                "train/tok_per_sec": tok_per_sec,
                "train/mfu": mfu,
                "train/epoch": epoch,
                "train/skipped_steps": num_skipped_steps,
            })

        # GC tuning: after setup, freeze everything currently alive and disable GC;
        # collect periodically for very long runs. Measurable speedup.
        step += 1
        if first_iter:
            gc.collect()
            gc.freeze()
            gc.disable()
            first_iter = False
        elif step % 5000 == 0:
            gc.collect()

    # --- end-of-run summary ---
    hw.print0(f"Peak memory: {get_max_memory() / 1024 / 1024:.2f} MiB")
    hw.print0(f"Total training time: {total_training_time/60:.2f} m")
    if val_bpb is not None:
        hw.print0(f"Minimum validation bpb: {min_val_bpb:.6f}")
    if results:
        hw.print0(f"Final CORE metric: {results['core_metric']:.4f}")

    wandb_run.finish()
    hw.cleanup()


if __name__ == "__main__":
    main()
