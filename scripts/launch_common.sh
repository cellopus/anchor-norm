#!/usr/bin/env bash
# Shared helpers for the launchers of the paper's main results (run_ladder.sh,
# run_budget_family.sh, run_corpora_d12.sh, run_activations_d12.sh, run_lr_curve_d12.sh,
# run_quant_evals.sh). Source it from a launcher; it does nothing on its own.
#
# - Runs go one after another on the visible GPUs (set CUDA_VISIBLE_DEVICES to pick them).
#   A run that needs N GPUs is launched with torchrun on N of them.
# - A finished run leaves <tag>.done beside its log and is skipped on the next call, so a
#   launcher can be rerun after an interruption, and launchers that name the same run (the
#   same tag) train it once.
# - Logs go to $ANCHOR_NORM_MODEL_DIR/train_logs/<tag>.log, scores to $ANCHOR_NORM_MODEL_DIR/evals/.
# - wandb runs offline unless WANDB_MODE says otherwise (`uv run wandb sync` uploads later).
#
# Weight decay: every reported run had the embedding/head AdamW decay at zero in effect, which
# is base_train's default (--wd-scale 0). The launchers rely on that default.

set -uo pipefail
cd "${REPO_ROOT:-$(dirname "${BASH_SOURCE[0]}")/..}"
: "${ANCHOR_NORM_MODEL_DIR:?set ANCHOR_NORM_MODEL_DIR (and ANCHOR_NORM_DATA_DIR / _EVAL_DIR / _TOKEN_DIR) first}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
export WANDB_MODE="${WANDB_MODE:-offline}"
LOG_DIR="${LOG_DIR:-$ANCHOR_NORM_MODEL_DIR/train_logs}"
EVAL_OUT="${EVAL_OUT:-$ANCHOR_NORM_MODEL_DIR/evals}"
mkdir -p "$LOG_DIR" "$EVAL_OUT"

SEEDS="${SEEDS:-42 123 456}"

# The four pre-norm variants the paper reports: RMSNorm (A=0), AnchorNorm (A=1), A=2, and the
# unbounded model (A=inf). The bound form has no effect at A=inf; the reported runs passed clip.
variant_flags() {  # $1 = rms | a1 | a2 | ainf
  case "$1" in
    rms)  echo "--pre-norm rms" ;;
    a1)   echo "--pre-norm anchor --anchor-bound 1 --anchor-bound-form tanh" ;;
    a2)   echo "--pre-norm anchor --anchor-bound 2 --anchor-bound-form tanh" ;;
    ainf) echo "--pre-norm anchor --anchor-bound inf --anchor-bound-form clip" ;;
    *)    echo "unknown model: $1" >&2; return 1 ;;
  esac
}

# Each depth's recipe as the reported runs trained it: GPUs per run and device batch. Tokens per
# step and the step count are the budget code's automatic values (d8 262,144 x 1,920;
# d12 524,288 x 2,520; d16 524,288 x 5,376; d20 1,048,576 x 4,980; d24 1,048,576 x 8,352);
# the reported runs passed them explicitly, with the same values. The GPU count matters beyond
# speed: each rank reads its own stride of the data, so it sets the data order.
depth_gpus() { case "$1" in d8|d12|d20) echo 1 ;; d16) echo 2 ;; d24) echo 4 ;; *) echo "unknown depth $1" >&2; return 1 ;; esac; }
depth_extra() { case "$1" in d24) echo "--fused-loss" ;; *) echo "" ;; esac; }

train_run() {  # $1=tag  $2=GPUs per run  $3=device batch size; the rest go to base_train
  local tag=$1 ngpu=$2 dbs=$3 rc
  shift 3
  if [ -f "$LOG_DIR/$tag.done" ]; then
    echo "$(date -Is) skip  $tag (done)"; return 0
  fi
  echo "$(date -Is) start $tag ($ngpu GPU, device batch $dbs): $*"
  if [ "$ngpu" -gt 1 ]; then
    uv run torchrun --standalone --nproc-per-node="$ngpu" -m scripts.base_train \
      --device-batch-size "$dbs" "$@" --run-name "$tag" > "$LOG_DIR/$tag.log" 2>&1
  else
    uv run python -m scripts.base_train \
      --device-batch-size "$dbs" "$@" --run-name "$tag" > "$LOG_DIR/$tag.log" 2>&1
  fi
  rc=$?
  if [ "$rc" -eq 0 ]; then
    touch "$LOG_DIR/$tag.done"; echo "$(date -Is) done  $tag"
  else
    echo "$(date -Is) FAIL  $tag (exit $rc, see $LOG_DIR/$tag.log)"
  fi
  return "$rc"
}

score_bpb() {  # $1=tag: val bpb on the shared 10.5M-token validation set (Table 4's protocol)
  local out="$EVAL_OUT/bpb10m_$1.log"
  grep -q "^val | bpb" "$out" 2>/dev/null && return 0
  uv run python -m scripts.base_eval --model-tag "$1" --eval bpb \
    --device-batch-size 16 --split-tokens 10485760 > "$out" 2>&1
}

score_int8() {  # $1=tag: simulated INT8 (static and dynamic per-tensor, per-token) on 2.1M val tokens
  local out="$EVAL_OUT/quant_$1.json"
  [ -s "$out" ] && return 0
  uv run python -m scripts.quant_eval --model-tags "$1" --labels "$1" --device-batch-size 8 --diagnose \
    --schemes fp16,w8a8_pertensor_static,w8a8_pertensor,w8a8_pertoken --out "$out" \
    > "$EVAL_OUT/quant_$1.log" 2>&1
}

bpb_of() {  # $1=tag: the scored val bpb, or "-"
  grep -oE "^val \| bpb: [0-9.]+" "$EVAL_OUT/bpb10m_$1.log" 2>/dev/null | grep -oE "[0-9.]+$" || echo "-"
}
