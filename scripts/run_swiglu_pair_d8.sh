#!/usr/bin/env bash
# Does the margin survive SwiGLU, the gated MLP of Llama, Mistral and Qwen? Two questions:
#   (1) generality: does the anchor work in a Llama-style MLP?
#   (2) mechanism: SiLU is a smooth, signed gate like GELU (under which the d8 margin vanished),
#       but SwiGLU adds multiplicative gating, so it separates smooth-vs-rectified from
#       gated-vs-pointwise. If the margin dies as under GELU, rectification is what matters;
#       if it survives, the gating is.
#   vanilla : --pre-norm rms    --mlp-activation swiglu   RMSNorm
#   pan     : --pre-norm anchor --mlp-activation swiglu   the unbounded model
# SwiGLU's hidden width is cut to 2/3 to keep the parameter count about the same; only the
# paired margin within SwiGLU is compared.
# d8, --device-batch-size 32, --qk-norm rms, seeds 42/123/456. Measure: best val bpb.
# Runs on one GPU (env GPU, default 0), one run at a time. Both models of a pair use the same
# GPU count, so the paired margin holds, but absolute val bpb is not comparable with the 2-GPU
# d8 runs: the GPU count changes the data order.
# These runs predate the bounded default (A=1) and trained the unbounded form; the launcher
# passes --anchor-bound inf ahead of each run's own flags for that reason.
set -u
cd "${REPO_ROOT:-$(dirname "$0")/..}"

DEPTH=8; BS=32
GPU="${GPU:-0}"
SEEDS=( 42 123 456 )
MODELS=( "vanilla|rms" "pan|anchor" )

LOGDIR=/tmp/an-swiglu-pair-d${DEPTH}
mkdir -p "$LOGDIR"
MASTER="$LOGDIR/master.log"
: > "$MASTER"
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$MASTER"; }

log "=== SwiGLU d${DEPTH}/bs${BS} (single-GPU=$GPU): 6 runs (2 models x 3 seeds) ==="
for SEED in "${SEEDS[@]}"; do
  for a in "${MODELS[@]}"; do
    IFS='|' read -r tag pre <<< "$a"
    name="an-${tag}-swiglu-d${DEPTH}-bs${BS}-s${SEED}"
    log ">>> START $name (pre=$pre mlp=swiglu qk=rms)"
    CUDA_VISIBLE_DEVICES="$GPU" OMP_NUM_THREADS=1 uv run python -m scripts.base_train --anchor-bound inf \
      --pre-norm "$pre" --qk-norm rms --mlp-activation swiglu \
      --depth "$DEPTH" --device-batch-size "$BS" --seed "$SEED" \
      --run-name "$name" \
      > "$LOGDIR/${name}.log" 2>&1
    rc=$? L="$LOGDIR/${name}.log"
    bpb=$(grep -oiE "Minimum validation bpb: [0-9.]+" "$L" | tail -1 | grep -oE "[0-9.]+")
    skip=$(grep -oiE "skipped=[0-9]+" "$L" | tail -1 | grep -oE "[0-9]+")
    log "<<< DONE  $name rc=$rc | bpb=${bpb:-NA} | skipped=${skip:-0}"
  done
done
log "=== complete ==="
echo; echo "===== SwiGLU SUMMARY (compare the paired unbounded - RMSNorm margin within SwiGLU) ====="
grep "<<< DONE" "$MASTER" | sed -E 's/.*<<< DONE  (an-\S+) rc=[0-9]+ \| (.*)/\1 | \2/'
