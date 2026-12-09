#!/usr/bin/env bash
# Which pre-norm site carries the benefit, the attention pre-norm or the MLP pre-norm?
# The unbounded model anchors both pre-norms; this splits it into the 2x2 of attention x MLP
# pre-norm in {RMS, anchor}. The two new cells (via --pre-norm-attn / --pre-norm-mlp):
#   attnAN (attention-only) : --pre-norm rms --pre-norm-attn anchor --pre-norm-mlp rms
#   mlpAN  (MLP-only)       : --pre-norm rms --pre-norm-attn rms    --pre-norm-mlp anchor
# The other two cells are RMSNorm and the unbounded model. On 2 GPUs (run_seed_sweep.sh) they
# scored RMSNorm 0.97477 (s42 0.97571 / s123 0.97563 / s456 0.97297) and unbounded 0.97290
# (s42 0.97320 / s123 0.97329 / s456 0.97220). This launcher runs on one GPU, so it also trains
# both at seed 42 as single-GPU controls (an-ctrl-*). They do not reproduce the 2-GPU numbers
# (RMSNorm s42: 0.96737 vs 0.97571): the GPU count changes the data order, which moves val bpb
# by ~0.008. run_prenorm_site_baselines_d8.sh trains the single-GPU controls at seeds 123 and
# 456, so the whole 2x2 is on one GPU.
# d8, --device-batch-size 32, --qk-norm rms, ReLU^2, seeds 42/123/456, on one GPU (env GPU,
# default 0), one run at a time. Measure: best val bpb.
# These runs predate the bounded default (A=1) and trained the unbounded form; the launcher
# passes --anchor-bound inf ahead of each run's own flags for that reason.
set -u
cd "${REPO_ROOT:-$(dirname "$0")/..}"

DEPTH=8; BS=32
GPU="${GPU:-0}"
SEEDS=( 42 123 456 )

LOGDIR=/tmp/an-prenorm-site-d${DEPTH}
mkdir -p "$LOGDIR"
MASTER="$LOGDIR/master.log"
: > "$MASTER"
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$MASTER"; }

run() {  # name, extra-args...
  local name="$1"; shift
  log ">>> START $name"
  CUDA_VISIBLE_DEVICES="$GPU" OMP_NUM_THREADS=1 uv run python -m scripts.base_train --anchor-bound inf \
    --depth "$DEPTH" --device-batch-size "$BS" --qk-norm rms --mlp-activation relu2 \
    --run-name "$name" "$@" \
    > "$LOGDIR/${name}.log" 2>&1
  local rc=$? L="$LOGDIR/${name}.log"
  local bpb=$(grep -oiE "Minimum validation bpb: [0-9.]+" "$L" | tail -1 | grep -oE "[0-9.]+")
  local skip=$(grep -oiE "skipped=[0-9]+" "$L" | tail -1 | grep -oE "[0-9]+")
  log "<<< DONE  $name rc=$rc | bpb=${bpb:-NA} | skipped=${skip:-0}"
}

log "=== pre-norm-site decomposition d${DEPTH}/bs${BS} (single-GPU=$GPU) ==="
# Controls: single-GPU reproduction of the corner cells at s42.
run "an-ctrl-vanilla-d${DEPTH}-bs${BS}-s42"  --seed 42 --pre-norm rms
run "an-ctrl-pan-d${DEPTH}-bs${BS}-s42"      --seed 42 --pre-norm anchor
# The two off-diagonal cells, 3 seeds each.
for SEED in "${SEEDS[@]}"; do
  run "an-attnAN-d${DEPTH}-bs${BS}-s${SEED}" --seed "$SEED" --pre-norm rms --pre-norm-attn anchor --pre-norm-mlp rms
  run "an-mlpAN-d${DEPTH}-bs${BS}-s${SEED}"  --seed "$SEED" --pre-norm rms --pre-norm-attn rms    --pre-norm-mlp anchor
done
log "=== complete ==="
echo; echo "===== SUMMARY (2-GPU means: RMSNorm 0.97477 / unbounded 0.97290; pair with an-ctrl-*) ====="
grep "<<< DONE" "$MASTER" | sed -E 's/.*<<< DONE  (an-\S+) rc=[0-9]+ \| (.*)/\1 | \2/'
