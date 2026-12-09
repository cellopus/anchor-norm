#!/usr/bin/env bash
# The single-GPU RMSNorm and unbounded cells at seeds 123 and 456 for run_prenorm_site_d8.sh,
# so its attention x MLP pre-norm 2x2 is complete on one GPU. That launcher trains both at seed
# 42, plus the attention-only and MLP-only cells at all three seeds. The 2-GPU runs of
# run_seed_sweep.sh cannot stand in: the GPU count changes the data order and moves val bpb by
# ~0.008 (RMSNorm s42: 0.96737 on one GPU vs 0.97571 on two).
#   an-ctrl-vanilla-d8-bs32-s{123,456} : --pre-norm rms     (RMSNorm)
#   an-ctrl-pan-d8-bs32-s{123,456}     : --pre-norm anchor  (unbounded)
# Appends to the same master.log as run_prenorm_site_d8.sh, so the summary covers all 12 cells.
# d8, --device-batch-size 32, --qk-norm rms, ReLU^2, on one GPU (env GPU, default 0), one run
# at a time.
# These runs predate the bounded default (A=1) and trained the unbounded form; the launcher
# passes --anchor-bound inf ahead of each run's own flags for that reason.
set -u
cd "${REPO_ROOT:-$(dirname "$0")/..}"

DEPTH=8; BS=32
GPU="${GPU:-0}"

LOGDIR=/tmp/an-prenorm-site-d${DEPTH}
mkdir -p "$LOGDIR"
MASTER="$LOGDIR/master.log"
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

log "=== single-GPU baselines: RMSNorm and unbounded at s123,s456 ==="
for SEED in 123 456; do
  run "an-ctrl-vanilla-d${DEPTH}-bs${BS}-s${SEED}" --seed "$SEED" --pre-norm rms
  run "an-ctrl-pan-d${DEPTH}-bs${BS}-s${SEED}"     --seed "$SEED" --pre-norm anchor
done
log "=== single-GPU baselines complete ==="
