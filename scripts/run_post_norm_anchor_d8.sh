#!/usr/bin/env bash
# The anchor as the branch post-norm at d8: RMSNorm pre-norm, anchor post-norm on each branch
# output, RMS QK norm, paired against the RMSNorm and unbounded models of run_seed_sweep.sh
# (an-vanilla-d8 / an-pan-d8).
#   an-postan-d8-bs32-s{42,123,456} : --pre-norm rms --post-norm anchor --qk-norm rms
# d8, --device-batch-size 32 (the same as the paired runs), Chinchilla horizon, seeds
# 42/123/456; the same setup as run_seed_sweep.sh with --post-norm anchor added.
#
# Runs 2-GPU DDP on GPUs 0 and 1, one run at a time.
# These runs predate the bounded default (A=1) and trained the unbounded form; the launcher
# passes --anchor-bound inf ahead of each run's own flags for that reason.
set -u
cd "${REPO_ROOT:-$(dirname "$0")/..}"

DEPTH=8
BS=32
SEEDS=(42 123 456)

LOGDIR=/tmp/an-post-norm-anchor-d${DEPTH}
mkdir -p "$LOGDIR"
MASTER="$LOGDIR/master.log"
: > "$MASTER"
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$MASTER"; }

log "=== anchor branch post-norm d${DEPTH}/bs${BS} sweep: ${#SEEDS[@]} seeds ==="
for seed in "${SEEDS[@]}"; do
  name="an-postan-d${DEPTH}-bs${BS}-s${seed}"
  log ">>> START $name (pre=rms post=anchor qk=rms seed=$seed)"
  OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0,1 uv run python -m torch.distributed.run \
    --nproc-per-node=2 --rdzv-backend=c10d --rdzv-endpoint=localhost:0 \
    -m scripts.base_train --anchor-bound inf \
    --pre-norm rms --post-norm anchor --qk-norm rms \
    --depth "$DEPTH" --device-batch-size "$BS" --seed "$seed" \
    --run-name "$name" \
    > "$LOGDIR/${name}.log" 2>&1
  rc=$?
  if [ $rc -eq 0 ]; then
    bpb=$(grep -oE "Minimum validation bpb: [0-9.]+" "$LOGDIR/${name}.log" | tail -1)
    log "<<< DONE  $name (rc=0) | $bpb"
  else
    log "<<< FAIL  $name (rc=$rc) -- see $LOGDIR/${name}.log"
  fi
done
log "=== anchor branch post-norm sweep complete ==="
