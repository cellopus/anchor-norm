#!/usr/bin/env bash
# RMSNorm vs the unbounded model at d16, seeds 123 and 456. With the stored seed-42 pair
# (unbounded 0.800006, RMSNorm 0.801943, -0.00194) this gives three paired seeds at d16, to set
# beside the margins at d8 (-0.00187) and d12 (-0.00198).
#   an-{vanilla,pan}-d16-bs16-s{123,456} : --pre-norm {rms,anchor} --qk-norm rms, ReLU²
# Tags keep their original short names: vanilla = RMSNorm, pan = the unbounded pre-norm anchor.
# Device batch 16 (32 does not fit in memory at d16). Tokens per step are fixed by the budget
# code, so the smaller batch only adds gradient-accumulation steps; the seed-42 runs used the
# same setting. Logged per run: minimum val BPB, skipped steps, and the last loss. d16 trains
# for 5,376 steps, longer than d8 and d12.
#
# Runs 2-GPU DDP on GPUs 0 and 1 (CUDA_VISIBLE_DEVICES=0,1), one run at a time, at about 50 GB
# per GPU; another job on the same GPUs may leave too little memory.
# These runs predate the bounded default and trained the unbounded model; the launcher passes
# --anchor-bound inf ahead of each run's own flags to reproduce that.
set -u
cd "${REPO_ROOT:-$(dirname "$0")/..}"

DEPTH=16; BS=16
SEEDS=( 123 456 )
MODELS=( "vanilla|rms" "pan|anchor" )

LOGDIR=/tmp/an-d16-3seed-d${DEPTH}
mkdir -p "$LOGDIR"
MASTER="$LOGDIR/master.log"
: > "$MASTER"
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$MASTER"; }

log "=== d16 3-seed replication d${DEPTH}/bs${BS}: 4 runs (2 models x 2 seeds) ==="
for SEED in "${SEEDS[@]}"; do
  for a in "${MODELS[@]}"; do
    IFS='|' read -r tag pre <<< "$a"
    name="an-${tag}-d${DEPTH}-bs${BS}-s${SEED}"
    log ">>> START $name (pre=$pre qk=rms)"
    OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0,1 uv run python -m torch.distributed.run \
      --nproc-per-node=2 --rdzv-backend=c10d --rdzv-endpoint=localhost:0 \
      -m scripts.base_train --anchor-bound inf \
      --pre-norm "$pre" --qk-norm rms \
      --depth "$DEPTH" --device-batch-size "$BS" --seed "$SEED" \
      --run-name "$name" \
      > "$LOGDIR/${name}.log" 2>&1
    rc=$?
    L="$LOGDIR/${name}.log"
    bpb=$(grep -oiE "Minimum validation bpb: [0-9.]+" "$L" | tail -1 | grep -oE "[0-9.]+")
    skip=$(grep -oiE "skipped=[0-9]+" "$L" | tail -1 | grep -oE "[0-9]+")
    lastloss=$(grep -E "^step " "$L" | tail -1 | grep -oE "loss: [0-9.naif]+")
    log "<<< DONE  $name rc=$rc | bpb=${bpb:-NA} | skipped=${skip:-0} | $lastloss"
  done
done
log "=== d16 3-seed replication complete ==="
echo; echo "===== d16 SUMMARY (stored s42: unbounded 0.800006 / RMSNorm 0.801943) ====="
grep "<<< DONE" "$MASTER" | sed -E 's/.*<<< DONE  (an-\S+) rc=[0-9]+ \| (.*)/\1 | \2/'
