#!/usr/bin/env bash
# The anchor_index reversal (d8). Anchors the pre-norm on a content token (position 1) instead
# of BOS, so the anchor depends on the input text instead of being the fixed first position.
# Prediction: the margin of the unbounded model over RMSNorm vanishes or reverses. Compared,
# paired by seed, with the stored d8 models: the unbounded pre-norm anchor (an-pan-d8-bs32-s*)
# and RMSNorm.
#
#   an-pan-ai1-d8-bs32-s{42,123,456} : --pre-norm anchor --qk-norm rms --anchor-index 1
#
# Diagnostic only: with anchor_index=1, position 0's normalizer depends on token 1's magnitude
# (a future token). The leak is negligible for this diagnosis, but the setting is not causal and
# not for deployment.
#
# These runs predate the bounded default and trained the unbounded model, like the stored runs
# they are compared with; the launcher passes --anchor-bound inf ahead of the run's own flags to
# reproduce that.
# Runs 2-GPU DDP on GPUs 0 and 1 (CUDA_VISIBLE_DEVICES=0,1), one run at a time.
set -u
cd "${REPO_ROOT:-$(dirname "$0")/..}"

DEPTH=8
BS=32
AI=1
LOGDIR=/tmp/an-reversal-d${DEPTH}
mkdir -p "$LOGDIR"
MASTER="$LOGDIR/master.log"
: > "$MASTER"
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$MASTER"; }

log "=== anchor_index=${AI} reversal: d${DEPTH}/bs${BS}, seeds 42/123/456 ==="

for seed in 42 123 456; do
  name="an-pan-ai${AI}-d${DEPTH}-bs${BS}-s${seed}"
  log ">>> START $name (pre=anchor qk=rms anchor_index=${AI} seed=${seed})"
  OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0,1 uv run torchrun --nproc-per-node=2 \
    --rdzv-backend=c10d --rdzv-endpoint=localhost:0 \
    -m scripts.base_train --anchor-bound inf \
    --pre-norm anchor --qk-norm rms --anchor-index "$AI" \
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

log "=== reversal sweep complete ==="
