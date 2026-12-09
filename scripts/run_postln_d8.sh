#!/usr/bin/env bash
# Post-LN at d8: no pre-norm, one norm after each residual add (the trunk norm).
#   postln-an  : --pre-norm none --trunk-norm anchor   Post-LN with the anchor as the trunk norm
#   postln-rms : --pre-norm none --trunk-norm rms      classic Post-LN (Vaswani et al.)
# The test: does Post-LN train when its trunk norm divides each sequence by one scalar (the
# anchor's RMS) instead of each token by its own RMS? postln-rms is the original Transformer
# block, known to train less stably than Pre-LN; postln-an is the same block with the anchor.
# d8, --device-batch-size 32, Chinchilla horizon, seeds 42/123/456, --qk-norm rms.
#
# Runs 2-GPU DDP on GPUs 0 and 1, one run at a time.
# These runs predate the bounded default (A=1) and trained the unbounded form; the launcher
# passes --anchor-bound inf ahead of each run's own flags for that reason.
set -u
cd "${REPO_ROOT:-$(dirname "$0")/..}"

DEPTH=8; BS=32
SEEDS=(42 123 456)
# name|pre_norm|trunk_norm
MODELS=(
  "postln-an|none|anchor"
  "postln-rms|none|rms"
)

LOGDIR=/tmp/an-postln-d${DEPTH}
mkdir -p "$LOGDIR"
MASTER="$LOGDIR/master.log"
: > "$MASTER"
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$MASTER"; }

log "=== pure Post-LN d${DEPTH}/bs${BS}: ${#MODELS[@]} models x ${#SEEDS[@]} seeds ==="
for a in "${MODELS[@]}"; do
  IFS='|' read -r tag pre trunk <<< "$a"
  for seed in "${SEEDS[@]}"; do
    name="an-${tag}-d${DEPTH}-bs${BS}-s${seed}"
    log ">>> START $name (pre=$pre trunk=$trunk qk=rms seed=$seed)"
    OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0,1 uv run python -m torch.distributed.run \
      --nproc-per-node=2 --rdzv-backend=c10d --rdzv-endpoint=localhost:0 \
      -m scripts.base_train --anchor-bound inf \
      --pre-norm "$pre" --trunk-norm "$trunk" --qk-norm rms \
      --depth "$DEPTH" --device-batch-size "$BS" --seed "$seed" \
      --run-name "$name" \
      > "$LOGDIR/${name}.log" 2>&1
    rc=$?
    if [ $rc -eq 0 ]; then
      bpb=$(grep -oiE "Minimum validation bpb: [0-9.]+" "$LOGDIR/${name}.log" | tail -1)
      log "<<< DONE  $name (rc=0) | $bpb"
    else
      log "<<< FAIL  $name (rc=$rc) -- see $LOGDIR/${name}.log"
    fi
  done
done
log "=== pure Post-LN sweep complete ==="
