#!/usr/bin/env bash
# The Post-LN learning-rate frontier with the QK norm removed (--qk-norm none): postln-an vs
# postln-rms. With the RMS QK norm, classic Post-LN (postln-rms) trained with 0 skipped steps up
# to 4x LR; this tests whether that stability came from the QK norm rather than the trunk norm.
# Without a QK norm the attention logits are unbounded, so the trunk norm's own stability shows.
#   postln-an-noqk  : --pre-norm none --trunk-norm anchor --qk-norm none
#   postln-rms-noqk : --pre-norm none --trunk-norm rms    --qk-norm none
# d8, seed 42, --device-batch-size 32, --lr-mult in {1, 1.5, 2, 3, 4}. Measures: skipped steps
# and best val bpb.
#
# Runs 2-GPU DDP on GPUs 0 and 1, one run at a time.
# These runs predate the bounded default (A=1) and trained the unbounded form; the launcher
# passes --anchor-bound inf ahead of each run's own flags for that reason.
set -u
cd "${REPO_ROOT:-$(dirname "$0")/..}"

DEPTH=8; BS=32; SEED=42
MODELS=( "postln-an-noqk|none|anchor" "postln-rms-noqk|none|rms" )
MULTS=( 1 1.5 2 3 4 )

LOGDIR=/tmp/an-postln-lr-frontier-noqk-d${DEPTH}
mkdir -p "$LOGDIR"
MASTER="$LOGDIR/master.log"
: > "$MASTER"
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$MASTER"; }

log "=== LR frontier (no QK norm) d${DEPTH}/s${SEED}/bs${BS}: ${#MODELS[@]} models x ${#MULTS[@]} mults ==="
for a in "${MODELS[@]}"; do
  IFS='|' read -r tag pre trunk <<< "$a"
  for m in "${MULTS[@]}"; do
    mtag=${m/./p}
    name="an-${tag}-lrm${mtag}-d${DEPTH}-bs${BS}-s${SEED}"
    log ">>> START $name (pre=$pre trunk=$trunk qk=none lr-mult=$m)"
    OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0,1 uv run python -m torch.distributed.run \
      --nproc-per-node=2 --rdzv-backend=c10d --rdzv-endpoint=localhost:0 \
      -m scripts.base_train --anchor-bound inf \
      --pre-norm "$pre" --trunk-norm "$trunk" --qk-norm none \
      --depth "$DEPTH" --device-batch-size "$BS" --seed "$SEED" --lr-mult "$m" \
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
log "=== LR frontier (no QK norm) complete ==="
echo; echo "===== FRONTIER SUMMARY (no QK norm) ====="
grep "<<< DONE" "$MASTER" | sed -E 's/.*<<< DONE  (an-\S+) rc=[0-9]+ \| (.*)/\1 | \2/'
