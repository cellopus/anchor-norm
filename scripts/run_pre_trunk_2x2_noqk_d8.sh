#!/usr/bin/env bash
# Pre-norm {rms, anchor} x trunk norm {rms, anchor} at d8 with the QK norm removed
# (--qk-norm none). Every model has both a pre-norm and a trunk norm (after each residual add);
# only their type varies. The tags say "sand" because each sublayer sits between two norms; this
# is not the paper's sandwich (an RMS post-norm on each branch). It tests whether adding back a
# pre-norm, which bounds the sublayer input, restores stability without a QK norm, and how the
# anchor and RMS behave at each position.
#   sand-rmsrms : --pre-norm rms    --trunk-norm rms
#   sand-rmsan  : --pre-norm rms    --trunk-norm anchor
#   sand-anrms  : --pre-norm anchor --trunk-norm rms
#   sand-anan   : --pre-norm anchor --trunk-norm anchor
# d8, seed 42, --device-batch-size 32, lr-mult 1, --qk-norm none. Measures: skipped steps and
# best val bpb.
#
# Runs 2-GPU DDP on GPUs 0 and 1, one run at a time.
# These runs predate the bounded default (A=1) and trained the unbounded form; the launcher
# passes --anchor-bound inf ahead of each run's own flags for that reason.
set -u
cd "${REPO_ROOT:-$(dirname "$0")/..}"

DEPTH=8; BS=32; SEED=42
# name|pre_norm|trunk_norm
MODELS=(
  "sand-rmsrms|rms|rms"
  "sand-rmsan|rms|anchor"
  "sand-anrms|anchor|rms"
  "sand-anan|anchor|anchor"
)

LOGDIR=/tmp/an-pre-trunk-2x2-noqk-d${DEPTH}
mkdir -p "$LOGDIR"
MASTER="$LOGDIR/master.log"
: > "$MASTER"
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$MASTER"; }

log "=== pre x trunk 2x2 (no QK norm) d${DEPTH}/s${SEED}/bs${BS}: ${#MODELS[@]} models ==="
for a in "${MODELS[@]}"; do
  IFS='|' read -r tag pre trunk <<< "$a"
  name="an-${tag}-noqk-d${DEPTH}-bs${BS}-s${SEED}"
  log ">>> START $name (pre=$pre trunk=$trunk qk=none)"
  OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0,1 uv run python -m torch.distributed.run \
    --nproc-per-node=2 --rdzv-backend=c10d --rdzv-endpoint=localhost:0 \
    -m scripts.base_train --anchor-bound inf \
    --pre-norm "$pre" --trunk-norm "$trunk" --qk-norm none \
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
log "=== pre x trunk 2x2 (no QK norm) complete ==="
echo; echo "===== PRE x TRUNK 2x2 SUMMARY (qk=none) ====="
grep "<<< DONE" "$MASTER" | sed -E 's/.*<<< DONE  (an-\S+) rc=[0-9]+ \| (.*)/\1 | \2/'
