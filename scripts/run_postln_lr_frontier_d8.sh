#!/usr/bin/env bash
# Highest stable learning rate of the two Post-LN models of run_postln_d8.sh (a stability test
# of the scalar trunk norm), d8, seed 42, --device-batch-size 32.
# Sweeps --lr-mult over {1.5, 2, 3, 4} and finds the highest multiplier each model completes
# without diverging. lr-mult 1 is the seed-42 run of run_postln_d8.sh (best val bpb: postln-an
# 0.98660, postln-rms 0.98892, no skipped steps in either).
#   postln-an  : --pre-norm none --trunk-norm anchor   Post-LN with the anchor as the trunk norm
#   postln-rms : --pre-norm none --trunk-norm rms      classic Post-LN
# Measures per run: final skipped steps (the non-finite guard), best val bpb, and whether the
# last loss is finite. A run counts as diverged if it piles up skipped steps or ends with a NaN
# or very large val bpb.
#
# Runs 2-GPU DDP on GPUs 0 and 1, one run at a time.
# These runs predate the bounded default (A=1) and trained the unbounded form; the launcher
# passes --anchor-bound inf ahead of each run's own flags for that reason.
set -u
cd "${REPO_ROOT:-$(dirname "$0")/..}"

DEPTH=8; BS=32; SEED=42
MODELS=( "postln-an|none|anchor" "postln-rms|none|rms" )
MULTS=( 1.5 2 3 4 )

LOGDIR=/tmp/an-postln-lr-frontier-d${DEPTH}
mkdir -p "$LOGDIR"
MASTER="$LOGDIR/master.log"
: > "$MASTER"
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$MASTER"; }

log "=== LR frontier d${DEPTH}/s${SEED}/bs${BS}: ${#MODELS[@]} models x ${#MULTS[@]} mults ==="
for a in "${MODELS[@]}"; do
  IFS='|' read -r tag pre trunk <<< "$a"
  for m in "${MULTS[@]}"; do
    mtag=${m/./p}
    name="an-${tag}-lrm${mtag}-d${DEPTH}-bs${BS}-s${SEED}"
    log ">>> START $name (pre=$pre trunk=$trunk lr-mult=$m)"
    OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0,1 uv run python -m torch.distributed.run \
      --nproc-per-node=2 --rdzv-backend=c10d --rdzv-endpoint=localhost:0 \
      -m scripts.base_train --anchor-bound inf \
      --pre-norm "$pre" --trunk-norm "$trunk" --qk-norm rms \
      --depth "$DEPTH" --device-batch-size "$BS" --seed "$SEED" --lr-mult "$m" \
      --run-name "$name" \
      > "$LOGDIR/${name}.log" 2>&1
    rc=$?
    L="$LOGDIR/${name}.log"
    bpb=$(grep -oiE "Minimum validation bpb: [0-9.]+" "$L" | tail -1 | grep -oE "[0-9.]+")
    skip=$(grep -oiE "skipped=[0-9]+" "$L" | tail -1 | grep -oE "[0-9]+")
    lastloss=$(grep -E "^step " "$L" | tail -1 | grep -oE "loss: [0-9.naif]+")
    nanhit=$(grep -ciE "non-finite|SKIP\(" "$L")
    log "<<< DONE  $name rc=$rc | bpb=${bpb:-NA} | skipped=${skip:-0} | nonfinite_lines=$nanhit | $lastloss"
  done
done
log "=== LR frontier complete ==="
echo
echo "===== FRONTIER SUMMARY ====="
grep "<<< DONE" "$MASTER" | sed -E 's/.*<<< DONE  (an-\S+) rc=[0-9]+ \| (.*)/\1 | \2/'
