#!/usr/bin/env bash
# The sandwich at d8: RMSNorm pre-norm plus an RMS post-norm on each branch output (the
# Sandwich-LN / Gemma 2 block). It is the d8 precursor of Table 2's sandwich, and the RMS control
# for run_post_norm_anchor_d8.sh, which puts the anchor at the same branch post-norm site.
# Together they complete the 2 (norm: RMS or anchor) x 3 (site: pre-norm, branch post-norm,
# trunk norm) design that scripts/analyze_placement_anova.py decomposes. This model separates
# "adding a branch post-norm" from "the anchor", as postln-rms does at the trunk site.
#   an-sandwich-d8-bs32-s{42,123,456} : --pre-norm rms --post-norm rms --trunk-norm none
#                                       --qk-norm rms
# Paired against RMSNorm (an-vanilla-d8, run_seed_sweep.sh) and the anchor post-norm runs
# (an-postan-d8). d8, --device-batch-size 32, seeds 42/123/456. Measures: best val bpb and
# skipped steps (expected 0 at d8).
#
# Runs 2-GPU DDP on GPUs 0 and 1, one run at a time.
set -u
cd "${REPO_ROOT:-$(dirname "$0")/..}"

DEPTH=8; BS=32
SEEDS=( 42 123 456 )

LOGDIR=/tmp/an-sandwich-rms-d${DEPTH}
mkdir -p "$LOGDIR"
MASTER="$LOGDIR/master.log"
: > "$MASTER"
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$MASTER"; }

log "=== sandwich (RMS branch post-norm) d${DEPTH}/bs${BS}: ${#SEEDS[@]} seeds ==="
for SEED in "${SEEDS[@]}"; do
  name="an-sandwich-d${DEPTH}-bs${BS}-s${SEED}"
  log ">>> START $name (pre=rms post=rms trunk=none qk=rms)"
  OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0,1 uv run python -m torch.distributed.run \
    --nproc-per-node=2 --rdzv-backend=c10d --rdzv-endpoint=localhost:0 \
    -m scripts.base_train \
    --pre-norm rms --post-norm rms --trunk-norm none --qk-norm rms \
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
log "=== sandwich complete ==="
echo; echo "===== SANDWICH SUMMARY (RMS branch post-norm) ====="
grep "<<< DONE" "$MASTER" | sed -E 's/.*<<< DONE  (an-\S+) rc=[0-9]+ \| (.*)/\1 | \2/'
echo
echo "Next: feed these into the placement decomposition:"
echo "  uv run python -m scripts.analyze_placement_anova --logdir $LOGDIR"
