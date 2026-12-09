#!/usr/bin/env bash
# The value-norm test at d8: anchoring hurts at the attention scores (an anchored QK norm scored
# worse than the RMS QK norm at d8); does it help at the attention value path? The idea being
# tested: anchoring helps where a sublayer mixes tokens and reads magnitudes across them, which
# is what attention does with the values. The value norm acts over the head-dim axis. The
# pre-norm stays RMSNorm, to keep the value site apart from the pre-norm anchor's own gain:
#   vnone   : --v-norm none     raw V (the plain RMSNorm model)
#   vrms    : --v-norm rms      RMS-V: erases the cross-token ratios of value magnitudes
#   vanchor : --v-norm anchor   anchored V: keeps them (one anchor scalar; the global 1/c is
#                               absorbed by W_o)
# All: --pre-norm rms --qk-norm rms. Main contrast: vanchor - vrms (anchoring expected to win).
# Control: vrms - vnone (does erasing value magnitude hurt at all, i.e. does the value path
# carry magnitude information?).
# d8, --device-batch-size 32, ReLU^2, seeds 42/123/456, paired. Runs on one GPU (env GPU,
# default 0), one run at a time; all models here use the same GPU count, so the paired margins
# hold, but absolute val bpb is not comparable with the 2-GPU d8 runs.
# These runs predate the bounded default (A=1) and trained the unbounded form; the launcher
# passes --anchor-bound inf ahead of each run's own flags for that reason.
set -u
cd "${REPO_ROOT:-$(dirname "$0")/..}"

DEPTH=8; BS=32
GPU="${GPU:-0}"
SEEDS=( 42 123 456 )
MODELS=( "vnone|none" "vrms|rms" "vanchor|anchor" )

LOGDIR=/tmp/an-vnorm-d${DEPTH}
mkdir -p "$LOGDIR"
MASTER="$LOGDIR/master.log"
: > "$MASTER"
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$MASTER"; }

log "=== value norm d${DEPTH}/bs${BS} (single-GPU=$GPU): 9 runs (3 models x 3 seeds) ==="
for SEED in "${SEEDS[@]}"; do
  for a in "${MODELS[@]}"; do
    IFS='|' read -r tag v <<< "$a"
    name="an-${tag}-d${DEPTH}-bs${BS}-s${SEED}"
    log ">>> START $name (pre=rms qk=rms v-norm=$v)"
    CUDA_VISIBLE_DEVICES="$GPU" OMP_NUM_THREADS=1 uv run python -m scripts.base_train --anchor-bound inf \
      --pre-norm rms --qk-norm rms --v-norm "$v" \
      --depth "$DEPTH" --device-batch-size "$BS" --seed "$SEED" \
      --run-name "$name" \
      > "$LOGDIR/${name}.log" 2>&1
    rc=$? L="$LOGDIR/${name}.log"
    bpb=$(grep -oiE "Minimum validation bpb: [0-9.]+" "$L" | tail -1 | grep -oE "[0-9.]+")
    skip=$(grep -oiE "skipped=[0-9]+" "$L" | tail -1 | grep -oE "[0-9]+")
    log "<<< DONE  $name rc=$rc | bpb=${bpb:-NA} | skipped=${skip:-0}"
  done
done
log "=== value norm complete ==="
echo; echo "===== VALUE NORM SUMMARY (main contrast: paired anchor-V vs rms-V) ====="
grep "<<< DONE" "$MASTER" | sed -E 's/.*<<< DONE  (an-\S+) rc=[0-9]+ \| (.*)/\1 | \2/'
