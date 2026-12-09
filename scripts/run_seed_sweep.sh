#!/usr/bin/env bash
# The seed sweep: RMSNorm, the unbounded model, and the unbounded model with an anchored QK
# norm, three seeds each, at a given depth. Several d8 launchers pair against these runs
# (an-vanilla-d8 / an-pan-d8).
#
#   usage: bash scripts/run_seed_sweep.sh [DEPTH] [DEVICE_BATCH_SIZE] [MODELS] [SEEDS]
#          DEPTH defaults to 8, DEVICE_BATCH_SIZE to 32, MODELS to "vanilla,pan,full"
#          (comma-separated subset of the run-tag names below, e.g. "vanilla,pan"), SEEDS to
#          "42,123,456" (comma-separated, e.g. "42" for a single-seed check).
#          Loop order is seed-outer, model-inner, so one seed runs every model first.
#
#   vanilla : --pre-norm rms    --qk-norm rms      RMSNorm (baseline)
#   pan     : --pre-norm anchor --qk-norm rms      the unbounded model (anchor at the pre-norm)
#   full    : --pre-norm anchor --qk-norm anchor   the unbounded model plus an anchored QK norm
#
# Each run uses 2-GPU DDP (torchrun) on GPUs 0 and 1, one run at a time.
# The wandb x-axis is `mtokens` (consumed tokens / 1e6), which does not depend on batch size,
# so curves are comparable across depths and seeds.
# These runs predate the bounded default (A=1) and trained the unbounded form; the launcher
# passes --anchor-bound inf ahead of each run's own flags for that reason.
set -u
cd "${REPO_ROOT:-$(dirname "$0")/..}"

DEPTH=${1:-8}
BS=${2:-32}
MODELS=${3:-vanilla,pan,full}
SEEDS_CSV=${4:-42,123,456}

LOGDIR=/tmp/an-sweep-d${DEPTH}
mkdir -p "$LOGDIR"
MASTER="$LOGDIR/master.log"
: > "$MASTER"

IFS=',' read -ra SEEDS <<< "$SEEDS_CSV"
# name|pre_norm|qk_norm
ALL_SETTINGS=(
  "vanilla|rms|rms"
  "pan|anchor|rms"
  "full|anchor|anchor"
)
SETTINGS=()
for s in "${ALL_SETTINGS[@]}"; do
  tag="${s%%|*}"
  case ",$MODELS," in *",$tag,"*) SETTINGS+=("$s") ;; esac
done

log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$MASTER"; }

log "=== d${DEPTH}/bs${BS} seed sweep: ${#SETTINGS[@]} settings x ${#SEEDS[@]} seeds = $(( ${#SETTINGS[@]} * ${#SEEDS[@]} )) runs ==="

# Seed-outer, model-inner: a single seed runs every model before moving on.
for seed in "${SEEDS[@]}"; do
  for s in "${SETTINGS[@]}"; do
    IFS='|' read -r tag pre qk <<< "$s"
    name="an-${tag}-d${DEPTH}-bs${BS}-s${seed}"
    log ">>> START $name (pre=$pre qk=$qk seed=$seed)"
    OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0,1 uv run torchrun --nproc-per-node=2 \
      --rdzv-backend=c10d --rdzv-endpoint=localhost:0 \
      -m scripts.base_train --anchor-bound inf \
      --pre-norm "$pre" --qk-norm "$qk" \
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
done

log "=== sweep complete ==="
