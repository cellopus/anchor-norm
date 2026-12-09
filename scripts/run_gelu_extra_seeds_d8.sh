#!/usr/bin/env bash
# GELU tie-break at d8: two extra seeds (1337, 2024) to reach five, to tell whether the GELU
# margin of the unbounded model over RMSNorm is null or slightly negative. The three-seed GELU
# mean (+0.00005) was dominated by one outlier (the unbounded model's s42 run, 0.98300), and the
# median favoured the unbounded model. This adds both models at the two extra seeds, paired.
#   an-{vanilla,pan}-gelu-d8-bs32-s{1337,2024} : --pre-norm {rms,anchor} --qk-norm rms
#                                                --mlp-activation gelu
# Tags keep their original short names: vanilla = RMSNorm, pan = the unbounded pre-norm anchor.
# Combine with the s42/123/456 runs of run_mlp_activation_ablation_d8.sh for the five-seed
# margin. Logged per run: minimum val BPB, skipped steps, and the last loss.
#
# Runs 2-GPU DDP on GPUs 0 and 1 (CUDA_VISIBLE_DEVICES=0,1), one run at a time.
# These runs predate the bounded default and trained the unbounded model; the launcher passes
# --anchor-bound inf ahead of each run's own flags to reproduce that.
set -u
cd "${REPO_ROOT:-$(dirname "$0")/..}"

DEPTH=8; BS=32; ACT=gelu
SEEDS=( 1337 2024 )
MODELS=( "vanilla|rms" "pan|anchor" )

LOGDIR=/tmp/an-gelu-extra-seeds-d${DEPTH}
mkdir -p "$LOGDIR"
MASTER="$LOGDIR/master.log"
: > "$MASTER"
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$MASTER"; }

n=$(( ${#MODELS[@]} * ${#SEEDS[@]} ))
log "=== GELU tie-break d${DEPTH}/bs${BS}: ${n} runs (2 models x 2 extra seeds) ==="
for a in "${MODELS[@]}"; do
  IFS='|' read -r tag pre <<< "$a"
  for SEED in "${SEEDS[@]}"; do
    name="an-${tag}-${ACT}-d${DEPTH}-bs${BS}-s${SEED}"
    log ">>> START $name (pre=$pre mlp-activation=$ACT qk=rms)"
    OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0,1 uv run python -m torch.distributed.run \
      --nproc-per-node=2 --rdzv-backend=c10d --rdzv-endpoint=localhost:0 \
      -m scripts.base_train --anchor-bound inf \
      --pre-norm "$pre" --qk-norm rms --mlp-activation "$ACT" \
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
log "=== GELU tie-break complete ==="
echo; echo "===== GELU TIE-BREAK SUMMARY ====="
grep "<<< DONE" "$MASTER" | sed -E 's/.*<<< DONE  (an-\S+) rc=[0-9]+ \| (.*)/\1 | \2/'
echo "Combine with s42/123/456 (margins +.00182 / -.00047 / -.00120) for the 5-seed GELU mean."
