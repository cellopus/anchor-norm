#!/usr/bin/env bash
# MLP-activation ablation at d8: does the margin survive a standard, non-squaring activation?
# Reruns the RMSNorm vs unbounded-model contrast under ReLU (ReLU^2 without the square) and GELU
# (the usual GPT MLP), paired against the ReLU^2 runs of run_seed_sweep.sh
# (an-{vanilla,pan}-d8-bs32-s*). Run tags keep their original short names (vanilla = RMSNorm,
# pan = the unbounded model).
#   an-vanilla-{relu,gelu}-d8-bs32-s{42,123,456} : --pre-norm rms    --qk-norm rms
#   an-pan-{relu,gelu}-d8-bs32-s{42,123,456}     : --pre-norm anchor --qk-norm rms
# Statistic: the paired difference (unbounded minus RMSNorm) per activation, compared with the
# ReLU^2 difference of -0.00187. Measures: best val bpb and skipped steps (a degree-1 activation
# is expected to show fewer skipped steps than ReLU^2).
# d8, --device-batch-size 32, seeds 42/123/456.
#
# Runs 2-GPU DDP on GPUs 0 and 1, one run at a time.
# These runs predate the bounded default (A=1) and trained the unbounded form; the launcher
# passes --anchor-bound inf ahead of each run's own flags for that reason.
set -u
cd "${REPO_ROOT:-$(dirname "$0")/..}"

DEPTH=8; BS=32
SEEDS=( 42 123 456 )
# tag|pre_norm
MODELS=( "vanilla|rms" "pan|anchor" )
ACTS=( relu gelu )

LOGDIR=/tmp/an-mlp-activation-ablation-d${DEPTH}
mkdir -p "$LOGDIR"
MASTER="$LOGDIR/master.log"
: > "$MASTER"
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$MASTER"; }

n=$(( ${#MODELS[@]} * ${#ACTS[@]} * ${#SEEDS[@]} ))
log "=== MLP-activation ablation d${DEPTH}/bs${BS}: ${n} runs (2 models x 2 acts x 3 seeds) ==="
for a in "${MODELS[@]}"; do
  IFS='|' read -r tag pre <<< "$a"
  for ACT in "${ACTS[@]}"; do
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
done
log "=== MLP-activation ablation complete ==="
echo; echo "===== SUMMARY (paired unbounded - RMSNorm per activation) ====="
grep "<<< DONE" "$MASTER" | sed -E 's/.*<<< DONE  (an-\S+) rc=[0-9]+ \| (.*)/\1 | \2/'
echo
echo "Compare each activation's paired delta (unbounded minus RMSNorm) to the ReLU² -0.00187."
