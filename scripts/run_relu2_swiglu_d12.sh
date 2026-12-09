#!/usr/bin/env bash
# The ReLU^2 and SwiGLU pairs at d12: RMSNorm vs AnchorNorm (A=1), three seeds each.
#
# ReLU^2: Table 2's RMSNorm and AnchorNorm models. Their quant_eval --diagnose output
# (quant_eval/rp40_relu2_d12.json) is what Figure 5 plots (naive dynamic per-tensor INT8). They
# train at --device-batch-size 32 with the same recipe and code version as the d8 runs they are
# compared with, so the d8 -> d12 trend is measured within one recipe: comparators from
# different code versions can differ by more than the effect.
#
# SwiGLU: do the sink and INT8 results hold at depth under a gated MLP? On ReLU^2 they were
# measured at d8, d12 and d20; on SwiGLU only at d8. The pair also gives the d12 SwiGLU margin
# at the recipe LR (-0.00222, 3/3).
#
# Runs (all --mlp-activation <act> --qk-norm rms; tags keep their original short names):
#   an-rp40-<act>-van-d12-bs32-s*   --pre-norm rms                                       RMSNorm
#   an-rp40-<act>-a1t-d12-bs32-s*   --pre-norm anchor --anchor-bound 1 --anchor-bound-form tanh
# act in {relu2, swiglu}; d12, --device-batch-size 32, seeds 42/123/456. The head-wise and
# sandwich models at d12 are in run_norm_panel_d12.sh.
#
# SwiGLU's budget gives a different step count from ReLU^2's, so absolute val bpb is not
# comparable across the two activations; only the paired margins within an activation are, and
# the d8 -> d12 trend within an activation. The finals block checks that the step count is the
# same for every run of an activation.
#
# After training: the sink probe on all 12 runs, quant_eval --diagnose per activation, and
# compression_valley on the seed-42 runs of both activations.
#
# Runs 2-GPU DDP on GPUs 0 and 1, one run at a time.
set -u
cd "${REPO_ROOT:-$(dirname "$0")/..}"

DEPTH=12; BS=32
SEEDS=( 42 123 456 )
ACTS=( relu2 swiglu )
MODELS=(
  "van:--pre-norm rms"
  "a1t:--pre-norm anchor --anchor-bound 1 --anchor-bound-form tanh"
)

LOGDIR=/tmp/an-relu2-swiglu-d12
mkdir -p "$LOGDIR"
MASTER="$LOGDIR/master.log"
: > "$MASTER"
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$MASTER"; }

log "=== d${DEPTH}/bs${BS} ladder: ${#ACTS[@]} acts x ${#MODELS[@]} models x ${#SEEDS[@]} seeds ==="
log "code version $(git rev-parse --short HEAD)"

for ACT in "${ACTS[@]}"; do
  for variant in "${MODELS[@]}"; do
    tag="${variant%%:*}"; flags="${variant#*:}"
    for SEED in "${SEEDS[@]}"; do
      name="an-rp40-${ACT}-${tag}-d${DEPTH}-bs${BS}-s${SEED}"
      log ">>> START $name ($flags)"
      OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0,1 uv run python -m torch.distributed.run \
        --nproc-per-node=2 --rdzv-backend=c10d --rdzv-endpoint=localhost:0 \
        -m scripts.base_train \
        --mlp-activation "$ACT" --qk-norm rms $flags \
        --depth "$DEPTH" --device-batch-size "$BS" --seed "$SEED" \
        --run-name "$name" \
        > "$LOGDIR/${name}.log" 2>&1
      rc=$?
      L="$LOGDIR/${name}.log"
      bpb=$(grep -oiE "Minimum validation bpb: [0-9.]+" "$L" | tail -1 | grep -oE "[0-9.]+")
      skipped=$(grep -oE "skipped=[0-9]+" "$L" | tail -1 | grep -oE "[0-9]+$")
      steps=$(grep -oE "step [0-9]+/[0-9]+" "$L" | tail -1 | cut -d/ -f2)
      log "<<< DONE  $name rc=$rc bpb=${bpb:-DIVERGED/NONE} skipped=${skipped:-0} steps=${steps:-?}"
    done
  done
done

log "=== training complete ==="
echo
echo "===== FINALS (paired margins within an activation only) ====="
for ACT in "${ACTS[@]}"; do
  echo "--- $ACT ---"
  for variant in "${MODELS[@]}"; do
    tag="${variant%%:*}"
    for SEED in "${SEEDS[@]}"; do
      n="an-rp40-${ACT}-${tag}-d${DEPTH}-bs${BS}-s${SEED}"
      L="$LOGDIR/${n}.log"
      b=$(grep -oiE "Minimum validation bpb: [0-9.]+" "$L" 2>/dev/null | tail -1 | grep -oE "[0-9.]+")
      s=$(grep -oE "skipped=[0-9]+" "$L" 2>/dev/null | tail -1 | grep -oE "[0-9]+$")
      t=$(grep -oE "step [0-9]+/[0-9]+" "$L" 2>/dev/null | tail -1 | cut -d/ -f2)
      echo "$n bpb=${b:-DIVERGED/NONE} skipped=${s:-0} steps=${t:-?}"
    done
  done
  uniq_steps=$(for variant in "${MODELS[@]}"; do tag="${variant%%:*}"; for SEED in "${SEEDS[@]}"; do
      grep -oE "step [0-9]+/[0-9]+" "$LOGDIR/an-rp40-${ACT}-${tag}-d${DEPTH}-bs${BS}-s${SEED}.log" 2>/dev/null \
        | tail -1 | cut -d/ -f2; done; done | sort -u | tr '\n' ' ')
  echo "  step-count check [$ACT]: $uniq_steps  $([ "$(echo $uniq_steps | wc -w)" -eq 1 ] && echo OK || echo 'MISMATCH -- margins invalid')"
done
echo "=== TRAIN_DONE ==="

# ---- multi-axis probes ---------------------------------------------------------------
ALL=""
for ACT in "${ACTS[@]}"; do for t in van a1t; do for s in "${SEEDS[@]}"; do
  ALL="$ALL an-rp40-${ACT}-${t}-d${DEPTH}-bs${BS}-s${s}"
done; done; done
uv run python -m scripts.wild_sink_inhouse --tags $ALL --sink-mass
echo "=== SINK_DONE ==="

for ACT in "${ACTS[@]}"; do
  mt=""; lb=""
  for t in van a1t; do for s in "${SEEDS[@]}"; do
    mt="${mt:+$mt,}an-rp40-${ACT}-${t}-d${DEPTH}-bs${BS}-s${s}"
    lb="${lb:+$lb,}${t}${s}"
  done; done
  echo "########## quant_eval [$ACT d${DEPTH}] ##########"
  uv run python -m scripts.quant_eval --model-tags "$mt" --labels "$lb" --diagnose \
    --out ${ANCHOR_NORM_MODEL_DIR:-$HOME/.cache/anchor_norm/models}/quant_eval/rp40_${ACT}_d${DEPTH}.json
  echo
done

# ---- compression valley at d12, seed 42, both activations ---------------------------
uv run python -m scripts.compression_valley --tags \
  an-rp40-relu2-van-d${DEPTH}-bs${BS}-s42  an-rp40-relu2-a1t-d${DEPTH}-bs${BS}-s42 \
  an-rp40-swiglu-van-d${DEPTH}-bs${BS}-s42 an-rp40-swiglu-a1t-d${DEPTH}-bs${BS}-s42
echo "=== DONE ==="
