#!/usr/bin/env bash
# The norm comparison across the MLP activation family at d8: four variants under ReLU², GELU
# and ReLU, all trained with one code version. This is the d8 precursor of the activation
# results; the d12 runs come from run_norm_panel_d12.sh and run_activations_d12.sh.
#
# It serves two purposes, and the second is why every variant is retrained rather than reused.
#
# (1) Does the activation act like a write norm? In the SwiGLU d8 runs
#     (run_norm_panel_swiglu_d8.sh) the AnchorNorm margin vanishes (+0.00012, t=0.44) while
#     the cost of a write norm stays. With only ReLU² vs SwiGLU, the gate is confounded with
#     polynomial degree and with smoothness. Four activations separate them:
#
#         activation | degree | gated | smooth
#         relu       |   1    |  no   |  no
#         gelu       |   1    |  no   |  yes
#         relu2      |   2    |  no   |  no
#         swiglu     |   2    |  yes  |  yes
#
#     If SwiGLU's behaviour comes from gating, it stands apart from the other three; if it
#     tracks degree, it pairs with relu2; if smoothness, with gelu. Only the full crossing
#     can tell which.
#
# (2) A matched comparator. Two stored RMSNorm ReLU² d8/bs32 baselines trained with different
#     code versions differ by ~0.009 bpb (an-vanilla-* 0.97477, an-ctrl-vanilla-* 0.96562),
#     and the d8 head-wise result pairs a head-wise model with a baseline from a much older
#     code version. Between code versions the SwiGLU d8 runs drifted by ~0.0088, more than the
#     +0.00729 head-wise cost reported, so that cost cannot be separated from drift. Training
#     every model here with one code version removes the drift from the comparison.
#
# 3 activations x 4 variants x 3 seeds = 36 runs. SwiGLU is not retrained: the 12 runs of
# run_norm_panel_swiglu_d8.sh used the same code version and complete the 4 x 4 x 3 block.
#
#   van   --pre-norm rms                                                RMSNorm
#   a1t   --pre-norm anchor --anchor-bound 1 --anchor-bound-form tanh   AnchorNorm (the default)
#   hwLR  --pre-norm rms --head-out-norm rms_learned                    head-wise RMSNorm
#   sand  --pre-norm rms --post-norm rms                                sandwich
# (head-wise RMSNorm with a learned gain, after Li et al.; sandwich = RMS post-norm on each
# branch.) Tags keep their original short names.
#
# Step counts differ between activations (SwiGLU auto-sizes to 1,944 steps, the 2-matrix MLPs
# to 1,920), so absolute BPB is not comparable across activations; only the paired margins
# within an activation are. The final summary checks that step counts match within each
# activation.
#
# ReLU² runs first because it carries purpose (2), so a partial run still answers whether the
# head-wise result holds.
#
# Runs 2-GPU DDP on GPUs 0 and 1 (CUDA_VISIBLE_DEVICES=0,1), one run at a time.
set -u
cd "${REPO_ROOT:-$(dirname "$0")/..}"

DEPTH=8; BS=32
SEEDS=( 42 123 456 )
ACTS=( relu2 gelu relu )
MODELS=(
  "van:--pre-norm rms"
  "a1t:--pre-norm anchor --anchor-bound 1 --anchor-bound-form tanh"
  "hwLR:--pre-norm rms --head-out-norm rms_learned"
  "sand:--pre-norm rms --post-norm rms"
)

LOGDIR=/tmp/an-activation-factorial-d${DEPTH}
mkdir -p "$LOGDIR"
MASTER="$LOGDIR/master.log"
: > "$MASTER"
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$MASTER"; }

log "=== activation factorial d${DEPTH}/bs${BS}: ${#ACTS[@]} acts x ${#MODELS[@]} models x ${#SEEDS[@]} seeds ==="
log "code version $(git rev-parse --short HEAD); the swiglu row comes from run_norm_panel_swiglu_d8.sh (same code version)"

for ACT in "${ACTS[@]}"; do
  for variant in "${MODELS[@]}"; do
    tag="${variant%%:*}"; flags="${variant#*:}"
    for SEED in "${SEEDS[@]}"; do
      name="an-rp37-${ACT}-${tag}-d${DEPTH}-bs${BS}-s${SEED}"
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
      n="an-rp37-${ACT}-${tag}-d${DEPTH}-bs${BS}-s${SEED}"
      L="$LOGDIR/${n}.log"
      b=$(grep -oiE "Minimum validation bpb: [0-9.]+" "$L" 2>/dev/null | tail -1 | grep -oE "[0-9.]+")
      s=$(grep -oE "skipped=[0-9]+" "$L" 2>/dev/null | tail -1 | grep -oE "[0-9]+$")
      t=$(grep -oE "step [0-9]+/[0-9]+" "$L" 2>/dev/null | tail -1 | cut -d/ -f2)
      echo "$n bpb=${b:-DIVERGED/NONE} skipped=${s:-0} steps=${t:-?}"
    done
  done
  # step-count equality within the activation -- margins are meaningless otherwise
  uniq_steps=$(for variant in "${MODELS[@]}"; do tag="${variant%%:*}"; for SEED in "${SEEDS[@]}"; do
      grep -oE "step [0-9]+/[0-9]+" "$LOGDIR/an-rp37-${ACT}-${tag}-d${DEPTH}-bs${BS}-s${SEED}.log" 2>/dev/null \
        | tail -1 | cut -d/ -f2; done; done | sort -u | tr '\n' ' ')
  echo "  step-count check [$ACT]: $uniq_steps  $([ "$(echo $uniq_steps | wc -w)" -eq 1 ] && echo OK || echo 'MISMATCH -- margins invalid')"
done
echo "=== TRAIN_DONE ==="
