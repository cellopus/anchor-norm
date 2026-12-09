#!/usr/bin/env bash
# Does the activation decide the AnchorNorm margin through gating or through homogeneity? A 2x2
# at d8.
#
# The d8 activation sweep (run_activation_factorial_d8.sh, run_norm_panel_swiglu_d8.sh; d8,
# device batch 32, 3 seeds, AnchorNorm minus matched RMSNorm, paired):
#
#     relu    -0.00263   ReLU keeps the margin       (homogeneous, degree 1, pointwise)
#     relu2   -0.00214   ReLU² keeps it, t=-6.3      (homogeneous, degree 2, pointwise)
#     gelu    -0.00039   GELU loses it, t=-0.7       (scale-anchored, pointwise)
#     swiglu  +0.00012   SwiGLU loses it, t=+0.4     (scale-anchored, gated)
#
# Only exact positive homogeneity separates {relu, relu2} from {gelu, swiglu}. Degree does not
# (relu is degree 1, relu2 degree 2, and both keep the margin). Rectified vs smooth is a proxy
# that happens to coincide. Gated vs pointwise fails on gelu. With no biases anywhere in
# `anchor_norm/core/mlp.py`, relu and relu2 satisfy f(cz) = c^k f(z) exactly, while gelu and
# silu carry an intrinsic scale. Checked numerically: fitting k gives 1.0000 for relu and 2.0000
# for relu2 and reglu with zero residual, while gelu, swiglu and geglu leave ~0.4 relative error.
#
# Mechanism: AnchorNorm hands the MLP a per-token gain ĝ_t ∈ [1/e, e]. A homogeneous MLP passes
# it on as a clean factor ĝ_t^k; a scale-anchored one puts tokens of different scale on
# different parts of its curve, so the signal becomes distortion and the network's cheapest
# response is to learn it away.
#
# The discriminating variant. `reglu` = down( ReLU(x·W_gate) ⊙ (x·W_up) ) is gated and exactly
# homogeneous of degree 2, the one cell the other activations leave empty:
#
#                 | homogeneous          | scale-anchored
#     pointwise   | relu2 (keeps)        | gelu (loses)
#     gated       | reglu (run here)     | swiglu (loses), geglu (run here)
#
#   If the margin returns on reglu, homogeneity is what matters and gating is not.
#   If it stays gone, gating matters after all and the homogeneity pattern is a coincidence.
#
# reglu has the same 3-matrix gated structure as swiglu, so it auto-sizes to the same hidden
# width, parameter count and step count (1,944 steps). reglu vs swiglu is therefore an exactly
# matched contrast that varies only the gate function. geglu (GELU gate) is the control: it
# differs from reglu only in the gate nonlinearity, and from swiglu only in which smooth gate it
# uses, so it separates the gate function's homogeneity from anything else about the 3-matrix
# structure.
#
#   van  : --pre-norm rms                                                (RMSNorm)
#   a1t  : --pre-norm anchor --anchor-bound 1 --anchor-bound-form tanh   (AnchorNorm)
# 2 activations x 2 variants x 3 seeds = 12 runs. The probes after training ask the same
# question of the geometry: do the sink and the W8A8 damage track gating or homogeneity?
#
# Runs 2-GPU DDP on GPUs 0 and 1 (CUDA_VISIBLE_DEVICES=0,1), one run at a time.
set -u
cd "${REPO_ROOT:-$(dirname "$0")/..}"

DEPTH=8; BS=32
SEEDS=( 42 123 456 )
ACTS=( reglu geglu )
MODELS=(
  "van:--pre-norm rms"
  "a1t:--pre-norm anchor --anchor-bound 1 --anchor-bound-form tanh"
)

LOGDIR=/tmp/an-gated-homogeneity-d${DEPTH}
mkdir -p "$LOGDIR"
MASTER="$LOGDIR/master.log"
: > "$MASTER"
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$MASTER"; }

log "=== homogeneity 2x2 d${DEPTH}/bs${BS}: ${#ACTS[@]} acts x ${#MODELS[@]} models x ${#SEEDS[@]} seeds ==="
log "code version $(git rev-parse --short HEAD)"

for ACT in "${ACTS[@]}"; do
  for variant in "${MODELS[@]}"; do
    tag="${variant%%:*}"; flags="${variant#*:}"
    for SEED in "${SEEDS[@]}"; do
      name="an-rp39-${ACT}-${tag}-d${DEPTH}-bs${BS}-s${SEED}"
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
echo "===== FINALS (paired margins WITHIN an activation only) ====="
for ACT in "${ACTS[@]}"; do
  echo "--- $ACT ---"
  for variant in "${MODELS[@]}"; do
    tag="${variant%%:*}"
    for SEED in "${SEEDS[@]}"; do
      n="an-rp39-${ACT}-${tag}-d${DEPTH}-bs${BS}-s${SEED}"
      L="$LOGDIR/${n}.log"
      b=$(grep -oiE "Minimum validation bpb: [0-9.]+" "$L" 2>/dev/null | tail -1 | grep -oE "[0-9.]+")
      s=$(grep -oE "skipped=[0-9]+" "$L" 2>/dev/null | tail -1 | grep -oE "[0-9]+$")
      t=$(grep -oE "step [0-9]+/[0-9]+" "$L" 2>/dev/null | tail -1 | cut -d/ -f2)
      echo "$n bpb=${b:-DIVERGED/NONE} skipped=${s:-0} steps=${t:-?}"
    done
  done
  uniq_steps=$(for variant in "${MODELS[@]}"; do tag="${variant%%:*}"; for SEED in "${SEEDS[@]}"; do
      grep -oE "step [0-9]+/[0-9]+" "$LOGDIR/an-rp39-${ACT}-${tag}-d${DEPTH}-bs${BS}-s${SEED}.log" 2>/dev/null \
        | tail -1 | cut -d/ -f2; done; done | sort -u | tr '\n' ' ')
  echo "  step-count check [$ACT]: $uniq_steps  $([ "$(echo $uniq_steps | wc -w)" -eq 1 ] && echo OK || echo 'MISMATCH -- margins invalid')"
done
echo "  (reglu/geglu should both read 1944 = swiglu's horizon, making reglu-vs-swiglu exactly matched)"
echo "=== TRAIN_DONE ==="

# ---- multi-axis probes: does the sink/W8A8 geometry track gating or homogeneity? -----
ALL=""
for ACT in "${ACTS[@]}"; do for t in van a1t; do for s in "${SEEDS[@]}"; do
  ALL="$ALL an-rp39-${ACT}-${t}-d${DEPTH}-bs${BS}-s${s}"
done; done; done
uv run python -m scripts.wild_sink_inhouse --tags $ALL --sink-mass
echo "=== SINK_DONE ==="

for ACT in "${ACTS[@]}"; do
  mt=""; lb=""
  for t in van a1t; do for s in "${SEEDS[@]}"; do
    mt="${mt:+$mt,}an-rp39-${ACT}-${t}-d${DEPTH}-bs${BS}-s${s}"
    lb="${lb:+$lb,}${t}${s}"
  done; done
  echo "########## quant_eval [$ACT] ##########"
  uv run python -m scripts.quant_eval --model-tags "$mt" --labels "$lb" --diagnose \
    --out ${ANCHOR_NORM_MODEL_DIR:-$HOME/.cache/anchor_norm/models}/quant_eval/rp39_${ACT}_d${DEPTH}.json
  echo
done

# ---- compression valley on the s42 pairs (scripts/compression_valley.py): homogeneity too? ----
uv run python -m scripts.compression_valley --tags \
  an-rp39-reglu-van-d${DEPTH}-bs${BS}-s42 an-rp39-reglu-a1t-d${DEPTH}-bs${BS}-s42 \
  an-rp39-geglu-van-d${DEPTH}-bs${BS}-s42 an-rp39-geglu-a1t-d${DEPTH}-bs${BS}-s42
echo "=== DONE ==="
