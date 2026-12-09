#!/usr/bin/env bash
# The d12 norm panel in one launcher: 18 runs (six models x three seeds), then probes.
#
# It trains the write-norm models of Table 2's four-variant panel at d12 (RMSNorm / head-wise /
# sandwich / AnchorNorm), the d12 GELU pair of the activation-scope ablation, and the two
# AnchorNorm-plus-write-norm models that complete the read x write grid. Table 2's RMSNorm and
# AnchorNorm models are the ReLU^2 pair of run_relu2_swiglu_d12.sh (an-rp40-relu2-{van,a1t}-*).
# Run tags keep their original short names: van = RMSNorm, a1t = AnchorNorm (A=1), hwLR =
# head-wise RMSNorm with a learned gain, sand = sandwich.
#
# Runs, in order (all --qk-norm rms; A1T = --pre-norm anchor --anchor-bound 1
# --anchor-bound-form tanh):
#   relu2 hwLR     --pre-norm rms --head-out-norm rms_learned   head-wise RMSNorm (Table 2)
#   relu2 sand     --pre-norm rms --post-norm rms               sandwich (Table 2)
#   gelu  van      --pre-norm rms                               RMSNorm under GELU
#   gelu  a1t      A1T                                          AnchorNorm under GELU
#   relu2 a1thw    A1T --head-out-norm rms_learned              AnchorNorm + head-wise write norm
#   relu2 a1tsand  A1T --post-norm rms                          AnchorNorm + sandwich write norm
# d12, --device-batch-size 32, seeds 42/123/456.
#
# The last two complete the read x write 2x3 at d12 (read: RMSNorm or AnchorNorm; write: none,
# head-wise or sandwich). Prediction, recorded before the runs: (a) sink suppression follows the
# write norm; (b) representation opening (H_min, p1) follows the read norm, whatever the write
# norm; (c) the sandwich's loss cost persists under AnchorNorm, because it comes from
# normalizing the write. (b) is the falsifiable part: if a1thw shows hwLR's collapsed p1 (~0.49
# at d8) rather than a1t's (~0.32), the read norm is not what opens the representation.
#
# All 18 runs must train for the same 2520 steps (the d12 horizon) for the margins to be
# comparable. ReLU^2 and GELU have the same parameter count, so the budget code gives both the
# same horizon (1920 steps at d8, 2520 at d12). After training, the step-count check writes the
# distinct final step counts of the 18 runs to the master log; it should show only 2520. It
# does not stop the launcher.
#
# The probes at the end run the sink probe, quant_eval --diagnose and compression_valley on the
# ReLU^2 read x write grid and on the GELU pair.
#
# Runs 2-GPU DDP on GPUs 0 and 1, one run at a time.
set -u
cd "${REPO_ROOT:-$(dirname "$0")/..}"

DEPTH=12; BS=32
SEEDS=( 42 123 456 )
A1T="--pre-norm anchor --anchor-bound 1 --anchor-bound-form tanh"
JOBS=(
  "relu2:hwLR:--pre-norm rms --head-out-norm rms_learned"
  "relu2:sand:--pre-norm rms --post-norm rms"
  "gelu:van:--pre-norm rms"
  "gelu:a1t:$A1T"
  "relu2:a1thw:$A1T --head-out-norm rms_learned"
  "relu2:a1tsand:$A1T --post-norm rms"
)

LOGDIR=/tmp/an-norm-panel-d12; mkdir -p "$LOGDIR"
MASTER="$LOGDIR/master.log"; : > "$MASTER"
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$MASTER"; }


for job in "${JOBS[@]}"; do
  ACT="${job%%:*}"; rest="${job#*:}"; tag="${rest%%:*}"; flags="${rest#*:}"
  for SEED in "${SEEDS[@]}"; do
    name="an-rp44-${ACT}-${tag}-d${DEPTH}-bs${BS}-s${SEED}"
    log ">>> START $name ($flags)"
    OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0,1 uv run python -m torch.distributed.run \
      --nproc-per-node=2 --rdzv-backend=c10d --rdzv-endpoint=localhost:0 \
      -m scripts.base_train \
      --mlp-activation "$ACT" --qk-norm rms $flags \
      --depth "$DEPTH" --device-batch-size "$BS" --seed "$SEED" \
      --run-name "$name" > "$LOGDIR/${name}.log" 2>&1
    rc=$?
    L="$LOGDIR/${name}.log"
    bpb=$(grep -oiE "Minimum validation bpb: [0-9.]+" "$L" | tail -1 | grep -oE "[0-9.]+")
    steps=$(grep -oE "step [0-9]+/[0-9]+" "$L" | tail -1 | cut -d/ -f2)
    sk=$(grep -oE "skipped=[0-9]+" "$L" | tail -1 | grep -oE "[0-9]+$")
    log "<<< DONE  $name rc=$rc bpb=${bpb:-DIVERGED/NONE} skipped=${sk:-0} steps=${steps:-?}"
  done
done

log "=== step-count check (must be 2520 everywhere, matching) ==="
for job in "${JOBS[@]}"; do
  ACT="${job%%:*}"; rest="${job#*:}"; tag="${rest%%:*}"
  for s in "${SEEDS[@]}"; do
    grep -oE "step [0-9]+/[0-9]+" "$LOGDIR/an-rp44-${ACT}-${tag}-d${DEPTH}-bs${BS}-s${s}.log" \
      2>/dev/null | tail -1 | cut -d/ -f2
  done
done | sort -u | tr '\n' ' ' | tee -a "$MASTER"; echo | tee -a "$MASTER"

# ---- probes: the read x write 2x3 at d12, RMSNorm and AnchorNorm included ----------
GRID=""; LB=""
for t in van a1t; do for s in "${SEEDS[@]}"; do
  GRID="$GRID an-rp40-relu2-${t}-d${DEPTH}-bs${BS}-s${s}"; LB="${LB:+$LB,}${t}${s}"; done; done
for t in hwLR sand a1thw a1tsand; do for s in "${SEEDS[@]}"; do
  GRID="$GRID an-rp44-relu2-${t}-d${DEPTH}-bs${BS}-s${s}"; LB="${LB:+$LB,}${t}${s}"; done; done
uv run python -m scripts.wild_sink_inhouse --tags $GRID --sink-mass
uv run python -m scripts.quant_eval --model-tags "$(echo $GRID | tr ' ' ',')" --labels "$LB" \
  --diagnose --out ${ANCHOR_NORM_MODEL_DIR:-$HOME/.cache/anchor_norm/models}/quant_eval/rp44_grid_relu2_d${DEPTH}.json
uv run python -m scripts.compression_valley --device cpu --tags $GRID

GEL=""; LBG=""
for t in van a1t; do for s in "${SEEDS[@]}"; do
  GEL="$GEL an-rp44-gelu-${t}-d${DEPTH}-bs${BS}-s${s}"; LBG="${LBG:+$LBG,}${t}${s}"; done; done
uv run python -m scripts.wild_sink_inhouse --tags $GEL --sink-mass
uv run python -m scripts.quant_eval --model-tags "$(echo $GEL | tr ' ' ',')" --labels "$LBG" \
  --diagnose --out ${ANCHOR_NORM_MODEL_DIR:-$HOME/.cache/anchor_norm/models}/quant_eval/rp44_gelu_d${DEPTH}.json
uv run python -m scripts.compression_valley --device cpu --tags $GEL

log "=== DONE ==="
