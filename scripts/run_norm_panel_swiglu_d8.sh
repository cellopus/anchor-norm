#!/usr/bin/env bash
# The four-variant norm panel at d8 under a gated MLP (SwiGLU): RMSNorm, AnchorNorm (A=1),
# head-wise RMSNorm and sandwich, three seeds each.
#
# Why SwiGLU: the amplification step that head-wise RMSNorm (Li et al.) targets is specific to
# gated MLPs. They identify large-norm rows of W_gate/W_up and measure "the cosine similarity
# between the normalized input token and the gate weight column vector (opening the gate)". The
# primary models use ReLU^2, which has no gate, so that mechanism cannot operate there, and that
# is where head-wise RMSNorm cost +0.0073. SwiGLU is the setting where the mechanism is live,
# and so the fair test of head-wise RMSNorm.
#
# It is also a re-test of AnchorNorm: all margins so far are on ReLU^2, whose square amplifies
# exactly the per-token magnitude AnchorNorm preserves. If the margin came from that
# interaction, it should shrink under a gated, degree-1 activation.
#
# Runs (all --mlp-activation swiglu --qk-norm rms; tags keep their original short names):
#   an-rp36-van-d8-bs32-s*   --pre-norm rms                                         RMSNorm
#   an-rp36-a1t-d8-bs32-s*   --pre-norm anchor --anchor-bound 1 --anchor-bound-form tanh
#                                                                                   AnchorNorm
#   an-rp36-hwLR-d8-bs32-s*  --pre-norm rms --head-out-norm rms_learned   head-wise RMSNorm
#   an-rp36-sand-d8-bs32-s*  --pre-norm rms --post-norm rms               sandwich
# d8, --device-batch-size 32, seeds 42/123/456.
#
# The SwiGLU pair of run_swiglu_pair_d8.sh (an-vanilla-swiglu / an-pan-swiglu) is not reused:
# it trained the unbounded model, on one GPU, at an earlier code version. All four models here
# are trained together so the comparison is internally consistent.
#
# SwiGLU's budget gives a different step count from ReLU^2's (1944 vs 1920), so absolute val bpb
# is not comparable across activations; only the paired margins within SwiGLU are. The finals
# block lists each run's best val bpb and skipped steps; it does not check step counts.
#
# Runs 2-GPU DDP on GPUs 0 and 1, one run at a time.
set -u
cd "${REPO_ROOT:-$(dirname "$0")/..}"

DEPTH=8; BS=32
SEEDS=( 42 123 456 )
# tag : extra flags
MODELS=(
  "van:--pre-norm rms"
  "a1t:--pre-norm anchor --anchor-bound 1 --anchor-bound-form tanh"
  "hwLR:--pre-norm rms --head-out-norm rms_learned"
  "sand:--pre-norm rms --post-norm rms"
)

LOGDIR=/tmp/an-norm-panel-swiglu-d${DEPTH}
mkdir -p "$LOGDIR"
MASTER="$LOGDIR/master.log"
: > "$MASTER"
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$MASTER"; }

log "=== SwiGLU d${DEPTH}/bs${BS}: ${#MODELS[@]} models x ${#SEEDS[@]} seeds ==="

for variant in "${MODELS[@]}"; do
  tag="${variant%%:*}"; flags="${variant#*:}"
  for SEED in "${SEEDS[@]}"; do
    name="an-rp36-${tag}-d${DEPTH}-bs${BS}-s${SEED}"
    log ">>> START $name ($flags)"
    OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0,1 uv run python -m torch.distributed.run \
      --nproc-per-node=2 --rdzv-backend=c10d --rdzv-endpoint=localhost:0 \
      -m scripts.base_train \
      --mlp-activation swiglu --qk-norm rms $flags \
      --depth "$DEPTH" --device-batch-size "$BS" --seed "$SEED" \
      --run-name "$name" \
      > "$LOGDIR/${name}.log" 2>&1
    rc=$?
    L="$LOGDIR/${name}.log"
    bpb=$(grep -oiE "Minimum validation bpb: [0-9.]+" "$L" | tail -1 | grep -oE "[0-9.]+")
    skipped=$(grep -oE "skipped=[0-9]+" "$L" | tail -1 | grep -oE "[0-9]+$")
    log "<<< DONE  $name rc=$rc bpb=${bpb:-DIVERGED/NONE} skipped=${skipped:-0}"
  done
done

log "=== complete ==="
echo
echo "===== FINALS (within-SwiGLU paired margins only; not comparable to ReLU²) ====="
for variant in "${MODELS[@]}"; do
  tag="${variant%%:*}"
  for SEED in "${SEEDS[@]}"; do
    n="an-rp36-${tag}-d${DEPTH}-bs${BS}-s${SEED}"
    L="$LOGDIR/${n}.log"
    b=$(grep -oiE "Minimum validation bpb: [0-9.]+" "$L" 2>/dev/null | tail -1 | grep -oE "[0-9.]+")
    s=$(grep -oE "skipped=[0-9]+" "$L" 2>/dev/null | tail -1 | grep -oE "[0-9]+$")
    echo "$n bpb=${b:-DIVERGED/NONE} skipped=${s:-0}"
  done
done
