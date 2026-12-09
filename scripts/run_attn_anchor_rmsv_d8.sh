#!/usr/bin/env bash
# Anchor the attention pre-norm but use an RMS value norm (d8).
# With an RMS QK norm the attention scores are computed on the sphere and do not see a token's
# magnitude, so the benefit of an anchored attention pre-norm can reach the loss only through
# the value path: attention mixes value vectors whose magnitude carries g_t = ρ_t/ρ_a. An RMS
# norm on each value vector (--v-norm rms) strips that magnitude and should erase the benefit.
# (The anchored input is rmsnorm(x)·g_t with g_t a per-token scalar. The RMS QK norm removes g_t
# from the scores and the RMS value norm removes it from the values, so with both, the anchored
# and the RMS attention pre-norm feed identical directions everywhere and the benefit is ~0.)
#
# A 2x2, all trained here on single GPUs and paired by seed:
#   attention pre-norm ∈ {rms, anchor}  ×  value norm ∈ {none (raw V), rms}
#   fixed: RMS MLP pre-norm, RMS QK norm, ReLU², d8, device batch 32.
#
#   van       : --pre-norm rms                                            --v-norm none
#   vanRMSV   : --pre-norm rms                                            --v-norm rms
#   attn      : --pre-norm rms --pre-norm-attn anchor --pre-norm-mlp rms  --v-norm none
#   attnRMSV  : --pre-norm rms --pre-norm-attn anchor --pre-norm-mlp rms  --v-norm rms
#
# Compare:
#   D_raw       = attn − van          (the attention-anchor benefit with raw V; expect ≈ −0.0023)
#   D_rmsv      = attnRMSV − vanRMSV  (the benefit with an RMS value norm; prediction ≈ 0)
#   interaction = D_rmsv − D_raw      (expect ≈ +0.0023 if the benefit goes through V)
# 12 runs (4 cells × 3 seeds), dealt alternately to GPU 0 and GPU 1, one GPU per run.
# These runs predate the bounded default and trained the unbounded model; the launcher passes
# --anchor-bound inf ahead of each run's own flags to reproduce that.
set -u
cd "${REPO_ROOT:-$(dirname "$0")/..}"

DEPTH=8; BS=32
SEEDS=( 42 123 456 )
LOGDIR=/tmp/an-attn-anchor-rmsv-d${DEPTH}
mkdir -p "$LOGDIR"
MASTER="$LOGDIR/master.log"
: > "$MASTER"
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$MASTER"; }

# cell-tag | norm args (v-norm appended per row)
declare -A ARGS=(
  [van]="--pre-norm rms --v-norm none"
  [vanRMSV]="--pre-norm rms --v-norm rms"
  [attn]="--pre-norm rms --pre-norm-attn anchor --pre-norm-mlp rms --v-norm none"
  [attnRMSV]="--pre-norm rms --pre-norm-attn anchor --pre-norm-mlp rms --v-norm rms"
)
CELLS=( van vanRMSV attn attnRMSV )

run() {  # gpu cell seed
  local gpu="$1" cell="$2" seed="$3"
  local name="an-r193-${cell}-d${DEPTH}-bs${BS}-s${seed}"
  log ">>> START $name (GPU$gpu | ${ARGS[$cell]})"
  CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=1 uv run python -m scripts.base_train --anchor-bound inf \
    --qk-norm rms ${ARGS[$cell]} \
    --depth "$DEPTH" --device-batch-size "$BS" --seed "$seed" --run-name "$name" \
    > "$LOGDIR/${name}.log" 2>&1
  local rc=$? L="$LOGDIR/${name}.log"
  local bpb=$(grep -oiE "Minimum validation bpb: [0-9.]+" "$L" | tail -1 | grep -oE "[0-9.]+")
  local skip=$(grep -oiE "skipped=[0-9]+" "$L" | tail -1 | grep -oE "[0-9]+")
  log "<<< DONE  $name rc=$rc | bpb=${bpb:-NA} | skipped=${skip:-0}"
}

# build the 12-job list (cell × seed), split round-robin into two GPU queues
JOBS=()
for s in "${SEEDS[@]}"; do for c in "${CELLS[@]}"; do JOBS+=( "$c|$s" ); done; done

log "=== attention anchor × RMS-V 2×2 @ d${DEPTH} — ${#JOBS[@]} runs, 2 GPU queues ==="
lane() {  # gpu start
  local gpu="$1" i="$2"
  while [ "$i" -lt "${#JOBS[@]}" ]; do
    IFS='|' read -r c s <<< "${JOBS[$i]}"
    run "$gpu" "$c" "$s"
    i=$(( i + 2 ))
  done
}
lane 0 0 &  P0=$!
lane 1 1 &  P1=$!
wait $P0 $P1

log "=== complete ==="
echo; echo "===== SUMMARY (RMS-V 2×2): D_raw=attn−van, D_rmsv=attnRMSV−vanRMSV; expect D_rmsv≈0 ====="
grep "<<< DONE" "$MASTER" | sed -E 's/.*<<< DONE  (an-\S+) rc=[0-9]+ \| (.*)/\1 | \2/'
