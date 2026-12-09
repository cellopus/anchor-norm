#!/usr/bin/env bash
# Anchored-site depth trend at d12 (read vs write penalties). Two costs of anchoring at the
# wrong site are predicted to change with depth in opposite ways:
#   - Anchoring the MLP pre-norm is a conditioning cost, proportional to CV(rho), the spread of
#     token norms at the MLP input. CV(rho) falls with depth, so this cost should fade.
#   - Anchoring the trunk norm after the attention add is a write cost: it damages the write
#     channel whatever the geometry, so it should persist with depth.
# At d8: MLP-only minus RMSNorm = +0.00174 (the MLP pre-norm cost); hybrid minus attention-only
# = +0.00925 (the trunk-norm cost). This launcher adds the d12 points, giving a two-point depth
# trend for each: at d12 the MLP pre-norm cost should shrink toward 0 while the trunk-norm cost
# holds.
#
# 4 models x 3 seeds, all trained here in one 2-GPU DDP setup so every margin is paired (no d12
# baseline from another launcher is mixed in). d12, --device-batch-size 32, --qk-norm rms,
# ReLU^2. Interleaved by seed so each seed's four runs finish together. A run that fails with an
# NCCL error is retried once. Cell names (part of the tags an-r1924-<cell>-d12-bs32-s<seed>):
#   vanilla : --pre-norm rms                                             RMSNorm
#   attn    : --pre-norm rms --pre-norm-attn anchor --pre-norm-mlp rms   attention-only
#   mlp     : --pre-norm rms --pre-norm-mlp anchor                       MLP pre-norm only
#   hybrid  : attn + --trunk-norm-mid anchor --trunk-norm-egress none    attention-only plus the
#                                          anchor as the trunk norm after the attention add
# Differences to read (d12 vs d8):
#   MLP pre-norm cost       = mlp - RMSNorm    (d8 +0.00174; predicted smaller at d12)
#   trunk-norm cost         = hybrid - attn    (d8 +0.00925; predicted about the same)
#   attention pre-norm gain = attn - RMSNorm   (d8 -0.00226; predicted about the same)
#
# Runs 2-GPU DDP on GPUs 0 and 1, one run at a time.
# These runs predate the bounded default (A=1) and trained the unbounded form; the launcher
# passes --anchor-bound inf ahead of each run's own flags for that reason.
set -u
cd "${REPO_ROOT:-$(dirname "$0")/..}"

DEPTH=12; BS=32
SEEDS=( 42 123 456 )
LOGDIR=/tmp/an-site-depth-d${DEPTH}
mkdir -p "$LOGDIR"
MASTER="$LOGDIR/master.log"
: > "$MASTER"
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$MASTER"; }

declare -A ARGS=(
  [vanilla]="--pre-norm rms"
  [attn]="--pre-norm rms --pre-norm-attn anchor --pre-norm-mlp rms"
  [mlp]="--pre-norm rms --pre-norm-mlp anchor"
  [hybrid]="--pre-norm rms --pre-norm-attn anchor --pre-norm-mlp rms --trunk-norm-mid anchor --trunk-norm-egress none"
)
CELLS=( vanilla attn mlp hybrid )

run() {  # cell seed
  local cell="$1" seed="$2"
  local name="an-r1924-${cell}-d${DEPTH}-bs${BS}-s${seed}"
  local L="$LOGDIR/${name}.log" rc bpb skip attempt
  for attempt in 1 2; do
    log ">>> START $name [attempt $attempt] (${ARGS[$cell]})"
    OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0,1 uv run python -m torch.distributed.run \
      --nproc-per-node=2 --rdzv-backend=c10d --rdzv-endpoint=localhost:0 \
      -m scripts.base_train --anchor-bound inf \
      --depth "$DEPTH" --device-batch-size "$BS" --seed "$seed" --qk-norm rms \
      ${ARGS[$cell]} --run-name "$name" \
      > "$L" 2>&1
    rc=$?
    bpb=$(grep -oiE "Minimum validation bpb: [0-9.]+" "$L" | tail -1 | grep -oE "[0-9.]+")
    if [ "$rc" -eq 0 ] && [ -n "$bpb" ]; then break; fi
    if grep -qiE "ncclUnhandled|DistBackendError|unhandled cuda error|NCCL error" "$L"; then
      log "!! $name attempt $attempt FAILED (NCCL transient, rc=$rc) — retry after 20s"; sleep 20; continue
    fi
    log "!! $name attempt $attempt FAILED (rc=$rc, non-NCCL) — not retrying"; break
  done
  skip=$(grep -oiE "skipped=[0-9]+" "$L" | tail -1 | grep -oE "[0-9]+")
  log "<<< DONE  $name rc=$rc | bpb=${bpb:-NA} | skipped=${skip:-0}"
}

log "=== site-depth test @ d${DEPTH}, 2-GPU DDP — 12 runs ==="
for S in "${SEEDS[@]}"; do
  for C in "${CELLS[@]}"; do run "$C" "$S"; done
  log "--- seed $S complete (all four cells) ---"
done
log "=== site-depth test complete ==="
echo; echo "===== SUMMARY: MLP pre-norm cost=mlp−RMSNorm (fades?), trunk-norm cost=hybrid−attn (persists?), attention pre-norm gain=attn−RMSNorm ====="
grep "<<< DONE" "$MASTER" | sed -E 's/.*<<< DONE  (an-\S+) rc=[0-9]+ \| (.*)/\1 | \2/'
