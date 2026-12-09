#!/usr/bin/env bash
# Attention-only (anchor only the attention pre-norm) vs anchoring both pre-norms, at d12 and
# d16. At d8, anchoring only the attention pre-norm beat anchoring both (against RMSNorm:
# attention-only -0.00226, both -0.00125). Does that hold with depth?
#
# Both variants are trained here, paired by seed, instead of being compared with stored runs: a
# d12 seed-42 RMSNorm control reproduced the stored d12 baseline only to 0.872233 vs 0.87259
# (~0.0004 apart, likely from a change in the software environment), too far to mix stored and
# new runs.
#   both     : --pre-norm anchor
#   attn-only: --pre-norm rms --pre-norm-attn anchor --pre-norm-mlp rms
# Each (depth, seed) trains both, then attention-only, so each paired margin lands together.
# For reference only (not mixed in): stored d12 both 0.87051 / 0.86984 / 0.87088; stored d16
# both 0.800006 / 0.799560 / 0.799041; the d12 s42 RMSNorm control 0.872233.
#
# Runs 2-GPU DDP on GPUs 0 and 1 (CUDA_VISIBLE_DEVICES=0,1), one run at a time, with each
# depth's device batch (d12 32, d16 16). A run that fails with an NCCL error is retried once.
# These runs predate the bounded default and trained the unbounded model; the launcher passes
# --anchor-bound inf ahead of each run's own flags to reproduce that.
set -u
cd "${REPO_ROOT:-$(dirname "$0")/..}"

SEEDS=( 42 123 456 )
DEPTHS=( "12 32" "16 16" )   # "depth device_batch_size"
LOGDIR=/tmp/an-attnonly-vs-both-d12d16
mkdir -p "$LOGDIR"
MASTER="$LOGDIR/master.log"
: > "$MASTER"
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$MASTER"; }

run() {  # name depth bs seed extra-args...
  local name="$1" depth="$2" bs="$3" seed="$4"; shift 4
  local L="$LOGDIR/${name}.log" rc bpb skip attempt
  for attempt in 1 2; do
    log ">>> START $name (d$depth bs$bs s$seed) [attempt $attempt]"
    OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0,1 uv run python -m torch.distributed.run \
      --nproc-per-node=2 --rdzv-backend=c10d --rdzv-endpoint=localhost:0 \
      -m scripts.base_train --anchor-bound inf \
      --depth "$depth" --device-batch-size "$bs" --seed "$seed" --qk-norm rms \
      --run-name "$name" "$@" \
      > "$L" 2>&1
    rc=$?
    bpb=$(grep -oiE "Minimum validation bpb: [0-9.]+" "$L" | tail -1 | grep -oE "[0-9.]+")
    if [ "$rc" -eq 0 ] && [ -n "$bpb" ]; then break; fi
    if grep -qiE "ncclUnhandled|DistBackendError|unhandled cuda error|NCCL error" "$L"; then
      log "!! $name attempt $attempt FAILED (NCCL transient, rc=$rc) — retrying after 20s"; sleep 20; continue
    fi
    log "!! $name attempt $attempt FAILED (rc=$rc, non-NCCL) — not retrying"; break
  done
  skip=$(grep -oiE "skipped=[0-9]+" "$L" | tail -1 | grep -oE "[0-9]+")
  log "<<< DONE  $name rc=$rc | bpb=${bpb:-NA} | skipped=${skip:-0}"
}

log "=== attn-only vs both @ d12/d16, 2-GPU DDP, paired by seed ==="
for dpair in "${DEPTHS[@]}"; do
  read -r D B <<< "$dpair"
  for S in "${SEEDS[@]}"; do
    run "an-both-d${D}-bs${B}-s${S}"    "$D" "$B" "$S" --pre-norm anchor
    run "an-attnAN-d${D}-bs${B}-s${S}"  "$D" "$B" "$S" --pre-norm rms --pre-norm-attn anchor --pre-norm-mlp rms
  done
done
log "=== attn-only vs both d12/d16 complete ==="
echo; echo "===== SUMMARY (per seed: attn-only - both is the claim; <0 => attn-only wins) ====="
grep "<<< DONE" "$MASTER" | sed -E 's/.*<<< DONE  (an-\S+) rc=[0-9]+ \| (.*)/\1 | \2/'
