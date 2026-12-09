#!/usr/bin/env bash
# Attention-only (anchor only the attention pre-norm) vs anchoring both pre-norms, at d10, plus
# one d12 rerun. The depth series is d8, d10 and d12; the d8 runs come from
# run_prenorm_site_d8.sh and the other d12 runs from run_attnonly_vs_both_d12d16.sh. This
# launcher:
#   (1) retrains the d12 both-pre-norms seed-42 run (tag suffix -rerun). Its first run hit an
#       anchor-fragility blowup with 382 skipped steps, specific to that run and most likely
#       nondeterministic; the rerun should be clean (~0.8703) and completes three clean d12
#       seeds for that model.
#   (2) trains d10 (width 640; device batch 32 fits), both pre-norms and attention-only, three
#       seeds, the intermediate depth.
#
#   both     : --pre-norm anchor
#   attn-only: --pre-norm rms --pre-norm-attn anchor --pre-norm-mlp rms
# Compare the paired attention-only minus both margin, which does not depend on the GPU count:
# d8 -0.00101 (single GPU), d10 from this launcher, d12 about +0.0004 on the clean seeds (a
# tie). Check the skip counts: a both run with many skips had another fragility event and should
# be rerun.
#
# Runs 2-GPU DDP on GPUs 0 and 1 (CUDA_VISIBLE_DEVICES=0,1), one run at a time, paired by seed.
# A run that fails with an NCCL error is retried once.
# These runs predate the bounded default and trained the unbounded model; the launcher passes
# --anchor-bound inf ahead of each run's own flags to reproduce that.
set -u
cd "${REPO_ROOT:-$(dirname "$0")/..}"

LOGDIR=/tmp/an-attnonly-vs-both-d10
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

log "=== d12-s42 rerun + d10 grid (attn-only vs both) ==="
# (1) rerun the d12 both-pre-norms seed 42
run "an-both-d12-bs32-s42-rerun" 12 32 42 --pre-norm anchor
# (2) d10 both + attn-only, interleaved per seed
for S in 42 123 456; do
  run "an-both-d10-bs32-s${S}"   10 32 "$S" --pre-norm anchor
  run "an-attnAN-d10-bs32-s${S}" 10 32 "$S" --pre-norm rms --pre-norm-attn anchor --pre-norm-mlp rms
done
log "=== d10 + d12-s42 rerun complete ==="
echo; echo "===== SUMMARY (attn-only - both per seed; d12 both s42-rerun should be clean ~0.8703) ====="
grep "<<< DONE" "$MASTER" | sed -E 's/.*<<< DONE  (an-\S+) rc=[0-9]+ \| (.*)/\1 | \2/'
