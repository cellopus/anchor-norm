#!/usr/bin/env bash
# Does a hybrid placement beat attention-only at d8? The hybrid anchors the attention pre-norm
# and the trunk norm after the attention add, keeps RMS at the QK norm and the MLP pre-norm, and
# has no other norm. It is attention-only plus an anchored trunk norm in the middle of the block,
# which tests the trunk norm after the attention add apart from the one at the block exit.
#   hybrid    : --pre-norm rms --pre-norm-attn anchor --pre-norm-mlp rms --qk-norm rms \
#               --trunk-norm-mid anchor --trunk-norm-egress none
#   attn-only : --pre-norm rms --pre-norm-attn anchor --pre-norm-mlp rms --qk-norm rms
# The two run side by side, hybrid on GPU 0 and attention-only on GPU 1, each on a single GPU at
# d8 with device batch 32: the same setup as the stored single-GPU d8 runs of
# run_prenorm_site_d8.sh and run_prenorm_site_baselines_d8.sh (RMSNorm 0.965623,
# attention-only 0.963359, both pre-norms anchored 0.964369). Attention-only is retrained here
# (tags end in -rerun) to pair with the hybrid by seed and to check that it reproduces ~0.96336.
# The contrast is hybrid minus attention-only: does the anchored trunk norm after the attention
# add help? The hybrid should be stable: the RMS QK norm and MLP pre-norm bound each token's
# scale, so every block keeps at least one per-token RMS bound.
# These runs predate the bounded default and trained the unbounded model; the launcher passes
# --anchor-bound inf ahead of each run's own flags to reproduce that.
set -u
cd "${REPO_ROOT:-$(dirname "$0")/..}"

SEEDS=( 42 123 456 )
LOGDIR=/tmp/an-hybrid-d8
mkdir -p "$LOGDIR"
MASTER="$LOGDIR/master.log"
: > "$MASTER"
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$MASTER"; }

run() {  # gpu name extra-args...
  local gpu="$1" name="$2"; shift 2
  log ">>> START $name (GPU$gpu)"
  CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=1 uv run python -m scripts.base_train --anchor-bound inf \
    --depth 8 --device-batch-size 32 --run-name "$name" "$@" \
    > "$LOGDIR/${name}.log" 2>&1
  local rc=$? L="$LOGDIR/${name}.log"
  local bpb=$(grep -oiE "Minimum validation bpb: [0-9.]+" "$L" | tail -1 | grep -oE "[0-9.]+")
  local skip=$(grep -oiE "skipped=[0-9]+" "$L" | tail -1 | grep -oE "[0-9]+")
  log "<<< DONE  $name rc=$rc | bpb=${bpb:-NA} | skipped=${skip:-0}"
}

HYBRID="--pre-norm rms --pre-norm-attn anchor --pre-norm-mlp rms --qk-norm rms --trunk-norm-mid anchor --trunk-norm-egress none"
ATTN="--pre-norm rms --pre-norm-attn anchor --pre-norm-mlp rms --qk-norm rms"

log "=== hybrid (attn-only + anchored mid trunk norm) vs attn-only @ d8, parallel single-GPU ==="
# GPU 0: hybrid x3
( for S in "${SEEDS[@]}"; do run 0 "an-hybrid-d8-bs32-s${S}" --seed "$S" $HYBRID; done ) &
P0=$!
# GPU 1: attention-only x3 (retrained, to pair by seed and to check reproduction)
( for S in "${SEEDS[@]}"; do run 1 "an-attnAN-d8-bs32-s${S}-rerun" --seed "$S" $ATTN; done ) &
P1=$!
wait $P0 $P1
log "=== hybrid d8 complete ==="
echo; echo "===== SUMMARY (hybrid - attn-only per seed; stored RMSNorm 0.965623 / attn-only 0.963359 / both 0.964369) ====="
grep "<<< DONE" "$MASTER" | sed -E 's/.*<<< DONE  (an-\S+) rc=[0-9]+ \| (.*)/\1 | \2/'
