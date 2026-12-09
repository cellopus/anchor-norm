#!/usr/bin/env bash
# Read norm x QK norm with the write norm present, at d8: the in-house counterpart of Table 1's
# factor table (public models crossed by read / write / QK norm).
#
# The survey of public models shows the magnitude sink tracking the residual write norm, but
# with a write norm present the read x QK design is rank-deficient: every public family with a
# write norm also ships a QK norm, and in-house the only write-norm model was the sandwich
# (an-sandwich, read and QK norm both on). One corner cannot separate two factors.
#
# This completes the 2x2 over (read norm, QK norm) with the write norm held on (an RMS post-norm
# on each branch, Gemma's placement) and everything else as in scripts/run_sandwich_rms_d8.sh
# (d8, --device-batch-size 32, seeds 42/123/456), so an-sandwich-d8-bs32-s* is the (1,1) cell
# and is not re-run:
#
#   read qk   tag                          flags (all with --post-norm rms --trunk-norm none)
#    1   1    an-sandwich-d8-bs32-s*       --pre-norm rms  --qk-norm rms    (already trained)
#    1   0    an-rp32-r1w1q0-d8-bs32-s*    --pre-norm rms  --qk-norm none
#    0   1    an-rp32-r0w1q1-d8-bs32-s*    --pre-norm none --qk-norm rms
#    0   0    an-rp32-r0w1q0-d8-bs32-s*    --pre-norm none --qk-norm none
#
# Stability: `--pre-norm none` means each sublayer reads the raw residual stream. With only the
# branch post-norm the trunk still accumulates, so attention logits can grow unchecked, and the
# (0,0) cell removes the QK norm too, leaving no normalization on the query/key path. Divergence
# is possible and is itself a result: it would say the read norm matters for trainability
# rather than for sinks. Skipped steps are logged per run; read them alongside val bpb.
#
# Measures: best val bpb and skipped steps; then probe the magnitude sink and the valve with
#   uv run python -m scripts.wild_sink_inhouse --tags <tags> --sink-mass
#
# Runs 2-GPU DDP on GPUs 0 and 1, one run at a time.
set -u
cd "${REPO_ROOT:-$(dirname "$0")/..}"

DEPTH=8; BS=32
SEEDS=( 42 123 456 )

# tag_suffix : pre-norm : qk-norm
MODELS=(
  "r1w1q0:rms:none"
  "r0w1q1:none:rms"
  "r0w1q0:none:none"
)

LOGDIR=/tmp/an-write-factorial-d${DEPTH}
mkdir -p "$LOGDIR"
MASTER="$LOGDIR/master.log"
: > "$MASTER"
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$MASTER"; }

log "=== (read x qk) factorial at write=1, d${DEPTH}/bs${BS}, ${#SEEDS[@]} seeds ==="
log "    the (1,1) cell is an-sandwich-d${DEPTH}-bs${BS}-s* and is not re-run"

for variant in "${MODELS[@]}"; do
  IFS=: read -r suffix pre qk <<< "$variant"
  for SEED in "${SEEDS[@]}"; do
    name="an-rp32-${suffix}-d${DEPTH}-bs${BS}-s${SEED}"
    log ">>> START $name (pre=$pre post=rms trunk=none qk=$qk)"
    OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0,1 uv run python -m torch.distributed.run \
      --nproc-per-node=2 --rdzv-backend=c10d --rdzv-endpoint=localhost:0 \
      -m scripts.base_train \
      --pre-norm "$pre" --post-norm rms --trunk-norm none --qk-norm "$qk" \
      --depth "$DEPTH" --device-batch-size "$BS" --seed "$SEED" \
      --run-name "$name" \
      > "$LOGDIR/${name}.log" 2>&1
    rc=$?
    L="$LOGDIR/${name}.log"
    bpb=$(grep -oiE "Minimum validation bpb: [0-9.]+" "$L" | tail -1 | grep -oE "[0-9.]+")
    skipped=$(grep -oE "skipped=[0-9]+" "$L" | tail -1 | grep -oE "[0-9]+$")
    log "<<< DONE  $name rc=$rc bpb=${bpb:-NONE} skipped=${skipped:-0}"
  done
done

log "=== complete ==="
echo
echo "===== FINALS (read x qk at write=1; (1,1) = an-sandwich) ====="
for variant in "${MODELS[@]}"; do
  IFS=: read -r suffix _ _ <<< "$variant"
  for SEED in "${SEEDS[@]}"; do
    n="an-rp32-${suffix}-d${DEPTH}-bs${BS}-s${SEED}"
    L="$LOGDIR/${n}.log"
    b=$(grep -oiE "Minimum validation bpb: [0-9.]+" "$L" 2>/dev/null | tail -1 | grep -oE "[0-9.]+")
    s=$(grep -oE "skipped=[0-9]+" "$L" 2>/dev/null | tail -1 | grep -oE "[0-9]+$")
    echo "$n bpb=${b:-DIVERGED/NONE} skipped=${s:-0}"
  done
done
