#!/usr/bin/env bash
# Does AnchorNorm still beat RMSNorm when position 0 is not the BOS token?
#
# BOS-aligned packing puts `<|bos|>` at position 0 of every training sequence, so in our models
# position 0 and the BOS token are the same thing. Public models separate the two: Qwen3 (no BOS
# in its vocabulary) shows that position 0 alone can carry a valve, and our models show that the
# token alone does too (BOS draws more attention at positions >= 1000 than at position 0).
#
# AnchorNorm's divisor is rms(x_0). Under `--packing stream` position 0 holds arbitrary content,
# so the anchor's RMS depends on the content and is no longer the same in every sequence, and
# the fixed-point argument (the anchor's RMS is a model constant) no longer applies. This pair
# measures whether the margin survives:
#
#   van = RMSNorm (A=0)     --pre-norm rms
#   a1t = AnchorNorm (A=1)  --pre-norm anchor --anchor-bound 1 --anchor-bound-form tanh
#
# Both use --depth 12 --device-batch-size 16 --qk-norm rms --packing stream, seed $SEED. The
# flags are those of run_sink_emergence_d12_s42.sh's van and a1t runs except `--packing stream`
# (and no `--save-every`), so the best-fit counterparts `an-r26-{van,a1t}-d12-s42` are the
# matched control. Absolute val bpb is not comparable across packing modes (stream packing
# crops no tokens and its rows are not document-aligned); only the paired margin within a
# packing mode is, read against the best-fit margin of -0.00170 at this seed.
#
# How to read it:
#   margin survives (~-0.002 to -0.003)  -> the anchor does not need BOS; the benefit rests on
#                                           position 0's structural role.
#   margin collapses or reverses         -> the benefit needs an input-independent anchor, and
#                                           the method is scoped to BOS-aligned packing.
#
# ~2 GPU-h per run; the two runs go one per GPU in parallel (~2 h wall clock).
#   env: GPUS (default "0 1"), SEED (default 42).
set -u
cd "${REPO_ROOT:-$(dirname "$0")/..}"

read -r -a GPULANES <<< "${GPUS:-0 1}"
SEED="${SEED:-42}"
LOGDIR=/tmp/an-nobos-d12
mkdir -p "$LOGDIR"
MASTER="$LOGDIR/master.log"; : > "$MASTER"
QUEUE="$LOGDIR/queue.txt"; QLOCK="$LOGDIR/queue.lock"; : > "$QUEUE"
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$MASTER"; }

add() { printf '%s|||%s\n' "$1" "$2" >> "$QUEUE"; }   # name ||| cli-args

BASE="--depth 12 --device-batch-size 16 --seed $SEED --qk-norm rms --packing stream"

add "an-nobos-van-d12-s$SEED" "$BASE --pre-norm rms"
add "an-nobos-a1t-d12-s$SEED" "$BASE --pre-norm anchor --anchor-bound 1 --anchor-bound-form tanh"
NJOBS=$(wc -l < "$QUEUE")

pop() { ( flock 200; job=$(head -1 "$QUEUE" 2>/dev/null); [ -n "$job" ] && sed -i '1d' "$QUEUE"; printf '%s' "$job" ) 200>"$QLOCK"; }

run() {  # gpu name args
  local gpu="$1" name="$2" args="$3" L="$LOGDIR/$2.log"
  log ">>> START $name (GPU$gpu | $args)"
  CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    uv run python -m scripts.base_train $args --run-name "$name" > "$L" 2>&1
  local rc=$? bpb skip
  bpb=$(grep -oiE "Minimum validation bpb: [0-9.]+" "$L" | tail -1 | grep -oE "[0-9.]+")
  skip=$(grep -oiE "skipped=[0-9]+" "$L" | tail -1 | grep -oE "[0-9]+")
  log "<<< DONE  $name rc=$rc | bpb=${bpb:-NA} | skipped=${skip:-0}"
}

log "=== no-BOS packing — $NJOBS jobs (d12 pair, seed $SEED, --packing stream) over GPUs [${GPULANES[*]}] ==="
lane() {  # gpu
  local gpu="$1" job name args
  while :; do
    job=$(pop); [ -n "$job" ] || break
    name="${job%%|||*}"; args="${job##*|||}"
    run "$gpu" "$name" "$args"
  done
}
PIDS=(); for gpu in "${GPULANES[@]}"; do lane "$gpu" & PIDS+=( $! ); done
wait "${PIDS[@]}"

log "=== complete ==="
echo; echo "===== FINALS (compare the paired margin only; best-fit margin at s42 = -0.00170) ====="
grep -hE "DONE  an-nobos-" "$MASTER" | sed -E 's/.*DONE  (an-\S+) rc=[0-9]+ \| (bpb=\S+) \| (skipped=[0-9]+)/\1 \2 \3/' | sort
