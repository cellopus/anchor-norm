#!/usr/bin/env bash
# Sink emergence at d12, seeds 123 and 456: the same three models and flags as
# run_sink_emergence_d12_s42.sh, which extends the seed-42 result to three seeds. At seed 42 the
# valve (attention mass on position 0) reached half its rise ~192 steps before the magnitude
# sink, and AnchorNorm followed RMSNorm's early attention curve while its magnitude never grew.
#
# The van and a1t runs of both seeds are queued ahead of the ainf runs. ainf passes no
# --anchor-bound and trains the default A=1, so its runs are a further A=1 replicate (see
# run_sink_emergence_d12_s42.sh).
#   All: --depth 12 --device-batch-size 16 --seed <seed> --qk-norm rms --save-every 100, and
#   van --pre-norm rms; a1t --pre-norm anchor --anchor-bound 1 --anchor-bound-form tanh;
#   ainf --pre-norm anchor.
#
# 6 runs x ~80 min ~= 8 GPU-h; runs go one per GPU over the GPUs in GPUS, ~4 h wall clock on
# two GPUs. Disk ~94 GB.
#   env: GPUS (default "0 1"), SEEDS (default "123 456").
set -u
cd "${REPO_ROOT:-$(dirname "$0")/..}"

read -r -a GPULANES <<< "${GPUS:-0 1}"
read -r -a SEEDLIST <<< "${SEEDS:-123 456}"
LOGDIR=/tmp/an-sink-emergence-d12-seeds
mkdir -p "$LOGDIR"
MASTER="$LOGDIR/master.log"; : > "$MASTER"
QUEUE="$LOGDIR/queue.txt"; QLOCK="$LOGDIR/queue.lock"; : > "$QUEUE"
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$MASTER"; }

add() { printf '%s|||%s\n' "$1" "$2" >> "$QUEUE"; }

SAVE_EVERY=100
base_args() { echo "--depth 12 --device-batch-size 16 --seed $1 --qk-norm rms --save-every $SAVE_EVERY"; }

# van and a1t first (both seeds), then ainf.
for s in "${SEEDLIST[@]}"; do
  add "an-r26-van-d12-s${s}" "$(base_args "$s") --pre-norm rms"
  add "an-r26-a1t-d12-s${s}" "$(base_args "$s") --pre-norm anchor --anchor-bound 1 --anchor-bound-form tanh"
done
for s in "${SEEDLIST[@]}"; do
  add "an-r26-ainf-d12-s${s}" "$(base_args "$s") --pre-norm anchor"
done
NJOBS=$(wc -l < "$QUEUE")

pop() { ( flock 200; job=$(head -1 "$QUEUE" 2>/dev/null); [ -n "$job" ] && sed -i '1d' "$QUEUE"; printf '%s' "$job" ) 200>"$QLOCK"; }

run() {  # gpu name args
  local gpu="$1" name="$2" args="$3" L="$LOGDIR/$2.log"
  log ">>> START $name (GPU$gpu | $args)"
  CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    uv run python -m scripts.base_train $args --run-name "$name" > "$L" 2>&1
  local rc=$? bpb skip nckpt
  bpb=$(grep -oiE "Minimum validation bpb: [0-9.]+" "$L" | tail -1 | grep -oE "[0-9.]+")
  skip=$(grep -oiE "skipped=[0-9]+" "$L" | tail -1 | grep -oE "[0-9]+")
  nckpt=$(ls "${ANCHOR_NORM_MODEL_DIR:-$HOME/.cache/anchor_norm/models}/base_checkpoints/$name"/*.pt 2>/dev/null | wc -l)
  log "<<< DONE  $name rc=$rc | bpb=${bpb:-NA} | skipped=${skip:-0} | ckpts=${nckpt}"
}

log "=== sink emergence d12 seeds — $NJOBS jobs (seeds ${SEEDLIST[*]}) over GPUs [${GPULANES[*]}] ==="
lane() {
  local gpu="$1" job name args
  while :; do
    job=$(pop); [ -n "$job" ] || break
    name="${job%%|||*}"; args="${job##*|||}"
    run "$gpu" "$name" "$args"
  done
}
PIDS=(); for gpu in "${GPULANES[@]}"; do lane "$gpu" & PIDS+=( $! ); done
wait "${PIDS[@]}"

log "=== sink emergence d12 seeds complete ==="
echo; echo "===== FINALS (compare margins against seed 42) ====="
grep -hE "DONE  an-r26-" "$MASTER" | sed -E 's/.*DONE  (an-\S+) rc=[0-9]+ \| (bpb=\S+) \| (skipped=[0-9]+) \| (ckpts=[0-9]+)/\1 \2 \3 \4/' | sort
