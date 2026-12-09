#!/usr/bin/env bash
# Sink emergence at d12, seed 42: RMSNorm and AnchorNorm (A=1) retrained with a checkpoint every
# 100 steps, so the sink measures can be replayed over training (the training-dynamics result:
# the valve, the attention mass on position 0, rises before the magnitude sink).
#
# van and a1t use the flags of the matching an-r20d-{van,a1t}-d12-s42 runs of
# run_bound_fragility_depth.sh (its d10/d12 block) plus --save-every, so their finals are
# comparable to those runs. That launcher also passes --anchor-bound inf ahead of each run's
# flags, which changes neither an RMSNorm run nor one that sets --anchor-bound 1.
#
#   van  = RMSNorm (A=0)     --pre-norm rms                       the sink should grow
#   a1t  = AnchorNorm (A=1)  --pre-norm anchor --anchor-bound 1 --anchor-bound-form tanh
#                                                                 the sink should not grow
#   ainf                     --pre-norm anchor
#          The tag says A=inf, but the run passes no --anchor-bound, so it trains the default
#          A=1 (tanh): its stored runs are a second A=1 replicate, not the unbounded model
#          (unlike an-r20d-ainf-*, which did train it). The tag matches the stored checkpoints,
#          so it is kept.
#   All three: --depth 12 --device-batch-size 16 --seed 42 --qk-norm rms --save-every 100.
#
# Question: does the attention mass on position 0 rise before the magnitude sink, and does a1t
# follow van's early attention curve while its magnitude stays flat?
#
# Replay after training:
#   uv run python -m scripts.wild_sink_inhouse \
#     --tags an-r26-van-d12-s42 an-r26-a1t-d12-s42 an-r26-ainf-d12-s42 --steps all
#
# ~2 GPU-h per run. Runs go one per GPU over the GPUs in GPUS, each GPU taking the next run as
# it frees up: ~4 h wall clock for the three runs on two GPUs. Disk ~46 GB.
#   env: GPUS (default "0 1").
set -u
cd "${REPO_ROOT:-$(dirname "$0")/..}"

read -r -a GPULANES <<< "${GPUS:-0 1}"
LOGDIR=/tmp/an-sink-emergence-d12-s42
mkdir -p "$LOGDIR"
MASTER="$LOGDIR/master.log"; : > "$MASTER"
QUEUE="$LOGDIR/queue.txt"; QLOCK="$LOGDIR/queue.lock"; : > "$QUEUE"
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$MASTER"; }

add() { printf '%s|||%s\n' "$1" "$2" >> "$QUEUE"; }   # name ||| cli-args

# Checkpoint stride: 2520 steps / 100 => ~26 checkpoints per run. The public training
# ladders put most of the sink's growth early in log-token space, hence the fine stride.
SAVE_EVERY=100
BASE="--depth 12 --device-batch-size 16 --seed 42 --qk-norm rms --save-every $SAVE_EVERY"

# Queue order: van and a1t start first, one per GPU; ainf runs on whichever GPU frees up first.
add "an-r26-van-d12-s42"  "$BASE --pre-norm rms"
add "an-r26-a1t-d12-s42"  "$BASE --pre-norm anchor --anchor-bound 1 --anchor-bound-form tanh"
add "an-r26-ainf-d12-s42" "$BASE --pre-norm anchor"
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

log "=== sink emergence d12 — $NJOBS jobs (three d12 runs, seed 42, save-every $SAVE_EVERY) over GPUs [${GPULANES[*]}] ==="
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

log "=== sink emergence d12 complete ==="
echo; echo "===== FINALS (compare bpb against an-r20d-{van,a1t}-d12-s42 as a recipe check) ====="
grep -hE "DONE  an-r26-" "$MASTER" | sed -E 's/.*DONE  (an-\S+) rc=[0-9]+ \| (bpb=\S+) \| (skipped=[0-9]+) \| (ckpts=[0-9]+)/\1 \2 \3 \4/' | sort
