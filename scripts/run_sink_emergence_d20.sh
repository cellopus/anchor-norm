#!/usr/bin/env bash
# Sink emergence at d20 (0.48B), seed 42, with checkpoints log-spaced in tokens: which clock
# governs sink formation?
#
# At d12 (3 seeds, 9 of 9 runs) the valve (attention mass on position 0) reaches half its rise
# ~169 steps before the magnitude sink. d20's different horizon separates three candidate
# clocks:
#
#   d12 crossings: valve 201M tokens, magnitude 302M tokens (lead 101M).
#   d20 runs 4980 steps x 1.049M tokens/step = 5.22B tokens (twice d12's tokens per step, from
#   the muP batch scaling), so the three clocks predict the valve crossing at:
#
#     token clock     201M tokens  = d20 step 192
#     step clock      403M tokens  = d20 step 384
#     fraction clock  796M tokens  = d20 step 759
#
#   These are one doubling apart, hence a log grid rather than a fixed stride: log spacing gives
#   the same relative resolution (~3 grid points) at whichever clock is right, while a linear
#   100-step stride would leave the token clock's lead (96 steps) shorter than one stride. The
#   public training ladders favour the token clock: aligning them on absolute tokens collapses
#   them far better (3.3-5.4x spread) than aligning on fraction of horizon (4.4-20.6x).
#
# The natural Chinchilla horizon is kept (not matched to d12): the differing budget is what
# separates the clocks, and it keeps this d20 comparable to the paper's other d20 results.
#
# Models: RMSNorm and AnchorNorm (A=1) only, as in the paper's d20 pair. Seed 42 only, read
# asymmetrically (decided before the runs): a positive normalised lead confirms the d12 result;
# a null or negative one does not refute it and would need 3 seeds to settle.
#   van --pre-norm rms; a1t --pre-norm anchor --anchor-bound 1 --anchor-bound-form tanh
#   Both: --depth 20 --device-batch-size 16 --seed 42 --qk-norm rms --save-steps <GRID below>
#
# Cost: ~21 GPU-h per run (d20 is ~15.6x d12's FLOPs), ~42 GPU-h for the pair, ~21 h wall
# clock with one run per GPU. Disk ~156 GB.
#   env: GPUS (default "0 1").
set -u
cd "${REPO_ROOT:-$(dirname "$0")/..}"

read -r -a GPULANES <<< "${GPUS:-0 1}"
LOGDIR=/tmp/an-sink-emergence-d20
mkdir -p "$LOGDIR"
MASTER="$LOGDIR/master.log"; : > "$MASTER"
QUEUE="$LOGDIR/queue.txt"; QLOCK="$LOGDIR/queue.lock"; : > "$QUEUE"
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$MASTER"; }
add() { printf '%s|||%s\n' "$1" "$2" >> "$QUEUE"; }

# Quarter-octave (4 checkpoints per doubling) in tokens, 8M -> 5.22B, plus the final step.
GRID="8,9,11,13,15,18,22,26,31,36,43,51,61,73,86,103,122,145,173,205,244,290,345,411,488,581,691,821,977,1161,1381,1642,1953,2323,2762,3285,3906,4645,4980"

BASE="--depth 20 --device-batch-size 16 --seed 42 --qk-norm rms --save-steps $GRID"
add "an-r26-van-d20-s42" "$BASE --pre-norm rms"
add "an-r26-a1t-d20-s42" "$BASE --pre-norm anchor --anchor-bound 1 --anchor-bound-form tanh"
NJOBS=$(wc -l < "$QUEUE")

pop() { ( flock 200; job=$(head -1 "$QUEUE" 2>/dev/null); [ -n "$job" ] && sed -i '1d' "$QUEUE"; printf '%s' "$job" ) 200>"$QLOCK"; }

run() {  # gpu name args
  local gpu="$1" name="$2" args="$3" L="$LOGDIR/$2.log"
  log ">>> START $name (GPU$gpu)"
  CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    uv run python -m scripts.base_train $args --run-name "$name" > "$L" 2>&1
  local rc=$? bpb skip nckpt
  bpb=$(grep -oiE "Minimum validation bpb: [0-9.]+" "$L" | tail -1 | grep -oE "[0-9.]+")
  skip=$(grep -oiE "skipped=[0-9]+" "$L" | tail -1 | grep -oE "[0-9]+")
  nckpt=$(ls "${ANCHOR_NORM_MODEL_DIR:-$HOME/.cache/anchor_norm/models}/base_checkpoints/$name"/*.pt 2>/dev/null | wc -l)
  log "<<< DONE  $name rc=$rc | bpb=${bpb:-NA} | skipped=${skip:-0} | ckpts=${nckpt}"
}

log "=== sink emergence d20 — $NJOBS jobs, 39-point log-token grid, over GPUs [${GPULANES[*]}] ==="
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

log "=== sink emergence d20 complete ==="
echo; echo "===== FINALS (compare against an-vanilla-d20-s42 / an-a1t-d20-s42) ====="
grep -hE "DONE  an-r26-" "$MASTER" | sed -E 's/.*DONE  (an-\S+) rc=[0-9]+ \| (bpb=\S+) \| (skipped=[0-9]+) \| (ckpts=[0-9]+)/\1 \2 \3 \4/' | sort
echo; echo "Replay:  uv run python -m scripts.wild_sink_inhouse --tags an-r26-van-d20-s42 an-r26-a1t-d20-s42 --steps all --sink-mass --device cuda"
