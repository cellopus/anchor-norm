#!/usr/bin/env bash
# Two experiments on the bound, in one shared job queue over the GPUs. The fragility jobs are
# queued first (they are short), then the depth jobs.
#
# (A) Fragility. Does the bound separate the benefit from the fragility? Reruns the LR frontier
#     of the anchored Post-LN block (no pre-norm, the anchor as the trunk norm, --qk-norm rms,
#     ReLU², d8, seed 42, device batch 32), which the unbounded model breaks from 1.5x LR
#     (65, 1231 and 1648 skipped steps at 1.5x, 2x and 3x, divergence at 4x). The bounded tanh
#     form at A=1 should stay near 0 skips. Two variants (unbounded, A=1 tanh) x lr-mult
#     {1, 1.5, 2, 3, 4}; compare the skip counts.
#       an-r20f-postlnAN-*   : --pre-norm none --trunk-norm anchor           (unbounded)
#       an-r20f-postlnTANH-* : ... --anchor-bound 1 --anchor-bound-form tanh (A=1)
#
# (B) Depth. Does the d8 margin hold at d10 and d12, and does the unbounded model skip steps at
#     d12 that AnchorNorm avoids? RMSNorm, unbounded and AnchorNorm (A=1, tanh) at d10 and d12,
#     three seeds, device batch 16 (as in the d8 budget grid, run_budget_grid_d8.sh); compare
#     paired margins within a depth only.
#       an-r20d-van-*  : --pre-norm rms
#       an-r20d-ainf-* : --pre-norm anchor                                     (unbounded)
#       an-r20d-a1t-*  : --pre-norm anchor --anchor-bound 1 --anchor-bound-form tanh (AnchorNorm)
#
# One worker per GPU takes jobs from the queue, one run at a time per GPU (~30 GB each).
#   env: GPUS (default "0 1").
# These runs predate the bounded default. Runs that do not set the bound trained the unbounded
# model; the launcher passes --anchor-bound inf ahead of each run's own flags to reproduce that.
set -u
cd "${REPO_ROOT:-$(dirname "$0")/..}"

read -r -a GPULANES <<< "${GPUS:-0 1}"
LOGDIR=/tmp/an-bound-fragility-depth
mkdir -p "$LOGDIR"
MASTER="$LOGDIR/master.log"; : > "$MASTER"
QUEUE="$LOGDIR/queue.txt"; QLOCK="$LOGDIR/queue.lock"; : > "$QUEUE"
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$MASTER"; }

add() { printf '%s|||%s\n' "$1" "$2" >> "$QUEUE"; }   # name ||| cli-args

# (A) fragility frontier — d8/s42/bs32, anchored Post-LN (pre=none, trunk=anchor)
for lr in 1 1.5 2 3 4; do
  base="--depth 8 --device-batch-size 32 --seed 42 --qk-norm rms --pre-norm none --trunk-norm anchor --lr-mult $lr"
  add "an-r20f-postlnAN-lr${lr}-d8-s42"   "$base"
  add "an-r20f-postlnTANH-lr${lr}-d8-s42" "$base --anchor-bound 1 --anchor-bound-form tanh"
done

# (B) depth — d10 & d12, seeds 42/123/456, bs16
for d in 10 12; do
  for s in 42 123 456; do
    add "an-r20d-van-d${d}-s${s}"  "--depth $d --device-batch-size 16 --seed $s --qk-norm rms --pre-norm rms"
    add "an-r20d-ainf-d${d}-s${s}" "--depth $d --device-batch-size 16 --seed $s --qk-norm rms --pre-norm anchor"
    add "an-r20d-a1t-d${d}-s${s}"  "--depth $d --device-batch-size 16 --seed $s --qk-norm rms --pre-norm anchor --anchor-bound 1 --anchor-bound-form tanh"
  done
done
NJOBS=$(wc -l < "$QUEUE")

pop() { ( flock 200; job=$(head -1 "$QUEUE" 2>/dev/null); [ -n "$job" ] && sed -i '1d' "$QUEUE"; printf '%s' "$job" ) 200>"$QLOCK"; }

run() {  # gpu name args
  local gpu="$1" name="$2" args="$3" L="$LOGDIR/$2.log"
  log ">>> START $name (GPU$gpu | $args)"
  CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    uv run python -m scripts.base_train --anchor-bound inf $args --run-name "$name" > "$L" 2>&1
  local rc=$? bpb skip
  bpb=$(grep -oiE "Minimum validation bpb: [0-9.]+" "$L" | tail -1 | grep -oE "[0-9.]+")
  skip=$(grep -oiE "skipped=[0-9]+" "$L" | tail -1 | grep -oE "[0-9]+")
  log "<<< DONE  $name rc=$rc | bpb=${bpb:-NA} | skipped=${skip:-0}"
}

log "=== fragility + depth — $NJOBS jobs (10 fragility + 18 depth) over GPUs [${GPULANES[*]}] ==="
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

log "=== fragility + depth complete ==="
echo; echo "===== FRAGILITY (skips: unbounded should break >=1.5x, A=1 tanh should stay ~0) ====="
grep -hE "DONE  an-r20f-" "$MASTER" | sed -E 's/.*DONE  (an-\S+) rc=[0-9]+ \| (bpb=\S+) \| (skipped=[0-9]+)/\1 \2 \3/' | sort
echo; echo "===== DEPTH (van / ainf / a1t at d10,d12) ====="
grep -hE "DONE  an-r20d-" "$MASTER" | sed -E 's/.*DONE  (an-\S+) rc=[0-9]+ \| (bpb=\S+) \| (skipped=[0-9]+)/\1 \2 \3/' | sort
