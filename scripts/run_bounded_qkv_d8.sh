#!/usr/bin/env bash
# Does the bound fix the anchor sites over the head-dim axis that hurt when unbounded, the QK
# norm and the value norm? The bound applies there too (default tanh, A=1; --anchor-bound inf
# is unbounded).
#
# QK norm: unbounded, adding an anchored QK norm to the anchored pre-norm cost +0.00429. A
#   bounded QK gain (g in [1/e, e]) perturbs the pre-softmax logits far less, so the harm on the
#   score path should shrink, perhaps to zero. Compare fullBnd - preBnd (bounded) with
#   fullUnb - preUnb (unbounded, ~+0.0043).
# Value norm: unbounded, raw V beat an anchored value norm, which beat an RMS value norm. A
#   bounded anchored value norm might beat raw V. Compare vAncBnd - van (raw V).
#
#   van     : --pre-norm rms                                    (RMSNorm, raw V; base for both)
#   preBnd  : --pre-norm anchor                                 (AnchorNorm)
#   fullBnd : --pre-norm anchor --qk-norm anchor                (AnchorNorm + bounded QK anchor)
#   preUnb  : --pre-norm anchor --anchor-bound inf              (unbounded)
#   fullUnb : --pre-norm anchor --qk-norm anchor --anchor-bound inf  (unbounded, anchored QK)
#   vAncBnd : --pre-norm rms --v-norm anchor                    (bounded anchored value norm)
#   vAncUnb : --pre-norm rms --v-norm anchor --anchor-bound inf (unbounded anchored value norm)
#   vRms    : --pre-norm rms --v-norm rms                       (RMS value norm, the worst control)
# 8 cells x 3 seeds = 24 runs, d8, device batch 32, ReLU², RMS QK norm unless a cell sets
# --qk-norm. One worker per GPU takes jobs from a shared queue.
#   env: GPUS (default "0 1"), BS (default 32).
set -u
cd "${REPO_ROOT:-$(dirname "$0")/..}"

DEPTH=8; BS=${BS:-32}
read -r -a GPULANES <<< "${GPUS:-0 1}"
SEEDS=( 42 123 456 )
LOGDIR=/tmp/an-bounded-qkv-d${DEPTH}
mkdir -p "$LOGDIR"
MASTER="$LOGDIR/master.log"; : > "$MASTER"
QUEUE="$LOGDIR/queue.txt"; QLOCK="$LOGDIR/queue.lock"; : > "$QUEUE"
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$MASTER"; }

declare -A ARGS=(
  [van]="--pre-norm rms"
  [preBnd]="--pre-norm anchor"
  [fullBnd]="--pre-norm anchor --qk-norm anchor"
  [preUnb]="--pre-norm anchor --anchor-bound inf"
  [fullUnb]="--pre-norm anchor --qk-norm anchor --anchor-bound inf"
  [vAncBnd]="--pre-norm rms --v-norm anchor"
  [vAncUnb]="--pre-norm rms --v-norm anchor --anchor-bound inf"
  [vRms]="--pre-norm rms --v-norm rms"
)
CELLS=( van preBnd fullBnd preUnb fullUnb vAncBnd vAncUnb vRms )
for s in "${SEEDS[@]}"; do for c in "${CELLS[@]}"; do echo "$c|$s" >> "$QUEUE"; done; done
NJOBS=$(wc -l < "$QUEUE")

pop() { ( flock 200; job=$(head -1 "$QUEUE" 2>/dev/null); [ -n "$job" ] && sed -i '1d' "$QUEUE"; printf '%s' "$job" ) 200>"$QLOCK"; }
run() {  # gpu cell seed
  local gpu="$1" cell="$2" seed="$3" name="an-r21q-$2-d${DEPTH}-bs${BS}-s$3" L
  L="$LOGDIR/an-r21q-$2-d${DEPTH}-bs${BS}-s$3.log"
  log ">>> START $name (GPU$gpu | ${ARGS[$cell]})"
  CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    uv run python -m scripts.base_train --depth "$DEPTH" --device-batch-size "$BS" --seed "$seed" \
    ${ARGS[$cell]} --run-name "$name" > "$L" 2>&1
  local rc=$? bpb skip
  bpb=$(grep -oiE "Minimum validation bpb: [0-9.]+" "$L" | tail -1 | grep -oE "[0-9.]+")
  skip=$(grep -oiE "skipped=[0-9]+" "$L" | tail -1 | grep -oE "[0-9]+")
  log "<<< DONE  $name rc=$rc | bpb=${bpb:-NA} | skipped=${skip:-0}"
}
log "=== bounded QK + V @ d${DEPTH} — $NJOBS runs, GPUs [${GPULANES[*]}] ==="
lane() { local gpu="$1" job c s; while :; do job=$(pop); [ -n "$job" ] || break; IFS='|' read -r c s <<< "$job"; run "$gpu" "$c" "$s"; done; }
PIDS=(); for gpu in "${GPULANES[@]}"; do lane "$gpu" & PIDS+=( $! ); done
wait "${PIDS[@]}"
log "=== bounded QK + V complete ==="
echo; echo "===== bounded QK + V (bounded vs unbounded) ====="
grep "<<< DONE" "$MASTER" | sed -E 's/.*DONE  (an-\S+) rc=[0-9]+ \| (bpb=\S+) \| (skipped=[0-9]+)/\1 \2 \3/' | sort
