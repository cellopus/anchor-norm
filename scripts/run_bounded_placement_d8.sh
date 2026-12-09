#!/usr/bin/env bash
# Does the bound improve the other residual placements of the anchor? Unbounded, the anchor as
# the branch post-norm (+0.0028) and as the trunk norm, i.e. Post-LN (+0.0113), were both worse
# than RMSNorm. Bounding makes the anchored Post-LN block stable (0 skips up to 4x LR, block A
# of run_bound_fragility_depth.sh) and slightly better at the recipe LR. At the recipe LR, where
# neither form skips steps, does bounding improve the quality of these placements, or is their
# cost due to the placement alone? Each placement is trained bounded (the default, tanh, A=1)
# and unbounded (--anchor-bound inf), paired with RMSNorm, d8, device batch 32, --qk-norm rms,
# ReLU², three seeds. (The pre-norm placement is covered by the other launchers.)
#
#   van      : --pre-norm rms                                      (RMSNorm)
#   postBnd  : --pre-norm rms --post-norm anchor                   (bounded post-norm, tanh A=1)
#   postUnb  : --pre-norm rms --post-norm anchor --anchor-bound inf   (unbounded post-norm)
#   trunkBnd : --pre-norm rms --trunk-norm anchor                  (bounded Post-LN)
#   trunkUnb : --pre-norm rms --trunk-norm anchor --anchor-bound inf  (unbounded Post-LN)
# Compare (paired with van): post, bound effect = postBnd - postUnb; trunk, bound effect =
# trunkBnd - trunkUnb. Compare margins within this launcher only. One worker per GPU takes jobs
# from a shared queue.
#   env: GPUS (default "0 1"), BS (default 32).
set -u
cd "${REPO_ROOT:-$(dirname "$0")/..}"

DEPTH=8; BS=${BS:-32}
read -r -a GPULANES <<< "${GPUS:-0 1}"
SEEDS=( 42 123 456 )
LOGDIR=/tmp/an-bounded-placement-d${DEPTH}
mkdir -p "$LOGDIR"
MASTER="$LOGDIR/master.log"; : > "$MASTER"
QUEUE="$LOGDIR/queue.txt"; QLOCK="$LOGDIR/queue.lock"; : > "$QUEUE"
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$MASTER"; }

declare -A ARGS=(
  [van]="--pre-norm rms"
  [postBnd]="--pre-norm rms --post-norm anchor"
  [postUnb]="--pre-norm rms --post-norm anchor --anchor-bound inf"
  [trunkBnd]="--pre-norm rms --trunk-norm anchor"
  [trunkUnb]="--pre-norm rms --trunk-norm anchor --anchor-bound inf"
)
CELLS=( van postBnd postUnb trunkBnd trunkUnb )
for s in "${SEEDS[@]}"; do for c in "${CELLS[@]}"; do echo "$c|$s" >> "$QUEUE"; done; done
NJOBS=$(wc -l < "$QUEUE")

pop() { ( flock 200; job=$(head -1 "$QUEUE" 2>/dev/null); [ -n "$job" ] && sed -i '1d' "$QUEUE"; printf '%s' "$job" ) 200>"$QLOCK"; }
run() {  # gpu cell seed
  local gpu="$1" cell="$2" seed="$3" name="an-r21p-$2-d${DEPTH}-bs${BS}-s$3" L
  L="$LOGDIR/an-r21p-$2-d${DEPTH}-bs${BS}-s$3.log"
  log ">>> START $name (GPU$gpu | ${ARGS[$cell]})"
  CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    uv run python -m scripts.base_train --depth "$DEPTH" --device-batch-size "$BS" --seed "$seed" \
    --qk-norm rms ${ARGS[$cell]} --run-name "$name" > "$L" 2>&1
  local rc=$? bpb skip
  bpb=$(grep -oiE "Minimum validation bpb: [0-9.]+" "$L" | tail -1 | grep -oE "[0-9.]+")
  skip=$(grep -oiE "skipped=[0-9]+" "$L" | tail -1 | grep -oE "[0-9]+")
  log "<<< DONE  $name rc=$rc | bpb=${bpb:-NA} | skipped=${skip:-0}"
}
log "=== placement bounded-vs-unbounded @ d${DEPTH} — $NJOBS runs, GPUs [${GPULANES[*]}] ==="
lane() { local gpu="$1" job c s; while :; do job=$(pop); [ -n "$job" ] || break; IFS='|' read -r c s <<< "$job"; run "$gpu" "$c" "$s"; done; }
PIDS=(); for gpu in "${GPULANES[@]}"; do lane "$gpu" & PIDS+=( $! ); done
wait "${PIDS[@]}"
log "=== placement complete ==="
echo; echo "===== placement (bounded vs unbounded vs RMSNorm) ====="
grep "<<< DONE" "$MASTER" | sed -E 's/.*DONE  (an-\S+) rc=[0-9]+ \| (bpb=\S+) \| (skipped=[0-9]+)/\1 \2 \3/' | sort
