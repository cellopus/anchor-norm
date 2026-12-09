#!/usr/bin/env bash
# A d6 scout for the bounded (companded) AnchorNorm family, run before the d8 grid
# (run_budget_grid_d8.sh). Goals: (1) check the wiring and reproduce the endpoints end to end,
# (2) bracket where the best amplitude budget A lies before the three-seed d8 grid. Cheap and
# fast; one seed by default.
#
# Family (clip form): g_t = clamp(r_t/r_0, e^{-A}, e^{A}); A=0 gives RMSNorm, A=inf the
# unbounded model. The bound applies at both pre-norms, attention and MLP (--pre-norm anchor),
# so the sweep interpolates between RMSNorm (A=0) and the unbounded model (A=inf), and it caps
# the gain at the MLP pre-norm, where ReLU² makes large gains fragile. a1t is the tanh form at
# A=1 (g in [1/e, e]), AnchorNorm's default.
#
#   van  : --pre-norm rms                                  (true RMSNorm control)
#   a0   : --pre-norm anchor --anchor-bound 0              (clip A=0 ~ RMSNorm, an eps check)
#   a05  : --pre-norm anchor --anchor-bound 0.5            (clip)
#   a1   : --pre-norm anchor --anchor-bound 1              (clip,  g in [1/e,e])
#   a2   : --pre-norm anchor --anchor-bound 2              (clip)
#   a3   : --pre-norm anchor --anchor-bound 3              (clip)
#   ainf : --pre-norm anchor                               (A=inf, the unbounded model)
#   a1t  : --pre-norm anchor --anchor-bound 1 --anchor-bound-form tanh  (tanh form; AnchorNorm)
#
# Endpoint checks: a0 should match van up to eps; ainf is exactly the unbounded model (A=inf
# calls the plain anchor_norm). To bracket A, plot BPB against A; expect a0 ~ van to be worse
# than the interior values, and ainf may show the fragility. d6, device batch 32, --qk-norm
# rms, ReLU². SEEDS defaults to 42. GPUS (default "0") lists the GPUs to use; jobs are dealt
# round-robin, one queue per GPU.
# These runs predate the bounded default (A=1, tanh). Unless a variant sets them, they trained
# A=inf with the clip form; the launcher passes --anchor-bound inf --anchor-bound-form clip ahead
# of each variant's own flags to reproduce that (later flags win).
set -u
cd "${REPO_ROOT:-$(dirname "$0")/..}"

DEPTH=6; BS=${BS:-32}
SEEDS=( ${SEEDS:-42} )
read -r -a GPULANES <<< "${GPUS:-0}"
LOGDIR=/tmp/an-budget-scout-d${DEPTH}
mkdir -p "$LOGDIR"
MASTER="$LOGDIR/master.log"
: > "$MASTER"
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$MASTER"; }

declare -A ARGS=(
  [van]="--pre-norm rms"
  [a0]="--pre-norm anchor --anchor-bound 0"
  [a05]="--pre-norm anchor --anchor-bound 0.5"
  [a1]="--pre-norm anchor --anchor-bound 1"
  [a2]="--pre-norm anchor --anchor-bound 2"
  [a3]="--pre-norm anchor --anchor-bound 3"
  [ainf]="--pre-norm anchor"
  [a1t]="--pre-norm anchor --anchor-bound 1 --anchor-bound-form tanh"
)
CELLS=( van a0 a05 a1 a2 a3 ainf a1t )

run() {  # gpu cell seed
  local gpu="$1" cell="$2" seed="$3"
  local name="an-r20s-${cell}-d${DEPTH}-bs${BS}-s${seed}"
  local L="$LOGDIR/${name}.log"
  log ">>> START $name (GPU$gpu | ${ARGS[$cell]})"
  CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    uv run python -m scripts.base_train --anchor-bound inf --anchor-bound-form clip \
    --qk-norm rms ${ARGS[$cell]} \
    --depth "$DEPTH" --device-batch-size "$BS" --seed "$seed" --run-name "$name" \
    > "$L" 2>&1
  local rc=$? bpb skip
  bpb=$(grep -oiE "Minimum validation bpb: [0-9.]+" "$L" | tail -1 | grep -oE "[0-9.]+")
  skip=$(grep -oiE "skipped=[0-9]+" "$L" | tail -1 | grep -oE "[0-9]+")
  log "<<< DONE  $name rc=$rc | bpb=${bpb:-NA} | skipped=${skip:-0}"
}

# job list (cell x seed), round-robin across the chosen GPUs
JOBS=()
for s in "${SEEDS[@]}"; do for c in "${CELLS[@]}"; do JOBS+=( "$c|$s" ); done; done
log "=== d6 scout — ${#JOBS[@]} runs over GPUs [${GPULANES[*]}] ==="
lane() {  # laneidx
  local li="$1" gpu="${GPULANES[$1]}" n="${#GPULANES[@]}" i
  i="$li"
  while [ "$i" -lt "${#JOBS[@]}" ]; do
    IFS='|' read -r c s <<< "${JOBS[$i]}"
    run "$gpu" "$c" "$s"
    i=$(( i + n ))
  done
}
PIDS=()
for li in "${!GPULANES[@]}"; do lane "$li" & PIDS+=( $! ); done
wait "${PIDS[@]}"

log "=== d6 scout complete ==="
echo; echo "===== SCOUT SUMMARY (BPB vs A; a0~van, ainf=unbounded, a1t=tanh A=1) ====="
grep "<<< DONE" "$MASTER" | sed -E 's/.*<<< DONE  (an-\S+) rc=[0-9]+ \| (.*)/\1 | \2/'
