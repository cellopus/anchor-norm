#!/usr/bin/env bash
# The d8 amplitude-budget grid for the bounded (companded) AnchorNorm family: val BPB against
# the budget A, three seeds, paired by seed, plus the choice of form at A=1 (clip vs tanh). The
# d6 scout (run_budget_scout_d6.sh) checked the wiring and the endpoints but was a single seed
# dominated by noise; this grid settles the ordering over A with paired seeds.
#
# Family (clip form): g_t = clamp(r_t/r_0, e^{-A}, e^{A}). A=0 is RMSNorm (van); A=inf is the
# unbounded model (ainf). The bound applies at both pre-norms, attention and MLP (--pre-norm
# anchor), so the sweep interpolates between RMSNorm and the unbounded model, and it caps the
# gain that reaches the ReLU² MLP.
#
#   van  : --pre-norm rms                                  (A=0, RMSNorm, the paired control)
#   a05  : --pre-norm anchor --anchor-bound 0.5            (clip)
#   a1   : --pre-norm anchor --anchor-bound 1              (clip,  g in [1/e,e])
#   a2   : --pre-norm anchor --anchor-bound 2              (clip)
#   a3   : --pre-norm anchor --anchor-bound 3              (clip)
#   ainf : --pre-norm anchor                               (A=inf, the unbounded model)
#   a1t  : --pre-norm anchor --anchor-bound 1 --anchor-bound-form tanh  (tanh form; AnchorNorm)
#
# Compare (paired, per seed, against van):
#   - the shape over A: does an interior A beat both RMSNorm (van) and the unbounded model (ainf)?
#   - the form at A=1: a1t vs a1 (smooth tanh vs hard clip), and both vs ainf.
#   - fragility: does ainf skip steps that the bounded cells avoid? (Mild at d8; the stronger
#     test is at d12, in block B of run_bound_fragility_depth.sh, but the skips are logged here.)
#
# d8, --qk-norm rms, ReLU². Device batch 16 by default, so two runs can share a GPU. Every cell
# uses the same batch, so paired margins are valid within this grid; do not mix in the levels of
# the batch-32 runs. One GPU per run; jobs are dealt round-robin, one queue per GPU.
#   env: BS (default 16), GPUS (default "0 1"), SEEDS (default "42 123 456").
# These runs predate the bounded default (A=1, tanh). Unless a variant sets them, they trained
# A=inf with the clip form; the launcher passes --anchor-bound inf --anchor-bound-form clip ahead
# of each variant's own flags to reproduce that (later flags win).
set -u
cd "${REPO_ROOT:-$(dirname "$0")/..}"

DEPTH=8; BS=${BS:-16}
SEEDS=( ${SEEDS:-42 123 456} )
read -r -a GPULANES <<< "${GPUS:-0 1}"
LOGDIR=/tmp/an-budget-grid-d${DEPTH}
mkdir -p "$LOGDIR"
MASTER="$LOGDIR/master.log"
: > "$MASTER"
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$MASTER"; }

declare -A ARGS=(
  [van]="--pre-norm rms"
  [a05]="--pre-norm anchor --anchor-bound 0.5"
  [a1]="--pre-norm anchor --anchor-bound 1"
  [a2]="--pre-norm anchor --anchor-bound 2"
  [a3]="--pre-norm anchor --anchor-bound 3"
  [ainf]="--pre-norm anchor"
  [a1t]="--pre-norm anchor --anchor-bound 1 --anchor-bound-form tanh"
)
CELLS=( van a05 a1 a2 a3 ainf a1t )

run() {  # gpu cell seed
  local gpu="$1" cell="$2" seed="$3"
  local name="an-r20g-${cell}-d${DEPTH}-bs${BS}-s${seed}"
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

# job list: seed-major (each seed's paired set lands together), round-robin over the GPUs
JOBS=()
for s in "${SEEDS[@]}"; do for c in "${CELLS[@]}"; do JOBS+=( "$c|$s" ); done; done
log "=== d8 grid — ${#JOBS[@]} runs (${#CELLS[@]} cells x ${#SEEDS[@]} seeds), bs${BS}, GPUs [${GPULANES[*]}] ==="
lane() {  # laneidx
  local li="$1" gpu="${GPULANES[$1]}" n="${#GPULANES[@]}" i="$1"
  while [ "$i" -lt "${#JOBS[@]}" ]; do
    IFS='|' read -r c s <<< "${JOBS[$i]}"
    run "$gpu" "$c" "$s"
    i=$(( i + n ))
  done
}
PIDS=()
for li in "${!GPULANES[@]}"; do lane "$li" & PIDS+=( $! ); done
wait "${PIDS[@]}"

log "=== d8 grid complete ==="
echo; echo "===== d8 GRID SUMMARY (BPB vs A; van=RMSNorm, ainf=unbounded, a1t=tanh A=1) ====="
grep "<<< DONE" "$MASTER" | sed -E 's/.*<<< DONE  (an-\S+) rc=[0-9]+ \| (.*)/\1 | \2/'
