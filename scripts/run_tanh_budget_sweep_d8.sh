#!/usr/bin/env bash
# Budget sweep around A=1 at d8, tanh form (part of Figure 4's A-family interpolation). It adds
# A in {0.5, 1.5, 2}, so the val bpb vs A curve has points on both sides of A=1. The A=0
# (RMSNorm), A=1 (tanh) and A=inf (unbounded) points at the same setting come from
# run_budget_grid_d8.sh (an-r20g-{van,a1t,ainf}-d8-bs16-s*). If A=1 beats both the tighter
# A=0.5 and the looser A=1.5 and A=2, it is a local optimum.
#
# tanh form: g = exp(A*tanh(log(r_t/r_0)/A)); A=1 => g in [1/e, e].
#   tanhA05 / tanhA15 / tanhA20 : --pre-norm anchor --anchor-bound {0.5, 1.5, 2}
#                                 --anchor-bound-form tanh   (both residual pre-norms anchored)
# 3 budgets x 3 seeds (42/123/456) = 9 runs, d8, --device-batch-size 16, --qk-norm rms, ReLU^2.
# Runs go one per GPU over the GPUs in GPUS, each GPU taking the next run as it frees up.
#   env: GPUS (default "0 1").
set -u
cd "${REPO_ROOT:-$(dirname "$0")/..}"

read -r -a GPULANES <<< "${GPUS:-0 1}"
LOGDIR=/tmp/an-tanh-budget-sweep-d8
mkdir -p "$LOGDIR"
MASTER="$LOGDIR/master.log"; : > "$MASTER"
QUEUE="$LOGDIR/queue.txt"; QLOCK="$LOGDIR/queue.lock"; : > "$QUEUE"
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$MASTER"; }

# tag -> A value (tag avoids '.' in run-name / checkpoint dirs)
declare -A AVAL=( [tanhA05]=0.5 [tanhA15]=1.5 [tanhA20]=2 )
TAGS=( tanhA05 tanhA15 tanhA20 )
SEEDS=( 42 123 456 )
for s in "${SEEDS[@]}"; do for t in "${TAGS[@]}"; do echo "$t|$s" >> "$QUEUE"; done; done
NJOBS=$(wc -l < "$QUEUE")

pop() { ( flock 200; job=$(head -1 "$QUEUE" 2>/dev/null); [ -n "$job" ] && sed -i '1d' "$QUEUE"; printf '%s' "$job" ) 200>"$QLOCK"; }

run() {  # gpu tag seed
  local gpu="$1" tag="$2" seed="$3" A="${AVAL[$2]}"
  local name="an-r20t-${tag}-d8-bs16-s${seed}" L="$LOGDIR/an-r20t-${tag}-d8-bs16-s${seed}.log"
  log ">>> START $name (GPU$gpu | tanh A=$A)"
  CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    uv run python -m scripts.base_train \
    --depth 8 --device-batch-size 16 --seed "$seed" --qk-norm rms \
    --pre-norm anchor --anchor-bound "$A" --anchor-bound-form tanh \
    --run-name "$name" > "$L" 2>&1
  local rc=$? bpb skip
  bpb=$(grep -oiE "Minimum validation bpb: [0-9.]+" "$L" | tail -1 | grep -oE "[0-9.]+")
  skip=$(grep -oiE "skipped=[0-9]+" "$L" | tail -1 | grep -oE "[0-9]+")
  log "<<< DONE  $name rc=$rc | bpb=${bpb:-NA} | skipped=${skip:-0}"
}

log "=== tanh budget sweep @ d8 — $NJOBS runs (A in 0.5/1.5/2 x 3 seeds), GPUs [${GPULANES[*]}] ==="
lane() { local gpu="$1" job t s; while :; do job=$(pop); [ -n "$job" ] || break; IFS='|' read -r t s <<< "$job"; run "$gpu" "$t" "$s"; done; }
PIDS=(); for gpu in "${GPULANES[@]}"; do lane "$gpu" & PIDS+=( $! ); done
wait "${PIDS[@]}"

log "=== tanh budget sweep complete ==="
echo; echo "===== tanh budget sweep (compare to an-r20g-{van,a1t,ainf} @ d8 bs16) ====="
grep "<<< DONE" "$MASTER" | sed -E 's/.*DONE  (an-\S+) rc=[0-9]+ \| (bpb=\S+) \| (skipped=[0-9]+)/\1 \2 \3/' | sort
