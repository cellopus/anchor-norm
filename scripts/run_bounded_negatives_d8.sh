#!/usr/bin/env bash
# Do three negative results of the unbounded model still hold under the bounded default
# (AnchorNorm, tanh, A=1)? The bound caps harm that comes from large gains, but should not
# change harm that comes from where the anchor sits or which kind of sublayer reads it, so
# these are expected to mostly hold. Each case is trained bounded and unbounded
# (--anchor-bound inf), d8, three seeds, --qk-norm rms. Device batch 16, so these runs can share
# the GPUs (a second process per GPU) with the batch-32 runs of run_bounded_qkv_d8.sh.
#
# r4* : the hybrid of run_hybrid_d8.sh, attention-only plus an anchored trunk norm after the
#       attention add (+0.0092 worse, unbounded). Compare hyb - attn, bounded vs unbounded.
# r5* : anchoring only the MLP pre-norm (+0.0017 worse, unbounded). Compare mlp - van, bounded
#       vs unbounded.
# r6* : GELU, where the margin is gone. Does bounded AnchorNorm bring it back? Expected no: the
#       smooth activation erases the signal, which is a loss of benefit, not fragility. (SwiGLU
#       behaves like GELU, so GELU stands for both.)
# Cells without --anchor-bound use the bounded default; tags keep their original short names
# (van = RMSNorm, Bnd = bounded, Unb = unbounded).
#   env: GPUS (default "0 1"), BS (default 16).
set -u
cd "${REPO_ROOT:-$(dirname "$0")/..}"

DEPTH=8; BS=${BS:-16}
read -r -a GPULANES <<< "${GPUS:-0 1}"
SEEDS=( 42 123 456 )
LOGDIR=/tmp/an-bounded-negatives-d${DEPTH}
mkdir -p "$LOGDIR"
MASTER="$LOGDIR/master.log"; : > "$MASTER"
QUEUE="$LOGDIR/queue.txt"; QLOCK="$LOGDIR/queue.lock"; : > "$QUEUE"
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$MASTER"; }

declare -A ARGS=(
  # hybrid: attention-only ± an anchored trunk norm after the attention add, bounded vs unbounded
  [r4attnBnd]="--pre-norm rms --pre-norm-attn anchor --pre-norm-mlp rms"
  [r4hybBnd]="--pre-norm rms --pre-norm-attn anchor --pre-norm-mlp rms --trunk-norm-mid anchor --trunk-norm-egress none"
  [r4attnUnb]="--pre-norm rms --pre-norm-attn anchor --pre-norm-mlp rms --anchor-bound inf"
  [r4hybUnb]="--pre-norm rms --pre-norm-attn anchor --pre-norm-mlp rms --trunk-norm-mid anchor --trunk-norm-egress none --anchor-bound inf"
  # anchor only the MLP pre-norm, bounded vs unbounded, vs RMSNorm
  [r5van]="--pre-norm rms"
  [r5mlpBnd]="--pre-norm rms --pre-norm-mlp anchor"
  [r5mlpUnb]="--pre-norm rms --pre-norm-mlp anchor --anchor-bound inf"
  # GELU: does bounded AnchorNorm bring the margin back? vs RMSNorm, vs unbounded
  [r6vanG]="--pre-norm rms --mlp-activation gelu"
  [r6preBndG]="--pre-norm anchor --mlp-activation gelu"
  [r6preUnbG]="--pre-norm anchor --mlp-activation gelu --anchor-bound inf"
)
CELLS=( r4attnBnd r4hybBnd r4attnUnb r4hybUnb r5van r5mlpBnd r5mlpUnb r6vanG r6preBndG r6preUnbG )
for s in "${SEEDS[@]}"; do for c in "${CELLS[@]}"; do echo "$c|$s" >> "$QUEUE"; done; done
NJOBS=$(wc -l < "$QUEUE")

pop() { ( flock 200; job=$(head -1 "$QUEUE" 2>/dev/null); [ -n "$job" ] && sed -i '1d' "$QUEUE"; printf '%s' "$job" ) 200>"$QLOCK"; }
run() {  # gpu cell seed
  local gpu="$1" cell="$2" seed="$3" name="an-r21c-$2-d${DEPTH}-bs${BS}-s$3" L
  L="$LOGDIR/an-r21c-$2-d${DEPTH}-bs${BS}-s$3.log"
  log ">>> START $name (GPU$gpu | ${ARGS[$cell]})"
  CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    uv run python -m scripts.base_train --depth "$DEPTH" --device-batch-size "$BS" --seed "$seed" \
    --qk-norm rms ${ARGS[$cell]} --run-name "$name" > "$L" 2>&1
  local rc=$? bpb skip
  bpb=$(grep -oiE "Minimum validation bpb: [0-9.]+" "$L" | tail -1 | grep -oE "[0-9.]+")
  skip=$(grep -oiE "skipped=[0-9]+" "$L" | tail -1 | grep -oE "[0-9]+")
  log "<<< DONE  $name rc=$rc | bpb=${bpb:-NA} | skipped=${skip:-0}"
}
log "=== bounded negatives @ d${DEPTH} bs${BS} — $NJOBS runs, GPUs [${GPULANES[*]}] ==="
lane() { local gpu="$1" job c s; while :; do job=$(pop); [ -n "$job" ] || break; IFS='|' read -r c s <<< "$job"; run "$gpu" "$c" "$s"; done; }
PIDS=(); for gpu in "${GPULANES[@]}"; do lane "$gpu" & PIDS+=( $! ); done
wait "${PIDS[@]}"
log "=== bounded negatives complete ==="
echo; echo "===== hybrid (r4*) / MLP pre-norm (r5*) / GELU (r6*), bounded vs unbounded ====="
grep "<<< DONE" "$MASTER" | sed -E 's/.*DONE  (an-\S+) rc=[0-9]+ \| (bpb=\S+) \| (skipped=[0-9]+)/\1 \2 \3/' | sort
