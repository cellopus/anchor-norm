#!/usr/bin/env bash
# Anchor-perturbation sensitivity. Eval only, on stored checkpoints (no training, no model
# changes): measures val BPB while the anchor token's input to the norm is scaled by e^δ at
# every block, for the d12 set of three (RMSNorm, AnchorNorm, unbounded; trained by block B of
# run_bound_fragility_depth.sh) and the 0.48B (d20) pair (run_d20_pair.sh). The probe is
# scripts/eval_anchor_perturbation.py.
#
# Expected responses to the same intervention:
#   van  (RMSNorm)    : slope 0; RMSNorm does not depend on the anchor's magnitude (control)
#   a1t  (AnchorNorm) : gentle and saturating; tanh caps log g at ±1, so BPB levels off beyond
#                       ~1 nat
#   ainf (unbounded)  : steep and not saturating; it blows up on the δ<0 side, where the anchor
#                       shrinks, every gain grows, and ReLU² amplifies it
# δ<0 is the fragility direction (a transient collapse of the anchor's magnitude). The question
# is whether the bound, which removes the training skips, also removes this sensitivity at eval
# time. Tags keep their original short names: van and vanilla = RMSNorm, a1t = AnchorNorm,
# ainf = unbounded.
#
# usage: bash scripts/run_anchor_perturbation.sh
#   env overrides:
#     GPU      CUDA device (default: the GPU with the most free memory)   e.g. GPU=1
#     DELTAS   magnitude grid in nats (mirrored around 0)             default "0.1,0.25,0.5,1,2"
#     TOKENS   val tokens per BPB eval                                default 20000000
#     BS       device batch size                                      default 16
#              (if BS is not set, d20 tags run at half of it, 8)
#     TAGS     explicit comma-separated tag list (replaces the default list)
set -u
cd "${REPO_ROOT:-$(dirname "$0")/..}"

DELTAS=${DELTAS:-0.1,0.25,0.5,1,2}
TOKENS=${TOKENS:-20000000}
BS_SET=${BS:+1}
BS=${BS:-16}

# default list: the d12 set of three (van/a1t/ainf) x 3 seeds + the d20 pair (a1t/van) x 3 seeds
if [ -n "${TAGS:-}" ]; then
  IFS=',' read -r -a MATRIX <<< "$TAGS"
else
  MATRIX=()
  for s in 42 123 456; do
    for variant in van a1t ainf; do MATRIX+=("an-r20d-${variant}-d12-s${s}"); done
  done
  for s in 42 123 456; do
    MATRIX+=("an-a1t-d20-s${s}" "an-vanilla-d20-s${s}")
  done
fi

# use the GPU with the most free memory unless GPU is set
if [ -z "${GPU:-}" ]; then
  GPU=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
        | sort -t, -k2 -n -r | head -1 | cut -d, -f1)
fi

LOGDIR=/tmp/an-perturb-eval
mkdir -p "$LOGDIR"
MASTER="$LOGDIR/master.log"
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$MASTER"; }

log "=== anchor-perturbation sweep | GPU=$GPU | δ=±{$DELTAS} nats | ${TOKENS} tok/eval | bs=$BS ==="
log "=== matrix (${#MATRIX[@]} ckpts): ${MATRIX[*]} ==="

for tag in "${MATRIX[@]}"; do
  # d20 (0.48B) needs more memory: halve the batch unless the caller set BS (BS_SET)
  bs="$BS"; case "$tag" in *-d20-*) [ -z "${BS_SET:-}" ] && bs=$(( BS/2>0 ? BS/2 : 4 ));; esac
  log ">>> $tag (bs=$bs)"
  CUDA_VISIBLE_DEVICES="$GPU" uv run python -m scripts.eval_anchor_perturbation \
    --model-tag "$tag" --deltas "$DELTAS" --split-tokens "$TOKENS" --device-batch-size "$bs" \
    > "$LOGDIR/${tag}.log" 2>&1
  rc=$?
  if [ $rc -eq 0 ]; then
    line=$(grep -E "^slope dBPB" "$LOGDIR/${tag}.log" | tail -1)
    log "<<< DONE $tag | ${line:-<no slope parsed>}"
  else
    log "<<< FAIL $tag (rc=$rc) -- see $LOGDIR/${tag}.log"
  fi
done

log "=== perturbation sweep complete. JSON under \$MODEL_DIR/perturb_eval/. Slopes: ==="
grep -hE "<<< DONE|<<< FAIL" "$MASTER" | tee -a "$MASTER"
