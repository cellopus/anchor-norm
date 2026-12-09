#!/usr/bin/env bash
# The two coupling controls at d8: is AnchorNorm's effect just a learnable per-layer scalar?
#   learned_scalar  = RMSNorm pre-norm with a learnable per-layer divisor exp(c_log): a free
#                     scalar with no coupling to the anchor        (--pre-norm learned_scalar)
#   anchor_detached = the detached anchor: AnchorNorm with its divisor stop-gradiented, so the
#                     divisor is still recomputed every forward but no gradient flows through it
#                                                                  (--pre-norm anchor_detached)
# anchor_detached honours --anchor-bound; these runs pass none, so it is the bounded default
# (A=1, tanh), as their stored configurations record.
# 3 seeds each (42/123/456), d8, --device-batch-size 32, one process on the first visible GPU,
# one run at a time.
#
# The main measure comes after training: does the BOS sink (BOS RMS ~1900 under RMSNorm, ~30
# under the unbounded model) return under the free scalar? If it does, the coupling to the
# anchor, not a temperature knob, is what removes it. Follow-up on the trained checkpoints:
#   bash scripts/run_quant_eval.sh with the an-lscalar / an-detan tags next to an-vanilla-d8 and
#   an-pan-d8 (run_seed_sweep.sh), and scripts/probe_learned_scalar_sink.py for the sink.
#
#   usage: [CUDA_VISIBLE_DEVICES=N] bash scripts/run_learned_scalar_detached_d8.sh
# wandb runs offline so an unattended run never stalls on a login (sync later with
# `wandb sync`). These runs use one GPU, and the GPU count sets the data order: absolute val bpb
# sits ~0.008 away from the 2-GPU d8 runs, so compare val bpb only against single-GPU runs. The
# sink and INT8 measures do not depend on it.
set -u
cd "${REPO_ROOT:-$(dirname "$0")/..}"
export WANDB_MODE=${WANDB_MODE:-offline}
LOGD=/tmp/an-learned-scalar-detached-d8; mkdir -p "$LOGD"

run() {  # pre_norm tag seed
  echo "[$(date '+%H:%M:%S')] START an-$2-d8-bs32-s$3 (pre-norm=$1)"
  uv run python -m scripts.base_train --pre-norm "$1" --depth 8 \
    --device-batch-size 32 --seed "$3" --run-name "an-$2-d8-bs32-s$3" \
    > "$LOGD/$2-s$3.log" 2>&1
  local rc=$?
  echo "[$(date '+%H:%M:%S')] DONE  an-$2-d8-bs32-s$3 (rc=$rc)  log=$LOGD/$2-s$3.log"
}

# Interleave by seed so seed 42 of both models finishes first.
for s in 42 123 456; do
  run learned_scalar lscalar "$s"
  run anchor_detached detan   "$s"
done
echo "[$(date '+%H:%M:%S')] all d8 models done; next: quant_eval and the sink probe on an-{lscalar,detan}-d8-bs32-s*"
