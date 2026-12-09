#!/usr/bin/env bash
# Post-training quantization of trained checkpoints (naive INT8: per-tensor vs per-token
# activation scales): does AnchorNorm quantize better than RMSNorm? Eval only, with no training
# and no model changes, on one GPU.
#
#   usage: bash scripts/run_quant_eval.sh [TAGS] [SCHEMES] [DEVICE_BATCH_SIZE]
#          TAGS defaults to the d12 RMSNorm vs unbounded pair of run_seed_sweep.sh
#          (comma-separated; the tags keep their original names, vanilla and pan).
#          SCHEMES defaults to the standard set ("all" for every preset).
#          DEVICE_BATCH_SIZE defaults to 8 (lower it for larger models).
#
# Expected: under per-tensor INT8/INT4 activation quantization the RMSNorm model, whose BOS
# token carries a massive activation (~1900x), degrades sharply, while the unbounded model (no
# such outlier) barely moves; per-token quantization rescues both. The per-tensor vs per-token
# and RMSNorm vs unbounded gaps are the main result. --diagnose prints the activation magnitude
# that sets the per-tensor scale (~1900 for RMSNorm vs ~30 for the unbounded model).
set -u
cd "${REPO_ROOT:-$(dirname "$0")/..}"

TAGS=${1:-an-vanilla-d12-bs32-s42,an-pan-d12-bs32-s42}
SCHEMES=${2:-fp16,w8a8_pertensor,w8a8_pertoken,w4a4_pertensor,w4a4_pertoken,w8a16}
BS=${3:-8}

LOGDIR=/tmp/an-quant-eval
mkdir -p "$LOGDIR"
LOG="$LOGDIR/quant_eval.log"

echo "[$(date '+%H:%M:%S')] quant eval: tags=$TAGS schemes=$SCHEMES bs=$BS" | tee "$LOG"

CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} uv run python -m scripts.quant_eval \
  --model-tags "$TAGS" \
  --schemes "$SCHEMES" \
  --device-batch-size "$BS" \
  --diagnose \
  2>&1 | tee -a "$LOG"
