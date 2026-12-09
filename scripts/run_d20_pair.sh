#!/usr/bin/env bash
# The 0.48B (d20) pair: RMSNorm vs AnchorNorm (the bounded default, A=1), three seeds.
#
# The reported runs trained on one GPU at --device-batch-size 16 (4,980 steps each), which is
# the default here. NPROC and BS can be changed; tokens per step stay fixed, so fewer
# sequences per device only add gradient-accumulation steps. A different GPU count also changes
# each rank's data order, so expect seed-level agreement, not identical numbers:
#   NPROC=1 BS=16 bash scripts/run_d20_pair.sh                 # as reported
#   NPROC=8 BS=16 bash scripts/run_d20_pair.sh                 # one 8-GPU node, much faster
#   SEEDS=42 bash scripts/run_d20_pair.sh                      # one seed only
set -euo pipefail
cd "${REPO_ROOT:-$(dirname "$0")/..}"

NPROC="${NPROC:-1}"         # GPUs per run
BS="${BS:-16}"              # --device-batch-size
SEEDS="${SEEDS:-42 123 456}"
DEPTH=20

launch() {  # $1=pre-norm  $2=run-name  $3=seed
  echo ">>> $2  (pre-norm=$1, depth=$DEPTH, nproc=$NPROC, bs=$BS)"
  if [ "$NPROC" -gt 1 ]; then
    OMP_NUM_THREADS=1 uv run torchrun --nproc-per-node="$NPROC" -m scripts.base_train \
      --pre-norm "$1" --depth "$DEPTH" --device-batch-size "$BS" --seed "$3" --run-name "$2"
  else
    uv run python -m scripts.base_train \
      --pre-norm "$1" --depth "$DEPTH" --device-batch-size "$BS" --seed "$3" --run-name "$2"
  fi
}

for s in $SEEDS; do
  launch rms    "an-vanilla-d20-s$s" "$s"   # RMSNorm
  launch anchor "an-a1t-d20-s$s"     "$s"   # AnchorNorm (A=1, the default)
done

echo "d20 pair done. Evaluations:"
echo "  bash scripts/run_quant_eval.sh an-vanilla-d20-s42,an-a1t-d20-s42 all $BS"
echo "  uv run python -m scripts.base_eval --model-tag an-a1t-d20-s42 --eval core,bpb"
