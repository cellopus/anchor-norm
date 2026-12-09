#!/usr/bin/env bash
# Trains the d8 activation factorial (run_activation_factorial_d8.sh: 3 activations x 4 variants
# x 3 seeds, 2-GPU DDP on GPUs 0 and 1), then probes all 36 models, one probe after another.
#
# What a norm erases is both its benefit and its cost, so no model is scored on val BPB alone.
# The measures: val BPB, the magnitude sink (`sink_ratio_bos`), the valve (`sink_mass`),
# per-tensor and per-token W8A8, and activation |max|. The SwiGLU d8 result shows why: under
# SwiGLU the AnchorNorm loss margin went to zero while the quantization benefit stayed, so the
# same twelve runs read "no effect" on one measure and "5x better" on the other.
#
# quant_eval runs once per activation: the fp16 baselines differ across activations (different
# auto-sized step counts), and one 36-column table would be unreadable. --labels is passed
# explicitly because quant_eval's default labels (`label_for()`) map every tag containing
# "vanilla", "pan" or "full" to one key, which would keep a single seed.
set -u
cd "${REPO_ROOT:-$(dirname "$0")/..}"

DEPTH=8; BS=32
SEEDS=( 42 123 456 )
ACTS=( relu2 gelu relu )
TAGS=( van a1t hwLR sand )

bash scripts/run_activation_factorial_d8.sh
echo

# ---- magnitude sink + valve, all 36 at once ------------------------------------
ALL=""
for ACT in "${ACTS[@]}"; do for t in "${TAGS[@]}"; do for s in "${SEEDS[@]}"; do
  ALL="$ALL an-rp37-${ACT}-${t}-d${DEPTH}-bs${BS}-s${s}"
done; done; done
uv run python -m scripts.wild_sink_inhouse --tags $ALL --sink-mass
echo "=== SINK_DONE ==="
echo

# ---- W8A8 + act|max|, one table per activation ---------------------------------
for ACT in "${ACTS[@]}"; do
  mt=""; lb=""
  for t in "${TAGS[@]}"; do for s in "${SEEDS[@]}"; do
    mt="${mt:+$mt,}an-rp37-${ACT}-${t}-d${DEPTH}-bs${BS}-s${s}"
    lb="${lb:+$lb,}${t}${s}"
  done; done
  echo "########## quant_eval [$ACT] ##########"
  uv run python -m scripts.quant_eval --model-tags "$mt" --labels "$lb" --diagnose \
    --out ${ANCHOR_NORM_MODEL_DIR:-$HOME/.cache/anchor_norm/models}/quant_eval/rp37_${ACT}_d${DEPTH}.json
  echo
done
echo "=== DONE ==="
