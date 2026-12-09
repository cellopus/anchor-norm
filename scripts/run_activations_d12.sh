#!/usr/bin/env bash
# The margin under four MLP activations at twice the recipe LR (main paper: "At twice that LR
# it holds under ReLU, GELU, SwiGLU and GeGLU (-0.0028 to -0.0056, 3/3 each)"): RMSNorm vs
# AnchorNorm at d12 and 2x LR, three seeds per activation.
#
#   bash scripts/run_activations_d12.sh
#   ACTS="gelu" SEEDS=42 bash scripts/run_activations_d12.sh
#
# Per run:
#   train  1 GPU, --depth 12 --device-batch-size 16 --lr-mult 2 --mlp-activation <act>, and
#          rms  --pre-norm rms
#          a1   --pre-norm anchor --anchor-bound 1 --anchor-bound-form tanh
#          (shared recipe: --head-dim 128 --qk-norm rms, decay zero in effect; the reported runs
#          also fixed 524,288 tokens per step and 2,520 steps, which this release's base_train
#          computes on its own for all four activations)
#   bpb    base_eval --eval bpb --device-batch-size 16 --split-tokens 10485760, on the shared
#          validation set
# The same sentence's recipe-LR numbers (ReLU^2 -0.0035, SwiGLU -0.0022, GELU +0.00003) come from
# scripts/run_relu2_swiglu_d12.sh and scripts/run_norm_panel_d12.sh; the ReLU^2 2x cell is
# the d12 row of `LR=2 bash scripts/run_ladder.sh`.
# Time per run: ~50 min on one H100.
source "$(dirname "$0")/launch_common.sh"

ACTS="${ACTS:-relu gelu swiglu geglu}"
MODELS="${MODELS:-rms a1}"

for seed in $SEEDS; do
  for act in $ACTS; do
    for variant in $MODELS; do
      tag="an-$act-d12-lr2-$variant-s$seed"
      # shellcheck disable=SC2046
      train_run "$tag" 1 16 --depth 12 --seed "$seed" --lr-mult 2 --mlp-activation "$act" \
        $(variant_flags "$variant") && score_bpb "$tag"
    done
  done
done

echo; echo "val bpb on the 10.5M-token validation set; AnchorNorm minus RMSNorm by seed (2x LR):"
for act in $ACTS; do
  for seed in $SEEDS; do
    r=$(bpb_of "an-$act-d12-lr2-rms-s$seed"); a=$(bpb_of "an-$act-d12-lr2-a1-s$seed")
    d="-"; [ "$r" != "-" ] && [ "$a" != "-" ] && d=$(awk -v a="$a" -v r="$r" 'BEGIN{printf "%+.4f", a-r}')
    echo "  $act s$seed  rms $r  a1 $a  ($d)"
  done
done
