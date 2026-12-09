#!/usr/bin/env bash
# The d12 learning-rate curves ("tuning each norm's LR separately at d12 widens the margin to
# -0.0039"; Table 4's d12 2x cell, -0.0037, and footnote a, -0.0026): RMSNorm and AnchorNorm at
# d12 over a grid of LR multipliers, three seeds, one curve per model.
#
#   bash scripts/run_lr_curve_d12.sh                       # the full grid below
#   MODELS=rms LRS="1 2" bash scripts/run_lr_curve_d12.sh
#
# Grid of the reported runs (--lr-mult; 2.83 = 2^1.5, passed as 2.8284271247461903):
#   rms  1, 2, 2.83, 4
#   a1   0.25, 0.5, 1, 2, 2.83, 4, 8
#   a2   0.25, 0.5, 1, 2, 2.83, 4, 8
# Each model's best LR is the grid point with the lowest three-seed mean; the tuned margin is A=1
# at its best (2.83x) minus RMSNorm at its best (2x), paired by seed. The Table 4 d12 2x cell is
# A=1 minus RMSNorm at 2x; footnote a is the same at 1x. All runs trained on one hardware type
# (H100), separate from the GPUs of the d12 1x ladder cell. The 1x and 2x runs share their tags
# (an-d12-lr<k>-<model>-s<seed>) with run_ladder.sh, so either launcher trains them once.
#
# Per run:
#   train  1 GPU, --depth 12 --device-batch-size 16 --lr-mult <k>, and
#          rms  --pre-norm rms
#          a1   --pre-norm anchor --anchor-bound 1 --anchor-bound-form tanh
#          a2   --pre-norm anchor --anchor-bound 2 --anchor-bound-form tanh
#          (shared recipe: --head-dim 128 --qk-norm rms, decay zero in effect; the reported runs
#          also fixed 524,288 tokens per step and 2,520 steps, which base_train computes on its own)
#   bpb    base_eval --eval bpb --device-batch-size 16 --split-tokens 10485760 (the shared
#          10.5M-token validation set)
# Time per run: ~50 min on one H100; the full grid is 54 runs.
source "$(dirname "$0")/launch_common.sh"

MODELS="${MODELS:-rms a1 a2}"
declare -A GRID=([rms]="${LRS:-1 2 2.8284271247461903 4}"
                 [a1]="${LRS:-0.25 0.5 1 2 2.8284271247461903 4 8}"
                 [a2]="${LRS:-0.25 0.5 1 2 2.8284271247461903 4 8}")
lr_label() { case "$1" in 2.8284271247461903) echo lr2p8 ;; *) echo "lr${1/./p}" ;; esac; }

for seed in $SEEDS; do
  for variant in $MODELS; do
    for k in ${GRID[$variant]}; do
      tag="an-d12-$(lr_label "$k")-$variant-s$seed"
      # shellcheck disable=SC2046
      train_run "$tag" 1 16 --depth 12 --seed "$seed" --lr-mult "$k" $(variant_flags "$variant") \
        && score_bpb "$tag"
    done
  done
done

echo; echo "val bpb on the 10.5M-token validation set (three-seed mean per model and LR):"
for variant in $MODELS; do
  line="  $variant"
  for k in ${GRID[$variant]}; do
    vals=""; for seed in $SEEDS; do vals="$vals $(bpb_of "an-d12-$(lr_label "$k")-$variant-s$seed")"; done
    m=$(echo "$vals" | awk '{n=0; s=0; for (i=1; i<=NF; i++) if ($i != "-") {s+=$i; n++}; if (n) printf "%.5f(%d)", s/n, n; else printf "-"}')
    line="$line  $(lr_label "$k") $m"
  done
  echo "$line"
done
