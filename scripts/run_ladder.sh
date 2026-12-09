#!/usr/bin/env bash
# The margin ladder (Table 4, ClimbMix rows): AnchorNorm minus RMSNorm in val bpb at d8, d12,
# d16, d20 (0.48B) and d24 (0.78B), three seeds, at each size's recipe LR and at twice it.
#
#   LR=1 bash scripts/run_ladder.sh      # recipe LR: RMSNorm, A=1 everywhere, A=2 at d20/d24
#   LR=2 bash scripts/run_ladder.sh      # 2x LR: RMSNorm and the better budget at 1x
#                                        #   (A=1 at d8/d12/d16, A=2 at d20/d24)
#   LR=2 DEPTHS="d16 d20" SEEDS=42 bash scripts/run_ladder.sh
#
# Every run is then scored on the one shared 10.5M-token validation set:
#   base_eval --eval bpb --device-batch-size 16 --split-tokens 10485760
# and the table cell is the paired (same seed) difference of those numbers.
#
# Flags of the reported runs (beyond the shared recipe: --qk-norm rms, --head-dim 128, ReLU^2,
# decay zero in effect, all defaults here):
#   models rms  --pre-norm rms
#          a1   --pre-norm anchor --anchor-bound 1 --anchor-bound-form tanh
#          a2   --pre-norm anchor --anchor-bound 2 --anchor-bound-form tanh
#   d8     1 GPU, --device-batch-size 16
#          (1x runs: scripts/run_budget_grid_d8.sh)
#   d12    1 GPU, --device-batch-size 16
#          (1x runs: scripts/run_bound_fragility_depth.sh, block B;
#          2x runs: the LR curve, scripts/run_lr_curve_d12.sh)
#   d16    2 GPUs (torchrun), --device-batch-size 16
#   d20    1 GPU, --device-batch-size 16
#          (1x RMSNorm and A=1: scripts/run_d20_pair.sh, run on 1 GPU)
#   d24    4 GPUs (torchrun), --device-batch-size 16, --fused-loss
#          (seed 42 at 1x trained at --device-batch-size 32 on 4 GPUs; same tokens per step and data
#          order, half the accumulation steps)
#   2x     --lr-mult 2
# The 2x runs and the d16 1x RMSNorm rerun also fixed the tokens per step and the step count
# explicitly, at the values base_train computes on its own, and set a logging-only flag.
#
# What this cannot rebuild: footnote b's original d16 baseline (-0.0033), which trained at an
# earlier code version with the embedding/head weight decay set, acting in at least its first
# seed. The d16 1x cell (-0.0041) is against an RMSNorm rerun with decay zero in effect, which
# this launcher trains. Footnote a (d12 on a second set of GPUs, -0.0026) is the LR-curve
# launcher's 1x pair.
#
# Time per run as logged on H100 / H800 GPUs: d8 ~16 min, d12 ~50 min, d16 ~2.5 h (2 GPUs),
# d20 ~15 h (1 GPU), d24 ~6 h (4x H100). The training-time cost at 0.78B (+2.0-2.5%) is the
# `Total training time` line of the d24 logs, AnchorNorm vs RMSNorm of the same seed.
source "$(dirname "$0")/launch_common.sh"

LR="${LR:-1}"
DEPTHS="${DEPTHS:-d8 d12 d16 d20 d24}"
DBS="${DBS:-16}"
case "$LR" in
  1) declare -A MODELS=([d8]="rms a1" [d12]="rms a1" [d16]="rms a1" [d20]="rms a1 a2" [d24]="rms a1 a2") ;;
  2) declare -A MODELS=([d8]="rms a1" [d12]="rms a1" [d16]="rms a1" [d20]="rms a2" [d24]="rms a2") ;;
  *) echo "LR must be 1 or 2" >&2; exit 1 ;;
esac

for depth in $DEPTHS; do
  ngpu=$(depth_gpus "$depth") || exit 1
  for seed in $SEEDS; do
    for variant in ${MODELS[$depth]}; do
      tag="an-$depth-lr$LR-$variant-s$seed"
      # shellcheck disable=SC2046
      train_run "$tag" "$ngpu" "$DBS" --depth "${depth#d}" --seed "$seed" --lr-mult "$LR" \
        $(variant_flags "$variant") $(depth_extra "$depth") && score_bpb "$tag"
    done
  done
done

echo; echo "val bpb on the 10.5M-token validation set, and AnchorNorm minus RMSNorm by seed (LR x$LR):"
for depth in $DEPTHS; do
  for seed in $SEEDS; do
    base=$(bpb_of "an-$depth-lr$LR-rms-s$seed")
    line="$depth s$seed  rms $base"
    for variant in ${MODELS[$depth]}; do
      [ "$variant" = rms ] && continue
      b=$(bpb_of "an-$depth-lr$LR-$variant-s$seed")
      d="-"; [ "$b" != "-" ] && [ "$base" != "-" ] && d=$(awk -v a="$b" -v r="$base" 'BEGIN{printf "%+.4f", a-r}')
      line="$line  $variant $b ($d)"
    done
    echo "  $line"
  done
done
