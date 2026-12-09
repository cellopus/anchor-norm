#!/usr/bin/env bash
# The amplitude budget across size: A=1 beats A=2 at d12 and d16, A=2 wins at 0.48B (d20) and
# 0.78B (d24), and A=1 beats the unbounded model (A=inf) at every depth through 0.48B, where the
# unbounded model diverges in 2 of 3 seeds. Recipe LR, three seeds.
#
#   bash scripts/run_budget_family.sh                     # d12: A=2; d16: A=1, A=2; d20: A=2, A=inf
#   DEPTHS=d20 MODELS_d20="ainf" bash scripts/run_budget_family.sh
#
# Shares run tags with run_ladder.sh (an-<depth>-lr1-<model>-s<seed>), so a run either launcher
# already finished is not trained again; the RMSNorm and A=1 partners of each comparison, and
# A=1/A=2 at d24, come from `LR=1 bash scripts/run_ladder.sh`. Each run is scored on the shared
# 10.5M-token validation set, as in the ladder.
#
# Flags of the reported runs (shared recipe as in run_ladder.sh):
#   d12  1 GPU, --device-batch-size 16, --pre-norm anchor --anchor-bound 2 --anchor-bound-form tanh
#   d16  2 GPUs (torchrun), --device-batch-size 16, --anchor-bound 1 and 2, --anchor-bound-form tanh
#   d20  1 GPU, --device-batch-size 16, --anchor-bound 2 --anchor-bound-form tanh, and
#        --anchor-bound inf --anchor-bound-form clip (the unbounded model)
# Once an A=inf run diverges, the non-finite guard skips every later step and its val bpb is NaN,
# but the run keeps going until its step budget ends. The reported diverged runs were stopped by
# hand once 95 of their last 100 steps were skipped.
# A=inf at the smaller depths: DEPTHS="d8 d12 d16" MODELS_d8=ainf MODELS_d12=ainf MODELS_d16=ainf.
source "$(dirname "$0")/launch_common.sh"

DEPTHS="${DEPTHS:-d12 d16 d20}"
DBS="${DBS:-16}"
declare -A MODELS=([d8]="${MODELS_d8:-ainf}" [d12]="${MODELS_d12:-a2}" [d16]="${MODELS_d16:-a1 a2}"
                 [d20]="${MODELS_d20:-a2 ainf}" [d24]="${MODELS_d24:-a1 a2}")

for depth in $DEPTHS; do
  ngpu=$(depth_gpus "$depth") || exit 1
  for seed in $SEEDS; do
    for variant in ${MODELS[$depth]}; do
      tag="an-$depth-lr1-$variant-s$seed"
      # shellcheck disable=SC2046
      train_run "$tag" "$ngpu" "$DBS" --depth "${depth#d}" --seed "$seed" --lr-mult 1 \
        $(variant_flags "$variant") $(depth_extra "$depth") && score_bpb "$tag"
    done
  done
done

echo; echo "val bpb on the 10.5M-token validation set (recipe LR):"
for depth in $DEPTHS; do
  for seed in $SEEDS; do
    line="$depth s$seed"
    for variant in rms a1 a2 ainf; do
      b=$(bpb_of "an-$depth-lr1-$variant-s$seed"); [ "$b" != "-" ] && line="$line  $variant $b"
    done
    echo "  $line"
  done
done
