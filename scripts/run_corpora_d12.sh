#!/usr/bin/env bash
# The second and third corpus (Table 4's DCLM and FineWeb-Edu rows; Table 3's d12 DCLM and
# FineWeb-Edu damage rows): RMSNorm vs AnchorNorm at d12 and 2x LR, three seeds, each
# trained and scored on its own data with the ClimbMix tokenizer.
#
#   uv run python -m scripts.prepare_corpus --corpus dclm --out /data/dclm-100bt
#   uv run python -m scripts.prepare_corpus --corpus fineweb-edu --out /data/fineweb-edu-100bt
#   DCLM_DIR=/data/dclm-100bt FWE_DIR=/data/fineweb-edu-100bt bash scripts/run_corpora_d12.sh
#
# Per run, with ANCHOR_NORM_DATA_DIR pointed at the run's corpus for training and scoring:
#   train  1 GPU, --depth 12 --device-batch-size 16 --lr-mult 2, and the variant's flags
#          rms  --pre-norm rms
#          a1   --pre-norm anchor --anchor-bound 1 --anchor-bound-form tanh
#          (shared recipe: --head-dim 128 --qk-norm rms, decay zero in effect; the reported runs
#          also fixed 524,288 tokens per step and 2,520 steps, which base_train computes on its own)
#   bpb    base_eval --eval bpb --device-batch-size 16 --split-tokens 10485760, on the corpus's
#          own validation set (Table 4)
#   INT8   quant_eval --device-batch-size 8 --diagnose
#          --schemes fp16,w8a8_pertensor_static,w8a8_pertensor,w8a8_pertoken: Table 3 quotes
#          w8a8_pertensor_static (simulated), calibrated on the corpus's train split
# Time per run: ~50 min on one H100.
source "$(dirname "$0")/launch_common.sh"

: "${DCLM_DIR:?set DCLM_DIR to the scripts.prepare_corpus output for --corpus dclm}"
: "${FWE_DIR:?set FWE_DIR to the scripts.prepare_corpus output for --corpus fineweb-edu}"
declare -A DATA=([dclm]="$DCLM_DIR" [fwe]="$FWE_DIR")
CORPORA="${CORPORA:-dclm fwe}"
MODELS="${MODELS:-rms a1}"

for seed in $SEEDS; do
  for c in $CORPORA; do
    for variant in $MODELS; do
      tag="an-$c-d12-lr2-$variant-s$seed"
      # shellcheck disable=SC2046
      ANCHOR_NORM_DATA_DIR="${DATA[$c]}" train_run "$tag" 1 16 --depth 12 --seed "$seed" --lr-mult 2 \
        $(variant_flags "$variant") \
        && ANCHOR_NORM_DATA_DIR="${DATA[$c]}" score_bpb "$tag" \
        && ANCHOR_NORM_DATA_DIR="${DATA[$c]}" score_int8 "$tag"
    done
  done
done

echo; echo "val bpb on each corpus's own validation set, and AnchorNorm minus RMSNorm by seed:"
for c in $CORPORA; do
  for seed in $SEEDS; do
    r=$(bpb_of "an-$c-d12-lr2-rms-s$seed"); a=$(bpb_of "an-$c-d12-lr2-a1-s$seed")
    d="-"; [ "$r" != "-" ] && [ "$a" != "-" ] && d=$(awk -v a="$a" -v r="$r" 'BEGIN{printf "%+.4f", a-r}')
    echo "  $c s$seed  rms $r  a1 $a  ($d)"
  done
done
echo "INT8 damage per run: $EVAL_OUT/quant_an-<corpus>-d12-lr2-<model>-s<seed>.json"
