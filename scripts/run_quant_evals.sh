#!/usr/bin/env bash
# Deployed-INT8 evaluations on trained checkpoints (Table 3 and the INT8 results in the text):
#   quant     0.48B (d20) RMSNorm vs A=1 and 0.78B (d24) RMSNorm vs A=1 vs A=2, simulated and real
#             int8 GEMMs, dynamic and static per-tensor and per-token (Table 3's 0.48B and 0.78B
#             damage rows, "real int8 GEMMs match the simulation within 0.0024", the dynamic
#             +0.461 vs +0.063 and per-token +0.0254 vs +0.0246 at 0.48B)
#   rotation  the same 0.48B pair with random residual/head/MLP rotations folded in (Table 3,
#             "with rotation"; "unrotated AnchorNorm beats rotated RMSNorm in every seed")
#   core      CORE of the 0.48B pair at fp16 and under real int8 (Table 3, "CORE, fp16->INT8")
#   bench     latency of the bf16 / int8 paths (the compute-cost numbers; see the note at the end)
#
#   bash scripts/run_quant_evals.sh                  # quant, rotation, core for seeds 42 123 456
#   EVALS="quant" SEEDS=42 bash scripts/run_quant_evals.sh
#
# Checkpoints default to run_ladder.sh's tags (LR=1): an-d20-lr1-{rms,a1}-s<seed> and
# an-d24-lr1-{rms,a1,a2}-s<seed>; override with D20_TAGS / D24_TAGS (comma-separated, with
# "<seed>" standing for the seed). The reported checkpoints were tagged an-vanilla-d20-s<seed>,
# an-a1t-d20-s<seed>, an-rms-d24-s<seed>, an-a1t-d24-s<seed> and an-a2t-d24-s<seed>.
#
# Commands of the reported evals (one GPU each; *_int8 schemes need CUDA):
#   quant     quant_eval --diagnose --device-batch-size 4 --schemes fp16,w8a8_pertensor,
#             w8a8_pertensor_int8,w8a8_pertensor_static,w8a8_pertensor_static_int8,w8a8_pertoken,
#             w8a8_pertoken_int8   (2.1M val tokens; static scales calibrated on 16 train batches)
#   rotation  rotation_quant_eval --diagnose   (defaults: rotation seed 0, device batch 4)
#   core      quant_core_eval --max-per-task -1   (all examples; default schemes fp16,
#             w8a8_pertensor_int8, w8a8_pertensor_static_int8, w8a8_pertoken_int8)
# Table 3's static rows are w8a8_pertensor_static_int8 (real int8 kernels); the d12 corpus rows
# come from scripts/run_corpora_d12.sh (simulated static). The 0.78B row needs the 4-GPU d24 runs.
source "$(dirname "$0")/launch_common.sh"

EVALS="${EVALS:-quant rotation core}"
D20_TAGS="${D20_TAGS:-an-d20-lr1-rms-s<seed>,an-d20-lr1-a1-s<seed>}"
D24_TAGS="${D24_TAGS:-an-d24-lr1-rms-s<seed>,an-d24-lr1-a1-s<seed>,an-d24-lr1-a2-s<seed>}"
SCHEMES="fp16,w8a8_pertensor,w8a8_pertensor_int8,w8a8_pertensor_static,w8a8_pertensor_static_int8,w8a8_pertoken,w8a8_pertoken_int8"
OUT="$EVAL_OUT/int8"
mkdir -p "$OUT"

run_eval() {  # $1=output stem; the rest is the command
  local stem=$1; shift
  if [ -s "$OUT/$stem.json" ]; then echo "$(date -Is) skip  $stem (done)"; return 0; fi
  echo "$(date -Is) start $stem"
  "$@" --out "$OUT/$stem.json" > "$OUT/$stem.log" 2>&1
  local rc=$?
  [ "$rc" -eq 0 ] && echo "$(date -Is) done  $stem" || echo "$(date -Is) FAIL  $stem (exit $rc, see $OUT/$stem.log)"
}

for seed in $SEEDS; do
  d20="${D20_TAGS//<seed>/$seed}"; d24="${D24_TAGS//<seed>/$seed}"
  for e in $EVALS; do
    case "$e" in
      quant)
        run_eval "quant_d20_s$seed" uv run python -m scripts.quant_eval --model-tags "$d20" \
          --diagnose --device-batch-size 4 --schemes "$SCHEMES"
        run_eval "quant_d24_s$seed" uv run python -m scripts.quant_eval --model-tags "$d24" \
          --diagnose --device-batch-size 4 --schemes "$SCHEMES" ;;
      rotation)
        run_eval "rotation_d20_s$seed" uv run python -m scripts.rotation_quant_eval --model-tags "$d20" \
          --diagnose ;;
      core)
        run_eval "core_d20_s$seed" uv run python -m scripts.quant_core_eval --model-tags "$d20" \
          --max-per-task -1 ;;
      bench)
        run_eval "bench_d20_s$seed" uv run python -m scripts.bench_int8_latency --model-tags "$d20" ;;
      *) echo "unknown eval: $e" >&2; exit 1 ;;
    esac
  done
done
echo "JSONs in $OUT"

# bench: the reported latency numbers (+2.6-3.6% compiled bf16 prefill for AnchorNorm at 0.48B;
# int8 slower than bf16 at 0.48B, faster at 7B/70B decode shapes) came from
# scripts/bench_int8_latency.py on one H800 PCIe, on the seed-42 0.48B pair. Its exact command
# line was not recorded; `EVALS=bench SEEDS=42` runs it with the script's defaults, which may
# differ from the reported run in warmup/iteration counts and sections.
