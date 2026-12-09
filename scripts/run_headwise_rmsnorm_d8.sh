#!/usr/bin/env bash
# Head-wise RMSNorm (Li et al., arXiv:2605.06611, ICML 2026) at d8: an RMS norm on each head's
# attention output, over the head-dim axis, before the output projection W_o.
#
# Their account and this study's fit together: Li et al. supply the upstream cause (a variance
# discrepancy, present in every model), and this study supplies the condition that decides
# whether a sink forms (the residual write). But their head-wise norm improves loss, while a
# write norm here (the sandwich's RMS branch post-norm) costs +0.0127 bpb, and they compare
# against neither a norm after W_o nor a residual post-norm. The norms sit at different points
# on the write side of attention:
#
#   --v-norm         on each value vector, before aggregation
#   --head-out-norm  on each head's output, after aggregation and before W_o (Li et al.)
#   --post-norm      after W_o, before the residual add (the sandwich; costs +0.0127)
#
# If the position is what turns the cost into a gain, head-wise RMSNorm is a stronger baseline
# than RMSNorm, and the claim that AnchorNorm removes the sink without a quality cost has to be
# checked against it.
#
# Two variants separate the position from the learned gain (run_write_factorial_d8.sh showed
# how badly main effects mislead when a factor is confounded); d8, device batch 32, seeds 42,
# 123 and 456, --pre-norm rms --qk-norm rms, no post-norm or trunk norm:
#   an-rp35-hwPF-d8-bs32-s*   --head-out-norm rms          (parameter-free)
#   an-rp35-hwLR-d8-bs32-s*   --head-out-norm rms_learned  (learned gain, Li et al.'s form)
#
# Everything else matches run_sandwich_rms_d8.sh, so stored models serve as comparators without
# retraining:
#   an-ctrl-vanilla-d8-bs32-s*  0.96562  sink 21.9x  RMSNorm, no write-side norm
#                                                    (run_prenorm_site_d8.sh, s42;
#                                                    run_prenorm_site_baselines_d8.sh)
#   an-sandwich-d8-bs32-s*      0.97830  sink  2.2x  sandwich, RMS post-norm
#                                                    (run_sandwich_rms_d8.sh)
# The RMSNorm comparator trained on one GPU, while these runs and the sandwich use 2-GPU DDP,
# so its data order differs as well. run_activation_factorial_d8.sh retrains the learned-gain
# variant and both comparators with one code version, which removes code drift from this
# comparison.
#
# What a norm erases is both its benefit and its cost, so score these models on more than val
# BPB: the magnitude sink, the valve, per-tensor W8A8 and activation |max|
# (scripts/wild_sink_inhouse.py, scripts/quant_eval.py). This launcher only trains.
#
# Runs 2-GPU DDP on GPUs 0 and 1 (CUDA_VISIBLE_DEVICES=0,1), one run at a time.
set -u
cd "${REPO_ROOT:-$(dirname "$0")/..}"

DEPTH=8; BS=32
SEEDS=( 42 123 456 )
MODELS=( "hwPF:rms" "hwLR:rms_learned" )

LOGDIR=/tmp/an-headwise-rmsnorm-d${DEPTH}
mkdir -p "$LOGDIR"
MASTER="$LOGDIR/master.log"
: > "$MASTER"
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$MASTER"; }

log "=== head-wise RMSNorm d${DEPTH}/bs${BS}, ${#MODELS[@]} models x ${#SEEDS[@]} seeds ==="

for variant in "${MODELS[@]}"; do
  IFS=: read -r tag mode <<< "$variant"
  for SEED in "${SEEDS[@]}"; do
    name="an-rp35-${tag}-d${DEPTH}-bs${BS}-s${SEED}"
    log ">>> START $name (--head-out-norm $mode)"
    OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0,1 uv run python -m torch.distributed.run \
      --nproc-per-node=2 --rdzv-backend=c10d --rdzv-endpoint=localhost:0 \
      -m scripts.base_train \
      --pre-norm rms --post-norm none --trunk-norm none --qk-norm rms \
      --head-out-norm "$mode" \
      --depth "$DEPTH" --device-batch-size "$BS" --seed "$SEED" \
      --run-name "$name" \
      > "$LOGDIR/${name}.log" 2>&1
    rc=$?
    L="$LOGDIR/${name}.log"
    bpb=$(grep -oiE "Minimum validation bpb: [0-9.]+" "$L" | tail -1 | grep -oE "[0-9.]+")
    skipped=$(grep -oE "skipped=[0-9]+" "$L" | tail -1 | grep -oE "[0-9]+$")
    log "<<< DONE  $name rc=$rc bpb=${bpb:-DIVERGED/NONE} skipped=${skipped:-0}"
  done
done

log "=== complete ==="
echo
echo "===== FINALS (comparators: RMSNorm 0.96562 / sandwich 0.97830) ====="
for variant in "${MODELS[@]}"; do
  IFS=: read -r tag _ <<< "$variant"
  for SEED in "${SEEDS[@]}"; do
    n="an-rp35-${tag}-d${DEPTH}-bs${BS}-s${SEED}"
    L="$LOGDIR/${n}.log"
    b=$(grep -oiE "Minimum validation bpb: [0-9.]+" "$L" 2>/dev/null | tail -1 | grep -oE "[0-9.]+")
    s=$(grep -oE "skipped=[0-9]+" "$L" 2>/dev/null | tail -1 | grep -oE "[0-9]+$")
    echo "$n bpb=${b:-DIVERGED/NONE} skipped=${s:-0}"
  done
done
