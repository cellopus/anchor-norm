#!/usr/bin/env bash
# The squaring-fragility test: does an anchored Post-LN trunk fail because of ReLU²'s squaring?
# Reruns the LR frontier of the anchored Post-LN block (no pre-norm, the anchor as the trunk
# norm) under ReLU (degree 1, no square) and compares where it breaks with the stored ReLU²
# frontier (run_postln_d8.sh and run_postln_lr_frontier_d8.sh; skipped steps 0 / 65 / 1231 /
# 1648 / diverged at lr-mult 1 / 1.5 / 2 / 3 / 4). If the fragility comes from the content
# tokens' unbounded forward magnitude being squared into overflow by ReLU², dropping the square
# should raise the LR ceiling (fewer or no skips). That would place the fragility in forward
# magnitude times squaring, not in the backward Jacobian at the trunk norm.
#   postln-an : --pre-norm none --trunk-norm anchor --qk-norm rms --mlp-activation relu
#               (anchored Post-LN, ReLU)
# d8, seed 42, device batch 32, lr-mult in {1, 1.5, 2, 3, 4}. Logged per run: skipped steps,
# minimum val BPB, the number of non-finite log lines, and the last loss.
#
# Runs 2-GPU DDP on GPUs 0 and 1 (CUDA_VISIBLE_DEVICES=0,1), one run at a time.
# These runs predate the bounded default and trained the unbounded model; the launcher passes
# --anchor-bound inf ahead of each run's own flags to reproduce that.
set -u
cd "${REPO_ROOT:-$(dirname "$0")/..}"

DEPTH=8; BS=32; SEED=42
MULTS=( 1 1.5 2 3 4 )

LOGDIR=/tmp/an-b-trunkfrontier-relu-d${DEPTH}
mkdir -p "$LOGDIR"
MASTER="$LOGDIR/master.log"
: > "$MASTER"
log() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$MASTER"; }

log "=== anchored Post-LN LR frontier, ReLU, d${DEPTH}/s${SEED}/bs${BS}: ${#MULTS[@]} mults ==="
for m in "${MULTS[@]}"; do
  mtag=${m/./p}
  name="an-postln-an-relu-lrm${mtag}-d${DEPTH}-bs${BS}-s${SEED}"
  log ">>> START $name (pre=none trunk=anchor qk=rms mlp=relu lr-mult=$m)"
  OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0,1 uv run python -m torch.distributed.run \
    --nproc-per-node=2 --rdzv-backend=c10d --rdzv-endpoint=localhost:0 \
    -m scripts.base_train --anchor-bound inf \
    --pre-norm none --trunk-norm anchor --qk-norm rms --mlp-activation relu \
    --depth "$DEPTH" --device-batch-size "$BS" --seed "$SEED" --lr-mult "$m" \
    --run-name "$name" \
    > "$LOGDIR/${name}.log" 2>&1
  rc=$?
  L="$LOGDIR/${name}.log"
  bpb=$(grep -oiE "Minimum validation bpb: [0-9.]+" "$L" | tail -1 | grep -oE "[0-9.]+")
  skip=$(grep -oiE "skipped=[0-9]+" "$L" | tail -1 | grep -oE "[0-9]+")
  lastloss=$(grep -E "^step " "$L" | tail -1 | grep -oE "loss: [0-9.naif]+")
  nanhit=$(grep -ciE "non-finite|SKIP\(" "$L")
  log "<<< DONE  $name rc=$rc | bpb=${bpb:-NA} | skipped=${skip:-0} | nonfinite_lines=$nanhit | $lastloss"
done
log "=== anchored Post-LN LR frontier (ReLU) complete ==="
echo
echo "===== FRONTIER (ReLU) SUMMARY — compare to ReLU² skips: 0 / 65 / 1231 / 1648 / diverged ====="
grep "<<< DONE" "$MASTER" | sed -E 's/.*<<< DONE  (an-\S+) rc=[0-9]+ \| (.*)/\1 | \2/'
