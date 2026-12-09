"""Is the anchor read signal `g_t` actually used? Bucket sequences by their `g_t` spread.

Swapping the norm at inference is confounded by the train/test mismatch it creates. This test
needs no swap: it buckets validation sequences by their `g_t` spread and asks whether the
paired per-sequence BPB advantage of the anchored model over RMSNorm concentrates on the
sequences where `g_t` deviates from 1.

For matched sequences (the same ids fed to both trained models) this computes:
  - per-sequence BPB under the anchored model and under RMSNorm ->
    delta = bpb(anchored) - bpb(RMSNorm) (negative = anchored model better);
  - per-sequence `g_t` spread = mean over layers of std_t(log g_t) over content tokens,
    from the anchored model's residual stream (g_t via `anchor_norm_gain`, captured by a
    forward-pre-hook on the blocks; the real forward still produces the logits).
Then it buckets delta by `g_t`-spread quantiles and reports the per-bucket mean delta and
the spread/delta correlation.

Prediction (if g_t is a used signal): delta is ~0 on flat-g_t (low-spread) sequences and
grows more negative as spread rises -> negative spread/delta correlation. A flat profile
(no concentration) would mean the margin is not a per-sequence g_t-signal effect.

The default tags are the d12 seed-42 pair from `run_seed_sweep.sh`: `an-pan-*` is the
unbounded model (these runs predate the bounded default) and `an-vanilla-*` is RMSNorm.
Any anchored checkpoint can be passed with --pan-tag.

Eval-only; pin to a free GPU with CUDA_VISIBLE_DEVICES.

  CUDA_VISIBLE_DEVICES=1 uv run python -m scripts.analyze_gt_bucket \
      --pan-tag an-pan-d12-bs32-s42 --vanilla-tag an-vanilla-d12-bs32-s42
"""

import argparse
import math

import torch
import torch.nn.functional as F

from anchor_norm.gpt.configs import HardwareConfig, TokenizerConfig
from anchor_norm.core.norms import anchor_norm_gain
from anchor_norm.gpt.datasets import BestFitPackingLoader, ClimbMixDataset
from anchor_norm.gpt.models import GPT
from anchor_norm.gpt.tokenizer import RustBPETokenizer

_LN2 = math.log(2)


def per_seq_bpb(logits, y, token_bytes):
    """Per-sequence BPB and byte counts. logits [B,T,V] (fp32), y [B,T]."""
    B, T, V = logits.shape
    ce = F.cross_entropy(logits.view(B * T, V), y.view(B * T),
                         reduction="none", ignore_index=-1).view(B, T)
    valid = y >= 0
    y_safe = torch.where(valid, y, torch.zeros_like(y))
    nbytes = torch.where(valid, token_bytes[y_safe],
                         torch.zeros_like(y, dtype=token_bytes.dtype))
    mask = nbytes > 0
    nats_seq = (ce.double() * mask).sum(dim=1)               # [B]
    bytes_seq = nbytes.sum(dim=1).double()                   # [B]
    bpb = torch.where(bytes_seq > 0, nats_seq / (_LN2 * bytes_seq),
                      torch.full_like(nats_seq, float("nan")))
    return bpb, bytes_seq


@torch.no_grad()
def pan_logits_and_spread(model, ids):
    """Real forward of the anchored model (-> logits) with a pre-hook capturing each block
    input to accumulate per-sequence log-g_t std over content tokens, averaged across layers."""
    spreads = []

    def _pre_hook(module, args, kwargs):
        x = args[0] if args else kwargs.get("x")
        g = anchor_norm_gain(x)                               # [B, T]
        logg = torch.log(g[:, 1:].clamp_min(1e-6))           # content tokens
        spreads.append(logg.std(dim=1))                      # [B]

    h = model.blocks.register_forward_pre_hook(_pre_hook, with_kwargs=True)
    try:
        logits = model(ids)                                  # correct forward (head, softcap)
    finally:
        h.remove()
    gt_spread = torch.stack(spreads, 0).mean(0)              # [B] mean over layers
    return logits, gt_spread


def pearson(x, y):
    x = x - x.mean(); y = y - y.mean()
    d = (x.norm() * y.norm()).clamp_min(1e-12)
    return (x @ y / d).item()


def spearman(x, y):
    rx = x.argsort().argsort().double()
    ry = y.argsort().argsort().double()
    return pearson(rx, ry)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pan-tag", default="an-pan-d12-bs32-s42")
    ap.add_argument("--vanilla-tag", default="an-vanilla-d12-bs32-s42")
    ap.add_argument("--step", type=int, default=None)
    ap.add_argument("--device-batch-size", type=int, default=16)
    ap.add_argument("--steps", type=int, default=300, help="number of batches (seqs = steps*bs)")
    ap.add_argument("--num-buckets", type=int, default=5)
    ap.add_argument("--device-type", default="cuda")
    args = ap.parse_args()

    hw = HardwareConfig.init(args.device_type)
    pan, _, meta = GPT.load(args.pan_tag, args.step, hw.device); pan.eval()
    van, _, _ = GPT.load(args.vanilla_tag, args.step, hw.device); van.eval()
    assert meta["model_config"]["pre_norm"] == "ANCHOR", "--pan-tag must be an ANCHOR model"
    seq_len = meta["model_config"]["seq_len"]
    hw.print0(f"anchor={args.pan_tag} rms={args.vanilla_tag} @ step {meta['step']}, seq_len={seq_len}")

    tokconfig = TokenizerConfig()
    tokenizer = RustBPETokenizer.from_directory(tokconfig)
    token_bytes = RustBPETokenizer.load_token_bytes(tokconfig, device=hw.device)
    loader = BestFitPackingLoader(ClimbMixDataset(tokenizer, "val"),
                                  batch_size=args.device_batch_size, seq_len=seq_len,
                                  device=str(hw.device))
    it = iter(loader)

    spreads, deltas = [], []
    for _ in range(args.steps):
        x, y, *_ = next(it)
        logits_p, gt_spread = pan_logits_and_spread(pan, x)
        with torch.no_grad():
            logits_v = van(x)
        bpb_p, bytes_seq = per_seq_bpb(logits_p, y, token_bytes)
        bpb_v, _ = per_seq_bpb(logits_v, y, token_bytes)
        delta = bpb_p - bpb_v                                # [B], <0 = anchored model better
        keep = (bytes_seq > 0) & torch.isfinite(delta) & torch.isfinite(gt_spread)
        spreads.append(gt_spread[keep].float().cpu())
        deltas.append(delta[keep].float().cpu())

    spread = torch.cat(spreads); delta = torch.cat(deltas)
    n = spread.numel()
    print(f"\n=== g_t-spread bucket analysis ({n} sequences) ===")
    print(f"overall mean delta (anchored - RMSNorm) = {delta.mean().item():+.5f}  "
          f"(sanity: should ≈ the paired margin)")
    print(f"correlation(g_t spread, delta): Pearson {pearson(spread, delta):+.3f}, "
          f"Spearman {spearman(spread, delta):+.3f}   (negative => win grows with spread)")

    qs = torch.linspace(0, 1, args.num_buckets + 1)
    edges = torch.quantile(spread, qs)
    print(f"\n{'bucket':>6} {'g_t-spread range':>22} {'n':>6} {'mean spread':>12} "
          f"{'mean delta':>12} {'sem':>9}")
    for b in range(args.num_buckets):
        lo, hi = edges[b], edges[b + 1]
        m = (spread >= lo) & (spread <= hi) if b == args.num_buckets - 1 else (spread >= lo) & (spread < hi)
        d = delta[m]
        if d.numel() == 0:
            continue
        sem = (d.std() / math.sqrt(d.numel())).item() if d.numel() > 1 else float("nan")
        print(f"{b:>6} {f'[{lo:.3f}, {hi:.3f}]':>22} {d.numel():>6} {spread[m].mean():>12.4f} "
              f"{d.mean():>+12.5f} {sem:>9.5f}")

    lo_b = delta[(spread >= edges[0]) & (spread < edges[1])]
    hi_b = delta[(spread >= edges[-2]) & (spread <= edges[-1])]
    print(f"\nlow-spread bucket mean delta  = {lo_b.mean():+.5f}  (predicted ≈ 0)")
    print(f"high-spread bucket mean delta = {hi_b.mean():+.5f}  (predicted most negative)")
    print(f"high − low = {(hi_b.mean() - lo_b.mean()).item():+.5f}  "
          f"(negative => the anchored model's win concentrates on high-g_t-spread sequences)")
    hw.cleanup()


if __name__ == "__main__":
    main()
