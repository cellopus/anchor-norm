"""Anchor-perturbation sensitivity: how val BPB responds to a jitter of the anchor's magnitude.

Loads a trained checkpoint and re-evaluates val BPB while the anchor token's input to the
pre-norm is scaled by ``f = e^δ`` (δ in nats). The probe wraps every resolved pre-norm (both
sublayers, every block) so that the anchor row (position ``anchor_index``) is multiplied by
``f`` before the norm computes its reference. The norm therefore reads a corrupted anchor
magnitude: the eval-time version of AnchorNorm's known risk, that the whole sequence's
normalizer rides on one token.

One intervention, two expected responses:

  - RMSNorm (control): ``rmsnorm(f·x_a) = rmsnorm(x_a)`` and every other row is untouched, so
    the branch input is unchanged up to rounding and the eps term, and ``BPB(δ) = BPB(0)``: a
    flat curve. Running it checks that the probe adds no spurious global effect.
  - AnchorNorm: ``c = rms(f·x_a) = f·rms(x_a)``, so every other token's gain shifts
    ``g_t → g_t·e^{-δ}`` (for the bounded default, ``log g`` shifts by ``-δ`` and then passes
    through the tanh compander again; the anchor's own output does not change). With A = 1 the
    response should saturate: tanh caps ``log g`` at ±1, so beyond about 1 nat the gain stops
    moving and BPB levels off. The unbounded model has no cap: it should keep climbing, and
    degrade sharply on the δ<0 side, where the anchor shrinks, every gain grows and ReLU²
    squares it.

The perturbation acts at every pre-norm call, a persistent worst-case jitter, so the measured
sensitivity is an upper bound. The anchor row is scaled on a clone, so the residual stream (the
``x + r`` add) is never modified; eval runs under no_grad.

Reported per checkpoint: the full ``BPB(δ)`` curve, the local slope ``dBPB/dδ`` next to δ = 0
(signed, + and − sides separately; the collapse side is expected to be worse), and the
tolerance band (the largest |δ| for which ΔBPB stays below ``--tol``). In ``--mode stochastic``
each pre-norm call draws its own δ ~ N(0, σ) instead. The JSON goes under
``$MODEL_DIR/perturb_eval/``.

  # the d12 set of three, one seed (RMSNorm flat, AnchorNorm saturating, unbounded steep);
  # the tags keep their original short names: van = RMSNorm, a1t = AnchorNorm, ainf = unbounded
  uv run python -m scripts.eval_anchor_perturbation --model-tag an-r20d-a1t-d12-s42
  uv run python -m scripts.eval_anchor_perturbation --model-tag an-r20d-ainf-d12-s42
  uv run python -m scripts.eval_anchor_perturbation --model-tag an-r20d-van-d12-s42   # control, flat
  # stochastic jitter instead of a deterministic sweep:
  uv run python -m scripts.eval_anchor_perturbation --model-tag an-a1t-d20-s42 --mode stochastic --sigmas 0,0.25,0.5,1
"""

import argparse
import json
import math
import os

import torch

from anchor_norm.gpt.configs import HardwareConfig, MODEL_DIR, TokenizerConfig
from anchor_norm.gpt.datasets import BestFitPackingLoader, ClimbMixDataset
from anchor_norm.gpt.evaluations import evaluate_loss_metrics
from anchor_norm.gpt.models import GPT
from anchor_norm.gpt.tokenizer import RustBPETokenizer

DATASETS = {"climbmix": ClimbMixDataset}


def parse_deltas(spec: str) -> list[float]:
    """Parse a comma list of non-negative magnitudes → a symmetric grid incl. 0.

    "0,0.1,0.5,1" → [-1, -0.5, -0.1, 0, 0.1, 0.5, 1]. 0 is always present.
    """
    mags = sorted({abs(float(s)) for s in spec.split(",") if s.strip() != ""})
    mags = [m for m in mags if m > 0.0]
    return [-m for m in reversed(mags)] + [0.0] + mags


def scale_anchor(x: torch.Tensor, anchor_index: int, f: float) -> torch.Tensor:
    """Return a copy of ``x`` [B,T,C] with row ``anchor_index`` multiplied by ``f``.

    A clone (not in-place) so the caller's residual stream is never mutated — the block
    computes ``x + sublayer(pre_norm(x))`` and must see the original ``x`` in the add.
    """
    x = x.clone()
    x[:, anchor_index, :] = x[:, anchor_index, :] * f
    return x


def make_deterministic_pre(base_fn, anchor_index: int, log_f: float):
    """Wrap a pre-norm so it scales the anchor row by ``e^{log_f}`` before normalizing."""
    if log_f == 0.0:
        return base_fn  # δ=0 → the true as-trained baseline, no clone
    f = math.exp(log_f)
    return lambda x: base_fn(scale_anchor(x, anchor_index, f))


def make_stochastic_pre(base_fn, anchor_index: int, sigma: float, device):
    """Wrap a pre-norm so each call draws its own ``log_f ~ N(0, sigma)`` jitter."""
    if sigma == 0.0:
        return base_fn
    def perturbed(x):
        log_f = torch.randn((), device=device).item() * sigma
        return base_fn(scale_anchor(x, anchor_index, math.exp(log_f)))
    return perturbed


def factories(model):
    """The NormFactory views whose ``pre_norm`` the blocks call (the attention view may be None)."""
    facs = [model.norm_factory]
    attn = getattr(model, "norm_factory_attn", None)
    if attn is not None:
        facs.append(attn)
    return facs


def measure_bpb(model, dataset_cls, tokenizer, token_bytes, bs, seq_len, steps, device, split):
    loader = BestFitPackingLoader(dataset_cls(tokenizer, split), batch_size=bs,
                                  seq_len=seq_len, device=str(device))
    return evaluate_loss_metrics(model, loader, steps, token_bytes)["bpb"]


def slope_and_band(deltas, bpb, tol):
    """dBPB/dδ at the ±nearest-to-0 points (signed, per side) + tolerance band |δ| where ΔBPB<tol."""
    z = deltas.index(0.0)
    base = bpb[z]
    pos = next((i for i in range(z + 1, len(deltas))), None)
    neg = next((i for i in range(z - 1, -1, -1)), None)
    slope_pos = (bpb[pos] - base) / deltas[pos] if pos is not None else None
    slope_neg = (bpb[neg] - base) / deltas[neg] if neg is not None else None
    # widest symmetric-ish band: walk outward while |ΔBPB| stays under tol
    band = 0.0
    for i in range(z + 1, len(deltas)):
        if abs(bpb[i] - base) < tol:
            band = deltas[i]
        else:
            break
    for i in range(z - 1, -1, -1):
        if abs(bpb[i] - base) < tol:
            band = max(band, abs(deltas[i]))
        else:
            break
    return slope_pos, slope_neg, band


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-tag", required=True)
    ap.add_argument("--step", type=int, default=None, help="checkpoint step (default: latest)")
    ap.add_argument("--mode", choices=("sweep", "stochastic"), default="sweep",
                    help="sweep: deterministic δ grid (the slope). stochastic: δ~N(0,σ) per pre-norm call.")
    ap.add_argument("--deltas", default="0.1,0.25,0.5,1,2",
                    help="sweep mode: comma magnitudes (nats), auto-mirrored around 0.")
    ap.add_argument("--sigmas", default="0,0.25,0.5,1",
                    help="stochastic mode: comma σ list (nats) for the per-call jitter.")
    ap.add_argument("--tol", type=float, default=0.01, help="ΔBPB tolerance for the robustness band.")
    ap.add_argument("--dataset", choices=tuple(DATASETS), default="climbmix")
    ap.add_argument("--split", choices=("val", "train"), default="val")
    ap.add_argument("--device-batch-size", type=int, default=16)
    ap.add_argument("--split-tokens", type=int, default=20_000_000)
    ap.add_argument("--device-type", default="cuda")
    ap.add_argument("--out", default="", help="output JSON path (default: $MODEL_DIR/perturb_eval/<tag>.json)")
    args = ap.parse_args()

    hw = HardwareConfig.init(args.device_type)
    model, _opt, meta = GPT.load(args.model_tag, args.step, hw.device)
    model.eval()
    cfg = meta["model_config"]
    seq_len = cfg["seq_len"]
    pre = cfg.get("pre_norm")
    anchor_index = model.norm_factory.anchor_index
    bound = cfg.get("anchor_bound")
    hw.print0(f"Loaded {args.model_tag} @ step {meta['step']} "
              f"(pre_norm={pre}, anchor_index={anchor_index}, anchor_bound={bound}, "
              f"anchor_ref={cfg.get('anchor_ref', 'bos')})")
    if pre != "ANCHOR":
        hw.print0("  NOTE: pre_norm != ANCHOR. With an RMS pre-norm this is the control: expect a "
                  "flat curve (RMSNorm does not depend on the anchor's magnitude, slope 0).")
    if cfg.get("anchor_ref", "bos") != "bos":
        hw.print0("  WARN: anchor_ref != 'bos'; the probe still scales the anchor row, but the "
                  "reference is a pooled or prefix mean, so read the slope accordingly.")

    tokconfig = TokenizerConfig()
    tokenizer = RustBPETokenizer.from_directory(tokconfig)
    token_bytes = RustBPETokenizer.load_token_bytes(tokconfig, device=hw.device)
    dataset_cls = DATASETS[args.dataset]
    bs = args.device_batch_size
    steps = args.split_tokens // (bs * seq_len)
    hw.print0(f"Eval: {args.dataset}/{args.split}, {steps} steps x {bs*seq_len:,} tokens, "
              f"mode={args.mode}, anchor jitter at every pre-norm\n")

    facs = factories(model)
    base_fns = [f.pre_norm for f in facs]  # save originals to restore

    def set_pre(wrap):
        for f, base in zip(facs, base_fns):
            f.pre_norm = wrap(base)

    def restore():
        for f, base in zip(facs, base_fns):
            f.pre_norm = base

    payload = {
        "tag": args.model_tag, "step": meta["step"], "pre_norm": pre,
        "anchor_index": anchor_index, "anchor_bound": bound,
        "anchor_ref": cfg.get("anchor_ref", "bos"), "dataset": args.dataset,
        "split": args.split, "tokens": steps * bs * seq_len, "mode": args.mode,
        "tol": args.tol,
    }

    if args.mode == "sweep":
        deltas = parse_deltas(args.deltas)
        bpb = []
        for d in deltas:
            set_pre(lambda base, d=d: make_deterministic_pre(base, anchor_index, d))
            b = measure_bpb(model, dataset_cls, tokenizer, token_bytes, bs, seq_len, steps,
                            hw.device, args.split)
            restore()
            bpb.append(b)
            hw.print0(f"  δ={d:+.2f}  BPB={b:.6f}")
        base = bpb[deltas.index(0.0)]
        hw.print0("")
        for d, b in zip(deltas, bpb):
            hw.print0(f"  δ={d:+.2f}  BPB={b:.6f}  ΔBPB={b - base:+.6f}")
        sp, sn, band = slope_and_band(deltas, bpb, args.tol)
        payload.update({"deltas": deltas, "bpb": bpb,
                        "slope_pos": sp, "slope_neg": sn, "tol_band": band})
        hw.print0(f"\nslope dBPB/dδ:  +side={sp:+.5f}  -side={sn:+.5f}  |  "
                  f"robust band |δ|≤{band:.2f} nats (ΔBPB<{args.tol})")
    else:
        sigmas = sorted({abs(float(s)) for s in args.sigmas.split(",")})
        bpb = []
        for sg in sigmas:
            set_pre(lambda base, sg=sg: make_stochastic_pre(base, anchor_index, sg, hw.device))
            b = measure_bpb(model, dataset_cls, tokenizer, token_bytes, bs, seq_len, steps,
                            hw.device, args.split)
            restore()
            bpb.append(b)
            hw.print0(f"  σ={sg:.2f}  BPB={b:.6f}  ΔBPB={b - bpb[0]:+.6f}")
        payload.update({"sigmas": sigmas, "bpb": bpb})

    out_path = args.out or os.path.join(MODEL_DIR, "perturb_eval", f"{args.model_tag}.json")
    if hw.is_master:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        hw.print0(f"\nWrote {out_path}")
    hw.cleanup()


if __name__ == "__main__":
    main()
