"""Test Li et al.'s variance-discrepancy account of the attention sink on public models.

`arXiv:2605.06611v1`, "The Structural Origin of Attention Sink: Variance
Discrepancy, Super Neurons, and Dimension Disparity" (ICML 2026), argues the
attention sink originates in a *structural* asymmetry of causal masking: token 0
attends only to itself (a_00 = 1) so its value-aggregation output is un-averaged
and high-variance, while later tokens average over an expanding context and their
variance decays. That discrepancy is then said to propagate — W_o injects it into
the residual, FFN "super neurons" amplify it into massive activations, and the
resulting low-dimensional representation locks the next layer's QK projection.

If the origin is structural, the variance discrepancy must be **universal across
causal LMs**, since it follows from the mask alone. The public-model survey contains
models that do *not* build a magnitude sink (OLMo-2-1124-7B/13B, Gemma-2/3) alongside ones that
do (Qwen3, Pythia, OLMo-2-0425-1B), so the prediction is directly falsifiable:

    universal discrepancy + no sink  =>  necessary but NOT sufficient
    discrepancy only where sinks form =>  their chain is doing the work

This measures their statistic at their measurement point. `dim_var[t]` is the batch variance
of each hidden dimension at position `t`, averaged over dimensions, taken on the
**value-aggregation output before W_o** — captured with a forward *pre*-hook on
`o_proj`, whose input is exactly the concatenated per-head aggregates. Random
token sequences, as in their measurement protocol (across-batch variance is only
meaningful when the sequences differ).

Also reports their dimension-disparity statistic on the residual stream:

    DomRatio(h_t) = max_j |h_t,j| / mean_k |h_t,k|

    uv run python -m scripts.variance_discrepancy --model <path> --gpu 0
    uv run python -m scripts.variance_discrepancy --fleet          # the panel below

With --fleet, each panel path is resolved under $ANCHOR_NORM_HF_DIR (default
~/.cache/anchor_norm/hf_models) and must hold a local HuggingFace checkpoint; --model takes
any checkpoint directory directly. Results go to data/variance_discrepancy/<name>.json.
"""

from __future__ import annotations

import argparse
import json
import os

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTDIR = os.path.join(REPO, "data", "variance_discrepancy")

# Positions sampled for the decay curve (their claim is a sharp early drop).
POSITIONS = [0, 1, 2, 3, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
CONTENT_MIN = 64          # "content" = far enough that averaging has saturated

# The --fleet panel: HuggingFace checkpoint directories relative to $ANCHOR_NORM_HF_DIR,
# chosen to span the 2x2 of (magnitude sink, position-0 valve). Each label gives the
# model's magnitude sink and its position-0 attention mass relative to uniform.
PANEL = [
    ("olmo2/OLMo2-1B-Base",   "OLMo2-1B   (2025) mag 2.8x  valve  1.2x unif"),
    ("olmo2/OLMo2-7B-Base",   "OLMo2-7B   (2024) mag 1.2x  valve 14.1x unif"),
    ("qwen3/Qwen3-1.7B-Base", "Qwen3-1.7B        mag 479x  valve  116x unif"),
    ("gemma2/Gemma-2-2b",     "Gemma-2-2b        mag 1.2x  valve  0.3x unif"),
    ("pythia/Pythia-1.4B-Base", "Pythia-1.4B      mag  33x  valve   32x unif"),
]


class ValueAggCapture:
    """Capture each layer's value-aggregation output, i.e. `o_proj`'s input.

    A forward *pre*-hook sees the tensor after softmax(QK)V and the head concat
    but before the output projection — Li et al.'s measurement point. Storing
    only per-position moments keeps memory flat in the number of layers.
    """

    def __init__(self) -> None:
        self.sum: dict[int, torch.Tensor] = {}
        self.sumsq: dict[int, torch.Tensor] = {}
        self.n = 0
        self.handles: list = []

    def attach(self, model) -> int:
        layers = None
        for path in ("model.layers", "model.model.layers", "model.language_model.layers",
                     "gpt_neox.layers", "model.decoder.layers"):
            obj = model
            try:
                for part in path.split("."):
                    obj = getattr(obj, part)
                layers = obj
                break
            except AttributeError:
                continue
        if layers is None:
            raise SystemExit("could not locate the transformer layer list")
        for i, layer in enumerate(layers):
            attn = getattr(layer, "self_attn", None) or getattr(layer, "attention", None)
            proj = getattr(attn, "o_proj", None) or getattr(attn, "dense", None)
            if proj is None:
                raise SystemExit(f"layer {i}: no o_proj/dense to hook")
            self.handles.append(proj.register_forward_pre_hook(self._hook(i)))
        return len(layers)

    def _hook(self, layer: int):
        def hook(_mod, args):
            x = args[0].detach().float()            # [B, T, H*d_k]
            s, sq = x.sum(0), x.pow(2).sum(0)       # accumulate over batch
            if layer in self.sum:
                self.sum[layer] += s
                self.sumsq[layer] += sq
            else:
                self.sum[layer], self.sumsq[layer] = s, sq
            if layer == 0:
                self.n += x.shape[0]
            return None
        return hook

    def dim_var(self, layer: int) -> torch.Tensor:
        """Mean over hidden dims of the across-batch variance, per position [T]."""
        n = max(self.n, 1)
        mean = self.sum[layer] / n
        var = (self.sumsq[layer] / n - mean.pow(2)).clamp_min(0)
        return var.mean(-1)

    def remove(self) -> None:
        for h in self.handles:
            h.remove()


@torch.no_grad()
def dom_ratio(hidden: torch.Tensor) -> torch.Tensor:
    """DomRatio per position: max_j |h_j| / mean_k |h_k|  (their eq.), [B,T,C] -> [T]."""
    a = hidden.float().abs()
    return (a.amax(-1) / a.mean(-1).clamp_min(1e-9)).mean(0)


@torch.no_grad()
def run(path: str, gpu: str, batch: int, seq_len: int, dtype: str) -> dict:
    from transformers import AutoConfig, AutoModelForCausalLM
    device = "cpu" if gpu == "cpu" else f"cuda:{gpu}"
    td = torch.bfloat16 if (dtype == "bf16" and device != "cpu") else torch.float32
    cfg = AutoConfig.from_pretrained(path).get_text_config()
    load = {"dtype": td}
    if getattr(cfg, "num_hidden_layers", 0) and cfg.hidden_size >= 4096:
        load["device_map"] = "auto"
    model = AutoModelForCausalLM.from_pretrained(path, **load)
    if "device_map" not in load:
        model.to(device)
    model.eval()

    cap = ValueAggCapture()
    L = cap.attach(model)
    # Random ids, per their protocol: across-batch variance needs the sequences to
    # differ. A fixed corpus would confound "position 0 is un-averaged" with
    # "position 0 always holds the same token".
    g = torch.Generator().manual_seed(0)
    vocab = int(getattr(cfg, "vocab_size", 32000))
    ids = torch.randint(10, max(vocab - 10, 100), (batch, seq_len), generator=g)
    dev = next(model.parameters()).device
    out = model(input_ids=ids.to(dev), output_hidden_states=True, use_cache=False)

    pos = [p for p in POSITIONS if p < seq_len]
    layers = sorted(cap.sum)
    doc = {"model": path, "num_layers": L, "batch": batch, "seq_len": seq_len,
           "positions": pos, "layers": {}}
    for l in layers:
        v = cap.dim_var(l).cpu()
        content = v[CONTENT_MIN:].median().item()
        doc["layers"][str(l)] = {
            "dim_var_at": [float(v[p]) for p in pos],
            "dim_var_content_median": content,
            "discrepancy": float(v[0]) / max(content, 1e-12),
        }
    hs = out.hidden_states
    doc["dom_ratio"] = {}
    for l in range(min(len(hs), L + 1)):
        d = dom_ratio(hs[l].float().cpu())
        doc["dom_ratio"][str(l)] = {
            "pos0": float(d[0]),
            "content_median": float(d[CONTENT_MIN:].median()),
        }
    cap.remove()
    del model, out
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return doc


def summarize(doc: dict, label: str) -> None:
    lay = doc["layers"]
    disc = [(int(k), v["discrepancy"]) for k, v in lay.items()]
    disc.sort()
    l1 = dict(disc).get(1, float("nan"))               # their Layer-1 measurement
    peak_l, peak_v = max(disc, key=lambda kv: kv[1])
    dr = doc["dom_ratio"]
    dr_peak = max(((int(k), v["pos0"] / max(v["content_median"], 1e-9))
                   for k, v in dr.items()), key=lambda kv: kv[1])
    print(f"  {label}")
    print(f"     variance discrepancy  L1 = {l1:8.1f}x   peak = {peak_v:8.1f}x @L{peak_l}")
    print(f"     DomRatio pos0/content peak = {dr_peak[1]:6.2f}x @L{dr_peak[0]}")
    curve = lay.get("1") or lay[str(disc[0][0])]
    vals = curve["dim_var_at"]
    print("     dim-var by position:", " ".join(
        f"{p}:{v:.3g}" for p, v in zip(doc["positions"][:7], vals[:7])))


def main() -> int:
    p = argparse.ArgumentParser(description="test the variance-discrepancy account")
    p.add_argument("--model", default="")
    p.add_argument("--fleet", action="store_true", help="run the discriminating panel")
    p.add_argument("--gpu", default="0")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--dtype", default="bf16", choices=("bf16", "fp32"))
    a = p.parse_args()

    os.makedirs(OUTDIR, exist_ok=True)
    targets = ([(os.path.join(os.environ.get("ANCHOR_NORM_HF_DIR", os.path.expanduser("~/.cache/anchor_norm/hf_models")), m), lbl)
                for m, lbl in PANEL] if a.fleet
               else [(a.model, os.path.basename(a.model))])
    if not targets or not targets[0][0]:
        raise SystemExit("pass --model or --fleet")

    for path, label in targets:
        doc = run(path, a.gpu, a.batch, a.seq_len, a.dtype)
        name = os.path.basename(path)
        json.dump(doc, open(os.path.join(OUTDIR, f"{name}.json"), "w"), indent=1)
        summarize(doc, label)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
