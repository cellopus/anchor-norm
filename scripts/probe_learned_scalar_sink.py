"""Sink probe: does the BOS attention sink return under a free learnable scalar?

A common objection is that AnchorNorm's benefit "is just a learnable per-layer scalar."
This probe tests the mechanism half of that claim by reading the BOS massive activation
(RMSNorm BOS RMS ~1900, unbounded ~30) on four paired d8/bs32 models:

  vanilla  (RMSNorm)                        -> sink present (~1900x), the baseline
  pan      (unbounded)                      -> sink absent (~30); magnitude rides the anchor
  lscalar  (learned scalar: RMS pre-norm    -> prediction: the sink returns, because a
           with a free per-layer divisor)      content-independent scalar cannot carry
                                               per-token magnitude through RMSNorm
  detan    (detached anchor: AnchorNorm,    -> prediction: the sink stays absent, because the
           A=1, divisor stop-gradiented)       forward still divides by the anchor RMS; only
                                               the gradient feedback is cut

A sink that returns under `lscalar` while `detan` stays clean is a double dissociation: a
free scalar does not reproduce AnchorNorm, and it is the per-token anchor coupling in the
forward (not a temperature knob, not the gradient feedback) that removes the sink. Tags keep
their original short names. Reuses probe_anchor_stability's probe_gpt/report.

CPU forward-only (small batch); never touches the GPUs.

  uv run python -m scripts.probe_learned_scalar_sink [--seed 42]
"""

import sys

import torch

from anchor_norm.gpt.models import GPT
from anchor_norm.gpt.configs import TokenizerConfig
from anchor_norm.gpt.datasets import BestFitPackingLoader, ClimbMixDataset
from anchor_norm.gpt.tokenizer import RustBPETokenizer
from scripts.probe_anchor_stability import probe_gpt, report

DEVICE = "cpu"
GPT_BATCH = 4

# The paired d8/bs32 set of four (tag names): lscalar/detan are the controls; vanilla
# (RMSNorm) and pan (unbounded) are the reference points (sink present / absent).
MODELS = ("vanilla", "pan", "lscalar", "detan")


def main() -> None:
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 42
    torch.manual_seed(0)

    tags = {name: f"an-{name}-d8-bs32-s{seed}" for name in MODELS}
    models: dict[str, GPT] = {}
    for name, tag in tags.items():
        model, _, _ = GPT.load(tag, None, DEVICE)
        models[name] = model.float().eval()

    seq_len = models["vanilla"].config.seq_len
    tokenizer = RustBPETokenizer.from_directory(TokenizerConfig())
    ds = ClimbMixDataset(tokenizer, "val")
    ids, _, _ = next(iter(BestFitPackingLoader(ds, GPT_BATCH, seq_len, device=DEVICE)))
    print(f"GPT probe batch: {tuple(ids.shape)} (ClimbMix val, BOS-aligned), seed={seed}")
    assert (ids[:, 0] == tokenizer.get_bos_token_id()).all(), "anchor position is not BOS"

    for name, model in models.items():
        report(f"{name} (pre_norm={model.config.pre_norm}, anchor=BOS@0)", probe_gpt(model, ids))


if __name__ == "__main__":
    main()
