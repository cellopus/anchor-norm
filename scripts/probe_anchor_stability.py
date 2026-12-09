"""Probe: is the anchor token a magnitude-stable reference?

For the induced gain g_t = rms(x_t)/rms(x_0) to be a meaningful signal, AnchorNorm needs
the anchor to be a *magnitude-stable reference token*. The BOS anchor is expected to be
stable (the attention-sink / massive-activation dynamic).

For each model (at init and at the final checkpoint) this records, at every
block input (what the pre-norm actually sees):

  - anchor_rms : mean over the batch of rms(x[:, anchor])
  - anchor_cv  : std/mean of anchor_rms across the batch — gauge stability
                 across samples (0 = perfectly content-independent)
  - g median / p99 / max over the content tokens (1..T) — how strongly the
    whole sequence gets rescaled

Runs on CPU (forward-only, small batch) so it never touches the GPUs.

  uv run python -m scripts.probe_anchor_stability
"""

import torch

from anchor_norm.gpt.models import GPT

DEVICE = "cpu"
GPT_BATCH = 4

# gpt-pan = the unbounded model (trained before the bounded default); gpt-a1t = AnchorNorm
# (A=1, tanh), the default; gpt-vanilla = RMSNorm. All d12.
GPT_TAGS = {
    "gpt-pan": "an-pan-d12-bs32-s42",
    "gpt-a1t": "an-r20d-a1t-d12-s42",
    "gpt-vanilla": "an-vanilla-d12-bs32-s42",
}


def layer_stats(x: torch.Tensor, content_slice: slice, anchor_index: int = 0) -> dict:
    """x: [B, T, C] block input. Returns anchor/gain stats for one layer."""
    rms = x.float().pow(2).mean(dim=-1).sqrt()          # [B, T]
    a = rms[:, anchor_index]                            # [B]
    g = rms[:, content_slice] / a[:, None]              # [B, Tc]
    return {
        "anchor_rms": a.mean().item(),
        "anchor_cv": (a.std() / a.mean()).item() if a.numel() > 1 else 0.0,
        "g_med": g.median().item(),
        "g_p99": g.flatten().float().quantile(0.99).item(),
        "g_max": g.max().item(),
    }


def report(name: str, rows: list[dict]) -> None:
    print(f"\n### {name}")
    print(f"{'layer':>5} {'anchor_rms':>11} {'anchor_cv':>10} {'g_med':>9} {'g_p99':>9} {'g_max':>10}")
    for i, r in enumerate(rows):
        print(f"{i:>5} {r['anchor_rms']:>11.4f} {r['anchor_cv']:>10.4f} "
              f"{r['g_med']:>9.3f} {r['g_p99']:>9.3f} {r['g_max']:>10.3f}")


@torch.no_grad()
def probe_gpt(model: GPT, ids: torch.Tensor) -> list[dict]:
    """Replicates GPT.forward, recording stats at every block input."""
    cfg = model.config
    x = model.wte(ids)
    content = slice(1, ids.shape[1])
    rows = []
    for i in range(cfg.num_layers):
        rows.append(layer_stats(x, content))
        x = model.blocks(
            x, layer_idx=i, norm_factory=model.norm_factory,
            norm_factory_attn=model.norm_factory_attn, pe_cache=model.pe_cache,
            pos_start=0, kv_cache=None,
        )
    rows.append(layer_stats(x, content))
    return rows


def fresh_init(model_cls, config):
    with torch.device("meta"):
        model = model_cls(config)
    model.to_empty(device=DEVICE)
    model.init_weights()
    return model.float().eval()


def main() -> None:
    torch.manual_seed(0)

    # --- one ClimbMix val batch (shared across all GPT probes) ---
    from anchor_norm.gpt.configs import TokenizerConfig
    from anchor_norm.gpt.datasets import BestFitPackingLoader, ClimbMixDataset
    from anchor_norm.gpt.tokenizer import RustBPETokenizer

    gpt_models: dict[str, GPT] = {}
    for name, tag in GPT_TAGS.items():
        model, _, _ = GPT.load(tag, None, DEVICE)
        gpt_models[name] = model.float().eval()
    gpt_models["gpt-pan-INIT"] = fresh_init(GPT, gpt_models["gpt-pan"].config)

    seq_len = gpt_models["gpt-pan"].config.seq_len
    tokenizer = RustBPETokenizer.from_directory(TokenizerConfig())
    ds = ClimbMixDataset(tokenizer, "val")
    ids, _, _ = next(iter(BestFitPackingLoader(ds, GPT_BATCH, seq_len, device=DEVICE)))
    print(f"GPT probe batch: {tuple(ids.shape)} (ClimbMix val, BOS-aligned)")
    assert (ids[:, 0] == tokenizer.get_bos_token_id()).all(), "anchor position is not BOS"

    for name, model in gpt_models.items():
        report(f"{name} (pre_norm={model.config.pre_norm}, anchor=BOS@0)", probe_gpt(model, ids))


if __name__ == "__main__":
    main()
