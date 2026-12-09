"""KV-cache decoding must reproduce the full forward, for every norm geometry.

Two things go wrong in a decode step unless they are handled:
  - the causal mask: SDPA's ``is_causal`` aligns a ``Tq < Tk`` mask top-left, so a step's queries
    would see only the first keys (`core.attention` builds the bottom-right mask);
  - the anchor: a step's new tokens do not include position 0, so every anchored norm would read
    its reference off the newest token (`core.norms.AnchorTape` records it at the prefill).

Each case prefills, decodes a multi-token chunk and then single tokens, and compares every logit
with one full forward over the same tokens. Non-causal references must refuse to decode rather
than decode wrong.

Run with pytest, or directly (pytest is not a hard dep):

    uv run python -m tests.test_kv_decode
"""

from __future__ import annotations

import torch

from anchor_norm.gpt.configs import GPTConfig
from anchor_norm.gpt.models import GPT

# Tiny, CPU-only, fp32 — decode must match the full forward to float rounding.
_V, _T, _L = 256, 40, 4

_CASES = {
    "RMSNorm": dict(pre_norm="RMS"),
    "AnchorNorm A=1": dict(pre_norm="ANCHOR"),
    "AnchorNorm A=2": dict(pre_norm="ANCHOR", anchor_bound=2.0),
    "unbounded": dict(pre_norm="ANCHOR", anchor_bound=float("inf"), anchor_bound_form="clip"),
    "detached anchor": dict(pre_norm="ANCHOR_DETACHED"),
    "learned scalar": dict(pre_norm="LEARNED_SCALAR"),
    "AnchorNorm + anchored QK": dict(pre_norm="ANCHOR", qk_norm="ANCHOR"),
    "anchored V norm": dict(pre_norm="RMS", v_norm="ANCHOR"),
    "anchor post-norm": dict(pre_norm="RMS", post_norm="ANCHOR"),
    "anchor trunk norm": dict(pre_norm="RMS", trunk_norm="ANCHOR"),
    "attention-only anchor": dict(pre_norm="RMS", pre_norm_attn="ANCHOR"),
    "prefix reference": dict(pre_norm="ANCHOR", anchor_ref="prefix"),
    "anchor index 2": dict(pre_norm="ANCHOR", anchor_index=2),
    "swiglu": dict(pre_norm="ANCHOR", mlp_activation="swiglu"),
}


def _build(seed: int = 0, **cfg_kwargs) -> GPT:
    """A tiny fp32 GPT with every weight perturbed, so that every block changes the stream."""
    torch.manual_seed(seed)
    cfg = GPTConfig(vocab_size=_V, seq_len=_T, num_layers=_L, dim_embd=64, dim_head=32, **cfg_kwargs)
    model = GPT(cfg)
    model.init_weights()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))
    return model.float().eval()


def _ids(seed: int = 7) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, _V, (2, _T), generator=g)


def _decode(model: GPT, ids: torch.Tensor, prefill: int = 12, chunk: int = 8) -> torch.Tensor:
    """Logits from a prefill, one multi-token chunk, then one token at a time."""
    model.init_kv_cache(batch_size=ids.size(0), seq_capacity=ids.size(1))
    try:
        outs = [model(ids[:, :prefill]), model(ids[:, prefill:prefill + chunk])]
        for t in range(prefill + chunk, ids.size(1)):
            outs.append(model(ids[:, t:t + 1]))
    finally:
        model.kv_cache = None
    return torch.cat(outs, dim=1)


def _raises(exc: type[Exception], fn, match: str | None = None) -> None:
    try:
        fn()
    except exc as e:
        assert match is None or match in str(e), f"{exc.__name__} without {match!r}: {e}"
    else:
        raise AssertionError(f"expected {exc.__name__}")


@torch.no_grad()
def test_decode_matches_full_forward():
    ids = _ids()
    for name, cfg in _CASES.items():
        model = _build(**cfg)
        full = model(ids)
        dec = _decode(model, ids)
        assert dec.shape == full.shape, name
        torch.testing.assert_close(dec, full, rtol=1e-4, atol=1e-4, msg=f"{name}: decode != full forward")


@torch.no_grad()
def test_decode_differs_without_the_anchor():
    """Guards the test itself: the anchor is what the decode has to get right."""
    model = _build(pre_norm="ANCHOR")
    ids = _ids()
    full = model(ids)
    # Each single-token forward, without a cache, anchors on its own token: far from the full forward.
    alone = torch.cat([model(ids[:, t:t + 1]) for t in range(_T)], dim=1)
    assert (alone[:, 1:] - full[:, 1:]).abs().max() > 1e-2


@torch.no_grad()
def test_non_causal_reference_refuses_to_decode():
    for ref in ("mean", "median"):
        model = _build(pre_norm="ANCHOR", anchor_ref=ref)
        model.init_kv_cache(batch_size=2, seq_capacity=_T)
        _raises(NotImplementedError, lambda: model(_ids()[:, :12]))
        model.kv_cache = None


@torch.no_grad()
def test_decode_before_prefill_raises():
    model = _build(pre_norm="ANCHOR")
    model.init_kv_cache(batch_size=2, seq_capacity=_T)
    model.kv_cache.step(4)        # as if a prefill had run outside the model
    _raises(RuntimeError, lambda: model(_ids()[:, 4:5]), match="prefill")
    model.kv_cache = None


@torch.no_grad()
def test_prefill_must_contain_the_anchor():
    model = _build(pre_norm="ANCHOR", anchor_index=2)
    model.init_kv_cache(batch_size=2, seq_capacity=_T)
    _raises(ValueError, lambda: model(_ids()[:, :2]), match="anchor")
    model.kv_cache = None


@torch.no_grad()
def test_no_cache_forward_is_untouched():
    """Without a KV cache no tape is active, so a forward never records or replays."""
    from anchor_norm.core import norms
    model = _build(pre_norm="ANCHOR")
    model(_ids())
    assert norms._TAPE is None


if __name__ == "__main__":
    test_decode_matches_full_forward()
    test_decode_differs_without_the_anchor()
    test_non_causal_reference_refuses_to_decode()
    test_decode_before_prefill_raises()
    test_prefill_must_contain_the_anchor()
    test_no_cache_forward_is_untouched()
    print("all KV-decode tests passed")
