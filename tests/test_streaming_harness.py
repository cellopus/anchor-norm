"""Correctness tests for the long-context / streaming harness (scripts/streaming_eval).

The load-bearing invariant is **fidelity**: the per-layer `sink_mass` probe recomputes the
attention probabilities that SDPA fuses away (it must match SDPA), so a regression in the
recompute would silently corrupt the measured attention mass on position 0 (whether the sink's
attention survives once the massive activation is gone). Also smoke-checks that the three eval
entry points run and return well-formed output on a tiny model.

Run with pytest, or: uv run python -m tests.test_streaming_harness
"""

from __future__ import annotations

import math

import torch

from anchor_norm.gpt.configs import GPTConfig
from anchor_norm.gpt.models import GPT
from anchor_norm.core.norms import rmsnorm
from anchor_norm.core.attention import attention
from anchor_norm.gpt.blocks import RoPECache
import scripts.streaming_eval as streaming

_V = 128


def _tiny_model():
    torch.manual_seed(0)
    m = GPT(GPTConfig(vocab_size=_V, seq_len=64, num_layers=2, dim_embd=64, dim_head=32,
                      pre_norm="ANCHOR"))
    m.init_weights()
    return m.float().eval()


def _stream(n=400):
    torch.manual_seed(1)
    return torch.cat([torch.tensor([0]), torch.randint(1, _V, (n,))])   # bos=0 at pos 0


def test_attention_recompute_matches_sdpa():
    # The sink_mass probe's recomputed softmax(qk) must reproduce SDPA's output to ~float eps,
    # AND be a valid causal distribution (rows sum to 1, no future attention).
    B, T, H, D = 1, 12, 2, 32
    torch.manual_seed(2)
    x_in = torch.randn(B, T, H * D)
    w_qkv = torch.randn(H * D, 3 * H * D) * 0.1
    pe = RoPECache(D, 64, 100000.0); pe.reset_buffers()

    A, v = streaming.attention_weights(x_in, w_qkv, H, D, pe, 0, rmsnorm)
    assert torch.allclose(A.sum(-1), torch.ones_like(A.sum(-1)), atol=1e-5)
    assert A[..., 1, 2:].abs().max() < 1e-12, "attended to a future key (mask broken)"

    o_mine = (A.float() @ v.float()).transpose(1, 2)                    # [B, T, H, D]
    qkv = (x_in @ w_qkv).view(B, T, 3, H, D); q, k, vv = qkv.unbind(2)
    q, k = pe(q, 0), pe(k, 0)
    o_sdpa = attention(q, k, vv, is_causal=True, qk_norm=rmsnorm)       # the model's real path
    assert (o_mine - o_sdpa).abs().max().item() < 1e-3


def test_eval_length_runs():
    out = streaming.eval_length(_tiny_model(), _stream(), token_bytes=_bytes(), lengths=[16, 32, 48])
    assert set(out) == {16, 32, 48}
    for m in out.values():
        assert math.isfinite(m["ppl"]) and m["bpb"] > 0


def test_eval_streaming_runs_both_regimes():
    st = streaming.eval_streaming(_tiny_model(), _stream(), window=8, sink=2, n_positions=8)
    assert math.isfinite(st["with_sink"]) and math.isfinite(st["no_sink"])
    assert st["no_sink_minus_with_sink"] == st["no_sink"] - st["with_sink"]


def test_eval_sinkmass_is_per_layer_probability():
    sm = streaming.eval_sinkmass(_tiny_model(), _stream(), length=24)
    assert len(sm["sink_mass"]) == 2                                    # one per layer
    assert all(0.0 <= x <= 1.0 for x in sm["sink_mass"])               # it's a probability mass


def _bytes():
    b = torch.ones(_V)
    b[0] = 0                                                            # exclude bos (0 bytes)
    return b


if __name__ == "__main__":
    tests = sorted((n, f) for n, f in globals().items()
                   if n.startswith("test_") and callable(f))
    failed = 0
    for name, fn in tests:
        try:
            fn(); print(f"  PASS  {name}")
        except Exception as e:  # noqa: BLE001
            failed += 1; print(f"  FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    raise SystemExit(1 if failed else 0)
