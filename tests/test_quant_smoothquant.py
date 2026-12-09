"""SmoothQuant baseline correctness (anchor_norm/core/quant.py).

The load-bearing invariant is that the per-input-channel migration is ALGEBRA-PRESERVING:
`(X/s) @ (s·W) == X @ W`. With quant off, the smoothed forward must equal the plain forward
to float precision; a wrong migration axis would silently corrupt every SmoothQuant number
(the comparison of an RMSNorm model with SmoothQuant against AnchorNorm with naive
quantization).

Run with pytest, or: uv run python -m tests.test_quant_smoothquant
"""

from __future__ import annotations

import torch

from anchor_norm.gpt.configs import GPTConfig
from anchor_norm.gpt.models import GPT
from anchor_norm.core.quant import QuantConfig, SCHEMES, quantized_linears, smoothquant_calibrate

_V, _L = 128, 2


def _model():
    torch.manual_seed(0)
    m = GPT(GPTConfig(vocab_size=_V, seq_len=64, num_layers=_L, dim_embd=64, dim_head=32,
                      pre_norm="ANCHOR"))
    m.init_weights()
    return m.float().eval()


def _batches(n=4):
    torch.manual_seed(1)
    return [(torch.randint(0, _V, (2, 32)), torch.randint(0, _V, (2, 32)), {}) for _ in range(n)]


def test_calibrate_finds_every_linear_site():
    # 4 stacked projections per layer (w_qkv/w_o/w_fc/w_proj) + the lm_head.
    smooth = smoothquant_calibrate(_model(), _batches(), steps=4)
    assert len(smooth) == 4 * _L + 1


def test_migration_is_algebra_preserving():
    m, b = _model(), _batches()
    smooth = smoothquant_calibrate(m, b, steps=4)
    x = b[0][0]
    with torch.no_grad():
        plain = m(x)
        # smooth=True config but NO bits ⇒ fake_quant is a passthrough, so the only effect is
        # the migration, which must cancel: (X/s) @ (s·W) == X @ W.
        with quantized_linears(QuantConfig("smoothonly", smooth=True), smooth=smooth):
            migrated = m(x)
    assert (plain - migrated).abs().max().item() < 1e-3


def test_smoothquant_scheme_runs_and_is_finite():
    m, b = _model(), _batches()
    smooth = smoothquant_calibrate(m, b, steps=4)
    with torch.no_grad():
        with quantized_linears(SCHEMES["w8a8_pertensor_sq"], smooth=smooth):
            out = m(b[0][0])
    assert torch.isfinite(out).all()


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
