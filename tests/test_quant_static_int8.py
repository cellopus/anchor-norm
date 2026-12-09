"""Static per-tensor and real-int8 W8A8 paths (anchor_norm/core/quant.py).

Two invariants carry the deployed-INT8 table:
  * a static scheme is the dynamic one with the scale frozen: calibrated on the very batch it
    then evaluates, it must reproduce dynamic per-tensor fake-quant, and beyond the calibrated
    range it must saturate rather than rescale;
  * the real int8 GEMM computes the same thing as fake-quant (int32 accumulation is exact), so
    "real kernels match the simulation" is a property of the code, not of one model.
The int8 GEMM (`torch._int_mm`) runs on CUDA; those tests skip cleanly without it.

Run with pytest, or: python -m tests.test_quant_static_int8
"""

from __future__ import annotations

import torch

from anchor_norm.core.quant import (SCHEMES, fake_quant, fake_quant_static, int8_matmul, int8_weight,
                                    quantized_linears, static_act_calibrate)
from anchor_norm.gpt.configs import GPTConfig
from anchor_norm.gpt.models import GPT

_V, _L = 128, 2


class _Skip(Exception):
    """Raised by a test that cannot run here (no CUDA); reported as SKIP, not FAIL."""


def _skip(reason: str):
    if __name__ != "__main__":                            # collected by pytest
        import pytest
        pytest.skip(reason)
    raise _Skip(reason)


def _model(pre_norm="ANCHOR"):
    torch.manual_seed(0)
    m = GPT(GPTConfig(vocab_size=_V, seq_len=64, num_layers=_L, dim_embd=64, dim_head=32,
                      pre_norm=pre_norm))
    m.init_weights()
    return m.float().eval()


def _batches(n=1, seed=1):
    torch.manual_seed(seed)
    return [(torch.randint(0, _V, (2, 32)), torch.randint(0, _V, (2, 32)), {}) for _ in range(n)]


def test_static_with_own_amax_equals_dynamic_fake_quant():
    torch.manual_seed(2)
    x = torch.randn(4, 16, 64) * 3
    ref = fake_quant(x, 8, None)
    got = fake_quant_static(x, 8, x.abs().amax())
    assert torch.equal(ref, got)


def test_static_saturates_beyond_calibrated_range():
    x = torch.tensor([-4.0, -1.0, 0.5, 1.0, 4.0])
    got = fake_quant_static(x, 8, torch.tensor(1.0))
    assert got.abs().max().item() <= 1.0 + 1e-6          # clipped to the calibrated amax
    assert torch.allclose(got[1:4], fake_quant(x[1:4], 8, None), atol=1e-6)


def test_calibration_finds_every_linear_site():
    scales = static_act_calibrate(_model(), _batches(), steps=1)
    assert len(scales) == 4 * _L + 1                      # w_qkv/w_o/w_fc/w_proj per layer + lm_head
    assert all(v.ndim == 0 and v.item() > 0 for v in scales.values())


def test_static_scheme_calibrated_on_eval_batch_equals_dynamic():
    m, b = _model(), _batches()
    x = b[0][0]
    scales = static_act_calibrate(m, b, steps=1)
    with torch.no_grad():
        with quantized_linears(SCHEMES["w8a8_pertensor"]):
            dyn = m(x)
        with quantized_linears(SCHEMES["w8a8_pertensor_static"], act_scales=scales):
            sta = m(x)
    assert (dyn - sta).abs().max().item() < 1e-5


def test_static_scheme_requires_scales():
    m, x = _model(), _batches()[0][0]
    try:
        with torch.no_grad(), quantized_linears(SCHEMES["w8a8_pertensor_static"]):
            m(x)
    except AssertionError:
        return
    raise AssertionError("a static scheme without act_scales must refuse to run")


def test_int8_weight_matches_per_channel_fake_quant():
    torch.manual_seed(3)
    for w, in_axis in ((torch.randn(64, 48), 0), (torch.randn(48, 64), 1)):
        w_q, scale = int8_weight(w, in_axis)
        assert w_q.dtype == torch.int8 and w_q.shape == (64, 48)   # [C_in, C_out] either way
        deq = w_q.float() * scale
        ref = fake_quant(w, 8, (in_axis,))
        ref = ref if in_axis == 0 else ref.t()
        assert torch.allclose(deq, ref, atol=1e-6)


def test_int8_matmul_matches_fake_quant_reference():
    if not torch.cuda.is_available():
        _skip("torch._int_mm needs CUDA")
    torch.manual_seed(4)
    w = torch.randn(256, 128, device="cuda")
    w_q, w_s = int8_weight(w, 0)
    w_ref = fake_quant(w, 8, (0,))
    for rows in (5, 64):                                  # 5 exercises the M <= 16 zero-padding
        a = torch.randn(2, rows, 256, device="cuda")
        a[0, 0, 0] = 40.0                                 # one outlier sets the per-tensor scale
        for gran, dims, amax in (("per_tensor", None, None), ("per_token", (-1,), None),
                                 ("per_tensor", None, torch.tensor(20.0, device="cuda"))):
            got = int8_matmul(a, w_q, w_s, gran, static_amax=amax)
            a_ref = fake_quant(a, 8, dims) if amax is None else fake_quant_static(a, 8, amax)
            ref = a_ref @ w_ref
            assert got.shape == ref.shape
            err = (got - ref).abs().max().item() / ref.abs().max().item()
            assert err < 1e-5, (rows, gran, err)


def test_int8_scheme_tracks_fake_scheme_on_a_model():
    if not torch.cuda.is_available():
        _skip("torch._int_mm needs CUDA")
    m = _model().cuda()
    x = _batches()[0][0].cuda()
    scales = static_act_calibrate(m, [(x,)], steps=1)
    with torch.no_grad():
        for fake, real in (("w8a8_pertensor", "w8a8_pertensor_int8"),
                           ("w8a8_pertensor_static", "w8a8_pertensor_static_int8"),
                           ("w8a8_pertoken", "w8a8_pertoken_int8")):
            with quantized_linears(SCHEMES[fake], act_scales=scales):
                ref = m(x)
            with quantized_linears(SCHEMES[real], act_scales=scales):
                got = m(x)
            assert (got - ref).abs().max().item() < 1e-3, (fake, real)


if __name__ == "__main__":
    tests = sorted((n, f) for n, f in globals().items()
                   if n.startswith("test_") and callable(f))
    failed = skipped = 0
    for name, fn in tests:
        try:
            fn(); print(f"  PASS  {name}")
        except _Skip as e:
            skipped += 1; print(f"  SKIP  {name}: {e}")
        except Exception as e:  # noqa: BLE001
            failed += 1; print(f"  FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed - skipped}/{len(tests)} passed, {skipped} skipped")
    raise SystemExit(1 if failed else 0)
