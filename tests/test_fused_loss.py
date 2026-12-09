"""`GPT.forward(ids, targets=)` (base_train --fused-loss) returns the eager training loss.

The fused path moves softcap + cross-entropy inside the model so a compiled forward never keeps
the fp32 [B*T, V] logits; the 0.78B runs trained with it. Here, uncompiled, it must equal
`F.cross_entropy(model(ids), targets, ignore_index=-1)` to float precision, padding included,
for both pre-norms, and its gradients must match too.

Run with pytest, or: python -m tests.test_fused_loss
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from anchor_norm.gpt.configs import GPTConfig
from anchor_norm.gpt.models import GPT

_V = 128


def _model(pre_norm):
    torch.manual_seed(0)
    m = GPT(GPTConfig(vocab_size=_V, seq_len=64, num_layers=2, dim_embd=64, dim_head=32,
                      pre_norm=pre_norm))
    m.init_weights()
    return m.float()


def _data():
    torch.manual_seed(1)
    x = torch.randint(0, _V, (2, 32))
    y = torch.randint(0, _V, (2, 32))
    y[1, -5:] = -1                                        # ignored (padding) targets
    return x, y


def _eager_loss(m, x, y):
    logits = m(x)
    return F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), ignore_index=-1, reduction="mean")


def test_fused_loss_equals_eager_loss():
    x, y = _data()
    for pre_norm in ("RMS", "ANCHOR"):
        m = _model(pre_norm).eval()
        with torch.no_grad():
            fused, eager = m(x, targets=y), _eager_loss(m, x, y)
        assert fused.ndim == 0
        assert abs(fused.item() - eager.item()) < 1e-6, (pre_norm, fused.item(), eager.item())


def test_fused_loss_gradients_equal_eager_gradients():
    x, y = _data()
    grads = []
    for fused in (True, False):
        m = _model("ANCHOR")
        loss = m(x, targets=y) if fused else _eager_loss(m, x, y)
        loss.backward()
        grads.append({n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None})
    assert grads[0].keys() == grads[1].keys()
    for n in grads[0]:
        assert torch.allclose(grads[0][n], grads[1][n], atol=1e-6, rtol=1e-5), n


def test_no_targets_still_returns_logits():
    x, _ = _data()
    with torch.no_grad():
        out = _model("ANCHOR").eval()(x)
    assert out.shape == (2, 32, _V) and out.dtype == torch.float32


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
