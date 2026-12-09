"""Decoupled AdamW weight decay on bf16 parameters (anchor_norm/core/optimizer.py).

The model trains with bf16 parameters. Applied as its own op, `p.mul_(1 - lr*wd)` changes a
bf16 value by less than half an ulp whenever lr*wd < 2^-9, so it rounds away. The reported runs
used that separate op, and with the embedding and head settings (lr*wd ~ 2e-4) their decay
never acted. This release's step folds the decay into the fp32 update and rounds once. Checked
here:
  * at wd = 0 the step is the plain AdamW update, bit for bit on CUDA, so --wd-scale 0 (the
    default) reproduces the reported runs, whose decay rounded away (on CPU the reported runs'
    in-place bf16 add rounds differently, so there the check is against the update computed
    in fp32 and rounded once);
  * at wd > 0 the folded decay moves bf16 weights, where the separate op did not;
  * --wd-scale defaults to 0 and OptimizerConfig turns it into zero embedding/head decay.

Run with pytest, or: python -m tests.test_weight_decay
"""

from __future__ import annotations

import torch

from anchor_norm.core.optimizer import MuonAdamW, OptimizerConfig, adamw_step

_B1, _B2, _EPS = 0.8, 0.995, 1e-10       # the embedding group's betas and the AdamW eps


class _Skip(Exception):
    """Raised by a test that cannot run here (no CUDA); reported as SKIP, not FAIL."""


def _skip(reason: str):
    if __name__ != "__main__":                            # collected by pytest
        import pytest
        pytest.skip(reason)
    raise _Skip(reason)


def _t(v):
    return torch.tensor(float(v), dtype=torch.float32)


def _plain_step(p, g, m, v, step, lr, fp32=False):
    """The AdamW update with no decay: as the reported runs' step computed it (an in-place
    bf16 add), or with `fp32` computed in fp32 and rounded to p's dtype once."""
    m.lerp_(g, 1 - _t(_B1))
    v.lerp_(g.square(), 1 - _t(_B2))
    bias1, bias2 = 1 - _t(_B1) ** _t(step), 1 - _t(_B2) ** _t(step)
    denom = (v / bias2).sqrt() + _t(_EPS)
    if fp32:
        p.copy_(torch.add(p.float(), m / denom, alpha=-(_t(lr) / bias1)))
    else:
        p.add_(m / denom, alpha=-(_t(lr) / bias1))


def _separate_decay_step(p, g, m, v, step, lr, wd):
    """The reported runs' step: decay as a separate bf16 op, then the update."""
    p.mul_(1 - _t(lr) * _t(wd))
    _plain_step(p, g, m, v, step, lr)


def _release_step(p, g, m, v, step, lr, wd):
    adamw_step(p, g, m, v, _t(step), _t(lr), _t(_B1), _t(_B2), _t(_EPS), _t(wd))


def _run(step_fn, wd, steps=60, lr=0.2, device="cpu", **kw):
    torch.manual_seed(0)
    p = torch.randn(256, 64, device=device).to(torch.bfloat16)
    m, v = torch.zeros_like(p), torch.zeros_like(p)
    gen = torch.Generator(device=device).manual_seed(1)
    for s in range(1, steps + 1):
        g = torch.randn(p.shape, generator=gen, device=device).to(torch.bfloat16)
        if wd is None:
            step_fn(p, g, m, v, s, lr, **kw)
        else:
            step_fn(p, g, m, v, s, lr, wd, **kw)
    return p


def _devices():
    return ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def test_zero_decay_matches_the_reported_update_bit_for_bit_on_cuda():
    if not torch.cuda.is_available():
        _skip("the reported runs trained on CUDA; the CPU bf16 in-place add rounds differently")
    assert torch.equal(_run(_release_step, 0.0, device="cuda"),
                       _run(_plain_step, None, device="cuda"))


def test_zero_decay_is_the_plain_update():
    for dev in _devices():
        assert torch.equal(_run(_release_step, 0.0, device=dev),
                           _run(_plain_step, None, device=dev, fp32=True)), dev


def test_separate_decay_rounds_away_in_bf16():
    # lr * wd = 2e-4 < 2^-9: the separate decay op leaves every bf16 weight where it was.
    for dev in _devices():
        assert torch.equal(_run(_separate_decay_step, 0.001, device=dev),
                           _run(_plain_step, None, device=dev)), dev


def test_folded_decay_moves_bf16_weights():
    for dev in _devices():
        plain = _run(_release_step, 0.0, device=dev).float()
        decayed = _run(_release_step, 0.001, device=dev).float()
        assert not torch.equal(plain, decayed), dev
        # 60 steps of (1 - 2e-4) shrink an fp32 weight by ~1.2%; bf16 keeps a good part of it.
        shrink = 1 - decayed.norm().item() / plain.norm().item()
        assert 0.002 < shrink < 0.02, (dev, shrink)


def test_wd_scale_sets_the_adamw_group_decay():
    for wd_scale, emb, head in ((0.0, 0.0, 0.0), (1.0, 0.001, 0.01)):
        cfg = OptimizerConfig(wd_scale=wd_scale)
        assert (cfg.embedding_weight_decay, cfg.unembedding_weight_decay, cfg.matrix_weight_decay) == (emb, head, 0.0)


def test_optimizer_step_decays_only_when_wd_scale_is_positive():
    def train(wd_scale):
        cfg = OptimizerConfig(wd_scale=wd_scale)
        torch.manual_seed(0)
        p = torch.nn.Parameter(torch.randn(256, 64).to(torch.bfloat16))
        opt = MuonAdamW([dict(params=[p], kind="adamw", lr=cfg.embedding_lr, initial_lr=cfg.embedding_lr,
                              betas=cfg.embedding_betas, eps=cfg.adamw_eps,
                              weight_decay=cfg.embedding_weight_decay)])
        gen = torch.Generator().manual_seed(1)
        for _ in range(60):
            p.grad = torch.randn(p.shape, generator=gen).to(torch.bfloat16)
            opt.step()
        return p.detach().float()
    off, on = train(0.0), train(1.0)
    ref = _run(_plain_step, None, fp32=True).float()
    assert torch.equal(off, ref)                          # wd_scale 0: no decay, the plain update
    assert on.norm().item() < off.norm().item()           # wd_scale 1: the recipe's decay acts


def test_base_train_wd_scale_defaults_to_zero():
    from scripts.base_train import build_parser
    assert build_parser().parse_args([]).wd_scale == 0.0
    assert build_parser().parse_args(["--wd-scale", "1"]).wd_scale == 1.0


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
