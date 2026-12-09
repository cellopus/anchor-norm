"""Correctness tests for the pre-norm variants.

Guards the main invariant: **the parameter-free variants have identical parameter counts**
(RMSNorm, AnchorNorm, the unbounded model, AnchorNorm with an anchored QK norm, the anchor
post-norm and the detached anchor differ only in the normalization geometry). Also checks the
learned-scalar control: that `c_log` is created, counted, optimizer-routed, and actually
trains, while every other variant has no such parameter.

Run with pytest, or directly (pytest is not a hard dep):

    uv run python -m tests.test_pre_norm_variants
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from anchor_norm.gpt.configs import GPTConfig
from anchor_norm.gpt.models import GPT

# Tiny, CPU-only, no data/GPU dependency — these are wiring/invariant tests.
_V, _T, _L = 256, 16, 2


def _build(pre_norm: str, *, seed: int = 0, **cfg_kwargs) -> GPT:
    """A tiny, deterministically-initialized GPT with the given pre-norm variant."""
    torch.manual_seed(seed)
    cfg = GPTConfig(vocab_size=_V, seq_len=_T, num_layers=_L, dim_embd=64,
                    dim_head=32, mlp_ratio=4, pre_norm=pre_norm, **cfg_kwargs)
    torch.manual_seed(seed)            # re-seed so init draws do not depend on the variant
    model = GPT(cfg)
    model.init_weights()
    return model.float()               # CPU test: stay in fp32


def _batch(seed: int = 123):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, _V, (2, _T), generator=g)
    tgt = torch.randint(0, _V, (2, _T), generator=g)
    return ids, tgt


def _ce(model: GPT, ids, tgt):
    return F.cross_entropy(model(ids).view(-1, _V), tgt.view(-1))


# --- the param-free variants: every geometry, identical parameter count -------------

# Each is parameter-free, so all must have the SAME total param count and no learned scalars.
_PARAM_FREE_VARIANTS = {
    "RMSNorm":    dict(pre_norm="RMS"),
    "AnchorNorm": dict(pre_norm="ANCHOR"),                    # bounded tanh A=1 default
    "unbounded":  dict(pre_norm="ANCHOR", anchor_bound=float("inf")),  # A = inf
    "AnchorNorm + anchored QK": dict(pre_norm="ANCHOR", qk_norm="ANCHOR"),
    "anchor post-norm": dict(pre_norm="RMS", post_norm="ANCHOR"),
    "detached anchor":  dict(pre_norm="ANCHOR_DETACHED"),
}


def test_param_free_variants_have_equal_param_counts():
    counts = {}
    for name, cfg in _PARAM_FREE_VARIANTS.items():
        extra = {k: v for k, v in cfg.items() if k != "pre_norm"}
        m = _build(cfg["pre_norm"], **extra)
        np = m.num_parameters()
        assert m.blocks.c_log is None, f"{name} unexpectedly grew a c_log parameter"
        assert np["learned_scalars"] == 0, f"{name} has learned_scalars={np['learned_scalars']}"
        counts[name] = np["total"]
    uniq = set(counts.values())
    assert len(uniq) == 1, f"param-free variants diverged in param count: {counts}"


def test_all_variants_build_forward_backward():
    ids, tgt = _batch()
    for pre_norm in ("RMS", "ANCHOR", "LEARNED_SCALAR", "ANCHOR_DETACHED"):
        m = _build(pre_norm)
        loss = _ce(m, ids, tgt)
        assert torch.isfinite(loss), f"{pre_norm} produced non-finite loss"
        loss.backward()               # must not raise (every trainable param has a grad path)


def test_num_parameters_bookkeeping_holds():
    # num_parameters() internally asserts total == matrices + head + embedding + gates;
    # calling it on every variant checks the bookkeeping stays exact.
    for pre_norm in ("RMS", "ANCHOR", "LEARNED_SCALAR", "ANCHOR_DETACHED"):
        _build(pre_norm).num_parameters()


# --- learned-scalar: counted, routed, trains; param-free variants untouched -----

def test_learned_scalar_adds_exactly_two_per_layer():
    base = _build("RMS").num_parameters()["total"]
    m = _build("LEARNED_SCALAR")
    np = m.num_parameters()
    assert m.blocks.c_log is not None and tuple(m.blocks.c_log.shape) == (_L, 2)
    assert np["learned_scalars"] == 2 * _L
    assert np["total"] == base + 2 * _L, "learned-scalar count must be exactly 2·num_layers"


def test_learned_scalar_at_init_matches_rms_forward():
    # c_log init 0 ⇒ exp(0)=1 ⇒ the pre-norm input is unscaled ⇒ identical to plain RMS.
    ids, _ = _batch()
    with torch.no_grad():
        rms = _build("RMS", seed=7)(ids)
        ls = _build("LEARNED_SCALAR", seed=7)(ids)
    assert (rms - ls).abs().max().item() == 0.0, "LEARNED_SCALAR@init must equal RMS forward"


def test_learned_scalar_c_log_trains():
    """c_log must receive gradient once the residual branch is active (not frozen).

    At init w_o/w_proj are zero (the identity-residual trick), so the grad to any
    branch-INPUT scale — c_log, initialized like a ReZero gate — is zero at step 1.
    Activate the branch and confirm c_log then learns.
    """
    ids, tgt = _batch()
    m = _build("LEARNED_SCALAR")
    _ce(m, ids, tgt).backward()
    assert m.blocks.c_log.grad is not None, "c_log got no grad path (not connected to autograd)"
    assert m.blocks.c_log.grad.abs().sum() == 0, "expected zero grad at zero-init (branch off)"
    with torch.no_grad():                                  # nudge the output projections off zero
        m.blocks.attns.w_o.normal_(0, 0.02)
        m.blocks.mlps.matrices[-1].normal_(0, 0.02)        # MLP w_proj
        m.blocks.c_log.grad = None
    _ce(m, ids, tgt).backward()
    assert m.blocks.c_log.grad.abs().sum() > 0, "c_log still frozen with an active branch"


def test_optimizer_routing_is_complete():
    # Replicates create_optimizer's own asserts: every trainable param has a role,
    # no stray ids, and c_log routes to the no-weight-decay AdamW group.
    for pre_norm in ("RMS", "LEARNED_SCALAR"):
        m = _build(pre_norm)
        roles = m.optimizer_param_roles()
        trainable = {id(p) for p in m.parameters() if p.requires_grad}
        assert not (trainable - set(roles)), f"{pre_norm}: unrouted trainable param(s)"
        assert not (set(roles) - trainable), f"{pre_norm}: stray role id(s)"
        if m.blocks.c_log is not None:
            assert roles[id(m.blocks.c_log)] == "adamw_nodecay"


def test_anchor_detached_forward_matches_anchor_and_is_param_free():
    # detach() changes only the backward graph, not the forward value.
    ids, _ = _batch()
    with torch.no_grad():
        a = _build("ANCHOR", seed=7)(ids)
        ad = _build("ANCHOR_DETACHED", seed=7)(ids)
    assert (a - ad).abs().max().item() == 0.0, "ANCHOR_DETACHED forward must equal ANCHOR"
    assert _build("ANCHOR_DETACHED").blocks.c_log is None


def test_control_variants_reject_per_sublayer_overrides():
    # LEARNED_SCALAR / ANCHOR_DETACHED are whole-pre-norm controls; composing them with a
    # per-sublayer pre-norm override is incoherent and must be rejected at config time.
    for pn in ("LEARNED_SCALAR", "ANCHOR_DETACHED"):
        try:
            GPTConfig(num_layers=_L, dim_embd=64, dim_head=32, pre_norm=pn, pre_norm_attn="ANCHOR")
        except AssertionError:
            continue
        raise AssertionError(f"{pn} with a per-sublayer override should have been rejected")


if __name__ == "__main__":
    # Standalone runner (pytest not required).
    tests = sorted((n, f) for n, f in globals().items()
                   if n.startswith("test_") and callable(f))
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  PASS  {name}")
        except Exception as e:  # noqa: BLE001 — surface any failure with its message
            failed += 1
            print(f"  FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    raise SystemExit(1 if failed else 0)
