"""Normalizations: RMSNorm, AnchorNorm and its variants.

All of them are *parameter-free* (no learnable gain), so comparing them varies only the
normalization geometry:

  rmsnorm              — per-token RMS over the embedding axis: the RMSNorm baseline.
                         Each token is projected independently onto the radius-sqrt(N)
                         sphere, which *discards each token's magnitude*.
  anchor_norm_bounded  — AnchorNorm, the default (``tanh`` form, budget A = 1 nat):
                         ``rmsnorm(x)_t · ĝ_t``, where ``g_t = rms(x_t)/rms(x_0)`` is the
                         token's magnitude relative to the first ("anchor") token and
                         ``ĝ_t = exp(A·tanh(log g_t / A))`` bounds it to ``[e^{-A}, e^{A}]``.
  anchor_norm          — the unbounded form (A = inf): every token is divided by ONE scalar,
                         the anchor token's RMS, so each token's magnitude *relative to the
                         anchor* survives into the sublayer, the radial coordinate RMSNorm
                         erases.
  anchor_norm_qk(_bounded) — the same over the head-dim axis, for an anchored QK or V norm.

The anchor is sequence position 0 by default. In GPT that is the always-present
`<|bos|>` token, visible at every position, so the norm is causal. `anchor_index`
can point the anchor at another slot (a diagnostic; positions before it then see a
future token's magnitude).
"""

import math

import torch
from torch import Tensor
import torch.nn.functional as F

_EPS = 1e-6


def _reference_meansq(xf: Tensor, mode: str, anchor_index: int, eps: float) -> Tensor:
    """Reference mean-square ``m_ref`` the AnchorNorm gain divides by.

    AnchorNorm prices each token's magnitude against a reference RMS ``c``; this returns
    ``m_ref = c²`` (broadcastable over the embed axis C). The choices:

      ``bos``    — ``rms(x_a)²`` at the anchor token (position ``anchor_index``). The
                   AnchorNorm default. **Strictly causal** (a=0 is visible everywhere).
      ``mean``   — ``(mean_t rms(x_t))²`` over the whole sequence, the context mean.
                   **Not causal in a causal LM** (it sees future tokens), so it is a
                   diagnostic, not a deployable causal config (like ``anchor_index>0``).
      ``median`` — ``(median_t rms(x_t))²``, robust to a sink token (a single huge token
                   cannot inflate the median). Not causal.
      ``prefix`` — ``(mean_{s≤t} rms(x_s))²`` per position, the causal running mean
                   (no single token has to be retained, which suits streaming). Causal,
                   computable under a KV cache as a running mean. Returns a per-position
                   ``[..., T, 1]``.
    Returns ``[..., 1, 1]`` for bos/mean/median (one scalar per sample) or
    ``[..., T, 1]`` for prefix (one per position); both broadcast against ``xf``.
    """
    if mode == "bos":
        a = anchor_index
        return xf[..., a:a + 1, :].pow(2).mean(dim=-1, keepdim=True)   # [..., 1, 1]
    mt = xf.pow(2).mean(dim=-1, keepdim=True)                          # [..., T, 1] per-token mean-sq
    r = torch.sqrt(mt + eps)                                           # per-token RMS
    if mode == "mean":
        c = r.mean(dim=-2, keepdim=True)                              # [..., 1, 1]
    elif mode == "median":
        c = r.median(dim=-2, keepdim=True).values                     # [..., 1, 1]
    elif mode == "prefix":
        T = r.shape[-2]
        n = torch.arange(1, T + 1, device=r.device, dtype=r.dtype).unsqueeze(-1)  # [T, 1]
        c = r.cumsum(dim=-2) / n                                      # [..., T, 1] causal running mean
    else:
        raise ValueError(f"unknown anchor_ref: {mode!r}")
    return c.pow(2)                                                    # m_ref = c²


class AnchorTape:
    """The anchor reference of every anchored norm call in a forward, for KV-cache decoding.

    A decode step sees only its new tokens, so a norm that reads its reference off position 0
    of its input would anchor on the newest token. The prefill (the forward that starts at
    position 0) records each anchored call's reference in call order, and every later forward
    replays them in the same order, which the model's forward fixes. ``prefix`` keeps its running
    sum and count instead and advances them by each forward's tokens. The non-causal references
    (``mean``, ``median``) cannot be decoded and raise. `GPT.forward` activates the tape of its KV
    cache (see :func:`anchor_tape`); without one, every norm computes its reference from its input.
    """

    def __init__(self):
        self.entries: list[list] = []   # [kind, payload] per anchored call, in call order
        self.cursor = 0
        self.recording = False
        self.primed = False             # a prefill has finished (it may have recorded nothing)

    def begin(self, record: bool) -> None:
        if not record and not self.primed:
            raise RuntimeError("KV-cache decode needs a prefill from position 0 first: the anchor "
                               "references are recorded there")
        self.recording, self.cursor = record, 0
        if record:
            self.entries, self.primed = [], False

    def finish(self) -> None:
        if self.recording:
            self.primed = True
        elif self.cursor != len(self.entries):
            raise RuntimeError(f"decode replayed {self.cursor} anchor references, the prefill "
                               f"recorded {len(self.entries)}")

    def _next(self, kind: str) -> list:
        if self.cursor >= len(self.entries):
            raise RuntimeError("decode made more anchored norm calls than the prefill recorded")
        e = self.entries[self.cursor]
        self.cursor += 1
        if e[0] != kind:
            raise RuntimeError(f"anchor reference {self.cursor - 1}: the prefill recorded {e[0]!r}, "
                               f"decode asked for {kind!r}")
        return e

    def residual(self, xf: Tensor, mode: str, anchor_index: int, eps: float) -> Tensor:
        """The reference mean-square ``_reference_meansq`` would give over the whole sequence so far."""
        if mode in ("mean", "median"):
            raise NotImplementedError(f"anchor_ref={mode!r} pools over future tokens; it has no "
                                      "incremental (KV-cache) form")
        T = xf.shape[-2]
        if self.recording:
            if mode == "bos" and T <= anchor_index:
                raise ValueError(f"the prefill ({T} tokens) must contain the anchor (position {anchor_index})")
            m = _reference_meansq(xf, mode, anchor_index, eps)
            if mode == "prefix":
                r = torch.sqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
                self.entries.append(["prefix", [r.sum(dim=-2, keepdim=True), T]])
            else:
                self.entries.append([mode, m])
            return m
        e = self._next(mode)
        if mode != "prefix":
            return e[1]
        total, n = e[1]
        r = torch.sqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)                    # [..., T, 1]
        count = torch.arange(n + 1, n + T + 1, device=r.device, dtype=r.dtype).unsqueeze(-1)
        c = (total + r.cumsum(dim=-2)) / count                                          # running mean
        e[1] = [total + r.sum(dim=-2, keepdim=True), n + T]
        return c.pow(2)

    def head(self, xf: Tensor, anchor_index: int) -> Tensor:
        """The head-dim (QK / V) anchor mean-square ``[B, 1, H, 1]``."""
        if self.recording:
            if xf.shape[1] <= anchor_index:
                raise ValueError(f"the prefill ({xf.shape[1]} tokens) must contain the anchor "
                                 f"(position {anchor_index})")
            m = _head_meansq(xf, anchor_index)
            self.entries.append(["head", m])
            return m
        return self._next("head")[1]


_TAPE: AnchorTape | None = None   # the active tape; set only inside `anchor_tape`


class anchor_tape:
    """Context manager: route every anchored norm's reference through `tape` (record or replay)."""

    def __init__(self, tape: AnchorTape, record: bool):
        self.tape, self.record = tape, record

    def __enter__(self) -> AnchorTape:
        global _TAPE
        if _TAPE is not None:
            raise RuntimeError("an anchor tape is already active")
        self.tape.begin(self.record)
        _TAPE = self.tape
        return self.tape

    def __exit__(self, exc_type, *exc) -> None:
        global _TAPE
        _TAPE = None
        if exc_type is None:
            self.tape.finish()


def _reference(xf: Tensor, mode: str, anchor_index: int, eps: float) -> Tensor:
    """``_reference_meansq``, or the active decode tape's record / replay of it."""
    if _TAPE is None:
        return _reference_meansq(xf, mode, anchor_index, eps)
    return _TAPE.residual(xf, mode, anchor_index, eps)


def _head_meansq(xf: Tensor, anchor_index: int) -> Tensor:
    a = anchor_index
    return xf[:, a:a + 1].pow(2).mean(dim=-1, keepdim=True)            # [B, 1, H, 1] anchor mean-sq


def _head_reference(xf: Tensor, anchor_index: int) -> Tensor:
    if _TAPE is None:
        return _head_meansq(xf, anchor_index)
    return _TAPE.head(xf, anchor_index)


def rmsnorm(x: Tensor) -> Tensor:
    """Per-token RMS norm over the last (embedding) axis: RMSNorm, the baseline.

    `x_t ← x_t / sqrt(mean_n x_{t,n}^2 + eps)`. Each token is independently
    projected onto the radius-sqrt(N) sphere; the per-token magnitude is erased.
    """
    return F.rms_norm(x, (x.size(-1),))


def anchor_norm(x: Tensor, eps: float = _EPS, anchor_index: int = 0,
                detach_anchor: bool = False, anchor_ref: str = "bos",
                m_ref: Tensor | None = None) -> Tensor:
    """Unbounded AnchorNorm (A = inf): normalize every token by the *anchor* token's RMS.

    Every position is divided by a single scalar per sample, the RMS of the
    sequence's anchor token (position ``anchor_index``, default 0):

        c = sqrt( mean_n x²_{a,n} + eps )       # one scalar per sample
        x_t ← x_t / c           for all t

    Where RMSNorm rescales each token by *its own* RMS, discarding every token's
    magnitude, this rescales the *whole sequence* by the anchor's RMS, so each
    token's magnitude **relative to the anchor token survives** into the sublayer:
    the radial coordinate RMSNorm erases at every block input. The default AnchorNorm
    bounds this gain (:func:`anchor_norm_bounded`); this is its ``A = inf`` limit.

    Properties:
      - **Strictly causal when ``anchor_index == 0``.** The anchor is position 0,
        visible at every position, so token `t`'s normalizer never depends on a
        future token: no teacher-forcing leak, no train/inference gap.
      - **Cheapest possible shared normalizer.** One embed-axis reduction over a
        single token, computed once; no ``cumsum``, no running accumulation. Under
        a KV cache, ``c`` is computed at the first token and reused forever: the
        prefill records it at every call site (:class:`AnchorTape`) and decode replays it.
      - **g_a = 1.** At the anchor itself AnchorNorm reduces to RMSNorm; the
        induced per-token gain is ``g_t = rms(x_t)/rms(x_a)`` (see
        :func:`anchor_norm_gain`) — each token's size relative to the anchor.

    ``m_ref`` supplies the reference mean-sq ``c²`` directly instead of reading it off
    ``x``, and must broadcast against ``[..., T, 1]``. This is the **streaming / export
    path**: with ``anchor_ref="bos"`` under causal attention, position 0 attends only to
    itself and ``g_0 = 1``, so ``x_0``'s residual trajectory is a function of the anchor
    embedding and the weights alone — ``c²`` at each block input is a *model constant*,
    computable once (a one-token forward) and reusable forever. Passing it here decouples
    the norm from the window contents, so sliding-window attention and KV eviction cannot
    move the reference. ``anchor_ref`` / ``anchor_index`` are unused when ``m_ref`` is given.

    Input/output: ``[B, T, C]`` (any leading batch dims collapse to B).
    """
    xf = x.float()
    m0 = (m_ref if m_ref is not None
          else _reference(xf, anchor_ref, anchor_index, eps))   # reference mean-sq
    if detach_anchor:
        # Detached anchor (pre_norm="ANCHOR_DETACHED"): stop the gradient through the anchor
        # divisor only. The divisor is still recomputed as rms(x_0) on every forward, but no
        # gradient flows through it, so the loss can no longer push on the anchor's size
        # through the divisor. The numerator xf keeps its gradient. This separates the
        # per-forward recompute (kept) from the gradient feedback (cut).
        m0 = m0.detach()
    return (xf * torch.rsqrt(m0 + eps)).to(x.dtype)


def anchor_norm_gain(x: Tensor, eps: float = _EPS, anchor_index: int = 0,
                     anchor_ref: str = "bos") -> Tensor:
    """Per-token relative-magnitude gain ``g_t`` of AnchorNorm (probe helper).

    ``g_t = sqrt((m_t + eps)/(m_a + eps)) = rms(x_t)/rms(x_a)`` over ``[..., T]``,
    where ``m_t`` is token `t`'s mean-square and ``m_a`` the anchor's. This is
    exactly the factor that turns the inner per-token RMS norm into unbounded AnchorNorm:

        anchor_norm(x)_t  ==  (x_t / sqrt(m_t + eps)) · g_t

    i.e. ``anchor_norm == rmsnorm(x) · g_t[..., None]`` (up to the inner-eps
    convention). ``g_t > 1`` for tokens larger than the anchor, ``< 1`` for
    smaller, ``g_a = 1`` always. Not used in the forward path; exposed for
    logging and probes (e.g. is AnchorNorm's gain concentrated where ``g_t``
    deviates most from 1?).
    """
    xf = x.float()
    m_tok = xf.pow(2).mean(dim=-1)                              # [..., T]
    m0 = _reference_meansq(xf, anchor_ref, anchor_index, eps).squeeze(-1)  # [..., 1] or [..., T]
    return torch.sqrt((m_tok + eps) / (m0 + eps))              # [..., T]


def anchor_norm_bounded(
    x: Tensor,
    amp_budget: float,
    form: str = "clip",
    eps: float = _EPS,
    anchor_index: int = 0,
    detach_anchor: bool = False,
    anchor_ref: str = "bos",
    m_ref: Tensor | None = None,
) -> Tensor:
    """AnchorNorm with a bounded gain: cap the per-token gain ``g_t = r_t/r_0`` by a
    budget ``A``.

    Unbounded AnchorNorm is ``rmsnorm(x)_t · g_t`` with ``g_t = rms(x_t)/rms(x_a)``,
    **unbounded above**: the source of both the benefit (preserved relative magnitude)
    and the overflow fragility under ReLU². This bounds the (log-)gain by the budget
    ``amp_budget = A``:

        clip      : g ← clamp(g, e^{-A}, e^{A})        symmetric hard bound
        onesided  : g ← min(g, e^{A})                  upper cap only (the overflow is
                                                        in the upper tail; the lower
                                                        tail is harmless)
        tanh      : g ← exp(A · tanh(log g / A))        smooth companding: ≈ g near the
                                                        anchor (g ≈ 1), saturating to
                                                        e^{±A} in the tails, with no
                                                        clipped dead zone

    ``A`` is a dynamic-range budget in **nats**: ``A = 1`` ⇒ ``g ∈ [1/e, e]`` (the
    default AnchorNorm, ``tanh`` form; no tuned parameter). Endpoints: ``A = inf``
    (clip / onesided) reproduces :func:`anchor_norm` **exactly** (the clamp becomes a
    no-op and ``rmsnorm(x)·g_raw == anchor_norm(x)``); ``A = 0`` reproduces RMSNorm up to
    the eps convention. ``tanh`` requires **finite** ``A`` (``A = inf`` ⇒ ``0·inf`` NaN).

    Strictly causal when ``anchor_index == 0`` (anchor is position 0, visible
    everywhere); parameter-free; ``g_a = 1`` always. Input/output ``[..., T, C]``.

    ``m_ref`` supplies the reference mean-sq ``c²`` directly — the streaming / export path;
    see :func:`anchor_norm` for why it is a model constant and what that buys.
    """
    xf = x.float()
    m0 = (m_ref if m_ref is not None
          else _reference(xf, anchor_ref, anchor_index, eps))  # [..., 1or T, 1]
    if detach_anchor:
        m0 = m0.detach()  # detach the divisor only
    mt = xf.pow(2).mean(dim=-1, keepdim=True)                    # per-token mean-sq [..., T, 1]
    g = torch.sqrt((mt + eps) / (m0 + eps))                     # raw gain g_t      [..., T, 1]
    A = amp_budget
    if form == "clip":
        g = g.clamp(min=math.exp(-A), max=math.exp(A))          # exp(±inf) → 0/inf = no-op
    elif form == "onesided":
        g = g.clamp(max=math.exp(A))
    elif form == "tanh":
        # finite A only; A = 0 is the RMSNorm limit (gain 1), written out to avoid 0/0 at g = 1
        g = torch.ones_like(g) if A == 0 else torch.exp(A * torch.tanh(torch.log(g) / A))
    else:
        raise ValueError(f"unknown bounded-anchor form: {form!r}")
    # rmsnorm(x)·g_bounded; at A=inf this collapses to xf·rsqrt(m0+eps) = anchor_norm.
    return (xf * torch.rsqrt(mt + eps) * g).to(x.dtype)


def anchor_norm_qk(x: Tensor, eps: float = _EPS, anchor_index: int = 0) -> Tensor:
    """Unbounded anchored QK norm: the head-dim analogue of :func:`anchor_norm`.

    Q/K enter attention as ``[B, T, H, D]``; the standard RMS QK-norm rescales
    each ``(token, head)`` vector by its OWN RMS over the head-dim axis ``D``,
    erasing per-token QK magnitude. This is the anchor variant: for each
    ``(sample, head)`` every token is divided by ONE scalar — the RMS of the
    *anchor* token (position ``anchor_index``, default 0) over ``D`` — so a
    token's QK magnitude **relative to the anchor token survives** into the
    attention scores, exactly as the residual :func:`anchor_norm` preserves it in
    the residual stream.

        c_{b,h} = sqrt( mean_d q²_{b,a,h,d} + eps )    # one scalar per (sample, head)
        q_{b,t,h} ← q_{b,t,h} / c_{b,h}

    Strictly causal when ``anchor_index == 0`` (the anchor is position 0, visible
    everywhere). Like the residual AnchorNorm, KV-cache decoding takes the anchor
    scalar from the prefill (:class:`AnchorTape`), since a decode step's queries do not
    include position 0. RoPE is norm-preserving, so applying it before this is moot.
    """
    xf = x.float()
    m0 = _head_reference(xf, anchor_index)                      # [B, 1, H, 1] anchor mean-sq
    return (xf * torch.rsqrt(m0 + eps)).to(x.dtype)


def anchor_norm_qk_bounded(
    x: Tensor,
    amp_budget: float,
    form: str = "tanh",
    eps: float = _EPS,
    anchor_index: int = 0,
) -> Tensor:
    """Bounded anchored norm over the head dim, for the QK and V norms: the head-dim
    analogue of :func:`anchor_norm_bounded`, and what an anchored QK or V norm uses
    whenever the budget ``A`` is finite.

    Q/K/V enter as ``[B, T, H, D]``; the gain is per ``(sample, token, head)``:
    ``g = rms_D(x_{b,t,h}) / rms_D(x_{b,a,h})``, bounded by budget ``A`` exactly as the
    residual form (clip / onesided / smooth ``tanh``; ``A=inf`` (clip/onesided) reproduces
    :func:`anchor_norm_qk`, ``tanh`` needs finite ``A``). Reduces over the head-dim axis
    ``D``; anchor along ``T``; strictly causal when ``anchor_index == 0``.
    """
    xf = x.float()                                            # [B, T, H, D]
    m0 = _head_reference(xf, anchor_index)                    # [B, 1, H, 1] anchor mean-sq
    mt = xf.pow(2).mean(dim=-1, keepdim=True)                 # [B, T, H, 1] per-(tok,head) mean-sq
    g = torch.sqrt((mt + eps) / (m0 + eps))                  # gain [B, T, H, 1]
    A = amp_budget
    if form == "clip":
        g = g.clamp(min=math.exp(-A), max=math.exp(A))
    elif form == "onesided":
        g = g.clamp(max=math.exp(A))
    elif form == "tanh":
        g = torch.ones_like(g) if A == 0 else torch.exp(A * torch.tanh(torch.log(g) / A))
    else:
        raise ValueError(f"unknown bounded-anchor form: {form!r}")
    return (xf * torch.rsqrt(mt + eps) * g).to(x.dtype)


class NormFactory:
    """Pre/post residual norms + the QK and V norms: selects the normalization geometry.

    The factory carries no learnable state; each entry is a stateless function.
    ``ANCHOR`` is AnchorNorm (bounded by ``anchor_bound``; ``inf`` gives the unbounded
    form); ``RMS`` is RMSNorm. ``pre_norm`` (branch input) and ``post_norm`` (branch
    output) act inside the residual on ``[B, T, C]``; ``trunk_norm`` acts on the residual
    stream AFTER the add (Post-LN; see :func:`anchor_norm.core.blocks.pre_norm_residual`);
    ``qk_norm`` and ``v_norm`` act on Q/K and V ``[B, T, H, D]`` over the head-dim axis
    (their ``ANCHOR`` entry is :func:`anchor_norm_qk_bounded`, or :func:`anchor_norm_qk`
    when ``anchor_bound`` is inf). The GPT model's final norm before the LM head is a
    plain ``rmsnorm`` call and is not configured here. Common settings:

      RMSNorm                pre=RMS
      AnchorNorm             pre=ANCHOR                 (the default)
      anchored QK norm       qk=ANCHOR                  (alone, or with pre=ANCHOR)
      anchor post-norm       post=ANCHOR                (on each branch output)
      anchor trunk norm      trunk=ANCHOR               (a Post-LN block)

    ``anchor_index`` (default 0) is forwarded to every anchored norm so a layout whose
    anchor token does not sit at position 0 can still anchor on the right slot. For the
    GPT model, 0 (`<|bos|>`) is correct.
    """
    func_map = {
        "RMS": rmsnorm,
        "ANCHOR": anchor_norm,
        # control variants, valid for the residual pre-norm only:
        #   LEARNED_SCALAR — the pre-norm reads an RMS-normed input (here); the learnable
        #     per-layer divisor exp(c_log[ℓ]) is applied in `GPTBlocks.forward` (it needs
        #     per-layer state, which a stateless shared factory must not own). Net read:
        #     sublayer(rmsnorm(x) / exp(c_log)): magnitude priced by a free learned scalar.
        #   ANCHOR_DETACHED — handled in `_resolve` (it needs the anchor/bound config), not here.
        "LEARNED_SCALAR": rmsnorm,
        None: lambda x: x,
    }
    # QK norm reduces over the head-dim axis; the anchor variant needs the
    # [B, T, H, D] layout (anchor along T), so it uses a separate function.
    # None = no QK norm (raw Q/K into SDPA).
    qk_func_map = {
        "RMS": rmsnorm,
        "ANCHOR": anchor_norm_qk,
        None: lambda x: x,
    }

    def __init__(
        self,
        pre_norm: str | None = "ANCHOR",
        post_norm: str | None = None,
        qk_norm: str = "RMS",
        anchor_index: int = 0,
        trunk_norm: str | None = None,
        v_norm: str | None = None,
        hidden_norm: str | None = None,
        anchor_bound: float = 1.0,
        anchor_bound_form: str = "tanh",
        anchor_ref: str = "bos",
    ):
        self.anchor_index = anchor_index
        # The AnchorNorm reference: the `c` the gain divides by.
        # "bos" (default) = the anchor token's RMS (strictly causal);
        # "mean"/"median" = context mean / sink-robust median over the sequence (not causal
        # in a causal LM, so diagnostics only); "prefix" = causal running mean (streaming).
        # Applies to the residual norms (pre/post/trunk) only; the QK/V norms always use the
        # anchor token.
        self.anchor_ref = anchor_ref
        # The bound on the anchored gain. The default is AnchorNorm's smooth log-tanh at
        # A=1 (g_t ∈ [1/e, e]); anchor_bound=inf gives the unbounded x/c form (the A=∞
        # limit). Used by the residual norms (`_resolve`) and the QK/V norms (`_resolve_qk`).
        self.anchor_bound = anchor_bound
        self.anchor_bound_form = anchor_bound_form
        self.pre_norm = self._resolve(pre_norm)
        self.post_norm = self._resolve(post_norm)
        self.qk_norm = self._resolve_qk(qk_norm)
        # trunk_norm acts on the residual stream AFTER the residual add (Post-LN),
        # so it lives outside `pre_norm_residual`'s branch. None (default) = identity,
        # the standard Pre-LN transformer.
        self.trunk_norm = self._resolve(trunk_norm)
        # Sublayer-specific hooks, both default None = identity:
        #   v_norm       — the attention value norm, over the head-dim axis (read by
        #                  `attention`; Q and K use qk_norm).
        #   hidden_norm  — a hook on the MLP hidden activation (read by `MLPBlocks`). No model
        #                  config sets it; scripts/rotation_quant_eval.py assigns it to apply
        #                  the online rotation of the MLP hidden activation.
        self.v_norm = self._resolve_qk(v_norm)
        self.hidden_norm = self._resolve(hidden_norm)

    def _resolve(self, name: str | None):
        idx, ref = self.anchor_index, self.anchor_ref
        if name == "ANCHOR_DETACHED":
            # Detached anchor: same geometry and bound as ANCHOR, but no gradient flows
            # through the anchor divisor (the per-forward recompute stays, the gradient
            # feedback is cut). It respects anchor_bound, so it pairs with AnchorNorm at
            # the same budget.
            if math.isfinite(self.anchor_bound):
                A, form = self.anchor_bound, self.anchor_bound_form
                return lambda x: anchor_norm_bounded(x, A, form=form, anchor_index=idx, anchor_ref=ref, detach_anchor=True)
            return lambda x: anchor_norm(x, anchor_index=idx, anchor_ref=ref, detach_anchor=True)
        if name == "ANCHOR":
            if math.isfinite(self.anchor_bound):
                # bounded anchor; the default is tanh with A=1 (AnchorNorm).
                A, form = self.anchor_bound, self.anchor_bound_form
                return lambda x: anchor_norm_bounded(x, A, form=form, anchor_index=idx, anchor_ref=ref)
            # anchor_bound=inf → the plain unbounded x/c form (the A=∞ limit).
            return lambda x: anchor_norm(x, anchor_index=idx, anchor_ref=ref)
        return self.func_map[name]

    def _resolve_qk(self, name: str | None):
        if name == "ANCHOR" and math.isfinite(self.anchor_bound):
            # The same bound applies to the head-dim anchored norms (QK / V); default
            # tanh with A=1. anchor_bound=inf falls through to the unbounded
            # anchor_norm_qk below.
            A, form, idx = self.anchor_bound, self.anchor_bound_form, self.anchor_index
            return lambda x: anchor_norm_qk_bounded(x, A, form=form, anchor_index=idx)
        if name == "ANCHOR" and self.anchor_index != 0:
            idx = self.anchor_index
            return lambda x: anchor_norm_qk(x, anchor_index=idx)
        return self.qk_func_map[name]


class NormScheme:
    """Per-site normalization scheme: resolves the config into the block's two factories.

    The sites are the attention and MLP pre-norms, the branch post-norm, the trunk norm after
    each residual add, and the attention's QK and V norms. This resolves them into the **two**
    `NormFactory` views the GPT block consumes:

      - `mlp_factory`  — the MLP pre-norm, the branch post-norm and the trunk norm after the
                         MLP add; it also carries the QK and V norms, so it serves the
                         attention sublayer too when the block is symmetric (see below).
      - `attn_factory` — the attention pre-norm, the branch post-norm and the trunk norm after
                         the attention add, plus the QK and V norms. Built **only** when a
                         pre-norm or trunk site differs between the attention and MLP
                         sublayers; otherwise `None`, and the block uses `mlp_factory` for
                         both (attention reads its QK and V norms, the MLP ignores them).

    `pre_norm` sets both pre-norms and `trunk_norm` both trunk sites; the per-sublayer
    overrides take the sentinel ``"INHERIT"`` (= use that value). `v_norm` is a plain
    ``RMS/ANCHOR/None`` and defaults to ``None`` (identity). With every override left at
    ``"INHERIT"``, `attn_factory` is `None`.
    """

    def __init__(
        self,
        *,
        pre_norm: str | None = "ANCHOR",
        post_norm: str | None = None,
        trunk_norm: str | None = None,
        qk_norm: str = "RMS",
        v_norm: str | None = None,
        pre_norm_attn: str = "INHERIT",
        pre_norm_mlp: str = "INHERIT",
        trunk_norm_mid: str = "INHERIT",
        trunk_norm_egress: str = "INHERIT",
        anchor_index: int = 0,
        anchor_bound: float = 1.0,
        anchor_bound_form: str = "tanh",
        anchor_ref: str = "bos",
    ):
        def inh(site, parent):
            return parent if site == "INHERIT" else site

        attn_pre = inh(pre_norm_attn, pre_norm)          # attention pre-norm
        mlp_pre = inh(pre_norm_mlp, pre_norm)            # MLP pre-norm
        trunk_mid = inh(trunk_norm_mid, trunk_norm)      # trunk, after the attention add
        trunk_out = inh(trunk_norm_egress, trunk_norm)   # trunk, after the MLP add (block exit)
        common = dict(post_norm=post_norm, qk_norm=qk_norm, v_norm=v_norm,
                      anchor_index=anchor_index, anchor_bound=anchor_bound,
                      anchor_bound_form=anchor_bound_form, anchor_ref=anchor_ref)

        self.mlp_factory = NormFactory(pre_norm=mlp_pre, trunk_norm=trunk_out, **common)
        if (attn_pre, trunk_mid) == (mlp_pre, trunk_out):
            self.attn_factory = None
        else:
            self.attn_factory = NormFactory(pre_norm=attn_pre, trunk_norm=trunk_mid, **common)