"""Post-training quantization (PTQ) of trained checkpoints.

An RMSNorm model grows a massive activation on its first token (the sink); an AnchorNorm
model does not, so it should survive naive, outlier-unaware quantization much better. This
module is the minimal, dependency-free machinery to test that on existing checkpoints:
symmetric fake-quant primitives + a context manager that transparently quantizes the
operands of the model's linear layers, with **no model changes** (the quantized forward
runs the model's own code).

Why patch `torch.matmul` / `F.linear` rather than swap in quantized modules:
in this architecture the projections (`w_qkv`, `w_o`, `w_fc`, `w_proj`; `w_gate` /
`w_up` in a gated MLP) are plain `torch.matmul(activation, weight)` calls on *stacked*
weight tensors (sliced per layer), and the LM head is the only `nn.Linear` (→ `F.linear`).
RoPE is elementwise and the attention scores live inside fused SDPA, so during a GPT
forward `torch.matmul` and `F.linear` are invoked ONLY at those linear sites.
Patching them therefore quantizes exactly the linears and nothing else — and
guarantees the quantized forward IS the real forward (no re-implementation that
could silently drift from the model). (A projection written with the `@` operator or
a fused kernel would bypass the patch.)

`fake_quant` is quantize→dequantize in floating point — the standard
"simulated quantization" used in PTQ ablations (SmoothQuant/AWQ): it reproduces
the numerical effect of low-bit storage without INT kernels, which is all
BPB-gap measurement needs. The `*_int8` schemes check that claim on real integer
kernels (`torch._int_mm`: int8 × int8 GEMM, int32 accumulation, fp32 dequant).

Granularities (the knob that exposes the massive activation):
  - activation per_tensor : ONE scale for the whole [B, T, C] tensor: a single
                            outlier token (the RMSNorm model's BOS sink) inflates the
                            shared scale and crushes every other token, so this is
                            where an RMSNorm model is expected to fail.
                            "Dynamic" recomputes the scale from each call's amax;
                            "static" fixes it per linear site from a calibration
                            pass (`static_act_calibrate`), the cheapest deployed
                            INT8 scheme.
  - activation per_token  : one scale per (B, T) row: isolates the outlier to its
                            own row; the known mitigation, expected to work for both
                            models. The per_tensor vs per_token gap is the diagnostic.
  - weight  per_channel   : one scale per output channel: the realistic,
                            near-lossless weight baseline; held fixed so the
                            activation granularity is the only moving variable.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass

import torch
import torch.nn.functional as F


def _bits_active(bits: int | None) -> bool:
    """A bit-width quantizes only when set and below fp16 (None / >=16 = passthrough)."""
    return bits is not None and bits < 16


@dataclass(frozen=True)
class QuantConfig:
    """One PTQ scheme. `*_bits = None` (or >=16) leaves that operand full-precision."""
    name: str
    weight_bits: int | None = None    # weights:     None/>=16 → full precision
    act_bits: int | None = None       # activations: None/>=16 → full precision
    weight_gran: str = "per_channel"  # "per_channel" | "per_tensor" | "per_group"
    act_gran: str = "per_token"       # "per_token"   | "per_tensor"
    group_size: int = 128             # per-group weight-quant group size (input-channel groups);
                                      # only used when weight_gran == "per_group" (the regime AWQ targets)
    smooth: bool = False              # SmoothQuant: migrate per-input-channel activation
                                      # outliers into the weights (needs a calibration pass)
                                      # BEFORE quantizing, the recipe a deployed RMSNorm model
                                      # uses to survive per-tensor act quant.
    smooth_alpha: float = 0.5         # migration strength; α=0.5 equalizes the act/weight
                                      # per-channel magnitudes (the standard SmoothQuant default)
    awq: bool = False                 # AWQ (Lin et al.): weight-only activation-aware per-input-
                                      # channel scaling (protect salient weight channels using the
                                      # average activation magnitude) BEFORE weight quant. Needs a
                                      # calibration pass; activations stay full-precision.
    awq_alpha: float = 0.5            # AWQ scale exponent s_j = act_scale_j^alpha (then normalized)
    act_static: bool = False          # per-tensor activation scale FIXED per linear site from a
                                      # calibration pass (`static_act_calibrate`, max calibration)
                                      # instead of recomputed from each call's amax — the cheapest
                                      # deployed INT8 scheme (no runtime reduction, no batch dependence)
    kernel: str = "fake"              # "fake": quantize→dequantize, bf16 matmul (simulation);
                                      # "int8": real int8×int8→int32 GEMM (`torch._int_mm`, cuBLASLt)
                                      # with an fp32 dequant epilogue — W8A8 only

    @property
    def quantizes(self) -> bool:
        return _bits_active(self.weight_bits) or _bits_active(self.act_bits)

    @property
    def needs_act_scales(self) -> bool:
        return self.act_static and _bits_active(self.act_bits)


def fake_quant(x: torch.Tensor, bits: int | None, reduce_dims) -> torch.Tensor:
    """Symmetric quantize→dequantize of `x` to `bits`, preserving dtype.

    `reduce_dims` chooses the granularity by selecting the axes the scale is shared
    over (the axes `amax` reduces): `None` = per-tensor (one scalar scale);
    `(-1,)` = per-row over the last axis (per-token activations); `(0,)` / `(1,)` =
    per-output-channel weights. The scale is computed in fp32 for stability, then
    the result is cast back to the input dtype.
    """
    if not _bits_active(bits):
        return x
    qmax = 2 ** (bits - 1) - 1                       # 127 (int8), 7 (int4); symmetric
    xf = x.float()
    if reduce_dims is None:
        amax = xf.abs().amax()
    else:
        amax = xf.abs().amax(dim=reduce_dims, keepdim=True)
    scale = (amax / qmax).clamp_min(1e-12)
    xq = torch.clamp(torch.round(xf / scale), -qmax, qmax) * scale
    return xq.to(x.dtype)


def fake_quant_group(w: torch.Tensor, bits: int | None, in_axis: int, group_size: int) -> torch.Tensor:
    """Per-group symmetric weight quant: one scale per (output channel, input-channel group of
    `group_size`). The standard low-bit weight-only granularity (e.g. GPTQ/AWQ group=128) and the
    regime where activation-aware scaling (AWQ) actually pays off — a per-row (per_channel) scale
    shares one range across all input channels, so protecting a salient channel inflates the whole
    row; grouping localizes that to its 128-wide block.

    Splits `in_axis` (the input/contraction axis) into `(n_groups, group_size)`, takes `amax` over
    the group axis, and quantizes. Falls back to per-channel over the full `in_axis` if it is not a
    multiple of `group_size` (no padding)."""
    if not _bits_active(bits):
        return w
    C_in = w.shape[in_axis]
    if group_size <= 0 or C_in % group_size != 0:
        return fake_quant(w, bits, (in_axis,))         # not divisible → per-channel fallback
    qmax = 2 ** (bits - 1) - 1
    wf = w.float()
    shape = list(w.shape)
    grouped = shape[:in_axis] + [C_in // group_size, group_size] + shape[in_axis + 1:]
    wr = wf.reshape(grouped)
    amax = wr.abs().amax(dim=in_axis + 1, keepdim=True).clamp_min(1e-12)   # over the group axis
    scale = amax / qmax
    wq = torch.clamp(torch.round(wr / scale), -qmax, qmax) * scale
    return wq.reshape(shape).to(w.dtype)


def fake_quant_static(x: torch.Tensor, bits: int | None, amax: torch.Tensor) -> torch.Tensor:
    """`fake_quant` with a fixed (calibrated) per-tensor `amax` instead of this call's.
    Values beyond the calibrated range saturate at ±qmax, as a static INT8 deployment would."""
    if not _bits_active(bits):
        return x
    qmax = 2 ** (bits - 1) - 1
    scale = (amax.float() / qmax).clamp_min(1e-12)
    xq = torch.clamp(torch.round(x.float() / scale), -qmax, qmax) * scale
    return xq.to(x.dtype)


def int8_weight(w: torch.Tensor, in_axis: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-output-channel symmetric INT8 weight for `torch._int_mm`: returns `(w_q, scale)`
    with `w_q` an int8 [C_in, C_out] *column-major* view (the layout cuBLASLt's int8 GEMM
    takes) and `scale` fp32 [1, C_out]. Same scale as `fake_quant(w, 8, (in_axis,))`."""
    wf = w.float()
    amax = wf.abs().amax(dim=in_axis, keepdim=True)
    scale = (amax / 127).clamp_min(1e-12)
    q = torch.clamp(torch.round(wf / scale), -127, 127).to(torch.int8)
    if in_axis == 0:                              # matmul weight [C_in, C_out]
        return q.t().contiguous().t(), scale
    return q.t(), scale.t()                       # linear weight [C_out, C_in] → [C_in, C_out]


def int8_matmul(a: torch.Tensor, w_q: torch.Tensor, w_scale: torch.Tensor, act_gran: str,
                static_amax: torch.Tensor | None = None) -> torch.Tensor:
    """Real W8A8: quantize the activation to int8 (per-tensor dynamic, per-tensor static from
    `static_amax`, or per-token), run the int8×int8→int32 GEMM, dequantize by
    `s_act · s_weight` in fp32 and cast back to `a.dtype`. The int32 accumulation is exact,
    so this differs from the `fake` path only by that path's bf16 rounding of the dequantized
    operands. `torch._int_mm` needs more than 16 rows, so short inputs (decode) are zero-padded."""
    shape = a.shape
    a2 = a.reshape(-1, shape[-1]).float()
    if static_amax is not None:
        amax = static_amax.float()
    elif act_gran == "per_tensor":
        amax = a2.abs().amax()
    else:
        amax = a2.abs().amax(dim=-1, keepdim=True)
    s_a = (amax / 127).clamp_min(1e-12)
    q = torch.clamp(torch.round(a2 / s_a), -127, 127).to(torch.int8)
    M = q.shape[0]
    if M <= 16:
        q = F.pad(q, (0, 0, 0, 17 - M))
    acc = torch._int_mm(q, w_q)[:M]
    out = acc.float() * (s_a * w_scale)
    return out.to(a.dtype).reshape(*shape[:-1], w_q.shape[1])


def _act_reduce(gran: str):
    if gran == "per_tensor":
        return None
    if gran == "per_token":
        return (-1,)                                  # one scale per (.., token) row
    raise ValueError(f"unknown act_gran {gran!r}")


def _weight_reduce_matmul(gran: str):
    # torch.matmul(a[.., in], b[in, out]) — contraction over `in` = dim 0 of b.
    if gran == "per_tensor":
        return None
    if gran == "per_channel":
        return (0,)                                   # one scale per output column
    if gran == "per_group":
        return None                                   # unused: per_group uses fake_quant_group
    raise ValueError(f"unknown weight_gran {gran!r}")


def _weight_reduce_linear(gran: str):
    # F.linear(input[.., in], weight[out, in]) — contraction over `in` = dim 1.
    if gran == "per_tensor":
        return None
    if gran == "per_channel":
        return (1,)                                   # one scale per output row
    if gran == "per_group":
        return None                                   # unused: per_group uses fake_quant_group
    raise ValueError(f"unknown weight_gran {gran!r}")


@contextlib.contextmanager
def quantized_linears(cfg: QuantConfig, stats: dict | None = None, smooth: dict | None = None,
                      act_scales: dict | None = None):
    """Within the block, fake-quantize the operands of every linear in the forward.

    Patches `torch.matmul` (the four stacked-weight projections) and
    `torch.nn.functional.linear` (the LM head). The activation operand is the first
    argument; the weight operand is the second (a 2-D float tensor) — the
    `ndim == 2` guard distinguishes a projection `activation @ weight` from any
    other matmul (there are none in this forward). Originals are restored on exit.

    `stats` (optional): if a dict is passed, the largest per-tensor activation
    magnitude seen across all linears is accumulated into `stats["act_amax"]`
    (with a `["n_ops"]` count) — even when `cfg` does no quantization. This is the
    cheap diagnostic that ties a model's quant degradation to the magnitude of its
    massive activation.

    `smooth` (optional): a `{weight.data_ptr(): s[C_in]}` map from
    :func:`smoothquant_calibrate`. When present, each linear's operands are migrated
    `X ← X / s`, `W ← s · W` (per input channel) BEFORE fake-quant — algebra-preserving
    (s cancels in `X@W`) but it moves the per-channel outlier off the activation, where
    per-tensor quant chokes, into the per-channel-quantized weight, which tolerates it.

    `act_scales` (required when `cfg.act_static`): the `{weight.data_ptr(): amax}` map from
    :func:`static_act_calibrate` — each site's activation is quantized against its calibrated
    range rather than its own amax. `cfg.kernel == "int8"` replaces fake-quant + bf16 matmul by
    :func:`int8_matmul` (weights quantized once per site and cached for the block).
    """
    active = cfg.quantizes or stats is not None or smooth is not None
    if not active:
        yield
        return
    if cfg.needs_act_scales:
        assert act_scales is not None, f"{cfg.name}: static activation scales need act_scales"
    if cfg.kernel == "int8":
        assert cfg.weight_bits == 8 and cfg.act_bits == 8 and cfg.weight_gran == "per_channel", (
            f"{cfg.name}: the int8 kernel path is W8A8 with per-channel weights only")
        assert smooth is None, f"{cfg.name}: the int8 kernel path does not take a smoothing map"
    w_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def _static(w: torch.Tensor):
        return act_scales[w.data_ptr()] if cfg.needs_act_scales else None

    def _int8(a, w, in_axis):
        key = w.data_ptr()
        if key not in w_cache:
            w_cache[key] = int8_weight(w, in_axis)
        return int8_matmul(a, *w_cache[key], cfg.act_gran, _static(w))

    real_matmul = torch.matmul
    real_linear = F.linear
    act_dims = _act_reduce(cfg.act_gran)
    w_dims_mm = _weight_reduce_matmul(cfg.weight_gran)
    w_dims_lin = _weight_reduce_linear(cfg.weight_gran)

    def _record(a: torch.Tensor) -> None:
        if stats is not None:
            stats["act_amax"] = max(stats.get("act_amax", 0.0), a.detach().abs().amax().item())
            stats["n_ops"] = stats.get("n_ops", 0) + 1

    def mm(a, b, *args, **kwargs):
        if (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)
                and b.ndim == 2 and torch.is_floating_point(a) and torch.is_floating_point(b)):
            _record(a)
            if smooth is not None:
                s = smooth.get(b.data_ptr())
                if s is not None:
                    s = s.to(a.dtype)
                    a = a / s                       # s[C_in] over a's last (contraction) axis
                    b = b * s.unsqueeze(1)          # s[C_in,1] over b's input-channel axis (dim 0)
            if cfg.kernel == "int8":
                return _int8(a, b, 0)
            if cfg.needs_act_scales:
                a = fake_quant_static(a, cfg.act_bits, _static(b))
            else:
                a = fake_quant(a, cfg.act_bits, act_dims)
            if cfg.weight_gran == "per_group":
                b = fake_quant_group(b, cfg.weight_bits, 0, cfg.group_size)  # b[C_in, C_out]
            else:
                b = fake_quant(b, cfg.weight_bits, w_dims_mm)
        return real_matmul(a, b, *args, **kwargs)

    def lin(inp, weight, bias=None):
        if (isinstance(inp, torch.Tensor) and isinstance(weight, torch.Tensor)
                and torch.is_floating_point(inp) and torch.is_floating_point(weight)):
            _record(inp)
            if smooth is not None:
                s = smooth.get(weight.data_ptr())
                if s is not None:
                    s = s.to(inp.dtype)
                    inp = inp / s                   # s[C_in] over inp's last (contraction) axis
                    weight = weight * s.unsqueeze(0)  # s[1,C_in] over weight's input-channel axis (dim 1)
            if cfg.kernel == "int8":
                out = _int8(inp, weight, 1)
                return out if bias is None else out + bias
            if cfg.needs_act_scales:
                inp = fake_quant_static(inp, cfg.act_bits, _static(weight))
            else:
                inp = fake_quant(inp, cfg.act_bits, act_dims)
            if cfg.weight_gran == "per_group":
                weight = fake_quant_group(weight, cfg.weight_bits, 1, cfg.group_size)  # weight[C_out, C_in]
            else:
                weight = fake_quant(weight, cfg.weight_bits, w_dims_lin)
        return real_linear(inp, weight, bias)

    torch.matmul = mm
    F.linear = lin
    try:
        yield
    finally:
        torch.matmul = real_matmul
        F.linear = real_linear


@torch.no_grad()
def static_act_calibrate(model, batches, steps: int) -> dict:
    """Static per-tensor activation ranges: the max |activation| entering each linear site over
    `steps` calibration forwards (max calibration — no clipping or percentile), keyed by
    `weight.data_ptr()` like :func:`smoothquant_calibrate`. Feed the result to
    `quantized_linears(act_scales=...)`. Pass held-out batches (e.g. from the train split) so
    the calibrated range is not fitted to the evaluated tokens."""
    real_matmul, real_linear = torch.matmul, F.linear
    amax: dict[int, torch.Tensor] = {}

    def _cap(a: torch.Tensor, w: torch.Tensor) -> None:
        key = w.data_ptr()
        m = a.detach().float().abs().amax()
        amax[key] = m if key not in amax else torch.maximum(amax[key], m)

    def mm(a, b, *args, **kwargs):
        if (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)
                and b.ndim == 2 and torch.is_floating_point(a) and torch.is_floating_point(b)):
            _cap(a, b)
        return real_matmul(a, b, *args, **kwargs)

    def lin(inp, weight, bias=None):
        if (isinstance(inp, torch.Tensor) and isinstance(weight, torch.Tensor)
                and torch.is_floating_point(inp) and torch.is_floating_point(weight)):
            _cap(inp, weight)
        return real_linear(inp, weight, bias)

    torch.matmul, F.linear = mm, lin
    try:
        bi = iter(batches)
        for _ in range(steps):
            x, *_ = next(bi)
            model(x)
    finally:
        torch.matmul, F.linear = real_matmul, real_linear
    return amax


@torch.no_grad()
def smoothquant_calibrate(model, batches, steps: int, alpha: float = 0.5, eps: float = 1e-5) -> dict:
    """SmoothQuant (Xiao et al. 2023) per-input-channel migration factors `s`: the baseline
    that asks how close migration brings an RMSNorm model to AnchorNorm under naive quantization.

    Runs `steps` calibration forwards capturing, per linear site, the per-input-channel
    activation amax; combines it with the (fixed) per-input-channel weight amax:

        s_j = act_amax_j^alpha / weight_amax_j^(1-alpha)      (α=0.5 ⇒ both become √(a·w))

    Keyed by `weight.data_ptr()` — stable per stacked-weight layer-slice across forwards (a
    fresh `id()` each slice would not match). Feed the returned `{data_ptr: s}` to
    :func:`quantized_linears`; dividing the activation by `s` and scaling the weight rows by
    `s` is exact (s cancels) but moves the per-channel outlier off the activation. Calibration
    here reuses the eval batches, a mild act==eval-distribution circularity applied identically
    to every model (standard for a PTQ ablation); pass a held-out list for a stricter setup.
    """
    real_matmul, real_linear = torch.matmul, F.linear
    act_pc: dict[int, torch.Tensor] = {}     # data_ptr -> per-input-channel activation amax [C_in]
    w_pc: dict[int, torch.Tensor] = {}       # data_ptr -> per-input-channel weight amax   [C_in]

    def _cap(a: torch.Tensor, w: torch.Tensor, w_out_dim: int) -> None:
        key = w.data_ptr()
        a_pc = a.detach().float().abs().amax(dim=tuple(range(a.ndim - 1)))   # reduce all but C_in
        act_pc[key] = a_pc if key not in act_pc else torch.maximum(act_pc[key], a_pc)
        if key not in w_pc:
            w_pc[key] = w.detach().float().abs().amax(dim=w_out_dim)         # max over output channels

    def mm(a, b, *args, **kwargs):
        if (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)
                and b.ndim == 2 and torch.is_floating_point(a) and torch.is_floating_point(b)):
            _cap(a, b, 1)                       # b[C_in, C_out] → reduce output (dim 1)
        return real_matmul(a, b, *args, **kwargs)

    def lin(inp, weight, bias=None):
        if (isinstance(inp, torch.Tensor) and isinstance(weight, torch.Tensor)
                and torch.is_floating_point(inp) and torch.is_floating_point(weight)):
            _cap(inp, weight, 0)                # weight[C_out, C_in] → reduce output (dim 0)
        return real_linear(inp, weight, bias)

    torch.matmul, F.linear = mm, lin
    try:
        bi = iter(batches)
        for _ in range(steps):
            x, *_ = next(bi)
            model(x)
    finally:
        torch.matmul, F.linear = real_matmul, real_linear

    return {
        k: (act_pc[k].clamp_min(eps) ** alpha / w_pc[k].clamp_min(eps) ** (1.0 - alpha)).clamp_min(eps)
        for k in act_pc
    }


@torch.no_grad()
def awq_calibrate(model, batches, steps: int, alpha: float = 0.5, eps: float = 1e-5) -> dict:
    """AWQ (Lin et al. 2024) per-input-channel weight-protection scales `s`, the weight-only
    activation-aware baseline alongside SmoothQuant (`smoothquant_calibrate`).

    Unlike SmoothQuant (which balances act vs weight magnitude for W8A8), AWQ is **weight-only**:
    activations stay full precision, and the salient weight channels — those multiplied by large
    *average* activation magnitude — are scaled UP before weight quant so they keep resolution:

        s_j = (mean_tokens |x_j|)^alpha ,   then  s ← s / sqrt(max(s)·min(s))   (AWQ normalization)

    The same `quantized_linears(smooth=...)` transform applies it (`X←X/s`, `W←s·W`); with the
    activation un-quantized the `X/s` is exact, so this is algebra-preserving and reduces only the
    per-channel weight-quant error. Keyed by `weight.data_ptr()` (stable per stacked-weight slice).
    Calibration reuses the eval batches, applied identically to every model (standard PTQ ablation).
    """
    real_matmul, real_linear = torch.matmul, F.linear
    act_sum: dict[int, torch.Tensor] = {}     # data_ptr -> running sum of per-input-channel mean|x|
    act_n: dict[int, int] = {}

    def _cap(a: torch.Tensor, w: torch.Tensor) -> None:
        key = w.data_ptr()
        a_pc = a.detach().float().abs().mean(dim=tuple(range(a.ndim - 1)))   # mean over all but C_in
        act_sum[key] = a_pc if key not in act_sum else act_sum[key] + a_pc
        act_n[key] = act_n.get(key, 0) + 1

    def mm(a, b, *args, **kwargs):
        if (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)
                and b.ndim == 2 and torch.is_floating_point(a) and torch.is_floating_point(b)):
            _cap(a, b)
        return real_matmul(a, b, *args, **kwargs)

    def lin(inp, weight, bias=None):
        if (isinstance(inp, torch.Tensor) and isinstance(weight, torch.Tensor)
                and torch.is_floating_point(inp) and torch.is_floating_point(weight)):
            _cap(inp, weight)
        return real_linear(inp, weight, bias)

    torch.matmul, F.linear = mm, lin
    try:
        bi = iter(batches)
        for _ in range(steps):
            x, *_ = next(bi)
            model(x)
    finally:
        torch.matmul, F.linear = real_matmul, real_linear

    out: dict[int, torch.Tensor] = {}
    for k in act_sum:
        s = (act_sum[k] / act_n[k]).clamp_min(eps) ** alpha
        s = s / (s.max() * s.min()).sqrt().clamp_min(eps)        # keep the geometric scale ~1
        out[k] = s.clamp_min(eps)
    return out


# Preset schemes. Weight granularity is per-channel (the realistic, near-lossless
# baseline) everywhere except the per-group rows, so in the W/A rows the ACTIVATION
# granularity (per_tensor vs per_token) is the only thing that moves: the axis the
# massive activation lives on. `fp16` is the no-quant reference every Δ is measured against.
SCHEMES: dict[str, QuantConfig] = {
    "fp16":           QuantConfig("fp16"),
    # naive, outlier-unaware DYNAMIC per-tensor activation quant (each call's amax), expected
    # to break an RMSNorm model:
    "w8a8_pertensor": QuantConfig("w8a8_pertensor", weight_bits=8, act_bits=8, act_gran="per_tensor"),
    # dynamic per-token activation quant, the known mitigation, expected to work for both:
    "w8a8_pertoken":  QuantConfig("w8a8_pertoken",  weight_bits=8, act_bits=8, act_gran="per_token"),
    "w4a4_pertensor": QuantConfig("w4a4_pertensor", weight_bits=4, act_bits=4, act_gran="per_tensor"),
    "w4a4_pertoken":  QuantConfig("w4a4_pertoken",  weight_bits=4, act_bits=4, act_gran="per_token"),
    # weight-only controls: activations untouched → checks that weights are not the
    # problem (degradation here is ~0 for both models):
    "w8a16":          QuantConfig("w8a16", weight_bits=8, act_bits=None),
    "w4a16":          QuantConfig("w4a16", weight_bits=4, act_bits=None),
    # SmoothQuant (Xiao et al.): per-tensor INT8 AFTER migrating per-channel activation
    # outliers into the weights (a calibration pass). The realistic recipe a deployed
    # RMSNorm model needs; compares an RMSNorm model with SmoothQuant against AnchorNorm with
    # naive per-tensor quantization.
    "w8a8_pertensor_sq": QuantConfig("w8a8_pertensor_sq", weight_bits=8, act_bits=8,
                                     act_gran="per_tensor", smooth=True),
    "w4a4_pertensor_sq": QuantConfig("w4a4_pertensor_sq", weight_bits=4, act_bits=4,
                                     act_gran="per_tensor", smooth=True),
    # AWQ (Lin et al.): weight-only INT4/INT8 with activation-aware per-channel weight protection.
    # Per-CHANNEL variants (one scale per output row) — AWQ's reparametrization can't help much here
    # since the row already shares one range; kept for completeness.
    "w4a16_awq": QuantConfig("w4a16_awq", weight_bits=4, act_bits=None, awq=True),
    "w8a16_awq": QuantConfig("w8a16_awq", weight_bits=8, act_bits=None, awq=True),
    # Per-GROUP weight-only INT4 (group=128): the realistic low-bit deployment and the regime where
    # AWQ pays off. Naive grouped RTN vs AWQ over groups: does AWQ help, and does AnchorNorm narrow
    # the AWQ-vs-naive gap? Both are weight-only (activations fp16).
    "w4g128":     QuantConfig("w4g128",     weight_bits=4, act_bits=None, weight_gran="per_group", group_size=128),
    "w4g128_awq": QuantConfig("w4g128_awq", weight_bits=4, act_bits=None, weight_gran="per_group", group_size=128, awq=True),
    # Static per-tensor INT8: one calibrated activation range per linear site (max calibration
    # on held-out batches) — the cheapest deployed scheme, which the dynamic per-tensor rows
    # above only approximate (their scale is recomputed from every call's amax).
    "w8a8_pertensor_static": QuantConfig("w8a8_pertensor_static", weight_bits=8, act_bits=8,
                                         act_gran="per_tensor", act_static=True),
    # The same three W8A8 schemes on real int8 kernels (int8 GEMM, int32 accumulation): checks
    # that the simulated numbers are what an integer kernel computes.
    "w8a8_pertensor_int8": QuantConfig("w8a8_pertensor_int8", weight_bits=8, act_bits=8,
                                       act_gran="per_tensor", kernel="int8"),
    "w8a8_pertensor_static_int8": QuantConfig("w8a8_pertensor_static_int8", weight_bits=8, act_bits=8,
                                              act_gran="per_tensor", act_static=True, kernel="int8"),
    "w8a8_pertoken_int8": QuantConfig("w8a8_pertoken_int8", weight_bits=8, act_bits=8,
                                      act_gran="per_token", kernel="int8"),
}

# The default sweep: the fp16 reference, the W8A8 and W4A4 per-tensor↔per-token
# contrasts (the main comparison), the W8A16 weight-only control, and the W8A8 SmoothQuant
# baseline (RMSNorm with migration vs the naive per-tensor column).
DEFAULT_SCHEMES = [
    "fp16",
    "w8a8_pertensor", "w8a8_pertoken", "w8a8_pertensor_sq",
    "w4a4_pertensor", "w4a4_pertoken",
    "w8a16",
]
