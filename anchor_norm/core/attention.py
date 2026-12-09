"""Shared attention primitive: QK norm + SDPA.

By default this is standard attention with an RMS QK norm over the head-dim axis and
SDPA's default 1/sqrt(D) softmax scale, held fixed so that the pre-norm stays the only
variable under study. The GPT model always calls it with ``is_causal=True``.

Attention stays deliberately plain: no extra normalization and no learned softmax scale
beyond the QK norm.
"""

from typing import Callable

import torch
from torch import Tensor
import torch.nn.functional as F

from .norms import rmsnorm


def attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    is_causal: bool,
    qk_norm: Callable[[Tensor], Tensor] = rmsnorm,
    v_norm: Callable[[Tensor], Tensor] | None = None,
) -> Tensor:
    """Multi-head attention with selectable **QK norm** and **V norm** via SDPA.

    Q and K are normalized over the head-dim axis by ``qk_norm`` (RMS QK norm by
    default, the standard stabilizer used by modern transformers), then
    ``F.scaled_dot_product_attention`` runs with its default ``1/sqrt(head_dim)``
    softmax scale. Passing an anchored head-dim norm (:func:`anchor_norm_qk` or its
    bounded form) gives an anchored QK norm.

    ``v_norm`` (default ``None``: V enters SDPA unnormalized) is the value norm, a
    head-dim norm applied to V. It is separate from ``qk_norm`` so that the score path
    (Q, K) and the value path (V) can be normalized differently.

    Inputs are ``[B, T, H, D]`` bf16; SDPA runs in ``[B, H, T, D]`` layout and
    the output is transposed back. ``is_causal`` selects the autoregressive lower-
    triangular mask; with ``False`` every query sees every key.

    **KV-cache decode** (fewer queries than keys, ``Tq < Tk``): the queries are the last ``Tq``
    positions, so causal query ``i`` sees keys ``0 .. Tk - Tq + i``. SDPA's ``is_causal`` aligns its
    mask to the top-left corner instead (query ``i`` sees keys ``0 .. i``), so with ``Tq != Tk`` the
    bottom-right mask is built explicitly. With ``Tq == Tk`` (every training and eval forward),
    SDPA's own ``is_causal`` mask is used.
    """
    q = qk_norm(q)
    k = qk_norm(k)
    if v_norm is not None:
        v = v_norm(v)
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)
    if is_causal and q.size(2) != k.size(2):
        Tq, Tk = q.size(2), k.size(2)   # KV-cache decode: the bottom-right causal mask
        mask = torch.ones(Tq, Tk, dtype=torch.bool, device=q.device).tril(diagonal=Tk - Tq)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    else:
        o = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
    return o.transpose(1, 2)
