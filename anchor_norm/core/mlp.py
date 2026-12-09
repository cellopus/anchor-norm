"""Shared MLP sublayer: configurable feed-forward (default ReLU²), stacked across layers.

Weights are stacked across all layers (``[num_layers, d_in, d_out]``) so the Muon optimizer
can treat the leading dim as a batch of matrices.

The activation defaults to **ReLU²** (Primer; the main configuration) and is selectable
(``relu2`` / ``relu`` / ``gelu`` / ``swiglu`` / ``reglu`` / ``geglu``) for the activation
ablation. ReLU² is *degree-2*: it squares the per-token magnitude ``g_t`` that AnchorNorm
preserves, which amplifies that signal and, in the unbounded model, is what lets a large token
overflow. ``relu`` / ``gelu`` are degree-1 pointwise alternatives. The pointwise variants have
identical weight shapes and parameter counts, so comparing them varies only the nonlinearity.

The *gated* variants are structural rather than pointwise: ``down( act(x·W_gate) ⊙ (x·W_up) )``,
three stacked matrices instead of two, hidden width shrunk by the standard 2/3 factor
(rounded to a multiple of 128) to keep the parameter count ≈ matched. ``swiglu`` (SiLU
gate) is the modern standard (Llama/Mistral/Qwen).

Measured at d12 (AnchorNorm minus RMSNorm validation bits per byte, negative favors
AnchorNorm): at the recipe learning rate the margin is -0.0035 under ReLU², -0.0022 under
SwiGLU and +0.00003 (a tie) under GELU; at twice the recipe learning rate AnchorNorm wins under
ReLU, GELU, SwiGLU and GeGLU (-0.0028 to -0.0056, 3/3 seeds).

**Why ``reglu`` / ``geglu`` exist.** They separate gating from exact positive homogeneity.
With no biases anywhere in this module, the activations obey

    relu(cz)  = c ·relu(z)          relu2(cz) = c²·relu2(z)          (scale-equivariant)
    gelu(cz) ≠ c^k·gelu(z)          silu(ca)·(cb) = c²·ab·σ(ca)      (intrinsic scale)

so a homogeneous MLP passes AnchorNorm's per-token gain ``ĝ_t`` through as a clean factor
``ĝ_t^k``, while a non-homogeneous one moves differently scaled tokens onto different parts of
its curve. ``reglu`` = ``ReLU(gate) ⊙ up`` is gated and exactly homogeneous (degree 2);
``geglu`` = ``GELU(gate) ⊙ up`` is gated and non-homogeneous. Together with
``relu2`` / ``swiglu`` they form a gating × homogeneity 2×2.

Parameter counts differ slightly between the pointwise and gated variants, so only the
paired margin within each activation is compared.
"""

import torch
import torch.nn.functional as F
from torch import nn, Tensor


def _relu2(x: Tensor) -> Tensor:
    return torch.relu_(x).square()


def _relu(x: Tensor) -> Tensor:
    return torch.relu_(x)


def _gelu(x: Tensor) -> Tensor:
    return F.gelu(x)


# Selectable pointwise feed-forward activations, keyed by the `mlp_activation` config
# string. "relu2" (degree 2, the default) squares the magnitude; "relu" and "gelu" are
# degree-1 alternatives. The gated variants are handled separately (3-matrix structures,
# not pointwise functions).
MLP_ACTIVATIONS = {"relu2": _relu2, "relu": _relu, "gelu": _gelu}

# Gated variants, keyed by name -> the function applied to the gate branch. All three share
# the `down(act(gate) ⊙ up)` structure and differ only in `act` (see module docstring):
#     swiglu  SiLU  smooth, not homogeneous   (the common deployed choice)
#     geglu   GELU  smooth, not homogeneous
#     reglu   ReLU  rectified, homogeneous
GATED_ACTIVATIONS = {"swiglu": F.silu, "reglu": torch.relu, "geglu": F.gelu}


def _round_to_multiple(n: int, multiple: int = 128) -> int:
    """Nearest positive multiple of ``multiple`` (sizes the gated hidden width)."""
    return max(multiple, multiple * round(n / multiple))


class MLPBlocks(nn.Module):
    """Feed-forward MLPs for all layers of the transformer (stacked weights).

    ``activation`` selects the nonlinearity: ``"relu2"`` (ReLU², the default),
    ``"relu"`` / ``"gelu"`` (degree-1 pointwise), or the gated ``"swiglu"`` / ``"reglu"`` /
    ``"geglu"`` (see module docstring).
    """

    def __init__(self, num_layers: int, dim_embd: int, mlp_ratio: int = 4,
                 activation: str = "relu2"):
        super().__init__()
        self.num_layers = num_layers
        self.mlp_ratio = mlp_ratio
        assert activation in MLP_ACTIVATIONS or activation in GATED_ACTIVATIONS, (
            f"Invalid mlp activation: {activation}"
        )
        self.activation_name = activation
        self.gated = activation in GATED_ACTIVATIONS
        if self.gated:
            # Gated MLP (SwiGLU / ReGLU / GEGLU): three matrices (gate, up, down). Shrink
            # the hidden width by 2/3 (rounded to a multiple of 128) so
            # 3·D·H ≈ 2·D·(mlp_ratio·D), i.e. params stay ≈ matched to the pointwise variants.
            self.activation = None
            self.gate_fn = GATED_ACTIVATIONS[activation]
            dim_hidden = _round_to_multiple(dim_embd * mlp_ratio * 2 // 3)
            self.dim_hidden = dim_hidden
            self.w_gate = nn.Parameter(torch.empty(num_layers, dim_embd, dim_hidden))
            self.w_up = nn.Parameter(torch.empty(num_layers, dim_embd, dim_hidden))
            self.w_proj = nn.Parameter(torch.empty(num_layers, dim_hidden, dim_embd))
        else:
            self.activation = MLP_ACTIVATIONS[activation]
            dim_hidden = dim_embd * mlp_ratio
            self.dim_hidden = dim_hidden
            self.w_fc = nn.Parameter(torch.empty(num_layers, dim_embd, dim_hidden))
            self.w_proj = nn.Parameter(torch.empty(num_layers, dim_hidden, dim_embd))

    @property
    def matrices(self) -> list[Tensor]:
        """The MLP's stacked weight tensors, in init/forward order — all 'matrix' role.

        Lets the model route / count / init the MLP weights without knowing whether the
        variant is pointwise (``w_fc, w_proj``) or gated (``w_gate, w_up, w_proj``)."""
        if self.gated:
            return [self.w_gate, self.w_up, self.w_proj]
        return [self.w_fc, self.w_proj]

    @torch.no_grad()
    def init_weights(self, s: float) -> None:
        """Init the MLP matrices: input projection(s) uniform ±0.4·s, output proj zeros.

        Output-proj at zero makes the MLP branch contribute nothing at init (the zero-init
        residual convention). For the pointwise variants the draws are
        ``uniform_(w_fc)`` then ``zeros_(w_proj)``, the order the reported runs used."""
        *inputs, w_proj = self.matrices
        for w in inputs:
            nn.init.uniform_(w, -s * 0.4, s * 0.4)
        nn.init.zeros_(w_proj)

    def forward(self, x: Tensor, layer_idx: int, hidden_norm=None) -> Tensor:
        """
        Input x: [B, T, C]
        Output x: [B, T, C]

        ``hidden_norm`` (default ``None``: no-op) is a hook on the hidden activation
        (last axis), applied after the nonlinearity / gate and before the output
        projection. No model config sets it; it exists only because
        ``scripts/rotation_quant_eval.py`` sets it to apply the online rotation of the
        MLP hidden activation.
        """
        if self.gated:
            gate = torch.matmul(x, self.w_gate[layer_idx])
            up = torch.matmul(x, self.w_up[layer_idx])
            x = self.gate_fn(gate) * up
            if hidden_norm is not None:
                x = hidden_norm(x)
            return torch.matmul(x, self.w_proj[layer_idx])
        w_fc = self.w_fc[layer_idx]
        w_proj = self.w_proj[layer_idx]
        x = torch.matmul(x, w_fc)
        x = self.activation(x)
        if hidden_norm is not None:
            x = hidden_norm(x)
        x = torch.matmul(x, w_proj)
        return x
