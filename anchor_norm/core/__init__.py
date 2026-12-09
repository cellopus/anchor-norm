"""Core building blocks shared by the GPT model.

Everything except the normalization is held fixed across runs, so the pre-sublayer
normalization (RMSNorm or AnchorNorm) is the variable under study:

  - normalizations + `NormFactory`  — the normalizations being compared (`norms`).
  - `attention`                     — QK norm (RMS by default) + SDPA (`attention`).
  - `MLPBlocks`                     — feed-forward (ReLU² by default), stacked weights (`mlp`).
  - `pre_norm_residual`             — the pre-norm residual wrapper (`blocks`).
  - `MuonAdamW` / `DistMuonAdamW` / `create_optimizer` / `OptimizerConfig`
                                     — hybrid optimizer with role/shape routing.
"""

from .attention import attention
from .blocks import pre_norm_residual
from .mlp import MLPBlocks
from .norms import (
    NormFactory,
    NormScheme,
    anchor_norm,
    anchor_norm_gain,
    rmsnorm,
)
from .optimizer import (
    DistMuonAdamW,
    MuonAdamW,
    OptimizerConfig,
    create_optimizer,
)

__all__ = [
    "rmsnorm",
    "anchor_norm",
    "anchor_norm_gain",
    "NormFactory",
    "NormScheme",
    "attention",
    "MLPBlocks",
    "pre_norm_residual",
    "OptimizerConfig",
    "MuonAdamW",
    "DistMuonAdamW",
    "create_optimizer",
]
