"""
anchor-norm: a GPT with modern transformer blocks and a hybrid Muon/AdamW optimizer, used to
compare AnchorNorm with RMSNorm as the pre-sublayer normalization.

Layout:

    anchor_norm.core   — the normalizations and `NormFactory` (RMSNorm, AnchorNorm and the
                         other variants), the `attention` primitive (QK norm + SDPA),
                         MLPBlocks, the pre-norm residual wrapper, the Muon/AdamW optimizer
                         (role/shape routing) and the post-training quantization helpers.
    anchor_norm.gpt    — the GPT model: token embedding, RoPE, causal attention, KV cache,
                         LM head, the text/tokenizer pipeline, BPB/CORE evaluation.

Heavy objects live in submodules — import them directly when needed:

    from anchor_norm.gpt.models import GPT
    from anchor_norm.core.optimizer import create_optimizer
"""

from .gpt.configs import (
    DATA_DIR,
    EVAL_DIR,
    MODEL_DIR,
    TOKENIZER_DIR,
    BudgetConfig,
    DummyWandb,
    GPTConfig,
    HardwareConfig,
    OptimizerConfig,
    TokenizerConfig,
)

__all__ = [
    # configs
    "GPTConfig",
    "BudgetConfig",
    "TokenizerConfig",
    "OptimizerConfig",
    "HardwareConfig",
    "DATA_DIR",
    "EVAL_DIR",
    "TOKENIZER_DIR",
    "MODEL_DIR",
    # misc
    "DummyWandb",
]
