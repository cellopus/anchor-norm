"""The GPT model: token embedding, RoPE, causal attention, KV cache, LM head,
the parquet/tokenizer text pipeline, and BPB/CORE eval.

The shared pieces (the normalizations + `NormFactory`, the `attention` primitive,
`MLPBlocks`, the pre-norm residual wrapper, and the Muon/AdamW optimizer) come from
`anchor_norm.core`.
"""

from .configs import (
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
    "GPTConfig",
    "BudgetConfig",
    "TokenizerConfig",
    "OptimizerConfig",
    "HardwareConfig",
    "DummyWandb",
    "DATA_DIR",
    "EVAL_DIR",
    "TOKENIZER_DIR",
    "MODEL_DIR",
]
