"""
GPT configuration classes + path constants.

Holds the dataclasses that shape the GPT model / tokenizer / budget and the
on-disk path constants (overridable via env vars). The shared `OptimizerConfig`,
`HardwareConfig`, and `DummyWandb` from `anchor_norm.core` are re-exported here so
all configs import from one place.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

# Shared runtime + optimizer config live in core.
from ..core.optimizer import OptimizerConfig  # noqa: F401  (re-export)
from ..core.runtime import (  # noqa: F401  (re-export)
    DummyWandb,
    HardwareConfig,
)


# --- Path config ---
# Each directory comes from its environment variable; unset, it defaults under ~/.cache/anchor_norm.

_CACHE = os.path.join(os.path.expanduser("~"), ".cache", "anchor_norm")
DATA_DIR = os.environ.get(
    "ANCHOR_NORM_DATA_DIR",
    os.path.join(_CACHE, "climbmix-400b-parquets"),
)
EVAL_DIR = os.environ.get(
    "ANCHOR_NORM_EVAL_DIR",
    os.path.join(_CACHE, "eval_bundle"),
)
TOKENIZER_DIR = os.environ.get(
    "ANCHOR_NORM_TOKEN_DIR",
    os.path.join(_CACHE, "climbmix-400b-tokenizer"),
)
MODEL_DIR = os.environ.get(
    "ANCHOR_NORM_MODEL_DIR",
    os.path.join(_CACHE, "models"),
)


# --- Tokenizer config ---

@dataclass
class TokenizerConfig:
    vocab_size: int = 32768
    special_tokens: list[str] = field(default_factory=lambda: ["<|bos|>"])
    bos_token: str = "<|bos|>"
    split_pattern: str = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,2}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
    method: str = "bpe"
    # On-disk home for this tokenizer's .pkl + _bytes.pt. `None` → the global
    # `TOKENIZER_DIR` (ClimbMix). Set explicitly to keep domain-specific
    # tokenizers from clobbering each other.
    tokenizer_dir: str | None = None

    def __post_init__(self):
        self.vocab_size_no_special = self.vocab_size - len(self.special_tokens)
        assert self.vocab_size_no_special >= 256, f"vocab_size_no_special must be at least 256, got {self.vocab_size_no_special}"
        assert self.split_pattern is not None, "split_pattern must be provided"
        assert self.bos_token in self.special_tokens, "bos_token must be a special token"
        assert self.vocab_size % 1024 == 0, "vocab_size must be divisible by 1024"
        self.vocab_size_kb = self.vocab_size // 1024
        filename = f"tok{self.vocab_size_kb}k_{self.method}.pkl"
        out_dir = self.tokenizer_dir if self.tokenizer_dir is not None else TOKENIZER_DIR
        self.file_path = os.path.join(out_dir, filename)
        bytesname = f"tok{self.vocab_size_kb}k_{self.method}_bytes.pt"
        self.bytes_path = os.path.join(out_dir, bytesname)


# --- Model config ---

@dataclass
class GPTConfig:
    """GPT architecture. The main variable is the pre-sublayer normalization
    (`pre_norm`): RMSNorm (the baseline) or AnchorNorm.

    By default attention uses an RMS QK norm and SDPA's standard softmax scale.
    """
    # vocabulary
    vocab_size: int = 32768         # size of the token vocabulary

    # model architecture
    seq_len: int = 2048             # maximum context length
    num_layers: int = 12            # number of layers
    dim_embd: int = 768             # embedding size
    dim_head: int = 128             # head size
    num_heads: int = -1             # number of heads; -1 = auto-infer from dim_embd and dim_head
    mlp_ratio: int = 4              # MLP hidden width = dim_embd * mlp_ratio
    dim_rope: int = -1              # RoPE dimension; -1 = use dim_head
    base_rope: float = 100000.0     # RoPE base frequency

    # --- the pre-norm ---
    # Pre-sublayer (pre-attention AND pre-MLP) normalization:
    #   "RMS"     — RMSNorm, per-token RMS over the embedding axis (the baseline;
    #               each token is projected onto the sphere and its magnitude
    #               is erased).
    #   "ANCHOR"  — AnchorNorm: each token keeps its magnitude relative to the
    #               sequence's first ("anchor") token, with the gain bounded by
    #               `anchor_bound` (default A=1; A=inf divides every token by the
    #               anchor's RMS, the unbounded form). Strictly causal (the anchor is
    #               position 0), parameter-free, almost no extra compute.
    # "LEARNED_SCALAR" — control: replace the anchor divisor with a learnable positive
    #               scalar per layer and sublayer (pre-norm = RMS, then divide by
    #               exp(c_log[ℓ, sublayer]) in the block). It prices magnitude with a free
    #               scalar that is not tied to the sink, which tests whether a learned
    #               per-layer scale alone explains AnchorNorm's gain. Adds 2·num_layers
    #               scalars (the only pre-norm variant with extra parameters).
    # "ANCHOR_DETACHED" — detached anchor: AnchorNorm with no gradient through the divisor
    #               (the per-forward recompute stays, the gradient feedback is cut).
    #               Parameter-free; respects anchor_bound (pairs with AnchorNorm at the
    #               same budget).
    #   None      — identity (no pre-norm; debugging only).
    # LEARNED_SCALAR / ANCHOR_DETACHED apply to the whole pre-norm only (not per-sublayer).
    pre_norm: str | None = "ANCHOR"
    # Per-sublayer pre-norm overrides (which pre-norm carries the benefit?).
    # Default "INHERIT" = use `pre_norm` for both sublayers.
    # Set to "RMS"/"ANCHOR" to anchor only one of the two pre-norms:
    #   attention-only : pre_norm_attn=ANCHOR, pre_norm_mlp=RMS
    #   MLP-only       : pre_norm_attn=RMS,    pre_norm_mlp=ANCHOR
    # post_norm / trunk_norm / qk_norm are unaffected (shared across both sublayers).
    pre_norm_attn: str = "INHERIT"
    pre_norm_mlp: str = "INHERIT"
    # Residual-BRANCH post-norm (applied to each sublayer's output, inside the
    # residual; the same setting for the attention and MLP branches). Off by default
    # (standard Pre-LN transformer); same vocabulary as pre_norm. RMS here on top of
    # an RMS pre-norm is the sandwich norm; ANCHOR here anchors the branch output.
    post_norm: str | None = None
    # Residual-TRUNK norm (applied to the residual stream AFTER the add, in
    # core/blocks.py:pre_norm_residual). None (default) = Pre-LN; setting it turns the
    # block into Post-LN. ANCHOR here anchors the residual stream itself. Same vocabulary.
    trunk_norm: str | None = None
    # Per-add trunk overrides. "INHERIT" (default) = use `trunk_norm` after both
    # residual adds. trunk_norm_mid acts after the attention add (between the
    # sublayers), trunk_norm_egress after the MLP add (block exit). Lets a single
    # trunk norm be placed at one add only.
    trunk_norm_mid: str | None = "INHERIT"
    trunk_norm_egress: str | None = "INHERIT"
    # QK normalization geometry (over the head-dim axis). "RMS" is the standard
    # stabilizer and the default; "ANCHOR" anchors the QK norm too. The main
    # configurations:
    #   RMSNorm                  : pre=RMS,    post=none,   trunk=none,   qk=RMS
    #   AnchorNorm               : pre=ANCHOR, post=none,   trunk=none,   qk=RMS    (Pre-LN)
    #   anchored QK norm         : pre=RMS,    post=none,   trunk=none,   qk=ANCHOR
    #   anchor post-norm         : pre=RMS,    post=ANCHOR, trunk=none,   qk=RMS
    #   anchor trunk norm        : pre=RMS,    post=none,   trunk=ANCHOR, qk=RMS    (Post-LN)
    #   AnchorNorm + anchored QK : pre=ANCHOR, post=none,   trunk=none,   qk=ANCHOR
    qk_norm: str = "RMS"
    # V norm (the attention value norm, over the head-dim axis). None (default) = raw V.
    # Separate from qk_norm so that the score path (Q, K) and the value path (V) can be
    # normalized differently, e.g. an anchored V norm with an RMS QK norm.
    v_norm: str | None = None
    # Anchor position for the ANCHOR norms. 0 (default) is `<|bos|>`, the only
    # strictly causal choice (position 0 is visible everywhere). k > 0 is a
    # **diagnostic** knob for the anchor-reversal test (anchor on a content token
    # instead of BOS): it leaks token-k magnitude into the normalizers of
    # positions < k, so it is NOT a deployable configuration.
    anchor_index: int = 0
    # The budget A of AnchorNorm's bounded gain.
    # Cap the per-token ANCHOR gain g_t = rms(x_t)/rms(x_0) by an amplitude budget A
    # (nats): clip g to [e^{-A}, e^{A}] ("clip"), an upper cap min(g, e^{A}) ("onesided"),
    # or a smooth exp(A·tanh(log g / A)) ("tanh"). Bounding the radial bus caps the ReLU²
    # overflow of the unbounded form while keeping the relative magnitude in the bulk.
    # Default = tanh / A=1 (g ∈ [1/e, e]), i.e. AnchorNorm.
    # A=inf = the unbounded x/c form; A=0 ≈ RMSNorm.
    # Applies to every ANCHOR norm: the residual ones (pre/post/trunk) and the QK/V norms.
    # Checkpoints without an anchor_bound field predate the bounded default and trained
    # the unbounded form, so models.py loads them with inf/clip.
    anchor_bound: float = 1.0
    anchor_bound_form: str = "tanh"
    # The AnchorNorm reference: the magnitude `c` the per-token gain g_t = rms(x_t)/c
    # divides by. "bos" (default) = the anchor token's RMS (strictly causal).
    # "mean"/"median" = context mean / sink-robust median over the sequence (NOT causal
    # in a causal LM, so a diagnostic, like anchor_index>0). "prefix" = causal running
    # mean (a streaming reference). Applies to the residual norms (pre/post/trunk); the
    # QK/V norms always use the anchor token. A checkpoint without this field gets the
    # default "bos" on load.
    anchor_ref: str = "bos"
    # Head-wise RMSNorm on the value aggregate (Li et al., arXiv:2605.06611,
    # ICML 2026). Normalizes each head's SDPA output over the head-dim axis BEFORE the
    # output projection w_o. It sits between the other write-side norms: `v_norm` is
    # before aggregation, `post_norm` is after w_o. "rms" = parameter-free (the placement
    # alone); "rms_learned" = Li et al.'s form, with a learnable per-dim scale shared
    # across heads. "none" (default) = off.
    head_out_norm: str = "none"

    # MLP feed-forward activation. "relu2" (ReLU²; Primer) is the default. It is
    # degree-2, so it squares the per-token magnitude g_t AnchorNorm preserves (which
    # amplifies that signal and, in the unbounded model, lets a large token overflow).
    # "relu" / "gelu" are degree-1 pointwise alternatives with identical parameter
    # counts; "swiglu" / "reglu" / "geglu" are gated, with the hidden width shrunk by
    # 2/3 to keep the parameter count approximately matched (see core/mlp.py).
    mlp_activation: str = "relu2"

    logit_softcap: float | None = 15.0  # tanh softcap on output logits; None disables

    _NORM_CHOICES = ("RMS", "ANCHOR", None)
    # pre_norm additionally accepts the two control variants (whole pre-norm only):
    _PRE_NORM_CHOICES = ("RMS", "ANCHOR", "LEARNED_SCALAR", "ANCHOR_DETACHED", None)
    _PRE_NORM_SITE_CHOICES = ("INHERIT", "RMS", "ANCHOR") # per-sublayer pre-norm
    # per-add trunk override (trunk_norm_mid / trunk_norm_egress): INHERIT or any
    # residual geometry incl. None (the default trunk value is None).
    _SITE_CHOICES = ("INHERIT", "RMS", "ANCHOR", None)
    _QK_NORM_CHOICES = ("RMS", "ANCHOR", None)   # None = no QK norm (raw Q/K); also used for v_norm
    # relu2/relu/gelu pointwise; swiglu/reglu/geglu gated. reglu (gated, exactly homogeneous)
    # and geglu (gated, non-homogeneous) complete a gating × homogeneity 2×2; see
    # anchor_norm/core/mlp.py.
    _MLP_ACT_CHOICES = ("relu2", "relu", "gelu", "swiglu", "reglu", "geglu")
    _ANCHOR_BOUND_FORM_CHOICES = ("clip", "onesided", "tanh") # companding form
    _ANCHOR_REF_CHOICES = ("bos", "mean", "median", "prefix") # reference pool
    _HEAD_OUT_NORM_CHOICES = ("none", "rms", "rms_learned") # value-aggregate norm

    def __post_init__(self):
        assert self.dim_embd % self.dim_head == 0, "dim_embd must be divisible by dim_head"
        self.num_heads = self.dim_embd // self.dim_head if self.num_heads < 0 else self.num_heads
        assert self.num_heads > 0, "dim_embd must be greater than dim_head"

        self.dim_rope = self.dim_head if self.dim_rope < 0 else min(self.dim_rope, self.dim_head)

        assert self.pre_norm in self._PRE_NORM_CHOICES, f"Invalid pre_norm: {self.pre_norm}"
        assert self.pre_norm_attn in self._PRE_NORM_SITE_CHOICES, f"Invalid pre_norm_attn: {self.pre_norm_attn}"
        assert self.pre_norm_mlp in self._PRE_NORM_SITE_CHOICES, f"Invalid pre_norm_mlp: {self.pre_norm_mlp}"
        # The control variants replace the WHOLE pre-norm; composing them with a per-sublayer
        # pre-norm override is incoherent (e.g. attn=ANCHOR but a learned scalar on
        # both reads), so require the sublayer sites to INHERIT.
        if self.pre_norm in ("LEARNED_SCALAR", "ANCHOR_DETACHED"):
            assert self.pre_norm_attn == "INHERIT" and self.pre_norm_mlp == "INHERIT", (
                f"pre_norm={self.pre_norm} is a whole-pre-norm control; "
                "pre_norm_attn/pre_norm_mlp must stay INHERIT"
            )
        assert self.post_norm in self._NORM_CHOICES, f"Invalid post_norm: {self.post_norm}"
        assert self.trunk_norm in self._NORM_CHOICES, f"Invalid trunk_norm: {self.trunk_norm}"
        assert self.trunk_norm_mid in self._SITE_CHOICES, f"Invalid trunk_norm_mid: {self.trunk_norm_mid}"
        assert self.trunk_norm_egress in self._SITE_CHOICES, f"Invalid trunk_norm_egress: {self.trunk_norm_egress}"
        assert self.qk_norm in self._QK_NORM_CHOICES, f"Invalid qk_norm: {self.qk_norm}"
        assert self.v_norm in self._QK_NORM_CHOICES, f"Invalid v_norm: {self.v_norm}"
        assert self.mlp_activation in self._MLP_ACT_CHOICES, f"Invalid mlp_activation: {self.mlp_activation}"
        assert self.anchor_bound_form in self._ANCHOR_BOUND_FORM_CHOICES, f"Invalid anchor_bound_form: {self.anchor_bound_form}"
        assert self.anchor_bound >= 0, f"anchor_bound (A, nats) must be >= 0, got {self.anchor_bound}"
        assert self.anchor_ref in self._ANCHOR_REF_CHOICES, f"Invalid anchor_ref: {self.anchor_ref}"
        assert self.head_out_norm in self._HEAD_OUT_NORM_CHOICES, (
            f"Invalid head_out_norm: {self.head_out_norm}")
        # anchor_bound=inf with form="tanh" is safe: at A=inf the factory routes to the
        # unbounded anchor_norm (the tanh branch, which would give 0*inf = NaN, never runs),
        # so `--anchor-bound inf` gives the unbounded form regardless of the form string.
        assert 0 <= self.anchor_index < self.seq_len, f"Invalid anchor_index: {self.anchor_index}"

    @classmethod
    def ref_config(cls, aspect_ratio: int = 64) -> GPTConfig:
        return GPTConfig(
            vocab_size=32768,
            seq_len=2048,
            num_layers=12,
            dim_embd=12 * aspect_ratio,
            dim_head=128,
        )


# --- Training budget (throughput + horizon; orthogonal to `GPTConfig` architecture) ---

@dataclass
class BudgetConfig:
    """Per-run training throughput + horizon knobs."""

    # Number of reference model parameters
    num_ref_params: int = -1                    # d12 reference model parameters for aspect ratio scaling law
    num_ref_tokens_per_step: int = 2**19        # d12 reference model tokens per step for aspect ratio scaling law

    # Number of scaling parameters of current model
    num_scaling_params: int = -1                # number of scaling parameters of current model for aspect ratio scaling law
    num_scaling_tokens_per_step: int = -1       # number of tokens per step of current model for aspect ratio scaling law

    # Parameter data ratio for aspect ratio scaling law
    target_param_data_ratio: float = 12.0       # Chinchilla tokens-per-param ratio
    target_seq_len: int = 2048                  # sequence length of current model

    target_flops: float = -1.0              # explicit total FLOPs; -1 = fall through to ratio
    target_tokens: int = -1.0               # explicit total tokens; -1 = fall through to ratio
    target_steps: int = -1.0                # explicit total steps; -1 = fall through to ratio

    # Per-device micro-batch (one forward/backward pass).
    device_batch_size: int = 32             # sequences per device per fwd/bwd
    device_world_size: int = 1              # number of devices in the world

    num_iters_per_step: int = -1
    num_iters: int = -1

    # optimizer scaling factors
    lr_scale: float = 1.0
    wd_scale: float = 1.0

    def __post_init__(self):
        assert self.device_batch_size > 0, (
            f"device_batch_size must be positive, got {self.device_batch_size}"
        )
        assert self.device_world_size > 0, (
            f"device_world_size must be positive, got {self.device_world_size}"
        )
        assert self.num_scaling_params > 0, (
            f"num_scaling_params must be positive, got {self.num_scaling_params}"
        )
        if self.target_param_data_ratio > 0:
            # 1) Use scaling laws to determine the optimal training horizon in tokens
            self.target_tokens = int(self.target_param_data_ratio * self.num_scaling_params)
        else:
            assert self.target_tokens > 0, (
                f"target_tokens must be positive, got {self.target_tokens}"
            )
        if self.num_ref_params > 0:
            # 2) Now that we have the token horizon, we can calculate the optimal batch size, Bopt ∝ D^0.383
            r_scale = self.num_scaling_params / self.num_ref_params
            scaling_tokens_per_step = self.num_ref_tokens_per_step * r_scale ** 0.383
            self.num_scaling_tokens_per_step = 2 ** round(math.log2(scaling_tokens_per_step))
            self.target_flops = self.target_tokens * self.num_scaling_params * 6.0
            self.target_steps = self.target_tokens // self.num_scaling_tokens_per_step
            self.num_iters_per_step = self.num_scaling_tokens_per_step // (self.target_seq_len * self.device_batch_size * self.device_world_size)
            self.num_iters_per_step = max(self.num_iters_per_step, 1)
            self.num_iters = self.num_iters_per_step * self.target_steps

            # 3) Knowing the batch size, we can now calculate a learning rate correction (bigger batch size allows higher learning rates)
            r_batch = self.num_scaling_tokens_per_step / self.num_ref_tokens_per_step
            self.lr_scale = r_batch ** 0.5

            # 4) Knowing the batch size and the token horizon, we can now calculate the appropriate weight decay scaling
            self.wd_scale = self.lr_scale / r_scale
