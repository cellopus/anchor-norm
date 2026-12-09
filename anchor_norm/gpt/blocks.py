"""GPT-specific transformer blocks: RoPE, KV cache, causal attention.

The normalizations (`NormFactory`), the `attention` primitive, and `MLPBlocks`
are imported from `anchor_norm.core`. What lives here is GPT-specific: 1-D RoPE over
the token axis, the autoregressive KV cache, and the causal (`is_causal=True`)
attention wiring.
"""

import torch
from torch import nn, Tensor
from typing import Callable, Tuple

from ..core.attention import attention
from ..core.blocks import pre_norm_residual
from ..core.mlp import MLPBlocks
from ..core.norms import AnchorTape, NormFactory, rmsnorm

# Re-export the anchor norms under this module's namespace so probe scripts can
# import the norm functions and the GPT wiring from one place.
from ..core.norms import anchor_norm, anchor_norm_gain, anchor_norm_qk  # noqa: F401


class RoPECache(nn.Module):
    def __init__(self, dim_rope: int, max_seq_len: int = 4096, base: float = 10000.0):
        super().__init__()
        self.dim_rope = dim_rope
        self.max_seq_len = max_seq_len
        self.base = base

        # cos/sin: [max_seq_len, dim_rope // 2]; filled by reset_buffers()
        self.cos = nn.Buffer(torch.empty(max_seq_len, dim_rope // 2, dtype=torch.bfloat16), persistent=False)
        self.sin = nn.Buffer(torch.empty(max_seq_len, dim_rope // 2, dtype=torch.bfloat16), persistent=False)
        self.reset_buffers()

    @torch.no_grad()
    def reset_buffers(self) -> None:
        # `persistent=False` buffers are not in state_dict and are left as empty
        # storage by `nn.Module.to_empty(device=...)` — so after the common
        # meta → to_empty → init flow, cos/sin would be garbage (zeros on CUDA).
        # Recompute them on whatever device the buffers currently live on.
        device = self.cos.device
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim_rope, 2, device=device).float() / self.dim_rope))
        freqs = torch.outer(torch.arange(self.max_seq_len, device=device).float(), inv_freq)
        self.cos.copy_(freqs.cos().to(self.cos.dtype))
        self.sin.copy_(freqs.sin().to(self.sin.dtype))

    def forward(self, x: Tensor, pos_start: int = 0) -> Tensor:
        """
        Args:
            x: [B, T, H, D]
            pos_start: int, offset of the position IDs
        Output:
            x_rotated: [B, T, H, D]
        """
        B, T, H, D = x.shape
        d_rope = min(D, self.dim_rope)

        pos_ids = torch.arange(pos_start, pos_start + T, device=x.device).expand(B, T)

        cos = self.cos[pos_ids, :d_rope // 2].unsqueeze(2)
        sin = self.sin[pos_ids, :d_rope // 2].unsqueeze(2)

        x_rope = x[..., :d_rope]
        x1, x2 = x_rope.chunk(2, dim=-1)

        x_rotated = torch.empty_like(x_rope)
        x_rotated[..., :d_rope // 2] = x1 * cos - x2 * sin
        x_rotated[..., d_rope // 2:] = x1 * sin + x2 * cos

        if D > d_rope:
            x_pass = x[..., d_rope:]
            x_rotated = torch.cat([x_rotated, x_pass], dim=-1)

        return x_rotated


class KVCache(nn.Module):
    """
    Key-Value (KV) Cache for multi-head attention.

    It also holds the anchor references of the sequence (`anchor_tape`): the prefill from
    position 0 records them, and every decode step replays them, so the anchored norms keep
    dividing by the anchor's RMS when the anchor is no longer among the new tokens.
    """
    def __init__(self, num_layers: int, batch_size: int, seq_capacity: int, num_heads: int, dim_head: int,
                 dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.num_layers = num_layers
        self.batch_size = batch_size
        self.seq_capacity = seq_capacity
        self.num_heads = num_heads
        self.dim_head = dim_head
        self.dtype = dtype
        self.anchor_tape = AnchorTape()
        # cache shape: [Layers, Batch, Max_Seq, Heads, Head_Dim]
        cache_shape = (num_layers, batch_size, seq_capacity, num_heads, dim_head)
        self.k_cache = nn.Buffer(torch.zeros(cache_shape, dtype=self.dtype), persistent=False)
        self.v_cache = nn.Buffer(torch.zeros(cache_shape, dtype=self.dtype), persistent=False)
        # current sequence length in the batch, assumes all samples have the same length
        self.seq_len = nn.Buffer(torch.zeros(1, dtype=torch.long), persistent=False)

    def forward(self, k: Tensor, v: Tensor, layer_idx: int) -> Tuple[Tensor, Tensor]:
        """
        Get the KV cache for the current layer.
        Input k, v: [B, T_new, H, D]
        Output k_cache, v_cache: [B, T_len+T_new, H, D]
        """
        T_new = k.shape[1]
        T_pos = int(self.seq_len.item())

        if layer_idx >= self.num_layers or layer_idx < 0:
            raise IndexError(f"Layer index out of range: {layer_idx} not in [0, {self.num_layers})")
        elif layer_idx == self.num_layers - 1:
            self.step(T_new)

        # in-place update
        self.k_cache[layer_idx, :, T_pos:T_pos+T_new, :, :] = k
        self.v_cache[layer_idx, :, T_pos:T_pos+T_new, :, :] = v

        k_cache = self.k_cache[layer_idx, :, :T_pos+T_new, :, :]
        v_cache = self.v_cache[layer_idx, :, :T_pos+T_new, :, :]
        return k_cache, v_cache

    def step(self, num_tokens: int) -> None:
        """
        Step the current position by num_tokens.
        num_tokens: int
        """
        if self.seq_len + num_tokens > self.seq_capacity:
            raise IndexError(f"KV Cache overflow: {self.seq_len + num_tokens} > {self.seq_capacity}")

        self.seq_len.add_(num_tokens)

    def get_pos(self) -> int:
        return int(self.seq_len.item())


class AttentionBlocks(nn.Module):
    def __init__(
        self,
        num_layers: int,
        dim_embd: int,
        dim_head: int,
        head_out_norm: str = "none",
    ):
        super().__init__()
        self.num_layers = num_layers
        self.dim_embd = dim_embd
        self.dim_head = dim_head
        # Head-wise RMSNorm on the value aggregate (Li et al., arXiv:2605.06611,
        # ICML 2026). It sits between the two other write-side norms: `v_norm` acts
        # BEFORE aggregation, `post_norm` acts AFTER w_o, and this acts on each head's
        # aggregated output, before the output projection. "rms" is the parameter-free
        # form (the placement alone); Li et al.'s own form is "rms_learned", which
        # multiplies by a learnable per-dimension vector shared across heads. Default
        # "none" leaves it off.
        assert head_out_norm in ("none", "rms", "rms_learned"), head_out_norm
        self.head_out_norm = head_out_norm
        self.num_heads = dim_embd // dim_head
        assert self.num_heads > 0, "dim_embd must be divisible by dim_head"

        self.w_qkv = nn.Parameter(torch.empty(num_layers, dim_embd, dim_embd * 3))
        self.w_o = nn.Parameter(torch.empty(num_layers, dim_embd, dim_embd))
        # lambda in Li et al.: [d_k], learnable, shared across heads; stacked over
        # layers here as everything else is. Initialized to 1 so the model starts as
        # plain head-wise RMSNorm.
        self.lam = (nn.Parameter(torch.ones(num_layers, dim_head))
                    if head_out_norm == "rms_learned" else None)

    @property
    def matrices(self) -> list[Tensor]:
        """Stacked weight tensors in init/forward order — the attention sublayer's
        Muon-routed weights. Lets `GPT` init/count/route against a fixed contract."""
        return [self.w_qkv, self.w_o]

    def optimizer_roles(self) -> dict[int, str]:
        """id(param) → optimizer role: fused QKV → matrix_qkv (num_splits=3 so Q/K/V
        orthogonalize apart); output proj → plain matrix.

        The head-wise scale `lam` is a vector, not a matrix, so it routes to AdamW
        with no weight decay — decaying a unit-initialized gain toward 0 would fight
        the branch it scales, the same reasoning as `c_log`.
        """
        roles = {id(self.w_qkv): "matrix_qkv", id(self.w_o): "matrix"}
        if self.lam is not None:
            roles[id(self.lam)] = "adamw_nodecay"
        return roles

    @torch.no_grad()
    def init_weights(self, s: float) -> None:
        """QKV uniform ±s, output proj zeros (the branch contributes nothing at init). The
        draw order is the one the reported runs used.

        `lam` MUST be initialized here, not at construction: the training path builds
        under `torch.device("meta")` and then calls `to_empty(device=...)`, which
        discards the constructor's `torch.ones` and leaves uninitialized storage. On
        CUDA that lands at 0, which is a silent deadlock — with `w_o` zero-init,
        `grad_lam` is proportional to `w_o` and `grad_w_o` is proportional to `lam`,
        so both stay exactly 0 and the attention branch never trains. `ones_` draws no
        RNG, so the random stream of every other model is the same with or without it.
        """
        nn.init.uniform_(self.w_qkv, -s, s)
        nn.init.zeros_(self.w_o)
        if self.lam is not None:
            nn.init.ones_(self.lam)

    def forward(self, x: Tensor, layer_idx: int,
                pe_cache: RoPECache | None = None, pos_start: int = 0,
                kv_cache: KVCache | None = None,
                qk_norm: Callable[[Tensor], Tensor] = rmsnorm,
                v_norm: Callable[[Tensor], Tensor] | None = None) -> Tensor:
        w_qkv = self.w_qkv[layer_idx]
        w_o = self.w_o[layer_idx]

        B, T, C = x.size()

        qkv = torch.matmul(x, w_qkv).view(B, T, 3, self.num_heads, self.dim_head)
        q, k, v = qkv.unbind(dim=2)

        # QK norm is applied inside the shared `attention` (over the head-dim axis).
        # The geometry (RMS by default, or anchored) is selected by `qk_norm`, supplied
        # from the model's NormFactory.

        if pe_cache is not None:
            q = pe_cache(q, pos_start)
            k = pe_cache(k, pos_start)

        if kv_cache is not None:
            k, v = kv_cache(k, v, layer_idx)

        o = attention(q, k, v, is_causal=True, qk_norm=qk_norm, v_norm=v_norm)

        # Head-wise RMSNorm on the value aggregate, before the output projection —
        # `o` is [B, T, H, D], so rmsnorm normalizes over the head-dim axis, per head.
        if self.head_out_norm != "none":
            o = rmsnorm(o)
            if self.lam is not None:
                o = o * self.lam[layer_idx]          # [D] broadcasts over [B, T, H, D]

        o = torch.matmul(o.view(B, T, -1), w_o)

        return o


class GPTBlocks(nn.Module):
    def __init__(
        self,
        num_layers: int,
        dim_embd: int,
        dim_head: int,
        mlp_ratio: int = 4,
        mlp_activation: str = "relu2",
        learned_scalar: bool = False,
        head_out_norm: str = "none",
    ):
        super().__init__()
        # The token mixer: softmax attention with a QK norm (RMS unless configured otherwise).
        self.attns = AttentionBlocks(num_layers, dim_embd, dim_head,
                                     head_out_norm=head_out_norm)
        self.mlps = MLPBlocks(num_layers, dim_embd, mlp_ratio, activation=mlp_activation)
        # Learned-scalar control (pre_norm="LEARNED_SCALAR"). The pre-norm reads an RMS-normed
        # input (via NormFactory) and divides it by a learnable positive scalar
        # exp(c_log[ℓ, sublayer]) before each sublayer: magnitude priced by a free scalar
        # instead of the anchor. Shape [L, 2] (col 0 = attn, col 1 = mlp): one scalar
        # wherever AnchorNorm computes an anchor divisor (two pre-norms per layer).
        # Init 0 ⇒ exp(0)=1 ⇒ plain RMSNorm at init. None otherwise, so the parameter-free models have no extra parameter. Routed
        # adamw_nodecay (a scale; decaying it toward 0 fights what it learns); see models.py.
        self.learned_scalar = learned_scalar
        self.c_log = nn.Parameter(torch.zeros(num_layers, 2)) if learned_scalar else None

    def forward(self, x: Tensor, layer_idx: int,
                norm_factory: NormFactory = NormFactory(),
                norm_factory_attn: NormFactory | None = None,
                pe_cache: RoPECache | None = None, pos_start: int = 0,
                kv_cache: KVCache | None = None) -> Tensor:
        # The attention sub-block may use its own factory (a different pre-norm or trunk
        # norm); when none is given it shares `norm_factory` with the MLP (the default).
        nf_attn = norm_factory_attn if norm_factory_attn is not None else norm_factory
        # learned scalar: 1/exp(c_log[ℓ, ·]) multiplies the (RMS-normed) pre-norm OUTPUT
        # each sublayer reads, NOT the residual-branch output (a scale there would fold into
        # w_o/w_proj); a scale on the sublayer's input changes what the sublayer reads,
        # which is the point. inv = 1 at init.
        inv_attn = inv_mlp = None
        if self.c_log is not None:
            inv_attn = torch.exp(-self.c_log[layer_idx, 0])
            inv_mlp = torch.exp(-self.c_log[layer_idx, 1])
        # Attention sub-block: x = x + post_norm(attn(pre_norm(x)))
        # qk_norm (Q, K) and v_norm (V) come from `nf_attn`.
        x = pre_norm_residual(
            x,
            lambda r: self.attns(r if inv_attn is None else r * inv_attn,
                                  layer_idx, pe_cache, pos_start, kv_cache,
                                  qk_norm=nf_attn.qk_norm, v_norm=nf_attn.v_norm),
            nf_attn,
        )
        # MLP sub-block: x = x + post_norm(mlp(pre_norm(x)))
        # hidden_norm is a hook that no config sets; scripts/rotation_quant_eval.py assigns
        # it on the factory to apply the online rotation of the MLP hidden activation.
        x = pre_norm_residual(
            x,
            lambda r: self.mlps(r if inv_mlp is None else r * inv_mlp,
                                 layer_idx, hidden_norm=norm_factory.hidden_norm),
            norm_factory,
        )
        return x
