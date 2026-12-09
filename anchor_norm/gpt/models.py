import json
import os
from dataclasses import asdict, fields

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from ..core.norms import NormFactory, NormScheme, anchor_tape, rmsnorm
from .blocks import (
    GPTBlocks,
    KVCache,
    RoPECache,
)
from .configs import MODEL_DIR, GPTConfig


## --- GPT main model ---

class GPT(nn.Module):
    def __init__(self,
        config: GPTConfig
    ):
        super().__init__()
        self.config = config
        self.wte = nn.Embedding(
            config.vocab_size,
            config.dim_embd
        )
        self.blocks = GPTBlocks(
            config.num_layers,
            config.dim_embd,
            config.dim_head,
            mlp_ratio=config.mlp_ratio,
            mlp_activation=config.mlp_activation,
            learned_scalar=config.pre_norm == "LEARNED_SCALAR",
            head_out_norm=config.head_out_norm,
        )
        self.lm_head = nn.Linear(
            config.dim_embd,
            config.vocab_size,
            bias=False
        )
        self.pe_cache = RoPECache(
            config.dim_rope,
            config.seq_len * 2,  # 2X over-computed seq_len for RoPE
            config.base_rope,
        )
        # KV cache is only allocated for autoregressive generation; call
        # `init_kv_cache(...)` before generation. Remains None during training.
        self.kv_cache: KVCache | None = None
        # The normalization geometry. `pre_norm` selects RMSNorm or AnchorNorm on the
        # residual stream; `qk_norm` can anchor the QK norm too. The final norm before
        # the LM head is always RMS. The anchor is token 0 (`<|bos|>`).
        # NormScheme resolves the per-site settings (with "INHERIT" for the per-sublayer
        # overrides) into the two block-factory views: `mlp_factory` (used for the MLP
        # sublayer and, when the block is symmetric, the attention sublayer too) and
        # `attn_factory` (built only when a pre-norm or trunk norm differs between the
        # sublayers, else None). Probes and scripts reach them as `model.norm_factory`
        # and `model.norm_factory_attn`.
        scheme = NormScheme(
            pre_norm=config.pre_norm,
            post_norm=config.post_norm,
            trunk_norm=config.trunk_norm,
            qk_norm=config.qk_norm,
            v_norm=config.v_norm,
            pre_norm_attn=config.pre_norm_attn,
            pre_norm_mlp=config.pre_norm_mlp,
            trunk_norm_mid=config.trunk_norm_mid,
            trunk_norm_egress=config.trunk_norm_egress,
            anchor_index=config.anchor_index,
            anchor_bound=config.anchor_bound,
            anchor_bound_form=config.anchor_bound_form,
            anchor_ref=config.anchor_ref,
        )
        self.norm_factory = scheme.mlp_factory
        self.norm_factory_attn = scheme.attn_factory

    def init_kv_cache(self, batch_size: int | None = None, seq_capacity: int | None = None) -> KVCache:
        """Allocate a KV cache for autoregressive generation. Overrides any prior cache.

        Placed on the same device, and in the same dtype, as the model's parameters so it
        works when called after `.to(device)` or `.float()`. The first forward after this must
        start at position 0 (the prefill), since it records the anchor references decode uses.
        """
        p = next(self.parameters())
        kv_cache = KVCache(
            num_layers=self.config.num_layers,
            batch_size=1 if batch_size is None else batch_size,
            seq_capacity=seq_capacity or self.config.seq_len,
            num_heads=self.config.num_heads,
            dim_head=self.config.dim_head,
            dtype=p.dtype,
        )
        self.kv_cache = kv_cache.to(device=p.device)
        return self.kv_cache

    @torch.no_grad()
    def init_weights(self):
        # Embedding and unembedding
        nn.init.normal_(self.wte.weight, mean=0.0, std=0.8)
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.001)
        # Attention weights: std = 1/sqrt(dim_embd). Delegated to the sublayer
        # (same draw order as the reported runs).
        s = 3**0.5 * self.config.dim_embd**-0.5
        self.blocks.attns.init_weights(s)
        # MLP weights: input projection(s) uniform ±0.4·s, output proj zeros. Delegated
        # so the gated variants init their w_gate/w_up/w_proj with the same rule.
        self.blocks.mlps.init_weights(s)
        # Recompute RoPE cos/sin: persistent=False buffers are reset to empty
        # storage by `to_empty(device=...)` and not restored by load_state_dict.
        self.pe_cache.reset_buffers()

    def optimizer_param_roles(self) -> dict[int, str]:
        """Role map for `core.optimizer.create_optimizer` (id(param) → role).

        Routing is by role, not by hardcoded name lookups inside the optimizer:
          - token embedding (`wte.weight`)                         → "embedding"
          - output head (`lm_head.weight`)                         → "head"
          - fused QKV matrix (`w_qkv`, [L, D, 3D])                 → "matrix_qkv"
          - the other stacked matrices (w_o, w_fc, w_proj;
            w_gate/w_up for a gated MLP)                           → "matrix"
          - the learned scalar `c_log` (pre_norm="LEARNED_SCALAR") and the
            head-wise scale `lam` (head_out_norm="rms_learned")    → "adamw_nodecay"
        The norms themselves are parameter-free.
        """
        roles = {
            id(self.wte.weight): "embedding",
            id(self.lm_head.weight): "head",
        }
        # Attention matrices (w_qkv→matrix_qkv, w_o→matrix); the sublayer declares
        # its own roles.
        roles.update(self.blocks.attns.optimizer_roles())
        # MLP matrices (w_fc/w_proj, or w_gate/w_up/w_proj for SwiGLU) all route to Muon.
        for p in self.blocks.mlps.matrices:
            roles[id(p)] = "matrix"
        # learned scalars (c_log, only if pre_norm == "LEARNED_SCALAR") → AdamW, no weight
        # decay (decaying a scale toward 0 fights what it learns). create_optimizer
        # asserts on any unrouted trainable param, so omitting this would crash, not
        # silently freeze it.
        if self.blocks.c_log is not None:
            roles[id(self.blocks.c_log)] = "adamw_nodecay"
        return roles

    def num_parameters(self) -> dict[str, int]:
        matrices = (
            sum(p.numel() for p in self.blocks.attns.matrices)
            + sum(p.numel() for p in self.blocks.mlps.matrices)
        )
        lm_head = self.lm_head.weight.numel()
        embedding = self.wte.weight.numel()
        # learned scalars (0 unless pre_norm == "LEARNED_SCALAR"); counted so the
        # bookkeeping assertion stays exact.
        scalar_gates = self.blocks.c_log.numel() if self.blocks.c_log is not None else 0
        # head-wise scale (0 unless head_out_norm == "rms_learned")
        lam = getattr(self.blocks.attns, "lam", None)
        head_scales = lam.numel() if lam is not None else 0
        total = sum(p.numel() for p in self.parameters())
        assert total == matrices + lm_head + embedding + scalar_gates + head_scales, (
            "total number of parameters does not match"
        )
        return {
            "transformer_matrices": matrices,
            "lm_head": lm_head,
            "embedding": embedding,
            "learned_scalars": scalar_gates,
            "head_scales": head_scales,
            "total": total,
        }

    def num_scaling_params(self) -> int:
        """
        Parameter count used by the Chinchilla / muP scaling-law math: the stacked
        transformer matrices (w_qkv, w_o and the MLP matrices, whose count grows with
        depth × width²) plus the LM head. The token embedding, the learned scalars and
        the head-wise scales are not counted.
        """
        return self.num_parameters()["transformer_matrices"] + self.num_parameters()["lm_head"]

    def estimate_flops(self) -> float:
        """
        FLOPs per input token for one forward+backward pass. Uses the standard
        `6 * N` approximation over scaling parameters (transformer matrices +
        lm_head), which is accurate to a few percent for decoder-only models.
        """
        return 6.0 * self.num_scaling_params()

    def forward(self, ids: Tensor, targets: Tensor | None = None) -> Tensor:
        """
        Args:
            ids: Token IDs [B, T]
            targets: optional next-token IDs [B, T] (-1 = ignore). Given, the mean
                cross-entropy is returned instead of the logits, so a compiled model
                fuses softcap + loss and never keeps the fp32 [B*T, V] logits
                (base_train --fused-loss).
        Returns:
            logits: [B, T, vocab_size], float32 (softcap + loss computed in fp32),
            or the scalar mean loss when `targets` is given.
        """
        T0 = 0 if self.kv_cache is None else self.kv_cache.get_pos()

        x = self.wte(ids)

        if self.kv_cache is None:
            x = self._run_blocks(x, T0)
        else:
            # Decode: the prefill (from position 0) records every anchored norm's reference, and
            # each later step replays them, since its new tokens do not include the anchor.
            with anchor_tape(self.kv_cache.anchor_tape, record=T0 == 0):
                x = self._run_blocks(x, T0)

        # Final norm before the LM head, required by pre-norm transformers
        # to keep residual-stream growth from reaching the unembedding. Always
        # RMS (the head sees a per-token-normalized stream whatever the pre-norm).
        logits = self.lm_head(rmsnorm(x))  # [B, T, Vocab]
        logits = logits.float()  # fp32 for softcap + loss

        softcap = self.config.logit_softcap
        if softcap is not None:
            logits = softcap * torch.tanh(logits / softcap)

        if targets is not None:
            return F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1, reduction="mean"
            )
        return logits

    def _run_blocks(self, x: Tensor, pos_start: int) -> Tensor:
        for i in range(self.config.num_layers):
            x = self.blocks(
                x,
                layer_idx=i,
                norm_factory=self.norm_factory,
                norm_factory_attn=self.norm_factory_attn,
                pe_cache=self.pe_cache,
                pos_start=pos_start,
                kv_cache=self.kv_cache,
            )
        return x

    # --- checkpoint I/O ---
    #
    # Checkpoints live at a canonical path keyed by a short `tag` string
    # (e.g. a preset name like "d12" or a run-specific label). The caller
    # hands in the tag; the layout (`$MODEL_DIR/base_checkpoints/<tag>/`)
    # lives in `checkpoint_dir` and is fixed; override
    # `ANCHOR_NORM_MODEL_DIR` to redirect.

    @staticmethod
    def checkpoint_dir(tag: str) -> str:
        """Canonical checkpoint directory: `$MODEL_DIR/base_checkpoints/<tag>`."""
        return os.path.join(MODEL_DIR, "base_checkpoints", tag)

    @staticmethod
    def _ckpt_paths(ckpt_dir: str, step: int) -> tuple[str, str]:
        stem = f"step_{step:06d}"
        return os.path.join(ckpt_dir, f"{stem}.pt"), os.path.join(ckpt_dir, f"{stem}.json")

    @staticmethod
    def _optim_shard_path(ckpt_dir: str, step: int, rank: int) -> str:
        return os.path.join(ckpt_dir, f"step_{step:06d}_optim_rank{rank:02d}.pt")

    def save(
        self,
        tag: str,
        step: int,
        optimizer_state: dict,
        meta: dict,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        """Write a checkpoint + JSON metadata under `checkpoint_dir(tag)`.

        `meta["model_config"]` is auto-populated from `self.config` if missing,
        so `GPT.load` can rebuild the model without the caller passing the
        config separately.

        Multi-GPU (`world_size > 1`, called on every rank): DistMuonAdamW shards its
        state, so each rank writes its own `step_N_optim_rankRR.pt`; then, after a
        barrier, rank 0 alone writes the model, with no optimizer, and the JSON. The
        `.pt` is renamed into place last, so `latest_step` only ever sees a
        checkpoint whose shards are all on disk.
        """
        ckpt_dir = self.checkpoint_dir(tag)
        os.makedirs(ckpt_dir, exist_ok=True)
        meta = {"model_config": asdict(self.config), **meta}
        pt_path, json_path = self._ckpt_paths(ckpt_dir, step)
        if world_size == 1:
            torch.save(
                {"model": self.state_dict(), "optimizer": optimizer_state},
                pt_path,
            )
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2, default=str)
            return
        shard_path = self._optim_shard_path(ckpt_dir, step, rank)
        torch.save(optimizer_state, shard_path + ".tmp")
        os.replace(shard_path + ".tmp", shard_path)
        dist.barrier()
        if rank == 0:
            meta["world_size"] = world_size
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2, default=str)
            torch.save({"model": self.state_dict(), "optimizer": None}, pt_path + ".tmp")
            os.replace(pt_path + ".tmp", pt_path)
        dist.barrier()

    @classmethod
    def load(
        cls,
        tag: str,
        step: int | None,
        device: torch.device | str,
        rank: int = 0,
    ) -> tuple["GPT", dict, dict]:
        """Rebuild a `GPT` from a checkpoint tag and return `(model, optimizer_state, meta)`.

        `step=None` picks the latest checkpoint for `tag`. The model is placed
        on `device` in bfloat16. Callers set `.eval()` or `.train()` as needed.
        A multi-GPU checkpoint returns `rank`'s optimizer shard (see `save`).
        """
        ckpt_dir = cls.checkpoint_dir(tag)
        if step is None:
            step = cls.latest_step(tag)
            assert step is not None, f"No checkpoints found for tag {tag!r} under {ckpt_dir}"
        pt_path, json_path = cls._ckpt_paths(ckpt_dir, step)
        blob = torch.load(pt_path, map_location=device, weights_only=False)
        with open(json_path, "r", encoding="utf-8") as f:
            # raw_decode tolerates trailing bytes from races where multiple
            # ranks wrote the same path (e.g. an extra `}` tacked on the end).
            meta, _ = json.JSONDecoder().raw_decode(f.read().lstrip())
        valid_cfg = {f.name for f in fields(GPTConfig)}
        raw_cfg = dict(meta["model_config"])
        # Drop any config keys GPTConfig does not have, so checkpoints that carry
        # extra fields still load.
        raw_cfg = {k: v for k, v in raw_cfg.items() if k in valid_cfg}
        # Checkpoints without an `anchor_bound` field predate the bounded default and
        # trained the unbounded form, so they load with anchor_bound=inf (form "clip").
        # Inheriting the tanh A=1 default would change the norm geometry under the
        # trained weights at eval or resume.
        if "anchor_bound" not in raw_cfg:
            raw_cfg["anchor_bound"] = float("inf")
            raw_cfg["anchor_bound_form"] = "clip"
        config = GPTConfig(**raw_cfg)
        with torch.device("meta"):
            model = cls(config)
        model.to_empty(device=device)
        model.load_state_dict(blob["model"], assign=True)
        # Non-persistent buffers (pe_cache cos/sin) aren't in state_dict, so
        # restore them explicitly after to_empty zeroed them.
        model.pe_cache.reset_buffers()
        model.to(torch.bfloat16)
        optimizer_state = blob["optimizer"]
        shard_path = cls._optim_shard_path(ckpt_dir, step, rank)
        if optimizer_state is None and os.path.exists(shard_path):
            optimizer_state = torch.load(shard_path, map_location=device, weights_only=False)
        return model, optimizer_state, meta

    @classmethod
    def latest_step(cls, tag: str) -> int | None:
        """Highest step number present for `tag`, or None if the dir is empty/missing."""
        ckpt_dir = cls.checkpoint_dir(tag)
        if not os.path.isdir(ckpt_dir):
            return None
        steps: list[int] = []
        for name in os.listdir(ckpt_dir):
            if name.startswith("step_") and name.endswith(".pt"):
                try:
                    steps.append(int(name[len("step_"):-len(".pt")]))
                except ValueError:
                    pass
        return max(steps) if steps else None
