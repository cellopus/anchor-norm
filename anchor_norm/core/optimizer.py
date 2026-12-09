# Adapted from nanochat by Andrej Karpathy (MIT license):
#   https://github.com/karpathy/nanochat/blob/master/nanochat/optim.py
#   with contributions from @karpathy and @chrisjmccormick.
"""
Hybrid AdamW/Muon optimizer.

A nice and efficient mixed AdamW/Muon Combined Optimizer.
Usually the embeddings and scalars go into AdamW, and the matrix parameters go into Muon.
Two versions are provided (MuonAdamW, DistMuonAdamW), for single GPU and distributed.

`OptimizerConfig` lives here too because it is part of the optimizer's contract.
`create_optimizer` routes parameters **by role/shape** rather than by hardcoded names,
so any model exposing stacked 2-D matrix weights + a handful of embeddings / heads /
1-D params is handled correctly.

"""

from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch import Tensor


# --- Optimizer config (shared) ---

@dataclass
class OptimizerConfig:
    """Hyperparameters for the hybrid Muon (matrices) + AdamW (everything else)
    optimizer. Defaults are the GPT-pretraining values; `lr_scale` and `wd_scale`
    multiply the learning rates and weight decays.
    """
    lr_scale: float = 1.0
    wd_scale: float = 1.0
    warmup_steps: int = 40
    muon_momentum_warmup_steps: int = 400
    warmdown_ratio: float = 0.65
    final_lr_frac: float = 0.05
    # AdamW group: token embedding (wte.weight)
    embedding_lr: float = 0.2
    embedding_betas: tuple[float, float] = (0.8, 0.995)
    embedding_weight_decay: float = 0.001
    # AdamW group: output head (lm_head.weight)
    unembedding_lr: float = 0.004
    unembedding_betas: tuple[float, float] = (0.8, 0.96)
    unembedding_weight_decay: float = 0.01
    adamw_eps: float = 1e-10
    # Muon matrix group: shared across w_qkv, w_o, w_fc, w_proj (w_gate/w_up when gated).
    # momentum and weight_decay are base values — training loops typically
    # override them per-step via a schedule.
    matrix_lr: float = 0.02
    matrix_momentum: float = 0.9
    matrix_beta2: float = 0.95
    matrix_weight_decay: float = 0.0
    muon_ns_steps: int = 5

    def __post_init__(self):
        self.embedding_lr = self.embedding_lr * self.lr_scale
        self.unembedding_lr = self.unembedding_lr * self.lr_scale
        self.matrix_lr = self.matrix_lr * self.lr_scale
        self.matrix_weight_decay = self.matrix_weight_decay * self.wd_scale
        self.embedding_weight_decay = self.embedding_weight_decay * self.wd_scale
        self.unembedding_weight_decay = self.unembedding_weight_decay * self.wd_scale


# The two step functions below run eagerly (the model itself is compiled in base_train), as in
# every reported run. At the default zero weight decay, this release's AdamW step reproduces the
# reported runs' update bit for bit on CUDA (tests/test_weight_decay.py).


# -----------------------------------------------------------------------------
"""
Good old AdamW optimizer.
https://arxiv.org/abs/1711.05101
"""

def adamw_step(
    p: Tensor,              # (32768, 768) - parameter tensor
    grad: Tensor,           # (32768, 768) - gradient, same shape as p
    exp_avg: Tensor,        # (32768, 768) - first moment, same shape as p
    exp_avg_sq: Tensor,     # (32768, 768) - second moment, same shape as p
    step_t: Tensor,         # () - 0-D CPU tensor, step count
    lr_t: Tensor,           # () - 0-D CPU tensor, learning rate
    beta1_t: Tensor,        # () - 0-D CPU tensor, beta1
    beta2_t: Tensor,        # () - 0-D CPU tensor, beta2
    eps_t: Tensor,          # () - 0-D CPU tensor, epsilon
    wd_t: Tensor,           # () - 0-D CPU tensor, weight decay
) -> None:
    """
    AdamW step: momentum_update -> bias_correction -> weight_decay + param_update.
    The hyperparameters arrive as 0-D CPU tensors.
    """
    # Update running averages (lerp_ is cleaner)
    exp_avg.lerp_(grad, 1 - beta1_t)
    exp_avg_sq.lerp_(grad.square(), 1 - beta2_t)
    # Bias corrections
    bias1 = 1 - beta1_t ** step_t
    bias2 = 1 - beta2_t ** step_t
    # Compute update and apply. The decoupled weight decay is folded into the update in fp32, so decay and
    # step round to p's dtype once, together: applied alone, p.mul_(1 - lr * wd) rounds away in bf16 whenever
    # lr * wd < 2^-9 (a relative change below half a bf16 ulp). With wd = 0 this is the plain update, bit for bit.
    denom = (exp_avg_sq / bias2).sqrt() + eps_t
    step_size = lr_t / bias1
    p.copy_(torch.add(p.float() * (1 - lr_t * wd_t), exp_avg / denom, alpha=-step_size))

# -----------------------------------------------------------------------------
"""
Muon optimizer adapted and simplified from modded-nanogpt.
https://github.com/KellerJordan/modded-nanogpt

Background:
Newton-Schulz iteration to compute the zeroth power / orthogonalization of G. We opt to use a
quintic iteration whose coefficients are selected to maximize the slope at zero. For the purpose
of minimizing steps, it turns out to be empirically effective to keep increasing the slope at
zero even beyond the point where the iteration no longer converges all the way to one everywhere
on the interval. This iteration therefore does not produce UV^T but rather something like US'V^T
where S' is diagonal with S_{ii}' ~ Uniform(0.5, 1.5), which turns out not to hurt model
performance at all relative to UV^T, where USV^T = G is the SVD.

Here, an alternative to Newton-Schulz iteration with potentially better convergence properties:
Polar Express Sign Method for orthogonalization.
https://arxiv.org/pdf/2505.16932
by Noah Amsel, David Persson, Christopher Musco, Robert M. Gower.

NorMuon variance reduction: per-neuron/column adaptive learning rate that normalizes
update scales after orthogonalization (Muon's output has non-uniform scales across neurons).
https://arxiv.org/pdf/2510.05491

Some of the changes in nanochat implementation:
- Uses a simpler, more general approach to parameter grouping and stacking
- Runs the momentum -> polar_express -> variance_reduction -> update step as one function
- Makes no assumptions about model architecture (e.g. that attention weights are fused into QKVO format)
"""

# Coefficients for Polar Express (computed for num_iters=5, safety_factor=2e-2, cushion=2)
# From https://arxiv.org/pdf/2505.16932
polar_express_coeffs = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
]

def muon_step(
    stacked_grads: Tensor,          # (12, 768, 3072) - stacked gradients
    stacked_params: Tensor,         # (12, 768, 3072) - stacked parameters
    momentum_buffer: Tensor,        # (12, 768, 3072) - first moment buffer
    second_momentum_buffer: Tensor, # (12, 768, 1) or (12, 1, 3072) - factored second moment
    momentum_t: Tensor,             # () - 0-D CPU tensor, momentum coefficient
    lr_t: Tensor,                   # () - 0-D CPU tensor, learning rate
    wd_t: Tensor,                   # () - 0-D CPU tensor, weight decay
    beta2_t: Tensor,                # () - 0-D CPU tensor, beta2 for second moment
    ns_steps: int,                  # 5 - number of Newton-Schulz/Polar Express iterations
    red_dim: int,                   # -1 or -2 - reduction dimension for variance
) -> None:
    """
    Muon step: momentum -> polar_express -> variance_reduction -> cautious_update.
    Some of the constants arrive as 0-D CPU tensors.
    """

    # Nesterov momentum
    momentum = momentum_t.to(stacked_grads.dtype)
    momentum_buffer.lerp_(stacked_grads, 1 - momentum)
    g = stacked_grads.lerp_(momentum_buffer, momentum)

    # Polar express
    # Cast to bf16 for speed (fp16 would be unstable here due to its limited exponent range)
    X = g.bfloat16() 
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.01 + 1e-6)
    if g.size(-2) > g.size(-1): # Tall matrix
        for a, b, c in polar_express_coeffs[:ns_steps]:
            A = X.mT @ X
            B = b * A + c * (A @ A)
            X = a * X + X @ B
    else: # Wide matrix (original math)
        for a, b, c in polar_express_coeffs[:ns_steps]:
            A = X @ X.mT
            B = b * A + c * (A @ A)
            X = a * X + B @ X
    g = X

    # Variance reduction
    beta2 = beta2_t.to(g.dtype)
    v_mean = g.float().square().mean(dim=red_dim, keepdim=True)
    red_dim_size = g.size(red_dim)
    v_norm_sq = v_mean.sum(dim=(-2, -1), keepdim=True) * red_dim_size
    v_norm = v_norm_sq.sqrt()
    second_momentum_buffer.lerp_(v_mean.to(dtype=second_momentum_buffer.dtype), 1 - beta2)
    step_size = second_momentum_buffer.clamp_min(1e-10).rsqrt()
    scaled_sq_sum = (v_mean * red_dim_size) * step_size.float().square()
    v_norm_new = scaled_sq_sum.sum(dim=(-2, -1), keepdim=True).sqrt()
    final_scale = step_size * (v_norm / v_norm_new.clamp_min(1e-10))
    g = g * final_scale.to(g.dtype)

    # Cautious weight decay + parameter update
    lr = lr_t.to(g.dtype)
    wd = wd_t.to(g.dtype)
    mask = (g * stacked_params) >= 0
    stacked_params.sub_(lr * g + lr * wd * stacked_params * mask)

# -----------------------------------------------------------------------------
# Single GPU version of the MuonAdamW optimizer.
# Used mostly for reference, debugging and testing.

class MuonAdamW(torch.optim.Optimizer):
    """
    Combined optimizer: Muon for 2D matrix params, AdamW for others, single GPU version.

    AdamW - standard AdamW step with decoupled weight decay.

    Muon - MomentUm Orthogonalized by Newton-schulz
    https://kellerjordan.github.io/posts/muon/

    Muon internally runs standard SGD-momentum, and then performs an orthogonalization post-
    processing step, in which each 2D parameter's update is replaced with the nearest orthogonal
    matrix. To efficiently orthogonalize each update, we use a Newton-Schulz iteration, which has
    the advantage that it can be stably run in bfloat16 on the GPU.

    Some warnings:
    - The Muon optimizer should not be used for the embedding layer, the final fully connected layer,
    or any {0,1}-D parameters; those should all be optimized by a standard method (e.g., AdamW).
    - To use it with 4D convolutional filters, it works well to just flatten their last 3 dimensions.

    Arguments:
        param_groups: List of dicts, each containing:
            - 'params': List of parameters
            - 'kind': 'adamw' or 'muon'
            - For AdamW groups: 'lr', 'betas', 'eps', 'weight_decay'
            - For Muon groups: 'lr', 'momentum', 'ns_steps', 'beta2', 'weight_decay'
    """
    def __init__(self, param_groups: list[dict]):
        super().__init__(param_groups, defaults={})
        # hyperparameters as 0-D CPU tensors, the form the step functions take
        # AdamW tensors
        self._adamw_step_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_lr_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_beta1_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_beta2_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_eps_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_wd_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        # Muon tensors
        self._muon_momentum_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_lr_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_wd_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_beta2_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")

    def _step_adamw(self, group: dict) -> None:
        """
        AdamW update for each param in the group individually.
        Lazy init the state, fill in all 0-D tensors, call the step function.
        """
        for p in group['params']:
            if p.grad is None:
                continue
            grad = p.grad
            state = self.state[p]

            # State init
            if not state:
                state['step'] = 0
                state['exp_avg'] = torch.zeros_like(p)
                state['exp_avg_sq'] = torch.zeros_like(p)
            exp_avg = state['exp_avg']
            exp_avg_sq = state['exp_avg_sq']
            state['step'] += 1

            # Fill 0-D tensors with current values
            self._adamw_step_t.fill_(state['step'])
            self._adamw_lr_t.fill_(group['lr'])
            self._adamw_beta1_t.fill_(group['betas'][0])
            self._adamw_beta2_t.fill_(group['betas'][1])
            self._adamw_eps_t.fill_(group['eps'])
            self._adamw_wd_t.fill_(group['weight_decay'])

            # Update: momentum -> bias_correction -> weight_decay + param_update
            adamw_step(
                p, grad, exp_avg, exp_avg_sq,
                self._adamw_step_t, self._adamw_lr_t, self._adamw_beta1_t,
                self._adamw_beta2_t, self._adamw_eps_t, self._adamw_wd_t,
            )

    def _step_muon(self, group: dict) -> None:
        """
        Muon update for all params in the group (stacked for efficiency).
        Lazy init the state, fill in all 0-D tensors, call the step function.

        If `num_splits > 1`, the last dim of each param is treated as a
        concatenation of `num_splits` equal-sized blocks (e.g. fused QKV
        is `(L, D, 3*D)` with num_splits=3). The blocks are reshaped to a
        new leading split axis so Polar Express orthogonalizes each block
        independently.
        """
        params: list[Tensor] = group['params']
        if not params:
            return

        # Get or create group-level buffers (stored in first param's state for convenience)
        p = params[0]
        state = self.state[p]
        num_params = len(params)
        orig_shape, device, dtype = p.shape, p.device, p.dtype

        # Effective per-matrix shape after (optional) split reshape.
        num_splits = group.get("num_splits", 1)
        if num_splits > 1:
            assert orig_shape[-1] % num_splits == 0, (
                f"num_splits={num_splits} does not divide last dim {orig_shape[-1]}"
            )
            d_out = orig_shape[-1] // num_splits
            eff_shape = (*orig_shape[:-2], num_splits, orig_shape[-2], d_out)
        else:
            eff_shape = orig_shape

        # Momentum for every individual parameter (sized on effective shape)
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros(num_params, *eff_shape, dtype=dtype, device=device)
        momentum_buffer = state["momentum_buffer"]

        # Second momentum buffer is factored, either per-row or per-column.
        # Use all leading dims of `eff_shape` (not just num_params) so stacked-per-layer
        # params with p.shape == (L, D, Dout) get per-layer second moments too.
        if "second_momentum_buffer" not in state:
            if eff_shape[-2] >= eff_shape[-1]:
                state_shape = (num_params, *eff_shape[:-1], 1)
            else:
                state_shape = (num_params, *eff_shape[:-2], 1, eff_shape[-1])
            state["second_momentum_buffer"] = torch.zeros(state_shape, dtype=dtype, device=device)
        second_momentum_buffer = state["second_momentum_buffer"]
        red_dim = -1 if eff_shape[-2] >= eff_shape[-1] else -2

        # Stack grads and params (NOTE: this assumes all params have the same shape)
        stacked_grads = torch.stack([p.grad for p in params])
        stacked_params = torch.stack(params)

        # Reshape fused-block last dim into a separate leading split axis.
        # (K, *leading, D_in, ns*D_out) -> (K, *leading, ns, D_in, D_out)
        if num_splits > 1:
            view_shape = stacked_grads.shape[:-1] + (num_splits, eff_shape[-1])
            stacked_grads = stacked_grads.view(*view_shape).transpose(-2, -3).contiguous()
            stacked_params = stacked_params.view(*view_shape).transpose(-2, -3).contiguous()

        # Fill all the 0-D tensors with current values
        self._muon_momentum_t.fill_(group["momentum"])
        self._muon_beta2_t.fill_(group["beta2"] if group["beta2"] is not None else 0.0)
        self._muon_lr_t.fill_(group["lr"] * max(1.0, eff_shape[-2] / eff_shape[-1])**0.5)
        self._muon_wd_t.fill_(group["weight_decay"])

        # One step function: momentum -> polar_express -> variance_reduction -> update
        muon_step(
            stacked_grads,
            stacked_params,
            momentum_buffer,
            second_momentum_buffer,
            self._muon_momentum_t,
            self._muon_lr_t,
            self._muon_wd_t,
            self._muon_beta2_t,
            group["ns_steps"],
            red_dim,
        )

        # Undo the split reshape before copying back.
        # (K, *leading, ns, D_in, D_out) -> (K, *leading, D_in, ns*D_out)
        if num_splits > 1:
            stacked_params = (
                stacked_params.transpose(-2, -3).contiguous()
                .view(num_params, *orig_shape)
            )

        # Copy back to original params
        torch._foreach_copy_(params, list(stacked_params.unbind(0)))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            if group['kind'] == 'adamw':
                self._step_adamw(group)
            elif group['kind'] == 'muon':
                self._step_muon(group)
            else:
                raise ValueError(f"Unknown optimizer kind: {group['kind']}")

# -----------------------------------------------------------------------------
# Distributed version of the MuonAdamW optimizer.
# Used for training on multiple GPUs.

class DistMuonAdamW(torch.optim.Optimizer):
    """
    Combined distributed optimizer: Muon for 2D matrix params, AdamW for others.

    See MuonAdamW for the algorithmic details of each optimizer. This class adds
    distributed communication to enable multi-GPU training without PyTorch DDP.

    Design Goals:
    - Overlap communication with computation (async ops)
    - Minimize memory by sharding optimizer states across ranks (ZeRO-2 style)
    - Batch small tensors into single comm ops where possible

    Communication Pattern (3-phase async):
    We use a 3-phase structure to maximize overlap between communication and compute:

        Phase 1: Launch all async reduce ops
            - Kick off all reduce_scatter/all_reduce operations
            - Don't wait - let them run in background while we continue

        Phase 2: Wait for reduces, compute updates, launch gathers
            - For each group: wait for its reduce, compute the update, launch gather
            - By processing groups in order, earlier gathers run while later computes happen

        Phase 3: Wait for gathers, copy back
            - Wait for all gathers to complete
            - Copy updated params back to original tensors (Muon only)

    AdamW Communication (ZeRO-2 style):
    - Small params (<1024 elements): all_reduce gradients, update full param on each rank.
      Optimizer state is replicated but these params are tiny (scalars, biases).
    - Large params: reduce_scatter gradients so each rank gets 1/N of the grad, update
      only that slice, then all_gather the updated slices. Optimizer state (exp_avg,
      exp_avg_sq) is sharded - each rank only stores state for its slice.
      Requires param.shape[0] divisible by world_size.

    Muon Communication (stacked + chunked):
    - All params in a Muon group must have the same shape (caller's responsibility).
    - Stack all K params into a single (K, *shape) tensor for efficient comm.
    - Divide K params across N ranks: each rank "owns" ceil(K/N) params.
    - reduce_scatter the stacked grads so each rank gets its chunk.
    - Each rank computes Muon update only for params it owns.
    - all_gather the updated params back to all ranks.
    - Optimizer state (momentum_buffer, second_momentum_buffer) is sharded by chunk.
    - Padding: if K doesn't divide evenly, we zero-pad to (ceil(K/N) * N) for comm,
      then ignore the padding when copying back.

    Buffer Reuse:
    - For Muon, we allocate stacked_grads for reduce_scatter input, then reuse the
      same buffer as the output for all_gather (stacked_params). This saves memory
      since we don't need both buffers simultaneously.

    Arguments:
        param_groups: List of dicts, each containing:
            - 'params': List of parameters
            - 'kind': 'adamw' or 'muon'
            - For AdamW groups: 'lr', 'betas', 'eps', 'weight_decay'
            - For Muon groups: 'lr', 'momentum', 'ns_steps', 'beta2', 'weight_decay'
    """
    def __init__(self, param_groups: list[dict]):
        super().__init__(param_groups, defaults={})
        # hyperparameters as 0-D CPU tensors, the form the step functions take
        self._adamw_step_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_lr_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_beta1_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_beta2_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_eps_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_wd_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_momentum_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_lr_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_wd_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_beta2_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")

    def _reduce_adamw(self, group: dict, world_size: int) -> dict:
        """Launch async reduce ops for AdamW group. Returns info dict with per-param infos."""
        param_infos = {}
        for p in group['params']:
            grad = p.grad
            if p.numel() < 1024 or grad.shape[0] % world_size != 0:
                # all_reduce + full-tensor update on every rank (no scatter/gather)
                # for (a) small params, and (b) params whose leading dim cannot be
                # evenly sharded across ranks (e.g. shape[0] == 1). The optimizer-state
                # sharding is just a memory optimization, so replicating these tensors is
                # correct; only large, evenly-divisible params are scattered.
                future = dist.all_reduce(grad, op=dist.ReduceOp.AVG, async_op=True).get_future()
                param_infos[p] = dict(future=future, grad_slice=grad, is_small=True)
            else:
                # Large, evenly-shardable params: reduce_scatter
                rank_size = grad.shape[0] // world_size
                grad_slice = torch.empty_like(grad[:rank_size])
                future = dist.reduce_scatter_tensor(grad_slice, grad, op=dist.ReduceOp.AVG, async_op=True).get_future()
                param_infos[p] = dict(future=future, grad_slice=grad_slice, is_small=False)
        return dict(param_infos=param_infos)

    def _reduce_muon(self, group: dict, world_size: int) -> dict:
        """Launch async reduce op for Muon group. Returns info dict.

        Two shapes are supported inside a Muon group:
          (a) Canonical: `params` is a list of K equal-shape 2D tensors, chunked
              across ranks along the list axis (K → chunk_size per rank).
          (b) Stacked: `params == [one N-D Parameter]` with `p.shape == (L, D, Dout)`;
              the stacked leading dim L is the effective K and is chunked across ranks.
              This preserves the project's stacked-weight-tensor design.
        """
        params = group['params']
        stacked_param = (len(params) == 1 and params[0].ndim > 2)

        if stacked_param:
            p = params[0]
            K = p.shape[0]
            inner_shape = p.shape[1:]
        else:
            p = params[0]
            K = len(params)
            inner_shape = p.shape
        device, dtype = p.device, p.dtype

        chunk_size = (K + world_size - 1) // world_size
        padded_K = chunk_size * world_size

        # Pack all K matrices into a contiguous (padded_K, *inner_shape) buffer
        stacked_grads = torch.empty(padded_K, *inner_shape, dtype=dtype, device=device)
        if stacked_param:
            stacked_grads[:K].copy_(p.grad)
        else:
            stacked_grads[:K].copy_(torch.stack([pp.grad for pp in params]))
        if K < padded_K:
            stacked_grads[K:].zero_()

        # Reduce_scatter to get this rank's chunk
        grad_chunk = torch.empty(chunk_size, *inner_shape, dtype=dtype, device=device)
        future = dist.reduce_scatter_tensor(grad_chunk, stacked_grads, op=dist.ReduceOp.AVG, async_op=True).get_future()

        return dict(
            future=future, grad_chunk=grad_chunk, stacked_grads=stacked_grads,
            chunk_size=chunk_size, K=K, inner_shape=inner_shape,
            stacked_param=stacked_param,
        )

    def _compute_adamw(self, group: dict, info: dict, gather_list: list, rank: int, world_size: int) -> None:
        """Wait for reduce, compute AdamW updates, launch gathers for large params."""
        param_infos = info['param_infos']
        for p in group['params']:
            pinfo = param_infos[p]
            pinfo['future'].wait()
            grad_slice = pinfo['grad_slice']
            state = self.state[p]

            # For small params, operate on full param; for large, operate on slice
            if pinfo['is_small']:
                p_slice = p
            else:
                rank_size = p.shape[0] // world_size
                p_slice = p[rank * rank_size:(rank + 1) * rank_size]

            # State init
            if not state:
                state['step'] = 0
                state['exp_avg'] = torch.zeros_like(p_slice)
                state['exp_avg_sq'] = torch.zeros_like(p_slice)
            state['step'] += 1

            # Fill 0-D tensors and run the step function
            self._adamw_step_t.fill_(state['step'])
            self._adamw_lr_t.fill_(group['lr'])
            self._adamw_beta1_t.fill_(group['betas'][0])
            self._adamw_beta2_t.fill_(group['betas'][1])
            self._adamw_eps_t.fill_(group['eps'])
            self._adamw_wd_t.fill_(group['weight_decay'])
            adamw_step(
                p_slice, grad_slice, state['exp_avg'], state['exp_avg_sq'],
                self._adamw_step_t, self._adamw_lr_t, self._adamw_beta1_t,
                self._adamw_beta2_t, self._adamw_eps_t, self._adamw_wd_t,
            )

            # Large params need all_gather
            if not pinfo['is_small']:
                future = dist.all_gather_into_tensor(p, p_slice, async_op=True).get_future()
                gather_list.append(dict(future=future, params=None))

    def _compute_muon(self, group: dict, info: dict, gather_list: list, rank: int) -> None:
        """Wait for reduce, compute Muon updates, launch gather.

        If `num_splits > 1`, the inner matrix last dim is treated as a
        concatenation of `num_splits` equal-sized blocks (e.g. fused QKV).
        The blocks are reshaped into a separate leading split axis before
        the step function so Polar Express orthogonalizes each block independently.
        """
        info['future'].wait()
        params = group['params']
        chunk_size = info['chunk_size']
        grad_chunk = info['grad_chunk']
        K = info['K']
        inner_shape = info['inner_shape']
        stacked_param = info['stacked_param']
        p = params[0]  # state is keyed on the first param either way
        device, dtype = p.device, p.dtype

        # How many matrices does this rank own?
        start_idx = rank * chunk_size
        num_owned = min(chunk_size, max(0, K - start_idx))

        # Effective per-matrix shape after (optional) split reshape.
        num_splits = group.get("num_splits", 1)
        if num_splits > 1:
            assert inner_shape[-1] % num_splits == 0, (
                f"num_splits={num_splits} does not divide last dim {inner_shape[-1]}"
            )
            d_out = inner_shape[-1] // num_splits
            eff_inner = (*inner_shape[:-2], num_splits, inner_shape[-2], d_out)
        else:
            eff_inner = inner_shape

        # Get or create group-level state (sharded: only our chunk's state lives here)
        state = self.state[p]
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros(chunk_size, *eff_inner, dtype=dtype, device=device)
        if "second_momentum_buffer" not in state:
            if eff_inner[-2] >= eff_inner[-1]:
                state_shape = (chunk_size, *eff_inner[:-1], 1)
            else:
                state_shape = (chunk_size, *eff_inner[:-2], 1, eff_inner[-1])
            state["second_momentum_buffer"] = torch.zeros(state_shape, dtype=dtype, device=device)
        red_dim = -1 if eff_inner[-2] >= eff_inner[-1] else -2

        # Build output buffer for all_gather (shape stays at original inner_shape
        # so all_gather concatenates cleanly across ranks).
        updated_params = torch.empty(chunk_size, *inner_shape, dtype=dtype, device=device)

        if num_owned > 0:
            if stacked_param:
                # Slice directly out of the stacked Parameter; clone to a contiguous
                # owned buffer so the step function's in-place update doesn't touch
                # the original tensor until we copy back.
                stacked_owned = p.data[start_idx:start_idx + num_owned].clone()
            else:
                owned_params = [params[start_idx + i] for i in range(num_owned)]
                stacked_owned = torch.stack(owned_params)

            # Reshape fused-block last dim into a leading split axis.
            # (num_owned, *leading, D_in, ns*D_out) -> (num_owned, *leading, ns, D_in, D_out)
            grad_slice = grad_chunk[:num_owned]
            if num_splits > 1:
                view_shape = grad_slice.shape[:-1] + (num_splits, d_out)
                grad_slice = grad_slice.view(*view_shape).transpose(-2, -3).contiguous()
                stacked_owned = stacked_owned.view(*view_shape).transpose(-2, -3).contiguous()

            # Fill 0-D tensors and run the step function
            self._muon_momentum_t.fill_(group["momentum"])
            self._muon_beta2_t.fill_(group["beta2"])
            self._muon_lr_t.fill_(group["lr"] * max(1.0, eff_inner[-2] / eff_inner[-1])**0.5)
            self._muon_wd_t.fill_(group["weight_decay"])
            muon_step(
                grad_slice, stacked_owned,
                state["momentum_buffer"][:num_owned], state["second_momentum_buffer"][:num_owned],
                self._muon_momentum_t, self._muon_lr_t, self._muon_wd_t, self._muon_beta2_t,
                group["ns_steps"], red_dim,
            )

            # Undo the split reshape before landing in updated_params (which is
            # pre-allocated at the original inner_shape for all_gather).
            if num_splits > 1:
                stacked_owned = (
                    stacked_owned.transpose(-2, -3).contiguous()
                    .view(num_owned, *inner_shape)
                )
            updated_params[:num_owned].copy_(stacked_owned)

        if num_owned < chunk_size:
            updated_params[num_owned:].zero_()

        # Reuse stacked_grads buffer for all_gather output
        stacked_params = info["stacked_grads"]
        future = dist.all_gather_into_tensor(stacked_params, updated_params, async_op=True).get_future()
        gather_list.append(dict(
            future=future, stacked_params=stacked_params, params=params,
            K=K, stacked_param=stacked_param,
        ))

    def _finish_gathers(self, gather_list: list) -> None:
        """Wait for all gathers and copy Muon params back."""
        for info in gather_list:
            info["future"].wait()
            if info["params"] is None:
                continue  # AdamW all_gather: target is already the param itself
            if info.get("stacked_param"):
                # Stacked-weight Muon: single Parameter, copy first K matrices in-place
                params = info["params"]
                K = info["K"]
                params[0].data.copy_(info["stacked_params"][:K])
            else:
                # Canonical Muon: list of K separate params
                params = info["params"]
                torch._foreach_copy_(params, list(info["stacked_params"][:len(params)].unbind(0)))

    @torch.no_grad()
    def step(self):
        rank = dist.get_rank()
        world_size = dist.get_world_size()

        # Phase 1: launch all async reduce ops
        reduce_infos: list[dict] = []
        for group in self.param_groups:
            if group['kind'] == 'adamw':
                reduce_infos.append(self._reduce_adamw(group, world_size))
            elif group['kind'] == 'muon':
                reduce_infos.append(self._reduce_muon(group, world_size))
            else:
                raise ValueError(f"Unknown optimizer kind: {group['kind']}")

        # Phase 2: wait for reduces, compute updates, launch gathers
        gather_list: list[dict] = []
        for group, info in zip(self.param_groups, reduce_infos):
            if group['kind'] == 'adamw':
                self._compute_adamw(group, info, gather_list, rank, world_size)
            elif group['kind'] == 'muon':
                self._compute_muon(group, info, gather_list, rank)
            else:
                raise ValueError(f"Unknown optimizer kind: {group['kind']}")

        # Phase 3: wait for gathers, copy back
        self._finish_gathers(gather_list)


# -----------------------------------------------------------------------------
# create_optimizer — generalized hybrid Muon+AdamW builder (role/shape routed)


# Canonical parameter roles. Each role pins a param to exactly one optimizer
# group with the right hyperparameters:
#   "matrix"      — a 2-D weight matrix (or stacked `[L, d_in, d_out]`) → Muon.
#   "matrix_qkv"  — a fused-QKV matrix (`[L, D, 3*D]`) → Muon with num_splits=3,
#                   so Polar Express orthogonalizes Q/K/V blocks independently.
#   "embedding"   — the token embedding, and 1-D params that ride the embedding-style
#                   AdamW group.
#   "head"        — the output projection (lm_head) → AdamW @ unembed lr.
#   "adamw_nodecay" — learned scales and gains (the learned scalar c_log, the head-wise
#                   scale lam) → AdamW, wd=0.
_VALID_ROLES = frozenset({"matrix", "matrix_qkv", "embedding", "head", "adamw_nodecay"})


def _default_param_roles(model) -> dict[int, str]:
    """Shape/role fallback when a model does not declare `optimizer_param_roles`.

    Pure shape-based routing:
      - `ndim >= 2` weights → Muon ("matrix"). (A model with a fused-QKV matrix
        should declare it explicitly to get num_splits=3; the generic fallback
        treats it as a plain matrix.)
      - everything else (1-D / scalars / 0-D) → AdamW "embedding" group.

    Heads/embeddings are indistinguishable by shape alone (both are 2-D), so the
    fallback lumps them with the matrices; models wanting the embedding/head LR
    split must implement `optimizer_param_roles`. `GPT` does.
    """
    roles: dict[int, str] = {}
    for p in model.parameters():
        if not p.requires_grad:
            continue
        roles[id(p)] = "matrix" if p.ndim >= 2 else "embedding"
    return roles


def create_optimizer(
    model,
    cfg: OptimizerConfig,
    distributed: bool = False,
) -> torch.optim.Optimizer:
    """Build a hybrid Muon + AdamW optimizer, routing every parameter by role/shape.

    Routing is driven by `model.optimizer_param_roles()` (a dict keyed by
    `id(param)` → role string in `_VALID_ROLES`) when the model provides it, else
    a pure shape-based fallback (`_default_param_roles`). The optimizer itself never
    references `wte` / `lm_head` by name. Each role maps onto exactly one group:

      - "matrix" / "matrix_qkv"  → Muon @ matrix_lr (qkv uses num_splits=3)
      - "embedding"              → AdamW @ embedding_lr
      - "head"                   → AdamW @ unembedding_lr
      - "adamw_nodecay"          → AdamW @ embedding_lr, weight_decay=0

    Each stacked matrix weight becomes its own Muon group (one nn.Parameter of
    shape `(num_layers, d_in, d_out)`); keeping each in its own group avoids
    mixing heterogeneous shapes inside a single group.

    **Assertion:** every trainable parameter lands in exactly one group, and the
    union of all groups equals the model's trainable parameter set (no param is
    dropped or double-counted). This is the safety net for the generalized
    routing — if a new param is added to a model without a declared role, the
    build fails loudly rather than silently leaving it un-optimized.
    """
    if hasattr(model, "optimizer_param_roles"):
        roles = model.optimizer_param_roles()
    else:
        roles = _default_param_roles(model)

    # Validate roles up front.
    for r in roles.values():
        assert r in _VALID_ROLES, f"unknown optimizer role {r!r}; valid: {sorted(_VALID_ROLES)}"

    # Build an id → param map of every trainable parameter, and verify the role
    # map covers it exactly (every param routed once, no stray ids).
    trainable = {id(p): p for p in model.parameters() if p.requires_grad}
    missing = set(trainable) - set(roles)
    assert not missing, (
        f"{len(missing)} trainable parameter(s) have no optimizer role — every "
        f"parameter must be routed exactly once (shapes: "
        f"{[tuple(trainable[i].shape) for i in missing]})"
    )
    stray = set(roles) - set(trainable)
    assert not stray, (
        f"optimizer_param_roles references {len(stray)} param id(s) that are not "
        f"trainable parameters of the model"
    )

    def _adamw(param, scaled_lr, betas, weight_decay):
        return dict(
            params=[param], kind="adamw",
            lr=scaled_lr, initial_lr=scaled_lr,
            betas=betas, eps=cfg.adamw_eps, weight_decay=weight_decay,
        )

    def _muon(param, num_splits: int = 1):
        return dict(
            params=[param], kind="muon",
            lr=cfg.matrix_lr, initial_lr=cfg.matrix_lr,
            momentum=cfg.matrix_momentum, ns_steps=cfg.muon_ns_steps,
            beta2=cfg.matrix_beta2, weight_decay=cfg.matrix_weight_decay,
            num_splits=num_splits,
        )

    groups: list[dict] = []
    for pid, p in trainable.items():
        role = roles[pid]
        if role == "matrix":
            groups.append(_muon(p))
        elif role == "matrix_qkv":
            groups.append(_muon(p, num_splits=3))
        elif role == "embedding":
            groups.append(_adamw(p, cfg.embedding_lr, cfg.embedding_betas, cfg.embedding_weight_decay))
        elif role == "head":
            groups.append(_adamw(p, cfg.unembedding_lr, cfg.unembedding_betas, cfg.unembedding_weight_decay))
        elif role == "adamw_nodecay":
            groups.append(_adamw(p, cfg.embedding_lr, cfg.embedding_betas, 0.0))

    # Final count check: one group per param, total params reconciled.
    routed = sum(len(g["params"]) for g in groups)
    assert routed == len(trainable), (
        f"routed {routed} params into groups but model has {len(trainable)} trainable"
    )

    cls = DistMuonAdamW if distributed else MuonAdamW
    return cls(groups)
