"""Long-context and streaming robustness of RMSNorm vs AnchorNorm checkpoints. Eval only.

An anchored pre-norm removes the magnitude sink (RMSNorm's BOS residual RMS is ~1900, the
unbounded model's ~30). Does that break what the functional attention-mass sink is for? Paired
probes on saved checkpoints (`--eval`, any subset):

  length   (a) BPB / PPL vs context length L (2048/4096/8192) on one long sequence: the slope
               of the degradation (both models trained at 2048).
  stream   (b) StreamingLLM sliding-window PPL, with and without sink retention. The main
               measure is the no-sink minus with-sink gap: is AnchorNorm less sink-dependent?
  sinkmass (c) per-layer sink_mass[ℓ] = attention probability mass on position 0: does the
               functional sink survive in an anchored model although the magnitude sink is gone?
  denom    (d) denominator probes (not run by default): is the position-0 sink a
               softmax-denominator valve? See `eval_denominator`.

Either outcome is informative: a clean split between the magnitude sink and the functional
one, or a measured length / streaming cost.

  usage:
    uv run python -m scripts.streaming_eval --model-tags an-r20d-van-d12-s42,an-r20d-a1t-d12-s42
    uv run python -m scripts.streaming_eval --eval stream --window 1024 --sink 4

The default tags are the d12 RMSNorm / AnchorNorm pair (the tags keep their original short
names: van = RMSNorm, a1t = AnchorNorm). The JSON goes to `$MODEL_DIR/rp13_eval/` unless
`--out` names a path; the default directory keeps its original name.

Implementation notes (applied identically to every model, so the comparison stays paired):
  - (b) realizes StreamingLLM's cache-relative RoPE exactly by laying the window out
    contiguously [sink ++ recent] and running a standard causal forward (positions 0..W-1,
    within the training length, so no RoPE extrapolation). This is the independent-window
    form: each query's window is recomputed rather than decoded with a stateful KV cache, so
    the anchor scalar rms(x_0) is read from window slot 0, which holds BOS under sink
    retention and an arbitrary recent token without it (the stress case).
  - (b) stateful decode: `anchor_constants` records c² at every pre-norm call site and
    `pinned_anchor` replays them. Position 0 attends only to itself and g_0 = 1, so its
    residual trajectory, and with it every c², is a model constant: a one-token forward on
    <|bos|> gives them exactly (`--pin-source token`); by default they are recorded from the
    stream's opening windows (`--pin-source prefill`). This adds a `no_sink_pinned` column:
    BOS's KV evicted, nothing attending to it, and the anchor reference still correct, because
    it never lived in the KV cache. `with_sink_pinned` is the check: replaying the constants
    where slot 0 already holds BOS must change nothing. `--no-pin` skips these columns.
  - (c) recomputes softmax(qk), which SDPA fuses away; tests/test_streaming_harness.py checks
    the recompute against SDPA.
"""

from __future__ import annotations

import argparse
import json
import math
import os

import torch
import torch.nn.functional as F

from anchor_norm.core.norms import _EPS


# --------------------------------------------------------------------------------------
# long-context stream construction (one <|bos|> at position 0; internal bos stripped)

def build_stream(tokenizer, dataset_cls, n_tokens: int, *, split: str = "val") -> list[int]:
    """A single long token stream: concatenate val docs, keeping one bos at position 0
    (each later doc's leading bos is stripped), so one anchor governs the whole context,
    as in training. Concatenation is a worst case for a single anchor, and the stream is
    always long enough."""
    bos = tokenizer.get_bos_token_id()
    stream: list[int] = []
    for doc in dataset_cls(tokenizer, split):       # each doc = [bos, t1, t2, ...]
        stream.extend(doc if not stream else (doc[1:] if doc and doc[0] == bos else doc))
        if len(stream) >= n_tokens:
            break
    return stream[:n_tokens]


def ensure_rope(model, length: int) -> None:
    """Enlarge the RoPE cache to cover `length` (built at seq_len*2 = 4096 by default)."""
    from anchor_norm.gpt.blocks import RoPECache
    if model.pe_cache.max_seq_len >= length:
        return
    dev = next(model.parameters()).device
    cap = 1 << (length - 1).bit_length()            # next power of two ≥ length
    model.pe_cache = RoPECache(model.config.dim_rope, cap, model.config.base_rope).to(dev)
    model.pe_cache.reset_buffers()


# --------------------------------------------------------------------------------------
# (a) length extrapolation — BPB / PPL vs context length

@torch.no_grad()
def eval_length(model, stream: torch.Tensor, token_bytes, lengths: list[int]) -> dict:
    """Per-length BPB + PPL on a single long sequence (one anchor at pos 0). Read the slope
    of the degradation, not an absolute long-context capability (both models trained at 2048)."""
    dev = next(model.parameters()).device
    out = {}
    for L in lengths:
        if stream.numel() < L + 1:
            continue
        ensure_rope(model, L)
        x = stream[:L].view(1, L).to(dev)
        y = stream[1:L + 1].view(1, L).to(dev)
        logits = model(x).float()                                   # [1, L, V]
        nll = F.cross_entropy(logits.view(L, -1), y.view(L), reduction="none")
        nb = token_bytes[y.view(L)] if token_bytes is not None else torch.ones(L, device=dev)
        mask = nb > 0                                               # exclude bos (0 bytes)
        nats = (nll * mask).sum().item()
        ntok = int(mask.sum().item())
        nbytes = int(nb[mask].sum().item()) if token_bytes is not None else ntok
        out[L] = {
            "ppl": math.exp(nats / ntok) if ntok else float("inf"),
            "bpb": nats / (math.log(2) * nbytes) if (token_bytes is not None and nbytes) else None,
            "tokens": ntok,
        }
    return out


# --------------------------------------------------------------------------------------
# the stateful decode: the anchor as an exported model constant
#
# Under causal attention position 0 attends only to itself, and AnchorNorm has g_0 = 1
# there (it reduces to RMSNorm at the anchor), so x_0's residual trajectory is a function
# of the anchor embedding and the weights alone. The reference c² at every block input is
# therefore a model constant — L' floats (one per pre-norm call site), computable by a
# single one-token forward and reusable forever.
#
# `anchor_constants` records them in invocation order; `pinned_anchor` replays them, so the
# windowed forward divides by the true stream-start anchor no matter what the window holds.
# That is what a stateful streaming decode does, and it is what makes the `no_sink_pinned`
# column below meaningful: BOS's KV is evicted (nothing attends to it) while the amplitude
# reference survives, because the reference never lived in the KV cache in the first place.

class _AnchorTape:
    """Ordered record/replay of the per-call-site reference mean-sq."""

    def __init__(self):
        self.values: list[torch.Tensor] = []
        self.cursor = 0

    def rewind(self) -> None:
        self.cursor = 0

    def next(self) -> torch.Tensor:
        v = self.values[self.cursor % len(self.values)]
        self.cursor += 1
        return v


def _pre_norm_factories(model) -> list:
    """The distinct NormFactory objects whose `pre_norm` a block forward calls."""
    fs = [model.norm_factory]
    if getattr(model, "norm_factory_attn", None) is not None and model.norm_factory_attn is not fs[0]:
        fs.append(model.norm_factory_attn)
    return fs


@torch.no_grad()
def anchor_constants(model, ids: torch.Tensor) -> _AnchorTape:
    """Record c² at every pre-norm call site from one forward on `ids` (`[B, T]`, BOS first).

    Two calibration sources, both exact in exact arithmetic:

      ``[[bos]]``     — the **offline export**: with T=1 there is nothing else in the
                        sequence, and in a longer sequence position 0's trajectory is
                        identical because it attends only to itself. The constants are a
                        property of the weights, shippable in the checkpoint.
      a prefill window — the **deployable** source: a decode takes the constants from the
                        pass that already processes the stream's opening chunk.

    They differ only by bf16 kernel rounding (~1e-5 relative on c, measured), but a
    ReLU² stack amplifies a relative perturbation ~2× per layer, so 12 layers turn 1e-5
    into ~1e-2 on the logits. Calibrating from a forward whose shape matches the eval
    batches makes the validation column exact; `--pin-source token` reports the offline
    variant and carries the rounding.
    """
    from anchor_norm.core.norms import _reference_meansq
    dev = next(model.parameters()).device
    tape = _AnchorTape()
    originals = [(f, f.pre_norm) for f in _pre_norm_factories(model)]
    try:
        for f, orig in originals:
            ref, idx = f.anchor_ref, f.anchor_index
            assert ref == "bos" and idx == 0, (
                "pinning assumes the BOS anchor at position 0 (anchor_ref='bos', anchor_index=0)")

            def rec(x, _orig=orig, _ref=ref, _idx=idx):
                m = _reference_meansq(x.float(), _ref, _idx, _EPS).detach()
                # One scalar per call site: slot 0's c is identical across batch elements
                # whenever slot 0 is the anchor (its CV across windows is exactly 0).
                tape.values.append(m.reshape(m.shape[0], -1)[:1].reshape(1, 1, 1).clone())
                return _orig(x)
            f.pre_norm = rec
        model(ids.to(dev))
    finally:
        for f, orig in originals:
            f.pre_norm = orig
    return tape


class pinned_anchor:
    """Context manager: replay `tape`'s constants in place of reading the window's slot 0."""

    def __init__(self, model, tape: _AnchorTape):
        self.model, self.tape, self.saved = model, tape, []

    def __enter__(self):
        import math as _math
        from anchor_norm.core.norms import anchor_norm, anchor_norm_bounded
        self.saved = [(f, f.pre_norm) for f in _pre_norm_factories(self.model)]
        for f, _ in self.saved:
            bound, form = f.anchor_bound, f.anchor_bound_form
            if _math.isfinite(bound):
                def pin(x, _b=bound, _f=form):
                    return anchor_norm_bounded(x, _b, form=_f, m_ref=self.tape.next())
            else:
                def pin(x):
                    return anchor_norm(x, m_ref=self.tape.next())
            f.pre_norm = pin
        self.tape.rewind()
        return self

    def __exit__(self, *exc):
        for f, orig in self.saved:
            f.pre_norm = orig
        return False


# --------------------------------------------------------------------------------------
# (b) streaming — StreamingLLM sliding-window PPL, with vs without sink retention

def query_positions(stream: torch.Tensor, window: int, n_positions: int) -> list[int]:
    """Stream positions whose next token is scored, spread across [window, N-2]."""
    lo, hi = window, stream.numel() - 2
    if hi <= lo:
        return []
    qs = torch.linspace(lo, hi, steps=min(n_positions, hi - lo)).round().long().tolist()
    return sorted(set(qs))


def stream_windows(stream: torch.Tensor, qs: list[int], window: int, k: int) -> torch.Tensor:
    """`[len(qs), window]` of `[sink ++ recent]` windows, each ending at its query token."""
    out = []
    for t in qs:
        recent = stream[t - (window - k) + 1: t + 1]
        out.append(torch.cat([stream[:k], recent]) if k > 0 else stream[t - window + 1: t + 1])
    return torch.stack(out)

@torch.no_grad()
def eval_streaming(model, stream: torch.Tensor, *, window: int, sink: int,
                   n_positions: int, batch: int = 32, tape: "_AnchorTape | None" = None) -> dict:
    """Streaming PPL under a sliding window of capacity `window`, with sink retention
    (keep the first `sink` tokens) vs without (pure sliding). Each query's loss is the
    next-token CE at the END of its window `[sink ++ recent]` (a standard causal forward;
    cache-relative RoPE exact). The main measure is the no-sink − with-sink gap per model.

    Three conditions, not two. `with_sink` / `no_sink` are the **independent-window** forms
    — each window is recomputed standalone, so the anchor is re-read from window slot 0 and
    `no_sink` measures re-deriving it from a window that no longer contains BOS. Passing
    `tape` adds `no_sink_pinned`: BOS's KV still evicted, but the anchor supplied as the
    exported constant a stateful decode would carry. That third column is what a deployed
    stateful decode sees; the first two are the stress case and the reference.
    """
    dev = next(model.parameters()).device
    qs = query_positions(stream, window, n_positions)
    if not qs:
        return {}

    def run(k: int, pin: bool) -> float:
        W = stream_windows(stream, qs, window, k).to(dev)          # [P, window]
        tgt = torch.tensor([int(stream[t + 1].item()) for t in qs], device=dev)
        nats, ntok = 0.0, 0
        for i in range(0, W.shape[0], batch):
            xb, yb = W[i:i + batch], tgt[i:i + batch]
            if pin:
                with pinned_anchor(model, tape):
                    last = model(xb).float()[:, -1, :]
            else:
                last = model(xb).float()[:, -1, :]                # logits at the query (last) slot
            keepm = yb >= 0                                       # (targets are content tokens here)
            nats += F.cross_entropy(last[keepm], yb[keepm], reduction="sum").item()
            ntok += int(keepm.sum().item())
        return math.exp(nats / ntok) if ntok else float("inf")

    res = {"with_sink": run(sink, False), "no_sink": run(0, False)}
    if tape is not None:
        # Validation: under sink retention, window slot 0 IS the BOS anchor, so replaying
        # the exported constants must be a no-op. Any drift here means the tape is wrong.
        res["with_sink_pinned"] = run(sink, True)
        res["pin_validation_delta"] = res["with_sink_pinned"] - res["with_sink"]
        res["no_sink_pinned"] = run(0, True)
        res["pinned_minus_with_sink"] = res["no_sink_pinned"] - res["with_sink"]
    res["no_sink_minus_with_sink"] = res["no_sink"] - res["with_sink"]
    return res


# --------------------------------------------------------------------------------------
# (c) sink_mass — per-layer attention probability mass on position 0

@torch.no_grad()
def attention_weights(x_in, w_qkv, num_heads, dim_head, pe_cache, pos_start, qk_norm):
    """Recompute the attention probabilities SDPA fuses away — for sink_mass and the
    SDPA-fidelity test. Mirrors AttentionBlocks: proj -> RoPE(q,k) -> qk_norm -> softmax."""
    B, T, _ = x_in.shape
    qkv = torch.matmul(x_in, w_qkv).view(B, T, 3, num_heads, dim_head)
    q, k, v = qkv.unbind(dim=2)                                    # each [B, T, H, D]
    q, k = pe_cache(q, pos_start), pe_cache(k, pos_start)
    q, k = qk_norm(q), qk_norm(k)
    q, k, v = (t.transpose(1, 2) for t in (q, k, v))              # [B, H, T, D]
    scores = (q.float() @ k.float().transpose(-1, -2)) / math.sqrt(dim_head)
    causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=scores.device), diagonal=1)
    scores.masked_fill_(causal, float("-inf"))
    return torch.softmax(scores, dim=-1), v                       # A [B,H,T,T], v [B,H,T,D]


@torch.no_grad()
def eval_sinkmass(model, stream: torch.Tensor, length: int) -> dict:
    """Per-layer sink_mass[ℓ] = mean_{b,h,q} A[b,h,q,0] (prob mass on pos-0 / BOS), via a
    forward with pre-hooks capturing each layer's attention input."""
    dev = next(model.parameters()).device
    L = min(length, stream.numel() - 1)
    ensure_rope(model, L)
    cap = []                                                      # (x_in, layer_idx, pos_start, qk_norm)

    def hook(_mod, args, kwargs):
        cap.append((args[0], int(args[1]), int(args[3]), kwargs.get("qk_norm")))

    h = model.blocks.attns.register_forward_pre_hook(hook, with_kwargs=True)
    try:
        model(stream[:L].view(1, L).to(dev))
    finally:
        h.remove()
    attn = model.blocks.attns
    per_layer = {}
    for x_in, li, pos_start, qk_norm in cap:
        A, _ = attention_weights(x_in, attn.w_qkv[li], attn.num_heads, attn.dim_head,
                                 model.pe_cache, pos_start, qk_norm)
        per_layer[li] = A[..., 0].mean().item()                  # mass on position 0
    return {"length": L, "sink_mass": [per_layer[i] for i in sorted(per_layer)]}


# --------------------------------------------------------------------------------------
# (d) denominator probes — is the pos-0 sink a softmax-denominator valve?

@torch.no_grad()
def eval_denominator(model, stream: torch.Tensor, length: int, batch: int) -> dict:
    """Per-layer denominator-mechanism probes (forward-only) on a [batch, length] block:

      abstention_r : Pearson over (head, query) of (sink mass, entropy of the NON-sink attention).
                     >0 ⇒ the dump rises when nothing else is worth attending to — the surplus-mass /
                     abstention signature of a softmax-denominator valve.
      v0_ratio     : ‖v_pos0‖ / mean‖v_content‖  (<1 ⇒ near-null value ⇒ attending ≈ a constant bias).
      v0_cv        : std/mean of ‖v_pos0‖ across the batch (≈0 ⇒ content-independent bias).
      cos_q_k0     : mean over (head, query) of cos(query, key_pos0) — the directional attractor.
                     (The RMS QK norm strips key magnitude in every model, so the sink is
                     direction-driven, not magnitude-driven; this quantifies the shared mechanism.)
      align_r      : Pearson over (head, query) of (sink mass, cos_q_k0) — does alignment drive the dump?
    """
    dev = next(model.parameters()).device
    L = min(length, (stream.numel() - 1) // max(batch, 1))
    ensure_rope(model, L)
    ids = stream[:batch * L].view(batch, L).to(dev)
    cap = []

    def hook(_mod, args, kwargs):
        cap.append((args[0], int(args[1]), int(args[3]), kwargs.get("qk_norm")))

    h = model.blocks.attns.register_forward_pre_hook(hook, with_kwargs=True)
    try:
        model(ids)
    finally:
        h.remove()
    attn = model.blocks.attns
    qmin = max(32, L // 16)
    eps = 1e-9

    def pearson(a, b):
        a, b = a - a.mean(), b - b.mean()
        return (a @ b / (a.norm() * b.norm()).clamp_min(eps)).item()

    per = {}
    for x_in, li, pos_start, qk_norm in cap:
        B, T, _ = x_in.shape
        qkv = torch.matmul(x_in, attn.w_qkv[li]).view(B, T, 3, attn.num_heads, attn.dim_head)
        q, k, v = qkv.unbind(dim=2)
        q, k = model.pe_cache(q, pos_start), model.pe_cache(k, pos_start)
        q, k = qk_norm(q), qk_norm(k)
        q, k, v = (t.transpose(1, 2).float() for t in (q, k, v))   # [B,H,T,D]
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(attn.dim_head)
        scores.masked_fill_(torch.triu(torch.ones(T, T, dtype=torch.bool, device=dev), 1), float("-inf"))
        A = torch.softmax(scores, dim=-1)                          # [B,H,T,T]
        sink = A[..., 0]                                           # [B,H,T]
        A_ns = A.clone(); A_ns[..., 0] = 0
        A_ns = A_ns / A_ns.sum(-1, keepdim=True).clamp_min(eps)
        ent = -(A_ns * A_ns.clamp_min(eps).log()).sum(-1)         # [B,H,T] non-sink entropy
        k0 = k[:, :, 0, :]                                        # [B,H,D]
        cos = (q * k0.unsqueeze(2)).sum(-1) / (q.norm(dim=-1) * k0.norm(dim=-1, keepdim=True)).clamp_min(eps)
        sel = slice(qmin, T)
        s_f, e_f, c_f = (t[:, :, sel].reshape(-1) for t in (sink, ent, cos))
        v0n = v[:, :, 0, :].norm(dim=-1)                          # [B,H]
        vcn = v[:, :, 1:, :].norm(dim=-1).mean()
        per[li] = {
            "sink_mass": sink[:, :, sel].mean().item(),
            "abstention_r": pearson(s_f, e_f),
            "v0_ratio": (v0n.mean() / vcn.clamp_min(eps)).item(),
            "v0_cv": (v0n.mean(dim=1).std() / v0n.mean().clamp_min(eps)).item() if B > 1 else 0.0,
            "cos_q_k0": c_f.mean().item(),
            "align_r": pearson(s_f, c_f),
        }
    return {"length": L, "batch": batch, "per_layer": {i: per[i] for i in sorted(per)}}


# --------------------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description="Long-context / streaming eval")
    p.add_argument("--model-tags", default="an-r20d-van-d12-s42,an-r20d-a1t-d12-s42",
                   help="comma-separated checkpoint tags (the models to compare)")
    p.add_argument("--step", type=int, default=None)
    p.add_argument("--eval", default="length,stream,sinkmass", help="subset of length,stream,sinkmass,denom")
    p.add_argument("--lengths", default="2048,4096,8192", help="(a) context lengths")
    p.add_argument("--window", type=int, default=1024, help="(b) sliding-window capacity W")
    p.add_argument("--sink", type=int, default=4, help="(b) retained sink tokens k")
    p.add_argument("--stream-len", type=int, default=16384, help="(b) stream length N")
    p.add_argument("--n-positions", type=int, default=256, help="(b) query positions scored")
    p.add_argument("--no-pin", action="store_true",
                   help="(b) skip the stateful-decode columns (independent-window form only)")
    p.add_argument("--pin-source", default="prefill", choices=("prefill", "token"),
                   help="(b) where the exported anchor constants come from: the stream's "
                        "opening window (deployable) or a one-token <|bos|> forward (offline)")
    p.add_argument("--sinkmass-len", type=int, default=2048, help="(c) sequence length")
    p.add_argument("--denom-len", type=int, default=512, help="(d) denominator-probe sequence length")
    p.add_argument("--denom-batch", type=int, default=4, help="(d) denominator-probe batch (for v0 CV)")
    p.add_argument("--dataset", default="climbmix")
    p.add_argument("--device-type", default="")
    p.add_argument("--out", default="",
                   help="output JSON path (default: $MODEL_DIR/rp13_eval/<tags>.json; the "
                        "directory keeps its original name)")
    args = p.parse_args()

    from anchor_norm.gpt.configs import MODEL_DIR, HardwareConfig, TokenizerConfig
    from anchor_norm.gpt.datasets import ClimbMixDataset
    from anchor_norm.gpt.models import GPT
    from anchor_norm.gpt.tokenizer import RustBPETokenizer

    ds_reg = {"climbmix": (ClimbMixDataset, None)}
    dataset_cls, tok_dir = ds_reg[args.dataset]
    modes = {m.strip() for m in args.eval.split(",")}
    lengths = [int(x) for x in args.lengths.split(",")]
    tags = [t.strip() for t in args.model_tags.split(",") if t.strip()]

    hw = HardwareConfig.init(args.device_type)
    tokconfig = TokenizerConfig(tokenizer_dir=tok_dir)
    tokenizer = RustBPETokenizer.from_directory(tokconfig)
    token_bytes = RustBPETokenizer.load_token_bytes(tokconfig, device=hw.device)

    need = max([max(lengths) if "length" in modes else 0,
                args.stream_len if "stream" in modes else 0,
                args.sinkmass_len if "sinkmass" in modes else 0,
                args.denom_len * args.denom_batch if "denom" in modes else 0]) + 2
    hw.print0(f"Building a {need}-token val stream...")
    stream = torch.tensor(build_stream(tokenizer, dataset_cls, need), dtype=torch.long)

    results = {}
    for tag in tags:
        model, _opt, meta = GPT.load(tag, args.step, hw.device)
        model.eval()
        hw.print0(f"\n=== {tag} (step {meta['step']}, seq_len {meta['model_config']['seq_len']}) ===")
        r = {}
        if "length" in modes:
            r["length"] = eval_length(model, stream, token_bytes, lengths)
            for L, m in r["length"].items():
                b = f"{m['bpb']:.5f}" if m["bpb"] is not None else "n/a"
                hw.print0(f"  length L={L:<5d}  bpb {b}  ppl {m['ppl']:.3f}")
        if "stream" in modes:
            # The stateful decode's anchor: one exported constant per pre-norm call site,
            # from the stream's opening windows (--pin-source prefill, the default) or from a
            # one-token <|bos|> forward (--pin-source token). Only for models whose pre_norm
            # is ANCHOR; RMSNorm has no reference to pin.
            tape = None
            if not args.no_pin and meta["model_config"].get("pre_norm") == "ANCHOR":
                if args.pin_source == "token":               # offline export, one-token forward
                    cal = torch.tensor([[tokenizer.get_bos_token_id()]], dtype=torch.long)
                else:
                    assert args.sink >= 1, (
                        "--pin-source prefill needs --sink >= 1, so that window slot 0 is BOS")
                    # Prefill: the first eval batch's own sink-retained windows (with
                    # --sink > 0, slot 0 is the BOS anchor there), at the eval batch shape,
                    # so the validation column is exact rather than carrying a bf16
                    # kernel-shape difference.
                    qs0 = query_positions(stream, args.window, args.n_positions)[:32]
                    cal = stream_windows(stream, qs0, args.window, args.sink)
                tape = anchor_constants(model, cal)
                c = torch.cat([v.flatten() for v in tape.values]).sqrt()
                hw.print0(f"  anchor constants ({args.pin_source}): {len(tape.values)} call sites, "
                          f"c ∈ [{c.min():.4g}, {c.max():.4g}]")
            r["stream"] = eval_streaming(model, stream, window=args.window, sink=args.sink,
                                         n_positions=args.n_positions, tape=tape)
            s = r["stream"]
            hw.print0(f"  stream W={args.window} k={args.sink}:  with_sink ppl {s.get('with_sink', float('nan')):.3f}"
                      f"  no_sink ppl {s.get('no_sink', float('nan')):.3f}"
                      f"  gap(no−with) {s.get('no_sink_minus_with_sink', float('nan')):+.3f}")
            if "no_sink_pinned" in s:
                hw.print0(f"    stateful decode:  no_sink_pinned ppl {s['no_sink_pinned']:.3f}"
                          f"  gap(pinned−with) {s['pinned_minus_with_sink']:+.3f}"
                          f"   [validation |Δ| {abs(s['pin_validation_delta']):.2e}]")
        if "sinkmass" in modes:
            r["sinkmass"] = eval_sinkmass(model, stream, args.sinkmass_len)
            sm = r["sinkmass"]["sink_mass"]
            hw.print0(f"  sink_mass[ℓ] (pos-0 attn mass): "
                      f"min {min(sm):.3f}  max {max(sm):.3f}  mean {sum(sm)/len(sm):.3f}")
        if "denom" in modes:
            r["denom"] = eval_denominator(model, stream, args.denom_len, args.denom_batch)
            pl = r["denom"]["per_layer"]
            keys = sorted(pl)
            trunk = [pl[i] for i in keys[2:-1]] or [pl[i] for i in keys]   # interior-layer mean
            mean = lambda f: sum(d[f] for d in trunk) / len(trunk)
            hw.print0(f"  denom (trunk mean): abstention_r {mean('abstention_r'):+.3f}  "
                      f"v0_ratio {mean('v0_ratio'):.3f}  v0_cv {mean('v0_cv'):.3f}  "
                      f"cos_q_k0 {mean('cos_q_k0'):+.3f}  align_r {mean('align_r'):+.3f}  "
                      f"(sink {mean('sink_mass'):.3f})")
        results[tag] = r

    out = args.out or os.path.join(MODEL_DIR, "rp13_eval", "_".join(tags)[:120] + ".json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "results": results}, f, indent=2)
    hw.print0(f"\nJSON -> {out}")
    hw.cleanup()


if __name__ == "__main__":
    main()
