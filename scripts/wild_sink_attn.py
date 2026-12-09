"""Attention-mass probe: the *functional* sink of one public HF checkpoint.

Companion to ``scripts.wild_sink_probe`` (which measures the *magnitude* sink).
Together they test the paper's magnitude/function dissociation **on public models**.
In the models trained here, AnchorNorm removes the magnitude sink while preserving the
pos-0 attention mass. The public-model survey supplies a natural experiment for the
same claim: the write-norm families (OLMo-2/3) carry no magnitude sink (1.2--2.8x);
if they nonetheless carry the functional valve, the two phenomena are separable in
models trained elsewhere.

Statistic (identical to the in-house one in ``scripts.streaming_eval``):

    sink_mass[l] = mean_{b,h,q} A[b,h,q,0]

the mean softmax probability mass placed on key position 0, averaged over
batch, heads and queries. Recorded per layer, plus:

  * ``mass_pos0_q64``  — the same mean restricted to content queries (q >= 64),
    which drops the q=0 self-attention row (trivially 1.0 under causality),
  * ``key_mass_top``   — the key positions receiving the most mean mass, with
    their tokens: the valve does not always sit at position 0 (Mistral and
    TinyLlama carry it on delimiters),
  * ``mass_pos0_headmax`` — the per-head maximum, since dedicated "sink heads"
    are diluted by a mean over all heads.

Attention probabilities require eager attention. They are captured by a forward
hook that reduces each layer's ``[B, H, T, T]`` matrix to scalars and then drops
it from the layer output, so peak memory holds **one** layer's matrix rather
than all of them (a 32B model at T=2048 would otherwise need ~34 GB for
attention alone).

Text, tokenization and packing are imported from ``scripts.wild_sink_probe`` so
both probes see identical inputs (``pos0='packed'``: position 0 is
arbitrary stream content, not an inserted BOS).

    uv run python -m scripts.wild_sink_attn \
        --model /path/to/OLMo2-7B-Base \
        --context 2048 --gpu 0 \
        --out data/wild_attn/OLMo2-7B-Base.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time

import torch

from scripts.wild_sink_probe import (
    DEFAULT_DATA_DIR,
    PROFILE_POSITIONS,
    iter_val_texts,
    pack_blocks,
)

# Queries below this position are excluded from the ``_q64`` variants: the q=0
# row is 1.0 on key 0 by causality, and early queries have few keys to choose
# between, so they inflate the mass on low key positions.
CONTENT_MIN_Q = 64
# How many (key position, mass) pairs to record.
TOP_KEYS = 8
# A key is only a *sink* if it draws mass from queries far away; nearby queries
# attend locally for ordinary reasons. ``km_far`` averages over queries at least
# this many tokens downstream, which makes early and late positions comparable
# (a late key is visible to few queries, so raw mass understates it, while
# recency inflates its per-visible mass).
FAR_GAP = 64
# Leading / trailing positions profiled individually for the structural-vs-
# semantic sweep.
EDGE_POSITIONS = 10

_ATTN_NAME = re.compile(r"(?:^|\.)(?:layers|h|blocks)\.(\d+)\.(?:self_attn|attention|attn)$")


def find_attn_modules(model) -> list[tuple[int, torch.nn.Module]]:
    """Locate per-layer attention modules as ``(layer_index, module)``.

    Primary match is the standard ``...layers.<i>.self_attn`` naming; the
    fallback keys off the class name for architectures that deviate.
    """
    found: dict[int, torch.nn.Module] = {}
    for name, mod in model.named_modules():
        m = _ATTN_NAME.search(name)
        if m:
            found[int(m.group(1))] = mod
    if not found:
        for name, mod in model.named_modules():
            if type(mod).__name__.endswith("Attention"):
                m = re.search(r"\.(\d+)\.", name)
                if m:
                    found.setdefault(int(m.group(1)), mod)
    return sorted(found.items())


class AttnCapture:
    """Forward hooks reducing each layer's attention matrix to scalars.

    The hook returns the layer output with the attention matrix replaced by
    ``None``, so the model never accumulates the full per-layer stack.
    """

    def __init__(self, model, seq_len: int, vocab_size: int):
        # model=None: caller drives ``accumulate`` directly (no HF hooks).
        self.mods = find_attn_modules(model) if model is not None else []
        if model is not None and not self.mods:
            raise RuntimeError("no per-layer attention modules found")
        self.T = seq_len
        self.vocab = vocab_size
        self.acc: dict[int, dict] = {}
        self.tok_mass: dict[int, torch.Tensor] = {}
        self.tok_count = torch.zeros(vocab_size, dtype=torch.float64)
        self.cur_ids: torch.Tensor | None = None
        self.n_seq = 0
        self.handles: list = []
        # Token x position-bucket accumulators for the structural-vs-semantic
        # test: does a given token draw distant attention because of *what* it
        # is, or because of *where* it sits?
        self.buckets = [(0, 10), (10, 100), (100, 1000), (1000, 1 << 30)]
        self.tok_far_sum = [torch.zeros(vocab_size, dtype=torch.float64)
                            for _ in self.buckets]
        self.tok_far_cnt = [torch.zeros(vocab_size, dtype=torch.float64)
                            for _ in self.buckets]

    def set_sequence(self, ids: torch.Tensor) -> None:
        """Register the token ids of the sequence about to be forwarded, so
        attention mass can be attributed to token identity and not just to
        position (different sequences carry different tokens at a position)."""
        self.cur_ids = ids.view(-1).cpu()
        self.n_seq += 1
        self.tok_count.index_add_(
            0, self.cur_ids, torch.ones(self.cur_ids.numel(), dtype=torch.float64))

    def accumulate(self, layer: int, a: torch.Tensor) -> None:
        """Fold one layer's attention probabilities ``[B, H, Tq, Tk]`` into the
        running statistics. Shared by the HF hook path and by callers that
        recompute probabilities themselves (this repo's models use SDPA, which
        discards them, so ``scripts.inhouse_attn_probe`` reconstructs them)."""
        if a is not None:
            q64 = min(CONTENT_MIN_Q, a.shape[2] - 1)
            d = self.acc.setdefault(layer, {
                "mass_pos0": 0.0, "mass_pos0_q64": 0.0, "mass_pos0_headmax": 0.0,
                "entropy": 0.0, "entropy_norm": 0.0, "top1": 0.0, "top8": 0.0,
                "key_mass": torch.zeros(a.shape[3], dtype=torch.float64), "n": 0,
            })
            d["mass_pos0"] += float(a[..., 0].mean())
            d["mass_pos0_q64"] += float(a[:, :, q64:, 0].mean())
            d["mass_pos0_headmax"] += float(a[..., 0].mean(dim=(0, 2)).max())
            km = a.mean(dim=(0, 1, 2)).double().cpu()           # [Tk], sums to ~1
            d["key_mass"] += km
            # Distant-query mass: mean over queries q >= k + FAR_GAP of A[q, k].
            # Computed via a reverse cumulative sum over the query axis.
            Tq, Tk = a.shape[2], a.shape[3]
            s = a.sum(dim=(0, 1))                                # [Tq, Tk]
            rc = s.flip(0).cumsum(0).flip(0)                     # rc[q,k]=sum_{q'>=q}
            kidx = torch.arange(Tk, device=a.device) + FAR_GAP
            valid = kidx < Tq
            safe = kidx.clamp(max=Tq - 1)
            far_sum = rc[safe, torch.arange(Tk, device=a.device)]
            far_cnt = (Tq - safe).clamp(min=1) * a.shape[0] * a.shape[1]
            km_far = torch.where(valid, far_sum / far_cnt,
                                 torch.full_like(far_sum, float("nan")))
            d["key_mass_far"] = d.get("key_mass_far", 0) + km_far.double().cpu()
            # Per-sequence edge profile: is a leading position special because of
            # its *position*, or because of the token that happens to sit there?
            # Recording each sequence separately exposes the cross-sequence
            # variance that answers it.
            d.setdefault("edge_seq", []).append({
                "lead": [float(x) for x in km_far[:EDGE_POSITIONS]],
                "tail": [float(x) for x in km[-EDGE_POSITIONS:]],
                "lead_raw": [float(x) for x in km[:EDGE_POSITIONS]],
            })
            if self.cur_ids is not None:
                kf = km_far.double().cpu()
                ids = self.cur_ids[:kf.numel()]
                pos = torch.arange(kf.numel())
                finite = torch.isfinite(kf)
                for bi, (lo, hi) in enumerate(self.buckets):
                    msk = finite & (pos >= lo) & (pos < hi)
                    if bool(msk.any()):
                        self.tok_far_sum[bi].index_add_(0, ids[msk], kf[msk])
                        self.tok_far_cnt[bi].index_add_(
                            0, ids[msk],
                            torch.ones(int(msk.sum()), dtype=torch.float64))
            # Attribute mass to token identity, with position 0 zeroed: modern
            # models often park the excess mass on a *token* (a delimiter, BOS/EOS)
            # rather than on the structural position, and that variant is
            # invisible to a position-indexed statistic.
            if self.cur_ids is not None:
                km_tok = km.clone()
                km_tok[0] = 0.0
                self.tok_mass.setdefault(
                    layer, torch.zeros(self.vocab, dtype=torch.float64)
                ).index_add_(0, self.cur_ids[:km_tok.numel()], km_tok)
            # Abstention *shape*: a head with nothing to attend to must put its mass
            # somewhere. Parking it on one designated key (low entropy, high top1)
            # and spreading it thinly (high entropy, low top1) are both abstention;
            # only the first shows up as a "sink". Content queries only.
            ac = a[:, :, q64:, :]
            ent = -(ac * ac.clamp_min(1e-12).log()).sum(-1)     # [B, H, Tq'] nats
            # Max entropy for query q is log(q+1) (causal: q+1 visible keys).
            vis = torch.arange(q64, a.shape[2], device=a.device).add(1).float().log()
            d["entropy"] += float(ent.mean())
            d["entropy_norm"] += float((ent / vis.clamp_min(1e-6)).mean())
            d["top1"] += float(ac.amax(-1).mean())
            d["top8"] += float(ac.topk(min(8, ac.shape[-1]), dim=-1).values.sum(-1).mean())
            d["n"] += 1

    def _hook(self, layer: int):
        def hook(_mod, _args, _kwargs, output):
            w = None
            if isinstance(output, (tuple, list)):
                for item in output[1:]:
                    if torch.is_tensor(item) and item.dim() == 4:
                        w = item
                        break
            if w is None:
                return None
            self.accumulate(layer, w.float())
            # Drop the matrix from the layer output so it is freed now: peak
            # memory then holds one layer's attention rather than all of them.
            rest = tuple(None if (torch.is_tensor(x) and x.dim() == 4) else x
                         for x in output[1:])
            return (output[0],) + rest
        return hook

    def __enter__(self):
        self.handles = [m.register_forward_hook(self._hook(i), with_kwargs=True)
                        for i, m in self.mods]
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()
        self.handles = []
        return False

    def token_sinks(self, tokenizer, top_n: int = 10,
                    min_count: int = 8) -> dict:
        """Attention mass attributed to token *identity*, position 0 excluded.

        Two rankings, because a token sink has two distinguishable forms:

        * **by_total** — the share of all attention mass a token type absorbs
          across every occurrence. This is what catches mass spread over many
          instances of one delimiter: each position looks unremarkable, yet the
          token type as a whole absorbs a large share. A position-indexed
          statistic misses exactly this case.
        * **by_occurrence** — mass per instance, i.e. how hard a *single*
          occurrence pulls. This is what catches a designated sink token, and it
          is reported as a multiple of the ``1/T`` uniform share.

        ``top10_total_share`` sums the ten largest ``by_total`` entries: the
        fraction of all attention that lands on ten token types.
        """
        if not self.tok_mass:
            return {}
        L = len(self.tok_mass)
        raw = torch.zeros(self.vocab, dtype=torch.float64)
        for t in self.tok_mass.values():
            raw += t
        # raw sums to ~L * n_seq (each layer-sequence contributes a distribution
        # summing to 1). Normalizing by both gives a share of all attention mass.
        total = raw / (L * max(self.n_seq, 1))
        # Mass per single occurrence, layer-averaged. Kept unfiltered for
        # reporting; the min-count filter below applies only to the ranking.
        per_occ = raw / (L * self.tok_count.clamp_min(1.0))
        per_occ_rank = per_occ.clone()
        # Rare tokens are not evidence: a token seen once, especially at an early
        # position, absorbs elevated mass from causal geometry alone.
        per_occ_rank = torch.where(self.tok_count >= min_count, per_occ_rank,
                                   torch.zeros_like(per_occ_rank))
        uniform = 1.0 / self.T   # averaged over positions every key carries 1/T

        def entry(idx: int) -> dict:
            return {
                "token_id": idx,
                "token": tokenizer.decode([idx]),
                "count": int(self.tok_count[idx]),
                "mass_total": float(total[idx]),
                "mass_per_occurrence": float(per_occ[idx]),
                "over_uniform": float(per_occ[idx]) / uniform,
                "mass_by_layer": [float(self.tok_mass[l][idx]) / max(self.n_seq, 1)
                                  for l in sorted(self.tok_mass)],
            }

        by_total_idx = torch.topk(total, min(top_n, total.numel())).indices.tolist()
        by_occ_idx = torch.topk(per_occ_rank, min(top_n, per_occ_rank.numel())).indices.tolist()
        return {
            "by_total": [entry(i) for i in by_total_idx if total[i] > 0],
            "by_occurrence": [entry(i) for i in by_occ_idx if per_occ_rank[i] > 0],
            "top10_total_share": float(total[by_total_idx].sum()),
            "uniform_per_key": uniform,
        }

    def edge_profile(self, blocks: torch.Tensor, tokenizer) -> dict:
        """Per-position distant-attention profile for the leading and trailing
        ``EDGE_POSITIONS`` positions.

        The discriminator is the **cross-sequence spread**: each probed sequence
        carries a different token at a given position, so if a position draws
        distant attention because of its *position*, the value is stable across
        sequences (low ``cv``); if it draws attention because of the *token* that
        happens to sit there, the value tracks the token and the spread is large.
        """
        if not self.acc:
            return {}
        n_seq = len(next(iter(self.acc.values()))["edge_seq"])

        def collapse(field: str) -> list[dict]:
            out = []
            for p in range(EDGE_POSITIONS):
                # mean over layers, per sequence -> spread across sequences
                per_seq = []
                for s in range(n_seq):
                    vals = [self.acc[l]["edge_seq"][s][field][p]
                            for l in sorted(self.acc)
                            if math.isfinite(self.acc[l]["edge_seq"][s][field][p])]
                    per_seq.append(sum(vals) / len(vals) if vals else float("nan"))
                good = [v for v in per_seq if math.isfinite(v)]
                mean = sum(good) / len(good) if good else float("nan")
                var = (sum((v - mean) ** 2 for v in good) / len(good)) if good else 0.0
                col = p if field != "tail" else blocks.shape[1] - EDGE_POSITIONS + p
                out.append({
                    "pos": col,
                    "mass_mean": mean,
                    "mass_cv": (var ** 0.5 / mean) if good and mean else None,
                    "per_sequence": per_seq,
                    "tokens": [tokenizer.decode([int(blocks[s, col])])
                               for s in range(min(n_seq, blocks.shape[0]))],
                })
            return out

        return {"leading": collapse("lead"), "trailing": collapse("tail"),
                "leading_raw": collapse("lead_raw"), "far_gap": FAR_GAP}

    def token_by_position(self, tokenizer, token_ids: list[int]) -> list[dict]:
        """For each token, its distant-attention mass split by where it sits.

        A *semantic* sink draws distant mass wherever it appears, so the buckets
        agree. A *structural* sink is an artefact of position, so the leading
        bucket dominates and the rest collapse.
        """
        labels = [f"{lo}-{hi if hi < (1 << 30) else 'end'}" for lo, hi in self.buckets]
        out = []
        for tid in token_ids:
            per_bucket = []
            for bi in range(len(self.buckets)):
                c = float(self.tok_far_cnt[bi][tid])
                per_bucket.append({
                    "range": labels[bi],
                    "n": int(round(c / max(len(self.tok_mass), 1))),
                    "mass": (float(self.tok_far_sum[bi][tid]) / c) if c else None,
                })
            out.append({"token_id": tid, "token": tokenizer.decode([tid]),
                        "buckets": per_bucket})
        return out

    def layers(self, blocks: torch.Tensor, tokenizer) -> list[dict]:
        out = []
        for li in sorted(self.acc):
            d = self.acc[li]
            n = max(d["n"], 1)
            km = d["key_mass"] / n
            top = torch.topk(km, min(TOP_KEYS, km.numel()))
            out.append({
                "mass_pos0": d["mass_pos0"] / n,
                "mass_pos0_q64": d["mass_pos0_q64"] / n,
                "mass_pos0_headmax": d["mass_pos0_headmax"] / n,
                "entropy": d["entropy"] / n,
                "entropy_norm": d["entropy_norm"] / n,
                "top1": d["top1"] / n,
                "top8": d["top8"] / n,
                "mass_first4": float(km[:4].sum()),
                "argmax_key": int(top.indices[0]),
                "mass_at_argmax": float(top.values[0]),
                "key_mass_top": [
                    {"pos": int(p), "mass": float(v),
                     # one label per probed sequence: the same position holds a
                     # different token in each block
                     "tokens": [tokenizer.decode([int(blocks[b, p])])
                                for b in range(blocks.shape[0])]}
                    for p, v in zip(top.indices.tolist(), top.values.tolist())
                ],
                "mass_profile": [float(km[t]) for t in PROFILE_POSITIONS
                                 if t < km.numel()],
            })
        return out


def window_info(cfg) -> dict:
    """Sliding-window attention facts, if the config exposes them.

    Position 0 is unreachable from distant queries under SWA, so pos-0 mass is
    structurally near-zero in windowed layers regardless of whether a valve
    exists. Recording it keeps the OLMo-3 results from being misread.
    """
    info: dict = {}
    for key in ("sliding_window", "use_sliding_window", "layer_types",
                "sliding_window_pattern", "max_window_layers"):
        v = getattr(cfg, key, None)
        if v is not None:
            info[key] = v if not isinstance(v, (list, tuple)) else list(v)
    return info


def main() -> int:
    p = argparse.ArgumentParser(description="attention-mass probe (one public checkpoint)")
    p.add_argument("--model", required=True, help="path to a local HF checkpoint dir")
    p.add_argument("--context", type=int, default=2048,
                   help="probe context T (matched to the magnitude probe)")
    p.add_argument("--sequences", type=int, default=4,
                   help="number of [1, T] blocks to average over")
    p.add_argument("--gpu", type=str, default="0", help="CUDA device index, or 'cpu'")
    p.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    p.add_argument("--pos0", choices=("packed", "sep"), default="packed")
    p.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    p.add_argument("--device-map", default="",
                   help="HF device_map (e.g. 'auto') for models too big for one GPU")
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--out", default="", help="output JSON (default: print summary only)")
    a = p.parse_args()

    device = "cpu" if a.gpu == "cpu" else f"cuda:{a.gpu}"
    dtype = torch.bfloat16 if (a.dtype == "bf16" and device != "cpu") else torch.float32

    from transformers import AutoModelForCausalLM, AutoTokenizer
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(a.model, trust_remote_code=a.trust_remote_code)
    load: dict = {"dtype": dtype, "attn_implementation": "eager",
                  "trust_remote_code": a.trust_remote_code}
    if a.device_map:
        load["device_map"] = a.device_map
    try:
        model = AutoModelForCausalLM.from_pretrained(a.model, **load)
    except ValueError:
        # Multimodal wrappers (Ministral-3's Mistral3Config) have no causal-LM
        # mapping; AutoModel loads the same transformer and the probe only reads
        # attention weights. Unreachable for text-only checkpoints.
        from transformers import AutoModel
        model = AutoModel.from_pretrained(a.model, **load)
    if not a.device_map:
        model.to(device)
    model.eval()
    # Composite configs (Gemma-3's Gemma3Config) keep the transformer's sizes
    # under `text_config`; a no-op for every text-only checkpoint.
    cfg = model.config.get_text_config()
    L = cfg.num_hidden_layers
    T = a.context
    print(f"[wild-attn] {a.model}  type={cfg.model_type}  L={L} "
          f"C={cfg.hidden_size}  T={T}  dtype={dtype}  ({time.time()-t0:.1f}s load)")

    blocks = pack_blocks(tokenizer, iter_val_texts(a.data_dir), a.sequences, T, a.pos0)
    print(f"[wild-attn] packed {blocks.numel():,} tokens into {a.sequences} blocks "
          f"(pos0={a.pos0})")

    vocab = max(int(getattr(cfg, "vocab_size", 0) or 0), int(blocks.max()) + 1)
    first_param = next(model.parameters())
    with torch.no_grad(), AttnCapture(model, T, vocab) as cap:
        for bi in range(a.sequences):
            ids = blocks[bi:bi + 1].to(first_param.device)
            cap.set_sequence(blocks[bi])
            model(input_ids=ids, output_attentions=True, use_cache=False)
            print(f"[wild-attn] sequence {bi + 1}/{a.sequences} ({time.time()-t0:.0f}s)")
        layers = cap.layers(blocks, tokenizer)
        token_sinks = cap.token_sinks(tokenizer)
        edge = cap.edge_profile(blocks, tokenizer)
        tok_pos = cap.token_by_position(
            tokenizer, [t["token_id"] for t in token_sinks.get("by_total", [])[:8]])

    if len(layers) != L:
        raise RuntimeError(f"captured {len(layers)} layers, expected {L} — "
                           "attention-module detection or the eager path is wrong")

    masses = [d["mass_pos0"] for d in layers]
    l_mid = max(1, (2 * L) // 3)
    # Calibration: under *uniform* causal attention key k is still attended by
    # every query q >= k, so early positions carry elevated mass for free.
    # mean_q A[q,0] = (1/T) * sum_{q<T} 1/(q+1). Mass at or below this is no
    # concentration at all.
    uniform_pos0 = sum(1.0 / (q + 1) for q in range(T)) / T
    out_doc = {
        "meta": {
            "model": a.model,
            "model_type": cfg.model_type,
            "num_layers": L,
            "hidden_size": cfg.hidden_size,
            "num_attention_heads": getattr(cfg, "num_attention_heads", None),
            "num_key_value_heads": getattr(cfg, "num_key_value_heads", None),
            "context": T,
            "pos0": a.pos0,
            "dtype": str(dtype),
            "num_samples": a.sequences,
            "tokens_probed": int(blocks.numel()),
            "corpus": a.data_dir,
            "content_min_q": CONTENT_MIN_Q,
            "profile_positions": [t for t in PROFILE_POSITIONS if t < T],
            "mid_layer": l_mid,
            "window": window_info(cfg),
            "statistic": "sink_mass[l] = mean_{b,h,q} A[b,h,q,0] (eager attention probs)",
        },
        "model": {
            "sink_mass_mean": sum(masses) / len(masses),
            "sink_mass_max": max(masses),
            "sink_mass_max_layer": int(masses.index(max(masses))),
            "sink_mass_mid": masses[l_mid],
            "sink_mass_q64_mean": sum(d["mass_pos0_q64"] for d in layers) / L,
            "sink_mass_headmax_mean": sum(d["mass_pos0_headmax"] for d in layers) / L,
            "entropy_mean": sum(d["entropy"] for d in layers) / L,
            "entropy_norm_mean": sum(d["entropy_norm"] for d in layers) / L,
            "top1_mean": sum(d["top1"] for d in layers) / L,
            "top8_mean": sum(d["top8"] for d in layers) / L,
            "mass_first4_mean": sum(d["mass_first4"] for d in layers) / L,
            "argmax_key_mid": layers[l_mid]["argmax_key"],
            "argmax_key_frac_pos0": sum(d["argmax_key"] == 0 for d in layers) / L,
            "uniform_pos0_baseline": uniform_pos0,
            "sink_mass_over_uniform": (sum(masses) / len(masses)) / uniform_pos0,
            "token_top10_total_share": token_sinks.get("top10_total_share"),
            "token_sink_top1": (token_sinks["by_occurrence"][0]["token"]
                                if token_sinks.get("by_occurrence") else None),
            "token_sink_top1_over_uniform": (
                token_sinks["by_occurrence"][0]["over_uniform"]
                if token_sinks.get("by_occurrence") else None),
        },
        "sink_mass": masses,
        "token_sinks": token_sinks,
        "edge_profile": edge,
        "token_by_position": tok_pos,
        "layers": layers,
    }
    m = out_doc["model"]
    print(f"[wild-attn] sink_mass mean={m['sink_mass_mean']:.4f} "
          f"max={m['sink_mass_max']:.4f}@L{m['sink_mass_max_layer']} "
          f"q64={m['sink_mass_q64_mean']:.4f} "
          f"headmax={m['sink_mass_headmax_mean']:.4f} "
          f"argmax@pos0={m['argmax_key_frac_pos0']:.2f} "
          f"({m['sink_mass_over_uniform']:.1f}x uniform)")
    if token_sinks.get("by_occurrence"):
        print(f"[wild-attn] token sinks, pos-0 excluded "
              f"(top10 token types absorb {m['token_top10_total_share']:.1%} of all mass)")
        print("           by mass/occurrence: " + ", ".join(
            f"{t['token']!r} {t['over_uniform']:.0f}x" for t in token_sinks["by_occurrence"][:5]))
        print("           by total share:     " + ", ".join(
            f"{t['token']!r} {t['mass_total']:.1%}" for t in token_sinks["by_total"][:5]))
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(out_doc, open(a.out, "w"), indent=1)
        print(f"[wild-attn] wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
