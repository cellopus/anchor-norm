"""Structural-vs-semantic attention probe on this repo's own checkpoints.

The public-model survey (``scripts.wild_sink_attn`` + ``scripts.wild_dissociation --edges``)
shows that public models carry two separable attention sinks: a **structural** one at
position 0 (stable across sequences carrying different tokens, cv 0.01-0.19) whose
strength tracks norm placement, and a **semantic** one on designated tokens
(chiefly EOS) that is position-independent and does *not* track norm placement.

This script runs the identical statistics on the models trained here, to test the step
the paper's claim rests on: AnchorNorm should keep the valve **structural at
position 0** while removing the magnitude that accretes there -- as opposed to
relocating it onto token identity, which is what the write-norm families do.

These models use SDPA, which discards attention probabilities, so they are
recomputed with the fidelity-validated helper in ``scripts.streaming_eval``
and fed into the same accumulator as the HF path.

Two input conditions, because this repo's packing always puts ``<|bos|>`` at position 0:

  * ``--pos0 bos``    -- BOS at position 0 (matches training and the published
    ``sink_mass`` numbers). The cross-sequence cv test is degenerate here (the
    token never varies), but this is the deployment-realistic valve measurement.
  * ``--pos0 packed`` -- raw stream chunked so position 0 holds arbitrary
    content, matching the public-model protocol exactly. This is the condition that
    can tell structural from token-driven. It is out-of-distribution for these
    models, which always saw BOS at position 0 in training.

    uv run python -m scripts.inhouse_attn_probe --pos0 packed
    uv run python -m scripts.inhouse_attn_probe --tags an-r26-a1t-d12-s42 --pos0 bos
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch

from anchor_norm.gpt.models import GPT
from scripts.wild_sink_attn import AttnCapture
from scripts.wild_sink_probe import DEFAULT_DATA_DIR, iter_val_texts

OUTDIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "data", "wild_attn")

# Matched causal comparison of two geometries, RMSNorm and AnchorNorm: d12 with 3 seeds,
# plus the d20 (0.48B) pair. The `ainf` tags keep their original names, but their launcher
# passed no --anchor-bound, so they trained the default A=1: an AnchorNorm replicate, not
# the unbounded model.
DEFAULT_TAGS = [
    "an-r26-van-d12-s42", "an-r26-van-d12-s123", "an-r26-van-d12-s456",
    "an-r26-a1t-d12-s42", "an-r26-a1t-d12-s123", "an-r26-a1t-d12-s456",
    "an-r26-ainf-d12-s42", "an-r26-ainf-d12-s123", "an-r26-ainf-d12-s456",
    "an-r26-van-d20-s42", "an-r26-a1t-d20-s42",
]


def blocks_bos(tokenizer, cfg, n_seq: int, device: str) -> torch.Tensor:
    """BOS-aligned packing -- the loader the models were trained with.

    Distinct sequences must come from the *rows of one batch*: on the validation
    split the loader restarts each iteration, so consecutive ``next()`` calls
    return the identical batch (rows within a batch are distinct, successive
    batches are not).
    """
    from anchor_norm.gpt.datasets import BestFitPackingLoader, ClimbMixDataset
    ds = ClimbMixDataset(tokenizer, "val")
    loader = iter(BestFitPackingLoader(ds, n_seq, cfg.seq_len, device="cpu"))
    ids, _, _ = next(loader)
    assert (ids[:, 0] == tokenizer.get_bos_token_id()).all()
    if len({tuple(r.tolist()) for r in ids}) != ids.shape[0]:
        raise RuntimeError("BOS loader returned duplicate sequences")
    return ids


def blocks_packed(tokenizer, cfg, n_seq: int, data_dir: str) -> torch.Tensor:
    """Raw stream chunked with no BOS realignment, so position 0 holds arbitrary
    content -- the public-model protocol, which is what makes the cv test meaningful."""
    sep = tokenizer.get_bos_token_id()
    need = n_seq * cfg.seq_len
    buf: list[int] = []
    for text in iter_val_texts(data_dir):
        buf.extend(tokenizer.encode(text))
        buf.append(sep)
        if len(buf) >= need:
            break
    if len(buf) < need:
        raise RuntimeError(f"corpus too small: {len(buf)} < {need}")
    return torch.tensor(buf[:need], dtype=torch.long).view(n_seq, cfg.seq_len)


@torch.no_grad()
def probe(model, ids: torch.Tensor, cap: AttnCapture) -> None:
    """One sequence: capture each layer's attention input, recompute the
    probabilities SDPA fused away, and fold them into the accumulator."""
    from scripts.streaming_eval import attention_weights, ensure_rope
    dev = next(model.parameters()).device
    T = ids.shape[-1]
    ensure_rope(model, T)
    grabbed: list[tuple] = []

    def hook(_mod, args, kwargs):
        grabbed.append((args[0], int(args[1]), int(args[3]), kwargs.get("qk_norm")))

    h = model.blocks.attns.register_forward_pre_hook(hook, with_kwargs=True)
    try:
        model(ids.view(1, T).to(dev))
    finally:
        h.remove()
    attn = model.blocks.attns
    for x_in, li, pos_start, qk_norm in grabbed:
        A, _ = attention_weights(x_in, attn.w_qkv[li], attn.num_heads, attn.dim_head,
                                 model.pe_cache, pos_start, qk_norm)
        cap.accumulate(li, A.float())
        del A


def main() -> int:
    p = argparse.ArgumentParser(description="structural/semantic attention probe, repo checkpoints")
    p.add_argument("--tags", nargs="*", default=DEFAULT_TAGS)
    p.add_argument("--sequences", type=int, default=8)
    p.add_argument("--pos0", choices=("bos", "packed"), default="packed")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    a = p.parse_args()

    from anchor_norm.gpt.configs import TokenizerConfig
    from anchor_norm.gpt.tokenizer import RustBPETokenizer
    tokenizer = RustBPETokenizer.from_directory(TokenizerConfig())

    os.makedirs(OUTDIR, exist_ok=True)
    for tag in a.tags:
        try:
            model, _, meta = GPT.load(tag, None, a.device)
        except Exception as exc:                      # missing checkpoint
            print(f"[inhouse-attn] SKIP {tag}: {exc}")
            continue
        model = model.float().eval()
        cfg = model.config
        blocks = (blocks_bos(tokenizer, cfg, a.sequences, a.device) if a.pos0 == "bos"
                  else blocks_packed(tokenizer, cfg, a.sequences, a.data_dir))
        cap = AttnCapture(None, cfg.seq_len, tokenizer.get_vocab_size())
        for i in range(blocks.shape[0]):
            cap.set_sequence(blocks[i])
            probe(model, blocks[i], cap)
        layers = cap.layers(blocks, tokenizer)
        token_sinks = cap.token_sinks(tokenizer)
        edge = cap.edge_profile(blocks, tokenizer)
        # BOS is always queried: it is the token this packing pins to position 0,
        # so its mass at *other* positions is what separates "the token" from
        # "the position" as the carrier of the valve.
        want = [t["token_id"] for t in token_sinks.get("by_total", [])[:8]]
        bos_id = tokenizer.get_bos_token_id()
        if bos_id not in want:
            want.append(bos_id)
        tok_pos = cap.token_by_position(tokenizer, want)
        L = cfg.num_layers
        masses = [d["mass_pos0"] for d in layers]
        T = cfg.seq_len
        uniform_pos0 = sum(1.0 / (q + 1) for q in range(T)) / T
        doc = {
            "meta": {
                "model": tag, "model_type": "anchor_norm_gpt",
                "step": meta.get("step"), "val_bpb": meta.get("val_bpb"),
                "num_layers": L, "hidden_size": cfg.dim_embd,
                "num_attention_heads": getattr(cfg, "num_heads", None),
                "context": T, "pos0": a.pos0, "dtype": "torch.float32",
                "num_samples": a.sequences, "tokens_probed": int(blocks.numel()),
                "corpus": a.data_dir, "content_min_q": 64,
                "pre_norm": cfg.pre_norm,
                "anchor_bound": getattr(cfg, "anchor_bound", None),
                "statistic": "sink_mass[l] = mean_{b,h,q} A[b,h,q,0] (recomputed probs)",
            },
            "model": {
                "sink_mass_mean": sum(masses) / L,
                "sink_mass_max": max(masses),
                "sink_mass_max_layer": int(masses.index(max(masses))),
                "sink_mass_q64_mean": sum(d["mass_pos0_q64"] for d in layers) / L,
                "sink_mass_headmax_mean": sum(d["mass_pos0_headmax"] for d in layers) / L,
                "entropy_mean": sum(d["entropy"] for d in layers) / L,
                "entropy_norm_mean": sum(d["entropy_norm"] for d in layers) / L,
                "top1_mean": sum(d["top1"] for d in layers) / L,
                "top8_mean": sum(d["top8"] for d in layers) / L,
                "mass_first4_mean": sum(d["mass_first4"] for d in layers) / L,
                "argmax_key_frac_pos0": sum(d["argmax_key"] == 0 for d in layers) / L,
                "uniform_pos0_baseline": uniform_pos0,
                "sink_mass_over_uniform": (sum(masses) / L) / uniform_pos0,
                "token_top10_total_share": token_sinks.get("top10_total_share"),
            },
            "sink_mass": masses,
            "token_sinks": token_sinks,
            "edge_profile": edge,
            "token_by_position": tok_pos,
            "layers": layers,
        }
        suffix = "" if a.pos0 == "packed" else f"-{a.pos0}"
        out = os.path.join(OUTDIR, f"inhouse-{tag}{suffix}.json")
        json.dump(doc, open(out, "w"), indent=1)
        e0 = edge["leading"][0]
        print(f"[inhouse-attn] {tag:<24} pos0={doc['model']['sink_mass_mean']:.4f} "
              f"cv={e0['mass_cv'] if e0['mass_cv'] is None else round(e0['mass_cv'], 3)} "
              f"tok10={doc['model']['token_top10_total_share']:.1%} -> {os.path.basename(out)}")
        del model
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())
