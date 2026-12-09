"""Matrix entropy, spectral dominance, and norm equalization of the residual stream.

Tests two cheap predictions that follow from Queipo-de-Llano et al., "Attention Sinks and
Compression Valleys in LLMs are Two Sides of the Same Coin" (arXiv:2510.06477, ICLR 2026),
on matched RMSNorm/AnchorNorm pairs trained in this repo.

**Valley depth: AnchorNorm should have a shallower compression valley and a lower DomRatio.**
Their compression metric is the *matrix-based entropy* of the representation matrix
`X ∈ R^{T×d}` (rows = token representations at one layer):

    H(X) = -Σ_j p_j log p_j ,   p_j = σ_j² / ||X||_F²

and their Theorem 1 bounds it through the anchor's share of the squared norm mass:

    M = ||x_0||²,  R = Σ_{i≠0}||x_i||²,  α = (1/R) Σ_{i≠0} (x_0·x_i)²/||x_0||²
    c = M/R,  p = (c+α)/(c+1)
    σ_1² ≥ M + αR        (Thm 1)
    H(X) ≤ -p log p - (1-p) log(1-p) + (1-p) log(r-1)      (Cor 2)

`c` is the `sink_ratio_bos` used here, in their units, so this measures whether the smaller
sink under AnchorNorm shows up as the flatter valley the theorem *permits*. It only permits
it: Thm 1 is a lower bound on σ_1², so this is a real test, not a corollary.

AnchorNorm's mechanism makes a sharper prediction than the entropy one, and it is measured
here too: if AnchorNorm works because amplitude no longer has to **hijack a direction**
to survive the read, then AnchorNorm models should show lower *pointwise* concentration
at the anchor as well, measured by Li et al.'s DomRatio(h) = max_j|h_j| / mean_k|h_k|. If
DomRatio is unchanged while the sink ratio drops, that mechanism is not supported.

**Late norm equalization should be weaker under AnchorNorm.** They find models
spend the last ~15% of depth equalizing token norms, and that they do it by *boosting
content-token norms* rather than collapsing the anchor's. An AnchorNorm model never
built the dominance, so it should need less of the correction. It reports the BOS and
mean-content L2 norms per layer (their Fig. 7) plus which mode the equalization takes.

Singular values come from a Gram matrix rather than a full SVD of the T×d matrix —
identical spectrum, far cheaper, which is what keeps this CPU-only and able to run
alongside a training job. It takes whichever side is smaller: `XᵀX` (d×d) when d<T, else
`XXᵀ` (T×T). The two share every nonzero eigenvalue, so the entropy, `p_1` and the
numerical rank are unchanged; it only matters for wide models, where d≫T would otherwise
make the eigendecomposition the whole cost.

**Public checkpoints (`--hf-model`).** The same statistics over a HuggingFace model's
`output_hidden_states`, which are the block inputs 0..L-1 plus the final hidden state —
the same indexing the in-house path uses. Text packing, context and `pos0` match
`wild_sink_probe` so `c_norm_ratio` is directly comparable to that probe's
`sink_ratio_bos`, i.e. to the survey's amplitude axis. The survey itself measures
amplitude and attention mass on public models but no representation statistic; this path
lets a mid-network magnitude hump be checked against the valley.

    uv run python -m scripts.compression_valley                  # the default panel
    uv run python -m scripts.compression_valley --tags an-a1t-d20-s42
    uv run python -m scripts.compression_valley --hf-model /path/to/OLMo2-1B-Base
"""

from __future__ import annotations

import argparse
import json
import math
import os

import torch

from anchor_norm.gpt.models import GPT

OUTDIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "data", "compression_valley")
CONTENT_MIN_POS = 64

# Matched RMSNorm/AnchorNorm pairs spanning depth and activation. d20 is the sensitive
# test: d8 sits at c ≈ 0.2 where the Cor-2 bound is loose, while depth grows the sink.
DEFAULT_TAGS = [
    "an-r20d-van-d12-s42",        "an-r20d-a1t-d12-s42",         # d12 ReLU²
    "an-vanilla-d20-s42",         "an-a1t-d20-s42",              # d20 ReLU²
    "an-rp37-relu2-van-d8-bs32-s42", "an-rp37-relu2-a1t-d8-bs32-s42",  # d8 ReLU²
    "an-rp36-van-d8-bs32-s42",    "an-rp36-a1t-d8-bs32-s42",     # d8 SwiGLU (gated)
]


@torch.no_grad()
def layer_stats(x: torch.Tensor) -> dict:
    """All stream statistics for one layer's stream `x` [B, T, C]."""
    xf = x.float()
    B, T, C = xf.shape

    # --- valley: matrix entropy, per sample, via the Gram spectrum --------------
    ents, ent_norms, anis, bounds, cs, alphas = [], [], [], [], [], []
    for b in range(B):
        Xb = xf[b]                                     # [T, C]
        # Smaller side wins: XᵀX and XXᵀ share every nonzero eigenvalue, so H, p_1 and
        # the rank are identical either way. At C=5120, T=2048 this is ~15x less work.
        G = (Xb.T @ Xb) if C <= T else (Xb @ Xb.T)     # eigvals = σ²
        lam = torch.linalg.eigvalsh(G).clamp_min(0)
        tot = lam.sum()
        if tot <= 0:
            continue
        p = lam / tot
        nz = p[p > 0]
        H = float(-(nz * nz.log()).sum())
        r = int((lam > lam.max() * 1e-10).sum())       # numerical rank
        ents.append(H)
        ent_norms.append(H / math.log(C) if C > 1 else 0.0)
        anis.append(float(p.max()))                    # p_1

        # --- their Thm 1 / Cor 2 inputs, computed directly (not converted) ------
        sq = Xb.pow(2).sum(-1)                         # ||x_i||² per token [T]
        M = float(sq[0])
        R = float(sq[1:].sum())
        if R > 0 and M > 0:
            dots = (Xb[1:] @ Xb[0])                    # x_0 · x_i
            alpha = float((dots.pow(2).sum()) / (M * R))
            alpha = min(max(alpha, 0.0), 1.0)
            c = M / R
            pp = (c + alpha) / (c + 1.0)
            pp = min(max(pp, 1e-12), 1 - 1e-12)
            bound = (-pp * math.log(pp) - (1 - pp) * math.log(1 - pp)
                     + (1 - pp) * math.log(max(r - 1, 1)))
            cs.append(c); alphas.append(alpha); bounds.append(bound)

    def mean(v):
        return float(sum(v) / len(v)) if v else float("nan")

    # --- DomRatio (Li et al.), pointwise directional concentration -------------
    a = xf.abs()
    dom = (a.amax(-1) / a.mean(-1).clamp_min(1e-9))     # [B, T]
    dom_pos0 = float(dom[:, 0].mean())
    dom_content = float(dom[:, CONTENT_MIN_POS:].median())

    # --- norm equalization (their Fig. 7), in L2 units -------------------------
    l2 = xf.pow(2).sum(-1).sqrt()                       # [B, T]
    bos_norm = float(l2[:, 0].mean())
    content_norm = float(l2[:, CONTENT_MIN_POS:].mean())

    return {
        "entropy": mean(ents),
        "entropy_normalized": mean(ent_norms),
        "entropy_bound": mean(bounds),
        "anisotropy_p1": mean(anis),
        "c_norm_ratio": mean(cs),
        "alpha": mean(alphas),
        "dom_ratio_pos0": dom_pos0,
        "dom_ratio_content": dom_content,
        "dom_ratio_rel": dom_pos0 / max(dom_content, 1e-9),
        "bos_l2": bos_norm,
        "content_l2": content_norm,
        "norm_ratio": bos_norm / max(content_norm, 1e-9),
    }


@torch.no_grad()
def run(model: GPT, batches: list[torch.Tensor]) -> list[dict]:
    """Per-layer stats at block inputs 0..L-1 plus the final-norm input at index L."""
    L = model.config.num_layers
    acc: list[list[dict]] = [[] for _ in range(L + 1)]
    for ids in batches:
        x = model.wte(ids)
        for i in range(L):
            acc[i].append(layer_stats(x))
            x = model.blocks(
                x, layer_idx=i, norm_factory=model.norm_factory,
                norm_factory_attn=model.norm_factory_attn, pe_cache=model.pe_cache,
                pos_start=0, kv_cache=None,
            )
        acc[L].append(layer_stats(x))
    keys = acc[0][0].keys()
    return [{k: float(sum(d[k] for d in ds) / len(ds)) for k in keys} for ds in acc]


@torch.no_grad()
def run_hf(model, blocks: torch.Tensor, device: str, batch_size: int, L: int) -> list[dict]:
    """Same per-layer stats over a HuggingFace model's hidden states.

    ``output_hidden_states`` returns L+1 tensors: the embedding output (= block 0's
    input) and each block's output, so index i is exactly what the in-house ``run``
    calls layer i. Batches are freed as they are consumed -- at 64 layers and C=5120 the
    full stack of hidden states is several GB.
    """
    acc: list[list[dict]] = [[] for _ in range(L + 1)]
    n = blocks.shape[0]
    for i in range(0, n, batch_size):
        ids = blocks[i:i + batch_size].to(device)
        out = model(input_ids=ids, output_hidden_states=True, use_cache=False)
        hs = out.hidden_states
        assert len(hs) == L + 1, f"expected {L + 1} hidden states, got {len(hs)}"
        for l, x in enumerate(hs):
            acc[l].append(layer_stats(x))
        del out, hs, ids
        print(f"[cv]   batch {i // batch_size + 1}/{-(-n // batch_size)}", flush=True)
    keys = acc[0][0].keys()
    return [{k: float(sum(d[k] for d in ds) / len(ds)) for k in keys} for ds in acc]


def equalization(layers: list[dict], L: int) -> dict:
    """Norm equalization: does the model undo anchor dominance late, and how?

    Their claim is that equalization happens by *boosting content norms* rather than
    collapsing the anchor's. It locates the dominance peak and compares both norms
    there against the final layer, so the mode is read off rather than assumed.
    """
    peak_l = max(range(L), key=lambda i: layers[i]["norm_ratio"])
    pk, fin = layers[peak_l], layers[L]
    content_gain = fin["content_l2"] / max(pk["content_l2"], 1e-9)
    bos_change = fin["bos_l2"] / max(pk["bos_l2"], 1e-9)
    if content_gain > 1.2 and bos_change > 0.8:
        mode = "boost_content"
    elif bos_change < 0.8 and content_gain <= 1.2:
        mode = "collapse_bos"
    elif content_gain > 1.2 and bos_change <= 0.8:
        mode = "both"
    else:
        mode = "none"
    return {
        "peak_layer": peak_l,
        "ratio_peak": pk["norm_ratio"], "ratio_final": fin["norm_ratio"],
        "bos_l2_peak": pk["bos_l2"], "bos_l2_final": fin["bos_l2"],
        "content_l2_peak": pk["content_l2"], "content_l2_final": fin["content_l2"],
        "content_gain": content_gain, "bos_change": bos_change,
        "equalization_factor": pk["norm_ratio"] / max(fin["norm_ratio"], 1e-9),
        "mode": mode,
    }


def emit(tag: str, layers: list[dict], L: int, meta: dict) -> dict:
    """Assemble and write the per-model document. Shared by both paths so the in-house
    and public JSONs carry the same keys and can be read by one loader."""
    mid_lo, mid_hi = int(0.2 * L), max(int(0.85 * L), int(0.2 * L) + 1)
    mid = layers[mid_lo:mid_hi]
    doc = {
        "meta": {**meta, "num_layers": L, "mid_band": [mid_lo, mid_hi],
                 "content_min_pos": CONTENT_MIN_POS},
        "model": {
            # valley: the floor is the discriminating number
            "entropy_min": min(d["entropy"] for d in layers[:L]),
            "entropy_min_layer": min(range(L), key=lambda i: layers[i]["entropy"]),
            "entropy_mid_mean": sum(d["entropy"] for d in mid) / len(mid),
            "entropy_normalized_min": min(d["entropy_normalized"] for d in layers[:L]),
            "entropy_bound_min": min(d["entropy_bound"] for d in layers[:L]),
            "anisotropy_p1_max": max(d["anisotropy_p1"] for d in layers[:L]),
            "c_norm_ratio_max": max(d["c_norm_ratio"] for d in layers[:L]),
            # pointwise concentration (the mechanism check)
            "dom_ratio_pos0_max": max(d["dom_ratio_pos0"] for d in layers[:L]),
            "dom_ratio_rel_max": max(d["dom_ratio_rel"] for d in layers[:L]),
            # norm equalization
            "norm_ratio_max": max(d["norm_ratio"] for d in layers[:L]),
            **{f"eq_{k}": v for k, v in equalization(layers, L).items()},
        },
        "layers": layers,
    }
    os.makedirs(OUTDIR, exist_ok=True)
    json.dump(doc, open(os.path.join(OUTDIR, f"{tag}.json"), "w"), indent=1)
    m = doc["model"]
    print(f"[cv] {tag:<32} H_min={m['entropy_min']:6.3f} (bound {m['entropy_bound_min']:6.3f}) "
          f"@L{m['entropy_min_layer']:<2} p1={m['anisotropy_p1_max']:.4f} "
          f"c={m['c_norm_ratio_max']:.4f} DomRel={m['dom_ratio_rel_max']:6.2f} "
          f"normRatio={m['norm_ratio_max']:6.2f}->{m['eq_ratio_final']:.2f} "
          f"({m['eq_mode']})", flush=True)
    return doc


def run_public(path: str, a) -> None:
    """Valley statistics for one local HuggingFace checkpoint.

    Loading mirrors ``wild_sink_probe`` exactly -- same AutoModel fallback for multimodal
    wrappers, same ``get_text_config()``, same packing and context -- so ``c_norm_ratio``
    here and ``sink_ratio_bos`` there are the same quantity on the same tokens.
    """
    import time

    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

    from scripts.wild_sink_probe import iter_val_texts, pack_blocks

    t0 = time.time()
    device = a.device
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(path)
    try:
        model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype)
    except ValueError:
        model = AutoModel.from_pretrained(path, dtype=dtype)
    model.to(device).eval()
    cfg = model.config.get_text_config()
    L, C = cfg.num_hidden_layers, cfg.hidden_size
    tag = os.path.basename(path.rstrip("/"))
    print(f"[cv] {tag}: L={L} C={C} T={a.context} dtype={dtype} "
          f"({time.time() - t0:.0f}s load)", flush=True)

    n = a.batches * a.batch_size
    blocks = pack_blocks(tokenizer, iter_val_texts(a.data_dir), n, a.context, a.pos0)
    layers = run_hf(model, blocks, device, a.batch_size, L)
    emit(tag, layers, L, {
        "model": tag, "path": path, "source": "huggingface",
        "model_type": cfg.model_type, "hidden_size": C, "context": a.context,
        "pos0": a.pos0, "dtype": str(dtype), "num_samples": n,
        "corpus": a.data_dir,
    })


def main() -> int:
    p = argparse.ArgumentParser(description="Compression valley + norm equalization")
    p.add_argument("--tags", nargs="*", default=None,
                   help="in-house checkpoint tags (default panel if neither flag is given)")
    p.add_argument("--hf-model", nargs="*", default=[],
                   help="paths to local HuggingFace checkpoints")
    p.add_argument("--batches", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--device", default="cpu")
    p.add_argument("--packing", default="bestfit", choices=("bestfit", "stream"))
    # --- public-checkpoint options, matched to wild_sink_probe's defaults ---------
    p.add_argument("--context", type=int, default=2048)
    p.add_argument("--pos0", choices=("packed", "sep"), default="packed")
    p.add_argument("--data-dir", default=os.environ.get(
        "ANCHOR_NORM_DATA_DIR", os.path.expanduser("~/.cache/anchor_norm/climbmix-400b-parquets")))
    a = p.parse_args()

    for path in a.hf_model:
        run_public(path, a)
    if a.tags is None:
        a.tags = [] if a.hf_model else DEFAULT_TAGS

    if not a.tags:
        return 0

    from anchor_norm.gpt.configs import TokenizerConfig
    from anchor_norm.gpt.datasets import BestFitPackingLoader, ClimbMixDataset
    from anchor_norm.gpt.tokenizer import RustBPETokenizer

    tokenizer = RustBPETokenizer.from_directory(TokenizerConfig())

    for tag in a.tags:
        model, _, meta = GPT.load(tag, None, a.device)
        model = model.float().eval()
        cfg = model.config
        T, L = cfg.seq_len, cfg.num_layers
        # A fresh dataset per tag. ClimbMixDataset's iterator advances through the
        # validation set, so one `ds` shared across tags would hand each model different
        # documents; a fresh one gives every model the same text. Unmatched text moves
        # H_min by ~2% and dom_ratio_rel by ~13%.
        ds = ClimbMixDataset(tokenizer, "val")
        loader = iter(BestFitPackingLoader(ds, a.batch_size, T, device=a.device,
                                           packing=a.packing))
        batches = []
        for _ in range(a.batches):
            ids, _, _ = next(loader)
            if a.packing == "bestfit":
                assert (ids[:, 0] == tokenizer.get_bos_token_id()).all()
            batches.append(ids.clone())

        layers = run(model, batches)
        emit(tag, layers, L, {
            "model": tag, "step": meta.get("step"), "val_bpb": meta.get("val_bpb"),
            "source": "in-house", "hidden_size": cfg.dim_embd, "context": T,
            "pre_norm": cfg.pre_norm, "anchor_bound": getattr(cfg, "anchor_bound", None),
            "mlp_activation": getattr(cfg, "mlp_activation", None),
            "packing": a.packing, "num_samples": a.batches * a.batch_size,
        })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
