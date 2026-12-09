"""Sink-survey metrics on this repo's own checkpoints.

Computes the *same* statistics as ``scripts.wild_sink_probe`` (first-token RMS
over content-median RMS, cross-sample CV, g_t quantiles, amax) on the repo's
GPT checkpoints, writing the same JSON schema to the same directory with an
``inhouse-`` prefix, so the matched models trained here and the public models
can be compared in identical units.

Layer indices are block inputs 0..L-1 plus the input to the final norm at
index L (the public-model probe's last entry is the post-final-norm stream; both
are excluded from peak statistics).

    uv run python -m scripts.wild_sink_inhouse            # default tag set
    uv run python -m scripts.wild_sink_inhouse --tags an-r20d-van-d12-s42

It also replays the statistic across a run's saved revisions to get
the emergence axis; ``--steps all`` walks every checkpoint under each tag and
suffixes the output with the step, and ``--sink-mass`` adds the per-layer pos-0
attention mass (the functional sink), so its onset can be compared with the
magnitude sink's:

    uv run python -m scripts.wild_sink_inhouse --tags an-r26-van-d12-s42 \
        --steps all --sink-mass
"""

from __future__ import annotations

import argparse
import json
import os

import torch

from anchor_norm.gpt.models import GPT

OUTDIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "data", "wild_sink")
CONTENT_MIN_POS = 64
PROFILE_POSITIONS = [0, 1, 2, 3, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2047]

# Matched causal comparison, seed 42: RMSNorm, AnchorNorm and the unbounded model at d12,
# RMSNorm and AnchorNorm at d20.
DEFAULT_TAGS = [
    "an-r20d-van-d12-s42", "an-r20d-a1t-d12-s42", "an-r20d-ainf-d12-s42",
    "an-vanilla-d20-s42", "an-a1t-d20-s42",
]


@torch.no_grad()
def collect(model: GPT, batches: list[torch.Tensor]) -> tuple[list, list]:
    """Per-layer lists of per-sample-per-position RMS [N,T] and amax [N]."""
    L = model.config.num_layers
    rms_all: list[list[torch.Tensor]] = [[] for _ in range(L + 1)]
    amax_all: list[list[torch.Tensor]] = [[] for _ in range(L + 1)]

    def record(l: int, x: torch.Tensor) -> None:
        xf = x.float()
        rms_all[l].append(xf.pow(2).mean(-1).sqrt().cpu())
        amax_all[l].append(xf.abs().amax(dim=(1, 2)).cpu())

    for ids in batches:
        x = model.wte(ids)
        for i in range(L):
            record(i, x)
            x = model.blocks(
                x, layer_idx=i, norm_factory=model.norm_factory,
                norm_factory_attn=model.norm_factory_attn, pe_cache=model.pe_cache,
                pos_start=0, kv_cache=None,
            )
        record(L, x)
    return rms_all, amax_all


def quantiles(x: torch.Tensor, qs: list[float]) -> list[float]:
    return [float(v) for v in torch.quantile(x.float().flatten(), torch.tensor(qs))]


def layer_doc(r: torch.Tensor, amax: torch.Tensor, T: int) -> dict:
    r0 = r[:, 0]
    content = r[:, CONTENT_MIN_POS:]
    med = float(content.median())
    g = r[:, 1:] / r[:, :1]
    gq = quantiles(g, [0.01, 0.50, 0.95, 0.99])
    argmax = r.argmax(dim=1)
    return {
        "rms0_mean": float(r0.mean()),
        "rms0_cv": float(r0.std(unbiased=False) / r0.mean()),
        "rms_content_med": med,
        "rms_content_p99": quantiles(content, [0.99])[0],
        "rms_max_mean": float(r.amax(dim=1).mean()),
        "sink_ratio_bos": float(r0.mean()) / med,
        "sink_ratio_max": float(r.amax(dim=1).mean()) / med,
        "argmax_frac_pos0": float((argmax == 0).float().mean()),
        "argmax_frac_pos_lt4": float((argmax < 4).float().mean()),
        "g_p01": gq[0], "g_p50": gq[1], "g_p95": gq[2], "g_p99": gq[3],
        "g_max": float(g.max()), "g_min": float(g.min()),
        "g_frac_1nat": float((g.log().abs() <= 1).float().mean()),
        "rms0_over_max_mean": float((r0 / r.amax(dim=1)).mean()),
        "amax_mean": float(amax.mean()),
        "profile": [float(r[:, t].mean()) for t in PROFILE_POSITIONS if t < T],
    }


def steps_for(tag: str, spec: str) -> list[int | None]:
    """Resolve --steps into the list of checkpoint steps to probe for one tag."""
    if spec == "latest":
        return [None]
    ckpt_dir = GPT.checkpoint_dir(tag)
    saved = sorted(int(f[5:11]) for f in os.listdir(ckpt_dir) if f.endswith(".pt"))
    if spec == "all":
        return list(saved)
    want = [int(s) for s in spec.split(",")]
    missing = [s for s in want if s not in saved]
    if missing:
        raise SystemExit(f"{tag}: no checkpoint at step(s) {missing} (have {saved})")
    return want


@torch.no_grad()
def sink_mass(model: GPT, ids: torch.Tensor) -> list[float]:
    """Per-layer pos-0 attention mass, via the SDPA-fidelity-validated recompute in
    ``scripts.streaming_eval``. One sequence is enough: the quantity is a
    mean over B*H*queries and is stable across batches."""
    from scripts.streaming_eval import eval_sinkmass
    return eval_sinkmass(model, ids[0], ids.shape[1])["sink_mass"]


def main() -> int:
    p = argparse.ArgumentParser(description="sink-survey metrics on this repo's checkpoints")
    p.add_argument("--tags", nargs="*", default=DEFAULT_TAGS)
    p.add_argument("--batches", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--device", default="cpu")
    p.add_argument("--steps", default="latest",
                   help="'latest' (default), 'all' (every saved revision — the "
                        "training-dynamics emergence axis), or comma-separated step numbers")
    p.add_argument("--packing", default="bestfit", choices=("bestfit", "stream"),
                   help="probe input packing; must match how the model was trained. "
                        "'stream' puts arbitrary content at position 0 (no-BOS models)")
    p.add_argument("--sink-mass", action="store_true",
                   help="also record per-layer pos-0 attention mass (the functional "
                        "sink; its onset is compared with the magnitude sink's)")
    a = p.parse_args()

    from anchor_norm.gpt.configs import TokenizerConfig
    from anchor_norm.gpt.datasets import BestFitPackingLoader, ClimbMixDataset
    from anchor_norm.gpt.tokenizer import RustBPETokenizer

    tokenizer = RustBPETokenizer.from_directory(TokenizerConfig())
    ds = ClimbMixDataset(tokenizer, "val")

    for tag in a.tags:
      for step in steps_for(tag, a.steps):
        model, _, meta = GPT.load(tag, step, a.device)
        model = model.float().eval()
        cfg = model.config
        T = cfg.seq_len
        # Re-seed the loader per checkpoint so every revision of every model sees the
        # identical evaluation batches — the emergence curves must differ because the
        # models differ, not because the probe data moved.
        loader = iter(BestFitPackingLoader(ds, a.batch_size, T, device=a.device,
                                           packing=a.packing))
        batches = []
        for _ in range(a.batches):
            ids, _, _ = next(loader)
            if a.packing == "bestfit":
                assert (ids[:, 0] == tokenizer.get_bos_token_id()).all()
            # The loader yields views into a reused buffer; without the clone
            # every accumulated batch would alias the last one.
            ids = ids.clone()
            batches.append(ids)
        rms_all, amax_all = collect(model, batches)
        L = cfg.num_layers
        layers = [layer_doc(torch.cat(rms_all[l]), torch.cat(amax_all[l]), T)
                  for l in range(L + 1)]
        peak = max(layers[:L], key=lambda d: d["sink_ratio_bos"])
        l_mid = max(1, (2 * L) // 3)
        doc = {
            "meta": {
                "model": tag, "model_type": "anchor_norm_gpt",
                "step": meta.get("step", step), "val_bpb": meta.get("val_bpb"),
                "num_layers": L, "hidden_size": cfg.dim_embd,
                "context": T, "pos0": "bos" if a.packing == "bestfit" else "packed",
                "packing": a.packing, "dtype": "torch.float32",
                "num_samples": a.batches * a.batch_size,
                "tokens_probed": a.batches * a.batch_size * T,
                "corpus": "climbmix-val (BestFitPackingLoader)",
                "content_min_pos": CONTENT_MIN_POS,
                "profile_positions": [t for t in PROFILE_POSITIONS if t < T],
                "mid_layer": l_mid,
                "pre_norm": cfg.pre_norm,
                "anchor_bound": getattr(cfg, "anchor_bound", None),
            },
            "model": {
                # Last-3 is the reported statistic for matched-pair comparisons; the peak
                # below is kept for the public-model survey, where the question is "does a
                # sink exist anywhere" rather than "how do two matched models differ". A max
                # is an argmax: it reads a different layer for each model and is biased
                # upward by depth, so it cannot compare models or depths.
                "sink_ratio_bos_last3": sum(d["sink_ratio_bos"] for d in layers[L - 3:L]) / 3,
                "sink_ratio_bos_peak": peak["sink_ratio_bos"],
                "sink_ratio_bos_peak_layer": layers.index(peak),
                "sink_ratio_max_peak": max(d["sink_ratio_max"] for d in layers[:L]),
                "rms0_cv_at_peak": peak["rms0_cv"],
                "g_frac_1nat_min": min(d["g_frac_1nat"] for d in layers[:L]),
                "argmax_frac_pos0_mid": layers[l_mid]["argmax_frac_pos0"],
            },
            "layers": layers,
        }
        if a.sink_mass:
            sm = sink_mass(model, batches[0])
            doc["model"]["sink_mass_last3"] = sum(sm[-3:]) / 3
            doc["model"]["sink_mass_mean"] = sum(sm) / len(sm)
            doc["model"]["sink_mass_max"] = max(sm)
            doc["sink_mass"] = sm
        suffix = "" if step is None else f"-step{doc['meta']['step']:06d}"
        out = os.path.join(OUTDIR, f"inhouse-{tag}{suffix}.json")
        os.makedirs(OUTDIR, exist_ok=True)
        json.dump(doc, open(out, "w"), indent=1)
        m = doc["model"]
        # Print the last-3 values first: they are what the paper reports. Mean and max
        # mass are labelled explicitly so one is never read as the other.
        extra = (f" mass_last3={m['sink_mass_last3']:.4f} mass_max={m['sink_mass_max']:.4f}"
                 if a.sink_mass else "")
        print(f"[inhouse] {tag}@{doc['meta']['step']}: "
              f"amp_last3={m['sink_ratio_bos_last3']:.2f} "
              f"amp_peak={m['sink_ratio_bos_peak']:.1f}@L{m['sink_ratio_bos_peak_layer']}"
              f"{extra} -> {out}")
    return 0


if __name__ == "__main__":
    sys_exit = main()
    raise SystemExit(sys_exit)
