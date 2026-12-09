"""Architecture inventory of the local public checkpoints.

The sink and attention surveys score public checkpoints against *architectural*
axes: norm placement, QK norm, attention window, BOS convention. This script walks
the ``<family>/<model>/`` checkpoint folders under ``$ANCHOR_NORM_HF_DIR`` and writes
``data/wild_inventory.json``, which ``wild_sink_fleet.enumerate_models`` reads to
assign cohorts. Every axis is derived from the checkpoint itself, so cohort
membership is a measurement rather than an assertion:

  * **config.json** — sizes, heads, vocab, sliding window, RoPE, softcapping.
    ``text_config`` is unwrapped so multimodal releases report their text tower.
  * **safetensors headers** — parameter *names* (never weights, so this is
    fast and needs no GPU) give norm placement and QK-norm presence directly,
    and parameter *shapes* give exact parameter counts.

Norm placement is read off layer 0's norm parameters:

  ``pre``       ``input_layernorm`` + ``post_attention_layernorm`` (HF's
                "post_attention" is the *pre-MLP* norm) — magnitude is erased at
                every sublayer read, so residual magnitude is free to grow.
  ``write``     no ``input_layernorm``; ``post_attention_layernorm`` +
                ``post_feedforward_layernorm`` normalize sublayer *outputs*
                before the residual add (OLMo-2/3) — magnitude is priced.
  ``sandwich``  both: pre-norm on the read and a norm on the write
                (Gemma-2/3), a third cell besides pre and write.

    uv run python -m scripts.wild_inventory              # markdown summary
    uv run python -m scripts.wild_inventory --full       # every checkpoint
    uv run python -m scripts.wild_inventory --json       # rewrite the JSON only
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import struct

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Public checkpoints, as <family>/<model> folders.
STORE = os.environ.get("ANCHOR_NORM_HF_DIR", os.path.expanduser("~/.cache/anchor_norm/hf_models"))
OUT_JSON = os.path.join(REPO, "data", "wild_inventory.json")

# Directories under STORE that hold this repo's own training runs rather than public
# checkpoints; the inventory skips them. Add any local run directories here.
INHOUSE = {"anchor_norm"}

# Weight-name prefixes that belong to a non-text tower (multimodal releases).
NON_TEXT = ("vision_tower", "vision_model", "multi_modal_projector", "vision_encoder")


# ----------------------------------------------------------------------------- weights

def weight_header(model_dir: str) -> tuple[dict[str, dict], str, int]:
    """(header, format, total_bytes) — parameter metadata without reading weights.

    safetensors shard headers give both names and shapes. Older releases
    (Pythia-6.9B/12B) ship ``pytorch_model*.bin``, whose index gives names but
    no shapes; those report ``format='bin'`` and a byte total, and their
    parameter count is estimated from the dtype rather than summed exactly.
    """
    idx = os.path.join(model_dir, "model.safetensors.index.json")
    shards = (sorted({os.path.join(model_dir, s)
                      for s in json.load(open(idx))["weight_map"].values()})
              if os.path.exists(idx)
              else sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))))
    header: dict[str, dict] = {}
    for path in shards:
        try:
            with open(path, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                blob = json.loads(f.read(n))
        except Exception:
            continue
        for k, v in blob.items():
            if k != "__metadata__":
                header[k] = v
    if header:
        return header, "safetensors", 0

    bin_idx = os.path.join(model_dir, "pytorch_model.bin.index.json")
    if os.path.exists(bin_idx):
        blob = json.load(open(bin_idx))
        names = {k: {} for k in blob.get("weight_map", {})}
        return names, "bin", int(blob.get("metadata", {}).get("total_size", 0))

    # Unsharded .bin with no index (two Pythia-2.8B revisions). Reading names
    # would mean parsing a ~5 GB pickle for facts the family's other 61
    # checkpoints already establish, so size is taken from the file and
    # placement falls back to DECLARED.
    bare = os.path.join(model_dir, "pytorch_model.bin")
    if os.path.exists(bare):
        return {}, "bin", os.path.getsize(bare)
    return {}, "none", 0


# Facts that cannot be derived from a checkpoint's own files, with the reason.
# Kept small and explicit: every entry records `*_source: "declared"` so the
# survey never silently treats an assumption as a measurement.
DECLARED = {
    # OLMo-1 uses non-parametric LayerNorm — there are no norm weights to read,
    # so placement cannot be derived from the header (it is pre-norm).
    "olmo": {"norm_placement": "pre"},
    "hf_olmo": {"norm_placement": "pre"},
    # Two Pythia-2.8B revisions ship an unsharded .bin whose names cannot be read
    # cheaply; GPT-NeoX is pre-norm, as the family's other 61 checkpoints confirm.
    "gpt_neox": {"norm_placement": "pre"},
    # Gemma-3's multimodal releases carry a 6-key text_config; the 5:1
    # local:global interleave is architectural, not stated per-checkpoint.
    "gemma3_text": {"window_pattern": "5:1 local:global"},
    "gemma3": {"window_pattern": "5:1 local:global"},
}


_DTYPE_BYTES = {"float32": 4, "float16": 2, "bfloat16": 2, "int8": 1}


def text_params(header: dict[str, dict], fmt: str, total_bytes: int, dtype: str) -> int:
    """Parameter count of the text tower (excludes vision towers / projectors).

    Exact when shapes are available (safetensors); estimated from the byte total
    and dtype for ``.bin`` releases, which carry no shapes in their index.
    """
    if fmt == "bin":
        return int(total_bytes / _DTYPE_BYTES.get(dtype, 2)) if total_bytes else 0
    total = 0
    for name, meta in header.items():
        if any(p in name for p in NON_TEXT):
            continue
        shape = meta.get("shape") or []
        n = 1
        for d in shape:
            n *= d
        total += n if shape else 0
    return total


def vocab_from_weights(header: dict[str, dict]) -> int | None:
    """Vocabulary size read off the embedding matrix — authoritative where the
    config omits it (Gemma-3's multimodal text_config states only 6 keys)."""
    for name, meta in header.items():
        if name.endswith(("embed_tokens.weight", "wte.weight")) and \
                not any(p in name for p in NON_TEXT):
            shape = meta.get("shape") or []
            if len(shape) == 2:
                return int(shape[0])
    return None


def layer0_norms(header: dict[str, dict]) -> set[str]:
    """Norm-parameter suffixes on the text tower's layer 0."""
    out = set()
    for name in header:
        if ".layers.0." not in name or any(p in name for p in NON_TEXT):
            continue
        suffix = name.split(".layers.0.", 1)[1]
        if "norm" in suffix:
            out.add(suffix.replace(".weight", "").replace(".bias", ""))
    return out


def classify_norm(norms: set[str]) -> str:
    """Norm placement from layer-0 parameter names (see module docstring)."""
    has_in = "input_layernorm" in norms
    has_post_ff = "post_feedforward_layernorm" in norms
    if has_in and has_post_ff:
        return "sandwich"
    if has_post_ff and not has_in:
        return "write"
    if has_in:
        return "pre"
    return "unknown"


# ----------------------------------------------------------------------------- config

def load_config(model_dir: str) -> dict:
    """config.json with any ``text_config`` merged up (multimodal releases)."""
    cfg = json.load(open(os.path.join(model_dir, "config.json")))
    text = cfg.get("text_config")
    if isinstance(text, dict):
        cfg = {**{k: v for k, v in cfg.items() if k != "text_config"}, **text}
    return cfg


def window_spec(cfg: dict) -> tuple[int | None, str]:
    """(window size, pattern description). ``None`` = full (global) attention."""
    sw = cfg.get("sliding_window")
    if not sw or cfg.get("use_sliding_window") is False:
        return None, "full"
    layer_types = cfg.get("layer_types")
    if isinstance(layer_types, list) and layer_types:
        n_loc = sum(1 for t in layer_types if "sliding" in str(t) or "local" in str(t))
        return sw, f"{n_loc}/{len(layer_types)} local"
    pattern = cfg.get("sliding_window_pattern")
    if pattern:
        return sw, f"{pattern - 1}:1 local:global"
    if cfg.get("model_type") == "gemma2":
        return sw, "alternating"          # Gemma-2 alternates local/global by layer
    return sw, "all layers"


PROBE_CONTEXT = 2048 # the context every public-model probe uses (comparability)


def per_layer_axes(model_dir: str, n_layers: int) -> dict:
    """Per-layer attention span and RoPE presence — the two factors that vary
    *within* a model and are therefore identifiable without cross-model confounds.

    ``layer_types`` and ``no_rope_layers`` are materialized by transformers even
    where the on-disk config states only a pattern (Gemma-2 alternates, Gemma-3
    interleaves 5:1, SmolLM3 drops RoPE every 4th layer), so this asks the
    library rather than reimplementing each family's rule.

    ``local_effective`` is the key caveat: a sliding window only
    restricts what a layer can reach if it is **smaller than the probe context**.
    Gemma-2 and OLMo-3 use w=4096 against a 2048-token probe, so their "sliding"
    layers are full-attention *as probed* and any local-vs-full contrast measured
    there is vacuous. Only Gemma-3 (512/1024) is genuinely restricted at 2048.
    """
    out = {"layer_types": None, "rope_layers": None,
           "n_local": 0, "n_nope": 0, "local_effective": False}
    try:
        from transformers import AutoConfig
        cfg = AutoConfig.from_pretrained(model_dir).get_text_config()
    except Exception:
        return out
    types = getattr(cfg, "layer_types", None)
    if isinstance(types, list) and types:
        out["layer_types"] = ["local" if "sliding" in str(t) or "local" in str(t)
                              else "full" for t in types]
        out["n_local"] = sum(1 for t in out["layer_types"] if t == "local")
    sw = getattr(cfg, "sliding_window", None)
    out["local_effective"] = bool(sw and out["n_local"] and sw < PROBE_CONTEXT)
    # SmolLM3's `no_rope_layers` is a 1/0 mask where 1 = *uses* RoPE.
    nrl = getattr(cfg, "no_rope_layers", None)
    if isinstance(nrl, list) and len(nrl) >= n_layers:
        out["rope_layers"] = [bool(v) for v in nrl[:n_layers]]
        out["n_nope"] = sum(1 for v in out["rope_layers"] if not v)
    return out


def bos_convention(model_dir: str, cfg: dict) -> str:
    """How the model marks a sequence start — the structural/semantic axis.

    The structural-vs-semantic question turns on this axis: Qwen3 carries the
    strongest positional sink with no BOS in its vocabulary, so "position 0 is
    privileged" cannot be a BOS convention. Reported per checkpoint so the claim
    stays checkable.
    """
    bos, eos = cfg.get("bos_token_id"), cfg.get("eos_token_id")
    if bos is None:   # multimodal text_configs often omit it — try the tokenizer
        try:
            tk = json.load(open(os.path.join(model_dir, "tokenizer_config.json")))
            tok = tk.get("bos_token")
            tok = tok.get("content") if isinstance(tok, dict) else tok
            if tok:
                return f"{tok}" + ("" if tk.get("add_bos_token", True) else ", not auto-prepended")
        except Exception:
            pass
        return "none"
    if isinstance(eos, list):
        eos = eos[0] if eos else None
    if bos == eos:
        return f"bos==eos ({bos})"
    try:
        tk = json.load(open(os.path.join(model_dir, "tokenizer_config.json")))
        if tk.get("add_bos_token") is False:
            return f"id {bos}, not auto-prepended"
    except Exception:
        pass
    return f"id {bos}"


def parse_name(family: str, dirname: str) -> tuple[str, str]:
    """(size label, revision label) from ``<Family>-<Size>-<Rev>``."""
    m = re.search(r"-(\d+\.?\d*[BbMm])(?:-(.+))?$", dirname)
    if m:
        return m.group(1).upper(), (m.group(2) or "final")
    m = re.search(r"(\d+\.?\d*[BbMm])", dirname)
    return (m.group(1).upper() if m else "?"), "final"


# ----------------------------------------------------------------------------- build

def build() -> list[dict]:
    entries = []
    for family in sorted(os.listdir(STORE)):
        fam_dir = os.path.join(STORE, family)
        if family in INHOUSE or not os.path.isdir(fam_dir):
            continue
        for name in sorted(os.listdir(fam_dir)):
            model_dir = os.path.join(fam_dir, name)
            if not os.path.exists(os.path.join(model_dir, "config.json")):
                continue
            cfg = load_config(model_dir)
            header, fmt, total_bytes = weight_header(model_dir)
            norms = layer0_norms(header)
            sw, pattern = window_spec(cfg)
            size, rev = parse_name(family, name)
            declared = DECLARED.get(str(cfg.get("model_type")), {})

            placement, placement_src = classify_norm(norms), "derived"
            if placement == "unknown" and "norm_placement" in declared:
                placement, placement_src = declared["norm_placement"], "declared"
            if sw is not None and pattern in ("all layers",) and "window_pattern" in declared:
                pattern = declared["window_pattern"]
            # Gemma-2/3 apply RMSNorm with a *centered* gain and no bias; OLMo-1
            # has no norm weights at all (non-parametric), which is why placement
            # falls back to DECLARED there rather than reading as "unknown".
            vocab = cfg.get("vocab_size") or vocab_from_weights(header)

            entries.append({
                "name": name, "family": family, "path": model_dir,
                "size": size, "rev": rev,
                "model_type": cfg.get("model_type"),
                "architectures": cfg.get("architectures"),
                "params_text": text_params(header, fmt, total_bytes,
                                           str(cfg.get("torch_dtype") or cfg.get("dtype"))),
                "params_exact": fmt == "safetensors",
                "weights_format": fmt,
                "num_layers": cfg.get("num_hidden_layers"),
                "hidden_size": cfg.get("hidden_size"),
                "num_heads": cfg.get("num_attention_heads"),
                "num_kv_heads": cfg.get("num_key_value_heads"),
                "head_dim": cfg.get("head_dim"),
                "intermediate_size": cfg.get("intermediate_size"),
                "vocab_size": vocab,
                "max_position_embeddings": cfg.get("max_position_embeddings"),
                # --- the study axes, as independent binary factors ---
                # read_norm / write_norm are kept separate rather than collapsed
                # into a "sandwich" label: they are two factors, and treating
                # their conjunction as a third category hides which one acts.
                "read_norm": placement in ("pre", "sandwich"),
                "write_norm": placement in ("write", "sandwich"),
                "norm_placement": placement,
                "norm_placement_source": placement_src,
                "norm_params_layer0": sorted(norms),
                "qk_norm": any("q_norm" in n for n in norms),
                "sliding_window": sw,
                "window_pattern": pattern,
                **per_layer_axes(model_dir, cfg.get("num_hidden_layers") or 0),
                "bos": bos_convention(model_dir, cfg),
                # --- secondary knobs ---
                "rope_theta": cfg.get("rope_theta"),
                "rope_local_base_freq": cfg.get("rope_local_base_freq"),
                "attn_logit_softcapping": cfg.get("attn_logit_softcapping"),
                "final_logit_softcapping": cfg.get("final_logit_softcapping"),
                "tie_word_embeddings": cfg.get("tie_word_embeddings"),
                "hidden_act": cfg.get("hidden_act") or cfg.get("hidden_activation"),
                "multimodal": any(any(p in n for p in NON_TEXT) for n in header),
                "n_shards": len(glob.glob(os.path.join(model_dir, "*.safetensors"))),
            })
    return entries


def fmt_params(n: int) -> str:
    if n >= 1e9:
        return f"{n / 1e9:.1f}B"
    return f"{n / 1e6:.0f}M" if n else "?"


def summary(entries: list[dict], full: bool) -> str:
    """Markdown: one row per model (or per checkpoint with --full).

    Without --full the token ladders collapse to their most-trained revision, so
    the table reads as one row per distinct architecture rather than 63 Pythias.
    """
    if full:
        rows = list(entries)
    else:
        best: dict[tuple, tuple[int, dict]] = {}
        for e in entries:
            key = (e["family"], e["size"])
            m = re.fullmatch(r"(\d+)B", e["rev"])
            rank = int(m.group(1)) if m else 10 ** 9      # named revs (Base/pt) = final
            if key not in best or rank > best[key][0]:
                best[key] = (rank, e)
        rows = [v[1] for v in best.values()]

    rows.sort(key=lambda e: (e["norm_placement"], e["family"], e["params_text"]))
    num = lambda v: f"{v:,}" if isinstance(v, int) else "?"
    out = ["| model | params | L | norm | QK | window | BOS | vocab | ctx |",
           "|---|---|---|---|---|---|---|---|---|"]
    for e in rows:
        win = "full" if e["sliding_window"] is None else f"{e['sliding_window']} ({e['window_pattern']})"
        out.append(
            f"| {e['name']} | {fmt_params(e['params_text'])} | {e['num_layers']} | "
            f"**{e['norm_placement']}** | {'yes' if e['qk_norm'] else '—'} | {win} | "
            f"{e['bos']} | {num(e['vocab_size'])} | {num(e['max_position_embeddings'])} |"
        )
    return "\n".join(out)


def main() -> int:
    p = argparse.ArgumentParser(description="architecture inventory of local public checkpoints")
    p.add_argument("--full", action="store_true", help="one row per checkpoint (not per model)")
    p.add_argument("--json", action="store_true", help="write the JSON and print nothing else")
    p.add_argument("--out", default=OUT_JSON)
    a = p.parse_args()

    entries = build()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump({"store": STORE, "n_checkpoints": len(entries), "models": entries},
              open(a.out, "w"), indent=1)
    if a.json:
        print(f"wrote {a.out} ({len(entries)} checkpoints)")
        return 0

    print(summary(entries, a.full))
    fams = {}
    for e in entries:
        fams.setdefault((e["family"], e["norm_placement"]), []).append(e)
    print(f"\n{len(entries)} checkpoints across {len({e['family'] for e in entries})} families")
    print("cohorts:", ", ".join(f"{k[0]}={k[1]}" for k in sorted(fams)))
    print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
