"""Figures and tables for the AnchorNorm paper.

Regenerates the paper's figures (PDF + PNG) and a set of markdown tables from saved results:
no training, no GPU. Each builder is independent, so a missing input only skips its own output.

    uv run python -m scripts.make_figures

Outputs go to figures/<stem>.pdf + .png and tables/<stem>.md under the repo root (both created
if missing). The file stems are working names that do not follow the paper's numbering:

    Figure 1   fig0_teaser             fig_teaser
    Figure 2   fig7a_wild_finals       fig_wild_finals
    Figure 3   fig7b_wild_ladders      fig_wild_ladders
    Figure 4   fig5_family             fig_family
    Figure 5   fig2_quant_payoff       fig_quant_payoff
    Figure S1  fig4_radial_rank        fig_radial_rank
    Figure S2  fig1_sink_vs_depth      fig_sink_vs_depth
    Figure S3  fig8_dynamics           fig_dynamics
    Figure S4  fig3_margin_vs_params   fig_margin_vs_params
    Figure S5  fig6_perturbation       fig_perturbation
    Table S4   tab5_denom.md           tab_denom
    Table S5   tab2_controls.md        tab_controls
    Table S6   tab1_depth_margin.md    tab_depth_margin
    Table S7   tab3_quant.md           tab_quant
    Table S8   tab4_awq.md             tab_awq
    -          tab6_perturb.md         tab_perturb (perturbation slopes; Figure S5 plots the sweep)

The S-numbered figures and tables are in the appendix (https://doi.org/10.5281/zenodo.24990083).
The main paper's Tables 1-4 are not produced here.

Inputs. $MODEL_DIR is anchor_norm.gpt.configs.MODEL_DIR (env ANCHOR_NORM_MODEL_DIR); data/ is
under the repo root. The tag labels van (or vanilla), a1t and ainf mark the RMSNorm, AnchorNorm
and unbounded models; tags keep their original short names. The an-r26 "ainf" runs are the one
exception (see load_sink_dynamics).
  $MODEL_DIR/quant_eval/<van tag>_<a1t tag>_<ainf tag>.json, one per seed, e.g. for seed 42
      an-r20d-van-d12-s42_an-r20d-a1t-d12-s42_an-r20d-ainf-d12-s42.json
      scripts/quant_eval.py on the d12 RMSNorm / AnchorNorm / unbounded set (default --out
      name)                                                                  -> tab_quant
  $MODEL_DIR/quant_eval/awq_d12_s<seed>.json
      scripts/quant_eval.py with the fp16, w4a16, w4g128 and w4g128_awq schemes on the same
      set, saved with --out                                                  -> tab_awq
  $MODEL_DIR/quant_eval/rp40_relu2_d12.json
      scripts/run_relu2_swiglu_d12.sh (quant_eval --diagnose on the ReLU² d12 RMSNorm /
      AnchorNorm pair, the models of Table 2)                                -> Figure 5
  $MODEL_DIR/rp13_eval/denom_d12_s<seed>.json
      scripts/streaming_eval.py --eval denom on the d12 set of three, saved with --out
                                                                             -> tab_denom
  $MODEL_DIR/perturb_eval/<tag>.json
      scripts/eval_anchor_perturbation.py, run by scripts/run_anchor_perturbation.sh
                                                                 -> Figure S5, tab_perturb
  data/radial.json
      scripts/probe_radial_concentration.py --depths d8,d12,d16,d12r20 --json data/radial.json
                                                                       -> Figures S1, S2
  data/radial_lever.json
      scripts/probe_radial_concentration.py --depths d8sweep --json data/radial_lever.json
                                                                 -> Figure 4 (top panel)
  data/wild_sink/*.json
      public models: scripts/wild_sink_fleet.py (which runs wild_sink_probe.py)
                                                                       -> Figure 3
      inhouse-*.json: scripts/wild_sink_inhouse.py --sink-mass on our checkpoints
                                         -> Figure 1 (Table 2's d12 models); with
                                            --steps all, Figure S3 (the an-r26 d12 runs)
  data/wild_inventory.json + data/wild_sink/ + data/wild_attn/
      joined by scripts/wild_factors.py (inputs from wild_inventory.py, wild_sink_fleet.py,
      wild_attn_fleet.py)                                         -> Figures 1 and 2
tab_depth_margin, tab_controls, the loss panel of Figure 4, Figure S4 and the bar panels of
Figure 1 use numbers typed in below (3-seed means from the reported runs).
"""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
# Embed text as TrueType, not Type 3: AAAI forbids Type 3 fonts (aaai2027.sty rejects
# bbm for that reason), and matplotlib's PDF default is 3.
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
# Stroke floor: 0.5pt. AAAI bans hairlines outright ("be sure that the stroke width of all
# lines is at least .5 pt") because they survive a laser printer but vanish on the
# high-resolution devices used in production. Grids here are near-white (#eceff1), so the
# floor costs nothing visually; keep them at 0.5. Where 0.5pt is too heavy for the job, draw
# no line at all rather than a hairline (see the Figure 3 heatmaps, fig7b).
import matplotlib.pyplot as plt
import numpy as np

from anchor_norm.gpt.configs import MODEL_DIR

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "figures"
TAB_DIR = ROOT / "tables"
QUANT_DIR = Path(MODEL_DIR) / "quant_eval"
PERTURB_DIR = Path(MODEL_DIR) / "perturb_eval"

# ---- type for the main paper's five figures (sized for the two-column page) ----------------------
# AAAI: "Labels and other text with the actual illustration must be at least nine-point
# type" (AAAI author kit). The figures are drawn AT print size -- the
# column is 239.39pt = 3.3125in and the figure* spans the 7.0in text width -- so a 9pt font
# here is 9pt on the page (9bp = 9.03 TeX pt; \includegraphics scales by exactly 1.0).
# _save_camera refuses to write a figure with any smaller text or the wrong width, so the
# rule cannot regress silently. The appendix figures (S1-S5) keep their own style; they are
# not in the proceedings.
COL_W = 239.39 / 72.27
TEXT_W = 505.89 / 72.27
FIG_PT = 9.0
# FreeSans (GNU FreeFont) is a TrueType Helvetica clone: about 12% narrower than matplotlib's
# DejaVu Sans, which is what lets 9pt labels fit a 3.3in column, and it carries every glyph
# used here (Δ ↑ ↓ ∞ − ×), so no mathtext is needed for those. TrueType embeds as Type 42,
# never Type 3. Without it matplotlib falls back to its bundled DejaVu Sans, which is wider:
# re-check every figure for overlaps if that happens (apt: fonts-freefont-ttf).
CAMERA_RC = {
    "font.family": ["FreeSans", "DejaVu Sans"],
    "font.size": FIG_PT, "axes.labelsize": FIG_PT, "axes.titlesize": FIG_PT,
    "xtick.labelsize": FIG_PT, "ytick.labelsize": FIG_PT, "legend.fontsize": FIG_PT,
    "mathtext.fontset": "custom", "mathtext.rm": "FreeSans", "mathtext.it": "FreeSans:italic",
    "mathtext.bf": "FreeSans:bold", "mathtext.sf": "FreeSans",
    "axes.linewidth": 0.6, "axes.labelpad": 2.0, "axes.titlepad": 3.0,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.width": 0.5, "ytick.minor.width": 0.5,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
    "xtick.major.pad": 2.0, "ytick.major.pad": 2.0,
    "legend.frameon": False, "legend.handletextpad": 0.4, "legend.borderaxespad": 0.2,
    "legend.borderpad": 0.1, "legend.columnspacing": 1.0, "legend.labelspacing": 0.3,
}
GRID = dict(lw=0.5, color="#eceff1")


def _prefer_truetype() -> None:
    """Drop OpenType-CFF entries for any face that also ships as .ttf.

    Debian installs FreeSans twice (opentype/ and truetype/) under one name, and matplotlib
    may pick the .otf. Its CFF outlines then go out labelled as a TrueType (Type 42) font,
    and the PDF's font dictionary contradicts the embedded file -- pdffonts warns "Mismatch
    between font type and embedded font file", and production PDF tools can reject it.
    """
    from matplotlib import font_manager as fm
    ttf = {(f.name, f.style, f.weight) for f in fm.fontManager.ttflist
           if f.fname.lower().endswith(".ttf")}
    fm.fontManager.ttflist = [f for f in fm.fontManager.ttflist
                              if not (f.fname.lower().endswith(".otf")
                                      and (f.name, f.style, f.weight) in ttf)]
    fm.fontManager._findfont_cached.cache_clear()


_prefer_truetype()


# Coloured text: the AAAI author kit holds it to WCAG 2.0, a contrast ratio above 4.5:1 against the
# white page, "no matter the font size". Marks keep their colour; only text gets darker.
TEXT_CONTRAST = 4.5


def _contrast(colour) -> float:
    """WCAG 2.0 contrast ratio of a colour against white."""
    lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
           for c in matplotlib.colors.to_rgb(colour)]
    return 1.05 / (0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2] + 0.05)


def _text_ink(colour: str) -> str:
    """The colour itself if it passes as text, else the same hue darkened until it does."""
    import colorsys
    h, l, s = colorsys.rgb_to_hls(*matplotlib.colors.to_rgb(colour))
    while _contrast(colorsys.hls_to_rgb(h, l, s)) <= TEXT_CONTRAST:
        l -= 0.005
    return matplotlib.colors.to_hex(colorsys.hls_to_rgb(h, l, s))


def _save_camera(fig, stem: str, width: float, dpi: int = 190) -> Path:
    """Write a main-paper figure after checking it against the print rules."""
    if abs(fig.get_figwidth() - width) > 1e-6:
        raise ValueError(f"[{stem}] width {fig.get_figwidth():.4f}in, page wants {width:.4f}in")
    fig.canvas.draw()                                    # populate tick labels before checking
    # Mathtext sub/superscripts (log-axis "10^{-3}" ticks among them) render at 70% of
    # the font size, so they count as small text even when the Text object says 9pt.
    small = sorted({(t.get_text(), t.get_fontsize()) for t in fig.findobj(matplotlib.text.Text)
                    if t.get_visible() and t.get_text().strip()
                    and (t.get_fontsize() < FIG_PT - 1e-9
                         or ("$" in t.get_text() and any(c in t.get_text() for c in "^_")))})
    if small:
        raise ValueError(f"[{stem}] text under {FIG_PT}pt: {small[:6]}")
    faint = sorted({(t.get_text(), matplotlib.colors.to_hex(t.get_color()))
                    for t in fig.findobj(matplotlib.text.Text)
                    if t.get_visible() and t.get_text().strip()
                    and _contrast(t.get_color()) <= TEXT_CONTRAST})
    if faint:
        raise ValueError(f"[{stem}] text at or under {TEXT_CONTRAST}:1 contrast: {faint[:6]}")
    out = FIG_DIR / f"{stem}.pdf"
    # dpi=300 is for the parts matplotlib rasterizes inside a vector PDF (a colorbar with
    # 50+ levels): the AAAI author kit wants bitmaps at 300 dpi, and the default is 100.
    fig.savefig(out, dpi=300)
    fig.savefig(out.with_suffix(".png"), dpi=dpi)
    plt.close(fig)
    return out

# Display names, as the paper uses them: the two corners of the amplitude budget keep their
# own names (RMSNorm is A=0, unbounded is A=∞), and AnchorNorm means the default A=1. A budget is
# spelled out only where another one (A=2) is in play.
MODEL_LABEL = {"van": "RMSNorm", "a1t": "AnchorNorm", "ainf": "unbounded"}
MODEL_COLOR = {"van": "#9e9e9e", "a1t": "#1565c0", "ainf": "#90caf9"}


def _variant_of(tag: str) -> str | None:
    for key in ("van", "a1t", "ainf"):
        if f"-{key}-" in tag:
            return key
    return None


def load_unbounded_quant_seeds() -> dict:
    """Average the naive-PTQ quant_eval JSONs of the d12 set of three across seeds.

    The set is RMSNorm / AnchorNorm / unbounded (tags an-r20d-{van,a1t,ainf}-d12-s<seed>).
    Returns {"bpb": {variant: {scheme: mean}}, "amax": {variant: mean}, "n": int,
    "schemes": [...]}.
    """
    files = sorted(glob.glob(str(QUANT_DIR / "an-r20d-van-d12-s*_an-r20d-a1t-d12-s*_an-r20d-ainf-d12-s*.json")))
    if not files:
        return {}
    acc_bpb: dict[str, dict[str, list]] = {a: {} for a in MODEL_LABEL}
    acc_amax: dict[str, list] = {a: [] for a in MODEL_LABEL}
    schemes = None
    for fp in files:
        d = json.loads(Path(fp).read_text())
        schemes = d["schemes"]
        for tag, by_scheme in d["bpb"].items():
            variant = _variant_of(tag)
            if variant is None:
                continue
            for sch, v in by_scheme.items():
                acc_bpb[variant].setdefault(sch, []).append(v)
            acc_amax[variant].append(d["act_amax"][tag])
    bpb = {a: {s: float(np.mean(vs)) for s, vs in d.items()} for a, d in acc_bpb.items()}
    amax = {a: float(np.mean(vs)) for a, vs in acc_amax.items() if vs}
    return {"bpb": bpb, "amax": amax, "n": len(files), "schemes": schemes}


def load_relu2_quant() -> dict:
    """The matched ReLU² d12 pair (van/a1t, 3 seeds), one quant_eval pass per file.

    These are the RMSNorm and AnchorNorm models of the four-variant panel (Table 2) and of the
    teaser's INT8 panel, so the bars carry the numbers the text quotes (+0.1317 vs +0.0188).
    The JSON is the one scripts/run_relu2_swiglu_d12.sh writes for ReLU² at d12.
    Returns {"bpb": {variant: {scheme: mean delta vs fp16}}, "amax": {variant: mean}, "n"}.
    """
    fp = QUANT_DIR / "rp40_relu2_d12.json"
    if not fp.exists():
        return {}
    d = json.loads(fp.read_text())
    acc: dict[str, dict[str, list]] = {}
    amax: dict[str, list] = {}
    for tag, by in d["bpb"].items():
        variant = "van" if tag.startswith("van") else "a1t" if tag.startswith("a1t") else None
        if variant is None:
            continue
        for sch, v in by.items():
            if sch != "fp16":
                acc.setdefault(variant, {}).setdefault(sch, []).append(v - by["fp16"])
        amax.setdefault(variant, []).append(d["act_amax"][tag])
    return {"bpb": {a: {s: float(np.mean(v)) for s, v in by.items()} for a, by in acc.items()},
            "amax": {a: float(np.mean(v)) for a, v in amax.items()},
            "n": len(amax.get("van", []))}


def fig_quant_payoff(data: dict) -> None:
    """Figure 5 (fig2_quant_payoff): naive dynamic INT8 damage, per-tensor and per-token, for the
    matched ReLU² d12 RMSNorm / AnchorNorm pair, with the activation |max| that sets the
    per-tensor scale."""
    if not data:
        print("[fig2] no d12 ReLU² quant JSON — skip"); return
    bpb, amax = data["bpb"], data["amax"]
    variants = ["van", "a1t"]
    short = {"van": "RMSNorm", "a1t": "AnchorNorm"}
    schemes = ["w8a8_pertensor", "w8a8_pertoken"]
    with plt.rc_context(CAMERA_RC):
        fig = plt.figure(figsize=(COL_W, 1.85))
        ax = fig.add_axes([0.175, 0.130, 0.455, 0.720])
        iax = fig.add_axes([0.820, 0.130, 0.165, 0.720])
        x, w = np.arange(len(schemes)), 0.30
        bars = []
        for i, variant in enumerate(variants):
            bars.append(ax.bar(x + (i - 0.5) * w, [bpb[variant][s] for s in schemes], w * 0.92,
                               color=MODEL_COLOR[variant], label=short[variant], zorder=3))
        # The one ratio the paragraph quotes, on the pair it describes; the per-token pair
        # sits at ~2% of the axis, and that near-invisibility is the finding.
        r = bpb["van"]["w8a8_pertensor"] / bpb["a1t"]["w8a8_pertensor"]
        ax.annotate(f"{r:.1f}× less", (x[0] + 0.04, bpb["a1t"]["w8a8_pertensor"]),
                    xytext=(0, 3), textcoords="offset points", ha="left", va="bottom",
                    color="#37474f")
        ax.set_xticks(x, ["per-tensor", "per-token"])
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(-0.55, 1.55)
        ax.set_ylim(0, 0.15)
        ax.set_yticks([0, 0.05, 0.10, 0.15], ["0", ".05", ".10", ".15"])
        ax.set_ylabel("Δ val BPB vs fp16 ↓")
        # The damage axis above is linear on purpose: bar height must be proportional to the
        # damage, or 7x reads as 3x. This |max| inset spans an order of magnitude, so it is log.
        iax.bar(np.arange(len(variants)), [amax[a] for a in variants], 0.62,
                color=[MODEL_COLOR[a] for a in variants], zorder=3)
        iax.set_xlim(-0.6, 1.6); iax.set_xticks([])
        iax.set_yscale("log"); iax.set_ylim(1e3, 1.6e4); iax.minorticks_off()
        iax.set_yticks([2e3, 1e4], ["2k", "10k"])
        iax.set_ylabel("max |activation|")
        for a_ in (ax, iax):
            for sp in ("top", "right"):
                a_.spines[sp].set_visible(False)
            a_.grid(axis="y", **GRID); a_.set_axisbelow(True)
        fig.legend([b[0] for b in bars], [short[a] for a in variants], loc="upper center",
                   bbox_to_anchor=(0.5, 1.0), ncol=2, handlelength=1.0)
        out = _save_camera(fig, "fig2_quant_payoff", COL_W)
    print(f"[fig2] wrote {out} (d12, {data['n']} seeds)")


def tab_quant(data: dict) -> None:
    """Table S7 (tab3_quant.md): naive PTQ val BPB, per-tensor / per-token × INT8 / INT4 plus
    weight-only INT8 / INT4, for the d12 RMSNorm / AnchorNorm / unbounded set, seed means."""
    if not data:
        print("[tab3] no quant JSON — skip"); return
    bpb = data["bpb"]
    cols = [("fp16", "fp16"), ("w8a8_pertensor", "W8A8 p-tensor"), ("w8a8_pertoken", "W8A8 p-token"),
            ("w4a4_pertensor", "W4A4 p-tensor"), ("w4a4_pertoken", "W4A4 p-token"),
            ("w8a16", "W8A16"), ("w4a16", "W4A16")]
    variants = ["van", "a1t", "ainf"]
    lines = [f"# Table S7 — naive PTQ val BPB (d12, {data['n']}-seed mean). Δ vs fp16 in parens. ↓ better.",
             "", "| model | " + " | ".join(c[1] for c in cols) + " | act\\|max\\| |",
             "|" + "---|" * (len(cols) + 2)]
    for variant in variants:
        row = [MODEL_LABEL[variant]]
        for sch, _ in cols:
            v = bpb[variant][sch]
            if sch == "fp16":
                row.append(f"{v:.4f}")
            else:
                row.append(f"{v:.4f} (+{v - bpb[variant]['fp16']:.4f})")
        row.append(f"{data['amax'][variant]:.0f}")
        lines.append("| " + " | ".join(row) + " |")
    (TAB_DIR / "tab3_quant.md").write_text("\n".join(lines) + "\n")
    print(f"[tab3] wrote {TAB_DIR / 'tab3_quant.md'}")


# --- Numbers typed in rather than read from files ------------------------------------------
# Five blocks below carry numbers typed in from the reported runs: tab_depth_margin,
# tab_controls, the payoff in fig_family, the points of fig_margin_vs_params and D12_PANEL
# (the teaser's bar panels). Each block's comment names the runs, the statistic and the
# launcher that trains them; "final val BPB" is the `val_bpb` that base_train stores in the
# last checkpoint's metadata (step_*.json). REPRODUCIBILITY.md lists the same provenance.

def tab_depth_margin() -> None:
    """Table S6 (tab1_depth_margin.md): paired val-BPB margins by depth, AnchorNorm vs RMSNorm
    and vs the unbounded model, d8/d10/d12/d20 (all 3 seeds). At d20 the unbounded model
    diverges in 2 of 3 seeds, so it has no paired margin there."""
    # Each cell: mean over seeds 42/123/456 of the paired difference in final val BPB, the
    # number of seeds where it is negative, and the paired t (mean / (sd/√n)). Runs:
    #   d8       an-r20g-{van,a1t,ainf}-d8-bs16-s*   run_budget_grid_d8.sh
    #   d10, d12 an-r20d-{van,a1t,ainf}-d{10,12}-s*  run_bound_fragility_depth.sh (block B)
    #   d20      an-{vanilla,a1t}-d20-s*             run_d20_pair.sh
    rows = [ # (contrast, d8, d10, d12, d20)
        ("AnchorNorm − RMSNorm",   "−0.00303 (3/3, t=−3.6)", "−0.00283 (3/3, t=−2.6)", "−0.00353 (3/3, t=−7.1)", "−0.00248 (3/3, t=−10.1)"),
        ("AnchorNorm − unbounded", "−0.00067 (3/3, t=−3.7)", "−0.00152 (3/3, t=−4.9)", "−0.00113 (3/3, t=−13.4)", "— (2/3 diverge)"),
        ("unbounded − RMSNorm",    "−0.00237 (3/3)",         "−0.00131 (2/3)",         "−0.00240 (3/3, t=−5.8)", "— (2/3 diverge)"),
    ]
    out = ["# Table S6 — paired val-BPB margin by depth (all 3-seed; d8/d10/d12/d20). ↓ better.",
           "# d20 is the 0.477B model (seeds 42/123/456); the margin holds there.", "",
           "| contrast | d8 | d10 | d12 | d20 |", "|---|---|---|---|---|"]
    for name, d8, d10, d12, d20 in rows:
        out.append(f"| **{name}** | {d8} | {d10} | {d12} | {d20} |")
    (TAB_DIR / "tab1_depth_margin.md").write_text("\n".join(out) + "\n")
    print(f"[tab1] wrote {TAB_DIR / 'tab1_depth_margin.md'}")


def tab_controls() -> None:
    """Table S5 (tab2_controls.md): the coupling controls (d8, 3 seeds). A free learned scalar
    reproduces none of the anchor divisor's signatures (BPB, sink, outlier, PTQ); cutting the
    divisor's gradient (detached) destabilizes training. The anchored model (tag label "pan")
    predates the bounded default and is unbounded; the detached divisor ("detan") trained the
    bounded default, A = 1 with tanh, as its stored config records."""
    # model: (what it adds, ΔBPB vs RMSNorm, BOS sink anchor_rms, act outlier, w8a8-pertensor Δ)
    # Runs: an-{vanilla,pan}-d8-bs32-s* (run_seed_sweep.sh) and an-{lscalar,detan}-d8-bs32-s*
    # (run_learned_scalar_detached_d8.sh), seeds 42/123/456, each value a mean over seeds:
    #   ΔBPB     paired Δ val BPB from base_eval --eval bpb at its defaults (10,485,760
    #            validation tokens, device batch 8), not the in-training value
    #   sink     last-layer anchor_rms from probe_learned_scalar_sink.py
    #   outlier  act |max| and W8A8 Δ (w8a8_pertensor − fp16) from quant_eval.py, one pass per
    #            seed (run_quant_eval.sh)
    # The detached model's values (*) are its one healthy seed, s123.
    rows = [
        ("RMSNorm",              "—",                      "0",        "263",  "1417", "+0.058"),
        ("unbounded (pan)",      "per-token coupled divisor", "−0.00173", "28",   "391",  "+0.020"),
        ("learned scalar",       "free per-layer scalar",  "−0.00002", "309",  "1848", "+0.086"),
        ("detached (A=1)",       "coupled, no gradient",   "unstable*","42*",  "440*", "+0.006*"),
    ]
    out = ["# Table S5 — the coupling controls (d8/3-seed). A free learned scalar",
           "# reproduces none of the anchor divisor's signatures (the anchored model here is unbounded):",
           "# the effect comes from the coupling to the anchor, not from a temperature.",
           "# *detached: 2/3 seeds fail to train; healthy-seed (s123) values shown.", "",
           "| model | adds over RMSNorm | ΔBPB vs RMSNorm ↓ | BOS sink | act \\|max\\| | W8A8 p-tensor Δ |",
           "|---|---|---|---|---|---|"]
    for a, adds, dbpb, sink, outl, ptq in rows:
        out.append(f"| {a} | {adds} | {dbpb} | {sink} | {outl} | {ptq} |")
    (TAB_DIR / "tab2_controls.md").write_text("\n".join(out) + "\n")
    print(f"[tab2] wrote {TAB_DIR / 'tab2_controls.md'}")


def load_denom_seeds() -> dict:
    """Average the denominator-probe JSONs (rp13_eval/denom_d12_s*.json) across seeds, trunk mean
    per model. Uses nanmean: the unbounded model overflows in the deep trunk in this probe."""
    files = sorted(glob.glob(str(Path(MODEL_DIR) / "rp13_eval" / "denom_d12_s*.json")))
    if not files:
        return {}
    fields = ("abstention_r", "align_r", "cos_q_k0", "v0_ratio", "v0_cv", "sink_mass")
    acc: dict[str, dict[str, list]] = {a: {f: [] for f in fields} for a in MODEL_LABEL}
    for fp in files:
        d = json.loads(Path(fp).read_text())
        for tag, r in d["results"].items():
            variant = _variant_of(tag)
            if variant is None:
                continue
            pl = r["denom"]["per_layer"]
            keys = sorted(pl, key=int)
            trunk = [pl[i] for i in keys[2:-1]] or [pl[i] for i in keys]
            for f in fields:
                acc[variant][f].append(float(np.nanmean([t[f] for t in trunk])))
    return {"means": {a: {f: float(np.nanmean(v)) for f, v in d.items()} for a, d in acc.items()},
            "n": len(files)}


def tab_denom(data: dict) -> None:
    """Table S4 (tab5_denom.md): the denominator probe (d12, 3 seeds). The functional sink is a
    directional escape valve that does not depend on the norm (align_r is shared); only the
    value magnitude differs (v0_ratio, the radial bus)."""
    if not data:
        print("[tab5] no denom JSON — run streaming_eval --eval denom; skip"); return
    m = data["means"]
    variants = ["van", "a1t", "ainf"]
    lines = [f"# Table S4 — denominator-mechanism probe (d12, {data['n']}-seed trunk-mean). The functional",
             "# sink is a directional escape valve (align_r) shared across models; the value magnitude",
             "# (v0_ratio, the radial bus) is the only one that differs. unbounded overflows deep (nanmean).",
             "",
             "| model | abstention_r | align_r (direction) | cos_q_k0 | v0_ratio (magnitude) | sink mass |",
             "|---|---|---|---|---|---|"]
    for a in variants:
        d = m[a]
        lines.append(f"| {MODEL_LABEL[a]} | {d['abstention_r']:+.3f} | {d['align_r']:+.3f} | "
                     f"{d['cos_q_k0']:+.3f} | {d['v0_ratio']:.3f} | {d['sink_mass']:.3f} |")
    (TAB_DIR / "tab5_denom.md").write_text("\n".join(lines) + "\n")
    print(f"[tab5] wrote {TAB_DIR / 'tab5_denom.md'}")


def load_radial() -> dict:
    """Load data/radial.json, written by
    probe_radial_concentration --depths d8,d12,d16,d12r20 --json data/radial.json."""
    fp = ROOT / "data" / "radial.json"
    return json.loads(fp.read_text()) if fp.exists() else {}


def _trunk_mean(rows: list[dict], key: str) -> float:
    """Trunk-interior mean of a per-layer key (excludes the embedding ℓ0, the ℓ1 collapse and the
    last gather)."""
    interior = rows[2:-1] if len(rows) > 3 else rows
    return float(np.mean([r[key] for r in interior]))


def fig_sink_vs_depth(rad: dict) -> None:
    """Figure S2 (fig1_sink_vs_depth) — the phenomenon: BOS sink magnitude (anchor_rms) vs depth.
    RMSNorm grows a massive sink; the anchored model prices it out. The d8/d12/d16 anchored model
    ("pre-AN" in the probe JSON) predates the bound, so it is unbounded; AnchorNorm itself is the
    d12 star."""
    if not rad:
        print("[fig1] no radial.json — run probe_radial_concentration --json; skip"); return
    summ = rad["summary"]
    depths = [d for d in ("d8", "d12", "d16") if d in summ]
    if not depths:
        print("[fig1] no d8/d12/d16 in radial.json — skip"); return
    xs = [int(d[1:]) for d in depths]
    van = [_trunk_mean(summ[d]["vanilla"], "anchor_rms") for d in depths]
    an = [_trunk_mean(summ[d]["pre-AN"], "anchor_rms") for d in depths]
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.plot(xs, van, "o-", color=MODEL_COLOR["van"], lw=2, label=MODEL_LABEL["van"])
    ax.plot(xs, an, "s-", color=MODEL_COLOR["ainf"], lw=2, label=MODEL_LABEL["ainf"])
    # AnchorNorm at d12, from the matched set of three d12 models (Table S3's bottom group)
    if "d12r20" in summ and "tanh-A1" in summ["d12r20"]:
        ax.plot([12], [_trunk_mean(summ["d12r20"]["tanh-A1"], "anchor_rms")], "*",
                color=MODEL_COLOR["a1t"], ms=14, label=f"{MODEL_LABEL['a1t']} (d12)")
    ax.set_yscale("log"); ax.set_xticks(xs)
    # Axis labels stay tight; the caption defines the statistic and the log scale.
    ax.set_xlabel("depth"); ax.set_ylabel("anchor RMS")
    # No in-figure title: the caption carries the message (AAAI captions sit beneath).
    ax.legend(frameon=False, fontsize=9)
    for x, v, a in zip(xs, van, an):
        ax.annotate(f"{v / a:.0f}× gap", (x, v), fontsize=8, ha="center", va="bottom")
    fig.tight_layout()
    out = FIG_DIR / "fig1_sink_vs_depth.pdf"
    fig.savefig(out); fig.savefig(out.with_suffix(".png"), dpi=140); plt.close(fig)
    print(f"[fig1] wrote {out}")


def fig_radial_rank(rad: dict) -> None:
    """Figure S1 (fig4_radial_rank) — the mechanism: (top) CV(ρ) per layer at d12 — the anchored
    model concentrates the radial bus, RMSNorm anti-concentrates; (bottom) trunk effective-rank gap
    vs depth. The anchored model ("pre-AN" in the probe JSON) is unbounded; Table S3 matches
    AnchorNorm to it at d12."""
    if not rad:
        print("[fig4] no radial.json — skip"); return
    summ = rad["summary"]
    # Stacked, not side by side: the two-column appendix prints it at \linewidth, where a
    # 9.5in-wide pair would scale its fonts to ~35%; one column of 5.2in keeps them at ~65%.
    fig, (axL, axR) = plt.subplots(2, 1, figsize=(5.2, 6.6))
    # top: CV(rho) vs layer at d12
    if "d12" in summ:
        for variant, c, lab in [("vanilla", MODEL_COLOR["van"], MODEL_LABEL["van"]),
                            ("pre-AN", MODEL_COLOR["ainf"], MODEL_LABEL["ainf"])]:
            rows = summ["d12"][variant]
            axL.plot(range(len(rows)), [r["cv_rho"] for r in rows], "o-", color=c, lw=1.8, ms=4, label=lab)
        axL.set_xlabel("block"); axL.set_ylabel("radial spread")
        axL.legend(frameon=False, fontsize=9)
    # bottom: trunk eff_rank vs depth
    depths = [d for d in ("d8", "d12", "d16") if d in summ]
    xs = [int(d[1:]) for d in depths]
    axR.plot(xs, [_trunk_mean(summ[d]["vanilla"], "eff_rank") for d in depths], "o-",
             color=MODEL_COLOR["van"], lw=2, label=MODEL_LABEL["van"])
    axR.plot(xs, [_trunk_mean(summ[d]["pre-AN"], "eff_rank") for d in depths], "s-",
             color=MODEL_COLOR["ainf"], lw=2, label=MODEL_LABEL["ainf"])
    axR.set_xticks(xs); axR.set_xlabel("depth"); axR.set_ylabel("effective rank")
    axR.legend(frameon=False, fontsize=9)
    # No suptitle: the caption carries the claim.
    fig.tight_layout()
    out = FIG_DIR / "fig4_radial_rank.pdf"
    fig.savefig(out); fig.savefig(out.with_suffix(".png"), dpi=140); plt.close(fig)
    print(f"[fig4] wrote {out}")


def load_awq_seeds() -> dict:
    """Average the weight-only INT4 JSONs of the d12 set of three (quant_eval/awq_d12_s*.json)
    across seeds."""
    files = sorted(glob.glob(str(QUANT_DIR / "awq_d12_s*.json")))
    if not files:
        return {}
    acc: dict[str, dict[str, list]] = {a: {} for a in MODEL_LABEL}
    schemes = None
    for fp in files:
        d = json.loads(Path(fp).read_text())
        schemes = d["schemes"]
        for tag, by_scheme in d["bpb"].items():
            variant = _variant_of(tag)
            if variant is None:
                continue
            for sch, v in by_scheme.items():
                acc[variant].setdefault(sch, []).append(v)
    bpb = {a: {s: float(np.mean(vs)) for s, vs in d.items()} for a, d in acc.items() if d}
    return {"bpb": bpb, "n": len(files), "schemes": schemes}


def tab_awq(data: dict) -> None:
    """Table S8 (tab4_awq.md): weight-only INT4 (d12, 3-seed mean): naive per-channel RTN vs
    per-group RTN vs AWQ over groups, per model. Shows whether AWQ helps, and whether
    AnchorNorm also quantizes better weight-only."""
    if not data:
        print("[tab4] no awq_d12 JSON — run quant_eval awq schemes; skip"); return
    bpb = data["bpb"]
    cols = [("w4a16", "INT4 per-chan RTN"), ("w4g128", "INT4 g128 RTN"),
            ("w4g128_awq", "INT4 g128 AWQ")]
    variants = [a for a in ("van", "a1t", "ainf") if a in bpb]
    lines = [f"# Table S8 — weight-only INT4 (d12, {data['n']}-seed mean). Δ vs fp16 in parens; "
             "AWQ gain = AWQ − g128 RTN. ↓ better.", "",
             "| model | fp16 | " + " | ".join(c[1] for c in cols) + " | AWQ gain |",
             "|" + "---|" * (len(cols) + 3)]
    for variant in variants:
        f = bpb[variant]["fp16"]
        row = [MODEL_LABEL[variant], f"{f:.4f}"]
        for sch, _ in cols:
            row.append(f"{bpb[variant][sch]:.4f} (+{bpb[variant][sch]-f:.4f})")
        gain = bpb[variant]["w4g128_awq"] - bpb[variant]["w4g128"]
        row.append(f"{gain:+.4f}")
        lines.append("| " + " | ".join(row) + " |")
    (TAB_DIR / "tab4_awq.md").write_text("\n".join(lines) + "\n")
    print(f"[tab4] wrote {TAB_DIR / 'tab4_awq.md'}")


def load_radial_lever() -> dict:
    """Load the A-sweep radial probe, data/radial_lever.json, written by
    probe_radial_concentration --depths d8sweep --json data/radial_lever.json."""
    fp = ROOT / "data" / "radial_lever.json"
    return json.loads(fp.read_text()) if fp.exists() else {}


def fig_family() -> None:
    """Figure 4 (fig5_family): the amplitude budget A, one axis, two measures. Mechanism (trunk
    effective rank, from probe_radial_concentration d8sweep) and payoff (Δ val BPB vs RMSNorm,
    the tanh budget sweep) on the same d8 / 3-seed family. The A=0 corner (per-token
    normalization) collapses rank onto the sink; any positive budget restores it; both measures
    are best at A=1. The three named points carry guides: RMSNorm (A=0), AnchorNorm (A=1) and
    unbounded (A=∞)."""
    order = ["0", "0.5", "1", "1.5", "2", "inf"]
    x_inf = 2.7
    xs = [0.0, 0.5, 1.0, 1.5, 2.0, x_inf]
    # payoff: mean over seeds 42/123/456 of the paired Δ final val BPB against RMSNorm
    # (an-r20g-van-d8-bs16-s*), d8 — the same runs the eff_rank probe reads. A = 1 and ∞ are
    # an-r20g-{a1t,ainf}-d8-bs16-s* (run_budget_grid_d8.sh); A = 0.5, 1.5 and 2 are
    # an-r20t-tanhA{05,15,20}-d8-bs16-s* (run_tanh_budget_sweep_d8.sh).
    dbpb = {"0": 0.0, "0.5": -0.00213, "1": -0.00303, "1.5": -0.00254, "2": -0.00253, "inf": -0.00237}
    dvals = [dbpb[a] for a in order]

    lev = load_radial_lever()
    s = lev.get("summary", {}).get("d8sweep")
    if not s:
        print("[fig5] no radial_lever.json — run probe_radial_concentration --depths d8sweep --json; "
              "falling back to payoff-only")
    effrank = [_trunk_mean(s[a], "eff_rank") for a in order] if s else None

    # Two panels on one A axis, not one panel with a twin y-axis: the alignment of two
    # independent scales is arbitrary, and any crossing of the curves would be an artifact of
    # it. Payoff keeps the paper's sign convention (negative = better), so the two measures
    # turn at A=1 as a peak above and a trough below.
    C_A0, C_A1 = "#c62828", OURS_COLOR      # the corner you leave / the interior you land on
    C_AI = "#546e7a"                        # slate: the other corner, unbounded (5.6:1 on white)
    NAMED = ((0.0, C_A0, "A = 0\nRMSNorm"), (1.0, C_A1, "A = 1\nAnchorNorm"),
             (x_inf, C_AI, "A = ∞\nunbounded"))
    with plt.rc_context(CAMERA_RC):
        fig = plt.figure(figsize=(COL_W, 2.85))
        axT = fig.add_axes([0.200, 0.505, 0.770, 0.365])
        axB = fig.add_axes([0.200, 0.130, 0.770, 0.345], sharex=axT)
        panels = [(axB, dvals, "s", "Δ val BPB ↓")]
        if effrank is not None:
            panels.insert(0, (axT, effrank, "o", "effective rank ↑"))
        else:
            axT.set_visible(False)
        for ax_, vals, mk, ylab in panels:
            for a, col, _ in NAMED:
                ax_.axvline(a, color=col, lw=0.8, ls=(0, (3, 2)), alpha=0.55, zorder=1)
            ax_.plot(xs, vals, mk + "-", color="#37474f", lw=1.4, ms=4.0, zorder=4)
            ax_.scatter([0.0, 1.0, x_inf], [vals[0], vals[2], vals[-1]], s=70, facecolors="none",
                        edgecolors=[C_A0, C_A1, C_AI], linewidths=1.4, zorder=6)
            ax_.set_ylabel(ylab)
            for sp in ("top", "right"):
                ax_.spines[sp].set_visible(False)
            ax_.grid(**GRID, zorder=0); ax_.set_axisbelow(True)
        if effrank is not None:
            axT.set_ylim(7.0, 11.5); axT.set_yticks([8, 9, 10, 11])
        axB.set_ylim(-0.0034, 0.0004)
        axB.set_yticks([0, -0.001, -0.002, -0.003], ["0", "−.001", "−.002", "−.003"])
        axT.tick_params(axis="x", labelbottom=False)
        # The named points, labelled where they sit: A=0 is RMSNorm, which is why the family
        # generalizes a normalizer rather than adding one, and A=∞ is unbounded, not AnchorNorm.
        for a, col, txt in NAMED:
            axT.text(a, 1.03, txt, transform=axT.get_xaxis_transform(), ha="center",
                     va="bottom", color=col, linespacing=1.1, fontweight="bold")
        axB.set_xlim(-0.30, x_inf + 0.30)
        axB.set_xticks(xs, ["0", "0.5", "1", "1.5", "2", "∞"])
        for t, a in zip(axB.get_xticklabels(), xs):     # tick colour follows the highlight
            for a_, col, _ in NAMED:
                if a == a_:
                    t.set_color(col); t.set_fontweight("bold")
        axB.set_xlabel("amplitude budget A (nats)")
        out = _save_camera(fig, "fig5_family", COL_W, dpi=140)
    print(f"[fig5] wrote {out}")


def fig_margin_vs_params() -> None:
    """Figure S4 (fig3_margin_vs_params): the AnchorNorm − RMSNorm paired margin vs model size.
    Through 0.48B it shows no trend with size. All points are 3-seed; d20 is the 0.477B model.
    Param counts are exact (untied wte+lm_head), measured from the checkpoints.

    Drawn at the column width it is printed at (COL_W), so its type prints at ~7pt like the
    other appendix figures; a wider drawing scaled down to a column would print it at 3-6pt."""
    # (depth, params [M], AnchorNorm − RMSNorm ΔBPB, n_seeds): the margins are row 1 of
    # tab_depth_margin (same runs); params are each model's total parameter count.
    pts = [(8, 58.7, -0.00303, 3), (10, 91.1, -0.00283, 3),
           (12, 135.3, -0.00353, 3), (20, 477.1, -0.00248, 3)]
    P = [p[1] for p in pts]; D = [p[2] for p in pts]
    rc = {"font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
          "legend.fontsize": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
          "ytick.major.width": 0.6, "xtick.minor.width": 0.5, "ytick.minor.width": 0.5}
    with plt.rc_context(rc):
        fig, ax = plt.subplots(figsize=(COL_W, 2.25))
        # all 3-seed points filled; d20 (0.48B) ringed as the largest model
        ladder = [(p, d) for (_, p, d, n) in pts if p < 400]
        ax.plot(P, D, "-", color=MODEL_COLOR["a1t"], lw=1.2, zorder=2)
        ax.scatter([p for p, _ in ladder], [d for _, d in ladder], s=28,
                   color=MODEL_COLOR["a1t"], zorder=4, label="d8, d10, d12")
        ax.scatter([477.1], [-0.00248], s=46, color=MODEL_COLOR["a1t"],
                   edgecolors="#c62828", linewidths=1.4, zorder=5, label="d20 (0.48B)")
        ax.axhline(0, color="#9e9e9e", lw=0.8, ls="--")
        ax.text(560, -0.00014, "no benefit (RMSNorm)", fontsize=7, color="#616161", ha="right")
        for depth, p, d, _ in pts:
            ax.annotate(f"d{depth}", (p, d), textcoords="offset points",
                        xytext=(4, 4), fontsize=7, color="#37474f")
        ax.set_xscale("log")
        ax.set_xlim(48, 620)
        ax.set_xticks([60, 100, 200, 400], ["60", "100", "200", "400"])
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_xlabel("parameters (M, log scale)")
        ax.set_ylim(0.00035, -0.0041)                 # inverted: better (more negative) is up
        ax.set_yticks([0, -0.001, -0.002, -0.003, -0.004],
                      ["0", "−.001", "−.002", "−.003", "−.004"])
        ax.set_ylabel("Δ val BPB")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        # No in-figure title: the caption carries the message.
        ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.2))
        fig.tight_layout(pad=0.3)
        out = FIG_DIR / "fig3_margin_vs_params.pdf"
        fig.savefig(out); fig.savefig(out.with_suffix(".png"), dpi=200); plt.close(fig)
    print(f"[fig3] wrote {out}")


def load_perturb_seeds() -> dict:
    """Group $MODEL_DIR/perturb_eval/*.json (eval_anchor_perturbation.py) by depth → model →
    per-seed records.

    Returns {"d12": {variant: [rec,...]}, "d20": {variant: [...]}} where variant ∈
    {van, a1t, ainf} and each rec has deltas/bpb/slope_pos/slope_neg/tol_band. Missing dir → {}.
    """
    out: dict = {"d12": {}, "d20": {}}
    for fp in sorted(glob.glob(str(PERTURB_DIR / "*.json"))):
        d = json.loads(Path(fp).read_text())
        tag = d["tag"]
        scale = "d20" if "-d20-" in tag or tag.endswith("-d20") else "d12"
        if "ainf" in tag:
            variant = "ainf"
        elif "a1t" in tag:
            variant = "a1t"
        elif "van" in tag:                       # r20d-van / an-vanilla
            variant = "van"
        else:
            continue
        out[scale].setdefault(variant, []).append(d)
    return out if any(out.values()) else {}


def _perturb_mean_curve(recs: list[dict]) -> tuple[list[float], "np.ndarray"]:
    """NaN-aware mean BPB(δ) across seeds: a δ that overflows in every seed stays NaN (a plotted
    gap); one that overflows in only some seeds is the mean of the others."""
    deltas = recs[0]["deltas"]
    mat = np.array([[float(b) for b in r["bpb"]] for r in recs], dtype=float)  # [seed, δ]
    return deltas, np.nanmean(mat, axis=0)


def _slopes(recs: list[dict]) -> tuple[float, float, float, float, float]:
    """Mean ± sd of (+side, −side) slope and mean tolerance band across seeds."""
    sp = np.array([r["slope_pos"] for r in recs]); sn = np.array([r["slope_neg"] for r in recs])
    band = np.array([r["tol_band"] for r in recs])
    return sp.mean(), sp.std(), sn.mean(), sn.std(), band.mean()


def fig_perturbation(data: dict) -> None:
    """Figure S5 (fig6_perturbation): what the bound does to fragility. ΔBPB vs a jitter δ
    (nats) of the anchor's scale. RMSNorm is invariant (flat); AnchorNorm degrades finitely and
    saturates; the unbounded model overflows to NaN on the δ<0 (anchor-collapse) side. Top d12
    (three models), bottom the 0.48B model at d20 (AnchorNorm vs RMSNorm)."""
    if not data:
        print("[fig6] no perturb_eval JSON — run scripts/run_anchor_perturbation.sh; skip"); return
    # Stacked for the two-column appendix (see the note in fig_radial_rank); shared δ axis.
    fig, (axL, axR) = plt.subplots(2, 1, figsize=(5.2, 6.4), sharex=True, sharey=True)
    for ax, scale, variants in [(axL, "d12", ["van", "a1t", "ainf"]), (axR, "d20", ["van", "a1t"])]:
        grp = data.get(scale, {})
        for variant in variants:
            if variant not in grp:
                continue
            deltas, mean = _perturb_mean_curve(grp[variant])
            base = mean[deltas.index(0.0)]
            ax.plot(deltas, mean - base, "o-", color=MODEL_COLOR[variant], lw=1.9, ms=4, label=MODEL_LABEL[variant])
        ax.axvline(0, color="#cccccc", lw=0.8); ax.axhline(0, color="#cccccc", lw=0.8)
        # mark the A=1 budget (the tanh saturates beyond ±1 nat)
        for xb in (-1.0, 1.0):
            ax.axvline(xb, color="#c62828", ls=":", lw=0.8)
        ax.set_ylabel("ΔBPB")
        ax.legend(frameon=False, fontsize=8, loc="upper center")
    axR.set_xlabel("δ (nats)")
    axL.annotate("unbounded overflows to NaN\n(δ ≤ −0.25) — the fragility",
                 xy=(-0.6, 0.9), xytext=(-1.9, 1.4), fontsize=7.5, color="#5a5a5a",
                 arrowprops=dict(arrowstyle="->", color="#9e9e9e", lw=0.8))
    # No suptitle: the caption carries the claim.
    fig.tight_layout()
    out = FIG_DIR / "fig6_perturbation.pdf"
    fig.savefig(out); fig.savefig(out.with_suffix(".png"), dpi=140); plt.close(fig)
    print(f"[fig6] wrote {out}")


def tab_perturb(data: dict) -> None:
    """tab6_perturb.md: anchor-perturbation sensitivity slopes dBPB/dδ (mean±sd, 3-seed), d12 +
    d20. Not one of the paper's tables; Figure S5 plots the same sweep."""
    if not data:
        print("[tab6] no perturb_eval JSON — skip"); return
    lines = ["# Anchor-perturbation sensitivity dBPB/dδ (nats⁻¹, 3-seed mean±sd). "
             "−side = anchor-collapse (fragility) direction. Band = |δ| with ΔBPB<0.01. ↓ better.",
             "", "| depth | model | +side slope | −side slope (collapse) | robust band | notes |",
             "|---|---|---|---|---|---|"]
    notes = {"van": "invariant (control)", "a1t": "bounded — finite/saturating",
             "ainf": "unbounded — NaN on δ≤−0.25"}
    for scale in ("d12", "d20"):
        for variant in ("van", "a1t", "ainf"):
            recs = data.get(scale, {}).get(variant)
            if not recs:
                continue
            sp, sps, sn, sns, band = _slopes(recs)
            lines.append(f"| {scale} | {MODEL_LABEL[variant]} | {sp:+.3f} ± {sps:.3f} | "
                         f"{sn:+.3f} ± {sns:.3f} | ±{band:.2f} | {notes[variant]} |")
    (TAB_DIR / "tab6_perturb.md").write_text("\n".join(lines) + "\n")
    print(f"[tab6] wrote {TAB_DIR / 'tab6_perturb.md'}")


WILD_DIR = ROOT / "data" / "wild_sink"

# Norm placement as shape, shared by the teaser (Fig 1) and the survey (Fig 2) so one
# visual vocabulary covers controlled and observational evidence. Public checkpoints
# occupy three of the five; the anchor read and the head-wise norm are ours alone, so
# they appear only in Fig 1.
# Placement, spelled out. "LN" is the LayerNorm family, RMSNorm included -- RMSNorm is
# LayerNorm without the mean-centering, so the superset reading is the standard one and it
# covers the whole population (Pythia and OLMo-1 are literal LayerNorm, the rest RMSNorm).
# Defined in the caption; the body text keeps naming the two separately. The head-wise
# entry says "headwise", not "write": that norm sits on the per-head value aggregate before
# w_o (--head-out-norm, anchor_norm/gpt/blocks.py), so the residual write itself is
# unnormalized. Calling it a write norm would conflate it with the reordered-norm cell
# (OLMo-2/3), which normalizes the sublayer output proper.
NORM_SHAPE = {
    "anchor_read":("*", "AN read"),
    "rms_read":   ("o", "LN read"),
    "write":      ("s", "LN write"),
    "sandwich":   ("D", "LN sandwich"),
    "headwise":   ("^", "LN headwise"),
}

# Apparent size per unit of matplotlib marker size (markersize squared, or scatter's s). At one
# size a star covers about a quarter of a diamond's area, so at equal sizes Fig 1's key would read
# star-small and diamond-large. _ms/_s take a circle-equivalent size and return the one that makes
# the marker look as large. True areas are o pi/4, s and D 1.0, ^ 0.5, * 0.281; matching those
# exactly overshoots, since the eye also judges a shape by how far its points reach, so the
# spiky shapes are counted above their area (set by eye at 9pt, against the circle).
MARKER_AREA = {"o": np.pi / 4, "s": 1.0, "D": 1.0, "^": 0.63, "*": 0.39}


def _ms(marker: str, ms: float) -> float:
    return ms * (MARKER_AREA["o"] / MARKER_AREA[marker]) ** 0.5


def _s(marker: str, s: float) -> float:
    return s * MARKER_AREA["o"] / MARKER_AREA[marker]


def _public_norm_kind(r) -> str:
    rd, wr = int(bool(r.get("read_norm"))), int(bool(r.get("write_norm")))
    return "sandwich" if (rd and wr) else ("write" if wr else "rms_read")


# Lineage as colour. Fig 1 merges generations to keep its strip at seven entries; here the
# survey is the subject, so each generation is its own shade of the family's Fig-1 hue --
# a reader carries "green = OLMo" between the figures and reads the generation off the
# shade. The split is load-bearing for OLMo, whose three generations sit in different
# cells of the read/write cross (OLMo-1 read-only, OLMo-2/3 write), and for Gemma, where
# only Gemma-3 adds QK norm. `mistral3` is the inventory's lump for the 2501/2512 line and
# holds Mistral-Small-24B alongside the Ministral-3 sizes -- named in the caption, because
# the label alone would not tell you that.
WILD_FAMILY = {                          # inventory family -> (label, colour)
    "deepseek2": ("DeepSeek-V2", "#00838f"),
    "gemma2":    ("Gemma-2",     "#ab47bc"),
    "gemma3":    ("Gemma-3",     "#6a1b9a"),
    "mistral":   ("Mistral",     "#ec407a"),
    # The inventory lumps the 2501/2512 line, so this one swatch covers Ministral-3 and
    # Mistral-Small-24B. Named that way in the legend rather than glossed in the caption --
    # a caption line is worth more than the four characters.
    "mistral3":  ("Mistral-3/Small", "#ad1457"),
    # OLMo-1 vs OLMo-2 is the write-norm contrast itself, and in Fig 3 they are two lines
    # with no marker to tell them apart -- so the pair gets the widest split in the family,
    # yellow-green against dark green, rather than two neighbouring greens.
    "olmo1":     ("OLMo-1",      "#8bc34a"),
    "olmo2":     ("OLMo-2",      "#2e7d32"),
    "olmo3":     ("OLMo-3",      "#1b5e20"),
    "pythia":    ("Pythia",      "#8d6e63"),
    "qwen3":     ("Qwen3",       "#c62828"),
    "smollm1":   ("SmolLM",      "#ffa000"),
    "smollm2":   ("SmolLM2",     "#ef6c00"),
    "smollm3":   ("SmolLM3",     "#bf360c"),
    # Ladder-only: TinyLlama has intermediate revisions but no inventory final, so it never
    # appears in Fig 2 (which iterates finals) and shows up only in Fig 3's left panel.
    # Blue-grey, the one neutral left that collides with nothing in the palette.
    "tinyllama": ("TinyLlama",   "#455a64"),
}


def load_wild_factors() -> list[dict]:
    """Public finals joined to the architecture inventory (read / write / QK norm) and to their
    probe results, via scripts.wild_factors.load."""
    try:
        from scripts.wild_factors import load as _load
        return _load()
    except Exception as exc:                              # inventory absent -> skip the panel
        print(f"[fig7] inventory join unavailable ({exc})")
        return []


# Families with intermediate-revision ladders -> write_norm. Only the keys are read: they
# select which short probe stems are ladder revisions.
LADDER_WRITE = {"pythia": 0, "olmo1": 0, "tinyllama": 0, "mistral": 0, "deepseek2": 0,
                "qwen3": 0, "olmo2": 1, "olmo3": 1}


def load_wild_sink() -> list[dict]:
    """Probe JSONs with short <family>-<size>-<revision> stems (e.g. pythia-1b-143B.json), the
    names earlier versions of the survey probe wrote; the training ladders are read from these.

    Stems named after the full model (e.g. Pythia-410M-Base.json) are finals only and are
    skipped here; inhouse-* files are kept with family "inhouse".
    """
    out = []
    for fp in sorted(glob.glob(str(WILD_DIR / "*.json"))):
        name = Path(fp).stem
        d = json.load(open(fp))
        rec = {"name": name, "peak": d["model"]["sink_ratio_bos_peak"],
               "cv": d["model"]["rms0_cv_at_peak"]}
        if name.startswith("inhouse-"):
            rec.update(family="inhouse", rev=None, size_b=None)
        else:
            parts = name.split("-", 2)
            if len(parts) < 3 or parts[0] not in LADDER_WRITE:
                continue                                   # full model-name stem: finals only
            family, size, rev = parts
            try:
                v = float(size[:-1])
            except ValueError:
                continue
            rec.update(family=family, rev=rev,
                       size_b=v / 1000 if size.endswith("m") else v)
        out.append(rec)
    return out


def fig_wild_finals() -> None:
    """Figure 2 (fig7a_wild_finals): the sink across the public finals.

    Public checkpoints only. Our models are in Fig 1, where their matched comparison is the
    point; drawn here they would put a controlled A/B inside an observational scatter and
    invite the reading that our checkpoint is one of the 35.

    Shape = norm placement, the vocabulary Fig 1 uses (NORM_SHAPE, defined once for both).
    Colour = lineage generation, the same family hues as Fig 1 split by generation.
    """
    finals = [r for r in load_wild_factors() if r.get("mag_peak") is not None]
    if len(finals) < 10:
        print(f"[fig7a] only {len(finals)} finals - skip"); return
    from matplotlib.lines import Line2D
    kinds = {_public_norm_kind(r) for r in finals}           # ours are absent by design
    with plt.rc_context(CAMERA_RC):
        fig = plt.figure(figsize=(COL_W, 3.30))
        ax = fig.add_axes([0.150, 0.385, 0.825, 0.545])
        fams_seen = set()
        for r in finals:
            lab, col = WILD_FAMILY.get(r["family"], (r["family"], "#9e9e9e"))
            mk = NORM_SHAPE[_public_norm_kind(r)][0]
            ax.scatter(r["params_text"] / 1e9, r["mag_peak"], marker=mk, s=_s(mk, 40),
                       facecolors=col, edgecolors="white", linewidths=0.5, zorder=4)
            fams_seen.add(r["family"])
        # Same reference as Fig 1's vertical cut: at 1.0 the first token is no larger than a
        # typical content token. No checkpoint falls below it; the empty band is the finding.
        ax.axhline(1, color="#b0bec5", lw=0.7, ls=(0, (3.5, 2)), zorder=1)
        ax.text(0.108, 0.615, "first token = typical token", color="#546e7a", va="center",
                ha="left", zorder=7)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(0.38, 1600)
        ax.set_xlim(0.1, 45)
        ax.set_xticks([0.1, 1, 10, 32], labels=["0.1", "1", "10", "32"])
        ax.tick_params(axis="x", which="minor", labelbottom=False)
        ax.set_yticks([1, 10, 100, 1000], labels=["1", "10", "100", "1000"])
        ax.tick_params(axis="y", which="minor", labelleft=False)
        # Axis labels name the quantity; the ratio that defines it is in the caption.
        ax.set_xlabel("parameters (billions, log)")
        ax.set_ylabel("peak sink ratio")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(**GRID, zorder=0); ax.set_axisbelow(True)
        # Placement (shape) in one row above the plot; lineage (colour) in a block below.
        hs = [Line2D([], [], marker=NORM_SHAPE[k][0], ls="", color="#546e7a",
                     ms=_ms(NORM_SHAPE[k][0], 5.5), label=NORM_SHAPE[k][1])
              for k in NORM_SHAPE if k in kinds]
        fig.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.56, 1.0), ncol=len(hs),
                   handlelength=0.8, handletextpad=0.4, columnspacing=1.4)
        order = [f for f in WILD_FAMILY if f in fams_seen]
        hc = [Line2D([], [], marker="o", ls="", color=WILD_FAMILY[f][1], ms=5.5,
                     label=WILD_FAMILY[f][0]) for f in order]
        fig.legend(handles=hc, loc="lower center", bbox_to_anchor=(0.53, 0.0), ncol=3,
                   handlelength=0.8, handletextpad=0.4, columnspacing=1.6, labelspacing=0.25)
        out = _save_camera(fig, "fig7a_wild_finals", COL_W)
    print(f"[fig7a] wrote {out} ({len(finals)} finals, {len(order)} lineages)")


# Fig 3's right block: two scale classes x three lineages, chosen so every comparison is
# size-matched. Pythia and OLMo-1 leave the residual write unnormalized, OLMo-2 does not --
# so each row of three panels is the write factor read at one scale.
# Pythia-1B, not 1.4B: at 16 layers it matches both OLMo 1B models, so within a class the
# panels are depth-matched and a cell means the same thing across the row. (1.4B is 24
# layers, which would make its cells a different height from the two beside it and invite
# reading a resampling artifact as a depth shift.) The 7B class is 32 layers throughout.
# (ladder stem, lineage, panel title). The stem indexes the intermediate revisions, not the
# final -- each panel is the whole training trajectory, layer by layer.
LADDER_HEAT = [("pythia-1b",   "pythia", "Pythia 1B"),
               ("olmo1-1b",    "olmo1",  "OLMo-1 1B"),
               ("olmo2-1b",    "olmo2",  "OLMo-2 1B"),
               ("pythia-6.9b", "pythia", "Pythia 6.9B"),
               ("olmo1-7b",    "olmo1",  "OLMo-1 7B"),
               ("olmo2-7b",    "olmo2",  "OLMo-2 7B")]


def load_ladder_layers(stem: str):
    """(token counts, per-layer sink ratio matrix) over a ladder's revisions.

    Returns tokens[n_rev] and M[n_rev, L] of `sink_ratio_bos` at each block input. The
    probe's last entry, past the last block input (the final-norm stream), returns to ~1 in
    every model and is dropped for the same reason the survey's peak is taken over block
    inputs.
    """
    out = []
    for fp in sorted(glob.glob(str(WILD_DIR / f"{stem}-*.json"))):
        rev = Path(fp).stem.rsplit("-", 1)[-1]
        if not rev.endswith("B") or not rev[:-1].replace(".", "").isdigit():
            continue                                   # 'main' / 'base' are not revisions
        d = json.load(open(fp))
        L = d["meta"]["num_layers"]
        out.append((float(rev[:-1]), [l["sink_ratio_bos"] for l in d["layers"][:L]]))
    out.sort()
    return np.array([t for t, _ in out]), np.array([v for _, v in out], dtype=float)


def _log_edges(t: np.ndarray) -> np.ndarray:
    """Cell edges at the geometric midpoints between checkpoints, ends extrapolated.

    The revisions are spaced by doubling, so a checkpoint is a *sample* of a trajectory,
    not an interval -- midpoint edges say that without pretending to interpolate.
    """
    lt = np.log10(t)
    e = np.empty(len(lt) + 1)
    e[1:-1] = (lt[:-1] + lt[1:]) / 2
    e[0] = lt[0] - (e[1] - lt[0])
    e[-1] = lt[-1] + (lt[-1] - e[-2])
    return 10 ** e


def fig_wild_ladders(recs: list[dict]) -> None:
    """Figure 3 (fig7b_wild_ladders): grown, not born, and a *depth band*, not a layer.

    Left: peak sink ratio (top) and the cross-sample CV of the first token's RMS (bottom) over
    training tokens across the intermediate-checkpoint ladders, coloured by lineage exactly as
    Fig 2. Right: per-layer sink ratio over training tokens for six size-matched ladders
    (LADDER_HEAT) -- the same write factor the survey identifies, read down the stack instead
    of across parameters.
    """
    from matplotlib.colors import TwoSlopeNorm
    ladders: dict[str, list] = {}
    for r in recs:
        if r["family"] in LADDER_WRITE and r["rev"] not in ("main", "base"):
            key = f"{r['family']}-{r['size_b']:g}b"
            ladders.setdefault(key, []).append((float(r["rev"].rstrip("B")), r["peak"], r["cv"]))
    if len(ladders) < 4:
        print(f"[fig7b] only {len(ladders)} ladders - skip"); return
    with plt.rc_context(CAMERA_RC):
        _draw_wild_ladders(ladders, TwoSlopeNorm)


UNDER_HATCH, UNDER_HATCH_LW = "///", 0.6       # fig7b: cells below 1x (0.5pt is the stroke floor)


def _draw_wild_ladders(ladders: dict, TwoSlopeNorm) -> None:
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Rectangle
    fig = plt.figure(figsize=(TEXT_W, 3.55))
    # Left column: two measures on one x-axis, stacked -- the sink's size (top) and how
    # weight-determined the first token has become (bottom). The claim is that the second
    # happens while the first grows, so they share the axis.
    axL = fig.add_axes([0.068, 0.560, 0.300, 0.385])
    axC = fig.add_axes([0.068, 0.135, 0.300, 0.350], sharex=axL)
    seen, olmo2_tips = set(), []
    for key, pts in sorted(ladders.items()):
        pts.sort()
        fam = key.split("-")[0]
        lab_txt, color = WILD_FAMILY.get(fam, (fam, "#9e9e9e"))
        axL.plot([p[0] for p in pts], [p[1] for p in pts], "o-", ms=2.4, lw=1.0,
                 color=color, alpha=0.85, label=lab_txt if fam not in seen else None)
        seen.add(fam)
        if fam == "olmo2":
            olmo2_tips.append([pts[-1][0], pts[-1][1], key.split("-", 1)[1].upper()])
        # Bottom: the cross-sample CV of the first token's RMS, same colour and x. Dashed =
        # the two ladders that never build amplitude; they are the ones that go the other way.
        cv = [(p[0], p[2]) for p in pts if p[2] is not None]
        if cv:
            flat = pts[-1][1] < 2.5
            axC.plot([p[0] for p in cv], [p[1] for p in cv], "o--" if flat else "o-",
                     ms=2.4, lw=1.6 if flat else 1.0, color=color, alpha=1.0 if flat else 0.8)
    # Size labels for OLMo-2 only: its four sizes are the ones the text reads (the 32B
    # exception, the flat 7B/13B), and fourteen 9pt labels cannot share this panel. Tips
    # closer than one text line merge into one label rather than drifting off their lines.
    olmo2_tips.sort(key=lambda t: t[1])
    merged: list[list] = []
    for x, y, txt in olmo2_tips:
        if merged and np.log10(y) - np.log10(merged[-1][1]) < 0.30:
            parts = merged[-1][2].split(", ") + [txt]
            merged[-1][2] = ", ".join(sorted(parts, key=lambda p: float(p[:-1])))
            merged[-1][1] = (merged[-1][1] * y) ** 0.5
        else:
            merged.append([x, y, txt])
    for x, y, txt in merged:
        axL.annotate(txt, (x, y), color=WILD_FAMILY["olmo2"][1], textcoords="offset points",
                     xytext=(4, 0), va="center")
    axL.axhline(1, color="#b0bec5", lw=0.7, ls=(0, (3.5, 2)))
    axL.set_xscale("log"); axL.set_yscale("log")
    axL.set_ylim(0.75, 700)
    axL.set_yticks([1, 10, 100], labels=["1", "10", "100"])
    axL.tick_params(axis="y", which="minor", labelleft=False)
    axL.set_ylabel("peak sink ratio")
    axL.tick_params(axis="x", which="both", labelbottom=False)
    axL.legend(loc="upper left", ncol=2, handlelength=1.4, columnspacing=0.9)
    axC.set_xscale("log"); axC.set_yscale("log")
    axC.set_xlim(1.4, 1.2e4)
    axC.set_xticks([1e1, 1e2, 1e3, 1e4], labels=["10", "100", "1k", "10k"])
    axC.tick_params(axis="x", which="minor", labelbottom=False)
    axC.set_ylim(2.6e-3, 3.4)
    axC.set_yticks([0.01, 0.1, 1], labels=["0.01", "0.1", "1"])
    axC.tick_params(axis="y", which="minor", labelleft=False)
    axC.set_xlabel("training tokens (billions, log)")
    axC.set_ylabel("CV of rms(x₀)")
    # The two end-states are disjoint, so say which is which rather than leaving the reader
    # to trace fourteen lines back to a legend.
    axC.annotate("no amplitude built", (0.985, 0.92), xycoords="axes fraction",
                 ha="right", va="center", color="#2e7d32")
    axC.annotate("amplitude built", (0.985, 0.08), xycoords="axes fraction",
                 ha="right", va="center", color="#6d4c41")
    for ax in (axL, axC):
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(**GRID); ax.set_axisbelow(True)

    # Right: layer x training tokens over six ladders. Each panel is the full trajectory,
    # so "grown, not born" and "a band, not a layer" are the same picture.
    panels = [(stem, fam, lab, *load_ladder_layers(stem)) for stem, fam, lab in LADDER_HEAT]
    panels = [p for p in panels if len(p[3])]
    # Diverging about 1.0, the reference the other figures draw as a dashed line: blue is a
    # first token smaller than a typical one, red larger; centred on log10.
    norm = TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=2.6)
    xlo = min(_log_edges(t)[0] for *_x, t, _M in panels)
    xhi = max(_log_edges(t)[-1] for *_x, t, _M in panels)
    X0, X1, GAP = 0.492, 0.872, 0.012
    W = (X1 - X0 - 2 * GAP) / 3
    ROWS = [(0.565, 0.355), (0.135, 0.355)]              # (bottom, height) per scale class
    mesh = None
    for k, (stem, fam, lab, t, M) in enumerate(panels):
        r, c = divmod(k, 3)
        a = fig.add_axes([X0 + c * (W + GAP), ROWS[r][0], W, ROWS[r][1]])
        # No cell edges: the only compliant stroke (0.5pt) is wider than the gap it would
        # draw in the deep panels, and an unbroken field is what the data is.
        mesh = a.pcolormesh(_log_edges(t), np.linspace(0, 100, M.shape[1] + 1),
                            np.log10(np.maximum(M, 1e-3)).T, cmap="RdBu_r", norm=norm,
                            edgecolors="none")
        # Print and colour-blind readers: the two halves of a diverging map meet again in grey, so
        # a first token at 0.15x would print as dark as one at 300x -- and OLMo-2-7B, the write-norm
        # contrast, is almost all below 1x. Cells below the reference also carry a texture: white,
        # so it shows on the dark cells where the halves could be confused (on the palest it fades,
        # where either half reads "about 1x").
        xe, ye = _log_edges(t), np.linspace(0, 100, M.shape[1] + 1)
        under = [Rectangle((xe[i], ye[j]), xe[i + 1] - xe[i], ye[j + 1] - ye[j])
                 for i, j in zip(*np.nonzero(np.asarray(M) < 1))]
        if under:
            a.add_collection(PatchCollection(under, facecolor="none", edgecolor="none", linewidth=0,
                                             hatch=UNDER_HATCH, hatchcolor="white",
                                             hatch_linewidth=UNDER_HATCH_LW))
        a.set_xscale("log"); a.set_xlim(xlo, xhi); a.set_ylim(0, 100)
        a.set_title(lab, color=_text_ink(WILD_FAMILY[fam][1]))
        a.set_xticks([10, 100, 1000], labels=(["10", "100", "1k"] if r == 1 else []))
        a.tick_params(axis="x", which="minor", labelbottom=False, length=1.5)
        a.set_yticks([0, 50, 100], labels=(["0", "50", "100"] if c == 0 else []))
        if c:
            a.tick_params(axis="y", length=0)
        for sp in a.spines.values():
            sp.set_linewidth(0.5); sp.set_color("#b0bec5")
    fig.text(X0 + 1.5 * W + GAP, 0.022, "training tokens (billions, log)", ha="center")
    fig.text(X0 - 0.064, ROWS[1][0] + (ROWS[0][0] + ROWS[0][1] - ROWS[1][0]) / 2,
             "relative depth (% of blocks)", va="center", rotation=90)
    cax = fig.add_axes([0.893, ROWS[1][0], 0.013, ROWS[0][0] + ROWS[0][1] - ROWS[1][0]])
    # No extend arrows: the scale spans the data (0.14 to 340).
    cb = fig.colorbar(mesh, cax=cax)
    cb.set_ticks([-1, 0, 1, 2]); cb.set_ticklabels(["0.1", "1", "10", "100"])
    cb.set_label("sink ratio (log)")
    cax.fill_between([0, 1], -1.0, 0.0, facecolor="none", edgecolor="none", linewidth=0,
                     hatch=UNDER_HATCH, hatchcolor="white", hatch_linewidth=UNDER_HATCH_LW)
    cax.set_xlim(0, 1)
    cb.outline.set_visible(False)
    out = _save_camera(fig, "fig7b_wild_ladders", TEXT_W)
    print(f"[fig7b] wrote {out} ({len(ladders)} ladders; {len(panels)} maps, "
          f"{sum(len(p[3]) for p in panels)} revisions)")


def load_sink_dynamics() -> dict:
    """Emergence series of the dense-checkpoint d12 runs (run_sink_emergence_d12_*.sh).

    Reads data/wild_sink/inhouse-an-r26-*-d12-s<seed>-step<N>.json, written by
    wild_sink_inhouse.py --steps all --sink-mass, and returns per model, per seed, a sorted list
    of (step, peak sink ratio, mean pos-0 attention mass). The glob keeps d12 only: the d20
    run's revisions (39-point token grid, seed 42) share the tag prefix and would interleave
    into the seed-42 series as a sawtooth. The "ainf" runs of this series were launched with
    no --anchor-bound, so they trained the default A=1: a second AnchorNorm replicate, not the
    unbounded model. fig_dynamics uses only "van" and "a1t"."""
    out: dict[str, dict[int, list]] = {}
    for f in glob.glob(str(WILD_DIR / "inhouse-an-r26-*-d12-s*-step*.json")):
        base = os.path.basename(f)
        variant = _variant_of(base)
        seed = int(base.split("-s")[1].split("-")[0])
        step = int(base.rsplit("step", 1)[1].split(".")[0])
        d = json.load(open(f))
        L = d["meta"]["num_layers"]
        peak = max(d["layers"][:L], key=lambda x: x["sink_ratio_bos"])["sink_ratio_bos"]
        out.setdefault(variant, {}).setdefault(seed, []).append(
            (step, peak, d["model"]["sink_mass_mean"]))
    for variant in out:
        for seed in out[variant]:
            out[variant][seed].sort()
    return out


def _half_rise(steps: list[float], vals: list[float]) -> float | None:
    """Step at which `vals` first reaches half its late-plateau value (linear interp).
    Plateau = mean of the last five revisions; compares curve *shapes*, which is what
    the ordering claim needs since the two series carry different units."""
    plateau = sum(vals[-5:]) / 5
    target = plateau / 2
    for i in range(1, len(steps)):
        if vals[i - 1] < target <= vals[i]:
            f = (target - vals[i - 1]) / (vals[i] - vals[i - 1])
            return steps[i - 1] + f * (steps[i] - steps[i - 1])
    return None


def fig_dynamics(data: dict) -> None:
    """Figure S3 (fig8_dynamics): d12, 3 seeds per model. Top: the ordering test -- in the
    RMSNorm model both series are normalised by their own late plateau, so the horizontal gap
    between them is the lead. Bottom: the intervention -- magnitude sink vs step, RMSNorm vs
    AnchorNorm."""
    seeds = sorted(data["van"])
    # Stacked for the two-column appendix (see the note in fig_radial_rank).
    fig, axes = plt.subplots(2, 1, figsize=(5.6, 7.2))

    def mean_hr(variant, idx):
        hs = [h for seed in seeds
              if (h := _half_rise([x[0] for x in data[variant][seed]],
                                  [x[idx] for x in data[variant][seed]])) is not None]
        return sum(hs) / len(hs)

    # --- top: normalised ordering, RMSNorm model (where magnitude actually grows)
    ax = axes[0]
    for idx, color, lab in ((2, "#c62828", "functional sink (pos-0 attention mass)"),
                            (1, "#424242", "magnitude sink (first-token RMS ratio)")):
        for j, seed in enumerate(seeds):
            s = data["van"][seed]
            v = [x[idx] for x in s]
            plateau = sum(v[-5:]) / 5
            ax.plot([x[0] for x in s], [y / plateau for y in v], color=color, lw=1.4,
                    alpha=0.85, label=lab if j == 0 else None)
        ax.axvline(mean_hr("van", idx), color=color, ls=":", lw=1.6)
    t_mass, t_mag = mean_hr("van", 2), mean_hr("van", 1)
    ax.axhline(0.5, color="#9e9e9e", lw=0.9, ls="--")
    ax.axvspan(t_mass, t_mag, color="#ffcdd2", alpha=0.45, zorder=0)
    ax.annotate("", xy=(t_mag, 0.5), xytext=(t_mass, 0.5),
                arrowprops=dict(arrowstyle="<->", color="#b71c1c", lw=1.6))
    ax.text(t_mag + 90, 0.44, f"+{t_mag - t_mass:.0f} steps (3/3 seeds)",
            ha="left", va="center", fontsize=9, color="#b71c1c", fontweight="bold")
    ax.set_ylim(0, 1.35); ax.set_xlim(0, 2600)
    ax.set_xlabel("step")
    ax.set_ylabel("fraction of plateau")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")

    # --- bottom: the intervention
    ax = axes[1]
    for variant in ("van", "a1t"):
        for j, seed in enumerate(seeds):
            s = data[variant][seed]
            ax.plot([x[0] for x in s], [x[1] for x in s], color=MODEL_COLOR[variant], lw=1.4,
                    alpha=0.85, label=MODEL_LABEL[variant] if j == 0 else None)
    ax.set_yscale("log"); ax.set_xlim(0, 2600)
    ax.set_xlabel("step"); ax.set_ylabel("sink ratio")
    ax.legend(frameon=False, fontsize=9, loc="center right")

    # No suptitle: the caption carries the claim.
    fig.tight_layout()
    out = FIG_DIR / "fig8_dynamics.pdf"
    fig.savefig(out); fig.savefig(out.with_suffix(".png"), dpi=140); plt.close(fig)
    print(f"[fig8] wrote {out}")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    q = load_unbounded_quant_seeds()
    fig_quant_payoff(load_relu2_quant())
    tab_quant(q)
    tab_depth_margin()
    tab_controls()
    fig_family()
    fig_margin_vs_params()
    tab_awq(load_awq_seeds())
    tab_denom(load_denom_seeds())
    rad = load_radial()
    fig_sink_vs_depth(rad)
    fig_radial_rank(rad)
    pert = load_perturb_seeds()
    fig_perturbation(pert)
    tab_perturb(pert)
    fig_wild_finals()
    fig_wild_ladders(load_wild_sink())
    fig_dynamics(load_sink_dynamics())
    fig_teaser()


# ======================================================================================
# Figure 1 (fig0_teaser, fig_teaser): the paper in one column, symptom -> treatment -> cost.
#
# Three parts:
#   (1) symptom    the plane: amplitude vs valve, the two things "attention sink" names;
#   (2) treatment  marker shape: read-side vs write-side norms, the two places an
#                  intervention can act;
#   (3) cost       the bar panels: representation / quantization / loss, what each treatment
#                  buys and is charged.
# Numbers are the ReLU² d12 four-variant panel of Table 2 (RMSNorm, head-wise, sandwich,
# AnchorNorm), 3 seeds.
#
# The bar panels are not a clean sweep: sandwich has the smallest INT8 damage and pays the
# most loss. The figure shows that each treatment buys something and is charged somewhere.


# The teaser is drawn at d12 only. Numbers for other depths are deliberately not kept here as
# a second table: a stale copy of the numbers is easy to plot by accident.
TEASER_DEPTH = 12
D12_SRC = {"RMSNorm":    "an-rp40-relu2-van-d12-bs32-s*",
           "head-wise":  "an-rp44-relu2-hwLR-d12-bs32-s*",
           "sandwich":   "an-rp44-relu2-sand-d12-bs32-s*",
           "AnchorNorm": "an-rp40-relu2-a1t-d12-bs32-s*"}
# Bar-panel values at d12, per model: (H(X), INT8 delta, delta bpb), Table 2's H(X), INT8 Δ
# and Δbpb columns. All three come from the same models, d12, device batch 32, seeds 42, 123
# and 456: an-rp40-relu2-{van,a1t} (run_relu2_swiglu_d12.sh) and an-rp44-relu2-{hwLR,sand}
# (run_norm_panel_d12.sh), all at 2520 steps. Each value is a mean over the three seeds:
#   dbpb   paired Δ final val BPB against RMSNorm.
#   H(X)   `entropy_min` (the minimum matrix entropy over layers) from compression_valley.py,
#          which run_norm_panel_d12.sh runs on all four models.
#   INT8   w8a8_pertensor − fp16 val BPB from quant_eval.py, the four models in one pass
#          (identical eval batches, so they are paired token-for-token within a seed).
# A None cell would be left without a bar (never drawn as zero); at d12 every cell is filled.
D12_PANEL = {"RMSNorm":    (0.6267, 0.13171,  0.000000),
              "head-wise":  (2.1536, 0.03987, -0.002368),
              "sandwich":   (2.4010, 0.01613, +0.005203),
              "AnchorNorm": (4.0001, 0.01876, -0.003524)}


def _last3(v):
    """Mean over the last three layers -- the statistic the paper reports for matched
    comparisons; the per-layer max is not used for them."""
    import statistics as _st
    return _st.mean(v[-3:])


def _teaser_variants():
    """The d12 panel, one tuple per model: (label, amplitude, valve, seed count, H(X),
    INT8 Δ, Δbpb, min amplitude, max amplitude).

    A model with no sink probe file is returned with amplitude and valve None, so the bar
    panels keep their four rows and the layout does not move. Seed counts are per model, not
    pooled.
    """
    import statistics as _st
    out = []
    for lab, pat in D12_SRC.items():
        A, V = [], []
        for f in sorted(glob.glob(str(WILD_DIR / f"inhouse-{pat}.json"))):
            j = json.load(open(f)); m = j["model"]
            # Last-3 mean, not peak: a max is an argmax over layers, so it reads a different
            # layer for each model and is biased upward by depth. Probe files that lack
            # sink_ratio_bos_last3 (written before the probe stored it) are recomputed from
            # the per-layer arrays.
            A.append(m.get("sink_ratio_bos_last3") or
                     _last3([l["sink_ratio_bos"] for l in j["layers"]][:-1]))
            sm = j.get("sink_mass")
            if m.get("sink_mass_last3") is not None or sm:
                V.append(m.get("sink_mass_last3") or _last3(sm))
        amp = _st.mean(A) if A else None
        d = _st.mean(V) if V else None
        # min/max amplitude across seeds: fig_teaser refuses to plot a mean whose seeds
        # straddle the 1x cut, since the mean alone would assert a side the model does not take.
        lo, hi = (min(A), max(A)) if A else (None, None)
        out.append((lab, amp, d, len(A), *D12_PANEL[lab], lo, hi))
    return out


# NORM_SHAPE (placement as shape) and _public_norm_kind live up with the survey figure,
# which shares them -- one definition, so the two figures cannot drift into different
# markers or different words for the same cell.

# One colour per family, ours included; sub-generations are merged so the strip stays at
# seven entries. OLMo is the one merge that spans a norm placement (OLMo-1 reads RMS, OLMo-2/3
# add a write norm), which puts one colour in both corners -- the intended reading, since the
# shape says which norm each point carries.
FAMILY_MERGE = {"smollm1": "SmolLM", "smollm2": "SmolLM", "smollm3": "SmolLM",
                "mistral": "Mistral", "mistral3": "Mistral",
                "gemma2": "Gemma", "gemma3": "Gemma", "pythia": "Pythia",
                "olmo1": "OLMo", "olmo2": "OLMo", "olmo3": "OLMo", "qwen3": "Qwen3",
                "deepseek2": "DeepSeek"}
OURS_COLOR = "#1565c0"                       # AnchorNorm blue, as everywhere else in the paper
FAMILY_COLOR = {"DeepSeek": "#00838f", "Gemma": "#6a1b9a", "Mistral": "#ad1457",
                "OLMo": "#2e7d32", "Pythia": "#8d6e63", "Qwen3": "#c62828",
                "SmolLM": "#ef6c00"}


def _tint(colour: str, f: float) -> str:
    """The colour mixed a fraction f of the way to white: the same hue, quieter."""
    r, g, b = matplotlib.colors.to_rgb(colour)
    return matplotlib.colors.to_hex((r + (1 - r) * f, g + (1 - g) * f, b + (1 - b) * f))


# Fig 1's public checkpoints are context for our four models, so they are drawn as opaque tints
# of their family hue (not alpha: overlaps would mix into new colours) and ours stay at full
# strength on top. The hues themselves are Fig 2's and Fig 3's, so "green = OLMo" still carries.
TEASER_TINT = 0.40
PANEL_OTHER = "#94a3b8"                     # slate: the three models that are not AnchorNorm


def fig_teaser() -> None:
    variants = _teaser_variants()
    MODEL_KIND = {"RMSNorm": "rms_read", "head-wise": "headwise",
                "sandwich": "sandwich", "AnchorNorm": "anchor_read"}
    from matplotlib.lines import Line2D
    # Inches. The figure must sit at the top of page 1's right column, above the three text
    # lines that come before its anchor in the paper's source, so figure + caption get ~430pt:
    # the height is that budget, not a free choice. Bottom to top: bar ticks, bars, bar titles,
    # family strip, the plane's tick labels, the plane.
    H = 3.50
    AX_L, AX_W = 0.55, 2.70                               # the plane's left edge and width
    AX_B, AX_H = 1.56, 1.90                               # the plane's bottom and height
    STRIP_Y = 1.195                                       # family strip's centre
    BAR_B, BAR_H = 0.19, 0.68                             # bar panels' bottom and height
    with plt.rc_context(CAMERA_RC):
        fig = plt.figure(figsize=(COL_W, H))
        # ---------------- the plane: amplitude x valve ---------------------------------
        ax = fig.add_axes([AX_L / COL_W, AX_B / H, AX_W / COL_W, AX_H / H])
        # One cut, unit-free: amplitude 1.0 means the anchor is no larger than a typical
        # content token. There is no meaningful fixed cut on the valve axis: absolute position-0
        # mass grows with depth, so a threshold would rank depths, not treatments.
        ax.axvline(1.0, color="#b0bec5", lw=0.7, ls=(0, (3.5, 2)), zorder=1)
        # Labelled in the empty band above the data, where 9pt text collides with nothing.
        ax.text(1.08, 1.12, "anchor = typical token", color="#546e7a", va="center",
                ha="left", zorder=7)
        fams_seen = {}
        pts = []
        for r in load_wild_factors():
            if not r.get("mag_layers") or not r.get("valve_layers"):
                continue
            fam = FAMILY_MERGE.get(r["family"], r["family"])
            col = FAMILY_COLOR.get(fam, "#9e9e9e")
            pts.append((12 + 36 * (r["params_text"] / 3.2e10) ** 0.5, _last3(r["mag_layers"]),
                        _last3(r["valve_layers"]), NORM_SHAPE[_public_norm_kind(r)][0], col))
            fams_seen[fam] = col
        # Largest first, so a small model is never hidden under a large one; the white rim
        # keeps overlapping markers apart, since they are opaque.
        for s, x, y, mk, col in sorted(pts, key=lambda p: -p[0]):
            ax.scatter(x, y, s=_s(mk, s), marker=mk, facecolors=_tint(col, TEASER_TINT),
                       edgecolors="white", linewidths=0.5, zorder=3)
        # Ours: one colour, shape = its norm; arrows are the shift from RMSNorm. The three
        # targets sit almost on one horizontal line, so straight arrows would share a shaft:
        # each bends by its own amount instead, fanning out from the RMSNorm point. Drawn
        # dark and above the public points, which they cross.
        plotted = [(lab, x, y) for lab, x, y, *_r in variants if x is not None]
        base = next((p for p in plotted if p[0] == "RMSNorm"), None)
        BEND = {"AnchorNorm": 0.09, "head-wise": 0.0, "sandwich": -0.09}
        for lab, x, y in plotted:
            if base is None or lab == "RMSNorm":
                continue
            ax.annotate("", xy=(x, y), xytext=(base[1], base[2]),
                        arrowprops=dict(arrowstyle="-|>,head_width=0.2,head_length=0.45",
                                        color="#455a64", lw=0.8, shrinkA=5, shrinkB=6,
                                        connectionstyle=f"arc3,rad={BEND.get(lab, 0.0)}"),
                        zorder=5)
        # No seed-range bars: every model's three seeds sit on one side of the 1x cut, which the
        # caption states (3/3), and the bars read as stray strokes under the markers. If a
        # model ever straddles the cut, its mean would claim a side it does not take: stop.
        for a in variants:
            if a[7] is not None and a[7] < 1.0 < a[8]:
                raise ValueError(f"[fig0] {a[0]} seeds straddle the 1x cut ({a[7]:.2f}-{a[8]:.2f}); "
                                 "plot the seed range")
        # The white rim is stroked on the outline, so it eats into a star's thin points far more
        # than into a disc or a diamond: the plotted star gets that back (by eye), so it matches
        # the key, whose markers have no rim.
        for lab, x, y in plotted:
            mk = NORM_SHAPE[MODEL_KIND[lab]][0]
            ax.scatter(x, y, marker=mk, s=_s(mk, 70) * (1.3 if mk == "*" else 1.0),
                       color=OURS_COLOR, edgecolors="white", linewidths=0.7, zorder=6)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_ylim(4e-4, 1.75)
        # Plain tick numbers: a log formatter's "10^{-3}" sets its exponent at 6.3pt.
        ax.set_xticks([1, 10], labels=["1", "10"])
        ax.set_yticks([1e-3, 1e-2, 1e-1, 1], labels=["0.001", "0.01", "0.1", "1"])
        ax.tick_params(which="minor", labelbottom=False, labelleft=False)
        # The x label sits in the tick row's empty right end (ticks are only at 1 and 10),
        # which saves the line a label under the ticks would take.
        ax.set_xlabel("amplitude", ha="right")
        ax.xaxis.set_label_coords(1.0, -0.035, transform=ax.transAxes)
        ax.xaxis.label.set_va("top")
        ax.set_ylabel("valve")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(**GRID, zorder=0); ax.set_axisbelow(True)
        hs = [Line2D([], [], marker=m, ls="", color="#546e7a", ms=_ms(m, 6), label=l)
              for m, l in NORM_SHAPE.values()]
        # A white panel behind the shape key, so the grid lines stop at its edge.
        ax.legend(handles=hs, loc="lower right", handlelength=0.8, handletextpad=0.4,
                  labelspacing=0.2, frameon=True, facecolor="white", edgecolor="none",
                  framealpha=0.9, borderpad=0.3)
        # ---------------- family colour strip ------------------------------------------
        # Ours first (top left of the strip) and in bold: it is the series the eye should
        # find first. matplotlib fills legend columns top to bottom.
        order = [(f"ours (d{TEASER_DEPTH})", OURS_COLOR)]
        order += [(f, _tint(FAMILY_COLOR[f], TEASER_TINT)) for f in FAMILY_COLOR if f in fams_seen]
        hc = [Line2D([], [], marker="o", ls="", color=c, ms=6, label=f) for f, c in order]
        leg = fig.legend(handles=hc, loc="center",
                         bbox_to_anchor=((AX_L + AX_W / 2) / COL_W, STRIP_Y / H),
                         ncol=4, handlelength=0.8, handletextpad=0.3, columnspacing=1.0,
                         labelspacing=0.25)
        leg.get_texts()[0].set_color(OURS_COLOR)
        leg.get_texts()[0].set_fontweight("bold")
        # ---------------- the bar panels -------------------------------------------------
        # What each model buys and is charged, in the measures of Table 2. Row names come
        # from the shape legend, so the two panels cannot drift into different words.
        labels = [NORM_SHAPE[MODEL_KIND[a[0]]][1] for a in variants]
        ypos = np.arange(len(labels))[::-1]
        cols = [(OURS_COLOR if a[0] == "AnchorNorm" else PANEL_OTHER) for a in variants]
        # The row names need the room left of the first panel; the last panel's right edge
        # lines up with the plane's, so the figure has one right margin.
        PG, PX = 0.14, 0.80                               # gap, first panel's left (in)
        PW = (AX_L + AX_W - PX - 2 * PG) / 3              # panel width (in)
        for k, (i, title, div) in enumerate([(4, "H(X) ↑", False),
                                             (5, "INT8 Δ ↓", False),
                                             (6, "Δbpb ×1000 ↓", True)]):
            a2 = fig.add_axes([(PX + k * (PW + PG)) / COL_W, BAR_B / H, PW / COL_W, BAR_H / H])
            raw = [a[i] for a in variants]
            have = [v for v in raw if v is not None]
            if div:
                # In thousandths, so the ticks read -3.5 / 0 / +5.2: at 9pt the bpb values
                # themselves (-.0035) would overlap the zero label in a 0.7in panel.
                raw = [None if v is None else 1000 * v for v in raw]
                have = [1000 * v for v in have]
            a2.barh([y for y, v in zip(ypos, raw) if v is not None], have,
                    height=0.62, edgecolor="none", zorder=3,
                    color=[c for c, v in zip(cols, raw) if v is not None])
            a2.set_yticks(ypos, labels if k == 0 else [])
            if k == 0:
                for t, a in zip(a2.get_yticklabels(), variants):
                    anch = a[0] == "AnchorNorm"
                    t.set_color(OURS_COLOR if anch else "#546e7a")
                    if anch:
                        t.set_fontweight("bold")
            a2.set_title(title, color="#37474f")
            a2.tick_params(axis="y", length=0)
            for sp in ("top", "right", "left"):
                a2.spines[sp].set_visible(False)
            # Every panel gets its zero line; in the last it is also the RMSNorm row.
            a2.axvline(0, color="#37474f", lw=0.8, zorder=4)
            if div:
                lo, hi = min(have + [0.0]), max(have + [0.0])
                pad = 0.12 * (hi - lo)
                a2.set_xlim(lo - pad, hi + pad)
                a2.set_xticks([lo, 0, hi], [f"−{abs(lo):.1f}", "0", f"+{hi:.1f}"])
            else:
                top = max(have)
                a2.set_xlim(0, top * 1.18)
                a2.set_xticks([0, top], ["0", f"{top:.2f}" if top < 1 else f"{top:.0f}"])
            a2.grid(axis="x", **GRID, zorder=0); a2.set_axisbelow(True)
        out = _save_camera(fig, "fig0_teaser", COL_W)
    print(f"[fig0] wrote {out}")


# The __main__ guard stays last: main() uses globals defined throughout the file (the
# teaser's, and OURS_COLOR in fig_family), so all module-level code must run first. Keep new
# figure code above this line.
if __name__ == "__main__":
    main()
