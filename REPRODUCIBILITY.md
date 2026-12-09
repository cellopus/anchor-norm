# Reproducibility

This document gives the computing infrastructure, the final hyperparameters, and every swept range with its selection criterion. It closes with a map from each result in the paper to the flags and scripts that produced it.

## 1. Computing infrastructure

| | |
|---|---|
| GPUs | NVIDIA Hopper (H800 PCIe 80 GB, H100 SXM 80 GB, one H200 141 GB node). Most runs trained on a node with two H800 PCIe GPUs; the 0.78B runs and several d12 grids trained on rented 4-GPU H100 SXM / H200 nodes. Cross-node training is out of scope. |
| CPU / RAM | 120 cores, 768 GB (only the data loader uses them; requirements are modest) |
| OS | Ubuntu 24.04 LTS (Linux 6.8) |
| Python | 3.14 (pinned in `.python-version`; managed by `uv`) |
| PyTorch | 2.12.0+cu130 (CUDA 13.0 wheels; exact hashes of every dependency in `uv.lock`) |
| Key libraries | `rustbpe` + `tiktoken` (BPE), `pyarrow` (Parquet), `wandb` (optional logging) |
| Precision | bf16 compute, fp32 master where the optimizer requires it; `--matmul-precision highest` (default) |
| Launch | `OMP_NUM_THREADS=1 torchrun --nproc-per-node=N -m scripts.base_train ...`; gradient sync lives inside `DistMuonAdamW`, no DDP wrapper |
| Compile | the model is compiled with `torch.compile` (dynamic shapes); the optimizer's step functions run eagerly, as in every reported run |

Logged wall-clock per run: d8 ~16 min and d12 ~50 min on one GPU, d16 ~2.5 h on two, d20 (0.48B) ~15 h on one, d24 (0.78B) ~6 h on four H100 SXM. The 0.48B pair (3 seeds × 2 models = 6 runs, `scripts/run_d20_pair.sh`) is therefore about 90 GPU-hours; d12 pairs are roughly an order of magnitude cheaper. The d8 sweeps run one job per GPU at a time.

## 2. Data

- **Pretraining:** ClimbMix (Karpathy's refined ~400B-token subset, sharded Parquet), consumed with BOS-aligned best-fit packing: the first token of every packed sequence is `<|bos|>`, which is the AnchorNorm anchor. Point `ANCHOR_NORM_DATA_DIR` at the parquet shards.
- **Validation:** held-out ClimbMix shards, scored as bits per byte (BPB) so the metric does not depend on the tokenizer; the methodology follows [nanochat](https://github.com/karpathy/nanochat) (`anchor_norm/gpt/evaluations.py`), which is also the source of the backbone architecture and training recipe.
- **Second and third corpus:** DCLM (`HuggingFaceFW/dclm_100BT-shuffled`, revision `2fa015e4`) and FineWeb-Edu (`HuggingFaceFW/fineweb_edu_100BT-shuffled`, revision `be6b2a50`): train shards 0, 1, 2 and validation shard 99 of each, rewritten to ClimbMix's layout (text column only, 1,024 rows per row group, zstd) by `scripts/prepare_corpus.py`, which fixes both revisions. Point `ANCHOR_NORM_DATA_DIR` at the output; the ClimbMix tokenizer is kept.
- **CORE:** the DCLM/nanochat CORE bundle; point `ANCHOR_NORM_EVAL_DIR` at it.
- **Tokenizer:** 32,768-entry BPE trained on ClimbMix with `scripts/tok_train.py` (single special token `<|bos|>`); output lands in `ANCHOR_NORM_TOKEN_DIR`.
- **Public checkpoints** (the paper's survey of public models): the `scripts/wild_*.py` survey scripts read locally downloaded Hugging Face releases from a directory of `<family>/<model>` folders (`ANCHOR_NORM_HF_DIR`); every model surveyed is named in the paper. No checkpoint ships with this package.

All paths are environment variables with defaults under `~/.cache/anchor_norm` (`anchor_norm/gpt/configs.py`); no code needs editing to relocate data.

## 3. Final hyperparameters (all reported runs)

The two models of every contrast differ **only** in `--pre-norm rms` vs `--pre-norm anchor` (plus the explicitly named setting in ablations). Everything below is shared.

### Architecture (`GPTConfig`)

| Hyperparameter | Value |
|---|---|
| Depths reported | d8 (dim 512) sweeps · d10 (640), d12 (768), d16 (1024) ladder · d20 (1280, ≈0.48B params) and d24 (1536, ≈0.78B params) |
| Aspect ratio | 64 (`dim_embd = 64 × depth`) |
| Head dim | 128 (heads = dim/128); RoPE over the full head dim, base 100,000 |
| Sequence length | 2048 |
| Vocab | 32,768 |
| MLP | ratio 4, ReLU² (primary); activation ablations below |
| QK norm | RMS over the head-dim axis, parameter-free, **fixed in every model** |
| Final head norm | RMS (always), logits tanh-softcapped at 15 |
| Pre-norm (AnchorNorm models) | `ANCHOR`, both sublayers; `anchor_ref = bos`, `anchor_index = 0` |
| Amplitude budget | `anchor_bound A = 1.0`, `anchor_bound_form = tanh` (the default); `A = inf` with `clip` reproduces the unbounded form |
| Post, trunk and V norms | `none` in both main models (used only in named ablations) |

### Training budget (`BudgetConfig`)

| Hyperparameter | Value |
|---|---|
| Horizon | Chinchilla, `target_param_data_ratio = 12` tokens per scaling parameter |
| Tokens per step | 2¹⁹ at the d12 reference, scaled `B ∝ D^0.383` and rounded to a power of two |
| Device batch size | 16 sequences per GPU for the reported runs (32 is the CLI default); tokens per step are held fixed, so a smaller batch only changes the gradient-accumulation count. The GPU count is not neutral: each rank reads its own stride of the data, so it sets the data order (the per-depth GPU counts are in the launchers of section 5) |
| Tokens per step × steps (automatic) | d8 262,144 × 1,920 · d12 524,288 × 2,520 · d16 524,288 × 5,376 · d20 1,048,576 × 4,980 · d24 1,048,576 × 8,352 |
| LR scaling | `lr_scale = √(tokens-per-step ratio)` (automatic, in `BudgetConfig`), times `--lr-mult` (2 for the "2× LR" runs) |
| Weight decay | **zero in effect in the reported runs** (the one exception is Table 4's footnote b baseline); `--wd-scale` defaults to 0 to match (see below) |

### Optimizer (`MuonAdamW` / `DistMuonAdamW`)

| Group | Settings |
|---|---|
| Muon (all stacked matrices: `w_qkv, w_o, w_fc, w_proj`) | lr 0.02 × `lr_scale`; momentum scheduled 0.85 → 0.97 over the first 400 steps, then 0.97 → 0.90 during warmdown; β₂ 0.95; weight decay 0; 5 Newton–Schulz steps (Polar Express + NorMuon variant, in `anchor_norm/core/optimizer.py`) |
| AdamW (token embedding) | lr 0.2 × `lr_scale`; betas (0.8, 0.995); weight decay 0 in effect (the recipe's 0.001 × `wd_scale` applies only with `--wd-scale` > 0) |
| AdamW (LM head) | lr 0.004 × `lr_scale`; betas (0.8, 0.96); weight decay 0 in effect (recipe: 0.01 × `wd_scale`); ε 1e-10 |
| LR schedule | linear warmup 40 steps → constant → linear warmdown over the final 65% of steps to 5% of peak |

Both norms are parameter-free, so there are no norm parameters to route: the six matrix/embedding groups above are the whole model, identical across models.

**Weight decay was zero in effect.** The parameters are bf16, and in the reported runs the AdamW step applied the decoupled decay as a separate multiply, `p ← p·(1 − lr·wd)`. For the embedding and head settings lr·wd is about 2·10⁻⁴, below half a bf16 ulp (2⁻⁹ relative), so the product rounded back to `p` and the decay never acted (Muon's matrix decay is 0 by design). This release folds the decay into the fp32 update, so decay acts when asked for, and `--wd-scale` defaults to **0**, which reproduces the reported runs: at zero decay this release's step equals the reported runs' update bit for bit on CUDA (`tests/test_weight_decay.py`). `--wd-scale 1` applies the recipe's nominal decay (0.001 embedding, 0.01 head); `--wd-scale -1` applies the derived scale `lr_scale / param ratio`. The one reported number whose baseline trained with decay acting is footnote b of Table 4 (see section 5).

### Seeds and statistics

- Seeds **42 / 123 / 456**, fixed before the study and never tuned. Every main contrast is **paired**: same seed, same data order, same code version, same recipe; only the pre-norm differs. Margins are reported as 3-seed paired means with per-seed sign counts (n/3); the 0.48B model also reports a paired t.
- The seed controls parameter initialization and data shuffling (`--seed` in `scripts/base_train.py`).

## 4. Swept ranges and selection criteria

Everything tuned or swept during development, with how the final setting was chosen. Sweeps ran at d8 (3 paired seeds) unless noted; the chosen setting was then **confirmed at d10/d12 and at 0.48B** before being reported.

| Sweep | Range | Criterion / outcome |
|---|---|---|
| Amplitude budget `A` | {0 (=RMSNorm), 0.5, 1, 2, 3, ∞ (unbounded)}: `scripts/run_budget_grid_d8.sh` | interior optimum of paired validation BPB across the family; `A = 1` beat both ends and was flat in a basin around 1 → default |
| Bound form | {clip, onesided, tanh} at `A = 1` | tanh (smooth compander) vs hard clip on paired BPB and skipped-step count → tanh |
| LR frontier (fragility) | base LR × {1, 1.5, 2, 3, 4}: `scripts/run_bound_fragility_depth.sh` | skipped and diverged steps: the unbounded model breaks from 1.5×; `A = 1` holds 0 skips through 4× → the bound is the default |
| Anchored site | pre / post (branch) / trunk (Post-LN) / QK / V, including per-sublayer splits | paired BPB per site; the pre-sublayer norm (both reads) carries the benefit; anchoring the QK norm *hurts* (+0.0043), the V norm helps (−0.0014); reported as a boundary |
| Anchor reference | {bos, mean, median, prefix} | bos is the only strictly causal choice and the one used; the others are diagnostics |
| MLP activation | {relu2, relu, gelu, swiglu} (+ reglu/geglu completing a gating × homogeneity grid) | margin scope at d12: holds under ReLU² and SwiGLU, vanishes under GELU at the recipe LR; at 2× LR holds under ReLU, GELU, SwiGLU, GeGLU; representation and quantization effects hold under all → reported as is |
| Learning rate (d12) | `--lr-mult` RMSNorm {1, 2, 2.83, 4}; A=1 and A=2 {0.25, 0.5, 1, 2, 2.83, 4, 8}: `scripts/run_lr_curve_d12.sh` | not a tuning of the method but a check that the margin is not an artifact of an under-tuned baseline. Each model's best LR is the grid point with the lowest 3-seed mean (RMSNorm 2×, A=1 2.83×); the recipe LR stays the default |
| Controls | learned per-layer scalar (`--pre-norm learned_scalar`); stop-gradient divisor (`--pre-norm anchor_detached`); ReZero residual gates (tried at d8, negative) | falsification controls, not tuning: the scalar reproduces no signature; the stop-gradient divisor destabilizes training (2/3 seeds fail); ReZero is negative. The first two are flags here; ReZero is not part of this release |
| Optimizer / schedule / architecture | **not tuned for this study** | fixed once, before the study, from an established nanochat-style pretraining recipe, and held identical across every model; never varied between baseline and AnchorNorm |

Every contrast in the paper was run at **one code version with one recipe**: comparators trained at different code versions of the same codebase can differ by more than the effects under test.

## 5. Result → code map

`scripts/run_*.sh` hold the command lines of the reported runs (they locate the repository themselves; set `REPO_ROOT` to override). The flags below are the exact differences from the shared recipe of section 3. Launchers whose runs predate the bounded default (A=1, tanh) pass `--anchor-bound inf` ahead of each run's own flags, and the A-grid launchers also `--anchor-bound-form clip`, so today's defaults reproduce what those runs trained; every launcher's command lines were checked against the stored run configurations.

**Run tags.** The run names inside the launchers (`--run-name`), and a few stored-result names that the figure code reads (`quant_eval/rp40_relu2_d12.json`, the `rp13_eval/` directory), keep the short labels the runs were saved under, so they match the stored results. In those tags `van`, `vanilla` and `rms` are RMSNorm; `pan` is the anchored pre-norm in runs that predate the bound, so it is the unbounded model; `full` adds an anchored QK norm to it; `a1t` is A = 1 with the tanh form; `ainf` is the unbounded model. In the launchers built on `launch_common.sh` (`run_ladder.sh`, `run_budget_family.sh`, `run_lr_curve_d12.sh`, `run_activations_d12.sh`, `run_corpora_d12.sh`), `a1` and `a2` are A = 1 and A = 2 with the tanh form. Two exceptions: in the A grid and its scout (`an-r20g-*`, `an-r20s-*`), `a0`…`a3` without a `t` use the hard `clip` form, and the `an-r26-ainf-*` sink-emergence runs trained the default A = 1 (their launcher passes no `--anchor-bound`), so they are an A = 1 replicate. Each launcher's header lists the exact flags of every tag it trains.

### Main results and controls

| Result in the paper | Models / flags | Scripts |
|---|---|---|
| Main ladder (d10/d12 margins, 3/3 seeds) | `--pre-norm rms` vs `--pre-norm anchor` | d10 in `run_bound_fragility_depth.sh` (block B); the d12 panel, trained at one code version, in `run_norm_panel_d12.sh` |
| 0.48B model (d20) | the same pair at `--depth 20` | `run_d20_pair.sh` |
| A-family interpolation (Figure 4) | the budget grid of section 4 | `run_budget_grid_d8.sh`, `run_tanh_budget_sweep_d8.sh` |
| Fragility / LR frontier | `--lr-mult {1,1.5,2,3,4}` × {unbounded, A=1} | `run_bound_fragility_depth.sh` (block A) |
| Table 2, the four-variant panel (RMSNorm / head-wise / sandwich / AnchorNorm at d12) | `--head-out-norm rms_learned` (head-wise write norm); `--post-norm rms` (sandwich write norm) | `run_norm_panel_d12.sh` (the 18-run d12 launcher); d8 precursors in `run_headwise_rmsnorm_d8.sh`, `run_sandwich_rms_d8.sh` |
| Coupling-not-temperature controls | `--pre-norm learned_scalar`, `--pre-norm anchor_detached` | `run_learned_scalar_detached_d8.sh` and d12 confirmations |
| Naive INT8 (per-tensor vs per-token; SmoothQuant/AWQ composition) | post-training quantization of saved checkpoints | `scripts/quant_eval.py` via `run_quant_eval.sh` |
| Figure 5 (naive dynamic per-tensor INT8 of Table 2's RMSNorm and AnchorNorm models, +0.132 vs +0.019) | `quant_eval --diagnose` on the ReLU² d12 pair | `run_relu2_swiglu_d12.sh` writes `quant_eval/rp40_relu2_d12.json`; `make_figures.py` (`load_relu2_quant`) plots it |
| Sink survey of public models (Figures 2–3) | observational, public checkpoints | `wild_inventory.py` → `wild_sink_fleet.py` / `wild_attn_fleet.py` → `wild_factors.py`, `wild_dissociation.py` |
| Sink, valve and their dissociation in our own models | probes on saved checkpoints | `probe_learned_scalar_sink.py`, `inhouse_attn_probe.py`, `wild_sink_inhouse.py` |
| Representation measures (matrix entropy H(X), p₁, effective rank) | probes on saved checkpoints | `probe_radial_concentration.py`, `variance_discrepancy.py`, `compression_valley.py` |
| Training dynamics (the valve precedes the magnitude) | runs with dense checkpoints + probes | `run_sink_emergence_{d12_s42,d12_seeds,d20}.sh`, `wild_sink_inhouse.py --steps all` |
| Anchor perturbation robustness | inference-time perturbation of the anchor scalar | `eval_anchor_perturbation.py` via `run_anchor_perturbation.sh` |
| Streaming / eviction cost | KV eviction and sliding-window anchors | `streaming_eval.py` |
| Activation-scope ablation | `--mlp-activation {relu2,gelu,swiglu}` | `run_norm_panel_d12.sh` (d12); d8 precursors `run_norm_panel_swiglu_d8.sh`, `run_activation_factorial_d8.sh` |
| Anchored-site depth trend (read vs write penalties) | per-sublayer and trunk overrides | `run_site_depth_d12.sh` |

### Ladder, deployed INT8, corpora and compute

One launcher per experiment family; each script's header names the result it produces and the exact flags of the reported runs. All of them source `scripts/launch_common.sh`, train runs one after another on the visible GPUs, skip a run that already finished, and score with the protocols below.

- **Ladder protocol:** `base_eval --eval bpb --device-batch-size 16 --split-tokens 10485760`: one shared 10.5M-token validation set for every size (each corpus row on its own data).
- **INT8 protocol:** `quant_eval --diagnose` on 2.1M validation tokens; static schemes calibrate one per-tensor scale per linear site (max calibration) on 16 batches of the *train* split (`--calib-steps 16 --static-calib-split train`). `*_int8` schemes run real int8 GEMMs (`torch._int_mm`, int32 accumulation) and need CUDA.

| Result in the paper | Models / flags | Scripts |
|---|---|---|
| Table 1, the factor table (35 public final checkpoints crossed by read / write / QK norm) | observational; packed-sequence probe results only (`-sep.json` files are skipped) | `wild_inventory.py` → `wild_sink_fleet.py`, `wild_attn_fleet.py` → `wild_factors.py --section cross` |
| Table 3, deployed INT8, 0.48B rows (static damage +0.363 vs +0.079; real kernels match simulation within 0.0024) | `w8a8_pertensor_static_int8` and the six other W8A8 schemes, d20 RMSNorm vs A=1, 3 seeds | `run_quant_evals.sh` (`quant`) → `quant_eval.py` |
| Table 3, "with rotation" (+0.252 vs +0.016; unrotated AnchorNorm beats rotated RMSNorm) | random orthogonal residual / head / MLP rotations folded in, rotation seed 0 | `run_quant_evals.sh` (`rotation`) → `rotation_quant_eval.py --diagnose` |
| Table 3, CORE fp16 → INT8 (0.194→0.098 vs 0.195→0.190) | all CORE examples, static per-tensor on real int8 kernels | `run_quant_evals.sh` (`core`) → `quant_core_eval.py --max-per-task -1` |
| Table 3, 0.78B row (+1.19 vs +0.10; A=1 +0.095, A=2 +0.098) | d24 RMSNorm / A=1 / A=2, 3 seeds | `run_quant_evals.sh` (`quant`) on the d24 runs of `run_ladder.sh` |
| Table 3, d12 DCLM and FineWeb-Edu rows (+0.211/+0.057, +0.176/+0.056; simulated) | `w8a8_pertensor_static`, calibrated on each corpus's train split | `prepare_corpus.py`, then `run_corpora_d12.sh` |
| 0.48B naive INT8 (dynamic per-tensor +0.461 vs +0.063; per-token +0.0254 vs +0.0246) | `w8a8_pertensor`, `w8a8_pertoken` | `run_quant_evals.sh` (`quant`) |
| Table 4, the margin ladder, recipe LR (d8 … 0.78B; A=2 at 0.48B and 0.78B) | `--pre-norm rms` vs `--pre-norm anchor --anchor-bound {1,2} --anchor-bound-form tanh`; per-depth GPU counts; d24 with `--fused-loss` on 4 GPUs | `LR=1 run_ladder.sh` |
| Table 4, 2× LR column | the same with `--lr-mult 2`, AnchorNorm at A=1 to d16 and A=2 above | `LR=2 run_ladder.sh` |
| Table 4, footnote a (d12 on a second set of GPUs, −0.0026) | the 1× pair of the LR curve | `run_lr_curve_d12.sh` |
| Table 4, DCLM and FineWeb-Edu rows (−0.0037, −0.0035) | d12, `--lr-mult 2`, `ANCHOR_NORM_DATA_DIR` per corpus | `prepare_corpus.py`, `run_corpora_d12.sh` |
| Tuned LRs widen the d12 margin to −0.0039 | A=1 at its best LR (2.83×) minus RMSNorm at its best (2×) | `run_lr_curve_d12.sh` |
| The budget across size: A=1 beats A=2 at d12/d16, A=2 wins at 0.48B/0.78B, A=∞ diverges in 2 of 3 seeds at 0.48B | `--anchor-bound {1,2}` tanh, `--anchor-bound inf --anchor-bound-form clip` | `run_budget_family.sh` with `LR=1 run_ladder.sh` |
| Activations at 2× LR (ReLU, GELU, SwiGLU, GeGLU: −0.0028 to −0.0056) | `--mlp-activation {relu,gelu,swiglu,geglu} --lr-mult 2` | `run_activations_d12.sh` (1× numbers: `run_relu2_swiglu_d12.sh`, `run_norm_panel_d12.sh`) |
| Compute: +2.0–2.5% training time at 0.78B | `Total training time` in the d24 logs, AnchorNorm vs RMSNorm of the same seed | `run_ladder.sh` (d24) |
| Compute: +2.6–3.6% compiled bf16 prefill at 0.48B; int8 GEMMs slower than bf16 at 0.48B, faster at 7B/70B shapes | wall-clock of the bf16 and int8 paths on one H800 PCIe | `bench_int8_latency.py` (see the note below) |
| Figures 1–5 (main paper) and S1–S5 ([appendix](https://doi.org/10.5281/zenodo.24990083)) | figures drawn at print size with 9pt text | `make_figures.py` |

### Numbers typed into the figure script

Five blocks in `make_figures.py` carry numbers typed in from the reported runs instead of reading result files, so the figures render without the checkpoints. Every number was checked against the stored runs; to check a rerun, recompute them from the sources below. "Final val BPB" is the `val_bpb` that `base_train` stores in the metadata of a run's last checkpoint (`step_*.json`); every value is a mean over seeds 42, 123 and 456.

| Block (output) | Numbers | Source runs | Statistic |
|---|---|---|---|
| `tab_depth_margin` (Table S6) and `fig_margin_vs_params` (Figure S4) | paired margins by depth, sign counts, paired t | d8 `an-r20g-{van,a1t,ainf}-d8-bs16-s*` (`run_budget_grid_d8.sh`); d10/d12 `an-r20d-{van,a1t,ainf}-d{10,12}-s*` (`run_bound_fragility_depth.sh`, block B); d20 `an-{vanilla,a1t}-d20-s*` (`run_d20_pair.sh`) | paired Δ final val BPB; t = mean / (sd/√3). Figure S4's parameter counts are each model's total |
| `fig_family` (Figure 4, payoff panel) | Δ val BPB at A = 0.5, 1, 1.5, 2, ∞ | `an-r20g-{van,a1t,ainf}-d8-bs16-s*` (`run_budget_grid_d8.sh`), `an-r20t-tanhA{05,15,20}-d8-bs16-s*` (`run_tanh_budget_sweep_d8.sh`) | paired Δ final val BPB against `an-r20g-van` |
| `D12_PANEL` (Figure 1 bar panels, Table 2) | H(X), INT8 Δ, Δ BPB of RMSNorm / head-wise / sandwich / AnchorNorm | `an-rp40-relu2-{van,a1t}-d12-bs32-s*` (`run_relu2_swiglu_d12.sh`), `an-rp44-relu2-{hwLR,sand}-d12-bs32-s*` (`run_norm_panel_d12.sh`) | Δ final val BPB; `entropy_min` from `compression_valley.py`; `w8a8_pertensor` − `fp16` from `quant_eval.py` |
| `tab_controls` (Table S5) | Δ BPB, BOS sink, act \|max\|, W8A8 Δ | `an-{vanilla,pan}-d8-bs32-s*` (`run_seed_sweep.sh`), `an-{lscalar,detan}-d8-bs32-s*` (`run_learned_scalar_detached_d8.sh`) | Δ BPB: paired Δ val BPB from `base_eval --eval bpb` at its defaults (10,485,760 validation tokens, device batch 8), not the in-training value; sink: last-layer `anchor_rms` from `probe_learned_scalar_sink.py`; act \|max\| and W8A8 Δ from `quant_eval.py` (`run_quant_eval.sh`), one pass per seed. The detached model's values are its one healthy seed (s123) |

### What the release cannot rebuild exactly

- **Table 4, footnote b.** The original d16 RMSNorm baseline (AnchorNorm is −0.0033 against it) trained at an earlier code version with the derived embedding/head decay scale set (0.469), and in at least its first seed the decay acted: that run predates the switch to an eager optimizer step, which is what made the separate decay round away. No flag here rebuilds it exactly. `--wd-scale -1` applies the derived decay through the fixed step, the closest setting, but that is not the same arithmetic, and the earlier code version's other differences are not reproduced either. The d16 cell of Table 4 (−0.0041) is against a rerun at AnchorNorm's code version with decay zero in effect, which `run_ladder.sh` trains.
- **The 0.78B (d24) runs need 4 GPUs** (80 GB each at device batch 16) and `--fused-loss`, which keeps the fp32 logits out of the backward pass. The GPU count is part of the recipe because it sets the data order; seed 42 at 1× trained at device batch 32 on four H200s, which changes only the accumulation count.
- **The latency benchmark's command line was not recorded.** The reported numbers come from `bench_int8_latency.py` on one H800 PCIe with the seed-42 0.48B pair; `run_quant_evals.sh` (`EVALS=bench`) runs it with the script's defaults, which may differ from that run in its warmup, iteration counts and sections.
- **Exact bits.** The reported runs set the tokens per step and the step count explicitly, at the values this release computes on its own, and passed a flag that only logged. Different GPU models select different kernels, so a rerun is not expected to match a reported run bit for bit; compare at the level of the three seeds.

## 6. Verifying the environment

```bash
uv sync                     # exact locked environment
uv run pytest               # unit tests (norm geometry, KV-cache decode, quantization incl. static
                            # and int8, fused loss, weight decay, sharded checkpoints, the streaming
                            # harness); the int8-kernel and bit-exact decay checks need CUDA and
                            # skip without it
uv run python -m scripts.base_train --depth 12 --device-batch-size 16 \
    --num-iterations 50     # end-to-end smoke test, no wandb
```
