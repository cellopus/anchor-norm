# anchor-norm

Code for **Price, Don't Erase: An Amplitude Budget That Generalizes Per-Token Normalization** (AAAI-27), by Meiying Xue and Bing Zhou.

The paper's appendix (the full setup, the survey of public models, the controls and the extended results) is on Zenodo: [doi.org/10.5281/zenodo.24990083](https://doi.org/10.5281/zenodo.24990083).

This repository trains and evaluates GPT models that differ only in their pre-sublayer normalization. It implements **AnchorNorm**, a parameter-free pre-norm that rescales every token by the RMS of the first ("anchor") token instead of by the token's own RMS, and the **amplitude budget** that bounds it.

The paper's claim: in an otherwise identical GPT with an RMS QK norm, pricing per-token magnitude (AnchorNorm) instead of erasing it (an RMSNorm pre-norm) removes the massive activation that a standard model parks on its first token, while the attention that token receives survives; keeps the residual stream's representation open; makes naive per-tensor INT8 quantization survivable; and modestly improves validation bits per byte. **The pre-norm is the only variable in every comparison.**

## The method

RMSNorm normalizes each token independently over the embedding axis:

```
rmsnorm(x)_t = x_t / sqrt( mean_n x²_{t,n} + eps )
```

so every token is projected onto the radius-√N sphere and its **magnitude is erased** at every block input. AnchorNorm instead measures each token against one reference, the RMS of the first (anchor) token, and carries that ratio through a bounded gain:

```
g_t  = rms(x_t) / rms(x_0)              # per-token gain over RMSNorm  (g_0 = 1)
ĝ_t  = exp( A · tanh( log g_t / A ) )   # amplitude budget: ĝ_t ∈ [e^-A, e^A]
x_t ← rmsnorm(x_t) · ĝ_t                # default A = 1  (one nat of head-room)
```

`A` spans the family: `A = 0` recovers RMSNorm exactly, and `A = ∞` is the unbounded form `x_t ← x_t / rms(x_0)`. The default is the smooth `tanh` compander at `A = 1` (`--anchor-bound 1 --anchor-bound-form tanh`). It is a default that needs no tuning, not an optimum: it beats **both** ends of the family on validation BPB wherever all three were run, while at 0.48B and 0.78B parameters a budget of `A = 2` is better.

### Properties

- **Strictly causal.** The anchor is position 0, visible at every position, so token `t`'s normalizer never depends on a future token: no teacher-forcing leak and no train/inference gap.
- **Negligible compute.** One reduction over the embedding axis of a single token per sample (measured: +2.6–3.6% on compiled bf16 prefill at 0.48B, a share that falls with width). No `cumsum`, no running state. Under a KV cache the anchor scalar is computed once, in the prefill, and every decode step reuses it; `tests/test_kv_decode.py` checks that decoding reproduces the full forward pass.
- **Parameter-free.** No learnable gain, so the parameter count equals the RMSNorm baseline's and no comparison is confounded by capacity.

### Why the bound is the default

The unbounded form (`--anchor-bound inf --anchor-bound-form clip`) also beats RMSNorm but is **fragile**: under a ReLU² MLP the unpriced gain can overflow, and at raised learning rates (1.5× the base and above) unbounded runs skip steps and eventually diverge. The `A = 1` budget removes that failure, with zero skipped steps up to 4× the base learning rate, and improves the margin as well. `REPRODUCIBILITY.md` points to the sweep behind this.

## Quickstart

```bash
uv sync   # Python 3.14, CUDA 13.0 torch wheels, single-node Hopper

# point the pipeline at your data (see the Data section of REPRODUCIBILITY.md);
# each directory defaults under ~/.cache/anchor_norm when its variable is unset
export ANCHOR_NORM_DATA_DIR=...    # ClimbMix parquet shards
export ANCHOR_NORM_EVAL_DIR=...    # CORE eval bundle
export ANCHOR_NORM_TOKEN_DIR=...   # tokenizer output directory
export ANCHOR_NORM_MODEL_DIR=...   # checkpoints and evaluation outputs
export ANCHOR_NORM_HF_DIR=...      # public checkpoints for the survey (optional)

uv run python -m scripts.tok_train                  # train the 32k BPE tokenizer

# baseline: RMSNorm pre-norm
uv run python -m scripts.base_train --pre-norm rms    --depth 12 --device-batch-size 16 --model-tag rms-d12

# AnchorNorm (A = 1, tanh, is the default)
uv run python -m scripts.base_train --pre-norm anchor --depth 12 --device-batch-size 16 --model-tag anchor-d12

# evaluate
uv run python -m scripts.base_eval --model-tag anchor-d12 --eval core,bpb
```

`--model-tag` names the checkpoint directory. Add `--run-name NAME` to log the run to Weights & Biases; the default run name, `dummy`, turns wandb off.

Multi-GPU on one node: run `OMP_NUM_THREADS=1 uv run torchrun --nproc-per-node=N -m scripts.base_train ...` instead of `uv run python -m scripts.base_train ...`. Gradient sync happens inside the distributed optimizer, so the model has no DDP wrapper.

Smallest end-to-end smoke test (no wandb, 50 steps):

```bash
uv run python -m scripts.base_train --depth 12 --device-batch-size 16 --num-iterations 50
```

## Layout

- `anchor_norm/core/`: the normalizations and `NormFactory` (the part under test), the `attention` primitive (RMS QK norm + SDPA), `MLPBlocks`, the pre-norm residual wrapper, the Muon/AdamW hybrid optimizer, and simulated and real-int8 quantization.
- `anchor_norm/gpt/`: the GPT model (token embedding, RoPE, causal attention, KV cache, LM head), its configuration, the ClimbMix data pipeline, the tokenizer, and the BPB/CORE evaluations.
- `scripts/`:
  - training and evaluation: `base_train.py`, `base_eval.py`, `tok_train.py`, `tok_eval.py`, `prepare_corpus.py` (DCLM and FineWeb-Edu at fixed revisions);
  - quantization: `quant_eval.py` (simulated and real-int8 W8A8, dynamic and static per-tensor), `rotation_quant_eval.py`, `quant_core_eval.py`, `bench_int8_latency.py`;
  - the survey of public models: `wild_inventory.py`, `wild_sink_fleet.py`, `wild_attn_fleet.py`, `wild_sink_probe.py`, `wild_sink_attn.py`, `wild_factors.py`, `wild_dissociation.py`;
  - probes of our own checkpoints: `wild_sink_inhouse.py`, `inhouse_attn_probe.py`, `probe_*.py`, `streaming_eval.py`, `eval_anchor_perturbation.py`;
  - representation measures on our checkpoints and public ones: `variance_discrepancy.py`, `compression_valley.py`;
  - analyses: `analyze_placement_anova.py` (over stored per-seed results), `analyze_gt_bucket.py` (a per-sequence comparison of two checkpoints);
  - figures: `make_figures.py`;
  - launchers: `run_*.sh`, the command lines of the reported runs, one per experiment, with shared helpers in `launch_common.sh`.
- `tests/`: unit tests (`pytest`, or run each file directly). They run on CPU, except the int8-kernel and bit-exact weight-decay checks, which need CUDA and skip without it.

Everything except the pre-norm is held fixed and plain: attention is RMS QK norm + SDPA at the default `1/√d` scale (no extra normalization before it, no learned softmax scale), both norms are parameter-free, and the optimizer's parameter routing is the same for every model.

## Reproducing the paper

`REPRODUCIBILITY.md` documents the computing infrastructure, the final hyperparameters, every swept range with its selection criterion, and a map from each result in the paper to the flags and scripts that produced it.

Pointers: Table 3 (deployed INT8): `scripts/run_quant_evals.sh` and `scripts/run_corpora_d12.sh`. Table 4 (margin ladder): `LR=1` / `LR=2 scripts/run_ladder.sh`, `scripts/run_corpora_d12.sh`, `scripts/run_lr_curve_d12.sh`. Figures: `scripts/make_figures.py`. Weight decay was zero in effect in the reported runs, and `--wd-scale` defaults to 0 to match (REPRODUCIBILITY.md, section 3).

## Acknowledgements

The GPT backbone and training recipe follow [nanochat](https://github.com/karpathy/nanochat) (Karpathy): the architecture family, the Muon/AdamW hybrid optimizer (adapted in `anchor_norm/core/optimizer.py`), the ClimbMix pretraining subset, and the BPB/CORE evaluation methodology. This repository keeps that stack small so that the pre-sublayer normalization is the only moving part.

## Citation

```bibtex
@inproceedings{xue2027price,
  title     = {Price, Don't Erase: An Amplitude Budget That Generalizes Per-Token Normalization},
  author    = {Xue, Meiying and Zhou, Bing},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

MIT; see `LICENSE`.
