"""Inference cost of AnchorNorm and of W8A8 on real int8 kernels: latency, throughput, memory.

Two questions: (a) is AnchorNorm's added compute negligible or zero, and (b) what latency and
memory do real INT8 kernels give, rather than simulated quantization? Four measurements, each on
one otherwise idle GPU (timings on a shared GPU are meaningless):

  1. norm   — the pre-norm alone on a [B, T, C] bf16 tensor: RMSNorm (`F.rms_norm`) vs the
              model's AnchorNorm read, eager and under `torch.compile` (where both fuse).
  2. e2e    — full-model prefill (B x T tokens) and KV-cache decode (one token per step after a
              prefill), for each checkpoint in bf16 and under each `*_int8` W8A8 scheme
              (`quantized_linears`: int8 GEMM via `torch._int_mm`, quantize/dequantize as separate
              eager kernels, so these are unfused reference timings, not a tuned INT8 engine).
              bf16 is also timed under `torch.compile`, the like-for-like RMSNorm/AnchorNorm cost.
  3. memory — linear-weight bytes in bf16 vs int8 + fp32 scales (recorded per model whenever
              the norm or e2e section runs), and peak allocated memory of a prefill (in e2e).
  4. kernels — one linear as a compiled function, so Inductor fuses the quantize and the dequant
              epilogue: bf16 GEMM vs W8A8 int8 GEMM with a static per-tensor, dynamic per-tensor or
              per-token activation scale, at this model's projection shapes and at Llama-7B/70B
              shapes, for decode-sized (17) to prefill-sized (8192) token counts. Model-free.

Times are CUDA-event medians over `--iters` after `--warmup` calls.

    uv run python -m scripts.bench_int8_latency --model-tags an-vanilla-d20-s42,an-a1t-d20-s42 \\
        --out bench.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys

import torch
import torch.nn.functional as F

from anchor_norm.core.quant import SCHEMES, int8_weight, quantized_linears, static_act_calibrate
from anchor_norm.gpt.configs import HardwareConfig, TokenizerConfig
from anchor_norm.gpt.datasets import ClimbMixDataset
from anchor_norm.gpt.models import GPT
from anchor_norm.gpt.tokenizer import RustBPETokenizer
from scripts.quant_eval import materialize_batches


def cuda_time(fn, warmup: int, iters: int) -> float:
    """Median milliseconds of `fn()` over `iters` CUDA-event-timed calls."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


def graph_time(fn, warmup: int, iters: int, reps: int = 20) -> float:
    """Median milliseconds per `fn()` from replaying a CUDA graph of `reps` back-to-back calls,
    so CPU launch and dispatch overhead drop out and small (decode-sized) kernels are timed on
    the GPU alone."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            fn()
    return cuda_time(g.replay, warmup, iters) / reps


def bench_norms(model, B: int, T: int, warmup: int, iters: int) -> dict:
    """The pre-norm alone: RMSNorm vs this model's read norm (the MLP-side factory's pre-norm)."""
    C = model.config.dim_embd
    x = torch.randn(B, T, C, device="cuda", dtype=torch.bfloat16)
    x[:, 0] *= 30.0                                       # a sink-sized anchor, as in a trained model
    read = model.norm_factory.pre_norm
    rms = lambda t: F.rms_norm(t, (t.size(-1),))
    out = {}
    for name, fn in (("rmsnorm", rms), ("model_read_norm", read)):
        out[f"{name}_eager_ms"] = cuda_time(lambda: fn(x), warmup, iters)
        cfn = torch.compile(fn)
        out[f"{name}_compiled_ms"] = cuda_time(lambda: cfn(x), warmup, iters)
        out[f"{name}_compiled_graph_ms"] = graph_time(lambda: cfn(x), warmup, iters)
    out["shape"] = [B, T, C]
    return out


@torch.no_grad()
def bench_e2e(model, cfg, act_scales, prefill_shapes, decode_shapes, warmup, iters, compiled=False) -> dict:
    vocab = model.config.vocab_size
    res = {}
    fwd = torch.compile(model) if compiled else model
    with quantized_linears(cfg, act_scales=act_scales):
        for B, T in prefill_shapes:
            ids = torch.randint(1, vocab, (B, T), device="cuda")
            ids[:, 0] = 0
            model.kv_cache = None
            ms = cuda_time(lambda: fwd(ids), warmup, iters)
            torch.cuda.reset_peak_memory_stats()
            fwd(ids)
            torch.cuda.synchronize()
            res[f"prefill_B{B}_T{T}"] = {"ms": ms, "tok_per_s": B * T / ms * 1e3,
                                         "peak_mem_GB": torch.cuda.max_memory_allocated() / 2**30}
        if not compiled:                                  # decode: eager, one token per step
            for B, P, steps in decode_shapes:
                ids = torch.randint(1, vocab, (B, P), device="cuda")
                ids[:, 0] = 0
                step_ids = torch.randint(1, vocab, (B, 1), device="cuda")
                per_step = []
                for rep in range(max(1, iters // 10)):
                    model.init_kv_cache(batch_size=B, seq_capacity=P + steps + 1)
                    model(ids)                            # prefill records the anchor references
                    torch.cuda.synchronize()
                    for i in range(steps):
                        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        s.record()
                        model(step_ids)
                        e.record()
                        torch.cuda.synchronize()
                        if rep > 0 or i >= warmup:
                            per_step.append(s.elapsed_time(e))
                model.kv_cache = None
                ms = statistics.median(per_step)
                res[f"decode_B{B}_P{P}"] = {"ms_per_token_step": ms, "tok_per_s": B / ms * 1e3}
    return res


KERNEL_SHAPES = {   # (C_in, C_out) per projection
    "d20 (0.48B)": [(1280, 3840), (1280, 1280), (1280, 5120), (5120, 1280)],
    "Llama-7B":    [(4096, 12288), (4096, 4096), (4096, 11008), (11008, 4096)],
    "Llama-70B":   [(8192, 10240), (8192, 8192), (8192, 28672), (28672, 8192)],
}


def _bf16_linear(x, w):
    return x @ w


def _int8_static(x, wq, ws, inv_s):
    q = torch.clamp(torch.round(x.float() * inv_s), -127, 127).to(torch.int8)
    return (torch._int_mm(q, wq).float() * (ws / inv_s)).to(torch.bfloat16)


def _int8_dyn_tensor(x, wq, ws):
    s = (x.float().abs().amax() / 127).clamp_min(1e-12)
    q = torch.clamp(torch.round(x.float() / s), -127, 127).to(torch.int8)
    return (torch._int_mm(q, wq).float() * (ws * s)).to(torch.bfloat16)


def _int8_per_token(x, wq, ws):
    s = (x.float().abs().amax(dim=-1, keepdim=True) / 127).clamp_min(1e-12)
    q = torch.clamp(torch.round(x.float() / s), -127, 127).to(torch.int8)
    return (torch._int_mm(q, wq).float() * (ws * s)).to(torch.bfloat16)


def bench_kernels(warmup: int, iters: int) -> dict:
    """Sum over a block's four projections of one compiled linear's latency, per scheme
    (CUDA-graph replay, see `graph_time`)."""
    fns = {"bf16": torch.compile(_bf16_linear), "int8_static_tensor": torch.compile(_int8_static),
           "int8_dynamic_tensor": torch.compile(_int8_dyn_tensor), "int8_per_token": torch.compile(_int8_per_token)}
    out = {}
    for family, shapes in KERNEL_SHAPES.items():
        for M in (17, 256, 2048, 8192):
            tot = dict.fromkeys(fns, 0.0)
            for K, N in shapes:
                x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
                w = torch.randn(K, N, device="cuda", dtype=torch.bfloat16) * K ** -0.5
                wq, ws = int8_weight(w, 0)
                inv_s = torch.tensor(127.0 / x.float().abs().amax().item(), device="cuda")
                tot["bf16"] += graph_time(lambda: fns["bf16"](x, w), warmup, iters)
                tot["int8_static_tensor"] += graph_time(lambda: fns["int8_static_tensor"](x, wq, ws, inv_s), warmup, iters)
                tot["int8_dynamic_tensor"] += graph_time(lambda: fns["int8_dynamic_tensor"](x, wq, ws), warmup, iters)
                tot["int8_per_token"] += graph_time(lambda: fns["int8_per_token"](x, wq, ws), warmup, iters)
            out[f"{family} M={M}"] = {k: round(v, 4) for k, v in tot.items()}
            print(f"  kernels {family:<12} M={M:<5} " + "  ".join(f"{k} {v:.3f}ms" for k, v in tot.items()), flush=True)
    return out


def weight_bytes(model) -> dict:
    """Linear-weight storage: bf16 vs int8 (per-output-channel scales in fp32)."""
    mats = list(model.blocks.attns.matrices) + list(model.blocks.mlps.matrices)
    bf16 = int8 = 0
    for p in mats:                                        # stacked [L, C_in, C_out]
        for w in p:
            bf16 += w.numel() * 2
            q, s = int8_weight(w, 0)
            int8 += q.numel() + s.numel() * 4
    w = model.lm_head.weight
    bf16 += w.numel() * 2
    q, s = int8_weight(w, 1)
    int8 += q.numel() + s.numel() * 4
    emb = model.wte.weight.numel() * 2
    return {"linear_bf16_MB": bf16 / 2**20, "linear_int8_MB": int8 / 2**20, "embedding_bf16_MB": emb / 2**20}


def main():
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    parser = argparse.ArgumentParser(description="AnchorNorm / W8A8 int8 inference cost")
    parser.add_argument("--model-tags", required=True)
    parser.add_argument("--labels", default="")
    parser.add_argument("--schemes", default="w8a8_pertensor_static_int8,w8a8_pertensor_int8,w8a8_pertoken_int8")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--calib-steps", type=int, default=4)
    parser.add_argument("--sections", default="norm,e2e,kernels", help="comma-separated: norm,e2e,kernels")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    tags = [t.strip() for t in args.model_tags.split(",") if t.strip()]
    labels = [s.strip() for s in args.labels.split(",") if s.strip()] or tags
    schemes = [s.strip() for s in args.schemes.split(",") if s.strip()]
    hw = HardwareConfig.init("cuda")
    tokenizer = RustBPETokenizer.from_directory(TokenizerConfig())
    prefill_shapes = [(1, 2048), (8, 2048)]
    decode_shapes = [(1, 512, 64), (32, 512, 64)]

    sections = set(args.sections.split(","))
    payload = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "models": {}}
    if "kernels" in sections:
        payload["kernels_ms_per_block_linears"] = bench_kernels(args.warmup, args.iters)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
    calib = None
    for tag, label in zip(tags, labels):
        if not sections & {"norm", "e2e"}:
            break
        model, _opt, meta = GPT.load(tag, None, hw.device)
        model.eval()
        r = {"pre_norm": meta["model_config"]["pre_norm"], "weights": weight_bytes(model)}
        if "norm" in sections:
            r["norm"] = bench_norms(model, 8, 2048, args.warmup, args.iters)
            hw.print0(f"[{label}] norm {r['norm']}")
        payload["models"][label] = r
        if "e2e" not in sections:
            continue
        r["bf16"] = bench_e2e(model, SCHEMES["fp16"], None, prefill_shapes, decode_shapes, args.warmup, args.iters)
        r["bf16_compiled"] = bench_e2e(model, SCHEMES["fp16"], None, prefill_shapes, decode_shapes,
                                       args.warmup, args.iters, compiled=True)
        hw.print0(f"[{label}] bf16 {r['bf16']}\n[{label}] bf16 compiled {r['bf16_compiled']}")
        for scheme in schemes:
            cfg = SCHEMES[scheme]
            act_scales = None
            if cfg.needs_act_scales:
                if calib is None:
                    sl = meta["model_config"]["seq_len"]
                    calib, _, _ = materialize_batches(ClimbMixDataset, tokenizer, hw.device, 4, sl,
                                                      "train", args.calib_steps * 4 * sl)
                act_scales = static_act_calibrate(model, calib, len(calib))
            r[scheme] = bench_e2e(model, cfg, act_scales, prefill_shapes, decode_shapes, args.warmup, args.iters)
            hw.print0(f"[{label}] {scheme} {r[scheme]}")
        payload["models"][label] = r
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        del model
        torch.cuda.empty_cache()
    hw.print0(f"Wrote {args.out}")
    hw.cleanup()


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
