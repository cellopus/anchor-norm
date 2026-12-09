"""Multi-GPU checkpoints (GPT.save / GPT.load with rank and world_size).

DistMuonAdamW shards its state across ranks, so a torchrun checkpoint holds one optimizer file
per rank beside a model-only `step_N.pt`, which is renamed into place last. Checked on CPU with
a one-process gloo group (the barriers are real; the "other" rank's shard is written by hand):
  * world size 1 keeps the single-file format;
  * at world size > 1 each rank gets its own optimizer state back, `latest_step` ignores the
    shard files, the JSON records the world size, and no temporary file is left behind.

Run with pytest, or: python -m tests.test_checkpoint_shards
"""

from __future__ import annotations

import json
import os
import tempfile

import torch
import torch.distributed as dist

import anchor_norm.gpt.models as models
from anchor_norm.gpt.configs import GPTConfig
from anchor_norm.gpt.models import GPT


def _model():
    torch.manual_seed(0)
    m = GPT(GPTConfig(vocab_size=128, seq_len=64, num_layers=2, dim_embd=64, dim_head=32))
    m.init_weights()
    return m


def _in_tmp_model_dir(fn):
    def run():
        old = models.MODEL_DIR
        with tempfile.TemporaryDirectory() as tmp:
            models.MODEL_DIR = tmp
            try:
                fn(tmp)
            finally:
                models.MODEL_DIR = old
    run.__name__ = fn.__name__
    return run


@_in_tmp_model_dir
def test_single_process_checkpoint_keeps_one_file(tmp):
    m = _model()
    m.save("t1", 7, {"state": {"x": 1}}, {"step": 7})
    files = sorted(os.listdir(GPT.checkpoint_dir("t1")))
    assert files == ["step_000007.json", "step_000007.pt"], files
    _, opt, meta = GPT.load("t1", None, "cpu")
    assert opt == {"state": {"x": 1}} and meta["step"] == 7 and "world_size" not in meta


@_in_tmp_model_dir
def test_sharded_checkpoint_round_trip(tmp):
    dist.init_process_group("gloo", init_method=f"file://{os.path.join(tmp, 'pg')}", rank=0, world_size=1)
    try:
        m = _model()
        ckpt = GPT.checkpoint_dir("t2")
        os.makedirs(ckpt)
        torch.save({"rank": 1}, GPT._optim_shard_path(ckpt, 12, 1))   # what rank 1 would write
        m.save("t2", 12, {"rank": 0}, {"step": 12, "dataloader_state_dicts": [{"r": 0}, {"r": 1}]},
               rank=0, world_size=2)
    finally:
        dist.destroy_process_group()
    files = sorted(os.listdir(ckpt))
    assert files == ["step_000012.json", "step_000012.pt",
                     "step_000012_optim_rank00.pt", "step_000012_optim_rank01.pt"], files
    assert GPT.latest_step("t2") == 12
    assert json.load(open(os.path.join(ckpt, "step_000012.json")))["world_size"] == 2
    assert torch.load(os.path.join(ckpt, "step_000012.pt"), weights_only=False)["optimizer"] is None
    for rank in (0, 1):
        loaded, opt, meta = GPT.load("t2", None, "cpu", rank=rank)
        assert opt == {"rank": rank}
        assert meta["dataloader_state_dicts"][rank] == {"r": rank}
    ref = m.state_dict()
    for k, v in loaded.state_dict().items():
        assert torch.equal(v.float(), ref[k].to(v.dtype).float()), k


if __name__ == "__main__":
    tests = sorted((n, f) for n, f in globals().items()
                   if n.startswith("test_") and callable(f))
    failed = 0
    for name, fn in tests:
        try:
            fn(); print(f"  PASS  {name}")
        except Exception as e:  # noqa: BLE001
            failed += 1; print(f"  FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    raise SystemExit(1 if failed else 0)
