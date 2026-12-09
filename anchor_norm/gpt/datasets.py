# Adapted from nanochat by Andrej Karpathy (MIT license):
#   https://github.com/karpathy/nanochat/blob/master/nanochat/dataset.py     (parquet listing / batched text iteration)
#   https://github.com/karpathy/nanochat/blob/master/nanochat/dataloader.py  (BOS-aligned best-fit packing)
"""
Parquet-based pretraining datasets.

Public surface:
- `ClimbMixDataset` — streaming `IterableDataset` over ClimbMix's flat parquet
  layout (`text` column). State-dict-resumable at row-group granularity.
- `ClimbMixDataset` also exposes `list_parquet_files` and `parquets_iter_batched`
  classmethods so raw text iteration is callable before a tokenizer exists
  (e.g., to train the tokenizer itself).
- `BestFitPackingLoader` — consumes the dataset and yields on-device
  `(inputs, targets, state_dict)` batches via BOS-aligned best-fit packing,
  staged through one reused CPU buffer and one reused device buffer.
"""

import os
import bisect
from typing import Iterator

import torch
import pyarrow.parquet as pq
from torch.utils.data import IterableDataset

from .configs import DATA_DIR


# -----------------------------------------------------------------------------
# Streaming dataset

class ClimbMixDataset(IterableDataset):
    """
    Streaming `IterableDataset` over ClimbMix parquet files.

    Each `__iter__` yields tokenized documents (`list[int]`) with the BOS token
    prepended. Tokenization is batched and multi-threaded; iteration is infinite
    (epoch counter advances on wrap-around). State is tracked at row-group
    granularity — call `state_dict()` after consuming a batch, and pass the
    result to `load_state_dict()` on a fresh instance to resume.

    Args:
        tokenizer: object exposing `.encode(list[str], prepend, num_threads)
            -> list[list[int]]` and `.get_bos_token_id()`.
        split: "train" (all parquets but the last) or "val" (last parquet).
        tokenizer_batch_size: texts per tokenizer `encode` call.
        tokenizer_threads: worker threads for the tokenizer's batch encode.
        data_dir: override for `configs.DATA_DIR`.
        start, step: DDP sharding at row-group granularity. Set `start=rank`
            and `step=world_size` so each rank consumes a disjoint stride of
            row-groups; defaults `(0, 1)` stream every row-group (single rank).
    """

    def __init__(
        self, tokenizer, split: str, *,
        tokenizer_batch_size: int = 128,
        tokenizer_threads: int = 4,
        data_dir: str | None = None,
        start: int = 0,
        step: int = 1,
    ):
        super().__init__()
        assert split in ("train", "val")
        assert step >= 1 and 0 <= start < step, f"invalid shard (start={start}, step={step})"
        self.tokenizer = tokenizer
        self.split = split
        self.tokenizer_batch_size = tokenizer_batch_size
        self.tokenizer_threads = tokenizer_threads
        self.data_dir = data_dir
        self.start = start
        self.step = step
        self.bos_token_id = tokenizer.get_bos_token_id()
        self._state: dict = {"pq_idx": 0, "rg_idx": None, "epoch": 1}

    # ---- resumable state ----

    def state_dict(self) -> dict:
        return dict(self._state)

    def load_state_dict(self, state: dict) -> None:
        self._state = {
            "pq_idx": state.get("pq_idx", 0),
            "rg_idx": state.get("rg_idx"),
            "epoch": state.get("epoch", 1),
        }

    # ---- parquet access (callable without an instance) ----

    @classmethod
    def list_parquet_files(cls, data_dir: str | None = None) -> list[str]:
        """Return sorted full paths to all parquet files in `data_dir` (or `DATA_DIR`)."""
        data_dir = DATA_DIR if data_dir is None else data_dir
        parquet_files = sorted(
            f for f in os.listdir(data_dir)
            if f.endswith('.parquet') and not f.endswith('.tmp')
        )
        return [os.path.join(data_dir, f) for f in parquet_files]

    @classmethod
    def parquets_iter_batched(
        cls, split: str, start: int = 0, step: int = 1,
        data_dir: str | None = None,
    ) -> Iterator[list[str]]:
        """
        Iterate through the dataset in batches of underlying row-groups.

        - split: "train" (all but last parquet) or "val" (last parquet only)
        - start/step: DDP sharding at row-group granularity (start=rank, step=world_size)
        """
        assert split in ("train", "val")
        parquet_paths = cls.list_parquet_files(data_dir)
        parquet_paths = parquet_paths[:-1] if split == "train" else parquet_paths[-1:]
        for filepath in parquet_paths:
            pf = pq.ParquetFile(filepath)
            for rg_idx in range(start, pf.num_row_groups, step):
                yield pf.read_row_group(rg_idx).column('text').to_pylist()

    # ---- iteration ----

    def _iter_text_batches(self) -> Iterator[tuple[list[str], tuple[int, int, int]]]:
        """Infinite iterator over (text_batch, (pq_idx, rg_idx, epoch))."""
        parquet_paths = self.list_parquet_files(self.data_dir)
        assert parquet_paths, "No parquet files found — check ANCHOR_NORM_DATA_DIR"
        parquet_paths = parquet_paths[:-1] if self.split == "train" else parquet_paths[-1:]

        resume_pq_idx = self._state["pq_idx"]
        resume_rg_idx = self._state["rg_idx"]
        epoch = self._state["epoch"]
        first_pass = True

        while True:
            pq_idx = resume_pq_idx if first_pass else 0
            while pq_idx < len(parquet_paths):
                pf = pq.ParquetFile(parquet_paths[pq_idx])
                # On resume, jump past the last-yielded row-group; otherwise start at
                # this rank's shard offset. Subsequent row-groups advance by `step`
                # so ranks consume disjoint strides.
                if first_pass and resume_rg_idx is not None and pq_idx == resume_pq_idx:
                    rg_idx = resume_rg_idx + self.step
                    if rg_idx >= pf.num_row_groups:
                        pq_idx += 1
                        continue
                    resume_rg_idx = None
                else:
                    rg_idx = self.start
                while rg_idx < pf.num_row_groups:
                    batch = pf.read_row_group(rg_idx).column('text').to_pylist()
                    for i in range(0, len(batch), self.tokenizer_batch_size):
                        yield batch[i:i + self.tokenizer_batch_size], (pq_idx, rg_idx, epoch)
                    rg_idx += self.step
                pq_idx += 1
            first_pass = False
            epoch += 1

    def __iter__(self) -> Iterator[list[int]]:
        for text_batch, (pq_idx, rg_idx, epoch) in self._iter_text_batches():
            # Advance state at batch boundary so `state_dict()` reflects the
            # row-group the currently-yielded tokens came from.
            self._state = {"pq_idx": pq_idx, "rg_idx": rg_idx, "epoch": epoch}
            token_lists = self.tokenizer.encode(
                text_batch,
                prepend=self.bos_token_id,
                num_threads=self.tokenizer_threads,
            )
            yield from token_lists


# -----------------------------------------------------------------------------
# Packing loader

class BestFitPackingLoader:
    """
    Pack a stream of tokenized documents into fixed [B, T+1] rows and yield
    on-device `(inputs, targets, state_dict)` triples, where `inputs` / `targets`
    are `[B, T]` long tensors.

    Algorithm for each row (capacity T+1):
      1. From a sorted buffer of tokenized docs, binary-search for the largest
         doc that fits entirely in the remaining space.
      2. Repeat until no doc fits.
      3. Crop the shortest doc to fill remaining space exactly.

    Properties:
      - every row starts with BOS
      - 100% utilization (no padding)
      - ~35% of tokens discarded due to cropping (at T=2048)

    `packing="stream"` replaces the algorithm above with plain contiguous
    chunking of the BOS-separated document stream: rows are cut at fixed
    intervals rather than at document boundaries, so **position 0 holds
    arbitrary content** instead of always holding BOS (and no tokens are
    discarded). This is the convention most public pretraining stacks use, and
    it is the regime that decouples "position 0" from "the BOS token" — the two
    are perfectly confounded under `bestfit`, which is why an anchor trained
    that way cannot tell them apart. `packing="bestfit"` is the default.

    The loader forwards `state_dict` / `load_state_dict` to its underlying
    dataset so training loops can checkpoint and resume through a single handle.

    **Yielded tensors are views into a reused buffer.** Successive yields return
    the *same* tensor objects with new contents, so no batch allocates. Consumers
    that use each batch before pulling the next (the training loop, eval loops)
    are unaffected. Anything that *accumulates* batches must `.clone()` them first:
    a plain `[next(it) for _ in range(n)]` produces n aliases of the last batch,
    not n distinct batches.

    Each batch is staged in a pageable CPU buffer and copied to `device` synchronously.
    """

    def __init__(
        self, dataset: "ClimbMixDataset", batch_size: int, seq_len: int, *,
        device: str = "cuda", buffer_size: int = 1000, packing: str = "bestfit",
    ):
        if packing not in ("bestfit", "stream"):
            raise ValueError(f"packing must be 'bestfit' or 'stream', got {packing!r}")
        self.dataset = dataset
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.device = device
        self.buffer_size = buffer_size
        self.packing = packing

    # ---- resumable state (delegated) ----

    def state_dict(self) -> dict:
        return self.dataset.state_dict()

    def load_state_dict(self, state: dict) -> None:
        self.dataset.load_state_dict(state)

    # ---- iteration ----

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor, dict]]:
        B, T = self.batch_size, self.seq_len
        row_capacity = T + 1
        buffer_size = self.buffer_size
        device = self.device

        doc_iter = iter(self.dataset)
        doc_buffer: list[tuple[int, list[int]]] = []  # sorted by (len, tokens)

        # Pre-allocate: layout is [inputs (B*T) | targets (B*T)]. The host-to-device copy is
        # synchronous (pageable memory), so the CPU buffer can be refilled as soon as it returns.
        row_buffer = torch.empty((B, row_capacity), dtype=torch.long)
        cpu_buffer = torch.empty(2 * B * T, dtype=torch.long)
        gpu_buffer = torch.empty(2 * B * T, dtype=torch.long, device=device)
        cpu_inputs = cpu_buffer[:B * T].view(B, T)
        cpu_targets = cpu_buffer[B * T:].view(B, T)
        inputs = gpu_buffer[:B * T].view(B, T)
        targets = gpu_buffer[B * T:].view(B, T)

        if self.packing == "stream":
            # Contiguous chunking: concatenate the (BOS-prefixed) document stream
            # and cut rows at fixed intervals. Position 0 is whatever token the
            # cut lands on.
            stream: list[int] = []
            need = B * row_capacity
            while True:
                while len(stream) < need:
                    stream.extend(next(doc_iter))
                chunk = torch.as_tensor(stream[:need], dtype=torch.long)
                del stream[:need]
                row_buffer.copy_(chunk.view(B, row_capacity))
                cpu_inputs.copy_(row_buffer[:, :-1])
                cpu_targets.copy_(row_buffer[:, 1:])
                gpu_buffer.copy_(cpu_buffer)
                yield inputs, targets, self.dataset.state_dict()

        while True:
            for row_idx in range(B):
                pos = 0
                while pos < row_capacity:
                    while len(doc_buffer) < buffer_size:
                        tokens = next(doc_iter)
                        bisect.insort(doc_buffer, (len(tokens), tokens))

                    remaining = row_capacity - pos
                    idx = bisect.bisect_right(doc_buffer, (remaining,)) - 1
                    if idx >= 0:
                        doc_len, doc = doc_buffer.pop(idx)
                        row_buffer[row_idx, pos:pos + doc_len] = torch.as_tensor(doc, dtype=torch.long)
                        pos += doc_len
                    else:
                        # No doc fits — crop shortest (first element) to fill exactly.
                        _, doc = doc_buffer.pop(0)
                        row_buffer[row_idx, pos:pos + remaining] = torch.as_tensor(doc[:remaining], dtype=torch.long)
                        pos += remaining

            cpu_inputs.copy_(row_buffer[:, :-1])
            cpu_targets.copy_(row_buffer[:, 1:])
            gpu_buffer.copy_(cpu_buffer)
            yield inputs, targets, self.dataset.state_dict()
