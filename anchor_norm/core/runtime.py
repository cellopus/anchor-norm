"""Shared hardware / runtime context and the wandb stub.

`HardwareConfig` bundles the process's device + DDP state, built once at script
entry via `HardwareConfig.init(...)` and threaded through the rest of the run.
`DummyWandb` is the no-op stand-in used when `--run-name=dummy` disables logging.

Runtime envelope: a single node with up to 8 NVIDIA Hopper GPUs.
Cross-node / multi-machine DDP is explicitly out of scope. Single-GPU and
single-node multi-GPU (launched with `torchrun`) are both supported.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist


# bf16 peak TFLOPS for common accelerators. Vendor-published dense matmul peaks;
# real kernels hit 50-70% of these. Used only for MFU reporting.
_PEAK_FLOPS_TABLE: dict[str, float] = {
    # Primary targets: single-node Hopper. H800 has throttled
    # NVLink bandwidth versus H100, but dense bf16 tensor-core throughput is
    # the same (~989 TFLOPS) because SM count and tensor core rate match.
    "H100": 989e12,
    "H800": 989e12,
    "H200": 989e12,
    # Kept for dev / sanity checks on non-target hardware.
    "A100": 312e12,
    "L40": 181e12,
    "L4": 121e12,
    "RTX 4090": 165e12,
    "RTX 3090": 71e12,
    "V100": 125e12,
}


def _lookup_peak_flops(device_name: str) -> float:
    for key, value in _PEAK_FLOPS_TABLE.items():
        if key in device_name:
            return value
    return float("inf")


@dataclass
class HardwareConfig:
    """Per-process device + DDP context.

    Built once at script entry via `HardwareConfig.init(...)` and threaded
    through the rest of the run. Bundles the active device, rank/world-size
    state, the device's peak bf16 FLOPS (for MFU), and a rank-0-gated `print0`.
    """
    ddp: bool
    rank: int
    local_rank: int
    world_size: int
    device: torch.device
    device_type: str
    gpu_name: str          # empty on CPU
    peak_flops: float      # inf on CPU or when the device isn't in the lookup

    @property
    def is_master(self) -> bool:
        return self.rank == 0

    @staticmethod
    def autodetect_device_type() -> str:
        """Return 'cuda' if CUDA is available, else 'cpu'."""
        return "cuda" if torch.cuda.is_available() else "cpu"

    @classmethod
    def init(cls, device_type: str = "") -> "HardwareConfig":
        """Initialize the process-level hardware context.

        - Single GPU / CPU: `WORLD_SIZE` unset or 1 → rank=0, world_size=1.
        - Multi-GPU via torchrun: reads `WORLD_SIZE` / `LOCAL_RANK` / `RANK`
          and initializes the NCCL process group. Each rank pins to its own
          CUDA device.

        `device_type=""` auto-detects cuda/cpu.
        """
        if not device_type:
            device_type = cls.autodetect_device_type()
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        if world_size > 1:
            assert device_type == "cuda", "DDP requires CUDA"
            assert torch.cuda.is_available(), "CUDA requested but not available"
            local_rank = int(os.environ["LOCAL_RANK"])
            device = torch.device("cuda", local_rank)
            torch.cuda.set_device(device)
            dist.init_process_group(backend="nccl", device_id=device)
            rank = dist.get_rank()
            ddp = True
        else:
            rank, local_rank, ddp = 0, 0, False
            if device_type == "cuda":
                assert torch.cuda.is_available(), "CUDA requested but not available"
                device = torch.device("cuda", 0)
                torch.cuda.set_device(device)
            else:
                device = torch.device(device_type)

        if device_type == "cuda":
            gpu_name = torch.cuda.get_device_name(device)
            peak_flops = _lookup_peak_flops(gpu_name)
        else:
            gpu_name = ""
            peak_flops = float("inf")

        return cls(
            ddp=ddp, rank=rank, local_rank=local_rank, world_size=world_size,
            device=device, device_type=device_type,
            gpu_name=gpu_name, peak_flops=peak_flops,
        )

    def cleanup(self) -> None:
        """Destroy the process group under DDP; no-op otherwise."""
        if dist.is_initialized():
            dist.destroy_process_group()

    def print0(self, *args, **kwargs) -> None:
        """Print on rank-0 only."""
        if self.is_master:
            print(*args, **kwargs)


class DummyWandb:
    """No-op stand-in for `wandb.init(...)` when `--run-name=dummy` disables logging."""

    def log(self, data: dict[str, Any], **kwargs) -> None:
        return None

    def define_metric(self, *args, **kwargs) -> None:
        return None

    def finish(self) -> None:
        return None
