"""Unified distributed strategy wrapper (`none` | `ddp` | `fsdp2`) for PyTorch 2.15."""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.nn.parallel import DistributedDataParallel as DDP

from scratchlm.model.transformer import ScratchLM

StrategyName = Literal["none", "ddp", "fsdp2"]
MPName = Literal["fp32", "fp16", "bf16"]


def _mp_dtype(name: MPName) -> torch.dtype:
    if name == "bf16":
        return torch.bfloat16
    if name == "fp16":
        return torch.float16
    return torch.float32


def wrap_model(
    model: nn.Module,
    *,
    strategy: StrategyName,
    device: torch.device,
    rank: int = 0,
    world_size: int = 1,
    mixed_precision: MPName = "fp32",
    reshard_after_forward: bool = True,
) -> nn.Module:
    """Wrap model with DDP or FSDP2 (`fully_shard` on DeviceMesh) behind one uniform seam."""
    model = model.to(device)
    if strategy == "none" or (world_size <= 1 and strategy == "ddp"):
        return model

    if strategy == "ddp":
        device_ids = [device.index] if device.type == "cuda" and device.index is not None else None
        return DDP(
            model, device_ids=device_ids, output_device=device_ids[0] if device_ids else None
        )

    if strategy == "fsdp2":
        mesh_device_type = "cuda" if device.type == "cuda" else "cpu"
        mesh = init_device_mesh(mesh_device_type, (world_size,))
        dtype = _mp_dtype(mixed_precision)
        mp_policy = (
            MixedPrecisionPolicy(param_dtype=dtype, reduce_dtype=dtype, output_dtype=dtype)
            if dtype != torch.float32
            else MixedPrecisionPolicy()
        )
        if isinstance(model, ScratchLM):
            for block in model.blocks:
                fully_shard(
                    block,
                    mesh=mesh,
                    reshard_after_forward=reshard_after_forward,
                    mp_policy=mp_policy,
                )
        fully_shard(
            model,
            mesh=mesh,
            reshard_after_forward=reshard_after_forward,
            mp_policy=mp_policy,
        )
        return model

    raise ValueError(f"Unsupported distributed strategy: {strategy!r}")
