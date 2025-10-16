"""Distributed Checkpoint (DCP) sharded save and resharded reload."""

from __future__ import annotations

from pathlib import Path

import torch.distributed.checkpoint as dcp
import torch.nn as nn
from torch.distributed.checkpoint.state_dict import get_model_state_dict, set_model_state_dict


def save_sharded_checkpoint(model: nn.Module, checkpoint_dir: str | Path) -> Path:
    """Save sharded DTensor / DDP / unsharded model state via `torch.distributed.checkpoint`."""
    target = Path(checkpoint_dir)
    target.mkdir(parents=True, exist_ok=True)
    state = {"model": get_model_state_dict(model)}
    dcp.save(state, checkpoint_id=str(target))
    return target


def load_sharded_checkpoint(model: nn.Module, checkpoint_dir: str | Path) -> None:
    """Load and reshard DCP checkpoint into `model` across arbitrary rank counts."""
    src = Path(checkpoint_dir)
    state = {"model": get_model_state_dict(model)}
    dcp.load(state, checkpoint_id=str(src))
    set_model_state_dict(model, model_state_dict=state["model"])
