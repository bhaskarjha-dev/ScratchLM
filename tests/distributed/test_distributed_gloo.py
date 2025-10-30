"""2-rank CPU gloo tests verifying DDP, FSDP2 (fully_shard), and DCP resharded save/load."""

from __future__ import annotations

import os
import socket
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors

from scratchlm.distributed import (
    load_sharded_checkpoint,
    run_hang_drill,
    save_sharded_checkpoint,
    wrap_model,
)
from scratchlm.distributed.profiler import parse_nvidia_smi_topo
from scratchlm.model import LMConfig, ScratchLM

pytestmark = pytest.mark.distributed


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _single_rank_reference_step(
    cfg: LMConfig, x_all: torch.Tensor, y_all: torch.Tensor
) -> tuple[float, dict[str, torch.Tensor]]:
    torch.manual_seed(77)
    model = ScratchLM(cfg)
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    opt.zero_grad()
    _, loss = model(x_all, y_all)
    assert loss is not None
    loss.backward()
    opt.step()
    return float(loss.item()), {k: v.detach().clone() for k, v in model.state_dict().items()}


def _distributed_worker(
    rank: int,
    world_size: int,
    port: int,
    strategy: str,
    cfg_dict: dict[str, object],
    tokens_list: list[list[int]],
    dcp_dir: str,
    state_out_path: str,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        cfg = LMConfig(**cfg_dict)  # type: ignore[arg-type]
        tokens = torch.tensor(tokens_list, dtype=torch.long)
        x_all, y_all = tokens[:, :-1], tokens[:, 1:]

        torch.manual_seed(77)
        base = ScratchLM(cfg)
        wrapped = wrap_model(
            base,
            strategy=strategy,  # type: ignore[arg-type]
            device=torch.device("cpu"),
            rank=rank,
            world_size=world_size,
            mixed_precision="fp32",
        )
        opt = torch.optim.SGD(wrapped.parameters(), lr=0.05)
        opt.zero_grad()
        half = x_all.size(0) // world_size
        x_local = x_all[rank * half : (rank + 1) * half]
        y_local = y_all[rank * half : (rank + 1) * half]

        _, loss = wrapped(x_local, y_local)
        assert loss is not None
        loss.backward()
        opt.step()

        # Verify DCP sharded save on 2-rank model.
        save_sharded_checkpoint(wrapped, dcp_dir)
        dist.barrier()

        from torch.distributed.checkpoint.state_dict import get_model_state_dict

        full_state = {
            k: (
                v.full_tensor().cpu().contiguous()
                if hasattr(v, "full_tensor")
                else v.detach().cpu().contiguous()
            )
            for k, v in get_model_state_dict(wrapped).items()
            if isinstance(v, torch.Tensor)
        }
        if rank == 0:
            save_safetensors(full_state, state_out_path)
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("strategy", ["ddp", "fsdp2"])
def test_2rank_gloo_matches_single_rank_and_dcp_reshards(tmp_path: Path, strategy: str) -> None:
    cfg = LMConfig.tiny(vocab_size=64, sequence_len=16)
    torch.manual_seed(9)
    tokens = torch.randint(0, cfg.vocab_size, (4, 13))
    x_all, y_all = tokens[:, :-1], tokens[:, 1:]

    ref_loss, ref_state = _single_rank_reference_step(cfg, x_all, y_all)

    port = _free_port()
    dcp_dir = tmp_path / f"dcp_{strategy}"
    state_out_path = tmp_path / f"dist_{strategy}.safetensors"

    mp.spawn(
        _distributed_worker,
        args=(2, port, strategy, cfg.to_dict(), tokens.tolist(), str(dcp_dir), str(state_out_path)),
        nprocs=2,
        join=True,
    )
    dist_state = load_safetensors(str(state_out_path), device="cpu")

    # Check updated weights match single-rank SGD update within 1e-5.
    max_weight_diff = max(
        float((dist_state[k] - ref_state[k]).abs().max().item())
        for k in ref_state
        if k in dist_state
    )
    assert max_weight_diff < 1e-5, f"{strategy} diverged from 1-rank: {max_weight_diff}"
    assert ref_loss > 0.0

    # Verify single-rank reload from 2-rank DCP checkpoint matches exact state.
    reloaded = ScratchLM(cfg)
    load_sharded_checkpoint(reloaded, dcp_dir)
    for k, v in reloaded.state_dict().items():
        if k in dist_state:
            assert torch.allclose(v, dist_state[k], atol=1e-5)


def test_nvidia_smi_topo_parser_and_hang_drill(tmp_path: Path) -> None:
    sample = "\tGPU0\tGPU1\tCPU Affinity\nGPU0\t X \tPHB\t0-1\nGPU1\tPHB\t X \t0-1\n"
    parsed = parse_nvidia_smi_topo(sample)
    assert parsed["links"]["GPU0"]["GPU1"] == "PHB"

    report = run_hang_drill(rank=0, world_size=1, out_dir=tmp_path / "hang")
    assert report["origin"] == "induced"
    assert (tmp_path / "hang" / "hang_drill.json").exists()
