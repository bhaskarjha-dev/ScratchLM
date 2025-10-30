"""Distributed phase-timing profiler (loader, forward, backward, all_reduce, optim) & topology."""

from __future__ import annotations

import re
import subprocess
import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from scratchlm.data import PackedShardBatcher
from scratchlm.distributed.wrap import MPName, StrategyName, wrap_model
from scratchlm.model import LMConfig, ScratchLM
from scratchlm.train.loop import build_adamw_param_groups, resolve_precision


@dataclass(frozen=True)
class PhaseTiming:
    """Per-step phase breakdown, throughput, MFU, and VRAM metrics."""

    strategy: StrategyName
    world_size: int
    precision: str
    steps: int
    warmup_steps: int
    tokens_per_sec: float
    mfu_percent: float
    peak_vram_mb: float
    loader_ms: float
    forward_ms: float
    backward_ms: float
    comm_ms: float
    optim_ms: float
    step_ms: float


def parse_nvidia_smi_topo(raw_output: str) -> dict[str, Any]:
    """Parse `nvidia-smi topo -m` table into structured GPU link matrix."""
    lines = [ln.rstrip() for ln in raw_output.splitlines() if ln.strip()]
    gpu_rows: list[list[str]] = []
    headers: list[str] = []
    for ln in lines:
        if ln.strip().startswith("GPU0") and not headers:
            headers = re.split(r"\s+", ln.strip())
        elif re.match(r"^GPU\d+\s+", ln.strip()):
            parts = re.split(r"\s+", ln.strip())
            gpu_rows.append(parts)
    links: dict[str, dict[str, str]] = {}
    for row in gpu_rows:
        src = row[0]
        links[src] = {}
        for idx, col_name in enumerate(headers):
            if idx + 1 < len(row):
                links[src][col_name] = row[idx + 1]
    return {"headers": headers, "links": links, "raw": raw_output}


def capture_nvidia_smi_topo() -> dict[str, Any]:
    """Run `nvidia-smi topo -m` if available and return parsed interconnect matrix."""
    proc = subprocess.run(
        ["nvidia-smi", "topo", "-m"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return {"headers": [], "links": {}, "raw": proc.stderr.strip() or "unavailable"}
    return parse_nvidia_smi_topo(proc.stdout)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def benchmark_distributed_strategy(
    *,
    strategy: StrategyName,
    model_cfg: LMConfig,
    shard_dir: str,
    rank: int,
    world_size: int,
    device: torch.device,
    steps: int = 25,
    warmup_steps: int = 5,
    micro_batch_size: int = 4,
    learning_rate: float = 3e-4,
    mixed_precision: MPName = "fp16",
    peak_tflops_per_gpu: float = 65.0,
) -> PhaseTiming:
    """Measure step-phase breakdown, tok/s, MFU, and peak VRAM for DDP or FSDP2."""
    torch.manual_seed(42 + rank)
    base_model = ScratchLM(model_cfg)
    flops_per_token = base_model.estimate_flops_per_token()

    wrapped = wrap_model(
        base_model,
        strategy=strategy,
        device=device,
        rank=rank,
        world_size=world_size,
        mixed_precision=mixed_precision,
    )

    comm_state: dict[str, float] = {"comm_ms": 0.0}
    if isinstance(wrapped, DDP):

        def _timed_allreduce_hook(
            state: dict[str, float], bucket: dist.GradBucket
        ) -> torch.futures.Future[torch.Tensor]:
            t0 = time.perf_counter()
            fut = dist.all_reduce(bucket.buffer(), op=dist.ReduceOp.SUM, async_op=True).get_future()

            def _after(f: torch.futures.Future[list[torch.Tensor] | torch.Tensor]) -> torch.Tensor:
                _sync(device)
                state["comm_ms"] += (time.perf_counter() - t0) * 1000.0
                return bucket.buffer() / float(world_size)

            return fut.then(_after)

        wrapped.register_comm_hook(comm_state, _timed_allreduce_hook)

    amp_dtype, use_scaler, prec_label = resolve_precision(
        "fp16" if mixed_precision == "fp16" else ("bf16" if mixed_precision == "bf16" else "fp32"),
        device,
    )
    # FSDP2 MixedPrecisionPolicy handles param/reduce dtypes directly, so avoid GradScaler conflicts with DTensor.
    scaler_enabled = use_scaler and strategy != "fsdp2"
    scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)
    optimizer = torch.optim.AdamW(
        build_adamw_param_groups(wrapped, 0.1),
        lr=learning_rate,
        betas=(0.9, 0.95),
    )

    batcher = PackedShardBatcher(
        shard_dir,
        "train",
        batch_size=micro_batch_size,
        seq_len=model_cfg.sequence_len,
        rank=rank,
        world_size=world_size,
        seed=100,
    )
    batch_iter = batcher.iter_batches(shuffle=False, device=device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    loader_list: list[float] = []
    fwd_list: list[float] = []
    bwd_list: list[float] = []
    comm_list: list[float] = []
    opt_list: list[float] = []
    step_list: list[float] = []

    wrapped.train()
    for step in range(steps):
        comm_state["comm_ms"] = 0.0
        _sync(device)
        t_step0 = time.perf_counter()

        t0 = time.perf_counter()
        x, y = next(batch_iter)
        _sync(device)
        t_loader = (time.perf_counter() - t0) * 1000.0

        optimizer.zero_grad(set_to_none=True)

        t0 = time.perf_counter()
        with torch.autocast(
            device_type=device.type,
            dtype=amp_dtype,
            enabled=amp_dtype != torch.float32 and device.type == "cuda" and strategy != "fsdp2",
        ):
            _, loss = wrapped(x, y)
            assert loss is not None
        _sync(device)
        t_fwd = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        if scaler_enabled:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        _sync(device)
        t_bwd_total = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        if scaler_enabled:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        _sync(device)
        t_opt = (time.perf_counter() - t0) * 1000.0
        t_step = (time.perf_counter() - t_step0) * 1000.0

        if step >= warmup_steps:
            loader_list.append(t_loader)
            fwd_list.append(t_fwd)
            bwd_list.append(t_bwd_total)
            comm_list.append(comm_state["comm_ms"])
            opt_list.append(t_opt)
            step_list.append(t_step)

    if world_size > 1 and dist.is_initialized():
        dist.barrier()

    mean_step_ms = float(np.mean(step_list))
    global_tokens_per_step = micro_batch_size * model_cfg.sequence_len * world_size
    tps = (global_tokens_per_step / (mean_step_ms / 1000.0)) if mean_step_ms > 0 else 0.0
    achieved_tflops = (tps * float(flops_per_token)) / 1e12
    cluster_peak = max(1e-6, peak_tflops_per_gpu * float(world_size))
    mfu = (achieved_tflops / cluster_peak) * 100.0
    peak_mb = (
        float(torch.cuda.max_memory_allocated(device)) / float(1024**2)
        if device.type == "cuda"
        else 0.0
    )

    return PhaseTiming(
        strategy=strategy,
        world_size=world_size,
        precision=prec_label if strategy != "fsdp2" else mixed_precision,
        steps=steps,
        warmup_steps=warmup_steps,
        tokens_per_sec=round(tps, 2),
        mfu_percent=round(mfu, 3),
        peak_vram_mb=round(peak_mb, 2),
        loader_ms=round(float(np.mean(loader_list)), 3),
        forward_ms=round(float(np.mean(fwd_list)), 3),
        backward_ms=round(float(np.mean(bwd_list)), 3),
        comm_ms=round(float(np.mean(comm_list)), 3),
        optim_ms=round(float(np.mean(opt_list)), 3),
        step_ms=round(mean_step_ms, 3),
    )


def timing_to_dict(t: PhaseTiming) -> dict[str, Any]:
    return asdict(t)
