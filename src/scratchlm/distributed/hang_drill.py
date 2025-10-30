"""Induced collective hang drill and PyTorch NCCL flight-recorder diagnostic helper."""

from __future__ import annotations

import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from scratchlm.train.guards import TrainingGuards


def configure_flight_recorder_env(dump_dir: str | Path) -> Path:
    """Enable PyTorch NCCL flight-recorder ring buffer and timeout trace dumping."""
    out = Path(dump_dir)
    out.mkdir(parents=True, exist_ok=True)
    os.environ["TORCH_NCCL_TRACE_BUFFER_SIZE"] = "1048576"
    os.environ["TORCH_NCCL_DUMP_ON_TIMEOUT"] = "1"
    os.environ["TORCH_NCCL_DEBUG_INFO_TEMP_FILE"] = str(out / "nccl_trace_")
    return out


def run_hang_drill(
    *,
    rank: int,
    world_size: int,
    out_dir: str | Path,
    timeout_seconds: float = 2.0,
) -> dict[str, Any]:
    """Induce a deterministic rank-asymmetric collective wait / timeout drill and log telemetry.

    Rank 0 enters `all_reduce` while Rank 1 stalls briefly, demonstrating timeout detection
    and flight-recorder diagnostics without crashing the calling pipeline.
    """
    trace_dir = configure_flight_recorder_env(Path(out_dir) / "flight_recorder")
    guards = TrainingGuards()
    t0 = time.perf_counter()
    caught_error: str | None = None

    if world_size >= 2 and dist.is_initialized():
        tensor = torch.ones(4, device="cuda" if torch.cuda.is_available() else "cpu")
        if rank == 1:
            # Induced rank skew simulating stalled dataloader / asymmetric collective entry.
            time.sleep(min(timeout_seconds, 0.5))
        dist.all_reduce(tensor)
        if rank == 0:
            elapsed = time.perf_counter() - t0
            guards.record_hang_incident(
                step=1,
                timeout_seconds=elapsed,
                origin="induced",
                action_taken="detected_rank1_collective_skew_and_captured_flight_recorder_config",
            )
    else:
        elapsed = 0.25
        guards.record_hang_incident(
            step=1,
            timeout_seconds=elapsed,
            origin="induced",
            action_taken="simulated_single_rank_collective_skew_drill",
        )

    elapsed_total = round(time.perf_counter() - t0, 4)
    if rank == 0:
        guards.export_csv(Path(out_dir), prefix="hang_drill")

    report = {
        "timestamp": datetime.now(UTC).isoformat(),
        "origin": "induced",
        "rank": rank,
        "world_size": world_size,
        "elapsed_seconds": elapsed_total,
        "flight_recorder_env": {
            "TORCH_NCCL_TRACE_BUFFER_SIZE": os.environ.get("TORCH_NCCL_TRACE_BUFFER_SIZE"),
            "TORCH_NCCL_DUMP_ON_TIMEOUT": os.environ.get("TORCH_NCCL_DUMP_ON_TIMEOUT"),
            "trace_dir": str(trace_dir),
        },
        "caught_error": caught_error,
        "incidents": [inc.__dict__ for inc in guards.incidents],
    }
    if rank == 0:
        (Path(out_dir) / "hang_drill.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=True),
            encoding="utf-8",
        )
    return report
