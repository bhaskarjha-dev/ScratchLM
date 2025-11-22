"""Kaggle 2x T4 distributed DDP (3 repeats) + 1 FSDP2 sharding-cost + hang-drill runner.

Run on Kaggle 2x NVIDIA T4 (SM 7.5) with:
    torchrun --nproc_per_node=2 scripts/kaggle_distributed.py --out-dir results/scaling
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from scratchlm.data import prepare_pretrain_dataset
from scratchlm.distributed.hang_drill import configure_flight_recorder_env, run_hang_drill
from scratchlm.distributed.profiler import (
    benchmark_distributed_strategy,
    capture_nvidia_smi_topo,
    timing_to_dict,
)
from scratchlm.model import LMConfig
from scratchlm.train.ledger import append_ledger_entry


def main() -> int:
    parser = argparse.ArgumentParser(description="Kaggle 2x T4 DDP + FSDP2 scaling benchmark")
    parser.add_argument("--out-dir", type=Path, default=Path("results/scaling/kaggle-2xt4"))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=512)
    args = parser.parse_args()

    configure_flight_recorder_env(args.out_dir / "flight_recorder")
    backend = "nccl" if torch.cuda.is_available() and dist.is_nccl_available() else "gloo"
    dist.init_process_group(backend=backend)
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    device = (
        torch.device(f"cuda:{local_rank}") if torch.cuda.is_available() else torch.device("cpu")
    )
    if device.type == "cuda":
        torch.cuda.set_device(device)

    shard_dir = Path("data/shards/kaggle_scale")
    tok_path = Path("data/shards/kaggle_scale_bpe.json")
    if rank == 0 and not (shard_dir / "manifest.json").exists():
        prepare_pretrain_dataset(
            "synthetic",
            shard_dir=shard_dir,
            tokenizer_path=tok_path,
            vocab_size=2048,
            max_docs=600,
        )
    dist.barrier()

    cfg = LMConfig.nanochat_12l(vocab_size=2048, sequence_len=args.seq_len)
    ddp_runs = []
    for rep in range(args.repeats):
        timing = benchmark_distributed_strategy(
            strategy="ddp",
            model_cfg=cfg,
            shard_dir=str(shard_dir),
            rank=rank,
            world_size=world_size,
            device=device,
            steps=args.steps,
            warmup_steps=args.warmup,
            micro_batch_size=args.batch_size,
            mixed_precision="fp16",
            peak_tflops_per_gpu=65.0,
        )
        if rank == 0:
            ddp_runs.append({"repeat": rep + 1, **timing_to_dict(timing)})
        dist.barrier()

    fsdp2_timing = benchmark_distributed_strategy(
        strategy="fsdp2",
        model_cfg=cfg,
        shard_dir=str(shard_dir),
        rank=rank,
        world_size=world_size,
        device=device,
        steps=args.steps,
        warmup_steps=args.warmup,
        micro_batch_size=args.batch_size,
        mixed_precision="fp16",
        peak_tflops_per_gpu=65.0,
    )
    hang_report = run_hang_drill(rank=rank, world_size=world_size, out_dir=args.out_dir)

    if rank == 0:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        topo = capture_nvidia_smi_topo()
        ddp_tps = [r["tokens_per_sec"] for r in ddp_runs]
        fsdp_dict = timing_to_dict(fsdp2_timing)
        mean_ddp_tps = float(np.mean(ddp_tps))
        payload = {
            "timestamp": datetime.now(UTC).isoformat(),
            "measurement_kind": "measured",
            "hardware": "kaggle_2x_t4" if torch.cuda.device_count() >= 2 else "cpu_gloo",
            "backend": backend,
            "world_size": world_size,
            "model_config": cfg.to_dict(),
            "nvidia_smi_topo": topo,
            "ddp_repeats": ddp_runs,
            "ddp_summary": {
                "tokens_per_sec_mean": round(mean_ddp_tps, 2),
                "tokens_per_sec_std": round(
                    float(np.std(ddp_tps, ddof=1)) if len(ddp_tps) > 1 else 0.0, 2
                ),
                "peak_vram_mb": max(r["peak_vram_mb"] for r in ddp_runs),
            },
            "fsdp2_run": fsdp_dict,
            "sharding_cost": {
                "tok_per_sec_delta": round(fsdp_dict["tokens_per_sec"] - mean_ddp_tps, 2),
                "relative_throughput_ratio": round(
                    fsdp_dict["tokens_per_sec"] / max(1e-6, mean_ddp_tps), 4
                ),
                "peak_vram_delta_mb": round(
                    fsdp_dict["peak_vram_mb"] - max(r["peak_vram_mb"] for r in ddp_runs), 2
                ),
            },
            "hang_drill": hang_report,
        }
        (args.out_dir / "scaling_raw.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=True),
            encoding="utf-8",
        )
        total_sec = sum(r["step_ms"] * args.steps / 1000.0 for r in ddp_runs) + (
            fsdp_dict["step_ms"] * args.steps / 1000.0
        )
        append_ledger_entry(
            run_id=f"scale-{backend}-w{world_size}",
            stage="distributed",
            arm="ddp_x3_plus_fsdp2",
            seed=42,
            hardware_key="kaggle_2x_t4" if torch.cuda.is_available() else "cpu_ci",
            measurement_kind="measured",
            gpu_hours=total_sec / 3600.0,
            tokens_processed=(args.repeats + 1)
            * args.steps
            * args.batch_size
            * args.seq_len
            * world_size,
            notes=f"ddp_tps={mean_ddp_tps:.1f}; fsdp2_tps={fsdp_dict['tokens_per_sec']:.1f}",
        )

    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
