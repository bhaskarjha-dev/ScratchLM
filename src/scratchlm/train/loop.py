"""Raw PyTorch pre-training engine with mixed precision, MLflow SQLite, and BPB tracking."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import mlflow
import torch
import torch.nn as nn

from scratchlm.data import PackedShardBatcher
from scratchlm.model import LMConfig, ScratchLM
from scratchlm.train.eval_bpb import evaluate_model_bpb
from scratchlm.train.guards import TrainingGuards
from scratchlm.train.ledger import append_ledger_entry, detect_hardware_key


@dataclass(frozen=True)
class PretrainConfig:
    """Configuration for a single pre-training or ablation run."""

    run_name: str
    arm: str
    seed: int
    shard_dir: Path
    output_dir: Path
    model_cfg: LMConfig
    max_steps: int = 400
    micro_batch_size: int = 8
    grad_accum_steps: int = 4
    learning_rate: float = 6e-4
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.1
    warmup_steps: int = 40
    grad_clip: float = 1.0
    eval_interval: int = 100
    eval_steps: int = 20
    gradient_checkpointing: bool = False
    precision: Literal["auto", "bf16", "fp16", "fp32"] = "auto"
    mlflow_uri: str = "sqlite:///mlflow.db"
    is_reference_arm: bool = False
    ledger_path: Path | None = Path("cost/ledger.csv")


@dataclass(frozen=True)
class PretrainResult:
    """Measured outputs and artifacts from a pre-training run."""

    run_name: str
    arm: str
    seed: int
    steps: int
    final_train_loss: float
    val_loss_nats: float
    val_ppl: float
    val_bpb: float
    tokens_processed: int
    tokens_per_sec: float
    peak_vram_gb: float
    elapsed_seconds: float
    gpu_hours: float
    hardware_key: str
    precision_used: str
    checkpoint_dir: str
    summary_path: str


def resolve_precision(
    requested: Literal["auto", "bf16", "fp16", "fp32"],
    device: torch.device,
) -> tuple[torch.dtype, bool, str]:
    """Select dtype and GradScaler flag (`bf16` on Ada SM 8.9, `fp16 + GradScaler` on T4 SM 7.5)."""
    if device.type != "cuda":
        return torch.float32, False, "fp32"
    if requested == "fp32":
        return torch.float32, False, "fp32"
    if requested == "bf16" or (requested == "auto" and torch.cuda.is_bf16_supported()):
        major, _ = torch.cuda.get_device_capability(device)
        if major >= 8 or requested == "bf16":
            return torch.bfloat16, False, "bf16"
    return torch.float16, True, "fp16"


def cosine_lr_multiplier(
    step: int, warmup_steps: int, max_steps: int, min_lr_ratio: float
) -> float:
    """Linear warmup followed by cosine decay down to `min_lr_ratio`."""
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    if max_steps <= warmup_steps:
        return 1.0
    progress = min(1.0, float(step - warmup_steps) / float(max(1, max_steps - warmup_steps)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine


def build_adamw_param_groups(model: nn.Module, weight_decay: float) -> list[dict[str, Any]]:
    """Apply weight decay only to 2D+ weight tensors, skipping norms and 1D parameters."""
    decay: list[torch.nn.Parameter] = []
    no_decay: list[torch.nn.Parameter] = []
    seen: set[int] = set()
    for _name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if p.ndim >= 2:
            decay.append(p)
        else:
            no_decay.append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def run_pretrain(
    cfg: PretrainConfig,
    token_byte_lengths: Sequence[int],
    *,
    model_override: nn.Module | None = None,
    stage_label: str = "pretrain",
) -> PretrainResult:
    """Execute one complete raw PyTorch pre-training run and export summary telemetry."""
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
        torch.set_float32_matmul_precision("high")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype, use_scaler, prec_label = resolve_precision(cfg.precision, device)
    hw_key = detect_hardware_key()

    model: nn.Module = model_override if model_override is not None else ScratchLM(cfg.model_cfg)
    if isinstance(model, ScratchLM):
        model.gradient_checkpointing = cfg.gradient_checkpointing
    model = model.to(device)

    param_groups = build_adamw_param_groups(model, cfg.weight_decay)
    optimizer = torch.optim.AdamW(
        param_groups,
        lr=cfg.learning_rate,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=(device.type == "cuda"),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    train_batcher = PackedShardBatcher(
        cfg.shard_dir,
        "train",
        batch_size=cfg.micro_batch_size,
        seq_len=cfg.model_cfg.sequence_len,
        seed=cfg.seed,
    )
    val_batcher = PackedShardBatcher(
        cfg.shard_dir,
        "val",
        batch_size=cfg.micro_batch_size,
        seq_len=cfg.model_cfg.sequence_len,
        seed=cfg.seed + 10_000,
    )
    train_iter = train_batcher.iter_batches(shuffle=True, device=device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    guards = TrainingGuards(warmup_steps=max(5, cfg.warmup_steps))
    bpb_curve: list[dict[str, float | int]] = []
    tokens_per_step = cfg.micro_batch_size * cfg.grad_accum_steps * cfg.model_cfg.sequence_len
    total_tokens = 0
    last_loss = 0.0

    start_wall = time.perf_counter()
    model.train()

    for step in range(cfg.max_steps):
        step_t0 = time.perf_counter()
        lr = cfg.learning_rate * cosine_lr_multiplier(
            step, cfg.warmup_steps, cfg.max_steps, cfg.min_lr_ratio
        )
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(cfg.grad_accum_steps):
            x, y = next(train_iter)
            with torch.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=amp_dtype != torch.float32 and device.type == "cuda",
            ):
                _, loss = model(x, y)
                assert loss is not None
                scaled_loss = loss / float(cfg.grad_accum_steps)
            accum_loss += float(scaled_loss.item())
            if use_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

        if use_scaler:
            scaler.unscale_(optimizer)
        grad_norm_t = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        grad_norm = float(grad_norm_t.item())

        if math.isfinite(accum_loss) and math.isfinite(grad_norm):
            if use_scaler:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
        else:
            if use_scaler:
                scaler.update()
            optimizer.zero_grad(set_to_none=True)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        step_dt = max(1e-6, time.perf_counter() - step_t0)
        step_tps = float(tokens_per_step) / step_dt
        total_tokens += tokens_per_step
        last_loss = accum_loss

        guards.observe_step(
            step=step, loss=accum_loss, grad_norm=grad_norm, tokens_per_sec=step_tps
        )

        if (step + 1) % cfg.eval_interval == 0 or (step + 1) == cfg.max_steps:
            val_metrics = evaluate_model_bpb(
                model,
                val_batcher.iter_batches(num_steps=cfg.eval_steps, shuffle=False, device=device),
                token_byte_lengths,
                max_batches=cfg.eval_steps,
                amp_dtype=amp_dtype if amp_dtype != torch.float32 else None,
            )
            bpb_curve.append({"step": step + 1, **val_metrics})

    elapsed = max(1e-6, time.perf_counter() - start_wall)
    gpu_hours = elapsed / 3600.0
    peak_vram_gb = (
        float(torch.cuda.max_memory_allocated(device)) / float(1024**3)
        if device.type == "cuda"
        else 0.0
    )
    final_eval = bpb_curve[-1]
    mean_tps = float(total_tokens) / elapsed

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = cfg.output_dir / "checkpoint"
    if isinstance(model, ScratchLM):
        model.save_pretrained(ckpt_dir)

    debug_dir = cfg.output_dir / "debug"
    guards.export_csv(debug_dir, prefix=f"{cfg.arm}_seed{cfg.seed}")

    # Log run to local SQLite MLflow and export summary.json cleanly.
    mlflow.set_tracking_uri(cfg.mlflow_uri)
    mlflow.set_experiment(f"scratchlm-{stage_label}")
    with mlflow.start_run(run_name=cfg.run_name):
        mlflow.log_params(
            {
                "arm": cfg.arm,
                "seed": cfg.seed,
                "n_layer": cfg.model_cfg.n_layer,
                "n_embd": cfg.model_cfg.n_embd,
                "n_head": cfg.model_cfg.n_head,
                "n_kv_head": cfg.model_cfg.n_kv_head,
                "mlp_type": cfg.model_cfg.mlp_type,
                "norm_type": cfg.model_cfg.norm_type,
                "use_rope": cfg.model_cfg.use_rope,
                "precision": prec_label,
                "hardware": hw_key,
            }
        )
        mlflow.log_metrics(
            {
                "final_train_loss": last_loss,
                "val_loss_nats": float(final_eval["val_loss_nats"]),
                "val_ppl": float(final_eval["val_ppl"]),
                "val_bpb": float(final_eval["val_bpb"]),
                "tokens_per_sec": mean_tps,
                "peak_vram_gb": peak_vram_gb,
                "gpu_hours": gpu_hours,
            }
        )

    summary_path = cfg.output_dir / "summary.json"
    summary_payload = {
        "run_name": cfg.run_name,
        "timestamp": datetime.now(UTC).isoformat(),
        "arm": cfg.arm,
        "seed": cfg.seed,
        "measurement_kind": "measured",
        "hardware": hw_key,
        "precision": prec_label,
        "steps": cfg.max_steps,
        "tokens_processed": total_tokens,
        "tokens_per_sec": round(mean_tps, 2),
        "peak_vram_gb": round(peak_vram_gb, 4),
        "elapsed_seconds": round(elapsed, 3),
        "gpu_hours": round(gpu_hours, 6),
        "final_train_loss": round(last_loss, 6),
        "val_loss_nats": round(float(final_eval["val_loss_nats"]), 6),
        "val_ppl": round(float(final_eval["val_ppl"]), 4),
        "val_bpb": round(float(final_eval["val_bpb"]), 6),
        "bpb_curve": bpb_curve,
        "model_cfg": cfg.model_cfg.to_dict(),
        "incidents_count": len(guards.incidents),
    }
    summary_path.write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=True), encoding="utf-8"
    )

    if cfg.ledger_path is not None:
        append_ledger_entry(
            run_id=cfg.run_name,
            stage=stage_label,
            arm=cfg.arm,
            seed=cfg.seed,
            hardware_key=hw_key,
            measurement_kind="measured",
            gpu_hours=gpu_hours,
            tokens_processed=total_tokens,
            notes=f"precision={prec_label}; val_bpb={final_eval['val_bpb']:.4f}",
            ledger_path=cfg.ledger_path,
        )

    del model, optimizer
    import gc

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return PretrainResult(
        run_name=cfg.run_name,
        arm=cfg.arm,
        seed=cfg.seed,
        steps=cfg.max_steps,
        final_train_loss=round(last_loss, 6),
        val_loss_nats=round(float(final_eval["val_loss_nats"]), 6),
        val_ppl=round(float(final_eval["val_ppl"]), 4),
        val_bpb=round(float(final_eval["val_bpb"]), 6),
        tokens_processed=total_tokens,
        tokens_per_sec=round(mean_tps, 2),
        peak_vram_gb=round(peak_vram_gb, 4),
        elapsed_seconds=round(elapsed, 3),
        gpu_hours=round(gpu_hours, 6),
        hardware_key=hw_key,
        precision_used=prec_label,
        checkpoint_dir=str(ckpt_dir),
        summary_path=str(summary_path),
    )


def summarize_pretrain_dict(res: PretrainResult) -> dict[str, Any]:
    return asdict(res)
