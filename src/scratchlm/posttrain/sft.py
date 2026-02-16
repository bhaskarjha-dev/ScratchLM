"""Raw PyTorch SFT trainer with completion-only labels (`-100`) and zero HF Trainer/TRL."""

from __future__ import annotations

import json
import math
import random
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import mlflow
import torch
from peft import LoraConfig, PeftModel, get_peft_model  # pyrefly: ignore[untyped-import]
from torch.utils.data import DataLoader, Dataset

from scratchlm.posttrain.qwen3 import format_extraction_prompt, load_qwen3_base
from scratchlm.rl_env.schema import BenchmarkCase
from scratchlm.train.ledger import append_ledger_entry, detect_hardware_key
from scratchlm.train.loop import cosine_lr_multiplier, resolve_precision


@dataclass(frozen=True)
class SFTConfig:
    """Configuration for raw PyTorch SFT on Qwen3-0.6B."""

    model_id: str
    revision: str | None
    output_dir: Path
    arm_name: str = "sft"
    seed: int = 42
    batch_size: int = 2
    grad_accum_steps: int = 8
    max_steps: int = 120
    max_seq_len: int = 1280
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    grad_clip: float = 1.0
    gradient_checkpointing: bool = True
    use_lora: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    precision: Literal["auto", "bf16", "fp16", "fp32"] = "auto"
    mlflow_uri: str = "sqlite:///mlflow.db"
    max_gpu_hours: float | None = None
    max_gradient_tokens: int | None = None
    ledger_path: Path | None = Path("cost/ledger.csv")


@dataclass(frozen=True)
class SFTResult:
    """Summary metrics and artifact location for a completed SFT run."""

    arm_name: str
    seed: int
    steps: int
    gradient_tokens: int
    final_loss: float
    step_losses: list[float]
    peak_vram_gb: float
    elapsed_seconds: float
    gpu_hours: float
    hardware_key: str
    precision_used: str
    param_count: int
    checkpoint_dir: str


class ExtractionSFTDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    """Tokenized extraction dataset with prompt tokens masked to `-100`."""

    def __init__(
        self,
        cases: Sequence[BenchmarkCase],
        tokenizer: Any,
        *,
        max_seq_len: int = 1024,
    ) -> None:
        self.samples: list[tuple[list[int], list[int]]] = []
        eos_id = int(tokenizer.eos_token_id)

        for case in cases:
            prompt_txt = format_extraction_prompt(case, tokenizer, enable_thinking=False)
            completion_txt = case.target.model_dump_json()
            prompt_ids = list(tokenizer.encode(prompt_txt, add_special_tokens=False))
            comp_ids = [*list(tokenizer.encode(completion_txt, add_special_tokens=False)), eos_id]

            if len(prompt_ids) + len(comp_ids) > max_seq_len:
                keep_prompt = max(64, max_seq_len - len(comp_ids))
                prompt_ids = prompt_ids[-keep_prompt:]
                comp_ids = comp_ids[: max(1, max_seq_len - len(prompt_ids))]

            full_ids = prompt_ids + comp_ids
            labels = [-100] * len(prompt_ids) + comp_ids
            self.samples.append((full_ids, labels))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ids, labels = self.samples[index]
        attn = [1] * len(ids)
        return (
            torch.tensor(ids, dtype=torch.long),
            torch.tensor(attn, dtype=torch.long),
            torch.tensor(labels, dtype=torch.long),
        )


def _collate_sft_batch(
    batch: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    pad_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_len = max(item[0].size(0) for item in batch)
    bsz = len(batch)
    input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long)
    for row_idx, (ids, attn, lbl) in enumerate(batch):
        length = ids.size(0)
        input_ids[row_idx, :length] = ids
        attention_mask[row_idx, :length] = attn
        labels[row_idx, :length] = lbl
    return input_ids, attention_mask, labels


def run_sft(
    cfg: SFTConfig,
    train_cases: Sequence[BenchmarkCase],
    *,
    stage_label: str = "sft",
) -> SFTResult:
    """Run raw PyTorch SFT on Qwen3-0.6B with completion-only masking."""
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
        torch.set_float32_matmul_precision("high")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype, use_scaler, prec_label = resolve_precision(cfg.precision, device)
    hw_key = detect_hardware_key()

    model, tokenizer, param_count = load_qwen3_base(
        cfg.model_id,
        revision=cfg.revision,
        dtype=amp_dtype if device.type == "cuda" and not use_scaler else torch.float32,
        device=device,
    )
    if cfg.use_lora:
        lora_cfg = LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        )
        model = get_peft_model(model, lora_cfg)
        if cfg.gradient_checkpointing and hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    if cfg.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = False

    ds = ExtractionSFTDataset(train_cases, tokenizer, max_seq_len=cfg.max_seq_len)
    gen = torch.Generator().manual_seed(cfg.seed)
    pad_id = int(tokenizer.pad_token_id)
    loader = DataLoader(
        ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        generator=gen,
        collate_fn=lambda b: _collate_sft_batch(b, pad_id),
    )

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        fused=(device.type == "cuda"),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    warmup_steps = max(1, int(cfg.max_steps * cfg.warmup_ratio))
    data_iter = iter(loader)
    step_losses: list[float] = []
    gradient_tokens = 0
    t_start = time.perf_counter()
    model.train()

    for step in range(cfg.max_steps):
        if (
            cfg.max_gpu_hours is not None
            and ((time.perf_counter() - t_start) / 3600.0) >= cfg.max_gpu_hours
        ):
            break
        if cfg.max_gradient_tokens is not None and gradient_tokens >= cfg.max_gradient_tokens:
            break

        lr = cfg.learning_rate * cosine_lr_multiplier(step, warmup_steps, cfg.max_steps, 0.1)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(cfg.grad_accum_steps):
            try:
                input_ids, attention_mask, labels = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                input_ids, attention_mask, labels = next(data_iter)

            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)
            gradient_tokens += int(attention_mask.sum().item())

            with torch.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=amp_dtype != torch.float32 and device.type == "cuda",
            ):
                out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = out.loss / float(cfg.grad_accum_steps)

            accum_loss += float(loss.item())
            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

        if use_scaler:
            scaler.unscale_(optimizer)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip).item())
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

        step_losses.append(round(accum_loss, 6))
        if (step + 1) % 5 == 0 or (step + 1) == cfg.max_steps:
            print(
                f"[SFT {cfg.arm_name} s={cfg.seed}] step {step + 1}/{cfg.max_steps} loss={accum_loss:.4f}",
                flush=True,
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = max(1e-6, time.perf_counter() - t_start)
    gpu_hours = elapsed / 3600.0
    peak_vram_gb = (
        float(torch.cuda.max_memory_allocated(device)) / float(1024**3)
        if device.type == "cuda"
        else 0.0
    )

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = cfg.output_dir / "checkpoint"
    if isinstance(model, PeftModel):
        merged = model.merge_and_unload()
        merged.save_pretrained(ckpt_dir, safe_serialization=True)
        del merged
    else:
        model.save_pretrained(ckpt_dir, safe_serialization=True)
    tokenizer.save_pretrained(ckpt_dir)

    final_loss = step_losses[-1] if step_losses else 0.0
    mlflow.set_tracking_uri(cfg.mlflow_uri)
    mlflow.set_experiment(f"scratchlm-{stage_label}")
    with mlflow.start_run(run_name=f"{cfg.arm_name}-s{cfg.seed}"):
        mlflow.log_params(
            {
                "arm": cfg.arm_name,
                "seed": cfg.seed,
                "model_id": cfg.model_id,
                "param_count": param_count,
                "use_lora": cfg.use_lora,
                "precision": prec_label,
                "hardware": hw_key,
            }
        )
        mlflow.log_metrics(
            {
                "final_loss": final_loss,
                "steps": len(step_losses),
                "gradient_tokens": gradient_tokens,
                "peak_vram_gb": peak_vram_gb,
                "gpu_hours": gpu_hours,
            }
        )

    result = SFTResult(
        arm_name=cfg.arm_name,
        seed=cfg.seed,
        steps=len(step_losses),
        gradient_tokens=gradient_tokens,
        final_loss=final_loss,
        step_losses=step_losses,
        peak_vram_gb=round(peak_vram_gb, 4),
        elapsed_seconds=round(elapsed, 3),
        gpu_hours=round(gpu_hours, 6),
        hardware_key=hw_key,
        precision_used=prec_label,
        param_count=param_count,
        checkpoint_dir=str(ckpt_dir),
    )
    (cfg.output_dir / "summary.json").write_text(
        json.dumps(
            {
                **asdict(result),
                "timestamp": datetime.now(UTC).isoformat(),
                "measurement_kind": "measured",
            },
            indent=2,
            ensure_ascii=True,
        ),
        encoding="utf-8",
    )
    if cfg.ledger_path is not None:
        append_ledger_entry(
            run_id=f"{cfg.arm_name}-s{cfg.seed}",
            stage=stage_label,
            arm=cfg.arm_name,
            seed=cfg.seed,
            hardware_key=hw_key,
            measurement_kind="measured",
            gpu_hours=gpu_hours,
            tokens_processed=gradient_tokens,
            notes=f"steps={len(step_losses)}; final_loss={final_loss:.4f}; lora={cfg.use_lora}",
            ledger_path=cfg.ledger_path,
        )

    del model, optimizer
    import gc

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result
