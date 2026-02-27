"""Same-compute supervised fine-tuning (SFT) control matching Dr. GRPO GPU-hours & tokens."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from scratchlm.posttrain.sft import SFTConfig, SFTResult, run_sft
from scratchlm.rl_env.schema import BenchmarkCase


def run_sft_control(
    *,
    sft_checkpoint_dir: str,
    output_dir: Path,
    train_cases: Sequence[BenchmarkCase],
    seed: int,
    target_gpu_hours: float,
    target_gradient_tokens: int,
    learning_rate: float = 1e-4,
    batch_size: int = 1,
    grad_accum_steps: int = 8,
    max_steps_cap: int = 2000,
    mlflow_uri: str = "sqlite:///mlflow.db",
) -> SFTResult:
    """Continue SFT from the SFT checkpoint with the exact compute budget of Dr. GRPO."""
    cfg = SFTConfig(
        model_id=sft_checkpoint_dir,
        revision=None,
        output_dir=output_dir,
        arm_name="sft_same_compute_control",
        seed=seed,
        batch_size=batch_size,
        grad_accum_steps=grad_accum_steps,
        max_steps=max_steps_cap,
        learning_rate=learning_rate,
        warmup_ratio=0.05,
        use_lora=True,
        max_gpu_hours=max(1e-4, target_gpu_hours),
        max_gradient_tokens=max(256, target_gradient_tokens),
        mlflow_uri=mlflow_uri,
    )
    return run_sft(cfg, train_cases, stage_label="sft_control")
