"""Hand-written raw PyTorch Dr. GRPO (arXiv:2503.20783) trainer without TRL or HF Trainer.

Implements the two Dr. GRPO corrections over standard GRPO:
1. Unbiased token-level policy gradient normalized by constant `(G * max_completion_len)`
   rather than per-sequence `1 / |o_i|`, eliminating length bias on incorrect rollouts.
2. Group-mean-centered advantage `A_i = r_i - mean(r_1..r_G)` without per-group `std`
   division, eliminating question-difficulty weighting bias.

Memory-safe 12 GB execution uses `logits_to_keep` + micro-batched log-prob passes and
LoRA adapter-toggled reference scoring (single base model copy in VRAM).
"""

from __future__ import annotations

import json
import math
import random
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import mlflow
import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model  # pyrefly: ignore[untyped-import]

from scratchlm.posttrain.qwen3 import format_extraction_prompt, load_qwen3_base
from scratchlm.rl_env import ExtractionEnv
from scratchlm.rl_env.schema import BenchmarkCase
from scratchlm.train.ledger import append_ledger_entry, detect_hardware_key
from scratchlm.train.loop import resolve_precision


@dataclass(frozen=True)
class DrGRPOConfig:
    """Configuration for raw PyTorch Dr. GRPO post-training."""

    sft_checkpoint_dir: str
    output_dir: Path
    seed: int = 42
    group_size: int = 4
    prompts_per_step: int = 2
    micro_batch_size: int = 2
    max_steps: int = 40
    max_prompt_len: int = 768
    max_completion_len: int = 512
    learning_rate: float = 5e-5
    weight_decay: float = 0.01
    kl_beta: float = 0.02
    clip_eps: float = 0.2
    temperature: float = 0.8
    top_p: float = 0.95
    grad_clip: float = 1.0
    gradient_checkpointing: bool = True
    use_lora: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    precision: Literal["auto", "bf16", "fp16", "fp32"] = "auto"
    mlflow_uri: str = "sqlite:///mlflow.db"
    ledger_path: Path | None = Path("cost/ledger.csv")


@dataclass(frozen=True)
class DrGRPOResult:
    """Summary metrics and artifact path for one Dr. GRPO seed run."""

    seed: int
    steps: int
    rollout_tokens: int
    gradient_tokens: int
    mean_reward_start: float
    mean_reward_end: float
    schema_validity_rate_end: float
    peak_vram_gb: float
    elapsed_seconds: float
    gpu_hours: float
    hardware_key: str
    precision_used: str
    param_count: int
    checkpoint_dir: str


def compute_dr_grpo_advantages(rewards: torch.Tensor) -> torch.Tensor:
    """Compute unscaled group-relative advantages `A_i = r_i - mean(r)` along group dim."""
    group_mean = rewards.mean(dim=-1, keepdim=True)
    return rewards - group_mean


def compute_dr_grpo_loss(
    *,
    policy_logps: torch.Tensor,
    old_logps: torch.Tensor,
    ref_logps: torch.Tensor | None,
    advantages: torch.Tensor,
    completion_mask: torch.Tensor,
    max_completion_len: int,
    clip_eps: float = 0.2,
    kl_beta: float = 0.02,
    total_group_seqs: int | None = None,
) -> tuple[torch.Tensor, float]:
    """Compute unbiased Dr. GRPO token-level clipped policy gradient + optional KL loss."""
    log_ratio = policy_logps - old_logps
    ratio = torch.exp(torch.clamp(log_ratio, min=-20.0, max=20.0))
    adv = advantages.unsqueeze(-1)
    unclipped = ratio * adv
    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
    pg_obj = torch.minimum(unclipped, clipped)

    mean_kl_val = 0.0
    if ref_logps is not None and kl_beta > 0.0:
        kl_diff = torch.clamp(ref_logps - policy_logps, min=-20.0, max=20.0)
        per_tok_kl = torch.exp(kl_diff) - kl_diff - 1.0
        pg_obj = pg_obj - kl_beta * per_tok_kl
        denom_mask = completion_mask.sum().clamp(min=1.0)
        mean_kl_val = float(((per_tok_kl * completion_mask).sum() / denom_mask).item())

    n_seqs = total_group_seqs if total_group_seqs is not None else max(1, policy_logps.size(0))
    constant_normalizer = float(n_seqs * max(1, max_completion_len))
    loss = -(pg_obj * completion_mask).sum() / constant_normalizer
    return loss, mean_kl_val


def _sequence_token_logps(
    model: torch.nn.Module,
    full_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_len: int,
    amp_dtype: torch.dtype,
) -> torch.Tensor:
    """Compute per-token log-probabilities for completion tokens `(N, T_comp)` via logits_to_keep."""
    comp_len = full_ids.size(1) - prompt_len
    with torch.autocast(
        device_type=full_ids.device.type,
        dtype=amp_dtype,
        enabled=amp_dtype != torch.float32 and full_ids.device.type == "cuda",
    ):
        logits = model(
            input_ids=full_ids,
            attention_mask=attention_mask,
            use_cache=False,
            logits_to_keep=comp_len + 1,
        ).logits
    comp_logits = logits[:, :-1, :].float()
    comp_targets = full_ids[:, prompt_len:]
    log_probs = F.log_softmax(comp_logits, dim=-1)
    return torch.gather(log_probs, dim=-1, index=comp_targets.unsqueeze(-1)).squeeze(-1)


def run_dr_grpo(
    cfg: DrGRPOConfig,
    train_cases: Sequence[BenchmarkCase],
    *,
    stage_label: str = "dr_grpo",
) -> DrGRPOResult:
    """Train Qwen3-0.6B with hand-written Dr. GRPO on ExtractionEnv rewards."""
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
        torch.set_float32_matmul_precision("high")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype, use_scaler, prec_label = resolve_precision(cfg.precision, device)
    hw_key = detect_hardware_key()
    model_dtype = amp_dtype if device.type == "cuda" and not use_scaler else torch.float32

    policy, tokenizer, param_count = load_qwen3_base(
        cfg.sft_checkpoint_dir,
        revision=None,
        dtype=model_dtype,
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
        policy = get_peft_model(policy, lora_cfg)
        if cfg.gradient_checkpointing and hasattr(policy, "enable_input_require_grads"):
            policy.enable_input_require_grads()

    if cfg.gradient_checkpointing and hasattr(policy, "gradient_checkpointing_enable"):
        policy.gradient_checkpointing_enable()

    ref_model = None
    if cfg.kl_beta > 0.0 and not isinstance(policy, PeftModel):
        ref_model, _, _ = load_qwen3_base(
            cfg.sft_checkpoint_dir,
            revision=None,
            dtype=model_dtype,
            device=device,
        )
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

    env = ExtractionEnv(list(train_cases))
    optimizer = torch.optim.AdamW(
        [p for p in policy.parameters() if p.requires_grad],
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        fused=(device.type == "cuda"),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    pad_id = int(tokenizer.pad_token_id)
    eos_id = int(tokenizer.eos_token_id)

    reward_history: list[float] = []
    valid_history: list[float] = []
    rollout_tokens = 0
    gradient_tokens = 0
    step_logs: list[dict[str, float | int]] = []

    t_start = time.perf_counter()
    cases_pool = list(train_cases)

    for step in range(cfg.max_steps):
        batch_cases = [
            cases_pool[(step * cfg.prompts_per_step + i) % len(cases_pool)]
            for i in range(cfg.prompts_per_step)
        ]
        prompts = [
            format_extraction_prompt(c, tokenizer, enable_thinking=False) for c in batch_cases
        ]
        tokenizer.padding_side = "left"
        enc = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=cfg.max_prompt_len,
        )
        prompt_ids = enc["input_ids"].to(device)
        prompt_mask = enc["attention_mask"].to(device)
        prompt_len = int(prompt_ids.size(1))

        # 1. Sample G rollouts per prompt with KV cache enabled.
        policy.eval()
        if hasattr(policy.config, "use_cache"):
            policy.config.use_cache = True
        with torch.no_grad():
            seq_out = policy.generate(
                input_ids=prompt_ids,
                attention_mask=prompt_mask,
                max_new_tokens=cfg.max_completion_len,
                do_sample=True,
                temperature=cfg.temperature,
                top_p=cfg.top_p,
                num_return_sequences=cfg.group_size,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
                use_cache=True,
            )

        comp_ids = seq_out[:, prompt_len:]
        if comp_ids.size(1) == 0:
            continue

        is_eos = comp_ids == eos_id
        first_eos = torch.where(
            is_eos.any(dim=1),
            is_eos.int().argmax(dim=1),
            torch.full((comp_ids.size(0),), comp_ids.size(1) - 1, device=device, dtype=torch.long),
        )
        pos_idx = torch.arange(comp_ids.size(1), device=device).unsqueeze(0)
        comp_mask = (pos_idx <= first_eos.unsqueeze(1)).to(dtype=torch.float32)
        comp_mask = comp_mask * (comp_ids != pad_id).to(dtype=torch.float32)

        expanded_prompt_mask = prompt_mask.repeat_interleave(cfg.group_size, dim=0)
        full_attn = torch.cat((expanded_prompt_mask, comp_mask.long()), dim=1)

        # 2. Score rollouts deterministically with ExtractionEnv.
        rewards_list: list[float] = []
        valid_flags: list[float] = []
        for idx in range(seq_out.size(0)):
            case_idx = idx // cfg.group_size
            valid_len = int(comp_mask[idx].sum().item())
            text = tokenizer.decode(comp_ids[idx, :valid_len], skip_special_tokens=True)
            step_res = env.score(batch_cases[case_idx], text)
            rewards_list.append(step_res.reward)
            valid_flags.append(1.0 if step_res.schema_valid else 0.0)

        rollout_tokens += int(comp_mask.sum().item())
        gradient_tokens += int(full_attn.sum().item())

        rewards_t = torch.tensor(rewards_list, dtype=torch.float32, device=device).view(
            len(batch_cases), cfg.group_size
        )
        advantages = compute_dr_grpo_advantages(rewards_t).view(-1)

        # 3. Compute old and reference token log-probabilities in micro-batches.
        total_n = int(seq_out.size(0))
        mb = max(1, cfg.micro_batch_size)
        old_chunks: list[torch.Tensor] = []
        ref_chunks: list[torch.Tensor] = []
        with torch.no_grad():
            for s_idx in range(0, total_n, mb):
                e_idx = min(total_n, s_idx + mb)
                old_chunks.append(
                    _sequence_token_logps(
                        policy, seq_out[s_idx:e_idx], full_attn[s_idx:e_idx], prompt_len, amp_dtype
                    )
                )
                if cfg.kl_beta > 0.0:
                    if isinstance(policy, PeftModel):
                        with policy.disable_adapter():
                            ref_chunks.append(
                                _sequence_token_logps(
                                    policy,
                                    seq_out[s_idx:e_idx],
                                    full_attn[s_idx:e_idx],
                                    prompt_len,
                                    amp_dtype,
                                )
                            )
                    elif ref_model is not None:
                        ref_chunks.append(
                            _sequence_token_logps(
                                ref_model,
                                seq_out[s_idx:e_idx],
                                full_attn[s_idx:e_idx],
                                prompt_len,
                                amp_dtype,
                            )
                        )
        old_logps = torch.cat(old_chunks, dim=0)
        ref_logps = torch.cat(ref_chunks, dim=0) if ref_chunks else None

        # 4. Accumulate unbiased Dr. GRPO micro-batch gradients.
        policy.train()
        if hasattr(policy.config, "use_cache"):
            policy.config.use_cache = False
        optimizer.zero_grad(set_to_none=True)

        total_loss_val = 0.0
        mean_kl_accum = 0.0
        mb_count = 0
        for s_idx in range(0, total_n, mb):
            e_idx = min(total_n, s_idx + mb)
            pol_lp = _sequence_token_logps(
                policy, seq_out[s_idx:e_idx], full_attn[s_idx:e_idx], prompt_len, amp_dtype
            )
            mb_loss, mb_kl = compute_dr_grpo_loss(
                policy_logps=pol_lp,
                old_logps=old_logps[s_idx:e_idx],
                ref_logps=ref_logps[s_idx:e_idx] if ref_logps is not None else None,
                advantages=advantages[s_idx:e_idx],
                completion_mask=comp_mask[s_idx:e_idx],
                max_completion_len=cfg.max_completion_len,
                clip_eps=cfg.clip_eps,
                kl_beta=cfg.kl_beta,
                total_group_seqs=total_n,
            )
            total_loss_val += float(mb_loss.item())
            mean_kl_accum += mb_kl
            mb_count += 1
            if use_scaler:
                scaler.scale(mb_loss).backward()
            else:
                mb_loss.backward()

        if use_scaler:
            scaler.unscale_(optimizer)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.grad_clip).item())
        if math.isfinite(total_loss_val) and math.isfinite(grad_norm):
            if use_scaler:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
        else:
            if use_scaler:
                scaler.update()
            optimizer.zero_grad(set_to_none=True)

        mean_r = float(rewards_t.mean().item())
        valid_r = float(np.mean(valid_flags))
        reward_history.append(mean_r)
        valid_history.append(valid_r)
        step_logs.append(
            {
                "step": step + 1,
                "mean_reward": round(mean_r, 4),
                "schema_validity": round(valid_r, 4),
                "loss": round(total_loss_val, 6),
                "mean_kl": round(mean_kl_accum / max(1, mb_count), 6),
                "mean_completion_tokens": round(float(comp_mask.sum(dim=1).mean().item()), 1),
            }
        )
        print(
            f"[DR.GRPO s={cfg.seed}] step {step + 1}/{cfg.max_steps} "
            f"reward={mean_r:.3f} valid={valid_r:.2f} loss={total_loss_val:.4f}",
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
    if isinstance(policy, PeftModel):
        merged = policy.merge_and_unload()
        merged.save_pretrained(ckpt_dir, safe_serialization=True)
        del merged
    else:
        policy.save_pretrained(ckpt_dir, safe_serialization=True)
    tokenizer.save_pretrained(ckpt_dir)

    head_window = max(1, len(reward_history) // 4)
    r_start = float(np.mean(reward_history[:head_window])) if reward_history else 0.0
    r_end = float(np.mean(reward_history[-head_window:])) if reward_history else 0.0
    v_end = float(np.mean(valid_history[-head_window:])) if valid_history else 0.0

    mlflow.set_tracking_uri(cfg.mlflow_uri)
    mlflow.set_experiment(f"scratchlm-{stage_label}")
    with mlflow.start_run(run_name=f"dr-grpo-s{cfg.seed}"):
        mlflow.log_params(
            {
                "seed": cfg.seed,
                "group_size": cfg.group_size,
                "kl_beta": cfg.kl_beta,
                "clip_eps": cfg.clip_eps,
                "use_lora": cfg.use_lora,
                "param_count": param_count,
                "precision": prec_label,
                "hardware": hw_key,
            }
        )
        mlflow.log_metrics(
            {
                "mean_reward_start": r_start,
                "mean_reward_end": r_end,
                "schema_validity_end": v_end,
                "rollout_tokens": rollout_tokens,
                "gradient_tokens": gradient_tokens,
                "gpu_hours": gpu_hours,
                "peak_vram_gb": peak_vram_gb,
            }
        )

    result = DrGRPOResult(
        seed=cfg.seed,
        steps=len(step_logs),
        rollout_tokens=rollout_tokens,
        gradient_tokens=gradient_tokens,
        mean_reward_start=round(r_start, 4),
        mean_reward_end=round(r_end, 4),
        schema_validity_rate_end=round(v_end, 4),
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
                "step_logs": step_logs,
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
            run_id=f"dr-grpo-s{cfg.seed}",
            stage=stage_label,
            arm="sft_plus_dr_grpo",
            seed=cfg.seed,
            hardware_key=hw_key,
            measurement_kind="measured",
            gpu_hours=gpu_hours,
            tokens_processed=rollout_tokens + gradient_tokens,
            notes=f"r_start={r_start:.3f}; r_end={r_end:.3f}; lora={cfg.use_lora}",
            ledger_path=cfg.ledger_path,
        )

    del policy, ref_model, optimizer
    import gc

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result
