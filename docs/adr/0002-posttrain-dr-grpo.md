# ADR-0002: Hand-Written Raw PyTorch SFT, Dr. GRPO, and Same-Compute Control

- **Status:** Accepted
- **Date:** 2026-11-28

## Context

Post-training evaluates whether verifiable-reward reinforcement learning (`Dr. GRPO`) on `Qwen/Qwen3-0.6B` (`< 1B` parameters, thinking mode disabled) outperforms supervised fine-tuning (`SFT`) and a compute-matched `SFT` control on regulatory circular extraction (`Bakeoff` task schema).

## Decisions

1. **Zero `HF Trainer` and zero `TRL` runtime dependency:** Implement both `SFT` (`src/scratchlm/posttrain/sft.py`) and `Dr. GRPO` (`src/scratchlm/posttrain/dr_grpo.py`) directly in PyTorch over `transformers` model weights and tokenizers.
2. **Unbiased Dr. GRPO objective (`arXiv:2503.20783`):**
   - Omit per-group standard-deviation normalization from the advantage (`A_i = r_i - mean(r_1..r_G)`) to avoid overweighting low-variance prompts.
   - Normalize token-level clipped policy-gradient loss by constant `G * max_completion_len` instead of per-sequence `1 / |o_i|` to remove verbosity bias on incorrect rollouts.
   - Compute unbiased non-negative KL regularization (`exp(log_ref - log_pi) - (log_ref - log_pi) - 1`) against the frozen `SFT` reference model.
3. **Thinking mode disabled (`enable_thinking=False`):** Passed explicitly to `tokenizer.apply_chat_template` across `Base`, `SFT`, `Dr. GRPO`, and `SFT-control` so token budgets measure extraction rather than `<think>` chain-of-thought length.
4. **12 GB Ada VRAM optimization (`logits_to_keep` + LoRA adapter-disabled reference):** Initial Stage-1 spike S4 showed that full-sequence `(8, 768, 151936)` float32 logits plus full-parameter AdamW states and a duplicate reference copy reached `11.85 GB` on a `12 GB` RTX 3500 Ada GPU. Passing `logits_to_keep = comp_len + 1`, micro-batching rollout gradients (`micro_batch_size=2`), and training `r=16` LoRA adapters (using `disable_adapter()` for frozen `pi_ref` KL and merging via `merge_and_unload()` at checkpoint export) eliminates reference-model duplication and keeps peak VRAM comfortably below `4 GB`.
5. **Compute-matched SFT control:** Continue supervised LoRA updates from the merged `SFT` checkpoint under the exact `gpu_hours` and `gradient_tokens` consumed by each `Dr. GRPO` seed (`42`, `1337`, `2026`).
