# ADR-0001: Architecture, Clean-Room Core, and Raw PyTorch Post-Training

- **Status:** Accepted
- **Date:** 2026-11-28

## Context

ScratchLM builds three linked technical studies under strict reproducibility, zero-budget (`RTX 3500 Ada 12 GB` local + `Kaggle 2x T4` free tier), and standalone execution rules:
1. A clean-room byte-level BPE tokenizer and modern decoder language model matching a `nanochat` 12-layer configuration on validation bits per byte (`bpb`), plus 3-seed single-feature removal ablations.
2. Multi-GPU distributed training comparing `DDP` phase breakdowns alongside an `FSDP2` (`fully_shard`) run of the exact same model.
3. Supervised fine-tuning (`SFT`) and `Dr. GRPO` (`arXiv:2503.20783`) on `Qwen/Qwen3-0.6B` (`< 1B` params, thinking mode disabled) in a standalone regulatory circular extraction RL environment (`reset`, `step`, `score`), benchmarked against `Base`, `SFT`, and a same-compute `SFT` control.

## Decisions

1. **Zero external tokenizer runtime dependency:** Implement a clean-room byte-level regex pre-splitter and indexed priority-queue BPE trainer/encoder in pure Python (`regex` package only; zero `tiktoken` dependency).
2. **Raw PyTorch training loops (`zero HF Trainer`, `zero TRL`, `zero vLLM`):** Both pre-training and `Qwen3-0.6B` post-training (`SFT`, `Dr. GRPO`, and same-compute `SFT` control) execute directly in PyTorch. Dr. GRPO removes per-response `1 / |o_i|` length normalization and per-group `std` advantage scaling to prevent verbosity bias and question-difficulty bias.
3. **Dual precision strategy by SM architecture:** Use native `bf16` autocast on `RTX 3500 Ada 12 GB` (SM 8.9) and `fp16 + GradScaler` (`MixedPrecisionPolicy(param_dtype=fp16, reduce_dtype=fp16)`) on `T4` (SM 7.5). Never mix `T4 fp16` measurements into `Ada bf16` comparisons.
4. **Dual pre-training dataset pipeline:** Support `HuggingFaceFW/fineweb-edu` (`sample-10BT` pinned streaming slice) as the primary `nanochat 12L` `bpb` parity and ablation corpus, `roneneldan/TinyStories` for rapid Stage 1 empirical spikes, and offline deterministic synthetic fixtures for CI (`< 5 min`).
5. **Cross-platform task runner:** Every `Makefile` target delegates to `uv run --no-sync python -m scratchlm.tasks`, guaranteeing identical execution across Windows, WSL, and Linux CI.

## Consequences

- Every training equation (RoPE, RMSNorm, GQA, KV cache, cross-entropy shift, Dr. GRPO token-level objective) is directly inspectable and testable via planted-bug and property tests.
- All standalone schemas (`C2`, `C8`, `rl_env`, `ExtractionOutput`) live under `contracts/`, eliminating runtime dependencies on external repositories.
