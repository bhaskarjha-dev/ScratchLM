# ScratchLM Architecture

## 1. System Overview

```mermaid
flowchart LR
    CORP["FineWeb-Edu / TinyStories\nSHA-256 Hash Split"] --> BPE["Clean-Room Byte BPE\n(zero tiktoken)"]
    BPE --> SH["uint16 Token Shards\n+ memmap Batcher"]
    SH --> LM["ScratchLM 12L Decoder\nRoPE + RMSNorm + GQA + ReLU2/SwiGLU + KVCache"]
    LM --> REF["nanochat 12L Reference\nBPB Parity + Planted-Bug CI"]
    LM --> DIST["wrap_model(ddp | fsdp2)\n+ DCP + Phase Profiler"]
    ENV["ExtractionEnv (reset, step, score)\nAnti-Gaming Suite"] --> GRPO["Raw PyTorch Dr. GRPO\nQwen3-0.6B (thinking OFF)"]
    SFT["Raw PyTorch SFT"] --> GRPO
    SFT --> CTRL["Same-Compute SFT Control"]
    GRPO --> EVAL["Holdout C2 Inspect AI Bridge\n10k Bootstrap + McNemar"]
    CTRL --> EVAL
    EVAL --> EV["C8 evidence.json + Plots"]
```

## 2. Module Responsibilities

- `src/scratchlm/tokenizer/bpe.py`: Byte-level regex pre-splitter and indexed priority-queue BPE trainer/encoder with deterministic JSON serialization and UTF-8 byte length LUTs (`zero tiktoken`).
- `src/scratchlm/data/`: Deterministic SHA-256 document hash splitter (`tokenizer` / `train` / `val`) and `uint16` shard reader/writer.
- `src/scratchlm/model/`: `LMConfig` (`nanochat 12L`: `n_layer=12`, `n_embd=768`, `n_head=6`, `n_kv_head=2`, `head_dim=128`, `softcap=15.0`), `RMSNorm`, `RotaryEmbedding`, GQA `CausalSelfAttention` with `KVCache`, `ReLU2MLP` / `SwiGLUMLP`, sampling loop, `NanochatReferenceLM` parity harness, and 6-fault `planted_bugs.py`.
- `src/scratchlm/train/`: Raw PyTorch pre-training loop (`bf16` on Ada SM 8.9 / `fp16 + GradScaler` on Turing SM 7.5), exact `bits per byte` evaluator, MLflow SQLite logger, CSV debug guards, and prediction-gated 3-seed ablation runner.
- `src/scratchlm/distributed/`: `wrap_model("none" | "ddp" | "fsdp2")`, `DCP` sharded save/load, step-phase timing profiler, `nvidia-smi topo -m` parser, and NCCL flight-recorder hang drill.
- `src/scratchlm/rl_env/`: Standalone regulatory circular extraction RL environment `(reset, step, score)`, family-disjoint splits, and 8 automated reward-gaming blocker tests.
- `src/scratchlm/posttrain/`: Pure PyTorch `SFT`, unbiased `Dr. GRPO`, and compute-matched `SFT` control on `Qwen/Qwen3-0.6B` (`< 1B`, `enable_thinking=False`, zero `HF Trainer` / `TRL`).
- `src/scratchlm/eval/`: `Inspect AI` C2 evaluation bridge, 10,000-resample paired bootstrap CIs, exact McNemar p-values, C8 `evidence.json` builder, matplotlib figure generators, and CI integrity/hygiene gates.
