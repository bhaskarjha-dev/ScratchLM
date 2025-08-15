# ScratchLM

From-scratch PyTorch language model: clean-room byte-level BPE, modern 12-layer decoder (`RoPE`, `RMSNorm`, `GQA`, `QK-norm`, `KVCache`), distributed `DDP` / `FSDP2` scaling, and post-training.

## Quick Start

```bash
uv sync --all-groups
uv run python -m scratchlm.tasks test
```
