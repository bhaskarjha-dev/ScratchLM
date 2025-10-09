# ScratchLM

From-scratch PyTorch language model covering clean-room byte-level BPE tokenization, a 12-layer modern decoder (`RoPE`, `RMSNorm`, `GQA`, `QK-norm`, `KVCache`, sampling loop) matched to `nanochat` on validation bits per byte (`bpb`), and single-feature removal ablations.

## Quick Start

```bash
uv sync --all-groups
uv run python -m scratchlm.tasks check
uv run python -m scratchlm.tasks demo
```
