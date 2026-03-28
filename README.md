# ScratchLM

From-scratch PyTorch language model covering clean-room byte-level BPE tokenization, a 12-layer modern decoder (`RoPE`, `RMSNorm`, `GQA`, `QK-norm`, `KVCache`, sampling loop) matched to `nanochat` on validation bits per byte (`bpb`), single-feature removal ablations across 3 seeds, `DDP` and `FSDP2` distributed training, a regulatory extraction RL environment with anti-gaming tests, and raw PyTorch `SFT` plus `Dr. GRPO` post-training on `Qwen3-0.6B`.

## Evidence Summary

_Populated deterministically by `make evidence` from committed `results/` artifacts and `cost/ledger.csv`._

| Claim | Metric | Value [95% CI] | n | Type | Command | Date | Commit | Model / Hardware |
|---|---|---|---|---|---|---|---|---|
| ScratchLM 12L matches nanochat 12L reference on validation bits per byte | val_bpb_delta (ScratchLM - ref) | -0.0000 (ScratchLM 2.0682 vs ref 2.0682) [-0.0001, 0.0000] | 3 | measured (0.2202h) | `make run-pretrain && make evidence` | 2026-11-28 | `6b77a0c420c7` | rtx_3500_ada_12gb |
| 3-seed single-feature removal ablations with prior committed predictions | delta_val_bpb vs baseline | no_rope: +0.0203; layernorm: -0.0018; mha: +0.0041 | 3 | measured (0.3204h) | `make run-ablation && make evidence` | 2026-11-28 | `6b77a0c420c7` | rtx_3500_ada_12gb |
| Qwen3-0.6B SFT + Dr. GRPO vs Base, SFT, and same-compute SFT control | heldout_exact_match_accuracy | base=0.000; sft=0.350; sft_same_compute_control=0.390; sft_plus_grpo=0.283 [0.2067, 0.3633] | 100 | measured (0.9487h) | `make eval && make evidence` | 2026-11-28 | `6b77a0c420c7` | Qwen/Qwen3-0.6B on rtx_3500_ada_12gb |
| Cumulative logged GPU-hours across local 12 GB Ada and free notebooks (0 INR cash spend) | total_gpu_hours / list_cost_inr | 1.7539 h (list eq. INR 67.88, cash INR 0.0) | 3 | measured (1.7539h) | `make evidence` | 2026-11-28 | `6b77a0c420c7` | rtx_3500_ada_12gb + free_notebooks |

## Quick Start

```bash
uv sync --all-groups
uv run python -m scratchlm.tasks check
uv run python -m scratchlm.tasks demo
```

On Linux, macOS, or WSL, standard `make` targets are also available (`make setup`, `make check`, `make test`, `make demo`, `make data`, `make run-pretrain`, `make run-ablation`, `make run-scale`, `make run-sft`, `make run-grpo`, `make run-sft-control`, `make eval`, `make evidence`).

## Non-Claims

- Part 1 evaluates `bits per byte` parity against `nanochat`'s 12-layer configuration on matched shards and controlled single-feature ablations, not frontier-scale pre-training.
- Multi-node or >2-GPU scaling figures appear only as explicitly labelled `modelled` projections; measured scaling numbers come from 2-GPU runs.
- Post-training evaluates `Qwen3-0.6B` (`< 1B` params, thinking mode disabled) strictly on the held-out regulatory circular extraction task against `Base`, `SFT`, and a same-compute `SFT` control.
- Intentional stress and NCCL hang drills in `docs/debug-log.md` are explicitly tagged `induced`.

## Documentation

- [Technical Report](docs/report.md)
- [Architecture Overview](docs/architecture.md)
- [Pre-Registered Ablations](docs/ablations.md)
- [Distributed Scaling Analysis](docs/scaling.md)
- [Debug & Anomaly Log](docs/debug-log.md)
- [Reward-Gaming Defenses](docs/reward-gaming.md)
- [Engineering Process](docs/PROCESS.md)
- [Architecture Decision Records](docs/adr/)
