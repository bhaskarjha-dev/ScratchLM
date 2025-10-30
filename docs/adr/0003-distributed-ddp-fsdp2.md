# ADR-0003: Unified DDP and FSDP2 (`fully_shard`) Parallelism Seam

- **Status:** Accepted
- **Date:** 2026-11-28

## Context

Distributed scaling experiments must run reliably both in 2-rank CPU `gloo` CI tests and on 2-GPU Linux `nccl` environments (`Kaggle 2x T4`, SM 7.5), measuring real step-phase breakdowns for `DDP` alongside one `FSDP2` run of the identical 12-layer model.

## Decisions

1. **Single wrapper seam (`wrap_model`):** `src/scratchlm/distributed/wrap.py` exposes `strategy="none" | "ddp" | "fsdp2"` using PyTorch `2.15` `DistributedDataParallel` and `torch.distributed.fsdp.fully_shard` over `DeviceMesh`.
2. **Block-wise `fully_shard`:** Apply `fully_shard` to each `TransformerBlock` before wrapping the root `ScratchLM` module, enabling per-layer all-gather/reduce-scatter overlap.
3. **Reshardable DCP checkpointing:** Use `torch.distributed.checkpoint` (`get_model_state_dict` / `set_model_state_dict`) so 2-rank `FSDP2` or `DDP` checkpoints reload cleanly on single-rank evaluation hosts.
4. **SM-aware precision:** Use `fp16` `MixedPrecisionPolicy` (FSDP2) / `fp16 + GradScaler` (DDP) on Turing `T4` GPUs (`sm_75`) because native `bf16` tensor cores require Ampere (`sm_80`) or Ada (`sm_89`).
