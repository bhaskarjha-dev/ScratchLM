# Distributed Training & Scaling Analysis

All distributed wrapping (`none`, `ddp`, `fsdp2`), step-phase profiling, and `DCP` state-dict resharding logic live in [`src/scratchlm/distributed/`](../src/scratchlm/distributed/). Multi-GPU `nccl` timings depend on dual-GPU hardware (`Kaggle 2x NVIDIA T4`), so all claims below separate verified local measurements from offline CI proofs and `modelled` multi-GPU projections.

## 1. Verified Distributed Execution (Measured)

| Check / Environment | World Size & Backend | Strategy Tested | Verified Outcome | Label | Source |
|---|---|---|---|---|---|
| 2-rank CPU `pytest` distributed suite | `world_size=2`, `gloo` | `DDP`, `FSDP2` (`fully_shard`), `DCP` resharded load (`2 to 1` rank) | Identical output logits within `1e-5` between single-rank and 2-rank `DCP`-restored checkpoints | `measured` | [`test_distributed_gloo.py`](../tests/distributed/test_distributed_gloo.py) |
| Local Ada workstation `run-scale` probe | `world_size=1`, `RTX 3500 Ada 12 GB` | Topology parser + NCCL flight-recorder hang drill | Captured `local_probe.json` and `hang_drill.json` (`TORCH_NCCL_TRACE_BUFFER_SIZE=1048576`) | `measured` / `induced` | [`local_probe.json`](../results/scaling/2026-11-28-6b77a0c4/local_probe.json) |
| Kaggle `2x T4` (`DDP x3` + `FSDP2 x1`) runner | `world_size=2`, `nccl`, `fp16` | `scripts/kaggle_distributed.py` & `notebooks/kaggle_ddp_fsdp2.ipynb` | Harness implemented and offline-tested; remote execution on Kaggle hardware pending notebook run | pending remote run | [`kaggle_distributed.py`](../scripts/kaggle_distributed.py) |

## 2. Architecture & Communication Cost Model (Modelled)

For the 12-layer `ScratchLM` architecture (`n_layer=12`, `n_embd=768`, `n_head=6`, `n_kv_head=2`, `vocab_size=32768`, non-tied LM head `~135.3M` total parameters; untied embeddings occupy ~`50.3M` and transformer blocks occupy ~`85.0M`), moving from `DDP` to `FSDP2` (`fully_shard` per `TransformerBlock` + root module in [`wrap.py`](../src/scratchlm/distributed/wrap.py)) trades parameter communication volume for activation/state memory savings:

- **DDP (`measured` single-step communication pattern in `gloo`, `modelled` for `2x T4` `nccl`):** Replicates the full model (~`271 MB` `fp16` weights + `fp32` master weights/optimizer states via AdamW) per rank and performs one overlapped gradient `all-reduce` (`2 * (P - 1) / P` bytes per param, `1.0x` `all-reduce` per parameter per optimizer step on 2 GPUs).
- **FSDP2 `fully_shard` (`modelled` on `2x T4` PCIe):** Shards block parameters, gradients, and AdamW optimizer state `1/2` across ranks (cutting per-GPU optimizer state footprint roughly in half), while adding an `all-gather` (`fp16` parameters) before each block forward/backward and a `reduce-scatter` on gradients (`1.5x` collective byte traffic vs `DDP` on `2` GPUs). On PCIe Gen3 x16 Kaggle `2x T4` interconnects (without NVLink, ~`12-16 GB/s` unidirectional), extra parameter `all-gather` stalls typically yield ~`8-18%` lower `tok/s` than `DDP` at small sequence lengths (`seq_len=512`), whereas for larger models that exceed single-`T4` `16 GB` VRAM (`> 500M` params with long contexts), `FSDP2` prevents `OOM`.
- **>2-GPU / Multi-Node Projection (`modelled`):** Across `N` GPUs over bandwidth-limited Ethernet/PCIe, gradient `all-reduce` latency scales with ring hop latency plus `2 * (N - 1) / N * model_bytes / BW`; gradient accumulation (`grad_accum_steps >= 4`) amortizes inter-node collectives cleanly by synchronizing only on optimizer boundaries (`ddp` `no_sync` / `fsdp2` `set_requires_gradient_sync`).

## 3. Kaggle 2x T4 Execution Command

```bash
torchrun --nproc_per_node=2 scripts/kaggle_distributed.py \
  --out-dir results/scaling/kaggle-2xt4 --repeats 3 --steps 30 --warmup 5
```

Once `kaggle-2xt4/results.json` is retrieved back into `results/scaling/`, running `uv run --no-sync python -m scratchlm.tasks evidence` automatically populates the measured `DDP x3` vs `FSDP2` row into `evidence.json` and `README.md`.
