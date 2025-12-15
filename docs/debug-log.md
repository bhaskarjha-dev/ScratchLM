# Training & Distributed Debug Log

All anomalies below are backed by step and incident telemetry CSVs exported by `TrainingGuards` (`src/scratchlm/train/guards.py`) and the NCCL flight-recorder hang drill (`src/scratchlm/distributed/hang_drill.py`). Every row explicitly distinguishes `measured` production anomalies from `induced` fault drills.

## Incident Registry

| # | Incident Class | Origin | Root Cause | Telemetry / Threshold Triggered | Action / Fix Taken | Source Evidence |
|---|---|---|---|---|---|---|
| 1 | `throughput_bottleneck` | `measured` | Periodic host-side GC / evaluation synchronization stalls every 6th step during `Nanochat` 12L `FineWeb-Edu` pre-training (`seed=42`) | Steps `28, 34, 40, ..., 236`: throughput dipped from `14,500-16,100 tok/s` EMA baseline to `1,556.04-2,218.34 tok/s` (below `0.65x` EMA threshold `12,818.96-16,163.35 tok/s`) | Flagged dataloader/host sync stall in step telemetry; `baseline_seed2026` also captured a `6.66 tok/s` OS scheduling pause at step `53` | [`scratchlm_12l_seed42_incidents.csv`](../results/bpb-match/2026-11-28-6b77a0c4/scratch_s42/debug/scratchlm_12l_seed42_incidents.csv), [`baseline_seed2026_incidents.csv`](../results/ablations/2026-11-28-6b77a0c4/baseline/seed_2026/debug/baseline_seed2026_incidents.csv) |
| 2 | `loss_spike` | `induced` | Step `26` unclipped learning-rate shock (`5e-3` bumped to `0.25`) plus distribution shift in `scripts/run_debug_drills.py` after structured-sequence warmup (`loss=0.011796` at step `25`) | Step `26`: `step_loss=7.892155` exceeded `2.5x` EMA threshold `1.676251`; Step `27`: `step_loss=10.0595` vs `3.481665` | Clipped gradient norms (`max_norm=1.0`), recorded spike window in CSV telemetry, restored LR to `5e-4` on step `27` | [`drills_incidents.csv`](../results/debug/drills/drills_incidents.csv), [`drills_steps.csv`](../results/debug/drills/drills_steps.csv) |
| 3 | `nan_inf` | `induced` | Simulated `fp16` exponent overflow producing `NaN` loss and `Inf` gradient norm at step `29` of `scripts/run_debug_drills.py` | Step `29`: `loss_or_grad_norm=nan` against finite check (`threshold=1000000.0`) | Skipped optimizer step cleanly, zeroed gradients without corrupting model weights, recorded resolved incident | [`drills_incidents.csv`](../results/debug/drills/drills_incidents.csv), [`drills_summary.json`](../results/debug/drills/drills_summary.json) |
| 4 | `nccl_hang` | `induced` | Controlled collective skew drill executed via `scratchlm.tasks run-scale` with PyTorch flight-recorder tracing enabled | Step `1`: `collective_wait_seconds=0.25` at `0.25` threshold with `TORCH_NCCL_TRACE_BUFFER_SIZE=1048576` and `TORCH_NCCL_DUMP_ON_TIMEOUT=1` | Captured flight-recorder configuration (`results/debug/hang_drill/flight_recorder`) and clean collective timeout abort metadata (`resolved=true`) | [`hang_drill.json`](../results/debug/hang_drill/hang_drill.json), [`hang_drill_incidents.csv`](../results/debug/hang_drill/hang_drill_incidents.csv) |

## Reproducing Drills

```bash
uv run --no-sync python scripts/run_debug_drills.py
uv run --no-sync python -m scratchlm.tasks run-scale
```
