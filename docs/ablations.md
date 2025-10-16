# Single-Feature Removal Ablations (Pre-Registered Predictions)

> **Pre-Registration Rule:** Qualitative and quantitative predictions in Section 1 are committed to git **before** executing any ablation seed (`42`, `1337`, `2026`). Automated checks in `src/scratchlm/train/ablation.py` verify that the git commit touching `docs/ablations.md` precedes `results/ablations/*/ablation_summary.json`.

## 1. Written Predictions (Committed Prior to Execution)

Baseline configuration: `nanochat 12L` (`n_layer=12`, `n_embd=768`, `n_head=6`, `n_kv_head=2`, `head_dim=128`, `use_rope=True`, `norm_type="rmsnorm"`, `qk_norm=True`, `mlp_type="relu2"`, `softcap=15.0`). Each ablation arm removes or replaces **exactly one** architectural feature while holding seed, optimizer, LR schedule, batch size, and token budget constant across 3 seeds (`42`, `1337`, `2026`).

| Arm | Single Change vs Baseline | Qualitative Prediction | Expected `delta_bpb` (`arm - baseline`) |
|---|---|---|---|
| `baseline` | Full model (`RoPE`, `RMSNorm`, `GQA 6Q/2KV`) | Reference validation `bpb` baseline on matched shards | `0.000` (reference) |
| `no_rope` | `use_rope=False` (removes rotary positional encoding) | Largest degradation: without relative or absolute position injection, attention becomes permutation-equivariant up to causal masking, impairing token-order prediction and syntax tracking | `+0.10` to `+0.60 bpb` worse (higher `val_bpb`) |
| `layernorm` | `norm_type="layernorm"` (replaces parameter-free `RMSNorm` with affine `LayerNorm`) | Small magnitude difference (within `+/- 0.03 bpb`), slightly lower throughput due to mean subtraction and extra affine parameters | `-0.02` to `+0.03 bpb` (near-parity quality, ~2-5% slower tok/s) |
| `mha` | `n_kv_head=6` (replaces `6Q/2KV` GQA with full `6Q/6KV` MHA) | Slightly lower or near-equal `val_bpb` (due to ~0.8M extra KV projection parameters per layer and higher KV expressivity) at higher KV-cache memory cost | `-0.03` to `+0.01 bpb` (slight quality gain or tie, higher KV memory) |

## 2. Measured Ablation Results

_Populated after running `make run-ablation` on `NVIDIA RTX 3500 Ada 12 GB`._

| Arm | Seeds | Mean `val_bpb` [95% CI] | `delta_bpb` vs Baseline [95% CI] | Mean `tok/s` | Prediction Verified |
|---|---|---|---|---|---|
| Pending execution | - | - | - | - | - |
