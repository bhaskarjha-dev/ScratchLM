# ScratchLM Technical Report

## 1. Executive Summary

ScratchLM implements an end-to-end language model training and post-training stack in raw PyTorch and pure Python, excluding `tiktoken`, `HF Trainer`, `TRL`, and `vLLM`:

1. **Pre-training BPB parity (`FineWeb-Edu`, 3 seeds):** `ScratchLM` 12L achieved `2.068209 val_bpb` vs `2.068245 val_bpb` for the `nanochat` 12L reference (`delta = -0.000036 bpb`, 95% CI `[-0.000084, +0.000011]`). Secondary `TinyStories` check reached `1.270970` vs `1.271022` (`delta = -0.000052`).
2. **Pre-committed feature ablations (3 seeds):** Prior written predictions at commit `6b77a0c` preceded execution (`1795872037 < 1795876138`). Removing `RoPE` degraded quality (`+0.02034 bpb`, 95% CI `[+0.01325, +0.02743]`) while `layernorm` (`-0.00178 bpb`, CI overlapping zero) and full `MHA` (`+0.00408 bpb`, CI overlapping zero) remained statistically tied at this 150-step budget.
3. **Post-training (`Qwen3-0.6B`, `n=100` held-out):** Raw PyTorch `SFT` + `Dr. GRPO` improved held-out exact match over `Base` by `+28.33 pp` (`0.2833` vs `0.0000`, `p=0.0000`) and improved schema validity (`0.3667` vs `0.3600` SFT), but underperformed both initial `SFT` (`0.3500` exact match, `-6.67 pp`, `p=0.0022`) and the compute-matched `SFT` control (`0.3900` exact match, `0.5951` F1, `-10.67 pp`, `p=0.0000`). At `16` short RL steps with `group_size=4` and `1` prompt/step, on-policy policy gradients added variance without matching extra cross-entropy supervision.
4. **Total measured compute:** `1.753927` GPU-hours on `NVIDIA RTX 3500 Ada 12 GB` (INR `67.88` list-equivalent counterfactual cost, INR `0.00` cash spend; [`cost/ledger.csv`](../cost/ledger.csv)).

## 2. Pre-Training: Clean-Room BPE & `nanochat` 12L Parity

Tokenization uses a clean-room regex + byte-level priority-queue BPE trainer (`src/scratchlm/tokenizer/bpe.py`) trained on deterministic SHA-256 `tokenizer` document splits, producing lossless `uint16` shards:

- **FineWeb-Edu (`sample-10BT` subset):** `vocab_size = 32,768`, `9,138,721` train tokens, `429,845` val tokens.
- **TinyStories:** `vocab_size = 6,363`, `1,788,186` train tokens, `101,199` val tokens.

Every forward/loss invariant is guarded by 6 deterministic planted-bug CI tests (`broken_rope`, `leaky_causal_mask`, `unshifted_targets`, `stale_kv_cache`, `bad_gqa_broadcast`, `broken_rmsnorm`) in [`tests/planted_bug/test_planted_bugs.py`](../tests/planted_bug/test_planted_bugs.py).

| Dataset Profile | Seeds | Steps / Token Budget per Arm | ScratchLM `val_bpb` (mean) | `nanochat` 12L Ref `val_bpb` (mean) | Delta `val_bpb` [95% CI] | GPU-Hours | Source |
|---|---|---|---|---|---|---|---|
| `fineweb_edu` | `42, 1337, 2026` | `240` (`983,040` tok/seed) | `2.068209` (`2.066572`, `2.068279`, `2.069775`) | `2.068245` (`2.066629`, `2.068312`, `2.069794`) | `-0.000036 [-0.000084, +0.000011]` | `0.220227` | [`results.json`](../results/bpb-match/2026-11-28-6b77a0c4/results.json) |
| `tinystories` | `42` | `160` (`655,360` tok) | `1.270970` | `1.271022` | `-0.000052` | `0.030141` | [`results.json`](../results/bpb-match-tinystories/2026-11-28-6b77a0c4/results.json) |

## 3. Single-Feature Removal Ablations

Pre-registered qualitative and quantitative predictions were committed to [`docs/ablations.md`](ablations.md) at commit `6b77a0c` (`prediction_commit_epoch=1795872037`) before executing the 4 arms across seeds `[42, 1337, 2026]` (`150` steps/seed, `614,400` tokens/seed; `run_epoch=1795876138`). [`ablation_bpb.png`](figures/ablation_bpb.png) summarizes per-arm 95% t-intervals.

![Single-Feature Removal Ablations](figures/ablation_bpb.png)

| Arm | Pre-Registered Prediction (`docs/ablations.md`) | Measured `val_bpb` [95% CI] | Measured `delta_bpb` [95% CI] | Mean `tok/s` | Outcome vs Prediction |
|---|---|---|---|---|---|
| `baseline` | `0.000` (reference `RoPE`, `RMSNorm`, `GQA 6Q/2KV`) | `2.160227 [2.139495, 2.180959]` | `0.000000` | `6678.06` (includes seed 2026 host stall) | Reference baseline |
| `no_rope` | Largest degradation (`+0.10` to `+0.60 bpb` at convergence) | `2.180567 [2.173480, 2.187654]` | `+0.020340 [+0.013253, +0.027427]` | `18315.43` | Directionally confirmed: largest statistically significant degradation across all arms (`95% CI > 0`); smaller magnitude due to short `150`-step horizon |
| `layernorm` | Near-parity quality (`-0.02` to `+0.03 bpb`) | `2.158446 [2.139851, 2.177041]` | `-0.001781 [-0.020376, +0.016814]` | `13386.04` | Confirmed: statistically indistinguishable from `RMSNorm` baseline (`95% CI` spans zero) |
| `mha` | Slight gain or tie (`-0.03` to `+0.01 bpb`) | `2.164307 [2.155416, 2.173198]` | `+0.004080 [-0.004811, +0.012971]` | `15200.02` | Confirmed: statistical tie at `150` steps (`95% CI` spans zero) with higher KV memory |

## 4. RL Environment & Qwen3-0.6B Post-Training (`SFT`, `Dr. GRPO`, `SFT Control`)

`ExtractionEnv` (`src/scratchlm/rl_env/`) enforces strict Pydantic JSON extraction for Indian financial regulatory circulars across family-disjoint splits (`smoke`: `30`, `train`: `120`, `dev`: `60`, `heldout`: `100`). All 8 reward-gaming exploits documented in [`docs/reward-gaming.md`](reward-gaming.md) are blocked in CI (`reward <= 0.0`).

Raw PyTorch post-training (`enable_thinking=False`, zero `TRL`, zero `HF Trainer`) evaluated `Qwen/Qwen3-0.6B` (`596,049,920` parameters, revision `c1899de289a04d12100db370d81485cdf75e47ca`) on the `100`-item held-out split via `Inspect AI` + `10,000`-resample paired bootstrap CIs and per-seed exact McNemar tests ([`results.json`](../results/posttrain/2026-11-28-6b77a0c4/results.json), [`posttrain_comparison.png`](figures/posttrain_comparison.png)):

![Qwen3-0.6B Post-Training Comparison](figures/posttrain_comparison.png)

| Arm | Seeds | Held-Out Exact Match [95% CI] | Obligation Record F1 [95% CI] | Schema Validity | Span Faithfulness |
|---|---|---|---|---|---|
| `base` | `42` | `0.0000 [0.0000, 0.0000]` | `0.0000 [0.0000, 0.0000]` | `0.0000` | `1.0000` |
| `sft` | `42` | `0.3500 [0.2600, 0.4400]` | `0.5517 [0.4400, 0.6486]` | `0.3600` | `1.0000` |
| `sft_same_compute_control` | `42, 1337, 2026` | `0.3900 [0.2967, 0.4867]` (`0.40, 0.39, 0.38`) | `0.5951 [0.4909, 0.6824]` (`0.6044, 0.5967, 0.5843`) | `0.4067` | `1.0000` |
| `sft_plus_grpo` | `42, 1337, 2026` | `0.2833 [0.2067, 0.3633]` (`0.24, 0.32, 0.29`) | `0.4993 [0.4023, 0.5837]` (`0.5059, 0.5057, 0.4862`) | `0.3667` | `1.0000` |

### Paired Hypothesis Tests (`sft_plus_grpo`)

- **`sft_plus_grpo` vs `base`:** Exact match delta `+0.2833` (`95% CI [+0.2067, +0.3600]`), bootstrap `p = 0.0`, per-seed exact McNemar `p = [0.0, 0.0, 0.0]` (`decision: pass`).
- **`sft_plus_grpo` vs `sft`:** Exact match delta `-0.0667` (`95% CI [-0.1167, -0.0233]`), bootstrap `p = 0.0022`, per-seed exact McNemar `p = [0.000977, 0.507812, 0.179565]` (`decision: warn`).
- **`sft_plus_grpo` vs `sft_same_compute_control`:** Exact match delta `-0.1067` (`95% CI [-0.1567, -0.0600]`), bootstrap `p = 0.0`, per-seed exact McNemar `p = [0.000031, 0.039062, 0.035156]` (`decision: warn`).

**Interpretation:** `SFT` converts raw `Qwen3-0.6B` from `0.000` to `0.350` exact match, and continuing supervised fine-tuning at matched gradient tokens (`36.6k-41.6k` tokens across `8-9` steps, `0.0233` total GPU-hours across 3 seeds) raises exact match cleanly to `0.3900` and obligation F1 to `0.5951`. By contrast, `16` steps of `Dr. GRPO` (`group_size=4`, `1` prompt/step, `0.8579` total GPU-hours including rollout generation) experienced noisy reward trajectories (`s42: 0.231 to -0.017`, `s1337: 0.159 to 0.142`, `s2026: 0.428 to 0.233`), marginally lifting schema validity over initial SFT (`0.3667` vs `0.3600`) while losing `-10.67 pp` exact match relative to the compute-matched SFT baseline. Scaling `Dr. GRPO` meaningfully beyond `SFT` here requires larger prompt batches per step (`>= 8-16`), larger group sizes (`>= 8-16`), and longer training horizons.

## 5. Compute Ledger Summary

All runs executed on local `NVIDIA RTX 3500 Ada 12 GB` (and free offline CPU checks), incurring INR `0.00` cash spend:

- **Pre-training parity (`FineWeb-Edu` + `TinyStories`):** `0.250368` GPU-hours
- **Single-feature ablations (4 arms x 3 seeds):** `0.320388` GPU-hours
- **Post-training (`SFT` sweeps + `Dr. GRPO` x3 + `SFT control` x3):** `1.183171` GPU-hours (`0.948741` GPU-hours for the final evaluated `sft-20`, `dr_grpo` x3, and `sft_control` x3 checkpoints)
- **Cumulative logged total (`cost/ledger.csv`):** `1.753927` GPU-hours (`INR 67.88` list equivalent, `INR 0.00` cash spend)
