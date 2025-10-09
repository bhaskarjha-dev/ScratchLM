# Engineering Process

## Methodology

- **Specification-first & test-driven development:** Schemas (`contracts/`), clean-room module interfaces, pre-registered ablation predictions (`docs/ablations.md`), planted-bug invariant tests (`tests/planted_bug/`), and reward-gaming blocker tests (`tests/reward_gaming/`) were defined prior to running GPU evaluations.
- **Architectural decision records (`docs/adr/`):** Clean-room BPE vs wrapped tokenizers, raw PyTorch SFT/Dr. GRPO without TRL/HF Trainer, SM-aware mixed precision (`bf16` on Ada 12 GB vs `fp16 + GradScaler` on Turing T4), and unified `DDP`/`FSDP2` parallelism seams are documented independently as ADRs.
- **Core manual re-authoring & walkthrough boundary:** The algorithmic core modules (`src/scratchlm/tokenizer/bpe.py`, `src/scratchlm/model/transformer.py`, `src/scratchlm/train/loop.py`, `src/scratchlm/posttrain/dr_grpo.py`, and `src/scratchlm/rl_env/env.py`) are written cleanly in raw Python/PyTorch without `tiktoken`, `HF Trainer`, `TRL`, or `vLLM`. Final unaided human walkthrough and re-authoring verification of these five core modules completes prior to public repository release.
- **Verification & repository hygiene:** Every milestone passes `uv lock --check`, `ruff check`, `ruff format --check`, `pyrefly check`, offline unit/property/planted-bug/reward-gaming/2-rank-gloo test suites, `gitleaks` secret scanning, and `<= 200 KB` file-size gates (`src/scratchlm/eval/checks.py`).
