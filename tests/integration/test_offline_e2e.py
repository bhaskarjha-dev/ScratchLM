"""Offline end-to-end integration test covering shards, pretrain, RL eval, evidence, and checks."""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema  # pyrefly: ignore[untyped-import]
import pytest

from scratchlm.data import prepare_pretrain_dataset
from scratchlm.eval import build_evidence, evaluate_predictions_c2, run_all_checks
from scratchlm.eval.holdout_bridge import write_c2_results
from scratchlm.model import LMConfig
from scratchlm.rl_env.datasets import load_rl_split
from scratchlm.train.loop import PretrainConfig, run_pretrain

pytestmark = pytest.mark.integration


def test_offline_e2e_pipeline_and_evidence(tmp_path: Path) -> None:
    # Copy contracts and prices into tmp_path so build_evidence runs isolated.
    for sub in ("contracts", "cost"):
        (tmp_path / sub).mkdir(parents=True, exist_ok=True)
        for src in Path(sub).iterdir():
            if src.is_file():
                (tmp_path / sub / src.name).write_text(
                    src.read_text(encoding="utf-8"), encoding="utf-8"
                )

    (tmp_path / ".gitignore").write_text(".spec/\nCONTRACT.md\n", encoding="utf-8")
    (tmp_path / ".git" / "info").mkdir(parents=True, exist_ok=True)
    (tmp_path / ".git" / "info" / "exclude").write_text(".spec/\nCONTRACT.md\n", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "scratchlm"\n', encoding="utf-8")
    (tmp_path / "README.md").write_text(
        "# ScratchLM\n\n| Claim | Metric | Value [95% CI] | n | Type | Command | Date | Commit | Model / Hardware |\n|---|---|---|---|---|---|---|---|---|\n| Pending | - | - | - | - | - | - | - | - |\n\n## Quick Start\n",
        encoding="utf-8",
    )

    shard_dir = tmp_path / "shards"
    tok, _ = prepare_pretrain_dataset(
        "synthetic",
        shard_dir=shard_dir,
        tokenizer_path=tmp_path / "bpe.json",
        vocab_size=340,
        max_docs=120,
        shard_tokens=5000,
    )
    cfg = LMConfig.tiny(vocab_size=tok.vocab_size, sequence_len=24)
    pt_res = run_pretrain(
        PretrainConfig(
            run_name="e2e-tiny",
            arm="baseline",
            seed=42,
            shard_dir=shard_dir,
            output_dir=tmp_path / "results" / "bpb-match" / "2026-11-28-offline",
            model_cfg=cfg,
            max_steps=3,
            micro_batch_size=2,
            grad_accum_steps=1,
            warmup_steps=1,
            eval_interval=3,
            eval_steps=2,
            precision="fp32",
            mlflow_uri=f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
            ledger_path=tmp_path / "cost" / "ledger.csv",
        ),
        tok.token_byte_lengths(),
    )
    assert pt_res.val_bpb > 0.0

    cases = load_rl_split("smoke", data_dir=tmp_path / "data")[:8]
    gold = [c.target.model_dump_json() for c in cases]
    bad = ['{"bad": 1}'] * len(cases)
    c2 = evaluate_predictions_c2(
        suite="offline-smoke",
        cases=cases,
        arm_completions_by_seed={
            "base": {42: bad},
            "sft": {42: gold},
            "sft_same_compute_control": {42: bad, 1337: bad},
            "sft_plus_grpo": {42: gold, 1337: gold},
        },
        resamples=100,
    )
    write_c2_results(c2, tmp_path / "results" / "posttrain" / "2026-11-28-offline" / "results.json")

    ev = build_evidence(tmp_path)
    c8_schema = json.loads(Path("contracts/c8_evidence.schema.json").read_text(encoding="utf-8"))
    jsonschema.validate(instance=ev, schema=c8_schema)
    assert (tmp_path / "evidence.json").exists()

    ok, errs = run_all_checks(tmp_path, ci_mode=True)
    assert ok, errs
