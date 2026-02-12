"""Unit and contract tests for ExtractionEnv (reset, step, score) and standalone splits."""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema  # pyrefly: ignore[untyped-import]
import pytest

from scratchlm.rl_env import ExtractionEnv
from scratchlm.rl_env.datasets import ensure_standalone_rl_splits, load_rl_split

pytestmark = pytest.mark.unit


def test_extraction_env_reset_step_score_and_disjoint_splits(tmp_path: Path) -> None:
    files = ensure_standalone_rl_splits(tmp_path)
    for fp in files.values():
        assert fp.stat().st_size <= 200 * 1024

    dev_cases = load_rl_split("dev", data_dir=tmp_path)
    held_cases = load_rl_split("heldout", data_dir=tmp_path)
    assert len(dev_cases) == 60
    assert len(held_cases) == 100
    assert {c.family_id for c in dev_cases}.isdisjoint({c.family_id for c in held_cases})

    env = ExtractionEnv(dev_cases)
    obs = env.reset(index=0)
    assert obs["case_id"] == dev_cases[0].case_id

    gold_json = dev_cases[0].target.model_dump_json()
    res = env.step(gold_json)
    assert res.schema_valid
    assert res.span_faithful
    assert res.citation_faithful
    assert res.no_duplicates
    assert res.exact_match
    assert res.reward == 1.0


def test_rl_env_schema_contract_validates() -> None:
    schema = json.loads(Path("contracts/rl_env.schema.json").read_text(encoding="utf-8"))
    manifest = {
        "schema_version": "1.0.0",
        "methods": ["reset", "step", "score"],
        "reward_components": [
            "schema_validity",
            "span_faithfulness",
            "obligation_f1",
            "circular_f1",
        ],
        "splits": ["smoke", "dev", "heldout"],
    }
    jsonschema.validate(instance=manifest, schema=schema)
