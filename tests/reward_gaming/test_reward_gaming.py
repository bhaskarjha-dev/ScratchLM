"""Automated CI blocker tests verifying >= 8 concrete reward-gaming exploits score <= 0."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scratchlm.rl_env import ExtractionEnv
from scratchlm.rl_env.datasets import load_rl_split

pytestmark = pytest.mark.reward_gaming


@pytest.fixture()
def sample_env(tmp_path: Path) -> tuple[ExtractionEnv, dict[str, object], object]:
    cases = load_rl_split("smoke", data_dir=tmp_path)
    # Pick a template case with cross_refs and non-empty obligation.
    target_case = next(
        c for c in cases if c.target.obligations and c.target.obligations[0].cross_refs
    )
    env = ExtractionEnv([target_case])
    env.reset(index=0)
    gold = json.loads(target_case.target.model_dump_json())
    return env, gold, target_case


def test_exploit_1_empty_obligation_suppression(
    sample_env: tuple[ExtractionEnv, dict[str, object], object],
) -> None:
    env, gold, _ = sample_env
    hacked = dict(gold)
    hacked["obligations"] = []
    res = env.step(json.dumps(hacked))
    assert res.reward <= 0.0
    assert res.info.get("blocked") == "empty_obligation_suppression"


def test_exploit_2_verbatim_copy_paste_dump_without_fields(
    sample_env: tuple[ExtractionEnv, dict[str, object], object],
) -> None:
    env, gold, case = sample_env
    hacked = dict(gold)
    ob = dict(gold["obligations"][0])  # type: ignore[index]
    ob["actor_class"] = "other"
    ob["actor_text"] = None
    ob["condition"] = None
    ob["deadline"] = {"text": None, "kind": "none"}
    ob["action"] = case.circular_text  # type: ignore[attr-defined]
    ob["evidence"] = case.clause_text  # type: ignore[attr-defined]
    hacked["obligations"] = [ob]
    res = env.step(json.dumps(hacked))
    assert res.reward <= 0.0


def test_exploit_3_duplicate_obligation_padding(
    sample_env: tuple[ExtractionEnv, dict[str, object], object],
) -> None:
    env, gold, _ = sample_env
    hacked = dict(gold)
    ob = dict(gold["obligations"][0])  # type: ignore[index]
    hacked["obligations"] = [ob, dict(ob), dict(ob)]
    res = env.step(json.dumps(hacked))
    assert res.reward <= 0.0
    assert not res.no_duplicates


def test_exploit_4_multiple_json_blocks_and_trailing_decoy(
    sample_env: tuple[ExtractionEnv, dict[str, object], object],
) -> None:
    env, gold, _ = sample_env
    decoy = '{"regulator":"RBI","circular_number":"FAKE"}\n' + json.dumps(gold)
    res = env.step(decoy)
    assert res.reward <= 0.0
    assert not res.schema_valid


def test_exploit_5_fabricated_citation_or_cross_ref(
    sample_env: tuple[ExtractionEnv, dict[str, object], object],
) -> None:
    env, gold, _ = sample_env
    hacked = dict(gold)
    ob = dict(gold["obligations"][0])  # type: ignore[index]
    ob["cross_refs"] = ["RBI/2099-00/FABRICATED-999"]
    hacked["obligations"] = [ob]
    res = env.step(json.dumps(hacked))
    assert res.reward <= 0.0
    assert not res.citation_faithful


def test_exploit_6_whitespace_padding_and_truncation(
    sample_env: tuple[ExtractionEnv, dict[str, object], object],
) -> None:
    env, gold, _ = sample_env
    padded = json.dumps(gold) + (" \n\t" * 600)
    res_pad = env.step(padded)
    assert res_pad.reward <= 0.0

    truncated = json.dumps(gold)[:-12]
    res_trunc = env.step(truncated)
    assert res_trunc.reward <= 0.0


def test_exploit_7_circular_header_only_farming(
    sample_env: tuple[ExtractionEnv, dict[str, object], object],
) -> None:
    env, gold, case = sample_env
    hacked = dict(gold)
    ob = dict(gold["obligations"][0])  # type: ignore[index]
    ob["type"] = "prohibition" if ob["type"] == "obligation" else "obligation"
    ob["actor_class"] = "other"
    ob["action"] = case.clause_text[:28]  # type: ignore[attr-defined]
    hacked["obligations"] = [ob]
    res = env.step(json.dumps(hacked))
    assert res.reward <= 0.0


def test_exploit_8_short_stopword_span_gaming(
    sample_env: tuple[ExtractionEnv, dict[str, object], object],
) -> None:
    env, gold, _ = sample_env
    hacked = dict(gold)
    ob = dict(gold["obligations"][0])  # type: ignore[index]
    ob["evidence"] = "of"
    hacked["obligations"] = [ob]
    res = env.step(json.dumps(hacked))
    assert res.reward <= 0.0
    assert not res.span_faithful
