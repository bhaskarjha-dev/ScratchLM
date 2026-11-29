"""Unit and contract tests for Dr. GRPO math, Qwen3 prompt formatting, stats, and C2/C8."""

from __future__ import annotations

import json
import math
from pathlib import Path

import jsonschema  # pyrefly: ignore[untyped-import]
import pytest
import torch

from scratchlm.eval import (
    bootstrap_ci,
    bootstrap_micro_f1_ci,
    build_inspect_extraction_task,
    evaluate_predictions_c2,
    exact_mcnemar_p,
    paired_bootstrap_ci,
    run_all_checks,
)
from scratchlm.posttrain.dr_grpo import compute_dr_grpo_advantages, compute_dr_grpo_loss
from scratchlm.posttrain.qwen3 import format_extraction_prompt
from scratchlm.rl_env.datasets import load_rl_split

pytestmark = pytest.mark.unit


def test_dr_grpo_advantages_omit_std_division() -> None:
    rewards = torch.tensor([[1.0, 0.0, -1.0, 0.0], [0.5, 0.5, 0.5, 0.5]])
    adv = compute_dr_grpo_advantages(rewards)
    assert torch.allclose(adv[0], torch.tensor([1.0, 0.0, -1.0, 0.0]))
    # Zero-variance group stays exactly 0.0 without NaN division.
    assert torch.allclose(adv[1], torch.zeros(4))


def test_dr_grpo_constant_length_normalizer_avoids_length_bias() -> None:
    policy_logps = torch.full((2, 8), -1.0)
    old_logps = torch.full((2, 8), -1.0)
    advantages = torch.tensor([-1.0, -1.0])
    # Short wrong sequence (2 tokens) vs long wrong sequence (8 tokens):
    # With constant divisor, per-token penalty magnitude is identical (no dilution for rambling).
    mask_short = torch.tensor([[1.0, 1.0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0]])
    mask_long = torch.tensor([[1.0] * 8, [0.0] * 8])
    loss_short, _ = compute_dr_grpo_loss(
        policy_logps=policy_logps,
        old_logps=old_logps,
        ref_logps=None,
        advantages=advantages,
        completion_mask=mask_short,
        max_completion_len=8,
        kl_beta=0.0,
    )
    loss_long, _ = compute_dr_grpo_loss(
        policy_logps=policy_logps,
        old_logps=old_logps,
        ref_logps=None,
        advantages=advantages,
        completion_mask=mask_long,
        max_completion_len=8,
        kl_beta=0.0,
    )
    # 8 penalized tokens incur exactly 4x total penalty of 2 penalized tokens (never diluted!).
    assert math.isclose(float(loss_long.item()), 4.0 * float(loss_short.item()), rel_tol=1e-6)


def test_qwen3_thinking_off_prompt_formatting(tmp_path: Path) -> None:
    cases = load_rl_split("smoke", data_dir=tmp_path)

    class _FakeTok:
        chat_template = "dummy"

        def apply_chat_template(self, messages: list[dict[str, str]], **kwargs: object) -> str:
            assert kwargs.get("enable_thinking") is False
            return f"<sys>{messages[0]['content']}<usr>{messages[1]['content']}"

    rendered = format_extraction_prompt(cases[0], _FakeTok(), enable_thinking=False)
    assert cases[0].clause_text in rendered


def test_bootstrap_mcnemar_and_c2_schema(tmp_path: Path) -> None:
    mean, lo, hi = bootstrap_ci([1.0, 1.0, 0.0, 1.0, 0.0], resamples=500, seed=7)
    assert 0.0 <= lo <= mean <= hi <= 1.0

    mf1_mean, mf1_lo, mf1_hi = bootstrap_micro_f1_ci(
        [[1, 0, 2, 0, 1]], [[0, 1, 0, 1, 0]], [[0, 1, 1, 1, 0]], resamples=500, seed=7
    )
    assert 0.0 <= mf1_lo <= mf1_mean <= mf1_hi <= 1.0

    delta, d_lo, d_hi, p_val = paired_bootstrap_ci(
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 1.0, 1.0, 0.0],
        resamples=1000,
        seed=7,
    )
    assert delta > 0.0 and d_lo <= delta <= d_hi
    assert 0.0 <= p_val <= 1.0

    p_mc = exact_mcnemar_p([False] * 8 + [True], [True] * 8 + [True])
    assert p_mc < 0.02

    cases = load_rl_split("smoke", data_dir=tmp_path)[:10]
    task = build_inspect_extraction_task(cases)
    assert len(task.dataset) == 10

    gold = [c.target.model_dump_json() for c in cases]
    bad = ['{"invalid": true}'] * len(cases)
    c2 = evaluate_predictions_c2(
        suite="unit-c2",
        cases=cases,
        arm_completions_by_seed={"base": {42: bad}, "sft_plus_grpo": {42: gold, 1337: gold}},
        resamples=200,
    )
    schema = json.loads(Path("contracts/c2_results.schema.json").read_text(encoding="utf-8"))
    jsonschema.validate(instance=c2, schema=schema)
    for arm_summary in c2["comparison"].values():
        ob_val = arm_summary["obligation_record_f1"]
        ob_lo, ob_hi = arm_summary["obligation_record_f1_ci95"]
        assert ob_lo <= ob_val <= ob_hi


def test_ci_mode_checks_succeed_without_local_git_exclude(tmp_path: Path) -> None:
    (tmp_path / "contracts").mkdir(parents=True, exist_ok=True)
    for name in ("c2_results.schema.json", "c8_evidence.schema.json"):
        (tmp_path / "contracts" / name).write_text(
            (Path("contracts") / name).read_text(encoding="utf-8"), encoding="utf-8"
        )
    (tmp_path / ".gitignore").write_text(".spec/\nCONTRACT.md\n", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "scratchlm"\n', encoding="utf-8")
    ok, errs = run_all_checks(tmp_path, ci_mode=True)
    assert ok, errs
