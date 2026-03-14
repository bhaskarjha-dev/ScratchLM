"""Standalone Holdout C2 bridge using Inspect AI tasks/scorers and paired statistics."""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import inspect_ai
import numpy as np
from inspect_ai import Task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.scorer import CORRECT, INCORRECT, Score, Scorer, Target, accuracy, scorer
from inspect_ai.solver import TaskState

import scratchlm
from scratchlm.eval.stats import (
    bootstrap_ci,
    bootstrap_micro_f1_ci,
    exact_mcnemar_p,
    paired_bootstrap_ci,
)
from scratchlm.posttrain.qwen3 import format_extraction_prompt, load_qwen3_base
from scratchlm.rl_env import ExtractionEnv
from scratchlm.rl_env.schema import BenchmarkCase, parse_extraction_json
from scratchlm.rl_env.scorer import CaseScore, aggregate_case_scores, score_single_case


def current_git_sha(repo_root: Path | None = None) -> str:
    """Return short HEAD SHA or '000000000000' when no commits exist."""
    proc = subprocess.run(
        ["git", "rev-parse", "--short=12", "HEAD"],
        cwd=repo_root or Path.cwd(),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        return proc.stdout.strip()
    return "000000000000"


def dataset_sha256(cases: Sequence[BenchmarkCase]) -> str:
    """Compute canonical SHA-256 fingerprint of a BenchmarkCase list."""
    h = hashlib.sha256()
    for c in cases:
        h.update(c.model_dump_json().encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


@scorer(metrics=[accuracy()])
def extraction_inspect_scorer() -> Scorer:
    """Inspect AI scorer evaluating completion JSON via ExtractionEnv."""

    async def score(state: TaskState, target: Target) -> Score:
        completion = state.output.completion if state.output else ""
        case_json = state.metadata.get("case_json")
        if not case_json:
            return Score(value=INCORRECT, explanation="Missing case_json metadata")
        case = BenchmarkCase.model_validate_json(str(case_json))
        env = ExtractionEnv([case])
        step_res = env.score(case, completion)
        passed = step_res.exact_match or (
            step_res.schema_valid and step_res.span_faithful and step_res.obligation_f1 >= 0.85
        )
        return Score(
            value=CORRECT if passed else INCORRECT,
            answer=completion,
            explanation=f"ob_f1={step_res.obligation_f1:.3f}, circ_f1={step_res.circular_f1:.3f}, reward={step_res.reward:.3f}",
            metadata={
                "reward": step_res.reward,
                "obligation_f1": step_res.obligation_f1,
                "circular_f1": step_res.circular_f1,
                "exact_match": step_res.exact_match,
                "schema_valid": step_res.schema_valid,
            },
        )

    return score


def build_inspect_extraction_task(cases: Sequence[BenchmarkCase]) -> Task:
    """Create an Inspect AI Task over BenchmarkCase items."""
    samples = [
        Sample(
            id=c.case_id,
            input=f"{c.circular_text}\n\nTarget clause:\n{c.clause_text}",
            target=c.target.model_dump_json(),
            metadata={
                "split": c.split,
                "regulator": c.regulator,
                "family_id": c.family_id,
                "case_json": c.model_dump_json(),
            },
        )
        for c in cases
    ]
    return Task(
        dataset=MemoryDataset(samples=samples),
        scorer=extraction_inspect_scorer(),
    )


@staticmethod  # type: ignore[misc]
def _dummy() -> None:
    pass


def generate_model_completions(
    model_path_or_id: str | Path,
    cases: Sequence[BenchmarkCase],
    *,
    revision: str | None = None,
    max_new_tokens: int = 384,
    batch_size: int = 4,
    enable_thinking: bool = False,
) -> tuple[list[str], int]:
    """Run deterministic greedy decoding (`temperature=0`, thinking OFF) on cases."""
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = (
        torch.bfloat16
        if (device.type == "cuda" and torch.cuda.is_bf16_supported())
        else torch.float16
    )
    if device.type != "cuda":
        dtype = torch.float32

    model, tokenizer, param_count = load_qwen3_base(
        model_path_or_id,
        revision=revision,
        dtype=dtype,
        device=device,
    )
    model.eval()
    tokenizer.padding_side = "left"
    pad_id = int(tokenizer.pad_token_id)
    eos_id = int(tokenizer.eos_token_id)

    completions: list[str] = []
    with torch.inference_mode():
        for start in range(0, len(cases), batch_size):
            chunk = cases[start : start + batch_size]
            prompts = [
                format_extraction_prompt(c, tokenizer, enable_thinking=enable_thinking)
                for c in chunk
            ]
            enc = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=1024,
            )
            prompt_ids = enc["input_ids"].to(device)
            prompt_mask = enc["attention_mask"].to(device)
            prompt_len = int(prompt_ids.size(1))
            out = model.generate(
                input_ids=prompt_ids,
                attention_mask=prompt_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
                use_cache=True,
            )
            for row_idx in range(out.size(0)):
                gen_tokens = out[row_idx, prompt_len:]
                completions.append(tokenizer.decode(gen_tokens, skip_special_tokens=True))

    return completions, param_count


def score_arm_completions(
    cases: Sequence[BenchmarkCase],
    completions: Sequence[str],
) -> tuple[list[CaseScore], dict[str, float]]:
    """Score raw completions against cases using ExtractionEnv + CaseScore."""
    case_scores: list[CaseScore] = []
    for case, raw in zip(cases, completions, strict=True):
        parsed, _ = parse_extraction_json(raw)
        case_scores.append(score_single_case(case, parsed, schema_valid=parsed is not None))
    return case_scores, aggregate_case_scores(case_scores)


def evaluate_predictions_c2(
    *,
    suite: str,
    cases: Sequence[BenchmarkCase],
    arm_completions_by_seed: dict[str, dict[int, list[str]]],
    base_arm: str = "base",
    primary_arm: str = "sft_plus_grpo",
    models_meta: dict[str, Any] | None = None,
    environment_meta: dict[str, Any] | None = None,
    compute_meta: dict[str, Any] | None = None,
    resamples: int = 10000,
    seed: int = 20261128,
    measurement_kind: str = "measured",
) -> dict[str, Any]:
    """Compute per-arm C2 metrics, 10,000-resample paired bootstrap CIs, and per-seed McNemar p-values."""
    n = len(cases)
    sha = dataset_sha256(cases)
    commit = current_git_sha()

    per_arm_summary: dict[str, Any] = {}
    arm_seed_scores: dict[str, dict[int, list[CaseScore]]] = {}

    for arm_name, seed_map in arm_completions_by_seed.items():
        arm_seed_scores[arm_name] = {}
        seed_f1s: list[float] = []
        seed_exact: list[float] = []
        seed_schema: list[float] = []
        seed_faith: list[float] = []

        for s, comps in sorted(seed_map.items()):
            cscores, agg = score_arm_completions(cases, comps)
            arm_seed_scores[arm_name][s] = cscores
            seed_f1s.append(agg["obligation_record_f1"])
            seed_exact.append(agg["exact_match_accuracy"])
            seed_schema.append(agg["schema_validity"])
            seed_faith.append(agg["span_faithfulness"])

        # Per-item paired/cluster bootstrap CI matching micro-F1 & exact match across seeds.
        sorted_seeds = sorted(seed_map)
        ob_tp_matrix = np.array(
            [[cs.ob_tp for cs in arm_seed_scores[arm_name][s]] for s in sorted_seeds],
            dtype=np.float64,
        )
        ob_fp_matrix = np.array(
            [[cs.ob_fp for cs in arm_seed_scores[arm_name][s]] for s in sorted_seeds],
            dtype=np.float64,
        )
        ob_fn_matrix = np.array(
            [[cs.ob_fn for cs in arm_seed_scores[arm_name][s]] for s in sorted_seeds],
            dtype=np.float64,
        )
        item_exact_matrix = np.array(
            [
                [1.0 if cs.exact_match else 0.0 for cs in arm_seed_scores[arm_name][s]]
                for s in sorted_seeds
            ],
            dtype=np.float64,
        )
        ob_mean, ob_lo, ob_hi = bootstrap_micro_f1_ci(
            ob_tp_matrix,
            ob_fp_matrix,
            ob_fn_matrix,
            resamples=resamples,
            seed=seed,
        )
        ex_mean, ex_lo, ex_hi = bootstrap_ci(
            item_exact_matrix.mean(axis=0).tolist(), resamples=resamples, seed=seed + 1
        )
        per_arm_summary[arm_name] = {
            "seeds": sorted_seeds,
            "obligation_record_f1": round(ob_mean, 4),
            "obligation_record_f1_ci95": [round(ob_lo, 4), round(ob_hi, 4)],
            "exact_match_accuracy": round(ex_mean, 4),
            "exact_match_accuracy_ci95": [round(ex_lo, 4), round(ex_hi, 4)],
            "schema_validity": round(float(np.mean(seed_schema)), 4),
            "span_faithfulness": round(float(np.mean(seed_faith)), 4),
            "per_seed_exact_accuracy": [round(x, 4) for x in seed_exact],
            "per_seed_obligation_f1": [round(x, 4) for x in seed_f1s],
        }

    # Build C2 metrics & paired comparisons against base/sft/sft_same_compute_control.
    metrics_list: list[dict[str, Any]] = []
    for arm_name, summary in per_arm_summary.items():
        metrics_list.append(
            {
                "name": f"{arm_name}_exact_match_accuracy",
                "role": "gated" if arm_name == primary_arm else "warn",
                "value": summary["exact_match_accuracy"],
                "ci_low": summary["exact_match_accuracy_ci95"][0],
                "ci_high": summary["exact_match_accuracy_ci95"][1],
                "ci_method": "paired_bootstrap_percentile",
                "resamples": resamples,
                "n": n,
                "seeds": summary["seeds"],
            }
        )
        metrics_list.append(
            {
                "name": f"{arm_name}_obligation_record_f1",
                "role": "gated" if arm_name == primary_arm else "warn",
                "value": summary["obligation_record_f1"],
                "ci_low": summary["obligation_record_f1_ci95"][0],
                "ci_high": summary["obligation_record_f1_ci95"][1],
                "ci_method": "paired_bootstrap_percentile",
                "resamples": resamples,
                "n": n,
                "seeds": summary["seeds"],
            }
        )

    comparisons: list[dict[str, Any]] = []
    if primary_arm in arm_seed_scores:
        primary_seeds = sorted(arm_seed_scores[primary_arm])
        prim_item_acc = np.mean(
            [
                [1.0 if cs.exact_match else 0.0 for cs in arm_seed_scores[primary_arm][s]]
                for s in primary_seeds
            ],
            axis=0,
        ).tolist()
        for ref_arm in ("base", "sft", "sft_same_compute_control"):
            if ref_arm not in arm_seed_scores or ref_arm == primary_arm:
                continue
            ref_seeds = sorted(arm_seed_scores[ref_arm])
            ref_item_acc = np.mean(
                [
                    [1.0 if cs.exact_match else 0.0 for cs in arm_seed_scores[ref_arm][s]]
                    for s in ref_seeds
                ],
                axis=0,
            ).tolist()
            delta, ci_lo, ci_hi, p_boot = paired_bootstrap_ci(
                ref_item_acc, prim_item_acc, resamples=resamples, seed=seed
            )
            per_seed_mcnemar: list[float] = []
            for idx, p_seed in enumerate(primary_seeds):
                r_seed = ref_seeds[idx % len(ref_seeds)]
                p_mc = exact_mcnemar_p(
                    [cs.exact_match for cs in arm_seed_scores[ref_arm][r_seed]],
                    [cs.exact_match for cs in arm_seed_scores[primary_arm][p_seed]],
                )
                per_seed_mcnemar.append(round(p_mc, 6))

            comparisons.append(
                {
                    "base_commit": commit,
                    "metric": f"{primary_arm}_vs_{ref_arm}_exact_match",
                    "base_value": round(float(np.mean(ref_item_acc)), 4),
                    "head_value": round(float(np.mean(prim_item_acc)), 4),
                    "delta": round(delta, 4),
                    "paired_ci_low": round(ci_lo, 4),
                    "paired_ci_high": round(ci_hi, 4),
                    "effect_size_points": round(delta * 100.0, 2),
                    "test_name": "paired_bootstrap_plus_exact_mcnemar",
                    "p_value": round(p_boot, 6),
                    "per_seed_mcnemar_p_values": per_seed_mcnemar,
                    "holm_alpha": 0.05,
                    "mde_80": 0.05,
                    "decision": "pass" if ci_lo > 0.0 else "warn",
                    "reason": (
                        f"Paired delta={delta:+.4f} [95% CI {ci_lo:+.4f}, {ci_hi:+.4f}]; "
                        f"per-seed McNemar p={per_seed_mcnemar}"
                    ),
                }
            )

    return {
        "schema_version": "1.0.0",
        "suite": suite,
        "suite_kind": "offline",
        "measurement_kind": measurement_kind,
        "dataset_version": "scratchlm-bakeoff-rl-v1",
        "dataset_sha256": sha,
        "commit_sha": commit,
        "timestamp": datetime.now(UTC).isoformat(),
        "inspect_version": str(getattr(inspect_ai, "__version__", "0.3.292")),
        "holdout_version": f"scratchlm-{scratchlm.__version__}",
        "price_table_date": "2026-11-28",
        "models": models_meta or {},
        "environment": environment_meta,
        "compute": compute_meta,
        "comparison": per_arm_summary,
        "metrics": metrics_list,
        "comparisons": comparisons,
    }


def write_c2_results(payload: dict[str, Any], out_path: str | Path) -> Path:
    """Persist C2 results JSON deterministically."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")
    return target
