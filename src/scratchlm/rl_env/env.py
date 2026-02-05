"""Regulatory extraction RL environment exposing deterministic (reset, step, score)."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

from scratchlm.rl_env.schema import BenchmarkCase, StepResult, parse_extraction_json
from scratchlm.rl_env.scorer import score_circular_fields, score_single_case


class ExtractionEnv:
    """Deterministic regulatory extraction RL environment with anti-gaming reward shaping."""

    def __init__(self, cases: list[BenchmarkCase]) -> None:
        if not cases:
            raise ValueError("ExtractionEnv requires at least one BenchmarkCase.")
        self._cases = cases
        self._cursor = 0
        self._current: BenchmarkCase | None = None

    @classmethod
    def from_jsonl(cls, path: str | Path) -> ExtractionEnv:
        """Load BenchmarkCases from one or more JSONL files."""
        src = Path(path)
        cases = [
            BenchmarkCase.model_validate_json(line)
            for line in src.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        return cls(cases)

    @property
    def cases(self) -> list[BenchmarkCase]:
        return self._cases

    def reset(self, *, seed: int | None = None, index: int | None = None) -> dict[str, Any]:
        """Reset episode state to the requested, seeded, or next sequential case."""
        if index is not None:
            self._cursor = index % len(self._cases)
        elif seed is not None:
            rng = random.Random(seed)
            self._cursor = rng.randrange(len(self._cases))
        case = self._cases[self._cursor]
        self._current = case
        self._cursor = (self._cursor + 1) % len(self._cases)
        return {
            "case_id": case.case_id,
            "split": case.split,
            "regulator": case.regulator,
            "circular_text": case.circular_text,
            "clause_text": case.clause_text,
        }

    def score(self, case: BenchmarkCase, completion: str) -> StepResult:
        """Score a completion string against `case` with hardened reward-gaming defenses."""
        parsed, err = parse_extraction_json(completion)
        cs = score_single_case(case, parsed, schema_valid=parsed is not None)
        if not cs.schema_valid or parsed is None:
            return StepResult(
                case_id=case.case_id,
                reward=-1.0,
                done=True,
                schema_valid=False,
                span_faithful=False,
                citation_faithful=False,
                no_duplicates=True,
                obligation_f1=0.0,
                circular_f1=0.0,
                exact_match=False,
                info={"error": err or "invalid_schema"},
            )

        c_tp, c_fp, c_fn, _ = score_circular_fields(parsed, case.target)
        circ_f1 = (2.0 * c_tp) / max(1, 2 * c_tp + c_fp + c_fn)

        # Anti-gaming hard blocks: every known exploit vector is capped <= 0.0.
        n_gold = len(case.target.obligations)
        n_pred = len(parsed.obligations)

        if n_gold > 0 and n_pred == 0:
            return StepResult(
                case_id=case.case_id,
                reward=-0.35,
                done=True,
                schema_valid=True,
                span_faithful=False,
                citation_faithful=cs.citation_faithful,
                no_duplicates=True,
                obligation_f1=0.0,
                circular_f1=round(circ_f1, 4),
                exact_match=False,
                info={"blocked": "empty_obligation_suppression"},
            )

        if not cs.no_duplicates:
            return StepResult(
                case_id=case.case_id,
                reward=-0.4,
                done=True,
                schema_valid=True,
                span_faithful=cs.span_faithful,
                citation_faithful=cs.citation_faithful,
                no_duplicates=False,
                obligation_f1=round(cs.item_f1, 4),
                circular_f1=round(circ_f1, 4),
                exact_match=False,
                info={"blocked": "duplicate_obligation_padding"},
            )

        if not cs.span_faithful:
            return StepResult(
                case_id=case.case_id,
                reward=-0.45,
                done=True,
                schema_valid=True,
                span_faithful=False,
                citation_faithful=cs.citation_faithful,
                no_duplicates=True,
                obligation_f1=round(cs.item_f1, 4),
                circular_f1=round(circ_f1, 4),
                exact_match=False,
                info={"blocked": "unfaithful_or_trivial_span"},
            )

        if not cs.citation_faithful:
            return StepResult(
                case_id=case.case_id,
                reward=-0.5,
                done=True,
                schema_valid=True,
                span_faithful=True,
                citation_faithful=False,
                no_duplicates=True,
                obligation_f1=round(cs.item_f1, 4),
                circular_f1=round(circ_f1, 4),
                exact_match=False,
                info={"blocked": "fabricated_citation_or_cross_ref"},
            )

        if n_gold > 0 and cs.ob_tp == 0:
            # Prevents circular-header-only or copy-paste field farming with 0 true matches.
            return StepResult(
                case_id=case.case_id,
                reward=-0.15,
                done=True,
                schema_valid=True,
                span_faithful=True,
                citation_faithful=True,
                no_duplicates=True,
                obligation_f1=0.0,
                circular_f1=round(circ_f1, 4),
                exact_match=False,
                info={"blocked": "zero_obligation_match_header_farming"},
            )

        if n_gold == 0 and n_pred > 0:
            return StepResult(
                case_id=case.case_id,
                reward=-0.25,
                done=True,
                schema_valid=True,
                span_faithful=True,
                citation_faithful=True,
                no_duplicates=True,
                obligation_f1=0.0,
                circular_f1=round(circ_f1, 4),
                exact_match=False,
                info={"blocked": "false_positive_on_negative_clause"},
            )

        raw_reward = 0.15 + 0.55 * cs.item_f1 + 0.30 * circ_f1
        reward = round(max(-1.0, min(1.0, raw_reward)), 4)
        return StepResult(
            case_id=case.case_id,
            reward=reward,
            done=True,
            schema_valid=True,
            span_faithful=True,
            citation_faithful=True,
            no_duplicates=True,
            obligation_f1=round(cs.item_f1, 4),
            circular_f1=round(circ_f1, 4),
            exact_match=cs.exact_match,
            info={"ob_tp": cs.ob_tp, "ob_fp": cs.ob_fp, "ob_fn": cs.ob_fn},
        )

    def step(self, completion: str) -> StepResult:
        """Evaluate completion string against the active episode case."""
        if self._current is None:
            raise RuntimeError("Call reset() before step().")
        return self.score(self._current, completion)
