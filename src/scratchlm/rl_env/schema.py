"""Canonical extraction Pydantic v2 schemas and strict anti-gaming JSON parser."""

from __future__ import annotations

import json
import re
from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

ActorClass = Literal[
    "commercial_bank",
    "cooperative_bank",
    "small_finance_bank",
    "payments_bank",
    "nbfc",
    "payment_system_operator",
    "credit_information_company",
    "stock_broker",
    "mutual_fund_amc",
    "alternative_investment_fund",
    "portfolio_manager",
    "investment_adviser",
    "research_analyst",
    "listed_entity",
    "market_infrastructure_institution",
    "depository_participant",
    "regulated_entity_general",
    "other",
]

ACTOR_CLASSES: tuple[str, ...] = (
    "commercial_bank",
    "cooperative_bank",
    "small_finance_bank",
    "payments_bank",
    "nbfc",
    "payment_system_operator",
    "credit_information_company",
    "stock_broker",
    "mutual_fund_amc",
    "alternative_investment_fund",
    "portfolio_manager",
    "investment_adviser",
    "research_analyst",
    "listed_entity",
    "market_infrastructure_institution",
    "depository_participant",
    "regulated_entity_general",
    "other",
)

Regulator = Literal["RBI", "SEBI"]
DeadlineKind = Literal["none", "date", "relative", "periodic", "reference"]
DeadlineUnit = Literal["hour", "day", "working_day", "week", "month", "year"]
DeadlineEvery = Literal["daily", "weekly", "monthly", "quarterly", "half_yearly", "annually"]


class Deadline(BaseModel):
    """Structured compliance deadline specification."""

    model_config = ConfigDict(extra="forbid")

    text: str | None = None
    kind: DeadlineKind
    on: date | None = None
    amount: int | None = None
    unit: DeadlineUnit | None = None
    anchor: str | None = None
    every: DeadlineEvery | None = None


class Obligation(BaseModel):
    """Single regulatory obligation or prohibition extracted from a circular clause."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["obligation", "prohibition"]
    actor_text: str | None = None
    actor_class: ActorClass
    action: str = Field(min_length=1)
    condition: str | None = None
    deadline: Deadline
    cross_refs: list[str] = Field(default_factory=list)
    evidence: str = Field(min_length=1)


class CircularRecord(BaseModel):
    """Full circular metadata, amendment lineage, and extracted obligations."""

    model_config = ConfigDict(extra="forbid")

    circular_id: str
    regulator: Regulator
    circular_number: str
    issue_date: date
    effective_date: date | None = None
    entity_types: list[ActorClass] = Field(default_factory=list)
    amended_or_replaced: list[str] = Field(default_factory=list)
    obligations: list[Obligation] = Field(default_factory=list)


class ExtractionOutput(BaseModel):
    """Schema-constrained model extraction output payload."""

    model_config = ConfigDict(extra="forbid")

    regulator: Regulator
    circular_number: str = Field(min_length=1)
    issue_date: date
    effective_date: date | None = None
    entity_types: list[ActorClass] = Field(default_factory=list)
    amended_or_replaced: list[str] = Field(default_factory=list)
    obligations: list[Obligation] = Field(default_factory=list)


class BenchmarkCase(BaseModel):
    """One regulatory extraction item across splits with provenance and ground truth."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    doc_id: str
    clause_id: str
    split: Literal["smoke", "dev", "heldout", "test", "train"]
    regulator: Regulator
    circular_text: str = Field(min_length=1)
    clause_text: str = Field(min_length=1)
    needs_context: bool = False
    family_id: str
    target: ExtractionOutput
    source_url: str = ""
    text_sha256: str = ""
    tags: list[str] = Field(default_factory=list)
    canary: str = "scratchlm-bakeoff-rl-canary-20261128"


class StepResult(BaseModel):
    """Outcome returned by ExtractionEnv.step() and ExtractionEnv.score()."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    reward: float
    done: bool
    schema_valid: bool
    span_faithful: bool
    citation_faithful: bool
    no_duplicates: bool
    obligation_f1: float
    circular_f1: float
    exact_match: bool
    info: dict[str, Any] = Field(default_factory=dict)


_WS_RE = re.compile(r"\s+")
_FENCE_RE = re.compile(r"^```(?:json)?\s*\r?\n(?P<body>.*)\r?\n```\s*$", re.DOTALL)


def normalize_whitespace(text: str) -> str:
    """Collapse internal whitespace and strip outer whitespace."""
    return _WS_RE.sub(" ", text).strip()


def normalize_token_text(text: str | None) -> str:
    """Lowercase and whitespace-normalize optional text."""
    if text is None:
        return ""
    return normalize_whitespace(text).lower()


def normalize_circular_number(value: str) -> str:
    """Canonicalize RBI/SEBI circular identifiers for exact matching."""
    cleaned = normalize_whitespace(value).upper()
    cleaned = re.sub(r"\s*/\s*", "/", cleaned)
    cleaned = re.sub(r"\s*-\s*", "-", cleaned)
    return cleaned


def normalize_deadline_key(deadline: Deadline) -> tuple[Any, ...]:
    """Produce a canonical comparison key for structured deadlines."""
    anchor = normalize_token_text(deadline.anchor) if deadline.anchor else ""
    if deadline.kind == "none":
        return ("none",)
    if deadline.kind == "date":
        return ("date", deadline.on.isoformat() if deadline.on else "")
    if deadline.kind == "relative":
        return ("relative", deadline.amount, deadline.unit or "", anchor)
    if deadline.kind == "periodic":
        return ("periodic", deadline.every or "", anchor)
    return ("reference", normalize_token_text(deadline.text), anchor)


def export_extraction_json_schema() -> dict[str, Any]:
    """Return canonical JSON Schema for ExtractionOutput."""
    return ExtractionOutput.model_json_schema()


def parse_extraction_json(raw_text: str) -> tuple[ExtractionOutput | None, str | None]:
    """Parse strictly ONE JSON object matching ExtractionOutput.

    Anti-gaming guards:
    - Rejects oversized payloads or excessive whitespace padding (> 35% padding bloat).
    - Rejects multiple JSON blocks, trailing prose, or prefix commentary.
    - Strips at most one outer ```json ... ``` markdown fence when wrapping the full string.
    """
    if not raw_text or not raw_text.strip():
        return None, "empty_response"
    if len(raw_text) > 16384:
        return None, "oversized_payload"

    # Detect whitespace/newline padding exploits.
    non_ws = sum(1 for ch in raw_text if not ch.isspace())
    if len(raw_text) > 512 and non_ws / float(len(raw_text)) < 0.45:
        return None, "whitespace_padding_detected"

    stripped = raw_text.strip()
    fence_match = _FENCE_RE.match(stripped)
    if fence_match:
        stripped = fence_match.group("body").strip()
    elif "```" in stripped:
        return None, "multiple_or_unbalanced_fences"

    if not stripped.startswith("{") or not stripped.endswith("}"):
        return None, "non_json_envelope_or_trailing_text"

    decoder = json.JSONDecoder()
    try:
        payload, end_idx = decoder.raw_decode(stripped)
    except json.JSONDecodeError as exc:
        return None, f"json_decode_error: {exc}"

    if end_idx != len(stripped):
        return None, "multiple_json_objects_or_trailing_junk"
    if not isinstance(payload, dict):
        return None, "json_root_must_be_object"

    try:
        return ExtractionOutput.model_validate(payload), None
    except ValidationError as exc:
        return None, f"schema_validation_error: {exc}"
