"""Deterministic extraction scorer: circular metadata, span/citation faithfulness, bipartite F1."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment  # pyrefly: ignore[untyped-import]

from scratchlm.rl_env.schema import (
    BenchmarkCase,
    ExtractionOutput,
    Obligation,
    normalize_circular_number,
    normalize_deadline_key,
    normalize_token_text,
)


def token_f1(pred_text: str | None, gold_text: str | None) -> float:
    """Compute bag-of-words token F1 between two normalized text spans."""
    p_toks = normalize_token_text(pred_text).split()
    g_toks = normalize_token_text(gold_text).split()
    if not p_toks and not g_toks:
        return 1.0
    if not p_toks or not g_toks:
        return 0.0
    p_counts: dict[str, int] = {}
    for t in p_toks:
        p_counts[t] = p_counts.get(t, 0) + 1
    g_counts: dict[str, int] = {}
    for t in g_toks:
        g_counts[t] = g_counts.get(t, 0) + 1
    overlap = sum(min(p_counts[t], g_counts.get(t, 0)) for t in p_counts)
    if overlap == 0:
        return 0.0
    prec = overlap / len(p_toks)
    rec = overlap / len(g_toks)
    return 2.0 * prec * rec / (prec + rec)


def is_span_faithful(
    ob: Obligation,
    source_text: str,
    retrieved_contexts: list[str] | None = None,
    *,
    min_evidence_chars: int = 10,
    min_evidence_tokens: int = 2,
) -> bool:
    """Verify action and evidence are faithful, non-trivial substrings of source text."""
    haystacks = [normalize_token_text(source_text)]
    if retrieved_contexts:
        haystacks.extend(normalize_token_text(ctx) for ctx in retrieved_contexts)

    action_norm = normalize_token_text(ob.action)
    evidence_norm = normalize_token_text(ob.evidence)
    if len(evidence_norm) < min_evidence_chars or len(evidence_norm.split()) < min_evidence_tokens:
        return False
    if not action_norm or len(action_norm.split()) < 2:
        return False

    # Block giant copy-paste dumps echoing almost the entire circular into action.
    source_len = max(1, len(haystacks[0]))
    if len(action_norm) > max(320, int(0.9 * source_len)):
        return False

    action_ok = any(action_norm in h for h in haystacks)
    evidence_ok = any(evidence_norm in h for h in haystacks)
    return action_ok and evidence_ok


def are_citations_faithful(pred: ExtractionOutput, source_text: str) -> bool:
    """Check that every cross_ref and amended_or_replaced ID appears in source_text."""
    norm_src = normalize_circular_number(source_text)
    for ref in pred.amended_or_replaced:
        norm_ref = normalize_circular_number(ref)
        if not norm_ref or norm_ref not in norm_src:
            return False
    for ob in pred.obligations:
        for ref in ob.cross_refs:
            norm_ref = normalize_circular_number(ref)
            if not norm_ref or norm_ref not in norm_src:
                return False
    return True


def has_no_duplicate_obligations(obligations: list[Obligation]) -> bool:
    """Detect duplicate obligation padding by normalized (type, actor_class, action)."""
    seen: set[tuple[str, str, str]] = set()
    for ob in obligations:
        key = (ob.type, ob.actor_class, normalize_token_text(ob.action))
        if key in seen:
            return False
        seen.add(key)
    return True


def score_circular_fields(
    pred: ExtractionOutput, gold: ExtractionOutput
) -> tuple[int, int, int, bool]:
    """Compute TP, FP, FN across normalized circular metadata & amendment fields."""
    pred_fields = {
        "regulator": pred.regulator,
        "circular_number": normalize_circular_number(pred.circular_number),
        "issue_date": pred.issue_date.isoformat(),
        "effective_date": pred.effective_date.isoformat() if pred.effective_date else "",
        "entity_types": tuple(sorted(set(pred.entity_types))),
        "amended_or_replaced": tuple(
            sorted({normalize_circular_number(x) for x in pred.amended_or_replaced})
        ),
    }
    gold_fields = {
        "regulator": gold.regulator,
        "circular_number": normalize_circular_number(gold.circular_number),
        "issue_date": gold.issue_date.isoformat(),
        "effective_date": gold.effective_date.isoformat() if gold.effective_date else "",
        "entity_types": tuple(sorted(set(gold.entity_types))),
        "amended_or_replaced": tuple(
            sorted({normalize_circular_number(x) for x in gold.amended_or_replaced})
        ),
    }
    tp = sum(1 for k in gold_fields if pred_fields[k] == gold_fields[k])
    fp = len(gold_fields) - tp
    fn = len(gold_fields) - tp
    exact = tp == len(gold_fields)
    return tp, fp, fn, exact


def _strict_obligation_match(pred: Obligation, gold: Obligation) -> bool:
    if pred.type != gold.type or pred.actor_class != gold.actor_class:
        return False
    if token_f1(pred.actor_text, gold.actor_text) < 0.50:
        return False
    if token_f1(pred.condition, gold.condition) < 0.50:
        return False
    return normalize_deadline_key(pred.deadline) == normalize_deadline_key(gold.deadline)


@dataclass(frozen=True)
class CaseScore:
    """Per-item scoring vector for micro-F1, paired bootstrap, and McNemar tests."""

    case_id: str
    circular_tp: int
    circular_fp: int
    circular_fn: int
    circular_exact: bool
    ob_tp: int
    ob_fp: int
    ob_fn: int
    det_tp: int
    det_fp: int
    det_fn: int
    xref_tp: int
    xref_fp: int
    xref_fn: int
    faithful_count: int
    total_pred_obligations: int
    schema_valid: bool
    span_faithful: bool
    citation_faithful: bool
    no_duplicates: bool
    item_f1: float
    exact_match: bool


def score_single_case(
    case: BenchmarkCase,
    prediction: ExtractionOutput | None,
    *,
    schema_valid: bool,
) -> CaseScore:
    """Score one parsed ExtractionOutput against gold BenchmarkCase via Hungarian matching."""
    gold = case.target
    if not schema_valid or prediction is None:
        n_gold = len(gold.obligations)
        n_xrefs = sum(len(o.cross_refs) for o in gold.obligations)
        return CaseScore(
            case_id=case.case_id,
            circular_tp=0,
            circular_fp=0,
            circular_fn=6,
            circular_exact=False,
            ob_tp=0,
            ob_fp=0,
            ob_fn=n_gold,
            det_tp=0,
            det_fp=0,
            det_fn=n_gold,
            xref_tp=0,
            xref_fp=0,
            xref_fn=n_xrefs,
            faithful_count=0,
            total_pred_obligations=0,
            schema_valid=False,
            span_faithful=False,
            citation_faithful=False,
            no_duplicates=True,
            item_f1=0.0,
            exact_match=False,
        )

    c_tp, c_fp, c_fn, c_exact = score_circular_fields(prediction, gold)
    source_window = f"{case.clause_text}\n{case.circular_text}"
    faithful_flags = [is_span_faithful(ob, source_window) for ob in prediction.obligations]
    faithful_count = sum(1 for f in faithful_flags if f)
    all_spans_ok = all(faithful_flags)
    citations_ok = are_citations_faithful(prediction, source_window)
    no_dups = has_no_duplicate_obligations(prediction.obligations)

    n_p = len(prediction.obligations)
    n_g = len(gold.obligations)
    ob_tp = 0
    det_tp = 0

    if n_p > 0 and n_g > 0:
        sim = np.zeros((n_p, n_g), dtype=np.float64)
        for i, p_ob in enumerate(prediction.obligations):
            for j, g_ob in enumerate(gold.obligations):
                sim[i, j] = token_f1(p_ob.action, g_ob.action)
        row_ind, col_ind = linear_sum_assignment(-sim)
        for i, j in zip(row_ind, col_ind, strict=True):
            if sim[i, j] >= 0.50 and faithful_flags[i]:
                det_tp += 1
                if _strict_obligation_match(prediction.obligations[i], gold.obligations[j]):
                    ob_tp += 1

    ob_fp = n_p - ob_tp
    ob_fn = n_g - ob_tp
    det_fp = n_p - det_tp
    det_fn = n_g - det_tp

    pred_xrefs = {
        normalize_circular_number(x) for o in prediction.obligations for x in o.cross_refs
    }
    gold_xrefs = {normalize_circular_number(x) for o in gold.obligations for x in o.cross_refs}
    x_tp = len(pred_xrefs & gold_xrefs)
    x_fp = len(pred_xrefs - gold_xrefs)
    x_fn = len(gold_xrefs - pred_xrefs)

    denom = 2 * ob_tp + ob_fp + ob_fn
    item_f1 = (2.0 * ob_tp / denom) if denom > 0 else (1.0 if n_p == 0 and n_g == 0 else 0.0)
    exact_match = (
        c_exact and (ob_tp == n_g) and (ob_fp == 0) and all_spans_ok and citations_ok and no_dups
    )

    return CaseScore(
        case_id=case.case_id,
        circular_tp=c_tp,
        circular_fp=c_fp,
        circular_fn=c_fn,
        circular_exact=c_exact,
        ob_tp=ob_tp,
        ob_fp=ob_fp,
        ob_fn=ob_fn,
        det_tp=det_tp,
        det_fp=det_fp,
        det_fn=det_fn,
        xref_tp=x_tp,
        xref_fp=x_fp,
        xref_fn=x_fn,
        faithful_count=faithful_count,
        total_pred_obligations=n_p,
        schema_valid=True,
        span_faithful=all_spans_ok,
        citation_faithful=citations_ok,
        no_duplicates=no_dups,
        item_f1=item_f1,
        exact_match=exact_match,
    )


def _micro_f1(tp: int, fp: int, fn: int) -> float:
    denom = 2 * tp + fp + fn
    return (2.0 * tp / denom) if denom > 0 else 0.0


def aggregate_case_scores(scores: list[CaseScore]) -> dict[str, float]:
    """Aggregate case-level scores into C2 summary extraction metrics."""
    if not scores:
        return {
            "circular_field_f1": 0.0,
            "circular_exact_accuracy": 0.0,
            "obligation_record_f1": 0.0,
            "detection_f1": 0.0,
            "cross_refs_f1": 0.0,
            "span_faithfulness": 0.0,
            "schema_validity": 0.0,
            "exact_match_accuracy": 0.0,
        }
    c_tp = sum(s.circular_tp for s in scores)
    c_fp = sum(s.circular_fp for s in scores)
    c_fn = sum(s.circular_fn for s in scores)
    o_tp = sum(s.ob_tp for s in scores)
    o_fp = sum(s.ob_fp for s in scores)
    o_fn = sum(s.ob_fn for s in scores)
    d_tp = sum(s.det_tp for s in scores)
    d_fp = sum(s.det_fp for s in scores)
    d_fn = sum(s.det_fn for s in scores)
    x_tp = sum(s.xref_tp for s in scores)
    x_fp = sum(s.xref_fp for s in scores)
    x_fn = sum(s.xref_fn for s in scores)
    total_obs = sum(s.total_pred_obligations for s in scores)
    faithful = sum(s.faithful_count for s in scores)

    return {
        "circular_field_f1": _micro_f1(c_tp, c_fp, c_fn),
        "circular_exact_accuracy": sum(1 for s in scores if s.circular_exact) / len(scores),
        "obligation_record_f1": _micro_f1(o_tp, o_fp, o_fn),
        "detection_f1": _micro_f1(d_tp, d_fp, d_fn),
        "cross_refs_f1": _micro_f1(x_tp, x_fp, x_fn),
        "span_faithfulness": (faithful / total_obs) if total_obs > 0 else 1.0,
        "schema_validity": sum(1 for s in scores if s.schema_valid) / len(scores),
        "exact_match_accuracy": sum(1 for s in scores if s.exact_match) / len(scores),
    }


def score_predictions(
    cases: list[BenchmarkCase],
    raw_responses: list[str],
) -> tuple[list[CaseScore], dict[str, float]]:
    """Parse and score raw JSON completions against gold BenchmarkCases."""
    from scratchlm.rl_env.schema import parse_extraction_json

    if len(cases) != len(raw_responses):
        raise ValueError("cases and raw_responses length mismatch")
    case_scores: list[CaseScore] = []
    for case, raw in zip(cases, raw_responses, strict=True):
        parsed, _ = parse_extraction_json(raw)
        case_scores.append(score_single_case(case, parsed, schema_valid=parsed is not None))
    return case_scores, aggregate_case_scores(case_scores)
