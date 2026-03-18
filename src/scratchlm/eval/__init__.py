"""Standalone Holdout C2/C8 evaluation bridge, bootstrap/McNemar statistics, evidence, and checks."""

from scratchlm.eval.checks import run_all_checks
from scratchlm.eval.evidence import build_evidence
from scratchlm.eval.holdout_bridge import (
    build_inspect_extraction_task,
    evaluate_predictions_c2,
    extraction_inspect_scorer,
)
from scratchlm.eval.stats import (
    bootstrap_ci,
    bootstrap_micro_f1_ci,
    exact_mcnemar_p,
    paired_bootstrap_ci,
)

__all__ = [
    "bootstrap_ci",
    "bootstrap_micro_f1_ci",
    "build_evidence",
    "build_inspect_extraction_task",
    "evaluate_predictions_c2",
    "exact_mcnemar_p",
    "extraction_inspect_scorer",
    "paired_bootstrap_ci",
    "run_all_checks",
]
