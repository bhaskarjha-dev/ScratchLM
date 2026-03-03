"""Deterministic statistical inference: paired bootstrap 95% CIs, exact McNemar, Holm-Bonferroni."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.stats import binomtest  # pyrefly: ignore[untyped-import]


def bootstrap_ci(
    values: Sequence[float],
    *,
    resamples: int = 10000,
    alpha: float = 0.05,
    seed: int = 20261128,
) -> tuple[float, float, float]:
    """Return `(mean, ci_low, ci_high)` via deterministic percentile bootstrap."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("bootstrap_ci requires at least one observation.")
    mean = float(np.mean(arr))
    if arr.size == 1 or resamples <= 0:
        return mean, mean, mean

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(resamples, arr.size))
    boot_means = arr[idx].mean(axis=1)
    lo = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    return mean, lo, hi


def paired_bootstrap_ci(
    baseline: Sequence[float],
    candidate: Sequence[float],
    *,
    resamples: int = 10000,
    alpha: float = 0.05,
    seed: int = 20261128,
) -> tuple[float, float, float, float]:
    """Return `(mean_delta, ci_low, ci_high, two_sided_p)` for `candidate - baseline`."""
    a = np.asarray(baseline, dtype=np.float64)
    b = np.asarray(candidate, dtype=np.float64)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("Paired arrays must be non-empty and have identical shapes.")
    diffs = b - a
    delta = float(np.mean(diffs))
    if a.size == 1 or resamples <= 0:
        return delta, delta, delta, 1.0

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diffs.size, size=(resamples, diffs.size))
    boot_deltas = diffs[idx].mean(axis=1)
    lo = float(np.percentile(boot_deltas, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boot_deltas, 100.0 * (1.0 - alpha / 2.0)))
    p_pos = float(np.mean(boot_deltas <= 0.0))
    p_neg = float(np.mean(boot_deltas >= 0.0))
    p_two = min(1.0, 2.0 * min(p_pos, p_neg))
    return delta, lo, hi, p_two


def exact_mcnemar_p(baseline_correct: Sequence[bool], candidate_correct: Sequence[bool]) -> float:
    """Compute exact two-sided binomial McNemar p-value over discordant paired outcomes."""
    if len(baseline_correct) != len(candidate_correct) or not baseline_correct:
        raise ValueError("McNemar inputs must be non-empty and equal length.")
    b_only = 0
    c_only = 0
    for b_ok, c_ok in zip(baseline_correct, candidate_correct, strict=True):
        if b_ok and not c_ok:
            b_only += 1
        elif c_ok and not b_ok:
            c_only += 1
    n_disc = b_only + c_only
    if n_disc == 0:
        return 1.0
    res = binomtest(k=min(b_only, c_only), n=n_disc, p=0.5, alternative="two-sided")
    return float(res.pvalue)


def bootstrap_micro_f1_ci(
    tp_matrix: Sequence[Sequence[float]] | np.ndarray,
    fp_matrix: Sequence[Sequence[float]] | np.ndarray,
    fn_matrix: Sequence[Sequence[float]] | np.ndarray,
    *,
    resamples: int = 10000,
    alpha: float = 0.05,
    seed: int = 20261128,
) -> tuple[float, float, float]:
    """Return `(mean_micro_f1, ci_low, ci_high)` by resampling items across seeds."""
    tp_arr = np.asarray(tp_matrix, dtype=np.float64)
    fp_arr = np.asarray(fp_matrix, dtype=np.float64)
    fn_arr = np.asarray(fn_matrix, dtype=np.float64)
    if tp_arr.ndim != 2 or tp_arr.shape != fp_arr.shape or tp_arr.shape != fn_arr.shape:
        raise ValueError("tp_matrix, fp_matrix, and fn_matrix must be 2D arrays of matching shape.")
    n_cases = tp_arr.shape[1]
    if n_cases == 0:
        raise ValueError("bootstrap_micro_f1_ci requires at least one case.")

    denom_pt = 2.0 * tp_arr.sum(axis=1) + fp_arr.sum(axis=1) + fn_arr.sum(axis=1)
    f1_pt = np.where(denom_pt > 0.0, 2.0 * tp_arr.sum(axis=1) / denom_pt, 0.0)
    mean_pt = float(np.mean(f1_pt))
    if n_cases == 1 or resamples <= 0:
        return mean_pt, mean_pt, mean_pt

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_cases, size=(resamples, n_cases))
    tp_b = tp_arr[:, idx].sum(axis=2)
    fp_b = fp_arr[:, idx].sum(axis=2)
    fn_b = fn_arr[:, idx].sum(axis=2)
    denom_b = 2.0 * tp_b + fp_b + fn_b
    boot_means = np.where(denom_b > 0.0, 2.0 * tp_b / denom_b, 0.0).mean(axis=0)
    lo = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    return mean_pt, lo, hi


def holm_bonferroni_adjust(p_values: Sequence[float]) -> list[float]:
    """Compute step-down Holm-Bonferroni adjusted p-values."""
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [1.0] * m
    prev_max = 0.0
    for rank, orig_idx in enumerate(order):
        val = min(1.0, p_values[orig_idx] * float(m - rank))
        prev_max = max(prev_max, val)
        adjusted[orig_idx] = prev_max
    return adjusted
