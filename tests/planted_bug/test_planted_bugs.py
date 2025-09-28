"""Planted-bug regression tests ensuring silent model/mask/loss bugs are deterministically caught."""

from __future__ import annotations

import pytest

from scratchlm.model.planted_bugs import PlantedBugKind, verify_all_model_invariants

pytestmark = pytest.mark.planted_bug


def test_clean_model_passes_all_invariants() -> None:
    passed, failures = verify_all_model_invariants(bug=None)
    assert passed, f"Clean model failed invariants: {failures}"
    assert failures == []


@pytest.mark.parametrize(
    "bug",
    [
        "broken_rope",
        "leaky_causal_mask",
        "unshifted_targets",
        "stale_kv_cache",
        "bad_gqa_broadcast",
        "broken_rmsnorm",
    ],
)
def test_planted_bug_is_deterministically_caught(bug: PlantedBugKind) -> None:
    passed, failures = verify_all_model_invariants(bug=bug)
    assert not passed, f"Planted bug {bug!r} escaped detection!"
    assert len(failures) >= 1
