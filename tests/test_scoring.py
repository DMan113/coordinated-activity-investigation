from __future__ import annotations

import pandas as pd
import pytest

from coordination.config import ScoringConfig
from coordination.scoring import GradeCol, _assessment, assess, grade, share_lower_bound
from coordination.signals.base import Axis, ResultCol, SignalResult, Strength

S, M, W = Strength.STRONG, Strength.MODERATE, Strength.WEAK


def test_lower_bound_penalises_small_samples() -> None:
    # 1 of 1 is far from "100%"; min_posts does the rest.
    assert share_lower_bound(1, 1, 0.9) < 0.3
    assert share_lower_bound(50, 100, 0.9) > 0.4
    assert share_lower_bound(0, 0, 0.9) == 0.0


@pytest.mark.parametrize(
    ("coord", "auth", "expected"),
    [
        (S, None, "high"),
        (M, M, "high"),
        (M, S, "high"),
        (M, None, "medium (coordination)"),
        (W, S, "medium (authenticity)"),
        (W, W, "low"),
        (None, None, "none"),
    ],
)
def test_assessment_rules(coord: Strength | None, auth: Strength | None, expected: str) -> None:
    assert _assessment(coord, auth) == expected


def _share_result(name: str, rows: list[tuple[str, int]]) -> SignalResult:
    table = pd.DataFrame(
        {
            ResultCol.ACCOUNT: [a for a, _ in rows],
            ResultCol.SCORE: 0.0,
            ResultCol.EVIDENCE: "e",
            "n_hits": [k for _, k in rows],
        }
    )
    return SignalResult(name, Axis.AUTHENTICITY, Strength.MODERATE, table, {})


def test_share_grader_needs_enough_posts_and_a_clear_share() -> None:
    ids = ["big"] * 40 + ["tiny"] + ["low"] * 40
    posts = pd.DataFrame({"user_id": ids, "user_name": ids})
    result = _share_result("homoglyph", [("big", 30), ("tiny", 1), ("low", 4)])
    grades = grade({"homoglyph": result}, posts, ScoringConfig()).set_index(GradeCol.ACCOUNT)
    assert grades.loc["big", GradeCol.LEVEL] is Strength.MODERATE
    assert grades.loc["tiny", GradeCol.LEVEL] is None  # 1/1 is not "100%"
    assert grades.loc["low", GradeCol.LEVEL] is None  # 10% is below threshold


def test_assess_keeps_axes_apart() -> None:
    grades = pd.DataFrame(
        {
            GradeCol.ACCOUNT: ["a", "a", "b"],
            GradeCol.SIGNAL: ["x", "y", "x"],
            GradeCol.AXIS: [Axis.COORDINATION, Axis.COORDINATION, Axis.AUTHENTICITY],
            GradeCol.LEVEL: [M, M, M],
            GradeCol.EVIDENCE: ["e1", "e2", "e3"],
        }
    )
    table = assess(grades, pd.Index(["a", "b", "c"])).set_index(GradeCol.ACCOUNT)
    # Two moderate signals on the same axis are still one axis.
    assert table.loc["a", "assessment"] == "medium (coordination)"
    assert table.loc["b", "assessment"] == "medium (authenticity)"
    assert table.loc["c", "assessment"] == "none"


def test_assessment_sensitivity_counts_variants() -> None:
    from coordination.robustness import assessment_sensitivity, default_scoring_variants

    ids = ["big"] * 40 + ["low"] * 40
    posts = pd.DataFrame({"user_id": ids, "user_name": ids})
    results = {"homoglyph": _share_result("homoglyph", [("big", 30), ("low", 10)])}
    variants = default_scoring_variants()
    summary, stability = assessment_sensitivity(posts, results, variants)
    assert len(summary) == len(variants)
    assert stability.loc["big", "flagged_share"] == pytest.approx(1.0)
    # 10/40: credible lower bound ~0.15, below the 0.2 threshold but above it halved.
    assert 0 < stability.loc["low", "flagged_share"] < 1
