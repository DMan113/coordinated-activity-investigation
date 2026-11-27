"""Graders turn signal outputs into evidence levels; they decide who ends up flagged."""

from __future__ import annotations

import numpy as np
import pandas as pd

from coordination.config import ScoringConfig
from coordination.scoring import GradeCol, grade
from coordination.signals.base import Axis, ResultCol, SignalResult, Strength

POSTS = pd.DataFrame(
    {
        "user_id": ["a"] * 10 + ["b"] * 10 + ["c"] * 10 + ["d"] * 10 + ["tiny"] * 2,
        "user_name": ["Alpha"] * 10 + ["Beta"] * 10 + ["Gamma"] * 10 + ["Delta"] * 10
        + ["Tiny"] * 2,
    }
)  # fmt: skip


def _levels(name: str, result: SignalResult) -> pd.Series:
    graded = grade({name: result}, POSTS, ScoringConfig()).set_index(GradeCol.ACCOUNT)
    return graded[GradeCol.LEVEL]


def _pair_result(name: str, detail: str, rows: list[dict[str, object]]) -> SignalResult:
    empty = pd.DataFrame(columns=[ResultCol.ACCOUNT, ResultCol.SCORE, ResultCol.EVIDENCE])
    return SignalResult(
        name, Axis.COORDINATION, Strength.STRONG, empty, {detail: pd.DataFrame(rows)}
    )


def test_sync_needs_repeated_episodes_for_strong() -> None:
    base = {"observed": 5, "days": 1}
    rows = [
        {"user_id_a": "a", "user_id_b": "b", "q_value": 0.01, "episodes": 1, **base},
        {"user_id_a": "c", "user_id_b": "d", "q_value": 0.01, "episodes": 3, **base},
    ]
    levels = _levels("temporal_sync", _pair_result("temporal_sync", "account_pair_test", rows))
    assert levels["a"] is Strength.WEAK
    assert levels["c"] is Strength.STRONG
    assert levels["d"] is Strength.STRONG


def test_sync_ignores_pairs_above_alpha() -> None:
    rows = [{"user_id_a": "a", "user_id_b": "b", "q_value": 0.2, "episodes": 5, "observed": 9,
             "days": 5}]  # fmt: skip
    levels = _levels("temporal_sync", _pair_result("temporal_sync", "account_pair_test", rows))
    assert levels.empty


def test_pair_evidence_names_the_partner() -> None:
    rows = [{"user_id_a": "a", "user_id_b": "b", "q_value": 0.01, "episodes": 2, "observed": 4,
             "days": 2}]  # fmt: skip
    result = _pair_result("temporal_sync", "account_pair_test", rows)
    graded = grade({"temporal_sync": result}, POSTS, ScoringConfig()).set_index(GradeCol.ACCOUNT)
    assert "Beta" in graded.loc["a", GradeCol.EVIDENCE]
    assert "Alpha" in graded.loc["b", GradeCol.EVIDENCE]


def test_relay_flags_both_sides() -> None:
    rows = [{"user_id_a": "a", "user_id_b": "b", "q_value": 0.01, "observed": 4,
             "distinct_texts": 3}]  # fmt: skip
    levels = _levels("relay", _pair_result("relay", "tested_pairs", rows))
    assert levels["a"] is Strength.STRONG
    assert levels["b"] is Strength.STRONG


def test_community_is_weak_for_tiny_accounts() -> None:
    table = pd.DataFrame(
        {
            ResultCol.ACCOUNT: ["a", "tiny", "c"],
            ResultCol.SCORE: [1.0, 0.5, 0.2],
            ResultCol.EVIDENCE: ["e", "e", "e"],
            "community": [0, 0, np.nan],
        }
    )
    result = SignalResult("fingerprint_network", Axis.COORDINATION, Strength.MODERATE, table, {})
    levels = _levels("fingerprint_network", result)
    assert levels["a"] is Strength.MODERATE
    assert levels["tiny"] is Strength.WEAK
    assert levels["c"] is None


def test_id_proximity_threshold() -> None:
    table = pd.DataFrame(
        {
            ResultCol.ACCOUNT: ["a", "b"],
            ResultCol.SCORE: [0.95, 0.5],
            ResultCol.EVIDENCE: ["close", "far"],
        }
    )
    result = SignalResult("id_proximity", Axis.COORDINATION, Strength.WEAK, table, {})
    levels = _levels("id_proximity", result)
    assert levels["a"] is Strength.WEAK
    assert levels["b"] is None


def test_unknown_signal_falls_back_to_q_values() -> None:
    table = pd.DataFrame(
        {
            ResultCol.ACCOUNT: ["a", "b"],
            ResultCol.SCORE: [0.99, 0.1],
            ResultCol.EVIDENCE: ["x", "y"],
            "q_value": [0.01, 0.9],
        }
    )
    result = SignalResult("brand_new_signal", Axis.AUTHENTICITY, Strength.MODERATE, table, {})
    levels = _levels("brand_new_signal", result)
    assert levels["a"] is Strength.MODERATE
    assert levels["b"] is None
