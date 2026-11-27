from __future__ import annotations

import pandas as pd
import pytest

from coordination.impact import (
    compare_engagement,
    daily_counts,
    gini,
    group_shares,
    reaction_profile,
)
from coordination.schema import REACTION_TYPES, Col


def _posts() -> pd.DataFrame:
    rows = []
    for acc, eng, n in [("a1", 100, 3), ("a2", 80, 3), ("b1", 10, 3), ("b2", 5, 3)]:
        for k in range(n):
            rows.append(
                {
                    Col.USER_ID: acc,
                    Col.USER_NAME: acc,
                    Col.POST_URL: f"{acc}-{k}",
                    Col.CREATED_AT: pd.Timestamp("2026-03-01") + pd.Timedelta(days=k),
                    Col.ENGAGEMENT: eng,
                    Col.REACTIONS_TOTAL: eng,
                    Col.COMMENTS: 1,
                    Col.SHARES: 1,
                    Col.VIDEO_VIEWS: 10,
                    **{
                        f"reaction_{r.lower()}": (eng if r == "Like" else 0) for r in REACTION_TYPES
                    },
                }
            )
    return pd.DataFrame(rows)


GROUP = pd.Series({"a1": "A", "a2": "A", "b1": "B", "b2": "B"})


def test_gini_bounds() -> None:
    assert gini([1, 1, 1, 1]) == pytest.approx(0.0)
    assert gini([0, 0, 0, 10]) == pytest.approx(0.75)


def test_group_shares_sum_to_one() -> None:
    shares = group_shares(_posts(), GROUP)["share"]
    assert shares.sum().round(6).eq(1.0).all()
    assert shares.loc["A", Col.ENGAGEMENT] == pytest.approx(540 / 585)


def test_daily_counts_fill_gaps() -> None:
    daily = daily_counts(_posts(), GROUP)
    assert len(daily) == 3
    assert daily.sum().sum() == 12


def test_compare_engagement_ratio() -> None:
    result = compare_engagement(_posts(), GROUP, "A", "B", n_boot=200)
    assert result["mean_ratio"] == pytest.approx(90 / 7.5)
    assert result["mean_ratio_ci_low"] <= result["mean_ratio"] <= result["mean_ratio_ci_high"]


def test_reaction_profile() -> None:
    profile = reaction_profile(_posts(), GROUP)
    assert profile.loc["A", "reaction_like"] == pytest.approx(1.0)
    assert profile.loc["B", "comments_per_reaction"] == pytest.approx(6 / 45)


def test_account_engagement_shares() -> None:
    from coordination.impact import account_engagement

    table = account_engagement(_posts())
    assert table.index[0] == "a1"  # sorted by total engagement
    assert table["share"].sum() == pytest.approx(1.0)
    assert table.loc["b2", "median"] == 5
