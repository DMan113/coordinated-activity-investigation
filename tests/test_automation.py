from __future__ import annotations

import pandas as pd
import pytest

from coordination.config import AutomationConfig
from coordination.signals import Axis, Signal
from coordination.signals.automation import (
    BurstPostingSignal,
    HashtagShuffleSignal,
    LongActiveDaySignal,
    ScheduledPostingSignal,
    burst_runs,
)
from test_signals import make_posts

ALL = [
    ScheduledPostingSignal(),
    BurstPostingSignal(),
    HashtagShuffleSignal(),
    LongActiveDaySignal(),
]


@pytest.mark.parametrize("signal", ALL)
def test_protocol_and_axis(signal: Signal) -> None:
    assert isinstance(signal, Signal)
    assert signal.axis is Axis.AUTHENTICITY


def _times(*stamps: str) -> pd.Series:
    return pd.Series(pd.to_datetime(list(stamps)))


def test_burst_runs() -> None:
    times = _times(
        "2026-03-01 10:00:00",
        "2026-03-01 10:00:30",
        "2026-03-01 10:01:00",
        "2026-03-01 12:00:00",
        "2026-03-01 12:00:10",
    )
    assert burst_runs(times, 60) == [3, 2]


def test_scheduled_posting_detects_zero_seconds_and_whole_hours() -> None:
    scheduled = [("1", "A", "x", f"2026-03-01 {h:02d}:18:00") for h in range(0, 24, 3)]
    human = [("2", "B", "x", f"2026-03-01 {h:02d}:{7 * h % 60:02d}:{(13 * h + 7) % 60:02d}")
             for h in range(8)]  # fmt: skip
    result = ScheduledPostingSignal().compute(make_posts(scheduled + human)).details["all"]
    result = result.set_index("user_id")
    assert result.loc["1", "zero_second"] == 8
    assert result.loc["1", "hour_multiple_gaps"] == 7
    assert result.loc["1", "q_value"] < 0.01
    assert result.loc["2", "q_value"] > 0.5


def test_bursts_respect_minimum_length() -> None:
    rows = [("1", "A", "x", f"2026-03-01 10:00:{s:02d}") for s in range(0, 50, 10)]
    rows += [("2", "B", "x", "2026-03-01 10:00:00"), ("2", "B", "x", "2026-03-01 10:00:20")]
    result = BurstPostingSignal().compute(make_posts(rows)).per_account
    assert result["user_id"].tolist() == ["1"]
    assert result.iloc[0]["longest_burst"] == 5


def test_hashtag_shuffle() -> None:
    rows = [
        ("1", "A", "#a #b #c", "2026-03-01 10:00:00"),
        ("1", "A", "#a #b #c", "2026-03-01 11:00:00"),
        ("1", "A", "#c #a #b", "2026-03-01 12:00:00"),
        ("2", "B", "#a #b #c", "2026-03-01 10:00:00"),
        ("2", "B", "#a #b #c", "2026-03-01 11:00:00"),
    ]
    result = HashtagShuffleSignal().compute(make_posts(rows)).per_account.set_index("user_id")
    assert result.loc["1", "reordered_posts"] == 1
    assert "2" not in result.index


def test_long_days_need_enough_days() -> None:
    cfg = AutomationConfig(min_qualifying_days=2)
    rows = []
    for day in range(1, 6):
        rows += [("1", "A", "x", f"2026-03-0{day} {h:02d}:00:00") for h in (0, 10, 20)]
    rows += [("2", "B", "x", f"2026-03-01 {h:02d}:00:00") for h in (0, 10, 20)]
    result = LongActiveDaySignal(cfg).compute(make_posts(rows)).per_account
    assert result["user_id"].tolist() == ["1"]
    # 00:00-20:00 is one long day at a midnight boundary; a 05:00 boundary splits it.
    assert result.iloc[0]["share_max"] == pytest.approx(1.0)
    assert result.iloc[0]["score"] == pytest.approx(0.0)


def test_long_days_robust_to_boundary() -> None:
    cfg = AutomationConfig(min_qualifying_days=2)
    # Posts every 2 hours around the clock for 3 days: long days at any boundary.
    stamps = pd.date_range("2026-03-01", periods=12 * 6, freq="2h")
    rows = [("1", "A", "x", str(t)) for t in stamps]
    result = LongActiveDaySignal(cfg).compute(make_posts(rows)).per_account
    assert result.iloc[0]["score"] == pytest.approx(1.0)
