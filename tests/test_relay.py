from __future__ import annotations

import numpy as np
import pandas as pd

from coordination.config import RelayConfig
from coordination.signals import Axis, Signal
from coordination.signals.relay import RelaySignal, best_window, collapse_bursts
from test_signals import make_posts
from test_temporal import distinct_texts


def test_protocol() -> None:
    signal = RelaySignal()
    assert isinstance(signal, Signal)
    assert signal.axis is Axis.COORDINATION


def test_collapse_bursts() -> None:
    times = np.array([0, 100, 200, 5000, 5100, 20000], dtype=np.int64)
    assert collapse_bursts(times, 600).tolist() == [0, 5000, 20000]


def test_best_window() -> None:
    count, start = best_window(np.array([100.0, 1000.0, 1500.0, 9000.0]), 1800)
    assert count == 3
    assert start == 100.0


def _signal() -> RelaySignal:
    return RelaySignal(config=RelayConfig(n_permutations=100))


def test_stable_delay_over_different_texts_is_detected() -> None:
    rows = []
    for k, text in enumerate(distinct_texts(8)):
        day = pd.Timestamp("2026-03-01") + pd.Timedelta(days=k)
        rows.append(("1", "A", text, str(day + pd.Timedelta(hours=k % 5))))
        # B re-posts 9 hours later every time.
        rows.append(("2", "B", text, str(day + pd.Timedelta(hours=k % 5 + 9))))
    tested = _signal().compute(make_posts(rows)).details["tested_pairs"]
    row = tested.set_index(["user_id_a", "user_id_b"]).loc[("1", "2")]
    assert row["observed"] == 8
    assert row["distinct_texts"] == 8
    assert row["q_value"] < 0.05


def test_burst_after_one_post_is_one_event() -> None:
    text = distinct_texts(1)[0]
    rows = [("1", "A", text, "2026-03-01 10:00:00")]
    rows += [("2", "B", text, f"2026-03-01 11:0{k}:00") for k in range(8)]
    result = _signal().compute(make_posts(rows))
    assert result.details["pairs"].iloc[0]["observed"] == 1
    assert result.details["tested_pairs"].empty
    assert result.per_account.empty
