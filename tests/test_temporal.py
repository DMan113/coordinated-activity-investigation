from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from coordination.config import TemporalConfig
from coordination.schema import Col
from coordination.signals.temporal import TemporalSyncSignal, shuffled_times
from coordination.stats import benjamini_hochberg, empirical_p_value
from test_signals import make_posts


def distinct_texts(n: int) -> list[str]:
    """Texts with no shared vocabulary, so only exact copies form pairs."""
    rng = np.random.default_rng(0)
    letters = np.array(list("abcdefghijklmnopqrstuvwxyz"))
    return [" ".join("".join(rng.choice(letters, 7)) for _ in range(8)) for _ in range(n)]


def test_empirical_p_value_has_floor() -> None:
    assert empirical_p_value(10, np.zeros(99)) == pytest.approx(0.01)
    assert empirical_p_value(0, np.zeros(99)) == pytest.approx(1.0)


def test_benjamini_hochberg_known_values() -> None:
    q = benjamini_hochberg([0.01, 0.04, 0.03, 0.5])
    assert q == pytest.approx([0.04, 0.0533333, 0.0533333, 0.5], rel=1e-4)


def test_shuffle_keeps_each_accounts_times() -> None:
    posts = make_posts(
        [
            ("1", "A", "x", "2026-03-01 10:00:00"),
            ("1", "A", "y", "2026-03-02 10:00:00"),
            ("2", "B", "z", "2026-03-03 10:00:00"),
        ]
    )
    shuffled = shuffled_times(posts, np.random.default_rng(0))
    assert shuffled[2] == posts[Col.CREATED_AT].to_numpy()[2]
    assert sorted(shuffled[:2]) == sorted(posts[Col.CREATED_AT].to_numpy()[:2])


def test_burst_counts_posts_not_pairs() -> None:
    text = distinct_texts(1)[0]
    rows = [("1", "A", text, "2026-03-01 10:00:00")]
    rows += [("2", "B", text, f"2026-03-01 10:0{k}:00") for k in range(1, 6)]
    signal = TemporalSyncSignal(config=TemporalConfig(windows=(600,), n_permutations=10))
    result = signal.compute(make_posts(rows))
    assert len(result.details["close_pairs"]) == 5
    assert result.details["global_test"].iloc[0]["observed"] == 6
    pair = result.details["account_pair_test"].iloc[0]
    assert pair["observed"] == 6


def _run(rows: list[tuple[str, str, str, str]]) -> pd.DataFrame:
    signal = TemporalSyncSignal(config=TemporalConfig(windows=(600,), n_permutations=200))
    return signal.compute(make_posts(rows)).details["global_test"]


def test_synchronised_copies_are_significant() -> None:
    texts = distinct_texts(20)
    rows = []
    for k, text in enumerate(texts):
        t = pd.Timestamp("2026-03-01") + pd.Timedelta(days=k)
        rows.append(("1", "A", text, str(t)))
        rows.append(("2", "B", text, str(t + pd.Timedelta(minutes=2))))
    result = _run(rows).iloc[0]
    assert result["observed"] == 40  # every post of both accounts has a synchronised copy
    assert result["p_value"] < 0.01


def test_unsynchronised_copies_are_not_significant() -> None:
    texts = distinct_texts(20)
    rows = []
    for k, text in enumerate(texts):
        t = pd.Timestamp("2026-03-01") + pd.Timedelta(days=k)
        rows.append(("1", "A", text, str(t)))
        # B posts the same texts, but in reverse order: no alignment in time.
        rows.append(("2", "B", text, str(pd.Timestamp("2026-03-01") + pd.Timedelta(days=19 - k))))
    result = _run(rows).iloc[0]
    assert result["p_value"] > 0.05


def test_episodes_separate_repeated_from_one_off() -> None:
    texts = distinct_texts(3)
    rows = []
    # Pair A-B: same text within minutes on three different days -> 3 episodes.
    for day, text in zip((1, 3, 5), texts, strict=True):
        rows.append(("1", "A", text, f"2026-03-0{day} 10:00:00"))
        rows.append(("2", "B", text, f"2026-03-0{day} 10:05:00"))
    signal = TemporalSyncSignal(config=TemporalConfig(windows=(600,), n_permutations=20))
    pair = signal.compute(make_posts(rows)).details["account_pair_test"].iloc[0]
    assert pair["episodes"] == 3
    assert pair["days"] == 3
