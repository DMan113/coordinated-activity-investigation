from __future__ import annotations

import pandas as pd
import pytest

from coordination.config import HomoglyphConfig, SimilarityConfig
from coordination.normalize import add_text_features
from coordination.schema import Col
from coordination.signals import Signal, Strength
from coordination.signals.homoglyph import HomoglyphSignal, obfuscated_tokens
from coordination.signals.near_duplicate import NearDuplicateSignal
from coordination.similarity import PairCol, similar_pairs

TEMPLATE = "People of Iran raise their voices for freedom, justice and human rights"


def make_posts(rows: list[tuple[str, str, str, str]]) -> pd.DataFrame:
    """rows: (user_id, user_name, text, created_at)."""
    df = pd.DataFrame(rows, columns=[Col.USER_ID, Col.USER_NAME, Col.TEXT, Col.CREATED_AT])
    df[Col.CREATED_AT] = pd.to_datetime(df[Col.CREATED_AT])
    df[Col.POST_URL] = [f"u{i}" for i in range(len(df))]
    return add_text_features(df)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("#freelran #standwithlran", ("freelran", "standwithlran")),
        ("#freeiran", ()),
        ("iranian ireland islam", ()),
        ("іran", ("іran",)),  # Cyrillic i
    ],
)
def test_obfuscated_tokens(text: str, expected: tuple[str, ...]) -> None:
    assert obfuscated_tokens(text, HomoglyphConfig()) == expected


@pytest.mark.parametrize("signal", [HomoglyphSignal(), NearDuplicateSignal()])
def test_signals_satisfy_protocol(signal: Signal) -> None:
    assert isinstance(signal, Signal)


def test_homoglyph_scores_share_of_posts_and_name() -> None:
    posts = make_posts(
        [
            ("1", "A", "free #freelran", "2026-03-01 10:00:00"),
            ("1", "A", "free #freeiran", "2026-03-01 11:00:00"),
            ("2", "lran", "hello world", "2026-03-01 12:00:00"),
            ("3", "C", "hello world", "2026-03-01 13:00:00"),
        ]
    )
    result = HomoglyphSignal().compute(posts).per_account.set_index("user_id")
    assert result.loc["1", "score"] == pytest.approx(0.5)
    assert bool(result.loc["2", "name_obfuscated"])
    assert "3" not in result.index


def test_similar_pairs_marks_same_account_and_time_gap() -> None:
    posts = make_posts(
        [
            ("1", "A", TEMPLATE, "2026-03-01 10:00:00"),
            ("2", "B", TEMPLATE + "!", "2026-03-01 10:00:30"),
            ("1", "A", "Completely unrelated text about cooking pasta", "2026-03-01 11:00:00"),
        ]
    )
    pairs = similar_pairs(posts, SimilarityConfig())
    assert len(pairs) == 1
    assert not pairs.iloc[0][PairCol.SAME_ACCOUNT]
    assert pairs.iloc[0][PairCol.DT_SECONDS] == 30


def test_near_duplicate_ignores_self_copies() -> None:
    posts = make_posts(
        [
            ("1", "A", TEMPLATE, "2026-03-01 10:00:00"),
            ("1", "A", TEMPLATE, "2026-03-02 10:00:00"),
            ("2", "B", "Completely unrelated text about cooking pasta", "2026-03-01 11:00:00"),
        ]
    )
    result = NearDuplicateSignal().compute(posts)
    assert result.per_account.empty
    assert result.strength is Strength.MODERATE
    assert result.details["cluster_summary"].iloc[0]["n_accounts"] == 1


def test_near_duplicate_counts_partners() -> None:
    posts = make_posts(
        [
            ("1", "A", TEMPLATE, "2026-03-01 10:00:00"),
            ("2", "B", TEMPLATE, "2026-03-01 12:00:00"),
            ("3", "C", TEMPLATE, "2026-03-02 10:00:00"),
            ("3", "C", "Completely unrelated text about cooking pasta", "2026-03-03 10:00:00"),
        ]
    )
    result = NearDuplicateSignal().compute(posts).per_account.set_index("user_id")
    assert result.loc["1", "n_partners"] == 2
    assert result.loc["3", "score"] == pytest.approx(0.5)


def test_threshold_sensitivity_is_monotonic() -> None:
    from coordination.robustness import similarity_threshold_sensitivity

    posts = make_posts(
        [
            ("1", "A", TEMPLATE, "2026-03-01 10:00:00"),
            ("2", "B", TEMPLATE + " and dignity for all", "2026-03-01 11:00:00"),
            ("3", "C", TEMPLATE, "2026-03-01 12:00:00"),
        ]
    )
    table = similarity_threshold_sensitivity(posts, thresholds=(0.5, 0.9, 0.999))
    pairs = table["cross_account_pairs"].tolist()
    assert pairs == sorted(pairs, reverse=True)
    assert table.set_index("threshold").loc[0.9, "jaccard_vs_reference"] == 1.0
