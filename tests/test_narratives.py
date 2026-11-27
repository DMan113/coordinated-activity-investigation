from __future__ import annotations

import pandas as pd
import pytest

from coordination.narratives import (
    agreement,
    annotation_sample,
    content_flags,
    load_labels,
    narrative_shares,
)
from test_signals import make_posts


def test_content_flags() -> None:
    posts = make_posts(
        [
            ("1", "A", "Iran suffers an attack #Mystery #AbandonedShip", "2026-03-01 10:00:00"),
            ("2", "B", "Please send me a star for supporting Iran", "2026-03-01 10:00:00"),
            ("3", "C", "missile launch #aivideo #USA", "2026-03-01 10:00:00"),
            ("4", "D", "Stars in the night sky over Tehran", "2026-03-01 10:00:00"),
        ]
    )
    flags = content_flags(posts).set_index("post_url")
    assert flags.loc["u0", "clickbait"]
    assert flags.loc["u1", "monetisation"]
    assert flags.loc["u2", "ai_disclosed"]
    assert not flags.loc["u3"].any()  # "stars" without a request is not monetisation


def test_load_labels_rejects_unknown(tmp_path) -> None:  # type: ignore[no-untyped-def]
    path = tmp_path / "labels.csv"
    pd.DataFrame({"post_url": ["u0"], "narrative": ["made_up"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="codebook"):
        load_labels(path)


def test_narrative_shares_sum_to_one() -> None:
    posts = make_posts(
        [("1", "A", "x", "2026-03-01 10:00:00"), ("2", "B", "y", "2026-03-01 10:00:00")]
    )
    labels = pd.DataFrame({"post_url": ["u0", "u1"], "narrative": ["protest_slogan", "unclear"]})
    shares = narrative_shares(posts, labels, pd.Series({"1": "g1", "2": "g1"}))
    assert shares["g1"].sum() == pytest.approx(1.0)


def test_agreement_and_sample() -> None:
    units = pd.DataFrame({"unit_id": range(10), "text": [f"t{i}" for i in range(10)]})
    sample = annotation_sample(units, n=5)
    assert len(sample) == 5
    assert (sample["analyst_label"] == "").all()
    same = pd.Series(["a", "b", "a"])
    assert agreement(same, same)["kappa"] == pytest.approx(1.0)
    assert agreement(same, pd.Series(["", "", ""]))["n"] == 0
