"""Figures build without errors on small inputs (layout is checked by eye in the notebook)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from coordination import plots
from coordination.narratives import NARRATIVES
from test_signals import make_posts


@pytest.fixture(autouse=True)
def _close_figures():  # type: ignore[no-untyped-def]
    yield
    plt.close("all")


def test_display_name_folds_and_explains() -> None:
    assert plots.display_name("𝐓𝐡𝐞  𝐇𝐮𝐦𝐚𝐧") == "The Human"
    assert "not I" in plots.display_name("lran")


def test_all_figures_build() -> None:
    days = pd.date_range("2026-03-01", periods=5, freq="D")
    daily = pd.DataFrame({"high": [1, 2, 3, 2, 1], "medium": 1, "not flagged": 0}, index=days)
    shares = pd.DataFrame({"high": 1 / len(NARRATIVES), "not flagged": 1 / len(NARRATIVES)},
                          index=list(NARRATIVES))  # fmt: skip
    edges = pd.DataFrame(
        {"user_id_a": ["a", "b", "x"], "user_id_b": ["b", "c", "y"], "weight": [5.0, 4.0, 6.0]}
    )
    accounts = pd.DataFrame(
        {"user_name": ["A", "B", "C", "X", "lran"], "group": ["high", "medium", "not flagged",
         "high", "high"], "n_posts": [10, 5, 3, 8, 2]},
        index=["a", "b", "c", "x", "y"],
    )  # fmt: skip
    engagement = accounts.assign(share=[0.4, 0.3, 0.1, 0.1, 0.1])
    posts = make_posts([("a", "A", "x", f"2026-03-0{d} 09:18:00") for d in range(1, 6)])

    figures = [
        plots.timeline(daily, {"2026-03-02": "event"}, "2026-03-01"),
        plots.narrative_shares(shares),
        plots.fingerprint_network(edges, accounts, 3.0),
        plots.null_distribution(np.array([1, 2, 2, 3, 4]), 6, "count"),
        plots.engagement_concentration(engagement),
        plots.posting_clock(posts, "a"),
    ]
    assert all(isinstance(f, Figure) for f in figures)
