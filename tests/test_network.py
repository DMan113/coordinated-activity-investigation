from __future__ import annotations

import networkx as nx
import pandas as pd
import pytest

from coordination.config import FingerprintConfig
from coordination.signals import Axis, Signal, Strength
from coordination.signals.fingerprint import (
    FingerprintSignal,
    extract_fingerprints,
    fingerprint_edges,
    informative_fingerprints,
    stable_communities,
)
from coordination.signals.id_proximity import IdProximitySignal, id_series
from test_signals import TEMPLATE, make_posts


@pytest.mark.parametrize("signal", [FingerprintSignal(), IdProximitySignal()])
def test_protocol(signal: Signal) -> None:
    assert isinstance(signal, Signal)
    assert signal.axis is Axis.COORDINATION


def _fp_posts() -> pd.DataFrame:
    rare = TEMPLATE + " #RareTag #OtherTag"
    rows = [
        ("1", "A", rare, "2026-03-01 10:00:00"),
        ("2", "B", rare, "2026-03-01 11:00:00"),
    ]
    # Many accounts sharing a common tag: topic, not fingerprint.
    rows += [
        (str(k), f"U{k}", "hello world #iran #news", "2026-03-02 10:00:00") for k in range(3, 9)
    ]
    return make_posts(rows)


def test_common_hashtags_are_not_fingerprints() -> None:
    posts = _fp_posts()
    cfg = FingerprintConfig()
    info = informative_fingerprints(
        extract_fingerprints(posts, cfg), posts["user_id"].nunique(), cfg
    )
    assert "iran" not in set(info.loc[info["fp_type"] == "hashtag", "fp_value"])
    assert "raretag" in set(info["fp_value"])


def test_edge_weight_takes_one_artefact_per_type() -> None:
    posts = _fp_posts()
    cfg = FingerprintConfig()
    info = informative_fingerprints(
        extract_fingerprints(posts, cfg), posts["user_id"].nunique(), cfg
    )
    edges = fingerprint_edges(info).set_index(["user_id_a", "user_id_b"])
    ab = edges.loc[("1", "2")]
    # exact_text, hashtag_seq and hashtag (two rare tags, counted once as a type).
    assert ab["n_shared"] == 3


def test_stable_communities_on_two_cliques() -> None:
    graph = nx.Graph()
    for a, b in [("a", "b"), ("b", "c"), ("a", "c"), ("x", "y"), ("y", "z"), ("x", "z")]:
        graph.add_edge(a, b, weight=5.0)
    graph.add_edge("c", "x", weight=0.1)
    communities, _ = stable_communities(graph, runs=20, threshold=0.8, seed=0)
    assert sorted(map(sorted, communities)) == [["a", "b", "c"], ["x", "y", "z"]]


def test_id_series() -> None:
    assert id_series("61586255042680") == "14:615"
    assert id_series("100002648296428") == "15:100"


NOON = "2026-03-01 12:00:00"


def test_id_proximity_scores_close_content_partners() -> None:
    rows = [
        ("61500000000000", "A", TEMPLATE, "2026-03-01 10:00:00"),
        ("61500000000100", "B", TEMPLATE, "2026-03-01 11:00:00"),  # close ID, same text
        (
            "61590000000000",
            "C",
            "Completely unrelated text about cooking pasta",
            "2026-03-01 00:00:00",
        ),
        (
            "61540000000000",
            "D",
            "Another unrelated text about mountain hiking",
            "2026-03-01 00:00:00",
        ),
    ]
    result = IdProximitySignal().compute(make_posts(rows))
    scored = result.per_account.set_index("user_id")
    assert set(scored.index) == {"61500000000000", "61500000000100"}
    assert scored.loc["61500000000000", "score"] > 0.5
    assert result.strength is Strength.WEAK


def test_fingerprint_signal_end_to_end() -> None:
    rare_a = TEMPLATE + " variant one #TagOne #TagTwo"
    rare_b = TEMPLATE + " variant two #TagThree #TagFour"
    rows = [
        ("1", "A", rare_a, NOON),
        ("2", "B", rare_a, NOON),
        ("3", "C", rare_b, NOON),
        ("4", "D", rare_b, NOON),
    ]
    # Unrelated accounts make the shared artefacts rare.
    rows += [(str(k), f"U{k}", f"unrelated text number {k} about the weather", NOON)
             for k in range(5, 15)]  # fmt: skip
    result = FingerprintSignal().compute(make_posts(rows))
    table = result.per_account.set_index("user_id")
    assert set(table.index) == {"1", "2", "3", "4"}
    assert table.loc["1", "community"] == table.loc["2", "community"]
    assert table.loc["1", "community"] != table.loc["3", "community"]
    assert "B" in table.loc["1", "evidence"]
    assert table["score"].max() == pytest.approx(1.0)
