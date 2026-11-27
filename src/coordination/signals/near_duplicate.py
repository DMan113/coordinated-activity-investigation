"""Cross-account text reuse: the same text posted by different accounts.

Strength is MODERATE. Shared text alone has organic explanations: users copy
slogans, repost viral captions and follow templates from campaigns they
genuinely support. Combined with timing or with shared idiosyncrasies (typos,
homoglyphs) it becomes much harder to explain.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Final

import networkx as nx
import pandas as pd

from coordination.config import SimilarityConfig
from coordination.schema import Col
from coordination.signals.base import Axis, ResultCol, SignalResult, Strength
from coordination.similarity import PairCol, similar_pairs


class ClusterCol:
    """Columns of the ``clusters`` and ``cluster_summary`` detail tables."""

    CLUSTER: Final = "cluster_id"
    N_POSTS: Final = "n_posts"
    N_ACCOUNTS: Final = "n_accounts"
    FIRST: Final = "first_post"
    LAST: Final = "last_post"
    EXAMPLE: Final = "example_text"


def text_clusters(posts: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """Assign posts to clusters of near-identical texts (connected components).

    Only posts that have at least one near-duplicate are returned.
    """
    graph: nx.Graph = nx.Graph()
    graph.add_edges_from(zip(pairs[PairCol.URL_A], pairs[PairCol.URL_B], strict=True))
    components = sorted(nx.connected_components(graph), key=len, reverse=True)
    membership = {url: i for i, comp in enumerate(components) for url in comp}
    clustered = posts[posts[Col.POST_URL].isin(membership)].copy()
    clustered[ClusterCol.CLUSTER] = clustered[Col.POST_URL].map(membership)
    return clustered


def summarize_clusters(clustered: pd.DataFrame) -> pd.DataFrame:
    """One row per cluster: size, number of accounts, time span, an example."""
    return (
        clustered.groupby(ClusterCol.CLUSTER)
        .agg(
            **{
                ClusterCol.N_POSTS: (Col.POST_URL, "size"),
                ClusterCol.N_ACCOUNTS: (Col.USER_ID, "nunique"),
                ClusterCol.FIRST: (Col.CREATED_AT, "min"),
                ClusterCol.LAST: (Col.CREATED_AT, "max"),
                ClusterCol.EXAMPLE: (Col.TEXT, "first"),
            }
        )
        .sort_values(ClusterCol.N_POSTS, ascending=False)
        .reset_index()
    )


def seeding_table(clustered: pd.DataFrame) -> pd.DataFrame:
    """Per account: shared texts it posted first (seeded) vs later (joined).

    Only clusters spanning several accounts count. "First" means first in the
    collected sample: the true origin may be outside it or deleted, so this is
    descriptive and does not enter the score.
    """
    shared = clustered.groupby(ClusterCol.CLUSTER)[Col.USER_ID].transform("nunique") > 1
    multi = clustered[shared].sort_values(Col.CREATED_AT)
    if multi.empty:
        return pd.DataFrame(columns=["n_seeded", "n_joined"])
    first = multi.groupby(ClusterCol.CLUSTER)[Col.USER_ID].first()
    participants = multi[[ClusterCol.CLUSTER, Col.USER_ID]].drop_duplicates()
    is_seed = (
        participants[Col.USER_ID].to_numpy()
        == first.loc[participants[ClusterCol.CLUSTER]].to_numpy()
    )
    return (
        participants.assign(seeded=is_seed, joined=~is_seed)
        .groupby(Col.USER_ID)[["seeded", "joined"]]
        .sum()
        .rename(columns={"seeded": "n_seeded", "joined": "n_joined"})
    )


@dataclass(frozen=True)
class NearDuplicateSignal:
    config: SimilarityConfig = field(default_factory=SimilarityConfig)
    name: str = "near_duplicate"
    axis: Axis = Axis.COORDINATION
    strength: Strength = Strength.MODERATE

    def compute(self, posts: pd.DataFrame) -> SignalResult:
        pairs = similar_pairs(posts, self.config)
        cross = pairs[~pairs[PairCol.SAME_ACCOUNT]]

        # Each post that has a near-copy published by another account.
        copied_posts = pd.concat(
            [
                cross[[PairCol.URL_A, PairCol.USER_A, PairCol.USER_B]].set_axis(
                    ["url", "user", "partner"], axis=1
                ),
                cross[[PairCol.URL_B, PairCol.USER_B, PairCol.USER_A]].set_axis(
                    ["url", "user", "partner"], axis=1
                ),
            ]
        )
        stats = copied_posts.groupby("user").agg(
            n_copied=("url", "nunique"), n_partners=("partner", "nunique")
        )
        stats = stats.join(posts.groupby(Col.USER_ID).size().rename("n_posts"))

        clustered = text_clusters(posts, pairs)
        seeding = seeding_table(clustered)
        stats = stats.join(seeding).fillna({"n_seeded": 0, "n_joined": 0})

        per_account = pd.DataFrame(
            {
                ResultCol.ACCOUNT: stats.index,
                ResultCol.SCORE: (stats["n_copied"] / stats["n_posts"]).to_numpy(),
                ResultCol.EVIDENCE: [
                    f"{c}/{n} posts have a near-copy from other accounts "
                    f"({p} partner accounts; first in {int(sd)} of {int(sd + j)} shared texts)"
                    for c, n, p, sd, j in zip(
                        stats["n_copied"],
                        stats["n_posts"],
                        stats["n_partners"],
                        stats["n_seeded"],
                        stats["n_joined"],
                        strict=True,
                    )
                ],
                "n_copied": stats["n_copied"].to_numpy(),
                "n_partners": stats["n_partners"].to_numpy(),
                "n_seeded": stats["n_seeded"].astype(int).to_numpy(),
                "n_joined": stats["n_joined"].astype(int).to_numpy(),
            }
        )

        details = {
            "pairs": pairs,
            "clusters": clustered[[Col.POST_URL, Col.USER_ID, ClusterCol.CLUSTER]],
            "cluster_summary": summarize_clusters(clustered),
        }
        return SignalResult(self.name, self.axis, self.strength, per_account, details)
