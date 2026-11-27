"""Network of accounts linked by rare shared artefacts ("fingerprints").

A popular text shared by many accounts says little about who is connected to
whom: anyone could have copied it. A *rare* artefact says much more: an exact
sub-variant of a template, the same hashtag sequence, the same misspelling.
Accounts that share it most likely took it from the same source.

Fingerprint types:

* ``exact_text``: the full text, verbatim (invisible characters removed).
* ``hashtag_seq``: hashtags in their written order and case.
* ``hashtag``: a single hashtag, only if used by very few accounts; common
  tags describe the topic, not a trace.

Look-alike spellings (``freelran``) are deliberately *not* a fingerprint type:
they are already the homoglyph signal on the authenticity axis, and counting
the same observation on both axes would double it. A hashtag sequence that
contains one still carries it as part of a larger artefact.

Weighting: each artefact gets an inverse document frequency over accounts,
``log(N / df)``. Types are correlated (an exact text implies its hashtag
sequence), so for a pair of accounts only the strongest artefact of each type
counts, and the types are summed.

Caveat for the report: rarity is measured inside a sample collected around
this very cluster. In-sample IDF therefore *understates* how rare the
cluster's own artefacts are on the platform.

Strength is MODERATE: a shared rare artefact proves a shared source, not
shared control. Its main value is structural: it shows which accounts form
tight sub-groups.
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field
from typing import Final

import networkx as nx
import numpy as np
import pandas as pd

from coordination.config import FingerprintConfig
from coordination.normalize import TextCol, strip_invisible
from coordination.schema import Col
from coordination.signals.base import Axis, ResultCol, SignalResult, Strength

_HASHTAG_RAW: Final = re.compile(r"#\w+")


class FpCol:
    TYPE: Final = "fp_type"
    VALUE: Final = "fp_value"
    N_ACCOUNTS: Final = "n_accounts"
    IDF: Final = "idf"


def extract_fingerprints(posts: pd.DataFrame, config: FingerprintConfig) -> pd.DataFrame:
    """One row per (account, fingerprint), before any rarity filtering."""
    rows: list[tuple[str, str, str]] = []
    for account, text, tags in zip(
        posts[Col.USER_ID],
        posts[Col.TEXT].fillna(""),
        posts[TextCol.HASHTAGS],
        strict=True,
    ):
        raw = strip_invisible(text).strip()
        if len(raw) >= config.min_text_chars:
            rows.append((account, "exact_text", raw))
        if len(tags) >= 2:
            rows.append((account, "hashtag_seq", " ".join(_HASHTAG_RAW.findall(raw))))
        rows.extend((account, "hashtag", t) for t in tags)
    return pd.DataFrame(rows, columns=[Col.USER_ID, FpCol.TYPE, FpCol.VALUE]).drop_duplicates()


def informative_fingerprints(
    fingerprints: pd.DataFrame, n_accounts: int, config: FingerprintConfig
) -> pd.DataFrame:
    """Keep artefacts shared by 2+ accounts but not by most; attach IDF."""
    df = fingerprints.groupby([FpCol.TYPE, FpCol.VALUE])[Col.USER_ID].nunique()
    out = fingerprints.join(df.rename(FpCol.N_ACCOUNTS), on=[FpCol.TYPE, FpCol.VALUE])
    keep = (out[FpCol.N_ACCOUNTS] >= 2) & (
        out[FpCol.N_ACCOUNTS] <= config.max_account_share * n_accounts
    )
    keep &= ~(
        (out[FpCol.TYPE] == "hashtag") & (out[FpCol.N_ACCOUNTS] > config.max_hashtag_accounts)
    )
    out = out[keep].copy()
    out[FpCol.IDF] = np.log(n_accounts / out[FpCol.N_ACCOUNTS])
    return out.reset_index(drop=True)


def fingerprint_edges(informative: pd.DataFrame) -> pd.DataFrame:
    """Account pairs with weight = sum over types of the rarest shared artefact."""
    rows: list[tuple[str, str, str, str, float]] = []
    for (fp_type, value), group in informative.groupby([FpCol.TYPE, FpCol.VALUE]):
        accounts = sorted(group[Col.USER_ID].unique())
        idf = float(group[FpCol.IDF].iloc[0])
        rows.extend((a, b, fp_type, value, idf) for a, b in itertools.combinations(accounts, 2))
    shared = pd.DataFrame(
        rows, columns=["user_id_a", "user_id_b", FpCol.TYPE, FpCol.VALUE, FpCol.IDF]
    )
    if shared.empty:
        return pd.DataFrame(columns=["user_id_a", "user_id_b", "weight", "n_shared", "strongest"])
    best = (
        shared.sort_values(FpCol.IDF, ascending=False)
        .groupby(["user_id_a", "user_id_b", FpCol.TYPE], as_index=False)
        .first()
    )
    return (
        best.groupby(["user_id_a", "user_id_b"])
        .agg(
            weight=(FpCol.IDF, "sum"),
            n_shared=(FpCol.TYPE, "size"),
            strongest=(FpCol.TYPE, lambda t: ", ".join(sorted(t))),
        )
        .reset_index()
        .sort_values("weight", ascending=False, ignore_index=True)
    )


def stable_communities(
    graph: nx.Graph, runs: int, threshold: float, seed: int
) -> tuple[list[set[str]], pd.DataFrame]:
    """Communities that Louvain reproduces in at least ``threshold`` of ``runs``.

    Returns the communities (connected components of the "usually together"
    relation, size 2+) and the pairwise co-assignment frequencies.
    """
    nodes = sorted(graph.nodes)
    index = {n: i for i, n in enumerate(nodes)}
    together = np.zeros((len(nodes), len(nodes)))
    rng = np.random.default_rng(seed)
    for _ in range(runs):
        partition = nx.community.louvain_communities(
            graph, weight="weight", seed=int(rng.integers(1 << 31))
        )
        for community in partition:
            ids = [index[n] for n in community]
            together[np.ix_(ids, ids)] += 1
    together /= runs

    stable: nx.Graph = nx.Graph()
    stable.add_nodes_from(nodes)
    rows = []
    for i, j in zip(*np.triu_indices(len(nodes), k=1), strict=True):
        if together[i, j] > 0:
            rows.append((nodes[i], nodes[j], together[i, j]))
        if together[i, j] >= threshold:
            stable.add_edge(nodes[i], nodes[j])
    communities = [c for c in nx.connected_components(stable) if len(c) > 1]
    communities.sort(key=len, reverse=True)
    coassignment = pd.DataFrame(rows, columns=["user_id_a", "user_id_b", "share_of_runs"])
    return communities, coassignment


@dataclass(frozen=True)
class FingerprintSignal:
    config: FingerprintConfig = field(default_factory=FingerprintConfig)
    name: str = "fingerprint_network"
    axis: Axis = Axis.COORDINATION
    strength: Strength = Strength.MODERATE

    def compute(self, posts: pd.DataFrame) -> SignalResult:
        cfg = self.config
        n_accounts = posts[Col.USER_ID].nunique()
        informative = informative_fingerprints(extract_fingerprints(posts, cfg), n_accounts, cfg)
        edges = fingerprint_edges(informative)
        kept = edges[edges["weight"] >= cfg.min_edge_weight]

        graph: nx.Graph = nx.Graph()
        graph.add_weighted_edges_from(
            kept[["user_id_a", "user_id_b", "weight"]].itertuples(index=False)
        )
        communities, coassignment = (
            stable_communities(graph, cfg.louvain_runs, cfg.stability_threshold, cfg.seed)
            if graph.number_of_edges()
            else ([], pd.DataFrame())
        )
        membership = {acc: k for k, comm in enumerate(communities) for acc in comm}

        names = posts.groupby(Col.USER_ID)[Col.USER_NAME].first()
        strength = pd.Series(dict(graph.degree(weight="weight")), dtype=float)
        partners = pd.Series(dict(graph.degree()), dtype=float)
        rows = []
        for account in strength.index:
            mine = kept[(kept["user_id_a"] == account) | (kept["user_id_b"] == account)]
            top = mine.iloc[0]
            other = top["user_id_b"] if top["user_id_a"] == account else top["user_id_a"]
            rows.append(
                {
                    ResultCol.ACCOUNT: account,
                    ResultCol.SCORE: strength[account] / strength.max(),
                    ResultCol.EVIDENCE: (
                        f"shares rare artefacts with {int(partners[account])} accounts; "
                        f"strongest link to {names[other]} ({top['strongest']})"
                    ),
                    "weighted_degree": strength[account],
                    "partners": int(partners[account]),
                    "community": membership.get(account),
                }
            )
        per_account = pd.DataFrame(rows)
        details = {
            "fingerprints": informative,
            "edges": edges,
            "coassignment": coassignment,
            "communities": pd.DataFrame(
                [(k, acc) for k, comm in enumerate(communities) for acc in sorted(comm)],
                columns=["community", Col.USER_ID],
            ),
        }
        return SignalResult(self.name, self.axis, self.strength, per_account, details)
