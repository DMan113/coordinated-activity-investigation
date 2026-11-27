"""Sensitivity of findings to analyst-chosen parameters.

A conclusion that flips when a threshold moves a little is an artefact of the
threshold. These helpers recompute key quantities over a grid of values so
the report can show which findings are stable.
"""

from __future__ import annotations

from dataclasses import replace

import pandas as pd

from coordination.config import FingerprintConfig, ScoringConfig, SimilarityConfig
from coordination.schema import Col
from coordination.scoring import GradeCol, assess, grade
from coordination.signals.base import SignalResult
from coordination.signals.fingerprint import FingerprintSignal
from coordination.signals.near_duplicate import ClusterCol, text_clusters
from coordination.similarity import PairCol, similar_pairs


def similarity_threshold_sensitivity(
    posts: pd.DataFrame,
    thresholds: tuple[float, ...] = (0.8, 0.85, 0.9, 0.95),
    base: SimilarityConfig | None = None,
    reference: float = 0.9,
) -> pd.DataFrame:
    """Key text-reuse quantities for each similarity threshold.

    ``jaccard_vs_reference`` compares the set of accounts with cross-account
    copies to the set at the reference threshold: 1.0 means the same accounts.
    """
    base = base or SimilarityConfig()
    low = min(*thresholds, reference)
    # Pairs are computed once at the lowest threshold and filtered upwards.
    all_pairs = similar_pairs(posts, replace(base, near_duplicate_threshold=low))

    def accounts_at(t: float) -> set[str]:
        cross = all_pairs[(all_pairs[PairCol.SIMILARITY] >= t) & ~all_pairs[PairCol.SAME_ACCOUNT]]
        return set(cross[PairCol.USER_A]) | set(cross[PairCol.USER_B])

    ref_accounts = accounts_at(reference)
    rows = []
    for t in thresholds:
        pairs = all_pairs[all_pairs[PairCol.SIMILARITY] >= t]
        cross = pairs[~pairs[PairCol.SAME_ACCOUNT]]
        clustered = text_clusters(posts, pairs)
        per_cluster = clustered.groupby(ClusterCol.CLUSTER)["user_id"].nunique()
        accounts = accounts_at(t)
        union = accounts | ref_accounts
        rows.append(
            {
                "threshold": t,
                "cross_account_pairs": len(cross),
                "posts_with_cross_copy": len(set(cross[PairCol.URL_A]) | set(cross[PairCol.URL_B])),
                "accounts_with_cross_copy": len(accounts),
                "multi_account_clusters": int((per_cluster > 1).sum()),
                "largest_cluster_accounts": int(per_cluster.max()) if len(per_cluster) else 0,
                "jaccard_vs_reference": len(accounts & ref_accounts) / len(union) if union else 1.0,
            }
        )
    return pd.DataFrame(rows)


FLAGGED: tuple[str, ...] = ("high", "medium (coordination)", "medium (authenticity)")


def assessment_sensitivity(
    posts: pd.DataFrame,
    results: dict[str, SignalResult],
    variants: dict[str, ScoringConfig],
    fingerprint_variants: dict[str, FingerprintConfig] | None = None,
    base: str = "base",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Re-grade the same signal results under alternative scoring rules.

    Signals are computed once; only the cheap grading step is repeated, plus
    the fingerprint network when its edge threshold varies. Returns a summary
    per variant and, per account, the share of variants in which it is flagged.
    """
    accounts = pd.Index(posts[Col.USER_ID].unique())
    runs: dict[str, pd.DataFrame] = {}
    for name, cfg in variants.items():
        runs[name] = assess(grade(results, posts, cfg), accounts).set_index(GradeCol.ACCOUNT)
    for name, fp_cfg in (fingerprint_variants or {}).items():
        swapped = {**results, "fingerprint_network": FingerprintSignal(fp_cfg).compute(posts)}
        runs[name] = assess(grade(swapped, posts, variants[base]), accounts).set_index(
            GradeCol.ACCOUNT
        )

    base_flagged = set(runs[base].index[runs[base]["assessment"].isin(FLAGGED)])
    rows = []
    for name, table in runs.items():
        flagged = set(table.index[table["assessment"].isin(FLAGGED)])
        union = flagged | base_flagged
        rows.append(
            {
                "variant": name,
                "high": int((table["assessment"] == "high").sum()),
                "medium": int(table["assessment"].str.startswith("medium").sum()),
                "flagged": len(flagged),
                "jaccard_vs_base": len(flagged & base_flagged) / len(union) if union else 1.0,
            }
        )
    flagged_matrix = pd.DataFrame(
        {name: table["assessment"].isin(FLAGGED) for name, table in runs.items()}
    )
    high_matrix = pd.DataFrame(
        {name: table["assessment"] == "high" for name, table in runs.items()}
    )
    stability = pd.DataFrame(
        {
            "base_assessment": runs[base]["assessment"],
            "flagged_share": flagged_matrix.mean(axis=1),
            "high_share": high_matrix.mean(axis=1),
        }
    )
    return pd.DataFrame(rows), stability.sort_values("flagged_share", ascending=False)


def default_scoring_variants(base: ScoringConfig | None = None) -> dict[str, ScoringConfig]:
    """One-at-a-time perturbations of the scoring rules around the defaults."""
    b = base or ScoringConfig()

    def scaled(factor: float) -> dict[str, float]:
        return {k: v * factor for k, v in b.share_thresholds.items()}

    return {
        "base": b,
        "alpha 0.01": replace(b, alpha=0.01),
        "alpha 0.10": replace(b, alpha=0.10),
        "share thresholds x0.5": replace(b, share_thresholds=scaled(0.5)),
        "share thresholds x1.5": replace(b, share_thresholds=scaled(1.5)),
        "min posts 3": replace(b, min_posts=3),
        "min posts 10": replace(b, min_posts=10),
        "credible level 0.80": replace(b, credible_level=0.80),
        "credible level 0.95": replace(b, credible_level=0.95),
        "sync episodes 1": replace(b, min_sync_episodes=1),
        "sync episodes 3": replace(b, min_sync_episodes=3),
    }


def default_fingerprint_variants() -> dict[str, FingerprintConfig]:
    return {
        "fingerprint edge 2.0": FingerprintConfig(min_edge_weight=2.0),
        "fingerprint edge 4.0": FingerprintConfig(min_edge_weight=4.0),
    }
