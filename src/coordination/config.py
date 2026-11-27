"""Analysis parameters. All thresholds live here, never inline in signal code."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class SimilarityConfig:
    """Character n-gram TF-IDF similarity between posts."""

    ngram_range: tuple[int, int] = (3, 5)
    # Short texts ("Eid Mubarak") match by coincidence; they are excluded.
    min_chars: int = 20
    # Cosine similarity at which two posts count as copies of one text.
    near_duplicate_threshold: float = 0.9


@dataclass(frozen=True)
class HomoglyphConfig:
    """Deliberate look-alike spellings of key terms (e.g. 'lran' for 'Iran')."""

    target_terms: tuple[str, ...] = ("iran",)
    # Characters commonly swapped for a target letter, mapped back to it.
    confusables: dict[str, str] = field(
        default_factory=lambda: {
            "l": "i",
            "1": "i",
            "|": "i",
            "0": "o",
            "а": "a",  # Cyrillic a
            "е": "e",  # Cyrillic e
            "о": "o",  # Cyrillic o
            "і": "i",  # Cyrillic i
            "р": "p",  # Cyrillic er
            "с": "c",  # Cyrillic es
        }
    )


@dataclass(frozen=True)
class TemporalConfig:
    """Co-posting of near-identical texts by different accounts within a time window."""

    # Windows (seconds) reported in the global test; the first one drives per-account scores.
    windows: tuple[int, ...] = (3600, 600, 60)
    # Close pairs of one account pair further apart than this are separate episodes.
    # A single episode is one coincidence, however many posts it contains.
    episode_gap_s: int = 2 * 3600
    n_permutations: int = 1000
    seed: int = 42


@dataclass(frozen=True)
class RelayConfig:
    """Account B repeatedly re-posting account A's texts after a stable delay."""

    # Delays below min_lag are the synchronised co-posting signal's territory.
    min_lag_s: int = 1800
    max_lag_s: int = 24 * 3600
    # Width of the sliding window in which delays must agree.
    window_s: int = 1800
    # Copies of one text by B closer than this are one event (a burst).
    burst_collapse_s: int = 600
    n_permutations: int = 500
    seed: int = 42


@dataclass(frozen=True)
class AutomationConfig:
    """Per-account traces of automated or non-human posting."""

    # Scheduled posting: share of timestamps at second :00 (chance = 1/60) and
    # gaps between consecutive posts that are exact multiples of an hour.
    hour_multiple_tolerance_s: int = 2
    # Bursts: runs of consecutive posts closer than this.
    burst_gap_s: int = 60
    min_burst_posts: int = 5
    # Hashtag shuffling: same hashtag set in a different order.
    min_hashtags: int = 3
    # Long active days: span between first and last post of a day.
    long_day_hours: float = 18.0
    min_posts_per_day: int = 3
    min_qualifying_days: int = 5


@dataclass(frozen=True)
class FingerprintConfig:
    """Rare artefacts shared between accounts (exact texts, hashtag sequences, ...)."""

    min_text_chars: int = 20
    # A single hashtag is a fingerprint only if this rare; common tags are topic, not trace.
    max_hashtag_accounts: int = 3
    # Artefacts used by more than this share of accounts carry no information.
    max_account_share: float = 0.5
    # Edges lighter than this are dropped before community detection. One rare
    # hashtag alone weighs at most log(N/2) ~ 2.9 for N = 38, so 3.0 requires at
    # least two kinds of shared artefact: topical overlap alone does not link.
    min_edge_weight: float = 3.0
    # Louvain is randomised: communities are kept only if stable across runs.
    louvain_runs: int = 100
    stability_threshold: float = 0.8
    seed: int = 42


@dataclass(frozen=True)
class IdProximityConfig:
    """Accounts created close together, judged by sequential platform IDs."""

    n_permutations: int = 2000
    seed: int = 42


@dataclass(frozen=True)
class ScoringConfig:
    """Turning signal outputs into evidence levels and an assessment per account."""

    # Tests (permutation / binomial) fire below this BH-adjusted q-value.
    alpha: float = 0.05
    # Share-based signals: the lower bound of a Jeffreys credible interval for the
    # share must exceed the signal's threshold. Small accounts get wide intervals,
    # so one post out of one is not "100%".
    credible_level: float = 0.90
    min_posts: int = 5
    share_thresholds: dict[str, float] = field(
        default_factory=lambda: {
            "homoglyph": 0.2,
            "near_duplicate": 0.2,
            "burst_posting": 0.1,
            "hashtag_shuffle": 0.1,
            "long_active_days": 0.3,
        }
    )
    # Synchronised pairs need this many separate episodes to count as STRONG.
    min_sync_episodes: int = 2
    # ID proximity: gap to a content partner smaller than this share of all gaps.
    id_gap_percentile: float = 0.1


@dataclass(frozen=True)
class AnalysisConfig:
    similarity: SimilarityConfig = field(default_factory=SimilarityConfig)
    homoglyph: HomoglyphConfig = field(default_factory=HomoglyphConfig)
    temporal: TemporalConfig = field(default_factory=TemporalConfig)
    automation: AutomationConfig = field(default_factory=AutomationConfig)
    relay: RelayConfig = field(default_factory=RelayConfig)
    fingerprint: FingerprintConfig = field(default_factory=FingerprintConfig)
    id_proximity: IdProximityConfig = field(default_factory=IdProximityConfig)
    scoring: ScoringConfig = field(default_factory=ScoringConfig)
