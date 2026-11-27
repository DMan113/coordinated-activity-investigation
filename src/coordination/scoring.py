"""From signal outputs to an assessment per account.

Two steps, both rule-based so a reviewer can check every flag by hand:

1. **Grading.** Each signal's output is turned into an evidence *level* per
   account: the signal's declared strength if it fires, otherwise nothing.
   "Fires" depends on what the signal measures:

   * tests (permutation, binomial): BH-adjusted q below ``alpha``;
   * shares of an account's posts: the lower bound of a Jeffreys credible
     interval above the signal's threshold, with a minimum number of posts.
     A small account gets a wide interval, so 1 post out of 1 is not "100%";
   * synchronised pairs: STRONG only with repeated episodes, one episode is WEAK;
   * sub-group membership: MODERATE, but WEAK for accounts with very few posts.

2. **Assessment.** Levels are combined per axis (coordination, authenticity):

   * ``high``: a STRONG coordination signal, or MODERATE+ evidence on *both* axes;
   * ``medium (coordination)`` / ``medium (authenticity)``: MODERATE+ on one axis;
   * ``low``: WEAK signals only;
   * ``none``.

No weighted sums: different signals measure different things on different
scales, and a sum would hide which evidence drives a flag.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Final

import pandas as pd
from scipy.stats import beta

from coordination.config import ScoringConfig
from coordination.schema import Col
from coordination.signals.base import Axis, ResultCol, SignalResult, Strength

_RANK: Final = {None: 0, Strength.WEAK: 1, Strength.MODERATE: 2, Strength.STRONG: 3}


class GradeCol:
    ACCOUNT: Final = ResultCol.ACCOUNT
    SIGNAL: Final = "signal"
    AXIS: Final = "axis"
    LEVEL: Final = "level"
    EVIDENCE: Final = "evidence"


Grader = Callable[[SignalResult, pd.DataFrame, ScoringConfig], pd.DataFrame]
"""(result, accounts, config) -> rows with ACCOUNT, LEVEL (Strength) and EVIDENCE.

``accounts`` is indexed by account id with columns ``n_posts`` and ``user_name``.
"""


def share_lower_bound(k: int, n: int, level: float) -> float:
    """Lower end of the central Jeffreys credible interval for a share k/n."""
    if n == 0:
        return 0.0
    return float(beta.ppf((1 - level) / 2, k + 0.5, n - k + 0.5))


def _share_grader(count_column: str, total: str | None = None) -> Grader:
    """Grade a share-of-posts signal. ``total`` names a per-row denominator column."""

    def grade(result: SignalResult, accounts: pd.DataFrame, cfg: ScoringConfig) -> pd.DataFrame:
        table = result.per_account
        if table.empty:
            return _empty()
        threshold = cfg.share_thresholds[result.name]
        rows = []
        for _, row in table.iterrows():
            n = int(row[total]) if total else int(accounts.at[row[ResultCol.ACCOUNT], "n_posts"])
            k = round(float(row[count_column]))
            lower = share_lower_bound(k, n, cfg.credible_level)
            fires = n >= cfg.min_posts and lower > threshold
            rows.append(
                {
                    GradeCol.ACCOUNT: row[ResultCol.ACCOUNT],
                    GradeCol.LEVEL: result.strength if fires else None,
                    GradeCol.EVIDENCE: f"{row[ResultCol.EVIDENCE]} [share >= {lower:.2f}]",
                }
            )
        return pd.DataFrame(rows)

    return grade


def _q_grader(result: SignalResult, _: pd.DataFrame, cfg: ScoringConfig) -> pd.DataFrame:
    table = result.per_account
    if table.empty:
        return _empty()
    return pd.DataFrame(
        {
            GradeCol.ACCOUNT: table[ResultCol.ACCOUNT],
            GradeCol.LEVEL: [result.strength if q < cfg.alpha else None for q in table["q_value"]],
            GradeCol.EVIDENCE: table[ResultCol.EVIDENCE],
        }
    )


def _pair_rows(
    pairs: pd.DataFrame,
    accounts: pd.DataFrame,
    level_of: Callable[[pd.Series], Strength | None],
    describe: str,
) -> pd.DataFrame:
    """Both accounts of every significant pair get the pair's level."""
    rows = []
    for _, pair in pairs.iterrows():
        level = level_of(pair)
        if level is None:
            continue
        for me, other in (("user_id_a", "user_id_b"), ("user_id_b", "user_id_a")):
            rows.append(
                {
                    GradeCol.ACCOUNT: pair[me],
                    GradeCol.LEVEL: level,
                    GradeCol.EVIDENCE: describe.format(
                        other=accounts.at[pair[other], "user_name"], **pair.to_dict()
                    ),
                }
            )
    return pd.DataFrame(rows) if rows else _empty()


def _sync_grader(result: SignalResult, accounts: pd.DataFrame, cfg: ScoringConfig) -> pd.DataFrame:
    pairs = result.details["account_pair_test"]

    def level(pair: pd.Series) -> Strength | None:
        if pair["q_value"] >= cfg.alpha:
            return None
        return Strength.STRONG if pair["episodes"] >= cfg.min_sync_episodes else Strength.WEAK

    return _pair_rows(
        pairs,
        accounts,
        level,
        "near-copies within 1h of {other} beyond chance "
        "({observed} posts, {episodes:.0f} episodes on {days:.0f} days, q={q_value:.3f})",
    )


def _relay_grader(result: SignalResult, accounts: pd.DataFrame, cfg: ScoringConfig) -> pd.DataFrame:
    pairs = result.details["tested_pairs"]
    return _pair_rows(
        pairs,
        accounts,
        lambda p: result.strength if p["q_value"] < cfg.alpha else None,
        "re-posts with stable delay ({observed} events, {distinct_texts} texts, q={q_value:.3f})",
    )


def _community_grader(
    result: SignalResult, accounts: pd.DataFrame, cfg: ScoringConfig
) -> pd.DataFrame:
    """Membership of a stable sub-group; accounts with very few posts count as WEAK."""
    table = result.per_account
    if table.empty:
        return _empty()

    def level(account: str, community: object) -> Strength | None:
        if pd.isna(community):
            return None
        enough = accounts.at[account, "n_posts"] >= cfg.min_posts
        return result.strength if enough else Strength.WEAK

    return pd.DataFrame(
        {
            GradeCol.ACCOUNT: table[ResultCol.ACCOUNT],
            GradeCol.LEVEL: [
                level(a, c)
                for a, c in zip(table[ResultCol.ACCOUNT], table["community"], strict=True)
            ],
            GradeCol.EVIDENCE: [
                f"{e}; stable sub-group #{int(c)}" if pd.notna(c) else e
                for e, c in zip(table[ResultCol.EVIDENCE], table["community"], strict=True)
            ],
        }
    )


def _id_grader(result: SignalResult, _: pd.DataFrame, cfg: ScoringConfig) -> pd.DataFrame:
    table = result.per_account
    if table.empty:
        return _empty()
    return pd.DataFrame(
        {
            GradeCol.ACCOUNT: table[ResultCol.ACCOUNT],
            GradeCol.LEVEL: [
                result.strength if s >= 1 - cfg.id_gap_percentile else None
                for s in table[ResultCol.SCORE]
            ],
            GradeCol.EVIDENCE: table[ResultCol.EVIDENCE],
        }
    )


GRADERS: Final[dict[str, Grader]] = {
    "near_duplicate": _share_grader("n_copied"),
    "temporal_sync": _sync_grader,
    "relay": _relay_grader,
    "fingerprint_network": _community_grader,
    "id_proximity": _id_grader,
    "homoglyph": _share_grader("n_hits"),
    "scheduled_posting": _q_grader,
    "burst_posting": _share_grader("posts_in_bursts"),
    "hashtag_shuffle": _share_grader("reordered_posts"),
    "long_active_days": _share_grader("long_days_min", total="qualifying_days"),
}


def grade(
    results: dict[str, SignalResult], posts: pd.DataFrame, cfg: ScoringConfig
) -> pd.DataFrame:
    """Long table: one row per (account, signal) the signal has an opinion about."""
    accounts = posts.groupby(Col.USER_ID).agg(
        n_posts=(Col.USER_ID, "size"), user_name=(Col.USER_NAME, "first")
    )
    frames = []
    for name, result in results.items():
        grader = GRADERS.get(name, _q_grader)
        graded = grader(result, accounts, cfg)
        if graded.empty:
            continue
        # One row per account and signal: keep the strongest level.
        graded = (
            graded.assign(_rank=graded[GradeCol.LEVEL].map(_RANK))
            .sort_values("_rank", ascending=False)
            .drop_duplicates(GradeCol.ACCOUNT)
            .drop(columns="_rank")
        )
        frames.append(graded.assign(**{GradeCol.SIGNAL: name, GradeCol.AXIS: result.axis}))
    return pd.concat(frames, ignore_index=True) if frames else _empty()


def assess(grades: pd.DataFrame, accounts: pd.Index) -> pd.DataFrame:
    """Combine levels per axis into one assessment per account."""
    fired = grades[grades[GradeCol.LEVEL].notna()]
    rows = []
    for account in accounts:
        mine = fired[fired[GradeCol.ACCOUNT] == account]
        coord = _max_level(mine[mine[GradeCol.AXIS] == Axis.COORDINATION])
        auth = _max_level(mine[mine[GradeCol.AXIS] == Axis.AUTHENTICITY])
        rows.append(
            {
                GradeCol.ACCOUNT: account,
                "assessment": _assessment(coord, auth),
                "coordination_level": coord.value if coord else "none",
                "authenticity_level": auth.value if auth else "none",
                "signals_fired": "; ".join(
                    f"{s} ({lvl.value})"
                    for s, lvl in zip(mine[GradeCol.SIGNAL], mine[GradeCol.LEVEL], strict=True)
                ),
                "evidence": " | ".join(mine[GradeCol.EVIDENCE]),
            }
        )
    return pd.DataFrame(rows)


def _max_level(rows: pd.DataFrame) -> Strength | None:
    levels = list(rows[GradeCol.LEVEL])
    return max(levels, key=lambda s: _RANK[s]) if levels else None


def _assessment(coord: Strength | None, auth: Strength | None) -> str:
    moderate = _RANK[Strength.MODERATE]
    if coord is Strength.STRONG or (_RANK[coord] >= moderate and _RANK[auth] >= moderate):
        return "high"
    if _RANK[coord] >= moderate:
        return "medium (coordination)"
    if _RANK[auth] >= moderate:
        return "medium (authenticity)"
    if coord or auth:
        return "low"
    return "none"


def _empty() -> pd.DataFrame:
    return pd.DataFrame(columns=[GradeCol.ACCOUNT, GradeCol.LEVEL, GradeCol.EVIDENCE])
