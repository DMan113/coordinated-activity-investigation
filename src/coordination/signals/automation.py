"""Per-account traces of automated or non-human posting (authenticity axis).

None of these signals involves other accounts, so none of them is evidence of
coordination by itself. They describe *how* an account publishes.

Caveat that applies to all of them: the dataset holds topic-matching posts
only, not full account timelines. Missing posts can hide activity but cannot
create it, so signals built on observed activity (bursts, long days, exact
timestamps) are robust, while anything built on observed *gaps* is not.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from coordination.config import AutomationConfig
from coordination.normalize import TextCol
from coordination.schema import Col
from coordination.signals.base import Axis, ResultCol, SignalResult, Strength
from coordination.stats import benjamini_hochberg

_HOUR = 3600
_CHANCE_ZERO_SECOND = 1 / 60


def _sorted_times(posts: pd.DataFrame) -> pd.core.groupby.SeriesGroupBy:
    return posts.sort_values(Col.CREATED_AT).groupby(Col.USER_ID)[Col.CREATED_AT]


@dataclass(frozen=True)
class ScheduledPostingSignal:
    """Timestamps that look set by a scheduler rather than by a click.

    Two traces: a surplus of posts at second :00 (a human click lands on :00
    one time in 60) and gaps between consecutive posts that are exact
    multiples of an hour. Both are tested with a one-sided binomial test and
    adjusted across accounts with Benjamini-Hochberg.

    MODERATE: schedulers such as Meta Business Suite are legitimate tools used
    by authentic pages. The trace shows automation, not deception.
    """

    config: AutomationConfig = field(default_factory=AutomationConfig)
    name: str = "scheduled_posting"
    axis: Axis = Axis.AUTHENTICITY
    strength: Strength = Strength.MODERATE

    def compute(self, posts: pd.DataFrame) -> SignalResult:
        tol = self.config.hour_multiple_tolerance_s
        # Probability that a gap of an hour or more falls within +-tol of a whole hour.
        chance_hour_multiple = (2 * tol + 1) / _HOUR

        rows = []
        for account, times in _sorted_times(posts):
            n = len(times)
            zero_second = int((times.dt.second == 0).sum())
            gaps = times.diff().dt.total_seconds().dropna().to_numpy()
            long_gaps = gaps[gaps >= _HOUR - tol]
            off = np.abs(long_gaps - np.round(long_gaps / _HOUR) * _HOUR)
            exact = int((off <= tol).sum())
            p_zero = binomtest(zero_second, n, _CHANCE_ZERO_SECOND, alternative="greater").pvalue
            p_exact = (
                binomtest(exact, len(long_gaps), chance_hour_multiple, alternative="greater").pvalue
                if len(long_gaps)
                else 1.0
            )
            rows.append(
                {
                    ResultCol.ACCOUNT: account,
                    "n_posts": n,
                    "zero_second": zero_second,
                    "hour_multiple_gaps": exact,
                    "n_long_gaps": len(long_gaps),
                    # Two tests per account: Bonferroni within the account.
                    "p_value": min(1.0, 2 * min(p_zero, p_exact)),
                }
            )
        table = pd.DataFrame(rows)
        table["q_value"] = benjamini_hochberg(table["p_value"])
        table[ResultCol.SCORE] = 1.0 - table["q_value"]
        table[ResultCol.EVIDENCE] = [
            f"{z}/{n} posts at second :00 (chance {n / 60:.1f}); "
            f"{e}/{g} gaps of 1h+ are whole hours; q={q:.3g}"
            for z, n, e, g, q in zip(
                table["zero_second"],
                table["n_posts"],
                table["hour_multiple_gaps"],
                table["n_long_gaps"],
                table["q_value"],
                strict=True,
            )
        ]
        flagged = table[table["q_value"] < 1.0]
        return SignalResult(
            self.name, self.axis, self.strength, flagged.reset_index(drop=True), {"all": table}
        )


def burst_runs(times: pd.Series, max_gap_s: int) -> list[int]:
    """Lengths (in posts) of runs where consecutive posts are at most ``max_gap_s`` apart."""
    close = (times.sort_values().diff().dt.total_seconds() <= max_gap_s).to_numpy()[1:]
    runs, current = [], 1
    for is_close in close:
        if is_close:
            current += 1
        else:
            if current > 1:
                runs.append(current)
            current = 1
    if current > 1:
        runs.append(current)
    return runs


@dataclass(frozen=True)
class BurstPostingSignal:
    """Runs of posts seconds apart, e.g. a new post every 30-40 seconds.

    MODERATE: bulk uploading is unusual for a person browsing a feed, but
    page managers do batch-upload. Robust to the topic filter: missing posts
    can only make bursts look shorter.
    """

    config: AutomationConfig = field(default_factory=AutomationConfig)
    name: str = "burst_posting"
    axis: Axis = Axis.AUTHENTICITY
    strength: Strength = Strength.MODERATE

    def compute(self, posts: pd.DataFrame) -> SignalResult:
        rows = []
        for account, times in _sorted_times(posts):
            runs = [
                r
                for r in burst_runs(times, self.config.burst_gap_s)
                if r >= self.config.min_burst_posts
            ]
            if runs:
                in_bursts = sum(runs)
                rows.append(
                    {
                        ResultCol.ACCOUNT: account,
                        ResultCol.SCORE: in_bursts / len(times),
                        ResultCol.EVIDENCE: (
                            f"{in_bursts}/{len(times)} posts in {len(runs)} bursts "
                            f"(<= {self.config.burst_gap_s}s apart, longest {max(runs)} posts)"
                        ),
                        "n_bursts": len(runs),
                        "posts_in_bursts": in_bursts,
                        "longest_burst": max(runs),
                    }
                )
        return SignalResult(self.name, self.axis, self.strength, _frame(rows), {})


@dataclass(frozen=True)
class HashtagShuffleSignal:
    """The same set of hashtags reused in a different order.

    Reordering is a cheap way to make reposts look distinct to duplicate
    filters. A person reusing their tags usually pastes them as they were.
    MODERATE: suggests deliberate variation, but a person can also retype.
    """

    config: AutomationConfig = field(default_factory=AutomationConfig)
    name: str = "hashtag_shuffle"
    axis: Axis = Axis.AUTHENTICITY
    strength: Strength = Strength.MODERATE

    def compute(self, posts: pd.DataFrame) -> SignalResult:
        tagged = posts[posts[TextCol.HASHTAGS].map(len) >= self.config.min_hashtags]
        rows = []
        for account, group in tagged.groupby(Col.USER_ID):
            reordered = 0
            for _, same_set in group.groupby(TextCol.HASHTAG_SIGNATURE):
                orders = same_set[TextCol.HASHTAGS].value_counts()
                # Posts not using the account's most common order for this set.
                reordered += int(orders.sum() - orders.iloc[0])
            if reordered:
                n_total = int((posts[Col.USER_ID] == account).sum())
                rows.append(
                    {
                        ResultCol.ACCOUNT: account,
                        ResultCol.SCORE: reordered / n_total,
                        ResultCol.EVIDENCE: (
                            f"{reordered}/{n_total} posts repeat an earlier hashtag set "
                            "in a different order"
                        ),
                        "reordered_posts": reordered,
                    }
                )
        return SignalResult(self.name, self.axis, self.strength, _frame(rows), {})


def long_day_share(
    times: pd.Series, offset_h: int, cfg: AutomationConfig
) -> tuple[float, int, float] | None:
    """Share of qualifying days spanning ``long_day_hours``+, with days starting at ``offset_h``.

    Returns (share, qualifying days, median span) or None if there are too few days.
    """
    day = (times - pd.Timedelta(hours=offset_h)).dt.date
    # The first and last observed days are cut by the start/end of the sample.
    complete = (day != day.min()) & (day != day.max())
    by_day = times[complete].groupby(day[complete])
    counts = by_day.size()
    spans = by_day.agg(lambda t: (t.max() - t.min()).total_seconds() / _HOUR)
    spans = spans[counts >= cfg.min_posts_per_day]
    if len(spans) < cfg.min_qualifying_days:
        return None
    return float((spans >= cfg.long_day_hours).mean()), len(spans), float(spans.median())


@dataclass(frozen=True)
class LongActiveDaySignal:
    """Days on which the account is active for most of the 24 hours.

    Measured per day rather than on a pooled 24-hour histogram: pooling hides
    sleep that shifts from day to day. The time zone of the timestamps is
    unknown, so where a "day" starts is unknown too. The share is computed for
    all 24 possible day boundaries and the *minimum* is kept: an account is
    flagged only if its long days survive every choice of boundary.

    WEAK: shift work, several managers or a scheduler explain it equally well.
    """

    config: AutomationConfig = field(default_factory=AutomationConfig)
    name: str = "long_active_days"
    axis: Axis = Axis.AUTHENTICITY
    strength: Strength = Strength.WEAK

    def compute(self, posts: pd.DataFrame) -> SignalResult:
        rows = []
        for account, times in _sorted_times(posts):
            results = [long_day_share(times, h, self.config) for h in range(24)]
            valid = [(h, r) for h, r in enumerate(results) if r is not None]
            if not valid:
                continue
            shares = [r[0] if r is not None else 0.0 for r in results]
            worst_h = int(np.argmin(shares))
            worst, best = shares[worst_h], max(shares)
            _, n_days, median_span = max(valid, key=lambda hr: hr[1][1])[1]
            rows.append(
                {
                    ResultCol.ACCOUNT: account,
                    ResultCol.SCORE: worst,
                    ResultCol.EVIDENCE: (
                        f"{worst:.0%} of active days span {self.config.long_day_hours:.0f}h+ "
                        f"under the least favourable day boundary (+{worst_h}h; "
                        f"up to {best:.0%} under others; {n_days} days)"
                    ),
                    "share_min": worst,
                    "share_max": best,
                    "long_days_min": round(worst * n_days),
                    "qualifying_days": n_days,
                    "median_day_span_h": median_span,
                }
            )
        return SignalResult(self.name, self.axis, self.strength, _frame(rows), {})


def _frame(rows: list[dict[str, object]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=None if rows else [ResultCol.ACCOUNT, ResultCol.SCORE])
