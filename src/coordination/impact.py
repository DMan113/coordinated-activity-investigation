"""Scale and impact of the flagged accounts.

Engagement in this data is extremely skewed and posts are nested in accounts:
one account's 70 posts are not 70 independent observations. Comparisons are
therefore made at the account level, with a bootstrap that resamples
*accounts* (cluster bootstrap), and every headline share is also reported
without the largest accounts to show how much it depends on them.
"""

from __future__ import annotations

from typing import Final

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.stats import mannwhitneyu

from coordination.schema import REACTION_TYPES, Col

VOLUME_COLUMNS: Final[tuple[str, ...]] = (
    Col.ENGAGEMENT,
    Col.REACTIONS_TOTAL,
    Col.COMMENTS,
    Col.SHARES,
    Col.VIDEO_VIEWS,
)


def group_shares(posts: pd.DataFrame, group: pd.Series) -> pd.DataFrame:
    """Accounts, posts and engagement volumes per group, as counts and shares of the total."""
    frame = posts.assign(group=posts[Col.USER_ID].map(group))
    counts = frame.groupby("group").agg(
        accounts=(Col.USER_ID, "nunique"),
        posts=(Col.POST_URL, "size"),
        **{c: (c, "sum") for c in VOLUME_COLUMNS},
    )
    shares = counts / counts.sum()
    return pd.concat({"count": counts, "share": shares}, axis=1)


def account_engagement(posts: pd.DataFrame) -> pd.DataFrame:
    """Per account: posts, total and median engagement, share of all engagement."""
    table = posts.groupby(Col.USER_ID).agg(
        user_name=(Col.USER_NAME, "first"),
        posts=(Col.POST_URL, "size"),
        total=(Col.ENGAGEMENT, "sum"),
        median=(Col.ENGAGEMENT, "median"),
        views=(Col.VIDEO_VIEWS, "sum"),
    )
    table["share"] = table["total"] / table["total"].sum()
    return table.sort_values("total", ascending=False)


def gini(values: npt.ArrayLike) -> float:
    """Gini coefficient of non-negative values (0 = equal, 1 = one holder takes all)."""
    x = np.sort(np.asarray(values, dtype=np.float64))
    if x.sum() == 0:
        return 0.0
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum()))


def daily_counts(posts: pd.DataFrame, group: pd.Series) -> pd.DataFrame:
    """Posts per calendar day and group."""
    frame = posts.assign(group=posts[Col.USER_ID].map(group))
    return (
        frame.groupby([frame[Col.CREATED_AT].dt.floor("D"), "group"])
        .size()
        .unstack(fill_value=0)
        .asfreq("D", fill_value=0)
    )


def compare_engagement(
    posts: pd.DataFrame,
    group: pd.Series,
    a: str,
    b: str,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, float]:
    """Per-post engagement of group ``a`` vs ``b``.

    * Mann-Whitney on account medians (one value per account);
    * ratio of mean per-post engagement with a 95% interval from a cluster
      bootstrap over accounts.
    """
    frame = posts.assign(group=posts[Col.USER_ID].map(group))
    medians = frame.groupby([Col.USER_ID, "group"])[Col.ENGAGEMENT].median().reset_index()
    test = mannwhitneyu(
        medians.loc[medians["group"] == a, Col.ENGAGEMENT],
        medians.loc[medians["group"] == b, Col.ENGAGEMENT],
        alternative="two-sided",
    )

    per_account = frame.groupby([Col.USER_ID, "group"])[Col.ENGAGEMENT].agg(["sum", "size"])
    per_account = per_account.reset_index()
    rng = np.random.default_rng(seed)

    def ratio(rows: pd.DataFrame) -> float:
        mean_a = (
            rows.loc[rows["group"] == a, "sum"].sum() / rows.loc[rows["group"] == a, "size"].sum()
        )
        mean_b = (
            rows.loc[rows["group"] == b, "sum"].sum() / rows.loc[rows["group"] == b, "size"].sum()
        )
        return float(mean_a / mean_b)

    groups = {g: per_account[per_account["group"] == g] for g in (a, b)}
    boot = np.empty(n_boot)
    for i in range(n_boot):
        resampled = pd.concat([g.iloc[rng.integers(0, len(g), len(g))] for g in groups.values()])
        boot[i] = ratio(resampled)
    low, high = np.percentile(boot, [2.5, 97.5])
    account_median = medians.groupby("group")[Col.ENGAGEMENT].median()
    return {
        "accounts_a": float(len(groups[a])),
        "accounts_b": float(len(groups[b])),
        "median_of_account_medians_a": float(account_median[a]),
        "median_of_account_medians_b": float(account_median[b]),
        "mannwhitney_p": float(test.pvalue),
        "mean_ratio": ratio(per_account),
        "mean_ratio_ci_low": float(low),
        "mean_ratio_ci_high": float(high),
    }


def reaction_profile(posts: pd.DataFrame, group: pd.Series) -> pd.DataFrame:
    """Reaction types as shares of all reactions, plus comments and shares per reaction.

    Bought engagement often shows as reactions without conversation: a low
    comments-per-reaction ratio compared with other accounts on the same topic.
    """
    frame = posts.assign(group=posts[Col.USER_ID].map(group))
    columns = [f"reaction_{r.lower()}" for r in REACTION_TYPES]
    sums = frame.groupby("group")[[*columns, Col.COMMENTS, Col.SHARES, Col.REACTIONS_TOTAL]].sum()
    out = sums[columns].div(sums[Col.REACTIONS_TOTAL], axis=0)
    out["comments_per_reaction"] = sums[Col.COMMENTS] / sums[Col.REACTIONS_TOTAL]
    out["shares_per_reaction"] = sums[Col.SHARES] / sums[Col.REACTIONS_TOTAL]
    return out
