"""Synchronised co-posting: near-identical texts from different accounts within a short window.

Unit of counting: a *post* that has a near-copy from another account within
the window. Counting pairs instead would inflate bursts: one post next to a
burst of ten copies yields ten pairs but is one event.

Null model: timestamps are shuffled *within each account*. This keeps each
account's activity schedule (how much and when it posts) and its texts, and
breaks only the link between a given text and the moment it was published.
An excess over the null means that matching texts appear at matching times
more often than the accounts' schedules explain.

Power caveat: an account that posts a single text throughout gives the
shuffle nothing to break (its times are just re-dealt to identical posts), so
for such accounts the test cannot fire. Results are conservative: a negative
says "no evidence", not "evidence of absence".

Strength is STRONG when the excess is significant: shared content plus shared
timing is the classic signature of coordinated publishing. Because several
accounts, account pairs and windows are tested, p-values are adjusted with
Benjamini-Hochberg.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
import pandas as pd

from coordination.config import SimilarityConfig, TemporalConfig
from coordination.schema import Col
from coordination.signals.base import Axis, ResultCol, SignalResult, Strength
from coordination.similarity import PairCol, similar_pairs
from coordination.stats import benjamini_hochberg, empirical_p_value

IntArray = npt.NDArray[np.int64]


def shuffled_times(posts: pd.DataFrame, rng: np.random.Generator) -> npt.NDArray[np.datetime64]:
    """Publication times permuted within each account, aligned with ``posts`` rows."""
    times: npt.NDArray[np.datetime64] = posts[Col.CREATED_AT].to_numpy().copy()
    for idx in posts.groupby(Col.USER_ID).indices.values():
        times[idx] = times[rng.permutation(idx)]
    return times


@dataclass(frozen=True)
class _PairIndex:
    """Cross-account near-duplicate pairs as integer positions into ``posts``."""

    a: IntArray
    b: IntArray
    owner: IntArray  # account code per post
    pair_key: IntArray  # account-pair code per pair
    n_accounts: int
    n_account_pairs: int

    def gaps(self, times: npt.NDArray[np.datetime64]) -> IntArray:
        delta = (times[self.a] - times[self.b]).astype("timedelta64[s]").astype(np.int64)
        out: IntArray = np.abs(delta)
        return out

    def close_posts(self, close: npt.NDArray[np.bool_]) -> IntArray:
        """Positions of posts that have a cross-account copy within the window."""
        out: IntArray = np.unique(np.concatenate([self.a[close], self.b[close]]))
        return out

    def per_account(self, close: npt.NDArray[np.bool_]) -> IntArray:
        posts = self.close_posts(close)
        out: IntArray = np.bincount(self.owner[posts], minlength=self.n_accounts)
        return out

    def per_account_pair(self, close: npt.NDArray[np.bool_]) -> IntArray:
        """Distinct posts involved in close pairs, per account pair."""
        keys = np.concatenate([self.pair_key[close], self.pair_key[close]])
        posts = np.concatenate([self.a[close], self.b[close]])
        if len(keys) == 0:
            return np.zeros(self.n_account_pairs, dtype=np.int64)
        unique = np.unique(np.stack([keys, posts]), axis=1)
        out: IntArray = np.bincount(unique[0], minlength=self.n_account_pairs)
        return out


def _index_pairs(posts: pd.DataFrame, cross: pd.DataFrame) -> tuple[_PairIndex, pd.DataFrame]:
    """Encode pairs as integer arrays; return the index and the account-pair lookup."""
    position = pd.Series(np.arange(len(posts)), index=posts[Col.POST_URL])
    owner_codes, accounts = pd.factorize(posts[Col.USER_ID])
    a = position.loc[cross[PairCol.URL_A]].to_numpy()
    b = position.loc[cross[PairCol.URL_B]].to_numpy()
    lo = np.minimum(owner_codes[a], owner_codes[b])
    hi = np.maximum(owner_codes[a], owner_codes[b])
    pair_codes, pair_uniques = pd.factorize(pd.Series(list(zip(lo, hi, strict=True)), dtype=object))
    account_pairs = pd.DataFrame(
        {
            "user_id_a": [accounts[i] for i, _ in pair_uniques],
            "user_id_b": [accounts[j] for _, j in pair_uniques],
        }
    )
    index = _PairIndex(
        a=a.astype(np.int64),
        b=b.astype(np.int64),
        owner=owner_codes.astype(np.int64),
        pair_key=pair_codes.astype(np.int64),
        n_accounts=len(accounts),
        n_account_pairs=len(account_pairs),
    )
    return index, account_pairs


@dataclass(frozen=True)
class TemporalSyncSignal:
    similarity: SimilarityConfig = field(default_factory=SimilarityConfig)
    config: TemporalConfig = field(default_factory=TemporalConfig)
    name: str = "temporal_sync"
    axis: Axis = Axis.COORDINATION
    strength: Strength = Strength.STRONG

    def compute(self, posts: pd.DataFrame) -> SignalResult:
        posts = posts.reset_index(drop=True)
        pairs = similar_pairs(posts, self.similarity)
        cross = pairs[~pairs[PairCol.SAME_ACCOUNT]].reset_index(drop=True)
        index, account_pairs = _index_pairs(posts, cross)
        accounts = pd.factorize(posts[Col.USER_ID])[1]
        windows = self.config.windows
        main = windows[0]
        n_perm = self.config.n_permutations

        observed_gaps = index.gaps(posts[Col.CREATED_AT].to_numpy())
        obs_global = np.array([len(index.close_posts(observed_gaps <= w)) for w in windows])
        obs_account = index.per_account(observed_gaps <= main)
        obs_pair = index.per_account_pair(observed_gaps <= main)

        null_global = np.zeros((n_perm, len(windows)))
        null_account = np.zeros((n_perm, index.n_accounts))
        null_pair = np.zeros((n_perm, index.n_account_pairs))
        rng = np.random.default_rng(self.config.seed)
        for i in range(n_perm):
            gaps = index.gaps(shuffled_times(posts, rng))
            null_global[i] = [len(index.close_posts(gaps <= w)) for w in windows]
            null_account[i] = index.per_account(gaps <= main)
            null_pair[i] = index.per_account_pair(gaps <= main)

        global_test = _test_table(obs_global, null_global)
        global_test.insert(0, "window_seconds", windows)
        global_test["q_value"] = benjamini_hochberg(global_test["p_value"])

        account_test = _test_table(obs_account, null_account)
        account_test.insert(0, ResultCol.ACCOUNT, np.asarray(accounts))
        account_test = account_test[account_test["observed"] > 0].reset_index(drop=True)
        account_test["q_value"] = benjamini_hochberg(account_test["p_value"])

        pair_test = pd.concat([account_pairs, _test_table(obs_pair, null_pair)], axis=1)
        pair_test = pair_test[pair_test["observed"] > 0].reset_index(drop=True)
        pair_test["q_value"] = benjamini_hochberg(pair_test["p_value"])

        per_account = account_test.assign(
            **{
                ResultCol.SCORE: 1.0 - account_test["q_value"],
                ResultCol.EVIDENCE: [
                    f"{o} posts with a near-copy from another account within {main // 60} min "
                    f"(expected {e:.1f} under shuffled timing, q={q:.3f})"
                    for o, e, q in zip(
                        account_test["observed"],
                        account_test["expected"],
                        account_test["q_value"],
                        strict=True,
                    )
                ],
            }
        )

        close = cross[cross[PairCol.DT_SECONDS] <= main]
        pair_test = pair_test.merge(
            count_episodes(close, posts, self.config.episode_gap_s),
            on=["user_id_a", "user_id_b"],
            how="left",
        )
        details = {
            "global_test": global_test,
            "account_pair_test": pair_test.sort_values("p_value").reset_index(drop=True),
            "close_pairs": close.reset_index(drop=True),
            "null_counts": pd.DataFrame(null_global, columns=[f"w{w}" for w in windows]),
        }
        return SignalResult(self.name, self.axis, self.strength, per_account, details)


def count_episodes(close: pd.DataFrame, posts: pd.DataFrame, gap_s: int) -> pd.DataFrame:
    """Distinct episodes and days behind each account pair's close pairs.

    Accounts in a pair are ordered by their first appearance in ``posts``, the
    same order ``_index_pairs`` uses, so the result merges on (a, b) directly.
    """
    if close.empty:
        return pd.DataFrame(columns=["user_id_a", "user_id_b", "episodes", "days"])
    times = posts.set_index(Col.POST_URL)[Col.CREATED_AT]
    codes = {acc: i for i, acc in enumerate(pd.factorize(posts[Col.USER_ID])[1])}
    a, b = close[PairCol.USER_A], close[PairCol.USER_B]
    swap = a.map(codes) > b.map(codes)
    moment = pd.concat(
        [close[PairCol.URL_A].map(times), close[PairCol.URL_B].map(times)], axis=1
    ).min(axis=1)
    frame = pd.DataFrame(
        {
            "user_id_a": a.where(~swap, b),
            "user_id_b": b.where(~swap, a),
            "moment": moment,
        }
    ).sort_values("moment")
    rows = []
    for (ua, ub), g in frame.groupby(["user_id_a", "user_id_b"]):
        gaps = g["moment"].diff().dt.total_seconds()
        rows.append(
            {
                "user_id_a": ua,
                "user_id_b": ub,
                "episodes": int((gaps > gap_s).sum()) + 1,
                "days": g["moment"].dt.date.nunique(),
            }
        )
    return pd.DataFrame(rows)


def _test_table(observed: npt.ArrayLike, null: npt.NDArray[np.float64]) -> pd.DataFrame:
    """Observed count against a permutation null, one row per tested unit."""
    obs = np.asarray(observed, dtype=np.float64)
    expected = null.mean(axis=0)
    ratio = np.divide(obs, expected, out=np.full(len(obs), np.inf), where=expected > 0)
    return pd.DataFrame(
        {
            "observed": obs.astype(np.int64),
            "expected": expected,
            "null_p95": np.percentile(null, 95, axis=0),
            "ratio": ratio,
            "p_value": [empirical_p_value(o, null[:, j]) for j, o in enumerate(obs)],
        }
    )
