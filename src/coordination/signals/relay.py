"""Relay: account B repeatedly re-posts account A's texts after a stable delay.

Synchronised co-posting looks for delays near zero. A relay is the same idea
for any delay: if B keeps publishing A's texts roughly N hours after A, the
two are probably linked by a workflow (one operator, a hand-off, a scheduled
re-post), whatever N is.

Counting rules, each closing a trap found while prototyping:

* Each copy by B is matched only to A's *nearest preceding* post of the same
  text. Matching to every earlier post would fill every delay bin with the
  mass template.
* Copies of one text by B closer than ``burst_collapse_s`` are one event. A
  burst of eight uploads after one post by A is one relay, not eight.
* The test statistic is the largest number of events whose delays fall into
  any sliding window of ``window_s``. The null model takes the same maximum,
  so the freedom to pick the best window is priced in.
* Only pairs with at least two events in their best window are tested: a
  single event cannot be a repetition.

Null model: timestamps shuffled within each account, as in the
synchronisation signal.

Power caveat: an account that posts a single text throughout gives the
shuffle nothing to break (its times are just re-dealt to identical posts), so
for such accounts the test cannot fire. Results are conservative: a negative
says "no evidence", not "evidence of absence". Strength is STRONG if it fires: a stable delay
repeated over different texts is hard to explain organically.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
import pandas as pd

from coordination.config import RelayConfig, SimilarityConfig
from coordination.schema import Col
from coordination.signals.base import Axis, ResultCol, SignalResult, Strength
from coordination.signals.near_duplicate import ClusterCol, text_clusters
from coordination.signals.temporal import shuffled_times
from coordination.similarity import similar_pairs
from coordination.stats import benjamini_hochberg, empirical_p_value

IntArray = npt.NDArray[np.int64]
_DAY = 86400


def collapse_bursts(times: IntArray, gap_s: int) -> IntArray:
    """Keep the first post of every run whose consecutive gaps are <= ``gap_s``."""
    t = np.sort(times)
    if len(t) == 0:
        return t
    keep = np.concatenate([[True], np.diff(t) > gap_s])
    out: IntArray = t[keep]
    return out


def best_window(lags: npt.NDArray[np.float64], width: float) -> tuple[int, float]:
    """Largest number of lags inside any window [x, x + width]; returns (count, x)."""
    if len(lags) == 0:
        return 0, float("nan")
    s = np.sort(lags)
    counts = np.searchsorted(s, s + width, side="right") - np.arange(len(s))
    k = int(np.argmax(counts))
    return int(counts[k]), float(s[k])


@dataclass(frozen=True)
class _Groups:
    """Post positions per (cluster, account), restricted to multi-account clusters."""

    by_cluster: dict[int, dict[str, IntArray]]


def _groups(posts: pd.DataFrame, clustered: pd.DataFrame) -> _Groups:
    position = pd.Series(np.arange(len(posts)), index=posts[Col.POST_URL])
    shared = clustered.groupby(ClusterCol.CLUSTER)[Col.USER_ID].transform("nunique") > 1
    by_cluster: dict[int, dict[str, IntArray]] = {}
    for cid, g in clustered[shared].groupby(ClusterCol.CLUSTER):
        by_cluster[int(cid)] = {
            str(acc): position.loc[ga[Col.POST_URL]].to_numpy(dtype=np.int64)
            for acc, ga in g.groupby(Col.USER_ID)
        }
    return _Groups(by_cluster)


def relay_events(groups: _Groups, seconds: IntArray, cfg: RelayConfig) -> pd.DataFrame:
    """All relay events A -> B under the given timestamps (seconds since epoch)."""
    rows: list[tuple[str, str, int, float, int]] = []
    for cid, accounts in groups.by_cluster.items():
        sorted_times = {acc: np.sort(seconds[pos]) for acc, pos in accounts.items()}
        collapsed = {
            acc: collapse_bursts(t, cfg.burst_collapse_s) for acc, t in sorted_times.items()
        }
        for a, ta in sorted_times.items():
            for b, tb in collapsed.items():
                if a == b:
                    continue
                idx = np.searchsorted(ta, tb, side="right") - 1
                valid = idx >= 0
                lags = (tb[valid] - ta[idx[valid]]).astype(np.float64)
                in_range = (lags >= cfg.min_lag_s) & (lags <= cfg.max_lag_s)
                for lag, t in zip(lags[in_range], tb[valid][in_range], strict=True):
                    rows.append((a, b, cid, float(lag), int(t // _DAY)))
    return pd.DataFrame(rows, columns=["user_id_a", "user_id_b", "cluster", "lag_s", "day"])


def _best_per_pair(events: pd.DataFrame, width: int) -> pd.Series:
    if events.empty:
        return pd.Series(dtype=np.int64)
    return events.groupby(["user_id_a", "user_id_b"])["lag_s"].apply(
        lambda s: best_window(s.to_numpy(), width)[0]
    )


@dataclass(frozen=True)
class RelaySignal:
    similarity: SimilarityConfig = field(default_factory=SimilarityConfig)
    config: RelayConfig = field(default_factory=RelayConfig)
    min_events: int = 2
    name: str = "relay"
    axis: Axis = Axis.COORDINATION
    strength: Strength = Strength.STRONG

    def compute(self, posts: pd.DataFrame) -> SignalResult:
        cfg = self.config
        posts = posts.reset_index(drop=True)
        clustered = text_clusters(posts, similar_pairs(posts, self.similarity))
        groups = _groups(posts, clustered)
        seconds = _to_seconds(posts[Col.CREATED_AT].to_numpy())

        events = relay_events(groups, seconds, cfg)
        pairs = self._describe(events)
        tested = pairs[pairs["observed"] >= self.min_events].reset_index(drop=True)

        rng = np.random.default_rng(cfg.seed)
        keys = list(zip(tested["user_id_a"], tested["user_id_b"], strict=True))
        null = np.zeros((cfg.n_permutations, len(keys)))
        for i in range(cfg.n_permutations):
            shuffled = _to_seconds(shuffled_times(posts, rng))
            best = _best_per_pair(relay_events(groups, shuffled, cfg), cfg.window_s)
            null[i] = [best.get(k, 0) for k in keys]

        tested["expected"] = null.mean(axis=0) if keys else []
        tested["p_value"] = [
            empirical_p_value(o, null[:, j]) for j, o in enumerate(tested["observed"])
        ]
        tested["q_value"] = benjamini_hochberg(tested["p_value"])

        per_account = self._per_account(tested)
        details = {"events": events, "pairs": pairs, "tested_pairs": tested}
        return SignalResult(self.name, self.axis, self.strength, per_account, details)

    def _describe(self, events: pd.DataFrame) -> pd.DataFrame:
        """Best delay window per ordered pair, with distinct texts and days inside it."""
        rows = []
        for (a, b), g in events.groupby(["user_id_a", "user_id_b"]):
            count, start = best_window(g["lag_s"].to_numpy(), self.config.window_s)
            inside = g[(g["lag_s"] >= start) & (g["lag_s"] <= start + self.config.window_s)]
            rows.append(
                {
                    "user_id_a": a,
                    "user_id_b": b,
                    "n_events": len(g),
                    "observed": count,
                    "lag_from_h": start / 3600,
                    "distinct_texts": inside["cluster"].nunique(),
                    "distinct_days": inside["day"].nunique(),
                }
            )
        columns = ["user_id_a", "user_id_b", "n_events", "observed", "lag_from_h",
                   "distinct_texts", "distinct_days"]  # fmt: skip
        return pd.DataFrame(rows, columns=columns)

    @staticmethod
    def _per_account(tested: pd.DataFrame) -> pd.DataFrame:
        if tested.empty:
            return pd.DataFrame(columns=[ResultCol.ACCOUNT, ResultCol.SCORE, ResultCol.EVIDENCE])
        sides = pd.concat(
            [
                tested.assign(**{ResultCol.ACCOUNT: tested["user_id_a"], "role": "source"}),
                tested.assign(**{ResultCol.ACCOUNT: tested["user_id_b"], "role": "relay"}),
            ]
        )
        best = sides.sort_values("q_value").groupby(ResultCol.ACCOUNT).first().reset_index()
        best[ResultCol.SCORE] = 1.0 - best["q_value"]
        best[ResultCol.EVIDENCE] = [
            f"as {role}: {o} events with a stable delay of {lag:.1f}-{lag + 0.5:.1f}h "
            f"({t} texts, {d} days; expected {e:.1f}, q={q:.3f})"
            for role, o, lag, t, d, e, q in zip(
                best["role"],
                best["observed"],
                best["lag_from_h"],
                best["distinct_texts"],
                best["distinct_days"],
                best["expected"],
                best["q_value"],
                strict=True,
            )
        ]
        return best[[ResultCol.ACCOUNT, ResultCol.SCORE, ResultCol.EVIDENCE, "role", "q_value"]]


def _to_seconds(times: npt.NDArray[np.datetime64]) -> IntArray:
    out: IntArray = times.astype("datetime64[s]").astype(np.int64)
    return out
