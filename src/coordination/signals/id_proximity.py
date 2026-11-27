"""Accounts created close together, judged by their platform IDs.

Facebook assigns IDs from increasing sequences, so within one ID series a
smaller gap between two IDs means the accounts were created closer in time.
The rate of the sequence is unknown, so gaps are compared, never converted
to dates. This is a widely used OSINT assumption, not a documented
guarantee, and the report says so.

ID proximity alone means little here: the sample was collected around one
topic, and most accounts are recent. What matters is whether accounts that
*share content* were created closer together than accounts picked at random
from the same sample. The signal therefore:

* restricts to pairs of accounts in the same ID series;
* tests, with a permutation of IDs among accounts of the same series,
  whether content-linked pairs have smaller gaps than chance;
* scores each account by how small the gap to its nearest content partner is,
  relative to all gaps in the sample.

Strength is WEAK on its own (an assumption about the platform, plus a
selected sample), but it is independent of text and timing, which is what
makes it valuable in combination.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
import pandas as pd

from coordination.config import IdProximityConfig, SimilarityConfig
from coordination.schema import Col
from coordination.signals.base import Axis, ResultCol, SignalResult, Strength
from coordination.similarity import PairCol, similar_pairs
from coordination.stats import empirical_p_value


def id_series(user_id: str) -> str:
    """Coarse ID family: number of digits plus the leading three digits."""
    return f"{len(user_id)}:{user_id[:3]}"


def _log_gap(a: npt.NDArray[np.int64], b: npt.NDArray[np.int64]) -> npt.NDArray[np.float64]:
    out: npt.NDArray[np.float64] = np.log10(np.abs(a - b).astype(np.float64) + 1.0)
    return out


@dataclass(frozen=True)
class IdProximitySignal:
    similarity: SimilarityConfig = field(default_factory=SimilarityConfig)
    config: IdProximityConfig = field(default_factory=IdProximityConfig)
    name: str = "id_proximity"
    axis: Axis = Axis.COORDINATION
    strength: Strength = Strength.WEAK

    def compute(self, posts: pd.DataFrame) -> SignalResult:
        accounts = pd.DataFrame({Col.USER_ID: posts[Col.USER_ID].unique()})
        accounts["series"] = accounts[Col.USER_ID].map(id_series)
        accounts["id"] = accounts[Col.USER_ID].astype(np.int64)

        pairs = similar_pairs(posts, self.similarity)
        cross = pairs[~pairs[PairCol.SAME_ACCOUNT]]
        linked = (
            pd.DataFrame(
                np.sort(cross[[PairCol.USER_A, PairCol.USER_B]].to_numpy(), axis=1),
                columns=["user_id_a", "user_id_b"],
            )
            .drop_duplicates()
            .merge(accounts.add_suffix("_a"), on="user_id_a")
            .merge(accounts.add_suffix("_b"), on="user_id_b")
        )
        linked = linked[linked["series_a"] == linked["series_b"]].reset_index(drop=True)
        linked["log_gap"] = _log_gap(linked["id_a"].to_numpy(), linked["id_b"].to_numpy())

        all_gaps = self._all_gaps(accounts)
        test = self._permutation_test(accounts, linked)

        names = posts.groupby(Col.USER_ID)[Col.USER_NAME].first()
        rows = []
        for account in accounts[Col.USER_ID]:
            mine = linked[(linked["user_id_a"] == account) | (linked["user_id_b"] == account)]
            if mine.empty:
                continue
            nearest = mine.loc[mine["log_gap"].idxmin()]
            partner = (
                nearest["user_id_b"] if nearest["user_id_a"] == account else nearest["user_id_a"]
            )
            percentile = float((all_gaps <= nearest["log_gap"]).mean())
            rows.append(
                {
                    ResultCol.ACCOUNT: account,
                    ResultCol.SCORE: 1.0 - percentile,
                    ResultCol.EVIDENCE: (
                        f"ID gap to content partner {names[partner]} is "
                        f"10^{nearest['log_gap']:.1f}, "
                        f"smaller than {1 - percentile:.0%} of all same-series gaps in the sample"
                    ),
                    "nearest_partner": partner,
                    "log10_gap": float(nearest["log_gap"]),
                }
            )
        details = {"linked_pairs": linked, "test": test}
        return SignalResult(self.name, self.axis, self.strength, pd.DataFrame(rows), details)

    @staticmethod
    def _all_gaps(accounts: pd.DataFrame) -> npt.NDArray[np.float64]:
        gaps = []
        for _, group in accounts.groupby("series"):
            ids = group["id"].to_numpy()
            i, j = np.triu_indices(len(ids), k=1)
            gaps.append(_log_gap(ids[i], ids[j]))
        return np.concatenate(gaps) if gaps else np.array([])

    def _permutation_test(self, accounts: pd.DataFrame, linked: pd.DataFrame) -> pd.DataFrame:
        """Mean log gap of content-linked pairs vs IDs shuffled within each series."""
        if linked.empty:
            return pd.DataFrame()
        observed = float(linked["log_gap"].mean())
        rng = np.random.default_rng(self.config.seed)
        position = {acc: i for i, acc in enumerate(accounts[Col.USER_ID])}
        a = linked["user_id_a"].map(position).to_numpy()
        b = linked["user_id_b"].map(position).to_numpy()
        ids = accounts["id"].to_numpy()
        groups = [g.index.to_numpy() for _, g in accounts.groupby("series")]
        null = np.empty(self.config.n_permutations)
        for k in range(self.config.n_permutations):
            shuffled = ids.copy()
            for idx in groups:
                shuffled[idx] = shuffled[rng.permutation(idx)]
            null[k] = _log_gap(shuffled[a], shuffled[b]).mean()
        # Smaller gaps are the suspicious direction: test -gap against -null.
        p_value = empirical_p_value(-observed, -null)
        return pd.DataFrame(
            {
                "linked_pairs": [len(linked)],
                "observed_mean_log10_gap": [observed],
                "null_mean_log10_gap": [float(null.mean())],
                "p_value": [p_value],
            }
        )
