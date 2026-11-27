"""Common interface for coordination signals (Strategy pattern).

Each signal is an independent detector that looks at the posts table from one
angle and reports, per account, a score plus the evidence behind it. The
aggregator depends only on this protocol, so a new signal can be added
without changing existing code.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Final, Protocol, runtime_checkable

import pandas as pd


class Axis(Enum):
    """Which component of coordinated inauthentic behaviour a signal speaks to."""

    COORDINATION = "coordination"  # accounts acting together
    AUTHENTICITY = "authenticity"  # an account not behaving like an ordinary user


class Strength(Enum):
    """How much weight a signal can carry on its own."""

    STRONG = "strong"  # hard to explain without a shared operator or source
    MODERATE = "moderate"  # suggestive, has plausible organic explanations
    WEAK = "weak"  # context only; never sufficient alone


class ResultCol:
    """Columns of :attr:`SignalResult.per_account`."""

    ACCOUNT: Final = "user_id"
    # 0..1, higher = more suspicious. Scales differ between signals (a share of
    # posts vs 1 - q-value), so scores are not summed directly: see scoring.
    SCORE: Final = "score"
    EVIDENCE: Final = "evidence"  # short human-readable justification


@dataclass(frozen=True)
class SignalResult:
    """Output of a single signal.

    ``per_account`` has columns from :class:`ResultCol`, one row per account the
    signal has an opinion about. ``details`` holds signal-specific tables
    (pairs, clusters, time windows) for plots and the report.
    """

    name: str
    axis: Axis
    strength: Strength
    per_account: pd.DataFrame
    details: dict[str, pd.DataFrame]


@runtime_checkable
class Signal(Protocol):
    """A detector of one coordination indicator."""

    @property
    def name(self) -> str: ...

    @property
    def axis(self) -> Axis: ...

    @property
    def strength(self) -> Strength: ...

    def compute(self, posts: pd.DataFrame) -> SignalResult:
        """Evaluate the signal on a posts table produced by the pipeline."""
        ...
