"""Assemble and run the signal set: the single place that knows which signals exist."""

from __future__ import annotations

import pandas as pd

from coordination.config import AnalysisConfig
from coordination.signals.automation import (
    BurstPostingSignal,
    HashtagShuffleSignal,
    LongActiveDaySignal,
    ScheduledPostingSignal,
)
from coordination.signals.base import Signal, SignalResult
from coordination.signals.fingerprint import FingerprintSignal
from coordination.signals.homoglyph import HomoglyphSignal
from coordination.signals.id_proximity import IdProximitySignal
from coordination.signals.near_duplicate import NearDuplicateSignal
from coordination.signals.relay import RelaySignal
from coordination.signals.temporal import TemporalSyncSignal


def default_signals(config: AnalysisConfig | None = None) -> list[Signal]:
    cfg = config or AnalysisConfig()
    return [
        # Coordination axis
        NearDuplicateSignal(cfg.similarity),
        TemporalSyncSignal(cfg.similarity, cfg.temporal),
        RelaySignal(cfg.similarity, cfg.relay),
        FingerprintSignal(cfg.fingerprint),
        IdProximitySignal(cfg.similarity, cfg.id_proximity),
        # Authenticity axis
        HomoglyphSignal(cfg.homoglyph),
        ScheduledPostingSignal(cfg.automation),
        BurstPostingSignal(cfg.automation),
        HashtagShuffleSignal(cfg.automation),
        LongActiveDaySignal(cfg.automation),
    ]


def run_signals(posts: pd.DataFrame, signals: list[Signal]) -> dict[str, SignalResult]:
    """Run every signal on the same prepared posts table."""
    return {signal.name: signal.compute(posts) for signal in signals}
