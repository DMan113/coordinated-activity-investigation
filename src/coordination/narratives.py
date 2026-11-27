"""Narratives promoted by the accounts: labels, content flags and comparisons.

Narrative labels come from ``labels/narrative_labels.csv`` (see the codebook
next to it). Content flags are computed here with keyword rules, so they are
reproducible without any model.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from coordination.normalize import TextCol
from coordination.schema import Col

NARRATIVES: Final[tuple[str, ...]] = (
    "protest_slogan",
    "protest_slogan_plus_military",
    "military_power",
    "war_events_news",
    "support_for_iran",
    "peace_antiwar",
    "off_topic_or_bait",
    "unclear",
)

FLAG_PATTERNS: Final[dict[str, re.Pattern[str]]] = {
    "clickbait": re.compile(
        r"#(?:mystery|abandonedship|endoftheworld|forbiddenzone|hiddensecret|mystry)\b"
        r"|just share this video|wait for the end|check visibility",
    ),
    "monetisation": re.compile(
        r"\bstars?\b.*(?:send|help|support|sender)|(?:send|help|support).*\bstars?\b"
        r"|binance|subscribe|whatsapp\.com|#monetisasi|#monerisasi|#duit|follow page",
    ),
    "ai_disclosed": re.compile(
        r"#aivideo|#reelsai|#videoai|#aigenerated|\bai video\b|ilustrasi ai|#ai\b"
    ),
}


def load_labels(path: str | Path) -> pd.DataFrame:
    labels = pd.read_csv(path)
    unknown = set(labels["narrative"]) - set(NARRATIVES)
    if unknown:
        raise ValueError(f"labels outside the codebook: {sorted(unknown)}")
    return labels


def content_flags(posts: pd.DataFrame) -> pd.DataFrame:
    """Boolean flags per post, from keyword rules on the normalised text."""
    text = posts[TextCol.CLEAN]
    flags = {name: text.str.contains(pattern) for name, pattern in FLAG_PATTERNS.items()}
    return pd.DataFrame({Col.POST_URL: posts[Col.POST_URL], **flags})


def narrative_shares(posts: pd.DataFrame, labels: pd.DataFrame, group: pd.Series) -> pd.DataFrame:
    """Share of posts per narrative within each account group (columns sum to 1)."""
    frame = posts[[Col.POST_URL, Col.USER_ID]].merge(labels, on=Col.POST_URL)
    frame["group"] = frame[Col.USER_ID].map(group)
    table = pd.crosstab(frame["narrative"], frame["group"], normalize="columns")
    return table.reindex(list(NARRATIVES)).fillna(0.0)


def annotation_sample(units: pd.DataFrame, n: int = 50, seed: int = 42) -> pd.DataFrame:
    """Random distinct text units for blind manual labelling (labels removed)."""
    sample = units.sample(n=min(n, len(units)), random_state=seed)
    return sample[["unit_id", "text"]].assign(analyst_label="").reset_index(drop=True)


def agreement(model: pd.Series, analyst: pd.Series) -> dict[str, float]:
    """Raw accuracy and Cohen's kappa between two label series aligned by index."""
    both = pd.concat([model.rename("m"), analyst.rename("a")], axis=1).dropna()
    both = both[both["a"].astype(str).str.len() > 0]
    if both.empty:
        return {"n": 0, "accuracy": np.nan, "kappa": np.nan}
    return {
        "n": len(both),
        "accuracy": float((both["m"] == both["a"]).mean()),
        "kappa": float(cohen_kappa_score(both["m"], both["a"])),
    }
