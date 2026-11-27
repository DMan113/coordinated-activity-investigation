"""Look-alike spellings of key terms, e.g. ``#Freelran`` with a Latin 'l' for 'I'.

Such substitutions are a known technique for evading keyword moderation and
search. On its own this shows intent to evade, not coordination: that is why
the signal is MODERATE and sits on the authenticity axis. It becomes
coordination evidence when the same artefact recurs across accounts, which the
fingerprint and text-reuse signals capture.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Final

import pandas as pd

from coordination.config import HomoglyphConfig
from coordination.normalize import TextCol, normalize_text
from coordination.schema import Col
from coordination.signals.base import Axis, ResultCol, SignalResult, Strength

_TOKEN: Final = re.compile(r"\w+")


def obfuscated_tokens(text: str, config: HomoglyphConfig) -> tuple[str, ...]:
    """Tokens that spell a target term only after undoing confusable characters."""
    table = str.maketrans(config.confusables)
    found: dict[str, None] = {}
    for token in _TOKEN.findall(text):
        skeleton = token.translate(table)
        for term in config.target_terms:
            if term in skeleton and term not in token:
                found.setdefault(token, None)
    return tuple(found)


@dataclass(frozen=True)
class HomoglyphSignal:
    config: HomoglyphConfig = field(default_factory=HomoglyphConfig)
    name: str = "homoglyph"
    axis: Axis = Axis.AUTHENTICITY
    strength: Strength = Strength.MODERATE

    def compute(self, posts: pd.DataFrame) -> SignalResult:
        tokens = posts[TextCol.CLEAN].map(lambda t: obfuscated_tokens(t, self.config))
        flagged = posts.assign(_tokens=tokens, _hit=tokens.map(bool))

        per_post = flagged.loc[flagged["_hit"], [Col.USER_ID, Col.POST_URL, "_tokens"]].rename(
            columns={"_tokens": "tokens"}
        )

        by_account = flagged.groupby(Col.USER_ID).agg(
            n_posts=("_hit", "size"),
            n_hits=("_hit", "sum"),
            tokens=("_tokens", lambda s: sorted({t for ts in s for t in ts})),
            user_name=(Col.USER_NAME, "first"),
        )
        by_account["name_obfuscated"] = by_account["user_name"].map(
            lambda n: bool(obfuscated_tokens(normalize_text(n), self.config))
        )
        by_account = by_account[(by_account["n_hits"] > 0) | by_account["name_obfuscated"]]

        per_account = pd.DataFrame(
            {
                ResultCol.ACCOUNT: by_account.index,
                ResultCol.SCORE: (by_account["n_hits"] / by_account["n_posts"]).to_numpy(),
                ResultCol.EVIDENCE: [
                    _evidence(n_hits, n_posts, toks, name, name_hit)
                    for n_hits, n_posts, toks, name, name_hit in zip(
                        by_account["n_hits"],
                        by_account["n_posts"],
                        by_account["tokens"],
                        by_account["user_name"],
                        by_account["name_obfuscated"],
                        strict=True,
                    )
                ],
                "n_hits": by_account["n_hits"].to_numpy(),
                "name_obfuscated": by_account["name_obfuscated"].to_numpy(),
            }
        )
        return SignalResult(self.name, self.axis, self.strength, per_account, {"posts": per_post})


def _evidence(n_hits: int, n_posts: int, tokens: list[str], user_name: str, name_hit: bool) -> str:
    parts = []
    if n_hits:
        parts.append(f"{n_hits}/{n_posts} posts use look-alike spellings: {', '.join(tokens)}")
    if name_hit:
        parts.append(f"account name '{user_name}' is a look-alike spelling")
    return "; ".join(parts)
