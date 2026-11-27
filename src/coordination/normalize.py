"""Text normalisation used before any text comparison.

Normalisation is deliberately conservative: it removes presentation noise
(invisible characters, stylised Unicode, case, spacing) but does not "fix"
spelling. Deliberate misspellings such as ``#Freelran`` are evidence and are
handled by a dedicated signal, not erased here.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Final

import pandas as pd

from coordination.schema import Col

# Bidi marks, zero-width characters and BOM: invisible, but they break exact matching.
_INVISIBLE: Final = re.compile("[​-‏‪-‮⁠-⁤﻿]")
_WHITESPACE: Final = re.compile(r"\s+")
_HASHTAG: Final = re.compile(r"#(\w+)")

# NFKC folds mathematical alphanumerics (𝐓𝐡𝐞) but not Latin small capitals (ᴀʀɪ).
_SMALL_CAPS: Final = str.maketrans(
    "ᴀʙᴄᴅᴇꜰɢʜɪᴊᴋʟᴍɴᴏᴘʀꜱᴛᴜᴠᴡʏᴢ",
    "abcdefghijklmnoprstuvwyz",
)


class TextCol:
    """Columns added by :func:`add_text_features`."""

    CLEAN: Final = "text_clean"
    CORE: Final = "text_core"
    HASHTAGS: Final = "hashtags"
    HASHTAG_SIGNATURE: Final = "hashtag_signature"


def strip_invisible(text: str) -> str:
    """Remove bidi marks, zero-width characters and BOM."""
    return _INVISIBLE.sub("", text)


def normalize_text(text: str) -> str:
    """Return a comparison-ready form of ``text`` (lower case, single spaces)."""
    text = strip_invisible(text)
    text = unicodedata.normalize("NFKC", text).translate(_SMALL_CAPS)
    return _WHITESPACE.sub(" ", text).strip().casefold()


def extract_hashtags(text: str) -> tuple[str, ...]:
    """Return hashtags in order of appearance, lower-cased, duplicates removed."""
    seen: dict[str, None] = {}
    for tag in _HASHTAG.findall(text):
        seen.setdefault(tag.casefold(), None)
    return tuple(seen)


def strip_hashtags(text: str) -> str:
    """Remove hashtags, leaving the free-text part of the post."""
    return _WHITESPACE.sub(" ", _HASHTAG.sub(" ", text)).strip()


def add_text_features(posts: pd.DataFrame) -> pd.DataFrame:
    """Add normalised text, core text, hashtags and an order-free hashtag signature."""
    out = posts.copy()
    clean = out[Col.TEXT].fillna("").map(normalize_text)
    out[TextCol.CLEAN] = clean
    out[TextCol.CORE] = clean.map(strip_hashtags)
    out[TextCol.HASHTAGS] = clean.map(extract_hashtags)
    out[TextCol.HASHTAG_SIGNATURE] = out[TextCol.HASHTAGS].map(lambda t: " ".join(sorted(t)))
    return out
