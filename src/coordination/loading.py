"""Load the raw export into a validated, typed DataFrame.

The rest of the pipeline can rely on the guarantees checked here and does not
re-validate input.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from coordination.schema import (
    COUNT_COLUMNS,
    ID_COLUMNS,
    RAW_TO_CANONICAL,
    REACTION_TYPES,
    Col,
)

logger = logging.getLogger(__name__)

_NUMERIC_ID = r"\d+"


class SchemaError(ValueError):
    """Raised when the input file does not meet the expected contract."""


def load_posts(path: str | Path) -> pd.DataFrame:
    """Read ``posts.csv``, rename columns, coerce types and validate.

    Returns one row per post, sorted by creation time. ``post_url`` is the
    primary key; ``post_id`` may be NA where the source value was damaged.
    """
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    _check_columns(raw)

    posts = raw.rename(columns=RAW_TO_CANONICAL)[list(RAW_TO_CANONICAL.values())]
    posts = _coerce_types(posts)
    posts = _add_derived(posts)

    validate_posts(posts)
    return posts.sort_values(Col.CREATED_AT, kind="stable").reset_index(drop=True)


def validate_posts(posts: pd.DataFrame) -> None:
    """Check invariants of a loaded posts table. Raises :class:`SchemaError`."""
    problems: list[str] = []

    if not posts[Col.USER_ID].str.fullmatch(_NUMERIC_ID).all():
        problems.append(f"{Col.USER_ID} contains non-numeric identifiers")

    # post_url is the primary key: post_id can be damaged upstream (see _coerce_types).
    if posts[Col.POST_URL].duplicated().any():
        problems.append(f"{Col.POST_URL} is not unique")

    if posts[Col.CREATED_AT].isna().any():
        problems.append(f"{Col.CREATED_AT} has unparseable timestamps")

    for col in COUNT_COLUMNS:
        if (posts[col] < 0).any():
            problems.append(f"{col} has negative values")

    if problems:
        raise SchemaError("; ".join(problems))


def _check_columns(raw: pd.DataFrame) -> None:
    missing = set(RAW_TO_CANONICAL) - set(raw.columns)
    if missing:
        raise SchemaError(f"missing columns: {sorted(missing)}")


def _coerce_types(posts: pd.DataFrame) -> pd.DataFrame:
    out = posts.copy()
    for col in ID_COLUMNS:
        out[col] = out[col].str.strip()

    # Some exports pass through spreadsheet software, which rewrites long IDs in
    # scientific notation (e.g. 2.58531E+16). The original value is unrecoverable.
    damaged = ~out[Col.POST_ID].str.fullmatch(_NUMERIC_ID)
    if damaged.any():
        logger.warning("%d post_id values are damaged and set to NA", int(damaged.sum()))
        out[Col.POST_ID] = out[Col.POST_ID].mask(damaged)
    out[Col.TEXT] = out[Col.TEXT].replace("", pd.NA)
    out[Col.CREATED_AT] = pd.to_datetime(out[Col.CREATED_AT], errors="coerce")
    for col in COUNT_COLUMNS:
        out[col] = pd.to_numeric(out[col], errors="raise").astype("int64")
    return out


def _add_derived(posts: pd.DataFrame) -> pd.DataFrame:
    out = posts.copy()
    out[Col.IS_REEL] = out[Col.POST_URL].str.contains("/reel/", regex=False)
    out[Col.ENGAGEMENT] = out[Col.COMMENTS] + out[Col.SHARES] + out[Col.REACTIONS_TOTAL]

    reactions = out[Col.REACTIONS_RAW].map(_parse_reactions)
    for kind in REACTION_TYPES:
        out[f"reaction_{kind.lower()}"] = reactions.map(lambda r, k=kind: r.get(k, 0))
    return out


def _parse_reactions(value: str) -> dict[str, int]:
    if not value:
        return {}
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise SchemaError(f"invalid reactions JSON: {value!r}") from exc
    return {str(k): int(v) for k, v in parsed.items()}
