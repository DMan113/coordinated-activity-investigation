"""Canonical column names and the mapping from the raw export.

Every module refers to columns through :class:`Col` so a renamed source field
only needs to change here.
"""

from __future__ import annotations

from typing import Final


class Col:
    """Canonical (snake_case) column names used after loading."""

    USER_ID: Final = "user_id"
    USER_NAME: Final = "user_name"
    USER_URL: Final = "user_url"
    POST_ID: Final = "post_id"
    POST_URL: Final = "post_url"
    TEXT: Final = "text"
    CREATED_AT: Final = "created_at"
    COMMENTS: Final = "comments"
    SHARES: Final = "shares"
    REACTIONS_TOTAL: Final = "reactions_total"
    REACTIONS_RAW: Final = "reactions_raw"
    VIDEO_VIEWS: Final = "video_views"
    PLAYS: Final = "plays"
    VIDEO_POST_VIEWS: Final = "video_post_views"

    # Derived during loading
    IS_REEL: Final = "is_reel"
    ENGAGEMENT: Final = "engagement"


RAW_TO_CANONICAL: Final[dict[str, str]] = {
    "User ID": Col.USER_ID,
    "User Name": Col.USER_NAME,
    "User URL": Col.USER_URL,
    "Post ID": Col.POST_ID,
    "Post URL": Col.POST_URL,
    "Text": Col.TEXT,
    "Post Created Time": Col.CREATED_AT,
    "Comments Count": Col.COMMENTS,
    "Share Count": Col.SHARES,
    "Reaction Total Count": Col.REACTIONS_TOTAL,
    "Reactions": Col.REACTIONS_RAW,
    "Video View Count": Col.VIDEO_VIEWS,
    "Play Count": Col.PLAYS,
    "Video Post View": Col.VIDEO_POST_VIEWS,
}

# Identifiers are 15-17 digit integers: reading them as float silently loses precision.
ID_COLUMNS: Final[tuple[str, ...]] = (Col.USER_ID, Col.POST_ID)

COUNT_COLUMNS: Final[tuple[str, ...]] = (
    Col.COMMENTS,
    Col.SHARES,
    Col.REACTIONS_TOTAL,
    Col.VIDEO_VIEWS,
    Col.PLAYS,
    Col.VIDEO_POST_VIEWS,
)

REACTION_TYPES: Final[tuple[str, ...]] = (
    "Like",
    "Love",
    "Care",
    "Haha",
    "Wow",
    "Sad",
    "Angry",
)
