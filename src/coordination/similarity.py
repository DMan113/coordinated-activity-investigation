"""Pairwise text similarity between posts.

Shared by every signal that compares texts, so the representation (character
n-gram TF-IDF) is chosen once. Character n-grams tolerate small edits and
typos, which is how templated posts usually vary.

Texts are compared *without hashtags* (``text_core``). Otherwise two posts
consisting only of hashtags would count as copies of each other, and variants
of one template with different hashtag tails would split apart. Hashtags are
analysed separately.
"""

from __future__ import annotations

from typing import Final

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from coordination.config import SimilarityConfig
from coordination.normalize import TextCol
from coordination.schema import Col


class PairCol:
    """Columns of the table returned by :func:`similar_pairs`."""

    URL_A: Final = "post_url_a"
    URL_B: Final = "post_url_b"
    USER_A: Final = "user_id_a"
    USER_B: Final = "user_id_b"
    SIMILARITY: Final = "similarity"
    DT_SECONDS: Final = "dt_seconds"
    SAME_ACCOUNT: Final = "same_account"


def similar_pairs(posts: pd.DataFrame, config: SimilarityConfig) -> pd.DataFrame:
    """Return every pair of posts with similarity at or above the threshold.

    Posts whose text without hashtags is shorter than ``config.min_chars`` are
    ignored. Each unordered pair
    appears once. ``dt_seconds`` is the absolute gap between publication times.
    """
    eligible = posts[posts[TextCol.CORE].str.len() >= config.min_chars].reset_index(drop=True)
    if len(eligible) < 2:
        return _empty_pairs()

    vectors = TfidfVectorizer(analyzer="char_wb", ngram_range=config.ngram_range).fit_transform(
        eligible[TextCol.CORE]
    )
    sim = cosine_similarity(vectors, dense_output=True)
    rows, cols = np.triu_indices_from(sim, k=1)
    keep = sim[rows, cols] >= config.near_duplicate_threshold
    a, b = rows[keep], cols[keep]

    times = eligible[Col.CREATED_AT]
    users = eligible[Col.USER_ID].to_numpy()
    return pd.DataFrame(
        {
            PairCol.URL_A: eligible[Col.POST_URL].to_numpy()[a],
            PairCol.URL_B: eligible[Col.POST_URL].to_numpy()[b],
            PairCol.USER_A: users[a],
            PairCol.USER_B: users[b],
            PairCol.SIMILARITY: sim[a, b],
            PairCol.DT_SECONDS: (times.iloc[b].to_numpy() - times.iloc[a].to_numpy())
            .astype("timedelta64[s]")
            .astype("int64"),
            PairCol.SAME_ACCOUNT: users[a] == users[b],
        }
    ).assign(**{PairCol.DT_SECONDS: lambda d: d[PairCol.DT_SECONDS].abs()})


def _empty_pairs() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            PairCol.URL_A,
            PairCol.URL_B,
            PairCol.USER_A,
            PairCol.USER_B,
            PairCol.SIMILARITY,
            PairCol.DT_SECONDS,
            PairCol.SAME_ACCOUNT,
        ]
    )
