from __future__ import annotations

import pandas as pd

from coordination.normalize import (
    TextCol,
    add_text_features,
    extract_hashtags,
    normalize_text,
    strip_hashtags,
)
from coordination.schema import Col


def test_invisible_marks_and_spacing_removed() -> None:
    assert normalize_text("Hello‎  World ") == "hello world"


def test_stylised_unicode_folded() -> None:
    assert normalize_text("𝐓𝐡𝐞 𝐇𝐮𝐦𝐚𝐧") == "the human"
    assert normalize_text("Pᴀʀɪsᴀ Fᴀʟᴄᴏɴ") == "parisa falcon"


def test_deliberate_misspelling_is_preserved() -> None:
    # Homoglyph substitutions are evidence; normalisation must not erase them.
    assert normalize_text("#Freelran") == "#freelran"


def test_hashtags_deduplicated_in_order() -> None:
    assert extract_hashtags("#iran #free #iran") == ("iran", "free")


def test_strip_hashtags() -> None:
    assert strip_hashtags("people of iran #a #b") == "people of iran"


def test_hashtag_signature_is_order_free() -> None:
    posts = pd.DataFrame({Col.TEXT: ["x #b #a", "y #a #b", None]})
    out = add_text_features(posts)
    assert out[TextCol.HASHTAG_SIGNATURE].tolist() == ["a b", "a b", ""]
    assert out[TextCol.CORE].tolist() == ["x", "y", ""]
