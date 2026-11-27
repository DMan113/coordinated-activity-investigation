from __future__ import annotations

import pytest

from conftest import make_row
from coordination.loading import SchemaError, load_posts
from coordination.schema import Col


def test_ids_keep_full_precision(write_csv) -> None:  # type: ignore[no-untyped-def]
    posts = load_posts(write_csv([make_row(**{"Post ID": "122301357290206161"})]))
    assert posts.loc[0, Col.POST_ID] == "122301357290206161"


def test_derived_columns(write_csv) -> None:  # type: ignore[no-untyped-def]
    posts = load_posts(write_csv([make_row()]))
    row = posts.iloc[0]
    assert row[Col.ENGAGEMENT] == 1 + 2 + 3
    assert bool(row[Col.IS_REEL])
    assert row["reaction_like"] == 2
    assert row["reaction_angry"] == 0


def test_empty_reactions_and_text(write_csv) -> None:  # type: ignore[no-untyped-def]
    posts = load_posts(write_csv([make_row(Reactions="{}", Text="")]))
    assert posts.loc[0, "reaction_like"] == 0
    assert posts[Col.TEXT].isna().all()


def test_sorted_by_time(write_csv) -> None:  # type: ignore[no-untyped-def]
    rows = [
        make_row(**{"Post URL": "u2", "Post Created Time": "2026-03-05 00:00:00"}),
        make_row(**{"Post URL": "u1", "Post Created Time": "2026-03-04 00:00:00"}),
    ]
    assert load_posts(write_csv(rows))[Col.POST_URL].tolist() == ["u1", "u2"]


def test_duplicate_post_url_rejected(write_csv) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(SchemaError, match="not unique"):
        load_posts(write_csv([make_row(), make_row()]))


def test_missing_column_rejected(write_csv, tmp_path) -> None:  # type: ignore[no-untyped-def]
    path = tmp_path / "bad.csv"
    path.write_text("User ID,Text\n1,hello\n", encoding="utf-8")
    with pytest.raises(SchemaError, match="missing columns"):
        load_posts(path)


def test_spreadsheet_damaged_post_id_becomes_na(write_csv, caplog) -> None:  # type: ignore[no-untyped-def]
    posts = load_posts(write_csv([make_row(**{"Post ID": "2.58531E+16"})]))
    assert posts[Col.POST_ID].isna().all()
    assert "damaged" in caplog.text


def test_non_numeric_user_id_rejected(write_csv) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(SchemaError, match="non-numeric"):
        load_posts(write_csv([make_row(**{"User ID": "abc"})]))


def test_negative_count_rejected(write_csv) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(SchemaError, match="negative"):
        load_posts(write_csv([make_row(**{"Share Count": "-1"})]))


def test_unparseable_timestamp_rejected(write_csv) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(SchemaError, match="timestamps"):
        load_posts(write_csv([make_row(**{"Post Created Time": "yesterday"})]))


def test_broken_reactions_json_rejected(write_csv) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(SchemaError, match="reactions"):
        load_posts(write_csv([make_row(Reactions="{Like: 2")]))
