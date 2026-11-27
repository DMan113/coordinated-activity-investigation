from __future__ import annotations

import csv
from pathlib import Path

import pytest

HEADER = [
    "User ID",
    "User Name",
    "User URL",
    "Post ID",
    "Post URL",
    "Text",
    "Post Created Time",
    "Comments Count",
    "Share Count",
    "Reaction Total Count",
    "Reactions",
    "Video View Count",
    "Play Count",
    "Video Post View",
]


def make_row(**overrides: str) -> dict[str, str]:
    row = {
        "User ID": "61586255042680",
        "User Name": "Account A",
        "User URL": "https://www.facebook.com/a",
        "Post ID": "122301357290206160",
        "Post URL": "https://www.facebook.com/reel/1/",
        "Text": "People of Iran raise their voices #FreeIran",
        "Post Created Time": "2026-03-04 09:27:50",
        "Comments Count": "1",
        "Share Count": "2",
        "Reaction Total Count": "3",
        "Reactions": '{"Like": 2, "Love": 1}',
        "Video View Count": "10",
        "Play Count": "20",
        "Video Post View": "10",
    }
    row.update(overrides)
    return row


@pytest.fixture
def write_csv(tmp_path: Path):  # type: ignore[no-untyped-def]
    def _write(rows: list[dict[str, str]]) -> Path:
        path = tmp_path / "posts.csv"
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=HEADER)
            writer.writeheader()
            writer.writerows(rows)
        return path

    return _write
