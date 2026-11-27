"""End to end: from a raw CSV to the three output tables, on synthetic data."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from conftest import make_row
from coordination.__main__ import main
from coordination.pipeline import default_signals
from coordination.signals import Signal

TEMPLATE = "People of Iran raise their voices for freedom, justice and human rights #Freelran"


def _rows() -> list[dict[str, str]]:
    rows = []
    k = 0
    # Two accounts post the same template within minutes on three different days.
    for day in (1, 3, 5):
        for uid, name, minute in (("111", "Alpha", "10"), ("222", "Beta", "14")):
            k += 1
            rows.append(
                make_row(
                    **{
                        "User ID": uid,
                        "User Name": name,
                        "Post ID": str(k),
                        "Post URL": f"https://www.facebook.com/reel/{k}/",
                        "Text": TEMPLATE,
                        "Post Created Time": f"2026-03-0{day} 10:{minute}:00",
                    }
                )
            )
    # An unrelated account posting at irregular, human-looking times.
    for day, clock in ((2, "18:07:13"), (4, "21:42:51"), (6, "08:03:29")):
        k += 1
        rows.append(
            make_row(
                **{
                    "User ID": "333",
                    "User Name": "Gamma",
                    "Post ID": str(k),
                    "Post URL": f"https://www.facebook.com/reel/{k}/",
                    "Text": f"Cooking pasta with fresh tomatoes, day {day} of the series",
                    "Post Created Time": f"2026-03-0{day} {clock}",
                }
            )
        )
    return rows


def test_default_signals_are_valid_and_uniquely_named() -> None:
    signals = default_signals()
    assert all(isinstance(s, Signal) for s in signals)
    names = [s.name for s in signals]
    assert len(names) == len(set(names))


def test_main_writes_outputs(write_csv, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    out = tmp_path / "out"
    main([str(write_csv(_rows())), str(out)])

    accounts = pd.read_csv(out / "all_accounts.csv", dtype={"user_id": str})
    flagged = pd.read_csv(out / "suspicious_accounts.csv", dtype={"user_id": str})
    grades = pd.read_csv(out / "signal_grades.csv", dtype={"user_id": str})

    assert set(accounts["user_id"]) == {"111", "222", "333"}
    assert {"111", "222"} <= set(flagged["user_id"])
    assert "333" not in set(flagged["user_id"])
    # Every signal has a column, even if it found nothing.
    assert sum(c.startswith("level_") for c in accounts.columns) == len(default_signals())
    assert {"user_id", "signal", "axis", "level", "evidence"} <= set(grades.columns)
