"""Run the full analysis and write the account tables.

Usage: ``python -m coordination [path/to/posts.csv] [output_dir]``
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd

from coordination.config import AnalysisConfig
from coordination.loading import load_posts
from coordination.normalize import add_text_features
from coordination.pipeline import default_signals, run_signals
from coordination.schema import Col
from coordination.scoring import GradeCol, assess, grade

FLAGGED = ("high", "medium (coordination)", "medium (authenticity)")
ORDER = {"high": 0, "medium (coordination)": 1, "medium (authenticity)": 2, "low": 3, "none": 4}


def account_table(
    posts: pd.DataFrame, grades: pd.DataFrame, signal_names: list[str]
) -> pd.DataFrame:
    """One row per account: identity, activity, assessment, level per signal, evidence."""
    base = posts.groupby(Col.USER_ID).agg(
        user_name=(Col.USER_NAME, "first"),
        user_url=(Col.USER_URL, "first"),
        n_posts=(Col.POST_URL, "size"),
        first_post=(Col.CREATED_AT, "min"),
        last_post=(Col.CREATED_AT, "max"),
        total_engagement=(Col.ENGAGEMENT, "sum"),
        median_engagement=(Col.ENGAGEMENT, "median"),
    )
    assessment = assess(grades, base.index).set_index(GradeCol.ACCOUNT)
    levels = (
        grades.assign(level=grades[GradeCol.LEVEL].map(lambda s: s.value if s else "-"))
        .pivot(index=GradeCol.ACCOUNT, columns=GradeCol.SIGNAL, values="level")
        .reindex(columns=signal_names)
        .add_prefix("level_")
    )
    table = base.join(assessment).join(levels).fillna({c: "-" for c in levels.columns})
    table = table.sort_values(
        ["assessment", "n_posts"], key=lambda s: s.map(ORDER) if s.name == "assessment" else -s
    )
    evidence = table.pop("evidence")
    return table.assign(evidence=evidence).reset_index()


def main(argv: list[str]) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    data = Path(argv[0]) if argv else Path("data/posts.csv")
    out = Path(argv[1]) if len(argv) > 1 else Path("outputs")
    out.mkdir(parents=True, exist_ok=True)

    config = AnalysisConfig()
    posts = add_text_features(load_posts(data))
    results = run_signals(posts, default_signals(config))
    grades = grade(results, posts, config.scoring)
    accounts = account_table(posts, grades, list(results))

    accounts.to_csv(out / "all_accounts.csv", index=False)
    accounts[accounts["assessment"].isin(FLAGGED)].to_csv(
        out / "suspicious_accounts.csv", index=False
    )
    grades.assign(
        axis=grades[GradeCol.AXIS].map(lambda a: a.value),
        level=grades[GradeCol.LEVEL].map(lambda s: s.value if s else None),
    ).to_csv(out / "signal_grades.csv", index=False)
    logging.info("assessment counts: %s", accounts["assessment"].value_counts().to_dict())


if __name__ == "__main__":
    main(sys.argv[1:])
