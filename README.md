# Investigating Coordinated Activity on Social Media

Test task: does a dataset of Facebook posts about Iran show evidence of
coordinated inauthentic behaviour?

**Report:** [`report/report.pdf`](report/report.pdf) (3 pages) ·
**Notebook:** [`notebooks/analysis.ipynb`](notebooks/analysis.ipynb) ·
**Flagged accounts:** [`outputs/suspicious_accounts.csv`](outputs/suspicious_accounts.csv)

## Findings in brief

- A shared source of text links 23 of 38 accounts; 19 show coordination (11 high, 8 medium).
  They post one protest-solidarity template with the same rare artefacts, including the look-alike
  hashtag `#Freelran` (Latin "l" for "I") used by 17 accounts to evade keyword moderation.
- Timing is coordinated only weakly: near-copies within 10 minutes exceed a permutation null
  (35 vs 19 expected, q = 0.015), but only two account pairs repeat on separate days.
- Flagged accounts hold 55% of posts and 83% of engagement in the sample; two accounts alone hold 48%.
- The best-supported explanation is a commercial engagement operation (moderate confidence): the
  protest slogan is fused with pro-army content, accounts ask for money and later rebrand.
  Operator identity is not assessed.

## Deliverables

| File | What it is |
|---|---|
| `report/report.pdf` | the report (HTML source next to it) |
| `outputs/suspicious_accounts.csv` | flagged accounts, level of every signal, evidence in words |
| `outputs/all_accounts.csv`, `outputs/signal_grades.csv` | all accounts; one row per account and signal |
| `notebooks/analysis.ipynb` | analysis narrative, tables, figures, case cards, competing hypotheses |
| `labels/` | narrative codebook and labels, blind reliability check, manual account checks |

## Setup

Python 3.12+. Install into the environment you already use (for example conda base);
no virtual environment is created by the project:

```bash
pip install -e ".[dev]"
```

Put the provided `posts.csv` into `data/` (it is not committed).

## Run

```bash
python -m coordination data/posts.csv outputs
```

Writes to `outputs/`:

- `suspicious_accounts.csv`: accounts assessed `high` or `medium`, with the level of every
  signal and the evidence behind it.
- `all_accounts.csv`: the same table for every account, including those not flagged.
- `signal_grades.csv`: one row per (account, signal), for auditing a single flag.

## Checks

```bash
ruff check .
ruff format --check .
mypy src
python -m pytest --cov
```

## Structure

```
src/coordination/
  schema.py      canonical column names, raw-to-canonical mapping
  loading.py     load + type coercion + validation of posts.csv
  normalize.py   text normalisation, hashtags
  similarity.py  character n-gram TF-IDF similarity between posts
  signals/       one detector per indicator (Strategy pattern), each on one axis:
                 coordination (accounts acting together) or authenticity (how one account posts)
  pipeline.py    the list of signals, run on one prepared table
  scoring.py     signal outputs -> evidence levels -> assessment per account
  plots.py       figures used by the notebook and the report
  impact.py      scale, timing and engagement of flagged accounts (cluster bootstrap)
  narratives.py  narrative labels, rule-based content flags, inter-annotator agreement
  robustness.py  sensitivity of findings to analyst-chosen thresholds
  stats.py       permutation p-values, Benjamini-Hochberg
labels/          narrative codebook, labels per post and per text unit, blind manual-check sample
notebooks/       analysis.ipynb: the narrative, tables, figures and case cards (rendered on GitHub)
outputs/         suspicious_accounts.csv, figures
report/          final report (max 3 pages)
tests/
```

## Design

- **Pipeline of pure functions**: load → validate → normalise → signals → score → report.
- **Signals as strategies**: every indicator implements `Signal.compute(posts) -> SignalResult`
  and declares its axis and strength (strong / moderate / weak). The scoring step depends only
  on the protocol, so indicators can be added or removed without touching the rest.
- **Rules, not weighted sums**: an account is `high` with a strong coordination signal or
  moderate evidence on both axes. Every flag can be traced to the signals that fired.
- **Validation at the boundary**: `loading.py` guarantees types and invariants; downstream code
  does not re-check them.

## Data notes

- `post_url` is the primary key. Two `Post ID` values were damaged upstream (written in
  scientific notation by spreadsheet software) and are set to NA.
- IDs are read as strings: as floats they lose precision.
