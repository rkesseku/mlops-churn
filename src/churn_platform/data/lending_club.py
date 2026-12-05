"""Lending Club loans: download, load and prepare the real data set.

Source: Kaggle data set `wordsforthewise/lending-club`, file
`accepted_2007_to_2018Q4.csv.gz` (about 393 MB compressed, listed CC0; the data
were originally published by Lending Club). Kaggle needs a signed-in account,
so the download is either done by hand in a browser or with the `kaggle` CLI
and the user's own `~/.kaggle/kaggle.json`. Raw files stay in `data/raw/`,
which is gitignored.

Preparation keeps 36-month loans issued 2007-2015 (every one of them had
reached its maturity date by the 2018Q4 snapshot) whose outcome is resolved,
and sets the label `defaulted` = 1 for charged-off or defaulted loans. Only
columns known at application time are kept, so the model cannot see payment
history.

`make_synthetic_loans` writes a small frame with the same schema and a planted
quarter-by-quarter shift. It exists for unit tests and the offline CI smoke run
of the replay; it is never used for reported results.

`early_default_labels` adds an early proxy label for the label-delay replay:
`default_12m` = 1 when the loan was charged off and its last payment came
within 12 months of issue. Charge-off follows about four to five months after
the last payment, so this outcome is known about 17 months after issue, or
`EARLY_LABEL_DELAY` = 6 quarters, against 12 quarters for the final outcome.
It uses the payment date only to build a label, never as a feature.

Usage:
    python -m churn_platform.data.lending_club download
    python -m churn_platform.data.lending_club prepare
    python -m churn_platform.data.lending_club early-labels
"""

from __future__ import annotations

import argparse
import logging
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from churn_platform.config import settings

log = logging.getLogger("lending_club")

KAGGLE_DATASET = "wordsforthewise/lending-club"
RAW_FILE = "accepted_2007_to_2018Q4.csv.gz"
PREPARED_FILE = "lending_club_36m_2007_2015.parquet"

LABEL = "defaulted"
ID_COL = "id"
TIME_COL = "issue_d"
PERIOD_COL = "period"
EARLY_LABEL = "default_12m"
EARLY_LABEL_MONTHS = 12
EARLY_LABEL_DELAY = 6  # quarters until default_12m is known for every loan
EARLY_LABELS_FILE = "lending_club_early_labels.parquet"

# Application-time columns. Everything about payments after issue is excluded.
RAW_COLUMNS = [
    "id", "issue_d", "loan_status", "term",
    "loan_amnt", "int_rate", "installment", "grade", "sub_grade",
    "emp_length", "home_ownership", "annual_inc", "verification_status",
    "purpose", "addr_state", "dti", "delinq_2yrs", "earliest_cr_line",
    "fico_range_low", "fico_range_high", "inq_last_6mths", "open_acc",
    "pub_rec", "revol_bal", "revol_util", "total_acc", "mort_acc",
    "pub_rec_bankruptcies", "initial_list_status", "application_type",
]

DEFAULT_STATUSES = {
    "Charged Off", "Default",
    "Does not meet the credit policy. Status:Charged Off",
}
PAID_STATUSES = {
    "Fully Paid",
    "Does not meet the credit policy. Status:Fully Paid",
}


def raw_path(raw_dir: Path | None = None) -> Path:
    return Path(raw_dir or settings.raw_data_dir) / RAW_FILE


def prepared_path(raw_dir: Path | None = None) -> Path:
    return Path(raw_dir or settings.raw_data_dir) / PREPARED_FILE


# ----- download ----------------------------------------------------------------


def _find_raw(raw_dir: Path) -> Path | None:
    """The .csv.gz itself, or a Kaggle archive.zip that contains it."""
    direct = raw_dir / RAW_FILE
    if direct.exists():
        return direct
    for zp in sorted(raw_dir.glob("*.zip")):
        with zipfile.ZipFile(zp) as zf:
            members = [m for m in zf.namelist() if m.endswith(RAW_FILE)]
            if members:
                log.info("Extracting %s from %s", members[0], zp.name)
                with zf.open(members[0]) as src, open(direct, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                return direct
    return None


def download(raw_dir: Path | None = None) -> Path:
    """Fetch the raw file with the kaggle CLI, or explain the manual route."""
    raw_dir = Path(raw_dir or settings.raw_data_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    found = _find_raw(raw_dir)
    if found:
        log.info("Raw file already present: %s", found)
        return found
    if shutil.which("kaggle"):
        cmd = ["kaggle", "datasets", "download", "-d", KAGGLE_DATASET,
               "-f", RAW_FILE, "-p", str(raw_dir)]
        log.info("Running: %s", " ".join(cmd))
        subprocess.run(cmd, check=True)
        found = _find_raw(raw_dir)
        if found:
            return found
    raise SystemExit(
        f"Could not find {RAW_FILE} in {raw_dir}.\n"
        f"Download it (Kaggle sign-in needed) from "
        f"https://www.kaggle.com/datasets/{KAGGLE_DATASET} and save either the file or "
        f"the full archive.zip into {raw_dir}, or install the kaggle CLI with your own "
        f"~/.kaggle/kaggle.json and rerun this command."
    )


# ----- prepare -----------------------------------------------------------------


def load_raw(path: Path, chunksize: int = 250_000) -> pd.DataFrame:
    """Read only the application-time columns, keeping 36-month loans."""
    parts = []
    for chunk in pd.read_csv(path, usecols=RAW_COLUMNS, chunksize=chunksize,
                             low_memory=False):
        chunk = chunk[chunk["term"].astype(str).str.strip() == "36 months"]
        parts.append(chunk)
    return pd.concat(parts, ignore_index=True)


def prepare(raw: pd.DataFrame, first_year: int = 2007, last_year: int = 2015
            ) -> tuple[pd.DataFrame, dict]:
    """Filter to resolved loans in the vintage range and add the label.

    Returns the prepared frame and a small dict of counts for the report
    (how many loans were dropped because their outcome was unresolved).
    """
    df = raw.copy()
    df[TIME_COL] = pd.to_datetime(df[TIME_COL], format="%b-%Y", errors="coerce")
    df = df[df[TIME_COL].dt.year.between(first_year, last_year)]
    n_in_range = len(df)
    resolved = df["loan_status"].isin(DEFAULT_STATUSES | PAID_STATUSES)
    unresolved_by_year = (
        df.loc[~resolved, TIME_COL].dt.year.value_counts().sort_index().to_dict()
    )
    df = df[resolved].copy()
    df[LABEL] = df["loan_status"].isin(DEFAULT_STATUSES).astype(int)
    df[PERIOD_COL] = df[TIME_COL].dt.to_period("Q").astype(str)
    df = df.drop(columns=["loan_status", "term"])
    df[ID_COL] = df[ID_COL].astype(str)
    # Microsecond timestamps: Spark cannot read pandas' default nanosecond type.
    df[TIME_COL] = df[TIME_COL].astype("datetime64[us]")
    counts = {
        "n_36m_in_range": n_in_range,
        "n_resolved": len(df),
        "n_unresolved": n_in_range - len(df),
        "unresolved_by_year": {int(k): int(v) for k, v in unresolved_by_year.items()},
    }
    return df.sort_values([TIME_COL, ID_COL]).reset_index(drop=True), counts


def early_default_labels(raw: pd.DataFrame, months: int = EARLY_LABEL_MONTHS) -> pd.DataFrame:
    """`id` and `default_12m` for 36-month loans.

    `raw` needs `id`, `issue_d`, `last_pymnt_d` (both "Mon-YYYY") and
    `loan_status`. A defaulted loan with no recorded payment counts as an early
    default.
    """
    issue = pd.to_datetime(raw["issue_d"], format="%b-%Y", errors="coerce")
    last = pd.to_datetime(raw["last_pymnt_d"], format="%b-%Y", errors="coerce")
    gap = (last.dt.year - issue.dt.year) * 12 + (last.dt.month - issue.dt.month)
    defaulted = raw["loan_status"].isin(DEFAULT_STATUSES)
    early = defaulted & (last.isna() | (gap <= months))
    return pd.DataFrame({ID_COL: raw[ID_COL].astype(str), EARLY_LABEL: early.astype(int)})


def load_early_label_columns(path: Path, chunksize: int = 250_000) -> pd.DataFrame:
    cols = [ID_COL, "issue_d", "last_pymnt_d", "loan_status", "term"]
    parts = []
    for chunk in pd.read_csv(path, usecols=cols, chunksize=chunksize, low_memory=False):
        parts.append(chunk[chunk["term"].astype(str).str.strip() == "36 months"])
    return pd.concat(parts, ignore_index=True)


# ----- synthetic stand-in (tests and offline CI only) --------------------------


def make_synthetic_loans(n_per_quarter: int = 400, quarters: int = 12, seed: int = 0
                         ) -> pd.DataFrame:
    """Loan-shaped data with a planted shift, in the prepared schema."""
    rng = np.random.default_rng(seed)
    grades = np.array(list("ABCDEFG"))
    frames = []
    start = pd.Period("2012Q1", freq="Q")
    for q in range(quarters):
        n = n_per_quarter
        shift = q / max(quarters - 1, 1)  # 0 -> 1 over the replay
        fico = rng.normal(700 - 25 * shift, 30, n).round()
        dti = np.clip(rng.normal(15 + 6 * shift, 7, n), 0, 60)
        inc = np.exp(rng.normal(11 - 0.2 * shift, 0.5, n))
        amt = np.clip(rng.normal(12000 + 4000 * shift, 6000, n), 1000, 40000).round(-2)
        grade_idx = np.clip(((760 - fico) / 25 + rng.normal(0, 0.8, n)).astype(int), 0, 6)
        rate = 6 + 3 * grade_idx + rng.normal(0, 1, n)
        # The weight on dti grows over time: a concept shift, not only covariates.
        logit = (-2.2 + 0.25 * grade_idx + (0.02 + 0.05 * shift) * (dti - 15)
                 - 0.004 * (fico - 700) + 0.2 * (amt / inc > 0.3))
        y = rng.random(n) < 1 / (1 + np.exp(-logit))
        period = start + q
        issue = period.start_time + pd.to_timedelta(rng.integers(0, 89, n), unit="D")
        issue = issue.to_period("M").to_timestamp().astype("datetime64[us]")
        cr_years = rng.integers(3, 30, n)
        frames.append(pd.DataFrame({
            ID_COL: [f"s{q:02d}{i:05d}" for i in range(n)],
            TIME_COL: issue,
            "loan_amnt": amt,
            "int_rate": rate.round(2),
            "installment": (amt * (rate / 1200) / (1 - (1 + rate / 1200) ** -36)).round(2),
            "grade": grades[grade_idx],
            "sub_grade": [f"{g}{k}" for g, k in zip(grades[grade_idx],
                                                     rng.integers(1, 6, n), strict=True)],
            "emp_length": rng.choice(["< 1 year", "1 year", "5 years", "10+ years", None], n),
            "home_ownership": rng.choice(["RENT", "MORTGAGE", "OWN"], n),
            "annual_inc": inc.round(),
            "verification_status": rng.choice(["Verified", "Not Verified",
                                               "Source Verified"], n),
            "purpose": rng.choice(["debt_consolidation", "credit_card", "other"], n),
            "addr_state": rng.choice(["CA", "NY", "TX", "FL"], n),
            "dti": dti.round(2),
            "delinq_2yrs": rng.poisson(0.3, n).astype(float),
            "earliest_cr_line": [
                (d - pd.DateOffset(years=int(k))).strftime("%b-%Y")
                for d, k in zip(issue, cr_years, strict=True)
            ],
            "fico_range_low": fico,
            "fico_range_high": fico + 4,
            "inq_last_6mths": rng.poisson(0.8, n).astype(float),
            "open_acc": rng.poisson(10, n).astype(float),
            "pub_rec": rng.poisson(0.1, n).astype(float),
            "revol_bal": np.exp(rng.normal(9, 1, n)).round(),
            "revol_util": np.clip(rng.normal(55, 22, n), 0, 120).round(1),
            "total_acc": rng.poisson(24, n).astype(float),
            "mort_acc": rng.poisson(1.5, n).astype(float),
            "pub_rec_bankruptcies": rng.poisson(0.1, n).astype(float),
            "initial_list_status": rng.choice(["w", "f"], n),
            "application_type": "Individual",
            LABEL: y.astype(int),
            PERIOD_COL: str(period),
        }))
    return pd.concat(frames, ignore_index=True)


# ----- CLI ---------------------------------------------------------------------


def _cli() -> int:
    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description="Lending Club data: download / prepare.")
    ap.add_argument("command", choices=["download", "prepare", "early-labels"])
    ap.add_argument("--raw-dir", type=Path, default=settings.raw_data_dir)
    args = ap.parse_args()
    if args.command == "download":
        download(args.raw_dir)
        return 0
    src = _find_raw(args.raw_dir) or download(args.raw_dir)
    log.info("Reading %s", src)
    if args.command == "early-labels":
        lab = early_default_labels(load_early_label_columns(src))
        out = Path(args.raw_dir) / EARLY_LABELS_FILE
        lab.to_parquet(out, index=False)
        log.info("Wrote %d early labels (%.1f%% early defaults) to %s",
                 len(lab), 100 * lab[EARLY_LABEL].mean(), out)
        return 0
    df, counts = prepare(load_raw(src))
    out = prepared_path(args.raw_dir)
    df.to_parquet(out, index=False)
    log.info("Wrote %d loans to %s (%s)", len(df), out, counts)
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
