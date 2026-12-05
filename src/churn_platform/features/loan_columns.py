"""Loan feature schema and a pandas mirror of the Spark loan transforms.

The Spark job (`features/loans.py`) is the production path. This pandas
version computes the same columns without a JVM, for unit tests and the
offline CI smoke run. A Spark-marked test checks that the two agree.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

LABEL = "defaulted"
ID_COL = "id"
PERIOD_COL = "period"

CATEGORICAL_COLS = [
    "grade", "sub_grade", "home_ownership", "verification_status", "purpose",
    "addr_state", "initial_list_status", "application_type",
]
NUMERIC_COLS = [
    "loan_amnt", "int_rate", "installment", "emp_length_years", "annual_inc",
    "dti", "delinq_2yrs", "fico_mid", "inq_last_6mths", "open_acc", "pub_rec",
    "revol_bal", "revol_util", "total_acc", "mort_acc", "pub_rec_bankruptcies",
    "credit_history_months", "loan_to_income", "installment_to_income",
]
FEATURE_COLS = NUMERIC_COLS + CATEGORICAL_COLS


def transform_pandas(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    s = out["emp_length"]
    years = pd.to_numeric(s.astype("string").str.extract(r"(\d+)")[0], errors="coerce")
    years = years.where(~s.astype("string").str.startswith("<").fillna(False), 0.0)
    out["emp_length_years"] = years.where(s.notna()).astype(float)

    first = pd.to_datetime(out["earliest_cr_line"], format="%b-%Y", errors="coerce")
    issue = pd.to_datetime(out["issue_d"])
    # Same convention as Spark's months_between on first-of-month dates.
    out["credit_history_months"] = (
        (issue.dt.year - first.dt.year) * 12 + (issue.dt.month - first.dt.month)
    ).astype(float)

    inc = out["annual_inc"].where(out["annual_inc"] > 0)
    out["loan_to_income"] = out["loan_amnt"] / inc
    out["installment_to_income"] = out["installment"] * 12 / inc
    out["fico_mid"] = (out["fico_range_low"] + out["fico_range_high"]) / 2
    out = out[[ID_COL, PERIOD_COL, *FEATURE_COLS, LABEL]]
    num = out[NUMERIC_COLS].astype(float)
    out[NUMERIC_COLS] = num.replace([np.inf, -np.inf], np.nan)
    return out.reset_index(drop=True)
