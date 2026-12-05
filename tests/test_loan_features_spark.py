"""Spark loan features must match the pandas mirror used offline."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("pyspark")

from churn_platform.data.lending_club import make_synthetic_loans
from churn_platform.features.loan_columns import CATEGORICAL_COLS, NUMERIC_COLS, transform_pandas
from churn_platform.features.loans import build_spark, transform

pytestmark = pytest.mark.spark


def test_spark_loan_features_match_pandas(tmp_path):
    raw = make_synthetic_loans(n_per_quarter=60, quarters=3, seed=5)
    raw.loc[0, "emp_length"] = "n/a"
    raw.loc[1, "annual_inc"] = 0.0
    path = tmp_path / "raw.parquet"
    raw.to_parquet(path, index=False)

    spark = build_spark(cores=2)
    got = transform(spark.read.parquet(str(path))).toPandas()
    want = transform_pandas(raw)
    got = got.set_index("id").loc[want["id"]].reset_index()

    for col in NUMERIC_COLS:
        np.testing.assert_allclose(got[col].astype(float), want[col], rtol=1e-9,
                                   equal_nan=True, err_msg=col)
    for col in CATEGORICAL_COLS:
        assert (got[col].astype(str) == want[col].astype(str)).all(), col
    assert np.isnan(got.loc[0, "emp_length_years"])
    assert np.isnan(got.loc[1, "loan_to_income"])
