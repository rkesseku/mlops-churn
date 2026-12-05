"""Spark feature job for the Lending Club loans.

Input: the prepared parquet from `churn_platform.data.lending_club prepare`.
Output: one parquet with model features, the label, the loan id and the
issue quarter (`period`). The replay splits by period itself, so this job does
not write train/val/test files.

    spark-submit src/churn_platform/features/loans.py \\
        --input data/raw/lending_club_36m_2007_2015.parquet \\
        --output data/features/loans.parquet

On Windows, Spark's parquet writer needs winutils, so `--pandas-write`
collects the result and writes it with pandas instead.
"""

from __future__ import annotations

import argparse
import logging
import sys

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from churn_platform.features.loan_columns import (
    FEATURE_COLS,
    ID_COL,
    LABEL,
    PERIOD_COL,
)

log = logging.getLogger("features.loans")


def add_emp_length_years(df: DataFrame) -> DataFrame:
    """'< 1 year' -> 0, '10+ years' -> 10, 'n/a' or null -> null."""
    s = F.col("emp_length")
    digits = F.regexp_extract(s, r"(\d+)", 1)
    years = (
        F.when(s.startswith("<"), F.lit(0.0))
        .when(digits == "", F.lit(None).cast("double"))  # 'n/a' (ANSI cast would fail)
        .otherwise(digits.cast("double"))
    )
    return df.withColumn("emp_length_years", F.when(s.isNull(), None).otherwise(years))


def add_credit_history_months(df: DataFrame) -> DataFrame:
    """Months between the first credit line and the issue date."""
    first = F.to_date(F.concat(F.lit("01-"), F.col("earliest_cr_line")), "dd-MMM-yyyy")
    return df.withColumn(
        "credit_history_months",
        F.months_between(F.col("issue_d").cast("date"), first).cast("double"),
    )


def add_ratios(df: DataFrame) -> DataFrame:
    """Loan and monthly payment relative to income, mid-point of the FICO band."""
    inc = F.when(F.col("annual_inc") > 0, F.col("annual_inc"))
    return (
        df.withColumn("loan_to_income", F.col("loan_amnt") / inc)
        .withColumn("installment_to_income", F.col("installment") * 12 / inc)
        .withColumn("fico_mid", (F.col("fico_range_low") + F.col("fico_range_high")) / 2)
    )


TRANSFORMS = [add_emp_length_years, add_credit_history_months, add_ratios]


def transform(df: DataFrame) -> DataFrame:
    for fn in TRANSFORMS:
        df = fn(df)
    return df.select(ID_COL, PERIOD_COL, *FEATURE_COLS, LABEL)


def build_spark(app_name: str = "loan-features", cores: int = 4) -> SparkSession:
    spark = (
        SparkSession.builder.appName(app_name)
        .master(f"local[{cores}]")
        .config("spark.driver.memory", "6g")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.parquet.inferTimestampNTZ.enabled", "true")
        .config("spark.sql.legacy.parquet.nanosAsLong", "false")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def run(spark: SparkSession, input_path: str, output_path: str, pandas_write: bool) -> int:
    log.info("Reading %s", input_path)
    out = transform(spark.read.parquet(input_path))
    if pandas_write:
        pdf = out.toPandas()
        pdf.to_parquet(output_path, index=False)
        n = len(pdf)
    else:
        out.write.mode("overwrite").parquet(output_path)
        n = out.count()
    log.info("Wrote %d rows, %d features to %s", n, len(FEATURE_COLS), output_path)
    return n


def _cli() -> int:
    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description="Build loan features with Spark.")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--pandas-write", action="store_true",
                    help="collect and write with pandas (Windows without winutils)")
    ap.add_argument("--cores", type=int, default=4)
    args = ap.parse_args()
    spark = build_spark(cores=args.cores)
    try:
        run(spark, args.input, args.output, args.pandas_write)
    finally:
        spark.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
