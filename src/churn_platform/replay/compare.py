"""Paired comparison of policies across several replays of the same quarters.

Each replay (`replay.json`) records which registered model every policy had
live in every scored quarter. This script reloads those models from the MLflow
registry, scores the quarters again and runs one bootstrap over loans for all
(replay, policy) pairs together, so differences between replays, such as the
same policy with and without a label delay, get paired intervals.

    python -m churn_platform.replay.compare --features data/features/loans.parquet \\
        --run nodelay=docs/results/replay_nodelay_2012.json \\
        --run delay12=docs/results/replay_delay12.json \\
        --run proxy6=docs/results/replay_proxy6.json \\
        --out docs/results/delay_comparison.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd

from churn_platform.config import REPO_ROOT
from churn_platform.features.loan_columns import CATEGORICAL_COLS, FEATURE_COLS, LABEL, PERIOD_COL
from churn_platform.replay.engine import _cast_categories
from churn_platform.replay.stats import summarize
from churn_platform.retrain.decision import auc_score

log = logging.getLogger("replay.compare")


def compare(df: pd.DataFrame, runs: dict[str, dict[str, Any]], load_model,
            n_boot: int = 1_000, seed: int = 0) -> dict[str, Any]:
    """`runs` maps a name to a loaded replay.json. `load_model(version)` returns a model."""
    periods = None
    for name, r in runs.items():
        ps = [row["period"] for row in next(iter(r["summary"]["per_period"].values()))]
        if periods is None:
            periods = ps
        elif ps != periods:
            raise ValueError(f"run {name!r} scores different periods")
    assert periods is not None

    vocab = {c: sorted(df[c].dropna().astype(str).unique()) for c in CATEGORICAL_COLS}
    rows = {p: np.flatnonzero(df[PERIOD_COL].to_numpy() == p) for p in periods}
    X = {p: _cast_categories(df.iloc[rows[p]][FEATURE_COLS], vocab) for p in periods}
    labels = {p: df[LABEL].to_numpy()[rows[p]].astype(int) for p in periods}

    live: dict[str, list[str]] = {}
    preds: dict[tuple[str, str], np.ndarray] = {}
    models: dict[str, Any] = {}
    check: list[float] = []
    for name, r in runs.items():
        versions = r["registry"]["versions"]
        for pol, per in r["summary"]["per_period"].items():
            key = f"{name}:{pol}"
            live[key] = []
            for row in per:
                mkey = f"{name}:{row['model']}"
                live[key].append(mkey)
                if (mkey, row["period"]) not in preds:
                    if mkey not in models:
                        models[mkey] = load_model(versions[row["model"]])
                    p = np.asarray(models[mkey].predict_proba(X[row["period"]]))[:, 1]
                    preds[(mkey, row["period"])] = p
                # the reloaded model must reproduce the AUC the replay recorded
                check.append(abs(auc_score(labels[row["period"]],
                                           preds[(mkey, row["period"])]) - row["auc"]))
    log.info("reloaded %d models, max AUC mismatch %.2e", len(models), max(check))
    res = SimpleNamespace(live=live, periods=periods, labels=labels, preds=preds)
    first = next(iter(runs))
    s = summarize(res, n_boot=n_boot, seed=seed, reference=f"{first}:never")
    return {"periods": periods, "runs": list(runs), "overall": s["overall"],
            "pairwise": s["pairwise"], "n_boot": n_boot, "max_auc_mismatch": max(check)}


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description="Paired comparison across replays.")
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--run", action="append", required=True, metavar="NAME=PATH")
    ap.add_argument("--n-boot", type=int, default=1_000)
    ap.add_argument("--mlflow-uri", default=None)
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "docs" / "results" /
                    "delay_comparison.json")
    args = ap.parse_args(argv)

    import mlflow
    import mlflow.xgboost

    from churn_platform.replay.run import MODEL_NAME

    uri = args.mlflow_uri or \
        f"sqlite:///{(REPO_ROOT / 'data' / 'mlflow_replay' / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(uri)
    runs = {}
    for spec in args.run:
        name, path = spec.split("=", 1)
        runs[name] = json.loads(Path(path).read_text())
    df = pd.read_parquet(args.features)
    out = compare(df, runs,
                  lambda v: mlflow.xgboost.load_model(f"models:/{MODEL_NAME}/{v}"),
                  n_boot=args.n_boot)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    log.info("wrote %s", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
