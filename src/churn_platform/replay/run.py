"""Command-line entry point for the policy replay.

    python -m churn_platform.replay --features data/features/loans.parquet \\
        --initial-end 2010Q4 --out docs/results

    python -m churn_platform.replay --synthetic --n-trials 3 --out /tmp/replay

Steps: tune XGBoost once with Optuna on the initial window (temporal
validation on its last periods, every trial logged to MLflow), replay every
policy forward in time with the tuned parameters, register each trained model
in the MLflow registry (aliases point at each policy's final model), and write
`replay.json` with per-period metrics, bootstrap intervals and decisions.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from churn_platform.config import REPO_ROOT
from churn_platform.features.loan_columns import (
    CATEGORICAL_COLS,
    FEATURE_COLS,
    LABEL,
    PERIOD_COL,
    transform_pandas,
)
from churn_platform.replay.engine import (
    DEFAULT_POLICIES,
    ReplayConfig,
    _cast_categories,
    run_replay,
)
from churn_platform.replay.stats import decision_counts, summarize

log = logging.getLogger("replay.run")

MODEL_NAME = "loan_default_xgboost"


def _xgb(params: dict[str, Any], n_jobs: int, seed: int, **extra: Any):
    from xgboost import XGBClassifier

    return XGBClassifier(**params, objective="binary:logistic", eval_metric="auc",
                         tree_method="hist", enable_categorical=True, n_jobs=n_jobs,
                         random_state=seed, verbosity=0, **extra)


def tune(df: pd.DataFrame, initial_end: str, window: int, val_periods: int,
         n_trials: int, n_jobs: int, seed: int, use_mlflow: bool,
         label_delay: int = 0, label: str = LABEL) -> dict[str, Any]:
    """Optuna TPE search on the initial window with a temporal validation split.

    With a label delay the window ends `label_delay` periods before
    `initial_end`, so tuning only sees outcomes known when the initial model
    is deployed.
    """
    import optuna
    from sklearn.metrics import roc_auc_score

    from churn_platform.train.search_space import suggest_params

    periods = sorted(df[PERIOD_COL].unique())
    i0 = periods.index(initial_end) - label_delay
    win = periods[max(0, i0 - window + 1): i0 + 1]
    val_p, tr_p = win[-val_periods:], win[:-val_periods]
    vocab = {c: sorted(df[c].dropna().astype(str).unique()) for c in CATEGORICAL_COLS}
    tr = df[df[PERIOD_COL].isin(tr_p)]
    va = df[df[PERIOD_COL].isin(val_p)]
    Xtr, ytr = _cast_categories(tr[FEATURE_COLS], vocab), tr[label].astype(int)
    Xva, yva = _cast_categories(va[FEATURE_COLS], vocab), va[label].astype(int)
    log.info("tuning on %d rows (%s..%s), validating on %d rows (%s..%s)",
             len(tr), tr_p[0], tr_p[-1], len(va), val_p[0], val_p[-1])

    if use_mlflow:
        import mlflow

    trials: list[dict[str, Any]] = []

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial)
        m = _xgb(params, n_jobs, seed, early_stopping_rounds=50)
        t0 = time.perf_counter()
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        auc = float(roc_auc_score(yva, m.predict_proba(Xva)[:, 1]))
        best_it = int(m.best_iteration) if m.best_iteration is not None else params["n_estimators"] - 1
        trial.set_user_attr("best_iteration", best_it)
        trials.append({"number": trial.number, "val_auc": auc, "best_iteration": best_it,
                       "seconds": time.perf_counter() - t0})
        if use_mlflow:
            with mlflow.start_run(run_name=f"trial_{trial.number:03d}", nested=True):
                mlflow.log_params(params)
                mlflow.log_metrics({"val_auc": auc, "best_iteration": best_it})
        log.info("trial %2d val_auc=%.4f best_iter=%d", trial.number, auc, best_it)
        return auc

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    best = dict(study.best_params)
    n_est = int(study.best_trial.user_attrs["best_iteration"]) + 1
    best["n_estimators"] = n_est
    return {"params": best, "best_val_auc": float(study.best_value), "trials": trials,
            "train_periods": [tr_p[0], tr_p[-1]], "val_periods": [val_p[0], val_p[-1]],
            "n_train": len(tr), "n_val": len(va)}


def _register(res, tuned: dict[str, Any], summary: dict[str, Any],
              alias_prefix: str = "") -> dict[str, str]:
    """Log every trained model to the registry and point one alias per policy at it."""
    import mlflow
    import mlflow.xgboost
    import xgboost

    reqs = [f"xgboost=={xgboost.__version__}"]  # skips slow requirement inference
    client = mlflow.tracking.MlflowClient()
    versions: dict[str, str] = {}
    for mid, tm in sorted(res.models.items(), key=lambda kv: kv[1].end_period):
        with mlflow.start_run(run_name=f"fit_{alias_prefix}{mid}", nested=True):
            mlflow.log_params({"window_end": tm.end_period, "n_train": tm.n_train,
                               "label_delay": res.config["label_delay"],
                               "train_label": res.config["train_label_col"]})
            mlflow.log_metric("train_seconds", tm.train_seconds)
            info = mlflow.xgboost.log_model(tm.model, artifact_path="model",
                                            registered_model_name=MODEL_NAME,
                                            pip_requirements=reqs)
            versions[mid] = str(info.registered_model_version)
            client.set_model_version_tag(MODEL_NAME, versions[mid], "window_end",
                                         tm.end_period)
    for pol, models in res.live.items():
        client.set_registered_model_alias(MODEL_NAME, alias_prefix + pol.replace("_", "-"),
                                          versions[models[-1]])
        with mlflow.start_run(run_name=f"policy_{pol}", nested=True):
            for step, row in enumerate(summary["per_period"][pol]):
                mlflow.log_metrics({"auc": row["auc"], "auprc": row["auprc"]}, step=step)
    return versions


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description="Replay retraining policies forward in time.")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--features", type=Path, help="parquet written by features/loans.py")
    src.add_argument("--synthetic", action="store_true",
                     help="small synthetic loans (offline smoke run, not for results)")
    ap.add_argument("--initial-end", default="2010Q4")
    ap.add_argument("--last-period", default=None)
    ap.add_argument("--window", type=int, default=8)
    ap.add_argument("--val-periods", type=int, default=2)
    ap.add_argument("--n-trials", type=int, default=30)
    ap.add_argument("--max-train-rows", type=int, default=200_000)
    ap.add_argument("--margin", type=float, default=0.002)
    ap.add_argument("--n-boot", type=int, default=1_000)
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--label-delay", type=int, default=0,
                    help="periods before an outcome is known (12 = matured 36-month loans)")
    ap.add_argument("--train-label", default=None,
                    help="column to train and gate on (default: the evaluation label)")
    ap.add_argument("--labels", type=Path, default=None,
                    help="parquet with id plus extra label columns, joined on id")
    ap.add_argument("--params-from", type=Path, default=None,
                    help="reuse the tuned parameters of an earlier replay.json")
    ap.add_argument("--out-name", default="replay.json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "docs" / "results")
    ap.add_argument("--mlflow-uri", default=None,
                    help="default: sqlite store under data/mlflow_replay/")
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args(argv)

    if args.synthetic:
        from churn_platform.data.lending_club import make_synthetic_loans

        df = transform_pandas(make_synthetic_loans())
        initial_end = "2012Q4" if args.initial_end == "2010Q4" else args.initial_end
    else:
        df = pd.read_parquet(args.features)
        initial_end = args.initial_end
    if args.labels is not None:
        extra = pd.read_parquet(args.labels)
        df = df.merge(extra, on="id", how="left", validate="one_to_one")
    train_label = args.train_label or LABEL

    use_mlflow = not args.no_mlflow
    stem = Path(args.out_name).stem
    alias_prefix = "" if stem == "replay" else stem.replace("_", "-") + "-"
    if use_mlflow:
        import mlflow

        uri = args.mlflow_uri
        if uri is None:
            store = REPO_ROOT / "data" / "mlflow_replay"
            store.mkdir(parents=True, exist_ok=True)
            uri = f"sqlite:///{(store / 'mlflow.db').as_posix()}"
            mlflow.set_tracking_uri(uri)
            if mlflow.get_experiment_by_name("loan-default-replay") is None:
                mlflow.create_experiment("loan-default-replay",
                                         artifact_location=(store / "artifacts").as_uri())
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment("loan-default-replay")
        mlflow.start_run(run_name=f"{Path(args.out_name).stem}_{int(time.time())}")

    t_start = time.perf_counter()
    if args.params_from is not None:
        prev = json.loads(args.params_from.read_text())
        tuned = {**prev["tuning"], "reused_from": args.params_from.name}
    else:
        tuned = tune(df, initial_end, args.window, args.val_periods, args.n_trials,
                     args.n_jobs, args.seed, use_mlflow, args.label_delay, train_label)
    log.info("tuned params: %s (val AUC %.4f)", tuned["params"], tuned["best_val_auc"])

    def trainer(X: pd.DataFrame, y: pd.Series):
        m = _xgb(tuned["params"], args.n_jobs, args.seed)
        m.fit(X, y, verbose=False)
        return m

    cfg = ReplayConfig(window_periods=args.window, max_train_rows=args.max_train_rows,
                       promotion_margin=args.margin, label_delay=args.label_delay,
                       seed=args.seed)
    res = run_replay(df, period_col=PERIOD_COL, label_col=LABEL, feature_cols=FEATURE_COLS,
                     categorical_cols=CATEGORICAL_COLS, initial_end=initial_end,
                     trainer=trainer, policies=DEFAULT_POLICIES, cfg=cfg,
                     last_period=args.last_period,
                     train_label_col=None if train_label == LABEL else train_label)
    summary = summarize(res, n_boot=args.n_boot, seed=args.seed)
    decisions = decision_counts(res)

    initial_id = res.live["never"][0]
    psi_over_time = {p: res.drift[(initial_id, p)]["psi"]
                     for p in res.periods if (initial_id, p) in res.drift}
    by_period = (df.groupby(PERIOD_COL)[LABEL].agg(["size", "mean"])
                 .rename(columns={"size": "n", "mean": "default_rate"}))
    out = {
        "data": {"source": "synthetic" if args.synthetic else str(args.features.name),
                 "n_rows": len(df),
                 "periods": {p: {"n": int(r.n), "default_rate": float(r.default_rate)}
                             for p, r in by_period.iterrows()}},
        "config": {**res.config, "n_trials": args.n_trials, "val_periods": args.val_periods,
                   "n_boot": args.n_boot},
        "tuning": tuned,
        "models": {m: {"end_period": t.end_period, "n_train": t.n_train,
                       "train_seconds": t.train_seconds} for m, t in res.models.items()},
        "summary": summary,
        "decisions": decisions,
        "events": res.events,
        "drift_initial_model": psi_over_time,
        "drift_events": {f"{m}|{p}": {k: v for k, v in d.items() if k != "psi"}
                         for (m, p), d in res.drift.items()},
        "runtime_seconds": None,
    }
    if use_mlflow:
        out["registry"] = {"model_name": MODEL_NAME,
                           "versions": _register(res, tuned, summary, alias_prefix)}
        mlflow.end_run()
    out["runtime_seconds"] = time.perf_counter() - t_start

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / args.out_name
    path.write_text(json.dumps(out, indent=1, default=_json_default))
    log.info("wrote %s", path)
    for pol, o in summary["overall"].items():
        d = decisions[pol]
        log.info("%-12s mean AUC %.4f %s  deployments %d  promoted %d rejected %d",
                 pol, o["mean_auc"], np.round(o["mean_auc_ci"], 4), d["deployments"],
                 d["gate_promoted"], d["gate_rejected"])
    return 0


def _json_default(o: Any) -> Any:
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))
