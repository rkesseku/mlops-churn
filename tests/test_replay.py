"""Tests for the loan data module, the pandas loan features and the policy replay.

Everything runs offline on the synthetic loan stand-in. A stub trainer (logistic
regression) keeps the replay tests fast; one heavy test drives the CLI end to
end with XGBoost and Optuna but without MLflow.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from churn_platform.data.lending_club import (
    DEFAULT_STATUSES,
    EARLY_LABEL,
    early_default_labels,
    make_synthetic_loans,
    prepare,
)
from churn_platform.features.loan_columns import (
    CATEGORICAL_COLS,
    FEATURE_COLS,
    LABEL,
    NUMERIC_COLS,
    PERIOD_COL,
    transform_pandas,
)
from churn_platform.replay.engine import Policy, ReplayConfig, run_replay
from churn_platform.replay.stats import _prep, _wmetrics, decision_counts, summarize
from churn_platform.retrain.decision import auc_score, pr_auc_score

# ----- data preparation ----------------------------------------------------------


def _raw_rows() -> pd.DataFrame:
    return pd.DataFrame({
        "id": [1, 2, 3, 4, 5],
        "issue_d": ["Jan-2010", "Feb-2010", "Mar-2016", "Apr-2012", "May-2013"],
        "loan_status": ["Fully Paid", "Charged Off", "Fully Paid", "Current",
                        "Does not meet the credit policy. Status:Charged Off"],
        "term": [" 36 months"] * 5,
        "loan_amnt": [1000.0] * 5,
    })


def test_prepare_filters_years_and_unresolved_and_sets_label():
    df, counts = prepare(_raw_rows())
    assert list(df["id"]) == ["1", "2", "5"]          # 2016 dropped, Current dropped
    assert list(df[LABEL]) == [0, 1, 1]
    assert list(df[PERIOD_COL]) == ["2010Q1", "2010Q1", "2013Q2"]
    assert counts["n_unresolved"] == 1
    assert counts["unresolved_by_year"] == {2012: 1}
    assert "loan_status" not in df.columns
    assert "Default" in DEFAULT_STATUSES


def test_synthetic_loans_have_prepared_schema_and_shift():
    df = make_synthetic_loans(n_per_quarter=300, quarters=8, seed=1)
    assert df[PERIOD_COL].nunique() == 8
    rate = df.groupby(PERIOD_COL)[LABEL].mean()
    assert rate.iloc[-2:].mean() > rate.iloc[:2].mean()   # planted upward shift


def test_early_default_label_uses_last_payment_within_12_months():
    raw = pd.DataFrame({
        "id": [1, 2, 3, 4, 5],
        "issue_d": ["Jan-2010"] * 5,
        "last_pymnt_d": ["Dec-2010", "Feb-2011", None, "Jan-2011", "Mar-2010"],
        "loan_status": ["Charged Off", "Charged Off", "Charged Off", "Fully Paid",
                        "Does not meet the credit policy. Status:Charged Off"],
    })
    out = early_default_labels(raw)
    # 11 months: early; 13 months: late; never paid: early; paid off: 0; 2 months: early
    assert list(out[EARLY_LABEL]) == [1, 0, 1, 0, 1]
    assert list(out["id"]) == ["1", "2", "3", "4", "5"]


# ----- pandas features -------------------------------------------------------------


def test_transform_pandas_columns_and_values():
    raw = make_synthetic_loans(n_per_quarter=50, quarters=2, seed=2)
    raw.loc[0, "emp_length"] = "< 1 year"
    raw.loc[1, "emp_length"] = "10+ years"
    raw.loc[2, "emp_length"] = None
    raw.loc[3, "annual_inc"] = 0.0
    out = transform_pandas(raw)
    assert list(out.columns) == ["id", PERIOD_COL, *FEATURE_COLS, LABEL]
    assert out.loc[0, "emp_length_years"] == 0
    assert out.loc[1, "emp_length_years"] == 10
    assert np.isnan(out.loc[2, "emp_length_years"])
    assert np.isnan(out.loc[3, "loan_to_income"])          # no division by zero
    assert (out["credit_history_months"] % 12 == 0).all()  # synthetic lines are whole years
    assert np.allclose(out["fico_mid"], raw["fico_range_low"] + 2)
    assert out[NUMERIC_COLS].dtypes.map(lambda d: d.kind == "f").all()


# ----- weighted metrics -------------------------------------------------------------


def test_weighted_metrics_match_unweighted_with_unit_weights():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    p = np.round(rng.random(500), 2)  # ties on purpose
    auc, ap, cap = _wmetrics(_prep(y, p), np.ones(500))
    assert auc == pytest.approx(auc_score(y, p))
    assert ap == pytest.approx(pr_auc_score(y, p))
    assert 0 <= cap <= 1


def test_integer_weights_equal_row_duplication():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 200)
    p = rng.random(200)
    w = rng.integers(0, 3, 200).astype(float)
    rep = np.repeat(np.arange(200), w.astype(int))
    auc, ap, _ = _wmetrics(_prep(y, p), w)
    assert auc == pytest.approx(auc_score(y[rep], p[rep]))
    assert ap == pytest.approx(pr_auc_score(y[rep], p[rep]))


# ----- replay engine ----------------------------------------------------------------


class _Logit:
    def __init__(self, X: pd.DataFrame, y: pd.Series) -> None:
        from sklearn.linear_model import LogisticRegression

        self.cols = [c for c in X.columns if c not in CATEGORICAL_COLS]
        Xn = X[self.cols].fillna(0).to_numpy()
        self.mu, self.sd = Xn.mean(0), Xn.std(0) + 1e-9
        self.m = LogisticRegression(max_iter=500).fit((Xn - self.mu) / self.sd, y)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.m.predict_proba((X[self.cols].fillna(0).to_numpy() - self.mu) / self.sd)


@pytest.fixture(scope="module")
def replay_result():
    df = transform_pandas(make_synthetic_loans(n_per_quarter=400, quarters=10, seed=3))
    policies = (Policy("never", "never"), Policy("schedule_2q", "schedule", every=2),
                Policy("drift", "drift"), Policy("drift_gate", "drift_gate"),
                Policy("always", "always"))
    cfg = ReplayConfig(window_periods=3, n_gate_bootstrap=200, promotion_margin=0.0)
    calls: list[int] = []

    def trainer(X, y):
        calls.append(len(X))
        return _Logit(X, y)

    res = run_replay(df, period_col=PERIOD_COL, label_col=LABEL, feature_cols=FEATURE_COLS,
                     categorical_cols=CATEGORICAL_COLS, initial_end="2012Q4",
                     trainer=trainer, policies=policies, cfg=cfg)
    return res, calls


def test_replay_scores_every_later_period(replay_result):
    res, _ = replay_result
    assert res.periods[0] == "2013Q1" and len(res.periods) == 6
    for models in res.live.values():
        assert len(models) == len(res.periods)
        assert models[0] == "w2012Q4"


def test_never_keeps_initial_and_always_retrains_each_period(replay_result):
    res, _ = replay_result
    assert set(res.live["never"]) == {"w2012Q4"}
    assert res.live["always"] == ["w2012Q4"] + [f"w{p}" for p in res.periods[:-1]]


def test_schedule_retrains_every_two_periods(replay_result):
    res, _ = replay_result
    assert res.live["schedule_2q"] == ["w2012Q4", "w2012Q4", "w2013Q2", "w2013Q2",
                                       "w2013Q4", "w2013Q4"]


def test_models_are_trained_once_and_never_on_gate_or_future_rows(replay_result):
    res, calls = replay_result
    assert len(calls) == len(res.models)           # cache: one fit per window end
    for tm in res.models.values():
        assert tm.end_period <= res.periods[-2] or tm.end_period == "2012Q4"


def test_gate_events_carry_interval_and_consistent_action(replay_result):
    res, _ = replay_result
    gate_events = [e for e in res.events if e["policy"] == "drift_gate"
                   and e["action"] in ("promote", "reject")]
    for e in gate_events:
        assert e["gate_ci_lower"] <= e["gate_improvement"] <= e["gate_ci_upper"]
        assert (e["action"] == "promote") == (e["gate_ci_lower"] >= 0.0)
    # Every severe drift flag, and only those, sends a candidate to the gate.
    flags = [e for e in res.events if e["policy"] == "drift_gate" and e["drift_severe"]]
    assert len(gate_events) == len(flags) > 0
    # Before any deployment both drift policies see the same reference model.
    first_d = next(e for e in res.events if e["policy"] == "drift")
    first_g = next(e for e in res.events if e["policy"] == "drift_gate")
    assert first_d["drift_severe"] == first_g["drift_severe"]


def test_summary_and_decisions(replay_result):
    res, _ = replay_result
    s = summarize(res, n_boot=50, seed=0)
    assert set(s["overall"]) == set(res.live)
    never = s["overall"]["never"]
    assert never["diff_auc_vs_never"] == 0
    for o in s["overall"].values():
        lo, hi = o["mean_auc_ci"]
        assert lo <= o["mean_auc"] <= hi
    d = decision_counts(res)
    assert d["never"]["deployments"] == 0
    assert d["always"]["deployments"] == len(res.periods) - 1
    assert d["drift_gate"]["gate_promoted"] + d["drift_gate"]["gate_rejected"] == \
        d["drift_gate"]["retrains_trained"]


def test_initial_end_must_exist():
    df = transform_pandas(make_synthetic_loans(n_per_quarter=50, quarters=3))
    with pytest.raises(ValueError):
        run_replay(df, period_col=PERIOD_COL, label_col=LABEL, feature_cols=FEATURE_COLS,
                   categorical_cols=CATEGORICAL_COLS, initial_end="1999Q1",
                   trainer=lambda X, y: _Logit(X, y))


@pytest.fixture(scope="module")
def delayed_result():
    df = transform_pandas(make_synthetic_loans(n_per_quarter=300, quarters=12, seed=4))
    df["proxy"] = df[LABEL]  # identical values, so only the column choice is tested
    policies = (Policy("never", "never"), Policy("schedule_2q", "schedule", every=2),
                Policy("drift_gate", "drift_gate"), Policy("always", "always"))
    cfg = ReplayConfig(window_periods=3, n_gate_bootstrap=100, promotion_margin=0.0,
                       label_delay=2)
    seen: list[set[str]] = []

    def trainer(X, y):
        seen.append(set(df.loc[X.index, PERIOD_COL]))
        return _Logit(X, y)

    res = run_replay(df, period_col=PERIOD_COL, label_col=LABEL, feature_cols=FEATURE_COLS,
                     categorical_cols=CATEGORICAL_COLS, initial_end="2013Q2",
                     trainer=trainer, policies=policies, cfg=cfg, train_label_col="proxy")
    return res, seen


def test_label_delay_shifts_training_window_and_gate(delayed_result):
    res, seen = delayed_result
    periods = sorted(set().union(*seen) | set(res.periods) | {"2012Q1"})
    # The initial model only sees outcomes up to initial_end - 2 = 2012Q4.
    assert res.live["never"][0] == "w2012Q4"
    assert max(seen[0]) == "2012Q4"
    # Quarterly retraining always lags the decision period by the delay.
    for k, mid in enumerate(res.live["always"][1:], start=1):
        decided = res.periods[k - 1]
        assert mid == f"w{periods[periods.index(decided) - 2]}"
    # Gate rows come from the newest labelled period, never the one just scored.
    gate = [e for e in res.events if e.get("gate_period")]
    assert gate
    for e in gate:
        assert e["gate_period"] == periods[periods.index(e["period"]) - 2]
        assert e["candidate"] == f"w{e['gate_period']}"
    assert res.config["label_delay"] == 2 and res.config["train_label_col"] == "proxy"


def test_label_delay_must_leave_a_labelled_window():
    df = transform_pandas(make_synthetic_loans(n_per_quarter=50, quarters=4))
    with pytest.raises(ValueError, match="label_delay"):
        run_replay(df, period_col=PERIOD_COL, label_col=LABEL, feature_cols=FEATURE_COLS,
                   categorical_cols=CATEGORICAL_COLS, initial_end="2012Q2",
                   trainer=lambda X, y: _Logit(X, y), cfg=ReplayConfig(label_delay=2))


def test_compare_pairs_policies_across_replays(replay_result, delayed_result):
    from churn_platform.replay.compare import compare

    df = transform_pandas(make_synthetic_loans(n_per_quarter=400, quarters=10, seed=3))
    res, _ = replay_result
    # Two "runs" over the same quarters: the replay itself and a copy under another name.
    s = summarize(res, n_boot=20, seed=0)
    run = {"summary": {"per_period": s["per_period"]},
           "registry": {"versions": {m: m for m in res.models}}}
    out = compare(df, {"a": run, "b": run}, lambda v: res.models[v].model, n_boot=50)
    assert out["max_auc_mismatch"] < 1e-12
    assert out["periods"] == res.periods
    assert out["overall"]["a:always"]["mean_auc"] == pytest.approx(
        s["overall"]["always"]["mean_auc"])
    same = out["pairwise"]["a:always-b:always"]
    assert same["auc"] == 0 and same["auc_ci"] == [0.0, 0.0]   # identical models pair exactly
    # Replays that score different quarters cannot be paired.
    dres, _ = delayed_result
    ds = summarize(dres, n_boot=20, seed=0)
    other = {"summary": {"per_period": ds["per_period"]}, "registry": {"versions": {}}}
    with pytest.raises(ValueError, match="different periods"):
        compare(df, {"a": run, "c": other}, lambda v: None)


# ----- CLI end to end (XGBoost + Optuna, no MLflow) ------------------------------


@pytest.mark.heavy
def test_cli_synthetic_smoke(tmp_path):
    pytest.importorskip("xgboost")
    pytest.importorskip("optuna")
    from churn_platform.replay.run import main

    rc = main(["--synthetic", "--n-trials", "2", "--n-boot", "30", "--window", "3",
               "--no-mlflow", "--out", str(tmp_path)])
    assert rc == 0
    out = json.loads((tmp_path / "replay.json").read_text())
    assert set(out["summary"]["overall"]) == {"never", "schedule_4q", "drift",
                                             "drift_gate", "always"}
    assert out["tuning"]["params"]["n_estimators"] >= 1
    assert len(out["drift_initial_model"]) > 0
