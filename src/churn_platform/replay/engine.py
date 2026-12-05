"""Time-forward replay of retraining policies.

The data are cut into ordered periods (issue quarters for the loans). An
initial model is trained on a window that ends at `initial_end`. Then, period
by period:

  1. the live model of every policy scores the new period (out of time: no
     model has seen that period),
  2. at the end of the period the existing drift check
     (`monitor.drift.score_drift`) compares the period with the live model's
     training data,
  3. each policy decides whether to retrain:
       never       keep the initial model for the whole replay
       schedule    retrain every `every` periods
       drift       retrain and deploy whenever the drift check is severe
       drift_gate  on severe drift, train a candidate and deploy it only if the
                   paired-bootstrap promotion gate (`retrain.decision`) says
                   so, scored on the gate slice of the period just finished
       always      retrain every period (reference point for the cost view)

A retrain fits the tuned XGBoost on the last `window_periods` periods (gate
rows excluded). Training is deterministic, so a candidate trained at the end
of period t is the same model whichever policy asked for it, and it is trained
once and cached.

Label delay. With `label_delay = D`, a decision made at the end of period t
can only use outcomes of periods up to t - D. A retrain then fits the window
ending at t - D, the gate scores the gate slice of period t - D, and the
initial model is fitted on the window ending at `initial_end - D`. Features
are available at once, so scoring and the drift check are unchanged. With
D = 0 outcomes are treated as known at the end of each period, which is
optimistic for 36-month loans. A 36-month loan has matured 12 quarters after
issue, so D = 12 is the realistic setting for the true default label.

`train_label_col` lets training and the gate use a different label from the
one used for evaluation, for example an early-default proxy that is known
sooner than the final outcome. Evaluation always uses `label_col`.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Protocol

import numpy as np
import pandas as pd

from churn_platform.monitor.drift import score_drift
from churn_platform.retrain.decision import (
    RetrainConfig,
    auc_score,
    decide_promotion,
    paired_bootstrap_improvement,
)

log = logging.getLogger("replay")

PolicyKind = Literal["never", "schedule", "drift", "drift_gate", "always"]


@dataclass(frozen=True)
class Policy:
    name: str
    kind: PolicyKind
    every: int = 4  # only for kind == "schedule"


DEFAULT_POLICIES = (
    Policy("never", "never"),
    Policy("schedule_4q", "schedule", every=4),
    Policy("drift", "drift"),
    Policy("drift_gate", "drift_gate"),
    Policy("always", "always"),
)


@dataclass(frozen=True)
class ReplayConfig:
    window_periods: int = 8
    max_train_rows: int | None = 200_000
    gate_fraction: float = 0.2
    drift_ref_rows: int = 50_000
    min_severe_features: int = 1
    promotion_margin: float = 0.002
    n_gate_bootstrap: int = 1_000
    label_delay: int = 0
    seed: int = 0


class Model(Protocol):
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray: ...


Trainer = Callable[[pd.DataFrame, pd.Series], Model]


@dataclass
class TrainedModel:
    model_id: str            # "w<end period>"
    end_period: str
    n_train: int
    train_seconds: float
    model: Any = field(repr=False)
    drift_ref: pd.DataFrame = field(repr=False)


@dataclass
class ReplayResult:
    periods: list[str]                      # scored periods, in order
    labels: dict[str, np.ndarray]           # period -> y (all rows)
    gate_masks: dict[str, np.ndarray]       # period -> bool mask of gate rows
    preds: dict[tuple[str, str], np.ndarray]  # (model_id, period) -> p (all rows)
    live: dict[str, list[str]]              # policy -> model_id live in each period
    events: list[dict[str, Any]]            # one row per (policy, decision period)
    models: dict[str, TrainedModel]
    drift: dict[tuple[str, str], dict[str, Any]]  # (ref model_id, period) -> summary
    config: dict[str, Any]


def _cast_categories(X: pd.DataFrame, vocab: dict[str, list[str]]) -> pd.DataFrame:
    X = X.copy()
    for col, cats in vocab.items():
        X[col] = pd.Categorical(X[col].astype("object"), categories=cats)
    return X


def run_replay(
    df: pd.DataFrame,
    *,
    period_col: str,
    label_col: str,
    feature_cols: list[str],
    categorical_cols: list[str],
    initial_end: str,
    trainer: Trainer,
    policies: tuple[Policy, ...] = DEFAULT_POLICIES,
    cfg: ReplayConfig | None = None,
    last_period: str | None = None,
    train_label_col: str | None = None,
) -> ReplayResult:
    cfg = cfg or ReplayConfig()
    all_periods = sorted(df[period_col].unique())
    if initial_end not in all_periods:
        raise ValueError(f"initial_end {initial_end!r} is not a period in the data")
    i0 = all_periods.index(initial_end)
    i_last = all_periods.index(last_period) if last_period else len(all_periods) - 1
    score_idx = list(range(i0 + 1, i_last + 1))
    delay = cfg.label_delay
    if delay < 0 or i0 - delay < 0:
        raise ValueError(f"label_delay {delay} leaves no labelled period before {initial_end}")
    if not score_idx:
        raise ValueError("no periods left to replay after initial_end")

    rng = np.random.default_rng(cfg.seed)
    df = df.reset_index(drop=True)
    is_gate = rng.random(len(df)) < cfg.gate_fraction
    vocab = {c: sorted(df[c].dropna().astype(str).unique()) for c in categorical_cols}
    X_all = _cast_categories(df[feature_cols], vocab)
    y_all = df[label_col].astype(int).to_numpy()
    y_fit = df[train_label_col or label_col].astype(int).to_numpy()
    period_rows = {p: np.flatnonzero(df[period_col].to_numpy() == p) for p in all_periods}

    models: dict[str, TrainedModel] = {}
    preds: dict[tuple[str, str], np.ndarray] = {}
    drift_cache: dict[tuple[str, str], dict[str, Any]] = {}

    def get_model(end_i: int) -> TrainedModel:
        end_p = all_periods[end_i]
        mid = f"w{end_p}"
        if mid in models:
            return models[mid]
        window = all_periods[max(0, end_i - cfg.window_periods + 1): end_i + 1]
        rows = np.concatenate([period_rows[p] for p in window])
        rows = rows[~is_gate[rows]]
        sub_rng = np.random.default_rng(cfg.seed + end_i)
        if cfg.max_train_rows and len(rows) > cfg.max_train_rows:
            rows = np.sort(sub_rng.choice(rows, cfg.max_train_rows, replace=False))
        t0 = time.perf_counter()
        model = trainer(X_all.iloc[rows], pd.Series(y_fit[rows]))
        secs = time.perf_counter() - t0
        ref_rows = rows
        if len(ref_rows) > cfg.drift_ref_rows:
            ref_rows = np.sort(sub_rng.choice(ref_rows, cfg.drift_ref_rows, replace=False))
        tm = TrainedModel(mid, end_p, len(rows), secs, model,
                          df.loc[ref_rows, feature_cols].reset_index(drop=True))
        models[mid] = tm
        log.info("trained %s on %d rows (%s..%s) in %.1fs",
                 mid, len(rows), window[0], window[-1], secs)
        return tm

    def predict(mid: str, period: str) -> np.ndarray:
        key = (mid, period)
        if key not in preds:
            rows = period_rows[period]
            preds[key] = np.asarray(models[mid].model.predict_proba(X_all.iloc[rows]))[:, 1]
        return preds[key]

    def drift_of(mid: str, period: str) -> dict[str, Any]:
        key = (mid, period)
        if key not in drift_cache:
            cur = df.loc[period_rows[period], feature_cols]
            rep = score_drift(models[mid].drift_ref, cur)
            psi = {r.feature: r.score for r in rep.results if r.method == "psi"}
            drift_cache[key] = {
                "severe": sorted(set(rep.severe_features)),
                "moderate": sorted(set(rep.moderate_features) - set(rep.severe_features)),
                "max_psi": max(psi.values()) if psi else 0.0,
                "psi": psi,
            }
        return drift_cache[key]

    initial = get_model(i0 - delay)
    periods = [all_periods[i] for i in score_idx]
    live: dict[str, list[str]] = {p.name: [] for p in policies}
    events: list[dict[str, Any]] = []
    gate_cfg = RetrainConfig(
        min_severe_features=cfg.min_severe_features,
        promotion_margin=cfg.promotion_margin,
        metric="auc",
        n_bootstrap=cfg.n_gate_bootstrap,
        bootstrap_seed=cfg.seed,
    )

    for pol in policies:
        current = initial.model_id
        since = 0
        for k, ti in enumerate(score_idx):
            period = all_periods[ti]
            live[pol.name].append(current)
            predict(current, period)
            if k == len(score_idx) - 1:
                break  # nothing left to score with a new model
            since += 1
            d = drift_of(current, period)
            severe = len(d["severe"]) >= cfg.min_severe_features
            ev: dict[str, Any] = {
                "policy": pol.name, "period": period, "live_before": current,
                "drift_severe": severe, "n_severe": len(d["severe"]),
                "max_psi": d["max_psi"], "action": "keep",
            }
            want = (
                pol.kind == "always"
                or (pol.kind == "schedule" and since >= pol.every)
                or (pol.kind in ("drift", "drift_gate") and severe)
            )
            if want:
                cand = get_model(ti - delay)
                if cand.model_id == current:
                    ev["action"] = "no_new_data"  # schedule fired before new labels arrived
                    events.append(ev)
                    continue
                if pol.kind == "drift_gate":
                    gp = all_periods[ti - delay]  # newest labelled period
                    gate = is_gate[period_rows[gp]]
                    yg = y_fit[period_rows[gp]][gate]
                    pc = predict(cand.model_id, gp)[gate]
                    pch = predict(current, gp)[gate]
                    point, lo, hi = paired_bootstrap_improvement(
                        yg, pc, pch, "auc", n_boot=cfg.n_gate_bootstrap,
                        seed=cfg.seed + ti)
                    dec = decide_promotion(auc_score(yg, pc), auc_score(yg, pch),
                                           gate_cfg, ci=(lo, hi), n_holdout=int(gate.sum()))
                    ev.update(gate_improvement=point, gate_ci_lower=lo, gate_ci_upper=hi,
                              gate_n=int(gate.sum()), gate_period=gp,
                              candidate=cand.model_id)
                    if dec.promote:
                        ev["action"] = "promote"
                        current, since = cand.model_id, 0
                    else:
                        ev["action"] = "reject"
                else:
                    ev["action"] = "retrain"
                    ev["candidate"] = cand.model_id
                    current, since = cand.model_id, 0
            events.append(ev)
        log.info("policy %-12s done: %d deployments", pol.name,
                 sum(e["action"] in ("retrain", "promote") for e in events
                     if e["policy"] == pol.name))

    return ReplayResult(
        periods=periods,
        labels={p: y_all[period_rows[p]] for p in periods},
        gate_masks={p: is_gate[period_rows[p]] for p in periods},
        preds=preds,
        live=live,
        events=events,
        models=models,
        drift=drift_cache,
        config={**asdict(cfg), "initial_end": initial_end,
                "label_col": label_col, "train_label_col": train_label_col or label_col,
                "policies": [asdict(p) for p in policies]},
    )
