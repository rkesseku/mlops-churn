"""Per-period metrics and bootstrap intervals for a replay.

Intervals resample loans (rows) within each period with replacement. One set
of resampling weights per period and replicate is shared by every policy, so
differences between policies are paired. Weighted AUC and average precision
are computed in O(n) per replicate from a single sort per (model, period).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from churn_platform.replay.engine import ReplayResult

TOP_FRACTION = 0.10


@dataclass
class _Sorted:
    y: np.ndarray       # labels in ascending score order
    grp: np.ndarray     # tie-group index per sorted row
    order: np.ndarray   # argsort of the scores
    top: np.ndarray     # bool, row (original order) is in the top TOP_FRACTION by score


def _prep(y: np.ndarray, p: np.ndarray) -> _Sorted:
    order = np.argsort(p, kind="mergesort")
    ps = p[order]
    grp = np.r_[0, np.cumsum(ps[1:] != ps[:-1])]
    k = int(np.ceil(TOP_FRACTION * len(p)))
    top = np.zeros(len(p), dtype=bool)
    top[order[len(p) - k:]] = True
    return _Sorted(y[order].astype(float), grp, order, top)


def _wmetrics(s: _Sorted, w_orig: np.ndarray) -> tuple[float, float, float]:
    """Weighted AUC, average precision and top-decile capture."""
    w = w_orig[s.order]
    g = int(s.grp[-1]) + 1
    gp = np.bincount(s.grp, w * s.y, g)
    gn = np.bincount(s.grp, w * (1 - s.y), g)
    pos, neg = gp.sum(), gn.sum()
    if pos == 0 or neg == 0:
        return float("nan"), float("nan"), float("nan")
    below = np.cumsum(gn) - gn
    auc = float(np.sum(gp * (below + 0.5 * gn)) / (pos * neg))
    tp = np.cumsum(gp[::-1])
    fp = np.cumsum(gn[::-1])
    prec = tp / np.maximum(tp + fp, 1e-300)
    ap = float(np.sum(gp[::-1] / pos * prec))
    y_orig = np.empty_like(s.y)
    y_orig[s.order] = s.y
    cap = float(np.sum(w_orig * y_orig * s.top) / pos)
    return auc, ap, cap


def summarize(res: ReplayResult, n_boot: int = 1_000, seed: int = 0,
              ci_level: float = 0.95, reference: str = "never") -> dict[str, Any]:
    policies = list(res.live)
    periods = res.periods
    pairs = {(m, p) for pol in policies for m, p in zip(res.live[pol], periods, strict=True)}
    prepped = {(m, p): _prep(res.labels[p], res.preds[(m, p)]) for m, p in pairs}

    # point estimates
    point = {}
    for (m, p), s in prepped.items():
        point[(m, p)] = _wmetrics(s, np.ones(len(res.labels[p])))
    per_period: dict[str, list[dict[str, Any]]] = {}
    for pol in policies:
        rows = []
        for m, p in zip(res.live[pol], periods, strict=True):
            auc, ap, cap = point[(m, p)]
            y = res.labels[p]
            rows.append({"period": p, "model": m, "auc": auc, "auprc": ap,
                         "top10_capture": cap, "n": len(y),
                         "n_defaults": int(y.sum()),
                         "top10_defaults": int(np.rint(cap * y.sum()))})
        per_period[pol] = rows

    # bootstrap
    rng = np.random.default_rng(seed)
    n_m, n_p = len(policies), len(periods)
    boot = {k: np.empty((n_boot, n_m, n_p)) for k in ("auc", "auprc", "cap")}
    for b in range(n_boot):
        cache: dict[tuple[str, str], tuple[float, float, float]] = {}
        for j, p in enumerate(periods):
            n = len(res.labels[p])
            w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
            for i, pol in enumerate(policies):
                m = res.live[pol][j]
                if (m, p) not in cache:
                    cache[(m, p)] = _wmetrics(prepped[(m, p)], w)
                auc, ap, cap = cache[(m, p)]
                boot["auc"][b, i, j] = auc
                boot["auprc"][b, i, j] = ap
                boot["cap"][b, i, j] = cap

    a = (1 - ci_level) / 2
    q = [a, 1 - a]
    ref_i = policies.index(reference) if reference in policies else 0
    overall: dict[str, dict[str, Any]] = {}
    for i, pol in enumerate(policies):
        entry: dict[str, Any] = {}
        for key, name in (("auc", "auc"), ("auprc", "auprc"), ("cap", "top10_capture")):
            pt = float(np.mean([r[name] for r in per_period[pol]]))
            dist = boot[key][:, i, :].mean(axis=1)
            diff = dist - boot[key][:, ref_i, :].mean(axis=1)
            pt_ref = float(np.mean([r[name] for r in per_period[policies[ref_i]]]))
            entry[f"mean_{name}"] = pt
            entry[f"mean_{name}_ci"] = [float(x) for x in np.quantile(dist, q)]
            entry[f"diff_{name}_vs_{reference}"] = pt - pt_ref
            entry[f"diff_{name}_vs_{reference}_ci"] = [float(x) for x in np.quantile(diff, q)]
        entry["top10_defaults_total"] = int(sum(r["top10_defaults"] for r in per_period[pol]))
        overall[pol] = entry
        for j, row in enumerate(per_period[pol]):
            row["auc_ci"] = [float(x) for x in np.quantile(boot["auc"][:, i, j], q)]
            row["auprc_ci"] = [float(x) for x in np.quantile(boot["auprc"][:, i, j], q)]
    # Every ordered pair of policies: mean-over-periods difference with a paired interval.
    pairwise: dict[str, dict[str, Any]] = {}
    for i, a_pol in enumerate(policies):
        for k, b_pol in enumerate(policies):
            if i == k:
                continue
            entry = {}
            for key, name in (("auc", "auc"), ("auprc", "auprc"), ("cap", "top10_capture")):
                diff = boot[key][:, i, :].mean(axis=1) - boot[key][:, k, :].mean(axis=1)
                entry[name] = overall[a_pol][f"mean_{name}"] - overall[b_pol][f"mean_{name}"]
                entry[f"{name}_ci"] = [float(x) for x in np.quantile(diff, q)]
            pairwise[f"{a_pol}-{b_pol}"] = entry
    return {"per_period": per_period, "overall": overall, "pairwise": pairwise, "n_boot": n_boot,
            "ci_level": ci_level, "reference": reference}


def decision_counts(res: ReplayResult) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for pol in res.live:
        evs = [e for e in res.events if e["policy"] == pol]
        deployed = {m for m in res.live[pol]} - {res.live[pol][0]}
        out[pol] = {
            "decisions": len(evs),
            "drift_flags": sum(e["drift_severe"] for e in evs),
            "retrains_trained": sum(e["action"] in ("retrain", "promote", "reject") for e in evs),
            "deployments": sum(e["action"] in ("retrain", "promote") for e in evs),
            "gate_promoted": sum(e["action"] == "promote" for e in evs),
            "gate_rejected": sum(e["action"] == "reject" for e in evs),
            "train_seconds": float(sum(
                res.models[e["candidate"]].train_seconds for e in evs if "candidate" in e)),
            "distinct_models_deployed": len(deployed),
        }
    return out
