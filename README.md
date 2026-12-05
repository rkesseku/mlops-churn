# MLOps Churn Platform

[![CI](https://github.com/rkesseku/mlops-churn/actions/workflows/ci.yml/badge.svg)](https://github.com/rkesseku/mlops-churn/actions/workflows/ci.yml)

An end-to-end MLOps system (Spark features, Optuna-tuned XGBoost, MLflow
registry, FastAPI in Docker, Kubernetes, Prometheus/Grafana) whose drift
detection and champion/challenger retraining are tested on **real temporal
drift**: 621,022 Lending Club loans issued 2007 to 2015, replayed quarter by
quarter. The label is loan default. The platform was built for subscription
churn, and the retraining question is the same for any risk score that ages:
when should the live model be replaced?

## Result on real drift

The initial model is trained on loans issued in 2009 and 2010 and then scores
20 later quarters (2011Q1 to 2015Q4, 603,589 loans) out of time. At the end of
each quarter the platform's PSI/KS drift check compares that quarter with the
live model's training data, and five policies decide whether to retrain. A
retrain refits the tuned XGBoost on the latest 8 quarters. Intervals are 95%
paired bootstraps over loans (1,000 draws).

| Policy | Mean quarterly AUC | AUC gain vs. never | Mean AUPRC | Models trained | Deployed |
|:--|:--|:--|:--|--:|--:|
| Never retrain | 0.650 [0.647, 0.654] | | 0.205 | 0 | 0 |
| Every 4 quarters | 0.670 [0.667, 0.674] | +0.020 [+0.018, +0.021] | 0.222 | 4 | 4 |
| Drift-triggered | 0.675 [0.672, 0.679] | +0.025 [+0.023, +0.026] | 0.227 | 17 | 17 |
| Drift-triggered + promotion gate | 0.670 [0.666, 0.673] | +0.019 [+0.018, +0.021] | 0.222 | 17 | 5 |
| Every quarter (reference) | 0.675 [0.672, 0.679] | +0.025 [+0.023, +0.027] | 0.227 | 19 | 19 |

What the replay shows:

- **Retraining matters.** The frozen 2010 model falls to AUC 0.62 to 0.65 for
  most of 2012 to 2014, while retrained models reach 0.70 by 2015. In the top
  decile of predicted risk, quarterly retraining catches 17,867 defaults across
  the 20 quarters against 15,103 for the frozen model.
- **The drift check cannot tell quarters apart.** PSI above 0.25 fired on 17
  of 19 quarter ends, driven by real changes in the book: Lending Club
  repricing (`int_rate`), the whole-loan program that made `initial_list_status`
  shift from 2012 on, and a changing purpose mix. Drift-triggered retraining
  therefore behaves almost exactly like retraining every quarter, and the
  trigger saves 2 of 19 fits.
- **The promotion gate is too strict here.** It promoted 5 of 17 drift-triggered
  candidates and rejected 12. Early gate slices were small (477 to 3,656 loans),
  so the intervals were wide. Later, two candidates had positive lower bounds
  (+0.0002, +0.0014) that still missed the 0.002 margin. The gated policy ends
  level with the yearly schedule (difference −0.0003, 95% CI −0.0007 to
  +0.0002) and 0.0055 AUC below ungated drift retraining (95% CI 0.0043 to
  0.0067).
- **Cost view.** Quarterly retraining beats the yearly schedule by
  0.0054 AUC (95% CI 0.0043 to
  0.0066) and catches 346 more top-decile defaults for 15 extra
  fits (about 501 s of extra training on a laptop, 4 threads). Compute is cheap
  at this scale, so the real price of a retrain is the validation and sign-off
  behind each deployment.

One assumption favours retraining: each quarter's outcomes are treated as
known at the end of that quarter. A lender only learns whether a 36-month loan
defaults over the following three years, so in practice the training data lag
far more. Results, per-quarter metrics and every decision are in
[`docs/results/replay.json`](docs/results/replay.json). The paper-style brief
is [`docs/brief/brief.pdf`](docs/brief/brief.pdf).

Reproduce (the Kaggle download needs your own sign-in):

```bash
pip install -e ".[dev]" pyspark
make lc-download      # or save accepted_2007_to_2018Q4.csv.gz / archive.zip into data/raw/
make lc-prepare       # 36-month loans 2007-2015, resolved outcomes, application-time columns
make lc-features      # Spark feature job -> data/features/loans.parquet
make replay           # tune, replay five policies, register models in MLflow, write replay.json
Rscript docs/brief/make_figures.R
```

Data: Kaggle data set `wordsforthewise/lending-club`, file
`accepted_2007_to_2018Q4.csv.gz`, listed CC0 and originally published by
Lending Club. Raw files stay in the gitignored `data/raw/`. The synthetic
customer generator (`generate/`) remains as the offline fallback for tests,
CI and the docker-compose demo.

## Why this exists

Most ML projects stop at a notebook with a confusion matrix. Production ML
systems have to answer harder questions: How do we retrain when the data
distribution shifts? How do we know which model is in production? How do we
roll back safely? How do we detect silent degradation before customers do?
The replay above answers the first question with data, and the rest of the
stack answers the others.

## Architecture

```
 Lending Club  --> Spark features --> Optuna + XGBoost --> MLflow registry
 (data/; synthetic   (features/)       (train/, replay/)    (Postgres + MinIO)
  fallback generate/)
                                                               |        ^
                                      load @staging at startup |        |  promote: repoint
                                                               v        |  production + staging
 Grafana <-- Prometheus <-- /metrics <-- FastAPI serving (serve/)       |
                 ^                                                      |
                 |  push decision metrics (Pushgateway, k8s)            |
                 |                                                      |
 retrain job (retrain/, daily CronJob)                                  |
   drift check (monitor/) --> severe drift? --> train + register --> champion vs candidate
   PSI + KS per feature       (drift gate)      candidate            on gate holdout, promote
                                                                     if CI lower bound >= margin
```

| Stage | Code | Notes |
|-------|------|-------|
| Data | `src/churn_platform/data/`, `generate/` | Lending Club download and preparation, synthetic customers as offline fallback |
| Features | `src/churn_platform/features/` | PySpark: `loans.py` for the loans (pandas mirror in `loan_columns.py`), `pipeline.py` for the synthetic customers |
| Training | `src/churn_platform/train/` | Optuna (TPE) search, XGBoost, every trial logged to MLflow |
| Registry | MLflow + Postgres + MinIO (docker compose) | Models referenced by alias (`staging`, `production`) |
| Serving | `src/churn_platform/serve/` | FastAPI: `/predict`, `/predict_batch`, `/health`, `/metrics`, `/drift/score` |
| Monitoring | `prometheus/`, `grafana/` | Prometheus scrapes serving; Grafana dashboard is provisioned |
| Drift | `src/churn_platform/monitor/drift.py` | PSI + KS per feature; severity none / moderate / severe |
| Retrain | `src/churn_platform/retrain/` | Drift gate, train, champion/challenger, promote, JSON decision record |
| Replay | `src/churn_platform/replay/` | Time-forward replay of retraining policies with bootstrap CIs |
| Kubernetes | `k8s/` | Kustomize base + local overlay (see below) |

## Quick start (docker compose)

Prerequisites: Docker, Python 3.10+, `make`.

```bash
pip install -e ".[dev]"      # installs the package and dev tools
touch .env                   # the make targets source ./.env (defaults work)

make up                      # Postgres + MinIO + MLflow  (MLflow: http://localhost:5000)
make data ROWS=200000        # synthetic raw data -> data/raw/customers.parquet
make features                # Spark feature job -> data/features/{train,val,gate,test}.parquet
make train-quick             # 5-trial Optuna run, registers churn_xgboost@staging in MLflow
make serve                   # FastAPI at http://localhost:8000 (docs at /docs)
docker compose up -d prometheus grafana   # Prometheus :9090, Grafana :3000
```

Drift demo: `make demo-drift` generates a drifted dataset and scores it through
the serving API.

### Make targets

Run `make help` for the full list. The main ones:

| Target | What it does |
|--------|--------------|
| `up` / `down` / `clean` | Start / stop / wipe the compose stack |
| `data`, `data-baseline`, `data-drifted` | Generate synthetic datasets |
| `features` | Spark feature pipeline |
| `train`, `train-quick` | Optuna + XGBoost training, MLflow registration |
| `serve` | Build and run the FastAPI container |
| `demo-drift` | Generate drifted data and score it via the API |
| `retrain-dry-run` | Drift gate only; writes a decision record, never trains |
| `retrain-auto` | Full loop: drift gate, train, compare with champion, promote if better |
| `test`, `test-fast`, `lint` | pytest (all / skipping Spark), ruff |
| `k8s-build`, `k8s-load-kind`, `k8s-apply`, `k8s-delete`, `k8s-render`, `k8s-retrain-now` | Kubernetes workflow |

## Automated drift-triggered retraining

`python -m churn_platform.retrain` (or `make retrain-auto`) runs one cycle:

1. **Windowing.** Loads the reference (training-time) data and the current
   scoring data. Rows are limited to the most recent `--window-days` days (when an
   `event_timestamp` column exists) and capped at `--max-rows` with a seeded
   sample.
2. **Drift gate.** Runs `monitor.drift.score_drift`. Retraining proceeds only if at least
   `--min-severe-features` distinct features are `severe` (PSI > 0.25, or a
   significant and large KS result). `--force` bypasses the gate.
3. **Train.** Reuses `train.train.run` (Optuna + XGBoost) and registers a new
   model version without touching the `staging` alias that serving loads.
   An optional `--features-cmd` (for example a `spark-submit`) can refresh the
   feature parquet first.
4. **Champion/challenger.** The champion is the version behind alias
   `production` (falling back to `staging`). Candidate and champion are both
   scored on the same dedicated **gate** holdout (`features/gate.parquet`,
   `--holdout-split`). It is separate from `val` (used for Optuna and early
   stopping) and from `test`. `train.run` scores `test` once per training run, and
   the gate refuses to use it, so repeated promotion decisions never reuse the
   final test set.
5. **Promotion gate.** A paired bootstrap over the gate rows (both models scored
   on the same resampled rows, `--n-bootstrap` draws, default 1000) gives a
   `--ci-level` (default 95%) interval for the sign-corrected improvement on
   `--metric` (`auc` by default, `pr_auc` and `logloss` also supported). Promote only if
   the **lower bound** is at least `--promotion-margin` (default 0.002), so a
   gain that is within holdout noise is rejected. Setting `--n-bootstrap 0` falls
   back to the point estimate. If there is no champion, the candidate is promoted.
   Promotion repoints the `production` and `staging` aliases, and rejected versions
   are tagged `retrain_decision=rejected`.
6. **Decision record.** A JSON file per run is written to `--decision-dir`
   with status (`no_drift`, `dry_run`, `promoted`, `rejected`, `error`,
   `insufficient_data`, `duplicate`), drift detail, metrics and config.

**Idempotency.** The run id is a hash of the data window fingerprints and the
decision-relevant config (not the champion, which changes on promotion). Re-running on unchanged inputs returns
`duplicate` without retraining. A run whose previous record is `error` is retried.

**Metrics.** If `PUSHGATEWAY_URL` / `--pushgateway-url` is set, the job pushes
`churn_retrain_last_outcome`, `churn_retrain_severe_drift_features`,
`churn_retrain_candidate_metric`, `churn_retrain_champion_metric`,
`churn_retrain_improvement_ci_lower` and
`churn_retrain_last_run_timestamp_seconds`.

Scope notes: serving pods pick up a promoted model when they next start (for
example `kubectl rollout restart deploy/churn-serving`). There is no hot
reload. Feature generation for a new data window is Spark-based and is not
bundled into the CronJob, so supply it through `--features-cmd` or an upstream job
that writes `RETRAIN_FEATURES_DIR`.

## Kubernetes

Manifests live in `k8s/` (kustomize):

- `k8s/base`: namespace, ConfigMap, Secret template (placeholders, not
  applied), data PVC, serving Deployment (readiness/liveness/startup probes on
  `/health`, requests/limits, Prometheus scrape annotations), Service,
  HorizontalPodAutoscaler (CPU 70%, needs metrics-server), Pushgateway, and the
  `churn-retrain` CronJob (daily 03:00, `concurrencyPolicy: Forbid`).
- `k8s/components/mlflow`: optional dev-only MLflow (SQLite on a PVC). For a
  real cluster, point `MLFLOW_TRACKING_URI` in the ConfigMap at an external,
  Postgres-backed MLflow instead.
- `k8s/overlays/local`: kind/minikube overlay that adds MLflow, generates dev
  placeholder credentials, uses local images and scales down.

Local deployment with kind:

```bash
kind create cluster
make k8s-build k8s-load-kind     # build churn-serving and churn-retrain, load into kind
make k8s-apply                   # kubectl apply -k k8s/overlays/local
kubectl -n mlops-churn get pods
make k8s-retrain-now             # run the CronJob once
make k8s-delete                  # tear down
```

For a real cluster: push the images to a registry, set `images:` in a new
overlay, create the `churn-secrets` Secret from `k8s/base/secret.template.yaml`
(or your secret manager), edit the ConfigMap, then `kubectl apply -k <overlay>`.
Prometheus must discover pods through the `prometheus.io/*` annotations
(annotation-based scrape config). A Prometheus/Grafana stack is not included in
`k8s/`. The CronJob expects the reference/current raw parquet and the feature
parquet on the `churn-data` PVC.

## Testing and CI

All tests run offline. The loan code is tested on a small synthetic stand-in with
the same schema (`make_synthetic_loans`), and `make replay-smoke` runs the whole
replay on it in under a minute. A Spark test checks the Spark loan features
against the pandas mirror.

```bash
make test-fast      # everything except Spark tests
make test           # all tests (Spark/xgboost tests are skipped if those libs are missing)
```

Markers: `spark` (needs pyspark and a JVM), `heavy` (needs xgboost/optuna/mlflow
installed). No test needs a running MLflow server. The retrain decision logic
and the Kubernetes manifest checks run with fakes and PyYAML only.

GitHub Actions (`.github/workflows/ci.yml`): ruff + unit tests on Python 3.10
and 3.11, a separate Spark test job, and manifest validation with
`kubectl kustomize | kubeconform`.

## Status

Built incrementally. Each milestone has tests and/or a runnable demo.

- [x] Milestone 1: Repo skeleton, Git, CI (GitHub Actions: lint, unit tests, manifest validation)
- [x] Milestone 2: Docker Compose stack: Postgres + MinIO + MLflow
- [x] Milestone 3: Synthetic data generator
- [x] Milestone 4: Spark feature pipeline
- [x] Milestone 5: Training with Optuna + MLflow tracking
- [x] Milestone 6: FastAPI serving from MLflow registry
- [x] Milestone 7: Prometheus + Grafana wiring
- [x] Milestone 8: Drift detection (PSI + KS) and `should_retrain` signal
- [x] Milestone 9: Kubernetes manifests (kustomize, local overlay) and automated drift-triggered retraining with a champion/challenger promotion gate
  - [x] Retrain orchestrator (decision logic unit-tested with fakes)
  - [x] Kubernetes manifests structurally tested
  - [ ] Validated on a live cluster (manifests are rendered and schema-checked, not yet applied to a cluster)
  - [ ] Spark feature refresh bundled into the CronJob
  - [ ] Hot model reload in serving after promotion
- [x] Milestone 10: Real temporal drift. Lending Club loans 2007 to 2015, Spark loan features, quarter-by-quarter replay of five retraining policies with paired bootstrap intervals, every model registered in MLflow

## License

MIT
