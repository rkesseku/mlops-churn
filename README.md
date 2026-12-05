# MLOps Churn Platform

[![CI](https://github.com/rkesseku/mlops-churn/actions/workflows/ci.yml/badge.svg)](https://github.com/rkesseku/mlops-churn/actions/workflows/ci.yml)

**The problem.** A default or churn model starts to age the day it ships, and the team has to decide when to retrain it and on which labels. For a 36-month loan the true outcome is known only when the loan ends, up to three years later. Most retraining studies ignore that delay, so they promise more than a deployed model can deliver.

**Headline.** Replaying 546,018 real Lending Club loans over 12 quarters with only the outcomes a lender would really have had, and flagging the riskiest 10% of loans each quarter, a model retrained on an early-default proxy label caught **14,706 of 76,825 defaults**. Retraining on final outcomes caught 13,957 and a frozen model 12,953, so the proxy found **749 more defaults than waiting for final outcomes and 1,753 more than never retraining**. Waiting for real outcomes cost 0.037 AUC, about twice what quarterly retraining earned (+0.019).

**Known bar.** Published Lending Club default models reach AUC 0.728 (logistic regression) to 0.749 (LightGBM) under random 10-fold cross-validation on loans from 2018Q3 to 2019Q2 (Ko et al., 2022, *Entropy* 24(6), 801). This replay reaches 0.680 with instant labels and 0.644 with the real delay. The comparison is not like for like: a random split scores loans from the same market it trained on, while the replay always scores future quarters across years in which grades were repriced and the default rate rose from 9% to 15%. The gap is the honest cost of deployment, not a weaker model.

![Label delay](docs/brief/figures/delay.png)

**Read more.** A two-page summary is in [`docs/brief/brief.pdf`](docs/brief/brief.pdf). Methods, every table and the 20-quarter replay without delay are in the [technical report](docs/brief/technical_report.pdf).

## Technical details

### Overview

An end-to-end MLOps system (Spark features, Optuna-tuned XGBoost, MLflow
registry, FastAPI in Docker, Kubernetes, Prometheus/Grafana) whose drift
detection and champion/challenger retraining are tested on **real temporal
drift**: 621,022 Lending Club loans issued 2007 to 2015, replayed quarter by
quarter. The label is loan default. The platform was built for subscription
churn, and the retraining question is the same for any risk score that ages:
when should the live model be replaced, and with which labels?

### Result: retraining when outcomes arrive late

A 36-month loan's outcome is only known when the loan ends, up to three years
after it is issued. Most retraining studies ignore that delay. This replay
enforces it: a decision at the end of a quarter may only train and gate on
outcomes that would really be known by then. Each setting replays the same 12
quarters (2013Q1 to 2015Q4, 546,018 loans, 76,825 defaults) with the same
tuned XGBoost parameters, so differences come from the labels alone.

Mean quarterly AUC by retraining policy:

| Labels available for training | Never | Every 4 quarters | Drift-triggered | Drift + gate | Every quarter |
|:--|--:|--:|--:|--:|--:|
| Outcomes known at once (optimistic) | 0.665 | 0.677 | 0.680 | 0.678 | 0.680 |
| Early-default proxy, 6-quarter delay | 0.638 | 0.651 | 0.656 | 0.653 | 0.656 |
| Final outcome, 12-quarter delay (realistic) | 0.624 | 0.637 | 0.644 | 0.634 | 0.644 |

Intervals are 95% paired bootstraps over loans (1,000 draws), computed jointly
across the three settings by reloading every live model from the MLflow
registry (`make replay-compare`).

- **Retraining still pays under the real delay.** With the 12-quarter delay,
  retraining every quarter beats the frozen model by +0.019 AUC (95% CI
  +0.018 to +0.021) and catches 13,957 defaults in the riskiest decile against
  12,953.
- **The delay costs more than retraining earns.** The same quarterly policy
  loses 0.037 AUC (95% CI 0.035 to 0.038) once it has to wait for real
  outcomes. Results that assume instant labels overstate what retraining can
  deliver.
- **An early proxy label wins back a third of that loss.** Training on
  "charged off after a last payment within 12 months", which is known after 6
  quarters and covers 35% of eventual defaults, adds +0.012 AUC (95% CI
  +0.011 to +0.014) over waiting for the final outcome. A proxy model
  refreshed only once a year still beats final-outcome retraining every
  quarter (+0.007, 95% CI +0.006 to +0.009). Fresher labels matter more than
  more frequent retraining.
- **The promotion gate fails hardest under delay.** Its evidence comes from
  the newest labelled quarter, which is three years old and holds only 420 to
  2,643 gate loans. It promoted 1 of 11 candidates and finished 0.009 AUC
  below ungated retraining (95% CI 0.008 to 0.010) and below even the yearly
  schedule.
- **The PSI drift check fires almost every quarter** (9 to 11 of 11 in every
  setting), so drift-triggered retraining behaves like quarterly retraining.

### Result: the 20-quarter replay without delay

The first replay starts earlier and treats outcomes as known at the end of
each quarter. The initial model is trained on 2009 and 2010 loans and then
scores 20 later quarters (2011Q1 to 2015Q4, 603,589 loans). A retrain refits
on the latest 8 quarters.

| Policy | Mean quarterly AUC | AUC gain vs. never | Mean AUPRC | Models trained | Deployed |
|:--|:--|:--|:--|--:|--:|
| Never retrain | 0.650 [0.647, 0.654] | | 0.205 | 0 | 0 |
| Every 4 quarters | 0.670 [0.667, 0.674] | +0.020 [+0.018, +0.021] | 0.222 | 4 | 4 |
| Drift-triggered | 0.675 [0.672, 0.679] | +0.025 [+0.023, +0.026] | 0.227 | 17 | 17 |
| Drift-triggered + promotion gate | 0.670 [0.666, 0.673] | +0.019 [+0.018, +0.021] | 0.222 | 17 | 5 |
| Every quarter (reference) | 0.675 [0.672, 0.679] | +0.025 [+0.023, +0.027] | 0.227 | 19 | 19 |

- The frozen 2010 model falls to AUC 0.62 to 0.65 for most of 2012 to 2014,
  while retrained models reach 0.70 by 2015.
- PSI above 0.25 fired on 17 of 19 quarter ends, driven by real changes in the
  book: Lending Club repricing (`int_rate`), the whole-loan program that made
  `initial_list_status` shift from 2012 on, and a changing purpose mix.
- The gate promoted 5 of 17 candidates. Early gate slices were small, and two
  later candidates had positive lower bounds (+0.0002, +0.0014) that missed
  the 0.002 margin. It ended level with the yearly schedule (difference
  −0.0003, 95% CI −0.0007 to +0.0002) and 0.0055 AUC below ungated drift
  retraining (95% CI 0.0043 to 0.0067).
- Quarterly retraining beats the yearly schedule by 0.0054 AUC (95% CI 0.0043
  to 0.0066) for 15 extra fits, about 501 s of extra training on a laptop with
  4 threads. At this scale the real price of a retrain is the review behind
  each deployment.

Every number above comes from the JSON files in
[`docs/results/`](docs/results/). The full write-up is the
[technical report](docs/brief/technical_report.pdf).

Reproduce (the Kaggle download needs your own sign-in):

```bash
pip install -e ".[dev]" pyspark
make lc-download      # or save accepted_2007_to_2018Q4.csv.gz / archive.zip into data/raw/
make lc-prepare       # 36-month loans 2007-2015, resolved outcomes, application-time columns
make lc-early-labels  # early-default proxy label from the last payment date
make lc-features      # Spark feature job -> data/features/loans.parquet
make replay           # 20-quarter replay without delay -> docs/results/replay.json
make replay-delay     # 12-quarter delay, no-delay control and proxy label (same quarters)
make replay-compare   # paired intervals across the three label settings
Rscript docs/brief/make_figures.R
```

Data: Kaggle data set `wordsforthewise/lending-club`, file
`accepted_2007_to_2018Q4.csv.gz`, listed CC0 and originally published by
Lending Club. Raw files stay in the gitignored `data/raw/`. The payment date
is used only to build the proxy label, never as a feature. The synthetic
customer generator (`generate/`) remains as the offline fallback for tests,
CI and the docker-compose demo.

### Why this exists

Most ML projects stop at a notebook with a confusion matrix. Production ML
systems have to answer harder questions: How do we retrain when the data
distribution shifts? How do we know which model is in production? How do we
roll back safely? How do we detect silent degradation before customers do?
The replays above answer the first question with data, and the rest of the
stack answers the others.

### Architecture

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
| Replay | `src/churn_platform/replay/` | Time-forward replay of retraining policies, label delay, paired bootstrap CIs across replays |
| Kubernetes | `k8s/` | Kustomize base + local overlay (see below) |

### Quick start (docker compose)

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

#### Make targets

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

### Automated drift-triggered retraining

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

### Kubernetes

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

### Testing and CI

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

### Status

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
- [x] Milestone 11: Label delay. Replays that train and gate only on outcomes known at decision time, an early-default proxy label, and paired comparison across replays

## License

MIT
