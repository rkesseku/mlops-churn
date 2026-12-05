# Makefile for common project commands.
# Run `make` or `make help` to see all available targets.

SHELL := /bin/bash
.DEFAULT_GOAL := help

# Tunable defaults — override on the command line, e.g. `make data ROWS=100000`.
PYTHON       ?= python
COMPOSE      ?= docker compose
ROWS         ?= 1000000
SEED         ?= 42
DRIFT        ?= none
DRIFT_STR    ?= 0.0
OUT          ?= data/raw/customers.parquet

.PHONY: help
help:  ## Show this help message
	@awk 'BEGIN {FS = ":.*##"; printf "Usage: make \033[36m<target>\033[0m\n\nTargets:\n"} \
	     /^[a-zA-Z_-]+:.*?##/ { printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2 }' \
	     $(MAKEFILE_LIST)

# ---------- Infrastructure ----------

.PHONY: up
up:  ## Bring up the docker-compose stack (Postgres, MinIO, MLflow)
	$(COMPOSE) up -d
	@echo
	@echo "MLflow:  http://localhost:5000"
	@echo "MinIO:   http://localhost:9001  (minioadmin / minioadmin)"

.PHONY: down
down:  ## Stop the stack (volumes preserved)
	$(COMPOSE) down

.PHONY: clean
clean:  ## Stop AND delete all docker volumes (wipes MLflow + MinIO data)
	$(COMPOSE) down -v

.PHONY: ps
ps:  ## Show container status
	$(COMPOSE) ps

.PHONY: logs
logs:  ## Tail logs for all services. Override SERVICE=mlflow for one.
	$(COMPOSE) logs -f $(SERVICE)

# ---------- Data ----------

.PHONY: data
data:  ## Generate synthetic data. Override ROWS, SEED, DRIFT, DRIFT_STR, OUT.
	$(PYTHON) -m churn_platform.generate.synthesize \
		--rows $(ROWS) \
		--seed $(SEED) \
		--drift $(DRIFT) \
		--drift-strength $(DRIFT_STR) \
		--out $(OUT)

.PHONY: data-baseline
data-baseline:  ## Generate 1M-row baseline training data (no drift)
	$(MAKE) data ROWS=1000000 OUT=data/raw/customers_baseline.parquet

.PHONY: data-drifted
data-drifted:  ## Generate 100K-row covariate-drifted scoring data for the drift demo
	$(MAKE) data ROWS=100000 DRIFT=covariate DRIFT_STR=0.5 \
	       OUT=data/raw/customers_drifted.parquet

.PHONY: data-sample
data-sample:  ## Generate a tiny 1K-row sample for tests, commit-safe
	$(MAKE) data ROWS=1000 OUT=data/samples/customers_sample.parquet

# ---------- Monitoring & drift ----------

.PHONY: demo-drift
demo-drift:  ## Generate drifted data, score against baseline, print verdict
	@echo
	@echo "=== Step 1/3: generating drifted dataset (50k rows, severe covariate drift) ==="
	$(MAKE) data ROWS=50000 DRIFT=covariate DRIFT_STR=1.0 \
	       OUT=data/raw/customers_drifted.parquet
	@echo
	@echo "=== Step 2/3: scoring against baseline ==="
	@curl -s -X POST http://localhost:8000/drift/score \
	       -H "Content-Type: application/json" \
	       -d '{"baseline_path":"/opt/jobs/data/raw/customers.parquet","current_path":"/opt/jobs/data/raw/customers_drifted.parquet"}' \
	       | python3 -m json.tool
	@echo
	@echo "=== Step 3/3: if should_retrain=true, run 'make train' to refit ==="

.PHONY: retrain
retrain:  ## Unconditional retrain (alias for make train); see retrain-auto for the gated loop
	$(MAKE) train

# Paths for the automated loop; override on the command line.
REF_DATA     ?= data/raw/customers.parquet
CUR_DATA     ?= data/raw/customers_drifted.parquet
RETRAIN_ARGS ?=

.PHONY: retrain-auto
retrain-auto:  ## Drift check -> train -> compare with champion -> promote only if better
	@set -a; . ./.env; set +a; \
		python -m churn_platform.retrain --reference $(REF_DATA) --current $(CUR_DATA) $(RETRAIN_ARGS)

.PHONY: retrain-dry-run
retrain-dry-run:  ## Run only the drift gate and write a decision record (never trains)
	@set -a; . ./.env; set +a; \
		python -m churn_platform.retrain --reference $(REF_DATA) --current $(CUR_DATA) --dry-run

# ---------- Real data: Lending Club replay ----------

LC_PREPARED  ?= data/raw/lending_club_36m_2007_2015.parquet
LC_FEATURES  ?= data/features/loans.parquet
REPLAY_ARGS  ?=

.PHONY: lc-download
lc-download:  ## Fetch the Lending Club file (kaggle CLI + your own kaggle.json, or manual download)
	$(PYTHON) -m churn_platform.data.lending_club download

.PHONY: lc-prepare
lc-prepare:  ## 36-month loans 2007-2015, resolved outcomes, default label -> data/raw/*.parquet
	$(PYTHON) -m churn_platform.data.lending_club prepare

.PHONY: lc-features
lc-features:  ## Spark loan features -> data/features/loans.parquet (local Spark, 4 cores)
	$(PYTHON) -m churn_platform.features.loans --input $(LC_PREPARED) --output $(LC_FEATURES) --pandas-write

.PHONY: replay
replay:  ## Replay never / schedule / drift / drift+gate / always policies quarter by quarter
	$(PYTHON) -m churn_platform.replay --features $(LC_FEATURES) $(REPLAY_ARGS)

.PHONY: lc-early-labels
lc-early-labels:  ## Early-default proxy label (charged off, last payment within 12 months)
	$(PYTHON) -m churn_platform.data.lending_club early-labels

DELAY_ARGS ?= --features $(LC_FEATURES) --initial-end 2012Q4 --n-boot 1000 --n-jobs 4

.PHONY: replay-delay
replay-delay:  ## Label-delay replays: 12-quarter delay, no-delay control, 6-quarter proxy label
	$(PYTHON) -m churn_platform.replay $(DELAY_ARGS) --label-delay 12 --out-name replay_delay12.json
	$(PYTHON) -m churn_platform.replay $(DELAY_ARGS) --label-delay 0 \
		--params-from docs/results/replay_delay12.json --out-name replay_nodelay_2012.json
	$(PYTHON) -m churn_platform.replay $(DELAY_ARGS) --label-delay 6 \
		--labels data/raw/lending_club_early_labels.parquet --train-label default_12m \
		--params-from docs/results/replay_delay12.json --out-name replay_proxy6.json

.PHONY: replay-compare
replay-compare:  ## Paired intervals across the label-delay replays (reloads models from MLflow)
	$(PYTHON) -m churn_platform.replay.compare --features $(LC_FEATURES) \
		--run nodelay=docs/results/replay_nodelay_2012.json \
		--run delay12=docs/results/replay_delay12.json \
		--run proxy6=docs/results/replay_proxy6.json

.PHONY: replay-smoke
replay-smoke:  ## Offline replay on synthetic loans (no download, not for results)
	$(PYTHON) -m churn_platform.replay --synthetic --n-trials 2 --n-boot 50 --window 3 \
		--no-mlflow --out data/replay_smoke

# ---------- Serving ----------

.PHONY: serve
serve:  ## Bring up the FastAPI serving container (rebuild if model changed)
	docker compose up -d --build serving
	@echo
	@echo "Serving:    http://localhost:8000"
	@echo "API docs:   http://localhost:8000/docs"
	@echo "Health:     http://localhost:8000/health"

.PHONY: serve-logs
serve-logs:  ## Tail the serving container's logs
	docker compose logs -f serving

# ---------- Training ----------

.PHONY: train
train:  ## Train XGBoost with Optuna (50 trials) and register in MLflow
	@set -a; . ./.env; set +a; \
		python -m churn_platform.train.train

.PHONY: train-quick
train-quick:  ## Quick 5-trial training run for smoke-testing the pipeline
	@set -a; . ./.env; set +a; \
		python -m churn_platform.train.train --n-trials 5 --sample-size 50000

# ---------- Features ----------

.PHONY: features
features:  ## Run the Spark feature pipeline (1M rows -> train/val/test parquet)
	docker compose exec spark spark-submit \
		/opt/jobs/src/churn_platform/features/pipeline.py \
		--input /opt/jobs/data/raw/customers.parquet \
		--output /opt/jobs/data/features

.PHONY: features-clean
features-clean:  ## Delete generated feature parquets (uses sudo because Spark writes as a different uid)
	sudo rm -rf data/features

# ---------- Quality ----------

.PHONY: test
test:  ## Run the test suite (Spark/xgboost tests auto-skip when those libs are missing)
	$(PYTHON) -m pytest tests/ -v

.PHONY: test-fast
test-fast:  ## Unit tests only, skipping the slow Spark tests
	$(PYTHON) -m pytest tests/ -v -m "not spark"

.PHONY: lint
lint:  ## Lint with ruff
	ruff check .

.PHONY: format
format:  ## Auto-format with ruff
	ruff format .

# ---------- Kubernetes ----------

K8S_OVERLAY  ?= k8s/overlays/local
KIND_CLUSTER ?= kind

.PHONY: k8s-build
k8s-build:  ## Build serving + retrain images for the local overlay
	docker build -f docker/serving/Dockerfile -t churn-serving:latest .
	docker build -f docker/retrain/Dockerfile -t churn-retrain:latest .

.PHONY: k8s-load-kind
k8s-load-kind:  ## Load the locally built images into a kind cluster
	kind load docker-image churn-serving:latest churn-retrain:latest --name $(KIND_CLUSTER)

.PHONY: k8s-render
k8s-render:  ## Print the rendered manifests (kubectl kustomize)
	kubectl kustomize $(K8S_OVERLAY)

.PHONY: k8s-apply
k8s-apply:  ## Apply the kustomize overlay (K8S_OVERLAY=k8s/base to skip the local overlay)
	kubectl apply -k $(K8S_OVERLAY)

.PHONY: k8s-delete
k8s-delete:  ## Delete everything the overlay created (including PVCs and the namespace)
	kubectl delete -k $(K8S_OVERLAY) --ignore-not-found

.PHONY: k8s-retrain-now
k8s-retrain-now:  ## Trigger the retrain CronJob once, immediately
	kubectl -n mlops-churn create job --from=cronjob/churn-retrain churn-retrain-manual-$$(date +%s)
