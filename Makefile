CONFIG ?= configs/dev.yaml
PY ?= .venv/bin/python
MOBILITY = $(PY) -m mobility.cli --config $(CONFIG)
export MLFLOW_DISABLE_AGENT_HINT = 1

.PHONY: install data train train-demand train-eta ablation report test lint serve simulate monitor up demo mlflow clean

install:            ## create .venv with CPU torch and all extras
	python3 -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.4"
	$(PY) -m pip install -e ".[serve,dev]"

data:               ## download TLC months + zones + weather, validate, build processed tables
	$(MOBILITY) data

train-demand:
	$(MOBILITY) train-demand

train-eta:
	$(MOBILITY) train-eta

train: train-demand train-eta report

ablation:           ## Transformer ablation study (slow on CPU)
	$(MOBILITY) ablation --epochs 4 --train-sample 500000

report:             ## regenerate reports/results.md and the charts
	$(MOBILITY) report

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check src tests && $(PY) -m ruff format --check src tests

serve:              ## API on :8000 (needs redis on :6379)
	$(PY) -m uvicorn mobility.serving.app:factory --factory --port 8000

simulate:           ## replay 48h of December trips against the local API
	$(MOBILITY) simulate --hours 48 --speed 3600 --api http://localhost:8000

monitor:
	$(MOBILITY) monitor --interval 10

mlflow:             ## MLflow UI on :5001
	$(PY) -m mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001

up:                 ## full stack in Docker
	docker compose up --build -d

demo: up            ## stack + replay with an injected demand surge
	docker compose run --rm simulator mobility simulate --hours 48 --speed 1800 --inject surge --api http://api:8000

clean:
	rm -rf artifacts logs mlruns mlflow.db
