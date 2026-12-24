# One-command entry points. `make all` = lint + tests + full pipeline from a clean clone.
PYTHON ?= python3
VENV   ?= .venv
BIN    := $(VENV)/bin
PORT   ?= 8000

.DEFAULT_GOAL := help
.PHONY: help setup data pipeline data-stages train test lint format api smoke mlflow-ui spark slides all

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-12s %s\n", $$1, $$2}'

$(BIN)/housing-pipeline:
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install --quiet --upgrade pip
	$(BIN)/pip install --quiet -e ".[dev]"

setup: $(BIN)/housing-pipeline  ## Create .venv and install the package with dev tools

data: setup  ## Download and verify the source CSV into data/
	$(BIN)/python scripts/download_data.py

pipeline: data  ## Run every stage: ingest -> clean -> marts -> train (writes reports/)
	$(BIN)/housing-pipeline run --stage all

data-stages: data  ## Run only ingest -> clean -> marts
	$(BIN)/housing-pipeline run --stage data

train: setup  ## Re-run only the modelling stage
	$(BIN)/housing-pipeline run --stage train

test: setup  ## Run the test suite (no network, synthetic fixtures)
	$(BIN)/pytest

lint: setup  ## Ruff lint + format check
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .

format: setup  ## Apply ruff formatting and safe fixes
	$(BIN)/ruff check --fix .
	$(BIN)/ruff format .

api: setup  ## Serve the API on localhost:$(PORT) (needs HOUSING_API_KEY and a trained model)
	@test -n "$$HOUSING_API_KEY" || (echo "Set HOUSING_API_KEY first, e.g. export HOUSING_API_KEY=my-local-key"; exit 1)
	$(BIN)/uvicorn app.main:app --host 127.0.0.1 --port $(PORT)

smoke: setup  ## Start the API, call every endpoint once, stop it
	$(BIN)/python scripts/smoke_api.py

mlflow-ui: setup  ## Browse experiment runs at http://127.0.0.1:5000
	$(BIN)/mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db --host 127.0.0.1

spark: setup  ## Optional: rebuild the district mart in PySpark and compare with DuckDB (needs Java 17+)
	$(BIN)/pip install --quiet -e ".[spark]"
	$(BIN)/python spark/district_price_per_sqm.py --check

slides: setup  ## Rebuild docs/slides/slides.pptx and slides.pdf from reports/ (needs LibreOffice)
	$(BIN)/pip install --quiet -e ".[slides]"
	$(BIN)/python scripts/build_slides.py

all: lint test pipeline  ## Lint, test, then run the full pipeline
