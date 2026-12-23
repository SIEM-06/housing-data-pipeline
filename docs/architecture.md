# Architecture

## The flow

```mermaid
flowchart TD
    subgraph Source
        CSV["data/kc_house_data.csv<br/>downloaded, SHA-256 verified"]
    end
    subgraph Lake["lake/ (Parquet, zstd)"]
        RAW["raw/house_sales.parquet<br/>source values, explicit types"]
        CLEAN["clean/house_sales.parquet<br/>one row per house, metric units"]
        MARTS["marts/*.parquet<br/>zipcode, seasonality, bargains, grade"]
        FEAT["features/house_sales.parquet<br/>clean rows + comparable earlier sales"]
    end
    subgraph Modelling
        SPLIT["time split + random split"]
        MODELS["baselines, ridge, boosted trees, blend"]
        BT["walk-forward backtest<br/>and price range"]
        MLF[("mlruns/mlflow.db")]
        BUNDLE["models/price_model.joblib<br/>model, range, sales index, metadata"]
    end
    subgraph Serving
        API["FastAPI app<br/>X-API-Key, pydantic"]
    end
    subgraph Reports["reports/ (committed)"]
        R1["data_quality.md/.json"]
        R2["analytics.md + figures"]
        R3["model_report.md, model_metrics.json,<br/>mlflow_runs.md + figures"]
        R4["run_manifest.json"]
    end

    CSV -- "ingest: RAW_SCHEMA" --> RAW
    RAW -- "clean: RAW_SCHEMA in, CLEAN_SCHEMA out" --> CLEAN
    CLEAN -- "marts: DuckDB runs sql/*.sql, MART_SCHEMAS" --> MARTS
    CLEAN -- "features: FEATURES_SCHEMA" --> FEAT
    FEAT -- "train" --> SPLIT --> MODELS --> BUNDLE --> API
    MODELS --> BT --> BUNDLE
    MODELS --> MLF
    CLEAN -.-> R1
    MARTS -.-> R2
    MODELS -.-> R3
    Lake -.-> R4
```

## Stages

| Stage | Reads | Writes | Contract checked | Code |
|---|---|---|---|---|
| `ingest` | `data/kc_house_data.csv` | `lake/raw/house_sales.parquet` | raw schema (columns, types, impossible values) | `stages.run_ingest` |
| `clean` | raw layer | `lake/clean/house_sales.parquet`, `reports/data_quality.*` | raw schema in, clean schema out | `stages.run_clean`, `transforms.py` |
| `marts` | clean layer | `lake/marts/*.parquet`, `reports/analytics.md`, 4 figures | one schema per mart | `analytics.py`, `sql/*.sql` |
| `features` | clean layer | `lake/features/house_sales.parquet` | features schema (among others: every comparable is at least one day old) | `stages.run_features`, `comps.py` |
| `train` | features layer | `models/`, MLflow runs, `reports/model_*`, 5 figures | (reads a validated layer) | `modelling.py`, `features.py`, `backtest.py`, `intervals.py` |

`housing-pipeline run --stage data` runs the first three, `--stage all` runs everything. Each stage can be run alone and fails with a clear message if its input layer is missing.

## Design decisions

**Why layers.** Raw keeps exactly what the source said, so any cleaning rule can be changed and replayed without downloading again. Clean is the only thing analytics and modelling read, so they agree on what a "sale" is. Marts are small, purpose-built tables that a dashboard or a notebook could read directly.

**The raw contract is deliberately loose, the clean contract is strict.** The raw schema rejects a broken file (negative price, coordinates outside Washington State, missing column) but lets known dirty rows through, such as the listing with 33 bedrooms on 1,620 square feet. Removing those is a decision, and decisions belong in the clean stage where they are counted in the manifest. The clean schema then guarantees one row per house, room counts inside the configured range, and that above-ground plus basement area equals living area.

**Flag outliers, do not delete them.** The classic 3 x IQR rule marks 422 sales above $1,605,150. They are real waterfront and luxury houses. Deleting them would improve every model metric and quietly narrow what the model can be used for. They stay, carry `is_price_outlier`, and the model report shows the error on them separately.

**One sale per house.** 177 houses sold twice within the 13 months. Keeping both rows would let a random split put one sale in train and its near-identical twin in test. The clean layer keeps the latest sale. (An alternative would be to keep both and split by house; for the time split that would be fine, for the random split it needs group-aware splitting. I chose the simpler rule and recorded the 177 rows.)

**DuckDB for SQL.** It reads Parquet in place, runs in the Python process and needs no server. The SQL lives in versioned files (`src/housing_pipeline/sql/01_...sql`), not in Python strings, so it can be reviewed and reused in another engine. Thresholds come in as DuckDB variables set from the config.

**Idempotency.** Every writer goes through a temp file and an atomic rename, and always overwrites the same path. Re-running a stage with the same input and config produces byte-identical clean data (asserted in `tests/test_stages.py`). MLflow is the one append-only store: each training run adds runs, tagged with the pipeline run id.

**Comparable sales as of the day before.** `ComparableSales` keeps all sales sorted by date. For a house sold on day D it searches only the rows before D, whatever else is in the table. So the same code serves training, testing and the API, and none of them can look ahead. The price of that rule is a search per day instead of one big index; for 21,419 rows it takes nine seconds. `tests/test_comps_intervals_backtest.py` multiplies all later prices by 100 and asserts that no feature moves, and compares the search with brute force.

**One honest asymmetry.** The model is frozen at the split date but the comparables of a test sale include sales up to the day before it. That matches how the service would run, with a daily refreshed index and a model retrained now and then. The report also shows the model without comparables, so the effect is visible.

**Price range from out-of-sample errors.** The range is learned from walk-forward predictions, never from errors on training rows, which would be too small. Two quantile models set the width per house and the most recent 40% of those predictions correct it. For the test-period hit rate, only errors from before the test period are used; the served range is then refitted on all of them.

**Leakage-safe neighbourhood features.** Zipcode is target-encoded by scikit-learn's `TargetEncoder` *inside* the model pipeline. It is fitted on training rows only and cross-fitted within them, so no row's own price leaks into its feature and no test row influences the encoding. `tests/test_modelling_units.py` multiplies all test-set prices by 100 and asserts the predictions do not change.

**Champion selection without touching the test set.** Each model is first fitted on the earlier 80% of the training period and scored on the later 20% (validation). The lowest validation MAE on the time split wins. Only then is every model refitted on all training rows and scored once on the test set. The winner is refitted on all clean rows for serving.

**Configuration.** `config/pipeline.yaml` is parsed into pydantic models that reject unknown keys, so a typo fails at start-up rather than being silently ignored. All paths are resolved against the project root, so commands behave the same from any working directory.

**Logging.** structlog writes one JSON object per line when stderr is not a terminal (CI, Docker) and a readable format in a terminal.

**Threads.** Model fits are capped at `modelling.n_threads` (default 2). I added this after a training run slowed from one minute to more than ten on a shared machine: scikit-learn's histogram boosting takes every core through OpenMP and stalls when the cores are contended.

## Manifest

Every invocation writes `lake/_manifests/run_<id>.json` and copies the latest to `reports/run_manifest.json`:

```json
{
  "stage": "clean",
  "step": "drop_invalid_rooms",
  "rows_in": 21436,
  "rows_out": 21419,
  "dropped": {"bedrooms < 1": 13, "bedrooms > 11": 1, "bathrooms < 0.5": 3},
  "seconds": 0.0033,
  "rows_dropped": 17
}
```

A failed run still writes its manifest, so the last completed step is visible.

## Serving

`app/main.py` loads the bundle once at start-up. `/predict` checks the API key first (constant-time comparison), then validates the body with pydantic, derives the model's features from the request (`serving.PredictionService.to_frame`) and returns the price, the range, the comparable sales and the model version. `/sales` returns the position and price per m² of all known sales as columns (about 150 kB compressed); the page draws them on a canvas, so the map needs no tile server or outside service. The service refuses to answer `/predict` when no key is configured, and `/health` returns 503 until a model is loaded.

The model bundle is a joblib pickle. That is acceptable here because the API only loads a file the pipeline itself wrote to a local directory; it must never be pointed at a file from an untrusted source.

## Versions

Checked on PyPI on 2026-12-21 and installed for the committed run: pandas 3.1.2, pyarrow 26.0.1, duckdb 2.0.1, pandera 0.37.1, scikit-learn 1.10.0, lightgbm 4.7.0, xgboost 3.4.1, mlflow 3.19.0, fastapi 0.168.3, pydantic 2.14.4, typer 0.29.5, structlog 26.1.0, pyspark 4.3.0 (optional), Python 3.13.

Three places where current versions differ from older tutorials, all handled in code:

- MLflow 3.x refuses the plain `./mlruns` file store by default; tracking uses SQLite at `mlruns/mlflow.db`.
- scikit-learn deprecated `TargetEncoder(random_state=...)`; the shuffling is given as a `KFold` object.
- Starlette's test client deprecates `httpx` in favour of `httpx2`, which is the dev dependency.
