# Architecture

## The flow

```mermaid
flowchart TD
    subgraph Source
        CSV["data/istanbul_apartments_2026.csv<br/>downloaded, SHA-256 verified"]
        GEO["neighbourhoods.geojson<br/>730 borders, OpenStreetMap"]
    end
    subgraph Lake["lake/ (Parquet, zstd)"]
        RAW["raw/listings.parquet<br/>source values, explicit types"]
        CLEAN["clean/listings.parquet<br/>one row per flat, with a position"]
        MARTS["marts/*.parquet<br/>districts, neighbourhoods, age, layouts, bargains"]
    end
    subgraph Modelling
        SPLIT["three tests: random, new offices, new neighbourhoods<br/>+ cross-validation by office"]
        MODELS["baselines, ridge, LightGBM, XGBoost, ablations"]
        MLF[("mlruns/mlflow.db")]
        BUNDLE["models/price_model.joblib<br/>model, range, listings, metadata"]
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
    GEO --> CLEAN
    CLEAN -- "marts: DuckDB runs sql/*.sql, MART_SCHEMAS" --> MARTS
    CLEAN -- "train" --> SPLIT --> MODELS --> BUNDLE --> API
    MODELS --> MLF
    CLEAN -.-> R1
    MARTS -.-> R2
    MODELS -.-> R3
    Lake -.-> R4
```

## Stages

| Stage | Reads | Writes | Contract checked | Code |
|---|---|---|---|---|
| `ingest` | `data/istanbul_apartments_2026.csv` | `lake/raw/listings.parquet` | raw schema (columns, types) | `stages.run_ingest` |
| `clean` | raw layer, borders | `lake/clean/listings.parquet`, `reports/data_quality.*` | raw schema in, clean schema out | `stages.run_clean`, `transforms.py`, `geo.py` |
| `marts` | clean layer | `lake/marts/*.parquet`, `reports/analytics.md`, 4 figures | one schema per mart | `analytics.py`, `sql/*.sql` |
| `train` | clean layer | `models/`, MLflow runs, `reports/model_*`, 5 figures | (reads a validated layer) | `modelling.py`, `features.py`, `comps.py`, `intervals.py` |

`housing-pipeline run --stage data` runs the first three, `--stage all` runs everything. Each stage can be run alone and fails with a clear message if its input layer is missing.

## Design decisions

**Why layers.** Raw keeps exactly what the source said, so any cleaning rule can be changed and replayed without downloading again. Clean is the only thing analytics and modelling read, so they agree on what a "listing" is. Marts are small tables a dashboard could read directly.

**The raw contract is loose, the clean contract is strict.** The raw schema rejects a broken file (a missing column, text where a number belongs) but lets a 450-floor building through. Removing it is a decision, and decisions belong in the clean stage, where they are counted in the manifest.

**A price is judged against its own neighbourhood.** A city-wide outlier rule would delete Bebek and keep a flat in Esenyurt with a zero too many. The rule here removes a listing only when its price per m² is more than five times above or below the median of its neighbourhood. That is a wrong digit, not a luxury flat.

**One row per flat.** 981 listings repeat a flat that is already there, often posted by a second office. Keeping both would put one copy in training and its twin in the test.

**Whole estate offices are held out.** Offices post several flats of one building at nearly the same price. A random split puts some of them on each side and the model looks better than it is. Offices are recognised by the first part of the listing id. Confidence intervals resample offices too, not single listings.

**Cross-validation is the headline.** One held-out set of offices turned out easier than the validation set (2.02M against 2.39M TL). That is luck of the draw, so the quoted number comes from five folds in which every listing is priced once by a model that never saw its office.

**Comparable listings live inside the model pipeline.** `ComparableListings` is a scikit-learn transformer. It is fitted on training rows, so test prices cannot reach it, and while fitting it skips listings of the flat's own office. Tests compare its search with brute force and check that changing test prices changes no prediction.

**Price range from out-of-fold errors.** The range is learned from errors on offices the model had not seen, never from errors on training rows, which would be too small. Two quantile models set the width per flat and one correction makes the target share fall inside.

**Champion selection without touching the test set.** Each model is first fitted on 80% of the training offices and scored on the other 20%. The lowest error wins. Only then is every model refitted on all training offices and scored once on the test set.

**DuckDB for SQL.** It reads Parquet in place, runs in the Python process and needs no server. The SQL lives in versioned files, not in Python strings. Thresholds come in as DuckDB variables set from the config.

**Idempotency.** Every writer goes through a temp file and an atomic rename, and always overwrites the same path. Re-running a stage with the same input and config produces byte-identical clean data (asserted in `tests/test_stages.py`). MLflow is the one append-only store: each training run adds runs, tagged with the pipeline run id.

**Configuration.** `config/pipeline.yaml` is parsed into pydantic models that reject unknown keys, so a typo fails at start-up rather than being silently ignored. All paths are resolved against the project root, so commands behave the same from any working directory.

**Logging.** structlog writes one JSON object per line when stderr is not a terminal (CI, Docker) and a readable format in a terminal.

**Threads.** Model fits are capped at `modelling.n_threads` (default 2). Gradient boosting takes every core through OpenMP and stalls when the cores are shared.

## Manifest

Every invocation writes `lake/_manifests/run_<id>.json` and copies the latest to `reports/run_manifest.json`:

```json
{
  "stage": "clean",
  "step": "drop_price_typos",
  "rows_in": 24718,
  "rows_out": 24679,
  "dropped": {
    "price per m² over 5x the neighbourhood median": 21,
    "price per m² under 1/5 of the neighbourhood median": 18
  },
  "rows_dropped": 39
}
```

A failed run still writes its manifest, so the last completed step is visible.

## Serving

`app/main.py` loads the bundle once at start-up. `/predict` checks the API key first (constant-time comparison), then validates the body with pydantic, derives the model's features from the request (`serving.PredictionService.to_frame`) and returns the price, the range, the comparable listings and the model version. `/neighbourhoods` returns the borders with the median price per m² of each; the page draws them itself, so the map needs no tile server or outside service. The service refuses to answer `/predict` when no key is configured, and `/health` returns 503 until a model is loaded.

The model bundle is a joblib pickle. That is acceptable here because the API only loads a file the pipeline itself wrote to a local directory; it must never be pointed at a file from an untrusted source.

## Versions

Checked on PyPI in December 2026 and installed for the committed run: pandas 3.1.2, pyarrow 26.0.1, duckdb 2.0.1, pandera 0.37.1, scikit-learn 1.10.0, lightgbm 4.7.0, xgboost 3.4.1, mlflow 3.19.0, fastapi 0.168.3, pydantic 2.14.4, typer 0.29.5, structlog 26.1.0, pyspark 4.3.0 (optional), Python 3.13.

Three places where current versions differ from older tutorials, all handled in code:

- MLflow 3.x refuses the plain `./mlruns` file store by default; tracking uses SQLite at `mlruns/mlflow.db`.
- scikit-learn deprecated `TargetEncoder(random_state=...)`; the shuffling is given as a `KFold` object.
- Starlette's test client deprecates `httpx` in favour of `httpx2`, which is the dev dependency.
