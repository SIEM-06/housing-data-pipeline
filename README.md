# housing-data-pipeline

A one-command data and ML pipeline: raw house-sale records become a validated, layered Parquet lake, SQL marts, a tracked price model and an authenticated prediction API.

I built this to show the data-engineering side of an ML project: contracts between layers, row-level accounting, reproducible runs, honest evaluation and a service around the model. The dataset is small on purpose (21,613 King County, Washington house sales from 2014-15, CC0), so everything runs on a laptop in about a minute.

## Try it in 30 seconds

Needs Python 3.13 (3.11+ should work, untested) and `make`.

```bash
git clone https://github.com/SIEM-06/housing-data-pipeline.git
cd housing-data-pipeline
make pipeline                     # venv, download + verify data, ingest, clean, marts, train
export HOUSING_API_KEY=my-local-key
make api                          # http://127.0.0.1:8000  (form at /, docs at /docs)
```

In a second terminal:

```bash
curl -s -X POST http://127.0.0.1:8000/predict \
  -H "X-API-Key: $HOUSING_API_KEY" -H "Content-Type: application/json" \
  -d '{"sqm_living": 180, "sqm_lot": 520, "sqm_basement": 40, "bedrooms": 3, "bathrooms": 2.25,
       "floors": 2, "waterfront": false, "view": 0, "condition": 3, "grade": 8,
       "yr_built": 1995, "yr_renovated": 0, "zipcode": "98052", "lat": 47.68, "long": -122.12}'
```

Real response from my run (saved by `make smoke` to [`reports/api_example.json`](reports/api_example.json)):

```json
{
  "predicted_price": 558300.0,
  "price_range_low": 499600.0,
  "price_range_high": 720100.0,
  "range_note": "80% of later sales in the held-out test set fell inside this band around the model's estimate; it is not a guarantee",
  "model_version": "xgboost-0.1.0-a106cf17",
  "warnings": []
}
```

A missing or wrong key returns `401`, an impossible house (33 bedrooms, a zipcode outside King County) returns `422` with the offending field, and a server started without `HOUSING_API_KEY` answers `503` instead of serving unauthenticated.

Other entry points: `make test`, `make lint`, `make smoke`, `make mlflow-ui`, `make spark`, `make slides`, `make all`. `make help` lists them.

## What problem it solves

A notebook answers a question once. The moment the data changes, or someone else has to run it, the same questions come back: which cells ran, how many rows were thrown away and why, was the model tested on data it would really face, where does the API key live. This project turns that notebook-shaped analysis into something that can be re-run and checked:

- **Layers with contracts.** `raw/` holds the source, typed but untouched. `clean/` holds one row per house with metric units and derived columns. `marts/` holds four SQL aggregates. A [pandera](https://pandera.readthedocs.io/) schema is checked going into and out of every layer, and a failing contract stops the run.
- **Row-level accounting.** Every run writes a manifest with rows in, rows out, drop reasons and seconds per step ([`reports/run_manifest.json`](reports/run_manifest.json)).
- **Evaluation that matches the use.** The model is tested on sales that happened *after* its training data, next to the usual random split, so the difference is visible instead of hidden.
- **A real service boundary.** Request validation, API key from the environment, model version in every response, tests for the unhappy paths.

## Architecture

```mermaid
flowchart LR
    SRC["Source CSV<br/>21,613 rows, SHA-256 pinned"] -->|ingest| RAW["lake/raw<br/>typed Parquet"]
    RAW -->|clean| CLEAN["lake/clean<br/>21,419 rows"]
    CLEAN -->|"marts (DuckDB SQL)"| MARTS["lake/marts<br/>4 marts"]
    CLEAN -->|train| MODEL["models/price_model.joblib"]
    MODEL --> API["FastAPI<br/>/predict, /health, /"]
    CLEAN -.->|contract| DQ["reports/data_quality.md"]
    MARTS -.-> AN["reports/analytics.md"]
    MODEL -.-> MR["reports/model_report.md<br/>MLflow runs"]
    CFG["config/pipeline.yaml"] -.-> RAW & CLEAN & MARTS & MODEL
```

One CLI drives it: `housing-pipeline run --stage ingest|clean|marts|train|data|all`. Paths and thresholds come from [`config/pipeline.yaml`](config/pipeline.yaml); nothing is hard-coded. Stages overwrite their outputs atomically, so running a stage twice gives the same files. More detail in [`docs/architecture.md`](docs/architecture.md).

## Results

All numbers below are copied from files in [`reports/`](reports/), which the pipeline regenerates.

**Data quality** ([`reports/data_quality.md`](reports/data_quality.md)): 21,613 raw rows, 21,419 clean rows. 194 rows dropped: 177 earlier sales of houses that sold twice, 13 with no bedrooms, 1 with 33 bedrooms, 3 with no bathroom. 422 sales above $1,605,150 (3 x IQR) are flagged, not deleted: they are expensive houses, not errors.

**Analytics** ([`reports/analytics.md`](reports/analytics.md)): the median price per m² ranges from $6,081 (zipcode 98039) to $1,566 (98023), a factor of 3.9. Sales bottom out in January and peak in April; price per m² rises from December 2014 into spring 2015.

**Model** ([`reports/model_report.md`](reports/model_report.md)), time split: trained on 17,090 sales before 2015-03-10, tested on the 4,329 sales after.

| Model | MAE (95% CI) | MAPE | R² | Bias |
|---|---|---|---|---|
| LightGBM | $72,098 ($69,095 to $75,197) | 12.6% | 0.889 | -5.3% |
| HistGradientBoosting | $72,467 ($69,533 to $75,515) | 12.7% | 0.891 | -5.4% |
| **XGBoost** (served) | $73,172 ($70,184 to $76,354) | 12.7% | 0.884 | -5.4% |
| Ridge regression | $89,726 ($85,909 to $93,624) | 15.2% | 0.819 | -3.8% |
| HistGradientBoosting without location | $119,668 ($115,465 to $123,908) | 21.8% | 0.748 | -2.0% |
| Zipcode median baseline | $157,791 ($150,445 to $165,744) | 25.6% | 0.342 | -1.7% |
| Mean baseline | $224,421 ($215,905 to $234,050) | 41.6% | -0.062 | +9.7% |

What I take from it:

- **Random vs time split.** The same XGBoost recipe scores MAE $64,650 on a random split and $73,172 on the time split, and its average signed error goes from +1.6% to -5.4%. Prices rose during the 13 months; a model trained on earlier sales under-prices later ones. The random split hides that. I quote the time-split number.
- **Location is most of the signal.** Removing zipcode and coordinates costs about $47,000 of MAE. Permutation importance ranks zipcode, living area and latitude first.
- **The three boosted-tree libraries are interchangeable here.** XGBoost had the lowest validation error, so it is the champion. On the test set LightGBM came out about $1,100 better. I did not switch afterwards, because choosing the test-set winner would turn the test set into a tuning set.
- **Weakest where it matters most in dollars.** Above $1M the MAPE is 17.2% and the model under-prices by 13.0% on average.

![Model comparison](reports/figures/model_comparison.png)

![Random vs time split](reports/figures/model_split_comparison.png)

## What makes it more than a notebook

| Concern | How it is handled |
|---|---|
| Reproducibility | Source file pinned to a commit and a SHA-256; seeds fixed; one config file; `make pipeline` from a clean clone |
| Data contracts | pandera schemas at each boundary, 132 checks across 6 datasets in the committed run |
| Auditability | Run manifest with row counts, drop reasons and timings per step |
| Idempotency | Atomic overwrite of each layer; tests assert a second run produces identical files |
| Leakage | Zipcode target encoding fitted inside the scikit-learn pipeline on training rows only; a test changes test-set prices and asserts predictions do not move |
| Model selection | Champion picked on a validation slice of the training period, test set scored once |
| Uncertainty | Bootstrap 95% CIs on every metric; paired bootstrap between models |
| Tracking | MLflow (local SQLite store), summary exported to [`reports/mlflow_runs.md`](reports/mlflow_runs.md) |
| Serving | FastAPI, pydantic validation, `X-API-Key` from the environment, fails closed without a key |
| Tests | 93 pytest tests on synthetic fixtures, no network; ruff lint and format; GitHub Actions workflow |

## Right-sizing: DuckDB here, Spark when it is needed

For 21,419 rows DuckDB is the right tool: the four marts build in about 0.1 s in-process, with nothing to operate. The same zipcode aggregation is also written in PySpark ([`spark/zipcode_price_per_sqm.py`](spark/zipcode_price_per_sqm.py)). I ran it locally (Spark 4.3.0, `local[2]`): it produced numbers identical to the DuckDB mart ([`reports/spark_check.md`](reports/spark_check.md)) and took 15 to 34 seconds, nearly all of it JVM start-up. [`docs/scaling.md`](docs/scaling.md) says when that trade flips and maps each stage to managed cloud services.

## Status: what is and is not verified

Verified on Linux, Python 3.13, 4 CPU cores, on 2026-12-21:

- `make pipeline` end to end from a fresh clone, including the download and checksum.
- `pytest`: 93 passed. `ruff check` and `ruff format --check`: clean.
- The API was started and every endpoint called (`make smoke`); the example above is its real output.
- The PySpark job ran locally and matched DuckDB.

Not verified:

- **Docker.** `Dockerfile` and `docker-compose.yml` are written and `docker compose config` accepts the compose file, but the image was not built or run: no Docker daemon was available in the environment I worked in.
- **GitHub Actions.** The workflow file is included but has not run on GitHub yet.
- **Cloud.** Nothing was deployed. The cloud mapping in `docs/scaling.md` is a design, not an experience report.
- **Other Python versions and operating systems.**

Run time: the full pipeline took 33 to 68 seconds on a quiet 4-core machine and up to 6 minutes when the machine was shared with other jobs. Almost all of it is model training; the three data stages together take about a second.

## Limitations

- One county and 13 months of 2014-15 sales. The model knows nothing about today's prices and should not be used to value a real house.
- No trend feature, so it lags a rising market (the -5.4% bias above). A production version would retrain on a rolling window.
- Hyper-parameters are reasonable defaults, not tuned. The point of the comparison is the method, not a leaderboard score.
- A single time-based cut, not a rolling-origin backtest.
- The price range in the API is an empirical band from one test set, not a calibrated interval.
- "Bargain" listings are relative to price per m² only; they ignore lot size, view and street.

More in [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) and [`docs/DATA.md`](docs/DATA.md).

## Repository map

```
config/pipeline.yaml      paths, thresholds, model settings
src/housing_pipeline/     package: stages, schemas, transforms, sql/, modelling, serving, CLI
app/                      FastAPI service and the demo form
scripts/                  download_data.py, smoke_api.py, build_slides.py
spark/                    optional PySpark version of the zipcode mart
tests/                    pytest suite (synthetic fixtures)
reports/                  generated: data quality, analytics, model report, figures, manifest
docs/                     architecture, model card, data sheet, scaling notes, slides, Turkish explainer
```

## How this was built

Started as a university course project; rebuilt from scratch as a standalone tool.

Designed and directed by me; implemented with AI coding agents (Claude Code) orchestrated through my own skill library (https://github.com/SIEM-06/claude-profession-skills).

## Licence

Code: MIT, see [`LICENSE`](LICENSE). Data: "House Sales in King County, USA", CC0 Public Domain, not redistributed here; see [`docs/DATA.md`](docs/DATA.md).
