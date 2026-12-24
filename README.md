# housing-data-pipeline

Click a neighbourhood of Istanbul, describe a flat, and get the price it would be listed for, a price range, and the five similar flats on the market it was compared with.

![A flat in Göztepe, Kadıköy: estimate, price range and five similar flats](docs/images/estimate.png)

Behind that page is a complete data product: one command turns 24,767 listings from March 2026 into a validated Parquet lake, SQL marts, a tracked price model and an authenticated API.

| Priced by a model that never saw the flat's estate office | Typical error | Within 20% of the asking price |
|---|---|---|
| Neighbourhood median per m² (what people do by hand) | 23.6% | 43% |
| **This model** | **13.2%** | **67%** |

Typical error is the median error, over all 23,698 cleaned listings (5-fold cross-validation).

## What the data says

![Median asking price per net m² by neighbourhood](reports/figures/analytics_price_map.png)

- The same square metre is 6.5 times dearer in Kadıköy (211,000 TL) than in Esenyurt (32,500 TL).
- Inside one neighbourhood, a new building asks 13% more per m² than the median; one of 21 to 30 years asks 28% less.
- 2,700 listings ask at most 70% of their neighbourhood's median. 273 of them are shared titles and 44 have no title deed, so the deed is the first thing to check.

All of it comes from five [DuckDB SQL files](src/housing_pipeline/sql/); the tables are in [`reports/analytics.md`](reports/analytics.md).

## Run it

With Docker, the whole pipeline and the API in one command (a few minutes, mostly model training):

```bash
git clone https://github.com/SIEM-06/housing-data-pipeline.git
cd housing-data-pipeline
HOUSING_API_KEY=my-local-key docker compose up --build      # http://127.0.0.1:8000
```

With Python 3.12 or newer and `make`:

```bash
make pipeline                     # venv, download + verify data, every stage
export HOUSING_API_KEY=my-local-key
make api                          # http://127.0.0.1:8000  (map at /, API docs at /docs)
```

From another program:

```bash
curl -s http://127.0.0.1:8000/predict -H "X-API-Key: $HOUSING_API_KEY" \
  -H "Content-Type: application/json" -d @config/example_flat.json
```

```json
{
  "predicted_price": 19520000.0,
  "price_range_low": 15680000.0,
  "price_range_high": 23970000.0,
  "place": "Göztepe, Kadıköy",
  "neighbourhood_median_per_sqm": 219400.0,
  "comparables": [
    {"neighborhood": "Göztepe", "price": 21250000.0, "net_sqm": 100.0, "layout": "3+1", "building_age": 5, "...": "..."}
  ],
  "model_version": "xgboost-0.3.0-90c569b0"
}
```

(Shortened; the full answer is in [`reports/api_example.json`](reports/api_example.json).) A wrong key returns `401`, an impossible flat `422` with the offending field, and a server started without a key `503`.

## How it works

```mermaid
flowchart LR
    SRC["Source CSV<br/>24,767 listings, SHA-256 pinned"] -->|ingest| RAW["lake/raw"]
    RAW -->|clean| CLEAN["lake/clean<br/>23,698 listings"]
    GEO["Neighbourhood borders<br/>OpenStreetMap"] --> CLEAN
    CLEAN -->|"marts (DuckDB SQL)"| MARTS["lake/marts<br/>5 marts"]
    CLEAN -->|train| MODEL["price model<br/>+ price range<br/>+ comparable listings"]
    MODEL --> API["FastAPI<br/>map, /predict"]
```

**Contracts between layers.** A [pandera](https://pandera.readthedocs.io/) schema is checked going into and out of every layer, and a failing contract stops the run. Every step records rows in, rows out, drop reasons and seconds in a [manifest](reports/run_manifest.json).

**Cleaning you can argue with.** 1,069 listings are removed and each has a written reason: 981 repeats of the same flat, 49 impossible sizes, and 39 prices more than five times above or below their own neighbourhood, which means a digit too many or too few. Expensive flats in expensive neighbourhoods stay.

**Comparable listings.** Like an appraiser, the model looks at the ten most similar flats nearby. While it learns, a flat never sees listings of its own estate office, because an office often posts several flats of one building at nearly the same price.

**A test that is not flattering.** For the same reason the test leaves whole estate offices out. With a random split the error looks smaller (12.2% instead of 13.0% on the held-out set) because near-copies of the test flats sit in the training data.

**Ranges that are checked.** Two quantile models learn how uncertain each kind of flat is; the errors on unseen offices then correct the width ([conformalised quantile regression](https://arxiv.org/abs/1905.03222)). Built to hold 80% of asking prices, the range held 80.4% on the test set.

More in [`docs/architecture.md`](docs/architecture.md).

## Results

1,913 estate offices to learn from (19,134 listings), 479 other offices to test on (4,564 listings). Every number is in [`reports/model_report.md`](reports/model_report.md), which the pipeline regenerates.

| Model | Mean error, million TL (95% CI) | Median error | R² |
|---|---|---|---|
| LightGBM | 2.02 (1.73 to 2.32) | 12.9% | 0.836 |
| **XGBoost** (served) | 2.02 (1.74 to 2.32) | 13.0% | 0.830 |
| XGBoost without comparable listings | 2.10 (1.81 to 2.42) | 13.9% | 0.823 |
| Ridge regression | 2.23 (1.95 to 2.53) | 15.6% | 0.803 |
| Average of the 10 comparables | 2.35 (2.04 to 2.65) | 15.5% | 0.788 |
| Neighbourhood median per m² | 3.19 (2.85 to 3.56) | 23.6% | 0.672 |
| XGBoost without location | 3.72 (3.26 to 4.23) | 26.9% | 0.555 |

XGBoost was chosen on validation data, before the test set was opened; on the test set it ties with LightGBM. In a neighbourhood the model has never seen, the median error rises to 17.0%, and there comparable listings help most (19.1% without them).

### Where it is weak

| Asking price | Test listings | Median error | Bias |
|---|---|---|---|
| under 4M TL | 839 | 16.0% | +19.0% |
| 4 to 10M TL | 2,321 | about 11% | +2% to +6% |
| 10 to 20M TL | 955 | 15.4% | +0.9% |
| over 20M TL | 449 | 18.2% | -4.3% |

- Cheap flats are priced too high. Probably the reason for the low price (damage, a shared title, a sitting tenant) is often only in the listing text, which the data does not have.
- Beşiktaş (23.3%) and Sarıyer (20.9%) are hardest: my guess is the Bosphorus view, which the data does not record.
- The price range is wide: its median width is 54% of the estimate.
- The location is the centre of the neighbourhood, not the street.

**Do not value a real home with this.** These are asking prices from one week in March 2026, not sale prices. What a flat finally sells for is usually negotiated and is not in the data, and with one snapshot nobody can say how fast the numbers age.

## Status

Checked on 2026-12-24, Linux, Python 3.13:

- Full pipeline: 25 steps in 113 seconds on 4 busy cores.
- Tests: 111 passed on synthetic data, no network. Lint and format clean.
- Docker: CI builds the image, runs the pipeline inside it and asks the API for a price on every push.
- PySpark: one mart recomputed with Spark gives identical numbers ([`reports/spark_check.md`](reports/spark_check.md)).

Not done: nothing is deployed to a cloud ([`docs/scaling.md`](docs/scaling.md) maps each stage to managed services as a design), and there is no fresh data after March 2026.

## Repository map

```
config/pipeline.yaml      paths, thresholds, model settings
src/housing_pipeline/     stages, schemas, sql/, comps, modelling, intervals, serving, CLI
app/                      FastAPI service and the map page
reports/                  generated: data quality, analytics, model report, figures, manifest
docs/                     architecture, model card, data sheet, scaling notes, slides, Turkish guide
spark/                    optional PySpark version of one mart
tests/                    pytest suite
```

## How this was built

Started as a university course project; rebuilt from scratch as a standalone tool. Versions 0.1 and 0.2 used US house sales from 2014; version 0.3 moved to Istanbul.

Designed and directed by me; implemented with AI coding agents (Claude Code) orchestrated through my own skill library (https://github.com/SIEM-06/claude-profession-skills).

## Licence

Code: MIT, see [`LICENSE`](LICENSE). Listings: "Istanbul Apartment Prices 2026" by Enes Ulusoy, CC BY-SA 4.0, downloaded and not redistributed here. Neighbourhood borders: © OpenStreetMap contributors, ODbL. Details in [`docs/DATA.md`](docs/DATA.md).
