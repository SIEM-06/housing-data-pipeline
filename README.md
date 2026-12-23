# housing-data-pipeline

Click a spot on the map, describe a house, and get a price, a range, and the five earlier sales it rests on.

![A house placed in Seattle, priced from five similar sales nearby](docs/images/estimate.png)

Behind that page is a complete data product: a one-command pipeline that turns raw sale records into a validated Parquet lake, SQL marts, a backtested price model and an authenticated API. The data is 21,613 house sales in King County, Washington (2014-15, CC0).

| | Before (v0.1) | Now (v0.2) |
|---|---|---|
| Average error on later sales the model had not seen | $73,172 (12.7%) | **$67,384 (12.0%)** |
| Systematic under-pricing in a rising market | -5.4% | **-2.8%** |
| The same, retrained every month (six-month backtest) | not measured | **-0.8%** |
| Price range | fixed percentages, taken from the test set | learned per house; built for 80%, hit 78.3% of unseen sales |

The gain comes from one idea taken from appraisers: look at what similar houses nearby sold for. The rest of this page says how that is done without looking into the future, and where the model still fails.

## Run it

With Docker, which is the whole pipeline and the API in one command (about five minutes, mostly model training):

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
  -H "Content-Type: application/json" -d @config/example_house.json
```

```json
{
  "predicted_price": 585600.0,
  "price_range_low": 510700.0,
  "price_range_high": 667900.0,
  "comparables": [
    {"sale_date": "2014-06-24", "price": 437000.0, "sqm_living": 175.6, "grade": 8, "distance_km": 0.38, "...": "..."}
  ],
  "model_version": "blend-0.2.0-c8e72abf",
  "warnings": []
}
```

(Shortened; the full answer is in [`reports/api_example.json`](reports/api_example.json).) A wrong key returns `401`, an impossible house `422` with the offending field, and a server started without a key `503`. A house far from every known sale gets a price with a warning.

## How it works

```mermaid
flowchart LR
    SRC["Source CSV<br/>21,613 rows, SHA-256 pinned"] -->|ingest| RAW["lake/raw"]
    RAW -->|clean| CLEAN["lake/clean<br/>21,419 rows"]
    CLEAN -->|"marts (DuckDB SQL)"| MARTS["lake/marts<br/>4 marts"]
    CLEAN -->|"features: comparable sales"| FEAT["lake/features"]
    FEAT -->|"train + backtest"| MODEL["price model<br/>+ price range<br/>+ sales index"]
    MODEL --> API["FastAPI<br/>map, /predict"]
```

**Contracts between layers.** A [pandera](https://pandera.readthedocs.io/) schema is checked going into and out of every layer (145 checks in the committed run), and a failing contract stops the run. Every step records rows in, rows out, drop reasons and seconds in a [manifest](reports/run_manifest.json).

**Comparable sales, without looking ahead.** For each house the `features` stage finds the ten most similar sales by distance, size, building grade, age and lot, using only sales recorded at least one day earlier. The same rule holds for training rows, test rows and API requests. A test multiplies every later price by 100 and checks that no feature moves.

**Choosing the model on the past.** LightGBM and XGBoost are averaged. The recipe and its settings were chosen on the last fifth of the *training* period; the test period, everything from 2015-03-10 on, was not used to choose.

**Ranges that are checked.** Two quantile models learn how uncertain each kind of house is, from errors the model made on sales it had not seen. A later block of sales then corrects their width ([conformalised quantile regression](https://arxiv.org/abs/1905.03222)).

More in [`docs/architecture.md`](docs/architecture.md).

## Results

Trained on 17,090 sales before 2015-03-10, tested on the 4,329 after. Every number is in [`reports/model_report.md`](reports/model_report.md), which the pipeline regenerates.

| Model | MAE (95% CI) | MAPE | R² | Bias |
|---|---|---|---|---|
| **LightGBM + XGBoost** (served) | $67,384 ($64,610 to $70,302) | 12.0% | 0.899 | -2.8% |
| The same without comparable sales | $72,694 ($69,609 to $75,905) | 12.6% | 0.884 | -5.4% |
| Ridge regression, with comparable sales | $72,396 ($69,349 to $75,589) | 12.6% | 0.885 | -3.3% |
| Zipcode median | $157,791 ($150,445 to $165,744) | 25.6% | 0.342 | -1.7% |

Comparable sales cut the error by $5,310 per house (95% CI $4,037 to $6,641). They also lift plain ridge regression from $89,726 in v0.1 to $72,396, level with boosted trees that lack them.

### Would it have kept up with the market?

![Signed error by month for three policies](reports/figures/backtest_bias.png)

The backtest replays six months, December 2014 to May 2015. A model frozen in December drifts to 6.7% too low by May; refitting on the first of each month holds it at 2.0%. Comparable sales alone slow the drift a little and do not stop it. **Retraining is what keeps this model usable.**

### Where it is weak

| Actual price | Sales | MAPE | Bias |
|---|---|---|---|
| under $300k | 790 | 16.4% | +7.3% |
| $300k to $1M | 3,217 | 10.2% to 11.4% | -2.9% to -7.0% |
| over $1M | 322 | 15.3% | -9.3% |

- Cheap houses are priced too high and expensive ones too low. Under $300k this got worse than in v0.1 (+3.8% then), the price of a gain everywhere else.
- When the range misses, it misses low: 14.6% of sales closed above it and 7.1% below, because the market was rising.
- On a random split comparable sales do not help ($63,696 with, $63,291 without). Their value is news about the market, and a random split already leaks that news. I quote the time split.
- The test compares like with like in one respect only: the comparables of a test sale include sales up to the day before it, so the index has to be kept current in real use.

## Status

Checked on 2026-12-23, Linux, Python 3.13:

- Full pipeline: 29 steps in 221 seconds on 4 busy cores.
- Tests: 101 passed on synthetic data, no network. Lint and format clean.
- Docker: image built, the pipeline run inside it, and the API asked for a price. CI repeats this with `docker compose` on every push.
- PySpark: one mart was cross-checked against DuckDB with identical numbers in v0.1 ([`reports/spark_check.md`](reports/spark_check.md)); the clean layer has not changed since.

Not done: nothing is deployed to a cloud ([`docs/scaling.md`](docs/scaling.md) maps each stage to managed services as a design), and there is no scheduler. A monthly retrain is one command, but nothing runs it for you.

**Do not value a real house with this.** It knows one county and 13 months that ended in May 2015.

## Repository map

```
config/pipeline.yaml      paths, thresholds, model settings
src/housing_pipeline/     stages, schemas, sql/, comps, modelling, backtest, intervals, serving, CLI
app/                      FastAPI service and the map page
reports/                  generated: data quality, analytics, model report, figures, manifest
docs/                     architecture, model card, data sheet, scaling notes, slides, Turkish guide
spark/                    optional PySpark version of one mart
tests/                    pytest suite
```

## How this was built

Started as a university course project; rebuilt from scratch as a standalone tool.

Designed and directed by me; implemented with AI coding agents (Claude Code) orchestrated through my own skill library (https://github.com/SIEM-06/claude-profession-skills).

## Licence

Code: MIT, see [`LICENSE`](LICENSE). Data: "House Sales in King County, USA", CC0 Public Domain, not redistributed here; see [`docs/DATA.md`](docs/DATA.md).
