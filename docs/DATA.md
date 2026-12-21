# Data

## Source

**House Sales in King County, USA**: 21,613 home sales in King County, Washington (which includes Seattle) between 2 May 2014 and 27 May 2015, with 21 columns.

- Original publication: the Kaggle dataset "House Sales in King County, USA" (`harlfoxem/housesalesprediction`), listed there under **CC0: Public Domain**. I cite the slug and licence as they are generally known; Kaggle could not be opened from the environment this was built in, so check the dataset page yourself before relying on the licence.
- Kaggle is not reachable from every environment (and needs an account), so the pipeline downloads a GitHub-hosted copy of the same file, pinned to one commit so the bytes cannot change:

```
https://raw.githubusercontent.com/Shreyas3108/house-price-prediction/832e91e7ee468c8b39874e0aa67288c5051271f1/kc_house_data.csv
SHA-256  d0875baa0251b21d4bdc9d2ae940a4fe0bb6009824f23dd0e2a5b2bf04557b7e
Size     2,515,206 bytes, 21,613 data rows, 21 columns
```

The mirror is a third-party repository, not the original publisher. What I verified: the row count (21,613), the 21 column names in the original order, the date range and the original Kaggle value format (`20141013T000000` dates). What I could not verify from here: a byte-for-byte comparison with the file on Kaggle, because Kaggle was not reachable. If you have Kaggle access, download the original and compare the SHA-256.

The CSV is **not committed** to this repository. `data/` is git-ignored.

## How to obtain

```bash
make data                         # or: python scripts/download_data.py
```

The script downloads to `data/kc_house_data.csv`, then checks the SHA-256, the header and the row count. A mismatch deletes the partial file and stops. URL and checksum live in `config/pipeline.yaml` under `source:`.

To use a copy you downloaded yourself, place it at `data/kc_house_data.csv`. If its checksum differs (for example a re-export with different quoting), update `source.sha256` in the config knowingly.

## Columns in the source

| Column | Meaning |
|---|---|
| `id` | House identifier (a house sold twice appears twice) |
| `date` | Sale date, `YYYYMMDDT000000` |
| `price` | Sale price, USD (the prediction target) |
| `bedrooms`, `bathrooms` | Counts; bathrooms in quarter steps |
| `sqft_living`, `sqft_lot` | Living area and lot area, square feet |
| `floors` | Number of floors, half steps |
| `waterfront` | 1 if on the waterfront |
| `view` | View score 0-4 |
| `condition` | Condition score 1-5 |
| `grade` | King County building grade 1-13 (7 is average construction) |
| `sqft_above`, `sqft_basement` | Living area above ground and in the basement |
| `yr_built`, `yr_renovated` | Year built; year renovated or 0 |
| `zipcode`, `lat`, `long` | Location |
| `sqft_living15`, `sqft_lot15` | Average living and lot area of the 15 nearest homes |

## What the clean layer changes

Recorded per run in `reports/data_quality.md`. In the committed run:

- 177 earlier sales of houses that sold twice are dropped (latest sale kept).
- 13 rows with 0 bedrooms, 1 row with 33 bedrooms and 3 rows with no bathroom are dropped.
- Areas are converted to square metres (`sqm_*`); `price_per_sqm`, `sale_year`, `sale_month`, `house_age`, `was_renovated` are added.
- 422 sales above $1,605,150 are flagged `is_price_outlier` and kept.

Result: 21,419 rows, 27 columns, no nulls, one row per house.

## Known quirks

- The source has no missing values, which is unusual and suggests it was prepared before publication.
- May 2014 and May 2015 are partial months.
- 12 houses have `yr_built` one year after the sale year (sold before completion); their `house_age` is set to 0.
- `grade`, `condition` and `view` are assessor scores, not measurements.

## Privacy and ethics

The records are public property-sale records without names. Coordinates and prices can still identify a specific house, so the reports only publish aggregates and a handful of house ids in the bargain table. Location is the strongest predictor of price, and location correlates with income and with the demographics of a neighbourhood; a model like this must not be used for lending, insurance or any decision about a person.
