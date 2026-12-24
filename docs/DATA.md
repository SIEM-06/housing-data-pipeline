# Data

## Listings

**Istanbul Apartment Prices 2026**: 24,767 flats for sale in 38 districts of Istanbul, 30 columns, collected from a listing site by **Enes Ulusoy** and published on Kaggle as `brahimenesulusoy/istanbul-apartment-prices-2026`. The collection timestamps run from 9 to 14 March 2026.

- **Licence:** CC BY-SA 4.0, as stated in the data note of the copy used here. I could not read the licence on the Kaggle page itself, so check it there before you reuse the data.
- **Download:** Kaggle needs an account, so the pipeline fetches a public GitHub copy, pinned to one commit:

```
https://raw.githubusercontent.com/cengizhankeskin/istanbul-house-price-prediction/65db6c254e725ced2dae0c12a421ce9f13c09a06/istanbul_apartment_prices_2026.csv
SHA-256  deae68754935a405101a0c4874ae0de58709ee1564fcd262c56ea4a079e0e998
```

The copy is a third party's, not the author's. What the pipeline verifies: checksum, header, row count. What it cannot verify: that the copy equals the file on Kaggle.

The CSV is **not committed**; `data/` is git-ignored. `make data` downloads it, and a mismatch stops the run. The listings were scraped, so the terms of the original site may also matter to anyone who wants to do more than study them.

### What the numbers are

- **Asking prices, not sale prices.** What the buyer finally paid is unknown.
- **One snapshot.** There is no time axis, so nothing here says how prices move.
- **One site.** Flats sold privately or listed elsewhere are missing.

### Columns used

| Column | Meaning |
|---|---|
| `price` | Asking price in Turkish lira (the target) |
| `district`, `neighborhood` | İlçe and mahalle |
| `net_sqm`, `gross_sqm` | Net and gross area |
| `rooms`, `halls` | A "2+1" has 2 rooms and 1 hall |
| `floor`, `total_floors` | Negative floors are basements |
| `building_age` | Years, 0 is new |
| `bathroom_count`, `heating_type`, `furnished`, `usage_status`, `is_in_complex`, `orientation` | What the listing says about the flat |
| `credit_eligible`, `deed_status` | Whether a bank would lend on it; the kind of title |
| `listing_id` | The part before the dash is shared by listings of one office |

`price_per_sqm` in the source is recomputed on net area. Not used: maintenance fee, complex name and fuel type (more than half empty) and whether the seller would accept an exchange.

**Estate office** is my inference: listings whose id starts with the same number share an office. The source does not document this. It matters only for splitting train and test and for leaving a flat's own office out of its comparables.

## Neighbourhood borders

`src/housing_pipeline/data/neighbourhoods.geojson` holds 730 simplified borders, built by `scripts/build_boundaries.py` from [sahircansurmeli/istanbul-geojson](https://github.com/sahircansurmeli/istanbul-geojson) at commit `c9bf151`. The borders come from OpenStreetMap: **© OpenStreetMap contributors**, [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/). The simplified file is a derived database and stays under the ODbL.

A flat is placed at the centre of its neighbourhood. 281 cleaned listings are in a neighbourhood without a border and are placed at the centre of their district.

## What the clean layer changes

Recorded per run in [`reports/data_quality.md`](../reports/data_quality.md). In the committed run 24,767 listings become 23,698:

| Rule | Removed |
|---|---|
| Impossible sizes (net area under 20 or over 600 m², net larger than gross, more than 70 floors, ...) | 49 |
| Price per m² more than 5 times above or below the neighbourhood's median: a wrong digit | 39 |
| The same flat listed again | 981 |

Missing values stay missing: 21.6% of listings do not say which way the flat faces and 6.9% give no floor.

The price rule also removes such rows from the test data, so the reported errors say nothing about listings with a wrong digit.

## Gaps

- 38 of 39 districts: Şile has no listing, Çatalca only 7.
- No street address, view, condition of the flat, photos or listing text.
- Prices of 24,000 TL and 11.5 billion TL in the raw file show that nobody checked what sellers typed.

## Privacy and ethics

The data has no names, phone numbers or addresses. The reports publish aggregates only. Location is the strongest predictor of price and is tied to income; a model like this must not be used for lending, insurance, taxes or any decision about a person.
