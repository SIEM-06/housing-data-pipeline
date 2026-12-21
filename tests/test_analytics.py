"""DuckDB marts checked against numbers worked out by hand on a tiny clean layer."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from housing_pipeline.analytics import build_marts, list_sql_files
from housing_pipeline.schemas import MART_SCHEMAS, validate


def _tiny_clean(tmp_path: Path) -> Path:
    """Six sales in two zipcodes; every house is 100 m2 so price/m2 = price / 100."""
    frame = pd.DataFrame(
        {
            "house_id": ["a1", "a2", "a3", "b1", "b2", "b3"],
            "sale_date": pd.to_datetime(
                ["2014-06-03", "2014-06-20", "2014-07-05", "2014-06-10", "2014-07-15", "2014-07-30"]
            ).astype("datetime64[us]"),
            "zipcode": ["98001", "98001", "98001", "98002", "98002", "98002"],
            "price": [100_000.0, 200_000.0, 300_000.0, 400_000.0, 500_000.0, 200_000.0],
            "sqm_living": [100.0] * 6,
            "price_per_sqm": [1000.0, 2000.0, 3000.0, 4000.0, 5000.0, 2000.0],
            "bedrooms": [3] * 6,
            "grade": [7, 7, 8, 8, 8, 6],
            "condition": [3, 3, 3, 3, 3, 3],
            "lat": [47.3] * 3 + [47.4] * 3,
            "long": [-122.2] * 6,
            "waterfront": [0, 0, 0, 0, 1, 0],
        }
    )
    path = tmp_path / "clean.parquet"
    frame.to_parquet(path, index=False)
    return path


@pytest.fixture
def marts(tmp_path: Path) -> dict[str, pd.DataFrame]:
    return build_marts(
        _tiny_clean(tmp_path), tmp_path / "marts", bargain_ratio=0.6, min_zipcode_sales=3
    )


def test_sql_files_are_versioned_and_ordered() -> None:
    names = [name for name, _ in list_sql_files()]
    assert names == [
        "zipcode_price_per_sqm",
        "monthly_seasonality",
        "bargain_listings",
        "grade_vs_price",
    ]
    assert set(names) == set(MART_SCHEMAS)


def test_zipcode_mart(marts: dict[str, pd.DataFrame]) -> None:
    mart = marts["zipcode_price_per_sqm"].set_index("zipcode")
    assert mart.loc["98001", "sales"] == 3
    assert mart.loc["98001", "median_price_per_sqm"] == 2000.0
    assert mart.loc["98002", "median_price_per_sqm"] == 4000.0
    assert mart.loc["98002", "avg_price_per_sqm"] == pytest.approx(1_100_000 / 300)
    assert mart.loc["98002", "price_per_sqm_rank"] == 1
    assert mart.loc["98001", "price_per_sqm_rank"] == 2
    assert mart.loc["98002", "waterfront_share"] == pytest.approx(1 / 3)


def test_seasonality_mart_uses_lag(marts: dict[str, pd.DataFrame]) -> None:
    mart = marts["monthly_seasonality"]
    assert mart["sale_month_label"].tolist() == ["2014-06", "2014-07"]
    assert mart["sales"].tolist() == [3, 3]
    assert mart["median_price_per_sqm"].tolist() == [2000.0, 3000.0]
    assert pd.isna(mart["price_per_sqm_change_mom"].iloc[0])
    assert mart["price_per_sqm_change_mom"].iloc[1] == pytest.approx(0.5)
    assert mart["share_of_sales"].sum() == pytest.approx(1.0)


def test_bargain_mart_applies_ratio_and_quality_rules(marts: dict[str, pd.DataFrame]) -> None:
    mart = marts["bargain_listings"]
    # a1: 1000 / 2000 = 0.5 <= 0.6 and grade 7 -> bargain.
    # b3: 2000 / 4000 = 0.5 but grade 6 -> excluded by the quality rule.
    assert mart["house_id"].tolist() == ["a1"]
    row = mart.iloc[0]
    assert row["zipcode_median_price_per_sqm"] == 2000.0
    assert row["ratio_to_zipcode_median"] == pytest.approx(0.5)
    assert row["zipcode_sales"] == 3
    assert row["rank_in_zipcode"] == 1


def test_bargain_mart_respects_min_zipcode_sales(tmp_path: Path) -> None:
    marts = build_marts(
        _tiny_clean(tmp_path), tmp_path / "marts", bargain_ratio=0.6, min_zipcode_sales=4
    )
    assert marts["bargain_listings"].empty


def test_grade_mart(marts: dict[str, pd.DataFrame]) -> None:
    mart = marts["grade_vs_price"].set_index("grade")
    assert mart["sales"].to_dict() == {6: 1, 7: 2, 8: 3}
    assert mart.loc[7, "median_price"] == 150_000.0
    assert mart.loc[8, "median_price"] == 400_000.0
    assert mart.loc[8, "median_price_step_vs_lower_grade"] == pytest.approx(400 / 150 - 1)


def test_marts_are_written_as_parquet_and_rebuild_identically(tmp_path: Path) -> None:
    clean = _tiny_clean(tmp_path)
    first = build_marts(clean, tmp_path / "marts", bargain_ratio=0.6, min_zipcode_sales=3)
    second = build_marts(clean, tmp_path / "marts", bargain_ratio=0.6, min_zipcode_sales=3)
    files = sorted(p.name for p in (tmp_path / "marts").iterdir())
    assert files == [f"{name}.parquet" for name in sorted(first)]
    for name in first:
        pd.testing.assert_frame_equal(first[name], second[name])
        pd.testing.assert_frame_equal(
            pd.read_parquet(tmp_path / "marts" / f"{name}.parquet"), second[name]
        )


def test_real_shape_marts_pass_their_contracts(built_project) -> None:
    config, _ = built_project
    for name, schema in MART_SCHEMAS.items():
        frame = pd.read_parquet(config.marts_dir / f"{name}.parquet")
        assert validate(frame, schema).passed
