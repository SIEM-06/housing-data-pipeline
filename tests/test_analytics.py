"""DuckDB marts checked against numbers worked out by hand on a tiny clean layer."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from housing_pipeline.analytics import build_marts, list_sql_files
from housing_pipeline.schemas import MART_SCHEMAS, validate


def _tiny_clean(tmp_path: Path) -> Path:
    """Seven flats of 100 m² in three neighbourhoods, so price per m² = price / 100."""
    frame = pd.DataFrame(
        {
            "listing_id": ["a1", "a2", "a3", "b1", "b2", "b3", "c1"],
            "district": ["Kadıköy"] * 6 + ["Esenyurt"],
            "neighborhood": ["Göztepe"] * 3 + ["Moda"] * 3 + ["Fatih"],
            "price": [1e5, 2e5, 3e5, 4e5, 5e5, 2e5, 1e5],
            "net_sqm": [100.0] * 7,
            "price_per_sqm": [1e3, 2e3, 3e3, 4e3, 5e3, 2e3, 1e3],
            "layout": ["2+1", "2+1", "3+1", "2+1", "3+1", "3+1", "1+0"],
            "building_age": [30, 4, 0, 12, 0, 40, 3],
            "floor": [2.0, 1.0, None, 3.0, 1.0, -1.0, 1.0],
            "deed": ["Shared Title"] * 7,
        }
    )
    path = tmp_path / "clean.parquet"
    frame.to_parquet(path, index=False)
    return path


@pytest.fixture
def marts(tmp_path: Path) -> dict[str, pd.DataFrame]:
    return build_marts(_tiny_clean(tmp_path), tmp_path / "marts", bargain_ratio=0.6, min_listings=3)


def test_sql_files_are_versioned_and_ordered() -> None:
    names = [name for name, _ in list_sql_files()]
    assert names == list(MART_SCHEMAS)


def test_district_mart(marts: dict[str, pd.DataFrame]) -> None:
    mart = marts["district_price_per_sqm"].set_index("district")
    assert mart.loc["Kadıköy", "listings"] == 6 and mart.loc["Kadıköy", "neighbourhoods"] == 2
    assert mart.loc["Kadıköy", "median_price_per_sqm"] == 2500.0
    assert mart.loc["Kadıköy", "avg_price_per_sqm"] == pytest.approx(1_700_000 / 600)
    assert mart["price_per_sqm_rank"].to_dict() == {"Kadıköy": 1, "Esenyurt": 2}


def test_neighbourhood_mart_compares_with_the_district(marts: dict[str, pd.DataFrame]) -> None:
    mart = marts["neighbourhood_price_per_sqm"].set_index("neighborhood")
    assert mart["median_price_per_sqm"].to_dict() == {"Moda": 4e3, "Göztepe": 2e3, "Fatih": 1e3}
    assert mart.loc["Moda", "ratio_to_district"] == pytest.approx(1.6)
    assert mart["rank_in_district"].to_dict() == {"Moda": 1, "Göztepe": 2, "Fatih": 1}
    assert mart["enough_listings"].to_dict() == {"Moda": True, "Göztepe": True, "Fatih": False}


def test_age_mart_compares_with_the_neighbourhood(marts: dict[str, pd.DataFrame]) -> None:
    mart = marts["age_premium"].set_index("age_band")
    assert mart.index.tolist() == ["0 (new)", "1-5", "11-20", "21-30", "over 30"]
    # a3: 3000 / 2000 = 1.5 and b2: 5000 / 4000 = 1.25; Fatih has too few listings.
    assert mart.loc["0 (new)", "ratio_to_neighbourhood"] == pytest.approx(1.375)
    assert mart["listings"].sum() == 6


def test_layout_mart(marts: dict[str, pd.DataFrame]) -> None:
    mart = marts["layout_price"].set_index("layout")
    assert mart["listings"].to_dict() == {"2+1": 3, "3+1": 3}
    assert mart.loc["2+1", "median_price"] == 200_000.0


def test_bargain_mart_leaves_out_basements(marts: dict[str, pd.DataFrame]) -> None:
    mart = marts["bargain_listings"]
    # a1 asks 1000 / 2000 = 0.5. b3 also asks half of its neighbourhood, but is a basement.
    assert mart["listing_id"].tolist() == ["a1"]
    assert mart.iloc[0]["ratio_to_neighbourhood"] == pytest.approx(0.5)


def test_bargain_mart_respects_min_listings(tmp_path: Path) -> None:
    marts = build_marts(
        _tiny_clean(tmp_path), tmp_path / "marts", bargain_ratio=0.6, min_listings=4
    )
    assert marts["bargain_listings"].empty


def test_marts_are_written_as_parquet_and_rebuild_identically(tmp_path: Path) -> None:
    clean = _tiny_clean(tmp_path)
    first = build_marts(clean, tmp_path / "marts", bargain_ratio=0.6, min_listings=3)
    second = build_marts(clean, tmp_path / "marts", bargain_ratio=0.6, min_listings=3)
    files = sorted(p.name for p in (tmp_path / "marts").iterdir())
    assert files == [f"{name}.parquet" for name in sorted(first)]
    for name in first:
        pd.testing.assert_frame_equal(first[name], second[name])


def test_real_shape_marts_pass_their_contracts(built_project) -> None:
    config, _ = built_project
    for name, schema in MART_SCHEMAS.items():
        frame = pd.read_parquet(config.marts_dir / f"{name}.parquet")
        assert validate(frame, schema).passed
