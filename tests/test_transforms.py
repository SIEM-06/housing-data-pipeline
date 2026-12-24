"""Unit tests for every clean-layer transformation, on hand-made rows."""

from __future__ import annotations

import pandas as pd
import pytest

from housing_pipeline import geo, transforms
from housing_pipeline.config import CleaningConfig
from tests.conftest import TEST_CONFIG

RULES = CleaningConfig(**TEST_CONFIG["cleaning"])


def _flats(n: int = 1, **columns: list) -> pd.DataFrame:
    base = {
        "district": "Kadıköy", "neighborhood": "Göztepe", "rooms": 2, "halls": 1,
        "gross_sqm": 120.0, "net_sqm": 100.0, "floor": 3.0, "total_floors": 8.0,
        "building_age": 5, "price": 20_000_000,
    }  # fmt: skip
    size = len(next(iter(columns.values()))) if columns else n
    return pd.DataFrame({k: [v] * size for k, v in base.items()} | columns)


@pytest.mark.parametrize(
    ("column", "value", "reason"),
    [
        ("net_sqm", 1.0, "net area under 20 m²"),
        ("net_sqm", 900.0, "net area over 600 m²"),
        ("net_sqm", 121.0, "net area larger than gross area"),
        ("net_sqm", 40.0, "net area under 40% of gross"),
        ("rooms", 114, "more than 12 rooms"),
        ("total_floors", 450.0, "building with more than 70 floors"),
        ("building_age", 400, "building older than 150 years"),
    ],
)
def test_impossible_sizes_are_dropped_with_a_reason(column, value, reason) -> None:
    frame = _flats(3)
    frame.loc[1, column] = value
    out, dropped = transforms.drop_impossible_sizes(frame, RULES)
    assert len(out) == 2 and dropped == {reason: 1}
    assert len(frame) == 3  # input untouched


def test_a_row_that_breaks_two_rules_is_counted_once() -> None:
    out, dropped = transforms.drop_impossible_sizes(_flats(net_sqm=[1.0], rooms=[114]), RULES)
    assert out.empty and sum(dropped.values()) == 1


def test_price_typos_are_judged_against_the_own_neighbourhood() -> None:
    cheap = _flats(price=[3_000_000] * 5 + [300_000, 30_000_000]).assign(district="Esenyurt")
    dear = _flats(price=[30_000_000] * 5)  # normal here, ten times the level over there
    out, dropped = transforms.drop_price_typos(pd.concat([cheap, dear]), factor=5)
    assert len(out) == 10
    assert sorted(dropped.values()) == [1, 1]


def test_the_same_flat_from_two_offices_is_kept_once() -> None:
    frame = _flats(listing_id=["1-1", "2-7", "2-8"], price=[10, 11, 12])
    frame.loc[2, "floor"] = 4.0
    out, dropped = transforms.drop_repeated_flats(frame)
    assert out["listing_id"].tolist() == ["1-1", "2-8"]
    assert dropped == {"same flat listed again": 1}


def test_add_columns(raw_frame: pd.DataFrame) -> None:
    raw = raw_frame.head(6).assign(
        orientation=["South, East", "North", None, "West", "West", "West"],
        heating_type=["Not Specified"] * 6,
        floor=[float("nan")] * 5 + [7.0],
        floor_category=["Garden Floor", "Basement", "21 and Above", None, "Top Floor", None],
    )
    out = transforms.add_columns(raw, RULES)
    assert tuple(out.columns) == transforms.CLEAN_COLUMNS
    assert out["seller"].tolist() == [i.split("-")[0] for i in raw["listing_id"]]
    assert out["price_per_sqm"].tolist() == pytest.approx(raw["price"] / raw["net_sqm"])
    assert out["facades"].iloc[0] == 2 and pd.isna(out["facades"].iloc[2])
    assert out["faces_south"].iloc[:2].tolist() == [1.0, 0.0] and pd.isna(out["faces_south"][2])
    assert out["heating"].isna().all()  # "Not Specified" is a missing value
    assert out["floor"].iloc[[0, 1, 2, 5]].tolist() == [0, -1, 21, 7]
    assert pd.isna(out["floor"].iloc[4])  # a top floor without a number stays unknown
    assert pd.isna(out["bathrooms"].iloc[5])  # 21 bathrooms


def test_locate_uses_the_border_or_the_middle_of_the_district() -> None:
    frame = pd.DataFrame(
        {"district": ["Kadıköy"] * 2, "neighborhood": ["Göztepe", "Uydurma"]}, index=[5, 9]
    )
    out = geo.locate(frame)
    assert out.index.tolist() == [5, 9]
    assert out["has_border"].tolist() == [True, False]
    assert out["lat"].between(40.95, 41.02).all() and out["long"].between(29.0, 29.12).all()


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("İstiklal Mahallesi", "Istiklal"),
        ("KADIKÖY", "kadikoy"),
        ("Şişli", "sisli"),
        ("19 Mayıs", "19 MAYIS Mah."),
    ],
)
def test_name_key_ignores_spelling(a: str, b: str) -> None:
    assert geo.name_key(a) == geo.name_key(b)


def test_borders_cover_istanbul_and_have_unique_names() -> None:
    centres = geo.centres()
    assert len(centres) > 700
    assert not centres.duplicated(["district", "neighborhood"]).any()
    assert centres["lat"].between(40.7, 41.7).all() and centres["long"].between(27.8, 30).all()
