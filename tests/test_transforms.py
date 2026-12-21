"""Unit tests for every clean-layer transformation, on hand-made rows."""

from __future__ import annotations

import pandas as pd
import pytest

from housing_pipeline import transforms


def _rows(**columns: list) -> pd.DataFrame:
    return pd.DataFrame(columns)


def test_parse_sale_date_parses_source_format() -> None:
    frame = _rows(id=["1", "2"], date=["20141013T000000", "20150527T000000"])
    out, dropped = transforms.parse_sale_date(frame)
    assert out["sale_date"].tolist() == [pd.Timestamp("2014-10-13"), pd.Timestamp("2015-05-27")]
    assert "date" not in out.columns
    assert dropped == {}


def test_parse_sale_date_drops_and_counts_bad_dates() -> None:
    frame = _rows(id=["1", "2", "3"], date=["20141013T000000", "not-a-date", "20149999T000000"])
    out, dropped = transforms.parse_sale_date(frame)
    assert out["id"].tolist() == ["1"]
    assert dropped == {"unparseable sale date": 2}


def test_drop_exact_duplicates() -> None:
    frame = _rows(id=["1", "1", "2"], price=[10.0, 10.0, 10.0])
    out, dropped = transforms.drop_exact_duplicates(frame)
    assert len(out) == 2
    assert dropped == {"exact duplicate row": 1}


def test_drop_exact_duplicates_reports_nothing_when_clean() -> None:
    out, dropped = transforms.drop_exact_duplicates(_rows(id=["1", "2"], price=[1.0, 1.0]))
    assert len(out) == 2 and dropped == {}


@pytest.mark.parametrize(("keep", "expected_price"), [("last", 300.0), ("first", 100.0)])
def test_keep_one_sale_per_house(keep: str, expected_price: float) -> None:
    frame = _rows(
        id=["A", "B", "A", "A"],
        sale_date=pd.to_datetime(["2014-06-01", "2014-07-01", "2015-03-01", "2014-09-01"]),
        price=[100.0, 500.0, 300.0, 200.0],
    )
    out, dropped = transforms.keep_one_sale_per_house(frame, keep=keep)
    assert sorted(out["id"]) == ["A", "B"]
    assert out.loc[out["id"] == "A", "price"].item() == expected_price
    assert sum(dropped.values()) == 2


def test_keep_one_sale_per_house_rejects_unknown_keep() -> None:
    with pytest.raises(ValueError, match="keep must be"):
        transforms.keep_one_sale_per_house(_rows(id=["A"], sale_date=[pd.NaT]), keep="middle")


def test_drop_invalid_rooms_counts_each_reason_once() -> None:
    frame = _rows(bedrooms=[3, 0, 33, 2, 0], bathrooms=[2.0, 1.0, 1.75, 0.0, 0.0])
    out, dropped = transforms.drop_invalid_rooms(
        frame, min_bedrooms=1, max_bedrooms=11, min_bathrooms=0.5
    )
    assert out["bedrooms"].tolist() == [3]
    # The last row breaks two rules but is only counted under the first.
    assert dropped == {"bedrooms < 1": 2, "bedrooms > 11": 1, "bathrooms < 0.5": 1}
    assert sum(dropped.values()) == len(frame) - len(out)


def test_iqr_bounds() -> None:
    low, high = transforms.iqr_bounds(pd.Series([1.0, 2.0, 3.0, 4.0, 5.0]), 1.5)
    assert (low, high) == (-1.0, 7.0)


def test_flag_price_outliers_keeps_rows() -> None:
    frame = _rows(price=[100.0, 110.0, 120.0, 130.0, 140.0, 10_000.0])
    out, info = transforms.flag_price_outliers(frame, multiplier=3.0)
    assert len(out) == len(frame)
    assert out["is_price_outlier"].tolist() == [False] * 5 + [True]
    assert info["flagged"] == 1
    assert "is_price_outlier" not in frame.columns  # input not mutated


def test_add_derived_columns() -> None:
    frame = pd.DataFrame(
        {
            "id": ["1", "2"],
            "sale_date": pd.to_datetime(["2014-10-13", "2014-06-01"]),
            "price": [200_000.0, 500_000.0],
            "yr_built": [1964, 2015],
            "yr_renovated": [0, 2010],
            **{f"sqft_{name}": [1000, 2000] for name in transforms.AREA_COLUMNS},
        }
    )
    out = transforms.add_derived_columns(frame)
    assert out["sqm_living"].tolist() == pytest.approx([92.90304, 185.80608])
    assert out["price_per_sqm"].iloc[0] == pytest.approx(200_000 / 92.90304)
    assert out["sale_year"].tolist() == [2014, 2014]
    assert out["sale_month"].tolist() == [10, 6]
    assert out["house_age"].tolist() == [50, 0]  # sold before completion -> 0, not -1
    assert out["was_renovated"].tolist() == [0, 1]
    assert "house_id" in out.columns and "id" not in out.columns
    assert not any(c.startswith("sqft_") for c in out.columns)
