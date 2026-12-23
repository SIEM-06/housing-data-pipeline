"""Comparable sales, price ranges and the backtest: above all, that nothing looks ahead."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from housing_pipeline.backtest import month_starts
from housing_pipeline.comps import COMP_FEATURES, MIN_HISTORY, ComparableSales
from housing_pipeline.intervals import PriceInterval


@pytest.fixture
def index(clean_frame: pd.DataFrame) -> ComparableSales:
    return ComparableSales(clean_frame, k=5)


def test_features_do_not_change_when_later_sales_are_added_or_altered(
    clean_frame: pd.DataFrame,
) -> None:
    cutoff = pd.Timestamp("2014-12-15")
    houses = clean_frame[clean_frame["sale_date"] == clean_frame["sale_date"].max()].copy()
    houses["sale_date"] = cutoff
    past = clean_frame[clean_frame["sale_date"] < cutoff]
    tampered = clean_frame.copy()
    tampered.loc[tampered["sale_date"] >= cutoff, "price"] *= 100
    expected = ComparableSales(past, k=5).features(houses)
    pd.testing.assert_frame_equal(ComparableSales(tampered, k=5).features(houses), expected)


def test_a_house_is_never_its_own_comparable(
    clean_frame: pd.DataFrame, index: ComparableSales
) -> None:
    house = clean_frame.sort_values("sale_date").tail(1)
    found = index.lookup(house)
    sold = house["sale_date"].iloc[0].date().isoformat()
    assert found and all(c["sale_date"] < sold for c in found)


def test_first_sales_have_no_comparables(clean_frame: pd.DataFrame, index: ComparableSales) -> None:
    features = index.features(clean_frame)
    assert list(features.columns) == COMP_FEATURES
    dates = clean_frame["sale_date"]
    earlier = dates.map(lambda d: (dates < d).sum())
    np.testing.assert_array_equal(features["comp_estimate"].isna(), earlier < MIN_HISTORY)
    assert features["comp_days_ago"].dropna().ge(1).all()


def test_comparables_match_a_brute_force_search(
    clean_frame: pd.DataFrame, index: ComparableSales
) -> None:
    house = clean_frame.sort_values("sale_date").tail(1)
    point = index._xyz[-1]
    distance = ((index._xyz - point) ** 2).sum(1)
    distance[index._dates >= house["sale_date"].to_numpy()[0]] = np.inf
    expected = index.sales.iloc[np.argsort(distance)[:5]]["price"].tolist()
    assert [c["price"] for c in index.lookup(house)] == expected


def test_price_range_reaches_its_level_on_data_it_has_not_seen() -> None:
    rng = np.random.default_rng(0)
    n = 6000
    X = pd.DataFrame({"a": rng.uniform(0, 1, n), "b": rng.normal(size=n)})
    log_ratio = rng.normal(0, 0.05 + 0.3 * X["a"])  # some houses are harder to price
    fit = slice(0, 4000)
    interval = PriceInterval.fit(X.iloc[fit], log_ratio[fit], level=0.8, seed=0,
                                 n_threads=1)  # fmt: skip
    later = X.iloc[4000:]
    low, high = interval.predict(later, np.ones(len(later)))
    ratio = np.exp(log_ratio[4000:])
    assert 0.76 < np.mean((ratio >= low) & (ratio <= high)) < 0.84
    assert np.all((low <= 1) & (high >= 1))
    hard = later["a"].to_numpy() > 0.8
    assert np.median((high - low)[hard]) > 2 * np.median((high - low)[later["a"].to_numpy() < 0.2])


def test_month_starts_leave_a_warm_up() -> None:
    dates = pd.Series(pd.to_datetime(["2014-05-02", "2014-11-20"]))
    assert [d.strftime("%Y-%m-%d") for d in month_starts(dates, 4)] == [
        "2014-09-01", "2014-10-01", "2014-11-01",
    ]  # fmt: skip
