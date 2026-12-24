"""Comparable listings and price ranges: above all, that nothing copies its own answer."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from housing_pipeline.comps import COMP_FEATURES, COMP_INPUTS, ComparableListings
from housing_pipeline.intervals import PriceInterval


@pytest.fixture
def level(clean_frame: pd.DataFrame) -> pd.Series:
    return np.log(clean_frame["price_per_sqm"])


def test_while_fitting_a_flat_never_sees_its_own_office(clean_frame, level) -> None:
    X = clean_frame[COMP_INPUTS]
    office = X["seller"] == X["seller"].mode()[0]
    assert office.sum() > 5
    honest = ComparableListings(5).fit_transform(X, level)
    tampered = ComparableListings(5).fit_transform(X, level.where(~office, level + 10))
    pd.testing.assert_frame_equal(honest[office], tampered[office])
    assert not honest[~office].equals(tampered[~office])  # other offices do see the change


def test_features_match_a_calculation_by_hand(clean_frame, level) -> None:
    X = clean_frame[COMP_INPUTS]
    comps = ComparableListings(5).fit(X.iloc[1:], level.iloc[1:])
    flat = X.iloc[[0]]
    rows, distance, _ = comps.nearest(flat)
    points = comps.tree_.data
    from housing_pipeline.comps import _coordinates

    brute = np.sqrt(((points - _coordinates(flat)) ** 2).sum(1))
    np.testing.assert_allclose(distance[0][:5], np.sort(brute)[:5])
    weight = 1 / (0.05 + distance[0][:5] ** 2)
    expected = (weight * level.iloc[1:].to_numpy()[rows[0][:5]]).sum() / weight.sum()
    out = comps.transform(flat)
    assert list(out.columns) == COMP_FEATURES
    assert out.iloc[0, 0] == pytest.approx(expected)


def test_a_flat_without_foreign_comparables_gets_missing_values(clean_frame, level) -> None:
    X = clean_frame[COMP_INPUTS].assign(seller="1")
    assert ComparableListings(5).fit_transform(X, level).isna().all().all()


def test_price_range_reaches_its_level_on_offices_it_has_not_seen() -> None:
    rng = np.random.default_rng(0)
    n = 6000
    X = pd.DataFrame({"a": rng.uniform(0, 1, n), "b": rng.normal(size=n)})
    offices = pd.Series(rng.integers(0, 300, n))
    log_ratio = rng.normal(0, 0.05 + 0.3 * X["a"])  # some flats are harder to price
    fit = slice(0, 4000)
    interval = PriceInterval.fit(X.iloc[fit], log_ratio[fit], offices.iloc[fit], level=0.8, seed=0,
                                 n_threads=1)  # fmt: skip
    later = X.iloc[4000:]
    low, high = interval.predict(later, np.ones(len(later)))
    ratio = np.exp(log_ratio[4000:])
    assert 0.76 < np.mean((ratio >= low) & (ratio <= high)) < 0.84
    assert np.all((low <= 1) & (high >= 1))
    hard, easy = later["a"].to_numpy() > 0.8, later["a"].to_numpy() < 0.2
    assert np.median((high - low)[hard]) > 2 * np.median((high - low)[easy])
