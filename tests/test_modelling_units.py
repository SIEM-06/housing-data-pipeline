"""Splits, metrics and feature building blocks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from housing_pipeline.evaluation import (
    bootstrap_ci,
    paired_mae_difference,
    regression_metrics,
    residuals_by_group,
    residuals_by_price_band,
)
from housing_pipeline.features import (
    FEATURE_COLUMNS,
    LEAKY_COLUMNS,
    TARGET,
    GroupMedianRegressor,
    available_models,
    build_model,
    feature_frame,
)
from housing_pipeline.splits import SPLIT_KINDS, make_split, office_folds
from tests.conftest import TEST_CONFIG

PARAMS = TEST_CONFIG["modelling"]["models"]

# ------------------------------------------------------------------ splits


@pytest.mark.parametrize("kind", SPLIT_KINDS)
def test_splits_are_seeded_disjoint_and_complete(clean_frame: pd.DataFrame, kind: str) -> None:
    first = make_split(kind, clean_frame, 0.2, seed=1)
    again = make_split(kind, clean_frame, 0.2, seed=1)
    other = make_split(kind, clean_frame, 0.2, seed=2)
    assert first.name == kind
    assert first.test["listing_id"].tolist() == again.test["listing_id"].tolist()
    assert first.test["listing_id"].tolist() != other.test["listing_id"].tolist()
    assert set(first.train["listing_id"]).isdisjoint(first.test["listing_id"])
    assert len(first.train) + len(first.test) == len(clean_frame)


def test_group_splits_keep_groups_on_one_side(clean_frame: pd.DataFrame) -> None:
    office = make_split("office", clean_frame, 0.2, seed=0)
    assert set(office.train["seller"]).isdisjoint(office.test["seller"])
    place = make_split("neighbourhood", clean_frame, 0.3, seed=0)
    names = ["district", "neighborhood"]
    assert place.train[names].merge(place.test[names]).empty
    # The random split does mix them, which is why it looks better than it should.
    mixed = make_split("random", clean_frame, 0.2, seed=0)
    assert set(mixed.train["seller"]) & set(mixed.test["seller"])


def test_office_folds_test_every_listing_once(clean_frame: pd.DataFrame) -> None:
    seen = []
    for train, test in office_folds(clean_frame, 3):
        sellers = clean_frame["seller"].to_numpy()
        assert set(sellers[train]).isdisjoint(sellers[test])
        seen += test.tolist()
    assert sorted(seen) == list(range(len(clean_frame)))


def test_make_split_rejects_bad_input(clean_frame: pd.DataFrame) -> None:
    for fraction in (0, 1, -0.1, 1.5):
        with pytest.raises(ValueError):
            make_split("random", clean_frame, fraction, seed=0)
    with pytest.raises(ValueError):
        make_split("time", clean_frame, 0.2, seed=0)


# ------------------------------------------------------------------ metrics


def test_regression_metrics_by_hand() -> None:
    metrics = regression_metrics([100.0, 200.0, 400.0], [110.0, 180.0, 400.0])
    assert metrics["mae"] == pytest.approx(10.0)
    assert metrics["mape"] == pytest.approx((0.1 + 0.1 + 0.0) / 3)
    assert metrics["bias_pct"] == pytest.approx((0.1 - 0.1 + 0.0) / 3)
    assert metrics["median_ape"] == pytest.approx(0.1)
    assert metrics["within_20_pct"] == 1.0
    assert metrics["r2"] == pytest.approx(1 - 500 / 46666.6667, rel=1e-4)


def test_regression_metrics_perfect_and_invalid() -> None:
    assert regression_metrics([1.0, 2.0], [1.0, 2.0])["r2"] == 1.0
    with pytest.raises(ValueError):
        regression_metrics([], [])
    with pytest.raises(ValueError):
        regression_metrics([1.0, 2.0], [1.0])


def test_bootstrap_ci_brackets_the_point_estimate_and_is_seeded() -> None:
    rng = np.random.default_rng(0)
    true = rng.uniform(100_000, 900_000, 400)
    pred = true * rng.normal(1.0, 0.1, 400)
    point = regression_metrics(true, pred)
    first = bootstrap_ci(true, pred, n_samples=300, seed=1)
    for name in ("mae", "mape", "r2"):
        low, high = first[name]
        assert low < point[name] < high
    assert first == bootstrap_ci(true, pred, n_samples=300, seed=1)
    assert first != bootstrap_ci(true, pred, n_samples=300, seed=2)


def test_bootstrap_draws_whole_groups() -> None:
    """Ten copies of each error carry no more information than one, and the interval says so."""
    rng = np.random.default_rng(0)
    true = np.repeat(rng.uniform(1e6, 9e6, 60), 10)
    pred = true * np.repeat(rng.normal(1.0, 0.2, 60), 10)
    alone = bootstrap_ci(true, pred, n_samples=400, seed=0)["mae"]
    grouped = bootstrap_ci(true, pred, np.repeat(np.arange(60), 10), n_samples=400, seed=0)["mae"]
    assert grouped[1] - grouped[0] > 2 * (alone[1] - alone[0])


def test_paired_difference_detects_the_better_model() -> None:
    rng = np.random.default_rng(0)
    true = rng.uniform(100_000, 900_000, 500)
    good = true * rng.normal(1.0, 0.05, 500)
    bad = true * rng.normal(1.0, 0.20, 500)
    diff = paired_mae_difference(true, good, bad, n_samples=300, seed=0)
    assert diff["difference"] < 0 and diff["ci_high"] < 0
    same = paired_mae_difference(true, good, good, n_samples=300, seed=0)
    assert same == {"difference": 0.0, "ci_low": 0.0, "ci_high": 0.0}


def test_residuals_by_price_band_and_group() -> None:
    true = np.array([3e6, 3.5e6, 8e6, 40e6])
    pred = np.array([3.3e6, 3.5e6, 7.2e6, 20e6])
    table = residuals_by_price_band(true, pred).set_index("price_band")
    assert table["n"].to_dict() == {"under 4M TL": 2, "6-10M TL": 1, "over 20M TL": 1}
    assert table.loc["over 20M TL", "median_ape"] == pytest.approx(0.5)
    assert table.loc["over 20M TL", "bias_pct"] == pytest.approx(-0.5)
    assert table.loc["under 4M TL", "mae"] == pytest.approx(150_000)
    groups = pd.Series(["a", "a", "b", "c"])
    by_group = residuals_by_group(groups, true, pred, min_rows=2)
    assert by_group["group"].tolist() == ["a"] and by_group["n"].tolist() == [2]


# ------------------------------------------------------------------ features


def test_features_exclude_target_derived_columns(clean_frame: pd.DataFrame) -> None:
    assert LEAKY_COLUMNS.isdisjoint(FEATURE_COLUMNS)
    assert "listing_id" not in FEATURE_COLUMNS
    assert list(feature_frame(clean_frame).columns) == FEATURE_COLUMNS


def test_group_median_falls_back_to_district_then_city() -> None:
    X = pd.DataFrame({"district": ["K"] * 6 + ["B"] * 2, "neighborhood": ["x"] * 5 + ["y"] * 3})
    model = GroupMedianRegressor(min_rows=5).fit(X, [1, 2, 3, 4, 5, 100, 50, 60])
    asked = pd.DataFrame({"district": ["K", "K", "B", "Z"], "neighborhood": ["x", "y", "y", "x"]})
    assert model.predict(asked).tolist() == [3.0, 3.5, 55.0, 4.5]


def test_available_models_follow_config() -> None:
    assert available_models({}) == ["city_median", "neighbourhood_median", "comparables_only"]
    names = available_models({"ridge": {}, "xgboost": {}})
    assert "xgboost_no_comps" in names and "lightgbm" not in names
    with pytest.raises(KeyError):
        build_model("lightgbm", {"ridge": {}}, 0)


@pytest.mark.parametrize("name", available_models(PARAMS))
def test_every_model_prices_flats_without_looking_at_the_test_prices(
    clean_frame: pd.DataFrame, name: str
) -> None:
    split = make_split("office", clean_frame, 0.2, seed=0)
    model = build_model(name, PARAMS, seed=0, n_threads=1, comparables=5)
    model.fit(feature_frame(split.train), split.train[TARGET])
    before = model.predict(feature_frame(split.test))
    after = model.predict(feature_frame(split.test.assign(price=1.0, price_per_sqm=1.0)))
    np.testing.assert_array_equal(before, after)
    assert before.shape == (len(split.test),)
    assert np.all((before > 100_000) & (before < 1e9))


def test_the_price_does_not_depend_on_the_estate_office(clean_frame: pd.DataFrame) -> None:
    model = build_model("xgboost", PARAMS, seed=0, n_threads=1, comparables=5)
    model.fit(feature_frame(clean_frame), clean_frame[TARGET])
    asked = feature_frame(clean_frame.head(20))
    np.testing.assert_array_equal(model.predict(asked), model.predict(asked.assign(seller="x")))
