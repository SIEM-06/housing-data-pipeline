"""Splits, metrics and feature building blocks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from housing_pipeline.evaluation import (
    bootstrap_ci,
    paired_mae_difference,
    regression_metrics,
    residuals_by_price_band,
)
from housing_pipeline.features import (
    FEATURE_COLUMNS,
    LEAKY_COLUMNS,
    NO_LOCATION_COLUMNS,
    GroupMedianRegressor,
    available_models,
    build_model,
    feature_frame,
)
from housing_pipeline.splits import make_split, random_split, time_split

# ------------------------------------------------------------------ splits


def _dated(n: int = 100) -> pd.DataFrame:
    dates = pd.date_range("2014-05-01", periods=n // 2, freq="D").repeat(2)
    return pd.DataFrame({"sale_date": dates, "x": range(n)}).sample(frac=1, random_state=0)


def test_time_split_has_no_overlap_in_time() -> None:
    split = time_split(_dated(), 0.2)
    assert split.train["sale_date"].max() < split.test["sale_date"].min()
    assert len(split.train) + len(split.test) == 100
    assert 18 <= len(split.test) <= 22
    assert set(split.train["x"]).isdisjoint(split.test["x"])


def test_time_split_never_splits_a_day() -> None:
    split = time_split(_dated(), 0.25)
    assert set(split.train["sale_date"]).isdisjoint(set(split.test["sale_date"]))


def test_random_split_is_seeded_and_disjoint() -> None:
    frame = _dated()
    first = random_split(frame, 0.2, seed=1)
    again = random_split(frame, 0.2, seed=1)
    other = random_split(frame, 0.2, seed=2)
    assert first.test["x"].tolist() == again.test["x"].tolist()
    assert first.test["x"].tolist() != other.test["x"].tolist()
    assert len(first.test) == 20
    assert set(first.train["x"]).isdisjoint(first.test["x"])
    # Unlike the time split, a random test set reaches back into the training period.
    assert first.test["sale_date"].min() < first.train["sale_date"].max()


@pytest.mark.parametrize("fraction", [0, 1, -0.1, 1.5])
def test_splits_reject_bad_fractions(fraction: float) -> None:
    with pytest.raises(ValueError):
        time_split(_dated(), fraction)
    with pytest.raises(ValueError):
        random_split(_dated(), fraction, seed=0)


def test_make_split_dispatch() -> None:
    assert make_split("time", _dated(), 0.2, seed=0).name == "time"
    assert make_split("random", _dated(), 0.2, seed=0).name == "random"
    with pytest.raises(ValueError):
        make_split("stratified", _dated(), 0.2, seed=0)


# ------------------------------------------------------------------ metrics


def test_regression_metrics_by_hand() -> None:
    metrics = regression_metrics([100.0, 200.0, 400.0], [110.0, 180.0, 400.0])
    assert metrics["mae"] == pytest.approx(10.0)
    assert metrics["mape"] == pytest.approx((0.1 + 0.1 + 0.0) / 3)
    assert metrics["bias_pct"] == pytest.approx((0.1 - 0.1 + 0.0) / 3)
    assert metrics["median_ae"] == pytest.approx(10.0)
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


def test_paired_difference_detects_the_better_model() -> None:
    rng = np.random.default_rng(0)
    true = rng.uniform(100_000, 900_000, 500)
    good = true * rng.normal(1.0, 0.05, 500)
    bad = true * rng.normal(1.0, 0.20, 500)
    diff = paired_mae_difference(true, good, bad, n_samples=300, seed=0)
    assert diff["difference"] < 0 and diff["ci_high"] < 0
    same = paired_mae_difference(true, good, good, n_samples=300, seed=0)
    assert same == {"difference": 0.0, "ci_low": 0.0, "ci_high": 0.0}


def test_residuals_by_price_band() -> None:
    true = np.array([200_000.0, 250_000.0, 500_000.0, 2_000_000.0])
    pred = np.array([220_000.0, 250_000.0, 450_000.0, 1_000_000.0])
    table = residuals_by_price_band(true, pred).set_index("price_band")
    assert table["n"].to_dict() == {"under $300k": 2, "$450k-$650k": 1, "over $1M": 1}
    assert table.loc["over $1M", "mape"] == pytest.approx(0.5)
    assert table.loc["over $1M", "bias_pct"] == pytest.approx(-0.5)
    assert table.loc["under $300k", "mae"] == pytest.approx(10_000)


# ------------------------------------------------------------------ features


def test_features_exclude_target_derived_columns(features_frame: pd.DataFrame) -> None:
    assert LEAKY_COLUMNS.isdisjoint(FEATURE_COLUMNS)
    assert set(NO_LOCATION_COLUMNS).isdisjoint({"lat", "long", "zipcode"})
    assert "sale_date" not in FEATURE_COLUMNS and "house_id" not in FEATURE_COLUMNS
    assert list(feature_frame(features_frame).columns) == FEATURE_COLUMNS


def test_group_median_regressor_with_unseen_group() -> None:
    X = pd.DataFrame({"zipcode": ["a", "a", "a", "b", "b"]})
    model = GroupMedianRegressor().fit(X, [1.0, 2.0, 9.0, 10.0, 20.0])
    predictions = model.predict(pd.DataFrame({"zipcode": ["a", "b", "never-seen"]}))
    assert predictions.tolist() == [2.0, 15.0, 9.0]


def test_available_models_follow_config() -> None:
    assert available_models({}) == ["mean_baseline", "zipcode_median_baseline"]
    names = available_models({"ridge": {}, "hist_gradient_boosting": {}, "xgboost": {}})
    assert "xgboost" in names and "lightgbm" not in names
    assert "blend" not in names  # a blend needs both boosted models
    with pytest.raises(KeyError):
        build_model("random_forest", {}, 0)


def test_zipcode_encoding_is_fitted_on_training_rows_only(features_frame: pd.DataFrame) -> None:
    """Changing test-set prices must not change a single prediction (no target leakage)."""
    split = time_split(features_frame, 0.2)
    params = {"ridge": {"alpha": 1.0}}
    model = build_model("ridge", params, seed=0)
    model.fit(feature_frame(split.train), split.train["price"])
    before = model.predict(feature_frame(split.test))

    tampered = split.test.assign(price=split.test["price"] * 100)
    after = model.predict(feature_frame(tampered))
    np.testing.assert_allclose(before, after)

    encoder = model.regressor_.named_steps["prep"].named_transformers_["zip"].named_steps["te"]
    assert set(encoder.categories_[0]) == set(split.train["zipcode"])


def test_models_predict_positive_dollars(features_frame: pd.DataFrame) -> None:
    split = time_split(features_frame, 0.2)
    params = {"hist_gradient_boosting": {"max_iter": 20}}
    for name in ("mean_baseline", "zipcode_median_baseline", "hist_gradient_boosting"):
        model = build_model(name, params, seed=0, n_threads=1)
        model.fit(feature_frame(split.train), split.train["price"])
        predictions = model.predict(feature_frame(split.test))
        assert predictions.shape == (len(split.test),)
        assert (predictions > 10_000).all()
