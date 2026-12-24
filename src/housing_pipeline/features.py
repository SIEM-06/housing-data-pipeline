"""Feature definitions and model factories.

The prediction is defined precisely: *the price a seller would ask for a flat in March
2026, from what the listing says about it* (size, rooms, floor, age, heating, place).
Every model works on the logarithm of the price per net m² and multiplies the area back
in, so "twice as large" never has to be learned.

Neighbourhood signal comes in three leakage-safe ways:

* ``lat`` / ``long`` are the centre of the neighbourhood, not derived from any price.
* district and neighbourhood are target-encoded *inside* the scikit-learn pipeline, so
  the encoding is fitted on training rows only (and cross-fitted within them).
* ``comp_*`` summarise the most similar listings in the training rows
  (see :mod:`housing_pipeline.comps`).
"""

from __future__ import annotations

from typing import Any, Self

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    StandardScaler,
    TargetEncoder,
)

from housing_pipeline.comps import COMP_INPUTS, ComparableListings

TARGET = "price"
AREA = "net_sqm"

AREA_FEATURES = ["net_sqm", "gross_sqm"]
FLAT_FEATURES = [
    "rooms", "halls", "bathrooms", "floor", "total_floors", "building_age", "in_complex",
    "facades", "faces_south",
]  # fmt: skip
CATEGORIES = ["heating", "furnished", "usage", "credit", "deed"]
PLACES = ["district", "place"]
LOCATION_FEATURES = ["lat", "long"]

#: What a model may look at. ``seller`` only serves to leave a flat's own office out of
#: its comparables while fitting; it is never an input of the price itself.
FEATURE_COLUMNS: list[str] = [
    *AREA_FEATURES, *FLAT_FEATURES, *CATEGORIES, *LOCATION_FEATURES, "district", "neighborhood",
    "seller",
]  # fmt: skip

#: Columns derived from the target; guarded against in tests.
LEAKY_COLUMNS = frozenset({"price", "price_per_sqm"})

MODEL_LABELS: dict[str, str] = {
    "city_median": "City median per m²",
    "neighbourhood_median": "Neighbourhood median per m²",
    "comparables_only": "Average of 10 comparables",
    "ridge": "Ridge regression",
    "lightgbm": "LightGBM",
    "xgboost": "XGBoost",
    "xgboost_no_location": "XGBoost, no location (ablation)",
    "xgboost_no_comps": "XGBoost, no comparables (ablation)",
}


class PerSquareMetre(RegressorMixin, BaseEstimator):
    """Fit ``regressor`` on log(price / net m²); predict a price in lira."""

    def __init__(self, regressor: Any) -> None:
        self.regressor = regressor

    def fit(self, X: pd.DataFrame, y: Any) -> Self:
        self.regressor_ = clone(self.regressor)
        self.regressor_.fit(X, np.log(np.asarray(y, dtype=float) / X[AREA].to_numpy(float)))
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.exp(self.regressor_.predict(X)) * X[AREA].to_numpy(float)


class GroupMedianRegressor(RegressorMixin, BaseEstimator):
    """Median of the target per neighbourhood, falling back to district, then city.

    The "what would a person with a spreadsheet do" baseline.
    """

    def __init__(self, min_rows: int = 5) -> None:
        self.min_rows = min_rows

    def fit(self, X: pd.DataFrame, y: Any) -> Self:
        target = pd.Series(np.asarray(y, dtype=float), index=X.index)
        self.city_ = float(target.median())
        self.district_ = target.groupby(X["district"]).median().to_dict()
        groups = target.groupby(place_key(X))
        self.place_ = groups.median()[groups.size() >= self.min_rows].to_dict()
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        out = place_key(X).map(self.place_).astype(float)
        return out.fillna(X["district"].map(self.district_)).fillna(self.city_).to_numpy(float)


class ComparablesRegressor(RegressorMixin, BaseEstimator):
    """The price level of the most similar listings, nothing else."""

    def __init__(self, k: int = 10) -> None:
        self.k = k

    def fit(self, X: pd.DataFrame, y: Any) -> Self:
        self.comps_ = ComparableListings(self.k).fit(X, y)
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.comps_.transform(X).iloc[:, 0].to_numpy(float)


def place_key(X: pd.DataFrame) -> pd.Series:
    """District and neighbourhood together: 14 districts have a 'Cumhuriyet'."""
    return X["district"].astype("str") + " / " + X["neighborhood"].astype("str")


def _with_place(X: pd.DataFrame) -> pd.DataFrame:
    return X.assign(place=place_key(X))


def _place_encoder(seed: int) -> TargetEncoder:
    """Smoothed mean of the target per place, cross-fitted on the training rows."""
    folds = KFold(n_splits=5, shuffle=True, random_state=seed)
    return TargetEncoder(target_type="continuous", smooth="auto", cv=folds)


def _categories() -> OneHotEncoder:
    return OneHotEncoder(
        min_frequency=50, handle_unknown="infrequent_if_exist", sparse_output=False
    )


def _tree_steps(seed: int, k: int, *, with_location: bool = True, with_comps: bool = True) -> Any:
    numeric = [*AREA_FEATURES, *FLAT_FEATURES]
    if with_location:
        numeric += LOCATION_FEATURES
    steps: list[tuple[str, Any, list[str]]] = [
        ("num", "passthrough", numeric),
        ("cat", _categories(), CATEGORIES),
    ]
    if with_location:
        steps.append(("place", _place_encoder(seed), PLACES))
        if with_comps:
            steps.append(("comps", ComparableListings(k), COMP_INPUTS))
    return _finish(steps)


def _linear_steps(seed: int, k: int) -> Any:
    def scaled(*first: Any) -> Pipeline:
        return make_pipeline(*first, SimpleImputer(strategy="median"), StandardScaler())

    log = FunctionTransformer(np.log, feature_names_out="one-to-one")
    return _finish(
        [
            ("area", scaled(log), AREA_FEATURES),
            ("num", scaled(), [*FLAT_FEATURES, *LOCATION_FEATURES]),
            ("cat", _categories(), CATEGORIES),
            ("place", make_pipeline(_place_encoder(seed), StandardScaler()), PLACES),
            ("comps", scaled(ComparableListings(k)), COMP_INPUTS),
        ]
    )


def _finish(steps: list[tuple[str, Any, list[str]]]) -> ColumnTransformer:
    transformer = ColumnTransformer(steps, remainder="drop", verbose_feature_names_out=False)
    return transformer.set_output(transform="pandas")


def _boosted(name: str, params: dict[str, dict[str, Any]], seed: int, n_threads: int) -> Any:
    if name == "lightgbm":
        from lightgbm import LGBMRegressor

        return LGBMRegressor(
            **params["lightgbm"], random_state=seed, n_jobs=n_threads, verbose=-1,
            deterministic=True, force_row_wise=True,
        )  # fmt: skip
    from xgboost import XGBRegressor

    return XGBRegressor(
        **params["xgboost"], random_state=seed, n_jobs=n_threads, tree_method="hist"
    )


def available_models(model_params: dict[str, dict[str, Any]]) -> list[str]:
    """Model names in evaluation order; learned models only if configured."""
    names = ["city_median", "neighbourhood_median", "comparables_only"]
    names += [name for name in ("ridge", "lightgbm", "xgboost") if name in model_params]
    if "xgboost" in model_params:
        names += ["xgboost_no_location", "xgboost_no_comps"]
    return names


def build_model(
    name: str,
    model_params: dict[str, dict[str, Any]],
    seed: int,
    *,
    n_threads: int = 2,
    comparables: int = 10,
) -> PerSquareMetre:
    """Return an unfitted estimator that maps the clean feature frame to lira."""
    if name == "city_median":
        return PerSquareMetre(DummyRegressor(strategy="median"))
    if name == "neighbourhood_median":
        return PerSquareMetre(GroupMedianRegressor())
    if name == "comparables_only":
        return PerSquareMetre(ComparablesRegressor(comparables))
    if name not in available_models(model_params):
        raise KeyError(f"Unknown model: {name}")
    if name == "ridge":
        prep, model = _linear_steps(seed, comparables), Ridge(**model_params["ridge"])
    else:
        prep = _tree_steps(
            seed,
            comparables,
            with_location=name != "xgboost_no_location",
            with_comps=name != "xgboost_no_comps",
        )
        model = _boosted(name.split("_")[0], model_params, seed, n_threads)
    place = FunctionTransformer(_with_place)
    return PerSquareMetre(Pipeline([("place", place), ("prep", prep), ("model", model)]))


def feature_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Select the model inputs, refusing anything derived from the target."""
    leaked = LEAKY_COLUMNS.intersection(FEATURE_COLUMNS)
    if leaked:  # pragma: no cover - guards future edits of FEATURE_COLUMNS
        raise AssertionError(f"Target-derived columns in features: {sorted(leaked)}")
    return frame.loc[:, FEATURE_COLUMNS]
