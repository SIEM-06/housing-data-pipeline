"""Feature definitions and model factories.

The prediction is defined precisely: *the sale price of a house on the day it
sells, from facts known before the sale* (size, rooms, quality scores, age,
location). ``price_per_sqm`` and ``is_price_outlier`` are derived from the price
and must never be features.

Neighbourhood signal comes in three leakage-safe ways:

* ``lat`` / ``long`` are plain attributes of the house.
* ``zipcode`` is target-encoded *inside* the scikit-learn pipeline, so the
  encoding is fitted on training rows only (and cross-fitted within them); test
  rows never contribute to their own feature.
* ``comp_*`` summarise the most similar houses sold nearby *before* this one
  (see :mod:`housing_pipeline.comps`).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, VotingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler, TargetEncoder

from housing_pipeline.comps import COMP_FEATURES

TARGET = "price"

AREA_FEATURES = ["sqm_living", "sqm_lot", "sqm_above", "sqm_basement", "sqm_living15", "sqm_lot15"]
HOUSE_FEATURES = [
    "bedrooms", "bathrooms", "floors", "waterfront", "view", "condition", "grade",
    "yr_built", "was_renovated", "house_age",
]  # fmt: skip
LOCATION_FEATURES = ["lat", "long"]
ZIPCODE = "zipcode"

FEATURE_COLUMNS: list[str] = [
    *AREA_FEATURES, *HOUSE_FEATURES, *LOCATION_FEATURES, *COMP_FEATURES, ZIPCODE,
]  # fmt: skip
NO_LOCATION_COLUMNS: list[str] = [*AREA_FEATURES, *HOUSE_FEATURES]

#: Columns derived from the target; guarded against in tests.
LEAKY_COLUMNS = frozenset({"price", "price_per_sqm", "is_price_outlier"})

MODEL_LABELS: dict[str, str] = {
    "mean_baseline": "Mean baseline",
    "zipcode_median_baseline": "Zipcode median baseline",
    "ridge": "Ridge regression",
    "hist_gradient_boosting": "HistGradientBoosting",
    "hist_gradient_boosting_no_location": "HistGradientBoosting, no location (ablation)",
    "lightgbm": "LightGBM",
    "xgboost": "XGBoost",
    "blend_no_comps": "LightGBM + XGBoost, no comparable sales (ablation)",
    "blend": "LightGBM + XGBoost",
}


class GroupMedianRegressor(RegressorMixin, BaseEstimator):
    """Predict the training median of the target within a group (here: zipcode).

    The "what would a person with a spreadsheet do" baseline. Unseen groups fall
    back to the global training median.
    """

    def __init__(self, group_column: str = ZIPCODE) -> None:
        self.group_column = group_column

    def fit(self, X: pd.DataFrame, y: Any) -> GroupMedianRegressor:
        target = pd.Series(np.asarray(y, dtype=float), index=X.index)
        self.global_median_ = float(target.median())
        self.group_medians_ = target.groupby(X[self.group_column]).median().to_dict()
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        mapped = X[self.group_column].map(self.group_medians_)
        return mapped.fillna(self.global_median_).to_numpy(dtype=float)


def _zipcode_encoder(seed: int) -> TargetEncoder:
    """Smoothed mean of the (log) target per zipcode, cross-fitted on the training rows."""
    folds = KFold(n_splits=5, shuffle=True, random_state=seed)
    return TargetEncoder(target_type="continuous", smooth="auto", cv=folds)


def _tree_preprocessor(
    seed: int, *, with_location: bool = True, with_comps: bool = True
) -> ColumnTransformer:
    numeric = [*AREA_FEATURES, *HOUSE_FEATURES]
    if with_location:
        numeric += LOCATION_FEATURES
        numeric += COMP_FEATURES if with_comps else []
    steps: list[tuple[str, Any, list[str]]] = [("num", "passthrough", numeric)]
    if with_location:
        steps.append(("zip", _zipcode_encoder(seed), [ZIPCODE]))
    transformer = ColumnTransformer(steps, remainder="drop", verbose_feature_names_out=False)
    return transformer.set_output(transform="pandas")


def _linear_preprocessor(seed: int) -> ColumnTransformer:
    log_area = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
        ]
    )
    transformer = ColumnTransformer(
        [
            ("area", log_area, [*AREA_FEATURES, *COMP_FEATURES]),
            ("num", StandardScaler(), [*HOUSE_FEATURES, *LOCATION_FEATURES]),
            (
                "zip",
                Pipeline([("te", _zipcode_encoder(seed)), ("scale", StandardScaler())]),
                [ZIPCODE],
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return transformer.set_output(transform="pandas")


def _log_target(regressor: Any) -> TransformedTargetRegressor:
    """Fit on log(price), predict in dollars."""
    return TransformedTargetRegressor(regressor=regressor, func=np.log, inverse_func=np.exp)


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
    """Model names in evaluation order; boosted libraries only if configured."""
    names = ["mean_baseline", "zipcode_median_baseline"]
    if "ridge" in model_params:
        names.append("ridge")
    if "hist_gradient_boosting" in model_params:
        names += ["hist_gradient_boosting_no_location", "hist_gradient_boosting"]
    boosted = [name for name in ("lightgbm", "xgboost") if name in model_params]
    names += boosted
    if len(boosted) == 2:
        names += ["blend_no_comps", "blend"]
    return names


def build_model(
    name: str, model_params: dict[str, dict[str, Any]], seed: int, *, n_threads: int = 2
) -> Any:
    """Return an unfitted estimator that maps the clean feature frame to dollars."""
    if name == "mean_baseline":
        return _log_target(DummyRegressor(strategy="mean"))
    if name == "zipcode_median_baseline":
        return _log_target(GroupMedianRegressor())
    if name == "ridge":
        ridge = Ridge(**model_params["ridge"])
        return _log_target(Pipeline([("prep", _linear_preprocessor(seed)), ("model", ridge)]))
    if name in {"hist_gradient_boosting", "hist_gradient_boosting_no_location"}:
        hgb = HistGradientBoostingRegressor(
            **model_params["hist_gradient_boosting"], early_stopping=False, random_state=seed
        )
        prep = _tree_preprocessor(seed, with_location=name == "hist_gradient_boosting")
        return _log_target(Pipeline([("prep", prep), ("model", hgb)]))
    if name in {"lightgbm", "xgboost"}:
        prep = _tree_preprocessor(seed)
        regressor = _boosted(name, model_params, seed, n_threads)
        return _log_target(Pipeline([("prep", prep), ("model", regressor)]))
    if name in {"blend", "blend_no_comps"}:
        # The mean of both log-price predictions; their errors partly cancel.
        prep = _tree_preprocessor(seed, with_comps=name == "blend")
        members = [
            (member, _boosted(member, model_params, seed, n_threads))
            for member in ("lightgbm", "xgboost")
        ]
        return _log_target(Pipeline([("prep", prep), ("model", VotingRegressor(members))]))
    raise KeyError(f"Unknown model: {name}")


def feature_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Select the model inputs, refusing anything derived from the target."""
    leaked = LEAKY_COLUMNS.intersection(FEATURE_COLUMNS)
    if leaked:  # pragma: no cover - guards future edits of FEATURE_COLUMNS
        raise AssertionError(f"Target-derived columns in features: {sorted(leaked)}")
    return frame.loc[:, FEATURE_COLUMNS]
