"""Comparable listings ("comps"): the most similar flats on the market nearby.

An appraiser prices a flat from similar flats around it. This transformer does the same
inside the scikit-learn pipeline, so it only ever knows the listings a model was trained
on. While fitting, a flat never sees listings of its own estate office: an office posts
several flats of the same building at nearly the same price, and learning to copy those
would look good in training and fail on a flat from an office the model has not met.

Distance mixes place with the things that make flats comparable. The scales say how much
difference counts as "one unit": 0.8 km, 25% net area, two rooms, ...
Coordinates are neighbourhood centres, so within one neighbourhood only the flats differ.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.base import BaseEstimator, TransformerMixin

COMP_FEATURES = ["comp_log_price_per_sqm", "comp_spread", "comp_distance"]
KM_PER_DEGREE = (111.0, 84.0)  # latitude, longitude at 41 degrees north
_SOFTENING = 0.05  # keeps an identical flat from taking all of the weight
_SEARCHED = 80  # candidates looked at before leaving out the flat's own office

COMP_INPUTS = [
    "seller", "lat", "long", "net_sqm", "rooms", "building_age", "in_complex", "total_floors",
]  # fmt: skip


def _coordinates(frame: pd.DataFrame) -> np.ndarray:
    """Position of each flat in the space where distance means 'how comparable'."""
    return np.column_stack(
        [
            frame["lat"].to_numpy(float) * KM_PER_DEGREE[0] * 1.2,
            frame["long"].to_numpy(float) * KM_PER_DEGREE[1] * 1.2,
            np.log(frame["net_sqm"].to_numpy(float)) / 0.25,
            frame["rooms"].to_numpy(float) / 2,
            np.sqrt(frame["building_age"].to_numpy(float)) / 1.2,
            frame["in_complex"].to_numpy(float) * 0.8,
            np.log(frame["total_floors"].fillna(5).to_numpy(float)) / 0.8,
        ]
    )


class ComparableListings(TransformerMixin, BaseEstimator):
    """Price level, spread and distance of the ``k`` most similar listings."""

    def __init__(self, k: int = 10) -> None:
        self.k = k

    def fit(self, X: pd.DataFrame, y: Any) -> ComparableListings:
        """``y`` is the log price per m² of each listing in ``X``."""
        self.tree_ = cKDTree(_coordinates(X))
        self.level_ = np.asarray(y, dtype=float)
        self.seller_ = X["seller"].astype("str").to_numpy(dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def nearest(
        self, X: pd.DataFrame, *, skip_own_seller: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(row numbers, distances, usable) of the candidates, closest first."""
        found = min(_SEARCHED, len(self.level_))
        distance, rows = self.tree_.query(_coordinates(X), k=found)
        usable = np.ones(rows.shape, dtype=bool)
        if skip_own_seller:
            usable = self.seller_[rows] != X["seller"].astype("str").to_numpy(object)[:, None]
        return rows, distance, usable

    def _features(self, X: pd.DataFrame, *, skip_own_seller: bool) -> pd.DataFrame:
        rows, distance, usable = self.nearest(X, skip_own_seller=skip_own_seller)
        usable = usable & (np.cumsum(usable, axis=1) <= self.k)
        weight = np.where(usable, 1 / (_SOFTENING + distance**2), 0.0)
        total = weight.sum(axis=1)
        total[total == 0] = np.nan  # every candidate was from the flat's own office
        weight = weight / total[:, None]
        level = self.level_[rows]
        mean = (weight * level).sum(axis=1)
        spread = np.sqrt((weight * (level - mean[:, None]) ** 2).sum(axis=1))
        values = np.column_stack([mean, spread, (weight * distance).sum(axis=1)])
        return pd.DataFrame(values, columns=COMP_FEATURES, index=X.index)

    def fit_transform(self, X: pd.DataFrame, y: Any = None, **_: Any) -> pd.DataFrame:
        return self.fit(X, y)._features(X, skip_own_seller=True)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self._features(X, skip_own_seller=False)

    def get_feature_names_out(self, _input: Any = None) -> np.ndarray:
        return np.array(COMP_FEATURES, dtype=object)
