"""Comparable sales ("comps"): the nearest similar houses that had already sold.

An appraiser prices a house from recent sales of similar homes nearby. This module
does the same, and is strict about time: the comparables of a house only include
sales recorded at least one day *before* it. That holds for training rows, test rows
and API requests alike, so the features carry news about the market into the model
without ever looking ahead.

Distance mixes location with the things that make houses comparable. The scales say
how much difference counts as "one unit": 1 km, 25% living area, one building grade,
25 years of age, 80% lot area.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

COMP_FEATURES = [
    "comp_price_per_sqm", "comp_estimate", "comp_distance", "comp_spread", "comp_days_ago",
]  # fmt: skip
KM_PER_DEGREE = (111.0, 75.6)  # latitude, longitude at 47.5 degrees north
MIN_HISTORY = 30  # with fewer earlier sales there is no meaningful comparison
_SOFTENING = 0.05  # keeps an identical neighbour from taking all of the weight

INDEX_COLUMNS = [
    "sale_date", "price", "sqm_living", "sqm_lot", "bedrooms", "bathrooms", "grade",
    "yr_built", "zipcode", "lat", "long",
]  # fmt: skip


def _coordinates(frame: pd.DataFrame) -> np.ndarray:
    """Position of each house in the space where distance means 'how comparable'."""
    return np.column_stack(
        [
            frame["lat"].to_numpy(float) * KM_PER_DEGREE[0],
            frame["long"].to_numpy(float) * KM_PER_DEGREE[1],
            np.log(frame["sqm_living"].to_numpy(float)) / 0.25,
            frame["grade"].to_numpy(float),
            frame["yr_built"].to_numpy(float) / 25.0,
            np.log(frame["sqm_lot"].to_numpy(float)) / 0.8,
        ]
    )


@dataclass
class ComparableSales:
    """Every known sale, sorted by date, ready to be searched."""

    sales: pd.DataFrame
    k: int = 10

    def __post_init__(self) -> None:
        self.sales = (
            self.sales.loc[:, INDEX_COLUMNS]
            .sort_values("sale_date", kind="stable")
            .reset_index(drop=True)
        )
        self._xyz = _coordinates(self.sales)
        self._dates = self.sales["sale_date"].to_numpy()
        self._log_ppsqm = np.log((self.sales["price"] / self.sales["sqm_living"]).to_numpy(float))

    def _nearest(self, points: np.ndarray, known: int) -> tuple[np.ndarray, np.ndarray]:
        """Indices and distances of the k nearest among the first ``known`` sales."""
        history = self._xyz[:known]
        # Squared distances through the dot product; blocks of one day keep this small.
        squared = (
            (points**2).sum(1)[:, None] + (history**2).sum(1)[None, :] - 2 * points @ history.T
        )
        nearest = np.argpartition(squared, self.k - 1, axis=1)[:, : self.k]
        exact = ((history[nearest] - points[:, None, :]) ** 2).sum(2)
        order = np.argsort(exact, axis=1, kind="stable")
        return np.take_along_axis(nearest, order, 1), np.take_along_axis(exact, order, 1)

    def features(self, houses: pd.DataFrame) -> pd.DataFrame:
        """Comparable-sale features for each house, as of the day before its ``sale_date``.

        Rows with fewer than ``MIN_HISTORY`` earlier sales get missing values.
        """
        out = np.full((len(houses), len(COMP_FEATURES)), np.nan)
        points = _coordinates(houses)
        log_area = np.log(houses["sqm_living"].to_numpy(float))
        dates = houses["sale_date"].to_numpy()
        for date in np.unique(dates):
            rows = np.flatnonzero(dates == date)
            known = int(np.searchsorted(self._dates, date, side="left"))
            if known < max(MIN_HISTORY, self.k):
                continue
            nearest, squared = self._nearest(points[rows], known)
            weight = 1 / (_SOFTENING + squared)
            weight /= weight.sum(1, keepdims=True)
            level = self._log_ppsqm[nearest]
            mean = (weight * level).sum(1)
            days = (date - self._dates[nearest]) / np.timedelta64(1, "D")
            out[rows] = np.column_stack(
                [
                    np.exp(mean),
                    np.exp(mean + log_area[rows]),
                    np.sqrt(squared).mean(1),
                    level.std(1),
                    np.round((weight * days).sum(1), 6),
                ]
            )
        return pd.DataFrame(out, columns=COMP_FEATURES, index=houses.index)

    def lookup(self, house: pd.DataFrame, limit: int = 5) -> list[dict[str, Any]]:
        """The closest comparables of one house, for showing to a person."""
        known = int(np.searchsorted(self._dates, house["sale_date"].to_numpy()[0], side="left"))
        if known < self.k:
            return []
        points = _coordinates(house)
        nearest, _ = self._nearest(points, known)
        found = self.sales.iloc[nearest[0][:limit]]
        km = np.hypot(*(self._xyz[nearest[0][:limit], :2] - points[0, :2]).T)
        return [
            {
                "sale_date": row.sale_date.date().isoformat(),
                "price": float(row.price),
                "sqm_living": round(float(row.sqm_living), 1),
                "price_per_sqm": round(float(row.price / row.sqm_living)),
                "bedrooms": int(row.bedrooms),
                "bathrooms": float(row.bathrooms),
                "grade": int(row.grade),
                "yr_built": int(row.yr_built),
                "zipcode": str(row.zipcode),
                "lat": float(row.lat),
                "long": float(row.long),
                "distance_km": round(float(distance), 2),
            }
            for row, distance in zip(found.itertuples(), km, strict=True)
        ]
