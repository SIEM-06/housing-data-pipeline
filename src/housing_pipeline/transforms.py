"""Pure, individually testable transformations for the clean layer.

Every function takes a DataFrame and returns ``(new_frame, dropped)`` where
``dropped`` maps a human-readable reason to the number of rows removed for it.
None of them mutates its input or touches the filesystem.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SQFT_TO_SQM = 0.09290304
AREA_COLUMNS = ("living", "lot", "above", "basement", "living15", "lot15")

CLEAN_COLUMNS: tuple[str, ...] = (
    "house_id", "sale_date", "sale_year", "sale_month", "price", "bedrooms", "bathrooms",
    "sqm_living", "sqm_lot", "sqm_above", "sqm_basement", "sqm_living15", "sqm_lot15",
    "floors", "waterfront", "view", "condition", "grade", "yr_built", "yr_renovated",
    "was_renovated", "house_age", "zipcode", "lat", "long", "price_per_sqm", "is_price_outlier",
)  # fmt: skip

Dropped = dict[str, int]


def parse_sale_date(frame: pd.DataFrame) -> tuple[pd.DataFrame, Dropped]:
    """Turn ``date`` ('20141013T000000') into ``sale_date`` and drop unparseable rows."""
    out = frame.copy()
    parsed = pd.to_datetime(out["date"], format="%Y%m%dT%H%M%S", errors="coerce")
    bad = int(parsed.isna().sum())
    out["sale_date"] = parsed.astype("datetime64[us]")
    out = out.loc[parsed.notna()].drop(columns=["date"]).reset_index(drop=True)
    return out, ({"unparseable sale date": bad} if bad else {})


def drop_exact_duplicates(frame: pd.DataFrame) -> tuple[pd.DataFrame, Dropped]:
    """Remove rows that are identical in every column."""
    out = frame.drop_duplicates().reset_index(drop=True)
    removed = len(frame) - len(out)
    return out, ({"exact duplicate row": removed} if removed else {})


def keep_one_sale_per_house(
    frame: pd.DataFrame, *, keep: str = "last"
) -> tuple[pd.DataFrame, Dropped]:
    """Keep one sale per house ``id`` (latest by default).

    The same house sold twice is real data, but leaving both rows in would let a
    random train/test split put one sale in train and its twin in test.
    """
    if keep not in {"first", "last"}:
        raise ValueError("keep must be 'first' or 'last'")
    ordered = frame.sort_values(["id", "sale_date"], kind="stable")
    out = ordered.drop_duplicates(subset="id", keep=keep).sort_index().reset_index(drop=True)
    removed = len(frame) - len(out)
    reason = f"earlier sale of a resold house (kept {keep})"
    return out, ({reason: removed} if removed else {})


def drop_invalid_rooms(
    frame: pd.DataFrame, *, min_bedrooms: int, max_bedrooms: int, min_bathrooms: float
) -> tuple[pd.DataFrame, Dropped]:
    """Drop rows whose room counts cannot describe a sold family home.

    Reasons are assigned in order, so a row with two problems is counted once.
    """
    too_few_bed = frame["bedrooms"] < min_bedrooms
    too_many_bed = frame["bedrooms"] > max_bedrooms
    too_few_bath = frame["bathrooms"] < min_bathrooms
    dropped: Dropped = {}
    remaining = pd.Series(True, index=frame.index)
    for reason, mask in (
        (f"bedrooms < {min_bedrooms}", too_few_bed),
        (f"bedrooms > {max_bedrooms}", too_many_bed),
        (f"bathrooms < {min_bathrooms:g}", too_few_bath),
    ):
        hit = mask & remaining
        if hit.any():
            dropped[reason] = int(hit.sum())
        remaining &= ~mask
    return frame.loc[remaining].reset_index(drop=True), dropped


def iqr_bounds(values: pd.Series, multiplier: float) -> tuple[float, float]:
    """Tukey fences: ``(Q1 - k*IQR, Q3 + k*IQR)``."""
    q1, q3 = values.quantile([0.25, 0.75])
    iqr = q3 - q1
    return float(q1 - multiplier * iqr), float(q3 + multiplier * iqr)


def flag_price_outliers(
    frame: pd.DataFrame, *, multiplier: float
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Add ``is_price_outlier`` using k x IQR fences on price. Rows are kept.

    A $3M waterfront house is unusual, not wrong. Deleting it would make the model
    look better than it is, so the rule only labels rows and the label is used in
    reporting.
    """
    low, high = iqr_bounds(frame["price"], multiplier)
    out = frame.copy()
    out["is_price_outlier"] = (out["price"] < low) | (out["price"] > high)
    info = {"lower_fence": low, "upper_fence": high, "flagged": int(out["is_price_outlier"].sum())}
    return out, info


def add_derived_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Metric areas, price per m2, calendar parts, age and renovation flag."""
    out = frame.copy()
    for name in AREA_COLUMNS:
        out[f"sqm_{name}"] = (out[f"sqft_{name}"] * SQFT_TO_SQM).astype(float)
    out = out.drop(columns=[f"sqft_{name}" for name in AREA_COLUMNS])
    out["price_per_sqm"] = out["price"] / out["sqm_living"]
    out["sale_year"] = out["sale_date"].dt.year.astype("int64")
    out["sale_month"] = out["sale_date"].dt.month.astype("int64")
    # A handful of homes were sold off-plan the year before completion: age 0, not -1.
    out["house_age"] = np.maximum(out["sale_year"] - out["yr_built"], 0).astype("int64")
    out["was_renovated"] = (out["yr_renovated"] > 0).astype("int64")
    return out.rename(columns={"id": "house_id"})


def order_clean_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Fix the column order of the clean layer and sort rows deterministically."""
    ordered = frame.loc[:, list(CLEAN_COLUMNS)]
    return ordered.sort_values(["sale_date", "house_id"], kind="stable").reset_index(drop=True)
