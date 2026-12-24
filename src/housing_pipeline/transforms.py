"""Pure, individually testable transformations for the clean layer.

Every filter takes a DataFrame and returns ``(new_frame, dropped)`` where ``dropped``
maps a human-readable reason to the number of rows removed for it. None of them mutates
its input or touches the filesystem.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from housing_pipeline import geo
from housing_pipeline.config import CleaningConfig

CLEAN_COLUMNS: tuple[str, ...] = (
    "listing_id", "seller", "district", "neighborhood", "lat", "long", "has_border", "price",
    "price_per_sqm", "net_sqm", "gross_sqm", "rooms", "halls", "layout", "bathrooms", "floor",
    "total_floors", "building_age", "in_complex", "facades", "faces_south", "heating",
    "furnished", "usage", "credit", "deed",
)  # fmt: skip

RENAMED = {
    "is_in_complex": "in_complex", "bathroom_count": "bathrooms", "heating_type": "heating",
    "usage_status": "usage", "credit_eligible": "credit", "deed_status": "deed",
}  # fmt: skip

#: Floor number for listings that only name the floor.
NAMED_FLOORS = {
    "Sub-level 2": -2, "Sub-level 1": -1, "Basement": -1, "Semi-Basement": -1,
    "Garden Floor": 0, "Ground Floor": 0, "Entrance Floor": 0, "Raised Ground": 1,
    "21 and Above": 21,
}  # fmt: skip

#: Two listings that agree on all of these describe the same flat, whoever posted them.
SAME_FLAT = [
    "district", "neighborhood", "rooms", "halls", "gross_sqm", "net_sqm", "floor",
    "total_floors", "building_age",
]  # fmt: skip

Dropped = dict[str, int]


def _drop(frame: pd.DataFrame, reasons: dict[str, pd.Series]) -> tuple[pd.DataFrame, Dropped]:
    """Remove rows matching any rule; a row that breaks two counts under the first."""
    remaining = pd.Series(True, index=frame.index)
    dropped: Dropped = {}
    for reason, mask in reasons.items():
        hit = mask & remaining
        if hit.any():
            dropped[reason] = int(hit.sum())
        remaining &= ~mask
    return frame.loc[remaining].reset_index(drop=True), dropped


def drop_impossible_sizes(
    frame: pd.DataFrame, rules: CleaningConfig
) -> tuple[pd.DataFrame, Dropped]:
    """Remove listings whose numbers cannot describe a flat."""
    net, gross = frame["net_sqm"], frame["gross_sqm"]
    return _drop(
        frame,
        {
            f"net area under {rules.min_net_sqm:g} m²": net < rules.min_net_sqm,
            f"net area over {rules.max_net_sqm:g} m²": net > rules.max_net_sqm,
            "net area larger than gross area": net > gross,
            f"net area under {rules.min_net_to_gross:.0%} of gross": (
                net < rules.min_net_to_gross * gross
            ),
            f"more than {rules.max_rooms} rooms": frame["rooms"] > rules.max_rooms,
            f"building with more than {rules.max_total_floors} floors": (
                frame["total_floors"] > rules.max_total_floors
            ),
            f"building older than {rules.max_building_age} years": (
                frame["building_age"] > rules.max_building_age
            ),
        },
    )


def drop_price_typos(frame: pd.DataFrame, *, factor: float) -> tuple[pd.DataFrame, Dropped]:
    """Remove prices with a missing or an extra digit.

    The yardstick is the median price per m² of the neighbourhood, so an expensive flat in
    an expensive neighbourhood is never touched.
    """
    per_sqm = frame["price"] / frame["net_sqm"]
    usual = per_sqm.groupby([frame["district"], frame["neighborhood"]]).transform("median")
    ratio = per_sqm / usual
    return _drop(
        frame,
        {
            f"price per m² over {factor:g}x the neighbourhood median": ratio >= factor,
            f"price per m² under 1/{factor:g} of the neighbourhood median": ratio <= 1 / factor,
        },
    )


def drop_repeated_flats(frame: pd.DataFrame) -> tuple[pd.DataFrame, Dropped]:
    """Keep one listing per flat.

    Owners give the same flat to several estate offices. Left in, one copy could be
    trained on and the other tested on.
    """
    return _drop(frame, {"same flat listed again": frame.duplicated(SAME_FLAT)})


def add_columns(frame: pd.DataFrame, rules: CleaningConfig) -> pd.DataFrame:
    """Coordinates, price per m², layout, facades; unknown values become missing."""
    out = frame.rename(columns=RENAMED)
    out["price"] = out["price"].astype(float)
    # Listing ids look like 54895-1121: the estate office, then its own running number.
    out["seller"] = out["listing_id"].str.split("-").str[0]
    out["price_per_sqm"] = out["price"] / out["net_sqm"]
    out["layout"] = out["rooms"].astype("str") + "+" + out["halls"].astype("str")
    out["floor"] = out["floor"].fillna(out["floor_category"].map(NAMED_FLOORS)).astype(float)
    out["bathrooms"] = out["bathrooms"].where(out["bathrooms"].between(1, rules.max_bathrooms))
    sides = out["orientation"]
    out["facades"] = sides.str.count(",").add(1).astype(float)
    out["faces_south"] = sides.str.contains("South").astype(float).where(sides.notna(), np.nan)
    for column in ("heating", "furnished", "usage", "credit", "deed"):
        out[column] = out[column].mask(out[column].isin(["Not Specified", "Unknown"]))
    out[["lat", "long", "has_border"]] = geo.locate(out)
    return out.loc[:, list(CLEAN_COLUMNS)]
