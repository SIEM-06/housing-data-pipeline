"""Prediction service used by the API: request schema, model bundle, inference."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, Literal, Self

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from housing_pipeline import geo
from housing_pipeline.comps import COMP_INPUTS, KM_PER_DEGREE, ComparableListings
from housing_pipeline.features import FEATURE_COLUMNS
from housing_pipeline.intervals import PriceInterval
from housing_pipeline.modelling import range_inputs

FEW_LISTINGS = 5
SHOWN = 5

Heating = Literal[
    "Combi Boiler", "Central (Metered)", "Central", "Underfloor Heating", "Air Conditioning",
    "Gas Stove", "Stove", "Floor Radiator", "Fan Coil Unit", "VRV", "No Heating",
]  # fmt: skip
Deed = Literal[
    "Condominium Title", "Construction Easement", "Land Title", "Shared Title", "No Title Deed",
    "Foreign Owner",
]  # fmt: skip


class UnknownDistrictError(ValueError):
    """The district is not one of Istanbul's districts in the training data."""


class FlatFeatures(BaseModel):
    """One flat to price. The defaults are what most listings say."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "district": "Kadıköy", "neighborhood": "Göztepe", "net_sqm": 95,
                "gross_sqm": 115, "rooms": 2, "halls": 1, "bathrooms": 1, "floor": 3,
                "total_floors": 8, "building_age": 5,
            }
        },
    )  # fmt: skip

    district: str = Field(min_length=2, max_length=40, description="İlçe, for example Kadıköy")
    neighborhood: str = Field(min_length=2, max_length=60, description="Mahalle")
    net_sqm: float = Field(ge=20, le=600, description="Net area, m²")
    gross_sqm: float | None = Field(
        default=None, ge=20, le=1000, description="Gross area, m²; defaults to 1.18 x net"
    )
    rooms: int = Field(ge=1, le=12, description="The 2 in '2+1'")
    halls: int = Field(default=1, ge=0, le=4, description="The 1 in '2+1'")
    bathrooms: int = Field(default=1, ge=1, le=10)
    floor: int | None = Field(default=None, ge=-3, le=70, description="0 is the ground floor")
    total_floors: int | None = Field(default=None, ge=1, le=70)
    building_age: int = Field(ge=0, le=150, description="Years")
    in_complex: bool = Field(default=False, description="In a gated complex (site)")
    facades: int | None = Field(default=None, ge=1, le=4, description="Sides with windows")
    faces_south: bool | None = None
    heating: Heating = "Combi Boiler"
    furnished: bool = False
    usage: Literal["Vacant", "Tenant-occupied", "Owner-occupied"] = "Vacant"
    credit_eligible: bool = Field(default=True, description="A bank would give a mortgage")
    deed: Deed = "Condominium Title"

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.gross_sqm is not None and self.gross_sqm < self.net_sqm:
            raise ValueError("gross_sqm cannot be smaller than net_sqm")
        if self.floor is not None and self.total_floors and self.floor > self.total_floors:
            raise ValueError("floor cannot be above total_floors")
        return self


class Comparable(BaseModel):
    """A similar flat that was on the market."""

    district: str
    neighborhood: str
    price: float
    price_per_sqm: float
    net_sqm: float
    layout: str
    floor: int | None
    building_age: int
    lat: float
    long: float
    distance_km: float = Field(description="Between the centres of the two neighbourhoods")


class Prediction(BaseModel):
    """What the API returns for one flat."""

    predicted_price: float = Field(description="Estimated asking price, TL, March 2026")
    price_range_low: float
    price_range_high: float
    price_per_sqm: float
    range_note: str
    place: str = Field(description="The district and neighbourhood that were priced")
    neighbourhood_median_per_sqm: float | None
    comparables: list[Comparable] = Field(description="Similar listings the estimate leans on")
    model_version: str
    warnings: list[str] = Field(default_factory=list)


@dataclass
class PredictionService:
    """A fitted model plus the metadata written next to it by the train stage."""

    model: Any
    interval: PriceInterval
    comps: ComparableListings
    listings: pd.DataFrame
    neighbourhoods: list[dict[str, Any]]
    metadata: dict[str, Any]

    @classmethod
    def load(cls, path: Path) -> PredictionService:
        """Load the bundle written by ``housing-pipeline run --stage train``.

        The file is a joblib pickle: only load bundles this pipeline produced.
        """
        return cls(**joblib.load(path))

    @property
    def version(self) -> str:
        return str(self.metadata["model_version"])

    @cached_property
    def _places(self) -> dict[tuple[str, str], dict[str, Any]]:
        """Every known place by spelling-proof key; places with listings win."""
        borders = geo.centres()[["district", "neighborhood", "lat", "long"]]
        empty = borders.assign(listings=0, median_per_sqm=None).to_dict(orient="records")
        return {
            (geo.name_key(p["district"]), geo.name_key(p["neighborhood"])): p
            for p in [*empty, *self.neighbourhoods]
        }

    @cached_property
    def _districts(self) -> dict[str, str]:
        return {key[0]: place["district"] for key, place in self._places.items()}

    @cached_property
    def map(self) -> dict[str, Any]:
        """GeoJSON of the neighbourhoods with their price level, plus those without a border."""
        features = []
        drawn = set()
        for feature in geo.boundaries()["features"]:
            names = feature["properties"]
            key = (geo.name_key(names["district"]), geo.name_key(names["neighborhood"]))
            place = self._places[key]
            drawn.add(key)
            properties = {
                name: place[name]
                for name in ("district", "neighborhood", "listings", "median_per_sqm")
            }
            features.append(feature | {"properties": properties})
        others = [
            {name: p[name] for name in ("district", "neighborhood", "listings", "median_per_sqm")}
            for key, p in self._places.items() if key not in drawn
        ]  # fmt: skip
        return {
            "type": "FeatureCollection",
            "attribution": "Borders © OpenStreetMap contributors, ODbL",
            "features": features,
            "without_border": others,
        }

    def find_place(self, district: str, neighborhood: str) -> tuple[dict[str, Any], str | None]:
        """(place, warning). Unknown neighbourhoods fall back to the district."""
        key = geo.name_key(district)
        if key not in self._districts:
            known = ", ".join(sorted(self._districts.values()))
            raise UnknownDistrictError(f"unknown district '{district}'; known: {known}")
        name = self._districts[key]
        place = self._places.get((key, geo.name_key(neighborhood)))
        if place is None:
            row = pd.DataFrame([{"district": name, "neighborhood": neighborhood}])
            where = geo.locate(row).iloc[0]
            place = {
                "district": name, "neighborhood": neighborhood, "listings": 0,
                "median_per_sqm": None, "lat": float(where["lat"]), "long": float(where["long"]),
            }  # fmt: skip
            return place, (
                f"'{neighborhood}' is not a known neighbourhood of {name}; "
                "priced at the centre of the district"
            )
        if place["listings"] < FEW_LISTINGS:
            return place, (
                f"only {place['listings']} listings were seen in {place['neighborhood']}; "
                "the estimate leans on its surroundings"
            )
        return place, None

    def to_frame(self, flat: FlatFeatures, place: dict[str, Any]) -> pd.DataFrame:
        """Turn a validated request into the single-row frame the model expects."""
        row = {
            "seller": "",
            **{name: place[name] for name in ("district", "neighborhood", "lat", "long")},
            "net_sqm": flat.net_sqm,
            "gross_sqm": flat.gross_sqm or round(1.18 * flat.net_sqm),
            "rooms": flat.rooms,
            "halls": flat.halls,
            "bathrooms": flat.bathrooms,
            "floor": np.nan if flat.floor is None else flat.floor,
            "total_floors": flat.total_floors or np.nan,
            "building_age": flat.building_age,
            "in_complex": int(flat.in_complex),
            "facades": flat.facades or np.nan,
            "faces_south": np.nan if flat.faces_south is None else float(flat.faces_south),
            "heating": flat.heating,
            "furnished": "Furnished" if flat.furnished else "Unfurnished",
            "usage": flat.usage,
            "credit": "Eligible" if flat.credit_eligible else "Not Eligible",
            "deed": flat.deed,
        }
        return pd.DataFrame([row]).loc[:, FEATURE_COLUMNS]

    def similar(self, frame: pd.DataFrame) -> list[Comparable]:
        """The closest listings, at most one per estate office, for showing to a person."""
        rows = self.comps.nearest(frame[COMP_INPUTS])[0][0]
        _, first = np.unique(self.comps.seller_[rows], return_index=True)
        shown = self.listings.iloc[rows[np.sort(first)[:SHOWN]]]
        here = frame.iloc[0]
        return [
            Comparable(
                **{
                    name: getattr(row, name)
                    for name in ("district", "neighborhood", "price", "net_sqm", "layout")
                },
                price_per_sqm=round(row.price / row.net_sqm),
                floor=None if pd.isna(row.floor) else int(row.floor),
                building_age=int(row.building_age),
                lat=row.lat,
                long=row.long,
                distance_km=round(
                    float(
                        np.hypot(
                            (row.lat - here["lat"]) * KM_PER_DEGREE[0],
                            (row.long - here["long"]) * KM_PER_DEGREE[1],
                        )
                    ),
                    1,
                ),
            )
            for row in shown.itertuples()
        ]

    def predict(self, flat: FlatFeatures) -> Prediction:
        place, warning = self.find_place(flat.district, flat.neighborhood)
        frame = self.to_frame(flat, place)
        estimate = self.model.predict(frame)
        low, high = self.interval.predict(range_inputs(frame, self.comps), estimate)
        price = float(estimate[0])
        measured = self.metadata["interval"]
        return Prediction(
            predicted_price=round(price, -4),
            price_range_low=round(float(low[0]), -4),
            price_range_high=round(float(high[0]), -4),
            price_per_sqm=round(price / flat.net_sqm, -2),
            range_note=(
                f"built to contain {measured['level']:.0%} of asking prices; on listings of "
                f"estate offices it had not seen it contained {measured['test_coverage']:.0%}. "
                "Not a guarantee"
            ),
            place=f"{place['neighborhood']}, {place['district']}",
            neighbourhood_median_per_sqm=place["median_per_sqm"],
            comparables=self.similar(frame),
            model_version=self.version,
            warnings=[warning] if warning else [],
        )
