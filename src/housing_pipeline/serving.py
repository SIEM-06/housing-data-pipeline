"""Prediction service used by the API: request schema, model bundle, inference."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

import joblib
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from housing_pipeline.comps import COMP_FEATURES, ComparableSales
from housing_pipeline.features import FEATURE_COLUMNS
from housing_pipeline.intervals import PriceInterval
from housing_pipeline.schemas import LAT_RANGE, LONG_RANGE

FAR_KM = 8.0


class HouseFeatures(BaseModel):
    """One house to price. Areas are in square metres."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "sqm_living": 180, "sqm_lot": 520, "sqm_basement": 40, "bedrooms": 3,
                "bathrooms": 2.25, "floors": 2, "waterfront": False, "view": 0, "condition": 3,
                "grade": 8, "yr_built": 1995, "yr_renovated": 0, "zipcode": "98052",
                "lat": 47.68, "long": -122.12,
            }
        },
    )  # fmt: skip

    sqm_living: float = Field(gt=10, le=2000, description="Living area, m²")
    sqm_lot: float = Field(gt=10, le=200_000, description="Lot area, m²")
    sqm_basement: float = Field(default=0, ge=0, le=1000, description="Basement area, m²")
    sqm_living15: float | None = Field(
        default=None, gt=10, le=2000,
        description="Average living area of the 15 nearest homes; defaults to sqm_living",
    )  # fmt: skip
    sqm_lot15: float | None = Field(
        default=None, gt=10, le=200_000,
        description="Average lot area of the 15 nearest homes; defaults to sqm_lot",
    )  # fmt: skip
    bedrooms: int = Field(ge=1, le=11)
    bathrooms: float = Field(ge=0.5, le=8)
    floors: float = Field(ge=1, le=4)
    waterfront: bool = False
    view: int = Field(default=0, ge=0, le=4, description="View score 0-4")
    condition: int = Field(ge=1, le=5, description="Condition score 1-5")
    grade: int = Field(ge=1, le=13, description="King County building grade 1-13")
    yr_built: int = Field(ge=1900, le=2015)
    yr_renovated: int = Field(default=0, ge=0, le=2015, description="0 if never renovated")
    zipcode: str = Field(pattern=r"^98\d{3}$", description="King County zipcode")
    lat: float = Field(ge=LAT_RANGE[0], le=LAT_RANGE[1])
    long: float = Field(ge=LONG_RANGE[0], le=LONG_RANGE[1])

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.sqm_basement >= self.sqm_living:
            raise ValueError("sqm_basement must be smaller than sqm_living")
        if self.yr_renovated and self.yr_renovated < self.yr_built:
            raise ValueError("yr_renovated cannot be earlier than yr_built")
        return self


class Comparable(BaseModel):
    """An earlier sale of a similar house nearby."""

    sale_date: str
    price: float
    sqm_living: float
    price_per_sqm: float
    bedrooms: int
    bathrooms: float
    grade: int
    yr_built: int
    zipcode: str
    lat: float
    long: float
    distance_km: float


class Prediction(BaseModel):
    """What the API returns for one house."""

    predicted_price: float = Field(description="Point estimate, USD (2014-15 price level)")
    price_range_low: float
    price_range_high: float
    range_note: str
    comparables: list[Comparable] = Field(description="Similar sales the estimate leans on")
    model_version: str
    warnings: list[str] = Field(default_factory=list)


@dataclass
class PredictionService:
    """A fitted model plus the metadata written next to it by the train stage."""

    model: Any
    interval: PriceInterval
    comps: ComparableSales
    metadata: dict[str, Any]

    @classmethod
    def load(cls, path: Path) -> PredictionService:
        """Load the bundle written by ``housing-pipeline run --stage train``.

        The file is a joblib pickle: only load bundles this pipeline produced.
        """
        bundle = joblib.load(path)
        return cls(**bundle)

    @property
    def version(self) -> str:
        return str(self.metadata["model_version"])

    def sales_map(self) -> dict[str, list[Any]]:
        """Known sales as columns, small enough for a browser to draw them all."""
        sales = self.comps.sales
        codes, zipcodes = pd.factorize(sales["zipcode"], sort=True)
        return {
            "lat": sales["lat"].round(4).tolist(),
            "long": sales["long"].round(4).tolist(),
            "price_per_sqm": (sales["price"] / sales["sqm_living"]).round().astype(int).tolist(),
            "zip": codes.tolist(),
            "zipcodes": [str(z) for z in zipcodes],
        }

    def to_frame(self, house: HouseFeatures) -> pd.DataFrame:
        """Turn a validated request into the single-row frame the model expects."""
        reference_year = int(self.metadata["reference_year"])
        row = {
            "sqm_living": house.sqm_living,
            "sqm_lot": house.sqm_lot,
            "sqm_above": house.sqm_living - house.sqm_basement,
            "sqm_basement": house.sqm_basement,
            "sqm_living15": house.sqm_living15 or house.sqm_living,
            "sqm_lot15": house.sqm_lot15 or house.sqm_lot,
            "bedrooms": house.bedrooms,
            "bathrooms": house.bathrooms,
            "floors": house.floors,
            "waterfront": int(house.waterfront),
            "view": house.view,
            "condition": house.condition,
            "grade": house.grade,
            "yr_built": house.yr_built,
            "was_renovated": int(house.yr_renovated > 0),
            "house_age": max(reference_year - house.yr_built, 0),
            "lat": house.lat,
            "long": house.long,
            "zipcode": house.zipcode,
            # The house is priced as if it sold the day after the last known sale.
            "sale_date": pd.Timestamp(self.metadata["priced_as_of"]),
        }
        frame = pd.DataFrame([row])
        frame[COMP_FEATURES] = self.comps.features(frame)
        return frame

    def predict(self, house: HouseFeatures) -> Prediction:
        frame = self.to_frame(house)
        inputs = frame.loc[:, FEATURE_COLUMNS]
        estimate = self.model.predict(inputs)
        price = float(estimate[0])
        low, high = self.interval.predict(inputs, estimate)
        measured = self.metadata["interval"]
        warnings = []
        nearest = self.comps.lookup(frame, limit=1)
        if nearest and nearest[0]["distance_km"] > FAR_KM:
            warnings.append(
                f"the most similar known sale is {nearest[0]['distance_km']:.0f} km away; "
                "treat the estimate with care"
            )
        if house.zipcode not in set(self.metadata["known_zipcodes"]):
            warnings.append(
                f"zipcode {house.zipcode} was not in the training data; "
                "its neighbourhood effect falls back to the county-wide average"
            )
        return Prediction(
            predicted_price=round(price, -2),
            price_range_low=round(float(low[0]), -2),
            price_range_high=round(float(high[0]), -2),
            range_note=(
                f"built to contain {measured['level']:.0%} of sales; on later sales it had not "
                f"seen it contained {measured['test_coverage']:.0%}. Not a guarantee"
            ),
            comparables=self.comps.lookup(frame),
            model_version=self.version,
            warnings=warnings,
        )
