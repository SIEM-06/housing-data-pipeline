"""Prediction service used by the API: request schema, model bundle, inference."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

import joblib
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from housing_pipeline.features import FEATURE_COLUMNS
from housing_pipeline.schemas import LAT_RANGE, LONG_RANGE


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


class Prediction(BaseModel):
    """What the API returns for one house."""

    predicted_price: float = Field(description="Point estimate, USD (2014-15 price level)")
    price_range_low: float
    price_range_high: float
    range_note: str
    model_version: str
    warnings: list[str] = Field(default_factory=list)


@dataclass
class PredictionService:
    """A fitted model plus the metadata written next to it by the train stage."""

    model: Any
    metadata: dict[str, Any]

    @classmethod
    def load(cls, path: Path) -> PredictionService:
        """Load the bundle written by ``housing-pipeline run --stage train``.

        The file is a joblib pickle: only load bundles this pipeline produced.
        """
        bundle = joblib.load(path)
        return cls(model=bundle["model"], metadata=bundle["metadata"])

    @property
    def version(self) -> str:
        return str(self.metadata["model_version"])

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
        }
        return pd.DataFrame([row], columns=FEATURE_COLUMNS)

    def predict(self, house: HouseFeatures) -> Prediction:
        price = float(self.model.predict(self.to_frame(house))[0])
        interval = self.metadata["interval"]
        warnings = []
        if house.zipcode not in set(self.metadata["known_zipcodes"]):
            warnings.append(
                f"zipcode {house.zipcode} was not in the training data; "
                "its neighbourhood effect falls back to the county-wide average"
            )
        return Prediction(
            predicted_price=round(price, -2),
            price_range_low=round(price * interval["low_ratio"], -2),
            price_range_high=round(price * interval["high_ratio"], -2),
            range_note=(
                f"{interval['level']:.0%} of later sales in the held-out test set fell inside "
                "this band around the model's estimate; it is not a guarantee"
            ),
            model_version=self.version,
            warnings=warnings,
        )
