"""Data contracts for each layer boundary (pandera).

* ``RAW_SCHEMA``   - what we accept from the source: right columns and types, and only
  ranges that would mean the file itself is broken. Known dirty values such as the 1 m²
  flat or the 114-room one pass here on purpose; removing them is the clean stage's job
  and has to show up in the manifest.
* ``clean_schema`` - the promise the clean layer makes to analytics and modelling.
* ``MART_SCHEMAS`` - shape checks for each DuckDB output.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd
import pandera.pandas as pa
from pandera.errors import SchemaErrors

from housing_pipeline.config import CleaningConfig

# Istanbul province, with a margin.
LAT_RANGE = (40.7, 41.7)
LONG_RANGE = (27.8, 30.0)


def _text(*, nullable: bool = True) -> pa.Column:
    return pa.Column(str, nullable=nullable)


RAW_SCHEMA = pa.DataFrameSchema(
    {
        "listing_id": pa.Column(str, pa.Check.str_matches(r"^\d+-\d+$"), unique=True),
        "price": pa.Column("int64", pa.Check.gt(0)),
        "price_per_sqm": pa.Column(float, pa.Check.gt(0)),
        "district": _text(nullable=False),
        "neighborhood": _text(nullable=False),
        "rooms": pa.Column("int64", pa.Check.ge(1)),
        "halls": pa.Column("int64", pa.Check.ge(0)),
        "total_rooms": pa.Column("int64", pa.Check.ge(1)),
        "gross_sqm": pa.Column(float, pa.Check.gt(0)),
        "net_sqm": pa.Column(float, pa.Check.gt(0)),
        "floor": pa.Column(float, pa.Check.in_range(-5, 100), nullable=True),
        "floor_category": _text(),
        "total_floors": pa.Column(float, pa.Check.ge(1), nullable=True),
        "building_age": pa.Column("int64", pa.Check.ge(0)),
        "building_type": _text(),
        "building_condition": _text(),
        "heating_type": _text(),
        "fuel_type": _text(),
        "bathroom_count": pa.Column(float, pa.Check.ge(0), nullable=True),
        "furnished": _text(),
        "usage_status": _text(),
        "is_in_complex": pa.Column("int64", pa.Check.isin([0, 1])),
        "complex_name": _text(),
        "orientation": _text(),
        "maintenance_fee": pa.Column(float, pa.Check.ge(0), nullable=True),
        "credit_eligible": _text(),
        "deed_status": _text(),
        "exchange": _text(),
        "last_updated": _text(),
        "scraped_at": pa.Column(str, pa.Check.str_matches(r"^\d{4}-\d\d-\d\dT")),
    },
    strict=True,
    ordered=True,
    coerce=False,
    name="raw.listings",
)


def clean_schema(rules: CleaningConfig) -> pa.DataFrameSchema:
    """Build the clean-layer contract from the configured cleaning thresholds."""
    return pa.DataFrameSchema(
        {
            "listing_id": pa.Column(str, unique=True),
            "seller": _text(nullable=False),
            "district": _text(nullable=False),
            "neighborhood": _text(nullable=False),
            "lat": pa.Column(float, pa.Check.in_range(*LAT_RANGE)),
            "long": pa.Column(float, pa.Check.in_range(*LONG_RANGE)),
            "has_border": pa.Column(bool),
            "price": pa.Column(float, pa.Check.gt(0)),
            "price_per_sqm": pa.Column(float, pa.Check.gt(0)),
            "net_sqm": pa.Column(float, pa.Check.in_range(rules.min_net_sqm, rules.max_net_sqm)),
            "gross_sqm": pa.Column(float, pa.Check.gt(0)),
            "rooms": pa.Column("int64", pa.Check.in_range(1, rules.max_rooms)),
            "halls": pa.Column("int64", pa.Check.ge(0)),
            "layout": pa.Column(str, pa.Check.str_matches(r"^\d+\+\d+$")),
            "bathrooms": pa.Column(float, pa.Check.in_range(1, rules.max_bathrooms), nullable=True),
            "floor": pa.Column(float, nullable=True),
            "total_floors": pa.Column(
                float, pa.Check.in_range(1, rules.max_total_floors), nullable=True
            ),
            "building_age": pa.Column("int64", pa.Check.in_range(0, rules.max_building_age)),
            "in_complex": pa.Column("int64", pa.Check.isin([0, 1])),
            "facades": pa.Column(float, pa.Check.in_range(1, 4), nullable=True),
            "faces_south": pa.Column(float, pa.Check.isin([0, 1]), nullable=True),
            "heating": _text(),
            "furnished": _text(),
            "usage": _text(),
            "credit": _text(),
            "deed": _text(),
        },
        checks=[
            pa.Check(lambda df: df["net_sqm"] <= df["gross_sqm"], error="net_sqm <= gross_sqm"),
        ],
        strict=True,
        ordered=True,
        coerce=False,
        name="clean.listings",
    )


def _mart(name: str, columns: dict[str, pa.Column]) -> pa.DataFrameSchema:
    return pa.DataFrameSchema(columns, strict=False, name=f"marts.{name}")


_COUNT = pa.Column("int64", pa.Check.gt(0))
_AMOUNT = pa.Column(float, pa.Check.gt(0))

MART_SCHEMAS: dict[str, pa.DataFrameSchema] = {
    "district_price_per_sqm": _mart(
        "district_price_per_sqm",
        {
            "district": pa.Column(str, unique=True),
            "listings": _COUNT,
            "median_price": _AMOUNT,
            "median_price_per_sqm": _AMOUNT,
            "price_per_sqm_rank": pa.Column("int64", pa.Check.ge(1)),
        },
    ),
    "neighbourhood_price_per_sqm": _mart(
        "neighbourhood_price_per_sqm",
        {
            "district": pa.Column(str),
            "neighborhood": pa.Column(str),
            "listings": _COUNT,
            "median_price_per_sqm": _AMOUNT,
            "ratio_to_district": _AMOUNT,
        },
    ),
    "age_premium": _mart(
        "age_premium",
        {
            "age_band": pa.Column(str, unique=True),
            "listings": _COUNT,
            "ratio_to_neighbourhood": _AMOUNT,
        },
    ),
    "layout_price": _mart(
        "layout_price",
        {
            "layout": pa.Column(str, unique=True),
            "listings": _COUNT,
            "median_price": _AMOUNT,
            "median_price_per_sqm": _AMOUNT,
        },
    ),
    "bargain_listings": _mart(
        "bargain_listings",
        {
            "listing_id": pa.Column(str, unique=True),
            "price_per_sqm": _AMOUNT,
            "neighbourhood_median_per_sqm": _AMOUNT,
            "ratio_to_neighbourhood": pa.Column(float, pa.Check.in_range(0, 1)),
        },
    ),
}


@dataclass
class ValidationResult:
    """Outcome of validating one dataset against one schema."""

    dataset: str
    rows: int
    checks_run: int
    passed: bool
    failures: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "rows": self.rows,
            "checks_run": self.checks_run,
            "passed": self.passed,
            "failures": self.failures,
        }


class DataContractError(ValueError):
    """A dataset broke its layer contract; the pipeline stops here."""

    def __init__(self, result: ValidationResult) -> None:
        self.result = result
        lines = [f"{f['column']}: {f['check']} ({f['failed_rows']} rows)" for f in result.failures]
        super().__init__(f"{result.dataset} failed validation: " + "; ".join(lines))


def _count_checks(schema: pa.DataFrameSchema) -> int:
    """Type check + declared checks (+ uniqueness) per column, plus frame-level checks."""
    total = len(schema.checks)
    for column in schema.columns.values():
        total += 1 + len(column.checks) + (1 if column.unique else 0)
    return total


def validate(
    frame: pd.DataFrame, schema: pa.DataFrameSchema, *, raise_on_error: bool = True
) -> ValidationResult:
    """Validate lazily (collect every failure) and summarise the outcome."""
    name = schema.name or "dataset"
    try:
        schema.validate(frame, lazy=True)
        result = ValidationResult(name, len(frame), _count_checks(schema), True)
    except SchemaErrors as exc:
        cases = exc.failure_cases
        grouped = (
            cases.groupby(["column", "check"], dropna=False)
            .agg(failed_rows=("index", "count"), example=("failure_case", "first"))
            .reset_index()
        )
        failures = [
            {
                "column": str(row["column"]),
                "check": str(row["check"]),
                "failed_rows": int(row["failed_rows"]),
                "example": str(row["example"]),
            }
            for _, row in grouped.iterrows()
        ]
        result = ValidationResult(name, len(frame), _count_checks(schema), False, failures)
        if raise_on_error:
            raise DataContractError(result) from exc
    return result
