"""Data contracts for each layer boundary (pandera).

* ``RAW_SCHEMA``   - what we accept from the source: right columns and types, and
  only ranges that would mean the file itself is broken (negative prices,
  coordinates outside Washington State). Known dirty values such as the
  33-bedroom row pass here on purpose; removing them is the clean stage's job
  and has to show up in the manifest.
* ``CLEAN_SCHEMA`` - the promise the clean layer makes to analytics and modelling.
* ``MART_SCHEMAS`` - shape checks for each DuckDB output.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd
import pandera.pandas as pa
from pandera.errors import SchemaErrors

# King County sits roughly inside this box; generous margins on purpose.
LAT_RANGE = (47.0, 48.0)
LONG_RANGE = (-123.0, -121.0)

RAW_SCHEMA = pa.DataFrameSchema(
    {
        "id": pa.Column(str, pa.Check.str_matches(r"^\d+$")),
        "date": pa.Column(str, pa.Check.str_matches(r"^\d{8}T\d{6}$")),
        "price": pa.Column(float, pa.Check.gt(0)),
        "bedrooms": pa.Column("int64", pa.Check.ge(0)),
        "bathrooms": pa.Column(float, pa.Check.ge(0)),
        "sqft_living": pa.Column("int64", pa.Check.gt(0)),
        "sqft_lot": pa.Column("int64", pa.Check.gt(0)),
        "floors": pa.Column(float, pa.Check.in_range(1, 4)),
        "waterfront": pa.Column("int64", pa.Check.isin([0, 1])),
        "view": pa.Column("int64", pa.Check.in_range(0, 4)),
        "condition": pa.Column("int64", pa.Check.in_range(1, 5)),
        "grade": pa.Column("int64", pa.Check.in_range(1, 13)),
        "sqft_above": pa.Column("int64", pa.Check.gt(0)),
        "sqft_basement": pa.Column("int64", pa.Check.ge(0)),
        "yr_built": pa.Column("int64", pa.Check.in_range(1800, 2016)),
        "yr_renovated": pa.Column("int64", pa.Check.in_range(0, 2016)),
        "zipcode": pa.Column(str, pa.Check.str_matches(r"^98\d{3}$")),
        "lat": pa.Column(float, pa.Check.in_range(*LAT_RANGE)),
        "long": pa.Column(float, pa.Check.in_range(*LONG_RANGE)),
        "sqft_living15": pa.Column("int64", pa.Check.gt(0)),
        "sqft_lot15": pa.Column("int64", pa.Check.gt(0)),
    },
    strict=True,
    ordered=True,
    coerce=False,
    name="raw.house_sales",
)


def clean_schema(
    *, min_bedrooms: int, max_bedrooms: int, min_bathrooms: float
) -> pa.DataFrameSchema:
    """Build the clean-layer contract from the configured cleaning thresholds."""
    return pa.DataFrameSchema(
        {
            "house_id": pa.Column(str, unique=True),
            "sale_date": pa.Column("datetime64[us]"),
            "sale_year": pa.Column("int64", pa.Check.in_range(2014, 2015)),
            "sale_month": pa.Column("int64", pa.Check.in_range(1, 12)),
            "price": pa.Column(float, pa.Check.gt(0)),
            "bedrooms": pa.Column("int64", pa.Check.in_range(min_bedrooms, max_bedrooms)),
            "bathrooms": pa.Column(float, pa.Check.ge(min_bathrooms)),
            "sqm_living": pa.Column(float, pa.Check.gt(0)),
            "sqm_lot": pa.Column(float, pa.Check.gt(0)),
            "sqm_above": pa.Column(float, pa.Check.gt(0)),
            "sqm_basement": pa.Column(float, pa.Check.ge(0)),
            "sqm_living15": pa.Column(float, pa.Check.gt(0)),
            "sqm_lot15": pa.Column(float, pa.Check.gt(0)),
            "floors": pa.Column(float, pa.Check.in_range(1, 4)),
            "waterfront": pa.Column("int64", pa.Check.isin([0, 1])),
            "view": pa.Column("int64", pa.Check.in_range(0, 4)),
            "condition": pa.Column("int64", pa.Check.in_range(1, 5)),
            "grade": pa.Column("int64", pa.Check.in_range(1, 13)),
            "yr_built": pa.Column("int64", pa.Check.in_range(1800, 2016)),
            "yr_renovated": pa.Column("int64", pa.Check.in_range(0, 2016)),
            "was_renovated": pa.Column("int64", pa.Check.isin([0, 1])),
            "house_age": pa.Column("int64", pa.Check.ge(0)),
            "zipcode": pa.Column(str, pa.Check.str_matches(r"^98\d{3}$")),
            "lat": pa.Column(float, pa.Check.in_range(*LAT_RANGE)),
            "long": pa.Column(float, pa.Check.in_range(*LONG_RANGE)),
            "price_per_sqm": pa.Column(float, pa.Check.gt(0)),
            "is_price_outlier": pa.Column(bool),
        },
        checks=[
            pa.Check(
                lambda df: (df["sqm_above"] + df["sqm_basement"] - df["sqm_living"]).abs() < 0.5,
                error="sqm_above + sqm_basement must equal sqm_living",
            ),
        ],
        strict=True,
        ordered=True,
        coerce=False,
        name="clean.house_sales",
    )


def features_schema() -> pa.DataFrameSchema:
    """The comparable-sale columns added on top of the clean layer.

    Missing values are allowed only together: a sale either has comparables or, in the
    first days of the data, has none.
    """
    columns = {
        "comp_price_per_sqm": pa.Column(float, pa.Check.gt(0), nullable=True),
        "comp_estimate": pa.Column(float, pa.Check.gt(0), nullable=True),
        "comp_distance": pa.Column(float, pa.Check.ge(0), nullable=True),
        "comp_spread": pa.Column(float, pa.Check.ge(0), nullable=True),
        # A comparable must be at least one day older than the sale it explains.
        "comp_days_ago": pa.Column(float, pa.Check.ge(1), nullable=True),
    }
    return pa.DataFrameSchema(
        {"house_id": pa.Column(str, unique=True), **columns},
        checks=[
            pa.Check(
                lambda df: df[list(columns)].isna().nunique(axis=1) == 1,
                error="comparable features must be missing together",
            )
        ],
        strict=False,
        name="features.house_sales",
    )


MART_SCHEMAS: dict[str, pa.DataFrameSchema] = {
    "zipcode_price_per_sqm": pa.DataFrameSchema(
        {
            "zipcode": pa.Column(str, unique=True),
            "sales": pa.Column("int64", pa.Check.gt(0)),
            "median_price": pa.Column(float, pa.Check.gt(0)),
            "median_price_per_sqm": pa.Column(float, pa.Check.gt(0)),
            "avg_price_per_sqm": pa.Column(float, pa.Check.gt(0)),
            "price_per_sqm_rank": pa.Column("int64", pa.Check.ge(1)),
        },
        strict=False,
        name="marts.zipcode_price_per_sqm",
    ),
    "monthly_seasonality": pa.DataFrameSchema(
        {
            "sale_month_start": pa.Column(nullable=False),
            "sales": pa.Column("int64", pa.Check.gt(0)),
            "median_price": pa.Column(float, pa.Check.gt(0)),
            "median_price_per_sqm": pa.Column(float, pa.Check.gt(0)),
        },
        strict=False,
        name="marts.monthly_seasonality",
    ),
    "bargain_listings": pa.DataFrameSchema(
        {
            "house_id": pa.Column(str, unique=True),
            "zipcode": pa.Column(str),
            "price_per_sqm": pa.Column(float, pa.Check.gt(0)),
            "zipcode_median_price_per_sqm": pa.Column(float, pa.Check.gt(0)),
            "ratio_to_zipcode_median": pa.Column(float, pa.Check.in_range(0, 1)),
            "rank_in_zipcode": pa.Column("int64", pa.Check.ge(1)),
        },
        strict=False,
        name="marts.bargain_listings",
    ),
    "grade_vs_price": pa.DataFrameSchema(
        {
            "grade": pa.Column("int64", pa.Check.in_range(1, 13), unique=True),
            "sales": pa.Column("int64", pa.Check.gt(0)),
            "median_price": pa.Column(float, pa.Check.gt(0)),
        },
        strict=False,
        name="marts.grade_vs_price",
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
