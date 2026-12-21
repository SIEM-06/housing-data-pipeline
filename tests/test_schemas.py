"""Layer contracts: good data passes, broken data fails with a readable reason."""

from __future__ import annotations

import pandas as pd
import pytest

from housing_pipeline.schemas import RAW_SCHEMA, DataContractError, clean_schema, validate


def test_raw_schema_accepts_source_shaped_data(raw_frame: pd.DataFrame) -> None:
    result = validate(raw_frame, RAW_SCHEMA)
    assert result.passed and result.failures == []
    assert result.rows == len(raw_frame)
    assert result.checks_run > 21


def test_raw_schema_lets_known_dirt_through(raw_frame: pd.DataFrame) -> None:
    # 0 and 33 bedrooms are the clean stage's job, so the raw contract must not hide them.
    assert {0, 33} <= set(raw_frame["bedrooms"])
    assert validate(raw_frame, RAW_SCHEMA).passed


@pytest.mark.parametrize(
    ("column", "value", "expected_check"),
    [
        ("price", -5.0, "greater_than(0)"),
        ("lat", 12.0, "in_range(47.0, 48.0)"),
        ("zipcode", "12345", "str_matches"),
        ("waterfront", 7, "isin([0, 1])"),
    ],
)
def test_raw_schema_rejects_broken_values(
    raw_frame: pd.DataFrame, column: str, value: object, expected_check: str
) -> None:
    broken = raw_frame.copy()
    broken.loc[0, column] = value
    with pytest.raises(DataContractError) as error:
        validate(broken, RAW_SCHEMA)
    failures = error.value.result.failures
    assert any(f["column"] == column and expected_check in f["check"] for f in failures)
    assert column in str(error.value)


def test_raw_schema_rejects_missing_column(raw_frame: pd.DataFrame) -> None:
    with pytest.raises(DataContractError):
        validate(raw_frame.drop(columns=["zipcode"]), RAW_SCHEMA)


def test_validate_can_collect_instead_of_raise(raw_frame: pd.DataFrame) -> None:
    broken = raw_frame.copy()
    broken.loc[[0, 1], "price"] = -1.0
    result = validate(broken, RAW_SCHEMA, raise_on_error=False)
    assert not result.passed
    assert result.failures[0]["failed_rows"] == 2


def test_clean_schema_enforces_config_thresholds(clean_frame: pd.DataFrame) -> None:
    schema = clean_schema(min_bedrooms=1, max_bedrooms=11, min_bathrooms=0.5)
    assert validate(clean_frame, schema).passed
    stricter = clean_schema(min_bedrooms=3, max_bedrooms=11, min_bathrooms=0.5)
    with pytest.raises(DataContractError, match="bedrooms"):
        validate(clean_frame, stricter)


def test_clean_schema_rejects_duplicate_house(clean_frame: pd.DataFrame) -> None:
    schema = clean_schema(min_bedrooms=1, max_bedrooms=11, min_bathrooms=0.5)
    duplicated = pd.concat([clean_frame, clean_frame.head(1)], ignore_index=True)
    with pytest.raises(DataContractError, match="house_id"):
        validate(duplicated, schema)


def test_clean_schema_checks_area_consistency(clean_frame: pd.DataFrame) -> None:
    schema = clean_schema(min_bedrooms=1, max_bedrooms=11, min_bathrooms=0.5)
    broken = clean_frame.copy()
    broken.loc[0, "sqm_above"] = broken.loc[0, "sqm_above"] + 50
    with pytest.raises(DataContractError):
        validate(broken, schema)
