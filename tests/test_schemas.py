"""Layer contracts: good data passes, broken data fails with a readable reason."""

from __future__ import annotations

import pandas as pd
import pytest

from housing_pipeline.config import CleaningConfig
from housing_pipeline.schemas import RAW_SCHEMA, DataContractError, clean_schema, validate
from tests.conftest import TEST_CONFIG

RULES = TEST_CONFIG["cleaning"]


def test_raw_schema_accepts_source_shaped_data(raw_frame: pd.DataFrame) -> None:
    result = validate(raw_frame, RAW_SCHEMA)
    assert result.passed and result.failures == []
    assert result.rows == len(raw_frame)
    assert result.checks_run > 30
    # The 114-room flat is the clean stage's job, so the raw contract must not hide it.
    assert 114 in set(raw_frame["rooms"])


@pytest.mark.parametrize(
    ("column", "value", "expected_check"),
    [
        ("price", -5, "greater_than(0)"),
        ("listing_id", "no-number", "str_matches"),
        ("is_in_complex", 7, "isin([0, 1])"),
        ("floor", 900.0, "in_range(-5, 100)"),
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
        validate(raw_frame.drop(columns=["district"]), RAW_SCHEMA)


def test_validate_can_collect_instead_of_raise(raw_frame: pd.DataFrame) -> None:
    broken = raw_frame.copy()
    broken.loc[[0, 1], "price"] = -1
    result = validate(broken, RAW_SCHEMA, raise_on_error=False)
    assert not result.passed
    assert result.failures[0]["failed_rows"] == 2


def test_clean_schema_enforces_config_thresholds(clean_frame: pd.DataFrame) -> None:
    assert validate(clean_frame, clean_schema(CleaningConfig(**RULES))).passed
    stricter = clean_schema(CleaningConfig(**RULES | {"max_rooms": 3}))
    with pytest.raises(DataContractError, match="rooms"):
        validate(clean_frame, stricter)


def test_clean_schema_rejects_duplicates_and_impossible_areas(clean_frame: pd.DataFrame) -> None:
    schema = clean_schema(CleaningConfig(**RULES))
    doubled = pd.concat([clean_frame, clean_frame.head(1)], ignore_index=True)
    with pytest.raises(DataContractError, match="listing_id"):
        validate(doubled, schema)
    broken = clean_frame.assign(gross_sqm=clean_frame["net_sqm"] - 1)
    with pytest.raises(DataContractError):
        validate(broken, schema)
