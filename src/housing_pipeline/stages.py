"""The data stages: ingest (CSV -> raw), clean (raw -> clean), features (clean -> features).

Each stage reads one layer, validates its input contract, applies its steps while
recording row counts in the manifest, validates the output contract and writes
Parquet atomically. Running a stage twice produces the same files.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from housing_pipeline import transforms
from housing_pipeline.comps import COMP_FEATURES, ComparableSales
from housing_pipeline.config import PipelineConfig
from housing_pipeline.io import sha256_of, write_parquet_atomic
from housing_pipeline.logging_utils import get_logger
from housing_pipeline.manifest import RunManifest
from housing_pipeline.schemas import (
    RAW_SCHEMA,
    ValidationResult,
    clean_schema,
    features_schema,
    validate,
)

log = get_logger("stages")

RAW_DTYPES: dict[str, str] = {
    "id": "str", "date": "str", "price": "float64", "bedrooms": "int64", "bathrooms": "float64",
    "sqft_living": "int64", "sqft_lot": "int64", "floors": "float64", "waterfront": "int64",
    "view": "int64", "condition": "int64", "grade": "int64", "sqft_above": "int64",
    "sqft_basement": "int64", "yr_built": "int64", "yr_renovated": "int64", "zipcode": "str",
    "lat": "float64", "long": "float64", "sqft_living15": "int64", "sqft_lot15": "int64",
}  # fmt: skip


def read_source_csv(path: Any) -> pd.DataFrame:
    """Read the source CSV with explicit dtypes (ids and zipcodes stay strings)."""
    return pd.read_csv(path, dtype=RAW_DTYPES)


def run_ingest(config: PipelineConfig, manifest: RunManifest) -> ValidationResult:
    """CSV -> ``lake/raw/house_sales.parquet``: typed, schema-checked, otherwise untouched."""
    csv_path = config.csv_path
    if not csv_path.exists():
        raise FileNotFoundError(
            f"{csv_path} not found. Run `python scripts/download_data.py` (or `make data`) first."
        )
    with manifest.step("ingest", "read_csv") as step:
        frame = read_source_csv(csv_path)
        step.rows_out = len(frame)
        step.details = {"source_sha256": sha256_of(csv_path), "columns": frame.shape[1]}
    with manifest.step("ingest", "validate_raw_schema", rows_in=len(frame)) as step:
        result = validate(frame, RAW_SCHEMA)
        step.rows_out = len(frame)
        step.details = {"checks_run": result.checks_run, "passed": result.passed}
    with manifest.step("ingest", "write_raw_parquet", rows_in=len(frame)) as step:
        write_parquet_atomic(frame, config.raw_path)
        step.rows_out = len(frame)
    manifest.add_output("raw.house_sales", config.raw_path, len(frame), root=config.root)
    log.info("ingest.done", rows=len(frame), path=str(config.raw_path))
    return result


def clean_frame(
    raw: pd.DataFrame, config: PipelineConfig, manifest: RunManifest
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Apply every cleaning step to an in-memory raw frame (no I/O)."""
    rules = config.cleaning
    frame = raw

    def run(name: str, func: Any, **kwargs: Any) -> None:
        nonlocal frame
        with manifest.step("clean", name, rows_in=len(frame)) as step:
            frame, dropped = func(frame, **kwargs)
            step.rows_out = len(frame)
            step.dropped = dropped
        log.info("clean.step", step=name, rows_out=len(frame), dropped=dropped)

    run("parse_sale_date", transforms.parse_sale_date)
    run("drop_exact_duplicates", transforms.drop_exact_duplicates)
    run("keep_one_sale_per_house", transforms.keep_one_sale_per_house, keep=rules.resale_keep)
    run(
        "drop_invalid_rooms",
        transforms.drop_invalid_rooms,
        min_bedrooms=rules.min_bedrooms,
        max_bedrooms=rules.max_bedrooms,
        min_bathrooms=rules.min_bathrooms,
    )
    with manifest.step("clean", "flag_price_outliers", rows_in=len(frame)) as step:
        frame, outlier_info = transforms.flag_price_outliers(
            frame, multiplier=rules.outlier_iqr_multiplier
        )
        step.rows_out = len(frame)
        step.details = {**outlier_info, "iqr_multiplier": rules.outlier_iqr_multiplier}
    with manifest.step("clean", "add_derived_columns", rows_in=len(frame)) as step:
        frame = transforms.order_clean_columns(transforms.add_derived_columns(frame))
        step.rows_out = len(frame)
    return frame, outlier_info


def run_clean(config: PipelineConfig, manifest: RunManifest) -> dict[str, Any]:
    """``lake/raw`` -> ``lake/clean``; returns validation results for the DQ report."""
    if not config.raw_path.exists():
        raise FileNotFoundError(f"{config.raw_path} not found. Run the ingest stage first.")
    with manifest.step("clean", "read_raw_parquet") as step:
        raw = pd.read_parquet(config.raw_path)
        step.rows_out = len(raw)
    with manifest.step("clean", "validate_raw_schema", rows_in=len(raw)) as step:
        raw_result = validate(raw, RAW_SCHEMA)
        step.rows_out = len(raw)
        step.details = {"checks_run": raw_result.checks_run, "passed": raw_result.passed}

    clean, outlier_info = clean_frame(raw, config, manifest)

    schema = clean_schema(
        min_bedrooms=config.cleaning.min_bedrooms,
        max_bedrooms=config.cleaning.max_bedrooms,
        min_bathrooms=config.cleaning.min_bathrooms,
    )
    with manifest.step("clean", "validate_clean_schema", rows_in=len(clean)) as step:
        clean_result = validate(clean, schema)
        step.rows_out = len(clean)
        step.details = {"checks_run": clean_result.checks_run, "passed": clean_result.passed}
    with manifest.step("clean", "write_clean_parquet", rows_in=len(clean)) as step:
        write_parquet_atomic(clean, config.clean_path)
        step.rows_out = len(clean)
    manifest.add_output("clean.house_sales", config.clean_path, len(clean), root=config.root)
    log.info("clean.done", rows_in=len(raw), rows_out=len(clean), path=str(config.clean_path))
    return {
        "raw": raw_result,
        "clean": clean_result,
        "outliers": outlier_info,
        "raw_frame": raw,
        "clean_frame": clean,
    }


def run_features(config: PipelineConfig, manifest: RunManifest) -> ValidationResult:
    """``lake/clean`` -> ``lake/features``: every sale with its comparable earlier sales."""
    if not config.clean_path.exists():
        raise FileNotFoundError(f"{config.clean_path} not found. Run the clean stage first.")
    clean = pd.read_parquet(config.clean_path)
    with manifest.step("features", "add_comparable_sales", rows_in=len(clean)) as step:
        comps = ComparableSales(clean, k=config.modelling.comparables)
        frame = pd.concat([clean, comps.features(clean)], axis=1)
        step.rows_out = len(frame)
        without = int(frame[COMP_FEATURES[0]].isna().sum())
        step.details = {"comparables": comps.k, "rows_without_history": without}
    with manifest.step("features", "validate_features_schema", rows_in=len(frame)) as step:
        result = validate(frame, features_schema())
        step.rows_out = len(frame)
        step.details = {"checks_run": result.checks_run, "passed": result.passed}
    with manifest.step("features", "write_features_parquet", rows_in=len(frame)) as step:
        write_parquet_atomic(frame, config.features_path)
        step.rows_out = len(frame)
    manifest.add_output("features.house_sales", config.features_path, len(frame), root=config.root)
    log.info("features.done", rows=len(frame), path=str(config.features_path))
    return result
