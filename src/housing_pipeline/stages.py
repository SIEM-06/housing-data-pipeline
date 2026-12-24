"""The data stages: ingest (CSV -> raw) and clean (raw -> clean).

Each stage reads one layer, validates its input contract, applies its steps while
recording row counts in the manifest, validates the output contract and writes
Parquet atomically. Running a stage twice produces the same files.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from housing_pipeline import transforms
from housing_pipeline.config import PipelineConfig
from housing_pipeline.download import EXPECTED_COLUMNS
from housing_pipeline.io import sha256_of, write_parquet_atomic
from housing_pipeline.logging_utils import get_logger
from housing_pipeline.manifest import RunManifest
from housing_pipeline.schemas import (
    RAW_SCHEMA,
    ValidationResult,
    clean_schema,
    validate,
)

log = get_logger("stages")

_NUMBERS = {
    "price": "int64", "price_per_sqm": "float64", "rooms": "int64", "halls": "int64",
    "total_rooms": "int64", "gross_sqm": "float64", "net_sqm": "float64", "floor": "float64",
    "total_floors": "float64", "building_age": "int64", "bathroom_count": "float64",
    "is_in_complex": "int64", "maintenance_fee": "float64",
}  # fmt: skip
RAW_DTYPES: dict[str, str] = {name: _NUMBERS.get(name, "str") for name in EXPECTED_COLUMNS}


def read_source_csv(path: Any) -> pd.DataFrame:
    """Read the source CSV with explicit dtypes (ids stay strings)."""
    return pd.read_csv(path, dtype=RAW_DTYPES)


def run_ingest(config: PipelineConfig, manifest: RunManifest) -> ValidationResult:
    """CSV -> ``lake/raw/listings.parquet``: typed, schema-checked, otherwise untouched."""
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
    manifest.add_output("raw.listings", config.raw_path, len(frame), root=config.root)
    log.info("ingest.done", rows=len(frame), path=str(config.raw_path))
    return result


def clean_frame(raw: pd.DataFrame, config: PipelineConfig, manifest: RunManifest) -> pd.DataFrame:
    """Apply every cleaning step to an in-memory raw frame (no I/O)."""
    rules = config.cleaning
    frame = raw

    def run(name: str, func: Any, *args: Any, **kwargs: Any) -> None:
        nonlocal frame
        with manifest.step("clean", name, rows_in=len(frame)) as step:
            frame, dropped = func(frame, *args, **kwargs)
            step.rows_out = len(frame)
            step.dropped = dropped
        log.info("clean.step", step=name, rows_out=len(frame), dropped=dropped)

    run("drop_impossible_sizes", transforms.drop_impossible_sizes, rules)
    run("drop_price_typos", transforms.drop_price_typos, factor=rules.price_typo_factor)
    run("drop_repeated_flats", transforms.drop_repeated_flats)
    with manifest.step("clean", "add_columns", rows_in=len(frame)) as step:
        frame = transforms.add_columns(frame, rules)
        step.rows_out = len(frame)
        step.details = {"placed_at_district_centre": int((~frame["has_border"]).sum())}
    return frame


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

    clean = clean_frame(raw, config, manifest)

    with manifest.step("clean", "validate_clean_schema", rows_in=len(clean)) as step:
        clean_result = validate(clean, clean_schema(config.cleaning))
        step.rows_out = len(clean)
        step.details = {"checks_run": clean_result.checks_run, "passed": clean_result.passed}
    with manifest.step("clean", "write_clean_parquet", rows_in=len(clean)) as step:
        write_parquet_atomic(clean, config.clean_path)
        step.rows_out = len(clean)
    manifest.add_output("clean.listings", config.clean_path, len(clean), root=config.root)
    log.info("clean.done", rows_in=len(raw), rows_out=len(clean), path=str(config.clean_path))
    return {
        "raw": raw_result,
        "clean": clean_result,
        "raw_frame": raw,
        "clean_frame": clean,
    }
