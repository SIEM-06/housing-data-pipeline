"""Fetch the source CSV and verify it before anything else touches it.

The file is third-party data: it is only ever read as data (never executed), it
lives in its own ``data/`` directory, and it must match the pinned SHA-256.
"""

from __future__ import annotations

import csv
import os
import urllib.request
from pathlib import Path

from housing_pipeline.config import PipelineConfig
from housing_pipeline.io import sha256_of
from housing_pipeline.logging_utils import get_logger

log = get_logger("download")

EXPECTED_COLUMNS: tuple[str, ...] = (
    "listing_id", "price", "price_per_sqm", "district", "neighborhood", "rooms", "halls",
    "total_rooms", "gross_sqm", "net_sqm", "floor", "floor_category", "total_floors",
    "building_age", "building_type", "building_condition", "heating_type", "fuel_type",
    "bathroom_count", "furnished", "usage_status", "is_in_complex", "complex_name",
    "orientation", "maintenance_fee", "credit_eligible", "deed_status", "exchange",
    "last_updated", "scraped_at",
)  # fmt: skip


class DataVerificationError(RuntimeError):
    """The downloaded file is not the file the pipeline was built against."""


def verify_csv(path: Path, *, sha256: str, expected_rows: int) -> dict[str, object]:
    """Check checksum, header and row count. Raises :class:`DataVerificationError`."""
    actual = sha256_of(path)
    if actual != sha256:
        raise DataVerificationError(f"SHA-256 mismatch for {path}: got {actual}, want {sha256}")
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        header = tuple(next(reader))
        rows = sum(1 for _ in reader)
    if header != EXPECTED_COLUMNS:
        raise DataVerificationError(f"Unexpected columns in {path}: {header}")
    if rows != expected_rows:
        raise DataVerificationError(f"Expected {expected_rows} rows in {path}, found {rows}")
    return {"sha256": actual, "rows": rows, "columns": len(header), "bytes": path.stat().st_size}


def download_source(config: PipelineConfig, *, force: bool = False) -> dict[str, object]:
    """Download the CSV named in the config (skipped if a verified copy exists)."""
    target = config.csv_path
    source = config.source
    if not source.url.startswith("https://"):
        raise ValueError("source.url must be an https:// URL")
    if target.exists() and not force:
        try:
            info = verify_csv(target, sha256=source.sha256, expected_rows=source.expected_rows)
            log.info("download.skip", reason="verified copy already present", path=str(target))
            return {**info, "downloaded": False}
        except DataVerificationError as exc:
            log.warning("download.stale_copy", error=str(exc))

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".csv.part")
    log.info("download.start", url=source.url)
    request = urllib.request.Request(source.url, headers={"User-Agent": "housing-pipeline"})
    with urllib.request.urlopen(request, timeout=60) as response, tmp.open("wb") as out:
        while chunk := response.read(1 << 16):
            out.write(chunk)
    try:
        info = verify_csv(tmp, sha256=source.sha256, expected_rows=source.expected_rows)
    except DataVerificationError:
        tmp.unlink(missing_ok=True)
        raise
    os.replace(tmp, target)
    log.info("download.done", path=str(target), **info)
    return {**info, "downloaded": True}
