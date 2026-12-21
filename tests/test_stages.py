"""Ingest and clean stages on the synthetic project: counts, contracts, idempotency."""

from __future__ import annotations

import itertools

import pandas as pd
import pytest

from housing_pipeline.config import PipelineConfig
from housing_pipeline.io import sha256_of
from housing_pipeline.manifest import RunManifest
from housing_pipeline.schemas import DataContractError
from housing_pipeline.stages import run_clean, run_ingest
from housing_pipeline.transforms import CLEAN_COLUMNS


def test_ingest_writes_raw_layer_unchanged(
    project: PipelineConfig, manifest: RunManifest, raw_frame: pd.DataFrame
) -> None:
    result = run_ingest(project, manifest)
    raw = pd.read_parquet(project.raw_path)
    assert result.passed
    assert len(raw) == len(raw_frame)
    assert raw["id"].dtype == "str" and raw["zipcode"].dtype == "str"
    assert raw["price"].sum() == pytest.approx(raw_frame["price"].sum())
    assert manifest.outputs["raw.house_sales"]["rows"] == len(raw_frame)
    assert manifest.outputs["raw.house_sales"]["path"] == "lake/raw/house_sales.parquet"


def test_ingest_fails_without_source(project: PipelineConfig, manifest: RunManifest) -> None:
    project.csv_path.unlink()
    with pytest.raises(FileNotFoundError, match="download_data"):
        run_ingest(project, manifest)


def test_ingest_stops_on_contract_violation(project: PipelineConfig, manifest: RunManifest) -> None:
    frame = pd.read_csv(project.csv_path, dtype=str)
    frame.loc[0, "price"] = "-100"
    frame.to_csv(project.csv_path, index=False)
    with pytest.raises(DataContractError, match="price"):
        run_ingest(project, manifest)
    assert not project.raw_path.exists()  # nothing half-written


def test_clean_requires_raw_layer(project: PipelineConfig, manifest: RunManifest) -> None:
    with pytest.raises(FileNotFoundError, match="ingest"):
        run_clean(project, manifest)


def test_clean_drops_exactly_the_planted_dirt(
    project: PipelineConfig, manifest: RunManifest, raw_frame: pd.DataFrame
) -> None:
    run_ingest(project, manifest)
    out = run_clean(project, manifest)
    clean = pd.read_parquet(project.clean_path)

    steps = {s.step: s for s in manifest.steps if s.stage == "clean"}
    assert steps["keep_one_sale_per_house"].rows_dropped == 2
    assert steps["drop_invalid_rooms"].dropped == {
        "bedrooms < 1": 1,
        "bedrooms > 11": 1,
        "bathrooms < 0.5": 1,
    }
    assert len(clean) == len(raw_frame) - 5
    assert tuple(clean.columns) == CLEAN_COLUMNS
    assert clean["house_id"].is_unique
    assert out["raw"].passed and out["clean"].passed

    # The resold houses keep their later, higher-priced sale.
    resold = clean[clean["house_id"].isin(["1000000003", "1000000004"])]
    assert (resold["sale_date"] == pd.Timestamp("2015-05-20")).all()

    # Row counts chain: every step starts where the previous one ended.
    chain = [s for s in manifest.steps if s.stage == "clean" and s.rows_in is not None]
    for before, after in itertools.pairwise(chain):
        assert after.rows_in == before.rows_out


def test_data_stages_are_idempotent(project: PipelineConfig) -> None:
    def run_once() -> tuple[str, pd.DataFrame]:
        manifest = RunManifest()
        run_ingest(project, manifest)
        run_clean(project, manifest)
        return sha256_of(project.clean_path), pd.read_parquet(project.clean_path)

    first_hash, first = run_once()
    second_hash, second = run_once()
    pd.testing.assert_frame_equal(first, second)
    assert first_hash == second_hash
    assert sorted(p.name for p in project.clean_path.parent.iterdir()) == ["house_sales.parquet"]
