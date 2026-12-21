"""Config loading, the run manifest and source-file verification (no network)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml
from pydantic import ValidationError

from housing_pipeline.config import PipelineConfig, find_default_config, load_config
from housing_pipeline.download import DataVerificationError, download_source, verify_csv
from housing_pipeline.io import sha256_of, write_parquet_atomic
from housing_pipeline.manifest import RunManifest

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_repo_config_loads_and_resolves_paths() -> None:
    config = load_config(REPO_ROOT / "config" / "pipeline.yaml")
    assert config.root == REPO_ROOT
    assert config.raw_path == REPO_ROOT / "lake" / "raw" / "house_sales.parquet"
    assert config.clean_path.parent.name == "clean"
    assert config.source.expected_rows == 21613
    assert config.source.url.startswith("https://raw.githubusercontent.com/")
    assert len(config.source.sha256) == 64


def test_config_rejects_unknown_keys(project: PipelineConfig) -> None:
    path = project.root / "config" / "pipeline.yaml"
    raw = yaml.safe_load(path.read_text())
    raw["cleaning"]["max_bedroms"] = 9  # typo on purpose
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValidationError):
        load_config(path)


def test_config_env_var_and_missing(
    project: PipelineConfig,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    path = project.root / "config" / "pipeline.yaml"
    monkeypatch.setenv("HOUSING_PIPELINE_CONFIG", str(path))
    assert find_default_config() == path
    monkeypatch.delenv("HOUSING_PIPELINE_CONFIG")
    empty = tmp_path_factory.mktemp("no_config_here")
    with pytest.raises(FileNotFoundError):
        find_default_config(empty)
    assert find_default_config(project.root / "data") == path  # walks upwards


def test_manifest_records_steps_and_serialises(tmp_path: Path) -> None:
    manifest = RunManifest(stages=["clean"])
    with manifest.step("clean", "drop_things", rows_in=10) as step:
        step.rows_out = 7
        step.dropped = {"reason a": 2, "reason b": 1}
    manifest.add_output("clean.x", tmp_path / "lake" / "x.parquet", 7, root=tmp_path)
    manifest.finish()
    payload = json.loads(manifest.write(tmp_path / "m.json").read_text())
    assert payload["steps"][0]["rows_dropped"] == 3
    assert payload["steps"][0]["dropped"] == {"reason a": 2, "reason b": 1}
    assert payload["steps"][0]["seconds"] >= 0
    assert payload["outputs"]["clean.x"] == {"path": "lake/x.parquet", "rows": 7}
    assert payload["finished_at"] is not None


def test_manifest_records_step_even_when_it_fails() -> None:
    manifest = RunManifest()
    with pytest.raises(RuntimeError), manifest.step("clean", "boom", rows_in=1):
        raise RuntimeError("boom")
    assert [s.step for s in manifest.steps] == ["boom"]


def test_verify_csv_accepts_matching_file(project: PipelineConfig, raw_frame: pd.DataFrame) -> None:
    info = verify_csv(project.csv_path, sha256=project.source.sha256, expected_rows=len(raw_frame))
    assert info["rows"] == len(raw_frame) and info["columns"] == 21


def test_verify_csv_rejects_wrong_checksum_rows_and_columns(
    project: PipelineConfig, raw_frame: pd.DataFrame, tmp_path: Path
) -> None:
    with pytest.raises(DataVerificationError, match="SHA-256"):
        verify_csv(project.csv_path, sha256="0" * 64, expected_rows=len(raw_frame))
    with pytest.raises(DataVerificationError, match="rows"):
        verify_csv(project.csv_path, sha256=project.source.sha256, expected_rows=1)
    other = tmp_path / "other.csv"
    raw_frame.rename(columns={"price": "cost"}).to_csv(other, index=False)
    with pytest.raises(DataVerificationError, match="columns"):
        verify_csv(other, sha256=sha256_of(other), expected_rows=len(raw_frame))


def test_download_is_skipped_when_verified_copy_exists(project: PipelineConfig) -> None:
    # The URL points at example.invalid, so any real network attempt would fail the test.
    info = download_source(project)
    assert info["downloaded"] is False


def test_download_refuses_non_https(project: PipelineConfig) -> None:
    project.source.url = "http://example.invalid/x.csv"
    with pytest.raises(ValueError, match="https"):
        download_source(project, force=True)


def test_write_parquet_atomic_overwrites_and_leaves_no_temp(tmp_path: Path) -> None:
    target = tmp_path / "a" / "b.parquet"
    write_parquet_atomic(pd.DataFrame({"x": [1, 2]}), target)
    write_parquet_atomic(pd.DataFrame({"x": [3]}), target)
    assert pd.read_parquet(target)["x"].tolist() == [3]
    assert [p.name for p in target.parent.iterdir()] == ["b.parquet"]
