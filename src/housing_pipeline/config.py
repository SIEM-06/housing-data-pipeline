"""Typed, file-driven configuration.

Nothing in the pipeline hard-codes a path or a threshold: every stage receives a
:class:`PipelineConfig` built from ``config/pipeline.yaml`` (or the file named by
``--config`` / ``HOUSING_PIPELINE_CONFIG``).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

CONFIG_ENV_VAR = "HOUSING_PIPELINE_CONFIG"
DEFAULT_CONFIG_RELATIVE = Path("config") / "pipeline.yaml"


class _Strict(BaseModel):
    """Base model that rejects unknown keys so config typos fail loudly."""

    model_config = ConfigDict(extra="forbid")


class SourceConfig(_Strict):
    url: str
    sha256: str
    expected_rows: int = Field(gt=0)
    csv_path: Path


class PathsConfig(_Strict):
    lake_dir: Path
    reports_dir: Path
    models_dir: Path
    mlflow_dir: Path


class CleaningConfig(_Strict):
    min_net_sqm: float = Field(gt=0)
    max_net_sqm: float = Field(gt=0)
    min_net_to_gross: float = Field(ge=0, lt=1)
    max_rooms: int = Field(gt=0)
    max_total_floors: int = Field(gt=0)
    max_building_age: int = Field(gt=0)
    max_bathrooms: int = Field(gt=0)
    price_typo_factor: float = Field(gt=1)


class AnalyticsConfig(_Strict):
    bargain_ratio: float = Field(gt=0, lt=1)
    min_listings: int = Field(ge=1)


class ModellingConfig(_Strict):
    seed: int = 42
    n_threads: int = Field(default=2, ge=1)
    test_fraction: float = Field(gt=0, lt=1)
    validation_fraction: float = Field(gt=0, lt=1)
    cv_folds: int = Field(default=5, ge=2)
    bootstrap_samples: int = Field(ge=10)
    permutation_repeats: int = Field(ge=1)
    comparables: int = Field(default=10, ge=3)
    interval_level: float = Field(default=0.8, gt=0.5, lt=1)
    experiment_name: str
    models: dict[str, dict[str, Any]]


class PipelineConfig(_Strict):
    source: SourceConfig
    paths: PathsConfig
    cleaning: CleaningConfig
    analytics: AnalyticsConfig
    modelling: ModellingConfig
    #: Directory every relative path is resolved against. Not part of the YAML.
    root: Path = Field(default_factory=Path.cwd, exclude=True)

    # --- resolved locations -------------------------------------------------
    def resolve(self, path: Path) -> Path:
        """Return ``path`` as an absolute path under the project root."""
        return path if path.is_absolute() else (self.root / path)

    @property
    def csv_path(self) -> Path:
        return self.resolve(self.source.csv_path)

    @property
    def lake_dir(self) -> Path:
        return self.resolve(self.paths.lake_dir)

    @property
    def raw_path(self) -> Path:
        return self.lake_dir / "raw" / "listings.parquet"

    @property
    def clean_path(self) -> Path:
        return self.lake_dir / "clean" / "listings.parquet"

    @property
    def marts_dir(self) -> Path:
        return self.lake_dir / "marts"

    @property
    def manifests_dir(self) -> Path:
        return self.lake_dir / "_manifests"

    @property
    def reports_dir(self) -> Path:
        return self.resolve(self.paths.reports_dir)

    @property
    def figures_dir(self) -> Path:
        return self.reports_dir / "figures"

    @property
    def models_dir(self) -> Path:
        return self.resolve(self.paths.models_dir)

    @property
    def model_path(self) -> Path:
        return self.models_dir / "price_model.joblib"

    @property
    def mlflow_dir(self) -> Path:
        return self.resolve(self.paths.mlflow_dir)


def find_default_config(start: Path | None = None) -> Path:
    """Locate ``config/pipeline.yaml`` by walking up from ``start`` (default: cwd)."""
    env = os.environ.get(CONFIG_ENV_VAR)
    if env:
        return Path(env).expanduser().resolve()
    here = (start or Path.cwd()).resolve()
    for candidate in (here, *here.parents):
        path = candidate / DEFAULT_CONFIG_RELATIVE
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"No {DEFAULT_CONFIG_RELATIVE} found from {here} upwards. "
        f"Pass --config or set {CONFIG_ENV_VAR}."
    )


def load_config(path: Path | str | None = None, *, root: Path | None = None) -> PipelineConfig:
    """Load and validate the YAML config.

    ``root`` defaults to the parent of the ``config/`` directory that holds the file,
    which makes every command behave the same from any working directory.
    """
    config_path = Path(path).expanduser().resolve() if path else find_default_config()
    with config_path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if root is None:
        root = config_path.parent.parent if config_path.parent.name == "config" else Path.cwd()
    return PipelineConfig(**raw, root=Path(root).resolve())
