"""Shared fixtures: a small synthetic source file and a throw-away project around it.

No test touches the network or the real dataset. The synthetic sales follow the
real file's schema and include the same kinds of dirt (resold houses, impossible
room counts) so every cleaning rule has something to do.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from housing_pipeline.config import PipelineConfig, load_config
from housing_pipeline.io import sha256_of
from housing_pipeline.manifest import RunManifest

ZIPCODES = {
    "98001": (47.31, -122.27, 0.8),
    "98004": (47.62, -122.20, 1.9),
    "98052": (47.68, -122.12, 1.3),
    "98103": (47.67, -122.34, 1.5),
    "98118": (47.54, -122.27, 1.0),
}


def make_raw_frame(n: int = 600, seed: int = 7) -> pd.DataFrame:
    """Synthetic sales in the source schema, with a price that depends on the features."""
    rng = np.random.default_rng(seed)
    zips = rng.choice(list(ZIPCODES), size=n)
    lat = np.array([ZIPCODES[z][0] for z in zips]) + rng.normal(0, 0.01, n)
    long = np.array([ZIPCODES[z][1] for z in zips]) + rng.normal(0, 0.01, n)
    level = np.array([ZIPCODES[z][2] for z in zips])
    sqft_basement = rng.choice([0, 0, 300, 600], size=n)
    sqft_above = rng.integers(700, 3200, size=n)
    sqft_living = sqft_above + sqft_basement
    grade = rng.integers(5, 12, size=n)
    days = rng.integers(0, 390, size=n)
    dates = pd.Timestamp("2014-05-02") + pd.to_timedelta(days, unit="D")
    price = (
        level * (120 * sqft_living + 25_000 * grade) * (1 + days / 3000) * rng.lognormal(0, 0.1, n)
    )
    frame = pd.DataFrame(
        {
            "id": [str(1_000_000_000 + i) for i in range(n)],
            "date": dates.strftime("%Y%m%dT000000"),
            "price": np.round(price, -2),
            "bedrooms": rng.integers(1, 6, size=n),
            "bathrooms": rng.choice([1.0, 1.5, 2.0, 2.5, 3.0], size=n),
            "sqft_living": sqft_living,
            "sqft_lot": rng.integers(2_000, 12_000, size=n),
            "floors": rng.choice([1.0, 1.5, 2.0], size=n),
            "waterfront": (rng.random(n) < 0.02).astype("int64"),
            "view": rng.choice([0, 0, 0, 1, 2], size=n),
            "condition": rng.integers(2, 6, size=n),
            "grade": grade,
            "sqft_above": sqft_above,
            "sqft_basement": sqft_basement,
            "yr_built": rng.integers(1920, 2014, size=n),
            "yr_renovated": rng.choice([0, 0, 0, 2005], size=n),
            "zipcode": zips,
            "lat": lat.round(4),
            "long": long.round(4),
            "sqft_living15": rng.integers(900, 3000, size=n),
            "sqft_lot15": rng.integers(2_000, 10_000, size=n),
        }
    )
    frame = frame.astype({"bedrooms": "int64", "grade": "int64", "condition": "int64"})
    frame = frame.astype({"id": "str", "date": "str", "zipcode": "str"})
    # Known dirt, mirroring the real file:
    frame.loc[0, "bedrooms"] = 0  # no bedrooms
    frame.loc[1, "bedrooms"] = 33  # the famous typo
    frame.loc[2, "bathrooms"] = 0.0  # no bathroom
    resale = frame.loc[[3, 4]].copy()  # two houses sold a second time, later and dearer
    resale["date"] = "20150520T000000"
    resale["price"] = resale["price"] + 50_000
    frame.loc[[3, 4], "date"] = "20140601T000000"
    return pd.concat([frame, resale], ignore_index=True)


TEST_CONFIG = {
    "source": {
        "url": "https://example.invalid/kc_house_data.csv",
        "sha256": "",
        "expected_rows": 0,
        "csv_path": "data/kc_house_data.csv",
    },
    "paths": {
        "lake_dir": "lake",
        "reports_dir": "reports",
        "models_dir": "models",
        "mlflow_dir": "mlruns",
    },
    "cleaning": {
        "min_bedrooms": 1,
        "max_bedrooms": 11,
        "min_bathrooms": 0.5,
        "resale_keep": "last",
        "outlier_iqr_multiplier": 3.0,
    },
    "analytics": {"bargain_ratio": 0.9, "min_zipcode_sales": 5},
    "modelling": {
        "seed": 42,
        "n_threads": 1,
        "test_fraction": 0.2,
        "validation_fraction": 0.2,
        "comparables": 5,
        "interval_level": 0.8,
        "backtest_warmup_months": 4,
        "backtest_freeze": "2014-12-01",
        "bootstrap_samples": 50,
        "permutation_repeats": 1,
        "experiment_name": "test",
        "models": {
            "ridge": {"alpha": 1.0},
            "hist_gradient_boosting": {"max_iter": 30, "learning_rate": 0.1},
            "lightgbm": {"n_estimators": 30, "learning_rate": 0.1, "num_leaves": 15},
            "xgboost": {"n_estimators": 30, "learning_rate": 0.1, "max_depth": 4},
        },
    },
}


def write_project(root: Path, raw: pd.DataFrame) -> PipelineConfig:
    """Create ``root/config/pipeline.yaml`` and ``root/data/*.csv`` and load the config."""
    csv_path = root / "data" / "kc_house_data.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    raw.to_csv(csv_path, index=False)
    config = yaml.safe_load(yaml.safe_dump(TEST_CONFIG))
    config["source"]["sha256"] = sha256_of(csv_path)
    config["source"]["expected_rows"] = len(raw)
    config_path = root / "config" / "pipeline.yaml"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return load_config(config_path)


@pytest.fixture(scope="session")
def raw_frame() -> pd.DataFrame:
    return make_raw_frame()


@pytest.fixture
def project(tmp_path: Path, raw_frame: pd.DataFrame) -> PipelineConfig:
    """A fresh, empty project directory with config and source CSV."""
    return write_project(tmp_path, raw_frame)


@pytest.fixture
def manifest() -> RunManifest:
    return RunManifest()


@pytest.fixture(scope="session")
def built_project(tmp_path_factory: pytest.TempPathFactory, raw_frame: pd.DataFrame):
    """A project on which every stage has been run once (shared, read-only)."""
    from housing_pipeline.cli import STAGE_ORDER, Stage, run_stages

    config = write_project(tmp_path_factory.mktemp("built"), raw_frame)
    run_manifest = run_stages(config, STAGE_ORDER[Stage.all])
    return config, run_manifest


@pytest.fixture(scope="session")
def clean_frame(built_project) -> pd.DataFrame:
    config, _ = built_project
    return pd.read_parquet(config.clean_path)


@pytest.fixture(scope="session")
def features_frame(built_project) -> pd.DataFrame:
    """The clean rows plus their comparable-sale features: what the models are fitted on."""
    config, _ = built_project
    return pd.read_parquet(config.features_path)
