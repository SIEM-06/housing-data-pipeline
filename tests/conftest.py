"""Shared fixtures: a small synthetic source file and a throw-away project around it.

No test touches the network or the real dataset. The synthetic listings follow the real
file's columns and include the same kinds of dirt (a 114-room flat, prices with a missing
digit, one flat posted by two offices) so every cleaning rule has something to do.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from housing_pipeline.config import PipelineConfig, load_config
from housing_pipeline.download import EXPECTED_COLUMNS
from housing_pipeline.io import sha256_of
from housing_pipeline.manifest import RunManifest

#: district, neighbourhood, price per m² in lira. The last one has no border on the map.
PLACES = [
    ("Kadıköy", "Göztepe", 210_000),
    ("Kadıköy", "Fenerbahçe", 300_000),
    ("Beşiktaş", "Akat", 350_000),
    ("Üsküdar", "Altunizade", 200_000),
    ("Maltepe", "Zümrütevler", 90_000),
    ("Esenyurt", "Fatih", 32_000),
    ("Beylikdüzü", "Kavaklı", 45_000),
    ("Kadıköy", "Uydurma", 150_000),
]


def make_raw_frame(n: int = 700, offices: int = 70, seed: int = 7) -> pd.DataFrame:
    """Synthetic listings in the source schema, priced from their features."""
    rng = np.random.default_rng(seed)
    where = rng.integers(0, len(PLACES), n)
    level = np.array([p[2] for p in PLACES])[where]
    office = rng.integers(0, offices, n)
    net = rng.integers(45, 190, n).astype(float)
    age = rng.integers(0, 45, n)
    rooms = np.clip((net // 40).astype(int), 1, 5)
    per_sqm = level * np.exp(-0.01 * age) * rng.lognormal(0, 0.08, n)
    missing = rng.random(n) < 0.3
    frame = pd.DataFrame(
        {
            "listing_id": [f"{40000 + o}-{i + 1}" for i, o in enumerate(office)],
            "price": (np.round(per_sqm * net, -4)).astype("int64"),
            "district": [PLACES[w][0] for w in where],
            "neighborhood": [PLACES[w][1] for w in where],
            "rooms": rooms,
            "halls": 1,
            "total_rooms": rooms + 1,
            "gross_sqm": np.round(net * 1.2),
            "net_sqm": net,
            "floor": np.where(missing, np.nan, rng.integers(1, 9, n)),
            "floor_category": np.where(missing, "Garden Floor", None),
            "total_floors": rng.integers(3, 12, n).astype(float),
            "building_age": age,
            "building_type": "Reinforced Concrete",
            "building_condition": None,
            "heating_type": rng.choice(["Combi Boiler", "Central", "Not Specified"], n),
            "fuel_type": "Natural Gas",
            "bathroom_count": rng.integers(1, 3, n).astype(float),
            "furnished": rng.choice(["Unfurnished", "Furnished"], n, p=[0.9, 0.1]),
            "usage_status": rng.choice(["Vacant", "Tenant-occupied"], n),
            "is_in_complex": rng.integers(0, 2, n),
            "complex_name": None,
            "orientation": rng.choice(["South", "North, East", None], n),
            "maintenance_fee": np.nan,
            "credit_eligible": "Eligible",
            "deed_status": rng.choice(["Condominium Title", "Shared Title"], n),
            "exchange": "No",
            "last_updated": "2026-03-10",
            "scraped_at": "2026-03-14T20:38:29",
        }
    )
    # Known dirt, mirroring the real file:
    frame.loc[0, "rooms"] = 114
    frame.loc[1, "net_sqm"] = 1.0
    frame.loc[2, "total_floors"] = 450.0
    frame.loc[3, "price"] = frame.loc[3, "price"] // 100  # digits missing
    frame.loc[4, "price"] = frame.loc[4, "price"] * 100  # digits too many
    frame.loc[5, "bathroom_count"] = 21.0  # set to unknown, not dropped
    twin = frame.loc[[6]].assign(listing_id="99999-1", price=frame.loc[6, "price"] + 50_000)
    frame = pd.concat([frame, twin], ignore_index=True)
    frame["price_per_sqm"] = (frame["price"] / frame["net_sqm"]).round(2)
    return frame.loc[:, list(EXPECTED_COLUMNS)]


TEST_CONFIG = {
    "source": {
        "url": "https://example.invalid/listings.csv",
        "sha256": "",
        "expected_rows": 0,
        "csv_path": "data/listings.csv",
    },
    "paths": {
        "lake_dir": "lake",
        "reports_dir": "reports",
        "models_dir": "models",
        "mlflow_dir": "mlruns",
    },
    "cleaning": {
        "min_net_sqm": 20,
        "max_net_sqm": 600,
        "min_net_to_gross": 0.4,
        "max_rooms": 12,
        "max_total_floors": 70,
        "max_building_age": 150,
        "max_bathrooms": 10,
        "price_typo_factor": 5,
    },
    "analytics": {"bargain_ratio": 0.8, "min_listings": 5},
    "modelling": {
        "seed": 42,
        "n_threads": 1,
        "test_fraction": 0.2,
        "validation_fraction": 0.2,
        "cv_folds": 3,
        "comparables": 5,
        "interval_level": 0.8,
        "bootstrap_samples": 50,
        "permutation_repeats": 1,
        "experiment_name": "test",
        "models": {
            "ridge": {"alpha": 1.0},
            "lightgbm": {"n_estimators": 30, "learning_rate": 0.1, "num_leaves": 15},
            "xgboost": {"n_estimators": 40, "learning_rate": 0.1, "max_depth": 4},
        },
    },
}


def write_project(root: Path, raw: pd.DataFrame) -> PipelineConfig:
    """Create ``root/config/pipeline.yaml`` and ``root/data/*.csv`` and load the config."""
    csv_path = root / "data" / "listings.csv"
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
def raw_frame(tmp_path_factory: pytest.TempPathFactory) -> pd.DataFrame:
    """The synthetic listings as the ingest stage reads them from disk."""
    from housing_pipeline.stages import read_source_csv

    path = tmp_path_factory.mktemp("source") / "listings.csv"
    make_raw_frame().to_csv(path, index=False)
    return read_source_csv(path)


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
