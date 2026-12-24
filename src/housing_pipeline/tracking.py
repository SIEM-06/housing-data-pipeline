"""MLflow experiment tracking against a local SQLite store under ``mlruns/``.

MLflow 3.x put the plain-directory file store into maintenance mode and refuses
to start on it by default, so the store is ``mlruns/mlflow.db`` (SQLite) with
artefacts in ``mlruns/artifacts``. Nothing leaves the machine: telemetry is
disabled before MLflow is imported.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("DO_NOT_TRACK", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow
import pandas as pd


def tracking_uri(mlflow_dir: Path) -> str:
    return f"sqlite:///{(mlflow_dir / 'mlflow.db').as_posix()}"


def setup_experiment(mlflow_dir: Path, experiment_name: str) -> str:
    """Point MLflow at the local store and return the experiment id."""
    mlflow_dir.mkdir(parents=True, exist_ok=True)
    for noisy in ("alembic", "mlflow.store.db.utils", "sqlalchemy"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    mlflow.set_tracking_uri(tracking_uri(mlflow_dir))
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        artifacts = (mlflow_dir / "artifacts").resolve().as_uri()
        experiment_id = mlflow.create_experiment(experiment_name, artifact_location=artifacts)
    else:
        experiment_id = experiment.experiment_id
    mlflow.set_experiment(experiment_name)
    return experiment_id


def log_run(
    *,
    run_name: str,
    params: dict[str, Any],
    metrics: dict[str, float],
    tags: dict[str, str],
) -> str:
    """Record one model x split evaluation as an MLflow run; returns the run id."""
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.set_tags(tags)
        return run.info.run_id


def runs_table(experiment_id: str, pipeline_run_id: str) -> pd.DataFrame:
    """Read this pipeline run's MLflow runs back out of the store as a tidy table."""
    runs = mlflow.search_runs(
        experiment_ids=[experiment_id],
        filter_string=f"tags.pipeline_run_id = '{pipeline_run_id}'",
    )
    if runs.empty:
        return runs
    columns = {
        "tags.mlflow.runName": "run_name",
        "tags.model": "model",
        "tags.split": "split",
        "metrics.test_mae": "test_mae",
        "metrics.test_median_ape": "test_median_ape",
        "metrics.test_r2": "test_r2",
        "metrics.val_mae": "val_mae",
        "metrics.fit_seconds": "fit_seconds",
        "run_id": "mlflow_run_id",
    }
    table = runs.loc[:, list(columns)].rename(columns=columns)
    return table.sort_values(["split", "test_mae"], ascending=[True, True]).reset_index(drop=True)
