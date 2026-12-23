"""The whole pipeline on synthetic data: every stage, the manifest, reports and the CLI."""

from __future__ import annotations

import json

import joblib
import pandas as pd
from typer.testing import CliRunner

from housing_pipeline import __version__
from housing_pipeline.cli import STAGE_ORDER, Stage, app, run_stages

runner = CliRunner()


def test_all_stages_produce_layers_reports_and_model(built_project) -> None:
    config, manifest = built_project
    for path in (config.raw_path, config.clean_path, config.model_path):
        assert path.exists(), path
    assert sorted(p.stem for p in config.marts_dir.glob("*.parquet")) == [
        "bargain_listings",
        "grade_vs_price",
        "monthly_seasonality",
        "zipcode_price_per_sqm",
    ]
    for report in (
        "data_quality.md", "data_quality.json", "analytics.md", "model_report.md",
        "model_metrics.json", "mlflow_runs.md", "run_manifest.json",
    ):  # fmt: skip
        assert (config.reports_dir / report).stat().st_size > 0, report
    assert len(list(config.figures_dir.glob("*.png"))) == 9
    assert manifest.stages == ["ingest", "clean", "marts", "features", "train"]
    assert (config.mlflow_dir / "mlflow.db").exists()


def test_manifest_on_disk_matches_run(built_project) -> None:
    config, manifest = built_project
    latest = json.loads((config.reports_dir / "run_manifest.json").read_text())
    archived = json.loads((config.manifests_dir / f"run_{manifest.run_id}.json").read_text())
    assert latest == archived
    assert latest["run_id"] == manifest.run_id
    assert {s["stage"] for s in latest["steps"]} == {
        "ingest",
        "clean",
        "marts",
        "features",
        "train",
    }
    assert latest["outputs"]["clean.house_sales"]["rows"] == len(pd.read_parquet(config.clean_path))
    assert all(s["seconds"] >= 0 for s in latest["steps"])
    assert latest["total_seconds"] > 0


def test_quality_report_lists_drops_and_all_contracts(built_project) -> None:
    config, _ = built_project
    summary = json.loads((config.reports_dir / "data_quality.json").read_text())
    assert summary["rows_dropped_total"] == 5
    assert sum(summary["drop_reasons"].values()) == 5
    datasets = [v["dataset"] for v in summary["validations"]]
    assert datasets[:2] == ["raw.house_sales", "clean.house_sales"]
    assert len([d for d in datasets if d.startswith("marts.")]) == 4
    assert all(v["passed"] for v in summary["validations"])
    text = (config.reports_dir / "data_quality.md").read_text()
    assert "bedrooms > 11: 1" in text and "flagged, not dropped" in text


def test_model_metrics_are_complete_and_sane(built_project) -> None:
    config, _ = built_project
    metrics = json.loads((config.reports_dir / "model_metrics.json").read_text())
    assert set(metrics["splits"]) == {"time", "random"}
    for split in metrics["splits"].values():
        models = split["models"]
        assert {"mean_baseline", "ridge", "hist_gradient_boosting", "lightgbm", "xgboost"} <= set(
            models
        )
        for result in models.values():
            low, high = result["test_ci95"]["mae"]
            assert low <= result["test"]["mae"] <= high
        # Price depends on the features by construction, so real models must beat the mean.
        assert models["ridge"]["test"]["mae"] < models["mean_baseline"]["test"]["mae"]
        best_boosted = min(
            models[n]["test"]["mae"] for n in ("hist_gradient_boosting", "lightgbm", "xgboost")
        )
        assert best_boosted < models["mean_baseline"]["test"]["mae"]
    champion = metrics["champion"]
    time_models = metrics["splits"]["time"]["models"]
    assert champion["name"] == min(time_models, key=lambda n: time_models[n]["validation"]["mae"])
    assert len(champion["permutation_importance"]) == len(metrics["features"])
    assert 0.5 < champion["interval"]["test_coverage"] <= 1
    assert set(metrics["backtest"]["policies"]) >= {"Retrained monthly", "Frozen"}


def test_saved_model_bundle_round_trips(built_project) -> None:
    config, _ = built_project
    bundle = joblib.load(config.model_path)
    metadata = json.loads((config.models_dir / "price_model.json").read_text())
    assert bundle["metadata"] == metadata
    assert metadata["model_version"].startswith(metadata["model_name"])
    assert metadata["trained_rows"] == len(pd.read_parquet(config.clean_path))


def test_rerunning_data_stages_does_not_change_outputs(built_project) -> None:
    config, _ = built_project
    before = {
        p.name: pd.read_parquet(p) for p in [config.clean_path, *config.marts_dir.glob("*.parquet")]
    }
    run_stages(config, STAGE_ORDER[Stage.data])
    for path in [config.clean_path, *config.marts_dir.glob("*.parquet")]:
        pd.testing.assert_frame_equal(before[path.name], pd.read_parquet(path))


def test_cli_run_and_show_config(project) -> None:
    config_path = str(project.root / "config" / "pipeline.yaml")
    result = runner.invoke(app, ["run", "--stage", "data", "--config", config_path])
    assert result.exit_code == 0, result.output
    assert "reports/run_manifest.json" in result.output
    assert project.clean_path.exists() and not project.model_path.exists()

    shown = runner.invoke(app, ["show-config", "--config", config_path])
    assert shown.exit_code == 0
    assert json.loads(shown.output)["cleaning"]["max_bedrooms"] == 11

    assert runner.invoke(app, ["version"]).output.strip() == __version__


def test_cli_fails_loudly_when_a_stage_is_run_out_of_order(project) -> None:
    config_path = str(project.root / "config" / "pipeline.yaml")
    result = runner.invoke(app, ["run", "--stage", "marts", "--config", config_path])
    assert result.exit_code != 0
    assert isinstance(result.exception, FileNotFoundError)
    # The failed run still leaves a manifest behind for debugging.
    assert (project.reports_dir / "run_manifest.json").exists()
