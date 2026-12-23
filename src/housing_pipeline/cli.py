"""Command-line entry point: ``housing-pipeline``."""

from __future__ import annotations

import json
import shutil
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer

from housing_pipeline import __version__
from housing_pipeline.config import PipelineConfig, load_config
from housing_pipeline.logging_utils import configure_logging, get_logger
from housing_pipeline.manifest import RunManifest

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Raw house sales -> validated Parquet lake -> DuckDB marts -> price model.",
)
log = get_logger("cli")


class Stage(StrEnum):
    ingest = "ingest"
    clean = "clean"
    marts = "marts"
    features = "features"
    train = "train"
    data = "data"  # ingest + clean + marts + features
    all = "all"  # data + train


STAGE_ORDER: dict[Stage, list[Stage]] = {
    Stage.ingest: [Stage.ingest],
    Stage.clean: [Stage.clean],
    Stage.marts: [Stage.marts],
    Stage.features: [Stage.features],
    Stage.train: [Stage.train],
    Stage.data: [Stage.ingest, Stage.clean, Stage.marts, Stage.features],
    Stage.all: [Stage.ingest, Stage.clean, Stage.marts, Stage.features, Stage.train],
}

ConfigOption = Annotated[
    Path | None,
    typer.Option("--config", "-c", help="Path to pipeline.yaml (default: ./config/pipeline.yaml)."),
]


def _update_quality(config: PipelineConfig, validations: list) -> None:
    """Add later contract results to the data-quality report written by the clean stage."""
    from housing_pipeline.io import write_text
    from housing_pipeline.quality import render_quality_report

    path = config.reports_dir / "data_quality.json"
    if not path.exists():
        return
    summary = json.loads(path.read_text(encoding="utf-8"))
    checked = {v.dataset for v in validations}
    kept = [v for v in summary["validations"] if v["dataset"] not in checked]
    summary["validations"] = kept + [v.to_dict() for v in validations]
    write_text(path, json.dumps(summary, indent=2, default=str))
    write_text(config.reports_dir / "data_quality.md", render_quality_report(summary, config))


def run_stages(config: PipelineConfig, stages: list[Stage]) -> RunManifest:
    """Run the given stages in order and return the manifest (also written to disk)."""
    manifest = RunManifest(stages=[s.value for s in stages])
    try:
        for stage in stages:
            log.info("stage.start", stage=stage.value, run_id=manifest.run_id)
            if stage is Stage.ingest:
                from housing_pipeline.stages import run_ingest

                run_ingest(config, manifest)
            elif stage is Stage.clean:
                from housing_pipeline.quality import build_quality_summary, write_quality_report
                from housing_pipeline.stages import run_clean

                out = run_clean(config, manifest)
                summary = build_quality_summary(
                    out["raw_frame"], out["clean_frame"], [out["raw"], out["clean"]],
                    out["outliers"], manifest,
                )  # fmt: skip
                write_quality_report(summary, config)
            elif stage is Stage.marts:
                from housing_pipeline.analytics import run_marts

                out = run_marts(config, manifest)
                _update_quality(config, out["validations"])
            elif stage is Stage.features:
                from housing_pipeline.stages import run_features

                _update_quality(config, [run_features(config, manifest)])
            elif stage is Stage.train:
                from housing_pipeline.modelling import run_train

                run_train(config, manifest)
            log.info("stage.done", stage=stage.value)
    finally:
        manifest.finish()
        written = manifest.write(config.manifests_dir / f"run_{manifest.run_id}.json")
        config.reports_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(written, config.reports_dir / "run_manifest.json")
    return manifest


@app.command()
def run(
    stage: Annotated[Stage, typer.Option("--stage", "-s", help="Stage(s) to run.")] = Stage.all,
    config_path: ConfigOption = None,
    json_logs: Annotated[bool, typer.Option("--json-logs", help="Force JSON log lines.")] = False,
) -> None:
    """Run one stage, the data stages (`data`) or everything (`all`)."""
    configure_logging(json_logs=True if json_logs else None)
    config = load_config(config_path)
    manifest = run_stages(config, STAGE_ORDER[stage])
    typer.echo(
        f"run {manifest.run_id}: {len(manifest.steps)} steps in "
        f"{sum(s.seconds for s in manifest.steps):.1f}s -> reports/run_manifest.json"
    )


@app.command()
def download(
    config_path: ConfigOption = None,
    force: Annotated[bool, typer.Option("--force", help="Re-download even if present.")] = False,
) -> None:
    """Download and verify the source CSV (URL and SHA-256 come from the config)."""
    from housing_pipeline.download import download_source

    configure_logging()
    typer.echo(json.dumps(download_source(load_config(config_path), force=force), indent=2))


@app.command()
def show_config(config_path: ConfigOption = None) -> None:
    """Print the resolved configuration."""
    config = load_config(config_path)
    typer.echo(json.dumps(config.model_dump(mode="json"), indent=2))


@app.command()
def version() -> None:
    """Print the package version."""
    typer.echo(__version__)


if __name__ == "__main__":  # pragma: no cover
    app()
