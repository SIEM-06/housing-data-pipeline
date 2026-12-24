"""Train stage: spreadsheet baselines vs gradient boosting, tested in three ways.

For each split (new estate offices, random, new neighbourhoods) and each model:

1. fit on one part of the training rows, score on the validation part (used only to
   choose the champion, so the test set never picks a model);
2. refit on all training rows, score once on the test rows, with bootstrap intervals;
3. log parameters, metrics and tags to MLflow.

The champion is the model with the lowest validation MAE on the office split. It is
analysed further (price bands, districts, permutation importance, price range), then
refitted on every clean row and saved for the API.
"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import UTC, datetime
from typing import Any

import joblib
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter
from sklearn.inspection import permutation_importance
from threadpoolctl import threadpool_limits

from housing_pipeline import __version__, plotting, tracking
from housing_pipeline.comps import COMP_INPUTS, ComparableListings
from housing_pipeline.config import PipelineConfig
from housing_pipeline.evaluation import (
    bootstrap_ci,
    paired_mae_difference,
    regression_metrics,
    residuals_by_group,
    residuals_by_price_band,
)
from housing_pipeline.features import (
    AREA,
    AREA_FEATURES,
    FEATURE_COLUMNS,
    FLAT_FEATURES,
    LOCATION_FEATURES,
    MODEL_LABELS,
    TARGET,
    available_models,
    build_model,
    feature_frame,
)
from housing_pipeline.intervals import PriceInterval
from housing_pipeline.io import write_text
from housing_pipeline.logging_utils import get_logger
from housing_pipeline.manifest import RunManifest
from housing_pipeline.splits import SPLIT_KINDS, Split, make_split, office_folds

log = get_logger("modelling")

HEADLINE = "office"
DISPLAY_COLUMNS = [
    "district", "neighborhood", "price", "net_sqm", "layout", "floor", "building_age", "heating",
    "in_complex", "lat", "long",
]  # fmt: skip


def data_fingerprint(frame: pd.DataFrame) -> str:
    """Short, deterministic hash of the training data (part of the model version)."""
    hashed = pd.util.hash_pandas_object(frame, index=False).to_numpy()
    return hashlib.sha256(hashed.tobytes()).hexdigest()[:8]


def _fit_predict(name: str, config: PipelineConfig, train: pd.DataFrame, test: pd.DataFrame) -> Any:
    cfg = config.modelling
    model = build_model(
        name, cfg.models, cfg.seed, n_threads=cfg.n_threads, comparables=cfg.comparables
    )
    started = time.perf_counter()
    # Capping every thread pool keeps fit times predictable when the machine is shared.
    with threadpool_limits(limits=cfg.n_threads):
        model.fit(feature_frame(train), train[TARGET])
        seconds = time.perf_counter() - started
        predictions = model.predict(feature_frame(test))
    return model, predictions, seconds


def evaluate_split(
    split: Split, config: PipelineConfig, pipeline_run_id: str
) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, Any]]:
    """Run every model on one split; returns (results, test predictions, fitted models)."""
    cfg = config.modelling
    inner = make_split(split.name, split.train, cfg.validation_fraction, seed=cfg.seed + 1)
    results: dict[str, Any] = {}
    predictions: dict[str, np.ndarray] = {}
    fitted: dict[str, Any] = {}
    y_test = split.test[TARGET].to_numpy()
    offices = split.test["seller"]
    for name in available_models(cfg.models):
        _, val_pred, _ = _fit_predict(name, config, inner.train, inner.test)
        val = regression_metrics(inner.test[TARGET], val_pred)
        model, test_pred, seconds = _fit_predict(name, config, split.train, split.test)
        test = regression_metrics(y_test, test_pred)
        ci = bootstrap_ci(
            y_test, test_pred, offices, n_samples=cfg.bootstrap_samples, seed=cfg.seed
        )
        results[name] = {
            "label": MODEL_LABELS[name],
            "validation": val,
            "test": test,
            "test_ci95": ci,
            "fit_seconds": round(seconds, 3),
        }
        predictions[name] = test_pred
        fitted[name] = model
        base = name.removesuffix("_no_location").removesuffix("_no_comps")
        tracking.log_run(
            run_name=f"{name}__{split.name}",
            params={"model": name, "split": split.name, "seed": cfg.seed,
                    "n_train": len(split.train), "n_test": len(split.test),
                    **{f"hp_{k}": v for k, v in cfg.models.get(base, {}).items()}},
            metrics={"val_mae": val["mae"], "val_median_ape": val["median_ape"],
                     "val_r2": val["r2"], "test_mae": test["mae"],
                     "test_median_ape": test["median_ape"], "test_r2": test["r2"],
                     "test_bias_pct": test["bias_pct"], "fit_seconds": seconds},
            tags={"model": name, "split": split.name, "pipeline_run_id": pipeline_run_id,
                  "package_version": __version__},
        )  # fmt: skip
        log.info(
            "train.model", split=split.name, model=name, val_mae=round(val["mae"]),
            test_mae=round(test["mae"]), test_r2=round(test["r2"], 4), seconds=round(seconds, 2),
        )  # fmt: skip
    return results, predictions, fitted


def fit_comparables(train: pd.DataFrame, config: PipelineConfig) -> ComparableListings:
    level = np.log(train[TARGET] / train[AREA])
    return ComparableListings(config.modelling.comparables).fit(train[COMP_INPUTS], level)


def range_inputs(flats: pd.DataFrame, comps: ComparableListings) -> pd.DataFrame:
    """What the width of the price range may depend on: the flat and its comparables."""
    numeric = flats[[*AREA_FEATURES, *FLAT_FEATURES, *LOCATION_FEATURES]]
    return numeric.join(comps.transform(flats[COMP_INPUTS]))


def out_of_fold(
    name: str, config: PipelineConfig, listings: pd.DataFrame
) -> tuple[pd.Series, pd.DataFrame]:
    """(estimates, range inputs) for every listing, each from a model that never saw its office."""
    estimates, inputs = [], []
    for learn, check in office_folds(listings, config.modelling.cv_folds):
        known, unseen = listings.iloc[learn], listings.iloc[check]
        _, estimate, _ = _fit_predict(name, config, known, unseen)
        estimates.append(pd.Series(estimate, index=unseen.index))
        inputs.append(range_inputs(unseen, fit_comparables(known, config)))
    return pd.concat(estimates).loc[listings.index], pd.concat(inputs).loc[listings.index]


def fit_interval(
    listings: pd.DataFrame, estimate: pd.Series, inputs: pd.DataFrame, config: PipelineConfig
) -> PriceInterval:
    """Learn the price range from how wrong the recipe is on offices it has not seen."""
    cfg = config.modelling
    return PriceInterval.fit(
        inputs, np.log(listings[TARGET] / estimate).to_numpy(), listings["seller"],
        level=cfg.interval_level, seed=cfg.seed, n_threads=cfg.n_threads,
    )  # fmt: skip


def neighbourhood_levels(clean: pd.DataFrame) -> list[dict[str, Any]]:
    """Listings and median price per m² per neighbourhood, for the map."""
    grouped = clean.groupby(["district", "neighborhood"], sort=True)
    table = grouped.agg(
        listings=("price", "size"), median_per_sqm=("price_per_sqm", "median"),
        lat=("lat", "first"), long=("long", "first"),
    ).reset_index()  # fmt: skip
    table["median_per_sqm"] = table["median_per_sqm"].round(-2)
    return table.to_dict(orient="records")


def run_train(config: PipelineConfig, manifest: RunManifest) -> dict[str, Any]:
    """``lake/clean`` -> metrics, figures, MLflow runs and ``models/price_model.joblib``."""
    if not config.clean_path.exists():
        raise FileNotFoundError(f"{config.clean_path} not found. Run the clean stage first.")
    cfg = config.modelling
    clean = pd.read_parquet(config.clean_path)
    experiment_id = tracking.setup_experiment(config.mlflow_dir, cfg.experiment_name)

    splits: dict[str, Split] = {}
    results: dict[str, Any] = {}
    predictions: dict[str, dict[str, np.ndarray]] = {}
    fitted: dict[str, dict[str, Any]] = {}
    for kind in SPLIT_KINDS:
        with manifest.step("train", f"evaluate_{kind}_split", rows_in=len(clean)) as step:
            split = make_split(kind, clean, cfg.test_fraction, seed=cfg.seed)
            splits[kind] = split
            results[kind], predictions[kind], fitted[kind] = evaluate_split(
                split, config, manifest.run_id
            )
            step.rows_out = len(clean)
            step.details = {"train_rows": len(split.train), "test_rows": len(split.test),
                            "models": len(results[kind])}  # fmt: skip

    headline = results[HEADLINE]
    champion = min(headline, key=lambda n: headline[n]["validation"]["mae"])
    test = splits[HEADLINE].test
    y_test = test[TARGET].to_numpy()
    champion_pred = predictions[HEADLINE][champion]
    log.info("train.champion", model=champion)

    with manifest.step("train", "champion_analysis") as step:
        bands = residuals_by_price_band(y_test, champion_pred)
        districts = residuals_by_group(test["district"], y_test, champion_pred, min_rows=50)
        comparisons = {
            other: paired_mae_difference(
                y_test, champion_pred, predictions[HEADLINE][other], test["seller"],
                n_samples=cfg.bootstrap_samples, seed=cfg.seed,
            )
            for other in headline if other != champion
        }  # fmt: skip
        with threadpool_limits(limits=cfg.n_threads):
            importance = permutation_importance(
                fitted[HEADLINE][champion], feature_frame(test), y_test,
                scoring="neg_mean_absolute_error", n_repeats=cfg.permutation_repeats,
                random_state=cfg.seed, n_jobs=1,
            )  # fmt: skip
        importance_table = (
            pd.DataFrame({"feature": FEATURE_COLUMNS,
                          "mae_increase": importance.importances_mean,
                          "std": importance.importances_std})
            .query("feature != 'seller'")  # not read when a price is predicted
            .sort_values("mae_increase", ascending=False)
            .reset_index(drop=True)
        )  # fmt: skip
        step.details = {"champion": champion}

    with manifest.step("train", "price_range", rows_in=len(clean)) as step:
        train = splits[HEADLINE].train
        measured = evaluate_interval(
            fit_interval(train, *out_of_fold(champion, config, train), config),
            range_inputs(test, fit_comparables(train, config)), y_test, champion_pred,
        )  # fmt: skip
        estimate, inputs = out_of_fold(champion, config, clean)
        final_interval = fit_interval(clean, estimate, inputs, config)
        spreadsheet, _ = out_of_fold("neighbourhood_median", config, clean)
        cross_validation = {
            label: regression_metrics(clean[TARGET], values)
            | {"ci95": bootstrap_ci(clean[TARGET], values, clean["seller"],
                                    n_samples=cfg.bootstrap_samples, seed=cfg.seed)}
            for label, values in ((champion, estimate), ("neighbourhood_median", spreadsheet))
        }  # fmt: skip
        step.details = {"test_coverage": measured["test_coverage"]}

    with manifest.step("train", "refit_and_save_model", rows_in=len(clean)) as step:
        final_model, _, _ = _fit_predict(champion, config, clean, clean.head(1))
        version = f"{champion}-{__version__}-{data_fingerprint(clean)}"
        metadata = {
            "model_version": version,
            "model_name": champion,
            "model_label": MODEL_LABELS[champion],
            "package_version": __version__,
            "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "trained_rows": len(clean),
            "features": FEATURE_COLUMNS,
            "price_level": "asking prices, March 2026",
            "evaluation": {"split": "office cross-validation", **cross_validation[champion]},
            "interval": measured,
        }
        config.models_dir.mkdir(parents=True, exist_ok=True)
        bundle = {
            "model": final_model,
            "interval": final_interval,
            "comps": fit_comparables(clean, config),
            "listings": clean[DISPLAY_COLUMNS].reset_index(drop=True),
            "neighbourhoods": neighbourhood_levels(clean),
            "metadata": metadata,
        }
        joblib.dump(bundle, config.model_path, compress=3)
        write_text(config.models_dir / "price_model.json", json.dumps(metadata, indent=2))
        step.rows_out = len(clean)
        step.details = {"model_version": version}
    manifest.add_output("model", config.model_path, len(clean), root=config.root)

    summary = {
        "generated_by": "housing-pipeline run --stage train",
        "seed": cfg.seed,
        "rows": len(clean),
        "features": FEATURE_COLUMNS,
        "splits": {
            kind: {
                "description": splits[kind].description,
                "train_rows": len(splits[kind].train),
                "test_rows": len(splits[kind].test),
                "test_median_price": float(splits[kind].test[TARGET].median()),
                "models": results[kind],
            }
            for kind in SPLIT_KINDS
        },
        "cross_validation": {"folds": cfg.cv_folds, "models": cross_validation},
        "champion": {
            "name": champion,
            "label": MODEL_LABELS[champion],
            "selected_by": "lowest validation MAE on the office split",
            "model_version": version,
            "residuals_by_price_band": bands.to_dict(orient="records"),
            "residuals_by_district": districts.to_dict(orient="records"),
            "paired_mae_difference_vs": comparisons,
            "permutation_importance": importance_table.to_dict(orient="records"),
            "interval": measured,
        },
    }
    with manifest.step("train", "reports_and_figures") as step:
        write_text(config.reports_dir / "model_metrics.json", json.dumps(summary, indent=2))
        figures = [
            _fig_model_comparison(summary, config),
            _fig_splits(summary, config),
            _fig_residual_bands(bands, summary, config),
            _fig_districts(districts, summary, config),
            _fig_importance(importance_table, summary, config),
        ]
        table = tracking.runs_table(experiment_id, manifest.run_id)
        write_text(config.reports_dir / "mlflow_runs.md", _render_mlflow_table(table, config))
        write_text(config.reports_dir / "model_report.md", render_model_report(summary))
        step.details = {"figures": [p.name for p in figures], "mlflow_runs": len(table)}
    return summary


def evaluate_interval(
    interval: PriceInterval, inputs: pd.DataFrame, actual: np.ndarray, estimate: np.ndarray
) -> dict[str, Any]:
    """Share of test listings inside their range, overall and by estimated price."""
    low, high = interval.predict(inputs, estimate)
    inside, width = (actual >= low) & (actual <= high), (high - low) / estimate
    fifth = pd.qcut(estimate, 5, labels=False)
    return {
        "level": interval.level,
        "test_coverage": float(inside.mean()),
        "median_width": float(np.median(width)),
        "too_low": float((actual > high).mean()),
        "too_high": float((actual < low).mean()),
        "coverage_by_estimate_fifth": [float(inside[fifth == i].mean()) for i in range(5)],
        "width_by_estimate_fifth": [float(np.median(width[fifth == i])) for i in range(5)],
    }


# --------------------------------------------------------------------------- figures

SPLIT_LABELS = {
    "random": "Random listings",
    "office": "New estate offices",
    "neighbourhood": "New neighbourhoods",
}


def _fig_model_comparison(summary: dict[str, Any], config: PipelineConfig) -> Any:
    models = summary["splits"][HEADLINE]["models"]
    names = sorted(models, key=lambda n: models[n]["test"]["mae"], reverse=True)
    mae = np.array([models[n]["test"]["mae"] for n in names])
    low, high = np.array([models[n]["test_ci95"]["mae"] for n in names]).T
    colors = [
        plotting.BLUE if n == summary["champion"]["name"] else plotting.NEUTRAL for n in names
    ]
    fig, ax = plotting.new_figure(8.6, 4.6)
    ax.barh([models[n]["label"] for n in names], mae, color=colors, height=0.66,
            xerr=[mae - low, high - mae], error_kw={"ecolor": plotting.INK, "lw": 1})  # fmt: skip
    for i, (value, end) in enumerate(zip(mae, high, strict=True)):
        ax.text(end + mae.max() * 0.012, i, plotting.lira(value), va="center", fontsize=9,
                color=plotting.INK)  # fmt: skip
    ax.xaxis.set_major_formatter(FuncFormatter(plotting.lira))
    ax.set_xlim(0, high.max() * 1.14)
    ax.set_xlabel("Mean absolute error (lower is better; whiskers = 95% interval)")
    ax.set_title("Error on listings of estate offices the model has never seen")
    ax.grid(axis="y", visible=False)
    return plotting.save(fig, config.figures_dir / "model_comparison.png")


def _fig_splits(summary: dict[str, Any], config: PipelineConfig) -> Any:
    kinds = list(SPLIT_LABELS)
    fig, ax = plotting.new_figure(8.0, 4.4)
    x, width = np.arange(len(kinds)), 0.36
    series = (
        ("neighbourhood_median", plotting.NEUTRAL),
        (summary["champion"]["name"], plotting.BLUE),
    )
    for shift, (name, color) in zip((-width / 2, width / 2), series, strict=True):
        values = [summary["splits"][k]["models"][name]["test"]["median_ape"] * 100 for k in kinds]
        bars = ax.bar(x + shift, values, width - 0.03, color=color, label=MODEL_LABELS[name])
        ax.bar_label(bars, fmt="%.1f%%", padding=3, color=plotting.INK, fontsize=9.5)
    ax.set_xticks(x, [SPLIT_LABELS[k] for k in kinds])
    ax.set_ylabel("Median error (%)")
    ax.set_title("The same model under three tests, easiest first")
    ax.grid(axis="x", visible=False)
    ax.margins(y=0.2)
    ax.legend(loc="upper left")
    return plotting.save(fig, config.figures_dir / "model_split_comparison.png")


def _fig_residual_bands(
    bands: pd.DataFrame, summary: dict[str, Any], config: PipelineConfig
) -> Any:
    fig, ax = plotting.new_figure(7.8, 4.3)
    bars = ax.bar(bands["price_band"], bands["median_ape"] * 100, color=plotting.BLUE, width=0.62)
    pairs = zip(bands["median_ape"], bands["n"], strict=True)
    ax.bar_label(bars, padding=3, color=plotting.INK, fontsize=9,
                 labels=[f"{m * 100:.1f}%\nn={n:,}" for m, n in pairs])  # fmt: skip
    ax.set_ylabel("Median error (%)")
    ax.set_xlabel("Asking price")
    ax.set_title(f"Error by price band, office split ({summary['champion']['label']})")
    ax.grid(axis="x", visible=False)
    ax.margins(y=0.22)
    return plotting.save(fig, config.figures_dir / "model_residuals_by_band.png")


def _fig_districts(districts: pd.DataFrame, summary: dict[str, Any], config: PipelineConfig) -> Any:
    shown = districts.iloc[::-1]
    fig, ax = plotting.new_figure(7.8, max(2.5, 0.27 * len(shown) + 1))
    bars = ax.barh(shown["group"], shown["median_ape"] * 100, color=plotting.BLUE, height=0.68)
    ax.bar_label(bars, fmt="%.0f%%", padding=3, fontsize=8.5, color=plotting.INK)
    ax.set_xlabel("Median error (%)")
    ax.set_title("Error by district (at least 50 test listings)")
    ax.grid(axis="y", visible=False)
    return plotting.save(fig, config.figures_dir / "model_error_by_district.png")


def _fig_importance(table: pd.DataFrame, summary: dict[str, Any], config: PipelineConfig) -> Any:
    shown = table.head(12).iloc[::-1]
    fig, ax = plotting.new_figure(7.8, 4.8)
    ax.barh(shown["feature"], shown["mae_increase"], xerr=shown["std"], color=plotting.BLUE,
            height=0.66, error_kw={"ecolor": plotting.INK, "lw": 1})  # fmt: skip
    ax.xaxis.set_major_formatter(FuncFormatter(plotting.lira))
    ax.set_xlabel("Increase in test error when the column is shuffled")
    ax.set_title(f"What the model relies on ({summary['champion']['label']})")
    ax.grid(axis="y", visible=False)
    return plotting.save(fig, config.figures_dir / "model_permutation_importance.png")


# --------------------------------------------------------------------------- reports


def _render_mlflow_table(table: pd.DataFrame, config: PipelineConfig) -> str:
    lines = [
        "# MLflow runs",
        "",
        f"Exported from the local MLflow store (`{config.paths.mlflow_dir.as_posix()}/mlflow.db`, "
        f"experiment `{config.modelling.experiment_name}`) for the latest pipeline run. "
        "Browse all runs with `make mlflow-ui`. Do not edit by hand.",
        "",
        "| Run | Split | Val MAE (TL) | Test MAE (TL) | Median error | Test R² | Fit (s) | Id |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for _, row in table.iterrows():
        lines.append(
            f"| {row['run_name']} | {row['split']} | {row['val_mae']:,.0f} | "
            f"{row['test_mae']:,.0f} | {row['test_median_ape']:.1%} | {row['test_r2']:.3f} | "
            f"{row['fit_seconds']:.1f} | `{row['mlflow_run_id'][:8]}` |"
        )
    return "\n".join(lines)


def metrics_table(summary: dict[str, Any], kind: str) -> str:
    """Markdown table of test metrics for one split (also used for the README)."""
    models = summary["splits"][kind]["models"]
    lines = [
        "| Model | MAE, million TL (95% CI) | Median error | Within 20% | R² (95% CI) | Bias |",
        "|---|---|---|---|---|---|",
    ]
    for name in sorted(models, key=lambda n: models[n]["test"]["mae"]):
        m, ci = models[name]["test"], models[name]["test_ci95"]
        label = models[name]["label"]
        if name == summary["champion"]["name"]:
            label = f"**{label}**"
        low, high = (v / 1e6 for v in ci["mae"])
        lines.append(
            f"| {label} | {m['mae'] / 1e6:.2f} ({low:.2f} to {high:.2f}) | {m['median_ape']:.1%} | "
            f"{m['within_20_pct']:.0%} | {m['r2']:.3f} ({ci['r2'][0]:.3f} to {ci['r2'][1]:.3f}) | "
            f"{m['bias_pct']:+.1%} |"
        )
    return "\n".join(lines)


def _error_rows(rows: list[dict[str, Any]], label: str) -> list[str]:
    return [
        f"| {label} | n | MAE (TL) | Median error | Bias |",
        "|---|---|---|---|---|",
        *(
            f"| {r.get('price_band', r.get('group'))} | {r['n']:,} | {r['mae']:,.0f} | "
            f"{r['median_ape']:.1%} | {r['bias_pct']:+.1%} |"
            for r in rows
        ),
    ]


def render_model_report(summary: dict[str, Any]) -> str:
    champ, splits = summary["champion"], summary["splits"]
    test = splits[HEADLINE]["models"][champ["name"]]["test"]
    interval = champ["interval"]
    differences = {
        splits[HEADLINE]["models"][name]["label"]: d
        for name, d in champ["paired_mae_difference_vs"].items()
    }
    lines = [
        "# Model report",
        "",
        "Generated by `housing-pipeline run --stage train` "
        f"(seed {summary['seed']}, {summary['rows']:,} clean listings). Do not edit by hand.",
        "",
        "Target: asking price in lira. Models are fitted on the log of the price per net m² "
        f"and scored in lira. Inputs: {', '.join(f'`{f}`' for f in summary['features'])}. "
        "`seller` is only used to leave a flat's own estate office out of its comparables "
        "while fitting.",
        "",
        "## The headline: every listing, priced by a model that never saw its office",
        "",
        f"{summary['cross_validation']['folds']}-fold cross-validation with whole estate offices "
        f"left out, over all {summary['rows']:,} listings. A single test set depends on which "
        "offices land in it; this does not.",
        "",
        "| Model | MAE, million TL (95% CI) | Median error | Within 20% | R² | Bias |",
        "|---|---|---|---|---|---|",
        *(
            f"| {MODEL_LABELS[name]} | {m['mae'] / 1e6:.2f} ({m['ci95']['mae'][0] / 1e6:.2f} to "
            f"{m['ci95']['mae'][1] / 1e6:.2f}) | {m['median_ape']:.1%} | {m['within_20_pct']:.0%} "
            f"| {m['r2']:.3f} | {m['bias_pct']:+.1%} |"
            for name, m in summary["cross_validation"]["models"].items()
        ),
        "",
        "## All models on one held-out set of offices",
        "",
        f"{splits[HEADLINE]['description']}. Median asking price in the test set: "
        f"{splits[HEADLINE]['test_median_price']:,.0f} TL.",
        "",
        metrics_table(summary, HEADLINE),
        "",
        "![Model comparison](figures/model_comparison.png)",
        "",
        "The intervals resample whole offices, not single listings.",
        "",
        "### Is the champion really better?",
        "",
        f"The champion, {champ['label']}, had the {champ['selected_by']}. Difference in MAE on "
        "the same test listings, champion minus other; an interval below zero means the "
        "champion is better:",
        "",
        "| Compared with | Difference (TL) | 95% CI |",
        "|---|---|---|",
        *(
            f"| {label} | {d['difference']:+,.0f} | {d['ci_low']:+,.0f} to {d['ci_high']:+,.0f} |"
            for label, d in differences.items()
        ),
        "",
        "## Two other tests",
        "",
        "![Three tests](figures/model_split_comparison.png)",
        "",
        f"**Random split** ({splits['random']['description']}). Offices post several flats of one "
        "building, so a random test set contains near-copies of training rows and looks better "
        "than it should.",
        "",
        metrics_table(summary, "random"),
        "",
        f"**New neighbourhoods** ({splits['neighbourhood']['description']}). The model has to "
        "work from the surroundings alone.",
        "",
        metrics_table(summary, "neighbourhood"),
        "",
        "## Where it is weak",
        "",
        f"Over all test listings the bias is {test['bias_pct']:+.1%} on average.",
        "",
        *_error_rows(champ["residuals_by_price_band"], "Asking price"),
        "",
        "![Error by price band](figures/model_residuals_by_band.png)",
        "",
        *_error_rows(champ["residuals_by_district"], "District"),
        "",
        "![Error by district](figures/model_error_by_district.png)",
        "",
        "## What it relies on: permutation importance",
        "",
        "Increase in test error when one column is shuffled. Shuffling only the district or only "
        "the coordinates understates the place, because each can stand in for the other.",
        "",
        "| Column | MAE increase (TL) | Std |",
        "|---|---|---|",
        *(
            f"| `{r['feature']}` | {r['mae_increase']:,.0f} | {r['std']:,.0f} |"
            for r in champ["permutation_importance"][:12]
        ),
        "",
        "![Permutation importance](figures/model_permutation_importance.png)",
        "",
        "## Price range",
        "",
        f"The range should contain {interval['level']:.0%} of asking prices. Built from "
        f"out-of-fold errors on the training offices, it contained "
        f"{interval['test_coverage']:.1%} of the test listings ({interval['too_low']:.1%} asked "
        f"more, {interval['too_high']:.1%} less). Its median width is "
        f"{interval['median_width']:.0%} of the estimate. From the cheapest to the dearest fifth "
        "of estimates the hit rate is "
        f"{', '.join(f'{c:.0%}' for c in interval['coverage_by_estimate_fifth'])}.",
        "",
        "## Served model",
        "",
        f"Version `{champ['model_version']}`: the champion recipe refitted on all "
        f"{summary['rows']:,} clean listings, with the price range refitted on all out-of-fold "
        "errors. The metrics above describe the recipe on offices it had not seen; the refitted "
        "artefact itself has no held-out score.",
    ]
    return "\n".join(lines)
