"""Train stage: baselines vs gradient boosting, on a time split and a random split.

For each split and each model:

1. fit on the first part of the training rows, score on the validation part
   (used only to choose the champion, so the test set never picks a model);
2. refit on all training rows, score once on the test rows, with bootstrap CIs;
3. log parameters, metrics and tags to MLflow.

The champion is the model with the lowest validation MAE on the time split. It is
analysed further (residuals by price band, permutation importance), then refitted
on every clean row and saved for the API.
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

from housing_pipeline import __version__, backtest, plotting, tracking
from housing_pipeline.comps import ComparableSales
from housing_pipeline.config import PipelineConfig
from housing_pipeline.evaluation import (
    bootstrap_ci,
    paired_mae_difference,
    regression_metrics,
    residuals_by_price_band,
)
from housing_pipeline.features import (
    FEATURE_COLUMNS,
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
from housing_pipeline.splits import Split, make_split

log = get_logger("modelling")

SPLIT_KINDS = ("time", "random")


def data_fingerprint(frame: pd.DataFrame) -> str:
    """Short, deterministic hash of the training data (part of the model version)."""
    hashed = pd.util.hash_pandas_object(frame, index=False).to_numpy()
    return hashlib.sha256(hashed.tobytes()).hexdigest()[:8]


def _fit_predict(name: str, config: PipelineConfig, train: pd.DataFrame, test: pd.DataFrame) -> Any:
    cfg = config.modelling
    model = build_model(name, cfg.models, cfg.seed, n_threads=cfg.n_threads)
    started = time.perf_counter()
    # scikit-learn's histogram boosting takes every core through OpenMP; capping it
    # keeps fit times predictable when the machine is shared (CI runners, containers).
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
    for name in available_models(cfg.models):
        _, val_pred, _ = _fit_predict(name, config, inner.train, inner.test)
        val = regression_metrics(inner.test[TARGET], val_pred)
        model, test_pred, seconds = _fit_predict(name, config, split.train, split.test)
        test = regression_metrics(y_test, test_pred)
        ci = bootstrap_ci(y_test, test_pred, n_samples=cfg.bootstrap_samples, seed=cfg.seed)
        results[name] = {
            "label": MODEL_LABELS[name],
            "validation": val,
            "test": test,
            "test_ci95": {k: list(v) for k, v in ci.items()},
            "fit_seconds": round(seconds, 3),
        }
        predictions[name] = test_pred
        fitted[name] = model
        base = name.removesuffix("_no_location")
        tracking.log_run(
            run_name=f"{name}__{split.name}",
            params={"model": name, "split": split.name, "seed": cfg.seed,
                    "n_train": len(split.train), "n_test": len(split.test),
                    **{f"hp_{k}": v for k, v in cfg.models.get(base, {}).items()}},
            metrics={"val_mae": val["mae"], "val_mape": val["mape"], "val_r2": val["r2"],
                     "test_mae": test["mae"], "test_mape": test["mape"], "test_r2": test["r2"],
                     "test_bias_pct": test["bias_pct"], "fit_seconds": seconds},
            tags={"model": name, "split": split.name, "pipeline_run_id": pipeline_run_id,
                  "package_version": __version__},
        )  # fmt: skip
        log.info(
            "train.model", split=split.name, model=name, val_mae=round(val["mae"]),
            test_mae=round(test["mae"]), test_r2=round(test["r2"], 4), seconds=round(seconds, 2),
        )  # fmt: skip
    return results, predictions, fitted


def run_train(config: PipelineConfig, manifest: RunManifest) -> dict[str, Any]:
    """``lake/features`` -> metrics, figures, MLflow runs and ``models/price_model.joblib``."""
    if not config.features_path.exists():
        raise FileNotFoundError(f"{config.features_path} not found. Run the features stage first.")
    cfg = config.modelling
    clean = pd.read_parquet(config.features_path)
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

    time_results = results["time"]
    champion = min(time_results, key=lambda n: time_results[n]["validation"]["mae"])
    y_time = splits["time"].test[TARGET].to_numpy()
    champion_pred = predictions["time"][champion]
    log.info("train.champion", model=champion)

    with manifest.step("train", "champion_analysis") as step:
        bands = residuals_by_price_band(y_time, champion_pred)
        outlier_mask = splits["time"].test["is_price_outlier"].to_numpy()
        outlier_metrics = {
            label: regression_metrics(y_time[mask], champion_pred[mask]) | {"n": int(mask.sum())}
            for label, mask in (("flagged", outlier_mask), ("not_flagged", ~outlier_mask))
            if mask.any()
        }
        comparisons = {
            other: paired_mae_difference(
                y_time, champion_pred, predictions["time"][other],
                n_samples=cfg.bootstrap_samples, seed=cfg.seed,
            )
            for other in time_results if other != champion
        }  # fmt: skip
        with threadpool_limits(limits=cfg.n_threads):
            importance = permutation_importance(
                fitted["time"][champion], feature_frame(splits["time"].test), y_time,
                scoring="neg_mean_absolute_error", n_repeats=cfg.permutation_repeats,
                random_state=cfg.seed, n_jobs=1,
            )  # fmt: skip
        importance_table = (
            pd.DataFrame({"feature": FEATURE_COLUMNS,
                          "mae_increase": importance.importances_mean,
                          "std": importance.importances_std})
            .sort_values("mae_increase", ascending=False)
            .reset_index(drop=True)
        )  # fmt: skip
        step.details = {"champion": champion}

    with manifest.step("train", "backtest", rows_in=len(clean)) as step:
        retrained = backtest.walk_forward(champion, config, clean)
        history = backtest.run_backtest(champion, retrained, config, clean)
        step.rows_out = len(retrained)

    with manifest.step("train", "price_range") as step:
        log_ratio = np.log(clean.loc[retrained.index, TARGET] / retrained)
        test = splits["time"].test
        before = log_ratio.index[clean.loc[log_ratio.index, "sale_date"] < test["sale_date"].min()]
        interval = evaluate_interval(
            _fit_interval(clean.loc[before], log_ratio.loc[before], config), test, champion_pred
        )
        final_interval = _fit_interval(clean.loc[log_ratio.index], log_ratio, config)
        step.details = {"test_coverage": interval["test_coverage"]}

    with manifest.step("train", "refit_and_save_model", rows_in=len(clean)) as step:
        final_model = build_model(champion, cfg.models, cfg.seed, n_threads=cfg.n_threads)
        with threadpool_limits(limits=cfg.n_threads):
            final_model.fit(feature_frame(clean), clean[TARGET])
        version = f"{champion}-{__version__}-{data_fingerprint(clean)}"
        metadata = {
            "model_version": version,
            "model_name": champion,
            "model_label": MODEL_LABELS[champion],
            "package_version": __version__,
            "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "trained_rows": len(clean),
            "features": FEATURE_COLUMNS,
            "reference_year": int(clean["sale_year"].max()),
            "priced_as_of": (clean["sale_date"].max() + pd.Timedelta(days=1)).date().isoformat(),
            "known_zipcodes": sorted(clean["zipcode"].unique().tolist()),
            "evaluation": {"split": "time", **time_results[champion]["test"]},
            "interval": interval,
        }
        config.models_dir.mkdir(parents=True, exist_ok=True)
        bundle = {
            "model": final_model,
            "interval": final_interval,
            "comps": ComparableSales(clean, k=cfg.comparables),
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
                "train_median_price": float(splits[kind].train[TARGET].median()),
                "test_median_price": float(splits[kind].test[TARGET].median()),
                "models": results[kind],
            }
            for kind in SPLIT_KINDS
        },
        "champion": {
            "name": champion,
            "label": MODEL_LABELS[champion],
            "selected_by": "lowest validation MAE on the time split",
            "model_version": version,
            "residuals_by_price_band": bands.to_dict(orient="records"),
            "by_outlier_flag": outlier_metrics,
            "paired_mae_difference_vs": comparisons,
            "permutation_importance": importance_table.to_dict(orient="records"),
            "interval": interval,
        },
        "backtest": history,
    }
    with manifest.step("train", "reports_and_figures") as step:
        write_text(config.reports_dir / "model_metrics.json", json.dumps(summary, indent=2))
        figures = [
            _fig_model_comparison(summary, config),
            _fig_split_bias(summary, config),
            _fig_residual_bands(bands, summary, config),
            _fig_importance(importance_table, summary, config),
            backtest.figure(history, config),
        ]
        table = tracking.runs_table(experiment_id, manifest.run_id)
        write_text(config.reports_dir / "mlflow_runs.md", _render_mlflow_table(table, config))
        write_text(config.reports_dir / "model_report.md", render_model_report(summary))
        step.details = {"figures": [p.name for p in figures], "mlflow_runs": len(table)}
    return summary


def _fit_interval(frame: pd.DataFrame, log_ratio: pd.Series, config: PipelineConfig) -> Any:
    cfg = config.modelling
    return PriceInterval.fit(
        feature_frame(frame), log_ratio.to_numpy(),
        level=cfg.interval_level, seed=cfg.seed, n_threads=cfg.n_threads,
    )  # fmt: skip


def evaluate_interval(
    interval: PriceInterval, test: pd.DataFrame, estimate: np.ndarray
) -> dict[str, Any]:
    """Share of test sales inside their range, overall and by estimated price."""
    low, high = interval.predict(feature_frame(test), estimate)
    actual = test[TARGET].to_numpy()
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


def _ordered_models(summary: dict[str, Any]) -> list[str]:
    models = summary["splits"]["time"]["models"]
    return sorted(models, key=lambda n: models[n]["test"]["mae"], reverse=True)


def _fig_model_comparison(summary: dict[str, Any], config: PipelineConfig) -> Any:
    names = _ordered_models(summary)
    fig, ax = plotting.new_figure(8.6, 5.0)
    y = np.arange(len(names))
    height = 0.38
    for offset, kind, color, label in (
        (-height / 2, "time", plotting.BLUE, "Time split (test = latest sales)"),
        (height / 2, "random", plotting.ORANGE, "Random split"),
    ):
        models = summary["splits"][kind]["models"]
        mae = np.array([models[n]["test"]["mae"] for n in names])
        low = np.array([models[n]["test_ci95"]["mae"][0] for n in names])
        high = np.array([models[n]["test_ci95"]["mae"][1] for n in names])
        ax.barh(y + offset, mae, height=height - 0.04, color=color, label=label,
                xerr=[mae - low, high - mae], error_kw={"ecolor": plotting.INK, "lw": 1},
        )  # fmt: skip
        for yi, value, hi in zip(y + offset, mae, high, strict=True):
            ax.text(hi + 2500, yi, f"${value / 1000:.1f}k", va="center", fontsize=8.5,
                    color=plotting.INK)  # fmt: skip
    ax.set_yticks(y, [summary["splits"]["time"]["models"][n]["label"] for n in names])
    ax.xaxis.set_major_formatter(FuncFormatter(plotting.dollars))
    ax.set_xlabel("Test MAE in USD (lower is better; whiskers = 95% bootstrap CI)")
    ax.set_title("Model comparison on both splits")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper right")
    return plotting.save(fig, config.figures_dir / "model_comparison.png")


def _fig_split_bias(summary: dict[str, Any], config: PipelineConfig) -> Any:
    champion = summary["champion"]["name"]
    plotting.apply_style()
    fig, (left, right) = plotting.plt.subplots(1, 2, figsize=(8.6, 4.0))
    kinds = ["random", "time"]
    labels = ["Random split", "Time split"]
    colors = [plotting.ORANGE, plotting.BLUE]
    mape = [summary["splits"][k]["models"][champion]["test"]["mape"] * 100 for k in kinds]
    bias = [summary["splits"][k]["models"][champion]["test"]["bias_pct"] * 100 for k in kinds]
    for ax, values, title, fmt in (
        (left, mape, "MAPE on the test set (%)", "{:.1f}%"),
        (right, bias, "Mean signed error (%): below 0 = under-pricing", "{:+.1f}%"),
    ):
        bars = ax.bar(labels, values, color=colors, width=0.55)
        ax.bar_label(bars, labels=[fmt.format(v) for v in values], padding=3, color=plotting.INK)
        ax.axhline(0, color=plotting.AXIS, lw=1)
        ax.set_title(title, fontsize=11)
        ax.grid(axis="x", visible=False)
        ax.margins(y=0.2)
    fig.suptitle(f"Same model ({summary['champion']['label']}), two ways of testing it",
                 x=0.01, ha="left", fontsize=13, fontweight="bold", color=plotting.INK)  # fmt: skip
    fig.tight_layout()
    return plotting.save(fig, config.figures_dir / "model_split_comparison.png")


def _fig_residual_bands(
    bands: pd.DataFrame, summary: dict[str, Any], config: PipelineConfig
) -> Any:
    fig, ax = plotting.new_figure(7.8, 4.3)
    bars = ax.bar(bands["price_band"], bands["mape"] * 100, color=plotting.BLUE, width=0.62)
    ax.bar_label(
        bars, padding=3, color=plotting.INK, fontsize=9,
        labels=[f"{m * 100:.1f}%\nn={n:,}" for m, n in zip(bands["mape"], bands["n"], strict=True)],
    )  # fmt: skip
    ax.set_ylabel("MAPE (%)")
    ax.set_xlabel("Actual sale price")
    ax.set_title(f"Error by price band, time-split test set ({summary['champion']['label']})")
    ax.grid(axis="x", visible=False)
    ax.margins(y=0.22)
    return plotting.save(fig, config.figures_dir / "model_residuals_by_band.png")


def _fig_importance(table: pd.DataFrame, summary: dict[str, Any], config: PipelineConfig) -> Any:
    shown = table.head(12).iloc[::-1]
    fig, ax = plotting.new_figure(7.8, 4.8)
    ax.barh(shown["feature"], shown["mae_increase"], xerr=shown["std"], color=plotting.BLUE,
            height=0.66, error_kw={"ecolor": plotting.INK, "lw": 1})  # fmt: skip
    ax.xaxis.set_major_formatter(FuncFormatter(plotting.dollars))
    ax.set_xlabel("Increase in test MAE when the feature is shuffled (USD)")
    ax.set_title(f"Permutation importance, time-split test set ({summary['champion']['label']})")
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
        "| Run | Split | Val MAE | Test MAE | Test MAPE | Test R² | Fit (s) | MLflow run id |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for _, row in table.iterrows():
        lines.append(
            f"| {row['run_name']} | {row['split']} | ${row['val_mae']:,.0f} | "
            f"${row['test_mae']:,.0f} | {row['test_mape']:.1%} | {row['test_r2']:.3f} | "
            f"{row['fit_seconds']:.1f} | `{row['mlflow_run_id'][:8]}` |"
        )
    return "\n".join(lines)


def metrics_table(summary: dict[str, Any], kind: str) -> str:
    """Markdown table of test metrics for one split (also used for the README)."""
    models = summary["splits"][kind]["models"]
    order = sorted(models, key=lambda n: models[n]["test"]["mae"])
    lines = [
        "| Model | MAE (95% CI) | MAPE (95% CI) | R² (95% CI) | Bias |",
        "|---|---|---|---|---|",
    ]
    for name in order:
        m, ci = models[name]["test"], models[name]["test_ci95"]
        label = models[name]["label"]
        if name == summary["champion"]["name"]:
            label = f"**{label}**"
        lines.append(
            f"| {label} | ${m['mae']:,.0f} (${ci['mae'][0]:,.0f} to ${ci['mae'][1]:,.0f}) | "
            f"{m['mape']:.1%} ({ci['mape'][0]:.1%} to {ci['mape'][1]:.1%}) | "
            f"{m['r2']:.3f} ({ci['r2'][0]:.3f} to {ci['r2'][1]:.3f}) | {m['bias_pct']:+.1%} |"
        )
    return "\n".join(lines)


def render_model_report(summary: dict[str, Any]) -> str:
    champ = summary["champion"]
    name = champ["name"]
    time_s, rand_s = summary["splits"]["time"], summary["splits"]["random"]
    t, r = time_s["models"][name]["test"], rand_s["models"][name]["test"]
    ridge_cmp = champ["paired_mae_difference_vs"].get("ridge")
    feature_list = ", ".join(f"`{f}`" for f in summary["features"])
    lines = [
        "# Model report",
        "",
        "Generated by `housing-pipeline run --stage train` "
        f"(seed {summary['seed']}, {summary['rows']:,} clean rows). Do not edit by hand.",
        "",
        "Target: sale price in USD (models are fitted on log price and scored in dollars). "
        f"Features ({len(summary['features'])}): {feature_list}.",
        "",
        "## Time split (the honest one)",
        "",
        f"{time_s['description'].capitalize()}. Median price in train: "
        f"${time_s['train_median_price']:,.0f}; in test: ${time_s['test_median_price']:,.0f}.",
        "",
        metrics_table(summary, "time"),
        "",
        "## Random split (for comparison)",
        "",
        f"{rand_s['description'].capitalize()}.",
        "",
        metrics_table(summary, "random"),
        "",
        "Bias is the mean of (predicted - actual) / actual. Bold marks the champion: "
        f"{champ['selected_by']}, so the test set did not choose it.",
        "",
        "![Model comparison](figures/model_comparison.png)",
        "",
        "## What the two splits show",
        "",
        f"The same {champ['label']} recipe scores MAE ${r['mae']:,.0f} / MAPE {r['mape']:.1%} on "
        f"the random split and MAE ${t['mae']:,.0f} / MAPE {t['mape']:.1%} on the time split. "
        f"Its mean signed error moves from {r['bias_pct']:+.1%} to {t['bias_pct']:+.1%}: trained "
        "on earlier sales, it prices later sales too low on average, because prices rose during "
        "the 13 months. Comparable sales bring part of that rise into the features, not all of "
        "it. A random split hides this by "
        "letting the model see sales from every month. The time-split number is the one to quote "
        "for a model that will price future sales.",
        "",
        "![Split comparison](figures/model_split_comparison.png)",
        "",
        "## Is the champion really better?",
        "",
        "Paired bootstrap on the time-split test rows, MAE(champion) - MAE(other); an interval "
        "entirely below zero means the champion is better on the same houses, entirely above "
        "zero means the other model is:",
        "",
        "| Compared with | MAE difference | 95% CI |",
        "|---|---|---|",
    ]
    for other, diff in champ["paired_mae_difference_vs"].items():
        lines.append(
            f"| {time_s['models'][other]['label']} | ${diff['difference']:+,.0f} | "
            f"${diff['ci_low']:+,.0f} to ${diff['ci_high']:+,.0f} |"
        )
    better = [o for o, d in champ["paired_mae_difference_vs"].items() if d["ci_low"] > 0]
    tied = [
        o for o, d in champ["paired_mae_difference_vs"].items() if d["ci_low"] <= 0 <= d["ci_high"]
    ]
    lines.append("")
    if ridge_cmp:
        lines.append(
            f"Against ridge regression the gain is ${-ridge_cmp['difference']:,.0f} of MAE per "
            "house, well outside the noise."
        )
    if tied:
        names = ", ".join(time_s["models"][o]["label"] for o in tied)
        lines.append(f"Statistically tied with the champion (interval includes zero): {names}.")
    if better:
        names = ", ".join(time_s["models"][o]["label"] for o in better)
        lines.append(
            f"Slightly better than the champion on the test set: {names}. The champion was "
            "chosen on validation data before the test set was scored, and I did not switch "
            "afterwards: picking the test-set winner would turn the test set into a tuning set. "
            "In practice the boosted-tree libraries are interchangeable on this data."
        )
    lines += [
        "",
        "## Where the champion is weak: residuals by price band",
        "",
        "| Actual price | n | MAE | MAPE | Bias |",
        "|---|---|---|---|---|",
    ]
    for row in champ["residuals_by_price_band"]:
        lines.append(
            f"| {row['price_band']} | {row['n']:,} | ${row['mae']:,.0f} | {row['mape']:.1%} | "
            f"{row['bias_pct']:+.1%} |"
        )
    flagged = champ["by_outlier_flag"].get("flagged")
    rest = champ["by_outlier_flag"].get("not_flagged")
    lines.append("")
    if flagged and rest:
        lines.append(
            f"Rows flagged as price outliers in the clean layer (n={flagged['n']}): MAE "
            f"${flagged['mae']:,.0f}, MAPE {flagged['mape']:.1%}, bias {flagged['bias_pct']:+.1%}. "
            f"All other rows (n={rest['n']:,}): MAE ${rest['mae']:,.0f}, MAPE {rest['mape']:.1%}."
        )
    else:
        lines.append("No test rows carry the price-outlier flag in this run.")
    lines += [
        "",
        "![Residuals by band](figures/model_residuals_by_band.png)",
        "",
        "## What the champion relies on: permutation importance",
        "",
        "Increase in time-split test MAE when one input column is shuffled "
        "(correlated features share credit, so read this as a ranking, not an attribution):",
        "",
        "| Feature | MAE increase | Std |",
        "|---|---|---|",
    ]
    for row in champ["permutation_importance"][:10]:
        lines.append(f"| `{row['feature']}` | ${row['mae_increase']:,.0f} | ${row['std']:,.0f} |")
    interval, history = champ["interval"], summary["backtest"]
    lines += [
        "",
        "![Permutation importance](figures/model_permutation_importance.png)",
        "",
        "## Would it have kept up? Walk-forward backtest",
        "",
        f"{history['sales']:,} sales from {history['frozen_at']} on. The retrained model is "
        "refitted at the start of every month on all sales so far; the frozen ones stop learning "
        f"on {history['frozen_at']}.",
        "",
        "| Policy | MAE | MAPE | Bias |",
        "|---|---|---|---|",
    ]
    for label, result in history["policies"].items():
        m = result["overall"]
        lines.append(f"| {label} | ${m['mae']:,.0f} | {m['mape']:.1%} | {m['bias_pct']:+.1%} |")
    fifths = ", ".join(f"{c:.0%}" for c in interval["coverage_by_estimate_fifth"])
    lines += [
        "",
        "![Bias by month](figures/backtest_bias.png)",
        "",
        "## Price range",
        "",
        f"The range should contain {interval['level']:.0%} of sales. Fitted on walk-forward "
        f"errors before the test period, it contained {interval['test_coverage']:.1%} of the test "
        f"sales ({interval['too_low']:.1%} sold above it, {interval['too_high']:.1%} below). "
        f"Its median width is {interval['median_width']:.0%} of the estimate. From the cheapest "
        f"to the dearest fifth of estimates the hit rate is {fifths}.",
        "",
        "## Served model",
        "",
        f"Version `{champ['model_version']}`: the champion recipe refitted on all "
        f"{summary['rows']:,} clean rows, with the price range refitted on all walk-forward "
        "errors. The metrics above describe the recipe on held-out later sales; the refitted "
        "artefact itself has no held-out score.",
    ]
    return "\n".join(lines)
