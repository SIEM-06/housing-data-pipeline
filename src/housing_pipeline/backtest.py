"""Walk-forward backtest: what would have happened with this model in production?

At the start of every month the champion recipe is refitted on all sales so far and
prices the sales of that month. Two frozen models run alongside, trained once and
never refreshed, with and without comparable sales. The difference shows what
retraining buys and what the comparables buy.

The walk-forward predictions are all out of sample, so they also teach the price range
(:mod:`housing_pipeline.intervals`) how wrong the model tends to be.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from housing_pipeline import plotting
from housing_pipeline.config import PipelineConfig
from housing_pipeline.evaluation import regression_metrics
from housing_pipeline.features import TARGET, build_model, feature_frame


def _fit(name: str, config: PipelineConfig, train: pd.DataFrame) -> Any:
    cfg = config.modelling
    model = build_model(name, cfg.models, cfg.seed, n_threads=cfg.n_threads)
    with threadpool_limits(limits=cfg.n_threads):
        return model.fit(feature_frame(train), train[TARGET])


def month_starts(dates: pd.Series, warmup_months: int) -> list[pd.Timestamp]:
    """First day of each month that has at least ``warmup_months`` of history before it."""
    first = dates.min().to_period("M") + warmup_months
    return [p.to_timestamp() for p in pd.period_range(first, dates.max().to_period("M"), freq="M")]


def walk_forward(name: str, config: PipelineConfig, sales: pd.DataFrame) -> pd.Series:
    """Prediction for every sale after the warm-up, by a model fitted on earlier months only."""
    starts = month_starts(sales["sale_date"], config.modelling.backtest_warmup_months)
    parts = []
    for start in starts:
        month = sales[
            (sales["sale_date"] >= start) & (sales["sale_date"] < start + pd.offsets.MonthBegin())
        ]
        if month.empty:
            continue
        model = _fit(name, config, sales[sales["sale_date"] < start])
        parts.append(pd.Series(model.predict(feature_frame(month)), index=month.index))
    return pd.concat(parts)


def run_backtest(
    champion: str, retrained: pd.Series, config: PipelineConfig, sales: pd.DataFrame
) -> dict[str, Any]:
    """Monthly error of the retrained model and of two frozen ones."""
    freeze = pd.Timestamp(config.modelling.backtest_freeze)
    past, later = sales[sales["sale_date"] < freeze], sales[sales["sale_date"] >= freeze]
    policies = {"Retrained monthly": retrained.loc[later.index].to_numpy()}
    frozen = {"Frozen": champion}
    if champion == "blend":
        frozen["Frozen, no comparable sales"] = "blend_no_comps"
    for label, name in frozen.items():
        policies[label] = _fit(name, config, past).predict(feature_frame(later))
    month = later["sale_date"].dt.strftime("%Y-%m").to_numpy()
    actual = later[TARGET].to_numpy()
    return {
        "frozen_at": freeze.date().isoformat(),
        "sales": len(later),
        "policies": {
            label: {
                "overall": regression_metrics(actual, predicted),
                "by_month": {
                    m: regression_metrics(actual[month == m], predicted[month == m])
                    | {"n": int((month == m).sum())}
                    for m in np.unique(month)
                },
            }
            for label, predicted in policies.items()
        },
    }


def figure(backtest: dict[str, Any], config: PipelineConfig) -> Any:
    fig, ax = plotting.new_figure(8.2, 4.4)
    colours = [plotting.BLUE, plotting.ORANGE, plotting.NEUTRAL]
    for (label, result), colour in zip(backtest["policies"].items(), colours, strict=False):
        months = list(result["by_month"])
        bias = [100 * result["by_month"][m]["bias_pct"] for m in months]
        ax.plot(months, bias, marker="o", color=colour)
        ax.annotate(
            label, (len(months) - 1, bias[-1]), xytext=(8, 0), textcoords="offset points",
            va="center", color=colour if colour != plotting.NEUTRAL else plotting.INK_SECONDARY,
            fontsize=9.5,
        )  # fmt: skip
    ax.axhline(0, color=plotting.AXIS, lw=1)
    ax.set_xlim(-0.2, len(months) + 0.9)
    ax.set_ylabel("Mean signed error (%), below 0 = too low")
    ax.set_title("Does the model keep up with the market?")
    ax.grid(axis="x", visible=False)
    return plotting.save(fig, config.figures_dir / "backtest_bias.png")
