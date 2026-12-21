"""Marts stage: run the versioned SQL files in DuckDB over the clean layer.

DuckDB reads ``lake/clean/house_sales.parquet`` directly (exposed as the view
``clean_sales``), runs each ``sql/NN_<mart>.sql`` in file-name order and writes
``lake/marts/<mart>.parquet``. A finished mart becomes a view too, so later
files can join to earlier ones.
"""

from __future__ import annotations

import os
from importlib import resources
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
from matplotlib.ticker import FuncFormatter

from housing_pipeline import plotting
from housing_pipeline.config import PipelineConfig
from housing_pipeline.io import write_text
from housing_pipeline.logging_utils import get_logger
from housing_pipeline.manifest import RunManifest
from housing_pipeline.schemas import MART_SCHEMAS, ValidationResult, validate

log = get_logger("analytics")


def list_sql_files() -> list[tuple[str, str]]:
    """Return ``(mart_name, sql_text)`` for every packaged SQL file, in order."""
    package = resources.files("housing_pipeline") / "sql"
    files = sorted(p for p in package.iterdir() if p.name.endswith(".sql"))
    out = []
    for file in files:
        mart = file.name.removesuffix(".sql").split("_", 1)[1]
        out.append((mart, file.read_text(encoding="utf-8")))
    return out


def _quote(path: Path) -> str:
    return "'" + path.as_posix().replace("'", "''") + "'"


def build_marts(
    clean_path: Path,
    marts_dir: Path,
    *,
    bargain_ratio: float,
    min_zipcode_sales: int,
    manifest: RunManifest | None = None,
) -> dict[str, pd.DataFrame]:
    """Execute every SQL file and return the resulting marts as DataFrames."""
    marts_dir.mkdir(parents=True, exist_ok=True)
    manifest = manifest or RunManifest()
    marts: dict[str, pd.DataFrame] = {}
    con = duckdb.connect(database=":memory:")
    try:
        con.execute(f"CREATE VIEW clean_sales AS SELECT * FROM read_parquet({_quote(clean_path)})")
        con.execute(f"SET VARIABLE bargain_ratio = {float(bargain_ratio)}")
        con.execute(f"SET VARIABLE min_zipcode_sales = {int(min_zipcode_sales)}")
        rows_in = con.execute("SELECT COUNT(*) FROM clean_sales").fetchone()[0]
        for mart, sql in list_sql_files():
            target = marts_dir / f"{mart}.parquet"
            tmp = target.with_suffix(".parquet.tmp")
            with manifest.step("marts", mart, rows_in=rows_in) as step:
                con.execute(f"COPY ({sql}) TO {_quote(tmp)} (FORMAT parquet, COMPRESSION zstd)")
                os.replace(tmp, target)
                con.execute(
                    f"CREATE OR REPLACE VIEW {mart} AS SELECT * FROM read_parquet({_quote(target)})"
                )
                frame = pd.read_parquet(target)
                step.rows_out = len(frame)
                step.details = {"aggregation": True}
            marts[mart] = frame
            log.info("marts.built", mart=mart, rows=len(frame))
    finally:
        con.close()
    return marts


def run_marts(config: PipelineConfig, manifest: RunManifest) -> dict[str, Any]:
    """``lake/clean`` -> ``lake/marts`` + figures + ``reports/analytics.md``."""
    if not config.clean_path.exists():
        raise FileNotFoundError(f"{config.clean_path} not found. Run the clean stage first.")
    marts = build_marts(
        config.clean_path,
        config.marts_dir,
        bargain_ratio=config.analytics.bargain_ratio,
        min_zipcode_sales=config.analytics.min_zipcode_sales,
        manifest=manifest,
    )
    results: list[ValidationResult] = []
    with manifest.step("marts", "validate_mart_schemas") as step:
        for name, frame in marts.items():
            results.append(validate(_normalise_strings(frame), MART_SCHEMAS[name]))
            manifest.add_output(
                f"marts.{name}", config.marts_dir / f"{name}.parquet", len(frame), root=config.root
            )
        step.details = {"marts": len(results), "passed": all(r.passed for r in results)}
    with manifest.step("marts", "figures_and_report") as step:
        clean = pd.read_parquet(config.clean_path)
        figures = make_figures(clean, marts, config.figures_dir)
        write_text(config.reports_dir / "analytics.md", render_report(clean, marts, config))
        step.details = {"figures": [p.name for p in figures]}
    return {"marts": marts, "validations": results}


def _normalise_strings(frame: pd.DataFrame) -> pd.DataFrame:
    """DuckDB hands back object columns; align them with pandas' ``str`` dtype."""
    out = frame.copy()
    for column in out.columns:
        if out[column].dtype == object:
            out[column] = out[column].astype("str")
    return out


# --------------------------------------------------------------------------- figures


def make_figures(clean: pd.DataFrame, marts: dict[str, pd.DataFrame], out_dir: Path) -> list[Path]:
    return [
        _fig_map(clean, out_dir / "analytics_price_map.png"),
        _fig_zipcodes(marts["zipcode_price_per_sqm"], out_dir / "analytics_zipcode_extremes.png"),
        _fig_seasonality(marts["monthly_seasonality"], out_dir / "analytics_seasonality.png"),
        _fig_grade(marts["grade_vs_price"], out_dir / "analytics_grade_vs_price.png"),
    ]


def _fig_map(clean: pd.DataFrame, path: Path) -> Path:
    fig, ax = plotting.new_figure(7.2, 6.2)
    ordered = clean.sort_values("price_per_sqm")
    low, high = ordered["price_per_sqm"].quantile([0.02, 0.98])
    points = ax.scatter(
        ordered["long"], ordered["lat"], c=ordered["price_per_sqm"], cmap=plotting.SEQUENTIAL,
        vmin=low, vmax=high, s=3, linewidths=0, rasterized=True,
    )  # fmt: skip
    bar = fig.colorbar(points, ax=ax, shrink=0.8, pad=0.02)
    bar.set_label("Price per m² of living area (USD, clipped at 2nd/98th pct.)")
    bar.outline.set_visible(False)
    ax.set_title("Location drives price: each dot is one sale")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_aspect(1.48)  # ~1 / cos(47.5 deg) so the county is not stretched
    ax.grid(False)
    return plotting.save(fig, path)


def _fig_zipcodes(zipcodes: pd.DataFrame, path: Path) -> Path:
    ranked = zipcodes.sort_values("median_price_per_sqm", ascending=False)
    picked = pd.concat([ranked.head(8), ranked.tail(8)])
    fig, ax = plotting.new_figure(7.6, 5.4)
    colors = [plotting.BLUE] * 8 + [plotting.NEUTRAL] * 8
    bars = ax.barh(picked["zipcode"], picked["median_price_per_sqm"], color=colors, height=0.72)
    ax.bar_label(
        bars, labels=[f"${v:,.0f}" for v in picked["median_price_per_sqm"]], padding=4,
        color=plotting.INK, fontsize=9,
    )  # fmt: skip
    ax.invert_yaxis()
    ax.set_title("Median price per m²: 8 most and 8 least expensive zipcodes")
    ax.set_xlabel("Median price per m² of living area (USD)")
    ax.set_xlim(0, picked["median_price_per_sqm"].max() * 1.14)
    ax.grid(axis="y", visible=False)
    return plotting.save(fig, path)


def _fig_seasonality(monthly: pd.DataFrame, path: Path) -> Path:
    plotting.apply_style()
    fig, (top, bottom) = plotting.plt.subplots(2, 1, figsize=(8.2, 5.6), sharex=True)
    labels = monthly["sale_month_label"]
    partial = [0, len(monthly) - 1]
    colors = [plotting.NEUTRAL if i in partial else plotting.BLUE for i in range(len(monthly))]
    top.bar(labels, monthly["sales"], color=colors, width=0.72)
    top.set_title("Sales per month (grey = partial month in the source)")
    top.set_ylabel("Sales")
    top.grid(axis="x", visible=False)
    bottom.plot(labels, monthly["median_price_per_sqm"], color=plotting.BLUE, marker="o", ms=5)
    bottom.set_title("Median price per m² by month of sale")
    bottom.set_ylabel("USD per m²")
    bottom.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"${v:,.0f}"))
    bottom.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    return plotting.save(fig, path)


def _fig_grade(grades: pd.DataFrame, path: Path) -> Path:
    shown = grades[grades["sales"] >= 10]
    fig, ax = plotting.new_figure(7.6, 4.4)
    bars = ax.bar(shown["grade"].astype(str), shown["median_price"], color=plotting.BLUE, width=0.7)
    ax.bar_label(
        bars, labels=[plotting.dollars(v) for v in shown["median_price"]], padding=3,
        color=plotting.INK, fontsize=9,
    )  # fmt: skip
    ax.yaxis.set_major_formatter(FuncFormatter(plotting.dollars))
    ax.set_title("Median sale price by building grade (grades with at least 10 sales)")
    ax.set_xlabel("King County building grade (7 = average construction)")
    ax.set_ylabel("Median price")
    ax.grid(axis="x", visible=False)
    return plotting.save(fig, path)


# --------------------------------------------------------------------------- report


def _md_table(frame: pd.DataFrame, formats: dict[str, str]) -> str:
    header = "| " + " | ".join(frame.columns) + " |"
    rule = "|" + "|".join("---" for _ in frame.columns) + "|"
    lines = [header, rule]
    for _, row in frame.iterrows():
        cells = []
        for column in frame.columns:
            value = row[column]
            fmt = formats.get(column)
            if pd.isna(value):
                cells.append("")
            elif fmt:
                cells.append(format(value, fmt))
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def render_report(
    clean: pd.DataFrame, marts: dict[str, pd.DataFrame], config: PipelineConfig
) -> str:
    zipcodes = marts["zipcode_price_per_sqm"]
    monthly = marts["monthly_seasonality"]
    bargains = marts["bargain_listings"]
    grades = marts["grade_vs_price"]

    top = zipcodes.iloc[0]
    bottom = zipcodes.iloc[-1]
    full_months = monthly.iloc[1:-1]
    busiest = full_months.loc[full_months["sales"].idxmax()]
    quietest = full_months.loc[full_months["sales"].idxmin()]
    cheapest_m = full_months.loc[full_months["median_price_per_sqm"].idxmin()]
    priciest_m = full_months.loc[full_months["median_price_per_sqm"].idxmax()]
    g7 = grades.loc[grades["grade"] == 7, "median_price"]
    g10 = grades.loc[grades["grade"] == 10, "median_price"]

    zip_cols = ["price_per_sqm_rank", "zipcode", "sales", "median_price", "median_price_per_sqm"]
    zip_fmt = {"median_price": ",.0f", "median_price_per_sqm": ",.0f"}
    month_cols = [
        "sale_month_label", "sales", "share_of_sales", "median_price", "median_price_per_sqm",
        "price_per_sqm_change_mom",
    ]  # fmt: skip
    month_fmt = {
        "share_of_sales": ".1%", "median_price": ",.0f", "median_price_per_sqm": ",.0f",
        "price_per_sqm_change_mom": "+.1%",
    }  # fmt: skip
    grade_cols = [
        "grade", "sales", "median_price", "median_price_per_sqm", "avg_sqm_living",
        "median_price_step_vs_lower_grade",
    ]  # fmt: skip
    grade_fmt = {
        "median_price": ",.0f", "median_price_per_sqm": ",.0f", "avg_sqm_living": ".0f",
        "median_price_step_vs_lower_grade": "+.0%",
    }  # fmt: skip
    bargain_cols = [
        "house_id", "zipcode", "price", "sqm_living", "grade", "price_per_sqm",
        "zipcode_median_price_per_sqm", "ratio_to_zipcode_median",
    ]  # fmt: skip
    bargain_fmt = {
        "price": ",.0f", "sqm_living": ".0f", "price_per_sqm": ",.0f",
        "zipcode_median_price_per_sqm": ",.0f", "ratio_to_zipcode_median": ".2f",
    }  # fmt: skip

    parts = [
        "# Analytics report",
        "",
        "Generated by `housing-pipeline run --stage marts` from "
        f"`lake/clean/house_sales.parquet` ({len(clean):,} sales, "
        f"{clean['sale_date'].min():%Y-%m-%d} to {clean['sale_date'].max():%Y-%m-%d}). "
        "Every table below is a DuckDB mart written to `lake/marts/` by a SQL file in "
        "`src/housing_pipeline/sql/`. Do not edit by hand.",
        "",
        "## 1. Price per m² by zipcode (`01_zipcode_price_per_sqm.sql`)",
        "",
        f"{len(zipcodes)} zipcodes. The most expensive is {top['zipcode']} at "
        f"${top['median_price_per_sqm']:,.0f} per m² (median); the least expensive is "
        f"{bottom['zipcode']} at ${bottom['median_price_per_sqm']:,.0f}. That is a factor of "
        f"{top['median_price_per_sqm'] / bottom['median_price_per_sqm']:.1f} for the same square "
        "metre, before looking at the house itself.",
        "",
        "![Price map](figures/analytics_price_map.png)",
        "",
        "![Zipcode extremes](figures/analytics_zipcode_extremes.png)",
        "",
        "Top 5 and bottom 5:",
        "",
        _md_table(pd.concat([zipcodes.head(5), zipcodes.tail(5)])[zip_cols], zip_fmt),
        "",
        "## 2. Seasonality (`02_monthly_seasonality.sql`)",
        "",
        f"Among full months, {busiest['sale_month_label']} had the most sales "
        f"({busiest['sales']:,}) and {quietest['sale_month_label']} the fewest "
        f"({quietest['sales']:,}). Median price per m² was lowest in "
        f"{cheapest_m['sale_month_label']} (${cheapest_m['median_price_per_sqm']:,.0f}) and "
        f"highest in {priciest_m['sale_month_label']} "
        f"(${priciest_m['median_price_per_sqm']:,.0f}). "
        "The data covers 13 months, so this is one cycle: it cannot separate a seasonal pattern "
        "from a rising market. That is exactly why the model is also evaluated on a time-based "
        "split (see `model_report.md`).",
        "",
        "![Seasonality](figures/analytics_seasonality.png)",
        "",
        _md_table(monthly[month_cols], month_fmt),
        "",
        "## 3. Bargain listings vs zipcode median (`03_bargain_listings.sql`)",
        "",
        f"A sale counts as a bargain when its price per m² is at most "
        f"{config.analytics.bargain_ratio:.0%} of its zipcode's median, the house is in average "
        f"or better condition (>= 3) and grade (>= 7), and the zipcode has at least "
        f"{config.analytics.min_zipcode_sales} sales. {len(bargains):,} of {len(clean):,} sales "
        f"({len(bargains) / len(clean):.1%}) qualify, across "
        f"{bargains['zipcode'].nunique()} zipcodes. The ten largest discounts:",
        "",
        _md_table(bargains.head(10)[bargain_cols], bargain_fmt),
        "",
        "Caveat: price per m² of living area ignores lot size, view and the exact street, so "
        "this list is a starting point for a human, not a buy signal.",
        "",
        "## 4. Grade vs price (`04_grade_vs_price.sql`)",
        "",
    ]
    if len(g7) and len(g10):
        parts.append(
            f"The median grade-7 house sold for ${g7.iloc[0]:,.0f}; the median grade-10 house for "
            f"${g10.iloc[0]:,.0f} ({g10.iloc[0] / g7.iloc[0]:.1f}x). Higher grades are also larger "
            "houses, so the per-m² column is the fairer comparison."
        )
        parts.append("")
    parts += [
        "![Grade vs price](figures/analytics_grade_vs_price.png)",
        "",
        _md_table(grades[grade_cols], grade_fmt),
    ]
    return "\n".join(parts)
