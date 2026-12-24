"""Marts stage: run the versioned SQL files in DuckDB over the clean layer.

DuckDB reads ``lake/clean/listings.parquet`` directly (exposed as the view
``clean_listings``), runs each ``sql/NN_<mart>.sql`` in file-name order and writes
``lake/marts/<mart>.parquet``. A finished mart becomes a view too, so later
files can join to earlier ones.
"""

from __future__ import annotations

import os
from importlib import resources
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from matplotlib.collections import PolyCollection
from matplotlib.ticker import FuncFormatter

from housing_pipeline import geo, plotting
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
    min_listings: int,
    manifest: RunManifest | None = None,
) -> dict[str, pd.DataFrame]:
    """Execute every SQL file and return the resulting marts as DataFrames."""
    marts_dir.mkdir(parents=True, exist_ok=True)
    manifest = manifest or RunManifest()
    marts: dict[str, pd.DataFrame] = {}
    con = duckdb.connect(database=":memory:")
    try:
        con.execute(
            f"CREATE VIEW clean_listings AS SELECT * FROM read_parquet({_quote(clean_path)})"
        )
        con.execute(f"SET VARIABLE bargain_ratio = {float(bargain_ratio)}")
        con.execute(f"SET VARIABLE min_listings = {int(min_listings)}")
        rows_in = con.execute("SELECT COUNT(*) FROM clean_listings").fetchone()[0]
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
        min_listings=config.analytics.min_listings,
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
        _fig_map(marts["neighbourhood_price_per_sqm"], out_dir / "analytics_price_map.png"),
        _fig_districts(marts["district_price_per_sqm"], out_dir / "analytics_districts.png"),
        _fig_age(marts["age_premium"], out_dir / "analytics_age_premium.png"),
        _fig_layouts(marts["layout_price"], out_dir / "analytics_layouts.png"),
    ]


def _fig_map(places: pd.DataFrame, path: Path) -> Path:
    enough = places[places["listings"] >= 5]
    level = {(r.district, r.neighborhood): r.median_price_per_sqm for r in enough.itertuples()}
    outlines, values = [], []
    for feature in geo.boundaries()["features"]:
        shape, names = feature["geometry"], feature["properties"]
        parts = shape["coordinates"]
        for polygon in [parts] if shape["type"] == "Polygon" else parts:
            outlines.append(np.asarray(polygon[0]))
            values.append(level.get((names["district"], names["neighborhood"]), np.nan))
    known = np.log(np.array(list(level.values())))
    low, high = np.quantile(known, [0.03, 0.97]) if len(known) else (0, 1)
    fig, ax = plotting.new_figure(9.6, 5.6)
    drawn = PolyCollection(outlines, array=np.ma.masked_invalid(np.log(values)),
                           cmap=plotting.SEQUENTIAL.with_extremes(bad="#f1f1f1"),
                           edgecolors="white", linewidths=0.25)  # fmt: skip
    drawn.set_clim(low, high)
    ax.add_collection(drawn)
    ax.set_xlim(28.35, 29.55)
    ax.set_ylim(40.79, 41.32)
    ax.set_aspect(1 / np.cos(np.radians(41)))
    ax.axis("off")
    ticks = np.linspace(low, high, 5)
    bar = fig.colorbar(drawn, ax=ax, shrink=0.6, pad=0.01, ticks=ticks)
    bar.ax.set_yticklabels([f"{np.exp(t) / 1000:,.0f}k" for t in ticks])
    bar.set_label("Median asking price per net m² (TL)")
    bar.outline.set_visible(False)
    ax.set_title("Istanbul, March 2026: price per m² by neighbourhood (grey = under 5 listings)")
    ax.annotate("Borders © OpenStreetMap contributors", (0, 0), xycoords="axes fraction",
                fontsize=8, color=plotting.INK_SECONDARY)  # fmt: skip
    return plotting.save(fig, path)


def _fig_districts(districts: pd.DataFrame, path: Path) -> Path:
    shown = districts[districts["listings"] >= 50].iloc[::-1]
    fig, ax = plotting.new_figure(7.8, max(2.5, 0.27 * len(shown) + 1))
    values = shown["median_price_per_sqm"]
    bars = ax.barh(shown["district"], values, color=plotting.BLUE, height=0.7)
    ax.bar_label(bars, labels=[f"{v / 1000:,.0f}k" for v in values], padding=4,
                 color=plotting.INK, fontsize=8.5)  # fmt: skip
    ax.set_title("Median asking price per net m² by district")
    ax.set_xlabel("TL per net m² (districts with at least 50 listings)")
    ax.xaxis.set_major_formatter(FuncFormatter(plotting.lira))
    ax.grid(axis="y", visible=False)
    return plotting.save(fig, path)


def _fig_age(ages: pd.DataFrame, path: Path) -> Path:
    fig, ax = plotting.new_figure(7.6, 4.2)
    change = (ages["ratio_to_neighbourhood"] - 1) * 100
    colors = [plotting.BLUE if v >= 0 else plotting.NEUTRAL for v in change]
    bars = ax.bar(ages["age_band"], change, color=colors, width=0.66)
    ax.bar_label(bars, fmt="%+.0f%%", padding=3, color=plotting.INK, fontsize=9.5)
    ax.axhline(0, color=plotting.AXIS, lw=1)
    ax.set_title("What a newer building adds, compared with the same neighbourhood")
    ax.set_xlabel("Building age (years)")
    ax.set_ylabel("Price per m² vs neighbourhood median (%)")
    ax.grid(axis="x", visible=False)
    ax.margins(y=0.18)
    return plotting.save(fig, path)


def _fig_layouts(layouts: pd.DataFrame, path: Path) -> Path:
    shown = layouts.head(8).sort_values("median_price")
    fig, ax = plotting.new_figure(7.6, 4.2)
    bars = ax.bar(shown["layout"], shown["median_price"], color=plotting.BLUE, width=0.66)
    ax.bar_label(bars, labels=[plotting.lira(v) for v in shown["median_price"]], padding=3,
                 color=plotting.INK, fontsize=9)  # fmt: skip
    ax.yaxis.set_major_formatter(FuncFormatter(plotting.lira))
    ax.set_title("Median asking price by layout (rooms + living rooms)")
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
    districts, places = marts["district_price_per_sqm"], marts["neighbourhood_price_per_sqm"]
    ages, layouts, bargains = marts["age_premium"], marts["layout_price"], marts["bargain_listings"]
    money = {"median_price": ",.0f", "median_price_per_sqm": ",.0f", "price": ",.0f",
             "price_per_sqm": ",.0f", "neighbourhood_median_per_sqm": ",.0f",
             "avg_net_sqm": ".0f", "net_sqm": ".0f", "share_of_listings": ".1%",
             "ratio_to_district": ".2f", "ratio_to_neighbourhood": ".2f"}  # fmt: skip
    ranked = districts[districts["listings"] >= config.analytics.min_listings]
    solid = places[places["enough_listings"]]
    parts = [
        "# Analytics report",
        "",
        "Generated by `housing-pipeline run --stage marts` from "
        f"`lake/clean/listings.parquet` ({len(clean):,} flats for sale in Istanbul, March 2026). "
        "Prices are asking prices in lira, areas are net m². Every table is a DuckDB mart "
        "written to `lake/marts/` by a SQL file in `src/housing_pipeline/sql/`. Do not edit by "
        "hand.",
        "",
        "## 1. Districts (`01_district_price_per_sqm.sql`)",
        "",
    ]
    if len(ranked):
        top, bottom = ranked.iloc[0], ranked.iloc[-1]
        parts += [
            f"The dearest district is {top['district']} at {top['median_price_per_sqm']:,.0f} TL "
            f"per m² (median), the cheapest {bottom['district']} at "
            f"{bottom['median_price_per_sqm']:,.0f} TL: a factor of "
            f"{top['median_price_per_sqm'] / bottom['median_price_per_sqm']:.1f} for the same "
            f"square metre. (Districts with at least {config.analytics.min_listings} listings.)",
            "",
        ]
    columns = ["district", "listings", "median_price", "median_price_per_sqm", "avg_net_sqm"]
    parts += [
        "![Price map](figures/analytics_price_map.png)",
        "",
        "![Districts](figures/analytics_districts.png)",
        "",
        _md_table(ranked[columns], money),
        "",
        "## 2. Neighbourhoods (`02_neighbourhood_price_per_sqm.sql`)",
        "",
        f"{len(solid):,} of {len(places):,} neighbourhoods have at least "
        f"{config.analytics.min_listings} listings. The ten that stand out most from their own "
        "district:",
        "",
        _md_table(
            solid.nlargest(10, "ratio_to_district")[
                ["district", "neighborhood", "listings", "median_price_per_sqm",
                 "ratio_to_district"]
            ],
            money,
        ),
        "",
        "## 3. What a newer building adds (`03_age_premium.sql`)",
        "",
        "Each flat is compared with the median of its own neighbourhood, so the table does not "
        "confuse new buildings with good locations. Other differences (size, a complex, the "
        "floor) are still mixed in.",
        "",
        "![Age premium](figures/analytics_age_premium.png)",
        "",
        _md_table(
            ages[["age_band", "listings", "share_of_listings", "median_price_per_sqm",
                  "ratio_to_neighbourhood"]],
            money,
        ),
        "",
        "## 4. Layouts (`04_layout_price.sql`)",
        "",
        "![Layouts](figures/analytics_layouts.png)",
        "",
        _md_table(layouts.head(10), money),
        "",
        "## 5. Listings worth a second look (`05_bargain_listings.sql`)",
        "",
        f"A listing counts when it asks at most {config.analytics.bargain_ratio:.0%} of its "
        f"neighbourhood's median per m² and is not a basement. {len(bargains):,} of "
        f"{len(clean):,} qualify ({len(bargains) / len(clean):.1%}). The deed is the first thing "
        "to check: shared titles and flats without a title deed are cheap for a legal reason.",
        "",
        _md_table(
            bargains.groupby(bargains["deed"].fillna("not stated")).size()
            .sort_values(ascending=False).rename("listings").reset_index(),
            {},
        ),
    ]  # fmt: skip
    return "\n".join(parts)
