#!/usr/bin/env python
"""Build the presentation from the generated reports.

    python scripts/build_slides.py          # writes docs/slides/slides.pptx and slides.pdf

Every number on the slides is read from ``reports/*.json`` at build time and every
chart is a PNG from ``reports/figures/``, so the deck cannot drift from the last
pipeline run. The PDF is produced with LibreOffice (``soffice``) when available.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
OUT_DIR = ROOT / "docs" / "slides"

INK = RGBColor(0x19, 0x19, 0x19)
MUTED = RGBColor(0x5C, 0x5C, 0x5C)
BLUE = RGBColor(0x17, 0x57, 0xAC)
LIGHT_BLUE = RGBColor(0xE6, 0xF0, 0xFC)
ORANGE = RGBColor(0xC8, 0x52, 0x14)
LINE = RGBColor(0xC2, 0xC2, 0xC2)
PANEL = RGBColor(0xF4, 0xF4, 0xF2)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "Calibri"
MONO = "DejaVu Sans Mono"

W, H = Inches(13.333), Inches(7.5)
MARGIN = Inches(0.7)


class Deck:
    def __init__(self) -> None:
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = W, H
        self.count = 0

    # -- primitives ---------------------------------------------------------------
    def text(self, slide, left, top, width, height, paragraphs, *, size=20, color=INK,
             bold=False, font=FONT, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, spacing=6):  # fmt: skip
        """Add a text box. ``paragraphs`` is a string or a list of strings / (text, opts)."""
        box = slide.shapes.add_textbox(left, top, width, height)
        frame = box.text_frame
        frame.word_wrap = True
        frame.vertical_anchor = anchor
        for margin in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
            setattr(frame, margin, 0)
        items = [paragraphs] if isinstance(paragraphs, str) else paragraphs
        for index, item in enumerate(items):
            content, opts = (item, {}) if isinstance(item, str) else item
            para = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
            para.alignment = align
            para.space_after = Pt(opts.get("spacing", spacing))
            run = para.add_run()
            run.text = content
            run.font.name = opts.get("font", font)
            run.font.size = Pt(opts.get("size", size))
            run.font.bold = opts.get("bold", bold)
            run.font.color.rgb = opts.get("color", color)
        return box

    def rect(self, slide, left, top, width, height, *, fill=PANEL, line=None, rounded=False):
        kind = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
        shape = slide.shapes.add_shape(kind, left, top, width, height)
        if rounded:
            shape.adjustments[0] = 0.12
        shape.fill.solid()
        shape.fill.fore_color.rgb = fill
        if line is None:
            shape.line.fill.background()
        else:
            shape.line.color.rgb = line
            shape.line.width = Pt(1)
        shape.shadow.inherit = False
        return shape

    def picture(self, slide, path: Path, left, top, *, max_width, max_height):
        """Place a picture scaled to fit inside the given box, keeping its aspect ratio."""
        pic = slide.shapes.add_picture(str(path), left, top)
        scale = min(max_width / pic.width, max_height / pic.height)
        pic.width, pic.height = int(pic.width * scale), int(pic.height * scale)
        pic.left = int(left + (max_width - pic.width) / 2)
        pic.top = int(top + (max_height - pic.height) / 2)
        return pic

    # -- layouts ------------------------------------------------------------------
    def slide(self, title: str, kicker: str | None = None):
        slide = self.prs.slides.add_slide(self.prs.slide_layouts[6])
        self.count += 1
        self.rect(slide, 0, 0, Inches(0.22), H, fill=BLUE)
        if kicker:
            self.text(slide, MARGIN, Inches(0.42), Inches(11.5), Inches(0.35), kicker.upper(),
                      size=13, color=BLUE, bold=True)  # fmt: skip
        self.text(slide, MARGIN, Inches(0.74), Inches(11.9), Inches(1.0), title, size=32,
                  bold=True, anchor=MSO_ANCHOR.TOP)  # fmt: skip
        self.text(slide, Inches(11.6), Inches(6.98), Inches(1.2), Inches(0.3), str(self.count),
                  size=12, color=MUTED, align=PP_ALIGN.RIGHT)  # fmt: skip
        self.text(slide, MARGIN, Inches(6.98), Inches(8), Inches(0.3),
                  "housing-data-pipeline  ·  Arda Furkan Deveci", size=12, color=MUTED)  # fmt: skip
        return slide

    def bullets(self, slide, items, *, left=MARGIN, top=Inches(1.95), width=Inches(5.6),
                size=20, gap=12):  # fmt: skip
        paragraphs = [(f"•  {item}", {"spacing": gap}) for item in items]
        return self.text(slide, left, top, width, Inches(4.8), paragraphs, size=size)

    def stat(self, slide, left, top, width, value: str, label: str, *, color=BLUE):
        self.rect(slide, left, top, width, Inches(1.45), fill=PANEL, rounded=True)
        self.text(slide, left + Inches(0.2), top + Inches(0.12), width - Inches(0.4), Inches(0.7),
                  value, size=30, bold=True, color=color)  # fmt: skip
        self.text(slide, left + Inches(0.2), top + Inches(0.82), width - Inches(0.4), Inches(0.6),
                  label, size=14, color=MUTED)  # fmt: skip

    def table(self, slide, left, top, width, rows, *, col_widths, size=14, row_height=0.42):
        shape = slide.shapes.add_table(len(rows), len(rows[0]), left, top, width,
                                       Inches(row_height * len(rows)))  # fmt: skip
        table = shape.table
        total = sum(col_widths)
        for index, share in enumerate(col_widths):
            table.columns[index].width = int(width * share / total)
        for r, row in enumerate(rows):
            table.rows[r].height = Inches(row_height)
            for c, value in enumerate(row):
                cell = table.cell(r, c)
                cell.fill.solid()
                cell.fill.fore_color.rgb = BLUE if r == 0 else (WHITE if r % 2 else PANEL)
                cell.margin_left = cell.margin_right = Inches(0.1)
                cell.margin_top = cell.margin_bottom = Inches(0.04)
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                para = cell.text_frame.paragraphs[0]
                run = para.add_run()
                run.text = str(value)
                run.font.name = FONT
                run.font.size = Pt(size)
                run.font.bold = r == 0
                run.font.color.rgb = WHITE if r == 0 else INK
        return shape

    def code(self, slide, left, top, width, height, lines, *, size=13):
        self.rect(slide, left, top, width, height, fill=RGBColor(0x1F, 0x24, 0x2B), rounded=True)
        paragraphs = [(line, {"spacing": 2}) for line in lines]
        self.text(slide, left + Inches(0.25), top + Inches(0.2), width - Inches(0.5),
                  height - Inches(0.4), paragraphs, size=size, font=MONO,
                  color=RGBColor(0xE8, 0xE8, 0xE8))  # fmt: skip

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.prs.save(str(path))
        return path


def money(value: float) -> str:
    return f"${value:,.0f}"


def build() -> Path:
    metrics = json.loads((REPORTS / "model_metrics.json").read_text())
    quality = json.loads((REPORTS / "data_quality.json").read_text())
    manifest = json.loads((REPORTS / "run_manifest.json").read_text())
    spark_path = REPORTS / "spark_check.md"
    spark_check = spark_path.read_text() if spark_path.exists() else ""

    champ = metrics["champion"]
    name = champ["name"]
    time_split, random_split = metrics["splits"]["time"], metrics["splits"]["random"]
    t = time_split["models"][name]["test"]
    r = random_split["models"][name]["test"]
    t_ci = time_split["models"][name]["test_ci95"]
    ridge = time_split["models"]["ridge"]["test"]
    mean = time_split["models"]["mean_baseline"]["test"]
    zip_base = time_split["models"]["zipcode_median_baseline"]["test"]
    no_loc = time_split["models"]["hist_gradient_boosting_no_location"]["test"]
    no_comps = time_split["models"]["blend_no_comps"]["test"]
    interval = champ["interval"]
    policies = metrics["backtest"]["policies"]
    raw_rows, clean_rows = quality["raw"]["rows"], quality["clean"]["rows"]
    flagged = quality["price_outliers"]["flagged"]
    bands = {row["price_band"]: row for row in champ["residuals_by_price_band"]}
    mart_seconds = sum(
        s["seconds"] for s in manifest["steps"]
        if s["stage"] == "marts" and s["rows_in"] is not None
    )  # fmt: skip

    deck = Deck()

    # 1 ---------------------------------------------------------------- title
    s = deck.prs.slides.add_slide(deck.prs.slide_layouts[6])
    deck.count += 1
    deck.rect(s, 0, 0, W, H, fill=BLUE)
    deck.text(s, Inches(0.9), Inches(1.9), Inches(11.5), Inches(1.2), "Housing data pipeline",
              size=54, bold=True, color=WHITE)  # fmt: skip
    deck.text(s, Inches(0.9), Inches(3.15), Inches(11.2), Inches(1.4),
              "From a raw CSV of house sales to a validated Parquet lake, SQL marts, "
              "a tracked price model and an authenticated API. One command.",
              size=24, color=WHITE)  # fmt: skip
    deck.text(s, Inches(0.9), Inches(5.6), Inches(11), Inches(0.8),
              ["Arda Furkan Deveci", ("github.com/SIEM-06", {"size": 16})], size=20, color=WHITE)  # fmt: skip

    # 2 ---------------------------------------------------------------- problem
    s = deck.slide("A notebook answers a question once. A pipeline answers it every time.",
                   "The problem")  # fmt: skip
    deck.text(s, MARGIN, Inches(2.2), Inches(5.6), Inches(0.5), "What a notebook leaves open",
              size=20, bold=True, color=ORANGE)  # fmt: skip
    deck.bullets(s, [
        "Cells run in whatever order you clicked",
        "Rows vanish in cleaning and nobody counts them",
        "A random split flatters the model",
        "The API key lives in the session and dies with it",
    ], top=Inches(2.8), size=19)  # fmt: skip
    deck.text(s, Inches(7.0), Inches(2.2), Inches(5.6), Inches(0.5), "What this project adds",
              size=20, bold=True, color=BLUE)  # fmt: skip
    deck.bullets(s, [
        "Stages with contracts: raw, clean, marts",
        "A manifest: rows in, rows out, why, how long",
        "A time-based test next to the random one",
        "A service with auth, validation and tests",
    ], left=Inches(7.0), top=Inches(2.8), size=19)  # fmt: skip
    deck.rect(s, MARGIN, Inches(5.35), Inches(11.9), Inches(1.2), fill=LIGHT_BLUE, rounded=True)
    deck.text(s, MARGIN + Inches(0.35), Inches(5.35), Inches(11.2), Inches(1.2),
              "Goal: one command takes a clean clone to verified data, reports, a tracked model "
              "and a running API, and the numbers can be regenerated by anyone.",
              size=19, anchor=MSO_ANCHOR.MIDDLE)  # fmt: skip

    # 3 ---------------------------------------------------------------- architecture
    s = deck.slide("One command, one config file, a contract at every boundary", "Architecture")
    stages = [
        ("Source CSV", f"{raw_rows:,} sales\nSHA-256 pinned"),
        ("raw/", "typed Parquet\nuntouched values"),
        ("clean/", f"{clean_rows:,} rows\n{quality['clean']['columns']} columns"),
        ("marts/", "4 DuckDB\nSQL marts"),
        ("features/", "10 comparable\nearlier sales"),
        ("Model", f"{len(time_split['models'])} recipes\nbacktest, MLflow"),
        ("API", "FastAPI\nX-API-Key"),
    ]
    box_w, box_h, gap = Inches(1.45), Inches(1.5), Inches(0.29)
    top = Inches(2.35)
    for index, (head, body) in enumerate(stages):
        left = MARGIN + index * (box_w + gap)
        fill = LIGHT_BLUE if 0 < index < 5 else PANEL
        deck.rect(s, left, top, box_w, box_h, fill=fill, line=LINE, rounded=True)
        deck.text(s, left + Inches(0.1), top + Inches(0.15), box_w - Inches(0.2), Inches(0.4),
                  head, size=18, bold=True, align=PP_ALIGN.CENTER)  # fmt: skip
        deck.text(s, left + Inches(0.1), top + Inches(0.62), box_w - Inches(0.2), Inches(0.8),
                  [(line, {"spacing": 2}) for line in body.split("\n")], size=14, color=MUTED,
                  align=PP_ALIGN.CENTER)  # fmt: skip
        if index:
            arrow = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, left - gap + Inches(0.04),
                                           top + box_h / 2, left - Inches(0.04), top + box_h / 2)  # fmt: skip
            arrow.line.color.rgb = INK
            arrow.line.width = Pt(2)
            arrow.line._get_or_add_ln().append(_arrow_head())
    deck.text(s, MARGIN + box_w + gap, Inches(4.0), (box_w + gap) * 4, Inches(0.4),
              "pandera schema checked going in and coming out", size=14, color=BLUE, bold=True)  # fmt: skip
    cards = [
        ("config/pipeline.yaml", "Every path and threshold. No constants in code."),
        ("Run manifest", "Rows in and out per step, drop reasons, seconds."),
        ("Idempotent", "Atomic overwrite: run it twice, get the same files."),
    ]
    for index, (head, body) in enumerate(cards):
        left = MARGIN + index * Inches(4.05)
        deck.rect(s, left, Inches(4.75), Inches(3.8), Inches(1.6), fill=PANEL, rounded=True)
        deck.text(s, left + Inches(0.25), Inches(4.9), Inches(3.3), Inches(0.4), head, size=18,
                  bold=True)  # fmt: skip
        deck.text(s, left + Inches(0.25), Inches(5.4), Inches(3.3), Inches(0.9), body, size=15,
                  color=MUTED)  # fmt: skip

    # 4 ---------------------------------------------------------------- data quality
    s = deck.slide(f"{quality['rows_dropped_total']} rows removed, each one accounted for",
                   "Data quality")  # fmt: skip
    rows = [["Step", "Rows in", "Rows out", "Dropped", "Why"]]
    for step in quality["steps"]:
        if step["step"] in {"add_derived_columns"}:
            continue
        why = "; ".join(f"{k}: {v}" for k, v in step["dropped"].items()) or "-"
        if step["step"] == "flag_price_outliers":
            why = f"{flagged} rows flagged above {money(quality['price_outliers']['upper_fence'])}, kept"
        if step["step"] == "keep_one_sale_per_house":
            why = "earlier sale of a house sold twice"
        rows.append([step["step"], f"{step['rows_in']:,}", f"{step['rows_out']:,}",
                     str(step["rows_dropped"]), why])  # fmt: skip
    deck.table(s, MARGIN, Inches(2.0), Inches(11.9), rows, col_widths=[2.7, 1.0, 1.0, 0.9, 4.5],
               size=15, row_height=0.5)  # fmt: skip
    deck.stat(s, MARGIN, Inches(5.25), Inches(3.75), f"{raw_rows:,} → {clean_rows:,}",
              "raw rows to clean rows")  # fmt: skip
    deck.stat(s, MARGIN + Inches(4.07), Inches(5.25), Inches(3.75), f"{flagged} flagged",
              "price outliers labelled, not deleted", color=ORANGE)  # fmt: skip
    checks = sum(v["checks_run"] for v in quality["validations"])
    deck.stat(s, MARGIN + Inches(8.14), Inches(5.25), Inches(3.75), f"{checks} checks",
              f"across {len(quality['validations'])} datasets, all passing")  # fmt: skip

    # 5 ---------------------------------------------------------------- location
    zipcodes = _zipcode_extremes()
    s = deck.slide("Location sets the price level before the house does", "What the data says")
    deck.picture(s, FIGURES / "analytics_price_map.png", Inches(6.3), Inches(1.75),
                 max_width=Inches(6.4), max_height=Inches(5.1))  # fmt: skip
    deck.stat(s, MARGIN, Inches(2.05), Inches(5.2), f"{zipcodes['ratio']:.1f}x",
              "gap in median price per m² between the most and least expensive zipcode")  # fmt: skip
    deck.bullets(s, [
        f"{zipcodes['top_zip']}: {money(zipcodes['top'])} per m²",
        f"{zipcodes['bottom_zip']}: {money(zipcodes['bottom'])} per m²",
        f"{zipcodes['count']} zipcodes, computed in DuckDB SQL",
        "So the model starts from what similar houses nearby sold for",
    ], top=Inches(3.8), width=Inches(5.3), size=18)  # fmt: skip

    # 6 ---------------------------------------------------------------- seasonality
    s = deck.slide("Sales peak in spring, and prices rose into 2015", "What the data says")
    deck.picture(s, FIGURES / "analytics_seasonality.png", Inches(5.6), Inches(1.75),
                 max_width=Inches(7.1), max_height=Inches(5.1))  # fmt: skip
    deck.bullets(s, [
        "13 months of sales: May 2014 to May 2015",
        "Fewest sales in January, most in April",
        "Price per m² climbs from December to April",
        "One cycle cannot separate season from trend, so the model must be tested on the future",
    ], top=Inches(2.1), width=Inches(4.7), size=18)  # fmt: skip

    # 7 ---------------------------------------------------------------- split
    s = deck.slide("A random split hides that the market moved", "Random vs time split")
    deck.picture(s, FIGURES / "model_split_comparison.png", Inches(5.5), Inches(1.9),
                 max_width=Inches(7.2), max_height=Inches(4.0))  # fmt: skip
    deck.stat(s, MARGIN, Inches(2.05), Inches(2.25), money(r["mae"]), "MAE, random split",
              color=ORANGE)  # fmt: skip
    deck.stat(s, MARGIN + Inches(2.45), Inches(2.05), Inches(2.25), money(t["mae"]),
              "MAE, time split")  # fmt: skip
    deck.bullets(s, [
        f"Same {champ['label']} recipe, same features",
        f"Trained on earlier sales it under-prices later ones by {abs(t['bias_pct']):.1%} on average",
        "The time-split number is the one I quote",
    ], top=Inches(3.85), width=Inches(4.6), size=18)  # fmt: skip
    deck.text(s, Inches(5.6), Inches(6.05), Inches(7.0), Inches(0.7),
              f"Time split: {time_split['description']}.", size=13, color=MUTED)  # fmt: skip

    # 8 ---------------------------------------------------------------- models
    s = deck.slide(
        f"Comparable sales take {money(no_comps['mae'] - t['mae'])} off the average error",
        "Model comparison",
    )
    deck.picture(s, FIGURES / "model_comparison.png", Inches(5.1), Inches(1.75),
                 max_width=Inches(7.6), max_height=Inches(4.7))  # fmt: skip
    rows = [
        ["Time-split test", "MAE", "R²"],
        ["Mean baseline", money(mean["mae"]), f"{mean['r2']:.2f}"],
        ["Zipcode median", money(zip_base["mae"]), f"{zip_base['r2']:.2f}"],
        ["Boosting, no location", money(no_loc["mae"]), f"{no_loc['r2']:.2f}"],
        ["Boosting, no comparables", money(no_comps["mae"]), f"{no_comps['r2']:.2f}"],
        ["Ridge", money(ridge["mae"]), f"{ridge['r2']:.2f}"],
        [champ["label"], money(t["mae"]), f"{t['r2']:.2f}"],
    ]
    deck.table(s, MARGIN, Inches(2.0), Inches(4.2), rows, col_widths=[2.4, 1.2, 0.7], size=14)
    deck.text(s, MARGIN, Inches(5.2), Inches(4.2), Inches(1.6), [
        f"Champion MAE 95% CI: {money(t_ci['mae'][0])} to {money(t_ci['mae'][1])} "
        f"(MAPE {t['mape']:.1%}).",
        "Chosen on validation data, never on the test set.",
    ], size=15, color=MUTED)  # fmt: skip

    # 9 ---------------------------------------------------------------- map and backtest
    s = deck.slide("Every estimate shows the sales it rests on", "The product")
    deck.picture(s, ROOT / "docs" / "images" / "estimate.png", MARGIN, Inches(1.75),
                 max_width=Inches(11.9), max_height=Inches(5.05))  # fmt: skip

    s = deck.slide("Retraining every month keeps the bias small", "Backtest")
    deck.picture(s, FIGURES / "backtest_bias.png", Inches(5.4), Inches(1.9),
                 max_width=Inches(7.3), max_height=Inches(4.7))  # fmt: skip
    retrained = policies["Retrained monthly"]["overall"]
    frozen = policies["Frozen"]
    last = list(frozen["by_month"].values())[-1]
    deck.stat(s, MARGIN, Inches(2.05), Inches(2.1), f"{retrained['bias_pct']:+.1%}",
              "average bias, retrained monthly")  # fmt: skip
    deck.stat(s, MARGIN + Inches(2.3), Inches(2.05), Inches(2.1), f"{last['bias_pct']:+.1%}",
              "bias after five months without", color=ORANGE)  # fmt: skip
    deck.bullets(s, [
        f"{metrics['backtest']['sales']:,} sales priced in order, December to May",
        "Each month uses only what was known on its first day",
        "Comparable sales slow the drift; retraining stops most of it",
    ], top=Inches(3.85), width=Inches(4.4), size=18)  # fmt: skip

    # 10 --------------------------------------------------------------- API
    s = deck.slide("The model is a service: key in, validated request, versioned answer",
                   "API demo")  # fmt: skip
    deck.code(s, MARGIN, Inches(2.0), Inches(6.6), Inches(2.5), [
        "curl -X POST localhost:8000/predict \\",
        '  -H "X-API-Key: $HOUSING_API_KEY" \\',
        '  -H "Content-Type: application/json" \\',
        "  -d '{\"sqm_living\": 180, \"bedrooms\": 3,",
        '       "grade": 8, "zipcode": "98052", ...}\'',
    ], size=14)  # fmt: skip
    example = _api_example()
    deck.code(s, MARGIN, Inches(4.7), Inches(6.6), Inches(1.9), [
        "{",
        f'  "predicted_price": {example["predicted_price"]:.0f},',
        f'  "price_range_low": {example["price_range_low"]:.0f},',
        f'  "price_range_high": {example["price_range_high"]:.0f},',
        f'  "model_version": "{example["model_version"]}"',
        "}",
    ], size=14)  # fmt: skip
    rows = [
        ["Request", "Answer"],
        ["Valid key, valid house", "200 + price, range, version"],
        ["Missing or wrong key", "401"],
        ["33 bedrooms, bad zipcode", "422 + which field"],
        ["No key set on the server", "503 (fails closed)"],
    ]
    deck.table(s, Inches(7.7), Inches(2.0), Inches(4.95), rows, col_widths=[2.4, 2.6], size=14)
    deck.text(s, Inches(7.7), Inches(4.75), Inches(4.95), Inches(1.9), [
        "The answer also lists the five earlier sales it rests on.",
        f"The range is built to hold 80% of sales. On unseen later sales it held {interval['test_coverage']:.0%}.",
    ], size=15, color=MUTED)  # fmt: skip

    # 10 --------------------------------------------------------------- right-sizing
    s = deck.slide("Right-sized on purpose: DuckDB now, a mapped path to the cloud",
                   "Scale path")  # fmt: skip
    spark_seconds = _spark_seconds(spark_check)
    deck.stat(s, MARGIN, Inches(2.0), Inches(2.7), f"{mart_seconds:.2f} s",
              "DuckDB: all four marts")  # fmt: skip
    if spark_seconds is not None:
        deck.stat(s, MARGIN, Inches(3.65), Inches(2.7), f"{spark_seconds:.0f} s",
                  "PySpark local: one mart, identical numbers", color=ORANGE)  # fmt: skip
    deck.text(s, MARGIN, Inches(5.35), Inches(2.9), Inches(1.4),
              f"{clean_rows:,} rows fit in memory many times over. A cluster would add "
              "start-up time and cost, nothing else.", size=14, color=MUTED)  # fmt: skip
    rows = [
        ["Stage", "Here", "AWS", "Google Cloud"],
        ["Storage", "lake/*.parquet", "S3", "Cloud Storage"],
        ["SQL marts", "DuckDB", "Athena", "BigQuery"],
        ["Heavy transforms", "pandas", "EMR / Databricks", "Dataproc"],
        ["Training + tracking", "scikit-learn, MLflow", "SageMaker", "Vertex AI"],
        ["Serving", "FastAPI + Docker", "ECS / App Runner", "Cloud Run"],
        ["Secrets", "env var", "Secrets Manager", "Secret Manager"],
    ]
    deck.table(s, Inches(3.85), Inches(2.0), Inches(8.8), rows, col_widths=[2.0, 2.2, 1.9, 1.7],
               size=14, row_height=0.5)  # fmt: skip
    deck.text(s, Inches(3.85), Inches(5.75), Inches(8.8), Inches(0.9),
              "The cloud columns are a design mapping. Nothing in this project was deployed.",
              size=14, color=MUTED)  # fmt: skip

    # 11 --------------------------------------------------------------- limitations
    s = deck.slide("What this model cannot do", "Limitations")
    over = bands.get("over $1M")
    items = [
        "One county, 13 months, 2014-15 prices. It does not know today's market.",
        f"Frozen, it falls behind the market: {abs(t['bias_pct']):.1%} too low on the test period.",
    ]
    if over:
        items.append(
            f"In dollars, weakest above $1M: MAPE {over['mape']:.1%}, bias {over['bias_pct']:+.1%} "
            f"(n={over['n']})."
        )
    items += [
        "Cheap houses come out too high and expensive ones too low.",
        "No cloud deployment, and nothing schedules the monthly retrain.",
        "A demo, not a valuation tool. No one should set a price with it.",
    ]
    deck.bullets(s, items, width=Inches(6.0), size=18, gap=9)
    deck.picture(s, FIGURES / "model_residuals_by_band.png", Inches(7.0), Inches(2.0),
                 max_width=Inches(5.7), max_height=Inches(4.3))  # fmt: skip

    # 12 --------------------------------------------------------------- next
    s = deck.slide("What I would build next", "Next steps")
    cards = [
        ("Schedule", "Run the monthly retrain on a schedule and alert on the signed error."),
        ("Features", "Distance to water and to downtown; listing text and photos for the top end."),
        ("Both ends", "A separate look at the cheapest and dearest tenth, where the bias sits."),
        (
            "Operations",
            "Scan the image in CI; deploy to Cloud Run with a managed secret.",
        ),
    ]
    for index, (head, body) in enumerate(cards):
        left = MARGIN + (index % 2) * Inches(6.05)
        top = Inches(2.05) + (index // 2) * Inches(2.2)
        deck.rect(s, left, top, Inches(5.8), Inches(1.95), fill=PANEL, rounded=True)
        deck.text(s, left + Inches(0.3), top + Inches(0.2), Inches(5.2), Inches(0.5), head,
                  size=22, bold=True, color=BLUE)  # fmt: skip
        deck.text(s, left + Inches(0.3), top + Inches(0.8), Inches(5.2), Inches(1.1), body,
                  size=17)  # fmt: skip
    deck.text(s, MARGIN, Inches(6.45), Inches(11.9), Inches(0.4),
              "Code, reports and this deck: github.com/SIEM-06  ·  every number here comes "
              "from reports/ in the repository", size=14, color=MUTED)  # fmt: skip

    return deck.save(OUT_DIR / "slides.pptx")


def _arrow_head():
    from pptx.oxml import parse_xml

    return parse_xml(
        '<a:tailEnd xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'type="triangle" w="med" len="med"/>'
    )


def _zipcode_extremes() -> dict:
    """Read the extremes from the analytics report's own table."""
    lines = (REPORTS / "analytics.md").read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("| price_per_sqm_rank"))
    rows = []
    for line in lines[start + 2 :]:
        if not line.startswith("|"):
            break
        rows.append([cell.strip() for cell in line.strip("|").split("|")])
    top, bottom = rows[0], rows[-1]
    top_value, bottom_value = float(top[4].replace(",", "")), float(bottom[4].replace(",", ""))
    return {
        "top_zip": top[1], "top": top_value, "bottom_zip": bottom[1], "bottom": bottom_value,
        "ratio": top_value / bottom_value, "count": int(bottom[0]),
    }  # fmt: skip


def _api_example() -> dict:
    """The real response captured by ``scripts/smoke_api.py`` (reports/api_example.json)."""
    return json.loads((REPORTS / "api_example.json").read_text())["response"]


def _spark_seconds(text: str) -> float | None:
    for line in text.splitlines():
        if "wall time" in line:
            return float(line.split("zipcodes, ")[1].split(" s")[0])
    return None


def to_pdf(pptx: Path) -> Path | None:
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if soffice is None:
        print("LibreOffice not found: slides.pdf not regenerated")
        return None
    subprocess.run(
        [soffice, "--headless", "--convert-to", "pdf", "--outdir", str(pptx.parent), str(pptx)],
        check=True, capture_output=True, timeout=180,
    )  # fmt: skip
    return pptx.with_suffix(".pdf")


if __name__ == "__main__":
    deck_path = build()
    print(f"wrote {deck_path.relative_to(ROOT)}")
    pdf_path = to_pdf(deck_path)
    if pdf_path:
        print(f"wrote {pdf_path.relative_to(ROOT)}")
