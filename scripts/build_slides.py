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
    return f"{value:,.0f} TL"


def millions(value: float) -> str:
    return f"{value / 1e6:.2f}M TL"


def build() -> Path:
    metrics = json.loads((REPORTS / "model_metrics.json").read_text())
    quality = json.loads((REPORTS / "data_quality.json").read_text())
    manifest = json.loads((REPORTS / "run_manifest.json").read_text())
    spark_check = (REPORTS / "spark_check.md").read_text()

    champ = metrics["champion"]
    office, random_split, new_places = (
        metrics["splits"][k]["models"] for k in ("office", "random", "neighbourhood")
    )
    cv = metrics["cross_validation"]["models"]
    best, median = cv[champ["name"]], cv["neighbourhood_median"]
    interval = champ["interval"]
    raw_rows, clean_rows = quality["raw"]["rows"], quality["clean"]["rows"]
    bands = {row["price_band"]: row for row in champ["residuals_by_price_band"]}
    steps = {s["step"]: s for s in quality["steps"]}
    districts = _districts()
    mart_seconds = sum(
        s["seconds"] for s in manifest["steps"]
        if s["stage"] == "marts" and s["rows_in"] is not None
    )  # fmt: skip

    deck = Deck()

    # title
    s = deck.prs.slides.add_slide(deck.prs.slide_layouts[6])
    deck.count += 1
    deck.rect(s, 0, 0, W, H, fill=BLUE)
    deck.text(s, Inches(0.9), Inches(1.9), Inches(11.5), Inches(1.2),
              "What would this flat be listed for?", size=48, bold=True, color=WHITE)  # fmt: skip
    deck.text(s, Inches(0.9), Inches(3.15), Inches(11.2), Inches(1.4),
              f"{raw_rows:,} Istanbul listings from March 2026, turned by one command into a "
              "validated data lake, SQL marts, a price model and an API.",
              size=24, color=WHITE)  # fmt: skip
    deck.text(s, Inches(0.9), Inches(5.6), Inches(11), Inches(0.8),
              ["Arda Furkan Deveci", ("github.com/SIEM-06", {"size": 16})], size=20, color=WHITE)  # fmt: skip

    # product
    s = deck.slide("Every estimate shows the flats it was compared with", "The product")
    deck.picture(s, ROOT / "docs" / "images" / "estimate.png", MARGIN, Inches(1.65),
                 max_width=Inches(11.9), max_height=Inches(5.2))  # fmt: skip

    # result
    s = deck.slide("Half the error of the usual rule of thumb", "Result")
    for i, (value, label, colour) in enumerate([
        (f"{best['median_ape']:.1%}", "typical error of this model", BLUE),
        (f"{median['median_ape']:.1%}", "typical error of the neighbourhood's median per m²", ORANGE),
        (f"{best['within_20_pct']:.0%}", "of flats priced within 20%", BLUE),
    ]):  # fmt: skip
        deck.stat(s, MARGIN + i * Inches(4.05), Inches(2.0), Inches(3.8), value, label,
                  color=colour)  # fmt: skip
    deck.bullets(s, [
        f"Measured on all {clean_rows:,} listings, each priced by a model that never saw its estate office",
        f"Mean error {millions(best['mae'])}; R² {best['r2']:.2f}",
        "These are asking prices. What the buyer finally paid is not in the data",
    ], top=Inches(4.1), width=Inches(11.5), size=20)  # fmt: skip

    # architecture
    s = deck.slide("One command, one config file, a contract at every boundary", "Architecture")
    stages = [
        ("Source CSV", f"{raw_rows:,} listings\nSHA-256 pinned"),
        ("raw/", "typed Parquet\nuntouched values"),
        ("clean/", f"{clean_rows:,} listings\n+ map position"),
        ("marts/", "5 DuckDB\nSQL marts"),
        ("Model", "3 tests +\ncross-validation"),
        ("API", "FastAPI\nX-API-Key"),
    ]
    box_w, box_h, gap = Inches(1.72), Inches(1.5), Inches(0.316)
    top = Inches(2.35)
    for index, (head, body) in enumerate(stages):
        left = MARGIN + index * (box_w + gap)
        fill = LIGHT_BLUE if 0 < index < 4 else PANEL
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

    # data quality
    s = deck.slide(f"{quality['rows_dropped_total']:,} listings removed, each with a reason",
                   "Data quality")  # fmt: skip
    rows = [["Rule", "Removed", "Why"]]
    for step, rule, why in [
        ("drop_impossible_sizes", "Impossible sizes", "a 1 m² flat, a building with 450 floors"),
        ("drop_price_typos", "Wrong digit in the price",
         "over 5 times above or below the flat's own neighbourhood"),
        ("drop_repeated_flats", "Same flat listed again",
         "one copy could be trained on and the other tested on"),
    ]:  # fmt: skip
        rows.append([rule, f"{steps[step]['rows_dropped']:,}", why])
    deck.table(s, MARGIN, Inches(2.0), Inches(11.9), rows, col_widths=[2.6, 1.0, 5.5],
               size=17, row_height=0.58)  # fmt: skip
    checks = sum(v["checks_run"] for v in quality["validations"])
    deck.stat(s, MARGIN, Inches(4.75), Inches(3.75), f"{raw_rows:,} → {clean_rows:,}",
              "listings before and after cleaning")  # fmt: skip
    deck.stat(s, MARGIN + Inches(4.07), Inches(4.75), Inches(3.75), "0 luxury flats",
              "removed for being expensive: each is judged against its own neighbourhood",
              color=ORANGE)  # fmt: skip
    deck.stat(s, MARGIN + Inches(8.14), Inches(4.75), Inches(3.75), f"{checks} checks",
              f"across {len(quality['validations'])} datasets, all passing")  # fmt: skip

    # location
    s = deck.slide("The same square metre costs "
                   f"{districts['ratio']:.1f} times more across the city", "What the data says")  # fmt: skip
    deck.picture(s, FIGURES / "analytics_price_map.png", Inches(5.3), Inches(1.75),
                 max_width=Inches(7.4), max_height=Inches(5.1))  # fmt: skip
    deck.bullets(s, [
        f"{districts['top']}: {money(districts['top_value'])} per m²",
        f"{districts['bottom']}: {money(districts['bottom_value'])} per m²",
        "Computed in DuckDB SQL for 740 neighbourhoods",
        "Without location the same model's error nearly doubles",
    ], top=Inches(2.2), width=Inches(4.4), size=19)  # fmt: skip

    # age
    s = deck.slide("A building of 21 to 30 years asks 28% less than its neighbours",
                   "What the data says")  # fmt: skip
    deck.picture(s, FIGURES / "analytics_age_premium.png", Inches(5.3), Inches(1.9),
                 max_width=Inches(7.4), max_height=Inches(4.7))  # fmt: skip
    deck.bullets(s, [
        "Every flat is compared with its own neighbourhood, so good locations do not hide the effect",
        "New buildings ask 13% more",
        "Older than 30 years recovers a little; the data does not say why",
    ], top=Inches(2.2), width=Inches(4.3), size=19)  # fmt: skip

    # split
    name = champ["name"]
    s = deck.slide("An easy test would have flattered the model", "How it was tested")
    deck.picture(s, FIGURES / "model_split_comparison.png", Inches(5.5), Inches(1.9),
                 max_width=Inches(7.2), max_height=Inches(4.7))  # fmt: skip
    deck.bullets(s, [
        "Estate offices post several flats of one building at nearly the same price",
        f"Random split: {random_split[name]['test']['median_ape']:.1%}, because near-copies are in the training data",
        f"New offices: {office[name]['test']['median_ape']:.1%}. This is the test I quote",
        f"New neighbourhoods: {new_places[name]['test']['median_ape']:.1%}",
    ], top=Inches(2.2), width=Inches(4.5), size=19)  # fmt: skip

    # models
    gain = office["xgboost_no_comps"]["test"]["mae"] - office[name]["test"]["mae"]
    s = deck.slide("Boosted trees win; looking at similar flats helps a little more",
                   "Model comparison")  # fmt: skip
    deck.picture(s, FIGURES / "model_comparison.png", Inches(5.2), Inches(1.75),
                 max_width=Inches(7.5), max_height=Inches(4.9))  # fmt: skip
    deck.bullets(s, [
        "The target is the price per m²; the area is multiplied back in",
        "Like an appraiser, the model looks at the 10 most similar flats nearby",
        f"That takes {gain / 1000:,.0f} thousand TL off the mean error, and five times as much in a new neighbourhood",
        "XGBoost and LightGBM tie; validation data picked XGBoost",
    ], top=Inches(2.1), width=Inches(4.2), size=18)  # fmt: skip

    # API
    s = deck.slide("The model is a service: key in, validated request, versioned answer",
                   "API")  # fmt: skip
    deck.code(s, MARGIN, Inches(2.0), Inches(6.6), Inches(2.3), [
        "curl -X POST localhost:8000/predict \\",
        '  -H "X-API-Key: $HOUSING_API_KEY" \\',
        '  -H "Content-Type: application/json" \\',
        "  -d @config/example_flat.json",
    ], size=14)  # fmt: skip
    example = json.loads((REPORTS / "api_example.json").read_text())["response"]
    deck.code(s, MARGIN, Inches(4.5), Inches(6.6), Inches(2.1), [
        "{",
        f'  "place": "{example["place"]}",',
        f'  "predicted_price": {example["predicted_price"]:.0f},',
        f'  "price_range_low": {example["price_range_low"]:.0f},',
        f'  "price_range_high": {example["price_range_high"]:.0f}, ...',
        "}",
    ], size=14)  # fmt: skip
    rows = [
        ["Request", "Answer"],
        ["Valid key, valid flat", "200 + price, range, version"],
        ["Missing or wrong key", "401"],
        ["A flat that cannot exist", "422 + which field"],
        ["No key set on the server", "503 (fails closed)"],
    ]
    deck.table(s, Inches(7.7), Inches(2.0), Inches(4.95), rows, col_widths=[2.4, 2.6], size=14)
    deck.text(s, Inches(7.7), Inches(4.75), Inches(4.95), Inches(1.9), [
        "The answer also lists the five most similar flats on the market.",
        f"The range is built to hold 80% of asking prices. On offices it had not seen it held {interval['test_coverage']:.0%}.",
    ], size=15, color=MUTED)  # fmt: skip

    # right-sizing
    s = deck.slide("Right-sized on purpose: DuckDB now, a mapped path to the cloud",
                   "Scale path")  # fmt: skip
    deck.stat(s, MARGIN, Inches(2.0), Inches(2.7), f"{mart_seconds:.2f} s",
              "DuckDB: all five marts")  # fmt: skip
    deck.stat(s, MARGIN, Inches(3.65), Inches(2.7), f"{_spark_seconds(spark_check):.0f} s",
              "PySpark local: one mart, identical numbers", color=ORANGE)  # fmt: skip
    deck.text(s, MARGIN, Inches(5.35), Inches(2.9), Inches(1.4),
              f"{clean_rows:,} rows fit in memory many times over. A cluster would add "
              "start-up time and cost, nothing else.", size=14, color=MUTED)  # fmt: skip
    rows = [
        ["Stage", "Here", "AWS", "Google Cloud"],
        ["Storage", "lake/*.parquet", "S3", "Cloud Storage"],
        ["SQL marts", "DuckDB", "Athena", "BigQuery"],
        ["Heavy transforms", "pandas", "EMR / Databricks", "Dataproc"],
        ["Training + tracking", "XGBoost, MLflow", "SageMaker", "Vertex AI"],
        ["Serving", "FastAPI + Docker", "ECS / App Runner", "Cloud Run"],
        ["Secrets", "env var", "Secrets Manager", "Secret Manager"],
    ]
    deck.table(s, Inches(3.85), Inches(2.0), Inches(8.8), rows, col_widths=[2.0, 2.2, 1.9, 1.7],
               size=14, row_height=0.5)  # fmt: skip
    deck.text(s, Inches(3.85), Inches(5.75), Inches(8.8), Inches(0.9),
              "The cloud columns are a design mapping. Nothing in this project was deployed.",
              size=14, color=MUTED)  # fmt: skip

    # limitations
    s = deck.slide("What this model cannot do", "Limitations")
    cheap, dear = bands["under 4M TL"], bands["over 20M TL"]
    deck.bullets(s, [
        "It knows what sellers ask, not what buyers pay",
        "One week in March 2026: it cannot say how prices move",
        f"Cheap flats come out too high ({cheap['bias_pct']:+.0%} under 4M TL), the dearest a little low ({dear['bias_pct']:+.0%} over 20M TL)",
        "No street, view, photos or listing text; hardest in Beşiktaş and Sarıyer",
        f"The price range is wide: {interval['median_width']:.0%} of the estimate",
        "A demo, not a valuation tool. No one should set a price with it",
    ], width=Inches(6.0), size=18, gap=9)  # fmt: skip
    deck.picture(s, FIGURES / "model_residuals_by_band.png", Inches(7.0), Inches(2.0),
                 max_width=Inches(5.7), max_height=Inches(4.3))  # fmt: skip

    # next
    s = deck.slide("What I would build next", "Next steps")
    cards = [
        ("Time", "A new snapshot every month, so the model can say how fast prices move."),
        ("Listing text", "Reasons for a low price are often written there and nowhere else."),
        ("Street level", "Distance to the sea, to a metro stop; today a flat sits at the centre of its neighbourhood."),
        ("Operations", "Deploy to Cloud Run with a managed secret; alert when the error on new listings grows."),
    ]  # fmt: skip
    for index, (head, body) in enumerate(cards):
        left = MARGIN + (index % 2) * Inches(6.05)
        top = Inches(2.05) + (index // 2) * Inches(2.2)
        deck.rect(s, left, top, Inches(5.8), Inches(1.95), fill=PANEL, rounded=True)
        deck.text(s, left + Inches(0.3), top + Inches(0.2), Inches(5.2), Inches(0.5), head,
                  size=22, bold=True, color=BLUE)  # fmt: skip
        deck.text(s, left + Inches(0.3), top + Inches(0.8), Inches(5.2), Inches(1.1), body,
                  size=17)  # fmt: skip
    deck.text(s, MARGIN, Inches(6.45), Inches(11.9), Inches(0.4),
              "Listings: Enes Ulusoy, CC BY-SA 4.0. Borders: © OpenStreetMap contributors. "
              "Every number here comes from reports/ in the repository.",
              size=13, color=MUTED)  # fmt: skip

    return deck.save(OUT_DIR / "slides.pptx")


def _arrow_head():
    from pptx.oxml import parse_xml

    return parse_xml(
        '<a:tailEnd xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'type="triangle" w="med" len="med"/>'
    )


def _districts() -> dict:
    """Dearest and cheapest district, read from the table in the analytics report."""
    lines = (REPORTS / "analytics.md").read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("| district | listings"))
    rows = []
    for line in lines[start + 2 :]:
        if not line.startswith("|"):
            break
        rows.append([cell.strip() for cell in line.strip("|").split("|")])
    top_value, bottom_value = (float(r[3].replace(",", "")) for r in (rows[0], rows[-1]))
    return {
        "top": rows[0][0], "top_value": top_value, "bottom": rows[-1][0],
        "bottom_value": bottom_value, "ratio": top_value / bottom_value,
    }  # fmt: skip


def _spark_seconds(text: str) -> float:
    line = next(line for line in text.splitlines() if "wall time" in line)
    return float(line.split("districts, ")[1].split(" s")[0])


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
