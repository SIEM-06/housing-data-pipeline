#!/usr/bin/env python3
"""Build ``src/housing_pipeline/data/neighbourhoods.geojson`` from OpenStreetMap borders.

Run once and committed, so the pipeline needs no map download. Input: the neighbourhood
borders of Istanbul that github.com/sahircansurmeli/istanbul-geojson exported from
OpenStreetMap ((c) OpenStreetMap contributors, ODbL 1.0), and the listings CSV. Borders are
simplified to about 25 m and matched to the listings' district and neighbourhood names.

Needs ``pip install -e ".[geo]"``. Usage: python scripts/build_boundaries.py
"""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

import pandas as pd
from shapely.geometry import MultiPolygon, Polygon, mapping, shape
from shapely.validation import make_valid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from housing_pipeline.config import load_config  # noqa: E402
from housing_pipeline.geo import BOUNDARIES_FILE, name_key  # noqa: E402

COMMIT = "c9bf151a781b6991617bde028996f95f933bd5e4"
URL = f"https://raw.githubusercontent.com/sahircansurmeli/istanbul-geojson/{COMMIT}"
SIMPLIFY_DEGREES = 0.00025
SMALLEST_PART = 2e-7  # square degrees; drops slivers left by simplification
# Listing sites and OpenStreetMap disagree on these names.
ALIASES = {
    ("bakirkoy", "senlikkoy"): "senlik",
    ("maltepe", "kucukyali"): "kucukyalimerkez",
    ("silivri", "yeni"): "yenimahalle",
    ("silivri", "cantabalaban"): "balaban",
    ("silivri", "cantasancaktepe"): "sancaktepe",
    ("silivri", "degirmenkoyfevzipasa"): "fevzipasa",
    ("silivri", "degirmenkoyismetpasa"): "ismetpasa",
    ("esenler", "ninehatun"): "nenehatun",
    ("besiktas", "nisbetiye"): "nispetiye",
    ("kartal", "yakacikyeni"): "yakacikyenimahalle",
    ("kartal", "soganlikyeni"): "soganlikyenimahalle",
    ("kartal", "orta"): "ortamahalle",
    ("kartal", "topselvi"): "topselvimahalesi",
    ("kartal", "yukari"): "yukarimahalle",
    ("gungoren", "merkez"): "gungorenmerkez",
    ("bagcilar", "merkez"): "bagcilarmerkez",
    ("eyupsultan", "ramiyeni"): "ramiyenimahalle",
    ("pendik", "yeni"): "yenimahalle",
    ("pendik", "orta"): "ortamahalle",
    ("sariyer", "sariyermerkez"): "merkez",
    ("sariyer", "bahcekoyyeni"): "bahcekoyyenimahalle",
    ("bayrampasa", "orta"): "ortamahalle",
    ("beyoglu", "mueyyetzade"): "mueyyedzade",
    ("sultangazi", "habibler"): "habipler",
}


def read_features(text: str) -> list[dict]:
    """The published file lacks a comma or two, so read its features one at a time."""
    decoder, found = json.JSONDecoder(), []
    at = text.index("[", text.index('"features"')) + 1
    while True:
        while text[at] in " \r\n\t,":
            at += 1
        if text[at] == "]":
            return found
        feature, at = decoder.raw_decode(text, at)
        found.append(feature)


def fetch(name: str) -> list[tuple[str, object]]:
    """(first part of the place name, border) of every feature in a published file."""
    with urllib.request.urlopen(f"{URL}/{name}", timeout=120) as response:
        features = read_features(response.read().decode("utf-8"))
    return [
        (f["properties"]["display_name"].split(",")[0].strip(), shape(f["geometry"]))
        for f in features
    ]


def polygons(geometry) -> list[Polygon]:
    if isinstance(geometry, Polygon):
        return [geometry]
    return [p for part in getattr(geometry, "geoms", ()) for p in polygons(part)]


def main() -> None:
    config = load_config(ROOT / "config" / "pipeline.yaml")
    listings = pd.read_csv(config.csv_path, usecols=["district", "neighborhood"])
    districts = {name: make_valid(border) for name, border in fetch("ilce_geojson.json")}
    osm = {}
    for name, border in fetch("mahalle_geojson.json"):
        # The export often leaves the district out of the name, so ask the map instead.
        centre = make_valid(border).representative_point()
        district = next((d for d, area in districts.items() if area.contains(centre)), None)
        if district:
            osm[name_key(district), name_key(name)] = border
    out, missing = [], []
    pairs = listings.value_counts(["district", "neighborhood"])
    for (district, name), count in pairs.items():
        key = (name_key(district), name_key(name))
        border = osm.get((key[0], ALIASES.get(key, key[1])))
        if border is None:
            missing.append((district, name, int(count)))
            continue
        small = make_valid(border.simplify(SIMPLIFY_DEGREES, preserve_topology=True))
        parts = [Polygon(p.exterior) for p in polygons(small) if p.area > SMALLEST_PART]
        centre = max(parts, key=lambda p: p.area).representative_point()
        rounded = json.loads(
            json.dumps(mapping(MultiPolygon(parts))), parse_float=lambda v: round(float(v), 5)
        )
        out.append(
            {
                "type": "Feature",
                "properties": {
                    "district": district,
                    "neighborhood": name,
                    "lat": round(centre.y, 5),
                    "long": round(centre.x, 5),
                },
                "geometry": rounded,
            }
        )
    out.sort(key=lambda f: (f["properties"]["district"], f["properties"]["neighborhood"]))
    collection = {
        "type": "FeatureCollection",
        "licence": "(c) OpenStreetMap contributors, ODbL 1.0, https://osm.org/copyright",
        "source": URL,
        "features": out,
    }
    BOUNDARIES_FILE.parent.mkdir(parents=True, exist_ok=True)
    BOUNDARIES_FILE.write_text(
        json.dumps(collection, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )
    lost = sum(m[2] for m in missing)
    print(f"{len(out)} borders, {BOUNDARIES_FILE.stat().st_size / 1e6:.2f} MB")
    print(f"no border for {len(missing)} neighbourhoods ({lost} listings): {missing}")


if __name__ == "__main__":
    main()
