"""Neighbourhood borders and centres of Istanbul (OpenStreetMap, ODbL 1.0).

The listings name a district and a neighbourhood but give no coordinates. The committed
GeoJSON (built by ``scripts/build_boundaries.py``) supplies them, for the map and for the
distance between neighbourhoods.
"""

from __future__ import annotations

import json
import unicodedata
from functools import cache
from pathlib import Path

import pandas as pd

BOUNDARIES_FILE = Path(__file__).parent / "data" / "neighbourhoods.geojson"
_SUFFIXES = (" mahallesi", " mah.", " mah")


def name_key(name: str) -> str:
    """Spelling-proof key: 'İstiklal Mahallesi' and 'Istiklal' become the same string."""
    text = name.replace("İ", "i").replace("I", "ı").lower().replace("ı", "i")
    for suffix in _SUFFIXES:
        text = text.removesuffix(suffix)
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if c.isalnum())


@cache
def boundaries() -> dict:
    """The committed GeoJSON feature collection."""
    return json.loads(BOUNDARIES_FILE.read_text(encoding="utf-8"))


@cache
def centres() -> pd.DataFrame:
    """One row per neighbourhood with a known border: district, neighborhood, lat, long."""
    return pd.DataFrame([f["properties"] for f in boundaries()["features"]])


def locate(frame: pd.DataFrame) -> pd.DataFrame:
    """``lat``, ``long`` and ``has_border`` for each row's district and neighborhood.

    A neighbourhood without a border on the map gets the centre of its district.
    """
    keys = ["district", "neighborhood"]
    found = frame[keys].merge(centres()[[*keys, "lat", "long"]], how="left", on=keys)
    has_border = found["lat"].notna()
    middle = centres().groupby("district")[["lat", "long"]].median()
    for column in ("lat", "long"):
        found[column] = found[column].fillna(found["district"].map(middle[column]))
    out = found[["lat", "long"]].assign(has_border=has_border)
    return out.set_axis(frame.index)
