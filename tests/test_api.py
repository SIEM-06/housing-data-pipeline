"""API behaviour through FastAPI's TestClient, using the model trained on synthetic data."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import API_KEY_ENV, MODEL_PATH_ENV, create_app
from housing_pipeline import __version__
from housing_pipeline.serving import FlatFeatures, PredictionService

KEY = "test-key-123"
HEADERS = {"X-API-Key": KEY}
FLAT = {
    "district": "Kadıköy", "neighborhood": "Göztepe", "net_sqm": 95, "gross_sqm": 115, "rooms": 2,
    "halls": 1, "floor": 3, "total_floors": 8, "building_age": 5,
}  # fmt: skip


@pytest.fixture(scope="module")
def service(built_project) -> PredictionService:
    config, _ = built_project
    return PredictionService.load(config.model_path)


@pytest.fixture
def client(service: PredictionService, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setenv(API_KEY_ENV, KEY)
    with TestClient(create_app(service)) as test_client:
        yield test_client


def test_health_reports_model_version(client: TestClient, service: PredictionService) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model_version": service.version,
        "api_version": __version__,
        "auth_configured": True,
    }


def test_predict_returns_price_range_and_version(
    client: TestClient, service: PredictionService
) -> None:
    response = client.post("/predict", json=FLAT, headers=HEADERS)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["model_version"] == service.version
    assert body["price_range_low"] < body["predicted_price"] < body["price_range_high"]
    assert body["predicted_price"] > 10_000
    assert body["warnings"] == []
    assert "Not a guarantee" in body["range_note"]
    assert body["place"] == "Göztepe, Kadıköy"
    assert body["price_per_sqm"] == pytest.approx(body["predicted_price"] / 95, abs=200)
    comps = body["comparables"]
    assert len(comps) == 5
    assert not {"listing_id", "seller"} & set(comps[0])  # nobody is identified


def test_places_are_found_whatever_the_spelling(client: TestClient) -> None:
    ascii_names = FLAT | {"district": "KADIKOY", "neighborhood": "goztepe mahallesi"}
    first = client.post("/predict", json=FLAT, headers=HEADERS).json()
    assert client.post("/predict", json=ascii_names, headers=HEADERS).json() == first


def test_thin_and_unknown_neighbourhoods_come_with_a_warning(client: TestClient) -> None:
    thin = client.post("/predict", json=FLAT | {"neighborhood": "Caferağa"}, headers=HEADERS)
    assert "only 0 listings were seen in" in thin.json()["warnings"][0]
    unknown = client.post("/predict", json=FLAT | {"neighborhood": "Yok"}, headers=HEADERS)
    assert unknown.status_code == 200
    assert "not a known neighbourhood of Kadıköy" in unknown.json()["warnings"][0]


def test_unknown_district_is_refused_with_the_known_ones(client: TestClient) -> None:
    response = client.post("/predict", json=FLAT | {"district": "Ankara"}, headers=HEADERS)
    assert response.status_code == 422
    assert "Esenyurt" in response.json()["detail"]


def test_map_holds_every_neighbourhood_once(client: TestClient, clean_frame) -> None:
    body = client.get("/neighbourhoods").json()
    assert body["type"] == "FeatureCollection" and "OpenStreetMap" in body["attribution"]
    places = [f["properties"] for f in body["features"]] + body["without_border"]
    names = {(p["district"], p["neighborhood"]) for p in places}
    assert len(names) == len(places)
    assert ("Kadıköy", "Uydurma") in {
        (p["district"], p["neighborhood"]) for p in body["without_border"]
    }
    assert sum(p["listings"] for p in places) == len(clean_frame)


def test_predict_is_deterministic(client: TestClient) -> None:
    first = client.post("/predict", json=FLAT, headers=HEADERS).json()
    second = client.post("/predict", json=FLAT, headers=HEADERS).json()
    assert first == second


def test_bigger_flat_costs_more(client: TestClient) -> None:
    small = client.post("/predict", json=FLAT | {"net_sqm": 60}, headers=HEADERS).json()
    large = client.post(
        "/predict", json=FLAT | {"net_sqm": 150, "gross_sqm": 180}, headers=HEADERS
    ).json()
    assert large["predicted_price"] > small["predicted_price"]


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}, {"X-API-Key": ""}])
def test_predict_rejects_missing_or_wrong_key(client: TestClient, headers: dict) -> None:
    response = client.post("/predict", json=FLAT, headers=headers)
    assert response.status_code == 401
    assert response.json() == {"detail": "Missing or invalid API key"}
    assert KEY not in response.text


def test_auth_is_checked_before_the_body(client: TestClient) -> None:
    # An unauthenticated caller learns nothing about the schema from validation errors.
    assert client.post("/predict", json={"nonsense": 1}).status_code == 401


@pytest.mark.parametrize(
    ("change", "field"),
    [
        ({"rooms": 114}, "rooms"),
        ({"net_sqm": -5}, "net_sqm"),
        ({"heating": "Dragon"}, "heating"),
        ({"building_age": 400}, "building_age"),
        ({"unknown_field": 1}, "unknown_field"),
    ],
)
def test_predict_validates_input(client: TestClient, change: dict, field: str) -> None:
    response = client.post("/predict", json=FLAT | change, headers=HEADERS)
    assert response.status_code == 422
    assert any(field in error["loc"] for error in response.json()["detail"])


def test_predict_rejects_missing_field_and_inconsistent_flat(client: TestClient) -> None:
    missing = {k: v for k, v in FLAT.items() if k != "building_age"}
    assert client.post("/predict", json=missing, headers=HEADERS).status_code == 422
    for change, text in (
        ({"gross_sqm": 80}, "gross_sqm cannot be smaller"),
        ({"floor": 12}, "floor cannot be above"),
    ):
        response = client.post("/predict", json=FLAT | change, headers=HEADERS)
        assert response.status_code == 422 and text in response.text


def test_server_without_configured_key_fails_closed(
    service: PredictionService, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(API_KEY_ENV, raising=False)
    with TestClient(create_app(service)) as client:
        assert client.get("/health").json()["auth_configured"] is False
        for headers in ({}, {"X-API-Key": ""}, {"X-API-Key": "anything"}):
            assert client.post("/predict", json=FLAT, headers=headers).status_code == 503


def test_server_without_model_reports_unhealthy(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setenv(API_KEY_ENV, KEY)
    monkeypatch.setenv(MODEL_PATH_ENV, str(tmp_path / "missing.joblib"))
    with TestClient(create_app()) as client:
        health = client.get("/health")
        assert health.status_code == 503
        assert health.json()["status"] == "model_not_loaded"
        assert client.post("/predict", json=FLAT, headers=HEADERS).status_code == 503


def test_app_loads_model_from_env_path(built_project, monkeypatch: pytest.MonkeyPatch) -> None:
    config, _ = built_project
    monkeypatch.setenv(API_KEY_ENV, KEY)
    monkeypatch.setenv(MODEL_PATH_ENV, str(config.model_path))
    with TestClient(create_app()) as client:
        assert client.get("/health").status_code == 200
        assert client.post("/predict", json=FLAT, headers=HEADERS).status_code == 200


def test_index_page_is_served(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Estimate price" in response.text and "/neighbourhoods" in response.text


def test_request_frame_fills_in_what_was_not_said(service: PredictionService) -> None:
    flat = FlatFeatures(district="Kadıköy", neighborhood="Göztepe", net_sqm=100, rooms=2,
                        building_age=5)  # fmt: skip
    place, warning = service.find_place("Kadıköy", "Göztepe")
    row = service.to_frame(flat, place).iloc[0]
    assert warning is None
    assert list(row.index) == service.metadata["features"]
    assert row["gross_sqm"] == 118
    assert np.isnan(row["floor"]) and np.isnan(row["facades"])
    assert row["deed"] == "Condominium Title"
    assert row["lat"] == pytest.approx(40.98, abs=0.03)
