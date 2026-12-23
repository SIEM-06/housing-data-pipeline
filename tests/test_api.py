"""API behaviour through FastAPI's TestClient, using the model trained on synthetic data."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.main import API_KEY_ENV, MODEL_PATH_ENV, create_app
from housing_pipeline import __version__
from housing_pipeline.serving import HouseFeatures, PredictionService

KEY = "test-key-123"
HEADERS = {"X-API-Key": KEY}
HOUSE = {
    "sqm_living": 180, "sqm_lot": 520, "sqm_basement": 40, "bedrooms": 3, "bathrooms": 2.25,
    "floors": 2, "waterfront": False, "view": 0, "condition": 3, "grade": 8, "yr_built": 1995,
    "yr_renovated": 0, "zipcode": "98052", "lat": 47.68, "long": -122.12,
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
    response = client.post("/predict", json=HOUSE, headers=HEADERS)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["model_version"] == service.version
    assert body["price_range_low"] < body["predicted_price"] < body["price_range_high"]
    assert body["predicted_price"] > 10_000
    assert body["warnings"] == []
    assert "Not a guarantee" in body["range_note"]
    comps = body["comparables"]
    assert len(comps) == 5
    assert all(c["sale_date"] < service.metadata["priced_as_of"] for c in comps)


def test_predict_warns_when_no_known_sale_is_near(client: TestClient) -> None:
    remote = HOUSE | {"lat": 47.2, "long": -121.4}
    body = client.post("/predict", json=remote, headers=HEADERS).json()
    assert any("km away" in w for w in body["warnings"])


def test_sales_endpoint_returns_equal_length_columns(
    client: TestClient, service: PredictionService
) -> None:
    body = client.get("/sales").json()
    n = service.metadata["trained_rows"]
    assert {len(body[c]) for c in ("lat", "long", "price_per_sqm", "zip")} == {n}
    assert max(body["zip"]) == len(body["zipcodes"]) - 1


def test_predict_is_deterministic(client: TestClient) -> None:
    first = client.post("/predict", json=HOUSE, headers=HEADERS).json()
    second = client.post("/predict", json=HOUSE, headers=HEADERS).json()
    assert first == second


def test_bigger_house_costs_more(client: TestClient) -> None:
    small = client.post("/predict", json=HOUSE | {"sqm_living": 90}, headers=HEADERS).json()
    large = client.post("/predict", json=HOUSE | {"sqm_living": 300}, headers=HEADERS).json()
    assert large["predicted_price"] > small["predicted_price"]


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}, {"X-API-Key": ""}])
def test_predict_rejects_missing_or_wrong_key(client: TestClient, headers: dict) -> None:
    response = client.post("/predict", json=HOUSE, headers=headers)
    assert response.status_code == 401
    assert response.json() == {"detail": "Missing or invalid API key"}
    assert KEY not in response.text


def test_auth_is_checked_before_the_body(client: TestClient) -> None:
    # An unauthenticated caller learns nothing about the schema from validation errors.
    assert client.post("/predict", json={"nonsense": 1}).status_code == 401


@pytest.mark.parametrize(
    ("change", "field"),
    [
        ({"bedrooms": 33}, "bedrooms"),
        ({"sqm_living": -5}, "sqm_living"),
        ({"zipcode": "ABCDE"}, "zipcode"),
        ({"lat": 12.0}, "lat"),
        ({"grade": 99}, "grade"),
        ({"unknown_field": 1}, "unknown_field"),
    ],
)
def test_predict_validates_input(client: TestClient, change: dict, field: str) -> None:
    response = client.post("/predict", json=HOUSE | change, headers=HEADERS)
    assert response.status_code == 422
    assert any(field in error["loc"] for error in response.json()["detail"])


def test_predict_rejects_missing_field_and_inconsistent_house(client: TestClient) -> None:
    missing = {k: v for k, v in HOUSE.items() if k != "grade"}
    assert client.post("/predict", json=missing, headers=HEADERS).status_code == 422
    basement = HOUSE | {"sqm_basement": 500}
    response = client.post("/predict", json=basement, headers=HEADERS)
    assert response.status_code == 422
    assert "sqm_basement must be smaller" in response.text


def test_unknown_zipcode_is_answered_with_a_warning(client: TestClient) -> None:
    response = client.post("/predict", json=HOUSE | {"zipcode": "98999"}, headers=HEADERS)
    assert response.status_code == 200
    assert "98999" in response.json()["warnings"][0]


def test_server_without_configured_key_fails_closed(
    service: PredictionService, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(API_KEY_ENV, raising=False)
    with TestClient(create_app(service)) as client:
        assert client.get("/health").json()["auth_configured"] is False
        for headers in ({}, {"X-API-Key": ""}, {"X-API-Key": "anything"}):
            assert client.post("/predict", json=HOUSE, headers=headers).status_code == 503


def test_server_without_model_reports_unhealthy(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setenv(API_KEY_ENV, KEY)
    monkeypatch.setenv(MODEL_PATH_ENV, str(tmp_path / "missing.joblib"))
    with TestClient(create_app()) as client:
        health = client.get("/health")
        assert health.status_code == 503
        assert health.json()["status"] == "model_not_loaded"
        assert client.post("/predict", json=HOUSE, headers=HEADERS).status_code == 503


def test_app_loads_model_from_env_path(built_project, monkeypatch: pytest.MonkeyPatch) -> None:
    config, _ = built_project
    monkeypatch.setenv(API_KEY_ENV, KEY)
    monkeypatch.setenv(MODEL_PATH_ENV, str(config.model_path))
    with TestClient(create_app()) as client:
        assert client.get("/health").status_code == 200
        assert client.post("/predict", json=HOUSE, headers=HEADERS).status_code == 200


def test_index_page_is_served(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Estimate price" in response.text and "/sales" in response.text


def test_request_frame_derives_model_features(service: PredictionService) -> None:
    frame = service.to_frame(HouseFeatures(**HOUSE | {"yr_renovated": 2005}))
    row = frame.iloc[0]
    assert set(service.metadata["features"]) <= set(frame.columns)
    assert row["sqm_above"] == 140
    assert row["sqm_living15"] == 180 and row["sqm_lot15"] == 520
    assert row["was_renovated"] == 1
    assert row["house_age"] == service.metadata["reference_year"] - 1995
