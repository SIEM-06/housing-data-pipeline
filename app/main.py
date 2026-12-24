"""FastAPI service for the trained price model.

Run from the project root after the pipeline has produced a model:

    HOUSING_API_KEY=change-me uvicorn app.main:app --port 8000

Configuration (environment only, nothing secret is read from files in the repo):

* ``HOUSING_API_KEY``    - required; requests must send it as ``X-API-Key``.
* ``HOUSING_MODEL_PATH`` - model bundle (default ``models/price_model.joblib``).
"""

from __future__ import annotations

import os
import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import HTMLResponse, JSONResponse

from housing_pipeline import __version__
from housing_pipeline.logging_utils import configure_logging, get_logger
from housing_pipeline.serving import (
    FlatFeatures,
    Prediction,
    PredictionService,
    UnknownDistrictError,
)

API_KEY_ENV = "HOUSING_API_KEY"
MODEL_PATH_ENV = "HOUSING_MODEL_PATH"
DEFAULT_MODEL_PATH = Path("models") / "price_model.joblib"
INDEX_HTML = Path(__file__).parent / "templates" / "index.html"

log = get_logger("api")


def require_api_key(x_api_key: Annotated[str | None, Header()] = None) -> None:
    expected = os.environ.get(API_KEY_ENV)
    if not expected:
        # Fail closed: a server without a configured key never serves predictions.
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, f"{API_KEY_ENV} is not configured")
    if x_api_key is None or not secrets.compare_digest(x_api_key, expected):
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "Missing or invalid API key",
            headers={"WWW-Authenticate": "ApiKey"},
        )


def get_service(request: Request) -> PredictionService:
    loaded = request.app.state.service
    if loaded is None:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "Model not loaded. Run `housing-pipeline run --stage all` first.",
        )
    return loaded


def create_app(service: PredictionService | None = None) -> FastAPI:
    """Build the app. Passing ``service`` skips loading from disk (used in tests)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging()
        app.state.service = service
        if service is None:
            path = Path(os.environ.get(MODEL_PATH_ENV, DEFAULT_MODEL_PATH))
            if path.exists():
                app.state.service = PredictionService.load(path)
                log.info("api.model_loaded", version=app.state.service.version, path=str(path))
            else:
                log.warning("api.model_missing", path=str(path))
        if not os.environ.get(API_KEY_ENV):
            log.warning("api.no_api_key", detail=f"{API_KEY_ENV} is not set; /predict is disabled")
        yield

    app = FastAPI(
        title="Istanbul flat price API",
        version=__version__,
        description="Asking-price estimates for flats in Istanbul (March 2026 level).",
        lifespan=lifespan,
    )
    app.add_middleware(GZipMiddleware, minimum_size=2000)

    @app.get("/health")
    def health(request: Request) -> JSONResponse:
        """Liveness plus whether a model is loaded (503 until it is)."""
        loaded: PredictionService | None = request.app.state.service
        body: dict[str, Any] = {
            "status": "ok" if loaded else "model_not_loaded",
            "model_version": loaded.version if loaded else None,
            "api_version": __version__,
            "auth_configured": bool(os.environ.get(API_KEY_ENV)),
        }
        return JSONResponse(body, status_code=200 if loaded else 503)

    @app.post("/predict", dependencies=[Depends(require_api_key)])
    def predict(
        flat: FlatFeatures, loaded: Annotated[PredictionService, Depends(get_service)]
    ) -> Prediction:
        """Estimate the asking price of one flat."""
        try:
            result = loaded.predict(flat)
        except UnknownDistrictError as error:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(error)) from error
        log.info(
            "api.predict",
            model_version=result.model_version,
            district=flat.district,
            predicted_price=result.predicted_price,
            warnings=len(result.warnings),
        )
        return result

    @app.get("/neighbourhoods")
    def neighbourhoods(
        loaded: Annotated[PredictionService, Depends(get_service)],
    ) -> JSONResponse:
        """GeoJSON: every neighbourhood with its median asking price per net m²."""
        return JSONResponse(loaded.map, headers={"Cache-Control": "max-age=3600"})

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index() -> HTMLResponse:
        """The map page: pick a neighbourhood, get an estimate and the listings behind it."""
        return HTMLResponse(INDEX_HTML.read_text(encoding="utf-8"))

    return app


app = create_app()
