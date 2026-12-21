# One image for both jobs: the batch pipeline and the API.
#   docker build -t housing-pipeline .
#   docker run --rm -v housing-work:/work housing-pipeline                      # run the pipeline
#   docker run --rm -p 8000:8000 -e HOUSING_API_KEY=... -v housing-work:/work \
#       housing-pipeline uvicorn app.main:app --host 0.0.0.0 --port 8000        # serve
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOUSING_LOG_FORMAT=json \
    MLFLOW_DISABLE_TELEMETRY=true

# libgomp1: OpenMP runtime needed by the LightGBM and XGBoost wheels on slim images.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && apt-get clean

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install .

COPY app ./app
COPY scripts ./scripts
COPY config ./config

# Data, lake, models and reports live on a volume, not in the image.
RUN useradd --create-home --uid 10001 pipeline \
    && mkdir -p /work \
    && cp -r /app/config /work/config \
    && chown -R pipeline:pipeline /work
USER pipeline
WORKDIR /work
ENV PYTHONPATH=/app \
    HOUSING_PIPELINE_CONFIG=/work/config/pipeline.yaml \
    HOUSING_MODEL_PATH=/work/models/price_model.joblib

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).status == 200 else 1)"

# Default: download the data (if missing), then run every stage.
CMD ["sh", "-c", "housing-pipeline download && housing-pipeline run --stage all"]
