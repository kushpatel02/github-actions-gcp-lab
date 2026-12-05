# Serving image: contains only the trained model and the API, not the training code or GCP libraries.
# The model/ folder is produced by the training step before `docker build`.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_DIR=/app/model

WORKDIR /app

COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt

COPY src/__init__.py src/serve.py ./src/
COPY model/model.joblib model/metadata.json ./model/

RUN useradd --create-home appuser
USER appuser

ARG MODEL_VERSION=dev
LABEL org.opencontainers.image.title="breast-cancer-classifier" \
      org.opencontainers.image.version="${MODEL_VERSION}"

EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8080/health')"

CMD ["uvicorn", "src.serve:app", "--host", "0.0.0.0", "--port", "8080"]
