# syntax=docker/dockerfile:1
# HR Compass: the API and (with another command) the batch worker, in one image.
#   docker compose up --build          api + worker + redis (compose.yaml)
#
# The layers go from the least to the most often changed: the dependencies (until pyproject.toml changes), the local
# models (until config/settings.toml changes), the data, the code with the vectors of the chunks last.

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    # the code runs from /app (paths are relative to the package's folder: no `pip install .` into site-packages)
    PYTHONPATH=/app \
    # logs: JSON lines to stdout (the platform collects them); no file unless a service sets HR_COMPASS_LOG_FILE
    # (compose does: /app/logs on a volume, read by the alerts service and GET /v1/ops/metrics)
    HR_COMPASS_LOG_JSON=1 \
    HR_COMPASS_LOG_FILE=off \
    # every TLS client (httpx via truststore, the model downloads) trusts the system store, extra CAs included
    SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt \
    REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt

# A corporate proxy that inspects TLS: put its root CA (*.crt, PEM) into docker/certs/ before the build.
COPY docker/certs/ /usr/local/share/ca-certificates/
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates \
    && update-ca-certificates && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 1. the dependencies, read from pyproject.toml without the code: this layer survives every code change
COPY pyproject.toml ./
RUN python -c "import tomllib; print('\n'.join(tomllib.load(open('pyproject.toml', 'rb'))['project']['dependencies']))" \
        > /tmp/requirements.txt \
    && pip install -r /tmp/requirements.txt

# 2. the local models of the search (~300 MB: the embedder and the reranker), downloaded once into the image
COPY config ./config
RUN <<EOF
python - <<'PY'
import tomllib
from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
s = tomllib.load(open("config/settings.toml", "rb"))
models = s["embeddings"].get("models_dir", ".models")
TextEmbedding(s["embeddings"]["model"], cache_dir=models)
TextCrossEncoder(s["search"]["local_rerank_model"], cache_dir=models)
PY
EOF

# 3. the anonymised chunks, the demo HRIS, the prompts, the code; then one search, which computes the vectors of all
#    chunks into .cache: a container starts in seconds and needs no network for the search
COPY data/data_clean/chunks.jsonl data/data_clean/manifest.json ./data/data_clean/
COPY data/mock ./data/mock
COPY prompts ./prompts
COPY hr_compass ./hr_compass
RUN python -c "from hr_compass.cli.container import Container; from hr_compass.shared.settings import Settings; \
c = Container(Settings.load()); print(len(c.search.search('paid vacation days', ['all_employees'], None, 3)), 'hits')"

# 4. a user without root, who may write only the outbox (a volume: confirmed demo claims), the logs (a volume) and
#    the vector cache; the code and the models stay root's and read-only (a chown of /app would also copy the models'
#    300 MB layer)
RUN useradd --create-home --uid 10001 app && mkdir -p data/outbox logs && chown -R app:app data/outbox logs .cache
USER app

EXPOSE 8000
# exec form: uvicorn gets SIGTERM, finishes the requests and runs the lifespan's shutdown (closes the model client)
CMD ["uvicorn", "hr_compass.api.app:serve_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
