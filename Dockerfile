# syntax=docker/dockerfile:1
FROM python:3.13.18-slim-bookworm AS build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[local-embeddings]"
# Bake the embedding model into the image: no download at pod start, works with egress locked down.
ENV FASTEMBED_CACHE_PATH=/opt/models
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5')"

FROM python:3.13.18-slim-bookworm
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE_PATH=/opt/models \
    HF_HUB_OFFLINE=1
WORKDIR /app
COPY --from=build /opt/venv /opt/venv
COPY --from=build /opt/models /opt/models
COPY data ./data
COPY eval ./eval
# Patch OS packages the base image has not picked up yet, and drop pip: it is not needed at
# runtime, and it vendors copies of urllib3, msgpack and setuptools that vulnerability scanners
# flag even though the app never uses them. Two pips exist (base Python and the copied venv).
RUN apt-get update \
    && apt-get upgrade -y --no-install-recommends \
    && rm -rf /var/lib/apt/lists/* \
    && /usr/local/bin/python -m pip uninstall -y pip \
    && /opt/venv/bin/python -m pip uninstall -y pip
# Fixed non-root UID so Kubernetes `runAsNonRoot` can verify it.
RUN useradd --uid 10001 --no-create-home app
USER 10001
EXPOSE 8000
CMD ["uvicorn", "rag_pipeline.api:app", "--host", "0.0.0.0", "--port", "8000"]
