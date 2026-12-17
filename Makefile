.PHONY: install test lint up down ingest ask eval

# onnxruntime (via fastembed) has no wheels for the newest Python releases, so
# prefer the version CI/Docker use (3.13) and fall back. Override: make install PYTHON=python3.12
PYTHON ?= $(shell for p in python3.13 python3.12 python3.14; do command -v $$p >/dev/null 2>&1 && { echo $$p; break; }; done)

install:          ## Create a venv and install everything
	$(PYTHON) -m venv .venv && .venv/bin/pip install -e ".[dev,local-embeddings]"

test:             ## Offline unit tests (no API key, no Docker)
	.venv/bin/pytest -q

lint:
	.venv/bin/ruff check . && .venv/bin/ruff format --check .

up:               ## Start Qdrant + API locally
	docker compose up --build -d

down:
	docker compose down

ingest:           ## Ingest the sample documents into the running stack
	curl -s $(foreach f,$(wildcard data/sample_docs/*),-F files=@$(f)) \
	  http://localhost:8000/documents | python3 -m json.tool

ask:              ## make ask Q="How much annual leave do I get?"
	curl -s http://localhost:8000/query -H 'content-type: application/json' \
	  -d '{"question": "$(Q)"}' | python3 -m json.tool

eval:             ## Retrieval metrics against the golden set (needs Qdrant running + docs ingested)
	.venv/bin/rag eval eval/golden.jsonl --k 5
