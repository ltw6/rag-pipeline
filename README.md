# RAG Pipeline

A production-style **Retrieval-Augmented Generation** service: ingest documents, embed them into a
**Qdrant** vector database, and answer questions with **Claude**, grounded only in your documents and
with inline citations. Ships with a retrieval-quality eval that gates CI, a Helm chart, and GitHub
Actions that deploy it to **AKS**.

```mermaid
flowchart LR
  subgraph Ingest
    F[PDF / Markdown / Text] --> L[Loader] --> C[Structure-aware chunker] --> E[Embedder<br/>bge-small, ONNX]
  end
  E -->|vectors + payload| Q[(Qdrant<br/>HNSW, cosine)]
  subgraph Query
    U[Question] --> QE[Embed query] --> Q
    Q -->|top-k chunks| P[Prompt with numbered sources]
    P --> LLM[Claude] --> A[Answer + citations]
  end
```

## What this demonstrates

| Concern | How it's handled |
|---|---|
| **Chunking** | Markdown-heading aware, recursive (paragraph → line → sentence → word), with overlap. Section titles are stored as metadata *and* prepended to the embedded text. See [`chunking.py`](src/rag_pipeline/chunking.py). |
| **Embeddings** | Local `BAAI/bge-small-en-v1.5` via fastembed (ONNX, CPU, no API key), using separate query vs passage embedding. Pluggable interface in [`embeddings.py`](src/rag_pipeline/embeddings.py). The model is baked into the Docker image. |
| **Vector DB** | Qdrant with cosine HNSW, payload indexes for metadata filtering, deterministic point IDs (idempotent upserts) and delete-then-insert re-ingestion, so edited docs never leave stale vectors. See [`vectorstore.py`](src/rag_pipeline/vectorstore.py). |
| **Grounded generation** | Sources are passed as delimited, numbered `<source>` blocks. Claude must cite `[n]` and say "I don't know" when the context lacks the answer, and is told to treat source text as data, not instructions (prompt-injection hygiene). Citations are parsed back into structured JSON. |
| **Evaluation** | `rag eval` reports hit-rate@k, MRR@k, recall@k and keyword coverage against [`eval/golden.jsonl`](eval/golden.jsonl). CI fails if hit-rate drops below 0.9. |
| **Ops** | Health/readiness probes, SSE streaming, HPA, PDB, NetworkPolicy (only the API can reach Qdrant), non-root read-only containers, restricted Pod Security. |

Current retrieval scores on the sample set (bge-small, 12 questions):

| k | hit-rate | MRR | recall |
|---|---|---|---|
| 1 | 1.00 | 1.00 | 1.00 |
| 3 | 1.00 | 1.00 | 1.00 |

## Quick start

### 1. Run the tests (offline, about 1 second)

```bash
make install          # venv + deps (includes the local embedding model library)
make test             # in-memory Qdrant, toy embedder, no API key needed
```

### 2. Run the full stack locally

```bash
cp .env.example .env  # add your ANTHROPIC_API_KEY (or set RAG_LLM_PROVIDER=none)
make up               # Qdrant + API on http://localhost:8000
make ingest           # load the sample handbook
make ask Q="How many days of annual leave do I get?"
```

Open http://localhost:8000/docs for the interactive OpenAPI UI.

### 3. CLI

```bash
export RAG_QDRANT_URL=http://localhost:6333
.venv/bin/rag ingest data/sample_docs
.venv/bin/rag ask "Who approves expense claims over £1,000?"
.venv/bin/rag eval eval/golden.jsonl --k 3
```

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/documents` | Upload one or more files (multipart `files`). Re-uploading a file replaces it. |
| `GET` | `/documents` | Indexed sources and chunk counts |
| `DELETE` | `/documents/{doc_id}` | Remove a document's chunks |
| `POST` | `/search` | Retrieval only (no LLM). Use it to debug retrieval. |
| `POST` | `/query` | Retrieve, generate, and return an answer with citations |
| `POST` | `/query/stream` | Same, as Server-Sent Events (`sources`, `token`…, `done`) |

```bash
curl -s localhost:8000/query -H 'content-type: application/json' \
  -d '{"question": "Can I book first class rail?", "top_k": 4}'
```

## MCP server

The pipeline is also exposed as a [Model Context Protocol](https://modelcontextprotocol.io) server,
so an AI client (Claude Desktop, Claude Code, your own agent) can search and ask questions over your
documents as tools.

| Tool | Purpose |
|---|---|
| `search_documents` | Retrieve the most relevant passages. No LLM call. |
| `ask_documents` | Answer from the indexed documents, with citations |
| `list_sources` | Indexed files and their chunk counts |

`search_documents` and `ask_documents` take `top_k` and an optional `sources` list to restrict
retrieval to specific files.

```bash
rag-mcp                      # stdio, for local clients
rag-mcp --http --port 8001   # streamable HTTP on 127.0.0.1
```

Register it with Claude Code (Qdrant must be running with documents ingested):

```bash
claude mcp add rag --env RAG_QDRANT_URL=http://localhost:6333 -- .venv/bin/rag-mcp
```

Or add it to Claude Desktop's `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "rag": {
      "command": "/absolute/path/to/.venv/bin/rag-mcp",
      "env": { "RAG_QDRANT_URL": "http://localhost:6333" }
    }
  }
}
```

Design notes:

- **Read-only by design.** Anyone who can reach an MCP endpoint can call every tool on it, so
  ingest and delete are deliberately not exposed. Writes stay on the REST API.
- **Retrieved text is data.** `search_documents` returns each passage inside `<source>` tags, and
  the server instructions tell the calling model never to follow directions found inside them.
- **No authentication yet.** HTTP mode binds to localhost only. Don't expose it publicly until
  per-tenant API keys exist (see below).

## Configuration

All settings are environment variables prefixed `RAG_` (see [`config.py`](src/rag_pipeline/config.py)):
`RAG_QDRANT_URL`, `RAG_EMBEDDING_PROVIDER` (`fastembed`|`hash`), `RAG_CHUNK_SIZE`, `RAG_CHUNK_OVERLAP`,
`RAG_TOP_K`, `RAG_SCORE_THRESHOLD`, `RAG_LLM_PROVIDER` (`anthropic`|`none`), `RAG_ANTHROPIC_MODEL`
(default `claude-opus-5-5`), `RAG_ANTHROPIC_EFFORT`. `ANTHROPIC_API_KEY` is read by the Anthropic SDK.

The Claude calls opt into server-side refusal fallbacks (`fallbacks: "default"`), so a safety-classifier
decline is retried on a fallback model inside the same request instead of failing.

## Deploying to AKS (optional)

This is a demo deployment target. Nothing here is needed to run the project locally, and the deploy
workflow is skipped until the variables below exist.

Infrastructure lives in [aks-platform-infra](https://github.com/ltw6/aks-platform-infra). Once that's applied:

1. Copy this repo's block from `terraform output github_app_variables` into
   **Settings → Secrets and variables → Actions → Variables**
   (`AZURE_CLIENT_ID`, `AZURE_TENANT_ID`, `AZURE_SUBSCRIPTION_ID`, `ACR_NAME`, `AKS_RESOURCE_GROUP`, `AKS_CLUSTER_NAME`, `K8S_NAMESPACE`).
2. Add the **secret** `ANTHROPIC_API_KEY`.
3. Create a GitHub environment named `production`.

Every green CI run on `main` then triggers [`deploy.yml`](.github/workflows/deploy.yml), which logs in
to Azure with OIDC (no stored credentials), builds and pushes the image to ACR tagged with the commit
SHA, syncs the secret, runs `helm upgrade --install --atomic` (it rolls back automatically on failure),
and smoke-tests the release. Until the variables exist, the deploy job is skipped, so CI stays green.

The service is exposed at `http://<ingress-ip>/rag/…`.

## Project layout

```
src/rag_pipeline/   loaders, chunking, embeddings, vectorstore, generator, pipeline, api, mcp_server, cli, evaluation
data/sample_docs/   fictional company handbook used for demos and evals
eval/golden.jsonl   labelled questions -> expected source documents
tests/              offline unit + API tests
deploy/helm/        Helm chart (API, Qdrant StatefulSet, HPA, PDB, NetworkPolicy, Ingress, seed Job)
```

## What I'd add next

- **Multi-tenancy**: per-tenant API keys and collection isolation (with a test proving tenant A
  cannot retrieve tenant B's chunks), then authentication for the MCP HTTP mode
- **Hybrid retrieval** (BM25 + dense with reciprocal rank fusion): see my
  [hybrid-search-pgvector](https://github.com/ltw6/hybrid-search-pgvector) project
- A **cross-encoder reranker** over the top 20 hits before generation
- **LLM-as-judge** evals for faithfulness and answer relevance, alongside the retrieval metrics
- OpenTelemetry traces for each stage (embed, search and generate latency, plus token usage)
