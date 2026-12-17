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
| **Evaluation** | `rag eval` reports hit-rate@k, MRR@k, recall@k and keyword coverage against [`eval/golden.jsonl`](eval/golden.jsonl). CI fails if hit-rate drops below 0.9. `rag eval --faithfulness` also scores the generated answers: groundedness, citation coverage and source hit. See [`faithfulness.py`](src/rag_pipeline/faithfulness.py). |
| **Multi-tenancy** | API keys map to tenants; every store read, search and delete is tenant-filtered, with isolation tests at store, API and MCP level. Per-tenant rate limiting. |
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
.venv/bin/rag eval eval/golden.jsonl --k 3 --faithfulness   # also generates answers (calls Claude)
```

`--faithfulness` is a deterministic, lexical check: it flags invented numbers, names and claims, and
sentences with no citation. It will not catch a fluent paraphrase that reuses source words while changing
the meaning, so treat it as a regression tripwire alongside human review or an LLM judge. With
`RAG_LLM_PROVIDER=none` the extractive fallback prefixes every answer with "Most relevant passage",
which scores as unsupported text, so only run it for real with Claude.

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

## Authentication and multi-tenancy

Each API key belongs to one **tenant**, and a tenant only ever sees its own documents.

```bash
# "key:tenant,key:tenant". Generate keys with: python -c "import secrets; print(secrets.token_urlsafe(32))"
export RAG_API_KEYS="<key-a>:acme,<key-b>:globex"
curl -s localhost:8000/documents -H "Authorization: Bearer <key-a>"
```

- **The tenant comes only from the key.** A `tenant` field in a request body is ignored, so a caller
  cannot ask for someone else's data.
- **Isolation is enforced in the vector store.** One shared collection, with a `tenant` payload field
  (indexed as a Qdrant tenant key) and a tenant filter on every search, scroll and delete. Point IDs
  include the tenant, so two tenants uploading the same file name never overwrite or delete each other.
  This is tested at the store, API and MCP levels, and checked against a real Qdrant server.
- **Rate limiting.** `RAG_RATE_LIMIT_PER_MINUTE` (default 60, `0` disables) caps search and answer
  requests per tenant and returns `429` with `Retry-After`. It is in-memory, so the limit applies per replica.
- **Open mode.** With no `RAG_API_KEYS` the service runs as a single unauthenticated `default` tenant and
  logs a warning. That is for local demos only. `/healthz` and `/readyz` are never authenticated.
- **Upgrading an existing index.** Chunks written before multi-tenancy have no `tenant` field and are
  invisible to every tenant. Re-ingest them (or use a new collection name).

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
- **One tenant per server process.** `RAG_MCP_TENANT` fixes which tenant's documents the server can read.
  Run one server per tenant rather than letting a client choose.
- **HTTP mode needs a bearer credential** (`RAG_MCP_TOKEN`, sent as `Authorization: Bearer ...`) and
  refuses to start on a non-local address without one. It binds to `127.0.0.1` by default.

## Configuration

All settings are environment variables prefixed `RAG_` (see [`config.py`](src/rag_pipeline/config.py)):
`RAG_QDRANT_URL`, `RAG_EMBEDDING_PROVIDER` (`fastembed`|`hash`), `RAG_CHUNK_SIZE`, `RAG_CHUNK_OVERLAP`,
`RAG_TOP_K`, `RAG_SCORE_THRESHOLD`, `RAG_LLM_PROVIDER` (`anthropic`|`none`), `RAG_ANTHROPIC_MODEL`
(default `claude-opus-5-5`), `RAG_ANTHROPIC_EFFORT`, `RAG_API_KEYS`, `RAG_RATE_LIMIT_PER_MINUTE`,
`RAG_MCP_TENANT`, `RAG_MCP_TOKEN`. `ANTHROPIC_API_KEY` is read by the Anthropic SDK.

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

## Known limitations

This is a reference implementation and a demo, not a drop-in production service. Specifically:

| Gap | Why it matters |
|---|---|
| **No document-level permissions** | Isolation is per tenant. Within a tenant, everyone sees every document. Per-user or per-group ACLs on retrieval are the hard part of enterprise RAG. |
| **Synchronous ingestion** | A large PDF blocks its request. There is no queue, retry or progress tracking. |
| **Single-node Qdrant** | No replication or backup story. |
| **Rate limiting is per replica** | A shared store (for example Redis) is needed for an exact per-tenant limit across pods. |
| **API keys are static config** | No rotation, expiry or per-key scopes. Keys live in a Kubernetes Secret. |
| **Small eval set** | 12 questions on 4 fictional documents. A perfect score shows the harness works, not that quality is high. |
| **Lexical faithfulness check** | Catches invented facts, not subtle meaning changes. |
| **No tracing or metrics** | Stage latency and token usage are not recorded. |
| **`list_sources` scans the collection** | Fine for demo sizes, slow at scale. |

## What I'd add next

- **Per-user document permissions** enforced at retrieval time
- **Async ingestion** with a queue and job status
- **Hybrid retrieval** (BM25 + dense with reciprocal rank fusion): see my
  [hybrid-search-pgvector](https://github.com/ltw6/hybrid-search-pgvector) project
- A **cross-encoder reranker** over the top 20 hits before generation
- **LLM-as-judge** evals for faithfulness and answer relevance, alongside the retrieval metrics
- OpenTelemetry traces for each stage (embed, search and generate latency, plus token usage)
