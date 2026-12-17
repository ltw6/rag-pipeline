"""HTTP API for the RAG pipeline.

uvicorn rag_pipeline.api:app --reload
"""

import json
import logging
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from . import __version__
from .auth import Authenticator, RateLimiter, parse_api_keys
from .config import get_settings
from .loaders import load_bytes
from .models import Answer, IngestResult, RetrievedChunk
from .pipeline import RAGPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 20 * 1024 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Build once per process: loading the embedding model is the slow part of startup.
    settings = get_settings()
    if not hasattr(app.state, "pipeline"):
        app.state.pipeline = RAGPipeline.from_settings(settings)
    if not hasattr(app.state, "auth"):
        app.state.auth = Authenticator(parse_api_keys(settings.api_keys))
    if not hasattr(app.state, "limiter"):
        app.state.limiter = RateLimiter(settings.rate_limit_per_minute)
    if app.state.auth.open:
        log.warning("RAG_API_KEYS is not set: running open as a single 'default' tenant")
    yield


app = FastAPI(
    title="RAG Pipeline",
    version=__version__,
    description="Ingest documents, search them semantically, and get grounded, cited answers.",
    lifespan=lifespan,
)


def pipeline(request: Request) -> RAGPipeline:
    return request.app.state.pipeline


_bearer = HTTPBearer(auto_error=False)


def current_tenant(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> str:
    """The caller's tenant, derived only from their API key (never from the request body)."""
    token = credentials.credentials if credentials else None
    tenant = request.app.state.auth.tenant_for(token)
    if tenant is None:
        raise HTTPException(
            401, "invalid or missing API key", headers={"WWW-Authenticate": "Bearer"}
        )
    return tenant


Tenant = Annotated[str, Depends(current_tenant)]


def rate_limited(request: Request, tenant: Tenant) -> str:
    """Tenant dependency for the endpoints that cost money (retrieval and generation)."""
    wait = request.app.state.limiter.retry_after(tenant)
    if wait is not None:
        raise HTTPException(429, "rate limit exceeded", headers={"Retry-After": str(wait)})
    return tenant


LimitedTenant = Annotated[str, Depends(rate_limited)]


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(None, ge=1, le=20)
    sources: list[str] | None = Field(None, description="Restrict retrieval to these file names")


class SearchResponse(BaseModel):
    results: list[RetrievedChunk]


@app.get("/healthz", include_in_schema=False)
def healthz():
    """Liveness: the process is up."""
    return {"status": "ok"}


@app.get("/readyz", include_in_schema=False)
def readyz(request: Request):
    """Readiness: the vector store is reachable."""
    if not pipeline(request).store.healthy():
        raise HTTPException(503, "vector store unavailable")
    return {"status": "ready"}


@app.post("/documents", response_model=list[IngestResult])
async def ingest_documents(
    request: Request, files: Annotated[list[UploadFile], File()], tenant: Tenant
):
    results = []
    for f in files:
        data = await f.read()
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, f"{f.filename} exceeds {MAX_UPLOAD_BYTES} bytes")
        try:
            doc = load_bytes(data, f.filename or "upload.txt")
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        results.append(pipeline(request).ingest(doc, tenant))
    return results


@app.get("/documents")
def list_documents(request: Request, tenant: Tenant) -> dict[str, int]:
    """Your indexed sources and how many chunks each has."""
    return pipeline(request).store.list_sources(tenant)


@app.delete("/documents/{doc_id}", status_code=204)
def delete_document(request: Request, doc_id: str, tenant: Tenant):
    pipeline(request).store.delete_document(doc_id, tenant)


@app.post("/search", response_model=SearchResponse)
def search(request: Request, body: QueryRequest, tenant: LimitedTenant):
    """Retrieval only: no LLM call. Handy for debugging retrieval quality."""
    return SearchResponse(
        results=pipeline(request).retrieve(body.question, body.top_k, body.sources, tenant)
    )


@app.post("/query", response_model=Answer)
def query(request: Request, body: QueryRequest, tenant: LimitedTenant):
    return pipeline(request).answer(body.question, body.top_k, body.sources, tenant)


@app.post("/query/stream")
def query_stream(request: Request, body: QueryRequest, tenant: LimitedTenant):
    """Server-Sent Events: first a `sources` event, then `token` events, then `done`."""
    retrieved, tokens = pipeline(request).stream_answer(
        body.question, body.top_k, body.sources, tenant
    )

    def events():
        sources = [
            {"index": i, "source": r.chunk.source, "section": r.chunk.section, "score": r.score}
            for i, r in enumerate(retrieved, start=1)
        ]
        yield f"event: sources\ndata: {json.dumps(sources)}\n\n"
        for token in tokens:
            yield f"event: token\ndata: {json.dumps(token)}\n\n"
        yield "event: done\ndata: {}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")
