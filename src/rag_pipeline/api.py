"""HTTP API for the RAG pipeline.

uvicorn rag_pipeline.api:app --reload
"""

import json
import logging
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from . import __version__
from .config import get_settings
from .loaders import load_bytes
from .models import Answer, IngestResult, RetrievedChunk
from .pipeline import RAGPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

MAX_UPLOAD_BYTES = 20 * 1024 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Build once per process: loading the embedding model is the slow part of startup.
    if not hasattr(app.state, "pipeline"):
        app.state.pipeline = RAGPipeline.from_settings(get_settings())
    yield


app = FastAPI(
    title="RAG Pipeline",
    version=__version__,
    description="Ingest documents, search them semantically, and get grounded, cited answers.",
    lifespan=lifespan,
)


def pipeline(request: Request) -> RAGPipeline:
    return request.app.state.pipeline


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
async def ingest_documents(request: Request, files: Annotated[list[UploadFile], File()]):
    results = []
    for f in files:
        data = await f.read()
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, f"{f.filename} exceeds {MAX_UPLOAD_BYTES} bytes")
        try:
            doc = load_bytes(data, f.filename or "upload.txt")
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        results.append(pipeline(request).ingest(doc))
    return results


@app.get("/documents")
def list_documents(request: Request) -> dict[str, int]:
    """Indexed sources and how many chunks each has."""
    return pipeline(request).store.list_sources()


@app.delete("/documents/{doc_id}", status_code=204)
def delete_document(request: Request, doc_id: str):
    pipeline(request).store.delete_document(doc_id)


@app.post("/search", response_model=SearchResponse)
def search(request: Request, body: QueryRequest):
    """Retrieval only: no LLM call. Handy for debugging retrieval quality."""
    return SearchResponse(
        results=pipeline(request).retrieve(body.question, body.top_k, body.sources)
    )


@app.post("/query", response_model=Answer)
def query(request: Request, body: QueryRequest):
    return pipeline(request).answer(body.question, body.top_k, body.sources)


@app.post("/query/stream")
def query_stream(request: Request, body: QueryRequest):
    """Server-Sent Events: first a `sources` event, then `token` events, then `done`."""
    retrieved, tokens = pipeline(request).stream_answer(body.question, body.top_k, body.sources)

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
