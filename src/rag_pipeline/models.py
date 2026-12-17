"""Data types shared across the pipeline and the API."""

from typing import Any

from pydantic import BaseModel, Field


class Document(BaseModel):
    """A whole source document before chunking."""

    doc_id: str
    source: str  # file name or URL
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class Chunk(BaseModel):
    """A retrievable piece of a document. This is what gets embedded."""

    chunk_id: str
    doc_id: str
    source: str
    text: str
    position: int  # order of the chunk within its document
    section: str | None = None  # nearest Markdown heading, when known
    metadata: dict[str, Any] = Field(default_factory=dict)
    tenant: str = "default"  # owner; every read, search and delete is filtered by it


class RetrievedChunk(BaseModel):
    chunk: Chunk
    score: float


class Citation(BaseModel):
    index: int  # the [n] marker used in the answer
    source: str
    section: str | None
    chunk_id: str
    score: float
    snippet: str


class Answer(BaseModel):
    question: str
    answer: str
    citations: list[Citation]
    retrieved: list[RetrievedChunk]
    model: str | None = None
    usage: dict[str, int] | None = None


class IngestResult(BaseModel):
    doc_id: str
    source: str
    chunks: int
