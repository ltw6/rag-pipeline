"""The RAG pipeline: ingest -> retrieve -> generate."""

import logging
import time
from collections.abc import Iterator

from .auth import DEFAULT_TENANT
from .chunking import chunk_document, text_for_embedding
from .config import Settings
from .embeddings import Embedder, build_embedder
from .generator import (
    NO_CONTEXT_ANSWER,
    ClaudeGenerator,
    ExtractiveGenerator,
    Generator,
    cited_indices,
)
from .models import Answer, Citation, Document, IngestResult, RetrievedChunk
from .vectorstore import QdrantStore

log = logging.getLogger(__name__)


class RAGPipeline:
    def __init__(
        self,
        embedder: Embedder,
        store: QdrantStore,
        generator: Generator,
        chunk_size: int = 800,
        chunk_overlap: int = 120,
        top_k: int = 5,
        score_threshold: float = 0.0,
    ):
        self.embedder = embedder
        self.store = store
        self.generator = generator
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k
        self.score_threshold = score_threshold
        self.store.ensure_collection()

    @classmethod
    def from_settings(cls, settings: Settings) -> "RAGPipeline":
        embedder = build_embedder(settings.embedding_provider, settings.embedding_model)
        store = QdrantStore.from_url(
            settings.qdrant_url, settings.collection, embedder.dimension, settings.qdrant_api_key
        )
        generator: Generator = (
            ClaudeGenerator(
                settings.anthropic_model, settings.anthropic_effort, settings.max_tokens
            )
            if settings.llm_provider == "anthropic"
            else ExtractiveGenerator()
        )
        return cls(
            embedder,
            store,
            generator,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            top_k=settings.top_k,
            score_threshold=settings.score_threshold,
        )

    # ------------------------------------------------------------------ ingest
    def ingest(self, doc: Document, tenant: str = DEFAULT_TENANT) -> IngestResult:
        start = time.perf_counter()
        chunks = [
            c.model_copy(update={"tenant": tenant})
            for c in chunk_document(doc, self.chunk_size, self.chunk_overlap)
        ]
        vectors = self.embedder.embed_documents([text_for_embedding(c) for c in chunks])
        # Replace, don't append: re-ingesting an edited file must not leave stale chunks.
        self.store.delete_document(doc.doc_id, tenant)
        self.store.upsert(chunks, vectors)
        log.info(
            "ingested source=%s chunks=%d ms=%.0f",
            doc.source,
            len(chunks),
            (time.perf_counter() - start) * 1000,
        )
        return IngestResult(doc_id=doc.doc_id, source=doc.source, chunks=len(chunks))

    # ---------------------------------------------------------------- retrieve
    def retrieve(
        self,
        question: str,
        top_k: int | None = None,
        sources: list[str] | None = None,
        tenant: str = DEFAULT_TENANT,
    ) -> list[RetrievedChunk]:
        vector = self.embedder.embed_query(question)
        return self.store.search(
            vector, top_k or self.top_k, self.score_threshold, sources=sources, tenant=tenant
        )

    # ------------------------------------------------------------------ answer
    def answer(
        self,
        question: str,
        top_k: int | None = None,
        sources: list[str] | None = None,
        tenant: str = DEFAULT_TENANT,
    ) -> Answer:
        retrieved = self.retrieve(question, top_k, sources, tenant)
        if not retrieved:
            return Answer(question=question, answer=NO_CONTEXT_ANSWER, citations=[], retrieved=[])

        text, usage = self.generator.generate(question, retrieved)
        citations = [
            Citation(
                index=i,
                source=retrieved[i - 1].chunk.source,
                section=retrieved[i - 1].chunk.section,
                chunk_id=retrieved[i - 1].chunk.chunk_id,
                score=retrieved[i - 1].score,
                snippet=retrieved[i - 1].chunk.text[:240],
            )
            for i in cited_indices(text, len(retrieved))
        ]
        return Answer(
            question=question,
            answer=text,
            citations=citations,
            retrieved=retrieved,
            model=self.generator.model,
            usage=usage,
        )

    def stream_answer(
        self,
        question: str,
        top_k: int | None = None,
        sources: list[str] | None = None,
        tenant: str = DEFAULT_TENANT,
    ) -> tuple[list[RetrievedChunk], Iterator[str]]:
        retrieved = self.retrieve(question, top_k, sources, tenant)
        if not retrieved:
            return [], iter([NO_CONTEXT_ANSWER])
        return retrieved, self.generator.stream(question, retrieved)
