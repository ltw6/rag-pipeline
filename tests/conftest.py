from pathlib import Path

import pytest

from rag_pipeline.embeddings import HashEmbedder
from rag_pipeline.generator import ExtractiveGenerator
from rag_pipeline.loaders import iter_directory, load_path
from rag_pipeline.pipeline import RAGPipeline
from rag_pipeline.vectorstore import QdrantStore

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DOCS = ROOT / "data" / "sample_docs"
GOLDEN = ROOT / "eval" / "golden.jsonl"


@pytest.fixture
def pipeline() -> RAGPipeline:
    """Fully offline pipeline: in-memory Qdrant, hashing embedder, extractive generator."""
    embedder = HashEmbedder()
    store = QdrantStore.from_url(":memory:", "test", embedder.dimension)
    return RAGPipeline(embedder, store, ExtractiveGenerator(), chunk_size=500, chunk_overlap=80)


@pytest.fixture
def loaded_pipeline(pipeline: RAGPipeline) -> RAGPipeline:
    for path in iter_directory(SAMPLE_DOCS):
        pipeline.ingest(load_path(path))
    return pipeline
