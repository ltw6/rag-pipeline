"""Embedding providers behind one small interface.

Swap providers without touching the rest of the pipeline. Note the separate
`embed_query` / `embed_documents` methods: many retrieval models (BGE, E5, Voyage)
embed queries and passages differently, and mixing them up silently hurts recall.
"""

import hashlib
import math
import re
from typing import Protocol


class Embedder(Protocol):
    dimension: int
    name: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class FastEmbedEmbedder:
    """Local ONNX embeddings via fastembed. No API key, CPU-friendly, ~130MB model."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise RuntimeError(
                "fastembed is not installed. `pip install .[local-embeddings]` "
                "or set RAG_EMBEDDING_PROVIDER=hash for a toy embedder."
            ) from exc

        self.name = model_name
        self._model = TextEmbedding(model_name=model_name)
        self.dimension = len(next(iter(self._model.embed(["dimension probe"]))))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vec.tolist() for vec in self._model.passage_embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.query_embed(text))).tolist()


class HashEmbedder:
    """Deterministic bag-of-words hashing embedder.

    Not semantically smart, but shares vocabulary-overlap behaviour with real models, so it
    is good enough for fast, offline unit tests and CI without downloading a model.
    """

    def __init__(self, dimension: int = 256):
        self.dimension = dimension
        self.name = f"hash-{dimension}"

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dimension
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            h = int(hashlib.md5(token.encode()).hexdigest(), 16)
            vec[h % self.dimension] += 1.0 if (h >> 8) % 2 else -1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def build_embedder(provider: str, model_name: str) -> Embedder:
    if provider == "fastembed":
        return FastEmbedEmbedder(model_name)
    if provider == "hash":
        return HashEmbedder()
    raise ValueError(f"Unknown embedding provider {provider!r}")
