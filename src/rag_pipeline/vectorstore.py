"""Qdrant vector store wrapper.

Key ideas demonstrated here:
- Collections are created with the embedder's dimension and cosine distance.
- Payload indexes on `doc_id` / `source` make filtered search and deletes fast.
- Point ids are deterministic UUIDs derived from chunk ids, so upserts are idempotent.
- Re-ingesting a document first deletes its old chunks, so edits never leave stale vectors.
- Multi-tenancy: one shared collection, with a `tenant` payload field (indexed as a Qdrant
  tenant key). Every search, scroll and delete carries a tenant filter, and point ids include
  the tenant, so two tenants uploading the same file name never collide or touch each other.
"""

import uuid

from qdrant_client import QdrantClient, models

from .auth import DEFAULT_TENANT
from .models import Chunk, RetrievedChunk


def _tenant_condition(tenant: str) -> models.FieldCondition:
    return models.FieldCondition(key="tenant", match=models.MatchValue(value=tenant))


class QdrantStore:
    def __init__(self, client: QdrantClient, collection: str, dimension: int):
        self.client = client
        self.collection = collection
        self.dimension = dimension

    @classmethod
    def from_url(cls, url: str, collection: str, dimension: int, api_key: str | None = None):
        client = (
            QdrantClient(location=":memory:")
            if url == ":memory:"
            else QdrantClient(url=url, api_key=api_key)
        )
        return cls(client, collection, dimension)

    def ensure_collection(self) -> None:
        if self.client.collection_exists(self.collection):
            existing = self.client.get_collection(self.collection).config.params.vectors
            if isinstance(existing, models.VectorParams) and existing.size != self.dimension:
                raise RuntimeError(
                    f"Collection {self.collection!r} has dimension {existing.size}, but the "
                    f"embedder produces {self.dimension}. Use a new collection name or re-index."
                )
            self._ensure_indexes()  # collections created before multi-tenancy lack `tenant`
            return

        self.client.create_collection(
            collection_name=self.collection,
            vectors_config=models.VectorParams(
                size=self.dimension, distance=models.Distance.COSINE
            ),
            # HNSW: m = graph degree, ef_construct = build-time beam width. Higher = better
            # recall, more memory and slower indexing.
            hnsw_config=models.HnswConfigDiff(m=16, ef_construct=128),
        )
        self._ensure_indexes()

    def _ensure_indexes(self) -> None:
        for field in ("doc_id", "source"):
            self.client.create_payload_index(
                self.collection, field_name=field, field_schema=models.PayloadSchemaType.KEYWORD
            )
        self.client.create_payload_index(
            self.collection,
            field_name="tenant",
            field_schema=models.KeywordIndexParams(
                type=models.KeywordIndexType.KEYWORD, is_tenant=True
            ),
        )

    @staticmethod
    def _point_id(tenant: str, chunk_id: str) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{tenant}:{chunk_id}"))

    def delete_document(self, doc_id: str, tenant: str = DEFAULT_TENANT) -> None:
        self.client.delete(
            self.collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        _tenant_condition(tenant),
                        models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id)),
                    ]
                )
            ),
        )

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        points = [
            models.PointStruct(
                id=self._point_id(c.tenant, c.chunk_id), vector=v, payload=c.model_dump()
            )
            for c, v in zip(chunks, vectors, strict=True)
        ]
        self.client.upsert(self.collection, points=points, wait=True)

    def search(
        self,
        vector: list[float],
        top_k: int,
        score_threshold: float = 0.0,
        sources: list[str] | None = None,
        tenant: str = DEFAULT_TENANT,
    ) -> list[RetrievedChunk]:
        must = [_tenant_condition(tenant)]
        if sources:
            must.append(models.FieldCondition(key="source", match=models.MatchAny(any=sources)))
        query_filter = models.Filter(must=must)
        response = self.client.query_points(
            self.collection,
            query=vector,
            limit=top_k,
            query_filter=query_filter,
            score_threshold=score_threshold or None,
            with_payload=True,
        )
        return [
            RetrievedChunk(chunk=Chunk.model_validate(p.payload), score=p.score)
            for p in response.points
        ]

    def list_sources(self, tenant: str = DEFAULT_TENANT) -> dict[str, int]:
        """Return {source: chunk_count} for one tenant. Fine for demo-sized collections."""
        counts: dict[str, int] = {}
        offset = None
        while True:
            points, offset = self.client.scroll(
                self.collection,
                limit=256,
                offset=offset,
                scroll_filter=models.Filter(must=[_tenant_condition(tenant)]),
                with_payload=["source"],
            )
            for p in points:
                src = p.payload["source"]
                counts[src] = counts.get(src, 0) + 1
            if offset is None:
                return counts

    def healthy(self) -> bool:
        try:
            self.client.get_collections()
            return True
        except Exception:
            return False
