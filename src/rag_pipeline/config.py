"""Runtime configuration, read from environment variables (or a .env file)."""

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=".env", extra="ignore")

    # --- Vector store -------------------------------------------------------
    # ":memory:" runs an in-process Qdrant (great for tests and quick demos).
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    collection: str = "documents"

    # --- Embeddings ----------------------------------------------------------
    # "fastembed" = local ONNX model on CPU; "hash" = deterministic toy embedder for tests.
    embedding_provider: Literal["fastembed", "hash"] = "fastembed"
    embedding_model: str = "BAAI/bge-small-en-v1.5"

    # --- Access control ------------------------------------------------------
    # "key:tenant,key:tenant". Empty = open single-tenant mode (demo only).
    api_keys: str = ""
    # Per-tenant limit on search and answer requests, per replica. 0 disables.
    rate_limit_per_minute: int = 60
    # Tenant that the MCP server reads from, and the bearer token required in HTTP mode.
    mcp_tenant: str = "default"
    mcp_token: str | None = None

    # --- Chunking ------------------------------------------------------------
    chunk_size: int = Field(800, description="Target chunk size in characters")
    chunk_overlap: int = Field(120, description="Characters shared between neighbouring chunks")

    # --- Retrieval -----------------------------------------------------------
    top_k: int = 5
    score_threshold: float = Field(
        0.0, description="Drop hits below this cosine similarity (0 disables the filter)"
    )

    # --- Generation (Claude) -------------------------------------------------
    llm_provider: Literal["anthropic", "none"] = "anthropic"
    anthropic_model: str = "claude-opus-5-5"
    # Claude Opus 5.5 always thinks; effort is how we trade depth for latency/cost.
    anthropic_effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"
    max_tokens: int = 16000


@lru_cache
def get_settings() -> Settings:
    return Settings()
