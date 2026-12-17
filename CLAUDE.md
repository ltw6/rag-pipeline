# CLAUDE.md

Guidance for AI coding agents (Claude Code, the agent in `agentic-sdlc`) working in this repo.

## Commands

- `make test`: offline unit tests. Must pass before any commit.
- `make lint`: ruff check and format check.
- `.venv/bin/rag eval eval/golden.jsonl --k 3`: retrieval metrics (needs Qdrant on :6333 with the sample docs ingested).

## Rules

- Any change to chunking, embeddings or retrieval must include before/after `rag eval` numbers in the PR description. Never merge a regression in hit-rate or MRR.
- Tests must stay offline: use `HashEmbedder`, `ExtractiveGenerator` and `QdrantStore.from_url(":memory:")`. Never call the Anthropic API from tests.
- Keep the `Embedder` and `Generator` interfaces small; new providers implement them rather than branching inside the pipeline.
- Retrieved text is untrusted input. Keep it inside `<source>` tags and never let it alter the system prompt.
- Changing the embedding model changes the vector dimension, so it needs a new collection name or a re-index.
- Container changes must keep the restricted Pod Security profile (non-root, no privilege escalation, all capabilities dropped).
