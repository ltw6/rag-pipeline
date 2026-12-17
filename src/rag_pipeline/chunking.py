"""Structure-aware recursive chunking.

Why not fixed-size windows? Cutting mid-sentence hurts both embedding quality and the
answer Claude can give. This splitter:

1. splits Markdown into sections by heading, and remembers the heading for each chunk
   (it is stored as metadata and prepended to the embedded text for extra context);
2. inside a section, recursively splits on the "largest" separator that keeps pieces
   under `chunk_size` (paragraph -> line -> sentence -> word);
3. greedily packs pieces back together and carries `overlap` characters between
   neighbouring chunks so facts that straddle a boundary are still retrievable.
"""

import hashlib
import re

from .models import Chunk, Document

_HEADING = re.compile(r"^(#{1,6})\s+(.*)$", re.MULTILINE)
_SEPARATORS = ["\n\n", "\n", ". ", " "]


def _split_sections(text: str) -> list[tuple[str | None, str]]:
    """Split Markdown into (heading, body) pairs. Non-Markdown text yields one section."""
    matches = list(_HEADING.finditer(text))
    if not matches:
        return [(None, text)]

    sections: list[tuple[str | None, str]] = []
    if matches[0].start() > 0:
        sections.append((None, text[: matches[0].start()]))
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        sections.append((m.group(2).strip(), text[m.start() : end]))
    return [(h, body) for h, body in sections if body.strip()]


def _recursive_split(text: str, size: int, separators: list[str]) -> list[str]:
    if len(text) <= size:
        return [text]
    if not separators:  # No separator left: hard cut.
        return [text[i : i + size] for i in range(0, len(text), size)]

    sep, rest = separators[0], separators[1:]
    parts = text.split(sep)
    if len(parts) == 1:
        return _recursive_split(text, size, rest)

    pieces: list[str] = []
    for i, part in enumerate(parts):
        piece = part + (sep if i < len(parts) - 1 else "")
        if len(piece) > size:
            pieces.extend(_recursive_split(piece, size, rest))
        elif piece:
            pieces.append(piece)
    return pieces


def _pack(pieces: list[str], size: int, overlap: int) -> list[str]:
    chunks: list[str] = []
    current = ""
    for piece in pieces:
        if current and len(current) + len(piece) > size:
            chunks.append(current.strip())
            # Start the next chunk with the tail of the previous one, on a word boundary.
            tail = current[-overlap:] if overlap else ""
            if " " in tail:
                tail = tail[tail.index(" ") + 1 :]
            current = tail
        current += piece
    if current.strip():
        chunks.append(current.strip())
    return chunks


def chunk_document(doc: Document, chunk_size: int = 800, overlap: int = 120) -> list[Chunk]:
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks: list[Chunk] = []
    for heading, body in _split_sections(doc.text):
        pieces = _recursive_split(body, chunk_size, _SEPARATORS)
        for text in _pack(pieces, chunk_size, overlap):
            position = len(chunks)
            chunk_id = hashlib.sha256(f"{doc.doc_id}:{position}:{text}".encode()).hexdigest()[:32]
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    doc_id=doc.doc_id,
                    source=doc.source,
                    text=text,
                    position=position,
                    section=heading,
                    metadata=doc.metadata,
                )
            )
    return chunks


def text_for_embedding(chunk: Chunk) -> str:
    """Prepend document + section context so short chunks still embed meaningfully."""
    prefix = chunk.source if not chunk.section else f"{chunk.source} > {chunk.section}"
    return f"{prefix}\n{chunk.text}"
