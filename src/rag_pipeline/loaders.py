"""Turn files into `Document`s. Supports Markdown, plain text and PDF."""

import hashlib
import io
from pathlib import Path

from pypdf import PdfReader

from .models import Document

SUPPORTED_SUFFIXES = {".md", ".markdown", ".txt", ".pdf"}


def stable_doc_id(source: str) -> str:
    """Same source name -> same id, so re-ingesting a file replaces it instead of duplicating."""
    return hashlib.sha256(source.encode()).hexdigest()[:16]


def load_bytes(data: bytes, source: str) -> Document:
    suffix = Path(source).suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(
            f"Unsupported file type {suffix!r}; expected one of {sorted(SUPPORTED_SUFFIXES)}"
        )

    if suffix == ".pdf":
        reader = PdfReader(io.BytesIO(data))
        # Keep page boundaries visible to the chunker as blank lines.
        text = "\n\n".join((page.extract_text() or "") for page in reader.pages)
        metadata = {"type": "pdf", "pages": len(reader.pages)}
    else:
        text = data.decode("utf-8", errors="replace")
        metadata = {"type": "markdown" if suffix in {".md", ".markdown"} else "text"}

    text = text.replace("\r\n", "\n").strip()
    if not text:
        raise ValueError(f"{source} contains no extractable text")

    return Document(doc_id=stable_doc_id(source), source=source, text=text, metadata=metadata)


def load_path(path: Path) -> Document:
    return load_bytes(path.read_bytes(), path.name)


def iter_directory(directory: Path) -> list[Path]:
    return sorted(p for p in directory.rglob("*") if p.suffix.lower() in SUPPORTED_SUFFIXES)
