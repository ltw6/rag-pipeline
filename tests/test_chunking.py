import itertools

import pytest

from rag_pipeline.chunking import chunk_document, text_for_embedding
from rag_pipeline.models import Document


def make_doc(text: str) -> Document:
    return Document(doc_id="d1", source="doc.md", text=text)


def test_chunks_respect_size_limit():
    text = "# Title\n\n" + " ".join(f"Sentence number {i} is here." for i in range(300))
    chunks = chunk_document(make_doc(text), chunk_size=300, overlap=50)
    assert len(chunks) > 1
    assert all(len(c.text) <= 300 for c in chunks)


def test_markdown_headings_become_sections():
    text = "# Leave\n\nYou get 27 days.\n\n## Sick leave\n\nTell your manager."
    chunks = chunk_document(make_doc(text), chunk_size=500, overlap=50)
    assert [c.section for c in chunks] == ["Leave", "Sick leave"]
    assert "doc.md > Sick leave" in text_for_embedding(chunks[1])


def test_overlap_carries_context_between_chunks():
    words = " ".join(f"w{i}" for i in range(400))
    chunks = chunk_document(make_doc(words), chunk_size=200, overlap=60)
    for prev, nxt in itertools.pairwise(chunks):
        # The next chunk should start with words from the end of the previous one.
        assert nxt.text.split()[0] in prev.text.split()


def test_chunk_ids_are_deterministic():
    doc = make_doc("# A\n\nhello world")
    assert [c.chunk_id for c in chunk_document(doc)] == [c.chunk_id for c in chunk_document(doc)]


def test_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(ValueError):
        chunk_document(make_doc("x"), chunk_size=100, overlap=100)
