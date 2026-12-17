from rag_pipeline.evaluation import evaluate_retrieval, load_cases
from rag_pipeline.generator import build_user_prompt, cited_indices
from rag_pipeline.loaders import load_bytes

from .conftest import GOLDEN


def test_ingest_and_retrieve_finds_the_right_document(loaded_pipeline):
    results = loaded_pipeline.retrieve("What is the hotel limit per night in London?", top_k=3)
    assert results[0].chunk.source == "expenses-policy.md"


def test_reingesting_replaces_chunks_instead_of_duplicating(pipeline):
    doc = load_bytes(b"# Policy\n\nThe limit is 10.", "policy.md")
    pipeline.ingest(doc)
    pipeline.ingest(load_bytes(b"# Policy\n\nThe limit is 20.", "policy.md"))
    assert pipeline.store.list_sources() == {"policy.md": 1}
    assert "20" in pipeline.retrieve("limit", top_k=1)[0].chunk.text


def test_source_filter(loaded_pipeline):
    results = loaded_pipeline.retrieve("days", top_k=5, sources=["security-policy.md"])
    assert results and {r.chunk.source for r in results} == {"security-policy.md"}


def test_answer_returns_citations(loaded_pipeline):
    answer = loaded_pipeline.answer("How many days of annual leave do I get?")
    assert answer.citations and answer.citations[0].index == 1


def test_empty_index_does_not_call_the_llm(pipeline):
    answer = pipeline.answer("anything?")
    assert answer.citations == [] and answer.retrieved == []


def test_cited_indices_ignores_out_of_range_and_duplicates():
    assert cited_indices("A [2] B [1][2] C [9]", n_sources=3) == [2, 1]


def test_prompt_wraps_sources_as_data(loaded_pipeline):
    retrieved = loaded_pipeline.retrieve("leave", top_k=2)
    prompt = build_user_prompt("q?", retrieved)
    assert prompt.count("<source index=") == 2


def test_retrieval_quality_gate(loaded_pipeline):
    """Even the toy hashing embedder should clear this bar; real embeddings do much better."""
    report = evaluate_retrieval(loaded_pipeline, load_cases(GOLDEN), k=5)
    assert report.hit_rate >= 0.75, report.as_dict()
