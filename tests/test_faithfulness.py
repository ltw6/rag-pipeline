from rag_pipeline.evaluation import EvalCase
from rag_pipeline.faithfulness import (
    content_words,
    evaluate_faithfulness,
    is_refusal,
    sentence_support,
    sentences,
)
from rag_pipeline.generator import NO_CONTEXT_ANSWER
from rag_pipeline.loaders import load_bytes

DOC = b"# Leave\n\nFull-time employees get 27 days of annual leave. Up to 5 unused days carry over."
CASE = EvalCase(
    question="How many days of annual leave do employees get?",
    expected_sources=["leave.md"],
)


class ScriptedGenerator:
    """Returns a fixed answer, standing in for an LLM that is faithful, sloppy or hallucinating."""

    model = "scripted"

    def __init__(self, text: str):
        self.text = text

    def generate(self, question, retrieved):
        return self.text, None

    def stream(self, question, retrieved):
        yield self.text


def _run(pipeline, answer: str):
    pipeline.ingest(load_bytes(DOC, "leave.md"))
    pipeline.generator = ScriptedGenerator(answer)
    return evaluate_faithfulness(pipeline, [CASE], k=3)


def test_faithful_cited_answer_scores_perfectly(pipeline):
    report = _run(pipeline, "Full-time employees get 27 days of annual leave [1].")
    assert report.groundedness == 1.0
    assert report.citation_coverage == 1.0
    assert report.source_hit == 1.0
    assert report.refusal_rate == 0.0 and report.failures == []


def test_invented_numbers_are_flagged_as_unsupported(pipeline):
    report = _run(
        pipeline, "Employees receive 35 days of leave plus a sabbatical every decade [1]."
    )
    assert report.groundedness < 0.5
    assert report.failures and report.failures[0]["problem"] == "unsupported"


def test_uncited_claims_lower_citation_coverage(pipeline):
    report = _run(pipeline, "Full-time employees get 27 days of annual leave.")
    assert report.groundedness == 1.0  # true to the source...
    assert report.citation_coverage == 0.0  # ...but with no citation to prove it


def test_mixed_answer_scores_between_the_extremes(pipeline):
    answer = (
        "Full-time employees get 27 days of annual leave [1]. "
        "Remote staff receive unlimited holiday."
    )
    report = _run(pipeline, answer)
    assert 0.0 < report.groundedness < 1.0
    assert report.citation_coverage == 0.5


def test_refusals_are_counted_and_excluded_from_groundedness(pipeline):
    report = _run(pipeline, "I don't know based on the provided documents.")
    assert report.refusal_rate == 1.0
    assert report.failures[0]["problem"] == "refused"


def test_citing_a_source_other_than_the_expected_one_misses_source_hit(pipeline):
    # Only other.md is indexed, so any citation must point at it, never at the expected leave.md.
    pipeline.ingest(load_bytes(b"# Other\n\nParking is free on weekends.", "other.md"))
    pipeline.generator = ScriptedGenerator("Parking is free on weekends [1].")
    report = evaluate_faithfulness(pipeline, [CASE], k=3)
    assert report.source_hit == 0.0
    assert report.groundedness == 1.0  # faithful to what it was given, just the wrong source


def test_helpers():
    assert content_words("The 27 days [1] of leave") == {"27", "days", "leave"}
    assert sentence_support("27 days of leave", {"27", "days", "leave"}) == 1.0
    assert sentence_support("35 days of leave", {"27", "days", "leave"}) < 1.0
    assert sentences("One fact here. Another fact there.") == [
        "One fact here.",
        "Another fact there.",
    ]
    assert is_refusal(NO_CONTEXT_ANSWER) and is_refusal("Sorry, I don't know.")
    assert not is_refusal("Employees get 27 days.")
