"""Answer faithfulness evaluation: are the answer's claims supported by the retrieved sources?

`evaluation.py` measures retrieval. This measures the *generated answer* against the passages it
was given, using deterministic checks so it runs offline and costs nothing beyond the generation:

- groundedness      share of answer sentences whose content words (numbers included) appear in
                    the retrieved context. Low values mean the model said things the sources
                    do not contain, i.e. likely hallucination.
- citation_coverage share of answer sentences that carry a valid [n] marker.
- source_hit        share of questions whose citations include an expected source.
- refusal_rate      share of questions the model declined as unanswerable. For a golden set of
                    answerable questions this should be near zero.

Limits, stated plainly: this is a lexical proxy. It catches invented numbers, names and claims,
but a fluent paraphrase that reuses source words while changing the meaning can still pass.
Treat it as a regression tripwire, and pair it with an LLM judge or human review for high-stakes
output.
"""

import re
from dataclasses import dataclass, field

from .auth import DEFAULT_TENANT
from .evaluation import EvalCase
from .generator import NO_CONTEXT_ANSWER, cited_indices
from .pipeline import RAGPipeline

_WORD = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")
_MARKER = re.compile(r"\[\d+\]")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")
_STOPWORDS = frozenset(
    {
        *("a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "can", "do", "does"),
        *("for", "from", "has", "have", "how", "i", "if", "in", "is", "it", "its", "of", "on"),
        *("or", "our", "so", "than", "that", "the", "their", "them", "then", "there", "these"),
        *("they", "this", "to", "was", "we", "were", "what", "when", "where", "which", "who"),
        *("will", "with", "would", "you", "your"),
    }
)
_REFUSAL_HINTS = ("don't know", "do not know", "couldn't find", "could not find", "declined")


def content_words(text: str) -> set[str]:
    """Lower-cased words and numbers, minus stopwords and citation markers."""
    cleaned = _MARKER.sub(" ", text.lower())
    return {w for w in _WORD.findall(cleaned) if w not in _STOPWORDS and len(w) > 1}


def sentences(answer: str) -> list[str]:
    """Split an answer into claim-sized pieces, dropping empties and bare bullets."""
    parts = (p.strip(" \t-*•") for p in _SENTENCE_END.split(answer))
    return [p for p in parts if len(content_words(p)) >= 2]


def is_refusal(answer: str) -> bool:
    lowered = answer.lower()
    return answer == NO_CONTEXT_ANSWER or any(hint in lowered for hint in _REFUSAL_HINTS)


def sentence_support(sentence: str, context_words: set[str]) -> float:
    """Fraction of the sentence's content words found in the context (1.0 if it has none)."""
    words = content_words(sentence)
    return len(words & context_words) / len(words) if words else 1.0


@dataclass
class FaithfulnessReport:
    k: int
    n: int
    groundedness: float
    citation_coverage: float
    source_hit: float
    refusal_rate: float
    failures: list[dict] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "k": self.k,
            "questions": self.n,
            "groundedness": round(self.groundedness, 3),
            "citation_coverage": round(self.citation_coverage, 3),
            f"source_hit@{self.k}": round(self.source_hit, 3),
            "refusal_rate": round(self.refusal_rate, 3),
            "failures": self.failures,
        }


def evaluate_faithfulness(
    pipeline: RAGPipeline,
    cases: list[EvalCase],
    k: int = 5,
    support_threshold: float = 0.7,
    tenant: str = DEFAULT_TENANT,
) -> FaithfulnessReport:
    grounded_total = coverage_total = hits = refusals = 0.0
    scored = 0
    failures: list[dict] = []

    for case in cases:
        result = pipeline.answer(case.question, top_k=k, tenant=tenant)

        if is_refusal(result.answer):
            refusals += 1
            failures.append(
                {"question": case.question, "problem": "refused", "answer": result.answer}
            )
            continue

        scored += 1
        context = set().union(*(content_words(r.chunk.text) for r in result.retrieved))
        claims = sentences(result.answer)

        unsupported = [s for s in claims if sentence_support(s, context) < support_threshold]
        uncited = [s for s in claims if not cited_indices(s, len(result.retrieved))]
        grounded_total += 1 - len(unsupported) / len(claims) if claims else 1.0
        coverage_total += 1 - len(uncited) / len(claims) if claims else 0.0

        cited_sources = {c.source for c in result.citations}
        if cited_sources & set(case.expected_sources):
            hits += 1

        if unsupported:
            failures.append(
                {"question": case.question, "problem": "unsupported", "sentences": unsupported}
            )

    n = len(cases) or 1
    denom = scored or 1
    return FaithfulnessReport(
        k=k,
        n=len(cases),
        groundedness=grounded_total / denom,
        citation_coverage=coverage_total / denom,
        source_hit=hits / n,
        refusal_rate=refusals / n,
        failures=failures,
    )
