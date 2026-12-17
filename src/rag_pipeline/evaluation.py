"""Retrieval evaluation against a labelled "golden" question set.

You can't improve what you don't measure. Each line of the golden file is:

    {"question": "...", "expected_sources": ["file.md"], "expected_keywords": ["optional"]}

Metrics (all in [0, 1], higher is better):
- hit_rate@k   fraction of questions where at least one expected source is in the top k
- mrr@k        mean reciprocal rank of the first relevant hit (rewards ranking it first)
- recall@k     fraction of all expected sources that were retrieved
- keyword_hit  fraction of questions whose top-k text contains every expected keyword

Run it before and after changing chunk size, embedding model or top_k, and keep the
change only if the numbers go up. That loop is what makes RAG engineering, engineering.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

from .auth import DEFAULT_TENANT
from .pipeline import RAGPipeline


@dataclass
class EvalCase:
    question: str
    expected_sources: list[str]
    expected_keywords: list[str] = field(default_factory=list)


@dataclass
class EvalReport:
    k: int
    n: int
    hit_rate: float
    mrr: float
    recall: float
    keyword_hit: float
    failures: list[dict]

    def as_dict(self) -> dict:
        return {
            "k": self.k,
            "questions": self.n,
            f"hit_rate@{self.k}": round(self.hit_rate, 3),
            f"mrr@{self.k}": round(self.mrr, 3),
            f"recall@{self.k}": round(self.recall, 3),
            "keyword_hit": round(self.keyword_hit, 3),
            "failures": self.failures,
        }


def load_cases(path: Path) -> list[EvalCase]:
    lines = [ln for ln in path.read_text().splitlines() if ln.strip()]
    return [EvalCase(**json.loads(ln)) for ln in lines]


def evaluate_retrieval(
    pipeline: RAGPipeline, cases: list[EvalCase], k: int = 5, tenant: str = DEFAULT_TENANT
) -> EvalReport:
    hits = rr_total = recall_total = kw_hits = 0.0
    failures = []

    for case in cases:
        results = pipeline.retrieve(case.question, top_k=k, tenant=tenant)
        ranked_sources = [r.chunk.source for r in results]
        expected = set(case.expected_sources)

        first_rank = next(
            (rank for rank, src in enumerate(ranked_sources, start=1) if src in expected), None
        )
        if first_rank:
            hits += 1
            rr_total += 1 / first_rank
        else:
            failures.append({"question": case.question, "got": ranked_sources})

        recall_total += len(expected & set(ranked_sources)) / len(expected)

        joined = " ".join(r.chunk.text.lower() for r in results)
        if all(kw.lower() in joined for kw in case.expected_keywords):
            kw_hits += 1

    n = len(cases) or 1
    return EvalReport(
        k=k,
        n=len(cases),
        hit_rate=hits / n,
        mrr=rr_total / n,
        recall=recall_total / n,
        keyword_hit=kw_hits / n,
        failures=failures,
    )
