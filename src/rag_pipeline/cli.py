"""Command-line interface.

rag ingest data/sample_docs
rag ask "How many days of annual leave do I get?"
rag eval eval/golden.jsonl --k 5
"""

import argparse
import json
import sys
from pathlib import Path

from .auth import DEFAULT_TENANT
from .config import get_settings
from .evaluation import evaluate_retrieval, load_cases
from .faithfulness import evaluate_faithfulness
from .loaders import iter_directory, load_path
from .pipeline import RAGPipeline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rag", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Ingest a file or every supported file in a directory")
    p_ingest.add_argument("path", type=Path)

    p_ask = sub.add_parser("ask", help="Ask a question and print a cited answer")
    p_ask.add_argument("question")
    p_ask.add_argument("--top-k", type=int, default=None)

    p_eval = sub.add_parser("eval", help="Measure retrieval quality against a golden set")
    p_eval.add_argument("golden", type=Path)
    p_eval.add_argument("--k", type=int, default=5)
    p_eval.add_argument("--min-hit-rate", type=float, default=0.0, help="Exit 1 if below (CI gate)")
    p_eval.add_argument(
        "--faithfulness",
        action="store_true",
        help="Also generate answers and score groundedness and citations (calls the LLM)",
    )
    p_eval.add_argument(
        "--min-groundedness", type=float, default=0.0, help="Exit 1 if below (with --faithfulness)"
    )

    for p in (p_ingest, p_ask, p_eval):
        p.add_argument("--tenant", default=DEFAULT_TENANT, help="Tenant to operate on")

    args = parser.parse_args(argv)
    pipeline = RAGPipeline.from_settings(get_settings())

    if args.command == "ingest":
        paths = iter_directory(args.path) if args.path.is_dir() else [args.path]
        for path in paths:
            result = pipeline.ingest(load_path(path), args.tenant)
            print(f"{result.source}: {result.chunks} chunks")
        return 0

    if args.command == "ask":
        answer = pipeline.answer(args.question, top_k=args.top_k, tenant=args.tenant)
        print(answer.answer, "\n")
        for c in answer.citations:
            where = f"{c.source} > {c.section}" if c.section else c.source
            print(f"  [{c.index}] {where}  (score {c.score:.3f})")
        return 0

    if args.command == "eval":
        cases = load_cases(args.golden)
        report = evaluate_retrieval(pipeline, cases, k=args.k, tenant=args.tenant)
        output = {"retrieval": report.as_dict()}
        failed = report.hit_rate < args.min_hit_rate
        if args.faithfulness:
            faith = evaluate_faithfulness(pipeline, cases, k=args.k, tenant=args.tenant)
            output["faithfulness"] = faith.as_dict()
            failed = failed or faith.groundedness < args.min_groundedness
        print(json.dumps(output if args.faithfulness else output["retrieval"], indent=2))
        return 1 if failed else 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
