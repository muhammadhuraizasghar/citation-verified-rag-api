"""Command-line interface.

    python -m citation_verified_rag_api eval [--json] [--top-k N]
    python -m citation_verified_rag_api query "When was Tarbela Dam completed?"
    python -m citation_verified_rag_api serve [--host H] [--port P]
"""

from __future__ import annotations

import argparse
import json
import sys

from .corpus import load_sample_corpus
from .evaluation import run_evaluation
from .pipeline import RagPipeline


def _positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def _port(value: str) -> int:
    number = int(value)
    if not 1 <= number <= 65535:
        raise argparse.ArgumentTypeError("port must be within 1-65535")
    return number


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="citation-verified-rag-api",
        description="Citation-verified RAG: verified claims, citations, abstention.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    eval_parser = subparsers.add_parser(
        "eval", help="Run the labeled evaluation set over the sample corpus."
    )
    eval_parser.add_argument("--json", action="store_true", help="Emit JSON instead of a table.")
    eval_parser.add_argument("--top-k", type=_positive_int, default=5, help="Retrieval depth (default 5).")

    query_parser = subparsers.add_parser(
        "query", help="Ask one question against the sample corpus."
    )
    query_parser.add_argument("question")
    query_parser.add_argument("--top-k", type=_positive_int, default=5)

    serve_parser = subparsers.add_parser("serve", help="Serve the HTTP API with uvicorn.")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=_port, default=8000)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if args.command == "eval":
        report = run_evaluation(top_k=args.top_k)
        if args.json:
            print(json.dumps(report.to_dict(), indent=2))
        else:
            print(report.format_table())
        return 0

    if args.command == "query":
        pipeline = RagPipeline()
        pipeline.ingest(load_sample_corpus())
        result = pipeline.query(args.question, top_k=args.top_k)
        print(json.dumps(result.to_dict(), indent=2))
        return 0

    if args.command == "serve":
        try:
            import uvicorn
        except ImportError:
            print(
                "uvicorn is not installed. Install the API extras:\n"
                "  pip install 'citation-verified-rag-api[api]'\n"
                "then run:\n"
                f"  uvicorn citation_verified_rag_api.api:app "
                f"--host {args.host} --port {args.port}",
                file=sys.stderr,
            )
            return 1
        uvicorn.run(
            "citation_verified_rag_api.api:app", host=args.host, port=args.port
        )
        return 0

    return 2  # pragma: no cover - argparse enforces the command set


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
