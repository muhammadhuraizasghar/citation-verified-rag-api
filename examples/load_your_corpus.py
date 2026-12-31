"""Load your own corpus from JSON and ask it verified questions.

Run from the repository root, no installation or API key needed:

    PYTHONPATH=src python examples/load_your_corpus.py
    PYTHONPATH=src python examples/load_your_corpus.py path/to/corpus.json

The corpus file is a JSON list of {"id", "title", "text"} objects; see
examples/sample_corpus.json for the exact shape. Swap in your own file
and the same ingest, retrieval, verification and abstention pipeline
runs over it. Malformed entries fail fast with the entry index and the
offending field named, instead of a bare KeyError.
"""

from __future__ import annotations

import sys
from pathlib import Path

from citation_verified_rag_api import RagPipeline, load_corpus_json

DEFAULT_CORPUS = Path(__file__).with_name("sample_corpus.json")
QUESTIONS = (
    "On which river is Mangla Dam built?",
    "What is the height of Tarbela Dam in metres?",  # not in the corpus
)


def main(argv: list[str]) -> int:
    corpus_path = Path(argv[1]) if len(argv) > 1 else DEFAULT_CORPUS
    try:
        documents = load_corpus_json(corpus_path)
    except (OSError, ValueError) as error:
        print(f"could not load corpus {corpus_path}: {error}", file=sys.stderr)
        return 1

    pipeline = RagPipeline()
    report = pipeline.ingest(documents)
    print(
        f"indexed {report.documents_ingested} documents, "
        f"{report.chunks_created} chunks"
    )

    for question in QUESTIONS:
        result = pipeline.query(question)
        print(f"\nQ: {question}")
        if result.abstained:
            print(f"   abstained ({result.abstention_reason})")
            continue
        print(f"   {result.answer}")
        for claim in result.claims:
            print(
                f"   claim score {claim.verification.score:.2f} "
                f"citing {', '.join(claim.citations)}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
