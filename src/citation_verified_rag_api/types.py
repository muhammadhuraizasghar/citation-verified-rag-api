"""Core data types for the citation-verified RAG pipeline.

These types are plain dataclasses with no third-party dependencies, so the
whole core (chunking, retrieval, answering, verification, evaluation) can be
imported and tested without FastAPI or any other package installed.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Document:
    """A source document supplied for ingestion."""

    id: str
    title: str
    text: str

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("document id must not be empty")
        # "doc-1" and " doc-1 " would be two different documents, so a
        # padded id silently defeats replace-by-id instead of updating.
        if self.id != self.id.strip():
            raise ValueError("document id must not have surrounding whitespace")
        if not self.title.strip():
            raise ValueError(f"document {self.id!r} has empty title")
        if not self.text.strip():
            raise ValueError(f"document {self.id!r} has empty text")


@dataclass(frozen=True)
class Chunk:
    """A contiguous slice of a document.

    Invariant: ``chunk.text == document.text[chunk.start_offset:chunk.end_offset]``
    for the document the chunk was produced from. Tests assert this so that
    citations can always be traced back to exact source offsets.
    """

    id: str
    document_id: str
    title: str
    text: str
    start_offset: int
    end_offset: int
    index: int  # position of the chunk within its document, 0-based


@dataclass(frozen=True)
class ScoredChunk:
    """A chunk returned by retrieval, with its similarity score."""

    chunk: Chunk
    score: float


@dataclass(frozen=True)
class GeneratedSentence:
    """One sentence of a generated answer plus the chunks it cites.

    ``relevance`` is the composer's estimate of how well the sentence answers
    the question (0..1). The extractive baseline derives it from question
    content-word coverage; an LLM-backed generator can report its own value
    or leave the default.
    """

    text: str
    chunk_ids: tuple[str, ...]
    relevance: float = 1.0


@dataclass(frozen=True)
class VerificationResult:
    """Outcome of verifying one claim against its cited chunks."""

    score: float  # 0..1 overall support score
    supported: bool
    coverage: float  # fraction of claim content words found in evidence
    missing_terms: tuple[str, ...] = ()
    missing_numbers: tuple[str, ...] = ()
    missing_entities: tuple[str, ...] = ()
    negation_mismatch: bool = False
    best_evidence_sentence: str | None = None
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class Claim:
    """An answer sentence treated as a verifiable claim."""

    text: str
    citations: tuple[str, ...]  # chunk ids
    verification: VerificationResult


@dataclass(frozen=True)
class QueryResult:
    """Full result of one pipeline query.

    When ``abstained`` is true, ``answer`` is empty and ``claims`` contains
    whatever was generated and checked before the abstention decision (kept
    for transparency/debugging), while ``abstention_reason`` explains why no
    answer was returned.
    """

    question: str
    answer: str
    abstained: bool
    abstention_reason: str | None
    claims: tuple[Claim, ...]
    retrieved: tuple[ScoredChunk, ...]
    evidence_score: float  # 0..1 aggregate confidence in the returned answer

    def to_dict(self) -> dict:
        """JSON-serialisable representation (used by the CLI and API)."""
        return {
            "question": self.question,
            "answer": self.answer,
            "abstained": self.abstained,
            "abstention_reason": self.abstention_reason,
            "evidence_score": round(self.evidence_score, 4),
            "claims": [
                {
                    "text": claim.text,
                    "citations": list(claim.citations),
                    "verification": {
                        "score": round(claim.verification.score, 4),
                        "supported": claim.verification.supported,
                        "coverage": round(claim.verification.coverage, 4),
                        "missing_terms": list(claim.verification.missing_terms),
                        "missing_numbers": list(claim.verification.missing_numbers),
                        "missing_entities": list(claim.verification.missing_entities),
                        "negation_mismatch": claim.verification.negation_mismatch,
                        "best_evidence_sentence": claim.verification.best_evidence_sentence,
                        "reasons": list(claim.verification.reasons),
                    },
                }
                for claim in self.claims
            ],
            "retrieved": [
                {
                    "chunk_id": item.chunk.id,
                    "document_id": item.chunk.document_id,
                    "title": item.chunk.title,
                    "score": round(item.score, 4),
                }
                for item in self.retrieved
            ],
        }


@dataclass
class IngestReport:
    """Summary of one ingestion call."""

    documents_ingested: int = 0
    documents_replaced: int = 0
    chunks_created: int = 0
    chunk_ids: list[str] = field(default_factory=list)
