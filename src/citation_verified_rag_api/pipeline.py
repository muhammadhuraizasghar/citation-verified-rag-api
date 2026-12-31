"""The RAG pipeline: ingest -> retrieve -> generate -> verify -> abstain.

Abstention policy (see docs/design.md for rationale):

1. If nothing is ingested, or the best retrieval score is below
   ``min_retrieval_score``, abstain (``insufficient_retrieval_evidence``).
2. If the generator produces no sentence that adequately covers the
   question, abstain (``no_supporting_sentence``). This is the near-miss
   guard: topically related chunks are not evidence for a specific claim.
3. Each generated sentence is verified against its cited chunks.
   Unsupported claims are dropped or flagged per ``unsupported_policy``.
4. If every claim is dropped, abstain (``all_claims_unsupported``). If the
   mean verification score of the kept claims is below
   ``min_evidence_score``, abstain (``low_verification_score``).

The pipeline is thread-safe for concurrent ingest/query via a single lock;
it is an in-memory reference implementation, not a distributed store.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Literal

from .answering import AnswerGenerator, ExtractiveAnswerComposer
from .chunking import chunk_document
from .embeddings import Embedder, TfidfEmbedder
from .retrieval import VectorIndex
from .types import Claim, Chunk, Document, IngestReport, QueryResult
from .verification import ClaimVerifier, LexicalClaimVerifier


@dataclass(frozen=True)
class PipelineConfig:
    """Thresholds and chunking parameters for :class:`RagPipeline`."""

    chunk_max_chars: int = 600
    chunk_overlap_chars: int = 120
    default_top_k: int = 5
    max_answer_sentences: int = 3
    min_retrieval_score: float = 0.05
    min_evidence_score: float = 0.6
    unsupported_policy: Literal["drop", "flag"] = "drop"

    def __post_init__(self) -> None:
        # Fail at construction, not midway through the first ingest or
        # query: an out-of-range threshold silently changes abstention
        # behaviour (min_evidence_score=2 abstains on everything).
        if self.chunk_max_chars <= 0:
            raise ValueError("chunk_max_chars must be positive")
        if not 0 <= self.chunk_overlap_chars < self.chunk_max_chars:
            raise ValueError("chunk_overlap_chars must be >= 0 and < chunk_max_chars")
        if self.default_top_k <= 0:
            raise ValueError("default_top_k must be positive")
        if self.max_answer_sentences <= 0:
            raise ValueError("max_answer_sentences must be positive")
        for name in ("min_retrieval_score", "min_evidence_score"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be within [0, 1]")


class RagPipeline:
    """Citation-verified retrieval-augmented answering over ingested docs."""

    def __init__(
        self,
        *,
        embedder: Embedder | None = None,
        generator: AnswerGenerator | None = None,
        verifier: ClaimVerifier | None = None,
        config: PipelineConfig | None = None,
    ) -> None:
        self.config = config or PipelineConfig()
        if self.config.unsupported_policy not in ("drop", "flag"):
            raise ValueError("unsupported_policy must be 'drop' or 'flag'")
        self._embedder = embedder or TfidfEmbedder()
        self._generator = generator or ExtractiveAnswerComposer()
        self._verifier = verifier or LexicalClaimVerifier()
        self._index = VectorIndex(self._embedder)
        self._documents: dict[str, Document] = {}
        self._chunks_by_document: dict[str, list[Chunk]] = {}
        self._chunks_by_id: dict[str, Chunk] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ #
    # Ingestion
    # ------------------------------------------------------------------ #
    def ingest(self, documents: list[Document]) -> IngestReport:
        """Ingest documents, replacing any with the same id.

        Re-ingesting an id replaces its chunks, so callers can update a
        document without a separate delete operation. If one batch carries
        the same id more than once, the last version wins and the report
        describes only that final state: counts and chunk ids never include
        a superseded version from earlier in the same batch.
        """
        # Last version of each id wins, keeping first-seen order so the
        # report order stays stable for callers diffing chunk ids.
        unique: dict[str, Document] = {}
        for document in documents:
            unique[document.id] = document
        report = IngestReport()
        with self._lock:
            for document in unique.values():
                if document.id in self._documents:
                    report.documents_replaced += 1
                chunks = chunk_document(
                    document,
                    max_chars=self.config.chunk_max_chars,
                    overlap_chars=self.config.chunk_overlap_chars,
                )
                self._documents[document.id] = document
                self._chunks_by_document[document.id] = chunks
                report.documents_ingested += 1
                report.chunks_created += len(chunks)
                report.chunk_ids.extend(chunk.id for chunk in chunks)
            self._rebuild_index()
        return report

    def _rebuild_index(self) -> None:
        all_chunks = [
            chunk
            for document_id in sorted(self._chunks_by_document)
            for chunk in self._chunks_by_document[document_id]
        ]
        self._chunks_by_id = {chunk.id: chunk for chunk in all_chunks}
        self._index.rebuild(all_chunks)

    # ------------------------------------------------------------------ #
    # Inspection
    # ------------------------------------------------------------------ #
    @property
    def document_count(self) -> int:
        return len(self._documents)

    @property
    def chunk_count(self) -> int:
        return len(self._chunks_by_id)

    @property
    def embedder_name(self) -> str:
        return self._index.embedder_name

    def list_documents(self) -> list[dict]:
        with self._lock:
            return [
                {
                    "id": document.id,
                    "title": document.title,
                    "chunks": len(self._chunks_by_document.get(document.id, [])),
                }
                for document in (self._documents[key] for key in sorted(self._documents))
            ]

    def chunks_for_document(self, document_id: str) -> list[Chunk] | None:
        """Chunks of one document, or None if the id is unknown."""
        with self._lock:
            chunks = self._chunks_by_document.get(document_id)
            return list(chunks) if chunks is not None else None

    # ------------------------------------------------------------------ #
    # Querying
    # ------------------------------------------------------------------ #
    def query(
        self,
        question: str,
        *,
        top_k: int | None = None,
        max_sentences: int | None = None,
    ) -> QueryResult:
        if not question.strip():
            raise ValueError("question must not be empty")
        # Explicit limits must be honoured or rejected, never silently
        # replaced by defaults: top_k=0 previously fell back to the
        # default depth, so a caller asking for no retrieval got answers.
        if top_k is not None and top_k <= 0:
            raise ValueError("top_k must be positive")
        if max_sentences is not None and max_sentences <= 0:
            raise ValueError("max_sentences must be positive")
        top_k = self.config.default_top_k if top_k is None else top_k
        max_sentences = (
            self.config.max_answer_sentences if max_sentences is None else max_sentences
        )

        with self._lock:
            retrieved = self._index.search(question, top_k=top_k)
            chunks_by_id = dict(self._chunks_by_id)

        retrieved_tuple = tuple(retrieved)
        if not retrieved or retrieved[0].score < self.config.min_retrieval_score:
            return QueryResult(
                question=question,
                answer="",
                abstained=True,
                abstention_reason="insufficient_retrieval_evidence",
                claims=(),
                retrieved=retrieved_tuple,
                evidence_score=0.0,
            )

        sentences = self._generator.generate(question, retrieved, max_sentences)
        if not sentences:
            return QueryResult(
                question=question,
                answer="",
                abstained=True,
                abstention_reason="no_supporting_sentence",
                claims=(),
                retrieved=retrieved_tuple,
                evidence_score=0.0,
            )

        claims: list[Claim] = []
        for sentence in sentences:
            evidence = [
                chunks_by_id[chunk_id]
                for chunk_id in sentence.chunk_ids
                if chunk_id in chunks_by_id
            ]
            verification = self._verifier.verify(sentence.text, evidence)
            claims.append(
                Claim(
                    text=sentence.text,
                    citations=sentence.chunk_ids,
                    verification=verification,
                )
            )

        if self.config.unsupported_policy == "drop":
            kept = [claim for claim in claims if claim.verification.supported]
        else:  # "flag": keep everything, verification.supported carries the flag
            kept = list(claims)

        if not kept:
            return QueryResult(
                question=question,
                answer="",
                abstained=True,
                abstention_reason="all_claims_unsupported",
                claims=tuple(claims),
                retrieved=retrieved_tuple,
                evidence_score=0.0,
            )

        evidence_score = sum(c.verification.score for c in kept) / len(kept)
        if evidence_score < self.config.min_evidence_score:
            return QueryResult(
                question=question,
                answer="",
                abstained=True,
                abstention_reason="low_verification_score",
                claims=tuple(claims),
                retrieved=retrieved_tuple,
                evidence_score=evidence_score,
            )

        return QueryResult(
            question=question,
            answer=" ".join(claim.text for claim in kept),
            abstained=False,
            abstention_reason=None,
            claims=tuple(kept),
            retrieved=retrieved_tuple,
            evidence_score=evidence_score,
        )
