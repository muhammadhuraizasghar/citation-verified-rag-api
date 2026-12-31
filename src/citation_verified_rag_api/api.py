"""FastAPI application.

Run with::

    uvicorn citation_verified_rag_api.api:app --reload

The module-level ``app`` is seeded with the sample corpus so the API answers
questions immediately; ``create_app(seed_sample=False)`` starts empty.
Importing this module requires FastAPI — the core package does not.
"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from .corpus import load_sample_corpus
from .pipeline import RagPipeline
from .types import Document


def _non_blank(value: str) -> str:
    # min_length=1 lets "   " through, and the pipeline then raises
    # ValueError, which FastAPI surfaces as a 500. Reject blank strings
    # at the boundary so clients get a 422 naming the field instead.
    stripped = value.strip()
    if not stripped:
        raise ValueError("must not be blank")
    return stripped


class DocumentIn(BaseModel):
    id: str = Field(min_length=1, examples=["tarbela-dam"])
    title: str = Field(min_length=1, examples=["Tarbela Dam"])
    text: str = Field(min_length=1)

    _check_id = field_validator("id", "title")(_non_blank)
    # text keeps its internal/edge whitespace (chunk offsets index into
    # it), so only reject it when nothing but whitespace was sent.
    _check_text = field_validator("text")(
        lambda value: value if value.strip() else _non_blank(value)
    )


class IngestRequest(BaseModel):
    documents: list[DocumentIn] = Field(min_length=1)


class IngestResponse(BaseModel):
    documents_ingested: int
    documents_replaced: int
    chunks_created: int
    chunk_ids: list[str]


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, examples=["When was Tarbela Dam completed?"])
    top_k: int | None = Field(default=None, ge=1, le=50)
    max_sentences: int | None = Field(default=None, ge=1, le=10)

    _check_question = field_validator("question")(_non_blank)


class VerificationOut(BaseModel):
    score: float
    supported: bool
    coverage: float
    missing_terms: list[str]
    missing_numbers: list[str]
    missing_entities: list[str]
    negation_mismatch: bool
    best_evidence_sentence: str | None
    reasons: list[str]


class ClaimOut(BaseModel):
    text: str
    citations: list[str]
    verification: VerificationOut


class RetrievedOut(BaseModel):
    chunk_id: str
    document_id: str
    title: str
    score: float


class QueryResponse(BaseModel):
    question: str
    answer: str
    abstained: bool
    abstention_reason: str | None
    evidence_score: float
    claims: list[ClaimOut]
    retrieved: list[RetrievedOut]


class HealthResponse(BaseModel):
    status: str
    documents: int
    chunks: int
    embedder: str


class DocumentSummary(BaseModel):
    id: str
    title: str
    chunks: int


class ChunkOut(BaseModel):
    id: str
    document_id: str
    title: str
    text: str
    start_offset: int
    end_offset: int
    index: int


def create_app(
    pipeline: RagPipeline | None = None, *, seed_sample: bool = True
) -> FastAPI:
    """Build the FastAPI app around a pipeline (created if not supplied)."""
    if pipeline is None:
        pipeline = RagPipeline()
        if seed_sample:
            pipeline.ingest(load_sample_corpus())

    app = FastAPI(
        title="Citation-Verified RAG API",
        description=(
            "Retrieval-augmented answering where every answer claim is "
            "verified against its cited source chunks, and the system "
            "abstains when evidence is insufficient."
        ),
        version="0.1.0",
    )
    app.state.pipeline = pipeline

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            documents=pipeline.document_count,
            chunks=pipeline.chunk_count,
            embedder=pipeline.embedder_name,
        )

    @app.post("/documents", response_model=IngestResponse)
    def ingest(request: IngestRequest) -> IngestResponse:
        """Ingest documents; re-using an id replaces that document."""
        report = pipeline.ingest(
            [
                Document(id=doc.id, title=doc.title, text=doc.text)
                for doc in request.documents
            ]
        )
        return IngestResponse(
            documents_ingested=report.documents_ingested,
            documents_replaced=report.documents_replaced,
            chunks_created=report.chunks_created,
            chunk_ids=report.chunk_ids,
        )

    @app.get("/documents", response_model=list[DocumentSummary])
    def list_documents() -> list[DocumentSummary]:
        return [DocumentSummary(**item) for item in pipeline.list_documents()]

    @app.get("/documents/{document_id}/chunks", response_model=list[ChunkOut])
    def document_chunks(document_id: str) -> list[ChunkOut]:
        chunks = pipeline.chunks_for_document(document_id)
        if chunks is None:
            raise HTTPException(status_code=404, detail=f"unknown document: {document_id}")
        return [
            ChunkOut(
                id=chunk.id,
                document_id=chunk.document_id,
                title=chunk.title,
                text=chunk.text,
                start_offset=chunk.start_offset,
                end_offset=chunk.end_offset,
                index=chunk.index,
            )
            for chunk in chunks
        ]

    @app.post("/query", response_model=QueryResponse)
    def query(request: QueryRequest) -> QueryResponse:
        """Answer a question with verified claims and citations, or abstain."""
        result = pipeline.query(
            request.question,
            top_k=request.top_k,
            max_sentences=request.max_sentences,
        )
        return QueryResponse(**result.to_dict())

    return app


app = create_app()
