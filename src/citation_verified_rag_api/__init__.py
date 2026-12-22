"""Citation-verified retrieval-augmented generation.

Every answer sentence is treated as a claim, verified against the source
chunks it cites, and dropped or flagged when unsupported. When the evidence
is too weak overall, the system abstains with an explicit reason instead of
guessing.

The core exported here has no third-party dependencies. The HTTP API lives
in :mod:`citation_verified_rag_api.api` and requires FastAPI.
"""

from .answering import AnswerGenerator, ExtractiveAnswerComposer
from .chunking import chunk_document
from .corpus import load_corpus_json, load_sample_corpus
from .embeddings import Embedder, HashingEmbedder, TfidfEmbedder
from .evaluation import EVAL_CASES, EvalReport, run_evaluation
from .pipeline import PipelineConfig, RagPipeline
from .types import (
    Chunk,
    Claim,
    Document,
    GeneratedSentence,
    QueryResult,
    ScoredChunk,
    VerificationResult,
)
from .verification import ClaimVerifier, LexicalClaimVerifier

__version__ = "0.1.0"

__all__ = [
    "AnswerGenerator",
    "Chunk",
    "Claim",
    "ClaimVerifier",
    "Document",
    "EVAL_CASES",
    "Embedder",
    "EvalReport",
    "ExtractiveAnswerComposer",
    "GeneratedSentence",
    "HashingEmbedder",
    "LexicalClaimVerifier",
    "PipelineConfig",
    "QueryResult",
    "RagPipeline",
    "ScoredChunk",
    "TfidfEmbedder",
    "VerificationResult",
    "__version__",
    "chunk_document",
    "load_corpus_json",
    "load_sample_corpus",
    "run_evaluation",
]
