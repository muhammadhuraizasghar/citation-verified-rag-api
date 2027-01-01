"""In-memory vector index and top-k retrieval.

The index is intentionally simple: it re-fits the embedder and re-embeds all
chunks whenever documents change, and retrieval is an exact linear scan.
That is correct and fast enough for corpora up to tens of thousands of
chunks; docs/design.md describes how to swap in an ANN index (FAISS, pgvector,
...) behind the same interface for larger corpora.
"""

from __future__ import annotations

from .embeddings import Embedder, cosine_similarity
from .types import Chunk, ScoredChunk


class VectorIndex:
    """Exact cosine-similarity index over chunks."""

    def __init__(self, embedder: Embedder) -> None:
        self._embedder = embedder
        self._chunks: list[Chunk] = []
        self._vectors: list[list[float]] = []

    @property
    def embedder_name(self) -> str:
        return self._embedder.name

    def __len__(self) -> int:
        return len(self._chunks)

    def rebuild(self, chunks: list[Chunk]) -> None:
        """Replace the index contents, re-fitting the embedder.

        The new vectors are built before any state is swapped in: if the
        embedder fails partway (a hosted model timing out, say), the old
        index keeps serving instead of leaving new chunks paired with
        stale vectors from the previous corpus.
        """
        new_chunks = list(chunks)
        texts = [chunk.text for chunk in new_chunks]
        self._embedder.fit(texts)
        new_vectors = [self._embedder.embed(text) for text in texts]
        self._chunks = new_chunks
        self._vectors = new_vectors

    def search(self, query: str, top_k: int = 5) -> list[ScoredChunk]:
        """Return the ``top_k`` chunks most similar to ``query``.

        Results are sorted by descending score; ties break on chunk id so
        repeated searches over the same corpus are fully deterministic.
        Zero-score chunks are still returned (up to ``top_k``) so callers can
        inspect near-miss evidence; the pipeline decides whether the best
        score is high enough to answer at all.
        """
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if not self._chunks:
            return []
        query_vector = self._embedder.embed(query)
        scored = [
            ScoredChunk(chunk=chunk, score=cosine_similarity(query_vector, vector))
            for chunk, vector in zip(self._chunks, self._vectors)
        ]
        scored.sort(key=lambda item: (-item.score, item.chunk.id))
        return scored[:top_k]
