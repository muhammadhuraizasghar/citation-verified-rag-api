"""Embedding adapters.

The pipeline depends only on the :class:`Embedder` protocol, so a hosted
embedding model (OpenAI, Cohere, a local sentence-transformer, ...) can be
plugged in by implementing two methods. Two deterministic, dependency-free
baselines ship with the project so it runs end to end with no API keys:

- :class:`TfidfEmbedder` — classic TF-IDF over the ingested corpus. Strong
  lexical baseline; the default.
- :class:`HashingEmbedder` — signed feature hashing into a fixed-dimension
  space. No fitting required, useful when the corpus changes constantly.

Both return L2-normalised vectors, so cosine similarity is a dot product.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from typing import Protocol, runtime_checkable

from .text import content_words


@runtime_checkable
class Embedder(Protocol):
    """Interface every embedding backend must implement."""

    @property
    def name(self) -> str:
        """Short identifier reported by /health and evaluation output."""
        ...

    def fit(self, texts: list[str]) -> None:
        """Learn corpus statistics (vocabulary, IDF). May be a no-op."""
        ...

    def embed(self, text: str) -> list[float]:
        """Embed one text as an L2-normalised vector."""
        ...


def _normalise(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0.0:
        return vector
    return [value / norm for value in vector]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Cosine similarity; inputs are expected to be L2-normalised."""
    if len(a) != len(b):
        raise ValueError("vectors must have the same dimension")
    return sum(x * y for x, y in zip(a, b))


class TfidfEmbedder:
    """TF-IDF with sublinear term frequency and smoothed IDF.

    Vocabulary is sorted, so fitting the same corpus always produces the
    same vectors (determinism is covered by tests). Terms unseen during
    ``fit`` are ignored at embed time — a known limitation discussed in
    docs/design.md.
    """

    def __init__(self) -> None:
        self._vocabulary: dict[str, int] = {}
        self._idf: list[float] = []

    @property
    def name(self) -> str:
        return "tfidf"

    @property
    def dimension(self) -> int:
        return len(self._vocabulary)

    def fit(self, texts: list[str]) -> None:
        document_frequency: Counter[str] = Counter()
        for text in texts:
            document_frequency.update(set(content_words(text)))
        terms = sorted(document_frequency)
        self._vocabulary = {term: index for index, term in enumerate(terms)}
        total = len(texts)
        # Smoothed IDF: log((1 + N) / (1 + df)) + 1 keeps every weight > 0.
        self._idf = [
            math.log((1 + total) / (1 + document_frequency[term])) + 1.0
            for term in terms
        ]

    def embed(self, text: str) -> list[float]:
        vector = [0.0] * len(self._vocabulary)
        counts = Counter(
            term for term in content_words(text) if term in self._vocabulary
        )
        for term, count in counts.items():
            index = self._vocabulary[term]
            vector[index] = (1.0 + math.log(count)) * self._idf[index]
        return _normalise(vector)


class HashingEmbedder:
    """Signed feature hashing over content words and word bigrams.

    Uses SHA-256 (not Python's salted ``hash``) so embeddings are identical
    across processes and runs.
    """

    def __init__(self, dimension: int = 512) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        self._dimension = dimension

    @property
    def name(self) -> str:
        return f"hashing-{self._dimension}"

    @property
    def dimension(self) -> int:
        return self._dimension

    def fit(self, texts: list[str]) -> None:  # noqa: ARG002 - interface parity
        """Hashing needs no corpus statistics."""

    def embed(self, text: str) -> list[float]:
        vector = [0.0] * self._dimension
        words = content_words(text)
        features = words + [f"{a} {b}" for a, b in zip(words, words[1:])]
        for feature in features:
            digest = hashlib.sha256(feature.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "little") % self._dimension
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign
        return _normalise(vector)
