"""Answer generation.

The pipeline depends on the :class:`AnswerGenerator` protocol. The shipped
baseline, :class:`ExtractiveAnswerComposer`, selects the retrieved sentences
that best cover the question's content words and cites the chunk each
sentence came from. It cannot hallucinate wording, which makes it a safe
default and a useful control when evaluating a real LLM generator: swap in
an LLM-backed generator that returns the same ``GeneratedSentence`` shape
(with chunk-id citations) and the verification/abstention layer works
unchanged — that is where it earns its keep, because LLM sentences are
paraphrases that may drift from the evidence.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from .text import content_word_set, split_sentences
from .types import GeneratedSentence, ScoredChunk


@runtime_checkable
class AnswerGenerator(Protocol):
    """Interface for answer generators (extractive or LLM-backed)."""

    def generate(
        self, question: str, retrieved: list[ScoredChunk], max_sentences: int
    ) -> list[GeneratedSentence]:
        """Produce answer sentences, each citing the chunks it relies on."""
        ...


class ExtractiveAnswerComposer:
    """Selects supporting sentences verbatim from retrieved chunks.

    A sentence is eligible only if it covers at least
    ``min_question_coverage`` of the question's content words (and at least
    ``min_matched_terms`` of them). This gate is what stops the system from
    answering near-miss questions — e.g. asking for a dam's height when the
    corpus only mentions the dam's river and completion year: the retrieved
    chunk is topically close, but no sentence covers "height", so nothing is
    selected and the pipeline abstains.

    Ranking blends question coverage (primary) with the chunk's retrieval
    score (tie-breaker/context quality). Near-duplicate sentences (common
    when chunks overlap) are de-duplicated by content-word Jaccard, and each
    additional sentence must cover at least one question term not already
    covered by a selected sentence (a greedy set-cover rule). Without that
    rule, "When was Tarbela Dam completed?" also pulls in Mangla's completion
    sentence, because it matches "dam" and "completed" — topically related,
    but it answers a different question and pollutes the citations.
    """

    def __init__(
        self,
        min_question_coverage: float = 0.6,
        min_matched_terms: int = 2,
        duplicate_jaccard: float = 0.8,
    ) -> None:
        if not 0.0 <= min_question_coverage <= 1.0:
            raise ValueError("min_question_coverage must be within [0, 1]")
        # A negative floor silently disables the matched-terms gate, and
        # a duplicate_jaccard above 1 (or NaN) silently disables
        # de-duplication, so overlapping chunks repeat the same sentence.
        if min_matched_terms < 0:
            raise ValueError("min_matched_terms must be >= 0")
        if not 0.0 <= duplicate_jaccard <= 1.0:
            raise ValueError("duplicate_jaccard must be within [0, 1]")
        self.min_question_coverage = min_question_coverage
        self.min_matched_terms = min_matched_terms
        self.duplicate_jaccard = duplicate_jaccard

    def generate(
        self, question: str, retrieved: list[ScoredChunk], max_sentences: int = 3
    ) -> list[GeneratedSentence]:
        question_terms = content_word_set(question)
        if not question_terms or max_sentences <= 0:
            return []

        candidates: list[tuple[float, float, int, str, str, set[str], set[str]]] = []
        for rank, item in enumerate(retrieved):
            for span in split_sentences(item.chunk.text):
                sentence_terms = content_word_set(span.text)
                matched = question_terms & sentence_terms
                coverage = len(matched) / len(question_terms)
                if coverage < self.min_question_coverage:
                    continue
                if len(matched) < min(self.min_matched_terms, len(question_terms)):
                    continue
                rank_score = 0.75 * coverage + 0.25 * max(0.0, item.score)
                candidates.append(
                    (
                        rank_score,
                        coverage,
                        rank,
                        span.text,
                        item.chunk.id,
                        sentence_terms,
                        matched,
                    )
                )

        candidates.sort(key=lambda c: (-c[0], c[2], c[3]))
        selected: list[GeneratedSentence] = []
        selected_terms: list[set[str]] = []
        covered_question_terms: set[str] = set()
        for _rank_score, coverage, _rank, text, chunk_id, terms, matched in candidates:
            if any(
                _jaccard(terms, chosen) >= self.duplicate_jaccard
                for chosen in selected_terms
            ):
                continue
            if selected and not (matched - covered_question_terms):
                continue  # adds no new question coverage; likely off-target
            selected.append(
                GeneratedSentence(text=text, chunk_ids=(chunk_id,), relevance=coverage)
            )
            selected_terms.append(terms)
            covered_question_terms |= matched
            if len(selected) >= max_sentences:
                break
        return selected


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    union = a | b
    return len(a & b) / len(union) if union else 0.0
