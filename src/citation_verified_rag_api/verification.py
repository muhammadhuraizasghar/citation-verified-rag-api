"""Claim verification against cited evidence.

The default verifier is lexical, not a learned NLI model. For each claim it
checks, against the union of its cited chunks:

1. **Content-word coverage** — fraction of the claim's stemmed content words
   that appear in the evidence. This is the main score component.
2. **Number exact-match** — every number in the claim must appear verbatim
   (after comma normalisation) in the evidence. A mismatch is treated as a
   hard failure because wrong numbers are the most damaging RAG error and
   the easiest to check exactly.
3. **Entity presence** — capitalised phrases / acronyms in the claim should
   appear in the evidence; missing entities subtract from the score.
4. **Negation parity** — if the claim is negated but its best-matching
   evidence sentence is not (or vice versa), the score is penalised.

The :class:`ClaimVerifier` protocol is the seam where a real NLI /
entailment model can be plugged in; see docs/design.md for the scoring
formula and known failure modes of the lexical approach.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from .text import (
    content_word_set,
    extract_entities,
    extract_numbers,
    has_negation,
    split_sentences,
)
from .types import Chunk, VerificationResult

# A claim whose numbers disagree with the evidence can never score above
# this cap, so it is always classified unsupported at default thresholds.
NUMBER_MISMATCH_CAP = 0.2
ENTITY_PENALTY_PER_MISSING = 0.15
MAX_ENTITY_PENALTY = 0.45
# A negation flip against the best evidence sentence is a contradiction,
# not a minor wording difference, so it caps the score like a number
# mismatch does (slightly higher, because negation detection is noisier).
NEGATION_MISMATCH_CAP = 0.4


@runtime_checkable
class ClaimVerifier(Protocol):
    """Interface for claim-vs-evidence verifiers (lexical or NLI-backed)."""

    def verify(self, claim_text: str, evidence: list[Chunk]) -> VerificationResult:
        """Score how well ``evidence`` supports ``claim_text``."""
        ...


class LexicalClaimVerifier:
    """Deterministic lexical verifier described in the module docstring."""

    def __init__(self, support_threshold: float = 0.6) -> None:
        if not 0.0 <= support_threshold <= 1.0:
            raise ValueError("support_threshold must be within [0, 1]")
        self.support_threshold = support_threshold

    def verify(self, claim_text: str, evidence: list[Chunk]) -> VerificationResult:
        reasons: list[str] = []
        if not evidence:
            return VerificationResult(
                score=0.0,
                supported=False,
                coverage=0.0,
                reasons=("no cited evidence",),
            )

        evidence_text = "\n".join(chunk.text for chunk in evidence)
        claim_terms = content_word_set(claim_text)
        evidence_terms = content_word_set(evidence_text)
        if claim_terms:
            covered = claim_terms & evidence_terms
            coverage = len(covered) / len(claim_terms)
            missing_terms = tuple(sorted(claim_terms - evidence_terms))
        else:
            coverage = 0.0
            missing_terms = ()
            reasons.append("claim has no content words")

        score = coverage

        # --- number exact-match (hard check) ---
        evidence_numbers = set(extract_numbers(evidence_text))
        # dict.fromkeys de-duplicates while keeping claim order: a
        # number repeated in the claim is one missing fact, and listing
        # it twice makes reasons and API responses noisy.
        missing_numbers = tuple(
            dict.fromkeys(
                number
                for number in extract_numbers(claim_text)
                if number not in evidence_numbers
            )
        )
        if missing_numbers:
            score = min(score, NUMBER_MISMATCH_CAP)
            reasons.append(
                f"numbers not found in evidence: {', '.join(missing_numbers)}"
            )

        # --- entity presence (soft penalty) ---
        evidence_lower = evidence_text.lower()
        missing_entities = tuple(
            dict.fromkeys(
                entity
                for entity in extract_entities(claim_text)
                if entity.lower() not in evidence_lower
            )
        )
        if missing_entities:
            penalty = min(
                MAX_ENTITY_PENALTY,
                ENTITY_PENALTY_PER_MISSING * len(missing_entities),
            )
            score -= penalty
            reasons.append(
                f"entities not found in evidence: {', '.join(missing_entities)}"
            )

        # --- negation parity vs best-matching evidence sentence ---
        best_sentence, best_overlap = self._best_evidence_sentence(
            claim_terms, evidence
        )
        negation_mismatch = False
        if best_sentence is not None and best_overlap > 0:
            if has_negation(claim_text) != has_negation(best_sentence):
                negation_mismatch = True
                score = min(score, NEGATION_MISMATCH_CAP)
                reasons.append("negation differs from best evidence sentence")

        score = max(0.0, min(1.0, score))
        supported = score >= self.support_threshold and not missing_numbers
        if not supported and not reasons:
            reasons.append(
                f"coverage {coverage:.2f} below support threshold "
                f"{self.support_threshold:.2f}"
            )
        return VerificationResult(
            score=score,
            supported=supported,
            coverage=coverage,
            missing_terms=missing_terms,
            missing_numbers=missing_numbers,
            missing_entities=missing_entities,
            negation_mismatch=negation_mismatch,
            best_evidence_sentence=best_sentence,
            reasons=tuple(reasons),
        )

    @staticmethod
    def _best_evidence_sentence(
        claim_terms: set[str], evidence: list[Chunk]
    ) -> tuple[str | None, float]:
        """Evidence sentence sharing the most content words with the claim."""
        best_sentence: str | None = None
        best_overlap = 0.0
        for chunk in evidence:
            for span in split_sentences(chunk.text):
                sentence_terms = content_word_set(span.text)
                if not claim_terms or not sentence_terms:
                    continue
                overlap = len(claim_terms & sentence_terms) / len(claim_terms)
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_sentence = span.text
        return best_sentence, best_overlap
