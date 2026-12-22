"""Labeled evaluation harness.

The dataset labels each question as answerable or unanswerable from the
sample corpus, with gold supporting document ids for answerable questions.
Unanswerable questions are deliberately adversarial: most are near-misses
that share vocabulary with a real document (asking for a dam's height or
turbine count when the corpus only gives its river and completion year), so
a system that always answers will score badly on abstention.

Metrics
-------
- ``retrieval_recall_at_k``: fraction of answerable questions where at
  least one gold document appears in the retrieved top-k.
- ``citation_precision``: citations pointing at a gold document / all
  citations in returned answers. Citations in answers to unanswerable
  questions count as incorrect.
- ``claim_support_rate`` (faithfulness): supported claims / all claims in
  returned answers, as judged by the pipeline's own verifier. With the
  extractive baseline this is expected to be at or near 1.0 because claims
  are verbatim source sentences; it becomes informative when an LLM
  generator is plugged in. The verifier itself is unit-tested separately
  against paraphrased, contradicted and number-mismatched claims.
- ``abstention_accuracy``: fraction of all questions where the
  abstain/answer decision matches the label.
- ``correct_abstention_rate``: unanswerable questions abstained on /
  unanswerable questions.
- ``incorrect_abstention_rate``: answerable questions abstained on /
  answerable questions (lower is better).
"""

from __future__ import annotations

from dataclasses import dataclass

from .corpus import load_sample_corpus
from .pipeline import RagPipeline


@dataclass(frozen=True)
class EvalCase:
    question: str
    answerable: bool
    gold_document_ids: tuple[str, ...] = ()
    category: str = "answerable"  # answerable | near_miss | absent_topic


EVAL_CASES: tuple[EvalCase, ...] = (
    # --- answerable from the sample corpus ---
    EvalCase("Where does the Indus River originate and where does it flow into the sea?",
             True, ("indus-river",)),
    EvalCase("How long is the Indus River in kilometres?", True, ("indus-river",)),
    EvalCase("Which rivers are the main eastern tributaries of the Indus?",
             True, ("indus-river",)),
    EvalCase("When was Tarbela Dam completed?", True, ("tarbela-dam",)),
    EvalCase("On which river is Mangla Dam built?", True, ("mangla-dam",)),
    EvalCase("In what year was Mangla Dam completed and which project was it part of?",
             True, ("mangla-dam",)),
    EvalCase("Which crops are major irrigated crops in Pakistan?",
             True, ("irrigation-pakistan",)),
    EvalCase("Where are waterlogging and soil salinity persistent problems?",
             True, ("irrigation-pakistan",)),
    EvalCase("What did the 2010 floods damage in Pakistan?", True, ("floods-pakistan",)),
    EvalCase("What does excessive groundwater pumping do to the water table?",
             True, ("groundwater",)),
    EvalCase("What has sedimentation done to the Tarbela reservoir storage capacity?",
             True, ("tarbela-dam",)),
    EvalCase("How do early warning systems reduce flood losses?",
             True, ("floods-pakistan",)),
    EvalCase("What does citation verification check each claim against?",
             True, ("rag-verification",)),
    EvalCase("What do faithfulness metrics measure in RAG answers?",
             True, ("rag-verification",)),
    EvalCase("What does task success rate measure for an AI agent?",
             True, ("agent-evaluation",)),
    EvalCase("Why do held-out tasks give a more honest estimate of generalisation?",
             True, ("agent-evaluation",)),
    EvalCase("What is cosine similarity used for with embedding vectors?",
             True, ("embeddings-retrieval",)),
    EvalCase("How does TF-IDF weight rare terms compared with common terms?",
             True, ("embeddings-retrieval",)),
    # --- unanswerable: near-miss questions about real documents ---
    EvalCase("What is the height of Tarbela Dam in metres?",
             False, (), "near_miss"),
    EvalCase("How many turbines does Mangla Dam have?", False, (), "near_miss"),
    EvalCase("Which construction company built the Tarbela Dam?",
             False, (), "near_miss"),
    EvalCase("What percentage of Pakistan's electricity comes from Tarbela?",
             False, (), "near_miss"),
    EvalCase("What is the population of Karachi?", False, (), "near_miss"),
    EvalCase("When will the next major flood occur in Pakistan?",
             False, (), "near_miss"),
    # --- unanswerable: topics absent from the corpus ---
    EvalCase("What is the capital city of Pakistan?", False, (), "absent_topic"),
    EvalCase("How much rainfall does Multan receive each year?",
             False, (), "absent_topic"),
    EvalCase("Which LLM model gives the best faithfulness scores?",
             False, (), "absent_topic"),
)


@dataclass(frozen=True)
class CaseOutcome:
    """Per-case result; aggregate metrics are computed from these."""

    case: EvalCase
    abstained: bool
    abstention_reason: str | None
    retrieved_document_ids: tuple[str, ...]
    citation_document_ids: tuple[str, ...]
    claims_total: int
    claims_supported: int


@dataclass(frozen=True)
class EvalReport:
    top_k: int
    outcomes: tuple[CaseOutcome, ...]
    metrics: dict[str, float]

    def to_dict(self) -> dict:
        return {
            "top_k": self.top_k,
            "cases": len(self.outcomes),
            "metrics": {key: round(value, 4) for key, value in self.metrics.items()},
            "outcomes": [
                {
                    "question": outcome.case.question,
                    "category": outcome.case.category,
                    "answerable": outcome.case.answerable,
                    "abstained": outcome.abstained,
                    "abstention_reason": outcome.abstention_reason,
                    "gold_document_ids": list(outcome.case.gold_document_ids),
                    "retrieved_document_ids": list(outcome.retrieved_document_ids),
                    "citation_document_ids": list(outcome.citation_document_ids),
                    "claims_total": outcome.claims_total,
                    "claims_supported": outcome.claims_supported,
                }
                for outcome in self.outcomes
            ],
        }

    def format_table(self) -> str:
        answerable = sum(1 for o in self.outcomes if o.case.answerable)
        unanswerable = len(self.outcomes) - answerable
        lines = [
            f"Evaluation over {len(self.outcomes)} labeled questions "
            f"({answerable} answerable, {unanswerable} unanswerable), "
            f"top_k={self.top_k}",
            "",
            f"{'metric':<34} {'value':>8}",
            "-" * 44,
        ]
        for name, value in self.metrics.items():
            lines.append(f"{name:<34} {value:>8.4f}")
        failures = [
            o for o in self.outcomes if o.abstained == o.case.answerable
        ]
        if failures:
            lines += ["", "Abstention decision errors:"]
            for outcome in failures:
                kind = (
                    "incorrectly abstained"
                    if outcome.abstained
                    else "answered but should have abstained"
                )
                lines.append(f"  - [{kind}] {outcome.case.question}")
        return "\n".join(lines)


def aggregate_metrics(outcomes: list[CaseOutcome] | tuple[CaseOutcome, ...]) -> dict[str, float]:
    """Pure metric computation over case outcomes (unit-tested directly)."""
    answerable = [o for o in outcomes if o.case.answerable]
    unanswerable = [o for o in outcomes if not o.case.answerable]

    def ratio(numerator: int, denominator: int) -> float:
        return numerator / denominator if denominator else 0.0

    recall_hits = sum(
        1
        for o in answerable
        if set(o.case.gold_document_ids) & set(o.retrieved_document_ids)
    )
    citations_total = sum(len(o.citation_document_ids) for o in outcomes if not o.abstained)
    citations_correct = sum(
        1
        for o in outcomes
        if not o.abstained
        for doc_id in o.citation_document_ids
        if doc_id in o.case.gold_document_ids
    )
    claims_total = sum(o.claims_total for o in outcomes if not o.abstained)
    claims_supported = sum(o.claims_supported for o in outcomes if not o.abstained)
    correct_decisions = sum(1 for o in outcomes if o.abstained != o.case.answerable)

    return {
        "retrieval_recall_at_k": ratio(recall_hits, len(answerable)),
        "citation_precision": ratio(citations_correct, citations_total),
        "claim_support_rate": ratio(claims_supported, claims_total),
        "abstention_accuracy": ratio(correct_decisions, len(outcomes)),
        "correct_abstention_rate": ratio(
            sum(1 for o in unanswerable if o.abstained), len(unanswerable)
        ),
        "incorrect_abstention_rate": ratio(
            sum(1 for o in answerable if o.abstained), len(answerable)
        ),
        "answer_rate_on_answerable": ratio(
            sum(1 for o in answerable if not o.abstained), len(answerable)
        ),
    }


def run_evaluation(
    pipeline: RagPipeline | None = None,
    cases: tuple[EvalCase, ...] = EVAL_CASES,
    top_k: int = 5,
) -> EvalReport:
    """Run the labeled set against a pipeline (sample corpus by default)."""
    if pipeline is None:
        pipeline = RagPipeline()
        pipeline.ingest(load_sample_corpus())

    outcomes: list[CaseOutcome] = []
    for case in cases:
        result = pipeline.query(case.question, top_k=top_k)
        chunk_to_document = {
            item.chunk.id: item.chunk.document_id for item in result.retrieved
        }
        citation_documents = tuple(
            chunk_to_document.get(citation, citation.split("::")[0])
            for claim in result.claims
            for citation in claim.citations
        )
        outcomes.append(
            CaseOutcome(
                case=case,
                abstained=result.abstained,
                abstention_reason=result.abstention_reason,
                retrieved_document_ids=tuple(
                    item.chunk.document_id for item in result.retrieved
                ),
                citation_document_ids=citation_documents if not result.abstained else (),
                claims_total=0 if result.abstained else len(result.claims),
                claims_supported=(
                    0
                    if result.abstained
                    else sum(1 for c in result.claims if c.verification.supported)
                ),
            )
        )
    return EvalReport(
        top_k=top_k, outcomes=tuple(outcomes), metrics=aggregate_metrics(outcomes)
    )
