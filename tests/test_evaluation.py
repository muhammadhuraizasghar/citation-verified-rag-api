import json

from citation_verified_rag_api.cli import main
from citation_verified_rag_api.evaluation import (
    EVAL_CASES,
    CaseOutcome,
    EvalCase,
    aggregate_metrics,
    run_evaluation,
)


def outcome(case, abstained, retrieved=(), citations=(), claims=0, supported=0):
    return CaseOutcome(
        case=case,
        abstained=abstained,
        abstention_reason="x" if abstained else None,
        retrieved_document_ids=tuple(retrieved),
        citation_document_ids=tuple(citations),
        claims_total=claims,
        claims_supported=supported,
    )


def test_aggregate_metrics_math():
    answerable = EvalCase("q1", True, ("doc-a",))
    answerable2 = EvalCase("q2", True, ("doc-b",))
    unanswerable = EvalCase("q3", False, (), "near_miss")
    unanswerable2 = EvalCase("q4", False, (), "near_miss")
    outcomes = [
        # answered, gold retrieved, 2 citations (1 correct), 2 claims 1 supported
        outcome(answerable, False, retrieved=("doc-a", "doc-x"),
                citations=("doc-a", "doc-x"), claims=2, supported=1),
        # incorrectly abstained, gold not retrieved
        outcome(answerable2, True, retrieved=("doc-x",)),
        # correctly abstained
        outcome(unanswerable, True, retrieved=("doc-a",)),
        # answered but should have abstained; citation counts as incorrect
        outcome(unanswerable2, False, retrieved=("doc-a",),
                citations=("doc-a",), claims=1, supported=1),
    ]
    metrics = aggregate_metrics(outcomes)
    assert metrics["retrieval_recall_at_k"] == 0.5
    assert metrics["citation_precision"] == 1 / 3
    assert metrics["claim_support_rate"] == 2 / 3
    assert metrics["abstention_accuracy"] == 0.5
    assert metrics["correct_abstention_rate"] == 0.5
    assert metrics["incorrect_abstention_rate"] == 0.5
    assert metrics["answer_rate_on_answerable"] == 0.5


def test_dataset_integrity():
    answerable = [c for c in EVAL_CASES if c.answerable]
    unanswerable = [c for c in EVAL_CASES if not c.answerable]
    assert len(answerable) >= 15
    assert len(unanswerable) >= 8
    assert all(c.gold_document_ids for c in answerable)
    assert all(not c.gold_document_ids for c in unanswerable)
    assert {c.category for c in unanswerable} == {"near_miss", "absent_topic"}
    questions = [c.question for c in EVAL_CASES]
    assert len(set(questions)) == len(questions)


def test_end_to_end_evaluation_thresholds():
    report = run_evaluation()
    metrics = report.metrics
    assert metrics["retrieval_recall_at_k"] >= 0.9
    assert metrics["abstention_accuracy"] >= 0.85
    assert metrics["incorrect_abstention_rate"] == 0.0
    assert metrics["claim_support_rate"] >= 0.95
    assert metrics["citation_precision"] >= 0.8
    assert len(report.outcomes) == len(EVAL_CASES)


def test_cli_eval_table_and_json(capsys):
    assert main(["eval"]) == 0
    table = capsys.readouterr().out
    assert "abstention_accuracy" in table
    assert main(["eval", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["cases"] == len(EVAL_CASES)
    assert set(payload["metrics"]) >= {"citation_precision", "claim_support_rate"}


def test_cli_query(capsys):
    assert main(["query", "When was Mangla Dam completed?"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["abstained"] is False
    assert "1967" in payload["answer"]
