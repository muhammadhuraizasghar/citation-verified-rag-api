import pytest

from citation_verified_rag_api import (
    HashingEmbedder,
    PipelineConfig,
    RagPipeline,
    load_sample_corpus,
)
from citation_verified_rag_api.types import GeneratedSentence, ScoredChunk


def test_answerable_question_returns_verified_cited_claims(pipeline):
    result = pipeline.query("When was Tarbela Dam completed?")
    assert not result.abstained
    assert "1976" in result.answer
    assert result.claims
    for claim in result.claims:
        assert claim.citations
        assert claim.verification.supported
    # No Mangla leakage: every citation is from the Tarbela document.
    assert all(c.startswith("tarbela-dam::") for claim in result.claims for c in claim.citations)
    assert result.evidence_score > 0.6


def test_near_miss_question_abstains(pipeline):
    result = pipeline.query("What is the height of Tarbela Dam in metres?")
    assert result.abstained
    assert result.answer == ""
    assert result.abstention_reason == "no_supporting_sentence"
    # Retrieval still found the topically-related chunk; abstention came
    # from the evidence check, not from empty retrieval.
    assert result.retrieved[0].chunk.document_id == "tarbela-dam"


def test_absent_topic_abstains(pipeline):
    result = pipeline.query("What is the capital city of Pakistan?")
    assert result.abstained
    assert result.abstention_reason in {
        "insufficient_retrieval_evidence",
        "no_supporting_sentence",
    }


def test_empty_corpus_abstains():
    result = RagPipeline().query("When was Tarbela Dam completed?")
    assert result.abstained
    assert result.abstention_reason == "insufficient_retrieval_evidence"


def test_empty_question_rejected(pipeline):
    with pytest.raises(ValueError):
        pipeline.query("   ")


class StubGenerator:
    """Simulates an LLM generator that mixes a supported and an invented claim."""

    def generate(self, question, retrieved: list[ScoredChunk], max_sentences: int):
        top = retrieved[0].chunk
        return [
            GeneratedSentence(
                text="Construction of the dam was completed in 1976.",
                chunk_ids=(top.id,),
            ),
            GeneratedSentence(
                text="The dam employs 40,000 engineers from Germany.",
                chunk_ids=(top.id,),
            ),
        ]


def test_unsupported_claim_dropped_by_default():
    pipe = RagPipeline(generator=StubGenerator())
    pipe.ingest(load_sample_corpus())
    result = pipe.query("When was Tarbela Dam completed?")
    assert not result.abstained
    assert "1976" in result.answer
    assert "Germany" not in result.answer
    assert len(result.claims) == 1


def test_unsupported_claim_flagged_under_flag_policy():
    pipe = RagPipeline(
        generator=StubGenerator(),
        config=PipelineConfig(unsupported_policy="flag", min_evidence_score=0.0),
    )
    pipe.ingest(load_sample_corpus())
    result = pipe.query("When was Tarbela Dam completed?")
    assert not result.abstained
    assert len(result.claims) == 2
    flags = [claim.verification.supported for claim in result.claims]
    assert flags == [True, False]


class HallucinatingGenerator:
    def generate(self, question, retrieved: list[ScoredChunk], max_sentences: int):
        return [
            GeneratedSentence(
                text="The dam was completed in 1985 by Martian engineers.",
                chunk_ids=(retrieved[0].chunk.id,),
            )
        ]


def test_all_claims_unsupported_abstains():
    pipe = RagPipeline(generator=HallucinatingGenerator())
    pipe.ingest(load_sample_corpus())
    result = pipe.query("When was Tarbela Dam completed?")
    assert result.abstained
    assert result.abstention_reason == "all_claims_unsupported"
    # The rejected claim is retained for transparency.
    assert len(result.claims) == 1
    assert result.claims[0].verification.missing_numbers == ("1985",)


def test_hashing_embedder_pipeline_answers():
    pipe = RagPipeline(embedder=HashingEmbedder(dimension=256))
    pipe.ingest(load_sample_corpus())
    result = pipe.query("On which river is Mangla Dam built?")
    assert not result.abstained
    assert "Jhelum" in result.answer


def test_query_is_deterministic(pipeline):
    first = pipeline.query("How do early warning systems reduce flood losses?")
    second = pipeline.query("How do early warning systems reduce flood losses?")
    assert first.to_dict() == second.to_dict()


def test_ingest_report_counts(pipeline):
    assert pipeline.document_count == len(load_sample_corpus())
    assert pipeline.chunk_count >= pipeline.document_count
    docs = pipeline.list_documents()
    assert {d["id"] for d in docs} == {d.id for d in load_sample_corpus()}
    assert pipeline.chunks_for_document("no-such-doc") is None
