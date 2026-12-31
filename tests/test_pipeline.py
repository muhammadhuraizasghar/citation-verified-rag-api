import pytest

from citation_verified_rag_api import (
    HashingEmbedder,
    PipelineConfig,
    RagPipeline,
    load_sample_corpus,
)
from citation_verified_rag_api.types import Document, GeneratedSentence, ScoredChunk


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


def test_duplicate_id_in_one_batch_last_version_wins():
    pipe = RagPipeline()
    report = pipe.ingest(
        [
            Document(
                id="policy",
                title="Policy",
                text="The Zorblax scheme stores water for the northern canals.",
            ),
            Document(
                id="policy",
                title="Policy",
                text="The Qwixil scheme stores water for the southern canals.",
            ),
        ]
    )
    # The report describes the final state only: one document, and the
    # intra-batch overwrite is not counted as replacing a stored document.
    assert report.documents_ingested == 1
    assert report.documents_replaced == 0
    assert pipe.document_count == 1
    live_ids = [chunk.id for chunk in pipe.chunks_for_document("policy")]
    assert report.chunk_ids == live_ids
    assert report.chunks_created == len(live_ids)
    result = pipe.query("Which scheme stores water for the southern canals?")
    assert not result.abstained
    assert "Qwixil" in result.answer
    assert "Zorblax" not in result.answer


def test_duplicate_id_in_one_batch_leaves_no_stale_chunk_ids():
    pipe = RagPipeline(config=PipelineConfig(chunk_max_chars=120, chunk_overlap_chars=0))
    long_version = " ".join(
        f"Sentence {i} describes the Zorblax reservoir level in detail."
        for i in range(12)
    )
    report = pipe.ingest(
        [
            Document(id="levels", title="Levels", text=long_version),
            Document(
                id="levels",
                title="Levels",
                text="The Qwixil reservoir is the only level reported now.",
            ),
        ]
    )
    live_ids = [chunk.id for chunk in pipe.chunks_for_document("levels")]
    assert len(live_ids) == 1
    # No chunk id from the superseded long version survives in the report.
    assert report.chunk_ids == live_ids
    assert pipe.chunk_count == 1


@pytest.mark.parametrize("kwargs", [{"top_k": 0}, {"top_k": -1},
                                    {"max_sentences": 0}, {"max_sentences": -2}])
def test_query_rejects_non_positive_limits(pipeline, kwargs):
    # Explicit zero/negative limits used to fall back to the defaults
    # (top_k) or produce an answer anyway (max_sentences).
    with pytest.raises(ValueError):
        pipeline.query("When was Tarbela Dam completed?", **kwargs)


@pytest.mark.parametrize("kwargs", [
    {"chunk_max_chars": 0}, {"chunk_overlap_chars": 600},
    {"chunk_overlap_chars": -1}, {"default_top_k": 0},
    {"max_answer_sentences": 0}, {"min_retrieval_score": 1.5},
    {"min_evidence_score": -0.1},
])
def test_pipeline_config_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        PipelineConfig(**kwargs)
