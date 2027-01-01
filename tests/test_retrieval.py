import math

from citation_verified_rag_api import load_sample_corpus
from citation_verified_rag_api.chunking import chunk_document
from citation_verified_rag_api.embeddings import (
    HashingEmbedder,
    TfidfEmbedder,
    cosine_similarity,
)
from citation_verified_rag_api.retrieval import VectorIndex
from citation_verified_rag_api.types import Document


def build_index(embedder) -> VectorIndex:
    chunks = []
    for doc in load_sample_corpus():
        chunks.extend(chunk_document(doc))
    index = VectorIndex(embedder)
    index.rebuild(chunks)
    return index


def test_tfidf_ranks_relevant_document_first():
    index = build_index(TfidfEmbedder())
    results = index.search("When was Tarbela Dam completed?", top_k=3)
    assert results[0].chunk.document_id == "tarbela-dam"
    assert results[0].score > 0
    assert results[0].score >= results[1].score >= results[2].score


def test_tfidf_rare_terms_dominate():
    index = build_index(TfidfEmbedder())
    results = index.search("sedimentation reservoir storage", top_k=1)
    assert results[0].chunk.document_id == "tarbela-dam"


def test_tfidf_is_deterministic_across_fits():
    texts = [doc.text for doc in load_sample_corpus()]
    first, second = TfidfEmbedder(), TfidfEmbedder()
    first.fit(texts)
    second.fit(list(reversed(texts)))  # fit order must not matter
    assert first.embed("Indus river dam") == second.embed("Indus river dam")


def test_tfidf_vectors_are_unit_norm():
    embedder = TfidfEmbedder()
    embedder.fit([doc.text for doc in load_sample_corpus()])
    vector = embedder.embed("groundwater pumping tube wells")
    assert math.isclose(math.sqrt(sum(v * v for v in vector)), 1.0, rel_tol=1e-9)


def test_tfidf_unseen_terms_give_zero_vector():
    embedder = TfidfEmbedder()
    embedder.fit(["the indus river flows south"])
    assert all(v == 0.0 for v in embedder.embed("quantum chromodynamics lattice"))


def test_hashing_embedder_deterministic_and_normalised():
    embedder = HashingEmbedder(dimension=128)
    a = embedder.embed("Mangla Dam on the Jhelum River")
    b = HashingEmbedder(dimension=128).embed("Mangla Dam on the Jhelum River")
    assert a == b
    assert len(a) == 128
    assert math.isclose(math.sqrt(sum(v * v for v in a)), 1.0, rel_tol=1e-9)
    # Similar text scores higher than unrelated text.
    similar = embedder.embed("Jhelum River Mangla reservoir")
    unrelated = embedder.embed("faithfulness metrics for agents")
    assert cosine_similarity(a, similar) > cosine_similarity(a, unrelated)


def test_retrieval_top_k_and_tie_breaking():
    index = build_index(TfidfEmbedder())
    results = index.search("zzzz qqqq unseen", top_k=4)
    assert len(results) == 4
    assert all(r.score == 0.0 for r in results)
    ids = [r.chunk.id for r in results]
    assert ids == sorted(ids)  # deterministic tie-break on chunk id


def test_empty_index_returns_no_results():
    index = VectorIndex(TfidfEmbedder())
    index.rebuild([])
    assert index.search("anything") == []


def test_document_replacement_updates_index(pipeline):
    pipeline.ingest(
        [Document(id="tarbela-dam", title="Tarbela Dam",
                  text="Tarbela Dam now stores water for the Zorblax irrigation scheme.")]
    )
    result = pipeline.query("What does Tarbela Dam store water for?")
    assert not result.abstained
    assert "Zorblax" in result.answer
    # Old content is gone: the completion year is no longer answerable
    # from the replaced document alone (Mangla still mentions completion).
    chunks = pipeline.chunks_for_document("tarbela-dam")
    assert chunks is not None and "1976" not in chunks[0].text


def test_failed_rebuild_keeps_previous_index():
    # An embedder that dies on one text must not leave the index holding
    # new chunks paired with the previous corpus's vectors.
    class FlakyEmbedder(HashingEmbedder):
        def embed(self, text):
            if "boom" in text:
                raise RuntimeError("embedding backend unavailable")
            return super().embed(text)

    index = VectorIndex(FlakyEmbedder(dimension=64))
    good = chunk_document(
        Document(id="good", title="Good", text="The Indus river flows south.")
    )
    index.rebuild(good)
    bad = chunk_document(
        Document(id="bad", title="Bad", text="This chunk says boom loudly.")
    )
    try:
        index.rebuild(bad)
    except RuntimeError:
        pass
    else:
        raise AssertionError("rebuild should have raised")
    assert len(index) == len(good)
    results = index.search("Indus river", top_k=1)
    assert results[0].chunk.document_id == "good"
