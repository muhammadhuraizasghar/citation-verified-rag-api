import pytest

from citation_verified_rag_api.chunking import chunk_document
from citation_verified_rag_api.text import split_sentences
from citation_verified_rag_api.types import Document


def make_doc(text: str) -> Document:
    return Document(id="doc-1", title="Doc", text=text)


def test_chunk_offsets_reproduce_source_text():
    text = " ".join(f"Sentence number {i} talks about rivers." for i in range(30))
    doc = make_doc(text)
    chunks = chunk_document(doc, max_chars=200, overlap_chars=60)
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.text == text[chunk.start_offset : chunk.end_offset]
        assert chunk.document_id == "doc-1"
        assert len(chunk.text) <= 200


def test_chunk_ids_are_deterministic_and_indexed():
    doc = make_doc("One sentence here. Another sentence follows. A third one ends it.")
    chunks = chunk_document(doc, max_chars=40, overlap_chars=10)
    assert [c.id for c in chunks] == [f"doc-1::chunk-{i:03d}" for i in range(len(chunks))]
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_overlap_repeats_trailing_sentence():
    sentences = [f"Alpha bravo charlie delta echo {i}." for i in range(10)]
    doc = make_doc(" ".join(sentences))
    chunks = chunk_document(doc, max_chars=120, overlap_chars=50)
    assert len(chunks) >= 2
    # The start of chunk 2 lies inside chunk 1: real overlap, not adjacency.
    assert chunks[1].start_offset < chunks[0].end_offset
    shared = doc.text[chunks[1].start_offset : chunks[0].end_offset]
    assert shared.strip() in chunks[0].text
    assert shared.strip() in chunks[1].text


def test_no_overlap_when_disabled():
    doc = make_doc(" ".join(f"Sentence {i} is here now." for i in range(10)))
    chunks = chunk_document(doc, max_chars=60, overlap_chars=0)
    for first, second in zip(chunks, chunks[1:]):
        assert second.start_offset >= first.end_offset


def test_oversized_sentence_is_hard_split_with_overlap():
    text = "word " * 200 + "end."
    doc = make_doc(text.strip())
    chunks = chunk_document(doc, max_chars=100, overlap_chars=20)
    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk.text) <= 100
        assert chunk.text == doc.text[chunk.start_offset : chunk.end_offset]
    assert chunks[1].start_offset == chunks[0].end_offset - 20


def test_short_document_single_chunk():
    doc = make_doc("Just one short sentence.")
    chunks = chunk_document(doc)
    assert len(chunks) == 1
    assert chunks[0].text == "Just one short sentence."
    assert chunks[0].start_offset == 0


def test_invalid_chunk_parameters_rejected():
    doc = make_doc("Some text here.")
    with pytest.raises(ValueError):
        chunk_document(doc, max_chars=0)
    with pytest.raises(ValueError):
        chunk_document(doc, max_chars=100, overlap_chars=100)


def test_sentence_splitter_handles_decimals_and_abbreviations():
    text = "The river is 3.5 km wide here. Dr. Khan measured it, e.g. in 2010. It flooded later."
    spans = split_sentences(text)
    assert [s.text for s in spans] == [
        "The river is 3.5 km wide here.",
        "Dr. Khan measured it, e.g. in 2010.",
        "It flooded later.",
    ]
    for span in spans:
        assert span.text == text[span.start : span.end]


def test_overlap_never_exceeds_overlap_chars():
    # Eight 40-char sentences, six to a chunk. The overlap tail used to
    # measure its span to the wrong sentence end, repeating over 200
    # chars of the previous chunk when overlap_chars was 90.
    sentences = []
    for i in range(8):
        base = f"Sentence {i} discusses river flow"
        sentences.append(base.ljust(39, "x") + ".")
    assert all(len(s) == 40 for s in sentences)
    doc = make_doc(" ".join(sentences))
    chunks = chunk_document(doc, max_chars=250, overlap_chars=90)
    assert len(chunks) >= 2
    for previous, following in zip(chunks, chunks[1:]):
        overlap = previous.end_offset - following.start_offset
        assert 0 < overlap <= 90
