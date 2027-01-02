"""Direct coverage for the text utilities every pipeline stage shares.

Retrieval, answering and verification all depend on the same
tokenisation, stemming and sentence offsets, so a regression here
shifts scores everywhere at once. These paths were previously only
exercised indirectly through higher-level tests.
"""

from citation_verified_rag_api.text import (
    content_words,
    extract_entities,
    has_negation,
    split_sentences,
    stem,
    tokenize,
)


def test_stem_unifies_common_inflections():
    assert stem("irrigates") == stem("irrigated") == stem("irrigating")
    assert stem("damage") == stem("damaged")
    assert stem("originate") == stem("originates")
    assert stem("studies") == "study"
    assert stem("stopped") == "stop"  # doubled consonant collapses
    assert stem("rivers") == "river"


def test_content_words_drop_stopwords_and_stem():
    assert content_words("The rivers irrigate the farms") == [
        "river",
        "irrigat",
        "farm",
    ]
    assert tokenize("Don't split 3.5 km!") == ["don't", "split", "3", "5", "km"]


def test_extract_entities_deduplicates_and_keeps_order():
    text = "NASA and the Jet Propulsion Laboratory met NASA again in New York."
    assert extract_entities(text) == [
        "NASA",
        "Jet Propulsion Laboratory",
        "New York",
    ]
    # A lone capitalised word is usually just a sentence start.
    assert extract_entities("Rivers flow south.") == []


def test_has_negation_catches_contractions():
    assert has_negation("The canal doesn't reach the farms.")
    assert has_negation("The reservoir never filled.")
    assert not has_negation("The reservoir filled during the monsoon.")


def test_split_sentences_offsets_reproduce_source():
    text = "Dr. Smith measured 3.5 km. Then he left! Did he? Yes."
    spans = split_sentences(text)
    assert [span.text for span in spans] == [
        "Dr. Smith measured 3.5 km.",
        "Then he left!",
        "Did he?",
        "Yes.",
    ]
    for span in spans:
        assert text[span.start : span.end] == span.text


def test_split_sentences_empty_and_whitespace():
    assert split_sentences("") == []
    assert split_sentences("   \n  ") == []


def test_negation_contractions_are_recognised():
    for sentence in (
        "The dam won't open this year.",
        "The reservoir wouldn't fill.",
        "It couldn't store more water.",
        "The gates shouldn't be closed.",
        "The level hasn't risen.",
    ):
        assert has_negation(sentence), sentence
    assert not has_negation("The dam will open this year.")
