from citation_verified_rag_api.text import extract_numbers
from citation_verified_rag_api.types import Chunk
from citation_verified_rag_api.verification import NUMBER_MISMATCH_CAP, LexicalClaimVerifier

EVIDENCE = Chunk(
    id="tarbela-dam::chunk-000",
    document_id="tarbela-dam",
    title="Tarbela Dam",
    text=(
        "Tarbela Dam is built on the Indus River. Construction of the dam "
        "was completed in 1976. The reservoir stores floodwater for "
        "irrigation during the dry winter season."
    ),
    start_offset=0,
    end_offset=160,
    index=0,
)

verifier = LexicalClaimVerifier()


def test_verbatim_claim_is_fully_supported():
    result = verifier.verify("Construction of the dam was completed in 1976.", [EVIDENCE])
    assert result.supported
    assert result.score == 1.0
    assert result.coverage == 1.0
    assert result.best_evidence_sentence == "Construction of the dam was completed in 1976."


def test_paraphrased_claim_is_supported():
    result = verifier.verify(
        "The dam, completed in 1976, stores floodwater for irrigation.", [EVIDENCE]
    )
    assert result.supported
    assert result.coverage >= 0.8


def test_unsupported_claim_is_rejected():
    result = verifier.verify(
        "The dam was financed by a consortium of European banks.", [EVIDENCE]
    )
    assert not result.supported
    assert "financ" in result.missing_terms or "consortium" in result.missing_terms


def test_number_mismatch_is_hard_failure():
    # Every word matches the evidence except the year: still unsupported.
    result = verifier.verify("Construction of the dam was completed in 1985.", [EVIDENCE])
    assert not result.supported
    assert result.missing_numbers == ("1985",)
    assert result.score <= NUMBER_MISMATCH_CAP


def test_number_formatting_commas_normalised():
    evidence = Chunk(
        id="d::chunk-000", document_id="d", title="D",
        text="The river is 3,180 kilometres long.",
        start_offset=0, end_offset=36, index=0,
    )
    result = verifier.verify("The river is 3180 kilometres long.", [evidence])
    assert result.missing_numbers == ()
    assert result.supported


def test_missing_entity_penalised():
    result = verifier.verify(
        "Tarbela Dam supplies water to the Karachi Port Trust.", [EVIDENCE]
    )
    assert "Karachi Port Trust" in result.missing_entities
    assert result.score < result.coverage


def test_negation_mismatch_penalised():
    result = verifier.verify(
        "The reservoir does not store floodwater for irrigation.", [EVIDENCE]
    )
    assert result.negation_mismatch
    assert not result.supported


def test_no_evidence_means_unsupported():
    result = verifier.verify("Anything at all.", [])
    assert not result.supported
    assert result.score == 0.0
    assert result.reasons


def test_inflection_does_not_break_coverage():
    result = verifier.verify(
        "The reservoir stored floodwater and irrigated farms in winter.", [EVIDENCE]
    )
    # stored->stor vs stores->stor, irrigated->irrigat vs irrigation->irrigation:
    # most content words still match despite inflection.
    assert result.coverage >= 0.6


def test_signed_number_mismatch_is_hard_failure():
    # A claim of -5 must not be verified by evidence saying 5: the sign
    # is part of the number, not punctuation to discard.
    evidence = Chunk(
        id="d::chunk-000", document_id="d", title="D",
        text="The night temperature fell to 5 degrees in the valley.",
        start_offset=0, end_offset=54, index=0,
    )
    result = verifier.verify(
        "The night temperature fell to -5 degrees in the valley.", [evidence]
    )
    assert not result.supported
    assert result.missing_numbers == ("-5",)
    assert result.score <= NUMBER_MISMATCH_CAP


def test_extract_numbers_keeps_sign_but_not_range_dash():
    assert extract_numbers("fell to -5 degrees") == ["-5"]
    assert extract_numbers("between 5-10 degrees") == ["5", "10"]
    assert extract_numbers("a change of \u22123.5% overall") == ["-3.5%"]
    assert extract_numbers("about 3,180 kilometres") == ["3180"]


def test_extract_numbers_normalises_equivalent_writings():
    # The same figure written differently in claim and evidence must
    # compare equal, or the hard check rejects correct claims.
    assert extract_numbers("about 3.50 kilometres") == ["3.5"]
    assert extract_numbers("rose .5 metres") == ["0.5"]
    assert extract_numbers("rose 0.500 metres") == ["0.5"]
    assert extract_numbers("stores 1e6 litres") == ["1000000"]
    assert extract_numbers("stores 1,000,000 litres") == ["1000000"]
    assert extract_numbers("a change of -0.0 degrees") == ["0"]
    # Percent stays distinct from a bare number.
    assert extract_numbers("grew 50% overall") == ["50%"]
    assert extract_numbers("grew 50 overall") == ["50"]


def test_number_written_differently_still_verifies():
    evidence = Chunk(
        id="d::chunk-000", document_id="d", title="D",
        text="The canal is 3.50 kilometres long and stores 1e6 litres.",
        start_offset=0, end_offset=57, index=0,
    )
    result = verifier.verify(
        "The canal is 3.5 kilometres long and stores 1,000,000 litres.",
        [evidence],
    )
    assert result.missing_numbers == ()
    assert result.supported


def test_repeated_missing_number_is_reported_once():
    result = verifier.verify(
        "The dam was completed in 1999 and reopened in 1999.", [EVIDENCE]
    )
    assert result.missing_numbers == ("1999",)
    assert not result.supported
