import math

import pytest

from citation_verified_rag_api.answering import ExtractiveAnswerComposer


def test_composer_rejects_out_of_range_parameters():
    with pytest.raises(ValueError):
        ExtractiveAnswerComposer(min_question_coverage=1.5)
    with pytest.raises(ValueError):
        ExtractiveAnswerComposer(min_matched_terms=-1)
    with pytest.raises(ValueError):
        ExtractiveAnswerComposer(duplicate_jaccard=1.5)
    with pytest.raises(ValueError):
        ExtractiveAnswerComposer(duplicate_jaccard=math.nan)


def test_composer_accepts_boundary_parameters():
    composer = ExtractiveAnswerComposer(
        min_question_coverage=0.0, min_matched_terms=0, duplicate_jaccard=1.0
    )
    assert composer.min_matched_terms == 0
