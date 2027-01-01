import pytest

from citation_verified_rag_api.types import Document


def test_document_rejects_padded_id():
    with pytest.raises(ValueError):
        Document(id=" doc-1 ", title="Doc", text="Some text.")


def test_document_rejects_blank_title():
    with pytest.raises(ValueError):
        Document(id="doc-1", title="   ", text="Some text.")


def test_document_accepts_normal_fields():
    doc = Document(id="doc-1", title="Doc One", text="Some text.")
    assert doc.id == "doc-1"
