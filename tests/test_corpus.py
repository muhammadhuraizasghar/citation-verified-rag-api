"""Corpus JSON loading: valid files load, malformed ones fail clearly."""

import json

import pytest

from citation_verified_rag_api.corpus import load_corpus_json, load_sample_corpus


def _write(tmp_path, payload):
    path = tmp_path / "corpus.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_load_corpus_json_round_trip(tmp_path):
    path = _write(
        tmp_path,
        [
            {"id": "a", "title": "Alpha", "text": "First document."},
            {"id": "b", "title": "Beta", "text": "Second.", "source": "notes"},
        ],
    )
    documents = load_corpus_json(path)
    assert [doc.id for doc in documents] == ["a", "b"]
    assert documents[0].title == "Alpha"


def test_load_corpus_json_rejects_non_list(tmp_path):
    with pytest.raises(ValueError, match="JSON list"):
        load_corpus_json(_write(tmp_path, {"id": "a"}))


def test_load_corpus_json_rejects_non_object_entry(tmp_path):
    with pytest.raises(ValueError, match="entry 0"):
        load_corpus_json(_write(tmp_path, ["just a string"]))


def test_load_corpus_json_names_missing_or_bad_field(tmp_path):
    with pytest.raises(ValueError, match="entry 1: 'text'"):
        load_corpus_json(
            _write(
                tmp_path,
                [
                    {"id": "a", "title": "Alpha", "text": "Fine."},
                    {"id": "b", "title": "Beta"},
                ],
            )
        )
    # A null title must not silently become the string "None".
    with pytest.raises(ValueError, match="'title'"):
        load_corpus_json(
            _write(tmp_path, [{"id": "a", "title": None, "text": "Body."}])
        )
    with pytest.raises(ValueError, match="'id'"):
        load_corpus_json(
            _write(tmp_path, [{"id": "  ", "title": "Alpha", "text": "Body."}])
        )


def test_sample_corpus_is_fresh_list_each_call():
    first = load_sample_corpus()
    first.clear()
    assert len(load_sample_corpus()) == 9
