import pytest

fastapi = pytest.importorskip("fastapi", reason="API tests need the [api] extras")
from fastapi.testclient import TestClient  # noqa: E402

from citation_verified_rag_api.api import create_app  # noqa: E402


@pytest.fixture()
def client() -> TestClient:
    return TestClient(create_app())


def test_health_reports_seeded_corpus(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["documents"] >= 9
    assert body["chunks"] >= body["documents"]
    assert body["embedder"] == "tfidf"


def test_query_returns_verified_claims_and_citations(client):
    response = client.post("/query", json={"question": "When was Tarbela Dam completed?"})
    assert response.status_code == 200
    body = response.json()
    assert body["abstained"] is False
    assert "1976" in body["answer"]
    assert body["claims"]
    claim = body["claims"][0]
    assert claim["citations"]
    assert claim["verification"]["supported"] is True
    assert body["retrieved"][0]["document_id"] == "tarbela-dam"


def test_query_abstains_on_near_miss(client):
    response = client.post(
        "/query", json={"question": "How many turbines does Mangla Dam have?"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["abstained"] is True
    assert body["answer"] == ""
    assert body["abstention_reason"]


def test_ingest_then_query_new_document():
    client = TestClient(create_app(seed_sample=False))
    assert client.get("/health").json()["documents"] == 0
    response = client.post(
        "/documents",
        json={
            "documents": [
                {
                    "id": "canal-notes",
                    "title": "Canal notes",
                    "text": (
                        "The Zorblax canal carries Indus water to the "
                        "southern farms. The Zorblax canal was lined with "
                        "concrete in 2019 to reduce seepage losses."
                    ),
                }
            ]
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["documents_ingested"] == 1
    assert body["chunks_created"] >= 1

    answer = client.post(
        "/query", json={"question": "When was the Zorblax canal lined with concrete?"}
    ).json()
    assert answer["abstained"] is False
    assert "2019" in answer["answer"]


def test_list_documents_and_chunks(client):
    docs = client.get("/documents").json()
    assert any(d["id"] == "indus-river" for d in docs)
    chunks = client.get("/documents/indus-river/chunks")
    assert chunks.status_code == 200
    chunk = chunks.json()[0]
    assert chunk["document_id"] == "indus-river"
    assert chunk["end_offset"] > chunk["start_offset"]
    assert chunk["text"]


def test_unknown_document_chunks_404(client):
    assert client.get("/documents/nope/chunks").status_code == 404


def test_validation_errors(client):
    assert client.post("/query", json={"question": ""}).status_code == 422
    assert client.post("/query", json={"question": "x", "top_k": 0}).status_code == 422
    assert client.post("/documents", json={"documents": []}).status_code == 422
    assert (
        client.post(
            "/documents",
            json={"documents": [{"id": "a", "title": "A", "text": ""}]},
        ).status_code
        == 422
    )


def test_blank_fields_are_422_not_500(client):
    # Whitespace-only values passed min_length=1 and crashed the
    # pipeline with an unhandled ValueError (500).
    assert client.post("/query", json={"question": "   "}).status_code == 422
    for field in ("id", "title", "text"):
        doc = {"id": "x", "title": "X", "text": "Some real text."}
        doc[field] = "   "
        response = client.post("/documents", json={"documents": [doc]})
        assert response.status_code == 422, field
