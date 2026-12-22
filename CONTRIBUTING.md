# Contributing

Thanks for your interest in improving this project.

## Development setup

```bash
git clone https://github.com/muhammadhuraizasghar/citation-verified-rag-api.git
cd citation-verified-rag-api
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
python -m citation_verified_rag_api eval
```

The core pipeline has no third-party dependencies; the `[dev]` extra pulls in
FastAPI/httpx/pytest for the API tests.

## Guidelines

- **Keep the core dependency-free.** Chunking, retrieval, answering,
  verification and evaluation must stay importable without FastAPI. New
  backends (embeddings, generators, verifiers) should implement the existing
  protocols (`Embedder`, `AnswerGenerator`, `ClaimVerifier`) rather than
  adding hard dependencies.
- **Tests first for behaviour changes.** Threshold or scoring changes need a
  test that pins the new behaviour, and evaluation changes should report the
  before/after numbers from `python -m citation_verified_rag_api eval`.
- **No silent weakening of abstention.** If a change makes the system answer
  more questions, show what it does to correct/incorrect abstention rates on
  the labeled set, and add adversarial cases for any new failure mode you
  find.
- **Determinism matters.** Same corpus + same question must give the same
  answer. Avoid salted hashes, dict-order dependence and unseeded randomness.
- Keep functions typed (Python 3.11+) and docstrings honest about limitations.

## Reporting issues

Include the question, the corpus (or a minimal reproduction), the full JSON
response, and what you expected: answer vs. abstain, and why.
