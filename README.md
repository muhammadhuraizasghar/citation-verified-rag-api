# Citation-Verified RAG API

A retrieval-augmented generation (RAG) API that **verifies every answer claim
against the source chunks it cites** and **abstains with an explicit reason**
when the evidence is insufficient, instead of guessing.

Most RAG demos always produce an answer. In production, the dangerous failure
is a fluent answer whose claims are not supported by the retrieved documents —
or an answer to a question the corpus cannot answer at all. This project puts
a verification and abstention layer between generation and the user:

- Documents are chunked (sentence-aware, overlapping, exact source offsets)
  and indexed with a deterministic TF-IDF baseline — **no API keys needed**.
- Answers are composed sentence by sentence, each sentence citing chunk ids.
- Every sentence is treated as a claim and checked against its cited chunks:
  content-word coverage, exact number matching, entity presence, and
  negation parity.
- Unsupported claims are dropped (or flagged). If retrieval is too weak, no
  sentence actually covers the question, or verification fails overall, the
  system abstains and says why.
- A labeled evaluation harness measures retrieval recall, citation
  precision, claim support (faithfulness), and abstention quality —
  including adversarial near-miss questions whose answers are *not* in the
  corpus.

The core pipeline is **standard-library only** and fully typed (Python
3.11+). FastAPI is used only for the HTTP layer. Embeddings, the answer
generator, and the claim verifier sit behind small protocols, so a real
embedding model, an LLM generator, and an NLI verifier can be plugged in
without changing the pipeline.

## Architecture

```
                ┌─────────────┐   chunks    ┌──────────────┐
  documents ───▶│  chunking   │────────────▶│ vector index │  TF-IDF (default)
                │ (offsets,   │             │  top-k cosine│  or hashing /
                │  overlap)   │             └──────┬───────┘  your embedder
                └─────────────┘                    │ retrieved chunks + scores
                                                   ▼
  question ───────────────────────────────▶┌──────────────┐
                                           │  generator   │  extractive baseline
                                           │  (sentences  │  or your LLM, citing
                                           │  + citations)│  chunk ids
                                           └──────┬───────┘
                                                  │ claims
                                                  ▼
                                           ┌──────────────┐
                                           │  verifier    │  coverage, numbers,
                                           │  per claim   │  entities, negation
                                           └──────┬───────┘
                                                  ▼
                              ┌───────────────────────────────────┐
                              │ abstention policy                 │
                              │ weak retrieval / no supporting    │
                              │ sentence / unsupported claims /   │
                              │ low evidence score  ──▶  ABSTAIN  │
                              │ otherwise ──▶ answer + claims +   │
                              │ citations + verification scores   │
                              └───────────────────────────────────┘
```

Module map (`src/citation_verified_rag_api/`):

| Module | Responsibility |
| --- | --- |
| `text.py` | Tokenisation, stemming-lite, sentence splitting with offsets, number/entity extraction |
| `chunking.py` | Sentence-aware overlapping chunks; `chunk.text == doc.text[start:end]` |
| `embeddings.py` | `Embedder` protocol, TF-IDF and signed-hashing baselines |
| `retrieval.py` | Exact cosine top-k index, deterministic tie-breaking |
| `answering.py` | `AnswerGenerator` protocol, extractive composer with near-miss gate |
| `verification.py` | `ClaimVerifier` protocol, lexical verifier |
| `pipeline.py` | Ingest → retrieve → generate → verify → abstain, thread-safe |
| `evaluation.py` | Labeled dataset (answerable + adversarial) and metrics |
| `corpus.py` | Small sample corpus (Pakistan water system, agent/RAG evaluation) |
| `api.py` | FastAPI app: `/health`, `/documents`, `/documents/{id}/chunks`, `/query` |
| `cli.py` | `eval`, `query`, `serve` commands |

## Quickstart

```bash
git clone https://github.com/muhammadhuraizasghar/citation-verified-rag-api.git
cd citation-verified-rag-api
python -m venv .venv && source .venv/bin/activate
pip install -e ".[api]"

# Serve the API (seeded with the sample corpus)
uvicorn citation_verified_rag_api.api:app --reload
# or: python -m citation_verified_rag_api serve --port 8000
```

Ask a question the corpus can answer:

```bash
curl -s localhost:8000/query -H 'content-type: application/json' \
  -d '{"question": "When was Tarbela Dam completed?"}'
```

```json
{
  "question": "When was Tarbela Dam completed?",
  "answer": "Construction of the dam was completed in 1976. Tarbela Dam is built on the Indus River in Khyber Pakhtunkhwa province.",
  "abstained": false,
  "abstention_reason": null,
  "evidence_score": 1.0,
  "claims": [
    {
      "text": "Construction of the dam was completed in 1976.",
      "citations": ["tarbela-dam::chunk-000"],
      "verification": {"score": 1.0, "supported": true, "coverage": 1.0, "...": "..."}
    }
  ],
  "retrieved": [{"chunk_id": "tarbela-dam::chunk-000", "document_id": "tarbela-dam", "score": 0.4103}]
}
```

Ask a near-miss question the corpus **cannot** answer (it mentions Tarbela,
but never its height) — the system abstains instead of improvising:

```bash
curl -s localhost:8000/query -H 'content-type: application/json' \
  -d '{"question": "What is the height of Tarbela Dam in metres?"}'
# {"abstained": true, "abstention_reason": "no_supporting_sentence", "answer": "", ...}
```

Ingest your own documents (re-using an `id` replaces that document; if one
batch repeats an `id`, the last version wins and the ingest report counts
only that final version):

```bash
curl -s localhost:8000/documents -H 'content-type: application/json' -d '{
  "documents": [
    {"id": "my-doc", "title": "My document", "text": "Full text of the document..."}
  ]
}'
curl -s localhost:8000/documents/my-doc/chunks
curl -s localhost:8000/health
```

Interactive API docs are at `http://localhost:8000/docs` once serving.

### Docker

```bash
docker compose up --build
curl -s localhost:8000/health
```

### Library use (no FastAPI required)

```python
from citation_verified_rag_api import RagPipeline, Document, load_sample_corpus

pipeline = RagPipeline()                 # TF-IDF + extractive + lexical verifier
pipeline.ingest(load_sample_corpus())    # or your own Document(...) list
result = pipeline.query("On which river is Mangla Dam built?")
print(result.answer)                     # cited, verified sentences
print(result.abstained, result.evidence_score)
for claim in result.claims:
    print(claim.citations, claim.verification.score, claim.text)
```

## Evaluation

```bash
python -m citation_verified_rag_api eval          # table
python -m citation_verified_rag_api eval --json   # per-case outcomes
```

The labeled set has **27 questions over the 9-document sample corpus**:
18 answerable (with gold supporting document ids) and 9 unanswerable —
6 adversarial near-misses (e.g. a dam's height/turbine count/construction
company, which the corpus never states) and 3 absent topics. Results with
default settings (`top_k=5`), measured locally:

| Metric | Value |
| --- | ---: |
| Retrieval recall@5 | 1.0000 |
| Citation precision | 0.9091 |
| Claim support rate (faithfulness) | 1.0000 |
| Abstention accuracy | 0.9630 |
| Correct abstention rate (unanswerable) | 0.8889 |
| Incorrect abstention rate (answerable) | 0.0000 |
| Answer rate on answerable | 1.0000 |

Read these honestly:

- The corpus is tiny (9 short documents), so recall@5 = 1.0 is expected, not
  impressive. The set exists to catch regressions and to make abstention
  behaviour measurable, not to benchmark retrieval at scale.
- Claim support is 1.0 largely because the extractive baseline quotes source
  sentences verbatim — verification is near-tautological there. It becomes a
  real signal when an LLM generator paraphrases; the verifier itself is
  unit-tested against paraphrased, contradicted, negated and
  number-mismatched claims.
- Citation precision is 20/22. The two incorrect citations are instructive:
  one extra sentence pulled from a flood document for a tributaries
  question, and the one abstention failure below.
- **Known failure:** *"Which construction company built the Tarbela Dam?"* is
  answered instead of abstained on. The words "built / Tarbela / Dam" match a
  real sentence with enough coverage, and the lexical layer cannot tell that
  "construction company" is the actual thing being asked for. This is the
  clearest demonstration of why a semantic verifier/generator is the next
  step (see Roadmap). It is kept in the set on purpose.
- Metrics were identical for chunk sizes 350–600 chars on this set, so the
  numbers are not an artefact of one chunking choice.

## Design decisions

- **Abstention is a first-class outcome**, with machine-readable reasons
  (`insufficient_retrieval_evidence`, `no_supporting_sentence`,
  `all_claims_unsupported`, `low_verification_score`), not an error.
- **Near-miss gate:** a sentence may enter the answer only if it covers at
  least 60% of the question's content words. Topical similarity of a chunk
  is not evidence for a specific claim.
- **Set-cover sentence selection:** each additional answer sentence must
  cover a question term not already covered. Without this, "When was
  Tarbela Dam completed?" also quoted Mangla's completion sentence.
- **Numbers are exact-match hard checks.** A claim with a number that does
  not appear in its cited evidence is unsupported regardless of word
  overlap — wrong numbers are the most damaging and most checkable RAG
  error. Negation flips against the best evidence sentence also cap the
  score.
- **Determinism everywhere:** sorted TF-IDF vocabulary, SHA-256 feature
  hashing (not salted `hash()`), chunk-id tie-breaking. Same corpus + same
  question ⇒ same answer, byte for byte.
- **Dependency-free core.** The pipeline imports and tests without FastAPI;
  the HTTP layer is a thin adapter. Protocols (`Embedder`,
  `AnswerGenerator`, `ClaimVerifier`) are the extension seams.

See [docs/design.md](docs/design.md) for the verification scoring formula,
abstention thresholds, and failure/threat modes.

## Plugging in real models

- **Embeddings:** implement `fit(texts)` / `embed(text) -> list[float]`
  (L2-normalised) around any embedding API or local model, pass
  `RagPipeline(embedder=...)`. Dense embeddings retrieve paraphrases that
  TF-IDF misses.
- **LLM generator:** implement `generate(question, retrieved, max_sentences)`
  returning `GeneratedSentence(text, chunk_ids)` — prompt the model to cite
  chunk ids per sentence, parse them out, and the verifier/abstention layer
  works unchanged. This is where claim verification starts earning its keep.
- **NLI verifier:** implement `verify(claim_text, evidence) ->
  VerificationResult` with an entailment model (e.g. a DeBERTa MNLI
  checkpoint), ideally keeping the exact number check as a pre-filter.

## Limitations

- Extractive answers quote source wording; they are faithful but not fluent
  syntheses, and multi-hop questions (combining facts from two documents)
  are only handled as juxtaposed sentences.
- Lexical verification cannot detect paraphrased contradictions, swapped
  entity roles ("A acquired B" vs "B acquired A"), or unsupported
  implications with high word overlap — see the known failure above.
- TF-IDF has no semantic matching: synonyms and paraphrased questions
  retrieve poorly, and unseen terms are ignored.
- In-memory index with exact linear scan and full re-fit on ingest: fine up
  to tens of thousands of chunks, not a distributed vector store. No
  persistence, auth, or multi-tenancy in the API.
- The evaluation set is small and hand-labeled by the author; treat the
  numbers as regression signals, not generalisation estimates.

## Roadmap

- LLM generator adapter with per-sentence citation parsing, evaluated
  against the extractive baseline on the same labeled set.
- NLI-based verifier option; measure verifier accuracy on a labeled
  claim/evidence set (supported / contradicted / neutral).
- Hybrid retrieval (TF-IDF + dense) with reciprocal-rank fusion.
- Larger, externally-sourced evaluation corpus with more adversarial
  near-misses; calibration of abstention thresholds on held-out questions.
- Persistent index (SQLite/pgvector) and incremental ingestion.

## Tests

```bash
pip install -e ".[dev]"
pytest -q
```

The suite covers chunking offsets/overlap, TF-IDF and hashing retrieval,
verification (supported, paraphrased, unsupported, number mismatch, missing
entity, negation including `n't` contractions), abstention behaviour, drop/flag policies with stub
generators, evaluation metric math, corpus JSON loading, the shared text
utilities, answer-composer and document validation, CLI output, and
the API via TestClient. The core tests need no
FastAPI: `pytest -q --ignore=tests/test_api.py` runs them with only pytest
installed.

## License

PolyForm Noncommercial License 1.0.0 — see [LICENSE](LICENSE).

Free for local, personal, research, educational and other non-commercial use. Commercial use is not permitted without prior written permission from Muhammad Huraiz Asghar.


## Troubleshooting

### The API abstained instead of answering

An abstention is an expected safety outcome, not by itself a server error: it means the indexed evidence was insufficient or did not support a verified answer. Before retrying:

1. Call `GET /health` and confirm the service is up and the indexed-document count is not zero.
2. Check that the corpus actually contains material about the question; if it does not, index relevant source documents first.
3. Rephrase the question using terms that appear in the source material, so retrieval can find supporting chunks.
4. If the answer still abstains, read the explicit abstention reason in the response — it distinguishes weak retrieval from claims that failed verification.

## FAQ

**Why was my claim dropped when the words clearly match the source?**
Word coverage is only one check. A claim is also rejected when a number in
it does not appear in the cited evidence (equivalent writings such as
`3.50`/`3.5`, `.5`/`0.5` and `1e6`/`1,000,000` do count as the same
figure, but `-5` is not `5`), when a named entity is missing from the
evidence, or when its negation flips against the best evidence sentence.
The `reasons` field on each claim's verification result says which check
fired.

**How do I run it over my own documents?**
Either `POST /documents` with `{"id", "title", "text"}` objects, or load a
JSON file of the same shape in library use with `load_corpus_json` — see
`examples/load_your_corpus.py`, which runs the full pipeline over
`examples/sample_corpus.json` and accepts your file as an argument.
Malformed entries fail fast, naming the entry index and field.

**How should I read the evaluation metrics?**
As regression signals on a small hand-labeled set, not as generalisation
estimates. The corpus is 9 short documents, so retrieval recall saturates,
and claim support is near-tautological while answers quote source
sentences verbatim. The useful signals are abstention accuracy on the
adversarial near-miss questions and whether a change moves any metric at
all. See the Evaluation section for the honest reading, including the one
known failure kept in the set on purpose.
