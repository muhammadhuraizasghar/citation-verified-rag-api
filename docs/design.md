# Design notes

This document records the scoring formulas, thresholds, and failure modes
behind the citation-verified RAG pipeline, so behaviour changes can be
reviewed against intent rather than reverse-engineered from code.

## Pipeline stages

1. **Chunking** (`chunking.py`) — sentences are accumulated up to
   `chunk_max_chars` (default 600); the next chunk re-includes trailing
   sentences up to `chunk_overlap_chars` (default 120). A single sentence
   longer than the limit is hard-split into overlapping character windows.
   Invariant: `chunk.text == document.text[start_offset:end_offset]`, so any
   citation can be traced to exact source offsets.
2. **Retrieval** (`embeddings.py`, `retrieval.py`) — TF-IDF by default:
   sublinear term frequency `1 + log(count)`, smoothed IDF
   `log((1 + N) / (1 + df)) + 1`, L2-normalised, cosine similarity, exact
   linear scan, ties broken by chunk id. Content words only (stopwords
   removed, light suffix stemming). A signed feature-hashing embedder
   (SHA-256 based, deterministic across processes) is available when the
   corpus changes too often to re-fit.
3. **Generation** (`answering.py`) — extractive baseline. A sentence is
   eligible only if it covers ≥ 60% of the question's content words
   (`min_question_coverage`) and matches at least 2 of them. Eligible
   sentences are ranked by `0.75 * coverage + 0.25 * chunk_score`,
   de-duplicated by content-word Jaccard ≥ 0.8, and selected greedily with
   a set-cover rule: each additional sentence must cover a question term
   not already covered.
4. **Verification** (`verification.py`) — see below.
5. **Abstention** (`pipeline.py`) — see below.

## Verification scoring

For a claim `C` and its cited evidence chunks `E` (union of their text):

```
coverage = |content_words(C) ∩ content_words(E)| / |content_words(C)|
score    = coverage
if any number in C is absent from E:        score = min(score, 0.20)
score   -= min(0.45, 0.15 * missing_entities)
if negation(C) != negation(best evidence sentence):
                                             score = min(score, 0.40)
score    = clamp(score, 0, 1)
supported = score >= 0.60 and no missing numbers
```

Details and rationale:

- **Content words** are stemmed (conservative suffix stripping, including
  silent-`e` handling so *damage/damaged* and *originate/originates* match)
  with stopwords and question words removed. Coverage is set-based, so
  repeating a word cannot inflate the score.
- **Numbers** are compared exactly after comma normalisation (`3,180` ==
  `3180`). This is a hard check because numeric hallucination is both the
  most harmful RAG error class and the cheapest to detect exactly. Dates,
  years, percentages and quantities all flow through this path. It does
  not understand unit conversion or rounding ("about 3,200 km" vs "3,180
  km" fails) — a deliberate conservative choice.
- **Entities** are capitalised multi-word phrases and acronyms (cheap NER
  stand-in). Missing entities subtract rather than hard-fail, because
  extraction is noisy (sentence-initial words, hyphenated acronyms).
- **Negation parity** compares the claim with its best-matching evidence
  sentence (highest content-word overlap). A flip caps the score: "the
  reservoir does not store floodwater" against positive evidence is a
  contradiction even at coverage 1.0. The cap is higher than the number cap
  because negation detection is noisier (e.g. "not only ... but also").

The verifier returns structured diagnostics (`missing_terms`,
`missing_numbers`, `missing_entities`, `negation_mismatch`,
`best_evidence_sentence`, human-readable `reasons`) so API consumers can
show *why* a claim was dropped, not just that it was.

## Abstention policy

Checked in order; the first triggered rule sets `abstention_reason`:

| Reason | Condition | What it protects against |
| --- | --- | --- |
| `insufficient_retrieval_evidence` | No chunks, or best retrieval score < 0.05 | Answering from an empty/irrelevant corpus |
| `no_supporting_sentence` | Generator produced nothing passing the question-coverage gate | Near-miss questions: related chunk, but no sentence answers the actual question |
| `all_claims_unsupported` | Every generated claim failed verification (drop policy) | Generator hallucination with citations attached |
| `low_verification_score` | Mean verification score of kept claims < 0.60 | Partially-supported answers that should not be presented as fact |

Under `unsupported_policy="flag"`, unsupported claims are kept with
`verification.supported=false` for review UIs instead of being dropped; the
evidence-score rule still applies. Rejected claims are retained in the
response on abstention for transparency, with `answer` empty.

Thresholds are defaults, not truths: they were chosen to be principled
(majority question coverage; support threshold above the negation cap) and
then checked against the labeled set, not tuned per-question. The one
labeled failure ("Which construction company built the Tarbela Dam?") is
kept visible rather than tuned away. Anyone deploying this should
recalibrate on their own labeled questions, trading answer rate against
correct-abstention rate for their risk profile.

## Failure and threat modes

**Known model failures**

- *Role swaps and relational errors*: "Mangla Dam is on the Indus" has high
  coverage against evidence mentioning both; lexical verification cannot
  catch it. An NLI verifier is the fix.
- *Asked-for attribute blindness*: when the discriminating question term
  ("company", "height") is a small fraction of question content words,
  coverage gates pass on the remaining terms. Mitigated (not solved) by the
  60% gate; semantic question understanding is the real fix.
- *Paraphrase brittleness*: synonyms ("built" vs "constructed") reduce both
  retrieval and coverage scores, causing incorrect abstentions on
  answerable questions phrased differently from the corpus.
- *Pronoun-heavy sources*: sentences like "It was completed in 1967" cover
  few question terms and may be skipped in favour of worse sentences.
- *Multi-hop questions* needing facts combined across documents are
  answered, at best, as juxtaposed quoted sentences.

**Adversarial / operational concerns**

- *Corpus poisoning*: whoever can ingest documents controls the answers;
  verification checks claims against the corpus, not against reality. The
  API has no auth — do not expose `POST /documents` publicly as-is.
- *Prompt injection via documents* becomes relevant once an LLM generator
  is plugged in: retrieved text must be treated as data, and citation
  parsing must not trust model-emitted chunk ids that were not retrieved
  (the pipeline already ignores citations to unknown chunk ids, which then
  fail verification for lack of evidence).
- *Citation stuffing*: a generator citing many chunks per claim inflates
  evidence union and coverage. Consumers should cap citations per claim;
  citation precision in evaluation penalises this behaviour.
- *Threshold gaming*: content-word coverage can be inflated by echoing
  question terms. The number/entity/negation checks and the set-cover rule
  raise the cost, but this is a lexical system, not a proof.
- *Scale*: exact scan + full re-fit on ingest is O(corpus) per operation.
  Beyond ~10⁴–10⁵ chunks, move to an ANN index and incremental embedding
  behind the same `Embedder`/index interfaces; re-fit also changes IDF
  (and therefore scores) as the corpus grows, so scores are not comparable
  across corpus versions.

## Evaluation methodology

The labeled set (`evaluation.py`) pairs 18 answerable questions (gold
document ids) with 9 unanswerable ones: 6 near-misses sharing vocabulary
with real documents and 3 absent topics. Metrics: retrieval recall@k,
citation precision (citations to gold documents / all citations, with
answers to unanswerable questions counting as incorrect), claim support
rate, abstention accuracy, correct/incorrect abstention rates.

Caveats: 27 hand-labeled questions over 9 short documents written by the
author. Numbers are regression signals. Claim support is near-tautological
for the extractive baseline and only becomes meaningful with a generative
model; verifier quality is therefore also unit-tested directly on
constructed claim/evidence pairs. A serious deployment evaluation needs a
larger corpus, questions written independently of the documents, and
human-adjudicated claim labels.
