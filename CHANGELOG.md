# Changelog

All notable changes to this project are documented here. The format follows
Keep a Changelog, and versions follow semantic versioning.

## [Unreleased]

### Fixed

- Chunk overlap now stays within `overlap_chars`: the overlap tail
  measured its span to the wrong sentence end and could repeat several
  times the configured overlap from the previous chunk.
- A failed index rebuild (for example a hosted embedder timing out)
  keeps the previous index serving instead of pairing new chunks with
  stale vectors.
- `ExtractiveAnswerComposer` validates `min_matched_terms` and
  `duplicate_jaccard` at construction; out-of-range values silently
  disabled the matched-terms gate and sentence de-duplication.
- Documents with a padded id (`" doc-1 "`) or a blank title are
  rejected; a padded id was a different document from `"doc-1"`, which
  silently defeated replace-by-id on re-ingest.
- Negation detection recognises `n't` contractions such as "won't",
  "wouldn't" and "couldn't", so the negation-parity check fires for
  those claims instead of passing them as affirmative.

- Explicit non-positive `top_k` / `max_sentences` query limits are now
  rejected instead of silently falling back to defaults, and
  `PipelineConfig` validates its thresholds and chunking parameters at
  construction.
- Whitespace-only API fields (document id/title/text, question) return
  422 naming the field instead of an unhandled 500.
- A missing number or entity repeated in a claim is reported once.
- CLI `--top-k` and `--port` are range-checked by argparse instead of
  failing later with a traceback.

- Ingesting the same document id twice in one batch no longer double
  counts the document or leaves chunk ids from the superseded version in
  the ingest report. The last version in the batch wins, and the report
  describes only that final state.
- Number verification now normalises equivalent writings before the exact
  match, so a claim stating 3.5, 0.5 or 1,000,000 verifies against
  evidence written as 3.50, .5 or 1e6. Leading-dot decimals and scientific
  notation are recognised as numbers at all; previously ".5" was invisible
  to the hard check and "1e6" was read as 1. Percent figures stay distinct
  from bare numbers, and signed figures keep their sign.

### Added

- Corpus JSON loading validates each entry and fails with the entry index
  and offending field named, instead of a bare KeyError or a null title
  silently becoming the string "None".
- `examples/load_your_corpus.py`: runnable example that loads a corpus
  JSON file, indexes it, and shows a verified answer next to an
  abstention on a question the corpus cannot answer.
- Direct tests for the shared text utilities (stemming, entities,
  negation, sentence offsets) and for corpus loading.
- Troubleshooting guidance for abstention responses: what an abstention
  means, how to check the health endpoint and indexed-document count, and
  when to rephrase or index more source material before retrying.
- FAQ covering citation verification behaviour and how to read the
  evaluation metrics without overstating them.

## [0.1.0] - 2026-12-22

### Added

- Retrieval-augmented generation API that verifies every answer claim
  against its cited source chunks and abstains when evidence is
  insufficient, instead of guessing.
- TF-IDF and hashing retrieval, chunking with preserved offsets, and
  drop/flag policies for unsupported claims.
- Labeled evaluation set reporting recall, citation precision, claim
  support, and abstention accuracy as regression signals.
- FastAPI service, command-line interface, Docker setup, and a 49-test
  suite covering verification, abstention, and metric math.
- PolyForm Noncommercial License 1.0.0 with its Required Notice.
