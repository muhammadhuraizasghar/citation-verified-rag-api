# Changelog

All notable changes to this project are documented here. The format follows
Keep a Changelog, and versions follow semantic versioning.

## [Unreleased]

### Added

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
