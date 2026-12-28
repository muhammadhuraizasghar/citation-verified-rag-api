# Troubleshooting

## Answers come back without citations

Check retrieval before generation: if no source chunks pass the relevance threshold, a citation-verified answer should say so rather than cite weakly related text. Confirm the documents were indexed, the query matches the indexed language, and any metadata filters are not excluding the expected sources.

## A citation does not support the claim

Compare the cited chunk with the exact sentence it is attached to. Common causes are chunk boundaries splitting a statement from its qualifier, a stale index after source documents changed, and several similar documents where the wrong version was retrieved. Re-index after source changes and keep document versions in metadata so stale chunks can be identified.

## Results changed after re-indexing

Record the embedding model, chunking settings, and index build time with each deployment. Changing any of them can reorder retrieval even when the documents are unchanged, so treat those settings as part of the release, not as invisible infrastructure.

## Empty or irrelevant retrieval

Test with a query copied from a known document. If that fails, the problem is indexing or filtering; if it succeeds, the problem is query phrasing or threshold tuning. This separates pipeline faults from relevance tuning.
