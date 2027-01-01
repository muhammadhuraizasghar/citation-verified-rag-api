"""Sentence-aware document chunking with overlap and exact offsets."""

from __future__ import annotations

from .text import SentenceSpan, split_sentences
from .types import Chunk, Document


def chunk_document(
    document: Document,
    *,
    max_chars: int = 600,
    overlap_chars: int = 120,
) -> list[Chunk]:
    """Split a document into overlapping, sentence-aligned chunks.

    Sentences are accumulated until adding another would exceed
    ``max_chars``; the next chunk then re-includes trailing sentences of the
    previous chunk up to ``overlap_chars`` so context is not lost at chunk
    boundaries. A single sentence longer than ``max_chars`` is hard-split
    into character windows with the same overlap.

    Every chunk satisfies ``chunk.text == document.text[start:end]``.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if not 0 <= overlap_chars < max_chars:
        raise ValueError("overlap_chars must be >= 0 and < max_chars")

    sentences = split_sentences(document.text)
    if not sentences:
        return []

    spans: list[tuple[int, int]] = []  # (start, end) offsets per chunk
    current: list[SentenceSpan] = []

    def flush() -> None:
        if current:
            spans.append((current[0].start, current[-1].end))

    for sentence in sentences:
        if sentence.end - sentence.start > max_chars:
            # Oversized sentence: flush pending sentences, then hard-split.
            flush()
            current = []
            spans.extend(_hard_split(sentence, max_chars, overlap_chars))
            continue
        if current and sentence.end - current[0].start > max_chars:
            flush()
            current = _overlap_tail(current, overlap_chars)
            # If the overlap tail plus this sentence still overflows, drop
            # tail sentences from the front until it fits.
            while current and sentence.end - current[0].start > max_chars:
                current.pop(0)
        current.append(sentence)
    flush()

    return [
        Chunk(
            id=f"{document.id}::chunk-{index:03d}",
            document_id=document.id,
            title=document.title,
            text=document.text[start:end],
            start_offset=start,
            end_offset=end,
            index=index,
        )
        for index, (start, end) in enumerate(spans)
    ]


def _overlap_tail(sentences: list[SentenceSpan], overlap_chars: int) -> list[SentenceSpan]:
    """Trailing sentences whose combined span fits within overlap_chars."""
    if overlap_chars == 0 or not sentences:
        return []
    tail: list[SentenceSpan] = []
    # The tail's span runs from the candidate sentence to the end of the
    # last sentence. Measuring to the end of the earliest sentence picked
    # so far (tail[-1] while walking backwards) understates the span, so
    # the overlap could grow far beyond overlap_chars.
    tail_end = sentences[-1].end
    for sentence in reversed(sentences):
        if tail_end - sentence.start > overlap_chars:
            break
        tail.append(sentence)
    tail.reverse()
    # Never repeat the entire previous chunk; that would stall progress when
    # a chunk consists of one short sentence.
    if len(tail) == len(sentences):
        tail = tail[1:]
    return tail


def _hard_split(sentence: SentenceSpan, max_chars: int, overlap_chars: int) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    start = sentence.start
    step = max_chars - overlap_chars
    while start < sentence.end:
        end = min(start + max_chars, sentence.end)
        spans.append((start, end))
        if end >= sentence.end:
            break
        start += step
    return spans
