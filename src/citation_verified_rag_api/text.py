"""Text utilities: tokenisation, sentence splitting, term extraction.

Everything here is standard-library only and deterministic. The same
tokenisation is used by retrieval, answering and verification so that scores
are comparable across pipeline stages.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
# A leading minus is part of the number only when it is not glued to a
# preceding word or number, so "-5 degrees" keeps its sign while the
# range "5-10" still yields two positive numbers. The Unicode minus
# (U+2212), common in copied text, is treated the same way. Leading-dot
# decimals (".5") and scientific notation ("1e6") are numbers too; without
# them a claim could state a figure the hard check never even sees.
_NUMBER_RE = re.compile(
    r"(?<![\w.])(?:-|\u2212)?(?:\d[\d,]*(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?%?"
)
_ENTITY_RE = re.compile(r"\b(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+|[A-Z]{2,})\b")

# Function words and question words carry no topical signal for coverage or
# retrieval, so they are excluded from "content words".
STOPWORDS: frozenset[str] = frozenset(
    """
    a an the and or but if then else when while of at by for with about into
    through after over between out against during without before under around
    among is are was were be been being have has had having do does did doing
    would should could ought i you he she it we they them his her its our
    their this that these those am an as so than too very can will just not
    no nor only own same don should now what which who whom whose where why
    how when all any both each few more most other some such from in on to
    """.split()
)

NEGATION_WORDS: frozenset[str] = frozenset(
    {"not", "no", "never", "none", "cannot", "can't", "doesn't", "don't",
     "isn't", "aren't", "wasn't", "weren't", "without", "fails", "fail",
     "failed", "unable", "lack", "lacks", "lacking"}
)

_ABBREVIATIONS = {"dr", "mr", "mrs", "ms", "st", "approx", "etc", "e.g", "i.e",
                  "vs", "fig", "no", "u.s", "u.k"}


@dataclass(frozen=True)
class SentenceSpan:
    """A sentence and its exact offsets in the source text."""

    text: str
    start: int
    end: int


def tokenize(text: str) -> list[str]:
    """Lowercase word/number tokens, punctuation discarded."""
    return _TOKEN_RE.findall(text.lower())


def stem(token: str) -> str:
    """Very small suffix-stripping stemmer for lexical matching.

    Deliberately conservative: it only removes common English inflections so
    that e.g. "irrigates"/"irrigated"/"irrigating" share a stem. It is not a
    substitute for a real stemmer or lemmatiser; it exists so the lexical
    verifier does not fail claims purely on inflection.
    """
    word = token
    for suffix in ("'s", "ingly", "edly", "ing", "edly", "ed", "ies", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            word = word[: -len(suffix)]
            if suffix == "ies":
                word += "y"
            break
    # Collapse a doubled final consonant left by -ing/-ed ("stopped" -> "stop").
    if len(word) >= 4 and word[-1] == word[-2] and word[-1] not in "aeiou":
        word = word[:-1]
    # Drop a silent final -e so "damage"/"damaged" and
    # "originate"/"originates" share a stem.
    if len(word) >= 5 and word.endswith("e"):
        word = word[:-1]
    return word


def content_words(text: str) -> list[str]:
    """Stemmed topical tokens: stopwords and 1-char tokens removed."""
    return [stem(tok) for tok in tokenize(text) if tok not in STOPWORDS and len(tok) > 1]


def content_word_set(text: str) -> set[str]:
    return set(content_words(text))


def split_sentences(text: str) -> list[SentenceSpan]:
    """Split text into sentences with exact source offsets.

    Handles decimal numbers ("3.5 km" does not split), common abbreviations
    ("Dr.", "e.g.") and closing quotes/brackets after terminal punctuation.
    Each returned span satisfies ``span.text == text[span.start:span.end]``.
    """
    spans: list[SentenceSpan] = []
    n = len(text)
    start = 0
    i = 0
    while i < n:
        char = text[i]
        if char in ".!?":
            # Decimal point inside a number is not a sentence boundary.
            if char == "." and 0 < i < n - 1 and text[i - 1].isdigit() and text[i + 1].isdigit():
                i += 1
                continue
            # Abbreviation check: word immediately before the period.
            if char == ".":
                j = i - 1
                while j >= 0 and (text[j].isalpha() or text[j] == "."):
                    j -= 1
                word = text[j + 1 : i].lower()
                if word in _ABBREVIATIONS:
                    i += 1
                    continue
            end = i + 1
            # Absorb closing quotes/brackets.
            while end < n and text[end] in "\"')]}":
                end += 1
            # A boundary needs end-of-text or whitespace next.
            if end >= n or text[end].isspace():
                _append_span(spans, text, start, end)
                start = end
                i = end
                continue
        i += 1
    _append_span(spans, text, start, n)
    return spans


def _append_span(spans: list[SentenceSpan], text: str, start: int, end: int) -> None:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if start < end:
        spans.append(SentenceSpan(text=text[start:end], start=start, end=end))


def extract_numbers(text: str) -> list[str]:
    """Numbers in text, normalised to a canonical form for comparison.

    The same value written differently must compare equal, or the number
    hard check rejects correct claims: "3.50" and "3.5", ".5" and "0.5",
    "1e6" and "1,000,000" all normalise to one form. A trailing "%" is
    kept, so "50%" still differs from a bare "50".
    """
    return [_normalise_number(match) for match in _NUMBER_RE.findall(text)]


def _normalise_number(raw: str) -> str:
    percent = raw.endswith("%")
    cleaned = raw.rstrip("%").replace(",", "").replace("\u2212", "-")
    try:
        value = Decimal(cleaned)
    except InvalidOperation:
        return cleaned + ("%" if percent else "")
    if value == 0:
        value = Decimal(0)  # "-0.0" and "0" are the same figure
    # normalize() strips trailing zeros; format "f" avoids "1E+6" output.
    return format(value.normalize(), "f") + ("%" if percent else "")


def extract_entities(text: str) -> list[str]:
    """Capitalised multi-word phrases and acronyms, in order, de-duplicated.

    This is a cheap stand-in for NER: it catches names like "Indus River"
    and acronyms like "TF-IDF" (as "TF", "IDF" separately is avoided because
    the hyphen breaks the match into two acronyms, which is acceptable for a
    presence check). Single capitalised words are ignored because sentence
    starts make them unreliable.
    """
    seen: dict[str, None] = {}
    for match in _ENTITY_RE.findall(text):
        seen.setdefault(match, None)
    return list(seen)


def has_negation(text: str) -> bool:
    # The n't suffix covers contractions the word list misses ("won't",
    # "wouldn't", "couldn't", "shouldn't", "hasn't", ...): a claim that
    # the dam "won't open" must register as negated against evidence
    # saying it will, or the negation-parity check never fires.
    return any(
        tok in NEGATION_WORDS or tok.endswith("n't") for tok in tokenize(text)
    )
