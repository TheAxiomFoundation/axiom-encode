"""Typed number comparison between a quoted excerpt and current source text.

Used only by the source-staleness report (``check-source-staleness
--excerpts``). It never changes a validation verdict.

Numbers are typed before they are compared:

- ``money``: a number after a currency sign (``$1,304.17``);
- ``percent``: a number with ``%`` or the word ``percent`` (``185%`` and
  ``185 percent`` are the same value);
- ``quantity``: any other number;
- ``locator``: a number that places text rather than states an amount: dates
  and times, section and citation references (``3211(a)``, ``273.10``,
  ``9903.01.34``, ``39-22-104``, a number after "section", "part",
  "heading" and similar words), list markers (``(1)``, ``(a)``, a line that
  starts with ``1.``) and years.

Locator shapes are kept local on purpose: the report must not depend on the
gate's structural reading, so a change there cannot change the report.

Only money, percent and quantity tokens are compared. The excerpt is aligned
to the source on its word tokens; numbers and locators between words do not
break the alignment, so PDF line numbers and footnote marks inside the
source are skipped. Up to three leading label words of the excerpt may be
dropped ("MSA: The allowance is $132" aligns with "The allowance is $104").
A ``...`` in the excerpt is a gap: each fragment is aligned in order, and a
result that needed a gap is low confidence.
"""

from __future__ import annotations

import re
from bisect import bisect_right
from dataclasses import dataclass
from typing import Iterator, Sequence

WORD = "word"
MONEY = "money"
PERCENT = "percent"
QUANTITY = "quantity"
LOCATOR = "locator"
COMPARED_KINDS = frozenset({MONEY, PERCENT, QUANTITY})

_MONTH = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?"
    r"|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
)
_AMOUNT = r"\d+(?:,\d{3})*(?:\.\d+)?"
_TOKEN = re.compile(
    "|".join(
        (
            rf"(?P<date>\b{_MONTH}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}}\b"
            rf"|\b{_MONTH}\.?\s+\d{{4}}\b"
            r"|\b\d{1,2}/\d{1,2}/\d{2,4}\b|\b\d{1,2}:\d{2}\b)",
            r"(?P<reference>\b\d+[A-Za-z]?(?:[.\-]\d+[A-Za-z]?)*(?:\([0-9A-Za-z]{1,5}\))+)",
            r"(?P<marker>\((?:\d{1,3}|[a-z]{1,2}|[ivxlc]{1,6}|[A-Z])\))",
            rf"(?P<money>[$£€]\s?{_AMOUNT})",
            rf"(?P<percent>{_AMOUNT}\s?(?:%|percent\b|per\s+cent\b))",
            r"(?P<code>\b\d+(?:\.\d+){2,}[A-Za-z]?\b|\b\d+[A-Za-z]?(?:-\d+[A-Za-z]?)+\b"
            r"|\b\d+[A-Za-z]+\d*\b)",
            rf"(?P<number>{_AMOUNT})",
            r"(?P<word>[^\W\d_]+|§)",
        )
    ),
    re.IGNORECASE,
)
# A number right after one of these words is a locator ("section 3211",
# "part 273.10", "headings 9903.01"), never an amount.
_LOCATOR_WORDS = frozenset(
    {
        "§",
        "act",
        "appendix",
        "article",
        "articles",
        "cfr",
        "ch",
        "chapter",
        "chapters",
        "clause",
        "code",
        "exhibit",
        "form",
        "heading",
        "headings",
        "item",
        "items",
        "law",
        "line",
        "lines",
        "no",
        "note",
        "notes",
        "page",
        "pages",
        "paragraph",
        "paragraphs",
        "part",
        "parts",
        "rule",
        "rules",
        "schedule",
        "sec",
        "section",
        "sections",
        "step",
        "subchapter",
        "subheading",
        "subheadings",
        "subparagraph",
        "subpart",
        "subsection",
        "subsections",
        "table",
        "title",
        "usc",
        "volume",
    }
)
_ELLIPSIS = re.compile(r"\.\s*\.\s*\.|…")
_MAX_LABEL_WORDS = 3
_MIN_ALIGNED_WORDS = 3


@dataclass(frozen=True)
class NumberToken:
    kind: str
    value: str
    text: str


@dataclass(frozen=True)
class NumberComparison:
    """Outcome of comparing an excerpt's amounts with the source.

    ``changed`` is set when every alignment of the excerpt's words in the
    source holds a different amount where the excerpt holds one, and no
    alignment repeats the excerpt's amounts. ``low_confidence`` is set when
    that alignment needed a ``...`` gap. ``changes`` pairs the excerpt's
    amount with the source's amount, as printed.
    """

    changed: bool
    low_confidence: bool
    changes: tuple[tuple[str, str], ...]


NO_CHANGE = NumberComparison(False, False, ())


def _amount_value(text: str) -> str:
    digits = re.sub(r"[^\d.]", "", text.replace(",", ""))
    if "." in digits:
        digits = digits.rstrip("0").rstrip(".")
    return digits.lstrip("0") or "0"


def number_tokens(text: str) -> list[NumberToken]:
    """Typed tokens of ``text`` (words, amounts, locators) in source order."""
    tokens: list[NumberToken] = []
    for match in _TOKEN.finditer(text):
        kind = match.lastgroup
        raw = match.group(0)
        if kind == "word":
            tokens.append(NumberToken(WORD, raw.casefold(), raw))
        elif kind == "money":
            tokens.append(NumberToken(MONEY, _amount_value(raw), raw))
        elif kind == "percent":
            amount = re.match(_AMOUNT, raw)
            value = _amount_value(amount.group(0) if amount else raw)
            tokens.append(NumberToken(PERCENT, value, raw))
        elif kind == "number":
            previous = tokens[-1] if tokens else None
            line_start = text.rfind("\n", 0, match.start()) + 1
            starts_line = not text[line_start : match.start()].strip()
            follows = text[match.end() : match.end() + 1]
            value = _amount_value(raw)
            if (
                (
                    previous is not None
                    and previous.kind == WORD
                    and previous.value in _LOCATOR_WORDS
                )
                or (starts_line and follows in {".", ")"})
                or (re.fullmatch(r"(?:19|20)\d\d", raw) is not None)
            ):
                tokens.append(NumberToken(LOCATOR, raw, raw))
            else:
                tokens.append(NumberToken(QUANTITY, value, raw))
        else:
            tokens.append(NumberToken(LOCATOR, raw, raw))
    return tokens


@dataclass(frozen=True)
class _Fragment:
    words: tuple[str, ...]
    # (gap, token): gap i means after the fragment's i-th word (0-based);
    # gap -1 means before the first word.
    amounts: tuple[tuple[int, NumberToken], ...]


def _fragment(tokens: Sequence[NumberToken]) -> _Fragment:
    words: list[str] = []
    amounts: list[tuple[int, NumberToken]] = []
    for token in tokens:
        if token.kind == WORD:
            words.append(token.value)
        elif token.kind in COMPARED_KINDS:
            amounts.append((len(words) - 1, token))
    return _Fragment(tuple(words), tuple(amounts))


class SourceNumberIndex:
    """Per-segment typed tokens of one source text, built once per unit."""

    def __init__(self, segments: Sequence[str]) -> None:
        self.segments: list[list[NumberToken]] = []
        self.word_positions: list[list[int]] = []
        self.word_values: list[list[str]] = []
        self.first_word: list[dict[str, list[int]]] = []
        for segment in segments:
            tokens = number_tokens(segment)
            positions = [i for i, token in enumerate(tokens) if token.kind == WORD]
            values = [tokens[i].value for i in positions]
            index: dict[str, list[int]] = {}
            for word_index, value in enumerate(values):
                index.setdefault(value, []).append(word_index)
            self.segments.append(tokens)
            self.word_positions.append(positions)
            self.word_values.append(values)
            self.first_word.append(index)

    @classmethod
    def from_text(cls, source_text: str) -> "SourceNumberIndex":
        from axiom_encode.corpus_resolver import split_proof_evidence_text

        return cls(split_proof_evidence_text(source_text))

    def _word_matches(
        self, segment: int, words: Sequence[str], after: int
    ) -> Iterator[int]:
        """Word indexes (>= after) where ``words`` occur contiguously."""
        values = self.word_values[segment]
        starts = self.first_word[segment].get(words[0], ())
        for start in starts[bisect_right(starts, after - 1) :]:
            if list(values[start : start + len(words)]) == list(words):
                yield start

    def _gap_amounts(
        self, segment: int, word_start: int, gap: int
    ) -> list[NumberToken]:
        """Compared tokens in the source gap matching excerpt gap ``gap``."""
        tokens = self.segments[segment]
        positions = self.word_positions[segment]
        if gap < 0:
            end = positions[word_start]
            begin = positions[word_start - 1] + 1 if word_start > 0 else 0
        else:
            begin = positions[word_start + gap] + 1
            following = word_start + gap + 1
            end = positions[following] if following < len(positions) else len(tokens)
        return [token for token in tokens[begin:end] if token.kind in COMPARED_KINDS]


def _compare_amounts(
    fragment: _Fragment,
    index: SourceNumberIndex,
    segment: int,
    word_start: int,
) -> tuple[int, list[tuple[str, str]]]:
    """(amounts compared, differing pairs) for one fragment alignment."""
    compared = 0
    differences: list[tuple[str, str]] = []
    for gap, amount in fragment.amounts:
        candidates = [
            token
            for token in index._gap_amounts(segment, word_start, gap)
            if token.kind == amount.kind
        ]
        if not candidates:
            continue
        compared += 1
        if all(token.value != amount.value for token in candidates):
            differences.append((amount.text, candidates[0].text))
    return compared, differences


def compare_excerpt_numbers(excerpt: str, index: SourceNumberIndex) -> NumberComparison:
    """Compare the excerpt's amounts with the amounts the source prints."""
    pieces = [piece for piece in _ELLIPSIS.split(excerpt) if piece.strip()]
    fragments = [_fragment(number_tokens(piece)) for piece in pieces]
    if not any(fragment.amounts for fragment in fragments):
        return NO_CHANGE
    low_confidence = len(fragments) > 1
    best_change: NumberComparison | None = None
    for label in range(_MAX_LABEL_WORDS + 1):
        first = fragments[0]
        if label:
            if len(first.words) - label < _MIN_ALIGNED_WORDS:
                break
            first = _Fragment(
                first.words[label:],
                tuple(
                    (gap - label, amount)
                    for gap, amount in first.amounts
                    if gap >= label
                ),
            )
        trimmed = [first, *fragments[1:]]
        anchored = [fragment for fragment in trimmed if fragment.words]
        if sum(len(fragment.words) for fragment in anchored) < _MIN_ALIGNED_WORDS:
            continue
        if not any(fragment.amounts for fragment in anchored):
            continue
        any_alignment = False
        for segment in range(len(index.segments)):
            for result in _align(anchored, index, segment):
                any_alignment = True
                compared, differences = result
                if compared and not differences:
                    return NO_CHANGE
                if differences and best_change is None:
                    best_change = NumberComparison(
                        True, low_confidence, tuple(differences)
                    )
        if any_alignment:
            break
    return best_change or NO_CHANGE


def _align(
    fragments: Sequence[_Fragment],
    index: SourceNumberIndex,
    segment: int,
) -> Iterator[tuple[int, list[tuple[str, str]]]]:
    """Each in-order alignment of the fragments in one segment.

    The first fragment may start anywhere; each later fragment is aligned at
    its first occurrence after the previous one (a ``...`` gap).
    """
    head, *rest = fragments
    for start in index._word_matches(segment, head.words, 0):
        compared, differences = _compare_amounts(head, index, segment, start)
        position = start + len(head.words)
        complete = True
        for fragment in rest:
            match = next(index._word_matches(segment, fragment.words, position), None)
            if match is None:
                complete = False
                break
            more, extra = _compare_amounts(fragment, index, segment, match)
            compared += more
            differences.extend(extra)
            position = match + len(fragment.words)
        if complete:
            yield compared, differences


def other_amounts(
    excerpt: str, index: SourceNumberIndex
) -> tuple[tuple[str, str], ...]:
    """For an excerpt the source still prints: amounts printed elsewhere.

    The first alignment of the whole excerpt (no label drop, no gap) whose
    amounts differ from the excerpt's, as (excerpt amount, source amount)
    pairs; empty when every alignment repeats the excerpt's amounts.
    """
    if _ELLIPSIS.search(excerpt):
        return ()
    fragment = _fragment(number_tokens(excerpt))
    if not fragment.amounts or len(fragment.words) < _MIN_ALIGNED_WORDS:
        return ()
    for segment in range(len(index.segments)):
        for _, differences in _align([fragment], index, segment):
            if differences:
                return tuple(differences)
    return ()


def following_amount(excerpt: str, index: SourceNumberIndex) -> str | None:
    """The amount printed right after an excerpt that ends on a word."""
    tokens = number_tokens(excerpt)
    if not tokens or tokens[-1].kind != WORD or _ELLIPSIS.search(excerpt):
        return None
    words = tuple(token.value for token in tokens if token.kind == WORD)
    for segment in range(len(index.segments)):
        for start in index._word_matches(segment, words, 0):
            last = index.word_positions[segment][start + len(words) - 1]
            following = index.segments[segment][last + 1 : last + 2]
            if following and following[0].kind in COMPARED_KINDS:
                return following[0].text
            return None
    return None
