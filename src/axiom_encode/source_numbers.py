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

Only money, percent and quantity tokens are compared. A bare number in a
table cell (right after a ``|``) is compared with money and quantities alike.

The excerpt is split into pieces at ``;`` and ``...``; each piece is checked
on its own against every place its words occur in the unit. Words are
aligned on word tokens, so numbers and locators between source words (PDF
line numbers, footnote marks) do not break an alignment; up to three leading
label words of a piece may be dropped ("MSA: The allowance is $132" aligns
with "The allowance is $104"). At the edges of a piece the excerpt's amount
counts as present when the run of amounts beside the words holds it (a row
with several year columns); the reported source amount is the one at the
same position, so a reported pair never mixes columns.

A piece reports a change only when one of its amounts is absent, at the
same place, from every occurrence of its words in the unit. An amount
printed elsewhere (another row, a history sentence, another limit) does
not count. A change found in an excerpt that has a ``...`` gap is low confidence.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterator, Sequence

WORD = "word"
MONEY = "money"
PERCENT = "percent"
QUANTITY = "quantity"
LOCATOR = "locator"
CELL = "cell"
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
            r"|\b\d+[A-Za-z]+\d*\b|\b[A-Za-z]{1,4}-\d+[A-Za-z]?\b"
            r"|\b[A-Za-z]+\d+[A-Za-z\d]*\b)",
            r"(?P<cell>\|)",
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
        "category",
        "class",
        "grade",
        "group",
        "level",
        "size",
        "tier",
        "type",
        "zone",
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
_PIECE_SPLIT = re.compile(r"\.\s*\.\s*\.|…|;")
_MAX_LABEL_WORDS = 3
_MIN_ALIGNED_WORDS = 3


@dataclass(frozen=True)
class NumberToken:
    kind: str
    value: str
    text: str
    # A bare number that opens a table cell ("| 535"): its unit is set by
    # the column, so it compares with money and quantities alike.
    cell: bool = False


@dataclass(frozen=True)
class NumberComparison:
    """Outcome of comparing an excerpt's amounts with the source.

    ``changed`` is set when some piece of the excerpt (split at ``;`` and
    ``...``) aligns with the source and one of its amounts is absent, at
    the same place, from every occurrence of the piece's words.
    ``low_confidence`` is set when the excerpt has a ``...`` gap. ``changes`` pairs the excerpt's amount
    with the source amount at the same place, as printed.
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
                cell = text[: match.start()].rstrip().endswith("|")
                tokens.append(NumberToken(QUANTITY, value, raw, cell))
        elif kind == "cell":
            tokens.append(NumberToken(CELL, raw, raw))
        else:
            tokens.append(NumberToken(LOCATOR, raw, raw))
    return tokens


def _compatible(excerpt: NumberToken, source: NumberToken) -> bool:
    if excerpt.kind == source.kind:
        return True
    pair = {excerpt.kind, source.kind}
    if pair == {MONEY, QUANTITY}:
        return excerpt.cell or source.cell
    return False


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

    def occurrences(self, words: Sequence[str]) -> Iterator[tuple[int, int]]:
        """Every (segment, word index) where ``words`` occur contiguously."""
        for segment, values in enumerate(self.word_values):
            for start in self.first_word[segment].get(words[0], ()):
                if values[start : start + len(words)] == list(words):
                    yield segment, start

    def gap_amounts(
        self,
        segment: int,
        word_start: int,
        gap: int,
        size: int,
        rank: int | None = 0,
    ) -> list[NumberToken]:
        """Compared tokens in the source gap matching excerpt gap ``gap``.

        Inside the words, every amount between the two words. At the edges,
        with a ``rank``, the amount at that position counted away from the
        words (the source amount shown beside the excerpt's): so a reported
        pair never mixes table columns. With ``rank=None``, the whole run of
        amounts up to the next (or previous) word, for the presence test: a
        row that prints several columns still holds the excerpt's value.
        """
        tokens = self.segments[segment]
        positions = self.word_positions[segment]
        if gap < 0:
            begin = positions[word_start - 1] + 1 if word_start > 0 else 0
            span = tokens[begin : positions[word_start]]
            amounts = [token for token in span if token.kind in COMPARED_KINDS]
            if rank is None:
                return amounts
            return [amounts[-1 - rank]] if rank < len(amounts) else []
        begin = positions[word_start + gap] + 1
        following = word_start + gap + 1
        end = positions[following] if following < len(positions) else len(tokens)
        amounts = [token for token in tokens[begin:end] if token.kind in COMPARED_KINDS]
        if gap < size - 1 or rank is None:
            return amounts
        return [amounts[rank]] if rank < len(amounts) else []


@dataclass(frozen=True)
class _Piece:
    words: tuple[str, ...]
    # (gap, token): gap i means after the piece's i-th word (0-based);
    # gap -1 means before the first word.
    amounts: tuple[tuple[int, NumberToken], ...]


def _piece(tokens: Sequence[NumberToken]) -> _Piece:
    words: list[str] = []
    amounts: list[tuple[int, NumberToken]] = []
    for token in tokens:
        if token.kind == WORD:
            words.append(token.value)
        elif token.kind in COMPARED_KINDS:
            amounts.append((len(words) - 1, token))
    return _Piece(tuple(words), tuple(amounts))


def _edge_ranks(piece: _Piece) -> list[int]:
    """Each amount's position in its edge gap, counted away from the words."""
    last = len(piece.words) - 1
    ranks: list[int] = []
    seen_after = 0
    leading = sum(1 for gap, _ in piece.amounts if gap < 0)
    seen_before = 0
    for gap, _ in piece.amounts:
        if gap < 0:
            ranks.append(leading - 1 - seen_before)
            seen_before += 1
        elif gap == last:
            ranks.append(seen_after)
            seen_after += 1
        else:
            ranks.append(0)
    return ranks


def _without_label(piece: _Piece, label: int) -> _Piece:
    return _Piece(
        piece.words[label:],
        tuple((gap - label, amount) for gap, amount in piece.amounts if gap >= label),
    )


def _piece_changes(piece: _Piece, index: SourceNumberIndex) -> list[tuple[str, str]]:
    """Amounts of one piece that no occurrence of its words prints."""
    for label in range(_MAX_LABEL_WORDS + 1):
        candidate = _without_label(piece, label) if label else piece
        if len(candidate.words) < _MIN_ALIGNED_WORDS or not candidate.amounts:
            return []
        occurrences = list(index.occurrences(candidate.words))
        if not occurrences:
            continue
        size = len(candidate.words)
        # Per occurrence, the compatible source amounts at each excerpt gap.
        ranks = _edge_ranks(candidate)
        readings = [
            [
                [
                    token
                    for token in index.gap_amounts(segment, start, gap, size, rank)
                    if _compatible(amount, token)
                ]
                for (gap, amount), rank in zip(candidate.amounts, ranks)
            ]
            for segment, start in occurrences
        ]
        # Report against the occurrence that repeats most of the piece's
        # other amounts (the same row or clause), first in source order.
        best = max(
            range(len(readings)),
            key=lambda number: (
                sum(
                    any(token.value == amount.value for token in tokens)
                    for (_, amount), tokens in zip(candidate.amounts, readings[number])
                ),
                -number,
            ),
        )
        changes: list[tuple[str, str]] = []
        for position, (gap, amount) in enumerate(candidate.amounts):
            # The amount is unchanged when any occurrence of the piece's words
            # prints it at the same place (at an edge: anywhere in the run of
            # amounts beside the words). An amount printed elsewhere in the
            # unit (another row, a history sentence, another limit) does not
            # count.
            if any(
                _compatible(amount, token) and token.value == amount.value
                for segment, start in occurrences
                for token in index.gap_amounts(segment, start, gap, size, None)
            ):
                continue
            shown = readings[best][position] or next(
                (reading[position] for reading in readings if reading[position]),
                [],
            )
            if shown:
                changes.append((amount.text, shown[0].text))
        return changes
    return []


def _pieces(excerpt: str) -> list[_Piece]:
    return [
        _piece(number_tokens(text))
        for text in _PIECE_SPLIT.split(excerpt)
        if text.strip()
    ]


def compare_excerpt_numbers(excerpt: str, index: SourceNumberIndex) -> NumberComparison:
    """Compare the excerpt's amounts with the amounts the source prints."""
    changes = [
        change for piece in _pieces(excerpt) for change in _piece_changes(piece, index)
    ]
    if not changes:
        return NO_CHANGE
    return NumberComparison(True, bool(_ELLIPSIS.search(excerpt)), tuple(changes))


def other_amounts(
    excerpt: str, index: SourceNumberIndex
) -> tuple[tuple[str, str], ...]:
    """For an excerpt the source still prints: other amounts with its words.

    For each piece, the first occurrence of its words (no label drop) whose
    amounts differ from the piece's, as (excerpt amount, source amount)
    pairs; empty when every occurrence repeats the piece's amounts.
    """
    if _ELLIPSIS.search(excerpt):
        return ()
    for piece in _pieces(excerpt):
        if not piece.amounts or len(piece.words) < _MIN_ALIGNED_WORDS:
            continue
        for segment, start in index.occurrences(piece.words):
            differences: list[tuple[str, str]] = []
            for (gap, amount), rank in zip(piece.amounts, _edge_ranks(piece)):
                candidates = [
                    token
                    for token in index.gap_amounts(
                        segment, start, gap, len(piece.words), rank
                    )
                    if _compatible(amount, token)
                ]
                if candidates and all(
                    token.value != amount.value for token in candidates
                ):
                    differences.append((amount.text, candidates[0].text))
            if differences:
                return tuple(differences)
    return ()


def following_amount(excerpt: str, index: SourceNumberIndex) -> str | None:
    """The amount printed right after an excerpt that ends on a word."""
    tokens = number_tokens(excerpt)
    if not tokens or tokens[-1].kind != WORD or _PIECE_SPLIT.search(excerpt):
        return None
    words = tuple(token.value for token in tokens if token.kind == WORD)
    for segment, start in index.occurrences(words):
        last = index.word_positions[segment][start + len(words) - 1]
        following = index.segments[segment][last + 1 : last + 2]
        if following and following[0].kind in COMPARED_KINDS:
            return following[0].text
        return None
    return None
