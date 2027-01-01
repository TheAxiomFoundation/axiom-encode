"""Publisher-confirmed positions in a single verified NZ corpus body."""

from __future__ import annotations

import logging
import re
from bisect import bisect_right
from dataclasses import dataclass

from axiom_encode.corpus_resolver import (
    PROOF_EVIDENCE_SEGMENT_SEPARATOR,
    CorpusResolutionError,
    LocalCorpusRelease,
    resolve_local_corpus_source,
)

logger = logging.getLogger(__name__)

NZ_INCOME_TAX_ACT = "nz/statute/act/public/2007/0097/"

_DISCHARGING_KINDS = {"label", "citation", "extref", "intref", "leg-title"}
_LINE_BREAK_THEN_AN = re.compile(r"[\r\n]\s*an", re.IGNORECASE)
_REFERENCE_WITH_AN = re.compile(r"(?P<number>\d+)(?: +| *(?:\r\n?|\n) *)[aA]n\b")
_NUMBERED_LABEL = re.compile(r"\d+[A-Z]*")
_APPLICATION_HEADING = re.compile(
    r"(?:When|How and when) (?:(?:this|these) )?"
    r"(?:section|subpart|part|regulation|clause|schedule)s? appl(?:y|ies)[ \t]*\r?\n"
)

# Four digits are more than any provision has, and keep `int` cheap.
_MARKED_NUMBER = re.compile(r"([1-9][0-9]{0,3})([A-Z]*)")
_MARKED_LETTERS = re.compile(r"[a-z]+")
_ROMAN_DIGITS = (
    (1000, "m"),
    (900, "cm"),
    (500, "d"),
    (400, "cd"),
    (100, "c"),
    (90, "xc"),
    (50, "l"),
    (40, "xl"),
    (10, "x"),
    (9, "ix"),
    (5, "v"),
    (4, "iv"),
    (1, "i"),
)


@dataclass(frozen=True)
class MarkedPart:
    """One subsection, paragraph or subparagraph that the label marks prove.

    ``start:marker_end`` is the label and ``start:end`` the whole part, up to
    the next label of its own or a higher level, at positions in the stripped
    body.
    """

    path: tuple[str, ...]
    start: int
    marker_end: int
    end: int
    # The value and inserted letters of a subparagraph: (2, "a") for iia.
    numeral: tuple[int, str] | None = None


@dataclass(frozen=True)
class MarkedOutline:
    """All parts of a row in order, or none and the ``refusal`` that says why."""

    parts: tuple[MarkedPart, ...] = ()
    refusal: str = ""


@dataclass(frozen=True)
class PublisherSpans:
    """Checked marks of one row, at positions in its stripped body.

    ``ranges`` are the disjoint outermost marks that excuse a number, and
    ``labels`` are all `label` marks, nested ones included. ``body`` is the
    exact stored body, kept for binding. The publisher marks every label but
    not every reference, so a number outside the marks, or in a row whose
    list is empty, can still be a reference.
    """

    citation_path: str
    body: str
    ranges: tuple[tuple[int, int], ...]
    labels: tuple[tuple[int, int], ...]
    # The publisher marks some headings only, so a line without a mark can be one.
    headings: tuple[tuple[int, int], ...] = ()
    # A nested reference can end at the number even when its outer mark continues.
    references: tuple[tuple[int, int], ...] = ()

    def covers(self, start: int, end: int) -> bool:
        index = bisect_right(self.ranges, start, key=lambda span: span[0]) - 1
        return index >= 0 and start < end <= self.ranges[index][1]

    def is_label_read_with_an(self, source_text: str, start: int, end: int) -> bool:
        """Whether `start:end` is a label joined to the next line's word "An".

        The extractor reads `1`, a line break and `An` as the French duration
        "1 an". No other next word counts, so `4`, a line break and `Week`
        keeps its demand of 28 days. Real labels often stand before "An" and
        hardly ever before "Week", so the exception stays with the one word.
        The cost is that a file for such a label must name a 28 that the text
        does not state. A later "four weeks" is not the reason: with the
        label excused, `_publisher_recall_view` would still find it.
        """

        return any(
            label_start <= start < label_end < end
            and _LINE_BREAK_THEN_AN.fullmatch(source_text, label_end, end) is not None
            for label_start, label_end in self.labels
        )

    def is_reference_read_with_an(self, source_text: str, start: int, end: int) -> bool:
        """Does one reference end with the number in this reading of 'an'?"""

        match = _REFERENCE_WITH_AN.match(source_text, start)
        return (
            match is not None
            and match.end() == end
            and marked_nz_row(self.citation_path, self, text=source_text)
            and any(
                left <= start and right == match.end("number")
                for left, right in self.references
            )
        )

    def application_heading(self) -> tuple[int, int] | None:
        """Where a heading like "When this section applies" stands, if first.

        Such a heading says that the numbered text tells when the provision
        applies, and states no condition itself. The publisher's kind
        `heading` marks examples and some other headings, but none of this form
        in the release of 22 December 2026, so the first label mark places it:
        a number alone on its line, right below the heading.
        """

        if not self.labels:
            return None
        text = self.body.strip()
        start, end = self.labels[0]
        if (
            _NUMBERED_LABEL.fullmatch(text, start, end) is None
            or text[end : end + 1] not in {"\n", "\r"}
            or _APPLICATION_HEADING.fullmatch(text, 0, start) is None
        ):
            return None
        return 0, start

    def numbered_label_count(self) -> int:
        """How many labels are a number, alone on their line or not."""

        text = self.body.strip()
        return sum(
            _NUMBERED_LABEL.fullmatch(text, start, end) is not None
            for start, end in self.labels
        )

    def matches(self, citation_path: str, text: str) -> bool:
        if not citation_path.startswith("nz/"):
            return False
        if citation_path != self.citation_path:
            reason = "citation mismatch"
        elif text == self.body:
            return True
        elif PROOF_EVIDENCE_SEGMENT_SEPARATOR in text:
            reason = "appended source history"
        else:
            reason = "body mismatch"
        logger.warning("Refused publisher_spans for %s: %s", citation_path, reason)
        return False


def marked_nz_row(
    citation_path: str, marks: PublisherSpans | None, *, text: str | None = None
) -> bool:
    """The path starts with nz/ and the same row has at least one publisher mark.

    The corpus reader binds the stored body before stripping it. Readers with
    the whole stripped text can also check it here. A checked empty list is
    useful to the existing outline and recall readers but supplies no mark.
    """
    return (
        citation_path.startswith("nz/")
        and marks is not None
        and marks.citation_path == citation_path
        and bool(marks.ranges or marks.headings)
        and (text is None or marks.body.strip() == text)
    )


def marked_outline(marks: PublisherSpans) -> MarkedOutline:
    """The numbered subsections of a row and what is below them, from its marks.

    Every label has to take the one place that the legal order leaves it: a
    number is a subsection, small letters below it are its paragraphs, and
    small roman numerals below a paragraph are its subparagraphs. One label
    that is repeated, leaves a gap, shares its line with other text while
    another label doesn't, or fits two levels refuses the whole row. One
    number by itself proves no list, since it can be the row's own number.
    """

    text = marks.body.strip()
    if any(not 0 <= start < end <= len(text) for start, end in marks.labels):
        return MarkedOutline(refusal="a label lies outside the text")
    alone = [_alone_on_line(text, start, end) for start, end in marks.labels]
    if not any(alone):
        return MarkedOutline(refusal="no label stands alone on its line")
    number: str | None = None
    letter: str | None = None
    roman: tuple[int, str] | None = None
    placed: list[tuple[tuple[str, ...], int, int, tuple[int, str] | None]] = []
    for (start, end), stands_alone in zip(marks.labels, alone, strict=True):
        token = text[start:end]
        # The refusal is shown to people and to the reviewer: keep it short.
        shown = f"label `{token[:20]}` at character {start}"
        if not stands_alone:
            return MarkedOutline(refusal=f"{shown} isn't alone on its line")
        if _MARKED_NUMBER.fullmatch(token):
            if not _number_follows(number, token):
                return MarkedOutline(refusal=f"{shown} is repeated or out of order")
            number, letter, roman = token, None, None
            path = (token,)
        elif _MARKED_LETTERS.fullmatch(token):
            is_letter = number is not None and (
                token == "a" if letter is None else _suffix_follows(letter, token, "a")
            )
            next_roman = None if letter is None else _next_roman(roman, token)
            if is_letter and next_roman is not None:
                return MarkedOutline(refusal=f"{shown} can be read at two levels")
            if is_letter:
                letter, roman = token, None
                path = (number, token)
            elif next_roman is not None:
                roman = next_roman
                path = (number, letter, token)
            else:
                return MarkedOutline(refusal=f"{shown} is repeated or out of order")
        else:
            return MarkedOutline(
                refusal=f"{shown} is no number, small letter or small roman numeral"
            )
        placed.append((path, start, end, roman))
    if sum(len(path) == 1 for path, *_ in placed) < 2:
        return MarkedOutline(refusal="fewer than two numbered labels")

    parts: list[MarkedPart] = []
    # The nearest later label at each level or above it.
    ends = [len(text)] * 3
    for path, start, marker_end, numeral in reversed(placed):
        level = len(path) - 1
        parts.append(MarkedPart(path, start, marker_end, ends[level], numeral))
        ends[level:] = [start] * (3 - level)
    for part in reversed(parts):
        if unmarked := _unmarked_insertion(text, part):
            return MarkedOutline(
                refusal=f"`{unmarked}` below label `{part.path[-1]}` has no mark"
            )
    return MarkedOutline(parts=tuple(reversed(parts)))


def _alone_on_line(text: str, start: int, end: int) -> bool:
    while start and text[start - 1] not in "\r\n":
        start -= 1
        if not text[start].isspace():
            return False
    while end < len(text) and text[end] not in "\r\n":
        if not text[end].isspace():
            return False
        end += 1
    return True


def _suffix_follows(previous: str, token: str, first: str) -> bool:
    """Whether inserted letters come next: B, then BA, BB, C.

    An insertion adds a letter to the label that it follows. The Income Tax
    Act 2007 starts with B (2, 2B), other Acts with A (2, 2A), so both count.
    """

    if not token:
        return False
    last = len(token) - 1
    if token[:last] == previous:
        return ord(token[last]) - ord(first) in (0, 1)
    return (
        len(token) <= len(previous)
        and token[:last] == previous[:last]
        and ord(token[last]) == ord(previous[last]) + 1
    )


def _number_follows(previous: str | None, token: str) -> bool:
    if previous is None:
        return token == "1"
    (old, old_letters), (new, letters) = (
        _MARKED_NUMBER.fullmatch(label).groups() for label in (previous, token)
    )
    if new == old:
        return _suffix_follows(old_letters, letters, "A")
    return not letters and int(new) == int(old) + 1


def _roman(value: int) -> str:
    numeral = ""
    for size, digits in _ROMAN_DIGITS:
        while value >= size:
            numeral += digits
            value -= size
    return numeral


def _next_roman(previous: tuple[int, str] | None, token: str) -> tuple[int, str] | None:
    """The value and inserted letters of a numeral that comes next (iia after ii)."""

    if previous is None:
        return (1, "") if token == "i" else None
    value, letters = previous
    if token == _roman(value + 1):
        return value + 1, ""
    base = _roman(value)
    inserted = token[len(base) :]
    if token.startswith(base) and _suffix_follows(letters, inserted, "a"):
        return value, inserted
    return None


def _unmarked_insertion(text: str, part: MarkedPart) -> str:
    """An inserted label, such as 2A below 2, alone on its line without a mark.

    Below a subsection every inserted label of its number counts, in any order.
    The next plain number, letter or numeral can't count here: the items of a
    formula are letters without a mark, and a table holds numbers.
    """

    return next(
        (
            line.strip()
            for line in re.split(r"[\r\n]", text[part.marker_end : part.end])
            if _is_insertion_after(part, line.strip())
        ),
        "",
    )


def _is_insertion_after(part: MarkedPart, token: str) -> bool:
    label = part.path[-1]
    if len(part.path) == 1:
        found, current = map(_MARKED_NUMBER.fullmatch, (token, label))
        return found is not None and found[2] != "" and found[1] == current[1]
    if len(part.path) == 2:
        return (
            len(token) > 1
            and _MARKED_LETTERS.fullmatch(token) is not None
            and _suffix_follows(label, token, "a")
        )
    following = _next_roman(part.numeral, token)
    return following is not None and following[1] != ""


def parse_publisher_spans(
    raw: object, *, body: str, citation_path: str
) -> PublisherSpans:
    """Validate the entire row in stored Unicode code points before projecting."""

    if not isinstance(raw, list):
        raise ValueError("expected a list")
    entries: list[tuple[int, int, str]] = []
    for entry in raw:
        if not isinstance(entry, list) or len(entry) != 3:
            raise ValueError("expected a three-element list")
        start, end, kind = entry
        if type(start) is not int or type(end) is not int:
            raise ValueError("offsets must be integers")
        if not isinstance(kind, str) or (
            kind != "heading" and kind not in _DISCHARGING_KINDS
        ):
            raise ValueError("unknown kind")
        if not 0 <= start < end <= len(body):
            raise ValueError("empty, reversed or out-of-range span")
        if entries and (start, end, kind) < entries[-1]:
            raise ValueError("unsorted spans")
        entries.append((start, end, kind))

    # Open outer intervals first for equal starts. Check headings too, even
    # though only a reference or label within a heading can excuse a number.
    lead = len(body) - len(body.lstrip())
    active_ends: list[int] = []
    ranges: list[tuple[int, int]] = []
    for start, end, kind in sorted(entries, key=lambda item: (item[0], -item[1])):
        while active_ends and start >= active_ends[-1]:
            active_ends.pop()
        if active_ends and end > active_ends[-1]:
            raise ValueError("crossing spans")
        active_ends.append(end)
        if kind in _DISCHARGING_KINDS and (not ranges or start - lead >= ranges[-1][1]):
            # Never merge adjacent intervals. A number straddling them stays.
            ranges.append((start - lead, end - lead))
    return PublisherSpans(
        citation_path=citation_path,
        body=body,
        ranges=tuple(ranges),
        labels=tuple(
            (start - lead, end - lead)
            for start, end, kind in entries
            if kind == "label"
        ),
        headings=tuple(
            (start - lead, end - lead)
            for start, end, kind in entries
            if kind == "heading"
        ),
        references=tuple(
            (start - lead, end - lead)
            for start, end, kind in entries
            if kind not in {"heading", "label"}
        ),
    )


def corpus_publisher_spans(
    corpus_citation_path: str, release: object
) -> PublisherSpans | None:
    """Read marks only from the signed provisions artifact.

    Encode's source attestation selects the citation. As in validate, resolve
    that citation against the release instead of trusting a caller's dict.

    ``None`` means that no marks apply and the text reading decides alone. A
    New Zealand row that states a refusal, a composed body and a slice are
    logged with the reason, whether or not a list is present. A whole row
    without either key was never checked and is not logged.
    """

    if not corpus_citation_path.startswith("nz/") or not isinstance(
        release, LocalCorpusRelease
    ):
        return None
    try:
        source = resolve_local_corpus_source(corpus_citation_path, release)
    except (CorpusResolutionError, OSError, TypeError, ValueError):
        return None
    record = source.selected_record
    if record is None:
        return None
    metadata = record.metadata
    try:
        if "publisher_spans_refused" in metadata:
            reason = metadata["publisher_spans_refused"]
            raise ValueError(str(reason or "").strip() or "no reason given")
        if source.component_rows:
            raise ValueError("composed body has no single row coordinate system")
        if source.slice_required:
            raise ValueError("slice start is unknown")
        if "publisher_spans" not in metadata:
            return None
        return parse_publisher_spans(
            metadata["publisher_spans"],
            body=source.body,
            citation_path=corpus_citation_path,
        )
    except ValueError as exc:
        logger.warning("Refused publisher_spans for %s: %s", corpus_citation_path, exc)
        return None
