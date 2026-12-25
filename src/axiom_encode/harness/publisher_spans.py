"""Publisher-confirmed positions in a single verified NZ corpus body."""

from __future__ import annotations

import logging
import re
from bisect import bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import takewhile
from operator import itemgetter

from axiom_encode.corpus_resolver import (
    PROOF_EVIDENCE_SEGMENT_SEPARATOR,
    CorpusResolutionError,
    LocalCorpusRelease,
    resolve_local_corpus_source,
)

logger = logging.getLogger(__name__)

_DISCHARGING_KINDS = {"label", "citation", "extref", "intref", "leg-title"}
_LINE_BREAK_THEN_AN = re.compile(r"[\r\n]\s*an", re.IGNORECASE)
_NUMBERED_LABEL = re.compile(r"\d+[A-Z]*")
_APPLICATION_HEADING = re.compile(
    r"(?:When|How and when) (?:(?:this|these) )?"
    r"(?:section|subpart|part|regulation|clause|schedule)s? appl(?:y|ies)[ \t]*\r?\n"
)

# Four digits are more than any provision has, and keep `int` cheap.
_MARKED_NUMBER = re.compile(r"([1-9][0-9]{0,3})([A-Z]*)")
_MARKED_LETTERS = re.compile(r"[a-z]+")
_MARKED_CAPITALS = re.compile(r"[A-Z]+")
# The label of a line without a mark: "2", "2.", "(2)", "2 Fly.", "b" or "b now.", but
# not "2 kites" or "it". An inserted one ends in a to d, since "of" and "it" are words.
_LABEL_OF_A_LINE = re.compile(
    r"\(?(?:([0-9]+[A-Z]*)(?=\)|\.?(?:\Z|\s+[A-Z(]))"
    r"|([a-z]|[ivx]{2,}[a-d]?)(?=\)|\.?(?:\Z|\s))|([a-z][a-d])(?=\)|\.?\Z))"
)
# "After section 8(2), insert:". The labels below it can be those of quoted law.
_AMENDS = re.compile(
    r"\b(?:(?:add|amend|insert)(?:s|ed|ing)?|(?:replac|substitut)(?:es?|ed|ing))\b",
    re.IGNORECASE,
)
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


# For subsections, paragraphs and subparagraphs: each label with its place in the order.
_LabelsInOrder = list[list[tuple[tuple[int, str], str]]]


@dataclass(frozen=True)
class MarkedPart:
    """One subsection or a part of it, at most four levels deep, that the marks prove.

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


def marked_outline(marks: PublisherSpans) -> MarkedOutline:
    """The numbered subsections of a row and what is below them, from its marks.

    Every label has to take the one place that the legal order leaves it: a
    number is a subsection, small letters below it are its paragraphs, small
    roman numerals below a paragraph are its subparagraphs, and capitals below a
    numeral are the level under that. One label that is repeated, goes back,
    shares its line with other text while another label doesn't, or fits two
    levels refuses the whole row. So does one that skips a label which another
    line of the row holds. One number by itself proves no list, since it can be
    the row's own number.
    """

    text = marks.body.strip()
    if any(not 0 <= start < end <= len(text) for start, end in marks.labels):
        return MarkedOutline(refusal="a label lies outside the text")
    alone = [_alone_on_line(text, start, end) for start, end in marks.labels]
    if not any(alone):
        return MarkedOutline(refusal="no label stands alone on its line")
    tokens = [text[start:end] for start, end in marks.labels]
    unmarked, quoted_from = _unmarked_lines(text, marks.labels)
    # The labels so far of each open list: numbers, letters, numerals, capitals.
    lists: list[dict[str, None]] = []
    numeral: tuple[int, str] | None = None
    placed: list[tuple[tuple[str, ...], int, int, tuple[int, str] | None]] = []
    for index, ((start, end), token) in enumerate(
        zip(marks.labels, tokens, strict=True)
    ):
        # The refusal is shown to people and to the reviewer: keep it short.
        shown = f"label `{token[:20]}` at character {start}"
        if not alone[index]:
            return MarkedOutline(refusal=f"{shown} isn't alone on its line")
        level = _level_of(index, tokens, lists, numeral, unmarked, start > quoted_from)
        if isinstance(level, str):
            return MarkedOutline(refusal=f"{shown} {level}")
        if level < 3:
            numeral = _next_roman(numeral, token) or _order(2, token)
            numeral = numeral if level == 2 else None
        del lists[level + 1 :]
        if level == len(lists):
            lists.append({})
        lists[level][token] = None
        path = tuple(next(reversed(labels)) for labels in lists)
        placed.append((path, start, end, numeral if level == 2 else None))
    if sum(len(path) == 1 for path, *_ in placed) < 2:
        return MarkedOutline(refusal="fewer than two numbered labels")

    parts: list[MarkedPart] = []
    # The nearest later label at each level or above it.
    ends = [len(text)] * 4
    for path, start, marker_end, numeral in reversed(placed):
        level = len(path) - 1
        parts.append(MarkedPart(path, start, marker_end, ends[level], numeral))
        ends[level:] = [start] * (4 - level)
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


def _level_of(
    index: int,
    tokens: Sequence[str],
    lists: Sequence[Mapping[str, None]],
    numeral: tuple[int, str] | None,
    unmarked: _LabelsInOrder,
    below_quoted_law: bool,
) -> int | str:
    """The level of a label, 0 for a subsection, or why the row has no outline.

    The label comes next in one open list or starts a new one. If it does neither,
    it can skip labels that were repealed, or come after those that were inserted
    ahead of it, but never where a second reading or a lost mark is possible.
    """

    token = tokens[index]
    last = [next(reversed(labels)) for labels in lists]
    levels = [
        level
        for level, previous in enumerate([*last, None][:4])
        if _comes_next(level, previous, numeral, token)
    ]
    following = tokens[index + 1] if index + 1 < len(tokens) else ""
    if len(levels) == 2 and token == "i":
        # Below h this is the next letter or the first numeral. A line "ii" without
        # a mark leaves that open.
        if following == "ii":
            levels = levels[1:]
        elif not _held_label(2, "i", "iii", unmarked, ()) and (
            following == "j" or _MARKED_NUMBER.fullmatch(following)
        ):
            levels = levels[:1]
    if token == "aa" and len(lists) == 1:
        # Inserted ahead of a, which has to follow in the same subsection.
        own = takewhile(
            lambda label: not _MARKED_NUMBER.fullmatch(label), tokens[index:]
        )
        levels = [1] if "a" in own else []
    elif not levels:
        levels = [
            level
            for level, previous in enumerate(last)
            if _skips_labels(level, previous, numeral, token)
            or _comes_after_its_insertions(previous, token, lists[level])
        ]
        if len(levels) == 1:
            (level,) = levels
            deeper = [label for labels in lists[level + 1 :] for label in labels]
            if held := _held_label(level, last[level], token, unmarked, deeper):
                return f"skips `{held}`, which a line of the row holds"
            if below_quoted_law:
                return "skips a label and can belong to quoted law"
    if len(levels) > 1:
        return "can be read at two levels"
    if levels and (levels[0] == len(lists) or token not in lists[levels[0]]):
        return levels[0]
    kinds = (_MARKED_NUMBER, _MARKED_LETTERS, _MARKED_CAPITALS)[: 2 + (len(lists) > 2)]
    if any(kind.fullmatch(token) for kind in kinds):
        return "is repeated or out of order"
    return "is no number, small letter or small roman numeral"


def _comes_next(
    level: int, previous: str | None, numeral: tuple[int, str] | None, token: str
) -> bool:
    if level == 0:
        return _MARKED_NUMBER.fullmatch(token) is not None and _number_follows(
            previous, token
        )
    if level == 2:
        return _next_roman(numeral, token) is not None
    first, kind = ("a", _MARKED_LETTERS) if level == 1 else ("A", _MARKED_CAPITALS)
    if kind.fullmatch(token) is None:
        return False
    return (
        token == first if previous is None else _suffix_follows(previous, token, first)
    )


def _comes_after_its_insertions(
    previous: str, token: str, labels: Mapping[str, None]
) -> bool:
    """Whether 1A comes after 1AA, 1AB. A label ahead of the first gets two letters.

    That 1AA can come after 1 needs no rule: it skips 1A, as if that were repealed.
    """

    return token[-1] in "aA" and previous[:-1] == token and token + token[-1] in labels


def _skips_labels(
    level: int, previous: str, numeral: tuple[int, str] | None, token: str
) -> bool:
    if level == 1:
        # A second list i, ii below one paragraph is no paragraph i, ii.
        as_numeral = _order(2, token)
        if token[0] == "i" or as_numeral and len(token) - len(as_numeral[1]) > 1:
            return False
    then, now = numeral if level == 2 else _order(level, previous), _order(level, token)
    return then is not None and now is not None and then < now


def _held_label(
    level: int,
    previous: str,
    token: str,
    unmarked: _LabelsInOrder,
    deeper: Sequence[str],
) -> str | None:
    """A label between two of its level that another line of the row holds."""

    then, now = _order(level, previous), _order(level, token)
    at = bisect_right(unmarked[level], then, key=itemgetter(0))
    lines = [*unmarked[level][at : at + 1]]
    lines += [(_order(level, label), label) for label in deeper]
    return next((label for place, label in lines if place and then < place < now), None)


def _order(level: int, token: str) -> tuple[int, str] | None:
    """Where a label stands in the order of its level: 2, 2A, 2AA, 2B, 3.

    Capitals have no place here, so none of them may be missing.
    """

    if level == 0:
        found = _MARKED_NUMBER.fullmatch(token)
        return None if found is None else (int(found[1]), found[2])
    if _MARKED_LETTERS.fullmatch(token) is None:
        return None
    if level == 1:
        return ord(token[0]), token[1:]
    # The longest numeral at its start: iva is iv and a, not i and va.
    for end in range(len(token), 0, -1):
        if token[:end] in _NUMERALS:
            return _NUMERALS[token[:end]], token[end:]
    return None


def _unmarked_lines(
    text: str, labels: Sequence[tuple[int, int]]
) -> tuple[_LabelsInOrder, int]:
    """The labels that lines hold without a mark, and where the row quotes law."""

    marked = {start for start, _end in labels}
    unmarked: set[str] = set()
    quoted_from = len(text)
    for line in re.finditer(r"\S[^\r\n]*", text):
        words = line.group().rstrip()
        if line.start() not in marked and (found := _LABEL_OF_A_LINE.match(words)):
            unmarked.add(found[found.lastindex])
        if words.endswith((":", "\u2014")) and _AMENDS.search(words):
            quoted_from = min(quoted_from, line.start())
    places = [
        sorted((place, label) for label in unmarked if (place := _order(level, label)))
        for level in range(3)
    ]
    return places, quoted_from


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


# No list of subparagraphs is longer. Of the letters, only i, v and x are here.
_NUMERALS = {_roman(value): value for value in range(1, 40)}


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
    if len(part.path) in (2, 4):
        first, kind = ("a", _MARKED_LETTERS), ("A", _MARKED_CAPITALS)
        first, kind = first if len(part.path) == 2 else kind
        return (
            len(token) > 1
            and kind.fullmatch(token) is not None
            and _suffix_follows(label, token, first)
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
