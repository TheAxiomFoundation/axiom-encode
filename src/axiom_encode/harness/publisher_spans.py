"""Publisher-confirmed positions in a single verified NZ corpus body."""

from __future__ import annotations

import logging
import re
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import takewhile
from typing import NamedTuple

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
# The label that a line without a mark starts with: "2", "(2)", "2 Fly.", "ba", "(be)" or
# "AA", but not "2.5", "2,000", "be" or "A", which can be words.
_LABEL_OF_A_LINE = re.compile(
    r"\(([0-9A-Za-z]{1,5})\)"
    r"|([0-9]+[A-Z]*|[ivx]{2,}[a-d]?|[a-z][a-d]?|[A-Z][A-H])[).:]?(?:\s|\Z)"
)
# Labels below such a line aren't those of the row: "After section 9(4), insert:" or
# "applies as if it read:", but not "is found by adding these amounts:".
_LAW_WORD = r"(?:section|paragraph|clause|part|schedule|definition)s?\b"
_NAMED_PROVISION = (
    r"(?:(?:sub)?(?:section|paragraph|clause|part)|schedule|regulation|rule|article)s? "
    r"\(?(?:[0-9]|(?-i:[A-Z]{1,3}\b)|[a-z]{1,3}\))"
)
_QUOTES_LAW = re.compile(
    r"\b(?:insert|substitut(?:e[sd]?|ing)\b|replac(?:e[sd]?|ing)\b.*\b(?:with|by)\b"
    rf"|amended (?:as|to)\b|add(?:s|ed|ing)?\b.*{_LAW_WORD}"
    # An example, or wording that is read into another provision.
    rf"|(?<!\bfor )examples?\b|worded\b|as if (?:it|{_NAMED_PROVISION}\S*)"
    r" (?:were written|provided|said|stated|required)\b"
    r"|as if the following\b|the following (?:in place|instead) of\b"
    rf"|{_NAMED_PROVISION}.* as follows\W*\Z"
    r"|(?:following|these) (?:words?|wording|text)\W*\Z"
    rf"|(?:following (?:new )?(?:sub)?{_LAW_WORD}|add(?: the following)?"
    r"|(?:is|are) added|read(?:s|ing)?(?: as follows)?)\W*\Z)",
    re.IGNORECASE,
)
# The start of the quoted words behind the colon: "by the following: \u201cThe notice".
_OPENS_A_QUOTATION = re.compile(r"([:\u2014])\s*[\"'\u2018\u201c][^\"\u201d]*\Z")
# These need no colon or dash at the end of the line.
_ANNOUNCES_LAW = re.compile(
    rf"\b(?:following|new) (?:sub)?{_LAW_WORD}.* (?:is|are) "
    r"(?:inserted|substituted|added)\b.*[.]\Z"
    r"|\breplaced (?:with|by) (?:this|these|the following)\b"
    rf"|{_NAMED_PROVISION}.* (?:as follows[.]\Z|(?:is|are) set out below\W*\Z)",
    re.IGNORECASE,
)
# "Example", "Example 1\u2014Kites", "This example shows" or "For example, a claim\u2014".
_EXAMPLE = re.compile(
    r"\A(?:(?:worked|an|this|the following) )?(?:example|illustration)s?\b"
    r"|\bis an (?:example|illustration) of\b"
    r"|(?:\A|[.] )(?:for|by way of) (?:example|illustration)\b.*[:\u2014]\Z",
    re.IGNORECASE,
)
# A letter below a formula or a column heading may name a variable or a row.
_FORMULA_OR_TABLE = re.compile(
    r"\b(?:where|in which)[\s:,—-]*\Z|\bformula\s*[:,—-]?\Z"
    r"|\b[a-z]\s*[-+×÷*/=−]\s*(?:\(|[a-z]\b|\d)"
    r"|\btable\b|^\w[^.;:—]*(?:\t|  |\|)\s*\w[^.;:—]*\Z"
    r"|^(?:item|description|class|type|licence|category)\b.*\b(?:fee|amount|rate)\b"
    r"|^(?:fee|amount|rate)(?:\s*\([^)]*\))?\Z",
    re.IGNORECASE,
)
_ENDS_AN_ITEM = re.compile(r"(?:[;.\]]|[;,] (?:and|or|but))\Z")
_DASH, _TWO_LEVELS = "\u2014", "can be read at two levels"
_BELOW_AN_OPENING = "stands below words that open another list or a quotation"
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
    # Whether a label needed one of the `_Habits`.
    has_a_habit: bool = False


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
    number is a subsection, small letters below it are its paragraphs, and
    small roman numerals below a paragraph are its subparagraphs. `_Habits`
    reads what else New Zealand's labels do. One label that is repeated, goes
    back, shares its line with other text while another label doesn't, or fits
    two levels refuses the whole row. One number by itself proves no list,
    since it can be the row's own number.
    """

    text = marks.body.strip()
    if any(not 0 <= start < end <= len(text) for start, end in marks.labels):
        return MarkedOutline(refusal="a label lies outside the text")
    alone = [_alone_on_line(text, start, end) for start, end in marks.labels]
    if not any(alone):
        return MarkedOutline(refusal="no label stands alone on its line")
    habits = _Habits(text, marks.labels)
    last, seen = habits.last, habits.seen
    numeral: tuple[int, str] | None = None
    placed: list[tuple[tuple[str, ...], int, int, tuple[int, str] | None]] = []
    needs_a_habit, doubt = False, habits.other_text
    for index, (start, end) in enumerate(marks.labels):
        token = text[start:end]
        # The refusal is shown to people and to the reviewer: keep it short.
        shown = f"label `{token[:20]}` at character {start}"
        if not alone[index]:
            return MarkedOutline(refusal=f"{shown} isn't alone on its line")
        kinds = _MARKED_NUMBER, _MARKED_LETTERS, _MARKED_CAPITALS
        if not any(kind.fullmatch(token) for kind in kinds[: max(2, len(last))]):
            return MarkedOutline(
                refusal=f"{shown} is no number, small letter or small roman numeral"
            )
        levels = [
            level
            for level, previous in enumerate([*last, None][:4])
            if _comes_next(level, previous, numeral, token)
            and (*last[:level], token) not in seen
        ]
        needs_a_habit = needs_a_habit or levels not in ([0], [1], [2])
        level = habits.level(index, levels, numeral)
        if isinstance(level, str):
            return MarkedOutline(refusal=f"{shown} {level}")
        if reason := habits.doubt(index, level, numeral):
            doubt = doubt or f"{shown} {reason}"
        if level < 3:
            following = _next_roman(numeral, token) or _order(2, token)
            numeral = following if level == 2 else None
        last[level:] = [token]
        seen.add(tuple(last))
        placed.append((tuple(last), start, end, numeral if level == 2 else None))
    if needs_a_habit and doubt:
        return MarkedOutline(refusal=doubt)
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
    return MarkedOutline(tuple(reversed(parts)), has_a_habit=needs_a_habit)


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


class _Words(NamedTuple):
    """How the words between two labels end."""

    # A dash or a colon that opens a list of the label above, or ; if an item or the
    # first line of its words ends before.
    opening: str
    # The last stop, colon or dash that ends a line, and the end of the last line.
    stop: str
    end: str


class _Habits:
    """Four habits of New Zealand's labels, and what speaks against each (#2986).

    A repealed label is missing (1, 3, 3A), one ahead of the first has two letters
    (1, 1AA, 1A), i follows h, and capitals stand below a numeral. A row that needs
    one of them gets no outline if any of its labels has a second reading, or can
    belong to quoted law or an example. Any other row reads as it did before.
    """

    def __init__(self, text: str, labels: Sequence[tuple[int, int]]) -> None:
        self._starts = [start for start, _end in labels]
        self._tokens = [text[start:end] for start, end in labels]
        # The reader keeps the path of the label above and all paths so far here.
        self.last: list[str] = []
        self.seen: set[tuple[str, ...]] = set()
        self.other_text = ""
        marked, unmarked = {*self._starts}, set()
        opening = stop = end = sentence = words = ""
        possible_data = ""
        above: dict[int, _Words] = {}
        for line in re.finditer(r"\S[^\r\n]*", text):
            if line.start() in marked:
                label = line.group().strip()
                # Lead-ins and items end with a stop, column headings don't.
                if label in ("a", "A") and end not in (":", ",", _DASH):
                    if not _ENDS_AN_ITEM.search(words):
                        possible_data = words[-40:]
                if possible_data and re.fullmatch(r"[a-zA-Z]", label):
                    self.other_text = (
                        f"labels below `{possible_data}` can be of other text"
                    )
                possible_data = ""
                # A label without words of its own opens the list below it.
                above[line.start()] = _Words(opening or _DASH, stop, end)
                opening = stop = end = sentence = words = ""
                continue
            words = line.group().rstrip().replace("\u2013", _DASH)
            if _FORMULA_OR_TABLE.search(words[-300:]):
                possible_data = words[-40:]
            if found := _LABEL_OF_A_LINE.match(words):
                unmarked.add(found[found.lastindex])
            # A lead-in can run over two lines. Its last 300 characters are enough.
            sentence = f"{sentence} {words}"[-300:]
            lead_in, opens = sentence, (":", _DASH)
            if not lead_in.endswith(opens):
                lead_in = _OPENS_A_QUOTATION.sub(r"\1", lead_in)
            quotes = lead_in.endswith(opens) and _QUOTES_LAW.search(lead_in)
            if quotes or _EXAMPLE.search(words) or _ANNOUNCES_LAW.search(words[-300:]):
                if line.start() < self._starts[-1]:
                    self.other_text = (
                        f"labels below `{words[-40:]}` can be of other text"
                    )
            # Only the first line below a label can open a list of its own.
            end = words[-1]
            opening = ";" if opening or _ENDS_AN_ITEM.search(words) else end
            if end in (".", ";", ":", _DASH):
                stop, sentence = end, ""
        self._above = [above.get(start, _Words("", "", "")) for start in self._starts]
        # The labels that lines hold without a mark, in the order of each level.
        self._unmarked = [
            sorted((at, label) for label in unmarked if (at := _order(level, label)))
            for level in range(4)
        ]

    def doubt(self, index: int, level: int, numeral: tuple[int, str] | None) -> str:
        """What speaks against the place of a label in a row with a habit, or nothing."""

        token, above = self._tokens[index], self._above[index]
        if level < len(self.last) and above.end == _DASH:
            # The letters of a list can go on below its closing words.
            if level == 0 or above.opening == _DASH:
                return _BELOW_AN_OPENING
        place = _order(level, token)
        if place and (held := self._held(level, place, (place[0] + 1, ""))):
            return f"comes before `{held}`, which has no mark"
        if token == "v":
            # Below t and numerals up to iv, v is the next one, or u is missing.
            two_levels = numeral is not None and "t" <= self.last[1] < "v"
        else:
            two_levels = level == 2 and token == "i" and self._level_of_i(index) != 2
        return _TWO_LEVELS if two_levels else ""

    def level(
        self, index: int, levels: Sequence[int], numeral: tuple[int, str] | None
    ) -> int | str:
        """The level of a label, by a habit if none comes next, or why it has none."""

        token, last, seen = self._tokens[index], self.last, self.seen
        if levels in ([0], [1], [2]):
            return levels[0]
        if levels == [3]:
            if token == "A" and self._above[index].opening == ";":
                return "stands below the end of an item, so nothing opens its list"
            return 3
        if levels:
            return token == "i" and self._level_of_i(index) or _TWO_LEVELS
        if token == "aa" and len(last) == 1:
            # Ahead of a, which has to follow in the same subsection.
            labels = self._tokens[index:]
            if "a" in takewhile(lambda label: not label[0].isdigit(), labels):
                return 1
        for level, previous in enumerate(last[:3]):
            path = *last[:level], token
            if path in seen:
                continue
            if previous[:-1] == token and token[-1] in "aA":
                # 1A after 1AA and 1AB, which were inserted ahead of it.
                if (*path[:-1], token + token[-1]) in seen:
                    return level
            then = numeral if level == 2 else _order(level, previous)
            now = _order(level, token)
            if not then or not now or then >= now:
                continue
            if level == 1 and token[0] in "ivx":
                return _TWO_LEVELS
            stop = self._above[index].stop
            if stop == _DASH or stop == ":" and level == 0:
                return _BELOW_AN_OPENING
            held = self._held(level, then, now)
            if level == 1:
                # A numeral below g can itself be the letter i.
                below = (x for x in "ivx" if (*last[:2], x) in seen)
                held = held or next((x for x in below if previous < x < token), "")
            if not held:
                return level
            return f"skips `{held}`, which another line of the row holds"
        return "is repeated or out of order"

    def _level_of_i(self, index: int) -> int | None:
        """2 for the first numeral below a letter, 1 for the letter after h, or None.

        Below g it can be the letter too, if h is missing. The next label and the words
        above have to agree, and no line may hold a label between without its mark.
        """

        letter, opening = self.last[1], self._above[index].opening
        if letter >= "i":
            return None if opening == ";" else 2
        below = "".join(self._tokens[index + 1 : index + 2])
        if letter >= "g" and opening == ":" == self._above[index - 1].opening:
            # The items above end with a colon too, so it opens no list.
            opening = ";"
        if below == "ii" and self._above[index + 1].end == _DASH:
            # The i opens a list, so that ii is a part of it.
            return None
        if opening == _DASH and letter[0] != "h" or below == "ii" and opening != ";":
            if letter < "g" or not self._held(1, (ord(letter[0]), ""), (ord("i"), "a")):
                return 2
        elif below == "j" or below[:1].isdigit() and opening != ":":
            if opening != _DASH and not self._held(2, (1, ""), (5, "")):
                return 1
        return None

    def _held(self, level: int, then: tuple[int, str], now: tuple[int, str]) -> str:
        """A label between two places that a line holds without a mark, or nothing."""

        unmarked = self._unmarked[level]
        at = bisect_right(unmarked, (then, "~"))
        return next(
            (label for place, label in unmarked[at : at + 1] if place < now), ""
        )


def _comes_next(
    level: int, previous: str | None, numeral: tuple[int, str] | None, token: str
) -> bool:
    if level == 0:
        return token[0].isdigit() and _number_follows(previous, token)
    if level == 2:
        return _next_roman(numeral, token) is not None
    first = "a" if level == 1 else "A"
    return (
        token == first if previous is None else _suffix_follows(previous, token, first)
    )


def _order(level: int, token: str) -> tuple[int, str] | None:
    """Where a label stands in the order of its level: 2, 2A, 2AA, 2B, 3."""

    if (found := _PLACES[level].fullmatch(token)) is None:
        return None
    value = (int, ord, _NUMERALS.get, ord)[level](found[1])
    return None if value is None else (value, found[2])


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


# Numbers, letters, numerals and capitals, with the letters of an inserted label.
_PLACES = (
    _MARKED_NUMBER,
    re.compile(r"([a-z])([a-h]*)"),
    re.compile(r"([ivx]+)([a-h]*)"),
    re.compile(r"([A-Z])([A-H]*)"),
)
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
