"""One definition of an encode unit, for the planner and for the queue builders.

Three definitions were in use: the package builder (``encode_queue/build.py``:
one size band for every row), the Tier 1 pool builder (a band by source class,
a long row replaced by its child rows) and the delivery planner (every row
with text, parents and children). They gave three different sizes for the
same program. This module is the one definition.

A unit is the largest corpus row inside the size limits. The rows in scope are
the rows with text at or under the cited paths. Each row gets one state:

``unit``          inside the limits, and no unit above it in scope is shown to
                  hold its text
``covered``       a unit above it in scope is shown to hold its text
``split_parent``  over the limit, and its text is shown to be in the rows under
                  it in scope: they are judged in its place
``needs_split``   over the limit, and its text is not shown to be in the rows
                  under it: no unit can carry it
``short_unit``    under the floor, and no unit is shown to hold its text: it
                  is owed as a unit of its own
``act_page``      amending instructions only (see below); not owed

The total of a program (``owed``) is its units, its ``needs_split`` rows, its
``short_unit`` rows and its ``parent_residue_unproven_heading`` rows. A rule in a long row is law that the program owes,
also while no unit can carry it (decided 2026-12-21). A long row gives its
place to the rows under it only with proof (decided 2026-12-22): ``text``
gives its full text, and after the texts of the rows directly under it are
taken out of it (each at one place of its own), NOTHING is left but paragraph
marks such as "(a)" at the start of a piece or directly before a row. There
is no exception for a heading or a lead-in: on real rows both were found to
hold rules (the first sentence of a rule recorded as a heading; a lead-in
that is the operator of the rows under it).

Every other long row is owed, and the rows under it are judged too. Where the
text that is left is only headings or lead-ins, the total counts the long row
one time too many; that is the price of never dropping a rule. To show the
size of this, a long row is ``parent_residue_unproven_heading`` when all the
text that is left is pieces of at most 12 words with no digit, each directly
before a row under it. That state only sorts owed rows for reports: it is in
the total and it is not a row for the corpus to split. Every other long row
is ``needs_split``. An ``act_page`` under a long row holds none of it. The
few words of a short row are taken out only at the paragraph mark of that
row. Without ``text`` nothing can be shown: every long row is ``needs_split``.

A short row never leaves the total without proof (decided 2026-12-22): it is
``covered`` only when ``text`` gives its full text and the full text of a
unit above it, and the text of that unit contains the text of the short row as a whole
clause (white space runs count as one space). The match starts the unit text
or follows ".", ";", ":" or a long dash (or ", or" / "; and" in a list), and
the paragraph mark of the short row itself, such as "(1)", stands directly
before the place or starts the text of the row. It ends with one of those marks, or at the end of the unit
text, or right before a paragraph mark. No "." joins it to more of a number.
One place in the unit text covers one short row: a second row needs a place of
its own, unless one of the two rows is above the other. A short row with no
letter and no digit is never shown as held. ``short_covered`` lists the
covered short rows with their unit. Without ``text`` every short row is a
``short_unit``. ``counts()`` reports both groups.

"Largest row" takes the body of a parent row to hold the text of the rows
under it. That holds for the sections of a statute; it does not hold for a
title page above a whole code. So a row at or over the floor is ``covered``
only when the full text of a unit above it contains its full text, not cut
inside a word, a number or a clause, at a place that no other row uses. The
place must be the place of the row itself: it starts the unit text, or the
text of the row starts with its own paragraph mark (the last part of its path,
such as "(1)"), or that mark is the last paragraph mark before the place. A
mark that a reference names, such as "subsection (c)", is not the mark of the
row. Plain words between the mark and the place, a heading or a condition, are
in the paragraph of the row, and the unit carries them. They end with a clause
end when the text of the row starts with a small letter or a digit. Not every
place of another paragraph is seen: "paragraph (1), (2), or (3)", "section 5 (c)"
and "provided in (c)" are read as marks of the row, only the last part of its path
is compared, and a text that starts the unit is not asked for its mark. Where no
unit above it holds its text, the row is judged on its own, by the states
above, and as a unit it can hold the rows under it. Without ``text`` nothing
can be shown: each such row is judged on its own.

Every row is held by the nearest unit above it that has a free place for it,
so that a place in a unit further up stays free for a row that has no other.
Curly and straight quotation marks count as the same sign.

An ``act_page`` is a row that only tells how to change other text. The state
is given by the row text alone, never by its document or path, and only when
the WHOLE text is structural instructions (``is_act_page``): each sentence
repeals or strikes a named section or paragraph, or gives it a new
designation. A sentence that inserts or adds text, gives text "to read", has
quoted text, a date or any other clause makes the row a normal row: it stays
owed. A row is judged only when ``text`` gives its full text (its length
is the size on record) and only when no unit holds it: in a
unit it is part of that unit like any other row. With no text no row is an
``act_page``. An ``act_page`` is not a unit and covers no row: the rows under
it are judged on their own.

A cited path that has no text of its own, also when rows under it have text
(they are in scope as usual), is held by the nearest ancestor row
with text, no higher than three path segments (jurisdiction, source class,
document). When that row is inside the limits it is a unit and the cited path
is in ``held``. A holder under the floor is in scope too and is in ``held``:
it is a ``short_unit``. When the holder is over the limit, or is an
``act_page``, or there is no such row, no unit carries the cited path: it is
in ``not_carried`` (with the row that holds it) or in ``missing`` (the corpus
has no row for it). The rows under a long holder are not in scope: nobody
cited them.

The queue builders keep their own checks on top of this definition (heading
skip, target path, already on main).

Size limits. The floor and the limit by source class are below. Change a limit
only with a measured clean-rate table: the limits follow the share of attempts
that end as a clean candidate, by size band, latest outcome per citation
(measured 2026-12-20, attempts in brackets):

==================  ============  ===========  ===========  ============
source class        150-1,500     1,500-2,500  2,500-3,000  over 3,000
==================  ============  ===========  ===========  ============
manual, guidance    56% (5,530)   29% (1,251)  36% (186)    no attempts
statute, regulation 32% (1,841)   4% (205)     0% (26)      0% (18)
==================  ============  ===========  ===========  ============
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Iterable, Mapping

from .scope import CorpusUnits

UNIT = "unit"
COVERED = "covered"
SPLIT_PARENT = "split_parent"
NEEDS_SPLIT = "needs_split"
SHORT_UNIT = "short_unit"
ACT_PAGE = "act_page"
UNPROVEN_PARENT = "parent_residue_unproven_heading"
STATES = (
    UNIT,
    COVERED,
    SPLIT_PARENT,
    NEEDS_SPLIT,
    SHORT_UNIT,
    ACT_PAGE,
    UNPROVEN_PARENT,
)

# The rule for ``act_page``: every sentence is one of these structural
# instructions on a named part, and nothing else is in the row.
_PART = (
    r"(?:sub)?(?:sections?|paragraphs?|parts?|chapters?|clauses?|articles?|"
    r"titles?|divisions?|subdivisions?|items?)"
)
# a paragraph mark: "(a)", "(2)", "(iv)", "(AA)"; a word or an amount is not one
# (each text matches one alternative only, so a failed match takes linear time)
_MARK = r"\((?:\d{1,3}|[A-Za-z]{1,2}|(?-i:[ivxlc]{3,6}|[IVXLC]{3,6}))\)"
# the name of a part is a number, one letter, a roman numeral or marks: no word
_NAME = (
    rf"(?:\d+[A-Za-z]?(?:[.\-]\d+[A-Za-z]?)*|(?-i:[IVXLC]{{2,}})|[A-Za-z])(?:{_MARK})*"
    rf"|(?:{_MARK})+"
)
_JOIN = r"(?:\s*,\s*(?:(?:and|or)\s+)?|\s+(?:and|or|through|to)\s+)"
_OF = r"(?:\s+of\s+(?:this|the|that|such)\s+(?:act|code|" + _PART + r"))*"
_REF = rf"{_PART}\s+(?:{_NAME})(?:{_JOIN}(?:{_NAME}))*{_OF}"
ACT_SENTENCE = re.compile(
    rf"(?:{_REF})\s+(?:is|are)\s+(?:hereby\s+)?(?:further\s+)?"
    rf"(?:repealed|stricken|redesignated\s+as\s+(?:{_REF})|"
    rf"amended\s+by\s+striking\s+(?:{_REF}))",
    re.IGNORECASE,
)


def is_act_page(body: str) -> bool:
    """Whether the whole of ``body`` is structural amending instructions."""
    sentences = [part.strip() for part in re.split(r"[.;]\s+|[.;]$", body.strip())]
    sentences = [part for part in sentences if part]
    return bool(sentences) and all(ACT_SENTENCE.fullmatch(part) for part in sentences)


_STRAIGHT = str.maketrans("\u2018\u2019\u201c\u201d", "''\"\"")


def _spaced(body: str) -> str:
    """``body`` with single spaces and with straight quotation marks."""
    return " ".join(body.translate(_STRAIGHT).split())


_END_MARKS = ".;:\u2014"  # the end of a clause; a long dash ends a heading
# what stands before a whole clause: the start of the text or a clause end,
# then paragraph marks; or ", or" / "; and" with at least one paragraph mark
_OPENS = re.compile(
    rf"(?:(?:^|[.;:\u2014])\s*(?P<marks>(?:{_MARK}\s*)*)"
    rf"|[,;]\s*(?:and|or)\s*(?P<listed>(?:{_MARK}\s*)+))$"
)
_MARK_NEXT = re.compile(rf"\s+{_MARK}")
_ABBREVIATION = re.compile(r"(?:^|[\s.(])[A-Za-z]\.$")  # "U.S.", "No. 5" is not
Span = tuple[int, int, str]  # start, end and the row that uses the place


def _related(one: str, other: str) -> bool:
    return one.startswith(other + "/") or other.startswith(one + "/")


def _free(at: int, end: int, row: str, taken: list[Span]) -> bool:
    """No other row uses this place, except a row above or under ``row``."""
    return all(
        end <= start or stop <= at or _related(row, user) for start, stop, user in taken
    )


def _opens(lead: str, touches: bool, needle: str, row: str) -> bool:
    """Whether a whole clause can start after ``lead`` (white space cut off)."""
    found = _OPENS.search(lead)
    if not found:
        return False
    marks = re.findall(_MARK, found.group("marks") or found.group("listed") or "")
    # the place is the place of this row: its own paragraph mark stands directly
    # before the place or starts its text
    own = "(" + row.rsplit("/", 1)[-1] + ")"
    if not (marks[-1:] == [own] or needle.startswith(own)):
        return False
    if lead[-1:] in ".:" and touches:  # "10:30", "12.5", ".50"
        return False
    if lead[-1:] in ".," and needle[0].isdigit():
        return False
    return not _ABBREVIATION.search(lead)


def _closes(needle: str, tail: str) -> bool:
    """Whether a whole clause ends where ``needle`` ends."""
    if needle[-1] == "\u2014":
        return True
    if needle[-1] in _END_MARKS:
        return tail[:1] in ("", " ") and not _ABBREVIATION.search(needle)
    return not tail.strip() or bool(_MARK_NEXT.match(tail))


def _clause_place(needle: str, hay: str, row: str, taken: list[Span]) -> Span | None:
    """The first free place where ``needle`` stands in ``hay`` as a whole clause."""
    if not re.search(r"[0-9A-Za-z]", needle):
        return None
    at = hay.find(needle)
    while at >= 0:
        end = at + len(needle)
        touches = at > 0 and hay[at - 1] != " "
        if (
            _opens(hay[:at].rstrip(), touches, needle, row)
            and _closes(needle, hay[end:])
            and _free(at, end, row, taken)
        ):
            return (at, end, row)
        at = hay.find(needle, at + 1)
    return None


# what stands before a mark that a reference names: "section 5(c)", "subsection
# (c)", "paragraph (1) or (2)"; the mark of a paragraph never stands there
_REFERS = re.compile(
    rf"(?:\w|\b{_PART}\s+|{_MARK}\s+(?:and|or|through|to)\s+)(?:{_MARK})*$",
    re.IGNORECASE,
)


def _own_place(lead: str, needle: str, row: str) -> bool:
    """Whether the place after ``lead`` is in the paragraph of ``row`` itself."""
    own = "(" + row.rsplit("/", 1)[-1] + ")"
    if not lead.strip():
        return True
    if needle.startswith(own):  # the text of the row starts with its mark
        return not _REFERS.search(lead[-80:])
    at = lead.rfind(own)
    while at >= 0 and _REFERS.search(lead[max(0, at - 80) : at]):
        at = lead.rfind(own, 0, at)
    start = at + len(own)
    if at < 0 or lead[start:].lstrip().startswith(","):
        return False
    # a mark that no reference names opens the paragraph of another row
    return all(
        _REFERS.search(lead[max(0, mark.start() - 80) : mark.start()])
        for mark in re.compile(_MARK).finditer(lead, start)
    )


_GOES_ON = re.compile(r",(?: (?:and|or))?$")  # a row that ends inside a list


def _uncut(lead: str, needle: str, tail: str) -> bool:
    """Whether no word, number or clause is cut where ``needle`` starts and ends."""
    if lead and lead[-1] not in " \u2014":
        return False
    # plain words before a capital letter can be a heading; before a small
    # letter or a digit they are a part of the same clause ("10 500")
    before = lead.rstrip()[-1:]
    if before not in ").;:\u2014" and (needle[0].islower() or needle[0].isdigit()):
        return False
    if not tail.strip() or _MARK_NEXT.match(tail) or _closes(needle, tail):
        return True
    return tail[0] == " " and bool(_GOES_ON.search(needle))


def _text_place(needle: str, hay: str, row: str, taken: list[Span]) -> Span | None:
    """The first free place of ``row`` where ``needle`` stands uncut in ``hay``."""
    at = hay.find(needle) if needle else -1
    while at >= 0:
        end = at + len(needle)
        lead = hay[:at]
        if (
            _uncut(lead, needle, hay[end:])
            and _own_place(lead, needle, row)
            and _free(at, end, row, taken)
        ):
            return (at, end, row)
        at = hay.find(needle, at + 1)
    return None


UNPROVEN_HEADING_WORDS = 12


def _residue(
    parent: str,
    children: list[tuple[str, str]],
    short: set[str] = frozenset(),
    parent_row: str = "",
) -> list[tuple[str, str]]:
    """The text of ``parent`` outside its child texts, in pieces.

    ``children`` are (row, text). Each child text is taken out at one place
    of its own, the longest first. The few words of a short row (``short``)
    prove a place only with the paragraph mark of that row at the place: its
    text starts with the mark, or the mark stands directly before it. A piece
    comes with the row whose text
    stands directly after it ("" for the piece after the last child).
    Paragraph marks of the long row and of the next row are taken out at the
    ends of a piece.
    """
    parent_marks = {"(" + part + ")" for part in parent_row.split("/")[2:]}
    taken: list[tuple[int, int, str]] = []
    resume: dict[str, int] = {}  # where the search for an equal text goes on
    for row, child in sorted(children, key=lambda item: len(item[1]), reverse=True):
        at = parent.find(child, resume.get(child, 0)) if child else -1
        while at >= 0:
            end = at + len(child)
            mark = "(" + row.rsplit("/", 1)[-1] + ")"
            marked = (
                row not in short
                or child.startswith(mark)
                or parent[max(0, at - len(mark) - 1) : at].rstrip().endswith(mark)
            )
            if marked and all(end <= a or b <= at for a, b, _ in taken):
                taken.append((at, end, row))
                resume[child] = end
                break
            at = parent.find(child, at + 1)
    pieces, last = [], 0
    for start, stop, row in sorted(taken):
        pieces.append((parent[last:start], row))
        last = stop
    pieces.append((parent[last:], ""))
    # a paragraph mark stands at the start of a piece or directly before a row;
    # brackets inside a piece, such as "thirty (30) days", are text
    return [(_own_marks_off(piece, parent_marks, row), row) for piece, row in pieces]


def _own_marks_off(piece: str, parent_marks: set[str], row: str) -> str:
    """``piece`` without the paragraph marks at its ends that name a known row.

    Such a mark is a mark of the long row itself, of a row above it, or of
    the row that stands after the piece.
    Any other text in brackets, such as "(30)" or "(blind)", is text.
    """
    known = set(parent_marks)
    if row:
        known |= {"(" + part + ")" for part in row.split("/")[2:]}
    words = piece.split()
    while words and words[0] in known:
        words.pop(0)
    while words and words[-1] in known:
        words.pop()
    return " ".join(words)


def _has_text(piece: str) -> bool:
    """Any sign but white space and plain punctuation is text ("%", "+", "$")."""
    return any(not char.isspace() and char not in ".,;:\u2014" for char in piece)


def _parent_state(
    parent: str, children: list[tuple[str, str]], short: set[str], row: str
) -> str:
    """The state of a long row, from its text outside the rows under it."""
    pieces = _residue(parent, children, short, row)
    if len(pieces) < 2:  # no row under it has a place in its text
        return NEEDS_SPLIT
    left = [(piece, row) for piece, row in pieces if _has_text(piece)]
    if not left:
        return SPLIT_PARENT
    # owed in each case; the group only says what the text looks like
    looks_like_heading = all(
        row
        and len(piece.split()) <= UNPROVEN_HEADING_WORDS
        and not any(char.isdigit() for char in piece)
        for piece, row in left
    )
    return UNPROVEN_PARENT if looks_like_heading else NEEDS_SPLIT


STATUTE = "statute"
REGULATION = "regulation"
OTHER = "manual"  # manuals, guidance and every other source class


@dataclass(frozen=True)
class SizeLimits:
    """Characters of body text a unit can have, by source class."""

    floor: int = 150
    statute: int = 1500
    regulation: int = 1500
    other: int = 3000  # manuals, guidance and every other source class

    def limit_of(self, citation: str) -> int:
        kind = source_class(citation)
        if kind == STATUTE:
            return self.statute
        if kind == REGULATION:
            return self.regulation
        return self.other


DEFAULT_LIMITS = SizeLimits()


def source_class(citation: str) -> str:
    """The source class of a citation path: its second segment."""
    parts = citation.split("/")
    kind = parts[1] if len(parts) > 1 else ""
    return kind if kind in (STATUTE, REGULATION) else OTHER


HOLDER_MIN_SEGMENTS = 3  # jurisdiction / source class / document


def _ancestors(citation: str, least: int = 1) -> Iterable[str]:
    parts = citation.split("/")
    for size in range(len(parts) - 1, least - 1, -1):
        yield "/".join(parts[:size])


@dataclass
class EncodeUnits:
    """The state of every row in scope, and the cited paths with no row."""

    states: dict[str, str] = field(default_factory=dict)
    held: dict[str, str] = field(default_factory=dict)  # cited path -> its unit
    not_carried: dict[str, str] = field(default_factory=dict)  # -> long holder
    missing: list[str] = field(default_factory=list)
    short_covered: dict[str, str] = field(default_factory=dict)  # row -> unit

    def of(self, state: str) -> set[str]:
        return {path for path, value in self.states.items() if value == state}

    @property
    def units(self) -> set[str]:
        return self.of(UNIT)

    @property
    def needs_split(self) -> set[str]:
        return self.of(NEEDS_SPLIT)

    @property
    def short_units(self) -> set[str]:
        return self.of(SHORT_UNIT)

    @property
    def act_pages(self) -> set[str]:
        return self.of(ACT_PAGE)

    @property
    def owed(self) -> set[str]:
        """The total of a program: units, long rows and short rows on their own."""
        return (
            self.units | self.needs_split | self.short_units | self.of(UNPROVEN_PARENT)
        )

    def counts(self) -> dict[str, int]:
        """Rows by state; ``short_covered`` is the short rows in ``covered``."""
        found = Counter(self.states.values())
        out = {state: found.get(state, 0) for state in STATES}
        out["short_covered"] = len(self.short_covered)
        return out


def encode_units(
    corpus: CorpusUnits,
    paths: Iterable[str],
    limits: SizeLimits = DEFAULT_LIMITS,
    text: Mapping[str, str] | None = None,
) -> EncodeUnits:
    """Judge the corpus rows at or under ``paths`` against ``limits``.

    ``text`` gives the body text of rows by citation path. It is needed to
    show that a unit holds a row and to find an ``act_page``. A row
    with no text there is judged as if nothing can be shown.
    """
    result = EncodeUnits()
    bodies = text or {}

    def sized(row: str) -> bool:
        return limits.floor <= corpus.chars[row] <= limits.limit_of(row)

    def has_text(row: str) -> bool:
        return corpus.chars.get(row, 0) > 0

    def full(row: str) -> str | None:
        """The text of the row, only when it is the full text on record."""
        body = bodies.get(row)
        if isinstance(body, str) and corpus.chars[row] in (
            len(body),
            len(body.strip()),
        ):
            return body
        return None

    def act(row: str) -> bool:
        # only the full text of the row can show that nothing else is in it
        body = full(row)
        return body is not None and is_act_page(body)

    rows: set[str] = set()
    cited = {p.strip().strip("/") for p in paths if isinstance(p, str)}
    for path in sorted(cited - {""}):
        found = [row for row in corpus.under(path) if has_text(row)]
        rows.update(found)
        if has_text(path):
            continue
        # the cited path has no text of its own: the row above it holds that
        holder = next(
            (a for a in _ancestors(path, HOLDER_MIN_SEGMENTS) if has_text(a)),
            None,
        )
        if holder is None:
            if not found:
                result.missing.append(path)
        elif corpus.chars[holder] > limits.limit_of(holder) or act(holder):
            result.not_carried[path] = holder
        else:  # inside the limits (a unit) or under the floor (a short unit)
            result.held[path] = holder
            rows.add(holder)

    ordered = sorted(rows)
    acts = {row for row in ordered if act(row)}
    in_band = {row for row in ordered if sized(row)} - acts
    # the rows directly under a row (the nearest row above them in scope)
    under: dict[str, list[str]] = {}
    for row in ordered:
        nearest = next((a for a in _ancestors(row) if a in rows), None)
        if nearest is not None and row not in acts:
            under.setdefault(nearest, []).append(row)

    def long_row_state(row: str) -> str:
        body = full(row)
        parts = [(child, full(child)) for child in under.get(row, [])]
        if body is None or not parts:
            return NEEDS_SPLIT
        return _parent_state(
            _spaced(body),
            [(child, _spaced(part)) for child, part in parts if part],
            {child for child, _ in parts if corpus.chars[child] < limits.floor},
            row,
        )

    taken: dict[str, list[Span]] = {}  # places of a unit text in use

    def holder_of(row: str, find: Callable[..., Span | None]) -> str | None:
        """The nearest unit above ``row`` that is shown to hold its text."""
        mine = full(row)
        for unit in _ancestors(row):
            if result.states.get(unit) != UNIT:
                continue
            theirs = full(unit)
            if mine is None or theirs is None:
                continue
            used = taken.setdefault(unit, [])
            place = find(_spaced(mine), _spaced(theirs), row, used)
            if place is not None:  # its place is not free for another row
                used.append(place)
                return unit
        return None

    short: list[str] = []  # judged last, when the places of long rows are known
    for row in ordered:  # a row comes after the rows above it
        if corpus.chars[row] < limits.floor:
            short.append(row)
        elif holder_of(row, _text_place) is not None:
            result.states[row] = COVERED
        elif row in acts:
            result.states[row] = ACT_PAGE
        elif row in in_band:
            result.states[row] = UNIT
        else:
            result.states[row] = long_row_state(row)
    for row in short:
        unit = holder_of(row, _clause_place)
        if unit is not None:
            result.states[row] = COVERED
            result.short_covered[row] = unit
        else:
            result.states[row] = ACT_PAGE if row in acts else SHORT_UNIT
    return result
