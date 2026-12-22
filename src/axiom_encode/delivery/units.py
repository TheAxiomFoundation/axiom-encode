"""One definition of an encode unit, for the planner and for the queue builders.

Three definitions were in use: the package builder (``encode_queue/build.py``:
one size band for every row), the Tier 1 pool builder (a band by source class,
a long row replaced by its child rows) and the delivery planner (every row
with text, parents and children). They gave three different sizes for the
same program. This module is the one definition.

A unit is the largest corpus row inside the size limits. The rows in scope are
the rows with text at or under the cited paths. Each row gets one state:

``unit``          inside the limits, no ancestor row in scope inside the limits
``covered``       an ancestor row in scope is a unit; this row is part of it
``split_parent``  over the limit, and the rows under it in scope hold at least
                  half of its text: they are judged in its place
``needs_split``   over the limit, and no row in scope under it holds its
                  text: no unit can carry it
``short_unit``    under the floor, and no unit is shown to hold its text: it
                  is owed as a unit of its own
``act_page``      amending instructions only (see below); not owed

The total of a program (``owed``) is its units, its ``needs_split`` rows and
its ``short_unit`` rows. A rule in a long row is law that the program owes,
also while no unit can carry it (decided 2026-12-21). A long row gives its
place to the rows under it only when their sizes show that they hold at least
half of its text (``PARENT_HELD_SHARE``); else it stays ``needs_split`` and
the rows under it are judged too. An ``act_page`` under it holds none of it.

A short row never leaves the total without proof (decided 2026-12-22): it is
``covered`` only when the unit above it is in scope and the text of that unit
contains the text of the short row as a whole clause (white space runs count
as one space; the match starts the text or follows a clause end or a mark, its
end does not touch a letter or a digit, and no "." or "," joins it to more of
a number). One place in the unit text covers one short row:
of two short rows with the same text, the second needs a second place. A short
row with no letter and no digit is never shown as held. ``short_covered``
lists the covered short rows with their unit. Without ``text`` nothing can be
shown, so every short row is a ``short_unit``. ``counts()`` reports both
groups.

"Largest row" takes the body of a parent row to hold the text of the rows
under it. That holds for statutes. For a row at or over the floor this is not
tested: where a parent row is shorter than a row under it, the row under it
is still ``covered``.

An ``act_page`` is a row that only tells how to change other text. The state
is given by the row text alone, never by its document or path, and only when
the WHOLE text is structural instructions (``is_act_page``): each sentence
repeals or strikes a named section or paragraph, or gives it a new
designation. A sentence that inserts or adds text, gives text "to read", has
quoted text, a date or any other clause makes the row a normal row: it stays
owed. A row is judged only when ``text`` gives its full text (its length
agrees with the size on record) and only when no unit is above it: under a
unit it is part of that unit like any other row. With no text no row is an
``act_page``. An ``act_page`` is not a unit and covers no row: the rows under
it are judged on their own.

A cited path that has no row of its own is held by the nearest ancestor row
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
from typing import Iterable, Mapping

from .scope import CorpusUnits

UNIT = "unit"
COVERED = "covered"
SPLIT_PARENT = "split_parent"
NEEDS_SPLIT = "needs_split"
SHORT_UNIT = "short_unit"
ACT_PAGE = "act_page"
STATES = (UNIT, COVERED, SPLIT_PARENT, NEEDS_SPLIT, SHORT_UNIT, ACT_PAGE)

# The share of a long row's text that the rows under it must hold (by size)
# before the long row gives its place to them.
PARENT_HELD_SHARE = 0.5

# The rule for ``act_page``: every sentence is one of these structural
# instructions on a named part, and nothing else is in the row.
_PART = (
    r"(?:sub)?(?:sections?|paragraphs?|parts?|chapters?|clauses?|articles?|"
    r"titles?|divisions?|subdivisions?|items?)"
)
_NAME = r"[0-9A-Za-z][0-9A-Za-z.\-]*(?:\([0-9A-Za-z]+\))*|(?:\([0-9A-Za-z]+\))+"
_OF = r"(?:\s+of\s+(?:this|the|that|such)\s+(?:act|code|" + _PART + r"))*"
_REF = rf"{_PART}\s+(?:{_NAME})(?:\s*(?:,|and|or|through|to)\s*(?:{_NAME}))*{_OF}"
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


def _spaced(body: str) -> str:
    return " ".join(body.split())


_CLAUSE_END = ".;:,)]\u2014\u2013-\"'\u201d\u2019"


def _places(needle: str, hay: str) -> int:
    """Places where ``needle`` stands in ``hay`` as whole words (no overlap)."""
    if not re.search(r"[0-9A-Za-z]", needle):
        return 0
    found, start = 0, 0
    while True:
        at = hay.find(needle, start)
        if at < 0:
            return found
        end = at + len(needle)
        after, then = hay[end : end + 1], hay[end + 1 : end + 2]
        lead = hay[:at].rstrip()
        # the match starts the text or follows the end of a clause or a mark
        opens = not lead or lead[-1] in _CLAUSE_END
        number_goes_on = (
            lead[-1:] in ".," and lead[-2:-1].isdigit() and needle[0].isdigit()
        )
        joined = (
            not opens
            or number_goes_on
            or after.isalnum()
            or (after in ".," and then.isdigit())
        )
        if not joined:
            found += 1
            start = end
        else:
            start = at + 1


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
        return self.units | self.needs_split | self.short_units

    def counts(self) -> dict[str, int]:
        """Rows by state, and ``short_covered`` (a part of ``covered``)."""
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
    show that a unit holds a short row and to find an ``act_page``. A row
    with no text there is judged as if nothing can be shown.
    """
    result = EncodeUnits()
    bodies = text or {}

    def sized(row: str) -> bool:
        return limits.floor <= corpus.chars[row] <= limits.limit_of(row)

    def has_text(row: str) -> bool:
        return corpus.chars.get(row, 0) > 0

    def act(row: str) -> bool:
        body = bodies.get(row)
        # only the full text of the row can show that nothing else is in it
        return (
            isinstance(body, str)
            and len(body.strip()) >= 0.9 * corpus.chars[row]
            and is_act_page(body)
        )

    rows: set[str] = set()
    cited = {p.strip().strip("/") for p in paths if isinstance(p, str)}
    for path in sorted(cited - {""}):
        found = [row for row in corpus.under(path) if has_text(row)]
        if found:
            rows.update(found)
            continue
        holder = next(
            (a for a in _ancestors(path, HOLDER_MIN_SEGMENTS) if has_text(a)),
            None,
        )
        if holder is None:
            result.missing.append(path)
        elif corpus.chars[holder] > limits.limit_of(holder) or act(holder):
            result.not_carried[path] = holder
        else:  # inside the limits (a unit) or under the floor (a short unit)
            result.held[path] = holder
            rows.add(holder)

    ordered = sorted(rows)
    acts = {row for row in ordered if act(row)}
    in_band = {row for row in ordered if sized(row)} - acts
    # the size of the text that the rows directly under a row hold
    under: Counter[str] = Counter()
    for row in ordered:
        if row in acts:
            continue
        nearest = next((a for a in _ancestors(row) if a in rows), None)
        if nearest is not None:
            under[nearest] += corpus.chars[row]
    used: Counter[tuple[str, str]] = Counter()  # places of a unit text in use
    for row in ordered:
        # the unit above a row is its highest ancestor inside the limits
        above = [a for a in _ancestors(row) if a in in_band]
        if above and corpus.chars[row] >= limits.floor:
            result.states[row] = COVERED
        elif above:
            unit, mine, theirs = above[-1], bodies.get(row), bodies.get(above[-1])
            held = False
            if isinstance(mine, str) and isinstance(theirs, str):
                mine = _spaced(mine)
                held = _places(mine, _spaced(theirs)) > used[unit, mine]
            if held:
                used[unit, mine] += 1
                result.states[row] = COVERED
                result.short_covered[row] = unit
            else:
                result.states[row] = SHORT_UNIT
        elif row in acts:
            result.states[row] = ACT_PAGE
        elif row in in_band:
            result.states[row] = UNIT
        elif corpus.chars[row] < limits.floor:
            result.states[row] = SHORT_UNIT
        elif under[row] >= PARENT_HELD_SHARE * corpus.chars[row]:
            result.states[row] = SPLIT_PARENT
        else:
            result.states[row] = NEEDS_SPLIT
    return result
