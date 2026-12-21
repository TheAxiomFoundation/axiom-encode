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
``split_parent``  over the limit; rows under it are in scope and are judged
``needs_split``   over the limit and no row under it: no unit can carry it
``too_small``     under the floor and no unit above it

``needs_split`` and ``too_small`` rows are not units. They are reported apart
so that a caller can count them in a program's total; this module does not
decide that.

A cited path that has no row of its own counts through the nearest ancestor
row with text (the row that holds it). A cited path with no row and no such
ancestor is ``missing``.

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

from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable, Mapping

from .scope import CorpusUnits

UNIT = "unit"
COVERED = "covered"
SPLIT_PARENT = "split_parent"
NEEDS_SPLIT = "needs_split"
TOO_SMALL = "too_small"
STATES = (UNIT, COVERED, SPLIT_PARENT, NEEDS_SPLIT, TOO_SMALL)

STATUTE = "statute"
REGULATION = "regulation"
OTHER = "manual"  # manuals, guidance and every other source class


@dataclass(frozen=True)
class SizeLimits:
    """Characters of body text a unit can have, by source class."""

    floor: int = 150
    limit: Mapping[str, int] = field(
        default_factory=lambda: {STATUTE: 1500, REGULATION: 1500, OTHER: 3000}
    )

    def limit_of(self, citation: str) -> int:
        return self.limit.get(source_class(citation), self.limit[OTHER])


DEFAULT_LIMITS = SizeLimits()


def source_class(citation: str) -> str:
    """The source class of a citation path: its second segment."""
    parts = citation.split("/")
    kind = parts[1] if len(parts) > 1 else ""
    return kind if kind in (STATUTE, REGULATION) else OTHER


def _ancestors(citation: str) -> Iterable[str]:
    parts = citation.split("/")
    for size in range(len(parts) - 1, 0, -1):
        yield "/".join(parts[:size])


@dataclass
class EncodeUnits:
    """The state of every row in scope, and the cited paths with no row."""

    states: dict[str, str] = field(default_factory=dict)
    missing: list[str] = field(default_factory=list)

    def of(self, state: str) -> set[str]:
        return {path for path, value in self.states.items() if value == state}

    @property
    def units(self) -> set[str]:
        return self.of(UNIT)

    @property
    def needs_split(self) -> set[str]:
        return self.of(NEEDS_SPLIT)

    @property
    def too_small(self) -> set[str]:
        return self.of(TOO_SMALL)

    def counts(self) -> dict[str, int]:
        found = Counter(self.states.values())
        return {state: found.get(state, 0) for state in STATES}


def encode_units(
    corpus: CorpusUnits,
    paths: Iterable[str],
    limits: SizeLimits = DEFAULT_LIMITS,
) -> EncodeUnits:
    """Judge the corpus rows at or under ``paths`` against ``limits``."""
    result = EncodeUnits()
    rows: set[str] = set()
    for path in sorted({p for p in paths if isinstance(p, str) and p}):
        found = corpus.under(path)
        if not found:
            holder = next((a for a in _ancestors(path) if a in corpus.chars), None)
            if holder is None:
                result.missing.append(path)
                continue
            found = [holder]
        rows.update(found)

    def sized(row: str) -> bool:
        return limits.floor <= corpus.chars[row] <= limits.limit_of(row)

    ordered = sorted(rows)
    in_band = {row for row in ordered if sized(row)}
    parents: set[str] = set()
    for row in ordered:
        parents.update(a for a in _ancestors(row) if a in rows)
    for row in ordered:
        if any(a in in_band for a in _ancestors(row)):
            result.states[row] = COVERED
        elif row in in_band:
            result.states[row] = UNIT
        elif corpus.chars[row] < limits.floor:
            result.states[row] = TOO_SMALL
        elif row in parents:
            result.states[row] = SPLIT_PARENT
        else:
            result.states[row] = NEEDS_SPLIT
    return result
