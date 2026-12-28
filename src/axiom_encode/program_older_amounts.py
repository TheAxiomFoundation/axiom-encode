"""Refuse an output that reads a number from before the program's first day.

A program answers from its first to its last declared day. A number that began before
its first day may be last year's. It goes on only

* if the paper that states it is for the time in which the output reads it: a yearly
  document, declared in ``.axiom/dated-rule-series.json``, whose own file the program
  loads and which has the number since that day, or
* if two readers have found that it stays (``program_entries``).

Otherwise the program is refused. Each output that reads such a number is named, each
time with the number, the page that states it and the last day on which the output reads
it, all in one go. Whoever writes the request takes these outputs out, or has the numbers
read (``docs/amounts-that-stay.md``).

A number that another rule ``sets`` stands under the address of the rule that it
replaces. So neither the paper nor the law at that address says anything about it, and a
version of it that began before the program isn't shown to hold.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from functools import cached_property
from typing import Any

from axiom_encode.program_amounts import Reached, numbers_reached
from axiom_encode.program_assemble import (
    Assembly,
    Refusal,
    _normalize_target,
)
from axiom_encode.program_compiled import DERIVED, CompileError, Program
from axiom_encode.program_entries import (
    REPLACED,
    Asked,
    Entry,
    Sources,
    needs_an_entry,
    shown_number,
    without_an_entry,
)
from axiom_encode.program_stops import ANSWER
from axiom_encode.program_years import Years

#: The kind of these refusals.
OLDER = "amount"
#: Why an engine is too old, after the rules whose first day it forgets.
OLD_ENGINE = (
    ", as each axiom-rules-engine without its pull request 342 does for a rule with one "
    "version and no last day. So nobody can tell how old their numbers are: take a newer "
    "engine"
)


@dataclass(frozen=True)
class Papers:
    """All files that a program loads, by their address, and the declared years."""

    files: Mapping[str, Any]
    years: Years

    @cached_property
    def replaced(self) -> frozenset[str]:
        """The address of each rule that another rule sets."""

        return frozenset(_replaced(self.files))

    def stating(self, one: Reached) -> list[tuple[str, str, str]]:
        """The file of each declared year that states the version, and that year's days.

        The program has to load that year's own file, and the file has to have the
        version. The joined rule itself has the address of the first year's file.
        """

        if one.rule in self.replaced:
            return []
        target, _, name = (one.rule or "").partition("#")
        return [
            (page, str(year.start), str(year.end))
            for series in self.years.series
            if any(target in year.modules for year in series.periods)
            for year in series.periods
            for page in year.modules
            if (one.version.begins or "") in _first_days(self.files.get(page), name)
        ]

    def dropped(self, one: Reached) -> bool:
        """Whether the page says since when the number holds, and the engine forgot it."""

        target, _, name = (one.rule or "").partition("#")
        lost = one.item[0] == DERIVED and one.version.begins is None
        return lost and any(_first_days(self.files.get(target), name))

    def in_question(
        self, program: Program, output: str, days: tuple[str, str]
    ) -> list[Reached]:
        """The numbers of an output that no paper states for as long as it reads them."""

        return [
            one
            for one in numbers_reached(program, [output], *days)
            if not any(
                start <= (one.version.begins or "") and one.until <= end
                for _, start, end in self.stating(one)
            )
        ]


def _first_days(file: Mapping[str, Any] | None, name: str) -> list[str | None]:
    """The first day of each version that a file has of this rule."""

    return [
        version.get("effective_from")
        for rule in (file or {}).get("rules") or ()
        if rule.get("name") == name
        for version in rule.get("versions") or ()
    ]


def _replaced(files: Mapping[str, Any]) -> Iterator[str]:
    """The address of each rule that a ``source_relation`` of a file replaces."""

    for file in files.values():
        for rule in file.get("rules") or ():
            relation = rule.get("source_relation")
            if isinstance(relation, Mapping) and relation.get("type") == "sets":
                target, _, name = str(relation.get("target")).strip().partition("#")
                yield f"{_normalize_target(target)}#{name}"


def older_amounts(
    program: Program,
    assembly: Assembly,
    papers: Papers,
    entries: Mapping[tuple[str, ...], Entry],
    sources: Sources,
) -> list[Refusal]:
    """A refusal for each older number of each output that isn't shown to hold, and one
    for an engine that forgets how old some are."""

    days = assembly.report["from"], assembly.report["until"]
    asked, refusals, dropped = Asked(program, *days), [], set()
    for output in assembly.spec["outputs"]:
        try:
            found = papers.in_question(program, output, days)
        except CompileError:
            if not assembly.refusals:
                raise
            continue  # An output of another period, and it's refused for that.
        for one, why in without_an_entry(asked, found, entries, sources):
            if papers.dropped(one):
                dropped.add(one.rule)
                continue
            page, begins = one.rule or one.item[1], one.version.begins
            if one.rule in papers.replaced:
                why = REPLACED
            elif stated := papers.stating(one):
                # A joined rule has the address of its first year, the number doesn't.
                file, start, end = stated[0]
                page = f"{file}#{page.partition('#')[2]}"
                why += f", and the page is for {start} to {end}"
            numbers = map(shown_number, filter(needs_an_entry, one.version.numbers))
            reason = (
                f"reads {'; '.join(numbers)} of {page} until {one.until}, a number "
                f"{f'since {begins}' if begins else 'without a first day'}: {why}"
            )
            refusals.append(Refusal(output.removeprefix(ANSWER), OLDER, reason))
    if dropped:
        reason = f"it forgets the first day of {', '.join(sorted(dropped))}{OLD_ENGINE}"
        refusals.append(Refusal("engine", "engine", reason))
    return refusals
