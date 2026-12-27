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
from typing import Any

from axiom_encode.program_amounts import Reached, numbers_reached
from axiom_encode.program_assemble import (
    Assembly,
    Refusal,
    _normalize_target,
)
from axiom_encode.program_compiled import Program
from axiom_encode.program_entries import (
    Asked,
    Entry,
    Sources,
    needs_an_entry,
    shown_number,
    without_an_entry,
)
from axiom_encode.program_stops import ANSWER
from axiom_encode.program_years import Years

_REPLACED = "another rule sets it, so its address doesn't say which law states it"


def _papers(
    one: Reached, years: Years, files: Mapping[str, Any]
) -> list[tuple[str, str, str]]:
    """The file of each declared year that states the version, and that year's days.

    The program has to load that year's own file, and the file has to have the version.
    The joined rule itself has the address of the first year's file.
    """

    target, _, name = (one.rule or "").partition("#")
    return [
        (page, str(year.start), str(year.end))
        for series in years.series
        if any(target in year.modules for year in series.periods)
        for year in series.periods
        for page in year.modules
        if _has(files.get(page), name, one.version.begins or "")
    ]


def _has(file: Mapping[str, Any] | None, name: str, begins: str) -> bool:
    """Whether a file has a rule of this name with a version that begins on that day."""

    return any(
        rule.get("name") == name and str(version.get("effective_from")) == begins
        for rule in (file or {}).get("rules") or ()
        for version in rule.get("versions") or ()
    )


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
    files: Mapping[str, Any],
    entries: Mapping[tuple[str, ...], Entry],
    sources: Sources,
) -> list[Refusal]:
    """A refusal for each older number of each output that isn't shown to hold.

    ``files`` are all files that the program loads, by their address.
    """

    spec, days = assembly.spec, (assembly.report["from"], assembly.report["until"])
    replaced = frozenset(_replaced(files))
    entries = {key: e for key, e in entries.items() if e.rule not in replaced}
    asked = Asked(program, spec["program"], str(spec["period"]), days[1])
    refusals = []
    for output in spec["outputs"]:
        found, papers = [], {}
        for one in numbers_reached(program, [output], *days):
            stated = [] if one.rule in replaced else _papers(one, sources.years, files)
            begins = one.version.begins or ""
            if not any(
                start <= begins and one.until <= end for _, start, end in stated
            ):
                found.append(one)
                papers[one.item, begins] = stated
        for one, why in without_an_entry(asked, found, entries, sources):
            page, begins = one.rule or one.item[1], one.version.begins
            if one.rule in replaced:
                why = _REPLACED
            elif stated := papers[one.item, begins or ""]:
                # A joined rule has the address of its first year, the number doesn't.
                file, start, end = stated[0]
                page = f"{file}#{page.partition('#')[2]}"
                why += f", and the page is for {start} to {end}"
            numbers = map(shown_number, filter(needs_an_entry, one.version.numbers))
            reason = (
                f"reads {'; '.join(numbers)} of {page} until {one.until}, a number "
                f"{f'since {begins}' if begins else 'without a first day'}: {why}"
            )
            refusals.append(Refusal(output.removeprefix(ANSWER), "amount", reason))
    return refusals
