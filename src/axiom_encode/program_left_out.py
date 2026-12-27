"""Assemble a program from the outputs that have been shown to still hold.

A program answers from its first to its last declared day. A number that began before
its first day may be last year's. It goes on only

* if the paper that states it is for the time in which the program reads it: a yearly
  document, declared in ``.axiom/dated-rule-series.json``, whose own file the program
  loads and which has the number since that day, or
* if two readers have found that it stays (``program_entries``).

Otherwise the outputs that read it are left out, and the others stay: a question about
residence doesn't wait for a utility allowance. An output is left out too if a rule
behind it has no version on the program's first day, for example because it ended with
the year before.

For how long a number is read is asked for each output by itself. One of them may go on
to this year's number while another one still reads the old one.

A number that another rule ``sets`` stands under the address of the rule that it
replaces. So neither the paper nor the law at that address says anything about it, and a
version of it that began before the program isn't shown to hold.

What an output reads is asked of the compiled program. So this assembles the program with
all outputs, builds it with the composer and the engine, takes out the outputs that can't
stay, and does the same again with the others until none has to go.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from axiom_encode.program_amounts import (
    Reached,
    lacking,
    numbers_reached,
)
from axiom_encode.program_assemble import (
    NONE_STAYS,
    Assembly,
    Refusal,
    SlotMap,
    _day_after,
    _normalize_target,
    _program_day,
    assemble,
)
from axiom_encode.program_build import Means, build, unbuilt
from axiom_encode.program_compiled import CompileError, Program
from axiom_encode.program_entries import (
    Asked,
    Sources,
    needs_an_entry,
    shown_number,
    without_an_entry,
)
from axiom_encode.program_stops import ANSWER
from axiom_encode.program_year_join import DatedRuleJoinError, imported_files
from axiom_encode.program_years import Years

#: One reason: the rule, its numbers if it has older ones, and what is wrong.
Reason = dict[str, Any]
_REPLACED = "another rule sets it, so its address doesn't say which law states it"


def _of_its_year(one: Reached, years: Years, files: Mapping[str, Any]) -> bool:
    """Whether a declared year states the version for as long as the program reads it.

    The program has to load that year's own file, and the file has to have the version.
    The joined rule itself has the address of the first year's file.
    """

    target, _, name = (one.rule or "").partition("#")
    begins = one.version.begins or ""
    return any(
        str(year.start) <= begins
        and one.until <= str(year.end)
        and any(_has(files.get(page), name, begins) for page in year.modules)
        for series in years.series
        if any(target in year.modules for year in series.periods)
        for year in series.periods
    )


def _has(file: Mapping[str, Any] | None, name: str, begins: str) -> bool:
    """Whether a file has a rule of this name with a version that begins on that day."""

    return any(
        rule.get("name") == name and str(version.get("effective_from")) == begins
        for rule in (file or {}).get("rules") or ()
        for version in rule.get("versions") or ()
    )


def _replaces(file: Mapping[str, Any]) -> Iterator[str]:
    """The address of each rule that a ``source_relation`` of a file replaces."""

    for rule in file.get("rules") or ():
        relation = rule.get("source_relation")
        if isinstance(relation, Mapping) and relation.get("type") == "sets":
            target, _, name = str(relation.get("target")).strip().partition("#")
            yield f"{_normalize_target(target)}#{name}"


def _gaps(program: Program, output: str, days: tuple[str, str]) -> Iterator[str]:
    """A note for each time in which an output lacks a rule that it had on the first
    day."""

    since: dict[str, str] = {}
    for day in [*program.turns(*days), _day_after(days[1])]:
        lacks = set()
        if day <= days[1]:
            lacks = lacking(program, output, day, days[0])
        for rule in sorted(set(since) - lacks):
            until = date.fromisoformat(day) - timedelta(days=1)
            yield (
                f"{output} stops for a period that begins from {since.pop(rule)} to "
                f"{until}, if it needs {rule}, which has no version then"
            )
        for rule in lacks:
            since.setdefault(rule, day)


def left_out(
    program: Program,
    assembly: Assembly,
    files: Mapping[str, Any],
    days: tuple[str, str],
    means: Means,
    sources: Sources,
) -> tuple[dict[str, list[Reason]], list[str]]:
    """Each output that can't stay, with its reasons, and a note for each time in which
    another output lacks a rule.

    ``files`` are all files that the program loads, by their address.
    """

    spec, gone, notes = assembly.spec, {}, []
    replaced = frozenset(rule for file in files.values() for rule in _replaces(file))
    entries = {key: e for key, e in means.entries.items() if e.rule not in replaced}
    asked = Asked(program, spec["program"], str(spec["period"]), days[1])
    for output in spec["outputs"]:
        why = f"has no version on {days[0]}"
        reasons: list[Reason] = [
            {"rule": rule, "numbers": [], "why": why}
            for rule in sorted(lacking(program, output, days[0], days[0]))
        ]
        found = [
            one
            for one in numbers_reached(program, [output], *days)
            if one.rule in replaced or not _of_its_year(one, sources.years, files)
        ]
        for one, why in without_an_entry(asked, found, entries, sources):
            numbers = [n for n in one.version.numbers if needs_an_entry(n)]
            reasons.append(
                {
                    "rule": one.rule or one.item[1],
                    "numbers": [shown_number(number) for number in numbers],
                    "begins": one.version.begins,
                    "why": _REPLACED if one.rule in replaced else why,
                }
            )
        if reasons:
            gone[output] = reasons
        else:
            notes.extend(_gaps(program, output, days))
    return gone, notes


def assemble_what_stays(
    root: Path, slot_map: SlotMap, inputs: Sequence[Any], means: Means
) -> Assembly:
    """The program for the slot map, without the outputs that can't stay.

    ``inputs`` are the modules, facts, lists, facts that are worked out elsewhere, and
    years that ``assemble`` takes. If no output stays, the program is refused.
    """

    days = _program_day(slot_map.period), slot_map.until
    sources = Sources(root, means.law)
    without: dict[str, list[Reason]] = {}
    while True:
        assembly = assemble(slot_map, *inputs, without)
        try:
            program = build(root, assembly, means)
            files = imported_files(assembly.report["scope"], root)
            gone, notes = left_out(program, assembly, files, days, means, sources)
        except (CompileError, DatedRuleJoinError) as error:
            return unbuilt(assembly, error)
        if not gone:
            notes = [*assembly.report["notes"], *notes]
            return replace(assembly, report={**assembly.report, "notes": notes})
        without |= {name.removeprefix(ANSWER): why for name, why in gone.items()}
        kept = tuple(name for name in slot_map.outputs if name not in without)
        if not kept:
            refusals = [
                *assembly.refusals,
                *(
                    Refusal(name, NONE_STAYS, "; ".join(shown(reasons)))
                    for name, reasons in sorted(without.items())
                ),
            ]
            report = {
                **assembly.report,
                "outputs": [],
                "left_out": without,
                "refusals": [item.to_dict() for item in refusals],
            }
            return replace(assembly, report=report, refusals=refusals)
        incomplete = slot_map.acknowledged_incomplete
        slot_map = replace(
            slot_map,
            outputs=kept,
            acknowledged_incomplete=tuple(n for n in incomplete if n not in without),
        )


def shown(reasons: Sequence[Mapping[str, Any]]) -> list[str]:
    """One line for each reason: the numbers, since when, where, and why it's open."""

    lines = []
    for item in reasons:
        if not item["numbers"]:
            lines.append(f"{item['rule']} {item['why']}")
            continue
        since = f"since {item['begins']}" if item["begins"] else "without a first day"
        lines.append(
            f"{'; '.join(item['numbers'])} {since} in {item['rule']}: {item['why']}"
        )
    # A line break in a formula's text must not end the comment in the program's head.
    return ["\\n".join(line.splitlines()) for line in lines]
