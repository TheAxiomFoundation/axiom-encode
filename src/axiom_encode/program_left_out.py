"""Assemble a program from the outputs that have been shown to still hold.

A program answers from its first to its last declared day. A number that began before
its first day may be last year's. It goes on only

* if the paper that states it is for the time in which the program reads it: a yearly
  document, declared in ``.axiom/dated-rule-series.json``, or
* if two readers have found that it stays (``program_entries``).

Otherwise the outputs that read it are left out, and the others stay: a question about
residence doesn't wait for a utility allowance. An output is left out too if a rule
behind it has no version on the program's first day, for example because it ended with
the year before.

A number that another rule ``sets`` stands under the address of the rule that it
replaces. So neither the paper nor the law at that address says anything about it, and
only a version that begins with the program goes in.

What an output reads is asked of the compiled program. So this assembles the program with
all outputs, builds it with the composer and the engine, takes out the outputs that can't
stay, and does the same again with the others until none has to go.
"""

from __future__ import annotations

import argparse
import tempfile
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from axiom_encode.corpus_resolver import CorpusResolutionError
from axiom_encode.program_amounts import (
    Reached,
    _is_a_stop,
    numbers_reached,
    versions_missing,
)
from axiom_encode.program_assemble import (
    Assembly,
    Refusal,
    SlotMap,
    _program_day,
    assemble,
    input_modules,
)
from axiom_encode.program_compiled import (
    DERIVED,
    CompileError,
    Program,
    Tools,
    compile_program,
)
from axiom_encode.program_entries import (
    Asked,
    Entry,
    Law,
    Sources,
    load_entries,
    needs_an_entry,
    shown_number,
    stored_law,
    without_an_entry,
)
from axiom_encode.program_formula_use import formula_names
from axiom_encode.program_stops import _NEVER, ANSWER
from axiom_encode.program_years import Years

#: One reason: the rule, its numbers if it has older ones, and what is wrong.
Reason = dict[str, Any]
_REPLACED = "another rule sets it, so its address doesn't say which law states it"


def no_law(path: str) -> str:
    raise CorpusResolutionError(f"without --corpus nobody can compare {path}")


@dataclass(frozen=True)
class Means:
    """The tools that build a program, and the list of older numbers that stay with the
    stored law to check it."""

    tools: Tools
    entries: Mapping[tuple[str, ...], Entry] = field(default_factory=dict)
    law: Law = no_law


def load_means(root: Path, options: argparse.Namespace) -> Means:
    """The two tools have to be there, and the stored law too if there are entries."""

    tools = Tools(options.composer.absolute(), options.engine.absolute())
    entries = load_entries(root)
    if entries and options.corpus is None:
        raise CompileError("the entries for older numbers need the law: give --corpus")
    return Means(tools, entries, stored_law(options) if entries else no_law)


def _of_its_year(one: Reached, years: Years) -> bool:
    """Whether a declared year states the version for as long as the program reads it."""

    target, begins = (one.rule or "").partition("#")[0], one.version.begins or ""
    return any(
        str(year.start) <= begins and one.until <= str(year.end)
        for series in years.series
        if any(target in year.modules for year in series.periods)
        for year in series.periods
    )


def left_out(
    program: Program,
    assembly: Assembly,
    replaced: Collection[str],
    days: tuple[str, str],
    means: Means,
    sources: Sources,
) -> tuple[dict[str, list[Reason]], list[str]]:
    """Each output that can't stay, with its reasons, and a note for each rule that
    another output lacks later in the year."""

    outputs = assembly.spec["outputs"]
    gone: dict[str, list[Reason]] = {}
    notes = []
    for output, day, rule in versions_missing(program, outputs, *days):
        if day == days[0]:
            why = f"has no version on {day}"
            reason = {"rule": rule, "numbers": [], "why": why}
            gone.setdefault(output, []).append(reason)
        else:
            notes.append(f"{output} has no answer from {day} on: {rule} has no version")
    found = [
        one
        for one in numbers_reached(program, outputs, *days)
        if one.rule in replaced or not _of_its_year(one, sources.years)
    ]
    entries = {key: e for key, e in means.entries.items() if e.rule not in replaced}
    spec = assembly.spec
    asked = Asked(program, spec["program"], str(spec["period"]), days[1])
    for one, why in without_an_entry(asked, found, entries, sources):
        numbers = [n for n in one.version.numbers if needs_an_entry(n)]
        reason = {
            "rule": one.rule or one.item[1],
            "numbers": [shown_number(number) for number in numbers],
            "begins": one.version.begins,
            "why": _REPLACED if one.rule in replaced else why,
        }
        for output in one.read_by:
            gone.setdefault(output, []).append(reason)
    return gone, notes


def _need_as_written(program: Program, assembly: Assembly) -> None:
    """A ``CompileError`` if one of the program's own rules isn't what was written.

    A stop that lost its day is 0 at any time. Then the program would answer 0 for
    people whom nobody stated.
    """

    entries = {
        entry["name"]: entry
        for entry in assembly.spec["transformations"]
        if entry["pattern"] == "derived_formula"
    }
    for name, entry in entries.items():
        item = DERIVED, name
        days = [(one.begins, one.ends) for one in program.versions(item)]
        as_written = days == [(entry["effective_from"], entry["effective_to"])]
        if as_written and entry["effective_from"] == _NEVER:
            as_written = _is_a_stop(program, item)
        elif as_written:
            # An answer reads its checks, and each check its stops.
            own = {(DERIVED, read) for read in formula_names(entry["formula"]) or ()}
            own &= {(DERIVED, other) for other in entries}
            as_written = own <= set(program.versions(item)[0].reads)
        if not as_written:
            raise CompileError(
                f"{name}, a rule that the assembler writes, is another one in the "
                "compiled program, so the program might answer where it has to stop. "
                "The composer and the engine have to keep the first and last day of "
                "each rule, and its formula"
            )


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
        modules = inputs[0]
        replaced = frozenset(
            address
            for target in input_modules(assembly, modules)
            if target in modules  # An import that isn't there is refused.
            for address in modules[target].sets
        )
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "program.yaml"
            file.write_bytes(assembly.text)
            try:
                program = compile_program(root, file, means.tools)
                _need_as_written(program, assembly)
                gone, notes = left_out(
                    program, assembly, replaced, days, means, sources
                )
            except CompileError:
                # What is refused already may be the reason that it can't be built.
                if assembly.refusals:
                    return assembly
                raise
        if not gone:
            notes = [*assembly.report["notes"], *notes]
            return replace(assembly, report={**assembly.report, "notes": notes})
        without |= {name.removeprefix(ANSWER): why for name, why in gone.items()}
        kept = tuple(name for name in slot_map.outputs if name not in without)
        if not kept:
            refusals = [
                *assembly.refusals,
                *(
                    Refusal(name, "amount", "; ".join(shown(reasons)))
                    for name, reasons in sorted(without.items())
                ),
            ]
            report = {
                "left_out": without,
                "refusals": [item.to_dict() for item in refusals],
            }
            report = {**assembly.report, **report}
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
    return lines
