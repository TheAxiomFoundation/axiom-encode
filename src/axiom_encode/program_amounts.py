"""Which numbers the answers of a program read, and since when each one holds.

A number that began before the first day that is asked may still hold, like an age limit,
or it may be last year's, like an amount that is printed anew every year.
This lists them all, so that somebody can look at each one. It decides nothing.

The list has every number that an output reaches on some day of the time, in the version
that holds that day, as the compiled program has it (``program_compiled``): amounts,
rates, ages, codes, days, the keys of a table and every 0. Each has the address of its
rule, the version's first day, and its place in the formula or table.

An output reaches what its formulas name, whatever the facts of a case are: every row of
a table, and each branch of a condition, also one that is never taken. Of a ``match`` it
has the keys that the engine keeps.

``older`` says that the version began before the first day of the time, or that it has no
first day: the engine reads such a number at any time. Which of the older numbers are
still right is another question, and so is whether a rule has a version for each day.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import yaml

from axiom_encode.program_assemble import _last_start, _month_ends
from axiom_encode.program_compiled import (
    RELATION,
    CompileError,
    Item,
    Program,
    Tools,
    Version,
    compile_program,
)
from axiom_encode.program_stops import _A_STOP, _NEVER, AN_ANSWER, ANSWER

AMOUNTS_SCHEMA = "axiom-encode/program-numbers/v1"
_ZERO = {"kind": "literal", "value": {"kind": "integer", "value": 0}}
#: The names of the stops that ``program_stops`` writes.
_STOPS = re.compile(
    r"state_the_people_of_this_\w+_also_if_there_are_no_children"
    r"|state_who_is_in_\w+_or_that_\w+"
    r"|somebody_is_stated_in_\w+_although_\w+"
    r"|state_the_same_people_in_every_relation_of_\w+"
    r"|this_program_answers_one_\w+_in_each_run_so_ask_the_other_one_in_\w+_by_itself_with_its_own_answers"
)


@dataclass(frozen=True)
class Reached:
    """A version with numbers that at least one output reaches."""

    item: Item
    #: The full address of its rule; ``None`` for a rule of the program file itself.
    rule: str | None
    version: Version
    older: bool
    read_by: tuple[str, ...]
    #: The last day on which an output reaches it.
    until: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.item[1],
            "rule": self.rule,
            "began_on": self.version.begins,
            "older": self.older,
            "numbers": [
                {"says": number.says, "place": list(number.place)}
                for number in self.version.numbers
            ],
            "read_by": list(self.read_by),
        }

    def __str__(self) -> str:
        numbers = "; ".join(
            f"{number.says} ({', '.join(number.place) or 'the whole value'})"
            for number in self.version.numbers
        )
        where = self.rule or f"{self.item[1]}, a rule of the program file,"
        since = f"since {self.version.begins}" if self.version.begins else "at any time"
        return f"{where} {since}: {numbers} <- {', '.join(self.read_by)}"


def program_days(program: Program, outputs: Sequence[str]) -> tuple[str, str] | None:
    """The first and the last day of an assembled program; ``None``: it isn't one.

    All its answers say them: each has one version, from the first day to the last one on
    which its month or year can begin."""

    said = {}
    for item in map(program.output, outputs):
        if _is_an_answer(program, item):
            days = [(one.begins, one.ends) for one in program.versions(item)]
            said[item[1]] = program.rule(item).get("period"), days
    begins = next((days[0][0] for _, days in said.values()), None)
    for until in _month_ends(begins) if begins else ():
        if all(
            days == [(begins, _last_start(period, (begins, until)) or "")]
            for period, days in said.values()
        ):
            return begins, until
    if said:
        raise CompileError(f"no assembled program has answers for these days: {said}")
    return None


def _turns(
    program: Program, outputs: Sequence[str], first: str, last: str
) -> list[str]:
    """``first`` and each later day up to ``last`` on which a version changes.

    An assembled program is asked for its own days only, and with a yearly answer for all
    of them."""

    days = program_days(program, outputs) or (first, last)
    yearly = any(
        program.rule(program.output(one)).get("period") == "Year" for one in outputs
    )
    if (first, last) != days and (yearly or first < days[0] or days[1] < last):
        why = f"the program has no answer from {first} to {last}"
        raise CompileError(f"{why}, only from {days[0]} to {days[1]}")
    return program.turns(first, last)


def _on_the_way(program: Program, output: str, day: str) -> dict[Item, int | None]:
    """What an output rests on that day, each with the version that holds.

    An answer of the assembler counts after its last day too: the month or year that began
    on that day goes on."""

    answer = program.output(output)
    if not _is_an_answer(program, answer):
        return program.reached(output, day)
    found: dict[Item, int | None] = {answer: 0}
    for _, name in program.versions(answer)[0].reads:
        found |= program.reached(name, day)
    return found


def numbers_reached(
    program: Program, outputs: Sequence[str], first: str, last: str
) -> list[Reached]:
    """Each version with a number that ``outputs`` reach from ``first`` to ``last``,
    the older ones first."""

    found: dict[tuple[Item, int], set[str]] = {}
    until: dict[tuple[Item, int], str] = {}
    turns = _turns(program, outputs, first, last)
    ends = [str(date.fromisoformat(day) - timedelta(days=1)) for day in turns[1:]]
    for day, end in zip(turns, [*ends, last], strict=True):
        for output in outputs:
            for item, place in _on_the_way(program, output, day).items():
                if place is not None and program.versions(item)[place].numbers:
                    found.setdefault((item, place), set()).add(output)
                    until[item, place] = end
    listed = []
    for (item, place), names in found.items():
        version, address = program.versions(item)[place], program.address(item)
        older = (version.begins or "") < first
        names = tuple(sorted(names))
        one = Reached(item, address, version, older, names, until[item, place])
        listed.append(((not older, address or "", item, place), one))
    return [one for _, one in sorted(listed)]


def _is_a_stop(program: Program, item: Item) -> bool:
    """Whether a rule is a stop of the assembler, by its name, day, source and formula."""

    rule = program.rule(item)
    return (
        program.address(item) is None
        and _STOPS.fullmatch(item[1]) is not None
        and [(v.begins, v.ends) for v in program.versions(item)] == [(_NEVER, _NEVER)]
        and rule.get("source") == _A_STOP
        and rule.get("expr") == _ZERO
    )


def _is_an_answer(program: Program, item: Item) -> bool:
    """Whether a rule is an answer of the assembler, by its name and source."""

    source = str(program.rule(item).get("source"))
    ours = program.address(item) is None and item[1].startswith(ANSWER)
    return ours and source.startswith(AN_ANSWER)


def versions_missing(
    program: Program, outputs: Sequence[str], first: str, last: str
) -> list[tuple[str, str, str]]:
    """(output, first day, rule) for each rule that an output lacks on some day, but
    for the numbers without a value by which the assembler stops a program."""

    found: dict[tuple[str, str], str] = {}
    for day in _turns(program, outputs, first, last):
        for output in outputs:
            for item, place in _on_the_way(program, output, day).items():
                if place is not None or item[0] == RELATION:
                    continue
                if not _is_a_stop(program, item):
                    rule = program.address(item) or item[1]
                    found.setdefault((output, rule), day)
    return sorted((output, day, rule) for (output, rule), day in found.items())


def program_outputs(program_file: Path) -> list[str]:
    """The outputs that the program file names, as the composer reads them."""

    spec = yaml.safe_load(program_file.read_bytes())
    outputs = spec.get("outputs") if isinstance(spec, dict) else None
    if not isinstance(outputs, list) or not outputs:
        raise CompileError(f"{program_file} names no outputs")
    names = [one.strip() if isinstance(one, str) else "" for one in outputs]
    if not all(names):
        raise CompileError(f"{program_file} has an output without a name")
    return names


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="axiom-encode programs amounts",
        description=(
            "List every number that a program's answers read, with the day since which "
            "it holds. It decides nothing about them."
        ),
    )
    for name, what in (
        ("--root", "RuleSpec checkout"),
        ("--program-file", "a program, by hand or from programs assemble --emit"),
        ("--composer", "the axiom-compose program"),
        ("--engine", "the axiom-rules-engine program"),
    ):
        parser.add_argument(name, type=Path, required=True, help=what)
    for name, dest in (("--from", "first"), ("--to", "last")):
        parser.add_argument(
            name, dest=dest, type=date.fromisoformat, required=True, metavar="DAY"
        )
    parser.add_argument("--json", type=Path, help="write the list to this new file too")
    return parser


def run_amounts(argv: Iterable[str]) -> int:
    """Entry point of ``axiom-encode programs amounts``: 0, or 2 for bad input."""

    options = _parser().parse_args(list(argv))
    root, first, last = options.root.resolve(), str(options.first), str(options.last)
    try:
        if last < first:
            raise CompileError(f"{last} is before {first}")
        if options.json is not None:
            if root in options.json.resolve().parents:
                raise CompileError("--json must be outside --root")
            if options.json.exists() or options.json.is_symlink():
                raise CompileError(f"{options.json} is there already")
        outputs = program_outputs(options.program_file)
        tools = Tools(options.composer.absolute(), options.engine.absolute())
        program = compile_program(root, options.program_file, tools)
        found = numbers_reached(program, outputs, first, last)
        if options.json is not None:
            payload = {
                "schema": AMOUNTS_SCHEMA,
                "from": first,
                "to": last,
                "outputs": outputs,
                "versions": [item.to_dict() for item in found],
            }
            with options.json.open("x", encoding="utf-8") as file:
                file.write(json.dumps(payload, indent=2) + "\n")
    except (OSError, ValueError, yaml.YAMLError) as error:
        print(f"programs amounts: {error}", file=sys.stderr)
        return 2
    for older, title in ((True, "older or undated"), (False, "newer")):
        listed = [item for item in found if item.older is older]
        count = sum(len(item.version.numbers) for item in listed)
        print(f"{title}: {count} numbers in {len(listed)} versions")
        for item in listed:
            print(f"  {item}")
    return 0
