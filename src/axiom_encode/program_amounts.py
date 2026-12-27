"""Which older amounts the answers of a program read. A report, and no refusal.

A program answers for a year. An amount that began before that year may still hold,
like an age limit, or it may be last year's, like an amount that is printed anew
every year. The files don't say which. This names every such amount, so that
somebody can look at each one.

It reads the compiled program (``program_compiled``), so it sees what the engine sees.
The files give only what the compiled program doesn't know: the place where a version
is written. It's found by the rule's address and the version's first day. If that isn't
exactly one place, the report stops and names the rule.

**What counts.** Every version that an output rests on, on any day of the year, if it
states a number and began before the year. A longer time is asked about year by year
from its first day. ``program_compiled`` says what a number is. A version whose only
numbers are zeros inside a larger formula is listed too, but not as an amount.

**What doesn't count,** because the files show that the amount is this year's:

* its file stands in a year that ``.axiom/dated-rule-series.json`` declares, and the day
  is one of that year;
* the engine never takes the version again once a year has passed since its first day,
  because of its last day or of a later version. A last day further away says when a law
  expires, and not that the amount stays the same until then. The days of a filter
  (``derived_relation``) don't matter, because the engine drops them.

Each amount has the address of its rule and a hash of the version: its numbers or
formula, its days, and the rule's kind, type and unit. The quotation that proves it isn't
part of the hash.

If a rule behind an output has no version on some day, the list says so. What only that
rule reads isn't counted from then on.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import yaml

from axiom_encode.dated_rule_join import (
    DESCRIPTIVE_RULE_FIELDS,
    DatedRuleJoinError,
    Series,
)
from axiom_encode.program_assemble import (
    AssembleError,
    Module,
    Rule,
    _day_after,
    _module_rules,
    _rule_lines,
)
from axiom_encode.program_compiled import (
    RELATION,
    CompileError,
    Item,
    Number,
    Program,
    Tools,
    compile_program,
)
from axiom_encode.program_slots import load_closure
from axiom_encode.program_years import load_years

AMOUNTS_SCHEMA = "axiom-encode/program-older-amounts/v1"
_DAY = re.compile(r"\d{4}-\d{2}-\d{2}")
_SHOWN = 6


@dataclass(frozen=True)
class OlderAmount:
    """One version of a rule that states a number and began before the year."""

    #: The rule where the version is written.
    rule: Rule
    #: Its place among the rule's versions.
    version: int
    numbers: tuple[Number, ...]
    #: The addresses under which the program holds it.
    rules_in_program: tuple[str, ...]
    #: The outputs that rest on it.
    read_by: tuple[str, ...]

    @property
    def begins(self) -> str:
        return self.rule.days[self.version][0]

    @property
    def counts(self) -> bool:
        """False if it holds only zeros inside a larger formula."""

        return any(number.counts for number in self.numbers)

    @property
    def sha256(self) -> str:
        return version_sha256(self.rule, self.version)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule": self.rule.ref,
            "line": self.rule.line,
            "version_sha256": self.sha256,
            "begins": self.begins,
            "ends": self.rule.days[self.version][1],
            "dtype": self.rule.dtype,
            "unit": self.rule.unit,
            "counts": self.counts,
            "numbers": [vars(number) for number in self.numbers],
            "rules_in_program": list(self.rules_in_program),
            "read_by": list(self.read_by),
        }


# --- the place of a version --------------------------------------------------------


def _plain(value: Any) -> Any:
    """``value`` in one form that JSON writes the same way each time."""

    if isinstance(value, Mapping):
        pairs = [[type(key).__name__, str(key), _plain(value[key])] for key in value]
        return {"rows": sorted(pairs, key=lambda pair: pair[:2])}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return str(value) if isinstance(value, date) else value


def version_sha256(rule: Rule, version: int) -> str:
    """A hash of what the engine computes with in one version of the rule."""

    content = {
        "rule": {
            key: value
            for key, value in rule.raw.items()
            if key not in DESCRIPTIVE_RULE_FIELDS
        },
        "version": {
            key: value
            for key, value in rule.raw["versions"][version].items()
            if key not in DESCRIPTIVE_RULE_FIELDS
        },
    }
    text = json.dumps(_plain(content), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


class Places:
    """Where the versions of the compiled program are written."""

    def __init__(
        self,
        program: Program,
        modules: Mapping[str, Module],
        series: Sequence[Series],
        own: Iterable[Rule],
    ) -> None:
        self._program = program
        self._modules = modules
        self._series = series
        self._own = tuple(own)

    def _homes(self, module: str, begins: str) -> list[str]:
        """The loaded files of the declared year in which the version begins, if
        ``module`` is one of that document's. The join puts all years into the first."""

        return [
            home
            for item in self._series
            if any(module in period.modules for period in item.periods)
            for period in item.periods
            if str(period.start) <= begins <= str(period.end)
            for home in sorted(period.modules)
            if home in self._modules
        ]

    def find(self, item: Item, version: int) -> tuple[Rule, int]:
        """The rule that states the version, and its number there."""

        address, begins = self._program.address(item), self._program.days(item)[version]
        by = self._program.sets.get(address, frozenset())
        if len(by) > 1 or any(rule in self._program.sets for rule in by):
            raise CompileError(
                f"{address}: more than one rule sets it, so its amounts have no one "
                f"place: {', '.join(sorted(by))}"
            )
        [address] = by or [address]
        module, _, name = address.rpartition("#")

        def stated(rules: Iterable[Rule]) -> list[tuple[Rule, int]]:
            return [
                (rule, index)
                for rule in rules
                for index, (start, _) in enumerate(rule.days)
                if rule.name == name and (item[0] == RELATION or start == begins[0])
            ]

        if module in self._modules:
            homes = self._homes(module, begins[0])
            found = stated(rule for home in homes for rule in self._modules[home].rules)
            found = found or stated(self._modules[module].rules)
        else:
            found = stated(self._own)
        if len(found) != 1:
            raise CompileError(
                f"{address}: the files state its version from {begins[0] or 'always'} "
                f"{len(found)} times, and not once"
            )
        return found[0]


@dataclass(frozen=True)
class Built:
    """A program as the engine runs it, and the files that state its rules."""

    name: str
    outputs: tuple[str, ...]
    program: Program
    places: Places
    #: The documents with declared years.
    series: tuple[Series, ...]


def build(root: Path, program_file: Path, tools: Tools) -> Built:
    """Build a program file. The program's own rules are as the composer wrote them.

    Such a rule's line is the one of its entry in the program file, and 0 if the
    composer added it."""

    data = program_file.read_bytes()
    spec = yaml.safe_load(data)
    if not isinstance(spec, Mapping) or not isinstance(spec.get("program"), str):
        raise AssembleError(f"{program_file} is no program file")
    name, outputs = spec["program"], spec.get("outputs")
    if not isinstance(outputs, list) or not outputs:
        raise AssembleError(f"{program_file} names no outputs")
    series = load_years(root).series
    program = compile_program(root, program_file, tools)
    lines, where = _rule_lines(data), f"program:{name}"
    own = _module_rules(program.written, where, str(program_file), lines)
    modules = load_closure(root, program.written.get("imports") or [])
    places = Places(program, modules, series, own)
    return Built(name, tuple(map(str, outputs)), program, places, series)


# --- the year ----------------------------------------------------------------------


def _a_year_after(day: str) -> str:
    return f"{int(day[:4]) + 1:04d}{day[4:]}"


def _last_day_before(day: str) -> str:
    """The day before ``day``, which may be a February 29 that doesn't exist."""

    year, month, rest = int(day[:4]), int(day[5:7]), int(day[8:])
    if rest > 1:
        return f"{day[:8]}{rest - 1:02d}"
    return (date(year, month, 1) - timedelta(days=1)).isoformat()


def _years(first: str, last: str) -> list[tuple[str, str]]:
    """The time from ``first`` to ``last`` in years, each with its days."""

    found = []
    while (after := _a_year_after(first)) <= last and first < "9998":
        # A year that begins on February 29 ends on February 28.
        found.append((first, _last_day_before(after)))
        first = after
    return [*found, (first, last)]


def _turns(days: Iterable[tuple[str, str | None]]) -> set[str]:
    """Every day on which one of the versions begins or is over."""

    found = {turn for start, end in days for turn in (start, _day_after(end))}
    return {turn for turn in found if turn}


def _over(program: Program, item: Item, version: int) -> bool:
    """Whether the engine never takes the version again after a year."""

    days = program.days(item)
    over = _a_year_after(days[version][0])
    later = [over, *(turn for turn in _turns(days) if turn > over)]
    return all(program.on(item, day) != [version] for day in later)


def _this_years(series: Iterable[Series], module: str, day: str) -> bool:
    """Whether the file stands in a declared year that ``day`` is one of."""

    return any(
        module in period.modules and str(period.start) <= day <= str(period.end)
        for item in series
        for period in item.periods
    )


def _days_to_ask(built: Built, output: str, first: str, last: str) -> list[str]:
    """The days of the year on which something behind ``output`` may change."""

    turns = _turns(
        [
            *(
                day
                for item in built.program.reached(output, None)
                for day in built.program.days(item)
            ),
            *(
                (str(period.start), str(period.end))
                for item in built.series
                for period in item.periods
            ),
        ]
    )
    return [first, *sorted(day for day in turns if first < day <= last)]


def _visits(
    built: Built, outputs: Iterable[str], first: str, last: str
) -> Iterator[tuple[str, str, str, dict[Item, list[int]]]]:
    """Each output, the first day of a year, a day of that year, and what the output
    rests on that day."""

    for output in outputs:
        for start, end in _years(first, last):
            for day in _days_to_ask(built, output, start, end):
                yield output, start, day, built.program.reached(output, day)


def older_amounts(
    built: Built, outputs: Iterable[str], first: str, last: str
) -> list[OlderAmount]:
    """Each version with a number that ``outputs`` read from ``first`` to ``last``
    and that began before the year, unless the files show that it is this year's."""

    found: dict[tuple[Rule, int], tuple[tuple[Number, ...], set[str], set[str]]] = {}
    program, places = built.program, built.places
    for output, start, day, reached in _visits(built, outputs, first, last):
        for item, version in ((item, v) for item in reached for v in reached[item]):
            numbers = program.reading(item, version).numbers
            if not numbers or program.days(item)[version][0] >= start:
                continue
            if item[0] != RELATION and _over(program, item, version):
                continue
            rule, index = place = places.find(item, version)
            if rule.days[index][0] >= start or _this_years(
                built.series, rule.module, day
            ):
                continue
            _, addresses, names = found.setdefault(place, (numbers, set(), set()))
            addresses.add(program.address(item))
            names.add(output)
    amounts = [
        OlderAmount(*place, numbers, tuple(sorted(addresses)), tuple(sorted(names)))
        for place, (numbers, addresses, names) in found.items()
    ]
    return sorted(amounts, key=lambda item: (item.rule.ref, item.begins))


def without_a_version(
    built: Built, outputs: Iterable[str], first: str, last: str
) -> list[dict[str, str]]:
    """The first day on which each output rests on rules without a version."""

    found = []
    program = built.program
    for output in outputs:
        for day in _days_to_ask(built, output, first, last):
            gone = sorted(
                program.address(item)
                for item, versions in program.reached(output, day).items()
                if not versions and program.days(item)
            )
            found += [{"output": output, "from": day, "rule": rule} for rule in gone]
            if gone:
                break
    return found


# --- the command -------------------------------------------------------------------


def _real_day(value: str) -> str:
    if not _DAY.fullmatch(value):
        raise argparse.ArgumentTypeError(f"{value!r} is no day like 2027-01-31")
    try:
        return date.fromisoformat(value).isoformat()
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"{value}: {error}") from error


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="axiom-encode programs amounts",
        description=(
            "List the amounts that a program's answers for a year read and that began "
            "before that year. Read-only, and it refuses nothing."
        ),
    )
    parser.add_argument("--root", type=Path, required=True, help="RuleSpec checkout")
    parser.add_argument(
        "--program-file",
        type=Path,
        required=True,
        help="a program, written by hand or by programs assemble --emit",
    )
    parser.add_argument(
        "--composer", type=Path, required=True, help="the axiom-compose program"
    )
    parser.add_argument(
        "--engine", type=Path, required=True, help="the axiom-rules-engine program"
    )
    for name, dest in (("--from", "first"), ("--to", "last")):
        parser.add_argument(
            name, dest=dest, type=_real_day, required=True, help="YYYY-MM-DD"
        )
    parser.add_argument("--json", type=Path, help="write the whole list as JSON")
    return parser


def _shown(item: OlderAmount) -> str:
    numbers = [f"{number.says} ({number.place})" for number in item.numbers]
    more = len(numbers) - _SHOWN
    shown = "; ".join(numbers[:_SHOWN]) + (f"; and {more} more" if more > 0 else "")
    line = f"line {item.rule.line}" if item.rule.line else "added by the composer"
    return (
        f"  {item.rule.ref} ({line}) since {item.begins}: {shown} "
        f"<- {', '.join(item.read_by)}"
    )


def run_amounts(argv: Iterable[str]) -> int:
    """Entry point of ``axiom-encode programs amounts``: 0, or 2 for bad input."""

    options = _parser().parse_args(list(argv))
    root, first, last = options.root.resolve(), options.first, options.last
    if options.json is not None:
        target = options.json.resolve()
        if target == root or root in target.parents:
            print("programs amounts: --json must be outside --root", file=sys.stderr)
            return 2
    try:
        if last < first:
            raise AssembleError(f"{first} to {last} is no time from one day to a later")
        tools = Tools(options.composer.absolute(), options.engine.absolute())
        built = build(root, options.program_file, tools)
        found = older_amounts(built, built.outputs, first, last)
        gone = without_a_version(built, built.outputs, first, last)
    except (OSError, AssembleError, CompileError, DatedRuleJoinError) as exc:
        print(f"programs amounts: {exc}", file=sys.stderr)
        return 2
    except yaml.YAMLError as exc:
        print(f"programs amounts: not YAML: {exc}", file=sys.stderr)
        return 2
    if options.json is not None:
        payload = {
            "schema": AMOUNTS_SCHEMA,
            "program": built.name,
            "from": first,
            "to": last,
            "outputs": list(built.outputs),
            "amounts": [item.to_dict() for item in found],
            "without_a_version": gone,
        }
        options.json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    amounts = [item for item in found if item.counts]
    files = {item.rule.module for item in amounts}
    print(
        f"{built.name}, {first} to {last}: older amounts {len(amounts)}, files {len(files)}"
    )
    for item in amounts:
        print(_shown(item))
    if zeros := [item for item in found if not item.counts]:
        print(f"only a 0 inside a formula, which is no amount: {len(zeros)}")
        for item in zeros:
            print(_shown(item))
    for item in gone:
        print("no answer: {output} from {from}: {rule} has no version".format_map(item))
    return 0
