"""Which older amounts the answers of a program read. A report, and no refusal.

A program answers for a year. An amount that began before that year may still hold,
like an age limit, or it may be last year's, like an amount that is printed anew
every year. The files don't say which. This names every such amount, so that
somebody can look at each one.

**What counts.** Every version of a rule or parameter that an output rests on, on any
day of the year, if it states a number and began before the year. A longer time is
asked about year by year from its first day. A number is what
``program_formula_use.formula_numbers`` says: every number and quoted day of the
formula or of a table's cells, whatever it means and however it is written. A rate, an
age, 12 months and 100 percent count too. A text that can't be read counts, and so do
a rule without versions and a version without a first day.

**What doesn't count,** because the files show that the amount is this year's:

* its file stands in a year that ``.axiom/dated-rule-series.json`` declares, and the day
  is one of that year;
* the version lasts one year at most, by its own last day or because a later version of
  the rule begins. A last day further away says when a law expires, and not that the
  amount stays the same until then.

Each amount has the address of its rule and a hash of what the rule says there. The hash
changes with the version, its proof, the rule's type or unit. It stays when only the
pins of imported files change, or another version of the rule.

If a rule behind an output has no version on some day, the list says so. What only that
rule reads isn't counted from then on. A name that two loaded files define is unclear,
and nothing behind it is counted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import yaml

from axiom_encode.dated_rule_join import DESCRIPTIVE_RULE_FIELDS, DatedRuleJoinError
from axiom_encode.program_assemble import (
    AssembleError,
    Rule,
    Walk,
    Way,
    _day_after,
    _load_inputs,
    _not_in_force,
    load_slot_map,
    program_scope_targets,
    program_transformations,
    walk,
)
from axiom_encode.program_facts import Fact, FactsError, load_facts
from axiom_encode.program_formula_use import formula_numbers
from axiom_encode.program_slots import load_closure
from axiom_encode.program_years import Years, load_years

AMOUNTS_SCHEMA = "axiom-encode/program-older-amounts/v1"
_DAY = re.compile(r"\d{4}-\d{2}-\d{2}")
_DAYS = frozenset({"effective_from", "effective_to", "from", "to"})
_VERSION_OF_ATOM = re.compile(r"versions\[(\d+)\]\.?")
#: The engine drops the days of a filter, so each of its versions holds always.
_FILTER = "derived_relation"
#: Fields of a hand-written program's entry that say nothing about its value.
_ENTRY_FIELDS = frozenset(
    {"name", "pattern", "entity", "dtype", "period", "unit", "effective_from", "source"}
)


@dataclass(frozen=True)
class OlderAmount:
    """One version of a rule that states a number and began before the year."""

    rule: Rule
    #: Its place among the rule's versions; ``None`` for a rule without versions.
    version: int | None
    begins: str
    ends: str | None
    numbers: tuple[str, ...]
    sha256: str
    #: The outputs that rest on it.
    read_by: tuple[str, ...]
    #: The rules whose formulas read it on such a day, and each answer that it is.
    direct: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule": self.rule.ref,
            "line": self.rule.line,
            "version_sha256": self.sha256,
            "begins": self.begins,
            "ends": self.ends,
            "dtype": self.rule.dtype,
            "unit": self.rule.unit,
            "numbers": list(self.numbers),
            "read_by": list(self.read_by),
        }


# --- one version -------------------------------------------------------------------


def _cells(value: Any) -> Iterable[str]:
    """Every text and number of a value, without the keys of its rows."""

    if isinstance(value, Mapping):
        value = list(value.values())
    if isinstance(value, (list, tuple)):
        for item in value:
            yield from _cells(item)
    elif value is not None:
        yield str(value)


def _said(rule: Rule, version: int | None) -> Mapping[str, Any]:
    """What the version says, or the whole rule if it has no versions."""

    if version is None:
        skip = {*DESCRIPTIVE_RULE_FIELDS, "kind", "entity", "dtype", "period", "unit"}
        return {key: value for key, value in rule.raw.items() if key not in skip}
    says = rule.raw["versions"][version]
    return {key: value for key, value in says.items() if key not in _DAYS}


def _numbers(
    rule: Rule, version: int | None, codes: Mapping[str, Collection[int]]
) -> tuple[str, ...]:
    found: list[str] = []
    for cell in _cells(_said(rule, version)):
        numbers = formula_numbers(cell, codes)
        if numbers is None:
            text = " ".join(cell.split())
            numbers = (f"{text[:57]}... (not read)" if len(text) > 60 else text,)
        found += numbers
    if version is None and not found:
        found.append("no version, so no first day")
    return tuple(found)


def _proof(rule: Rule, version: int) -> list[Any]:
    """The version's proof, without the pins of imported files."""

    metadata = rule.raw.get("metadata")
    proof = metadata.get("proof") if isinstance(metadata, Mapping) else None
    atoms = proof.get("atoms") if isinstance(proof, Mapping) else None
    found = []
    for atom in atoms if isinstance(atoms, list) else ():
        if not isinstance(atom, Mapping):
            continue
        place = _VERSION_OF_ATOM.match(str(atom.get("path")))
        if place is None or int(place[1]) != version:
            continue
        kept = dict(atom, path=str(atom["path"])[place.end() :])
        if isinstance(atom.get("import"), Mapping):
            kept["import"] = {k: v for k, v in atom["import"].items() if k != "hash"}
        found.append(kept)
    return found


def version_sha256(rule: Rule, version: int | None) -> str:
    """A hash of what the rule says in one version, or in all without versions."""

    content: dict[str, Any] = {"rule": dict(rule.raw)}
    if version is not None:
        content = {
            "rule": {
                key: value
                for key, value in rule.raw.items()
                if key == "name" or key not in DESCRIPTIVE_RULE_FIELDS
            },
            "version": rule.raw["versions"][version],
            "proof": _proof(rule, version),
        }
    text = json.dumps(content, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode()).hexdigest()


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


def _within_a_year(begins: str, ends: str | None, later: Iterable[str]) -> bool:
    """Whether a version that begins on ``begins`` is over after one year at most.

    ``later`` are the days on which other versions of the rule begin.
    """

    if not _DAY.fullmatch(begins):
        return False
    over = _a_year_after(begins)
    return (ends is not None and ends < over) or any(day <= over for day in later)


def _this_years_paper(
    rule: Rule, begins: str, day: str, result: Walk, years: Years
) -> bool:
    """Whether the rule stands in a declared year that ``day`` is one of."""

    homes = result.loaded.homes.get(rule.name, ())
    for series in years.series:
        for period in series.periods:
            if not str(period.start) <= day <= str(period.end):
                continue
            if rule.module in period.modules and rule.module not in homes:
                return True
            # A joined rule has a version for each year.
            if set(homes) & set(period.modules) and begins >= str(period.start):
                return True
    return False


def _turns(way: Way, output: Rule, years: Years, first: str, last: str) -> list[str]:
    """The days of the year on which something behind ``output`` may change."""

    days = {
        turn
        for rule in way.on([output], None)
        for start, end in rule.days
        for turn in (start, _day_after(end))
    } | {
        turn
        for series in years.series
        for period in series.periods
        for turn in (str(period.start), _day_after(str(period.end)))
    }
    return [first, *sorted(day for day in days if day and first < day <= last)]


def _versions_on(rule: Rule, day: str) -> list[int | None]:
    listed = rule.raw.get("versions")
    if not rule.days or not isinstance(listed, list) or len(listed) != len(rule.days):
        return [None] if rule.kind != "data_relation" else []
    if rule.kind == _FILTER:
        return list(range(len(rule.days)))
    version = rule.version_on(day)
    return [] if version is None else [version]


def _is_older(
    rule: Rule,
    version: int | None,
    first: str,
    day: str,
    result: Walk,
    years: Years,
) -> bool:
    """Whether the version, which holds on ``day``, is from before the year that
    begins on ``first``, and nothing shows that it is this year's."""

    if version is None:
        return True
    begins, ends = rule.days[version]
    if _DAY.fullmatch(begins) and begins >= first:
        return False
    if _this_years_paper(rule, begins, day, result, years):
        return False
    later = [start for start, _ in rule.days if start > day]
    return rule.kind == _FILTER or not _within_a_year(begins, ends, later)


def _readers(way: Way, rules: Iterable[Rule], read: Rule, day: str) -> set[str]:
    """Those of ``rules`` whose own formula reads ``read`` on ``day``."""

    return {rule.ref for rule in rules if read in way.reads(rule, rule.reads_on(day))}


def older_amounts(
    outputs: Sequence[str],
    result: Walk,
    years: Years,
    facts: Mapping[str, Fact],
    first: str,
    last: str,
) -> list[OlderAmount]:
    """Each version with a number that ``outputs`` read from ``first`` to ``last``
    and that began before the year, unless the files show that it is this year's."""

    way = Way(result.known(), result.relations)
    # A name that a rule works out is no fact, whatever the list says.
    codes = {
        name: facts[name].codes
        for name in result.slots
        if name in facts and facts[name].codes
    }
    read: dict[tuple[Rule, int | None], set[str]] = {}
    direct: dict[tuple[Rule, int | None], set[str]] = {}
    for name in outputs:
        output = result.reached.get(name)
        for start, end in _years(first, last) if output else ():
            for day in _turns(way, output, years, start, end):
                rules = way.on([output], day)
                for rule in rules:
                    for version in _versions_on(rule, day):
                        if not _is_older(rule, version, start, day, result, years):
                            continue
                        read.setdefault((rule, version), set()).add(name)
                        readers = direct.setdefault((rule, version), set())
                        readers |= _readers(way, rules, rule, day)
                        if rule == output:
                            readers.add(f"the answer {name}")
    found = []
    for (rule, version), names in read.items():
        if numbers := _numbers(rule, version, codes):
            begins, ends = ("", None) if version is None else rule.days[version]
            sha256 = version_sha256(rule, version)
            found.append(
                OlderAmount(
                    rule,
                    version,
                    begins,
                    ends,
                    numbers,
                    sha256,
                    tuple(sorted(names)),
                    tuple(sorted(direct[rule, version])),
                )
            )
    return sorted(found, key=lambda item: (item.rule.ref, item.begins))


def without_a_version(
    outputs: Sequence[str], result: Walk, years: Years, first: str, last: str
) -> list[dict[str, str]]:
    """The first day on which each output rests on rules without a version, and why."""

    way = Way(result.known(), result.relations)
    found = []
    for name in outputs:
        output = result.reached.get(name)
        for day in _turns(way, output, years, first, last) if output else ():
            gone = {
                rule.ref: why
                for rule in way.on([output], day)
                if (why := _not_in_force(rule, day)) is not None
            }
            found += [
                {"output": name, "from": day, "rule": ref, "why": why}
                for ref, why in sorted(gone.items())
            ]
            if gone:
                break
    return found


# --- the command -------------------------------------------------------------------


def _entries(program: str, spec: Mapping[str, Any]) -> list[Rule]:
    """The entries of a hand-written program as rules with one version."""

    entries = {
        item["name"]: item
        for item in spec.get("transformations") or []
        if isinstance(item, Mapping) and isinstance(item.get("name"), str)
    }
    rules = []
    for rule in program_transformations(program, spec):
        item = entries[rule.name]
        says = {key: item[key] for key in item if key not in _ENTRY_FIELDS}
        rules.append(
            replace(
                rule,
                days=((str(item.get("effective_from") or ""), None),),
                version_reads=(rule.reads,),
                raw={"name": rule.name, "versions": [says]},
            )
        )
    return rules


def _read_program_file(root: Path, path: Path) -> tuple[str, list[str], Walk, Years]:
    """What a hand-written program file loads and connects, as the engine reads it."""

    spec = yaml.safe_load(path.read_bytes())
    if not isinstance(spec, Mapping) or not isinstance(spec.get("program"), str):
        raise AssembleError(f"{path} is no program file")
    program, outputs = spec["program"], spec.get("outputs")
    if not isinstance(outputs, list) or not outputs:
        raise AssembleError(f"{path} names no outputs")
    years = load_years(root)
    targets = program_scope_targets(program, spec)
    modules = load_closure(root, [*targets, *years.modules()])
    if missing := sorted(set(targets) - set(modules)):
        raise AssembleError(f"{path} names files that aren't there: {missing}")
    result = walk(
        outputs,
        targets,
        modules,
        _entries(program, spec),
        discover=True,
        years=years,
    )
    return program, [str(name) for name in outputs], result, years


def _read_slot_map(root: Path, path: Path) -> tuple[str, list[str], Walk, Years]:
    slot_map = load_slot_map(path)
    modules, *_, years = _load_inputs(root, slot_map)
    result = walk(
        slot_map.outputs,
        slot_map.roots,
        modules,
        discover=True,
        pool=slot_map.pool,
        years=years,
    )
    return slot_map.program, list(slot_map.outputs), result, years


def _unclear(outputs: Sequence[str], result: Walk) -> list[str]:
    found = [
        f"{name}: {' and '.join(files)} both define it"
        for name, files in sorted({**result.conflicts, **result.ambiguous}.items())
    ]
    if result.loaded.trouble is not None:
        found.append(f"the declared years are not one rule: {result.loaded.trouble}")
    found += [
        f"{name}: no loaded file works out this output"
        for name in outputs
        if name not in result.reached and name not in result.conflicts
    ]
    return found


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="axiom-encode programs amounts",
        description=(
            "List the amounts that a program's answers for a year read and that began "
            "before that year. Read-only, and it refuses nothing."
        ),
    )
    parser.add_argument("--root", type=Path, required=True, help="RuleSpec checkout")
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--slot-map", type=Path, help="the request of the composer")
    which.add_argument("--program-file", type=Path, help="a program written by hand")
    parser.add_argument("--from", dest="first", required=True, help="YYYY-MM-DD")
    parser.add_argument("--to", dest="last", required=True, help="YYYY-MM-DD")
    parser.add_argument("--json", type=Path, help="write the list as JSON")
    return parser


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
        if not all(map(_DAY.fullmatch, (first, last))) or last < first:
            raise AssembleError(f"{first} to {last} is no time from one day to a later")
        if options.slot_map is not None:
            read = _read_slot_map(root, options.slot_map)
        else:
            read = _read_program_file(root, options.program_file)
        program, outputs, result, years = read
        found = older_amounts(outputs, result, years, load_facts(root), first, last)
        gone = without_a_version(outputs, result, years, first, last)
    except (OSError, AssembleError, FactsError, DatedRuleJoinError) as exc:
        print(f"programs amounts: {exc}", file=sys.stderr)
        return 2
    except yaml.YAMLError as exc:
        print(f"programs amounts: not YAML: {exc}", file=sys.stderr)
        return 2
    unclear = _unclear(outputs, result)
    if options.json is not None:
        payload = {
            "schema": AMOUNTS_SCHEMA,
            "program": program,
            "from": first,
            "to": last,
            "outputs": outputs,
            "amounts": [item.to_dict() for item in found],
            "without_a_version": gone,
            "unclear": unclear,
        }
        options.json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    files = {item.rule.module for item in found}
    print(
        f"{program}, {first} to {last}: older amounts {len(found)}, files {len(files)}"
    )
    for item in found:
        shown = ", ".join(item.numbers[:6]) + (" ..." if len(item.numbers) > 6 else "")
        print(
            f"  {item.rule.ref} (line {item.rule.line}) since "
            f"{item.begins or 'always'}: {shown} <- {', '.join(item.read_by)}"
        )
    for item in gone:
        print("no answer: {output} from {from}: {rule} {why}".format_map(item))
    for line in unclear:
        print(f"unclear: {line}")
    return 0
