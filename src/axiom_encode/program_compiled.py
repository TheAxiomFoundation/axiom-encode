"""A program as the engine runs it: joined, composed, compiled, and read as a tree.

The tools of the program build decide what an answer reads, and nothing here decides it
again. The years of one document are joined as the build joins them, the composer writes
the program, and the engine compiles it. Then imports are followed, a doubled name is
refused, a rule that ``sets`` another one has replaced it, and each formula is a tree.

This walks that one program and reads no rule file. It knows every kind of node that the
engine writes, with the fields of each. Anything else is refused and never skipped,
because it could hold a number. So is ``over_periods``, which reads other days too.

A number is any integer, decimal or day in a formula or a table, and any text with a
digit. Each one counts where it stands, so ``91 + 91`` has two. Three things that the
engine adds are left out: the row 0 that it asks for in a parameter that is no table, the
0 in the ``0 - 5`` that it makes of -5, and the keys that it repeats in the error of a
``match`` where none fits.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import yaml

from axiom_encode.program_year_join import check_composed_program, stage_joined_checkout

_SECONDS = 900
_ROOTS = "AXIOM_RULESPEC_REPO_ROOTS"
PARAMETER, DERIVED, RELATION = "parameters", "derived", "relations"

#: What a field of a node holds: a word about the node itself, a value, one node, one
#: that may be missing, or a list of them. A table's name stands for a name in it.
_WORD, _VALUE, _NODE, _MAYBE, _NODES = "word", "value", "node", "maybe", "nodes"
_TWO = {"left": _NODE, "right": _NODE}
_MANY = {"items": _NODES}
_RELATED = {"relation": RELATION, "current_slot": _WORD, "related_slot": _WORD}
_FIELDS: dict[str, dict[str, str]] = {
    "literal": {"value": _VALUE},
    "input": {"name": _WORD},
    "input_or_else": {"name": _WORD, "default": _VALUE},
    "derived": {"name": DERIVED},
    "parameter_lookup": {"parameter": PARAMETER, "index": _NODE},
    "period_start": {},
    "period_end": {},
    **dict.fromkeys(("add", "max", "min", "and", "or", "exactly_one"), _MANY),
    **dict.fromkeys(("sub", "mul", "div"), _TWO),
    **dict.fromkeys(("ceil", "floor"), {"value": _NODE}),
    "not": {"item": _NODE},
    "comparison": {**_TWO, "op": _WORD},
    "if": {"condition": _NODE, "then_expr": _NODE, "else_expr": _NODE},
    "no_match": {"subject": _NODE, "patterns": _NODES},
    "date_add_days": {"date": _NODE, "days": _NODE},
    "date_add_months": {"date": _NODE, "months": _NODE},
    "date_add_years": {"date": _NODE, "years": _NODE},
    "days_between": {"from": _NODE, "to": _NODE},
    "relation_member": _RELATED,
    "count_related": {**_RELATED, "where": _MAYBE},
    "sum_related": {**_RELATED, "value": _NODE, "where": _MAYBE},
}
_SIGNS = {"eq": "==", "ne": "!=", "lt": "<", "lte": "<=", "gt": ">", "gte": ">="}
_ZERO = {"kind": "literal", "value": {"kind": "integer", "value": 0}}

_ABOUT = ("id", "name", "unit", "source", "source_url", "corpus_citation_path")
_RULE_FIELDS = {
    PARAMETER: (*_ABOUT, "indexed_by", "versions"),
    DERIVED: (
        *(*_ABOUT, "entity", "dtype", "period", "rounding"),
        *("semantics", "expr", "versions"),
    ),
    RELATION: ("name", "arity", "slot_entities", "derivation"),
}
_DAYS = ("effective_from", "effective_to")
_VERSION_FIELDS = {PARAMETER: ("values",), DERIVED: ("semantics", "expr")}
_FILTER_FIELDS = (
    *("source_relation", "current_slot", "related_slot", "entity"),
    *("member_relation", "slot_entities", "predicate"),
)

_WRONG_FORM = (AttributeError, TypeError, ValueError)

#: A rule, parameter or relation of the program: its table and its name there.
Item = tuple[str, str]


class CompileError(ValueError):
    """The program can't be built, or holds something that can't be read."""


@dataclass(frozen=True)
class Tools:
    """The composer and the engine that build the program."""

    composer: Path
    engine: Path

    def __post_init__(self) -> None:
        for what in ("composer", "engine"):
            path = getattr(self, what)
            if not path.is_file() or not os.access(path, os.X_OK):
                raise CompileError(f"the {what} is missing: {path} is no program")


@dataclass(frozen=True)
class Number:
    says: str
    #: Where it stands in the version, from the outside to the inside. ``?`` is its own
    #: side of a comparison.
    place: tuple[str, ...]


@dataclass(frozen=True)
class Version:
    """One version of a rule. The engine reads one without a first day at any time."""

    begins: str | None
    ends: str | None
    #: What the engine computes with, as it writes it.
    says: Mapping[str, Any]
    numbers: tuple[Number, ...]
    reads: tuple[Item, ...]

    def holds(self, day: str) -> bool:
        return (self.begins or "") <= day and (self.ends is None or day <= self.ends)


# --- one version -------------------------------------------------------------------


def _has_only(value: Any, fields: Iterable[str], what: str) -> None:
    if not isinstance(value, Mapping):
        raise CompileError(f"{what} is no object")
    if other := sorted(set(value) - set(fields)):
        raise CompileError(f"{what} has the unknown field {other[0]!r}")


def _number(value: Any) -> str | None:
    """The number that a value of the engine is, or ``None`` for a yes or a word."""

    _has_only(value, ("kind", "value"), "a value")
    kind, says = value.get("kind"), value.get("value")
    if kind not in ("bool", "integer", "decimal", "text", "date") or says is None:
        raise CompileError(f"a value of the unknown kind {kind!r}")
    if kind == "bool" or (kind == "text" and not any(map(str.isdigit, says))):
        return None
    return str(says)


def _negative(node: Mapping[str, Any]) -> str | None:
    """The number that ``node`` is, if it's 0 less a number, with every digit of it."""

    if node["kind"] != "sub":
        return None
    left, right = (
        str(side["value"]["value"])
        if side["kind"] == "literal" and side["value"]["kind"] in ("integer", "decimal")
        else None
        for side in (node["left"], node["right"])
    )
    right = right or _negative(node["right"])
    if left is None or right is None or Decimal(left):
        return None
    return right[1:] if right.startswith("-") else f"-{right}"


def _step(node: Mapping[str, Any], field: str, place: int | None) -> str:
    """How a place names the way from ``node`` to what stands in one of its fields."""

    kind = node["kind"]
    if kind == "comparison":
        other = node["right" if field == "left" else "left"]
        name = other.get("name") or other.get("parameter") or "a formula"
        sides = ("?", name) if field == "left" else (name, "?")
        return f" {_SIGNS[node['op']]} ".join(sides)
    if kind == "if":
        return field.removesuffix("_expr")
    if kind == "parameter_lookup":
        return f"row of {node['parameter']}"
    return kind if field in ("item", "value") else f"{kind} {place or field}"


def _parts(
    node: Any, tables: frozenset[str], way: tuple[str, ...] = ()
) -> Iterator[Number | Item]:
    """Every number of a formula, and every rule that it reads, in its order."""

    kind = node.get("kind") if isinstance(node, Mapping) else None
    if kind not in _FIELDS:
        raise CompileError(f"a formula has a node of the unknown kind {kind!r}")
    fields = _FIELDS[kind]
    _has_only(node, ("kind", *fields), f"the node {kind!r}")
    for field, holds in fields.items():
        if node.get(field) is None and holds != _MAYBE:
            raise CompileError(f"the node {kind!r} lacks its {field}")
    if (says := _negative(node)) is not None:
        yield Number(says, way)
        return
    for field, holds in fields.items():
        value = node.get(field)
        if holds == _VALUE:
            if (says := _number(value)) is not None:
                more = (f"default of {node['name']}",) if field == "default" else ()
                yield Number(says, (*way, *more))
        elif holds in (_NODE, _MAYBE, _NODES):
            if holds == _NODES and not isinstance(value, list):
                raise CompileError(f"the {field} of a node {kind!r} is no list")
            children = value if holds == _NODES else [value]
            for place, child in enumerate(children, 1):
                if child is None and holds == _MAYBE:
                    continue
                step = _step(node, field, place if holds == _NODES else None)
                parts = _parts(child, tables, (*way, step))
                no_table = field == "index" and node["parameter"] not in tables
                if kind == "no_match" or (no_table and child == _ZERO):
                    parts = (part for part in parts if not isinstance(part, Number))
                yield from parts
        elif isinstance(value, (Mapping, list)):
            raise CompileError(f"the {field} of a node {kind!r} is no word")
        elif holds != _WORD:
            yield holds, value


def _cells(values: Mapping[str, Any], table: bool) -> Iterator[Number]:
    for row, cell in sorted(values.items(), key=lambda pair: int(pair[0])):
        if (says := _number(cell)) is not None:
            yield Number(says, (f"row {row}",) if table else ())


def _version(
    begins: str | None,
    ends: str | None,
    says: Mapping[str, Any],
    parts: Iterable[Number | Item],
) -> Version:
    for day in (begins, ends):
        if day is not None and date.fromisoformat(day).isoformat() != day:
            raise CompileError(f"{day!r} is no day like 2027-01-31")
    parts = list(parts)
    numbers = tuple(part for part in parts if isinstance(part, Number))
    reads = tuple(dict.fromkeys(p for p in parts if not isinstance(p, Number)))
    return Version(begins, ends, says, numbers, reads)


# --- the program -------------------------------------------------------------------


class Program:
    """The compiled program."""

    def __init__(self, compiled: Any) -> None:
        self._rules: dict[Item, Mapping[str, Any]] = {}
        for table, fields in _RULE_FIELDS.items():
            rules = compiled.get(table) if isinstance(compiled, Mapping) else None
            if not isinstance(rules, list):
                raise CompileError(f"the compiled program has no list of {table}")
            for rule in rules:
                _has_only(rule, fields, f"an entry of {table}")
                item = table, str(rule.get("name"))
                if item in self._rules:
                    both = sorted(str(r.get("id")) for r in (rule, self._rules[item]))
                    raise CompileError(
                        f"the program has {item[1]} twice: {' and '.join(both)}"
                    )
                self._rules[item] = rule
        self._tables = frozenset(
            name
            for (table, name), rule in self._rules.items()
            if table == PARAMETER and rule.get("indexed_by")
        )
        self._versions: dict[Item, tuple[Version, ...]] = {}

    def output(self, name: str) -> Item:
        tables = (PARAMETER, DERIVED)
        found = [(table, name) for table in tables if (table, name) in self._rules]
        if len(found) != 1:
            raise CompileError(f"the program works out {name} {len(found)} times")
        return found[0]

    def rule(self, item: Item) -> Mapping[str, Any]:
        """The rule as the engine writes it."""

        if item not in self._rules:
            raise CompileError(f"a formula reads {item[1]}, which no {item[0]} have")
        return self._rules[item]

    def address(self, item: Item) -> str | None:
        """The rule's full address. A rule of the program file itself has none."""

        address = item[1] if item[0] == RELATION else self.rule(item).get("id")
        return address if address and "#" in address else None

    def versions(self, item: Item) -> tuple[Version, ...]:
        """A relation that filters another one has one version, any other has none."""

        if item not in self._versions:
            rule = self.rule(item)
            try:
                self._versions[item] = tuple(self._read(item[0], rule))
            except CompileError as error:
                raise CompileError(f"{item[1]}: {error}") from error
            except (ArithmeticError, LookupError, *_WRONG_FORM) as error:
                raise CompileError(
                    f"{item[1]}: not the form that the engine writes: {error!r}"
                ) from error
        return self._versions[item]

    def _read(self, table: str, rule: Mapping[str, Any]) -> Iterator[Version]:
        if table == RELATION:
            if (says := rule.get("derivation")) is not None:
                _has_only(says, _FILTER_FIELDS, "a filter")
                source = RELATION, says["source_relation"]
                parts = _parts(says["predicate"], self._tables, ("filter",))
                # The engine drops the days of a filter.
                yield _version(None, None, says, [source, *parts])
            return
        versions = rule.get("versions")
        if not versions and table == PARAMETER:
            raise CompileError("it has no version")
        if not versions:
            says = {"semantics": rule["semantics"], "expr": rule["expr"]}
            yield _version(None, None, says, _parts(rule["expr"], self._tables))
        for version in versions or ():
            _has_only(version, (*_DAYS, *_VERSION_FIELDS[table]), "a version")
            says = {key: version[key] for key in _VERSION_FIELDS[table]}
            if table == DERIVED:
                parts = _parts(version["expr"], self._tables)
            else:
                parts = _cells(version["values"], rule["name"] in self._tables)
            begins, ends = version["effective_from"], version.get("effective_to")
            yield _version(str(begins), ends, says, parts)

    def on(self, item: Item, day: str) -> int | None:
        """The place of the version that the engine takes on ``day``: of those in
        force, the one that began last."""

        in_force = [
            (version.begins or "", index)
            for index, version in enumerate(self.versions(item))
            if version.holds(day)
        ]
        return max(in_force)[1] if in_force else None

    def reached(self, output: str, day: str) -> dict[Item, int | None]:
        """What ``output`` rests on that day, each with the version that holds."""

        found: dict[Item, int | None] = {}
        left = [self.output(output)]
        while left:
            if (item := left.pop()) not in found:
                found[item] = place = self.on(item, day)
                if place is not None:
                    left += self.versions(item)[place].reads
        return found

    def turns(self, first: str, last: str) -> list[str]:
        """``first`` and every later day up to ``last`` on which a version changes."""

        days = {first}
        for item in self._rules:
            for version in self.versions(item):
                days.add(version.begins or first)
                if version.ends is not None and version.ends < last:
                    after = date.fromisoformat(version.ends) + timedelta(days=1)
                    days.add(after.isoformat())
        return sorted(day for day in days if first <= day <= last)


# --- the build ---------------------------------------------------------------------


def _run(what: str, command: Sequence[object], tree: Path, work: Path) -> None:
    try:
        done = subprocess.run(
            [str(part) for part in command],
            cwd=work,
            env={**os.environ, _ROOTS: str(tree)},
            capture_output=True,
            text=True,
            check=False,
            timeout=_SECONDS,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise CompileError(f"the {what} did not finish: {error}") from error
    if done.returncode:
        said = (done.stderr.strip() or done.stdout.strip()).splitlines()[-3:]
        raise CompileError(f"the {what} refuses the program: {' '.join(said)[:1000]}")


def compile_program(root: Path, program_file: Path, tools: Tools) -> Program:
    """Build ``program_file`` from the checkout ``root`` as the program build does."""

    root, program_file = root.resolve(), program_file.resolve()
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder).resolve()
        composed, compiled = work / "composed.yaml", work / "compiled.json"
        tree, spec = root, program_file
        if (joined := stage_joined_checkout(root, program_file, work)) is not None:
            tree, spec = joined.root, joined.spec
        command = [tools.composer, spec, "-o", composed, "--rulespec-root", tree]
        _run("composer", command, tree, work)
        try:
            if joined is not None:
                check_composed_program(joined, composed)
            command = ["compile", "--program", composed, "--output", compiled]
            _run("engine", [tools.engine, *command], tree, work)
            program = json.loads(compiled.read_bytes())["program"]
        except (OSError, LookupError, TypeError, yaml.YAMLError) as error:
            raise CompileError(f"no program came out: {error!r}") from error
        return Program(program)
