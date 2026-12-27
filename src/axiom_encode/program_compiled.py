"""A program as the engine runs it: joined, composed, compiled, and read as a tree.

The tools of the program build decide what an answer reads, and nothing here decides it
again. The years of one document are joined as the build joins them, the composer writes
the program, and the engine compiles it. Then imports are followed, a doubled name is
refused, a rule that ``sets`` another one has replaced it, and each formula is a tree.

This walks that one program. It knows every kind of expression that the engine writes. An
unknown kind is refused and never skipped, because it could hold an amount.

**The numbers** of a version are all numbers and days of its tree or its table, each with
its place, whatever they mean: an amount, a rate, an age, a code, the key of a ``match``.
A text counts too if it has a digit. Yes and no are no numbers.

**A 0** counts where it's a result: the whole value, a table's cell, what one branch of an
``if`` or ``match`` gives, a default, and a factor. Elsewhere, as in ``max(0, x)`` or
``x > 0``, it's named and doesn't count.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

import yaml

from axiom_encode.program_slots import load_closure
from axiom_encode.program_year_join import check_composed_program, stage_joined_checkout

_SECONDS = 900
_ROOTS = "AXIOM_RULESPEC_REPO_ROOTS"

#: What stands inside each kind of expression, in the engine's order.
_PARTS = {
    "literal": (),
    "input": (),
    "input_or_else": (),
    "derived": (),
    "period_start": (),
    "period_end": (),
    "parameter_lookup": ("index",),
    "add": ("items",),
    "sub": ("left", "right"),
    "mul": ("left", "right"),
    "div": ("left", "right"),
    "max": ("items",),
    "min": ("items",),
    "ceil": ("value",),
    "floor": ("value",),
    "date_add_days": ("date", "days"),
    "date_add_months": ("date", "months"),
    "date_add_years": ("date", "years"),
    "days_between": ("from", "to"),
    "count_related": ("where",),
    "sum_related": ("value", "where"),
    "if": ("condition", "then_expr", "else_expr"),
    "comparison": ("left", "right"),
    "relation_member": (),
    "and": ("items",),
    "or": ("items",),
    "exactly_one": ("items",),
    "not": ("item",),
}
#: The engine stops here with an error, which names the keys of the ``match`` again.
_NO_VALUE = "no_match"
#: The row that the engine asks for in a parameter that is no table.
_NO_ROW = {"kind": "literal", "value": {"kind": "integer", "value": 0}}
_BRANCHES = {"then_expr": "then", "else_expr": "else"}
_SIGNS = {"eq": "==", "ne": "!=", "lt": "<", "lte": "<=", "gt": ">", "gte": ">="}

#: A rule, parameter or relation of the program: its table and its name there.
Item = tuple[str, str]
PARAMETER, DERIVED, RELATION = "parameters", "derived", "relations"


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
    #: Where it stands in the version, from the outside to the inside.
    place: str
    #: False for a 0 that is no result.
    counts: bool


@dataclass(frozen=True)
class Reading:
    """The numbers of one version, and what it reads."""

    numbers: tuple[Number, ...]
    reads: tuple[Item, ...]


# --- one version -------------------------------------------------------------------


def _literal(value: Mapping[str, Any], place: Sequence[str], result: bool) -> Iterator:
    kind, says = value["kind"], str(value["value"])
    if kind == "bool" or (kind == "text" and not any(map(str.isdigit, says))):
        return
    if kind not in ("integer", "decimal", "date", "text"):
        raise CompileError(f"a value of the unknown kind {kind!r}")
    zero = kind in ("integer", "decimal") and not Decimal(says)
    yield Number(says, ", ".join(place) or "the whole value", result or not zero)


def _signed(node: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """The number that ``node`` is. The engine writes -5 as 0 - 5."""

    if node.get("kind") == "literal":
        return (
            node["value"] if node["value"]["kind"] in ("integer", "decimal") else None
        )
    if node.get("kind") != "sub" or node["left"].get("kind") != "literal":
        return None
    left, right = _signed(node["left"]), _signed(node["right"])
    if left is None or right is None or Decimal(str(left["value"])):
        return None
    return {"kind": "decimal", "value": str(-Decimal(str(right["value"])))}


def _short(node: Mapping[str, Any]) -> str:
    name = node.get("name") or node.get("parameter")
    return str(name) if name else "a formula"


def _step(node: Mapping[str, Any], part: str) -> str:
    """How a place names the way from ``node`` to one of its parts."""

    kind = node["kind"]
    if kind == "comparison":
        other = node["right" if part == "left" else "left"]
        return f"{_SIGNS.get(node['op'], node['op'])} {_short(other)}"
    if kind == "if":
        return _BRANCHES.get(part, part)
    if kind == "parameter_lookup":
        return f"row of {node['parameter']}"
    return kind if part in ("items", "item", "value") else f"{kind} {part}"


def _tree(
    node: Any, place: tuple[str, ...], result: bool, rows: Iterable[str]
) -> Iterator[Number | Item]:
    kind = node.get("kind") if isinstance(node, Mapping) else None
    if kind == _NO_VALUE:
        return
    known = _PARTS.get(kind)
    if known is None:
        raise CompileError(f"an expression of the unknown kind {kind!r}")
    inside = {key for key, value in node.items() if isinstance(value, (dict, list))}
    if new := inside - {*known, "value", "default"}:
        raise CompileError(f"{kind!r} with the unknown part {sorted(new)[0]!r}")
    if (number := _signed(node)) is not None:
        yield from _literal(number, place, result)
        return
    if kind == "literal":
        yield from _literal(node["value"], place, result)
    elif kind == "input_or_else":
        yield from _literal(
            node["default"], (*place, f"default of {node['name']}"), True
        )
    elif kind == "derived":
        yield DERIVED, node["name"]
    elif kind == "parameter_lookup":
        yield PARAMETER, node["parameter"]
        if node["parameter"] not in rows and node["index"] == _NO_ROW:
            return
    elif "relation" in node:
        yield RELATION, node["relation"]
    for part in known:
        value = node[part]
        for item in value if isinstance(value, list) else [value]:
            if item is not None:
                gives = part in _BRANCHES or kind in ("mul", "div")
                yield from _tree(item, (*place, _step(node, part)), gives, rows)


# --- the program -------------------------------------------------------------------


def _by_name(items: Iterable[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    found: dict[str, Mapping[str, Any]] = {}
    for item in items:
        if (other := found.setdefault(item["name"], item)) is not item:
            both = sorted(str(one.get("id")) for one in (other, item))
            raise CompileError(
                f"the compiled program has {item['name']} twice: {' and '.join(both)}"
            )
    return found


class Program:
    """The compiled program, with what the composer wrote for it."""

    def __init__(
        self,
        compiled: Mapping[str, Any],
        written: Mapping[str, Any],
        sets: Mapping[str, frozenset[str]],
    ) -> None:
        #: The composed program: its own rules, and the files that it imports.
        self.written = written
        #: A rule's address, and the addresses of the rules that replace it.
        self.sets = sets
        self._tables = {
            table: _by_name(compiled.get(table) or ())
            for table in (PARAMETER, DERIVED, RELATION)
        }
        self._rows = frozenset(
            name
            for name, item in self._tables[PARAMETER].items()
            if item.get("indexed_by")
        )
        self._readings: dict[tuple[Item, int], Reading] = {}

    def output(self, name: str) -> Item:
        for table in (DERIVED, PARAMETER):
            if name in self._tables[table]:
                return table, name
        raise CompileError(f"the compiled program doesn't work out {name}")

    def address(self, item: Item) -> str:
        """The full address of a rule; only its name for one of the program's own."""

        table, name = item
        address = name if table == RELATION else self._tables[table][name].get("id")
        return (address or name).replace("#relation.", "#")

    def days(self, item: Item) -> list[tuple[str, str | None]]:
        """The first and last day of each version. A filter has one without days."""

        table, name = item
        if table == RELATION:
            derived = self._tables[table].get(name, {}).get("derivation")
            return [("", None)] if derived else []
        if name not in self._tables[table]:
            raise CompileError(f"the compiled program lacks {name}, which a rule reads")
        versions = self._tables[table][name].get("versions")
        if not versions:
            raise CompileError(f"{name} has no version in the compiled program")
        return [(item["effective_from"], item.get("effective_to")) for item in versions]

    def on(self, item: Item, day: str) -> list[int]:
        """The version that the engine takes on ``day``: the latest one in force."""

        days = self.days(item)
        if item[0] == RELATION:
            return list(range(len(days)))
        in_force = [
            (start, index)
            for index, (start, end) in enumerate(days)
            if start <= day and (end is None or day <= end)
        ]
        return [max(in_force)[1]] if in_force else []

    def reading(self, item: Item, version: int) -> Reading:
        if (item, version) not in self._readings:
            try:
                self._readings[item, version] = self._read(item, version)
            except CompileError as error:
                raise CompileError(f"{self.address(item)}: {error}") from error
            except (KeyError, TypeError, AttributeError) as error:
                raise CompileError(
                    f"{self.address(item)}: not the form that the engine writes: {error!r}"
                ) from error
        return self._readings[item, version]

    def _read(self, item: Item, version: int) -> Reading:
        table, name = item
        found: list[Number | Item] = []
        if table == RELATION:
            filters = self._tables[table][name]["derivation"]
            found = [(RELATION, filters["source_relation"])]
            found += _tree(filters["predicate"], ("filter",), False, self._rows)
        else:
            says = self._tables[table][name]["versions"][version]
            if table == PARAMETER:
                for row, cell in sorted(
                    says["values"].items(), key=lambda pair: int(pair[0])
                ):
                    place = (f"row {row}",) if name in self._rows else ()
                    found += _literal(cell, place, True)
            else:
                found += _tree(says["expr"], (), True, self._rows)
        return Reading(
            tuple(dict.fromkeys(part for part in found if isinstance(part, Number))),
            tuple(
                dict.fromkeys(part for part in found if not isinstance(part, Number))
            ),
        )

    def reached(self, output: str, day: str | None) -> dict[Item, list[int]]:
        """What ``output`` rests on, with the version of ``day``, or with all."""

        found: dict[Item, list[int]] = {}
        left = [self.output(output)]
        while left:
            item = left.pop()
            if item in found:
                continue
            found[item] = (
                list(range(len(self.days(item)))) if day is None else self.on(item, day)
            )
            for version in found[item]:
                left += self.reading(item, version).reads
        return found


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


def _replacements(tree: Path, imports: Sequence[str]) -> dict[str, frozenset[str]]:
    """Each rule that a loaded file ``sets``, and the rules whose versions it gets."""

    found: dict[str, set[str]] = {}
    for module in load_closure(tree, imports).values():
        for rule in module.rules:
            relation = rule.raw.get("source_relation")
            if isinstance(relation, Mapping) and relation.get("type") == "sets":
                target, value = (
                    str(relation.get(key) or "").strip() for key in ("target", "value")
                )
                if "#" in target and "#" in value and target != value:
                    found.setdefault(target, set()).add(value)
    return {target: frozenset(values) for target, values in found.items()}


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
        if joined is not None:
            check_composed_program(joined, composed)
        command = [tools.engine, "compile", "--program", composed, "--output", compiled]
        _run("engine", command, tree, work)
        try:
            written = yaml.safe_load(composed.read_bytes())
            program = json.loads(compiled.read_bytes())["program"]
        except (OSError, ValueError, KeyError, yaml.YAMLError) as error:
            raise CompileError(f"no program came out: {error}") from error
        return Program(
            program, written, _replacements(tree, written.get("imports") or [])
        )
