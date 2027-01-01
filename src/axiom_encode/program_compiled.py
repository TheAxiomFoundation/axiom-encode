"""A program as the engine runs it: joined, composed, compiled, and read as a tree.

The tools of the program build decide what an answer reads, and nothing here decides it
again. The years of one document are joined as the build joins them, the composer writes
the program, and the engine compiles it. Then imports are followed, a doubled name is
refused, a rule that ``sets`` another one has replaced it, and each formula is a tree.
The join reads rule files, and so does the check that each name is there once. The rest
looks at the compiled program alone.

It leaves nothing out and changes nothing. A number is any integer, decimal or day in a
formula, a table or the key of a table's row, and any text with a digit. Each one counts
where it stands, as the engine writes it. For a minus in a formula it writes ``0 - 49``,
so a 0 and a 49. A parameter that is no table is read at row 0, so a 0 again.

It refuses what it doesn't know. Every part of the program has a known form, and the
whole program is checked before anything is read, also what no output reaches.
``over_periods`` isn't known, because it reads other days too.

Some digits in the program are no numbers of a rule: those in a name, how many a currency
has after its point, the places in a relation, and the notes that the engine never reads.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import yaml

from axiom_encode.program_year_join import (
    check_composed_program,
    is_copied,
    require_each_name_once,
    stage_joined_checkout,
)

_SECONDS = 900
_ROOTS = "AXIOM_RULESPEC_REPO_ROOTS"
_FORMAT = 2
PARAMETER, DERIVED, RELATION = "parameters", "derived", "relations"
#: What somebody has to answer. No table of the program has these; the engine may list
#: them in the file's metadata, which nothing here reads.
INPUT = "inputs"

#: What a field may hold. One that may be ``None`` may also be missing.
_HOLDS: dict[str, Any] = {
    **{"word": str, "text": str | None, "count": int, "any": object, "no": type(None)},
    **{"object": dict, "list": list, "versions": list, "words": list | None},
    # What the reader follows: a value, a node of a formula, one that may be missing,
    # a list of them, and a name in the table that it's called after.
    **{"value": dict, "node": dict, "maybe": dict | None, "nodes": list},
    **{PARAMETER: str, DERIVED: str, RELATION: str, INPUT: str},
}
_ONE_OF: dict[str, tuple[str | None, ...]] = {
    "semantics": ("scalar", "judgment"),
    "dtype": ("judgment", "bool", "integer", "decimal", "text", "date"),
    "rounding": (None, "half_up", "half_even", "floor", "ceil"),
}


def _form(**names: str) -> dict[str, str]:
    """The fields of an object: ``node="left right"`` are two that hold a node."""

    return {name: holds for holds, some in names.items() for name in some.split()}


_ARTIFACT = _form(any="metadata", text="engine_version", object="program")
_ARTIFACT |= _form(count="artifact_format_version")
_PROGRAM = _form(list="units relations parameters derived", any="module", no="extends")
_ABOUT = _form(word="name", text="id unit source source_url corpus_citation_path")
_FORMULA = _form(semantics="semantics", node="expr")
_SLOTS = _form(count="current_slot related_slot")
_RULES = {
    PARAMETER: _ABOUT | _form(text="indexed_by", list="versions"),
    DERIVED: _ABOUT | _FORMULA | _form(versions="versions", text="period"),
    RELATION: _form(word="name", count="arity", words="slot_entities"),
}
_RULES[DERIVED] |= _form(word="entity", dtype="dtype", rounding="rounding")
_RULES[RELATION] |= _form(maybe="derivation")
_DAYS = _form(word="effective_from", text="effective_to")
_VERSION = {PARAMETER: _DAYS | _form(object="values"), DERIVED: _DAYS | _FORMULA}
_FILTER = _form(word="source_relation", node="predicate", words="slot_entities")
_FILTER |= _SLOTS | _form(text="entity member_relation")
_RELATED = _form(relations="relation") | _SLOTS
_NODES = {
    "literal": _form(value="value"),
    "input": _form(inputs="name"),
    "input_or_else": _form(inputs="name", value="default"),
    "derived": _form(derived="name"),
    "parameter_lookup": _form(parameters="parameter", node="index"),
    **dict.fromkeys(("period_start", "period_end"), {}),
    **dict.fromkeys("add max min and or exactly_one".split(), _form(nodes="items")),
    **dict.fromkeys(("sub", "mul", "div"), _form(node="left right")),
    **dict.fromkeys(("ceil", "floor"), _form(node="value")),
    "not": _form(node="item"),
    "comparison": _form(node="left right", word="op"),
    "if": _form(node="condition then_expr else_expr"),
    "no_match": _form(node="subject", nodes="patterns"),
    "date_add_days": _form(node="date days"),
    "date_add_months": _form(node="date months"),
    "date_add_years": _form(node="date years"),
    "days_between": _form(node="from to"),
    "relation_member": _RELATED,
    "count_related": _RELATED | _form(maybe="where"),
    "sum_related": _RELATED | _form(node="value", maybe="where"),
}
_UNITS = {
    "currency": _form(word="name", count="minor_units"),
    **dict.fromkeys(("count", "ratio", "duration"), _form(word="name")),
    "custom": _form(word="name label"),
}
_VALUES = {"bool": bool, "integer": int, "decimal": str, "text": str, "date": str}
_SIGNS = {"eq": "==", "ne": "!=", "lt": "<", "lte": "<=", "gt": ">", "gte": ">="}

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
    numbers: tuple[Number, ...]
    reads: tuple[Item, ...]
    #: Every name that the formula reads, also what somebody has to answer, each with
    #: the relation on whose members it's read; ``None``: on the rule's own record.
    places: tuple[tuple[Item, str | None], ...] = ()
    #: Each relation that the formula goes through, with the slot in which the engine
    #: looks for the rule's own record, and the slot of the members that it finds.
    slots: tuple[tuple[str, int, int], ...] = ()

    def holds(self, day: str) -> bool:
        return (self.begins or "") <= day and (self.ends is None or day <= self.ends)


# --- one version -------------------------------------------------------------------


def _check(value: Any, fields: Mapping[str, str], what: str) -> None:
    """Refuse ``value`` if it isn't an object with these fields."""

    if not isinstance(value, dict):
        raise CompileError(f"{what} is no object")
    if other := sorted(set(value) - set(fields)):
        raise CompileError(f"{what} has the unknown field {other[0]!r}")
    for field, holds in fields.items():
        # The engine leaves out ``versions`` if there are none.
        one = value.get(field, [] if holds == "versions" else None)
        if holds in _ONE_OF:
            fits = one in _ONE_OF[holds]
        else:
            fits = isinstance(one, _HOLDS[holds])
        if holds == "words":
            fits = fits and all(isinstance(word, str) for word in one or ())
        # Python takes a yes for a number.
        if not fits or (holds == "count" and isinstance(one, bool)):
            raise CompileError(f"{what} has as its {field}: {one!r}"[:200])


def _check_kind(value: Any, known: Mapping[str, Mapping[str, str]], what: str) -> str:
    """The kind of an object, if it's a known one with its own fields."""

    kind = value.get("kind") if isinstance(value, dict) else None
    if not isinstance(kind, str) or kind not in known:
        raise CompileError(f"{what} of the unknown kind {kind!r}")
    _check(value, {"kind": "word", **known[kind]}, f"{what} {kind!r}")
    return kind


def _day(day: str) -> str:
    if date.fromisoformat(day).isoformat() != day:
        raise CompileError(f"{day!r} is no day like 2027-01-31")
    return day


def _number(value: Any, place: tuple[str, ...]) -> Iterator[Number]:
    """The number that a value of the engine is; none for a yes or a mere word."""

    _check(value, _form(word="kind", any="value"), "a value")
    kind, says = value["kind"], value.get("value")
    if type(says) is not _VALUES.get(kind):
        raise CompileError(f"a value of the unknown kind {kind!r}: {says!r}")
    if kind == "decimal" and not Decimal(says).is_finite():
        raise CompileError(f"{says!r} is no number")
    if kind == "date":
        _day(says)
    if kind != "bool" and (kind != "text" or any(map(str.isnumeric, says))):
        yield Number(str(says), place)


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


def _parts(node: Any, way: tuple[str, ...] = ()) -> Iterator[Number | Item]:
    """Every number of a formula, and every rule that it reads, in its order."""

    kind = _check_kind(node, _NODES, "a node")
    for field, holds in _NODES[kind].items():
        value = node.get(field)
        if holds == "value":
            more = (f"default of {node['name']}",) if field == "default" else ()
            yield from _number(value, (*way, *more))
        elif holds == "nodes":
            for place, child in enumerate(value, 1):
                yield from _parts(child, (*way, _step(node, field, place)))
        elif holds in ("node", "maybe") and value is not None:
            yield from _parts(value, (*way, _step(node, field, None)))
        elif holds in _RULES:
            yield holds, value


def _places(node: Any, of: str | None = None) -> Iterator[tuple[Item, str | None]]:
    """Every name that a formula reads, with the relation on whose members it does."""

    fields = _NODES[node["kind"]]
    inner = node["relation"] if "relation" in fields else of
    for field, holds in fields.items():
        if (value := node.get(field)) is None:
            continue
        if holds in _RULES or holds == INPUT:
            yield (holds, value), of
        elif holds in ("node", "maybe"):
            yield from _places(value, inner)
        elif holds == "nodes":
            for child in value:
                yield from _places(child, inner)


def _slots(node: Any) -> Iterator[tuple[str, int, int]]:
    fields = _NODES[node["kind"]]
    if "relation" in fields:
        yield node["relation"], node["current_slot"], node["related_slot"]
    for field, holds in fields.items():
        value = node.get(field)
        children = value if holds == "nodes" else [value]
        if holds in ("node", "maybe", "nodes") and value is not None:
            for child in children:
                yield from _slots(child)


def _cells(values: Mapping[str, Any], table: bool) -> Iterator[Number]:
    """The keys and cells of a table, or the one value of any other parameter."""

    if not table and set(values) != {"0"}:
        raise CompileError("it is no table and has other rows than row 0")
    for row in sorted(values, key=int):
        if table:
            yield Number(row, (f"row {row}", "key"))
        yield from _number(values[row], (f"row {row}",) if table else ())


def _version(
    dated: Mapping[str, Any],
    parts: Iterable[Number | Item],
    formula: Mapping[str, Any] | None = None,
) -> Version:
    begins, ends = (None if day is None else _day(day) for day in map(dated.get, _DAYS))
    if ends is not None and ends < begins:
        raise CompileError(f"a version begins on {begins} and ends on {ends}")
    parts = list(parts)
    numbers = tuple(part for part in parts if isinstance(part, Number))
    reads = tuple(dict.fromkeys(p for p in parts if not isinstance(p, Number)))
    if formula is None:
        return Version(begins, ends, numbers, reads)
    places, slots = (tuple(dict.fromkeys(of(formula))) for of in (_places, _slots))
    return Version(begins, ends, numbers, reads, places, slots)


def _versions(table: str, rule: Mapping[str, Any]) -> Iterator[Version]:
    """A relation that filters another one has one version, any other has none."""

    if table == RELATION:
        if (filters := rule.get("derivation")) is not None:
            _check(filters, _FILTER, "a filter")
            source = RELATION, filters["source_relation"]
            # The engine drops the days of a filter.
            predicate = filters["predicate"]
            yield _version({}, [source, *_parts(predicate, ("filter",))], predicate)
        return
    versions = rule.get("versions", [])
    for version in versions:
        _check(version, _VERSION[table], "a version")
        if table == PARAMETER:
            parts = _cells(version["values"], rule.get("indexed_by") is not None)
        else:
            parts = _parts(version["expr"])
        yield _version(version, parts, version.get("expr"))
    if table == PARAMETER and not versions:
        raise CompileError("it has no version")
    if table == DERIVED:
        undated = _version({}, _parts(rule["expr"]), rule["expr"])
        if not versions:
            yield undated
        elif any(rule[key] != versions[-1][key] for key in _FORMULA):
            raise CompileError("its formula isn't the one of its last version")


# --- the program -------------------------------------------------------------------


class Program:
    """The compiled program. All of it has a known form, or there is none."""

    def __init__(self, compiled: Any) -> None:
        _check(compiled, _ARTIFACT, "the compiled program")
        if (says := compiled["artifact_format_version"]) != _FORMAT:
            raise CompileError(f"the compiled program has format {says}, not {_FORMAT}")
        _check(compiled["program"], _PROGRAM, "the program")
        for unit in compiled["program"]["units"]:
            _check_kind(unit, _UNITS, "a unit")
        self.units: list[Mapping[str, Any]] = compiled["program"]["units"]
        self._rules: dict[Item, Mapping[str, Any]] = {}
        self._versions: dict[Item, tuple[Version, ...]] = {}
        self._named: dict[str, Item] = {}
        for table, fields in _RULES.items():
            for rule in compiled["program"][table]:
                _check(rule, fields, f"an entry of {table}")
                self._add((table, rule["name"]), rule)
        for versions in self._versions.values():
            for item in (item for version in versions for item in version.reads):
                self.rule(item)

    def _add(self, item: Item, rule: Mapping[str, Any]) -> None:
        table, name = item
        # The engine finds a parameter and a rule by the name alone.
        twin = item if table == RELATION else self._named.get(name)
        if twin in self._rules:
            both = sorted(str(one.get("id")) for one in (rule, self._rules[twin]))
            raise CompileError(f"the program has {name} twice: {' and '.join(both)}")
        address = rule.get("id")
        if address is not None and not address.endswith(f"#{name}"):
            raise CompileError(f"{name} has the address of another rule: {address}")
        self._rules[item] = rule
        if table != RELATION:
            self._named[name] = item
        try:
            self._versions[item] = tuple(_versions(table, rule))
        except CompileError as error:
            raise CompileError(f"{name}: {error}") from error
        except (
            *(ArithmeticError, AttributeError, LookupError, RecursionError),
            *(TypeError, ValueError),
        ) as error:
            raise CompileError(
                f"{name}: not the form that the engine writes: {error!r}"
            ) from error

    def items(self) -> tuple[Item, ...]:
        """Every parameter, rule and relation of the program."""

        return tuple(self._rules)

    def output(self, name: str) -> Item:
        if name not in self._named:
            raise CompileError(f"the program doesn't work out {name}")
        return self._named[name]

    def rule(self, item: Item) -> Mapping[str, Any]:
        """The rule as the engine writes it."""

        if item not in self._rules:
            raise CompileError(f"a formula reads {item[1]}, which no {item[0]} have")
        return self._rules[item]

    def address(self, item: Item) -> str | None:
        """The rule's full address. A rule of the program file itself has none."""

        if item[0] == RELATION:
            return item[1] if "#" in item[1] else None
        return self.rule(item).get("id")

    def versions(self, item: Item) -> tuple[Version, ...]:
        self.rule(item)
        return self._versions[item]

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
        for versions in self._versions.values():
            for version in versions:
                days.add(version.begins or first)
                if version.ends is not None and version.ends < last:
                    after = date.fromisoformat(version.ends) + timedelta(days=1)
                    days.add(after.isoformat())
        return sorted(day for day in days if first <= day <= last)


# --- the build ---------------------------------------------------------------------


def _run(
    what: str, command: Sequence[object], tree: Path, work: Path, result: Path
) -> None:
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
        said = said or [f"it says nothing and returns {done.returncode}"]
        raise CompileError(f"the {what} refuses the program: {' '.join(said)[:1000]}")
    if not result.is_file():  # Reading a pipe could wait for ever.
        raise CompileError(f"no program came out: the {what} leaves no file")


def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """An object of the compiled program, if it has no field twice."""

    found: dict[str, Any] = {}
    for field, value in pairs:
        if field in found:
            raise CompileError(f"the compiled program has the field {field!r} twice")
        found[field] = value
    return found


def _fresh(work: Path) -> Path:
    """A folder that wasn't there while any tool before ran. So what stands in it is by
    the next one."""

    return Path(tempfile.mkdtemp(dir=work))


def compile_program(
    root: Path,
    program_file: Path,
    tools: Tools,
    check: Callable[[Path], None] = lambda composed: None,
) -> Program:
    """Build ``program_file`` from the checkout ``root`` as the program build does.

    ``check`` gets the composed file before the engine does, and may refuse it.
    """

    root, program_file = root.resolve(), program_file.resolve()
    if root in program_file.parents:
        place = program_file.relative_to(root)
        if not is_copied(place):
            raise CompileError(
                f"{place}: a program file of a checkout is a .yaml file below programs/"
            )
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder).resolve()
        tree, spec = root, program_file
        try:
            if (joined := stage_joined_checkout(root, program_file, work)) is not None:
                tree, spec = joined.root, joined.spec
            composed = _fresh(work) / "composed.yaml"
            command = [tools.composer, spec, "-o", composed, "--rulespec-root", tree]
            _run("composer", command, tree, work, composed)
            check(composed)
            if joined is not None:
                check_composed_program(joined, composed)
            require_each_name_once(composed, tree)
            compiled = _fresh(work) / "compiled.json"
            command = ["compile", "--program", composed, "--output", compiled]
            _run("engine", [tools.engine, *command], tree, work, compiled)
            return Program(json.loads(compiled.read_bytes(), object_pairs_hook=_object))
        except CompileError:
            raise
        except (
            *(AttributeError, OSError, RecursionError, TypeError),
            *(ValueError, yaml.YAMLError),
        ) as error:
            raise CompileError(f"no program came out: {error!r}") from error
