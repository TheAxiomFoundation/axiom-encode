"""What the composer and the engine make of small files, for tests without the two.

It knows names, numbers, comparisons, branches, tables and days, and how the years of
one document are joined. Anything else in a formula becomes a sum of what it reads, so a
place inside it says ``add``. ``test_program_stand_in.py`` compares the list that comes
out with the one of the real tools, in the job that has them.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import pytest
import yaml

from axiom_encode import program_build, program_forms
from axiom_encode.harness import formula_nodes as fn
from axiom_encode.program_assemble import program_scope_targets
from axiom_encode.program_build import Means
from axiom_encode.program_compiled import CompileError, Program, Tools
from axiom_encode.program_formula_use import _tree
from axiom_encode.program_slots import load_closure
from axiom_encode.program_years import load_years

#: Any two programs that are there. The tests never start them.
MEANS = Means(Tools(Path("/bin/sh"), Path("/bin/sh")))
TOOLS = ["--composer", "/bin/sh", "--engine", "/bin/sh"]

_OPS = {"==": "eq", "!=": "ne", "<": "lt", "<=": "lte", ">": "gt", ">=": "gte"}
_RELATIONS = ("data_relation", "derived_relation")
_FIRST_ROW = {"kind": "literal", "value": {"kind": "integer", "value": 0}}
_SLOTS = {"current_slot": 1, "related_slot": 0}
_DERIVED = ("source_relation", *_SLOTS, "slot_entities")
_SAYS = ("versions", "semantics", "expr")


def _value(cell) -> dict:
    if isinstance(cell, bool):
        return {"kind": "bool", "value": cell}
    text = str(cell).replace("_", "")
    if text.isdigit():
        return {"kind": "integer", "value": int(text)}
    if text.replace(".", "", 1).isdigit():
        return {"kind": "decimal", "value": text}
    return {"kind": "text", "value": str(cell)}


def _is(cell) -> dict:
    return {"kind": "literal", "value": _value(cell)}


def _is_plain(formula: object) -> bool:
    """A number, a text, true or false. ``None`` is a name for the engine."""

    match _tree(str(formula)):
        case fn.Num():
            return True
        case fn.Lit(value):
            return value is not None
    return False


def _branches(test: dict, then: dict, other: dict) -> dict:
    return {"kind": "if", "condition": test, "then_expr": then, "else_expr": other}


_YES = {"kind": "literal", "value": {"kind": "bool", "value": True}}


def _asked_for_yes(made: dict) -> dict:
    """A bare name in a predicate: for the engine, something asked has to be true."""

    if made["kind"] != "input":
        return made
    return {"kind": "comparison", "op": "eq", "left": made, "right": _YES}


class _Names:
    """The rules of the program, and how a formula of the file ``home`` refers to each."""

    def __init__(
        self, rules: Mapping[str, Mapping], relations: Mapping[str, dict], home: str
    ) -> None:
        self.rules, self.relations, self.home = rules, relations, home
        #: The names for which the engine makes a relation without a file.
        self.made: set[str] = set()

    def counted(self, name: str, *fields: str) -> str:
        """The address of the relation that the engine takes for ``name``: that of this
        file, or else the only one if what's read of the members is a rule of another
        file. If it's none of these, the engine makes a relation without a file."""

        own = f"{self.home}#relation.{name}"
        found = [one for one in (name, own) if one in self.relations]
        if not found and any(
            self.table(field) == "derived"
            and self.rules[field]["address"].partition("#")[0] != self.home
            for field in fields
        ):
            ends = f"#relation.{name}"
            found = [one for one in self.relations if one.endswith(ends)]
        if len(found) == 1:
            return found[0]
        self.made.add(name)
        return name

    def table(self, name: str) -> str | None:
        rule = self.rules.get(name)
        if rule is None:
            return None
        if rule["kind"] in _RELATIONS:
            return "relations"
        # With an entity, a parameter is a derived rule for the engine.
        of_nobody = rule["kind"] == "parameter" and rule.get("entity") is None
        plain = all(
            "values" in version or of_nobody and _is_plain(version["formula"])
            for version in rule["versions"]
        )
        return "parameters" if plain else "derived"

    def read(self, name: str, index=None) -> dict:
        table = self.table(name)
        if table == "relations":
            address = self.counted(name)
            return {"kind": "count_related", "relation": address, **_SLOTS}
        if table == "parameters":
            index = index or _FIRST_ROW
            return {"kind": "parameter_lookup", "parameter": name, "index": index}
        return {"kind": "derived" if table else "input", "name": name}

    def members(self, listed, value=None, where=None) -> dict:
        """A count, or a sum of ``value``, over the members of a relation."""

        def of_each(name: str) -> dict:
            # On a member, a parameter is no parameter for the engine.
            kind = "derived" if self.table(name) == "derived" else "input"
            return {"kind": kind, "name": name}

        fields = [field for field in (value, where) if field is not None]
        relation = self.counted(listed.id, *fields)
        made = {"kind": "count_related", "relation": relation, **_SLOTS}
        if value is not None:
            made |= {"kind": "sum_related", "value": of_each(value)}
        if where is not None:
            made["where"] = _asked_for_yes(of_each(where))
        return made

    def over_members(self, node) -> dict | None:
        """The calls that the engine knows about a relation."""

        if not isinstance(node, fn.Call):
            return None
        match node.func, node.args:
            # The engine counts the members, and drops a field that stands there.
            case "len", (fn.Name() as listed,) | (fn.Attribute(fn.Name() as listed),):
                return self.members(listed)
            case "sum", (fn.Attribute(fn.Name() as listed, field),):
                return self.members(listed, field)
            case "count_where", (fn.Name() as listed, fn.Name(where)):
                return self.members(listed, None, where)
            case "sum_where", (fn.Name() as listed, fn.Name(field), fn.Name(where)):
                return self.members(listed, field, where)
        return None

    def tree(self, node) -> dict:
        if (made := self.over_members(node)) is not None:
            return made
        if isinstance(node, fn.Num):
            return _is(node.lexeme or node.value)
        if isinstance(node, fn.Lit):
            return self.read("None") if node.value is None else _is(node.value)
        if isinstance(node, fn.Name):
            return self.read(node.id)
        if isinstance(node, fn.Unary) and node.op == "-":
            return {"kind": "sub", "left": _is(0), "right": self.tree(node.operand)}
        if isinstance(node, fn.Compare) and len(node.ops) == 1:
            left, right = self.tree(node.left), self.tree(node.comparators[0])
            op = _OPS[node.ops[0]]
            return {"kind": "comparison", "op": op, "left": left, "right": right}
        if isinstance(node, fn.If):
            return _branches(*map(self.tree, (node.test, node.body, node.orelse)))
        if isinstance(node, fn.Match):
            keys = [_is(pattern) for pattern in node.patterns]
            made = {"kind": "no_match", "subject": self.tree(node.subject)}
            made["patterns"] = keys
            for pattern, arm in zip(node.patterns[::-1], node.arms[::-1], strict=True):
                gives = self.tree(arm)
                if pattern != "_":
                    left, right = self.tree(node.subject), _is(pattern)
                    test = {"kind": "comparison", "op": "eq", "left": left}
                    gives = _branches(test | {"right": right}, gives, made)
                made = gives
            return made
        if isinstance(node, fn.Subscript) and isinstance(node.value, fn.Name):
            return self.read(node.value.id, self.tree(node.index))
        if node is None or isinstance(node, fn.Other):
            raise CompileError("a formula that can't be read")
        items = [self.tree(child) for child in fn.children(node)]
        if isinstance(node, fn.Attribute):
            items.append(self.read(node.attr))
        return {"kind": "add", "items": items}


def _versions(names: _Names, rule: Mapping) -> list[dict]:
    found = []
    for version in rule["versions"]:
        days = {
            key: str(version[key]) for key in version if key.startswith("effective")
        }
        cells = version.get("values") or {0: version.get("formula")}
        if names.table(rule["name"]) == "parameters":
            days["values"] = {str(key): _value(cell) for key, cell in cells.items()}
        else:
            tree = names.tree(_tree(str(version["formula"])))
            days |= {"semantics": "scalar", "expr": tree}
        found.append(days)
    return found


def _own(entry: Mapping) -> dict:
    """The rule that the composer makes of an entry of the program file."""

    version = {"effective_from": entry["effective_from"]}
    version["formula"] = entry.get("formula") or entry["predicate"]
    if "effective_to" in entry:
        version["effective_to"] = entry["effective_to"]
    fields = ("name", "entity", "dtype", "period", "unit", "source")
    rule = {key: entry[key] for key in fields if key in entry} | {"kind": "derived"}
    if entry["pattern"] == "derived_relation":
        relation = {key: entry[key] for key in _DERIVED if key in entry}
        rule |= {"kind": "derived_relation", "derived_relation": relation}
    return rule | {"versions": [version]}


def stand_in(root: Path, program_file: Path, *_: object) -> Program:
    """Use it in the place of ``compile_program``."""

    spec = yaml.safe_load(program_file.read_bytes())
    targets = program_scope_targets(spec["program"], spec)
    modules = load_closure(root, targets)
    raw = {
        target: yaml.safe_load((root / module.path).read_bytes()).get("rules") or []
        for target, module in modules.items()
    }
    join = load_years(root).join(sorted(modules))
    own = [_own(entry) for entry in spec.get("transformations") or []]
    rules: dict[str, dict] = {}
    sets: dict[str, str] = {}
    # Two relations of one name have two addresses.
    relations: dict[str, dict] = {}
    for target, stated in raw.items():
        if join is not None and target in join.payloads:
            stated = join.payloads[target].get("rules") or []
        for rule in stated:
            kind = rule.get("kind") or "derived"
            mark = "relation." if kind in _RELATIONS else ""
            address = f"{target}#{mark}{rule['name']}"
            if kind == "source_relation":
                if rule[kind]["type"] == "sets":
                    sets[rule[kind]["target"]] = rule[kind]["value"]
                continue
            if mark:
                relations[address] = {**rule, "address": address}
            elif rule["name"] in rules:
                raise CompileError(f"two rules have the name {rule['name']}")
            rules[rule["name"]] = {**rule, "kind": kind, "address": address}
    rules |= {rule["name"]: rule | {"address": rule["name"]} for rule in own}
    tables = ("units", "parameters", "derived", "relations")
    compiled: dict[str, list] = {table: [] for table in tables}
    for rule in own:
        if rule["kind"] in _RELATIONS:
            relations[rule["name"]] = rule | {"address": rule["name"]}

    made_up: set[str] = set()

    def names_of(rule: Mapping) -> _Names:
        names = _Names(rules, relations, rule["address"].partition("#")[0])
        names.made = made_up
        return names

    for name, rule in rules.items():
        names = names_of(rule)
        if (table := names.table(name)) != "relations":
            made = {
                "name": name,
                "unit": rule.get("unit"),
                "source": rule.get("source"),
            }
            made["id"] = rule["address"] if "#" in rule["address"] else None
            made["versions"] = _versions(names, rule)
            if not made["versions"]:
                raise CompileError(f"{name} has no version")
            if table == "parameters":
                made["indexed_by"] = rule.get("indexed_by")
            else:
                made |= {"entity": rule.get("entity") or "Scalar", "dtype": "decimal"}
                made["period"] = rule.get("period")
                last = made["versions"][-1]
                made |= {key: last[key] for key in ("semantics", "expr")}
            compiled[table].append(made)
    for address, rule in relations.items():
        made = {"name": address, "arity": 2}
        if "derived_relation" in rule:
            # The engine finds it by its whole address alone.
            source, names = rule["derived_relation"]["source_relation"], names_of(rule)
            if source not in relations:
                raise CompileError(f"{address} filters {source}, which isn't there")
            [version] = rule["versions"]
            predicate = _asked_for_yes(names.tree(_tree(str(version["formula"]))))
            stated = rule["derived_relation"]
            made["derivation"] = _SLOTS | {
                k: stated[k] for k in _DERIVED if k in stated
            }
            made["derivation"]["predicate"] = predicate
        compiled["relations"].append(made)
    compiled["relations"] += [{"name": name, "arity": 2} for name in sorted(made_up)]
    by_address = {item.get("id"): item for table in compiled.values() for item in table}
    for target, value in sets.items():
        gives = by_address[value]
        by_address[target] |= {key: gives[key] for key in _SAYS if key in gives}
    return Program({"artifact_format_version": 2, "program": compiled})


@pytest.fixture(autouse=True)
def without_the_tools(monkeypatch) -> None:
    """A test file that imports this builds its programs with the stand-in."""

    monkeypatch.setattr(program_build, "compile_program", stand_in)


@pytest.fixture
def with_filters(monkeypatch) -> None:
    """No page's own filter is on the list of forms. What the assembler makes of one is
    tested all the same."""

    keys = frozenset("name kind derived_relation source versions".split())
    monkeypatch.setitem(program_forms.RULES, "derived_relation", keys)
    keys = frozenset("arity arguments predicate source_relation slot_entities".split())
    monkeypatch.setitem(program_forms.BODIES, "derived_relation", keys)
