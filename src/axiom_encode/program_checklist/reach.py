"""Walk a compiled program artifact backward from its outputs.

A node is reachable when an output reads it, directly or through other
derived rules. Derived rules and parameters are "rules"; names that no
derived rule defines are inputs. The walk reads every expression of a
derived rule, its dated versions included, so a rule read only in an older
version still counts.

Each reachable rule keeps the module that defines it, taken from its legal
id (``<jurisdiction>:<module path>#<name>``). A rule without an id was
defined inline in the program file.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping

PROGRAM_FILE = "program-file"


@dataclass(frozen=True)
class RuleNode:
    name: str
    kind: str  # "derived" or "parameter"
    legal_id: str | None

    @property
    def module(self) -> str:
        """Repository path of the defining module, or ``program-file``."""
        return module_path(self.legal_id)


@dataclass
class Reach:
    outputs: tuple[str, ...]
    derived: dict[str, RuleNode] = field(default_factory=dict)
    parameters: dict[str, RuleNode] = field(default_factory=dict)
    inputs: set[str] = field(default_factory=set)
    relations: set[str] = field(default_factory=set)
    missing_outputs: list[str] = field(default_factory=list)

    @property
    def rules(self) -> list[RuleNode]:
        return [*self.derived.values(), *self.parameters.values()]


def module_path(legal_id: str | None) -> str:
    if not legal_id or ":" not in legal_id:
        return PROGRAM_FILE
    jurisdiction, rest = legal_id.split(":", 1)
    return f"{jurisdiction}/{rest.split('#', 1)[0]}.yaml"


def _references(node: object, names: set[str], params: set[str], relations: set[str]):
    if isinstance(node, Mapping):
        kind = node.get("kind")
        if kind in ("input", "derived") and isinstance(node.get("name"), str):
            names.add(node["name"])
        elif kind == "parameter_lookup" and isinstance(node.get("parameter"), str):
            params.add(node["parameter"])
        if isinstance(node.get("relation"), str):
            relations.add(node["relation"])
        for key, value in node.items():
            if key in ("semantics", "source", "source_url", "unit", "dtype"):
                continue
            _references(value, names, params, relations)
    elif isinstance(node, list):
        for value in node:
            _references(value, names, params, relations)


def walk(artifact: Mapping, outputs: Iterable[str]) -> Reach:
    """Reachable derived rules, parameters, inputs and relations of ``outputs``."""
    program = artifact["program"]
    derived = {d["name"]: d for d in program.get("derived", [])}
    parameters = {p["name"]: p for p in program.get("parameters", [])}
    reach = Reach(tuple(outputs))
    stack = list(reach.outputs)
    for name in reach.outputs:
        if name not in derived:
            reach.missing_outputs.append(name)
    while stack:
        name = stack.pop()
        if name in reach.derived:
            continue
        if name not in derived:
            if name in parameters:
                reach.parameters.setdefault(
                    name, RuleNode(name, "parameter", parameters[name].get("id"))
                )
            else:
                reach.inputs.add(name)
            continue
        rule = derived[name]
        reach.derived[name] = RuleNode(name, "derived", rule.get("id"))
        names: set[str] = set()
        params: set[str] = set()
        _references(
            {"expr": rule.get("expr"), "versions": rule.get("versions")},
            names,
            params,
            reach.relations,
        )
        for parameter in params:
            if parameter in parameters:
                reach.parameters.setdefault(
                    parameter,
                    RuleNode(parameter, "parameter", parameters[parameter].get("id")),
                )
            else:
                reach.inputs.add(parameter)
        stack.extend(sorted(n for n in names if n not in reach.derived))
    return reach
