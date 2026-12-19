"""Assemble the program scorecard (JSON v1) from facts already read.

Every function here is pure: the inputs are a compiled artifact, module
facts, unit classes and citations, the check registry and optional records.
:mod:`axiom_encode.program_checklist.cli` reads those from repositories and
files.

Counting rules that the known-bad tests pin:

- A reachable rule is a derived rule or parameter that an output reads.
- A reachable rule is provision-backed only when its module is a provision
  module: not the program file, and not a ``composition`` module. A
  hand-written legal node (program-file transformation or composition rule)
  is reachable, but it is never provision-backed.
- A unit is "read by an output" only when an output reads a rule of a
  module that cites it; a landed module in the program that no output reads
  leaves its units at ``in-program``.
"""

from __future__ import annotations

from collections import Counter
from typing import Mapping, Sequence

from .reach import PROGRAM_FILE, Reach, walk
from .rulespec import ModuleFacts
from .units import STATES, UnitState

SCHEMA = "axiom-encode/program-checklist/v1"
NODE_SOURCES = ("provision-module", "composition", "program-file")


def node_source(module: str, facts: Mapping[str, ModuleFacts]) -> str:
    if module == PROGRAM_FILE:
        return "program-file"
    fact = facts.get(module)
    if fact is not None and fact.kind == "composition":
        return "composition"
    return "provision-module"


def reach_summary(reach: Reach, facts: Mapping[str, ModuleFacts]) -> dict:
    """Counts of reachable rules, provision-backed rules and hand-written nodes."""
    sources = Counter(node_source(n.module, facts) for n in reach.rules)
    hand_written = sorted(
        (
            {
                "name": n.name,
                "kind": n.kind,
                "source": node_source(n.module, facts),
                "module": None if n.module == PROGRAM_FILE else n.module,
            }
            for n in reach.rules
            if node_source(n.module, facts) != "provision-module"
        ),
        key=lambda item: (item["source"], item["name"]),
    )
    return {
        "outputs": list(reach.outputs),
        "missing_outputs": reach.missing_outputs,
        "reachable_rules": len(reach.rules),
        "reachable_derived": len(reach.derived),
        "reachable_parameters": len(reach.parameters),
        "provision_backed_rules": sources["provision-module"],
        "by_source": {s: sources[s] for s in NODE_SOURCES},
        "inputs_read": len(reach.inputs),
        "hand_written_nodes": hand_written,
    }


def conformance(reach: Reach, facts: Mapping[str, ModuleFacts]) -> dict:
    """Question 4: who wrote each reachable rule's module, and its debt."""
    per_module = Counter(n.module for n in reach.rules)
    classes: Counter[str] = Counter()
    modules = []
    for module, count in sorted(per_module.items()):
        if module == PROGRAM_FILE:
            classes["program-file"] += count
            continue
        fact = facts[module]
        classes[fact.conformance] += count
        modules.append(
            {
                "path": module,
                "reachable_rules": count,
                "conformance": fact.conformance,
                "encoder_version": fact.encoder_version,
                "retired_metadata": fact.retired_metadata,
                "waived": fact.waived,
                "test_cases": fact.test_cases,
            }
        )
    return {
        "rules_by_class": dict(sorted(classes.items())),
        "modules_retired_metadata": sum(m["retired_metadata"] for m in modules),
        "modules_waived": sum(m["waived"] for m in modules),
        "modules": modules,
    }


def scope_and_have(states: Sequence[UnitState]) -> tuple[dict, dict]:
    by_class = Counter(s.unit_class for s in states)
    excluded = Counter(s.excluded_class for s in states if s.unit_class == "excluded")
    by_state = Counter(s.state for s in states if s.state is not None)
    scope = {
        "units": len(states),
        "by_class": dict(sorted(by_class.items())),
        "excluded_by_class": dict(
            sorted((k or "unknown", v) for k, v in excluded.items())
        ),
        "unit_list": [
            {
                "citation": s.citation,
                "class": s.unit_class,
                "excluded_class": s.excluded_class,
                "state": s.state,
                "modules": list(s.modules),
            }
            for s in states
        ],
    }
    have = {
        "ladder": list(STATES),
        "by_state": {state: by_state[state] for state in STATES},
        "read_by_output": by_state["read-by-output"],
        "to_encode": sum(1 for s in states if s.unit_class != "excluded"),
    }
    return scope, have


def rules_of_encoding(registry: Mapping) -> dict:
    """Question 3: each rule of encoding and the check that enforces it."""
    checks = registry.get("checks") or []
    return {
        "registry_schema": registry.get("schema"),
        "rules": len(checks),
        "by_gate": dict(sorted(Counter(c.get("gate") for c in checks).items())),
        "rule_list": [
            {
                "id": c.get("id"),
                "requires": c.get("requires"),
                "gate": c.get("gate"),
                "site": c.get("site"),
                "severity": c.get("severity"),
            }
            for c in checks
        ],
    }


def compiles(
    artifacts: Mapping[str, Mapping],
    failures: Mapping[str, str],
    outputs: Sequence[str],
    facts: Mapping[str, ModuleFacts],
) -> list[dict]:
    """Question 5: per engine, compiled (with its reach) or failed (with the reason)."""
    rows = []
    for label, artifact in sorted(artifacts.items()):
        reach = walk(artifact, outputs)
        summary = reach_summary(reach, facts)
        rows.append(
            {
                "engine": label,
                "status": "compiled",
                "engine_version": artifact.get("engine_version"),
                "derived": len(artifact["program"].get("derived", [])),
                "reachable_rules": summary["reachable_rules"],
                "provision_backed_rules": summary["provision_backed_rules"],
                "missing_outputs": summary["missing_outputs"],
            }
        )
    for label, reason in sorted(failures.items()):
        rows.append({"engine": label, "status": "failed", "reason": reason})
    return rows


def served(
    served_artifact: Mapping | None,
    main_reach: dict,
    outputs: Sequence[str],
    facts: Mapping[str, ModuleFacts],
) -> dict:
    """Question 6: what the API serves against what main compiles to."""
    if served_artifact is None:
        return {"status": "unknown", "reason": "no served artifact given"}
    summary = reach_summary(walk(served_artifact, outputs), facts)
    return {
        "status": "measured",
        "served_reachable_rules": summary["reachable_rules"],
        "served_provision_backed_rules": summary["provision_backed_rules"],
        "main_reachable_rules": main_reach["reachable_rules"],
        "main_provision_backed_rules": main_reach["provision_backed_rules"],
        "served_equals_main": summary["reachable_rules"]
        == main_reach["reachable_rules"]
        and summary["provision_backed_rules"] == main_reach["provision_backed_rules"],
    }


def validation(
    reach: Reach,
    facts: Mapping[str, ModuleFacts],
    oracle_pending: set[str],
    program_legal_ids: Mapping[str, str | None],
) -> dict:
    """Question V: companion tests and oracle classification of the outputs."""
    modules = {n.module for n in reach.rules if n.module != PROGRAM_FILE}
    with_tests = [m for m in modules if facts[m].test_cases > 0]
    outputs = []
    for name in reach.outputs:
        legal_id = program_legal_ids.get(name)
        outputs.append(
            {
                "output": name,
                "legal_id": legal_id,
                "oracle": "pending-classification"
                if legal_id in oracle_pending
                else ("not-listed" if legal_id else "no-legal-id"),
            }
        )
    return {
        "modules_read": len(modules),
        "modules_with_tests": len(with_tests),
        "test_cases": sum(facts[m].test_cases for m in modules),
        "outputs": outputs,
    }
