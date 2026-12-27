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
  leaves its units at ``landed-in-program-not-read``.
- A rule whose module is absent at the ref is neither provision-backed nor
  hand-written: it is counted apart as a missing-module node.
"""

from __future__ import annotations

from collections import Counter
from typing import Mapping, Sequence

from .reach import PROGRAM_FILE, Reach, walk
from .rulespec import ModuleFacts
from .units import (
    NO_RULE_OUTCOMES,
    NOT_LANDED,
    PASS_OUTCOMES,
    STATES,
    UnitState,
    real_attempts,
)

SCHEMA = "axiom-encode/program-checklist/v1"
HAND_WRITTEN_SOURCES = ("composition", "program-file")
MISSING_FACTS = ModuleFacts(
    path="",
    exists=False,
    kind=None,
    retired_metadata=False,
    encoder_manifest=None,
    encoder_version=None,
    waived=False,
    test_cases=0,
)


def fact_of(facts: Mapping[str, ModuleFacts], module: str) -> ModuleFacts:
    return facts.get(module) or MISSING_FACTS


NODE_SOURCES = ("provision-module", "composition", "program-file", "missing")


def node_source(module: str, facts: Mapping[str, ModuleFacts]) -> str:
    """Where a rule comes from. Only ``provision-module`` is provision-backed.

    A module that is not in the repository at the ref (an artifact older or
    newer than the ref) is ``missing``, never provision-backed.
    """
    if module == PROGRAM_FILE:
        return "program-file"
    fact = facts.get(module)
    if fact is None or not fact.exists:
        return "missing"
    if fact.kind == "composition":
        return "composition"
    return "provision-module"


def provision_modules(reach: Reach, facts: Mapping[str, ModuleFacts]) -> set[str]:
    """Modules of the reachable provision-backed rules."""
    return {
        n.module
        for n in reach.rules
        if node_source(n.module, facts) == "provision-module"
    }


def reach_summary(reach: Reach, facts: Mapping[str, ModuleFacts]) -> dict:
    """Counts of reachable rules, provision-backed rules and hand-written nodes."""
    sources = Counter(node_source(n.module, facts) for n in reach.rules)
    nodes = sorted(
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
    hand_written = [n for n in nodes if n["source"] in HAND_WRITTEN_SOURCES]
    missing_module = [n for n in nodes if n["source"] == "missing"]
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
        "missing_module_nodes": missing_module,
    }


def conformance(reach: Reach, facts: Mapping[str, ModuleFacts]) -> dict:
    """Question 4: who wrote each reachable rule's module, and its debt."""
    per_module = Counter(n.module for n in reach.rules)
    classes: Counter[str] = Counter()
    by_kind: Counter[tuple[str, str]] = Counter()
    for node in reach.rules:
        if node.module == PROGRAM_FILE:
            by_kind[("program-file", node.kind)] += 1
        else:
            by_kind[(fact_of(facts, node.module).conformance, node.kind)] += 1
    signatures: Counter[str] = Counter()
    modules = []
    for module, count in sorted(per_module.items()):
        if module == PROGRAM_FILE:
            classes["program-file"] += count
            continue
        fact = fact_of(facts, module)
        classes[fact.conformance] += count
        if fact.conformance == "encoder-signed":
            signatures[f"{fact.manifest_schema} {fact.signature_algorithm}"] += count
        modules.append(
            {
                "path": module,
                "reachable_rules": count,
                "conformance": fact.conformance,
                "encoder_version": fact.encoder_version,
                "manifest_schema": fact.manifest_schema,
                "signature_algorithm": fact.signature_algorithm,
                "manifest_layout": fact.manifest_layout,
                "retired_metadata": fact.retired_metadata,
                "waived": fact.waived,
                "test_cases": fact.test_cases,
            }
        )
    return {
        "rules_by_class": dict(sorted(classes.items())),
        "derived_by_class": {
            c: n for (c, k), n in sorted(by_kind.items()) if k == "derived"
        },
        "parameters_by_class": {
            c: n for (c, k), n in sorted(by_kind.items()) if k == "parameter"
        },
        "modules_by_class": dict(
            sorted(Counter(m["conformance"] for m in modules).items())
        ),
        "signed_rules_by_manifest": dict(sorted(signatures.items())),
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
    used = [s for s in STATES if s != "not-landed" or by_state[s]]
    if by_state["not-landed"]:
        used = [s for s in used if s not in NOT_LANDED]
    have = {
        "ladder": used,
        "by_state": {state: by_state[state] for state in used},
        "read_by_output": by_state["read-by-output"],
        "to_encode": sum(1 for s in states if s.unit_class != "excluded"),
    }
    return scope, have


# The decided rules of a program graph, what enforces each, and whether that
# check is automatic. ``measure`` names the count of this scorecard that shows
# the rule's open cases (None when this scorecard cannot measure it).
PROGRAM_RULES = (
    (
        "no-rule-without-stating-text",
        "encoder source verification and complete-source checks",
        "encoder modules only",
        "nodes_without_provision",
    ),
    ("provisions-only-graph", "decision record", "no", "nodes_without_provision"),
    (
        "state-fills-federal-slot-by-name",
        "decision record; program-file wiring by hand",
        "no",
        "program_file_nodes",
    ),
    ("program-file-is-output-node", "decision record", "no", "program_file_nodes"),
    (
        "unit-classification",
        "unit-classification",
        "tool, run by hand",
        "units_needs_decision",
    ),
    (
        "oracle-mismatch-policy",
        "oracle step: strict on push, report mode on landings",
        "partly",
        "outputs_pending_oracle",
    ),
    ("two-reviewers", "promotion lane review records", "in the promotion lane", None),
    (
        "signed-manifest",
        "generated-RuleSpec guard",
        "new encoder modules only",
        "reachable_modules_not_signed",
    ),
)


def program_rules(measures: Mapping[str, int]) -> list[dict]:
    return [
        {
            "rule": rule,
            "enforced_by": enforced_by,
            "automatic": automatic,
            "open_cases": None if measure is None else measures.get(measure),
            "measure": measure,
        }
        for rule, enforced_by, automatic, measure in PROGRAM_RULES
    ]


def rules_of_encoding(
    registry: Mapping, measures: Mapping[str, int] | None = None
) -> dict:
    """Question 3: each rule of encoding and the check that enforces it."""
    checks = registry.get("checks") or []
    return {
        "program_rules": program_rules(measures or {}),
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
    closure: set[str] = frozenset(),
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
    retired = sorted(m for m in closure if m in facts and facts[m].retired_metadata)
    for label, reason in sorted(failures.items()):
        rows.append(
            {
                "engine": label,
                "status": "failed",
                "reason": reason,
                "retired_metadata_in_closure": retired,
            }
        )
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
        "served_counts_equal_main": summary["reachable_rules"]
        == main_reach["reachable_rules"]
        and summary["provision_backed_rules"] == main_reach["provision_backed_rules"],
    }


def validation(
    reach: Reach,
    facts: Mapping[str, ModuleFacts],
    oracle_pending: set[str],
    program_legal_ids: Mapping[str, str | None],
    attempts: Mapping[str, Sequence[Mapping]] | None = None,
) -> dict:
    """Question V: companion tests and oracle classification of the outputs."""
    modules = {n.module for n in reach.rules if n.module != PROGRAM_FILE}
    with_tests = [m for m in modules if fact_of(facts, m).test_cases > 0]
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
    reviews = None
    if attempts is not None:
        flat = [a for items in attempts.values() for a in real_attempts(items)]
        passed = [a for a in flat if a.get("outcome") in PASS_OUTCOMES]
        reviews = {
            "attempts": len(flat),
            "passed": len(passed),
            "no_rule": sum(1 for a in flat if a.get("outcome") in NO_RULE_OUTCOMES),
            "reviewer_yes": sum(1 for a in passed if a.get("review") == "yes"),
            "reviewer_no": sum(1 for a in passed if a.get("review") == "no"),
            "reviewer_absent": sum(
                1 for a in passed if a.get("review") not in ("yes", "no")
            ),
        }
    return {
        "reviewer_results": reviews,
        "households": {"status": "not measured here"},
        "modules_read": len(modules),
        "modules_with_tests": len(with_tests),
        "test_cases": sum(fact_of(facts, m).test_cases for m in modules),
        "outputs": outputs,
    }


NODE_DECISIONS_SCHEMA = "axiom-encode/program-node-decisions/v1"
NODE_CLASSES = ("wiring", "legal-with-text", "legal-without-text")
INPUT_CLASSES = ("law-computes", "true-input")


def node_decisions(
    summary: Mapping, inputs: set[str], decisions: Mapping | None
) -> dict:
    """Reviewed classes of hand-written nodes and inputs, when a file is given.

    These are judgments (does a node carry legal content; does the law compute
    an input). This scorecard never makes them; it counts the reviewed ones
    and names the nodes that have no decision.
    """
    names = [n["name"] for n in summary["hand_written_nodes"]]
    if decisions is None:
        return {
            "status": "no decisions file",
            "unclassified_nodes": len(names),
            "unclassified_node_names": sorted(names),
        }
    if decisions.get("schema") != NODE_DECISIONS_SCHEMA:
        raise ValueError(f"node decisions: schema must be {NODE_DECISIONS_SCHEMA}")
    nodes = decisions.get("nodes") or {}
    given_inputs = decisions.get("inputs") or {}
    for value in nodes.values():
        if value not in NODE_CLASSES:
            raise ValueError(f"node decisions: unknown node class {value!r}")
    for value in given_inputs.values():
        if value not in INPUT_CLASSES:
            raise ValueError(f"node decisions: unknown input class {value!r}")
    return {
        "status": "reviewed",
        "nodes_by_class": {
            c: sum(1 for n in names if nodes.get(n) == c) for c in NODE_CLASSES
        },
        "unclassified_nodes": sum(1 for n in names if n not in nodes),
        "unclassified_node_names": sorted(n for n in names if n not in nodes),
        "inputs_by_class": {
            c: sum(1 for i, v in given_inputs.items() if v == c and i in inputs)
            for c in INPUT_CLASSES
        },
        "decided_inputs_not_read": sorted(i for i in given_inputs if i not in inputs),
    }
