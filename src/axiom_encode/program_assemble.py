"""Assemble a program file from a slot map and the landed modules (dry run).

A program file (``programs/<jurisdiction>/<program>/<period>.yaml``) is an
output node: it names the outputs, the modules whose rules the outputs read,
and the wiring between names. It should hold no rule of its own. Today every
program file is written by hand, and its ``transformations`` hold legal
content that no encoder unit states (eligibility joins, sums, arithmetic).

This module computes the program file from two inputs:

* the **slot map** (``axiom-encode/program-slot-map/v1``), a small reviewed
  file that names the outputs, the root modules that define them, the module
  pool to search, and each fill that a name alone cannot decide;
* the **landed modules** of a RuleSpec checkout (their rules, entities,
  formulas, imports and signed manifests).

What the command derives without the slot map:

* the **slots**: every name that a rule on the output path reads and that no
  rule in scope defines;
* the **by-name fills**: a slot that exactly one pool module defines under
  the same name, on the entity of its readers, is filled by scoping that
  module. No transformation is written. This is the recorded decision that a
  state rule takes the name that the federal rule reads;
* the **scope**: the modules that hold a rule on the output path, and nothing
  else.

What only the slot map can say (the reviewed part):

* ``alias``: slot := one rule of another name, same entity and period;
* ``sum``: slot := plain addition of two or more ``Money`` rules of the same
  entity, period and unit;
* ``select``: the one module, of several that define the slot name, that
  fills it (a scope choice, no transformation).

That set is closed. Every other operation (``all_of`` / ``any_of`` over more
than one condition, a formula, a literal, a parameter, a conditional, a read
across entities, an override of a name that a module already defines) is
legal content and is refused: its rule must come from an encoded unit.
Each fill names ``stated_by``, the corpus unit whose text states it; the
command checks that this unit is the one of the source module or of a module
that reads the slot. It cannot check the text; the reviewer does.

The command never writes into the checkout. ``--dry-run`` is required. It
prints the report (slots, fills, unfilled slots, landed modules that no
output reads, refusals) and the difference against the hand-written program
file, with each removed hand-written transformation mapped to the unit the
slot map names for it or to "unfilled". ``--emit PATH`` writes the generated
program file outside the checkout, for a compile check. The output is the
same bytes for the same inputs.

Exit code: 0 no refusal, 1 at least one refusal or conflict, 2 bad input.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from axiom_encode.constants import (
    RULESPEC_ATOMIC_MODULE_ROOTS,
    RULESPEC_FILE_SUFFIX,
    RULESPEC_TEST_FILE_SUFFIX,
)
from axiom_encode.formula_tokens import formula_identifiers
from axiom_encode.yaml_serialization import safe_dump_yaml

SLOT_MAP_SCHEMA = "axiom-encode/program-slot-map/v1"
REPORT_SCHEMA = "axiom-encode/program-assemble-report/v1"
GENERATOR_MARK = "axiom-encode programs assemble"

#: The closed set of fill operations.
FILL_OPS = ("alias", "sum", "select")

_VALUE_KINDS = frozenset({"derived", "derived_relation", "data_relation"})
_PARAMETER_KIND = "parameter"
_MONEY = "Money"
_SCALAR_ENTITIES = frozenset({None, "", "Scalar"})

#: Words of the formula language that are not rule names.
_FORMULA_WORDS = frozenset(
    {
        "and",
        "or",
        "not",
        "if",
        "elif",
        "else",
        "in",
        "is",
        "true",
        "false",
        "True",
        "False",
        "None",
        "null",
        "match",
        "case",
        "entity",
        "amend",
        "from",
        "to",
        "period_start",
        "period_end",
    }
)
_CALL = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")

_SLOT_MAP_KEYS = frozenset(
    {
        "schema",
        "program",
        "period",
        "program_file",
        "effective_from",
        "outputs",
        "roots",
        "pool",
        "report_unread",
        "acknowledged_incomplete",
        "fills",
        "unfilled",
    }
)
_FILL_KEYS = frozenset({"slot", "op", "from", "stated_by", "note"})
_UNFILLED_KEYS = frozenset({"slot", "unit", "replaces", "note"})


class AssembleError(ValueError):
    """Raised when an input cannot be read or is outside the closed schema."""


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Rule:
    name: str
    kind: str
    entity: str | None
    dtype: str | None
    period: str | None
    unit: str | None
    reads: tuple[str, ...]
    module: str


@dataclass(frozen=True)
class Module:
    target: str
    path: str
    kind: str | None
    citation: str | None
    imports: tuple[str, ...]
    rules: tuple[Rule, ...]
    signed: bool

    @property
    def provision_backed(self) -> bool:
        return self.kind != "composition" and bool(self.citation)

    def value_rules(self) -> tuple[Rule, ...]:
        return tuple(rule for rule in self.rules if rule.kind in _VALUE_KINDS)


@dataclass(frozen=True)
class Fill:
    slot: str
    op: str
    sources: tuple[str, ...]
    stated_by: str
    note: str = ""


@dataclass(frozen=True)
class Unfilled:
    slot: str
    unit: str
    replaces: tuple[str, ...] = ()
    note: str = ""


@dataclass(frozen=True)
class SlotMap:
    path: str
    sha256: str
    program: str
    period: str
    program_file: str
    effective_from: str
    outputs: tuple[str, ...]
    roots: tuple[str, ...]
    pool: tuple[str, ...]
    report_unread: tuple[str, ...]
    acknowledged_incomplete: tuple[str, ...]
    fills: tuple[Fill, ...]
    unfilled: tuple[Unfilled, ...]


def _strings(value: Any, where: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list) or not all(
        isinstance(item, str) and item.strip() for item in value
    ):
        raise AssembleError(f"{where} must be a string or a list of strings")
    return tuple(item.strip() for item in value)


def _string(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise AssembleError(f"{where} must be a non-empty string")
    return value.strip()


def load_slot_map(path: Path) -> SlotMap:
    raw_bytes = path.read_bytes()
    raw = yaml.safe_load(raw_bytes) or {}
    if not isinstance(raw, Mapping):
        raise AssembleError("slot map root must be a mapping")
    unknown = sorted(set(raw) - _SLOT_MAP_KEYS)
    if unknown:
        raise AssembleError(f"slot map has unknown keys: {', '.join(unknown)}")
    if raw.get("schema") != SLOT_MAP_SCHEMA:
        raise AssembleError(f"slot map schema must be {SLOT_MAP_SCHEMA!r}")
    fills: list[Fill] = []
    seen_slots: set[str] = set()
    for index, item in enumerate(raw.get("fills") or []):
        where = f"fills[{index}]"
        if not isinstance(item, Mapping):
            raise AssembleError(f"{where} must be a mapping")
        extra = sorted(set(item) - _FILL_KEYS)
        if extra:
            raise AssembleError(f"{where} has unknown keys: {', '.join(extra)}")
        slot = _string(item.get("slot"), f"{where}.slot")
        if slot in seen_slots:
            raise AssembleError(f"{where}: slot {slot!r} is filled twice")
        seen_slots.add(slot)
        fills.append(
            Fill(
                slot=slot,
                op=_string(item.get("op"), f"{where}.op"),
                sources=_strings(item.get("from"), f"{where}.from"),
                stated_by=(
                    item.get("stated_by").strip()
                    if isinstance(item.get("stated_by"), str)
                    else ""
                ),
                note=str(item.get("note") or ""),
            )
        )
    unfilled: list[Unfilled] = []
    for index, item in enumerate(raw.get("unfilled") or []):
        where = f"unfilled[{index}]"
        if not isinstance(item, Mapping):
            raise AssembleError(f"{where} must be a mapping")
        extra = sorted(set(item) - _UNFILLED_KEYS)
        if extra:
            raise AssembleError(f"{where} has unknown keys: {', '.join(extra)}")
        unfilled.append(
            Unfilled(
                slot=_string(item.get("slot"), f"{where}.slot"),
                unit=_string(item.get("unit"), f"{where}.unit"),
                replaces=_strings(item.get("replaces"), f"{where}.replaces"),
                note=str(item.get("note") or ""),
            )
        )
    program = _string(raw.get("program"), "program")
    period = _string(raw.get("period"), "period")
    outputs = _strings(raw.get("outputs"), "outputs")
    roots = _strings(raw.get("roots"), "roots")
    if not outputs or not roots:
        raise AssembleError("slot map needs outputs and roots")
    return SlotMap(
        path=str(path),
        sha256=hashlib.sha256(raw_bytes).hexdigest(),
        program=program,
        period=period,
        program_file=_string(raw.get("program_file"), "program_file"),
        effective_from=str(
            _string(str(raw.get("effective_from") or ""), "effective_from")
        ),
        outputs=outputs,
        roots=tuple(_normalize_target(item) for item in roots),
        pool=tuple(
            _normalize_target(item) for item in _strings(raw.get("pool"), "pool")
        ),
        report_unread=tuple(
            _normalize_target(item)
            for item in _strings(raw.get("report_unread"), "report_unread")
        ),
        acknowledged_incomplete=_strings(
            raw.get("acknowledged_incomplete"), "acknowledged_incomplete"
        ),
        fills=tuple(fills),
        unfilled=tuple(unfilled),
    )


def _normalize_target(target: str) -> str:
    target = target.strip()
    module, _, _ = target.partition("#")
    jurisdiction, separator, path = module.partition(":")
    if not separator or not jurisdiction or not path:
        raise AssembleError(f"not a module target: {target!r}")
    return f"{jurisdiction}:{path.strip('/')}"


def _split_rule_ref(ref: str) -> tuple[str, str]:
    module, separator, name = ref.partition("#")
    if not separator or not name:
        raise AssembleError(f"not a rule reference (module#rule): {ref!r}")
    return _normalize_target(module), name.strip()


def formula_reads(text: str) -> set[str]:
    """Rule names a formula reads: identifiers minus words and called functions."""

    names = formula_identifiers(text or "")
    called = set(_CALL.findall(text or ""))
    reads: set[str] = set()
    for name in names:
        if "/" in name or name in _FORMULA_WORDS or name in called:
            continue
        reads.add(name)
    return reads


def _rule_reads(rule: Mapping[str, Any]) -> tuple[str, ...]:
    reads: set[str] = set()
    for version in rule.get("versions") or []:
        if isinstance(version, Mapping):
            reads |= formula_reads(str(version.get("formula") or ""))
    relation = rule.get("derived_relation")
    if isinstance(relation, Mapping):
        source = relation.get("source_relation")
        if isinstance(source, str):
            reads.add(source.rpartition("#")[2].removeprefix("relation."))
    reads.discard(str(rule.get("name") or ""))
    return tuple(sorted(reads))


def _manifest_hashes(root: Path) -> dict[str, set[str]]:
    hashes: dict[str, set[str]] = {}
    base = root / ".axiom" / "encoding-manifests"
    if not base.is_dir():
        return hashes
    for path in sorted(base.rglob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for item in payload.get("applied_files") or []:
            if isinstance(item, Mapping):
                file_path, digest = item.get("path"), item.get("sha256")
                if isinstance(file_path, str) and isinstance(digest, str):
                    hashes.setdefault(file_path, set()).add(digest)
    return hashes


def _target_matches(target: str, prefixes: Sequence[str]) -> bool:
    return any(
        target == prefix or target.startswith(prefix + "/") for prefix in prefixes
    )


def index_modules(root: Path, prefixes: Sequence[str]) -> dict[str, Module]:
    """Read every module of the checkout whose target is under one of ``prefixes``."""

    hashes = _manifest_hashes(root)
    modules: dict[str, Module] = {}
    jurisdictions = sorted({prefix.partition(":")[0] for prefix in prefixes})
    for jurisdiction in jurisdictions:
        base = root / jurisdiction
        if not base.is_dir():
            continue
        for module_root in sorted(RULESPEC_ATOMIC_MODULE_ROOTS):
            top = base / module_root
            if not top.is_dir():
                continue
            for path in sorted(top.rglob(f"*{RULESPEC_FILE_SUFFIX}")):
                if path.name.endswith(RULESPEC_TEST_FILE_SUFFIX):
                    continue
                rel = path.relative_to(base).as_posix()[: -len(RULESPEC_FILE_SUFFIX)]
                target = f"{jurisdiction}:{rel}"
                if not _target_matches(target, prefixes):
                    continue
                modules[target] = _read_module(root, path, target, hashes)
    return modules


def _read_module(
    root: Path, path: Path, target: str, hashes: Mapping[str, set[str]]
) -> Module:
    data_bytes = path.read_bytes()
    try:
        data = yaml.safe_load(data_bytes) or {}
    except yaml.YAMLError as exc:
        raise AssembleError(f"{path}: not YAML: {exc}") from exc
    if not isinstance(data, Mapping):
        raise AssembleError(f"{path}: module root must be a mapping")
    meta = data.get("module") if isinstance(data.get("module"), Mapping) else {}
    verification = meta.get("source_verification")
    citation = None
    if isinstance(verification, Mapping):
        value = verification.get("corpus_citation_path")
        if isinstance(value, str) and value.strip():
            citation = value.strip()
    imports = data.get("imports") or meta.get("imports") or []
    rules: list[Rule] = []
    for raw in data.get("rules") or []:
        if not isinstance(raw, Mapping) or not isinstance(raw.get("name"), str):
            continue
        rules.append(
            Rule(
                name=raw["name"],
                kind=str(raw.get("kind") or "derived"),
                entity=raw.get("entity"),
                dtype=raw.get("dtype"),
                period=raw.get("period"),
                unit=raw.get("unit"),
                reads=_rule_reads(raw),
                module=target,
            )
        )
    rel_path = path.relative_to(root).as_posix()
    digest = hashlib.sha256(data_bytes).hexdigest()
    return Module(
        target=target,
        path=rel_path,
        kind=meta.get("kind"),
        citation=citation,
        imports=tuple(
            _normalize_target(item) for item in imports if isinstance(item, str)
        ),
        rules=tuple(rules),
        signed=digest in hashes.get(rel_path, set()),
    )


# --------------------------------------------------------------------------
# Program files (the hand-written one, for the comparison)
# --------------------------------------------------------------------------


def _transformation_reads(item: Mapping[str, Any]) -> tuple[str, ...]:
    reads: set[str] = set()
    for key in ("terms", "conditions"):
        for value in item.get(key) or []:
            if isinstance(value, str):
                reads |= formula_reads(value)
    for key in (
        "condition",
        "when_true",
        "when_false",
        "relation",
        "predicate",
        "index",
        "table",
        "extension",
        "source_relation",
        "member_relation",
    ):
        value = item.get(key)
        if isinstance(value, str):
            reads |= formula_reads(value)
    if isinstance(item.get("formula"), str):
        reads |= formula_reads(item["formula"])
    reads.discard(str(item.get("name") or ""))
    return tuple(sorted(reads))


def program_scope_targets(program: str, spec: Mapping[str, Any]) -> tuple[str, ...]:
    """The module targets a program file scopes, as the composer reads them."""

    state = program.split("/", 1)[0]
    targets: list[str] = []
    scope = spec.get("scope") or {}
    if isinstance(scope, Mapping):
        for key, paths in scope.items():
            if key in {"jurisdictions", "include", "exclude"}:
                continue
            prefix = {"federal": "us", "state": state}.get(str(key), str(key))
            for path in paths or []:
                if isinstance(path, str):
                    targets.append(
                        _normalize_target(path if ":" in path else f"{prefix}:{path}")
                    )
    return tuple(targets)


def program_transformations(program: str, spec: Mapping[str, Any]) -> tuple[Rule, ...]:
    target = f"program:{program}"
    rules: list[Rule] = []
    for item in spec.get("transformations") or []:
        if isinstance(item, Mapping) and isinstance(item.get("name"), str):
            rules.append(
                Rule(
                    name=item["name"],
                    kind="transformation:" + str(item.get("pattern")),
                    entity=item.get("entity"),
                    dtype=item.get("dtype"),
                    period=item.get("period"),
                    unit=item.get("unit"),
                    reads=_transformation_reads(item),
                    module=target,
                )
            )
    return tuple(rules)


# --------------------------------------------------------------------------
# The walk
# --------------------------------------------------------------------------


@dataclass
class Walk:
    scoped: list[str]
    reached: dict[str, Rule]
    parameters: set[str]
    slots: dict[str, set[str]]
    by_name: dict[str, str]
    conflicts: dict[str, list[str]]
    ambiguous: dict[str, list[str]]
    entity_mismatch: dict[str, list[str]] = field(default_factory=dict)
    read_on_entities: dict[str, list[str]] = field(default_factory=dict)


_RELATION_KINDS = frozenset({"data_relation", "derived_relation"})


def _import_closure(targets: Iterable[str], modules: Mapping[str, Module]) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()
    stack = list(reversed(list(targets)))
    while stack:
        target = stack.pop()
        if target in seen:
            continue
        seen.add(target)
        ordered.append(target)
        module = modules.get(target)
        if module is not None:
            stack.extend(reversed(module.imports))
    return ordered


def walk(
    outputs: Sequence[str],
    start: Sequence[str],
    modules: Mapping[str, Module],
    extra_rules: Sequence[Rule] = (),
    *,
    discover: bool,
    pool: Sequence[str] = (),
    selected: Mapping[str, str] | None = None,
) -> Walk:
    """Walk the output closure; with ``discover`` fill unbound names by name.

    Names bind as the engine binds them: a name resolves to the one rule of
    that name in a scoped module (or an extra rule, the program's own). With
    ``discover``, a name that no scoped rule defines is filled by the one pool
    module that defines it on the entity of its readers; the walk then starts
    again until the scope is stable.
    """

    selected = dict(selected or {})
    scoped = _import_closure(start, modules)
    by_name: dict[str, str] = {}
    pool_index: dict[str, list[Rule]] = {}
    if discover:
        for target in sorted(modules):
            if _target_matches(target, pool):
                for rule in modules[target].value_rules():
                    pool_index.setdefault(rule.name, []).append(rule)
    while True:
        producers: dict[str, list[Rule]] = {}
        parameters: set[str] = set()
        for target in scoped:
            module = modules.get(target)
            if module is None:
                continue
            for rule in module.rules:
                if rule.kind == _PARAMETER_KIND:
                    parameters.add(rule.name)
                elif rule.kind in _VALUE_KINDS:
                    producers.setdefault(rule.name, []).append(rule)
        for rule in extra_rules:
            producers.setdefault(rule.name, []).append(rule)
        reached: dict[str, Rule] = {}
        slots: dict[str, set[str]] = {}
        conflicts: dict[str, list[str]] = {}
        ambiguous: dict[str, list[str]] = {}
        entity_mismatch: dict[str, list[str]] = {}
        read_on_entities: dict[str, list[str]] = {}
        added: list[str] = []
        queue = sorted(set(outputs))
        consumers: dict[str, set[str]] = {name: set() for name in queue}
        while queue:
            name = queue.pop(0)
            if name in reached or name in slots or name in parameters:
                continue
            candidates = producers.get(name, [])
            if name in selected:
                candidates = [r for r in candidates if r.module == selected[name]]
            if len(candidates) > 1 and all(
                r.kind in _RELATION_KINDS for r in candidates
            ):
                # The engine addresses a relation by its qualified name.
                candidates = sorted(candidates, key=lambda r: r.module)[:1]
            if len(candidates) > 1:
                conflicts[name] = sorted(r.module for r in candidates)
                continue
            if candidates:
                rule = candidates[0]
                reached[name] = rule
                for read in rule.reads:
                    consumers.setdefault(read, set()).add(name)
                    if read not in reached:
                        queue.append(read)
                queue.sort()
                continue
            slots[name] = set()
        # Readers found later in the pass count too: decide with the final set.
        for name in slots:
            slots[name] = consumers.get(name, set())
        for name in sorted(slots) if discover else ():
            entities = {
                reached[c].entity for c in slots[name] if c in reached
            } - _SCALAR_ENTITIES
            named = [r for r in pool_index.get(name, []) if r.module not in scoped]
            if len(entities) > 1:
                # Read on two entities: never filled by name.
                read_on_entities[name] = sorted(str(e) for e in entities)
                continue
            found = [r for r in named if {r.entity} >= entities]
            if named and not found:
                # Same name, another entity: a direct read across entities is a
                # defect (program-entity-reads), never a fill.
                entity_mismatch[name] = sorted(
                    f"{r.module} ({r.entity})" for r in named
                )
            if len(found) == 1:
                added.append(found[0].module)
            elif len(found) > 1:
                ambiguous[name] = sorted(r.module for r in found)
        added = sorted(set(added) - set(scoped))
        if not added:
            return Walk(
                scoped=scoped,
                reached=reached,
                parameters=parameters,
                slots=slots,
                by_name=by_name,
                conflicts=conflicts,
                ambiguous=ambiguous,
                entity_mismatch=entity_mismatch,
                read_on_entities=read_on_entities,
            )
        grown = _import_closure([*scoped, *added], modules)
        for target in sorted(set(grown) - set(scoped)):
            module = modules.get(target)
            for rule in module.value_rules() if module else ():
                if rule.name in slots and rule.name not in by_name:
                    by_name[rule.name] = target
        scoped = grown


# --------------------------------------------------------------------------
# Fills: the closed set
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Refusal:
    slot: str
    op: str
    reason: str

    def to_dict(self) -> dict[str, str]:
        return {"slot": self.slot, "op": self.op, "reason": self.reason}


def _find_rule(modules: Mapping[str, Module], ref: str) -> Rule | None:
    target, name = _split_rule_ref(ref)
    module = modules.get(target)
    if module is None:
        return None
    for rule in module.rules:
        if rule.name == name:
            return rule
    return None


def check_fill(
    fill: Fill,
    modules: Mapping[str, Module],
    consumers: Sequence[Rule],
    defined_elsewhere: Sequence[str],
) -> tuple[list[Rule], Refusal | None]:
    """Check one fill against the closed set. Return its sources or a refusal."""

    def refuse(reason: str) -> tuple[list[Rule], Refusal]:
        return [], Refusal(fill.slot, fill.op, reason)

    if fill.op not in FILL_OPS:
        return refuse(
            f"operation {fill.op!r} is not in the closed set {list(FILL_OPS)}: "
            "legal content belongs in an encoded unit"
        )
    if not fill.sources:
        return refuse("no source")
    if not fill.stated_by:
        return refuse("no stated_by: name the corpus unit that states this fill")
    sources: list[Rule] = []
    for ref in fill.sources:
        try:
            rule = _find_rule(modules, ref)
        except AssembleError as exc:
            return refuse(str(exc))
        if rule is None:
            return refuse(f"source {ref!r} is not a rule of a landed module")
        if rule.kind == _PARAMETER_KIND:
            return refuse(
                f"source {ref!r} is a parameter: a constant in a program file is legal content"
            )
        if rule.kind != "derived":
            return refuse(f"source {ref!r} has kind {rule.kind!r}, not a derived rule")
        missing = [
            key for key in ("entity", "dtype", "period") if not getattr(rule, key)
        ]
        if missing:
            return refuse(f"source {ref!r} declares no {', '.join(missing)}")
        module = modules[rule.module]
        if not module.provision_backed:
            return refuse(
                f"source {ref!r} is in {module.target}, which has no provision home "
                "(composition or no corpus_citation_path)"
            )
        sources.append(rule)
    citations = {modules[rule.module].citation for rule in sources}
    citations |= {
        modules[rule.module].citation for rule in consumers if rule.module in modules
    }
    if fill.stated_by not in citations:
        return refuse(
            f"stated_by {fill.stated_by!r} is neither the unit of a source module nor "
            "of a module that reads the slot"
        )
    refs = [f"{rule.module}#{rule.name}" for rule in sources]
    if len(set(refs)) != len(refs) or len({rule.name for rule in sources}) != len(
        sources
    ):
        return refuse("sources repeat a rule name: repeating a term is arithmetic")
    if fill.op == "select" and (len(sources) != 1 or sources[0].name != fill.slot):
        return refuse("select names one source rule whose name is the slot name")
    others = [
        target
        for target in defined_elsewhere
        if fill.op != "select" or target != sources[0].module
    ]
    if others:
        return refuse(
            f"slot {fill.slot!r} is already defined by {', '.join(others)}: "
            "overriding a defined name is legal content"
        )
    entities = {rule.entity for rule in consumers} - _SCALAR_ENTITIES
    periods = {rule.period for rule in consumers} - {None}
    for rule in sources:
        if entities and {rule.entity} != entities:
            return refuse(
                f"source {rule.module}#{rule.name} is on {rule.entity}, the slot is read on "
                f"{sorted(entities)}: a read across entities needs an encoded aggregation"
            )
        if periods and {rule.period} != periods:
            return refuse(
                f"source {rule.module}#{rule.name} has period {rule.period}, the slot is read "
                f"with period {sorted(periods)}"
            )
    if fill.op == "select":
        return sources, None
    if fill.op == "alias":
        if len(sources) != 1:
            return refuse("alias names exactly one source")
        return sources, None
    # sum
    if len(sources) < 2:
        return refuse("sum names two or more sources (one source is an alias)")
    kinds = {(rule.dtype, rule.entity, rule.period, rule.unit) for rule in sources}
    if len(kinds) != 1 or next(iter(kinds))[0] != _MONEY:
        return refuse(
            "sum adds Money rules of one entity, period and unit only: "
            + ", ".join(
                sorted(
                    f"{r.name}:{r.dtype}/{r.entity}/{r.period}/{r.unit}"
                    for r in sources
                )
            )
        )
    return sources, None


def _fill_transformation(
    fill: Fill, sources: Sequence[Rule], effective_from: str
) -> dict[str, Any]:
    first = sources[0]
    source_text = (
        f"{GENERATOR_MARK}: {fill.op} {fill.slot} <- "
        + ", ".join(f"{rule.module}#{rule.name}" for rule in sources)
        + f" (stated by {fill.stated_by})"
    )
    names = [rule.name for rule in sources]
    item: dict[str, Any]
    if first.dtype == "Judgment":
        item = {"pattern": "all_of", "name": fill.slot}
    else:
        item = {"pattern": "sum_terms", "name": fill.slot}
    item.update(
        {
            "effective_from": effective_from,
            "entity": first.entity,
            "dtype": first.dtype,
            "period": first.period,
        }
    )
    if first.unit:
        item["unit"] = first.unit
    item["source"] = source_text
    if first.dtype == "Judgment":
        item["conditions"] = names
    else:
        item["terms"] = names
    return item


# --------------------------------------------------------------------------
# Assembly
# --------------------------------------------------------------------------


@dataclass
class Assembly:
    spec: dict[str, Any]
    text: bytes
    report: dict[str, Any]
    refusals: list[Refusal] = field(default_factory=list)


def _rule_kind(rule: Rule, modules: Mapping[str, Module]) -> str:
    if rule.module.startswith("program:"):
        return "wiring" if rule.kind.startswith("transformation:") else "program"
    module = modules.get(rule.module)
    if module is None:
        return "unknown"
    if module.kind == "composition":
        return "hand-written composition"
    return "provision" if module.citation else "no provision home"


def reach_summary(result: Walk, modules: Mapping[str, Module]) -> dict[str, Any]:
    counts: dict[str, int] = {}
    rules = [r for r in result.reached.values() if r.kind not in _RELATION_KINDS]
    for rule in rules:
        kind = _rule_kind(rule, modules)
        counts[kind] = counts.get(kind, 0) + 1
    reached_modules = sorted(
        {rule.module for rule in result.reached.values() if rule.module in modules}
    )
    return {
        "reachable_rules": len(rules),
        "by_kind": dict(sorted(counts.items())),
        "modules_read": reached_modules,
        "unsigned_modules_read": [
            target for target in reached_modules if not modules[target].signed
        ],
        "input_slots": len(result.slots),
    }


def _render(slot_map: SlotMap, spec: Mapping[str, Any]) -> bytes:
    header = (
        f"# GENERATED by `{GENERATOR_MARK}` from slot map schema v1.\n"
        f"# Slot map sha256: {slot_map.sha256}\n"
        "# Do not edit by hand: change the slot map or the landed modules and\n"
        "# generate again. Legal content is refused here; it comes from encoded units.\n"
    )
    body = safe_dump_yaml(
        dict(spec),
        sort_keys=False,
        default_flow_style=False,
        width=4096,
        allow_unicode=False,
    )
    return (header + body).encode("utf-8")


def _scope_mapping(program: str, targets: Iterable[str]) -> dict[str, list[str]]:
    state = program.split("/", 1)[0]
    scope: dict[str, list[str]] = {}
    for target in sorted(set(targets)):
        jurisdiction, _, path = target.partition(":")
        key = {"us": "federal", state: "state"}.get(jurisdiction, jurisdiction)
        scope.setdefault(key, []).append(path)
    ordered = {key: scope[key] for key in ("federal", "state") if key in scope}
    ordered.update(
        {key: value for key, value in sorted(scope.items()) if key not in ordered}
    )
    return ordered


def _readers(result: Walk, name: str) -> list[Rule]:
    return [
        rule
        for key, rule in sorted(result.reached.items())
        if name in rule.reads and key != name
    ]


def _fill_rules(
    slot_map: SlotMap, accepted: Mapping[str, Sequence[Rule]]
) -> tuple[list[Rule], dict[str, str], list[str]]:
    rules: list[Rule] = []
    selected: dict[str, str] = {}
    sources: set[str] = set()
    for fill in slot_map.fills:
        if fill.slot not in accepted:
            continue
        chosen = accepted[fill.slot]
        sources |= {rule.module for rule in chosen}
        if fill.op == "select":
            selected[fill.slot] = chosen[0].module
            continue
        item = _fill_transformation(fill, chosen, slot_map.effective_from)
        rules.append(
            Rule(
                name=fill.slot,
                kind="transformation:" + item["pattern"],
                entity=item["entity"],
                dtype=item["dtype"],
                period=item["period"],
                unit=item.get("unit"),
                reads=tuple(sorted(rule.name for rule in chosen)),
                module=f"program:{slot_map.program}",
            )
        )
    return rules, selected, sorted(sources - set(slot_map.roots))


def _assembly_walk(
    slot_map: SlotMap,
    modules: Mapping[str, Module],
    accepted: Mapping[str, Sequence[Rule]],
) -> Walk:
    rules, selected, sources = _fill_rules(slot_map, accepted)
    return walk(
        slot_map.outputs,
        [*slot_map.roots, *sources],
        modules,
        rules,
        discover=True,
        pool=slot_map.pool,
        selected=selected,
    )


def _duplicate_names(
    scope_targets: Sequence[str],
    modules: Mapping[str, Module],
    generated: Sequence[Mapping[str, Any]],
) -> list[Refusal]:
    """The engine rejects a name that two rules define anywhere in the program."""

    owners: dict[str, set[str]] = {}
    for target in _import_closure(scope_targets, modules):
        module = modules.get(target)
        for rule in module.rules if module else ():
            if rule.kind in _RELATION_KINDS:
                continue
            owners.setdefault(rule.name, set()).add(target)
    for item in generated:
        owners.setdefault(item["name"], set()).add("program transformations")
    return [
        Refusal(
            name,
            "scope",
            "defined by more than one module in the program: "
            + ", ".join(sorted(targets)),
        )
        for name, targets in sorted(owners.items())
        if len(targets) > 1
    ]


def _defined_names(
    targets: Iterable[str], modules: Mapping[str, Module]
) -> dict[str, set[str]]:
    owners: dict[str, set[str]] = {}
    for target in targets:
        module = modules.get(target)
        for rule in module.rules if module else ():
            if rule.kind not in _RELATION_KINDS:
                owners.setdefault(rule.name, set()).add(target)
    return owners


def _unbound_fills(
    slot_map: SlotMap, result: Walk, accepted: Mapping[str, Sequence[Rule]]
) -> list[Fill]:
    unbound = []
    for fill in slot_map.fills:
        if fill.slot not in accepted:
            continue
        expected = (
            accepted[fill.slot][0].module
            if fill.op == "select"
            else f"program:{slot_map.program}"
        )
        bound = result.reached.get(fill.slot)
        if bound is None or bound.module != expected:
            unbound.append(fill)
    return unbound


def _decide_fills(
    slot_map: SlotMap,
    modules: Mapping[str, Module],
    result: Walk,
    static: Mapping[str, Refusal],
) -> tuple[dict[str, list[Rule]], dict[str, Refusal]]:
    """Judge every fill in slot-map order.

    Readers come from ``result``, the walk of the fills accepted on the last
    pass. Names are checked by building the program one fill at a time in
    slot-map order, starting from the program without fills: the footprint of
    a fill is what its acceptance adds to the scope (its source closure and
    what by-name discovery then brings). A footprint that defines a name the
    program so far already defines is refused, and the reason names the
    earlier owner. Of two fills that exclude each other, the first is kept, as
    if the second were absent.
    """

    prior = _assembly_walk(slot_map, modules, {})
    owners = _defined_names(prior.scoped, modules)
    generated_by: set[str] = set()
    decided: dict[str, list[Rule]] = {}
    refused: dict[str, Refusal] = dict(static)
    for fill in slot_map.fills:
        if fill.slot in refused:
            continue
        readers = _readers(result, fill.slot)
        if not readers:
            continue
        defined = sorted(owners.get(fill.slot, set()))
        sources, refusal = check_fill(fill, modules, readers, defined)
        trial = None
        if refusal is None:
            closure = _import_closure([r.module for r in sources], modules)
            missing = sorted(target for target in closure if target not in modules)
            if missing:
                refusal = Refusal(
                    fill.slot,
                    fill.op,
                    "the source modules import targets outside the pool, whose names "
                    "cannot be checked: " + ", ".join(missing),
                )
        if refusal is None:
            trial = _assembly_walk(slot_map, modules, {**decided, fill.slot: sources})
            footprint = sorted(
                target
                for target in set(trial.scoped) - set(prior.scoped)
                if target in modules
            )
            found: dict[str, set[str]] = {}
            for name, targets in _defined_names(footprint, modules).items():
                if name in owners:
                    found[name] = owners[name] | targets
                elif len(targets) > 1:
                    # A duplicate inside the footprint itself.
                    found[name] = set(targets)
                if name in generated_by or (name == fill.slot and fill.op != "select"):
                    found.setdefault(name, set()).add(f"fill {name}")
            for name, targets in trial.conflicts.items():
                if name not in prior.conflicts:
                    found.setdefault(name, set()).update(
                        f"fill {name}" if target.startswith("program:") else target
                        for target in targets
                    )
            # The slot must bind to this fill (or to the selected module).
            bound = trial.reached.get(fill.slot)
            expected = (
                sources[0].module
                if fill.op == "select"
                else f"program:{slot_map.program}"
            )
            # Checked only when the trial reads the slot: a slot read only by a
            # later fill's source is checked again on the final walk.
            if _readers(trial, fill.slot) and (
                bound is None or bound.module != expected
            ):
                found.setdefault(fill.slot, set()).add(
                    f"binds to {bound.module if bound else 'nothing'}"
                )
            clash = [
                f"{name} ({', '.join(sorted(targets))})"
                for name, targets in sorted(found.items())
            ]
            if clash:
                refusal = Refusal(
                    fill.slot,
                    fill.op,
                    "accepting the fill would define names twice or leave the slot "
                    "unbound: " + ", ".join(clash),
                )
        if refusal is not None or trial is None:
            refused[fill.slot] = refusal  # type: ignore[assignment]
            continue
        decided[fill.slot] = sources
        prior = trial
        owners = _defined_names(prior.scoped, modules)
        if fill.op != "select":
            generated_by.add(fill.slot)
    return decided, refused


def assemble(slot_map: SlotMap, modules: Mapping[str, Module]) -> Assembly:
    for root in slot_map.roots:
        if root not in modules:
            raise AssembleError(f"root {root} is not a landed module under the pool")

    # Fixed point. Start from the roots only: a fill's source module enters
    # the scope only after the fill is accepted. Refusals that do not depend
    # on readers are final; every other decision is made again on each pass,
    # from scratch, against the walk of the fills accepted so far. The result
    # is a fixed point: the output is the walk of the accepted fills, and
    # every other fill is judged against that walk, so a refused or unused
    # fill changes nothing. Every accepted slot must bind to its fill in the
    # final walk. When the passes cycle, the last toggling fill in slot-map
    # order is refused and the passes go on; each cycle refuses one fill, so
    # the bound below is a safety net only.
    static: dict[str, Refusal] = {}
    for fill in slot_map.fills:
        if fill.op not in FILL_OPS:
            static[fill.slot] = check_fill(fill, modules, [], [])[1]  # type: ignore[assignment]
    accepted: dict[str, list[Rule]] = {}
    refused: dict[str, Refusal] = {}
    seen: list[frozenset[str]] = []
    for _ in range(64 * (len(slot_map.fills) + 1) ** 2):
        final = _assembly_walk(slot_map, modules, accepted)
        decided, refused = _decide_fills(slot_map, modules, final, static)
        if set(decided) == set(accepted):
            unbound = _unbound_fills(slot_map, final, accepted)
            if not unbound:
                break
            last = unbound[-1]
            bound = final.reached.get(last.slot)
            static[last.slot] = Refusal(
                last.slot,
                last.op,
                "the slot does not bind to the fill in the final program: binds to "
                + (bound.module if bound else "nothing"),
            )
            seen = []
            accepted = {}
            continue
        state = frozenset(decided)
        if state in seen:
            cycle = seen[seen.index(state) :]
            toggling = frozenset().union(*cycle) - frozenset.intersection(*cycle)
            last = [fill for fill in slot_map.fills if fill.slot in toggling][-1]
            static[last.slot] = Refusal(
                last.slot,
                last.op,
                "accepting this fill changes its own readers or those of another "
                "fill: no stable wiring",
            )
            seen = []
            accepted = {}
            continue
        seen.append(state)
        accepted = decided
    else:
        raise AssembleError("the fills do not reach a fixpoint")
    refusals = [refused[fill.slot] for fill in slot_map.fills if fill.slot in refused]
    unused = [
        fill.slot
        for fill in slot_map.fills
        if fill.slot not in refused and fill.slot not in accepted
    ]
    generated = [
        _fill_transformation(fill, accepted[fill.slot], slot_map.effective_from)
        for fill in slot_map.fills
        if fill.slot in accepted and fill.op != "select"
    ]
    for name, targets in sorted(final.conflicts.items()):
        refusals.append(
            Refusal(
                name,
                "scope",
                "defined by more than one scoped module: " + ", ".join(targets),
            )
        )

    read_modules = sorted(
        {rule.module for rule in final.reached.values() if rule.module in modules}
    )
    scope_targets = sorted(set(read_modules) | set(slot_map.roots))
    refusals.extend(
        item
        for item in _duplicate_names(scope_targets, modules, generated)
        if item.slot not in final.conflicts
    )
    spec: dict[str, Any] = {
        "program": slot_map.program,
        "period": slot_map.period,
        "outputs": list(slot_map.outputs),
    }
    if slot_map.acknowledged_incomplete:
        spec["acknowledged_incomplete"] = list(slot_map.acknowledged_incomplete)
    spec["scope"] = _scope_mapping(slot_map.program, scope_targets)
    if generated:
        spec["transformations"] = sorted(generated, key=lambda item: item["name"])
    text = _render(slot_map, spec)

    declared_unfilled = {item.slot: item for item in slot_map.unfilled}
    unfilled = []
    for name in sorted(final.slots):
        readers = sorted(final.slots[name])
        entry: dict[str, Any] = {"slot": name, "read_by": readers}
        if name in declared_unfilled:
            entry["unit"] = declared_unfilled[name].unit
        if name in final.ambiguous:
            entry["ambiguous_producers"] = final.ambiguous[name]
        if name in final.entity_mismatch:
            entry["same_name_other_entity"] = final.entity_mismatch[name]
        if name in final.read_on_entities:
            entry["read_on_entities"] = final.read_on_entities[name]
        unfilled.append(entry)

    unread = []
    for target in sorted(modules):
        if not _target_matches(target, slot_map.report_unread):
            continue
        if target in read_modules:
            continue
        module = modules[target]
        rules = module.value_rules()
        names = {rule.name for rule in rules}
        reached_names = sorted(names & set(final.reached))
        unread.append(
            {
                "module": target,
                "in_scope": target in scope_targets,
                "signed": module.signed,
                "citation": module.citation,
                "rules": len(rules),
                "entities": sorted({str(rule.entity) for rule in rules}),
                "shadowed_names": reached_names,
            }
        )

    report: dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "program": slot_map.program,
        "slot_map_sha256": slot_map.sha256,
        "program_sha256": hashlib.sha256(text).hexdigest(),
        "outputs": list(slot_map.outputs),
        "scope": scope_targets,
        "fills": {
            "by_name": dict(sorted(final.by_name.items())),
            "accepted": {
                slot: [f"{rule.module}#{rule.name}" for rule in sources]
                for slot, sources in sorted(accepted.items())
            },
        },
        # Each emitted node exists only because a rule's name differs from the
        # slot it fills: re-encoding the unit with the slot name removes it.
        "wiring_nodes": [
            {
                "slot": fill.slot,
                "op": fill.op,
                "rules": [rule.name for rule in accepted[fill.slot]],
                "cause": (
                    f"name mismatch: {accepted[fill.slot][0].module}"
                    f"#{accepted[fill.slot][0].name} fills slot {fill.slot}"
                    if fill.op == "alias"
                    else "no unit states the total; terms "
                    + ", ".join(rule.name for rule in accepted[fill.slot])
                ),
                "removed_by": (
                    "re-encode of "
                    f"{modules[accepted[fill.slot][0].module].citation} naming the "
                    f"rule {fill.slot!r} (entity {accepted[fill.slot][0].entity}, "
                    f"period {accepted[fill.slot][0].period})"
                    if fill.op == "alias"
                    else f"an encoded unit that states {fill.slot!r} as a total"
                ),
            }
            for fill in slot_map.fills
            if fill.slot in accepted and fill.op != "select"
        ],
        "refusals": [item.to_dict() for item in refusals],
        "unused_fills": unused,
        "unfilled_slots": unfilled,
        "unread_landed_modules": unread,
        "reach": reach_summary(final, modules),
        # Imports the program pulls in that are not indexed under the pool: the
        # walk and the duplicate check cannot see their names.
        "imports_outside_pool": sorted(
            target
            for target in _import_closure(scope_targets, modules)
            if target not in modules
        ),
    }
    return Assembly(spec=spec, text=text, report=report, refusals=refusals)


# --------------------------------------------------------------------------
# Comparison with the hand-written program file
# --------------------------------------------------------------------------


def _normalized_transformation(item: Mapping[str, Any]) -> dict[str, Any]:
    keep = (
        "pattern",
        "name",
        "entity",
        "dtype",
        "period",
        "unit",
        "terms",
        "conditions",
        "formula",
    )
    return {key: item.get(key) for key in keep if item.get(key) is not None}


def compare(
    slot_map: SlotMap,
    modules: Mapping[str, Module],
    assembly: Assembly,
    current_path: Path,
) -> dict[str, Any]:
    current_text = current_path.read_text(encoding="utf-8")
    current = yaml.safe_load(current_text) or {}
    current_scope = set(program_scope_targets(slot_map.program, current))
    new_scope = set(assembly.report["scope"])
    hand_rules = program_transformations(slot_map.program, current)
    before = walk(
        slot_map.outputs,
        sorted(current_scope),
        modules,
        hand_rules,
        discover=False,
    )
    generated = {
        item["name"]: item for item in assembly.spec.get("transformations", [])
    }
    declared = {}
    for item in slot_map.unfilled:
        declared[item.slot] = item
        for name in item.replaces:
            declared.setdefault(name, item)
    accepted = assembly.report["fills"]["accepted"]
    by_name = assembly.report["fills"]["by_name"]
    refused_slots = {
        item["slot"]: item["reason"]
        for item in assembly.report["refusals"]
        if item["op"] != "scope"
    }
    nodes = []
    for raw in current.get("transformations") or []:
        if not isinstance(raw, Mapping) or not isinstance(raw.get("name"), str):
            continue
        name = raw["name"]
        entry: dict[str, Any] = {"name": name, "pattern": raw.get("pattern")}
        if name in generated:
            same = _normalized_transformation(raw) == _normalized_transformation(
                generated[name]
            )
            entry["status"] = "kept" if same else "regenerated"
            entry["filled_by"] = accepted.get(name)
        elif name in refused_slots:
            entry["status"] = "removed"
            entry["replaced_by"] = f"unfilled: fill refused ({refused_slots[name]})"
        elif name in assembly.report["unused_fills"]:
            entry["status"] = "removed"
            entry["replaced_by"] = (
                "declared fill, unused: no output reads the slot without the unfilled slots"
            )
        elif name in by_name:
            entry["status"] = "removed"
            entry["replaced_by"] = f"{by_name[name]}#{name} (by name)"
        elif name in declared:
            entry["status"] = "removed"
            entry["replaced_by"] = f"unfilled: unit {declared[name].unit}"
        else:
            entry["status"] = "removed"
            entry["replaced_by"] = "unfilled"
        nodes.append(entry)
    new_names = sorted(set(generated) - {node["name"] for node in nodes})
    # The scope rule (modules that hold a rule on the output path) applied with
    # the hand-written transformations kept: shows what the scope rule alone
    # removes. The kept transformations are never emitted.
    kept = [
        *program_transformations(slot_map.program, assembly.spec),
        *(rule for rule in hand_rules if rule.name not in generated),
    ]
    with_hand = walk(
        slot_map.outputs,
        list(slot_map.roots),
        modules,
        kept,
        discover=True,
        pool=slot_map.pool,
    )
    scope_with_hand = sorted(
        {rule.module for rule in with_hand.reached.values() if rule.module in modules}
        | set(slot_map.roots)
    )
    diff = "".join(
        difflib.unified_diff(
            current_text.splitlines(keepends=True),
            assembly.text.decode("utf-8").splitlines(keepends=True),
            fromfile=f"a/{slot_map.program_file}",
            tofile=f"b/{slot_map.program_file} (generated)",
        )
    )
    return {
        "program_file": slot_map.program_file,
        "scope_added": sorted(new_scope - current_scope),
        "scope_removed": sorted(current_scope - new_scope),
        "hand_written_transformations": nodes,
        "new_transformations": new_names,
        # Settings of the hand-written file that are not wiring (for example an
        # automatic AND-gate over the outputs) are dropped, never carried.
        "removed_settings": sorted(
            key
            for key in current
            if key not in ("program", "period", "outputs", "scope", "transformations")
            and key not in assembly.spec
        ),
        "reach_before": reach_summary(before, modules),
        "scope_with_hand_written_transformations": scope_with_hand,
        "reach_with_hand_written_transformations": reach_summary(with_hand, modules),
        "unread_in_scope_before": sorted(
            target
            for target in current_scope
            if target in modules
            and _target_matches(target, slot_map.report_unread)
            and target not in {rule.module for rule in before.reached.values()}
        ),
        "diff": diff,
    }


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="axiom-encode programs assemble",
        description=(
            "Generate a program file from a slot map and the landed modules (dry run). "
            "Refuses every transformation outside alias, sum and select."
        ),
    )
    parser.add_argument("--root", type=Path, required=True, help="RuleSpec checkout")
    parser.add_argument("--slot-map", type=Path, required=True)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="required: the command never writes into the checkout",
    )
    parser.add_argument("--json", type=Path, help="write the report as JSON")
    parser.add_argument(
        "--emit",
        type=Path,
        help="write the generated program file here (outside --root)",
    )
    parser.add_argument(
        "--no-compare",
        action="store_true",
        help="do not compare with the hand-written program file",
    )
    return parser


def _print_report(
    report: Mapping[str, Any], comparison: Mapping[str, Any] | None
) -> None:
    reach = report["reach"]
    print(f"program {report['program']}  generated sha256 {report['program_sha256']}")
    print(
        f"reach: {reach['reachable_rules']} rules {reach['by_kind']}, "
        f"{len(reach['modules_read'])} modules, {reach['input_slots']} input slots"
    )
    print(f"by-name fills: {len(report['fills']['by_name'])}")
    for slot, sources in report["fills"]["accepted"].items():
        print(f"  fill {slot} <- {', '.join(sources)}")
    for node in report["wiring_nodes"]:
        print(
            f"wiring node {node['slot']}: {node['cause']}; remove by {node['removed_by']}"
        )
    for item in report["refusals"]:
        print(f"REFUSED {item['op']} {item['slot']}: {item['reason']}")
    for slot in report["unused_fills"]:
        print(f"unused fill {slot}: no output reads the slot today")
    for item in report["unfilled_slots"]:
        if "same_name_other_entity" in item:
            print(
                f"  entity mismatch {item['slot']}: {', '.join(item['same_name_other_entity'])}"
            )
    declared = [item for item in report["unfilled_slots"] if "unit" in item]
    print(
        f"unfilled slots: {len(report['unfilled_slots'])} ({len(declared)} with a named unit)"
    )
    for item in declared:
        print(f"  unfilled {item['slot']} -> unit {item['unit']}")
    unread = report["unread_landed_modules"]
    print(f"landed modules that no output reads: {len(unread)}")
    for item in unread:
        print(
            f"  unread {item['module']} rules={item['rules']} entities={','.join(item['entities'])}"
            f"{' (in scope today)' if item['in_scope'] else ''}"
        )
    if comparison:
        before = comparison["reach_before"]
        print(
            f"hand-written file: {before['reachable_rules']} reachable rules {before['by_kind']}"
        )
        print(
            f"scope: +{len(comparison['scope_added'])} -{len(comparison['scope_removed'])}"
        )
        for node in comparison["hand_written_transformations"]:
            print(
                f"  {node['status']:11s} {node['name']}: {node.get('replaced_by') or node.get('filled_by')}"
            )
        for name in comparison["new_transformations"]:
            print(f"  new         {name}")
        print(comparison["diff"], end="")


def run_programs(argv: Iterable[str]) -> int:
    """Entry point of ``axiom-encode programs``."""

    args = list(argv)
    if args and args[0] == "slots":
        from axiom_encode.program_slots import run_slots

        return run_slots(args[1:])
    if not args or args[0] != "assemble":
        print(
            "usage: axiom-encode programs assemble --root R --slot-map S --dry-run\n"
            "       axiom-encode programs slots --root R --program P",
            file=sys.stderr,
        )
        return 2
    options = _parser().parse_args(args[1:])
    if not options.dry_run:
        print(
            "programs assemble: only --dry-run is available; the command never writes "
            "into the checkout",
            file=sys.stderr,
        )
        return 2
    root = options.root.resolve()
    for flag, path in (("--emit", options.emit), ("--json", options.json)):
        if path is None:
            continue
        target = path.resolve()
        if target == root or root in target.parents:
            print(f"programs assemble: {flag} must be outside --root", file=sys.stderr)
            return 2
    try:
        slot_map = load_slot_map(options.slot_map)
        prefixes = sorted(
            set(slot_map.pool) | set(slot_map.roots) | set(slot_map.report_unread)
        )
        modules = index_modules(root, prefixes)
        assembly = assemble(slot_map, modules)
        comparison = None
        if not options.no_compare:
            current = root / slot_map.program_file
            if current.is_file():
                comparison = compare(slot_map, modules, assembly, current)
    except (OSError, AssembleError) as exc:
        print(f"programs assemble: {exc}", file=sys.stderr)
        return 2
    if options.emit is not None:
        options.emit.write_bytes(assembly.text)
    if options.json is not None:
        payload = dict(assembly.report)
        if comparison is not None:
            payload["comparison"] = comparison
        options.json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    _print_report(assembly.report, comparison)
    return 1 if assembly.refusals else 0
