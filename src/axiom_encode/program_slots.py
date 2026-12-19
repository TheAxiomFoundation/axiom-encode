"""Federal slots of a program: the names a state unit fills by name.

A *slot* is a name that a federal rule on a program's output path reads and
that no federal rule defines. The state fills it by giving a rule exactly that
name, on the entity and period that the federal readers use (the recorded
decision "the state fills the federal slot by name").

The slot list is derived, never hand-written: from the program file, take the
outputs and the federal (``us:``) scope, follow the imports of those modules,
and walk the output path. Each slot carries its readers (rule, module,
citation), the entity and period they read it on, and a type hint taken from
how the readers use it.

Three users:

- ``axiom-encode programs slots`` prints the list (read-only).
- The encoder prompt of a state unit gets the few slots that its source text
  can fill (``slots_for_prompt``).
- A validator check (``find_program_slot_fill_issues``): a state rule that
  takes a slot's name must use the slot's entity and period.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import yaml

from axiom_encode.constants import RULESPEC_ATOMIC_MODULE_ROOTS
from axiom_encode.program_assemble import (
    _SCALAR_ENTITIES,
    AssembleError,
    Module,
    _manifest_hashes,
    _read_module,
    program_scope_targets,
    walk,
)

SLOTS_SCHEMA = "axiom-encode/program-slots/v1"
FEDERAL = "us"
PROGRAMS_DIR = "programs"

#: At most this many slots go into one prompt.
PROMPT_SLOT_LIMIT = 8
#: Words that say little about which slot a text fills.
_WEAK_TOKENS = frozenset(
    {
        "a",
        "allowable",
        "amount",
        "an",
        "and",
        "budgetary",
        "for",
        "household",
        "in",
        "is",
        "month",
        "monthly",
        "na",
        "of",
        "or",
        "snap",
        "the",
        "to",
        "total",
        "unit",
    }
)
_WORD = re.compile(r"[a-z]+")
_JURISDICTION = re.compile(r"us(?:-[a-z]{2})?")


@dataclass(frozen=True)
class Reader:
    rule: str
    module: str
    citation: str | None
    entity: str | None
    period: str | None
    composition: bool = False


@dataclass(frozen=True)
class Slot:
    name: str
    readers: tuple[Reader, ...]
    dtype_hint: str | None
    unit_hint: str | None

    @property
    def entities(self) -> tuple[str, ...]:
        return tuple(
            sorted(
                {str(r.entity) for r in self.readers}
                - {str(e) for e in _SCALAR_ENTITIES}
            )
        )

    @property
    def periods(self) -> tuple[str, ...]:
        return tuple(sorted({str(r.period) for r in self.readers if r.period}))

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "entity": self.entities[0] if len(self.entities) == 1 else None,
            "entities": list(self.entities),
            "period": self.periods[0] if len(self.periods) == 1 else None,
            "periods": list(self.periods),
            "dtype_hint": self.dtype_hint,
            "unit_hint": self.unit_hint,
            "read_only_by_hand_written_composition": all(
                r.composition for r in self.readers
            ),
            "readers": [
                {
                    "rule": r.rule,
                    "module": r.module,
                    "citation": r.citation,
                    "entity": r.entity,
                    "period": r.period,
                    "hand_written_composition": r.composition,
                }
                for r in self.readers
            ],
        }


@dataclass(frozen=True)
class SlotList:
    program: str
    program_file: str
    outputs: tuple[str, ...]
    federal_modules: tuple[str, ...]
    slots: tuple[Slot, ...]
    compositions: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SLOTS_SCHEMA,
            "program": self.program,
            "program_file": self.program_file,
            "outputs": list(self.outputs),
            "federal_modules": list(self.federal_modules),
            "compositions": list(self.compositions),
            "slots": [slot.to_dict() for slot in self.slots],
        }


# --------------------------------------------------------------------------
# Program files and modules
# --------------------------------------------------------------------------


def program_file_for(root: Path, program: str) -> Path:
    """The program file of ``program``: the last ``*.yaml`` in its directory."""

    directory = root / PROGRAMS_DIR / program
    files = sorted(
        path
        for path in directory.glob("*.yaml")
        if path.is_file() and not path.name.endswith(".test.yaml")
    )
    if not files:
        raise AssembleError(f"no program file under {PROGRAMS_DIR}/{program}")
    return files[-1]


def _target_path(root: Path, target: str) -> Path:
    jurisdiction, _, rel = target.partition(":")
    return root / jurisdiction / f"{rel}.yaml"


def load_closure(root: Path, targets: Iterable[str]) -> dict[str, Module]:
    """Read ``targets`` and every module they import, transitively."""

    hashes = _manifest_hashes(root)
    modules: dict[str, Module] = {}
    stack = sorted(set(targets), reverse=True)
    while stack:
        target = stack.pop()
        if target in modules:
            continue
        path = _target_path(root, target)
        if not path.is_file() or path.is_symlink():
            continue
        module = _read_module(root, path, target, hashes)
        modules[target] = module
        stack.extend(sorted(set(module.imports) - set(modules), reverse=True))
    return dict(sorted(modules.items()))


# --------------------------------------------------------------------------
# Type hints from how a reader uses the slot
# --------------------------------------------------------------------------


def _formula_texts(root: Path, module: Module, rule_name: str) -> list[str]:
    data = yaml.safe_load(_target_path(root, module.target).read_text()) or {}
    texts: list[str] = []
    for raw in data.get("rules") or []:
        if isinstance(raw, Mapping) and raw.get("name") == rule_name:
            for version in raw.get("versions") or []:
                if isinstance(version, Mapping) and isinstance(
                    version.get("formula"), str
                ):
                    texts.append(version["formula"])
    return texts


def _member_relation(name: str, formula: str) -> str | None:
    """The relation through which a formula reads ``name`` on its members."""

    word = re.escape(name)
    match = re.search(
        rf"\b(?:count_where|any|all|sum|min|max)\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*,"
        rf"[^)]*\b{word}\b",
        formula,
    ) or re.search(rf"\b([A-Za-z_][A-Za-z0-9_]*)\.{word}\b", formula)
    return match.group(1) if match else None


def _usage_hint(name: str, formula: str) -> str | None:
    word = re.escape(name)
    if re.search(rf"\[[^\]]*\b{word}\b[^\]]*\]", formula):
        return "Count"
    boolean = (
        rf"(?:\b(?:and|or|not|if)\s+{word}\b)|(?:\b{word}\s+(?:and|or)\b)"
        rf"|(?:\b{word}\s*:)"
    )
    arithmetic = (
        rf"(?:[-+*/]\s*{word}\b)|(?:\b{word}\s*[-+*/])"
        rf"|(?:\b(?:max|min|sum)\(\s*[^)]*\b{word}\b)"
        rf"|(?:\b{word}\s*(?:<=|>=|<|>))|(?:(?:<=|>=|<|>)\s*{word}\b)"
    )
    if re.search(arithmetic, formula):
        return "number"
    if re.search(boolean, formula):
        return "Judgment"
    return None


# --------------------------------------------------------------------------
# Derivation
# --------------------------------------------------------------------------


def derive_slots(
    root: Path, program: str, program_file: Path | None = None
) -> SlotList:
    """Derive the federal slots of ``program`` from the checkout at ``root``."""

    path = program_file or program_file_for(root, program)
    spec = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(spec, Mapping):
        raise AssembleError(f"{path}: program file root must be a mapping")
    outputs = tuple(str(item) for item in spec.get("outputs") or [])
    if not outputs:
        raise AssembleError(f"{path}: the program file names no outputs")
    federal = sorted(
        target
        for target in program_scope_targets(program, spec)
        if target.partition(":")[0] == FEDERAL
    )
    modules = load_closure(root, federal)
    # A hand-written composition in the federal scope still defines rules on
    # the path (on main the federal outputs live in one). Its readers are
    # marked, so a slot read only by a composition is visible as such.
    compositions = tuple(t for t, m in modules.items() if m.kind == "composition")
    result = walk(list(outputs), federal, modules, discover=False)
    slots: list[Slot] = []
    for name in sorted(result.slots):
        readers_list: list[Reader] = []
        for key, rule in sorted(result.reached.items()):
            if name not in rule.reads or key == name or rule.module not in modules:
                continue
            relations = {
                relation
                for formula in _formula_texts(root, modules[rule.module], rule.name)
                for relation in [_member_relation(name, formula)]
                if relation
            }
            # Read on the members of a relation: the slot's entity is the
            # member entity, which the reader does not declare.
            entity = (
                f"member of {sorted(relations)[0]}"
                if len(relations) == 1
                else (None if relations else rule.entity)
            )
            readers_list.append(
                Reader(
                    rule=rule.name,
                    module=rule.module,
                    citation=modules[rule.module].citation,
                    entity=entity,
                    period=rule.period,
                    composition=modules[rule.module].kind == "composition",
                )
            )
        readers = tuple(readers_list)
        if not readers:
            continue
        hints: set[str] = set()
        units: set[str] = set()
        for key, rule in sorted(result.reached.items()):
            if name not in rule.reads or rule.module not in modules:
                continue
            for formula in _formula_texts(root, modules[rule.module], rule.name):
                hint = _usage_hint(name, formula)
                if hint == "Count":
                    hints.add("Count")
                elif hint == "number" and rule.dtype == "Money":
                    hints.add("Money")
                    if rule.unit:
                        units.add(str(rule.unit))
                elif hint == "number":
                    hints.add("number")
                elif hint == "Judgment":
                    hints.add("Judgment")
        slots.append(
            Slot(
                name=name,
                readers=readers,
                dtype_hint=(
                    "Count"
                    if "Count" in hints
                    else (next(iter(hints)) if len(hints) == 1 else None)
                ),
                unit_hint=(
                    next(iter(units))
                    if len(units) == 1 and hints == {"Money"}
                    else None
                ),
            )
        )
    try:
        program_file = path.relative_to(root).as_posix()
    except ValueError:
        program_file = path.name
    return SlotList(
        program=program,
        program_file=program_file,
        outputs=outputs,
        federal_modules=tuple(federal),
        slots=tuple(slots),
        compositions=compositions,
    )


@lru_cache(maxsize=16)
def _cached_slots(root: str, program: str, stamp: tuple[int, int]) -> SlotList:
    del stamp
    return derive_slots(Path(root), program)


def cached_slots(root: Path, program: str) -> SlotList:
    path = program_file_for(root, program)
    stat = path.stat()
    return _cached_slots(str(root), program, (stat.st_mtime_ns, stat.st_size))


def programs_for_target(root: Path, target_rel: Path) -> tuple[str, ...]:
    """Programs whose state scope holds a module in the target's directory.

    ``target_rel`` is the module path relative to the checkout root, for
    example ``us-az/policies/des/faa5/shelter/block-5.yaml``. A program
    matches when its program file scopes a module of the same jurisdiction
    whose file sits in the same directory as the target.
    """

    parts = target_rel.parts
    if len(parts) < 3 or parts[0] == FEDERAL:
        return ()
    jurisdiction = parts[0]
    directory = Path(*parts[1:-1]).as_posix()
    found: list[str] = []
    base = root / PROGRAMS_DIR / jurisdiction
    if not base.is_dir():
        return ()
    for program_dir in sorted(p for p in base.iterdir() if p.is_dir()):
        program = f"{jurisdiction}/{program_dir.name}"
        try:
            spec = yaml.safe_load(program_file_for(root, program).read_text()) or {}
        except (AssembleError, OSError, yaml.YAMLError):
            continue
        if not isinstance(spec, Mapping):
            continue
        for target in program_scope_targets(program, spec):
            owner, _, rel = target.partition(":")
            if owner == jurisdiction and Path(rel).parent.as_posix() == directory:
                found.append(program)
                break
    return tuple(found)


# --------------------------------------------------------------------------
# Prompt selection
# --------------------------------------------------------------------------


def _stem(word: str) -> str:
    for suffix in ("ies", "es", "s"):
        if word.endswith(suffix) and len(word) > len(suffix) + 2:
            return word[: -len(suffix)] + ("y" if suffix == "ies" else "")
    return word


def _content_tokens(name: str) -> set[str]:
    return {_stem(token) for token in name.split("_") if token} - _WEAK_TOKENS


def select_slots(
    slots: Sequence[Slot], source_text: str, limit: int = PROMPT_SLOT_LIMIT
) -> list[Slot]:
    """The few slots a source text can fill, best first.

    A slot qualifies when at least two of its content words (the words of its
    name, without words such as ``snap``, ``household`` or ``monthly``) and at
    least half of them occur in the text. Rank: more shared words first, then
    a higher share, then the name. At most ``limit`` slots.
    """

    words = {_stem(word) for word in _WORD.findall(source_text.lower())}
    scored: list[tuple[int, float, str, Slot]] = []
    for slot in slots:
        tokens = _content_tokens(slot.name)
        if not tokens:
            continue
        shared = len(tokens & words)
        share = shared / len(tokens)
        if shared >= 2 and share >= 0.5:
            scored.append((-shared, -share, slot.name, slot))
    return [item[3] for item in sorted(scored)[:limit]]


def checkout_and_target(root: Path, path: Path) -> tuple[Path, Path] | None:
    """The checkout that holds ``programs/`` and ``path`` relative to it.

    ``root`` may be the checkout (``rulespec-us``) or one jurisdiction's
    content root inside it (``rulespec-us/us-az``); ``path`` is absolute or
    relative to ``root``.
    """

    for checkout in (root, root.parent):
        if not (checkout / PROGRAMS_DIR).is_dir():
            continue
        absolute = path if path.is_absolute() else root / path
        try:
            return checkout, absolute.resolve().relative_to(checkout.resolve())
        except (OSError, ValueError):
            pass
        # A candidate outside the checkout (an eval workspace): take the path
        # from its `<jurisdiction>/<atomic root>/...` segments.
        parts = absolute.parts
        for index in range(len(parts) - 2, -1, -1):
            if _JURISDICTION.fullmatch(parts[index]) and parts[index + 1] in (
                RULESPEC_ATOMIC_MODULE_ROOTS
            ):
                return checkout, Path(*parts[index:])
        return None
    return None


def slots_for_prompt(
    root: Path, target_rel: Path, source_text: str
) -> tuple[tuple[str, Slot], ...]:
    """(program, slot) pairs for the prompt of the unit at ``target_rel``.

    ``root`` and ``target_rel`` as in ``checkout_and_target``. Advice only:
    anything unreadable gives no slots.
    """

    located = checkout_and_target(root, target_rel)
    if located is None:
        return ()
    root, target_rel = located
    chosen: list[tuple[str, Slot]] = []
    for program in programs_for_target(root, target_rel):
        slot_list = cached_slots(root, program)
        chosen.extend(
            (program, slot) for slot in select_slots(slot_list.slots, source_text)
        )
    return tuple(chosen[:PROMPT_SLOT_LIMIT])


# --------------------------------------------------------------------------
# Validator: a rule that takes a slot's name uses its entity and period
# --------------------------------------------------------------------------


def find_program_slot_fill_issues(
    content: str, rules_file: Path, policy_repo_path: Path | None
) -> list[str]:
    """Refuse a state rule named as a federal slot on another entity or period."""

    if policy_repo_path is None:
        return []
    located = checkout_and_target(Path(policy_repo_path), rules_file)
    if located is None:
        return []
    root, target_rel = located
    try:
        payload = yaml.safe_load(content) or {}
    except yaml.YAMLError:
        return []
    if not isinstance(payload, Mapping):
        return []
    rules = [
        raw
        for raw in payload.get("rules") or []
        if isinstance(raw, Mapping)
        and isinstance(raw.get("name"), str)
        and str(raw.get("kind") or "derived") == "derived"
    ]
    if not rules:
        return []
    issues: list[str] = []
    for program in programs_for_target(root, target_rel):
        try:
            slot_list = cached_slots(root, program)
        except (AssembleError, OSError, yaml.YAMLError):
            continue
        by_name = {slot.name: slot for slot in slot_list.slots}
        for raw in rules:
            slot = by_name.get(raw["name"])
            if slot is None:
                continue
            entity, period = raw.get("entity"), raw.get("period")
            wrong = []
            if (
                len(slot.entities) == 1
                and not slot.entities[0].startswith("member of ")
                and entity != slot.entities[0]
            ):
                wrong.append(f"entity {entity} (slot: {slot.entities[0]})")
            if len(slot.periods) == 1 and period != slot.periods[0]:
                wrong.append(f"period {period} (slot: {slot.periods[0]})")
            if not wrong:
                continue
            reader = slot.readers[0]
            issues.append(
                "Federal slot fill mismatch: "
                f"rule `{raw['name']}` takes the name of federal slot "
                f"`{slot.name}` of program `{program}`, which `{reader.rule}` "
                f"({reader.citation or reader.module}) reads; it declares "
                + " and ".join(wrong)
                + ". Fill the slot on the slot's entity and period, or give the "
                "rule a name that is not a slot name."
            )
    return issues


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------


def run_slots(argv: Iterable[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="axiom-encode programs slots",
        description="List the federal slots of a program (read-only).",
    )
    parser.add_argument("--root", type=Path, required=True, help="RuleSpec checkout")
    parser.add_argument("--program", required=True, help="for example us-az/snap")
    parser.add_argument("--program-file", type=Path)
    parser.add_argument("--json", type=Path, help="write the list as JSON")
    options = parser.parse_args(list(argv))
    root = options.root.resolve()
    if options.json is not None:
        target = options.json.resolve()
        if target == root or root in target.parents:
            print("programs slots: --json must be outside --root", file=sys.stderr)
            return 2
    try:
        slot_list = derive_slots(root, options.program, options.program_file)
    except (OSError, AssembleError, yaml.YAMLError) as exc:
        print(f"programs slots: {exc}", file=sys.stderr)
        return 2
    payload = slot_list.to_dict()
    if options.json is not None:
        options.json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(
        f"program {slot_list.program}: {len(slot_list.slots)} slots read by "
        f"{len(slot_list.federal_modules)} federal scope modules"
    )
    for slot in payload["slots"]:
        where = slot["entity"] or "/".join(slot["entities"]) or "-"
        period = slot["period"] or "/".join(slot["periods"]) or "-"
        kind = slot["dtype_hint"] or "?"
        reader = slot["readers"][0]
        print(
            f"  {slot['name']}  {where} {period} {kind}"
            f"{' ' + slot['unit_hint'] if slot['unit_hint'] else ''}"
            f"  <- {reader['rule']} ({reader['citation'] or reader['module']})"
        )
    return 0
