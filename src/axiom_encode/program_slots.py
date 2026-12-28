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
import hashlib
import json
import logging
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import yaml

from axiom_encode.checks import ValidationIssue, declare_check
from axiom_encode.constants import RULESPEC_ATOMIC_MODULE_ROOTS
from axiom_encode.program_assemble import (
    _SCALAR_ENTITIES,
    AssembleError,
    Module,
    _manifest_hashes,
    _read_module,
    program_scope_targets,
    program_transformations,
    walk,
)

LOGGER = logging.getLogger(__name__)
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
#: Cached slot lists, at most this many.
_CACHE_LIMIT = 32

CHECK_SLOT_FILL_MISMATCH = declare_check(
    "program:slot/fill-mismatch",
    title="A state rule takes a federal slot's name on another entity or period",
    requires=(
        "A derived rule of a state module in a directory that a program file "
        "scopes, whose name is a federal slot of that program (a name that a "
        "federal rule on the program's output path reads and no federal rule "
        "defines), is declared on the slot's entity and period."
    ),
    why=(
        "The state fills a federal slot by name. A rule with the slot's name "
        "on another entity or period does not fill it: the federal reader "
        "gets no value, or a value from the wrong record."
    ),
    fix=(
        "If the source text states the slot's value for the whole entity and "
        "period, declare the rule on them. If it states a part of the slot or "
        "a value per person, per payment or per day, give the rule a name "
        "that is not a slot name."
    ),
    cause="encoder_output",
    gate="ci",
    site="axiom_encode/program_slots.py:find_program_slot_fill_issues",
)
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
    #: Every module read for the derivation (federal scope and imports).
    modules: tuple[str, ...] = field(default=(), compare=False)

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


def load_closure(
    root: Path, targets: Iterable[str], attempted: set[str] | None = None
) -> dict[str, Module]:
    """Read ``targets`` and every module they import, transitively.

    ``attempted`` collects every target looked up, also a missing one.
    """

    hashes = _manifest_hashes(root)
    modules: dict[str, Module] = {}
    stack = sorted(set(targets), reverse=True)
    while stack:
        target = stack.pop()
        if target in modules:
            continue
        if attempted is not None:
            attempted.add(target)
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


#: Relation aggregates: ``count_where(rel, pred)``, ``sum_where(rel, field,
#: pred)``. Their later arguments are evaluated on the members of ``rel``.
_RELATION_AGGREGATES = re.compile(r"\b(count_where|sum_where)\(")
_IDENTIFIER = re.compile(r"\s*([A-Za-z_][A-Za-z0-9_]*)\s*,")


def _call_arguments(formula: str, start: int) -> str:
    """The text between the parenthesis at ``start - 1`` and its partner."""

    depth = 1
    for index in range(start, len(formula)):
        if formula[index] == "(":
            depth += 1
        elif formula[index] == ")":
            depth -= 1
            if depth == 0:
                return formula[start:index]
    return formula[start:]


def _member_relations(name: str, formula: str) -> set[str]:
    """The relations through which a formula reads ``name`` on their members.

    A read is on members inside the later arguments of ``count_where`` or
    ``sum_where`` (the first argument is the relation), or as ``rel.name``.
    """

    word = re.compile(rf"\b{re.escape(name)}\b")
    found: set[str] = set()
    for call in _RELATION_AGGREGATES.finditer(formula):
        arguments = _call_arguments(formula, call.end())
        relation = _IDENTIFIER.match(arguments)
        if relation and word.search(arguments[relation.end() :]):
            found.add(relation.group(1))
    found.update(
        re.findall(rf"\b([A-Za-z_][A-Za-z0-9_]*)\.{re.escape(name)}\b", formula)
    )
    return found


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
    root: Path,
    program: str,
    program_file: Path | None = None,
    attempted: set[str] | None = None,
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
    modules = load_closure(root, federal, attempted)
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
                for relation in _member_relations(name, formula)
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
        modules=tuple(modules),
    )


@dataclass(frozen=True)
class ProgramSlots:
    """A program's slot list and the names its state scope already defines."""

    slot_list: SlotList
    #: Rule name -> its definers outside the federal scope (state scope
    #: modules, ``program:<program>``); empty unless asked for with
    #: ``with_state``.
    state_defined: Mapping[str, frozenset[str]]
    #: (path relative to the checkout, sha256 or None when missing) of every
    #: file looked up.
    files: tuple[tuple[str, str | None], ...]


_CACHE: dict[tuple[str, str, bool], ProgramSlots] = {}


def _sha256(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _state_defined_names(
    root: Path, program: str, spec: Mapping[str, Any], attempted: set[str]
) -> dict[str, frozenset[str]]:
    """Rule names that the program defines outside the federal scope.

    A name maps to its definers: the state scope modules, and
    ``program:<program>`` for a transformation of the program file. A
    hand-written transformation counts: while it is in the served program
    file, a second rule of its name breaks the program's compile. A generated
    program file has no transformations, so these slots open by themselves
    once it replaces the hand-written one.
    """

    defined: dict[str, set[str]] = {}
    for rule in program_transformations(program, spec):
        defined.setdefault(rule.name, set()).add(f"program:{program}")
    for target in sorted(program_scope_targets(program, spec)):
        if target.partition(":")[0] == FEDERAL:
            continue
        attempted.add(target)
        try:
            data = yaml.safe_load(_target_path(root, target).read_text()) or {}
        except (OSError, yaml.YAMLError, UnicodeDecodeError):
            continue
        rules = data.get("rules") if isinstance(data, Mapping) else None
        for raw in rules if isinstance(rules, list) else []:
            if isinstance(raw, Mapping) and isinstance(raw.get("name"), str):
                defined.setdefault(raw["name"], set()).add(target)
    return {name: frozenset(owners) for name, owners in defined.items()}


def program_slots(root: Path, program: str, *, with_state: bool = True) -> ProgramSlots:
    """The slots of ``program``, cached on the content of every file looked up.

    The key is the program file's bytes. A cached entry is used only while
    every file it looked up (the program file, the federal closure, and with
    ``with_state`` the state scope modules; missing files included) has the
    same bytes, or is still missing, under ``root``. A new checkout or overlay
    with equal content hits; an edit or a new file misses. The validator asks
    without ``with_state``, so a candidate that replaces a state module does
    not invalidate its entry.
    """

    path = program_file_for(root, program)
    raw = path.read_bytes()
    key = (program, hashlib.sha256(raw).hexdigest(), with_state)
    cached = _CACHE.get(key)
    if cached is not None and all(
        _sha256(root / rel) == digest for rel, digest in cached.files
    ):
        return cached
    spec = yaml.safe_load(raw.decode("utf-8")) or {}
    if not isinstance(spec, Mapping):
        raise AssembleError(f"{path}: program file root must be a mapping")
    attempted: set[str] = set()
    slot_list = derive_slots(root, program, path, attempted)
    state_defined = (
        _state_defined_names(root, program, spec, attempted) if with_state else {}
    )
    read = [path] + [_target_path(root, target) for target in attempted]
    files = tuple(sorted({(p.relative_to(root).as_posix(), _sha256(p)) for p in read}))
    entry = ProgramSlots(slot_list, state_defined, files)
    _CACHE.pop(key, None)
    _CACHE[key] = entry
    while len(_CACHE) > _CACHE_LIMIT:
        _CACHE.pop(next(iter(_CACHE)))
    return entry


def cached_slots(root: Path, program: str) -> SlotList:
    return program_slots(root, program, with_state=False).slot_list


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
        # One broken program file must not stop the others.
        try:
            spec = yaml.safe_load(program_file_for(root, program).read_text()) or {}
            targets = (
                program_scope_targets(program, spec)
                if isinstance(spec, Mapping)
                else ()
            )
        except Exception:  # noqa: BLE001 - a broken program file scopes nothing
            continue
        for target in targets:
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
        if not path.is_absolute() and not absolute.exists():
            # A path relative to the checkout, given with a content root.
            if (checkout / path).exists() or (
                checkout != root and path.parts[:1] == (root.name,)
            ):
                absolute = checkout / path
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
    target = _module_target(target_rel)
    entries: list[tuple[str, ProgramSlots]] = []
    for program in programs_for_target(root, target_rel):
        try:
            entries.append((program, program_slots(root, program)))
        except Exception:  # noqa: BLE001 - advice only
            continue
    # A name that another state scope module or a program file of any
    # matching program already defines is filled; a second rule of that name
    # would clash in that program.
    taken = {
        name
        for _, entry in entries
        for name, owners in entry.state_defined.items()
        if not owners <= {target}
    }
    chosen: list[tuple[str, Slot]] = []
    seen: set[str] = set()
    for program, entry in entries:
        open_slots = [
            slot
            for slot in entry.slot_list.slots
            if slot.name not in taken and slot.name not in seen
        ]
        for slot in select_slots(open_slots, source_text):
            seen.add(slot.name)
            chosen.append((program, slot))
    return tuple(chosen[:PROMPT_SLOT_LIMIT])


def _module_target(target_rel: Path) -> str:
    parts = target_rel.with_suffix("").parts
    return f"{parts[0]}:{Path(*parts[1:]).as_posix()}" if len(parts) > 1 else ""


# --------------------------------------------------------------------------
# Validator: a rule that takes a slot's name uses its entity and period
# --------------------------------------------------------------------------


def find_program_slot_fill_issues(
    content: str, rules_file: Path, policy_repo_path: Path | None
) -> list[ValidationIssue]:
    """Refuse a state rule named as a federal slot on another entity or period.

    The check fails open: a checkout, program file or federal module it cannot
    read gives no issue (program assembly reports those).
    """

    try:
        return _slot_fill_issues(content, rules_file, policy_repo_path)
    except Exception:  # noqa: BLE001 - never crash validation
        LOGGER.warning("federal slot check skipped for %s", rules_file, exc_info=True)
        return []


def _slot_fill_issues(
    content: str, rules_file: Path, policy_repo_path: Path | None
) -> list[ValidationIssue]:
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
    issues: list[ValidationIssue] = []
    for program in programs_for_target(root, target_rel):
        try:
            slot_list = program_slots(root, program, with_state=False).slot_list
        except Exception:  # noqa: BLE001 - an unreadable program is skipped
            LOGGER.warning("federal slots of %s not derived", program, exc_info=True)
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
                ValidationIssue(
                    "Federal slot fill mismatch: "
                    f"rule `{raw['name']}` takes the name of federal slot "
                    f"`{slot.name}` of program `{program}`, which `{reader.rule}` "
                    f"({reader.citation or reader.module}) reads; it declares "
                    + " and ".join(wrong)
                    + ". Fill the slot on the slot's entity and period, or give "
                    "the rule a name that is not a slot name.",
                    check=CHECK_SLOT_FILL_MISMATCH,
                )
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
