"""The names that other modules read from a module that a re-encode replaces.

When the encoder re-encodes a module that is already on the base tree and that
other modules or programs read (a replacement), the new module must keep those
names. Otherwise every reader breaks: a State module that imports
``snap_standard_deduction`` from the federal FY 2026 COLA table cannot compile
when the new table calls it ``standard_deduction_contiguous_states_and_dc``.

This module does two deterministic things, with no model call:

1. :func:`build_importer_interface` computes the *importer interface* of the
   existing target from the base tree: each rule name of the module that a
   reader uses, with its interface (kind, entity, dtype, period, unit,
   ``indexed_by`` and the other interface keys that
   :mod:`axiom_encode.replacement_check` compares), and who reads it; and the
   module inputs that a reader fills by name (a State rule or a program
   transformation that defines the input's name). A reader is any module
   that executes together with the target: a member of the import closure of
   a module that loads the target (so importers, modules that reach it
   through other modules, and siblings that a composition module imports
   next to it), or a member of a program whose composed scope holds it; and
   every program spec that reads a target name. A module that the scan
   cannot decode makes the interface unavailable (it fails closed): a missed
   reader is the serious error, an extra reader only keeps a name.
   :func:`render_importer_interface_text` writes it as the workspace file
   ``importer-interface.txt`` that the encoder reads.
2. :func:`find_importer_interface_issues` checks a candidate against it. Each
   read name must exist in the candidate with the same interface, and each
   filled input must still be used in a rule body, unless a reviewed removal record (an
   ``axiom-encode/replacement-behavior-change/v1`` record from the harness,
   never from the candidate) declares the removal or the interface change.

A name that the unit's source text does not state cannot be kept by inventing
a rule. The right outcome is a refusal that lists the readers to fix, which is
what a missing name gives.

The mode constant :data:`IMPORTER_INTERFACE_MODE` (``off``, ``report`` or
``refuse``) is read at call time. In ``report`` (the default) the findings are
recorded only in the CI result's ``details["importer_interface_report"]`` and
the eval metric of the same name; they change no verdict. The context file is
written whenever the mode is not ``off``.
"""

from __future__ import annotations

import hashlib
import json
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Mapping

import yaml

from axiom_encode.checks import IssueSubject, ValidationIssue, declare_check
from axiom_encode.replacement_check import (
    RECORD_SCHEMA,
    ReplacementCheckError,
    _anchor,
    _check_program_shape,
    _formula_identifiers,
    _import_targets,
    _interface,
    _load_yaml,
    _module_inputs,
    _module_rules,
    _program_defined_names,
    _program_read_names,
    _program_scope_paths,
    _rulespec_files,
    _Tree,
    _UniqueKeyLoader,
)

SCHEMA: Final = "axiom-encode/importer-interface/v1"
CONTEXT_FILE_NAME: Final = "importer-interface.txt"

MODE_OFF: Final = "off"
MODE_REPORT: Final = "report"
MODE_REFUSE: Final = "refuse"
MODES: Final = (MODE_OFF, MODE_REPORT, MODE_REFUSE)
# Report only until a batch of replacement encodes has been measured with it.
IMPORTER_INTERFACE_MODE: Final[str] = MODE_REPORT

# Bounds for the report and the context file.
MAX_REPORT_RECORDS: Final = 200
MAX_READERS_SHOWN: Final = 12
# Interface keys shown in the context file, in this order; any other
# interface key of a rule is shown after them as ``key=<json>``.
_SHOWN_KEYS: Final = ("kind", "entity", "dtype", "period", "unit", "indexed_by")

CHECK_NAME_REMOVED = declare_check(
    "importer-interface/name-removed",
    title="Replacement drops a name that other modules read",
    requires=(
        "When a re-encode replaces a module that is on the base tree, every rule "
        "name of the old module that another module, a program spec or a "
        "co-scoped module reads is defined by the candidate, or a reviewed "
        "removal record supplied by the harness declares its removal."
    ),
    why=(
        "Readers bind by name. A renamed or dropped name breaks every reader: "
        "the importing module no longer compiles, or a program output reads "
        "nothing."
    ),
    fix=(
        "Keep the listed name with the interface shown in importer-interface.txt "
        "when the source text states it. When the source text does not state "
        "it, do not invent a rule for it: leave it out. The replacement then "
        "needs a reviewed removal record and a fix of each listed reader in the "
        "same change."
    ),
    cause="encoder_output",
    gate="ci",
    site="axiom_encode/harness/importer_interface.py:find_importer_interface_issues",
)
CHECK_NAME_CHANGED = declare_check(
    "importer-interface/name-changed",
    title="Replacement changes the interface of a name that other modules read",
    requires=(
        "A rule name that readers use keeps its kind, entity, dtype, period, "
        "unit, indexed_by and other interface keys (as replacement_check "
        "compares them), or a reviewed record declares the interface change."
    ),
    why=(
        "A reader that expects a Household Money amount per month cannot read "
        "a Person rate per year under the same name."
    ),
    fix=(
        "Restore the interface listed in importer-interface.txt for this name. "
        "If the source text requires another interface, the change needs a "
        "reviewed record and a fix of each listed reader."
    ),
    cause="encoder_output",
    gate="ci",
    site="axiom_encode/harness/importer_interface.py:find_importer_interface_issues",
)
CHECK_BINDING_DROPPED = declare_check(
    "importer-interface/binding-dropped",
    title="Replacement no longer reads a name that a reader fills",
    requires=(
        "A name that the old module reads and that a reader or a program "
        "defines (a State rule that fills a federal input by name) is still "
        "read by the candidate."
    ),
    why=(
        "The reader's rule silently stops having any effect when the federal "
        "module no longer reads the name it fills."
    ),
    fix=(
        "Read the listed name again (as an input of this module) where the "
        "source text uses it."
    ),
    cause="encoder_output",
    gate="ci",
    site="axiom_encode/harness/importer_interface.py:find_importer_interface_issues",
)
CHECK_UNAVAILABLE = declare_check(
    "importer-interface/unavailable",
    title="The importer interface of the replaced module could not be computed",
    requires=(
        "The base tree can be scanned for the readers of the replaced module: "
        "every module, import entry and program spec parses."
    ),
    why=(
        "Without the reader list the check cannot tell which names must stay; "
        "it fails closed when it refuses."
    ),
    fix=(
        "Fix the base-tree file that the message names, or run the replacement "
        "against a base tree that parses."
    ),
    cause="infra",
    gate="ci",
    site="axiom_encode/harness/importer_interface.py:find_importer_interface_issues",
)


def importer_interface_mode() -> str:
    """The current mode; a value outside :data:`MODES` raises."""

    mode = IMPORTER_INTERFACE_MODE
    if not isinstance(mode, str) or mode not in MODES:
        raise ValueError(
            f"IMPORTER_INTERFACE_MODE must be one of {MODES}, not {mode!r}"
        )
    return mode


@dataclass(frozen=True)
class ImportedName:
    """One rule name of the replaced module that a reader uses."""

    name: str
    # Canonical JSON of ``replacement_check._interface(rule)``.
    interface: str
    readers: tuple[str, ...]


@dataclass(frozen=True)
class BoundName:
    """A name the replaced module reads and a reader defines (fills)."""

    name: str
    binders: tuple[str, ...]


@dataclass(frozen=True)
class ImporterInterface:
    """The names that readers on the base tree use from one module."""

    target: str
    path: str
    sha256: str | None
    names: tuple[ImportedName, ...] = ()
    bound: tuple[BoundName, ...] = ()
    readers: tuple[str, ...] = ()
    unavailable: str | None = None

    @property
    def empty(self) -> bool:
        return not self.names and not self.bound and self.unavailable is None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "target": self.target,
            "path": self.path,
            "sha256": self.sha256,
            "names": [
                {
                    "name": item.name,
                    "interface": json.loads(item.interface),
                    "readers": list(item.readers),
                }
                for item in self.names
            ],
            "bound": [
                {"name": item.name, "binders": list(item.binders)}
                for item in self.bound
            ],
            "readers": list(self.readers),
            "unavailable": self.unavailable,
        }


@dataclass
class _Scan:
    imports: dict[str, set[tuple[str, str, str | None]]] = field(default_factory=dict)
    rules: dict[str, dict[str, dict[str, Any]]] = field(default_factory=dict)
    # Modules the scan cannot read: {path: reason}. Any entry makes the
    # interface unavailable: without a module's decoded imports the scan
    # cannot decide whether it executes together with the target.
    unreadable: dict[str, str] = field(default_factory=dict)


def _scan_modules(repo: Path) -> _Scan:
    """Decode every module of the tree; never decide anything from raw text."""

    scan = _Scan()
    for file in _rulespec_files(repo):
        relative = file.relative_to(repo).as_posix()
        try:
            payload = _load_yaml(file, "module")
            if not isinstance(payload, dict):
                raise ReplacementCheckError(f"module is not a mapping: {relative}")
            jurisdiction = relative.split("/", 1)[0]
            imports = set(_import_targets(payload, jurisdiction, relative))
            rules = (
                _module_rules(payload, relative)
                if payload.get("rules") is not None
                else {}
            )
        except ReplacementCheckError as exc:
            scan.unreadable[relative] = str(exc)
            continue
        scan.imports[relative] = imports
        scan.rules[relative] = rules
    return scan


class _Graph:
    """Import edges between the modules of the tree, by repo path."""

    def __init__(self, scan: _Scan) -> None:
        by_id = {_anchor(path): path for path in scan.imports}
        self.edges: dict[str, set[str]] = {
            path: {
                by_id[(owner, module)]
                for owner, module, _name in targets
                if (owner, module) in by_id
            }
            for path, targets in scan.imports.items()
        }
        self.reverse: dict[str, set[str]] = {}
        for path, targets in self.edges.items():
            for imported in targets:
                self.reverse.setdefault(imported, set()).add(path)
        self._forward: dict[str, frozenset[str]] = {}

    def forward(self, path: str) -> frozenset[str]:
        """``path`` and every module its import closure loads."""

        if path not in self._forward:
            seen = {path}
            stack = [path]
            while stack:
                for imported in self.edges.get(stack.pop(), ()):
                    if imported not in seen:
                        seen.add(imported)
                        stack.append(imported)
            self._forward[path] = frozenset(seen)
        return self._forward[path]

    def reaching(self, path: str) -> set[str]:
        """``path`` and every module whose import closure loads it."""

        seen = {path}
        queue = deque([path])
        while queue:
            for importer in self.reverse.get(queue.popleft(), ()):
                if importer not in seen:
                    seen.add(importer)
                    queue.append(importer)
        return seen


def build_importer_interface(repo: Path, old_path: str) -> ImporterInterface:
    """Compute the importer interface of ``old_path`` in the tree at ``repo``.

    ``repo`` is the root of a RuleSpec checkout (it holds the jurisdiction
    directories and ``programs``). Any file the scan cannot read gives an
    interface with ``unavailable`` set, never an exception.
    """

    try:
        old_jurisdiction, old_module = _anchor(old_path)
        target = f"{old_jurisdiction}:{old_module}"
    except ReplacementCheckError as exc:
        return ImporterInterface(
            target=old_path, path=old_path, sha256=None, unavailable=str(exc)
        )
    root = Path(repo).resolve()
    try:
        return _build(root, old_path, target)
    except (ReplacementCheckError, OSError) as exc:
        # Report repo-relative paths only: no checkout location in records.
        reason = str(exc).replace(f"{root}/", "").replace(str(root), "<repo>")
        return ImporterInterface(
            target=target, path=old_path, sha256=None, unavailable=reason[:400]
        )
    except Exception as exc:  # noqa: BLE001 - a scan failure is data, not a crash
        return ImporterInterface(
            target=target,
            path=old_path,
            sha256=None,
            unavailable=f"scan failed ({type(exc).__name__})",
        )


def _build(repo: Path, old_path: str, target: str) -> ImporterInterface:
    """Readers are the modules that execute together with the target.

    The engine merges a module's whole import closure, and the composer
    merges every scoped module of a program with its closure. So every
    module in such a merged set that also holds the target (an execution
    group) can read the target's names: the importers, the modules that
    reach it through other modules, the siblings that a composition module
    imports next to it, and every module a program composes with it. A
    module that references a target name and does not define that name as
    a rule of its own is a reader; a declared input of the same name does
    not hide the export, because the engine binds imports before inputs.
    Too many readers only keep a name; too few let a reader break.
    """

    tree = _Tree(repo)
    old_file = tree.file(old_path)
    if old_file is None:
        return ImporterInterface(target=target, path=old_path, sha256=None)
    raw = old_file.read_bytes()
    old_payload = _load_yaml(old_file, "replaced module")
    old_rules = _module_rules(old_payload, old_path)
    old_names = set(old_rules)
    old_inputs = set(_module_inputs(old_payload, old_path))
    old_free = _formula_identifiers(old_rules) - old_names
    old_id = _anchor(old_path)

    scan = _scan_modules(repo)
    if scan.unreadable:
        listed = "; ".join(
            f"{path}: {reason}" for path, reason in sorted(scan.unreadable.items())[:3]
        )
        raise ReplacementCheckError(
            f"{len(scan.unreadable)} module(s) of the tree cannot be read, so the "
            f"readers of the replaced module cannot be decided: {listed}"
        )
    graph = _Graph(scan)
    reaching = graph.reaching(old_path)

    # Execution groups that hold the target: {root (module or program): members}.
    groups: dict[str, frozenset[str]] = {
        path: graph.forward(path) for path in sorted(reaching)
    }
    program_reads: dict[str, set[str]] = {}
    program_binds: dict[str, set[str]] = {}
    programs_root = repo / "programs"
    program_files = (
        sorted(programs_root.rglob("*.yaml")) if programs_root.is_dir() else []
    )
    for spec in program_files:
        relative = spec.relative_to(repo).as_posix()
        program = _load_yaml(spec, "program spec")
        if not isinstance(program, dict):
            raise ReplacementCheckError(f"program spec is not a mapping: {relative}")
        _check_program_shape(program, relative)
        scope = _program_scope_paths(program, spec, repo)
        for member in scope:
            if member not in scan.rules:
                raise ReplacementCheckError(
                    f"{relative} scopes {member}, which is not a module of the tree"
                )
        members: set[str] = set()
        for member in scope:
            members |= graph.forward(member)
        if old_path not in members:
            continue
        groups[relative] = frozenset(members)
        program_reads[relative] = _program_read_names(program) & old_names
        program_binds[relative] = _program_defined_names(program) & old_free

    readers: dict[str, set[str]] = {}
    binders: dict[str, set[str]] = {}
    direct = {
        path
        for path, targets in scan.imports.items()
        if any((owner, module) == old_id for owner, module, _name in targets)
    }
    # Each member is labelled by how it executes with the target: a direct
    # importer, through its own imports, or in the first group (modules
    # before programs) that merges it with the target.
    member_root: dict[str, str] = {}
    for group_root, members in sorted(
        groups.items(), key=lambda item: (item[0] in program_reads, item[0])
    ):
        for member in sorted(members):
            if member != old_path:
                member_root.setdefault(member, group_root)
    for member, group_root in sorted(member_root.items()):
        if member in direct:
            label = member
        elif member in reaching:
            label = f"{member} (imports the target through other modules)"
        else:
            label = f"{member} (runs with the target in {group_root})"
        rules = scan.rules[member]
        read = (_formula_identifiers(rules) - set(rules)) & old_names
        read |= {
            name
            for owner, module, name in scan.imports[member]
            if (owner, module) == old_id and name in old_names
        }
        for name in read:
            readers.setdefault(name, set()).add(label)
        for name in set(rules) & old_inputs:
            binders.setdefault(name, set()).add(label)
    for program, names in program_reads.items():
        for name in names:
            readers.setdefault(name, set()).add(program)
    for program, names in program_binds.items():
        for name in names:
            binders.setdefault(name, set()).add(program)

    names = tuple(
        ImportedName(
            name=name,
            interface=json.dumps(_interface(old_rules[name]), sort_keys=True),
            readers=tuple(sorted(readers[name])),
        )
        for name in sorted(readers)
    )
    bound = tuple(
        BoundName(name=name, binders=tuple(sorted(binders[name])))
        for name in sorted(binders)
    )
    return ImporterInterface(
        target=target,
        path=old_path,
        sha256=hashlib.sha256(raw).hexdigest(),
        names=names,
        bound=bound,
        readers=tuple(sorted(member_root)),
    )


def _shown(readers: tuple[str, ...]) -> str:
    shown = ", ".join(readers[:MAX_READERS_SHOWN])
    if len(readers) > MAX_READERS_SHOWN:
        shown += f", and {len(readers) - MAX_READERS_SHOWN} more"
    return shown


def _interface_text(interface: str) -> str:
    data = json.loads(interface)
    parts = []
    for key in _SHOWN_KEYS:
        if key in data:
            value = data[key]
            text = ",".join(map(str, value)) if isinstance(value, list) else value
            parts.append(f"{key}={text}")
    for key in sorted(set(data) - set(_SHOWN_KEYS)):
        parts.append(f"{key}={json.dumps(data[key], sort_keys=True)}")
    return "; ".join(parts)


def render_importer_interface_text(interface: ImporterInterface) -> str:
    """The workspace file ``importer-interface.txt``; empty when nothing is read."""

    if interface.unavailable is not None or (
        not interface.names and not interface.bound
    ):
        return ""
    lines = [
        f"Importer interface of `{interface.target}` on the base tree "
        f"(schema {SCHEMA}, module sha256 {interface.sha256}).",
        "Other modules and programs read these names from this module. Keep each "
        "name with the same interface. Do not invent a rule that the source text "
        "does not state to keep a name; leave it out, and the harness lists the "
        "readers to fix.",
        "",
        "Names read by other modules:",
    ]
    for item in interface.names:
        lines.append(
            f"- `{item.name}` ({_interface_text(item.interface)}); "
            f"read by {len(item.readers)}: {_shown(item.readers)}"
        )
    if interface.bound:
        lines.append("")
        lines.append(
            "Names this module reads that a reader fills by name (keep reading them):"
        )
        for item in interface.bound:
            lines.append(
                f"- `{item.name}`; filled by {len(item.binders)}: {_shown(item.binders)}"
            )
    return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class RemovalRecord:
    """Reviewed removals and interface changes for one replaced module."""

    removed: frozenset[str] = frozenset()
    interface_changes: frozenset[str] = frozenset()


def load_removal_record(record: Mapping[str, Any], old_path: str) -> RemovalRecord:
    """Read the removal part of a ``replacement-behavior-change/v1`` record.

    The record comes from the harness (a reviewed file), never from the
    candidate. A record for another module, or with an entry without a name
    or a reason, raises :class:`ValueError`.
    """

    if not isinstance(record, Mapping) or record.get("schema") != RECORD_SCHEMA:
        raise ValueError(f"removal record schema must be {RECORD_SCHEMA}")
    if record.get("replaced") != old_path:
        raise ValueError(
            f"removal record names {record.get('replaced')!r}, not {old_path}"
        )

    def names(key: str) -> frozenset[str]:
        found: set[str] = set()
        for item in record.get(key) or []:
            if (
                not isinstance(item, Mapping)
                or not isinstance(item.get("name"), str)
                or not isinstance(item.get("reason"), str)
                or not item["reason"].strip()
            ):
                raise ValueError(f"each {key} entry needs a name and a reason")
            found.add(item["name"])
        return frozenset(found)

    return RemovalRecord(
        removed=names("removed_exports"),
        interface_changes=names("interface_changes"),
    )


def _candidate(content: str) -> tuple[dict[str, dict[str, Any]], set[str]] | None:
    try:
        payload = yaml.load(content, Loader=_UniqueKeyLoader)  # noqa: S506
        rules = _module_rules(payload, "candidate")
        inputs = set(_module_inputs(payload, "candidate"))
    except (yaml.YAMLError, ReplacementCheckError, ValueError, TypeError):
        return None
    return rules, inputs


def find_importer_interface_issues(
    content: str,
    interface: ImporterInterface | None,
    *,
    record: RemovalRecord | None = None,
) -> list[ValidationIssue]:
    """Typed findings for a candidate that replaces ``interface.path``.

    A candidate that does not parse gives no finding here; the other checks
    refuse it.
    """

    if interface is None or interface.empty:
        return []
    subject_module = interface.path
    if interface.unavailable is not None:
        return [
            ValidationIssue(
                "[importer-interface] The readers of the replaced module "
                f"`{interface.target}` could not be computed: "
                f"{interface.unavailable}",
                check=CHECK_UNAVAILABLE,
                subject=IssueSubject(module=subject_module),
                found=interface.unavailable,
            )
        ]
    parsed = _candidate(content)
    if parsed is None:
        return []
    rules, _inputs = parsed
    record = record or RemovalRecord()
    issues: list[ValidationIssue] = []
    for item in interface.names:
        readers = _shown(item.readers)
        rule = rules.get(item.name)
        if rule is None:
            if item.name in record.removed:
                continue
            issues.append(
                ValidationIssue(
                    f"[importer-interface] `{interface.target}#{item.name}` is read "
                    f"by {len(item.readers)} reader(s) ({readers}) and the "
                    "candidate does not define it. Keep the name when the source "
                    "text states it; do not invent it when the text does not. A "
                    "removal needs a reviewed record and a fix of each reader.",
                    check=CHECK_NAME_REMOVED,
                    subject=IssueSubject(module=subject_module, rule=item.name),
                    expected=_interface_text(item.interface),
                    found="absent",
                )
            )
            continue
        actual = json.dumps(_interface(rule), sort_keys=True)
        if actual == item.interface or item.name in record.interface_changes:
            continue
        before, after = json.loads(item.interface), json.loads(actual)
        fields = sorted(
            key for key in set(before) | set(after) if before.get(key) != after.get(key)
        )
        issues.append(
            ValidationIssue(
                f"[importer-interface] `{interface.target}#{item.name}` changed "
                f"{', '.join(fields)} and is read by {len(item.readers)} "
                f"reader(s) ({readers}). Keep its interface: "
                f"{_interface_text(item.interface)}.",
                check=CHECK_NAME_CHANGED,
                subject=IssueSubject(module=subject_module, rule=item.name),
                expected=_interface_text(item.interface),
                found=_interface_text(actual),
            )
        )
    # Consumed in a formula, condition or other rule body; a declaration
    # alone does not keep the filled value in effect.
    read_names = _formula_identifiers(rules)
    for item in interface.bound:
        if item.name in read_names or item.name in record.removed:
            continue
        issues.append(
            ValidationIssue(
                f"[importer-interface] `{item.name}` is filled by "
                f"{len(item.binders)} reader(s) ({_shown(item.binders)}) and the "
                "candidate no longer uses it in any rule (a declaration alone does not count).",
                check=CHECK_BINDING_DROPPED,
                subject=IssueSubject(module=subject_module, rule=item.name),
                expected="read",
                found="not read",
            )
        )
    return issues


def _record(issue: ValidationIssue) -> dict[str, Any]:
    return {
        "check": issue.check,
        "rule": issue.subject.rule,
        "module": issue.subject.module,
        "expected": issue.expected,
        "found": issue.found,
        "message": str(issue)[:2000],
    }


def run_importer_interface_check(
    content: str,
    interface: ImporterInterface | None,
    *,
    record: RemovalRecord | None = None,
) -> tuple[list[ValidationIssue], list[dict[str, Any]]]:
    """``(blocking issues, report records)`` under the current mode.

    ``off`` gives nothing. ``report`` gives no blocking issue and a bounded
    report. ``refuse`` gives the findings as blocking issues and the same
    report. In ``report`` mode an unexpected error is recorded, never raised.
    """

    mode = importer_interface_mode()
    if mode == MODE_OFF:
        return [], []
    try:
        issues = find_importer_interface_issues(content, interface, record=record)
    except Exception as exc:
        if mode == MODE_REFUSE:
            raise
        return [], [
            {
                "check": CHECK_UNAVAILABLE.id,
                "message": f"check error ({type(exc).__name__})",
            }
        ]
    report = [_record(issue) for issue in issues[:MAX_REPORT_RECORDS]]
    if len(issues) > MAX_REPORT_RECORDS:
        report.append(
            {
                "truncated": len(issues) - MAX_REPORT_RECORDS,
                "check": "importer-interface",
            }
        )
    return (list(issues) if mode == MODE_REFUSE else []), report
