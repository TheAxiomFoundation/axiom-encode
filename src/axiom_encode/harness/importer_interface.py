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
   transformation that defines the input's name). Discovery
   over-approximates: a candidate reader is any module that executes
   together with the target (a member of the import closure of a module
   that loads it, so importers, modules that reach it through other modules
   and siblings a composition module imports next to it, or a member of a
   program whose composed scope holds it) and every program whose scope
   holds it; it reads each target name whose token occurs anywhere in it,
   raw bytes or decoded text, with nothing subtracted. A missed reader is
   impossible unless a file or directory cannot be read, and that makes the
   interface unavailable (it fails closed).
   :func:`render_importer_interface_text` writes it as the workspace file
   ``importer-interface.txt`` that the encoder reads.
2. :func:`find_importer_interface_issues` checks a candidate against it. Each
   read name must exist in the candidate with the same interface, and each
   filled input must still be consumed, unless a reviewed removal record (an
   ``axiom-encode/replacement-behavior-change/v1`` record from the harness,
   never from the candidate) declares the removal or the interface change.
   Consumption under-approximates: only a field the engine evaluates
   (``formula``, ``versions[].formula`` and ``indexed_by``) keeps a filled
   input, so a dropped binding is never hidden by text.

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
import os
import re
import stat
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Mapping

import yaml

from axiom_encode.checks import IssueSubject, ValidationIssue, declare_check
from axiom_encode.replacement_check import (
    _IDENTIFIER,
    _JURISDICTION,
    _MAX_BYTES,
    RECORD_SCHEMA,
    ReplacementCheckError,
    _all_strings,
    _anchor,
    _check_program_shape,
    _import_targets,
    _interface,
    _module_inputs,
    _module_rules,
    _program_defined_names,
    _program_scope_paths,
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


CHECK_RECORD_INVALID = declare_check(
    "importer-interface/record-invalid",
    title="The reviewed removal record for a replacement cannot be used",
    requires=(
        "A removal record that the harness passes for a replacement is a "
        "harness-owned replacement-behavior-change/v1 file for exactly the "
        "replaced module, and the target has an importer interface."
    ),
    why=(
        "A record that cannot be read, names another module or lies where an "
        "encode can write must not waive any finding."
    ),
    fix=(
        "Pass the reviewed record from a harness-owned location, with schema "
        "axiom-encode/replacement-behavior-change/v1 and `replaced` equal to "
        "the replaced module path."
    ),
    cause="infra",
    gate="ci",
    site="axiom_encode/harness/importer_interface.py:run_importer_interface_check",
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
    # Target rule names whose token occurs anywhere in the module.
    mentions: dict[str, set[str]] = field(default_factory=dict)
    # Modules the scan cannot read: {path: reason}. Any entry makes the
    # interface unavailable: without a module's decoded imports the scan
    # cannot decide whether it executes together with the target.
    unreadable: dict[str, str] = field(default_factory=dict)


# --- Strict file-system access -------------------------------------------
#
# ``pathlib`` predicates, ``Path.rglob`` and ``os.walk`` treat some errors as
# "not there" (``os.walk`` swallows an error from ``DirEntry.is_dir`` and
# classifies the entry as a file). Here every entry is classified with
# ``os.lstat`` and any error other than absence raises, so an unreadable
# entry can never look like a tree without readers.


def _lstat(path: Path) -> os.stat_result | None:
    """``os.lstat``; None only when the path does not exist."""

    try:
        return os.lstat(path)
    except (FileNotFoundError, NotADirectoryError):
        return None
    except OSError as exc:
        raise ReplacementCheckError(
            f"cannot look up {path.name}: {type(exc).__name__}"
        ) from exc


def _entry_lstat(path: Path) -> os.stat_result:
    """``os.lstat`` of a listed entry: any error, absence included, raises."""

    try:
        return os.lstat(path)
    except OSError as exc:
        raise ReplacementCheckError(
            f"cannot look up an entry of the tree: {type(exc).__name__}"
        ) from exc


def _listdir(path: Path) -> list[str]:
    try:
        return sorted(os.listdir(path))
    except OSError as exc:
        raise ReplacementCheckError(
            f"cannot list a directory of the tree: {type(exc).__name__}"
        ) from exc


def _strict_file(repo: Path, relative: str) -> Path | None:
    """The regular file at ``relative`` (exact case, no symlink), or None
    when no such path exists. Any failed lookup or other kind of entry
    raises."""

    current = repo
    for part in relative.split("/"):
        status = _lstat(current)
        if status is None:
            return None
        if not stat.S_ISDIR(status.st_mode):
            raise ReplacementCheckError(f"{relative}: a parent is not a directory")
        if part not in _listdir(current):
            return None
        current = current / part
    status = _lstat(current)
    if status is None:
        return None
    if not stat.S_ISREG(status.st_mode):
        raise ReplacementCheckError(f"{relative} is not a regular file")
    return current


def _yaml_files(root: Path) -> list[Path]:
    """Every ``*.yaml`` regular file under ``root``, in sorted order.

    Each entry of each directory is classified by ``os.lstat``; any error
    raises. Symlinks are neither followed nor returned (the engine refuses
    them).
    """

    found: list[Path] = []
    pending = [root]
    while pending:
        directory = pending.pop()
        subdirectories: list[Path] = []
        for name in _listdir(directory):
            path = directory / name
            mode = _entry_lstat(path).st_mode
            if stat.S_ISDIR(mode):
                subdirectories.append(path)
            elif stat.S_ISREG(mode) and name.endswith(".yaml"):
                found.append(path)
        pending.extend(reversed(subdirectories))
    return sorted(found)


def _module_files(repo: Path) -> list[Path]:
    """Module files: ``<jurisdiction>/**/*.yaml`` except companion tests."""

    files: list[Path] = []
    for name in _listdir(repo):
        mode = _entry_lstat(repo / name).st_mode
        if not stat.S_ISDIR(mode) or not _JURISDICTION.fullmatch(name):
            continue
        files.extend(
            path
            for path in _yaml_files(repo / name)
            if not path.name.endswith(".test.yaml")
        )
    return files


def _decode(path: Path, label: str) -> tuple[bytes, Any]:
    """The raw bytes and the decoded YAML of one file (same limits and loader
    as ``replacement_check``)."""

    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ReplacementCheckError(
            f"cannot read {label}: {type(exc).__name__}"
        ) from exc
    if len(raw) > _MAX_BYTES:
        raise ReplacementCheckError(f"{label} exceeds the size limit")
    try:
        payload = yaml.load(raw, Loader=_UniqueKeyLoader)  # noqa: S506
    except (yaml.YAMLError, ValueError, RecursionError) as exc:
        raise ReplacementCheckError(f"{label} is not valid YAML") from exc
    return raw, payload


# --- Reader discovery: a sound over-approximation --------------------------
#
# A target name is read by a module in an execution group with the target
# when the name occurs as a token anywhere in that module: in its raw bytes
# (maximal runs of ``[A-Za-z0-9_]``, so comments, keys, ``#relation.name``
# fragments and YAML scalars such as an unquoted ``on`` all count) or in any
# decoded string or key (so a YAML escape cannot hide it). Nothing is
# subtracted: a local rule of the same name does not hide a read. This
# over-counts, and that is accepted: a missed reader is impossible unless a
# file cannot be read, which makes the interface unavailable.

_RAW_TOKEN = re.compile(rb"[A-Za-z0-9_]+")
_TEXT_TOKEN = re.compile(r"[A-Za-z0-9_]+")


def _mentions(raw: bytes, payload: Any, names: set[str]) -> set[str]:
    tokens = {token.decode("ascii") for token in _RAW_TOKEN.findall(raw)}
    for text in _all_strings(payload):
        tokens.update(_TEXT_TOKEN.findall(text))
    return tokens & names


# --- Consumption: a precise under-approximation ----------------------------
#
# A filled input is kept only when the candidate consumes it in a field the
# pinned engine evaluates (``rulespec.rs`` ``RuleDefinition`` and
# ``RuleVersion``): a rule-level ``formula``, each ``versions[].formula``
# (both read with the ported lexer), and ``indexed_by`` (the input a table
# is indexed by). Descriptions, metadata, sources, verification blocks,
# relation references, mapping keys and input declarations never count.
# When a field is not known to be evaluated, it does not count: the finding
# is then reported, which is the safe direction.

_IDENT_START = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_")
_IDENT_PART = _IDENT_START | frozenset("0123456789")


def formula_identifiers(text: str) -> set[str]:
    """Identifiers of one formula string, read the way the engine lexes it.

    A port of the pinned engine's ``formula.rs`` tokeniser: a triple-quoted
    block is skipped, ``#`` outside a string starts a comment to the end of
    the line (so an apostrophe in a comment opens no string), and a string
    literal ends at its own quote with backslash escapes. An unterminated
    string does not parse in the engine; here its text is read as code.
    """

    names: set[str] = set()
    size = len(text)
    pos = 0
    while pos < size:
        if text.startswith('"""', pos):
            end = text.find('"""', pos + 3)
            pos = size if end < 0 else end + 3
            continue
        char = text[pos]
        if char == "#":
            end = text.find("\n", pos)
            pos = size if end < 0 else end
            continue
        if char in "\"'":
            index = pos + 1
            while index < size and text[index] != char:
                index += 2 if text[index] == "\\" else 1
            if index < size:
                pos = index + 1
            else:
                pos += 1  # unterminated: read the rest as code
            continue
        if char in _IDENT_START:
            end = pos + 1
            while end < size and text[end] in _IDENT_PART:
                end += 1
            names.add(text[pos:end])
            pos = end
            continue
        if char.isdigit():
            end = pos + 1
            while end < size and (text[end].isdigit() or text[end] in "_."):
                end += 1
            pos = end
            continue
        pos += 1
    return names


def _consumed_names(rules: dict[str, dict[str, Any]]) -> set[str]:
    """Names the engine evaluates in the rules' executable fields."""

    names: set[str] = set()
    for rule in rules.values():
        formulas = [rule.get("formula")]
        for version in rule.get("versions") or []:
            if isinstance(version, dict):
                formulas.append(version.get("formula"))
        for formula in formulas:
            if isinstance(formula, str):
                names.update(formula_identifiers(formula))
        indexed_by = rule.get("indexed_by")
        if isinstance(indexed_by, str) and _IDENTIFIER.fullmatch(indexed_by.strip()):
            names.add(indexed_by.strip())
    return names


def _scan_modules(repo: Path, old_path: str, names: set[str]) -> _Scan:
    """Decode every module of the tree; never decide membership from text."""

    scan = _Scan()
    for file in _module_files(repo):
        relative = file.relative_to(repo).as_posix()
        if relative == old_path:
            raw, payload = _decode(file, "replaced module")
            scan.imports[relative] = set(
                _import_targets(payload, relative.split("/", 1)[0], relative)
            )
            scan.rules[relative] = {}
            scan.mentions[relative] = set()
            continue
        try:
            raw, payload = _decode(file, f"module {relative}")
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
        scan.mentions[relative] = _mentions(raw, payload, names)
    return scan


class _Graph:
    """Import edges between the modules of the tree, by repo path."""

    def __init__(self, scan: _Scan) -> None:
        by_id = {_anchor(path): path for path in scan.imports}
        self.edges: dict[str, tuple[str, ...]] = {
            path: tuple(
                sorted(
                    {
                        by_id[(owner, module)]
                        for owner, module, _name in targets
                        if (owner, module) in by_id
                    }
                )
            )
            for path, targets in scan.imports.items()
        }
        self.reverse: dict[str, set[str]] = {}
        for path, targets in self.edges.items():
            for imported in targets:
                self.reverse.setdefault(imported, set()).add(path)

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

    def label_closures(
        self, roots: list[tuple[str, tuple[str, ...]]], labels: dict[str, str]
    ) -> None:
        """Label every module in the closure of each root's starts, in order.

        One shared visited set: a module that an earlier root reached has its
        whole closure labelled already, so the walk stops there. Time and
        memory are linear in the graph; no closure set is materialised.
        """

        for root, starts in roots:
            stack = [start for start in starts if start not in labels]
            for start in stack:
                labels[start] = root
            while stack:
                for imported in self.edges.get(stack.pop(), ()):
                    if imported not in labels:
                        labels[imported] = root
                        stack.append(imported)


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
    merges every scoped module of a program with its closure. Every module
    in such a merged set that also holds the target (an execution group),
    and every program whose scope holds the target, is a candidate reader;
    it reads each target name whose token occurs anywhere in it (see the
    discovery note above). Too many readers only keep a name; too few let a
    reader break.
    """

    old_file = _strict_file(repo, old_path)
    if old_file is None:
        return ImporterInterface(target=target, path=old_path, sha256=None)
    raw, old_payload = _decode(old_file, "replaced module")
    old_rules = _module_rules(old_payload, old_path)
    old_names = set(old_rules)
    old_inputs = set(_module_inputs(old_payload, old_path))
    old_id = _anchor(old_path)
    # Names the target may consume, for program bindings: every token of
    # the target that is not one of its own rules (an over-approximation).
    old_tokens = {token.decode("ascii") for token in _RAW_TOKEN.findall(raw)}
    old_free = old_tokens - old_names

    scan = _scan_modules(repo, old_path, old_names)
    if scan.unreadable:
        listed = "; ".join(
            f"{path}: {reason}" for path, reason in sorted(scan.unreadable.items())[:3]
        )
        raise ReplacementCheckError(
            f"{len(scan.unreadable)} module(s) of the tree cannot be read, so the "
            f"readers of the replaced module cannot be decided: {listed}"
        )
    if old_path not in scan.imports:
        raise ReplacementCheckError("the replaced module is not in the tree scan")
    graph = _Graph(scan)
    reaching = graph.reaching(old_path)

    program_reads: dict[str, set[str]] = {}
    program_binds: dict[str, set[str]] = {}
    program_scopes: list[tuple[str, tuple[str, ...]]] = []
    programs_root = repo / "programs"
    programs_status = _lstat(programs_root)
    program_files = (
        _yaml_files(programs_root)
        if programs_status is not None and stat.S_ISDIR(programs_status.st_mode)
        else []
    )
    for spec in program_files:
        relative = spec.relative_to(repo).as_posix()
        spec_raw, program = _decode(spec, f"program spec {relative}")
        if not isinstance(program, dict):
            raise ReplacementCheckError(f"program spec is not a mapping: {relative}")
        _check_program_shape(program, relative)
        scope = _program_scope_paths(program, spec, repo)
        for member in scope:
            if member not in scan.imports:
                raise ReplacementCheckError(
                    f"{relative} scopes {member}, which is not a module of the tree"
                )
        # A scoped module's closure holds the target exactly when the module
        # reaches it, so no closure is built to decide this.
        if not reaching.intersection(scope):
            continue
        program_scopes.append((relative, tuple(sorted(set(scope)))))
        program_reads[relative] = _mentions(spec_raw, program, old_names)
        program_binds[relative] = _program_defined_names(program) & old_free

    # Each member is labelled by how it executes with the target: a direct
    # importer, through its own imports, or in the first group (modules
    # before programs) that merges it with the target.
    member_root: dict[str, str] = {}
    graph.label_closures(
        [(path, (path,)) for path in sorted(reaching)] + program_scopes, member_root
    )
    member_root.pop(old_path, None)
    direct = {
        path
        for path, targets in scan.imports.items()
        if any((owner, module) == old_id for owner, module, _name in targets)
    }
    readers: dict[str, set[str]] = {}
    binders: dict[str, set[str]] = {}
    for member, group_root in sorted(member_root.items()):
        if member in direct:
            label = member
        elif member in reaching:
            label = f"{member} (imports the target through other modules)"
        else:
            label = f"{member} (runs with the target in {group_root})"
        for name in scan.mentions[member]:
            readers.setdefault(name, set()).add(label)
        for name in set(scan.rules[member]) & old_inputs:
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
    # Consumed in a field the engine evaluates (see ``_consumed_names``);
    # text, keys and declarations never keep a filled value in effect.
    read_names = _consumed_names(rules)
    for item in interface.bound:
        if item.name in read_names or item.name in record.removed:
            continue
        issues.append(
            ValidationIssue(
                f"[importer-interface] `{item.name}` is filled by "
                f"{len(item.binders)} reader(s) ({_shown(item.binders)}) and the "
                "candidate no longer uses it in a formula or indexed_by (text, keys and "
                "declarations do not count).",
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
    record_error: str | None = None,
) -> tuple[list[ValidationIssue], list[dict[str, Any]]]:
    """``(blocking issues, report records)`` under the current mode.

    ``off`` gives nothing. ``report`` gives no blocking issue and a bounded
    report. ``refuse`` gives the findings as blocking issues and the same
    report. In ``report`` mode an unexpected error is recorded, never raised.
    ``record_error`` says why the harness's removal record could not be
    used; such a record waives nothing, and the error is a finding.
    """

    mode = importer_interface_mode()
    if mode == MODE_OFF:
        return [], []
    record_issues: list[ValidationIssue] = []
    if record_error is not None:
        record = None
        record_issues.append(
            ValidationIssue(
                "[importer-interface] The removal record for the replaced module "
                f"cannot be used and waives nothing: {record_error}",
                check=CHECK_RECORD_INVALID,
                subject=IssueSubject(
                    module=interface.path if interface is not None else None
                ),
                found=record_error,
            )
        )
    try:
        issues = record_issues + find_importer_interface_issues(
            content, interface, record=record
        )
    except Exception as exc:
        if mode == MODE_REFUSE:
            raise
        return [], [
            *(_record(issue) for issue in record_issues),
            {
                "check": CHECK_UNAVAILABLE.id,
                "message": f"check error ({type(exc).__name__})",
            },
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
