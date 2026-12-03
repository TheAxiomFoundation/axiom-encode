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
   holds it (with the composer's formula-dependency inference taken as an
   edge to every module that defines a name the file mentions); it reads
   each target name whose full text occurs, bounded by non-name characters,
   anywhere in it, raw bytes or decoded text, with nothing subtracted. A
   program without an explicit scope, or with a generating key
   (``transformations``, ``auto_gate_outputs``) that composes with the
   target, reads every export. A missed reader is
   impossible unless a file or directory cannot be read, and that makes the
   interface unavailable (it fails closed).
   :func:`render_importer_interface_text` writes it as the workspace file
   ``importer-interface.txt`` that the encoder reads.
2. :func:`find_importer_interface_issues` checks a candidate against it. Each
   read name must exist in the candidate with the same interface, and each
   filled input must still be consumed, unless a reviewed removal record (an
   ``axiom-encode/replacement-behavior-change/v1`` record from the harness,
   never from the candidate) declares the removal or the interface change.
   Consumption under-approximates: only a field the engine evaluates (the
   formulas of the effective versions, and ``indexed_by``), read as whole
   engine tokens (a path ``foo/bar`` is one token), keeps a filled input, so
   a dropped binding is never hidden by text.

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
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Mapping

import yaml

from axiom_encode.checks import IssueSubject, ValidationIssue, declare_check
from axiom_encode.replacement_check import (
    _MAX_BYTES,
    RECORD_SCHEMA,
    ReplacementCheckError,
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
    # Target rule names that occur, bounded, anywhere in the module.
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


def _yaml_files(root: Path, *, refuse_unscanned: bool = False) -> list[Path]:
    """Every ``*.yaml`` regular file under ``root``, in sorted order.

    Each entry of each directory is classified by ``os.lstat``; any error
    raises. Symlinks are neither followed nor returned (the engine refuses
    them). With ``refuse_unscanned`` (program directories), a ``.yml`` file
    or a symlink raises instead: the composer can load such a spec, and the
    scan does not read it, so its readers could be missed.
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
            elif refuse_unscanned and (stat.S_ISLNK(mode) or name.endswith(".yml")):
                raise ReplacementCheckError(
                    "a program file the scan does not read (a .yml file or a "
                    "symlink) is in the programs directory"
                )
        pending.extend(reversed(subdirectories))
    return sorted(found)


def is_repo_prefix(name: str) -> bool:
    """The pinned engine's ``is_canonical_repo_prefix``: a two-letter
    lowercase country, then any number of ``-`` segments that are non-empty
    lowercase ASCII letters or digits (``us``, ``us-x``, ``us-ny``)."""

    country, *parts = name.split("-")
    return (
        len(country) == 2
        and all("a" <= char <= "z" for char in country)
        and all(
            part and all("a" <= char <= "z" or "0" <= char <= "9" for char in part)
            for part in parts
        )
    )


def _module_files(repo: Path) -> list[Path]:
    """Module files: ``<repo prefix>/**/*.yaml`` except companion tests.

    A top-level directory is scanned when its name is a repository prefix
    the engine accepts; it is the only place an import resolves to.
    """

    files: list[Path] = []
    for name in _listdir(repo):
        mode = _entry_lstat(repo / name).st_mode
        if not stat.S_ISDIR(mode) or not is_repo_prefix(name):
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
# A name is read by a file of an execution group with the target when its
# full text occurs bounded by characters that cannot continue a name
# (anything but ``[A-Za-z0-9_]``), in the raw bytes or in any decoded string
# or key. So comments, keys, ``#relation.name`` fragments, YAML scalars
# such as an unquoted ``on``, and path-shaped names such as ``foo/bar`` all
# count, and so does ``bar`` inside ``foo/bar``. Nothing is subtracted: a
# local rule of the same name does not hide a read. This over-counts, and
# that is accepted: a missed reader is impossible unless a file cannot be
# read, which makes the interface unavailable.

_WORD = re.compile(r"[A-Za-z0-9_]+")
_RAW_WORD = re.compile(rb"[A-Za-z0-9_]+")


def _bounded(name: str) -> re.Pattern[str]:
    return re.compile(r"(?<![A-Za-z0-9_])" + re.escape(name) + r"(?![A-Za-z0-9_])")


def walk_strings(value: Any) -> list[str]:
    """Every string scalar and mapping key in decoded YAML, each container
    visited once.

    YAML aliases let a short file decode to a graph whose expansion is
    exponential (eight levels of eight aliases each is 610 bytes). The walk
    keeps the identity of every list and mapping it has entered, so its work
    is linear in the number of distinct nodes, not in the expansion.
    """

    found: list[str] = []
    seen: set[int] = set()
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, str):
            found.append(item)
        elif isinstance(item, (dict, list)):
            if id(item) in seen:
                continue
            seen.add(id(item))
            if isinstance(item, dict):
                for key, child in item.items():
                    stack.append(key)
                    stack.append(child)
            else:
                stack.extend(item)
    return found


# Decoded rules of the target and of a candidate are compared through
# ``replacement_check._interface``, which expands aliases. A rule whose
# expansion is larger than this is refused (the interface is unavailable, or
# the candidate gets no finding here and is refused by the other checks).
MAX_EXPANDED_NODES: Final = 200_000


def expanded_size(value: Any, limit: int = MAX_EXPANDED_NODES) -> int:
    """Node count of ``value`` with aliases expanded, stopping above ``limit``.

    Memoised by container identity, so the work is linear in distinct nodes.
    """

    memo: dict[int, int] = {}

    def size(item: Any) -> int:
        if not isinstance(item, (dict, list)):
            return 1
        key = id(item)
        if key in memo:
            return memo[key]
        memo[key] = limit + 1  # a cycle counts as too large
        total = 1
        children = (
            [part for pair in item.items() for part in pair]
            if isinstance(item, dict)
            else item
        )
        for child in children:
            total += size(child)
            if total > limit:
                break
        memo[key] = min(total, limit + 1)
        return memo[key]

    return size(value)


class _NameMatcher:
    """Bounded occurrence test for a fixed set of names.

    A name made only of ``[A-Za-z0-9_]`` occurs bounded exactly when it is
    one of the text's maximal word runs, so a set lookup decides it; any
    other name (a path ``foo/bar``) is searched with a bounded pattern.
    """

    def __init__(self, names: set[str]) -> None:
        self.words = {name for name in names if _WORD.fullmatch(name)}
        self.others = {
            name: _bounded(name) for name in sorted(names - self.words) if name
        }

    def found(self, raw: bytes, payload: Any) -> set[str]:
        texts = [raw.decode("utf-8", errors="replace"), *walk_strings(payload)]
        words: set[str] = {token.decode("ascii") for token in _RAW_WORD.findall(raw)}
        for text in texts[1:]:
            words.update(_WORD.findall(text))
        hits = words & self.words
        for name, pattern in self.others.items():
            if any(pattern.search(text) for text in texts):
                hits.add(name)
        return hits


# --- Consumption: a precise under-approximation ----------------------------
#
# A filled input is kept only when the candidate consumes it where the
# pinned engine evaluates (``rulespec.rs``): the formulas of the rule's
# effective versions (``versions[].formula`` when versions exist, else the
# rule-level ``formula``; ``effective_versions``) and ``indexed_by``.
# Formulas are read as whole engine tokens: an identifier, or a path
# ``IDENT(/IDENT)+`` that the engine resolves as one variable. Descriptions,
# metadata, sources, verification blocks, relation references, mapping keys
# and input declarations never count. When a field is not known to be
# evaluated, it does not count: the finding is then reported, which is the
# safe direction.

_IDENT_START = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_")
_IDENT_PART = _IDENT_START | frozenset("0123456789")


def formula_identifiers(text: str) -> set[str]:
    """Identifier and path tokens of one formula, lexed like the engine.

    A port of the pinned engine's ``formula.rs`` tokeniser: a triple-quoted
    block is skipped, ``#`` outside a string starts a comment to the end of
    the line, a string literal ends at its own quote with backslash escapes,
    and ``IDENT(/IDENT)+`` is one path token (``foo/bar``), never split. An
    unterminated string does not parse in the engine; here its text is read
    as code.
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
            while end + 1 < size and text[end] == "/" and text[end + 1] in _IDENT_START:
                end += 2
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
    """Tokens the engine evaluates in the rules' executable fields."""

    names: set[str] = set()
    for rule in rules.values():
        versions = rule.get("versions")
        if isinstance(versions, list) and versions:
            formulas = [
                version.get("formula")
                for version in versions
                if isinstance(version, dict)
            ]
        else:
            formulas = [rule.get("formula")]
        for formula in formulas:
            if isinstance(formula, str):
                names.update(formula_identifiers(formula))
        indexed_by = rule.get("indexed_by")
        if isinstance(indexed_by, str) and indexed_by.strip():
            names.add(indexed_by.strip())
    return names


def _scan_modules(repo: Path, old_path: str) -> tuple[_Scan, dict[str, Any]]:
    """Decode every module of the tree; never decide membership from text.

    Returns the scan and the raw ``(bytes, payload)`` of each module, for
    the matching pass that needs every rule name of the tree first.
    """

    scan = _Scan()
    decoded: dict[str, Any] = {}
    for file in _module_files(repo):
        relative = file.relative_to(repo).as_posix()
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
        decoded[relative] = (raw, payload)
    return scan, decoded


def _reverse(edges: dict[str, set[str]]) -> dict[str, set[str]]:
    reverse: dict[str, set[str]] = {}
    for path, targets in edges.items():
        for imported in targets:
            reverse.setdefault(imported, set()).add(path)
    return reverse


def _reaching(reverse: dict[str, set[str]], path: str) -> set[str]:
    """``path`` and every node with an edge path to it."""

    seen = {path}
    queue = deque([path])
    while queue:
        for importer in reverse.get(queue.popleft(), ()):
            if importer not in seen:
                seen.add(importer)
                queue.append(importer)
    return seen


def _label_closures(
    edges: dict[str, set[str]],
    roots: list[tuple[str, tuple[str, ...]]],
    labels: dict[str, str],
) -> None:
    """Label every node in the closure of each root's starts, in order.

    One shared visited set: a node that an earlier root reached has its
    whole closure labelled already, so the walk stops there. Time and
    memory are linear in the graph; no closure set is materialised.
    """

    for root, starts in roots:
        stack = [start for start in starts if start not in labels]
        for start in stack:
            labels[start] = root
        while stack:
            for imported in sorted(edges.get(stack.pop(), ())):
                if imported not in labels:
                    labels[imported] = root
                    stack.append(imported)


class _ComposerGraph:
    """The composer's closure, over-approximated and traversed lazily.

    An edge runs from a module to every module it imports and to every
    module that defines a rule whose name the module mentions (the
    composer's formula-dependency inference). These edges are never
    materialised: when a module is visited, its neighbours are computed from
    its imports and its mentioned names, and each name's producers are
    expanded at most once per walk. So N modules that all define and mention
    one name cost O(N), not O(N^2). ``steps`` counts neighbour visits.
    """

    def __init__(
        self,
        imports: dict[str, set[str]],
        uses: dict[str, set[str]],
        producers: dict[str, set[str]],
    ) -> None:
        self.imports = imports
        self.uses = uses
        self.producers = producers
        self.reverse_imports = _reverse(imports)
        self.users: dict[str, set[str]] = {}
        for path, names in uses.items():
            for name in names:
                self.users.setdefault(name, set()).add(path)
        self.defines: dict[str, set[str]] = {}
        for name, paths in producers.items():
            for path in paths:
                self.defines.setdefault(path, set()).add(name)
        self.steps = 0

    def reaching(self, target: str) -> set[str]:
        """``target`` and every module whose composer closure holds it."""

        seen = {target}
        expanded: set[str] = set()
        queue = deque([target])
        while queue:
            node = queue.popleft()
            predecessors = list(self.reverse_imports.get(node, ()))
            for name in self.defines.get(node, ()):
                if name not in expanded:
                    expanded.add(name)
                    predecessors.extend(self.users.get(name, ()))
            for previous in predecessors:
                self.steps += 1
                if previous not in seen:
                    seen.add(previous)
                    queue.append(previous)
        return seen

    def label(
        self, roots: list[tuple[str, tuple[str, ...]]], labels: dict[str, str]
    ) -> None:
        """Label the composer closure of each root's starts, in order."""

        expanded: set[str] = set()
        for root, starts in roots:
            stack = [start for start in starts if start not in labels]
            for start in stack:
                labels[start] = root
            while stack:
                node = stack.pop()
                neighbours = sorted(self.imports.get(node, ()))
                for name in sorted(self.uses.get(node, ())):
                    if name not in expanded:
                        expanded.add(name)
                        neighbours.extend(sorted(self.producers.get(name, ())))
                for following in neighbours:
                    self.steps += 1
                    if following not in labels:
                        labels[following] = root
                        stack.append(following)


# Program keys that make the composer generate rules whose reads are not in
# the spec text (``axiom_compose`` ``core.compose``: transformations are
# built from patterns, ``auto_gate_outputs`` AND-gates conditions found by
# a dependency walk). A program with one of them that composes with the
# target reads every export of the target.
_GENERATING_PROGRAM_KEYS: Final = ("transformations", "auto_gate_outputs")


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


# Interfaces of unchanged base trees, most recent last. The repair loop
# evaluates many candidate states of one target against one fixed base, so
# the scan runs once per base snapshot, not once per evaluation.
MAX_CACHED_INTERFACES: Final = 8
_INTERFACE_CACHE: OrderedDict[tuple[str, str, str], ImporterInterface] = OrderedDict()


def _tree_fingerprint(repo: Path) -> str:
    """Digest of the path and the full content of every file the scan reads.

    It lists the same files as the scan, with the same strict walk, and
    hashes their bytes, so any change the scan could see changes the digest
    (metadata such as mtime can be restored after an edit; content cannot).
    A listing or read error raises.
    """

    digest = hashlib.sha256()
    files = list(_module_files(repo))
    programs_root = repo / "programs"
    status = _lstat(programs_root)
    if status is not None and stat.S_ISDIR(status.st_mode):
        files.extend(_yaml_files(programs_root, refuse_unscanned=True))
    for path in sorted(files):
        try:
            content = path.read_bytes()
        except OSError as exc:
            raise ReplacementCheckError(
                f"cannot read a file of the tree: {type(exc).__name__}"
            ) from exc
        name = path.relative_to(repo).as_posix().encode()
        digest.update(len(name).to_bytes(8, "big") + name)
        digest.update(len(content).to_bytes(8, "big") + content)
    return digest.hexdigest()


def cached_importer_interface(repo: Path, old_path: str) -> ImporterInterface:
    """:func:`build_importer_interface`, computed once per base snapshot.

    The key is the checkout path, the target path and a content digest of every
    file the scan reads. When the fingerprint cannot be taken, the interface
    is built without the cache (and is then unavailable for the same
    reason).
    """

    root = Path(repo).resolve()
    try:
        key = (str(root), old_path, _tree_fingerprint(root))
    except (ReplacementCheckError, OSError):
        return build_importer_interface(root, old_path)
    cached = _INTERFACE_CACHE.get(key)
    if cached is not None:
        _INTERFACE_CACHE.move_to_end(key)
        return cached
    interface = build_importer_interface(root, old_path)
    _INTERFACE_CACHE[key] = interface
    while len(_INTERFACE_CACHE) > MAX_CACHED_INTERFACES:
        _INTERFACE_CACHE.popitem(last=False)
    return interface


def _build(repo: Path, old_path: str, target: str) -> ImporterInterface:
    """Readers are the files that execute together with the target.

    Engine groups: the engine merges a module's whole import closure, so
    every member of the import closure of a module that loads the target
    (importers, modules that reach it through others, siblings that a
    composition module imports next to it) runs with it.

    Program groups: the composer merges a program's scope with its import
    closure and, through its corpus index, with the producers of the names
    those modules use (formula-dependency inference). The scan does not
    model that resolution: it adds an edge from every module to every module
    that defines a rule whose name occurs in it, and a program composes with
    the target when the target is in that closure of its roots. A program
    without an explicit scope discovers its roots from its outputs, so it is
    taken to read every export of the target; so is a program with a
    generating key (``transformations``, ``auto_gate_outputs``) that
    composes with the target. Too many readers only keep a name; too few let
    a reader break.
    """

    old_file = _strict_file(repo, old_path)
    if old_file is None:
        return ImporterInterface(target=target, path=old_path, sha256=None)
    raw, old_payload = _decode(old_file, "replaced module")
    if expanded_size(old_payload) > MAX_EXPANDED_NODES:
        raise ReplacementCheckError(
            "the replaced module expands to too many YAML nodes (aliases)"
        )
    old_rules = _module_rules(old_payload, old_path)
    old_names = set(old_rules)
    old_inputs = set(_module_inputs(old_payload, old_path))
    old_id = _anchor(old_path)
    # Names the target may consume, for program bindings: every word of the
    # target that is not one of its own rules (an over-approximation).
    old_words = {token.decode("ascii") for token in _RAW_WORD.findall(raw)}
    for text in walk_strings(old_payload):
        old_words.update(_WORD.findall(text))
    old_free = old_words - old_names

    scan, decoded = _scan_modules(repo, old_path)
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

    by_id = {_anchor(path): path for path in scan.imports}
    import_edges: dict[str, set[str]] = {
        path: {
            by_id[(owner, module)]
            for owner, module, _name in targets
            if (owner, module) in by_id
        }
        for path, targets in scan.imports.items()
    }
    producers: dict[str, set[str]] = {}
    for path, rules in scan.rules.items():
        for name in rules:
            producers.setdefault(name, set()).add(path)
    target_matcher = _NameMatcher(old_names)
    tree_matcher = _NameMatcher(set(producers))
    uses: dict[str, set[str]] = {}
    for path, (module_raw, payload) in decoded.items():
        uses[path] = tree_matcher.found(module_raw, payload)
        scan.mentions[path] = (
            set() if path == old_path else target_matcher.found(module_raw, payload)
        )
    del decoded

    reaching = _reaching(_reverse(import_edges), old_path)
    composer = _ComposerGraph(import_edges, uses, producers)
    composer_reaching = composer.reaching(old_path)

    program_reads: dict[str, set[str]] = {}
    program_binds: dict[str, set[str]] = {}
    program_roots: list[tuple[str, tuple[str, ...]]] = []
    programs_root = repo / "programs"
    programs_status = _lstat(programs_root)
    program_files = (
        _yaml_files(programs_root, refuse_unscanned=True)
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
        # The program's own names pull in their producers too.
        named = {
            producer
            for name in tree_matcher.found(spec_raw, program)
            for producer in producers[name]
        }
        starts = tuple(sorted(set(scope) | named))
        composes = bool(composer_reaching.intersection(starts))
        discovers = not scope
        generates = any(program.get(key) for key in _GENERATING_PROGRAM_KEYS)
        if composes:
            program_roots.append((relative, starts))
        if discovers or (composes and generates):
            program_reads[relative] = set(old_names)
        elif composes:
            program_reads[relative] = target_matcher.found(spec_raw, program)
        else:
            continue
        program_binds[relative] = _program_defined_names(program) & old_free

    # Each member is labelled by how it executes with the target: a direct
    # importer, through its own imports, in the first engine group, or in
    # the first program group.
    member_root: dict[str, str] = {}
    _label_closures(
        import_edges, [(path, (path,)) for path in sorted(reaching)], member_root
    )
    program_members: dict[str, str] = {}
    composer.label(program_roots, program_members)
    for member, program in program_members.items():
        member_root.setdefault(member, program)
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
        entries = record.get(key)
        if entries is None:
            return frozenset()
        if not isinstance(entries, list):
            raise ValueError(f"{key} must be a list")
        for item in entries:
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
        if expanded_size(payload) > MAX_EXPANDED_NODES:
            return None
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
