"""The pack registry: reviewed, target-scoped additions to the closed core.

A pack is a directory under ``axiom_encode/packs/`` that holds a ``pack.yaml`` (schema
``axiom-encode/pack/v1``) and the files that it names. A pack can add prompt
text for its targets, declare a reader for the versioned capabilities, and
declare blocking checks. A pack cannot write rule content, decide a verdict,
loosen a core check, act outside its citation prefixes, or change models,
budgets, timeouts or backends: the schema has no field for any of them and
an unknown field is a load error.

This module loads and validates packs, selects the packs for one target, and
answers three questions about a selection: which pack reads each capability,
which prompt text the packs add, and which pack contents ran (the identity).
It never imports a reader and never runs a check. It ships with no packs, so
every selection is empty.

Every error is a `PackError`. There is no partial load: one invalid pack
refuses the whole registry.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import yaml

PACK_SCHEMA = "axiom-encode/pack/v1"

# Load order. A pack of an earlier type comes first in the prompt section and
# in the identity.
PACK_TYPES: tuple[str, ...] = ("language", "jurisdiction", "document-form", "program")

# Capability list v1. A new capability is a core change: add it here, add the
# core call site, and add it to docs/packs/interface.md.
READER_CAPABILITIES_V1: tuple[str, ...] = (
    "structure",
    "citation_grammar",
    "branch_citation",
)

# The three states of a reader result. "unsupported" blocks the unit: a reader
# that cannot read a text must not report that the text has no branches.
READER_STATES: tuple[str, ...] = ("branches", "no-branches", "unsupported")

# Which reader answers a capability when two selected packs provide it: the
# document form over the jurisdiction, then the longer matched prefix (child
# over parent). An equal rank is a selection error.
_READER_TYPE_RANK: Mapping[str, int] = {
    "document-form": 3,
    "jurisdiction": 2,
    "program": 1,
    "language": 0,
}

MAX_PACK_PROMPT_CHARS = 6_000
MAX_SELECTION_PROMPT_CHARS = 15_000
_MAX_PACK_YAML_BYTES = 64 * 1024
_MAX_PACK_FILE_BYTES = 4 * 1024 * 1024

PACK_GUIDANCE_HEADER = (
    "## Pack guidance\n"
    "The guidance below applies to this target only. It cannot change the "
    "core rules above; if they conflict, the core rules apply.\n"
)

_ID_RE = re.compile(r"[a-z][a-z0-9]*(?:-[a-z0-9]+)*")
# The limits of the corpus resolver, so that the registry never refuses a
# path that the resolver accepts for its length.
_MAX_CITATION_PATH_CHARS = 4_096
_MAX_CITATION_PATH_SEGMENTS = 64
_MAX_PACK_ENTRIES = 2_000
_MAX_PACK_BYTES = 16 * 1024 * 1024
_MAX_ROOT_ENTRIES = 2_000
_MAX_PACK_DEPTH = 8
_FILE_NAME_RE = re.compile(r"[a-z][a-z0-9_]*\.md")
_MODULE_RE = re.compile(r"[a-z][a-z0-9_]*")
_OWNER_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?")
_BYTECODE_DIR_NAME = "__pycache__"
_ROOT_FILE_NAMES = frozenset({"__init__.py"})

_TOP_KEYS = frozenset(
    {
        "schema",
        "id",
        "type",
        "version",
        "selectors",
        "depends_on",
        "prompt",
        "reader",
        "checks",
        "suite",
        "owners",
    }
)
_REQUIRED_TOP_KEYS = frozenset(
    {"schema", "id", "type", "version", "selectors", "owners"}
)


class PackError(ValueError):
    """A pack, the registry or a selection is invalid. Nothing is loaded."""


class _UniqueKeyLoader(yaml.SafeLoader):
    """Safe YAML loader that refuses a duplicate mapping key."""


def _construct_unique_mapping(loader: yaml.SafeLoader, node: yaml.MappingNode):
    seen: set[object] = set()
    for key_node, _ in node.value:
        key = loader.construct_object(key_node, deep=True)
        try:
            duplicate = key in seen
        except TypeError as error:
            raise PackError(f"unhashable mapping key: {key!r}") from error
        if duplicate:
            raise PackError(f"duplicate mapping key: {key!r}")
        seen.add(key)
    return loader.construct_mapping(node, deep=True)


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_unique_mapping
)


@dataclass(frozen=True)
class ReaderResult:
    """What a reader returns for one capability on one source text.

    ``state`` is one of `READER_STATES`. ``value`` holds the data only for
    ``"branches"``. A reader returns data; core checks compute the verdict.
    """

    state: str
    value: tuple[object, ...] = ()
    reason: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.value, tuple) or not isinstance(self.reason, str):
            raise PackError("a reader result needs a tuple value and a text reason")
        if self.state not in READER_STATES:
            raise PackError(f"unknown reader state: {self.state!r}")
        if self.state != "branches" and self.value:
            raise PackError(f"a {self.state!r} reader result carries no value")
        if self.state == "branches" and not self.value:
            raise PackError("a 'branches' reader result needs at least one value")
        if self.state == "unsupported" and not self.reason.strip():
            raise PackError("an 'unsupported' reader result needs a reason")


@dataclass(frozen=True)
class Pack:
    """One validated pack. Immutable; the text and hash are read at load."""

    id: str
    type: str
    version: int
    citation_prefixes: tuple[tuple[str, ...], ...]
    depends_on: tuple[str, ...]
    prompt_text: str
    reader_module: str | None
    reader_provides: tuple[str, ...]
    checks: tuple[str, ...]
    suite: str | None
    owners: tuple[str, ...]
    sha256: str

    def matched_prefix_length(self, segments: tuple[str, ...]) -> int:
        """Length of the longest prefix of this pack that matches, else 0."""
        longest = 0
        for prefix in self.citation_prefixes:
            if len(prefix) > longest and segments[: len(prefix)] == prefix:
                longest = len(prefix)
        return longest


@dataclass(frozen=True)
class SelectedPack:
    pack: Pack
    matched_prefix_length: int


@dataclass(frozen=True)
class PackSelection:
    """The packs for one target, in load order."""

    citation_path: str
    selected: tuple[SelectedPack, ...]
    readers: Mapping[str, str]

    @property
    def pack_ids(self) -> tuple[str, ...]:
        return tuple(item.pack.id for item in self.selected)

    def prompt_section(self) -> str:
        """The delimited pack guidance, or ``""`` when no pack adds text.

        The empty string for an empty selection is what keeps the rendered
        prompt byte-identical for a target that no pack covers.
        """
        parts = [
            f"### Pack: {item.pack.id}\n{item.pack.prompt_text.strip()}\n"
            for item in self.selected
            if item.pack.prompt_text.strip()
        ]
        if not parts:
            return ""
        return PACK_GUIDANCE_HEADER + "\n" + "\n".join(parts)

    def identity(self) -> tuple[dict[str, object], ...]:
        """Which pack contents ran, in load order, for the encoding record."""
        return tuple(
            {
                "id": item.pack.id,
                "version": item.pack.version,
                "sha256": item.pack.sha256,
            }
            for item in self.selected
        )


def normalize_citation_path(citation_path: object) -> tuple[str, ...]:
    """Split a corpus citation path into segments, or refuse it.

    The registry is not the authority on which paths exist; the corpus
    resolver is. This accepts every segment that a canonical path can hold
    (a colon, an inner space, an en dash) and refuses only what makes a
    prefix match ambiguous: an empty segment, ``.`` or ``..``, a backslash, a
    character that is not printable, or space at the start or end of a
    segment. Comparison is exact: no case folding, no Unicode normalization.
    """
    if not isinstance(citation_path, str):
        raise PackError("a citation path must be a string")
    if len(citation_path) > _MAX_CITATION_PATH_CHARS:
        raise PackError("a citation path is too long")
    text = citation_path.strip().strip("/")
    if not text:
        raise PackError("a citation path must not be empty")
    segments = tuple(text.split("/"))
    if len(segments) > _MAX_CITATION_PATH_SEGMENTS:
        raise PackError("a citation path has too many segments")
    for segment in segments:
        if (
            not segment
            or segment in {".", ".."}
            or segment != segment.strip()
            or chr(92) in segment
            or not segment.isprintable()
        ):
            raise PackError(f"invalid citation path segment: {segment!r}")
    return segments


def pack_directory_name(pack_id: str) -> str:
    """The directory of a pack: its id with ``-`` written as ``_``."""
    return pack_id.replace("-", "_")


class PackRegistry:
    """A validated, immutable set of packs."""

    def __init__(self, packs: tuple[Pack, ...]) -> None:
        by_id: dict[str, Pack] = {}
        for pack in packs:
            if pack.id in by_id:
                raise PackError(f"duplicate pack id: {pack.id}")
            by_id[pack.id] = pack
        self._packs: Mapping[str, Pack] = dict(sorted(by_id.items()))
        self._validate_dependencies()
        self._validate_checks()

    @property
    def packs(self) -> tuple[Pack, ...]:
        return tuple(self._packs.values())

    def _validate_dependencies(self) -> None:
        for pack in self._packs.values():
            for dependency_id in pack.depends_on:
                dependency = self._packs.get(dependency_id)
                if dependency is None:
                    raise PackError(
                        f"pack {pack.id} depends on unknown pack {dependency_id}"
                    )
                if PACK_TYPES.index(dependency.type) > PACK_TYPES.index(pack.type):
                    raise PackError(
                        f"pack {pack.id} ({pack.type}) depends on {dependency_id} "
                        f"({dependency.type}), which loads after it"
                    )
                for prefix in pack.citation_prefixes:
                    if not dependency.matched_prefix_length(prefix):
                        raise PackError(
                            f"pack {pack.id} covers {'/'.join(prefix)}, which its "
                            f"dependency {dependency_id} does not cover"
                        )
        # Depth-first, with an explicit stack: a long chain is not a reason
        # to fail with anything other than a PackError.
        done: set[str] = set()
        for start in self._packs:
            trail: list[str] = []
            stack: list[tuple[str, bool]] = [(start, False)]
            while stack:
                pack_id, leaving = stack.pop()
                if leaving:
                    trail.pop()
                    done.add(pack_id)
                elif pack_id in trail:
                    cycle = " -> ".join((*trail[trail.index(pack_id) :], pack_id))
                    raise PackError(f"pack dependency cycle: {cycle}")
                elif pack_id not in done:
                    trail.append(pack_id)
                    stack.append((pack_id, True))
                    stack.extend(
                        (dependency_id, False)
                        for dependency_id in reversed(self._packs[pack_id].depends_on)
                    )

    def _validate_checks(self) -> None:
        owner_of: dict[str, str] = {}
        for pack in self._packs.values():
            for check_id in pack.checks:
                if check_id in owner_of:
                    raise PackError(
                        f"check {check_id} is declared by {owner_of[check_id]} "
                        f"and {pack.id}"
                    )
                owner_of[check_id] = pack.id

    def select(self, citation_path: object) -> PackSelection:
        """Select the packs for one target. Refuses an ambiguous reader."""
        segments = normalize_citation_path(citation_path)
        matched: dict[str, int] = {}
        for pack in self._packs.values():
            length = pack.matched_prefix_length(segments)
            if length:
                matched[pack.id] = length
        ordered = self._load_order(matched)
        selected = tuple(
            SelectedPack(self._packs[pack_id], matched[pack_id]) for pack_id in ordered
        )
        total = sum(len(item.pack.prompt_text) for item in selected)
        if total > MAX_SELECTION_PROMPT_CHARS:
            raise PackError(
                f"pack prompt text for {'/'.join(segments)} is {total} characters; "
                f"the limit is {MAX_SELECTION_PROMPT_CHARS}"
            )
        return PackSelection(
            citation_path="/".join(segments),
            selected=selected,
            readers=_resolve_readers(selected),
        )

    def _load_order(self, matched: Mapping[str, int]) -> list[str]:
        """Type order, then parent before child, then id.

        A dependency always matches where its dependent matches (checked at
        load), so it is in ``matched``. It must also come first. When the
        fixed order puts a dependent before its dependency, the two rules
        contradict each other for this target and the selection is refused.
        """

        def key(pack_id: str) -> tuple[int, int, str]:
            pack = self._packs[pack_id]
            return (PACK_TYPES.index(pack.type), matched[pack_id], pack_id)

        ordered: list[str] = []
        remaining = sorted(matched, key=key)
        while remaining:
            pack_id = next(
                candidate
                for candidate in remaining
                if all(
                    dependency_id in ordered
                    for dependency_id in self._packs[candidate].depends_on
                )
            )
            ordered.append(pack_id)
            remaining.remove(pack_id)
        ranks = [key(pack_id)[:2] for pack_id in ordered]
        if ranks != sorted(ranks):
            raise PackError(
                "the dependencies of the selected packs contradict the load "
                f"order (parent before child): {', '.join(ordered)}"
            )
        return ordered


def _resolve_readers(selected: tuple[SelectedPack, ...]) -> Mapping[str, str]:
    readers: dict[str, str] = {}
    for capability in READER_CAPABILITIES_V1:
        ranked = sorted(
            (
                (
                    _READER_TYPE_RANK[item.pack.type],
                    item.matched_prefix_length,
                    item.pack.id,
                )
                for item in selected
                if capability in item.pack.reader_provides
            ),
            reverse=True,
        )
        if not ranked:
            continue
        if len(ranked) > 1 and ranked[0][:2] == ranked[1][:2]:
            raise PackError(
                f"packs {ranked[1][2]} and {ranked[0][2]} both read "
                f"{capability} for this target with equal precedence"
            )
        readers[capability] = ranked[0][2]
    return readers


def _require_mapping(value: object, where: str, keys: frozenset[str]) -> dict:
    if not isinstance(value, dict):
        raise PackError(f"{where} must be a mapping")
    unknown = sorted(str(key) for key in value if key not in keys)
    if unknown:
        raise PackError(f"{where} has unknown fields: {', '.join(unknown)}")
    return value


def _string_list(value: object, where: str, *, allow_empty: bool) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise PackError(f"{where} must be a list of strings")
    if not value and not allow_empty:
        raise PackError(f"{where} must not be empty")
    if len(set(value)) != len(value):
        raise PackError(f"{where} has a duplicate entry")
    return tuple(value)


def _open_flags(*, directory: bool) -> int:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    if directory:
        flags |= getattr(os, "O_DIRECTORY", 0)
    return flags


def _read_limited(descriptor: int, limit: int, name: str) -> bytes:
    chunks: list[bytes] = []
    size = 0
    while size <= limit:
        chunk = os.read(descriptor, limit + 1 - size)
        if not chunk:
            break
        chunks.append(chunk)
        size += len(chunk)
    if size > limit:
        raise PackError(f"{name} is larger than {limit} bytes")
    return b"".join(chunks)


def _entry_names(
    directory_fd: int, remaining: int, where: str, limit: int
) -> list[str]:
    """The sorted entry names of an open directory, or refuse over the limit."""
    names: list[str] = []
    with os.scandir(directory_fd) as entries:
        for entry in entries:
            if len(names) >= remaining:
                raise PackError(f"{where} has more than {limit} entries")
            names.append(entry.name)
    return sorted(names)


def _open_child(name: str, directory_fd: int) -> int:
    """Open one entry of an open directory without following a link.

    O_NONBLOCK keeps the open of a named pipe from waiting for a writer; the
    type check on the descriptor then refuses the pipe. It does not change
    the read of a regular file.
    """
    try:
        return os.open(
            name,
            _open_flags(directory=False) | getattr(os, "O_NONBLOCK", 0),
            dir_fd=directory_fd,
        )
    except OSError as error:
        raise PackError(f"{name} is a symbolic link or cannot be opened") from error


def _read_snapshot(pack_fd: int) -> dict[str, bytes]:
    """Read every file of an open pack directory once: path to content.

    Validation, the prompt text and the hash all use this one snapshot, so
    the recorded identity is the identity of the bytes that were used. Each
    entry is opened without following a link, relative to its already open
    directory, and its type is checked on the open descriptor. Bytecode
    (``__pycache__/*.pyc``) is the only content that is left out; any other
    entry in a ``__pycache__`` directory refuses the pack. Every entry
    counts toward the entry limit, and the kept bytes toward the byte limit.
    """
    files: dict[str, bytes] = {}
    budget = {"entries": _MAX_PACK_ENTRIES, "bytes": _MAX_PACK_BYTES}

    def walk(directory_fd: int, relative: PurePosixPath, depth: int) -> None:
        if depth > _MAX_PACK_DEPTH:
            raise PackError("the pack directory is nested too deeply")
        bytecode = relative.name == _BYTECODE_DIR_NAME
        names = _entry_names(
            directory_fd, budget["entries"], "the pack", _MAX_PACK_ENTRIES
        )
        budget["entries"] -= len(names)
        for name in names:
            path = relative / name
            child_fd = _open_child(name, directory_fd)
            try:
                mode = os.fstat(child_fd).st_mode
                if stat.S_ISDIR(mode):
                    if bytecode:
                        raise PackError(f"{path} is not bytecode")
                    walk(child_fd, path, depth + 1)
                elif not stat.S_ISREG(mode):
                    raise PackError(f"{path} is not a regular file")
                elif bytecode:
                    if not name.endswith(".pyc"):
                        raise PackError(f"{path} is not bytecode")
                else:
                    limit = (
                        _MAX_PACK_YAML_BYTES
                        if str(path) == "pack.yaml"
                        else _MAX_PACK_FILE_BYTES
                    )
                    content = _read_limited(child_fd, limit, str(path))
                    budget["bytes"] -= len(content)
                    if budget["bytes"] < 0:
                        raise PackError(
                            f"the pack is larger than {_MAX_PACK_BYTES} bytes"
                        )
                    files[str(path)] = content
            finally:
                os.close(child_fd)

    walk(pack_fd, PurePosixPath(), 0)
    return files


def _snapshot_sha256(files: Mapping[str, bytes]) -> str:
    """Hash of a snapshot: each sorted relative path, then its content."""
    digest = hashlib.sha256()
    for relative in sorted(files):
        for part in (relative.encode("utf-8"), files[relative]):
            digest.update(len(part).to_bytes(8, "big"))
            digest.update(part)
    return digest.hexdigest()


def _snapshot_text(files: Mapping[str, bytes], name: str) -> str:
    if name not in files:
        raise PackError(f"{name} is not in the pack")
    return files[name].decode("utf-8")


def load_pack(directory: Path) -> Pack:
    """Load and validate one pack directory.

    The parent of ``directory`` is the caller's trusted location. The pack
    directory itself, and everything in it, is opened without following a
    link.
    """
    try:
        parent_fd = os.open(directory.parent, _open_flags(directory=True))
    except OSError as error:
        raise PackError(f"pack {directory.name}: cannot open its parent") from error
    try:
        return _load_pack_at(directory.name, parent_fd)
    finally:
        os.close(parent_fd)


def _load_pack_at(name: str, root_fd: int) -> Pack:
    try:
        pack_fd = _open_child(name, root_fd)
        try:
            if not stat.S_ISDIR(os.fstat(pack_fd).st_mode):
                raise PackError("not a directory")
            return _load_pack(name, _read_snapshot(pack_fd))
        finally:
            os.close(pack_fd)
    except PackError as error:
        raise PackError(f"pack {name}: {error}") from error
    except (OSError, UnicodeError, yaml.YAMLError) as error:
        raise PackError(f"pack {name}: cannot read: {error}") from error


def _load_pack(directory_name: str, files: Mapping[str, bytes]) -> Pack:
    try:
        document = yaml.load(  # noqa: S506 - a SafeLoader subclass
            _snapshot_text(files, "pack.yaml"), Loader=_UniqueKeyLoader
        )
    except (RecursionError, ValueError) as error:
        raise PackError(f"pack.yaml cannot be parsed: {error}") from error
    data = _require_mapping(document, "pack.yaml", _TOP_KEYS)
    missing = sorted(_REQUIRED_TOP_KEYS - data.keys())
    if missing:
        raise PackError(f"pack.yaml lacks required fields: {', '.join(missing)}")
    if data["schema"] != PACK_SCHEMA:
        raise PackError(f"schema must be {PACK_SCHEMA}")

    pack_id = data["id"]
    if not isinstance(pack_id, str) or not _ID_RE.fullmatch(pack_id):
        raise PackError("id must be lower-case words joined by '-'")
    if pack_directory_name(pack_id) != directory_name:
        raise PackError(
            f"id {pack_id} belongs in directory {pack_directory_name(pack_id)}"
        )
    pack_type = data["type"]
    if pack_type not in PACK_TYPES:
        raise PackError(f"type must be one of: {', '.join(PACK_TYPES)}")
    version = data["version"]
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise PackError("version must be a positive integer")

    selectors = _require_mapping(
        data["selectors"], "selectors", frozenset({"citation_prefixes"})
    )
    prefixes = tuple(
        normalize_citation_path(prefix)
        for prefix in _string_list(
            selectors.get("citation_prefixes"),
            "selectors.citation_prefixes",
            allow_empty=False,
        )
    )
    if len(set(prefixes)) != len(prefixes):
        raise PackError("selectors.citation_prefixes has a duplicate entry")

    depends_on = _string_list(
        data.get("depends_on", []), "depends_on", allow_empty=True
    )
    if pack_id in depends_on:
        raise PackError("a pack cannot depend on itself")
    owners = _string_list(data["owners"], "owners", allow_empty=False)
    for owner in owners:
        if not _OWNER_RE.fullmatch(owner):
            raise PackError(f"owner {owner!r} is not an account handle")

    prompt_text = ""
    if "prompt" in data:
        prompt = _require_mapping(
            data["prompt"], "prompt", frozenset({"file", "max_chars"})
        )
        file_name = prompt.get("file")
        if not isinstance(file_name, str) or not _FILE_NAME_RE.fullmatch(file_name):
            raise PackError("prompt.file must be a .md file name in the pack")
        max_chars = prompt.get("max_chars")
        if (
            isinstance(max_chars, bool)
            or not isinstance(max_chars, int)
            or not 1 <= max_chars <= MAX_PACK_PROMPT_CHARS
        ):
            raise PackError(
                f"prompt.max_chars must be from 1 to {MAX_PACK_PROMPT_CHARS}"
            )
        prompt_text = _snapshot_text(files, file_name)
        if "\r" in prompt_text:
            raise PackError(f"{file_name} must use LF line endings")
        if not prompt_text.strip():
            raise PackError(f"{file_name} is empty")
        if len(prompt_text) > max_chars:
            raise PackError(
                f"{file_name} is {len(prompt_text)} characters; "
                f"prompt.max_chars is {max_chars}"
            )

    reader_module: str | None = None
    reader_provides: tuple[str, ...] = ()
    if "reader" in data:
        reader = _require_mapping(
            data["reader"], "reader", frozenset({"module", "provides"})
        )
        module = reader.get("module")
        if not isinstance(module, str) or not _MODULE_RE.fullmatch(module):
            raise PackError("reader.module must be a module name in the pack")
        if f"{module}.py" not in files:
            raise PackError(f"reader module {module}.py is not in the pack")
        reader_module = module
        reader_provides = _string_list(
            reader.get("provides"), "reader.provides", allow_empty=False
        )
        unknown = sorted(set(reader_provides) - set(READER_CAPABILITIES_V1))
        if unknown:
            raise PackError(f"reader.provides has unknown capabilities: {unknown}")

    checks = _string_list(data.get("checks", []), "checks", allow_empty=True)
    check_prefix = f"pack:{pack_id}/"
    for check_id in checks:
        if not check_id.startswith(check_prefix) or not _ID_RE.fullmatch(
            check_id[len(check_prefix) :]
        ):
            raise PackError(f"check id {check_id!r} must be {check_prefix}<name>")

    suite = data.get("suite")
    if suite is not None:
        if (
            not isinstance(suite, str)
            or not re.fullmatch(r"cases/[a-z][a-z0-9_-]*\.yaml", suite)
            or suite not in files
        ):
            raise PackError("suite must be an existing cases/<name>.yaml file")

    return Pack(
        id=pack_id,
        type=pack_type,
        version=version,
        citation_prefixes=prefixes,
        depends_on=depends_on,
        prompt_text=prompt_text,
        reader_module=reader_module,
        reader_provides=reader_provides,
        checks=checks,
        suite=suite,
        owners=owners,
        sha256=_snapshot_sha256(files),
    )


def builtin_packs_root() -> Path:
    """Where the shipped packs live: ``axiom_encode/packs`` in the same wheel."""
    return Path(__file__).resolve().parent / "packs"


def load_registry(root: Path | None = None) -> PackRegistry:
    """Load every pack under ``root`` (default: the shipped packs).

    Every directory under the root is a pack, except the root's own
    ``__pycache__``. The only file allowed in the root is ``__init__.py``.
    A directory without a valid ``pack.yaml`` refuses the registry; nothing
    is skipped. The root is opened once, and every pack is opened relative
    to that descriptor, so a later change of the root path changes nothing.
    """
    base = builtin_packs_root() if root is None else root
    try:
        root_fd = os.open(base, _open_flags(directory=True))
    except OSError as error:
        raise PackError("the packs root is not a directory") from error
    try:
        if not stat.S_ISDIR(os.fstat(root_fd).st_mode):
            raise PackError("the packs root is not a directory")
        packs: list[Pack] = []
        for name in _entry_names(
            root_fd, _MAX_ROOT_ENTRIES, "the packs root", _MAX_ROOT_ENTRIES
        ):
            child_fd = _open_child(name, root_fd)
            try:
                mode = os.fstat(child_fd).st_mode
            finally:
                os.close(child_fd)
            if stat.S_ISDIR(mode):
                if name != _BYTECODE_DIR_NAME:
                    packs.append(_load_pack_at(name, root_fd))
            elif not stat.S_ISREG(mode) or name not in _ROOT_FILE_NAMES:
                raise PackError(f"{name} does not belong in the packs root")
    except OSError as error:
        raise PackError(f"the packs root cannot be read: {error}") from error
    finally:
        os.close(root_fd)
    return PackRegistry(tuple(packs))
