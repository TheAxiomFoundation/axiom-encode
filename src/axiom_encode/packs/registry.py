"""The pack registry: reviewed, target-scoped additions to the closed core.

A pack is a directory beside this module that holds a ``pack.yaml`` (schema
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
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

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
_SEGMENT_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_FILE_NAME_RE = re.compile(r"[a-z][a-z0-9_]*\.md")
_MODULE_RE = re.compile(r"[a-z][a-z0-9_]*")
_OWNER_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?")
_IGNORED_DIR_NAMES = frozenset({"__pycache__"})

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
    # 0 for a pack that is selected only as a dependency.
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
    """Split a corpus citation path into segments, or refuse it."""
    if not isinstance(citation_path, str):
        raise PackError("a citation path must be a string")
    text = citation_path.strip().strip("/")
    if not text:
        raise PackError("a citation path must not be empty")
    segments = tuple(text.split("/"))
    for segment in segments:
        if segment in {".", ".."} or not _SEGMENT_RE.fullmatch(segment):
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
        state: dict[str, int] = {}

        def visit(pack_id: str, trail: tuple[str, ...]) -> None:
            if state.get(pack_id) == 2:
                return
            if state.get(pack_id) == 1:
                cycle = " -> ".join((*trail[trail.index(pack_id) :], pack_id))
                raise PackError(f"pack dependency cycle: {cycle}")
            state[pack_id] = 1
            for dependency_id in self._packs[pack_id].depends_on:
                visit(dependency_id, (*trail, pack_id))
            state[pack_id] = 2

        for pack_id in self._packs:
            visit(pack_id, ())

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
        chosen = set(matched)
        pending = list(matched)
        while pending:
            for dependency_id in self._packs[pending.pop()].depends_on:
                if dependency_id not in chosen:
                    chosen.add(dependency_id)
                    pending.append(dependency_id)

        ordered = self._load_order(chosen, matched)
        selected = tuple(
            SelectedPack(self._packs[pack_id], matched.get(pack_id, 0))
            for pack_id in ordered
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

    def _load_order(self, chosen: set[str], matched: Mapping[str, int]) -> list[str]:
        """Type order, parent before child, id; a dependency always first."""

        def key(pack_id: str) -> tuple[int, int, str]:
            pack = self._packs[pack_id]
            return (PACK_TYPES.index(pack.type), matched.get(pack_id, 0), pack_id)

        ordered: list[str] = []
        placed: set[str] = set()

        def place(pack_id: str) -> None:
            if pack_id in placed:
                return
            placed.add(pack_id)
            for dependency_id in sorted(self._packs[pack_id].depends_on, key=key):
                place(dependency_id)
            ordered.append(pack_id)

        for pack_id in sorted(chosen, key=key):
            place(pack_id)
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


def _read_regular_file(path: Path, limit: int) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise PackError(f"{path.name} is not a regular file")
    data = path.read_bytes()
    if len(data) > limit:
        raise PackError(f"{path.name} is larger than {limit} bytes")
    return data


def _pack_sha256(directory: Path) -> str:
    """Hash of every file of the pack: sorted relative path, then content."""
    digest = hashlib.sha256()
    entries: list[tuple[str, Path]] = []
    stack = [directory]
    while stack:
        current = stack.pop()
        for child in sorted(current.iterdir()):
            if child.is_symlink():
                raise PackError(f"{child.name} is a symbolic link")
            if child.is_dir():
                if child.name not in _IGNORED_DIR_NAMES:
                    stack.append(child)
            elif child.is_file():
                entries.append((child.relative_to(directory).as_posix(), child))
            else:
                raise PackError(f"{child.name} is not a regular file")
    for relative, path in sorted(entries):
        content = _read_regular_file(path, _MAX_PACK_FILE_BYTES)
        for part in (relative.encode("utf-8"), content):
            digest.update(len(part).to_bytes(8, "big"))
            digest.update(part)
    return digest.hexdigest()


def load_pack(directory: Path) -> Pack:
    """Load and validate one pack directory."""
    name = directory.name
    try:
        return _load_pack(directory)
    except PackError as error:
        raise PackError(f"pack {name}: {error}") from error
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as error:
        raise PackError(f"pack {name}: cannot read: {error}") from error


def _load_pack(directory: Path) -> Pack:
    if directory.is_symlink() or not directory.is_dir():
        raise PackError("not a directory")
    raw = _read_regular_file(directory / "pack.yaml", _MAX_PACK_YAML_BYTES)
    data = _require_mapping(
        yaml.load(raw.decode("utf-8"), Loader=_UniqueKeyLoader),  # noqa: S506
        "pack.yaml",
        _TOP_KEYS,
    )
    missing = sorted(_REQUIRED_TOP_KEYS - data.keys())
    if missing:
        raise PackError(f"pack.yaml lacks required fields: {', '.join(missing)}")
    if data["schema"] != PACK_SCHEMA:
        raise PackError(f"schema must be {PACK_SCHEMA}")

    pack_id = data["id"]
    if not isinstance(pack_id, str) or not _ID_RE.fullmatch(pack_id):
        raise PackError("id must be lower-case words joined by '-'")
    if pack_directory_name(pack_id) != directory.name:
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
        prompt_text = _read_regular_file(
            directory / file_name, _MAX_PACK_FILE_BYTES
        ).decode("utf-8")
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
        if (
            not (directory / f"{module}.py").is_file()
            or (directory / f"{module}.py").is_symlink()
        ):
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
            or not (directory / suite).is_file()
            or (directory / suite).is_symlink()
            or (directory / "cases").is_symlink()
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
        sha256=_pack_sha256(directory),
    )


def builtin_packs_root() -> Path:
    """Where the shipped packs live: beside this module, in the same wheel."""
    return Path(__file__).resolve().parent


def load_registry(root: Path | None = None) -> PackRegistry:
    """Load every pack under ``root`` (default: the shipped packs).

    Every directory under the root is a pack. A directory without a valid
    ``pack.yaml`` refuses the registry; nothing is skipped.
    """
    base = builtin_packs_root() if root is None else root
    if not base.is_dir():
        raise PackError("the packs root is not a directory")
    packs: list[Pack] = []
    for child in sorted(base.iterdir()):
        if child.name in _IGNORED_DIR_NAMES:
            continue
        if child.is_symlink():
            raise PackError(f"{child.name} is a symbolic link")
        if child.is_dir():
            packs.append(load_pack(child))
    return PackRegistry(tuple(packs))
