"""Source-hash pinning, staleness checking, and provenance stamping.

RuleSpec modules ground to legal text through
``module.source_verification.corpus_citation_path``. The helpers here add
the mechanical half of that grounding:

- :func:`resolved_source_verification_block` resolves a citation and pins the
  complete stored body, including when encoding used a child slice.
- :func:`provenance_block` builds the ``module.encoding_provenance`` block
  recording the encoder version, model, and run id in module content.
- :func:`check_staleness` recomputes pinned hashes against a local corpus
  checkout and reports every module whose source text no longer matches.

All corpus reads delegate to :mod:`axiom_encode.corpus_resolver`, keeping
generation, validation, proof checking, and staleness on one release-aware
resolution path.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import os
import re
import stat
from pathlib import Path
from typing import Iterable, Iterator, NamedTuple, Sequence

import yaml

from axiom_encode.constants import (
    RULESPEC_ATOMIC_MODULE_ROOTS,
    RULESPEC_COMPOSITION_SPEC_ROOT,
    RULESPEC_FILE_SUFFIX,
    RULESPEC_TEST_FILE_SUFFIX,
)
from axiom_encode.corpus_resolver import (
    CorpusResolutionError,
    InvalidCorpusCitationError,
    LocalCorpusRelease,
    require_canonical_corpus_citation_path,
    resolve_local_corpus_source,
)
from axiom_encode.repo_routing import (
    canonical_rulespec_root_identity,
    is_composition_policy_repo_root,
)
from axiom_encode.source_numbers import (
    SourceNumberIndex,
    compare_excerpt_numbers,
    following_amount,
    other_amounts,
)
from axiom_encode.toolchain import load_rulespec_local_corpus_release


class PinnedModule(NamedTuple):
    """A module that declares ``source_verification.source_sha256``."""

    module_path: Path
    citation_path: str | None
    pinned_sha: str


class StaleModule(NamedTuple):
    """A pinned module whose corpus text no longer matches its pin.

    ``current_sha`` is ``None`` when the pinned provision text cannot be
    found in the corpus checkout (including pins that declare no
    ``corpus_citation_path``), which is itself a staleness signal: the pin
    can no longer be verified. ``resolution_error`` preserves the explicit
    fail-closed reason, including active-release ambiguity.
    """

    module_path: Path
    pinned_sha: str
    current_sha: str | None
    resolution_error: str | None = None


class RuleSpecScanError(RuntimeError):
    """A candidate RuleSpec file that could not be inspected safely."""

    def __init__(self, module_path: Path, reason: str) -> None:
        self.module_path = module_path
        self.reason = reason
        super().__init__(f"{module_path}: {reason}")


class _UniqueKeySafeLoader(yaml.SafeLoader):
    """Safe YAML loader that rejects duplicate mapping keys."""


_MAX_RULESPEC_YAML_BYTES = 4 * 1024 * 1024
_MAX_RULESPEC_SCAN_YAML_BYTES = 128 * 1024 * 1024
_MAX_RULESPEC_SCAN_ENTRIES = 100_000
_MAX_RULESPEC_SCAN_DEPTH = 128
_MAX_YAML_TOKENS = 100_000
_MAX_YAML_NODES = 50_000
_MAX_YAML_DEPTH = 128
_MAX_YAML_ALIASES = 1_024
_YAML_MERGE_TAG = "tag:yaml.org,2002:merge"
_IGNORED_RULESPEC_SCAN_NAMES = frozenset(
    {
        ".git",
        ".mypy_cache",
        ".nox",
        ".pytest_cache",
        ".ruff_cache",
        ".tox",
        ".venv",
        "_axiom",
        "__pycache__",
        "node_modules",
        "venv",
    }
)
_DIRECTORY_OPEN_FLAGS = (
    os.O_RDONLY
    | getattr(os, "O_CLOEXEC", 0)
    | getattr(os, "O_DIRECTORY", 0)
    | getattr(os, "O_NOFOLLOW", 0)
)
_FILE_OPEN_FLAGS = (
    os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
)


def _construct_unique_mapping(
    loader: _UniqueKeySafeLoader,
    node: yaml.MappingNode,
    deep: bool = False,
) -> dict[object, object]:
    """Construct a mapping without PyYAML's last-key-wins behavior."""
    mapping: dict[object, object] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        try:
            duplicate = key in mapping
        except TypeError as exc:
            raise yaml.constructor.ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                "found an unhashable key",
                key_node.start_mark,
            ) from exc
        if duplicate:
            raise yaml.constructor.ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                f"found duplicate key {key!r}",
                key_node.start_mark,
            )
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeySafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


class _ScanBudget:
    """Mutable entry counter shared by descriptor-relative traversal."""

    def __init__(self) -> None:
        self.entries = 0
        self.yaml_bytes = 0


def _stat_identity(file_stat: os.stat_result) -> tuple[int, int]:
    return file_stat.st_dev, file_stat.st_ino


def _stable_stat_fields(file_stat: os.stat_result) -> tuple[int, ...]:
    """Fields that must remain stable while a file or directory is scanned."""
    return (
        file_stat.st_dev,
        file_stat.st_ino,
        file_stat.st_mode,
        file_stat.st_size,
        file_stat.st_mtime_ns,
        file_stat.st_ctime_ns,
    )


def _read_bounded_regular_file(
    directory_fd: int,
    name: str,
    path: Path,
    expected_stat: os.stat_result,
    budget: _ScanBudget,
) -> str:
    """Read one stable regular file without following a replaced symlink."""
    try:
        file_fd = os.open(name, _FILE_OPEN_FLAGS, dir_fd=directory_fd)
    except OSError as exc:
        raise RuleSpecScanError(
            path,
            f"could not securely open candidate RuleSpec YAML: {exc}",
        ) from exc
    try:
        opened_stat = os.fstat(file_fd)
        if not stat.S_ISREG(opened_stat.st_mode):
            raise RuleSpecScanError(
                path, "candidate RuleSpec YAML is not a regular file"
            )
        if _stat_identity(opened_stat) != _stat_identity(expected_stat):
            raise RuleSpecScanError(
                path,
                "candidate RuleSpec YAML changed while it was being opened",
            )
        if opened_stat.st_size > _MAX_RULESPEC_YAML_BYTES:
            raise RuleSpecScanError(
                path,
                "candidate RuleSpec YAML exceeds the "
                f"{_MAX_RULESPEC_YAML_BYTES}-byte scan limit",
            )
        if budget.yaml_bytes + opened_stat.st_size > _MAX_RULESPEC_SCAN_YAML_BYTES:
            raise RuleSpecScanError(
                path,
                "candidate RuleSpec YAML exceeds the aggregate "
                f"{_MAX_RULESPEC_SCAN_YAML_BYTES}-byte scan limit",
            )

        chunks: list[bytes] = []
        bytes_read = 0
        while True:
            chunk = os.read(
                file_fd,
                min(64 * 1024, _MAX_RULESPEC_YAML_BYTES + 1 - bytes_read),
            )
            if not chunk:
                break
            chunks.append(chunk)
            bytes_read += len(chunk)
            if bytes_read > _MAX_RULESPEC_YAML_BYTES:
                raise RuleSpecScanError(
                    path,
                    "candidate RuleSpec YAML exceeds the "
                    f"{_MAX_RULESPEC_YAML_BYTES}-byte scan limit",
                )

        final_stat = os.fstat(file_fd)
        if (
            _stable_stat_fields(final_stat) != _stable_stat_fields(opened_stat)
            or bytes_read != final_stat.st_size
        ):
            raise RuleSpecScanError(
                path,
                "candidate RuleSpec YAML changed while it was being read",
            )
        budget.yaml_bytes += bytes_read
    finally:
        os.close(file_fd)

    try:
        return b"".join(chunks).decode("utf-8")
    except UnicodeError as exc:
        raise RuleSpecScanError(
            path,
            f"candidate RuleSpec is not valid UTF-8: {exc}",
        ) from exc


def _iter_yaml_sources_in_directory(
    directory_fd: int,
    directory_path: Path,
    budget: _ScanBudget,
    depth: int,
    scan_root: Path,
    layout: str,
) -> Iterator[tuple[Path, str]]:
    """Yield YAML sources through a symlink-free descriptor-relative walk."""
    if depth > _MAX_RULESPEC_SCAN_DEPTH:
        raise RuleSpecScanError(
            directory_path,
            "RuleSpec directory tree exceeds the "
            f"{_MAX_RULESPEC_SCAN_DEPTH}-level limit",
        )
    before_stat = os.fstat(directory_fd)
    entries: list[os.DirEntry[str]] = []
    try:
        with os.scandir(directory_fd) as scanner:
            for entry in scanner:
                if entry.name in _IGNORED_RULESPEC_SCAN_NAMES:
                    continue
                budget.entries += 1
                if budget.entries > _MAX_RULESPEC_SCAN_ENTRIES:
                    raise RuleSpecScanError(
                        directory_path / entry.name,
                        "RuleSpec scan exceeds the "
                        f"{_MAX_RULESPEC_SCAN_ENTRIES}-entry limit",
                    )
                entries.append(entry)
    except OSError as exc:
        raise RuleSpecScanError(
            directory_path,
            f"could not enumerate RuleSpec directory: {exc}",
        ) from exc
    entries.sort(key=lambda entry: entry.name)

    for entry in entries:
        entry_path = directory_path / entry.name
        if _is_canonical_composition_spec_directory(
            scan_root,
            entry_path,
            layout=layout,
        ):
            continue
        try:
            entry_stat = entry.stat(follow_symlinks=False)
        except OSError as exc:
            raise RuleSpecScanError(
                entry_path,
                f"could not inspect RuleSpec path: {exc}",
            ) from exc

        mode = entry_stat.st_mode
        is_yaml = entry.name.endswith((RULESPEC_FILE_SUFFIX, ".yml"))
        is_companion = entry.name.endswith(RULESPEC_TEST_FILE_SUFFIX)
        if stat.S_ISLNK(mode):
            if is_yaml:
                raise RuleSpecScanError(
                    entry_path,
                    "YAML symlinks are not permitted inside a RuleSpec scan root",
                )
            # Match pathlib's non-following traversal semantics for unrelated
            # repository/runtime symlinks without allowing a YAML file escape.
            continue
        if is_yaml and not stat.S_ISREG(mode):
            raise RuleSpecScanError(
                entry_path,
                "YAML paths must be regular files",
            )
        if stat.S_ISDIR(mode):
            try:
                child_fd = os.open(
                    entry.name,
                    _DIRECTORY_OPEN_FLAGS,
                    dir_fd=directory_fd,
                )
            except OSError as exc:
                raise RuleSpecScanError(
                    entry_path,
                    f"could not securely open RuleSpec directory: {exc}",
                ) from exc
            try:
                opened_stat = os.fstat(child_fd)
                if not stat.S_ISDIR(opened_stat.st_mode) or _stat_identity(
                    opened_stat
                ) != _stat_identity(entry_stat):
                    raise RuleSpecScanError(
                        entry_path,
                        "RuleSpec directory changed while it was being opened",
                    )
                yield from _iter_yaml_sources_in_directory(
                    child_fd,
                    entry_path,
                    budget,
                    depth + 1,
                    scan_root,
                    layout,
                )
            finally:
                os.close(child_fd)
        elif is_yaml and not is_companion:
            yield (
                entry_path,
                _read_bounded_regular_file(
                    directory_fd,
                    entry.name,
                    entry_path,
                    entry_stat,
                    budget,
                ),
            )

    after_stat = os.fstat(directory_fd)
    if _stable_stat_fields(after_stat) != _stable_stat_fields(before_stat):
        raise RuleSpecScanError(
            directory_path,
            "RuleSpec directory changed while it was being scanned",
        )


def _iter_rulespec_yaml_sources(
    rulespec_root: Path,
    *,
    layout: str,
) -> Iterator[tuple[Path, str]]:
    """Validate ``rulespec_root`` and securely enumerate its YAML files."""
    root = Path(rulespec_root)
    try:
        expected_stat = os.lstat(root)
    except OSError as exc:
        raise RuleSpecScanError(
            root,
            f"could not inspect RuleSpec root: {exc}",
        ) from exc
    if stat.S_ISLNK(expected_stat.st_mode):
        raise RuleSpecScanError(root, "RuleSpec root must not be a symlink")
    if not stat.S_ISDIR(expected_stat.st_mode):
        raise RuleSpecScanError(root, "RuleSpec root must be a directory")
    try:
        root_fd = os.open(root, _DIRECTORY_OPEN_FLAGS)
    except OSError as exc:
        raise RuleSpecScanError(
            root,
            f"could not securely open RuleSpec root: {exc}",
        ) from exc
    try:
        opened_stat = os.fstat(root_fd)
        if not stat.S_ISDIR(opened_stat.st_mode) or _stat_identity(
            opened_stat
        ) != _stat_identity(expected_stat):
            raise RuleSpecScanError(
                root,
                "RuleSpec root changed while it was being opened",
            )
        try:
            yield from _iter_yaml_sources_in_directory(
                root_fd,
                root,
                _ScanBudget(),
                0,
                root,
                layout,
            )
        except RecursionError as exc:
            raise RuleSpecScanError(
                root,
                "RuleSpec directory tree exceeds the safe recursion limit",
            ) from exc
    finally:
        os.close(root_fd)


def _rulespec_scan_root_layout(root: Path) -> str:
    """Return the one canonical layout represented by a scan root."""

    if canonical_rulespec_root_identity(root) is not None:
        return "jurisdiction"
    if is_composition_policy_repo_root(root):
        return "country"
    raise RuleSpecScanError(
        root,
        "RuleSpec scan root must be an exact canonical country checkout or "
        "jurisdiction content root (rulespec-<country>/<jurisdiction>)",
    )


def _is_canonical_rulespec_module_path(
    root: Path,
    path: Path,
    *,
    layout: str,
) -> bool:
    """Return whether ``path`` occupies one of the four atomic module roots."""

    try:
        relative = path.relative_to(root)
    except ValueError:
        return False
    if layout == "jurisdiction":
        return (
            len(relative.parts) >= 2
            and relative.parts[0] in RULESPEC_ATOMIC_MODULE_ROOTS
        )
    if layout == "country":
        return (
            len(relative.parts) >= 3
            and relative.parts[1] in RULESPEC_ATOMIC_MODULE_ROOTS
            and canonical_rulespec_root_identity(root / relative.parts[0]) is not None
        )
    return False


def _is_canonical_composition_spec_directory(
    root: Path,
    path: Path,
    *,
    layout: str,
) -> bool:
    """Identify ProgramSpec roots lexically during the secure directory walk."""

    try:
        relative = path.relative_to(root)
    except ValueError:
        return False
    if layout == "jurisdiction":
        return relative.parts == (RULESPEC_COMPOSITION_SPEC_ROOT,)
    if layout != "country":
        return False
    if relative.parts == (RULESPEC_COMPOSITION_SPEC_ROOT,):
        return True
    if len(relative.parts) != 2:
        return False
    country = root.name.removeprefix("rulespec-")
    jurisdiction, source_root = relative.parts
    return (
        source_root == RULESPEC_COMPOSITION_SPEC_ROOT
        and re.fullmatch(rf"{re.escape(country)}(?:-[a-z0-9]+)*", jurisdiction)
        is not None
    )


def _plural_corpus_citation_path_locations(payload: object) -> list[str]:
    """Return every retired plural corpus-source field in a parsed RuleSpec."""

    locations: list[str] = []
    seen: set[int] = set()
    stack: list[tuple[str, object]] = [("$", payload)]
    while stack:
        location, value = stack.pop()
        if isinstance(value, (dict, list)):
            identity = id(value)
            if identity in seen:
                continue
            seen.add(identity)
        if isinstance(value, dict):
            for key, item in value.items():
                child = f"{location}.{key}"
                if key == "corpus_citation_paths":
                    locations.append(child)
                stack.append((child, item))
        elif isinstance(value, list):
            stack.extend(
                (f"{location}[{index}]", item) for index, item in enumerate(value)
            )
    return sorted(locations)


def _validate_yaml_tokens(source: str, path: Path) -> None:
    """Apply token, nesting, and alias budgets before YAML composition."""
    starts = (
        yaml.tokens.BlockMappingStartToken,
        yaml.tokens.BlockSequenceStartToken,
        yaml.tokens.FlowMappingStartToken,
        yaml.tokens.FlowSequenceStartToken,
    )
    ends = (
        yaml.tokens.BlockEndToken,
        yaml.tokens.FlowMappingEndToken,
        yaml.tokens.FlowSequenceEndToken,
    )
    depth = 0
    alias_count = 0
    anchor_count = 0
    try:
        for token_count, token in enumerate(
            yaml.scan(source, Loader=yaml.SafeLoader),
            start=1,
        ):
            if token_count > _MAX_YAML_TOKENS:
                raise RuleSpecScanError(
                    path,
                    f"candidate YAML exceeds the {_MAX_YAML_TOKENS}-token limit",
                )
            if isinstance(token, starts):
                depth += 1
                if depth > _MAX_YAML_DEPTH:
                    raise RuleSpecScanError(
                        path,
                        f"candidate YAML exceeds the {_MAX_YAML_DEPTH}-level limit",
                    )
            elif isinstance(token, ends):
                depth -= 1
            if isinstance(token, yaml.tokens.AliasToken):
                alias_count += 1
                if alias_count > _MAX_YAML_ALIASES:
                    raise RuleSpecScanError(
                        path,
                        f"candidate YAML exceeds the {_MAX_YAML_ALIASES}-alias limit",
                    )
            elif isinstance(token, yaml.tokens.AnchorToken):
                anchor_count += 1
                if anchor_count > _MAX_YAML_ALIASES:
                    raise RuleSpecScanError(
                        path,
                        f"candidate YAML exceeds the {_MAX_YAML_ALIASES}-anchor limit",
                    )
    except yaml.YAMLError as exc:
        raise RuleSpecScanError(
            path,
            f"could not parse candidate RuleSpec YAML: {exc}",
        ) from exc


def _validate_yaml_node_graph(
    root_node: yaml.Node | None,
    path: Path,
    *,
    reject_merges: bool = False,
) -> None:
    """Reject cyclic aliases, optionally reject merges, and bound YAML nodes."""
    if root_node is None:
        return
    visited: set[int] = set()
    active: set[int] = set()
    stack: list[tuple[yaml.Node, int, bool]] = [(root_node, 1, False)]
    node_count = 0
    while stack:
        node, depth, exiting = stack.pop()
        identity = id(node)
        if exiting:
            active.remove(identity)
            visited.add(identity)
            continue
        if identity in active:
            raise RuleSpecScanError(path, "recursive YAML aliases are not permitted")
        if identity in visited:
            continue
        node_count += 1
        if node_count > _MAX_YAML_NODES:
            raise RuleSpecScanError(
                path,
                f"candidate YAML exceeds the {_MAX_YAML_NODES}-node limit",
            )
        if depth > _MAX_YAML_DEPTH:
            raise RuleSpecScanError(
                path,
                f"candidate YAML exceeds the {_MAX_YAML_DEPTH}-level limit",
            )
        active.add(identity)
        stack.append((node, depth, True))
        children: list[yaml.Node] = []
        if isinstance(node, yaml.MappingNode):
            for key_node, value_node in node.value:
                if reject_merges and key_node.tag == _YAML_MERGE_TAG:
                    raise RuleSpecScanError(
                        path,
                        "YAML merge keys are not permitted in RuleSpec scans",
                    )
                children.extend((key_node, value_node))
        elif isinstance(node, yaml.SequenceNode):
            children.extend(node.value)
        stack.extend((child, depth + 1, False) for child in reversed(children))


def _compose_bounded_yaml(source: str, path: Path) -> yaml.Node | None:
    """Compose one bounded YAML document without constructing Python values."""
    _validate_yaml_tokens(source, path)
    try:
        root_node = yaml.compose(source, Loader=yaml.SafeLoader)
    except (yaml.YAMLError, RecursionError) as exc:
        raise RuleSpecScanError(
            path,
            f"could not parse candidate RuleSpec YAML: {exc}",
        ) from exc
    _validate_yaml_node_graph(root_node, path)
    return root_node


def source_text_sha256(source_text: str) -> str:
    """SHA-256 hex digest of provision text, exactly as stored (UTF-8)."""
    return hashlib.sha256(source_text.encode("utf-8")).hexdigest()


def resolved_source_verification_block(
    release: LocalCorpusRelease,
    citation_path: str,
) -> dict[str, str]:
    """Resolve ``citation_path`` and pin the complete stored corpus body.

    The requested citation is retained in the block while the hash covers the
    complete selected row (or composed descendant body), matching
    :func:`check_staleness` exactly.
    """

    citation_path = require_canonical_corpus_citation_path(citation_path)
    resolved = resolve_local_corpus_source(citation_path, release)
    return {
        "corpus_citation_path": citation_path,
        "source_sha256": resolved.stored_body_sha256,
    }


def provenance_block(model: str, run_id: str) -> dict[str, str]:
    """Build a ``module.encoding_provenance`` block for the current encoder."""
    return {
        "encoder": f"axiom-encode/{_encoder_version()}",
        "model": model,
        "run_id": run_id,
    }


def _encoder_version() -> str:
    try:
        from axiom_encode import __version__
    except ImportError:  # pragma: no cover - the package always ships one
        return "unknown"
    return __version__


def iter_pinned_modules(rulespec_root: Path) -> Iterator[PinnedModule]:
    """Yield every module, marking missing source hashes for explicit reporting.

    Explicit ``*.test.yaml`` companions are not RuleSpec
    modules and are intentionally skipped. Candidate module files fail closed:
    an unreadable file, malformed YAML, or duplicate mapping key raises
    :class:`RuleSpecScanError` instead of being mistaken for an unpinned file.
    """
    root = Path(rulespec_root)
    layout = _rulespec_scan_root_layout(root)
    for path, source in _iter_rulespec_yaml_sources(
        root,
        layout=layout,
    ):
        scanned = _scan_rulespec_module_source(root, path, source, layout=layout)
        if scanned is not None:
            yield scanned.pinned


class ScannedModule(NamedTuple):
    """One scanned RuleSpec module and its parsed YAML payload."""

    pinned: PinnedModule
    payload: dict


class ModuleScanResult(NamedTuple):
    """A per-file scan outcome: a module, or the reason one file was refused."""

    module_path: Path
    scanned: ScannedModule | None
    error: RuleSpecScanError | None


def iter_scanned_modules_keep_going(
    rulespec_root: Path,
) -> Iterator[ModuleScanResult]:
    """Yield every module like :func:`iter_pinned_modules`, but per file.

    A refused candidate file is yielded with its :class:`RuleSpecScanError`
    instead of ending the scan, so one oversized or retired-field file cannot
    hide every other module from a report. Traversal-level refusals (a
    noncanonical root, a symlinked YAML, a tree that changes while it is read)
    still raise, because they make the whole scan untrustworthy.
    """
    root = Path(rulespec_root)
    layout = _rulespec_scan_root_layout(root)
    for path, source in _iter_rulespec_yaml_sources(
        root,
        layout=layout,
    ):
        try:
            scanned = _scan_rulespec_module_source(root, path, source, layout=layout)
        except RuleSpecScanError as exc:
            yield ModuleScanResult(path, None, exc)
            continue
        if scanned is not None:
            yield ModuleScanResult(path, scanned, None)


def _scan_rulespec_module_source(
    root: Path,
    path: Path,
    source: str,
    *,
    layout: str,
) -> ScannedModule | None:
    """Inspect one candidate YAML file; ``None`` when it declares no module."""
    canonical_path = _is_canonical_rulespec_module_path(
        root,
        path,
        layout=layout,
    )
    if path.suffix == ".yml" and canonical_path:
        raise RuleSpecScanError(
            path,
            "RuleSpec files must use the canonical .yaml extension; .yml is removed",
        )
    root_node = _compose_bounded_yaml(source, path)
    if not isinstance(root_node, yaml.MappingNode):
        return None
    if any(key_node.tag == _YAML_MERGE_TAG for key_node, _ in root_node.value):
        raise RuleSpecScanError(
            path,
            "a top-level YAML merge key could hide a RuleSpec module",
        )
    if not any(
        isinstance(key_node, yaml.ScalarNode) and key_node.value == "module"
        for key_node, _ in root_node.value
    ):
        # A RuleSpec checkout can contain valid YAML metadata such as bulk
        # worklists. Inspect the syntax, but reserve module validation for
        # documents that actually declare a top-level ``module`` key.
        return None
    if path.suffix != RULESPEC_FILE_SUFFIX:
        raise RuleSpecScanError(
            path,
            "RuleSpec files must use the canonical .yaml extension; .yml is removed",
        )
    if not canonical_path:
        raise RuleSpecScanError(
            path,
            "RuleSpec module is outside the canonical "
            "rulespec-<country>/<jurisdiction>/<content-root> layout",
        )
    _validate_yaml_node_graph(root_node, path, reject_merges=True)
    try:
        payload = yaml.load(source, Loader=_UniqueKeySafeLoader)
    except (yaml.YAMLError, RecursionError) as exc:
        raise RuleSpecScanError(
            path,
            f"could not parse candidate RuleSpec YAML: {exc}",
        ) from exc
    if not isinstance(payload, dict):
        raise RuleSpecScanError(path, "candidate RuleSpec root must be a mapping")
    plural_locations = _plural_corpus_citation_path_locations(payload)
    if plural_locations:
        raise RuleSpecScanError(
            path,
            "retired corpus_citation_paths field is not supported: "
            + ", ".join(plural_locations[:5]),
        )
    module = payload.get("module")
    if not isinstance(module, dict):
        raise RuleSpecScanError(
            path,
            "candidate RuleSpec module must be a mapping",
        )
    if "source_verification" not in module:
        return ScannedModule(PinnedModule(path, None, "<missing>"), payload)
    verification = module["source_verification"]
    if not isinstance(verification, dict):
        raise RuleSpecScanError(
            path,
            "module.source_verification must be a mapping",
        )
    if "source_sha256" not in verification:
        citation_path = _validated_persisted_citation_path(
            path,
            verification.get("corpus_citation_path"),
        )
        return ScannedModule(PinnedModule(path, citation_path, "<missing>"), payload)
    raw_sha = verification["source_sha256"]
    if isinstance(raw_sha, str):
        pinned_sha = raw_sha
    elif raw_sha is None:
        pinned_sha = "<null>"
    else:
        # Keep ``PinnedModule``'s existing three-field tuple API while
        # preserving the fact that this YAML value was not a string.
        # The wrapper is intentionally outside the valid digest alphabet,
        # so ``check_staleness`` can fail closed without source resolution.
        pinned_sha = f"<non-string {type(raw_sha).__name__}: {raw_sha!r}>"
    citation_path = _validated_persisted_citation_path(
        path,
        verification.get("corpus_citation_path"),
    )
    return ScannedModule(PinnedModule(path, citation_path, pinned_sha), payload)


def _validated_persisted_citation_path(
    module_path: Path,
    value: object,
) -> str | None:
    """Return one byte-exact machine identity or reject its alternate spelling."""

    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise RuleSpecScanError(
            module_path,
            "module.source_verification.corpus_citation_path must be a non-empty "
            "canonical string",
        )
    try:
        return require_canonical_corpus_citation_path(value)
    except InvalidCorpusCitationError as exc:
        raise RuleSpecScanError(module_path, str(exc)) from exc


def _check_pinned_modules_staleness(
    pinned_modules: Iterable[PinnedModule],
    release: LocalCorpusRelease,
) -> list[StaleModule]:
    """Check already-scanned pins against the active corpus release."""
    # Staleness is judged against the checkout as it is now, not rows another
    # operation on this release already verified and cached.
    release = release.with_fresh_reads()
    stale: list[StaleModule] = []
    for pinned in pinned_modules:
        module_path = pinned.module_path
        citation_path = pinned.citation_path
        pinned_sha = pinned.pinned_sha
        if re.fullmatch(r"[0-9a-f]{64}", pinned_sha) is None:
            reason = (
                "module does not pin module.source_verification.source_sha256"
                if pinned_sha == "<missing>"
                else "module.source_verification.source_sha256 must be exactly "
                "64 lowercase hexadecimal characters"
            )
            stale.append(
                StaleModule(
                    module_path,
                    pinned_sha,
                    None,
                    reason,
                )
            )
            continue
        current_sha: str | None = None
        resolution_error: str | None = None
        if citation_path is not None:
            try:
                resolved = resolve_local_corpus_source(
                    citation_path,
                    release,
                )
            except CorpusResolutionError as exc:
                resolution_error = f"{type(exc).__name__}: {exc}"
            else:
                current_sha = resolved.stored_body_sha256
        else:
            resolution_error = "module does not declare corpus_citation_path"
        if current_sha != pinned_sha:
            stale.append(
                StaleModule(
                    module_path,
                    pinned_sha,
                    current_sha,
                    resolution_error,
                )
            )
    return stale


def check_staleness(
    rulespec_root: Path,
    release: LocalCorpusRelease,
) -> list[StaleModule]:
    """Report every pinned module whose corpus text no longer matches.

    Returns ``(module_path, pinned_sha, current_sha, resolution_error)`` tuples for each
    module declaring ``source_verification.source_sha256`` whose recomputed
    hash differs from the pin. The current hash is the resolver's full stored-body
    digest, even when the requested citation resolves to a slice of a parent row.
    ``current_sha`` is ``None`` when the pinned provision cannot be resolved;
    ``resolution_error`` records the fail-closed reason, including ambiguity.
    Modules whose hashes still match are omitted. Candidate RuleSpec scan
    failures raise :class:`RuleSpecScanError` so callers cannot mistake an
    incomplete scan for a clean result.
    """
    return _check_pinned_modules_staleness(
        iter_pinned_modules(rulespec_root),
        release,
    )


EXCERPT_FOUND = "found"
EXCERPT_NOT_FOUND = "not_found"
EXCERPT_UNRESOLVED = "unresolved"
EXCERPT_STATUSES = (EXCERPT_FOUND, EXCERPT_NOT_FOUND, EXCERPT_UNRESOLVED)
_NEAREST_TEXT_MAX_WORDS = 40
_NEAREST_SENTENCE_SPLIT = re.compile(r"(?<=[.;:])\s+|\n+|\s*●\s*")
_LOOSE_CHARACTERS = str.maketrans(
    {
        "‘": "'",
        "’": "'",
        "‚": "'",
        "‛": "'",
        "“": '"',
        "”": '"',
        "„": '"',
        "‟": '"',
        "‐": "-",
        "‑": "-",
        "‒": "-",
        "–": "-",
        "—": "-",
        "―": "-",
        "−": "-",
        "­": None,
    }
)
_LOOSE_ELLIPSIS = re.compile(r"\s*(?:\.\s*\.\s*\.|…)\s*")


class ExcerptCheck(NamedTuple):
    """One proof-atom excerpt of an unpinned module, checked against a release.

    ``status`` is the validator's verdict: ``found`` when its excerpt test
    accepts the excerpt in the resolved text, ``not_found`` when it does not,
    and ``unresolved`` when the citation path no longer resolves.

    The other fields are report-only annotations:

    - ``nearest_text``: for ``not_found``, the closest stretch of the current
      text (at most 40 words).
    - ``number_changed``: for ``not_found``, a piece of the excerpt (split
      at ``;`` and ``...``) aligns with the source on its words (amounts,
      locators, line numbers and footnote marks between words do not break
      the alignment; up to three leading label words may be dropped; at the
      edges amounts are read in order from the words) and one of its money,
      percent or quantity values is absent, at the same place, from every
      occurrence of the piece's words (185% -> 200 percent; a bare table
      cell counts as money). An amount printed elsewhere in the unit does
      not count. Dates, years, citations,
      section references, list markers and label or code digits are never
      compared. ``number_changes`` lists (excerpt, source) amounts.
    - ``number_changed_low_confidence``: the same, for an excerpt with a
      ``...`` gap.
    - ``loose_match``: for ``not_found``, the excerpt is in the text once
      case, quotation marks, dashes, soft hyphens, line structure and
      ``...`` gaps are ignored, so the finding is about quoting, not about
      text that is gone.
    - ``other_amounts``: for ``found``, another alignment of the whole
      excerpt in the same source record prints different amounts (an old
      and a new limit side by side), as (excerpt, source) pairs.
    - ``following_number``: for ``found`` excerpts that end on a word, the
      amount printed directly after the excerpt.
    """

    module_path: Path
    rule: str | None
    atom_path: str | None
    citation_path: str
    field: str
    excerpt: str
    status: str
    nearest_text: str | None = None
    resolution_error: str | None = None
    number_changed: bool = False
    loose_match: bool = False
    other_amounts: tuple[tuple[str, str], ...] = ()
    following_number: str | None = None
    number_changed_low_confidence: bool = False
    number_changes: tuple[tuple[str, str], ...] = ()


def module_excerpt_atoms(
    payload: dict,
) -> list[tuple[str | None, str | None, str, str, str]]:
    """``(rule, atom_path, citation_path, field, excerpt)`` per proof excerpt.

    Reads exactly the rule proof atoms and evidence fields that proof
    validation authenticates; an atom without a citation path has nothing to
    check against a release and is skipped.
    """
    from axiom_encode.harness.proof_validator import (
        proof_source_evidence_texts,
        rule_proof_atoms,
    )

    atoms: list[tuple[str | None, str | None, str, str, str]] = []
    rules = payload.get("rules")
    for rule in rules if isinstance(rules, list) else ():
        if not isinstance(rule, dict):
            continue
        name = rule.get("name")
        for atom in rule_proof_atoms(rule):
            source = atom.get("source")
            if not isinstance(source, dict):
                continue
            citation_path = str(source.get("corpus_citation_path") or "").strip()
            if not citation_path:
                continue
            atom_path = atom.get("path")
            for field, excerpt in proof_source_evidence_texts(source):
                atoms.append(
                    (
                        name if isinstance(name, str) else None,
                        atom_path if isinstance(atom_path, str) else None,
                        citation_path,
                        field,
                        excerpt,
                    )
                )
    return atoms


def source_sentences(source_text: str) -> tuple[str, ...]:
    """Split resolved source text into the sentences nearest-text search reads.

    Callers checking many excerpts of one unit compute this once per
    citation path and pass it to :func:`nearest_source_text`.
    """
    from axiom_encode.corpus_resolver import split_proof_evidence_text

    return tuple(
        sentence
        for segment in split_proof_evidence_text(source_text)
        for sentence in _NEAREST_SENTENCE_SPLIT.split(segment)
        if sentence.split()
    )


_NEAREST_ANCHOR_WORDS = 3
_NEAREST_MAX_ANCHORS = 400
_NEAREST_FULL_SCAN_BELOW = 0.5


def _nearest_word_key(word: str) -> str:
    return re.sub(r"[\W_]+", "", word.casefold())


class NearestTextIndex:
    """Sentences of one source text and where each word occurs, built once.

    Nearest-text search scores only windows around the excerpt's rarest
    words in this text, so its cost does not grow with paragraph length.
    """

    def __init__(self, sentences: Sequence[str]) -> None:
        self.words = [sentence.split() for sentence in sentences]
        self.positions: dict[str, list[tuple[int, int]]] = {}
        for sentence_index, words in enumerate(self.words):
            for word_index, word in enumerate(words):
                key = _nearest_word_key(word)
                if key:
                    self.positions.setdefault(key, []).append(
                        (sentence_index, word_index)
                    )

    @classmethod
    def from_text(cls, source_text: str) -> "NearestTextIndex":
        return cls(source_sentences(source_text))


def nearest_source_text(
    excerpt: str,
    source_text: str,
    *,
    index: NearestTextIndex | None = None,
) -> str | None:
    """The stretch of ``source_text`` closest to ``excerpt`` (bounded length).

    Candidates are the sentences, or excerpt-length windows (plus two words)
    of longer sentences, that contain one of the excerpt's three rarest words
    in this text, at most 400 occurrences. They are scored by character
    similarity; ties keep the first candidate in source order. When the best
    bounded score is below 0.5 (the rarest words can all sit in another
    sentence), every sentence and window is scored instead. ``None`` when
    the text has no words.
    """
    target = " ".join(excerpt.split()).casefold()
    if not target:
        return None
    if index is None:
        index = NearestTextIndex.from_text(source_text)
    width = len(target.split()) + 2
    keys = list(
        dict.fromkeys(
            key
            for key in (_nearest_word_key(word) for word in target.split())
            if key in index.positions
        )
    )
    keys.sort(key=lambda key: len(index.positions[key]))
    anchors = sorted(
        {
            position
            for key in keys[:_NEAREST_ANCHOR_WORDS]
            for position in index.positions[key]
        }
    )[:_NEAREST_MAX_ANCHORS]
    candidates: dict[tuple[int, int], None] = {}
    for sentence_index, word_index in anchors:
        words = index.words[sentence_index]
        if len(words) <= width + 2:
            candidates[(sentence_index, 0)] = None
            continue
        first = max(0, word_index - width + 1)
        last = min(word_index, len(words) - width)
        for start in range(first, last + 1):
            candidates[(sentence_index, start)] = None
    best, best_score = _best_nearest_candidate(target, index, width, sorted(candidates))
    if best_score < _NEAREST_FULL_SCAN_BELOW:
        # The rarest words can all sit in another sentence; a weak bounded
        # result falls back to scoring every candidate.
        every = [
            (sentence_index, start)
            for sentence_index, words in enumerate(index.words)
            for start in (
                range(len(words) - width + 1) if len(words) > width + 2 else (0,)
            )
            if words
        ]
        best, best_score = _best_nearest_candidate(target, index, width, every)
    if best is None:
        return None
    return " ".join(best.split()[:_NEAREST_TEXT_MAX_WORDS])


def _best_nearest_candidate(
    target: str,
    index: NearestTextIndex,
    width: int,
    candidates: Sequence[tuple[int, int]],
) -> tuple[str | None, float]:
    """The highest-scoring candidate window, first in source order on ties."""
    import difflib

    best: str | None = None
    best_score = 0.0
    for sentence_index, start in candidates:
        words = index.words[sentence_index]
        if len(words) <= width + 2:
            candidate = " ".join(words)
        else:
            candidate = " ".join(words[start : start + width])
        score = difflib.SequenceMatcher(
            None, target, candidate.casefold(), autojunk=False
        ).ratio()
        if score > best_score:
            best, best_score = candidate, score
    return best, best_score


def _loose_view(text: str) -> str:
    return " ".join(text.translate(_LOOSE_CHARACTERS).casefold().split())


def excerpt_loose_match(excerpt: str, source_text: str) -> bool:
    """Whether the excerpt is in the text once quoting differences are ignored.

    Ignores case, quotation-mark and dash forms, soft hyphens, line and
    paragraph structure, surrounding quotation marks and end punctuation,
    and treats ``...`` as a gap: each fragment must appear, in order. This
    never changes a status; it only labels a ``not_found`` excerpt.
    """
    view = _loose_view(excerpt).strip(" \"'.,;:")
    fragments = [
        fragment.strip(" \"'.,;:")
        for fragment in _LOOSE_ELLIPSIS.split(view)
        if fragment.strip(" \"'.,;:")
    ]
    if not fragments:
        return False
    text = _loose_view(source_text)
    position = 0
    for fragment in fragments:
        found = text.find(fragment, position)
        if found < 0:
            return False
        position = found + len(fragment)
    return True


def check_excerpt_drift(
    scanned_modules: Iterable[ScannedModule],
    release: LocalCorpusRelease,
) -> list[ExcerptCheck]:
    """Check each unpinned module's proof excerpts against ``release``.

    Only modules without a ``source_sha256`` key are checked here; pinned
    modules are judged by their hash. The resolver and the excerpt test are
    the ones proof validation uses (``proof_evidence_text`` and
    ``source_contains_proof_evidence``), so ``not_found`` means the module
    would fail ``proof:source-evidence/not-found`` against this release.
    Every excerpt is returned, including ``found`` ones, so callers can
    report denominators.

    Known false negatives: an excerpt stays ``found`` when the unit keeps
    the old sentence and adds a new one in other words ("Effective March 1,
    2026, the limit is 200 percent"), or when the excerpt stops before the
    number that changed. ``other_amounts`` and ``following_number`` show
    the structurally matchable part of those cases; the rest is not
    detected.
    """
    from axiom_encode.harness.proof_validator import (
        source_contains_proof_evidence,
    )

    release = release.with_fresh_reads()
    texts: dict[str, tuple[str | None, str | None]] = {}
    nearest_indexes: dict[str, NearestTextIndex] = {}
    number_indexes: dict[str, SourceNumberIndex] = {}
    checks: list[ExcerptCheck] = []
    for scanned in scanned_modules:
        if scanned.pinned.pinned_sha != "<missing>":
            continue
        for rule, atom_path, citation_path, field, excerpt in module_excerpt_atoms(
            scanned.payload
        ):
            if citation_path not in texts:
                try:
                    resolved = resolve_local_corpus_source(citation_path, release)
                except CorpusResolutionError as exc:
                    texts[citation_path] = (None, f"{type(exc).__name__}: {exc}")
                else:
                    texts[citation_path] = (resolved.proof_evidence_text, None)
            text, error = texts[citation_path]
            common = (
                scanned.pinned.module_path,
                rule,
                atom_path,
                citation_path,
                field,
                excerpt,
            )
            if text is None:
                checks.append(
                    ExcerptCheck(*common, EXCERPT_UNRESOLVED, resolution_error=error)
                )
            elif source_contains_proof_evidence(
                source_text=text, evidence_text=excerpt
            ):
                if citation_path not in number_indexes:
                    number_indexes[citation_path] = SourceNumberIndex.from_text(text)
                numbers = number_indexes[citation_path]
                checks.append(
                    ExcerptCheck(
                        *common,
                        EXCERPT_FOUND,
                        other_amounts=other_amounts(excerpt, numbers),
                        following_number=following_amount(excerpt, numbers),
                    )
                )
            else:
                if citation_path not in nearest_indexes:
                    nearest_indexes[citation_path] = NearestTextIndex.from_text(text)
                if citation_path not in number_indexes:
                    number_indexes[citation_path] = SourceNumberIndex.from_text(text)
                comparison = compare_excerpt_numbers(
                    excerpt, number_indexes[citation_path]
                )
                checks.append(
                    ExcerptCheck(
                        *common,
                        EXCERPT_NOT_FOUND,
                        nearest_text=nearest_source_text(
                            excerpt, text, index=nearest_indexes[citation_path]
                        ),
                        number_changed=comparison.changed
                        and not comparison.low_confidence,
                        number_changed_low_confidence=comparison.changed
                        and comparison.low_confidence,
                        number_changes=comparison.changes,
                        loose_match=excerpt_loose_match(excerpt, text),
                    )
                )
    return checks


def _relative_report_path(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def _run_excerpt_staleness_report(args: argparse.Namespace) -> int:
    """Report mode: hash pins plus excerpt drift for unpinned modules.

    Exit 0 when the report was produced (findings or not), 1 with
    ``--strict`` when there is any finding, and 2 when no trustworthy report
    could be produced (traversal refusal or release binding failure).
    """
    import json

    root = Path(args.rulespec_root)
    try:
        results = list(iter_scanned_modules_keep_going(root))
    except RuleSpecScanError as exc:
        print(f"ERROR {exc.module_path}")
        print(f"  error   {exc.reason}")
        return 2
    try:
        release = load_rulespec_local_corpus_release(root, args.corpus_path)
    except (CorpusResolutionError, ValueError) as exc:
        print(f"ERROR corpus release: {type(exc).__name__}: {exc}")
        return 2

    scanned = [result.scanned for result in results if result.scanned is not None]
    scan_errors = [result for result in results if result.error is not None]
    pinned = [item.pinned for item in scanned if item.pinned.pinned_sha != "<missing>"]
    stale = _check_pinned_modules_staleness(pinned, release)
    excerpts = check_excerpt_drift(scanned, release)

    unpinned = [item for item in scanned if item.pinned.pinned_sha == "<missing>"]
    excerpt_module_paths = {check.module_path for check in excerpts}
    status_counts = {status: 0 for status in EXCERPT_STATUSES}
    for check in excerpts:
        status_counts[check.status] += 1
    drifted_modules = sorted(
        {check.module_path for check in excerpts if check.status != EXCERPT_FOUND}
    )
    not_found = [check for check in excerpts if check.status == EXCERPT_NOT_FOUND]
    number_changed = [check for check in not_found if check.number_changed]
    number_changed_low = [
        check for check in not_found if check.number_changed_low_confidence
    ]
    loose = [check for check in not_found if check.loose_match]
    other_number = [
        check
        for check in excerpts
        if check.status == EXCERPT_FOUND and check.other_amounts
    ]
    summary = {
        "modules_scanned": len(scanned),
        "modules_refused_by_scan": len(scan_errors),
        "modules_with_source_sha256": len(pinned),
        "modules_with_stale_source_sha256": len(stale),
        "modules_without_source_sha256": len(unpinned),
        "unpinned_modules_with_excerpts": len(excerpt_module_paths),
        "unpinned_modules_without_excerpts": len(unpinned) - len(excerpt_module_paths),
        "excerpts_checked": len(excerpts),
        "excerpts_by_status": status_counts,
        "not_found_loose_match": len(loose),
        "not_found_number_changed": len(number_changed),
        "not_found_number_changed_low_confidence": len(number_changed_low),
        "found_with_other_number": len(other_number),
        "unpinned_modules_with_drift": len(drifted_modules),
        "unpinned_modules_with_not_found": len(
            {check.module_path for check in not_found}
        ),
        "unpinned_modules_with_text_gone": len(
            {check.module_path for check in not_found if not check.loose_match}
        ),
        "unpinned_modules_with_number_changed": len(
            {check.module_path for check in number_changed}
        ),
        "unpinned_modules_with_number_changed_low_confidence": len(
            {check.module_path for check in number_changed_low}
        ),
        "unpinned_modules_with_unresolved": len(
            {
                check.module_path
                for check in excerpts
                if check.status == EXCERPT_UNRESOLVED
            }
        ),
    }
    report = {
        "schema": "axiom.source_staleness.report/v1",
        "corpus_release": release.name,
        "corpus_release_content_sha256": release.content_sha256,
        "summary": summary,
        "stale_source_sha256": [
            {
                "module": _relative_report_path(entry.module_path, root),
                "pinned_sha256": entry.pinned_sha,
                "current_sha256": entry.current_sha,
                "resolution_error": entry.resolution_error,
            }
            for entry in stale
        ],
        "excerpt_findings": [
            {
                "module": _relative_report_path(check.module_path, root),
                "rule": check.rule,
                "atom_path": check.atom_path,
                "citation_path": check.citation_path,
                "field": check.field,
                "excerpt": check.excerpt,
                "status": check.status,
                "nearest_text": check.nearest_text,
                "number_changed": check.number_changed,
                "number_changed_low_confidence": check.number_changed_low_confidence,
                "number_changes": [list(pair) for pair in check.number_changes],
                "loose_match": check.loose_match,
                "resolution_error": check.resolution_error,
            }
            for check in excerpts
            if check.status != EXCERPT_FOUND
        ],
        "found_annotations": [
            {
                "module": _relative_report_path(check.module_path, root),
                "rule": check.rule,
                "atom_path": check.atom_path,
                "citation_path": check.citation_path,
                "excerpt": check.excerpt,
                "other_amounts": [list(pair) for pair in check.other_amounts],
                "following_number": check.following_number,
            }
            for check in excerpts
            if check.status == EXCERPT_FOUND
            and (check.other_amounts or check.following_number is not None)
        ],
        "scan_refusals": [
            {
                "module": _relative_report_path(result.module_path, root),
                "reason": result.error.reason,
            }
            for result in scan_errors
        ],
    }
    if args.report_json is not None:
        Path(args.report_json).write_text(
            json.dumps(report, indent=2, sort_keys=False) + "\n",
            encoding="utf-8",
        )

    for entry in stale:
        print(f"STALE {_relative_report_path(entry.module_path, root)}")
        print(f"  pinned  {entry.pinned_sha}")
        print(f"  current {entry.current_sha or '<provision text not found>'}")
        if entry.resolution_error is not None:
            print(f"  error   {entry.resolution_error}")
    for finding in report["excerpt_findings"]:
        if finding["status"] == EXCERPT_UNRESOLVED:
            label = "UNRESOLVED"
        elif finding["number_changed"]:
            label = "NUMBER"
        elif finding["number_changed_low_confidence"]:
            label = "NUMBER?"
        elif finding["loose_match"]:
            label = "QUOTING"
        else:
            label = "DRIFT"
        print(f"{label} {finding['module']} {finding['citation_path']}")
        print(f"  excerpt {finding['excerpt']}")
        if finding["nearest_text"] is not None:
            print(f"  nearest {finding['nearest_text']}")
        for old, new in finding["number_changes"]:
            print(f"  amount  {old} -> {new}")
        if finding["resolution_error"] is not None:
            print(f"  error   {finding['resolution_error']}")
    for refusal in report["scan_refusals"]:
        print(f"REFUSED {refusal['module']}")
        print(f"  error   {refusal['reason']}")
    print(f"Source staleness report against corpus release {release.name!r}:")
    print(f"  {len(stale)} of {len(pinned)} module(s) with source_sha256 are stale.")
    print(
        f"  {len(drifted_modules)} of {len(excerpt_module_paths)} unpinned "
        "module(s) with excerpts have an excerpt that is not found or does not "
        "resolve "
        f"({status_counts[EXCERPT_NOT_FOUND]} not found, "
        f"{status_counts[EXCERPT_UNRESOLVED]} unresolved, "
        f"{status_counts[EXCERPT_FOUND]} found)."
    )
    print(
        f"  Of the {status_counts[EXCERPT_NOT_FOUND]} not found: "
        f"{len(number_changed)} keep the words with a different amount "
        f"({summary['unpinned_modules_with_number_changed']} module(s)), "
        f"{len(number_changed_low)} more only across a '...' gap "
        f"({summary['unpinned_modules_with_number_changed_low_confidence']} "
        "module(s)), "
        f"{len(loose)} match once quoting differences are ignored."
    )
    print(
        f"  {len(other_number)} found excerpt(s) share their words with a "
        "different amount elsewhere in the same source record."
    )
    print(
        f"  {summary['unpinned_modules_without_excerpts']} unpinned module(s) "
        "have no excerpt to check."
    )
    print(f"  {len(scan_errors)} candidate file(s) were refused by the scan.")
    has_findings = bool(stale or drifted_modules or scan_errors)
    return 1 if args.strict and has_findings else 0


def run_check_source_staleness(argv: Sequence[str] | None = None) -> int:
    """CLI for ``axiom-encode check-source-staleness``."""
    parser = argparse.ArgumentParser(
        prog="axiom-encode check-source-staleness",
        description=(
            "Recompute module.source_verification.source_sha256 pins against "
            "a local corpus checkout and report modules whose source text "
            "changed."
        ),
    )
    parser.add_argument(
        "--rulespec-root",
        required=True,
        type=Path,
        help="Root of a jurisdiction RuleSpec checkout to scan for pinned modules.",
    )
    parser.add_argument(
        "--corpus-path",
        dest="corpus_path",
        required=True,
        type=Path,
        help="Root of a canonical local axiom-corpus checkout.",
    )
    parser.add_argument(
        "--excerpts",
        action="store_true",
        help=(
            "Report mode: also check every module without source_sha256 by "
            "its proof-atom excerpts against the pinned release, with the "
            "validator's excerpt test (found / not_found / unresolved). "
            "not_found excerpts are labelled number_changed (a piece of the "
            "excerpt aligns and one of its money/percent/quantity values is "
            "absent at the same place from every occurrence of its words; "
            "dates, citations, codes and list "
            "markers are not compared), number_changed_low_confidence (excerpt "
            "with a '...' gap) or loose_match (quoting only). A flag means the "
            "quoted and corpus texts disagree, not that the rule is wrong. Not "
            "detected: a unit that keeps the old sentence and adds the new "
            "limit in other words, an excerpt that stops before the number "
            "that changed (see found_annotations), a changed date or citation, "
            "and an old amount another occurrence of the same words still "
            "prints at the same place. Exits 0 "
            "with findings unless --strict."
        ),
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        default=None,
        help="With --excerpts, write the machine-readable report to this path.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="With --excerpts, exit 1 when the report has any finding.",
    )
    parser.add_argument(
        "--corpus-release-public-key",
        default=None,
        help=(
            "With --excerpts, verify the pinned release with this "
            "verification-only public key (base64) instead of a protected "
            "signing broker, as `axiom-encode ci` does."
        ),
    )
    parser.add_argument(
        "--corpus-release-retired-public-key",
        action="append",
        default=[],
        help="With --corpus-release-public-key, a retired key that still verifies.",
    )
    args = parser.parse_args(argv)
    excerpt_only = (
        args.report_json is not None
        or args.strict
        or args.corpus_release_public_key is not None
        or args.corpus_release_retired_public_key
    )
    if excerpt_only and not args.excerpts:
        parser.error(
            "--report-json, --strict and the public-key options require --excerpts"
        )
    if args.corpus_release_retired_public_key and not args.corpus_release_public_key:
        parser.error(
            "--corpus-release-retired-public-key requires --corpus-release-public-key"
        )
    if args.excerpts:
        if args.corpus_release_public_key is None:
            return _run_excerpt_staleness_report(args)
        from axiom_encode.toolchain import local_corpus_release_verification

        with contextlib.ExitStack() as stack:
            try:
                stack.enter_context(
                    local_corpus_release_verification(
                        args.corpus_release_public_key,
                        retired_public_keys=args.corpus_release_retired_public_key,
                    )
                )
            except ValueError as exc:
                print(f"ERROR corpus release key: {type(exc).__name__}: {exc}")
                return 2
            return _run_excerpt_staleness_report(args)

    try:
        pinned = list(iter_pinned_modules(args.rulespec_root))
    except RuleSpecScanError as exc:
        print(f"ERROR {exc.module_path}")
        print(f"  error   {exc.reason}")
        return 1

    try:
        release = load_rulespec_local_corpus_release(
            args.rulespec_root,
            args.corpus_path,
        )
    except (CorpusResolutionError, ValueError) as exc:
        print(f"ERROR corpus release: {type(exc).__name__}: {exc}")
        return 1

    if not pinned:
        print(f"No RuleSpec modules found under {args.rulespec_root}.")
        return 0

    stale = _check_pinned_modules_staleness(pinned, release)
    if not stale:
        print(
            f"All {len(pinned)} pinned module(s) match corpus release {release.name!r}."
        )
        return 0

    for entry in stale:
        current = entry.current_sha or "<provision text not found>"
        print(f"STALE {entry.module_path}")
        print(f"  pinned  {entry.pinned_sha}")
        print(f"  current {current}")
        if entry.resolution_error is not None:
            print(f"  error   {entry.resolution_error}")
    print(f"{len(stale)} of {len(pinned)} pinned module(s) are stale.")
    return 1
