"""Conservative repository dependencies for incremental waiver audits.

The validator reads more than an import graph: upstream placement checks
index all atomic modules in the current and ancestor jurisdictions. These
search dependencies remain broad until the validator itself stops reading
them. Changed paths also stand in for absent members of those searches, so
deleting or introducing a module cannot evade selection.
"""

from __future__ import annotations

import hashlib
import locale
import os
import re
import stat
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

from axiom_encode.constants import (
    RULESPEC_ATOMIC_MODULE_ROOTS,
    RULESPEC_COMPOSITION_SPEC_ROOT,
)
from axiom_encode.harness.dependency_stubs import UnsafeRulespecContextPath
from axiom_encode.harness.rule_names_above_and_below import modules_above
from axiom_encode.harness.validator_pipeline import (
    _candidate_rulespec_repo_roots,
    _candidate_upstream_rulespec_roots,
    _executable_rule_facts,
    _extract_import_items_from_content,
    _normalize_rulespec_dependency_roots,
    _normalize_rulespec_import_path_static,
    _parse_rulespec_target,
    _reject_rulespec_checkout_symlinks,
    _rulespec_import_file_candidates_static,
    _rulespec_import_prefix_static,
    _rulespec_resolution_cache_scope,
    _safe_load_unique_keys,
)
from axiom_encode.program_slots import (
    checkout_and_target,
    program_slots,
    programs_for_target,
)
from axiom_encode.repo_routing import (
    _canonical_country_checkout_name,
    _git_config_input_paths,
    _git_identity_input_paths,
    _GitProbeError,
    _nearest_git_boundary,
    _rulespec_routing_cache_scope,
    find_policy_repo_root,
    jurisdiction_subdir_names,
    monorepo_checkout_name,
)
from axiom_encode.reviewed_unit_rows import CLASSIFICATION_ROOT
from axiom_encode.scan_memo import ParseOutcome
from axiom_encode.validation_waiver_existence_trace import (
    AddedPath,
    ExistenceTrace,
    added_path,
    existence_reasons,
    load_existence_trace,
)
from axiom_encode.validation_waivers import (
    DEFAULT_WAIVER_PATH,
    JURISDICTION_RE,
    WaiverSchemaError,
    _contains_control_or_format,
    _module_path,
)

_AliasKey = tuple[object, ...]


@dataclass(frozen=True)
class WaiverAuditScope:
    scope: str
    paths: tuple[str, ...]
    reasons: dict[str, list[str]]
    fallback_reason: str | None = None


class _PathAliases:
    """Compare paths in one fixed tree without losing filesystem aliases."""

    def __init__(self):
        self.identities: dict[Path, tuple[int, int] | None] = {}

    def identity(self, path: Path) -> tuple[int, int] | None:
        path = Path(os.path.abspath(path))
        if path not in self.identities:
            try:
                info = path.stat()
            except (FileNotFoundError, NotADirectoryError):
                identity = None
            else:
                if not info.st_ino:
                    raise ValueError("filesystem did not provide a path identity")
                identity = (info.st_dev, info.st_ino)
            self.identities[path] = identity
        return self.identities[path]

    def same(self, left: Path, right: Path) -> bool:
        left_identity = self.identity(left)
        right_identity = self.identity(right)
        if left_identity is not None and right_identity is not None:
            return left_identity == right_identity
        # An absent resolver candidate can use a different spelling from an
        # existing changed file. Over-selection on case-sensitive trees is safe.
        return os.path.abspath(left).casefold() == os.path.abspath(right).casefold()

    def within(self, path: Path, parent: Path) -> bool:
        return any(self.same(ancestor, parent) for ancestor in (path, *path.parents))

    def key(self, path: Path) -> _AliasKey:
        """Return the key that ``same`` compares an existing path with.

        A present path is its filesystem identity and an absent path is its
        case-folded spelling. ``same(existing, other)`` holds exactly when
        ``key(other)`` is one of ``existing_keys(existing)``.
        """

        identity = self.identity(path)
        if identity is not None:
            return ("identity", *identity)
        return ("name", os.path.abspath(path).casefold())

    def existing_keys(self, path: Path) -> frozenset[_AliasKey]:
        """Return both keys an existing path can be matched by."""

        keys: set[_AliasKey] = {("name", os.path.abspath(path).casefold())}
        identity = self.identity(path)
        if identity is not None:
            keys.add(("identity", *identity))
        return frozenset(keys)


# The signed apply writer stores one manifest per module under this directory,
# at the module's own repository-relative path with a ``.json`` suffix.
_APPLIED_MANIFEST_PARTS = (".axiom", "encoding-manifests")
# Top-level surfaces that can change toolchain, audit, runtime or composition
# behavior. Nothing beneath them is a module, a companion or inert text.
_SHARED_SURFACE_PARTS = frozenset({".axiom", ".github", RULESPEC_COMPOSITION_SPEC_ROOT})


# Repository paths that no waiver audit reads: neither the validator nor the
# companion run opens them for any module. Each entry is a claim about the
# validator, and each is checked against an executed trace of the real audit
# reader: `tests/test_validation_waiver_read_set_live_trace.py` fails when the
# reader opens a path of one of these classes, and the incremental shadow
# record names every such path that a hosted audit opened
# (`validation_waiver_read_trace`). A path of no class stays unclassified and
# forces the full audit. The composer is not traced and loads the YAML files
# of the whole checkout. A changed YAML file of these classes selects a
# composition waiver only when the composer's load of it could end another
# way than at the base (see ``composer_loads``), or when it is part of the
# composed program's closure.
AUDIT_UNREAD_ROOT_FILES = frozenset(
    {
        "LICENSE",
        "known-missing-money-atoms.yaml",
        "known-source-conflicts.yaml",
        "oracle-coverage-pending.yaml",
    }
)
# `unit-classification/` holds the reviewed unit rows (JSON). The complete-source
# check and `guard-generated` read them; no waiver audit runs either one.
AUDIT_UNREAD_TREES = frozenset({"bulk", "tests", CLASSIFICATION_ROOT})
_YAML_SUFFIXES = frozenset({".yaml", ".yml"})


def audit_unread_class(path: str) -> str | None:
    """Return the unread class of a repository-relative path, or ``None``."""

    parts = PurePosixPath(path).parts
    if len(parts) == 1 and parts[0] in AUDIT_UNREAD_ROOT_FILES:
        return f"root file {parts[0]}"
    if len(parts) > 1 and parts[0] in AUDIT_UNREAD_TREES:
        return f"tree {parts[0]}/"
    return None


def audit_unread_paths_read(opened: Iterable[str]) -> list[str]:
    """Return the opened paths that the scope claims no audit reads.

    A non-empty answer disproves the claim for that path's class.
    """

    return sorted(path for path in set(opened) if audit_unread_class(path) is not None)


def _applied_manifest_module(path: str) -> str | None:
    """Return the module a signed apply manifest path belongs to, if exact.

    Only ``.axiom/encoding-manifests/<module path>.json`` is recognized, where
    ``<module path>.yaml`` is a canonical atomic module path. Every other
    ``.axiom`` path (toolchain files, ledgers, indexes, legacy manifest
    layouts, manifests of companions or ProgramSpecs) stays unclassified.
    """

    parts = PurePosixPath(path).parts
    prefix = len(_APPLIED_MANIFEST_PARTS)
    if parts[:prefix] != _APPLIED_MANIFEST_PARTS or not path.endswith(".json"):
        return None
    module_parts = parts[prefix:]
    if any(part in _SHARED_SURFACE_PARTS for part in module_parts):
        return None
    module = "/".join(module_parts).removesuffix(".json") + ".yaml"
    try:
        return _module_path(module)
    except WaiverSchemaError:
        return None


def _changed_path_kind(path: str) -> str | None:
    """Recognize only the repository's module contract and inert Markdown."""

    parts = PurePosixPath(path).parts
    if (
        not parts
        or PurePosixPath(path).as_posix() != path
        or PurePosixPath(path).is_absolute()
        or any(part in {"", ".", ".."} for part in parts)
        or "\\" in path
        or path != path.strip()
        or _contains_control_or_format(path)
    ):
        return None
    if _applied_manifest_module(path) is not None:
        # A signed apply manifest is bound to exactly one module. The scope
        # treats it as a change of that module, never as an inert file.
        return "manifest"
    # These surfaces can change toolchain, audit, runtime or composition
    # behavior. Their documentation is deliberately not an inert exception.
    if path == DEFAULT_WAIVER_PATH or any(
        part in _SHARED_SURFACE_PARTS for part in parts
    ):
        return None
    candidate = path
    kind = "module"
    if path.endswith(".test.yaml"):
        candidate = path.removesuffix(".test.yaml") + ".yaml"
        kind = "companion"
    try:
        _module_path(candidate)
    except WaiverSchemaError:
        # Documentation in a jurisdiction could create an otherwise absent
        # content directory and change missing-target resolution diagnostics.
        inert_location = len(parts) == 1 or parts[0] == "docs"
        if inert_location and PurePosixPath(path).suffix == ".md":
            return "inert"
        # A path of a class that no audit reads. Unlike inert text it is still
        # matched against every read set, and its YAML selects compositions.
        return "unread" if audit_unread_class(path) is not None else None
    return kind


# Up to this size, at the head and at the base, the scope decides with its
# own parse whether the composer's load succeeds. Over this size nothing is
# concluded. The bytes alone do not bound the composer's time and memory:
# with the pinned composer a 16 MiB file of one list took 74 s and 5.2 GiB
# (8.4 million scalars), against about 10 s and 700 MiB for a dense file of
# long lines. `COMPOSER_EVENT_LIMIT` bounds the parse by YAML events.
# `oracle-coverage-pending.yaml` of rulespec-us is about 2 MiB and changes in
# most landings, so a limit below it selects every composition for most
# landings.
COMPOSER_FILE_BYTES_LIMIT = 16 * 1024 * 1024

# The composer parses each file in its own process, with its own call stack.
# A file that nests deeply could parse here and raise a recursion error there,
# or the reverse. Over this nesting depth, counted on the event stream before
# anything is constructed, the load is a refusal: every composition is then
# selected. Real corpus files nest less than 20 levels.
COMPOSER_DEPTH_LIMIT = 64

# The YAML events (nodes) of all changed composer files of one change set.
# The composer's parse time and memory grow with them. The largest real file
# has about 200,000 events (`oracle-coverage-pending.yaml` about 126,000);
# over this bound every composition is selected.
COMPOSER_EVENT_LIMIT = 2_000_000

# The composer's corpus index walks the formulas of every rule of every file,
# and its cost grows with the product of a file's formula identifiers and its
# unique identifiers (list membership). A file that loads can still take the
# composer past its 300 s timeout, which fails every composition. The scope
# estimates that work from above, over all changed composer files of one
# change set; over this bound every composition is selected. Measured with the
# pinned composer: about 1.5 to 3.5 ns for each unit; the largest real file
# needs about 190,000 units.
COMPOSER_INDEX_WORK_LIMIT = 200_000_000
# The composer's identifier pattern (`IDENT_RE`).
_COMPOSER_IDENTIFIER = re.compile(r"\b([a-z][a-z0-9_]*)\b")


def composer_reads(path: str) -> bool:
    """Tell whether the composer's corpus load reads a file with this path.

    The composer lists `*.yml` and `*.yaml` under the checkout by name and
    skips a name that ends in `.test.yaml` or `.test.yml`. A name that is
    only the ending (`.yaml`) is listed too. This is wider: the ending is
    matched in any case, and the skipped endings only in lower case.
    """

    name = PurePosixPath(path).name
    return name.lower().endswith(_YAML_NAME_ENDINGS) and not name.endswith(
        (".test.yaml", ".test.yml")
    )


def composer_loads(raw: bytes, *, event_budget: int | None = None) -> bool:
    """Tell whether the composer's corpus load accepts these file bytes.

    With ``event_budget``, a file of more YAML events than that is a refusal,
    decided before the file is constructed.
    """

    return _composer_payload(raw, event_budget=event_budget)[0] is not None


def _composer_payload(
    raw: bytes, *, event_budget: int | None = None
) -> tuple[dict | None, int]:
    """Return the payload when the composer's corpus load accepts the bytes.

    The composer loads every ``*.yaml`` and ``*.yml`` file of the checkout
    before it composes any program, and one file it refuses fails every
    composition. It refuses a file that is not YAML, whose root is not a
    mapping, whose ``imports`` is not a list, or that has an import that is
    not ``<prefix>:<path>``. This mirrors that load and is stricter where the
    two could differ: any error, and an import that is not a string, is a
    refusal. A file that this accepts, the composer loads without an error;
    the time it takes is bounded separately (``composer_index_work``).

    The composer reads with the locale's encoding and this reads UTF-8. Bytes
    that are not UTF-8 are a refusal. So are bytes that are not ASCII when
    the locale is not UTF-8: the composer then reads another text. A file
    that nests over ``COMPOSER_DEPTH_LIMIT`` levels is a refusal too: the two
    parses run at different call depths. So is a file with an anchor or an
    alias: an alias repeats a value without its bytes, so neither the size
    nor the composer's work is bounded by the file.

    With ``event_budget``, the parse stops after one event more than the
    budget, before ``safe_load`` constructs anything: the file is then a
    refusal, and the time and memory spent on it stay bounded by the budget.

    Also returns the number of YAML events read (0 when none was read).
    """

    events = 0
    if not raw.isascii() and locale.getencoding().lower().replace("-", "") != "utf8":
        return None, events
    try:
        text = raw.decode("utf-8")
        depth = 0
        # PyYAML produces the event stream without recursion.
        for event in yaml.parse(text, Loader=yaml.SafeLoader):
            events += 1
            if event_budget is not None and events > event_budget:
                return None, events
            if isinstance(event, yaml.AliasEvent) or getattr(event, "anchor", None):
                return None, events
            if isinstance(event, (yaml.MappingStartEvent, yaml.SequenceStartEvent)):
                depth += 1
                if depth > COMPOSER_DEPTH_LIMIT:
                    return None, events
            elif isinstance(event, (yaml.MappingEndEvent, yaml.SequenceEndEvent)):
                depth -= 1
        payload = yaml.safe_load(text) or {}
    except Exception:  # noqa: BLE001 - every load failure is a refusal
        return None, events
    if not isinstance(payload, dict):
        return None, events
    imports = payload.get("imports") or ()
    if not isinstance(imports, (list, tuple)):
        return None, events
    for item in imports:
        if not isinstance(item, str):
            return None, events
        prefix, separator, path = item.strip().partition(":")
        if not separator or not prefix or not path.strip().strip("/"):
            return None, events
    return payload, events


def composer_index_work(payload: Mapping[str, Any]) -> int:
    """Return an upper bound of the composer's index work for one file.

    For each rule with a name, the composer collects the unique identifiers
    of its formulas (each identifier occurrence is checked against the rule's
    list) and adds each to the file's list (checked against that list). The
    bound counts every match of the composer's identifier pattern, builtin
    names included, and any string formula of any version.
    """

    rules = payload.get("rules")
    if not isinstance(rules, list):
        return 0
    work = 0
    file_identifiers: set[str] = set()
    for rule in rules:
        if not isinstance(rule, Mapping):
            continue
        versions = rule.get("versions")
        if not isinstance(versions, list):
            continue
        identifiers: set[str] = set()
        occurrences = 0
        for version in versions:
            if not isinstance(version, Mapping):
                continue
            formula = version.get("formula")
            if isinstance(formula, str):
                found = _COMPOSER_IDENTIFIER.findall(formula)
                occurrences += len(found)
                identifiers.update(found)
        file_identifiers.update(identifiers)
        work += (occurrences + len(file_identifiers)) * max(len(identifiers), 1)
    return work + len(file_identifiers)


# A module is "plain" when every YAML parse of it, at any call depth and by
# any reader of the validator, gives the same value or the same refusal. The
# bounds are far from every limit: real modules nest 9 levels at most.
PLAIN_MODULE_BYTES_LIMIT = 4 * 1024 * 1024
PLAIN_MODULE_DEPTH_LIMIT = 32


def plain_module_reason(raw: bytes) -> str | None:
    """Return why a module's bytes are not plain YAML, or ``None``.

    The validator's placement check reads every module of a search root with
    the locale's encoding and universal line endings. It parses a module, at
    its own, deeper, call stack, when the text can hold the name of a rule of
    the waived module, and every module when the scan memos are off. A module
    that nests deeply parses here and can raise ``RecursionError`` there, and
    that error changes the result of each waiver that the module is parsed
    for. So nothing is concluded from a module
    unless its parse cannot depend on the stack, the memory, the reader or
    the loader. Not plain is: a size over the limit, bytes that are not
    UTF-8 (or not ASCII when the locale is not UTF-8), a byte order mark, a
    carriage return, a parse error of any kind, a number of documents other
    than one, an anchor or an alias, an explicit tag, nesting over the
    limit, a mapping key that is not a scalar, a merge key, and two keys of
    one mapping that load as equal values.

    The nesting is counted on the event stream, which PyYAML produces
    without recursion, before anything is constructed.
    """

    if len(raw) > PLAIN_MODULE_BYTES_LIMIT:
        return f"is over {PLAIN_MODULE_BYTES_LIMIT} bytes"
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return "is not UTF-8"
    if not raw.isascii() and locale.getencoding().lower().replace("-", "") != "utf8":
        return "is not ASCII and the locale is not UTF-8"
    if text.startswith("\ufeff"):
        return "starts with a byte order mark"
    if "\r" in text:
        return "has a carriage return"
    depth = documents = keys = 0
    # For each open collection: True when the next node is a mapping key.
    expects_key: list[bool | None] = []
    try:
        for event in yaml.parse(text, Loader=yaml.SafeLoader):
            if isinstance(event, yaml.DocumentStartEvent):
                documents += 1
                continue
            if isinstance(event, (yaml.MappingEndEvent, yaml.SequenceEndEvent)):
                expects_key.pop()
                depth -= 1
                continue
            if not isinstance(event, yaml.NodeEvent):
                continue
            if isinstance(event, yaml.AliasEvent) or event.anchor is not None:
                return "has an anchor or an alias"
            if getattr(event, "tag", None) is not None:
                return "has an explicit tag"
            if expects_key and expects_key[-1] is not None:
                if expects_key[-1]:
                    if not isinstance(event, yaml.ScalarEvent):
                        return "has a mapping key that is not a scalar"
                    if event.value == "<<":
                        return "has a merge key"
                    keys += 1
                expects_key[-1] = not expects_key[-1]
            if isinstance(event, yaml.MappingStartEvent):
                expects_key.append(True)
            elif isinstance(event, yaml.SequenceStartEvent):
                expects_key.append(None)
            else:
                continue
            depth += 1
            if depth > PLAIN_MODULE_DEPTH_LIMIT:
                return f"nests over {PLAIN_MODULE_DEPTH_LIMIT} levels"
        if documents != 1:
            return f"has {documents} YAML documents"
        payload = yaml.safe_load(text)
    except Exception as error:  # noqa: BLE001 - every error is a refusal
        return f"does not parse ({type(error).__name__})"

    def loaded_keys(value: object) -> int:
        # At most PLAIN_MODULE_DEPTH_LIMIT levels, and a tree: no alias.
        if isinstance(value, dict):
            return len(value) + sum(loaded_keys(item) for item in value.values())
        if isinstance(value, list):
            return sum(loaded_keys(item) for item in value)
        return 0

    if loaded_keys(payload) != keys:
        return "has two equal keys in one mapping"
    return None


def executable_rule_facts(raw: bytes) -> frozenset[tuple[str, str]] | None:
    """Return the (name, signature) pairs the placement index keeps for a module.

    The validator's upstream placement check indexes every module of a
    waiver's own and ancestor jurisdictions, and compares only these pairs
    with the waived module's own pairs. This runs the function the index
    itself runs on a module's text. A file that the index skips (not a
    `rulespec/v1` mapping, no rule list) has no pairs. ``None`` means the
    pairs cannot be established here, and the caller must then treat the
    module as searched by every waiver: a module that is not plain (see
    ``plain_module_reason``), and any error of the index's function.
    """

    if plain_module_reason(raw) is not None:
        return None
    text = raw.decode("utf-8")
    try:
        return frozenset(
            _executable_rule_facts(text, ParseOutcome(yaml.safe_load(text), None))
        )
    except Exception:  # noqa: BLE001 - never "no pairs" from an error
        return None


_YAML_NAME_ENDINGS = (".yaml", ".yml")


def git_tree_id(tree: Path) -> str:
    """Return the Git (SHA-1) tree id of the files under a directory.

    Regular files, their executable bit and symbolic links are read as Git
    stores them. A directory that holds no file has no entry, as in Git.
    An entry named `.git` directly in the directory is not part of the tree:
    Git never stores one, so a checkout has the tree id of its commit when
    its files are the committed bytes.
    """

    def blob(data: bytes) -> bytes:
        return hashlib.sha1(  # noqa: S324 - Git's own object id
            b"blob %d\0" % len(data) + data, usedforsecurity=False
        ).digest()

    def walk(directory: Path, top: bool = False) -> bytes | None:
        entries: list[tuple[bytes, bytes, bytes, bytes]] = []
        with os.scandir(directory) as scan:
            children = list(scan)
        for child in children:
            if top and child.name == ".git":
                continue
            name = os.fsencode(child.name)
            mode = os.lstat(child.path).st_mode
            if stat.S_ISLNK(mode):
                entries.append(
                    (name, name, b"120000", blob(os.fsencode(os.readlink(child.path))))
                )
            elif stat.S_ISDIR(mode):
                digest = walk(Path(child.path))
                if digest is not None:
                    entries.append((name + b"/", name, b"40000", digest))
            elif stat.S_ISREG(mode):
                file_mode = b"100755" if mode & 0o100 else b"100644"
                entries.append(
                    (name, name, file_mode, blob(Path(child.path).read_bytes()))
                )
            else:
                raise ValueError(f"not a file, a link or a directory: {child.path}")
        if not entries:
            return None
        body = b"".join(
            mode + b" " + name + b"\0" + digest
            for _key, name, mode, digest in sorted(entries)
        )
        return hashlib.sha1(  # noqa: S324 - Git's own object id
            b"tree %d\0" % len(body) + body, usedforsecurity=False
        ).digest()

    digest = walk(Path(tree), True)
    if digest is None:
        digest = hashlib.sha1(b"tree 0\0", usedforsecurity=False).digest()  # noqa: S324
    return digest.hex()


def protected_base_tree_reader(
    tree: Path,
    *,
    ledger: bytes,
    waiver_path: str = DEFAULT_WAIVER_PATH,
    tree_id: str | None = None,
    root: Path | None = None,
) -> Callable[[str], bytes | None]:
    """Return a reader of the files of the protected base revision.

    ``tree`` is a complete checkout of the revision that the changed paths
    are relative to. What is enforced:

    - the tree is not the audited checkout ``root``, is not inside it and
      does not hold it;
    - with ``tree_id``, the Git tree id of the directory is that id (the
      caller takes it from the base commit, so a tree of another revision is
      refused);
    - the tree's waiver ledger is, byte for byte, the protected base ledger.

    Without ``tree_id`` only the ledger binds the tree to the base. The
    reader returns a file's bytes, or ``None`` when the base has no path
    with exactly this spelling. It refuses a symbolic link and anything that
    is not a regular file.
    """

    tree = Path(os.path.abspath(tree))
    if tree.is_symlink() or not tree.is_dir():
        raise ValueError(f"protected base tree is not a directory: {tree}")
    if root is not None:
        real_tree = Path(os.path.realpath(tree))
        real_root = Path(os.path.realpath(root))
        if (
            real_tree == real_root
            or real_root in real_tree.parents
            or real_tree in real_root.parents
        ):
            raise ValueError(
                f"protected base tree is not separate from the audited checkout: {tree}"
            )
    if tree_id is not None and git_tree_id(tree) != tree_id:
        raise ValueError(
            f"protected base tree does not have the Git tree id {tree_id}: {tree}"
        )
    names: dict[Path, frozenset[str]] = {}

    def read(relative: str) -> bytes | None:
        parts = PurePosixPath(relative).parts
        if (
            not parts
            or PurePosixPath(relative).as_posix() != relative
            or PurePosixPath(relative).is_absolute()
            or any(part in {"", ".", ".."} for part in parts)
        ):
            raise ValueError(f"protected base path is not canonical: {relative}")
        current = tree
        for index, part in enumerate(parts):
            # On a filesystem that folds case or normalizes names, another
            # spelling opens the same file. Only the stored name counts.
            if current not in names:
                try:
                    names[current] = frozenset(os.listdir(current))
                except (FileNotFoundError, NotADirectoryError):
                    return None
            if part not in names[current]:
                return None
            current = current / part
            try:
                # lstat: a symbolic link is neither a regular file nor a
                # directory here, so it is refused below.
                mode = os.lstat(current).st_mode
            except (FileNotFoundError, NotADirectoryError):
                return None
            last = index == len(parts) - 1
            if not (stat.S_ISREG(mode) if last else stat.S_ISDIR(mode)):
                if not last and stat.S_ISREG(mode):
                    # A file where the head has a directory: no such path.
                    return None
                raise ValueError(
                    f"protected base path is not a regular file: {relative}"
                )
        return current.read_bytes()

    def is_directory(relative: str) -> bool:
        """Whether the base has a directory with exactly this spelling."""

        parts = PurePosixPath(relative).parts
        if (
            not parts
            or PurePosixPath(relative).as_posix() != relative
            or PurePosixPath(relative).is_absolute()
            or any(part in {"", ".", ".."} for part in parts)
        ):
            raise ValueError(f"protected base path is not canonical: {relative}")
        current = tree
        for part in parts:
            if current not in names:
                try:
                    names[current] = frozenset(os.listdir(current))
                except (FileNotFoundError, NotADirectoryError):
                    return False
            if part not in names[current]:
                return False
            current = current / part
            try:
                mode = os.lstat(current).st_mode
            except (FileNotFoundError, NotADirectoryError):
                return False
            if stat.S_ISLNK(mode):
                raise ValueError(f"protected base path is a symbolic link: {relative}")
            if not stat.S_ISDIR(mode):
                return False
        return True

    if read(waiver_path) != ledger:
        raise ValueError(
            "protected base tree does not hold the protected base ledger: "
            f"{waiver_path}"
        )
    read.is_directory = is_directory  # type: ignore[attr-defined]
    return read


def _require_plain_changed_path(root: Path, relative: str) -> None:
    """Fail closed for changed path types that can affect checkout admission."""

    current = root
    parts = PurePosixPath(relative).parts
    for index, part in enumerate(parts):
        current /= part
        if current.is_symlink():
            raise ValueError(f"changed path contains a symlink: {relative}")
        if current.exists():
            expected = (
                current.is_file() if index == len(parts) - 1 else current.is_dir()
            )
            if not expected:
                raise ValueError(f"changed path has an unsafe file type: {relative}")
            if index == len(parts) - 1 and current.stat().st_nlink > 1:
                # A documentation edit may also mutate an execution input
                # outside the checkout through an otherwise invisible alias.
                raise ValueError(f"changed path has multiple hard links: {relative}")


def _yaml_strings(payload: object) -> Iterator[str]:
    """Inspect canonical target strings, including proof and relation targets."""

    pending = [payload]
    seen: set[int] = set()
    while pending:
        value = pending.pop()
        if isinstance(value, str):
            yield value
        elif isinstance(value, dict | list | tuple):
            if id(value) in seen:
                continue
            seen.add(id(value))
            if isinstance(value, dict):
                pending.extend(value.keys())
                pending.extend(value.values())
            else:
                pending.extend(value)


@dataclass(frozen=True)
class _ParsedFile:
    """One file's dependency declarations, independent of who reads it."""

    imports: tuple[str, ...]
    targets: tuple[tuple[str, str, Path], ...]
    composition: bool


@dataclass(frozen=True)
class _Node:
    """Direct read dependencies of one file as read for one caller root."""

    dependencies: frozenset[Path]
    targets: tuple[Path, ...]


class _ReadSets:
    """Share directory listings and parsed closures within one fixed-tree audit.

    Every repository-wide input is computed once. A file is parsed once, its
    direct dependencies are built once per caller root, and the candidate
    content roots of a jurisdiction are resolved once. A waiver's read set is
    then a walk over that shared graph, so its cost follows the size of its
    own closure and not the size of the repository.
    """

    def __init__(self, root: Path, dependency_roots: Sequence[Path]):
        self.root = Path(root).resolve()
        checkout_name = _canonical_country_checkout_name(
            self.root, allow_composition_specs=True
        )
        if checkout_name is None:
            raise ValueError("waiver audit root is not a canonical country checkout")
        for child in self.root.iterdir():
            if (
                child.is_dir()
                and JURISDICTION_RE.fullmatch(child.name)
                and monorepo_checkout_name(child.name) != checkout_name
            ):
                raise ValueError(f"foreign jurisdiction directory: {child.name}")
        self.dependency_roots = _normalize_rulespec_dependency_roots(dependency_roots)
        self.git_boundary = _nearest_git_boundary(self.root)
        if self.git_boundary is not None and self.git_boundary != self.root:
            raise ValueError("waiver audit root is not an exact Git checkout root")
        self.git_config_inputs = (
            _git_config_input_paths(str(self.root))
            if self.git_boundary is not None
            else ()
        )
        self.atomic_files: dict[Path, set[Path]] = {}
        self.closures: dict[tuple[Path, Path], set[Path]] = {}
        self.aliases = _PathAliases()
        self._parsed: dict[Path, _ParsedFile] = {}
        self._nodes: dict[tuple[Path, Path], _Node] = {}
        self._node_keys: dict[tuple[Path, Path], frozenset[_AliasKey]] = {}
        self._regular: dict[Path, bool] = {}
        self._repo_roots: dict[tuple[str, str, Path], tuple[Path, ...]] = {}
        self._content_roots: dict[Path, Path | None] = {}
        self._upstream_roots: dict[tuple[Path, str], frozenset[Path]] = {}
        self._identity_inputs: tuple[Path, ...] | None = None
        self._keys: dict[Path, _AliasKey | None] = {}
        self._program_scope_keys: dict[Path, frozenset[_AliasKey] | None] = {}
        self._executable_facts: dict[Path, frozenset[tuple[str, str]] | None] = {}
        self._slot_keys: dict[Path, frozenset[_AliasKey] | None] = {}
        self._program_slot_files: dict[tuple[Path, str], frozenset[str]] = {}
        self._directory_programs: dict[tuple[Path, Path], tuple[str, ...]] = {}

    def relative(self, path: Path) -> str | None:
        # Do not resolve an absent target through a different path. The same
        # lexical candidate must remain present after deletion and rename.
        lexical = Path(os.path.abspath(path))
        try:
            return lexical.relative_to(self.root).as_posix()
        except ValueError:
            # Resolvers can retain the case spelling of an import or Git
            # include rather than the spelling used for the checkout root.
            for ancestor in lexical.parents:
                if self.aliases.same(ancestor, self.root):
                    return lexical.relative_to(ancestor).as_posix()
            return None

    def modules(self, content_root: Path) -> set[Path]:
        if content_root not in self.atomic_files:
            self.atomic_files[content_root] = {
                path
                for source_name in RULESPEC_ATOMIC_MODULE_ROOTS
                for path in (content_root / source_name).rglob("*.yaml")
                if not path.name.endswith(".test.yaml") and path.is_file()
            }
        return self.atomic_files[content_root]

    def child_modules(self, module: Path) -> list[Path]:
        """Return the modules below ``<module>/`` that validation parses.

        The child-fragment check parses each of them and reads the exported
        rule names of every module that a child imports (it drops the
        import's prefix, see ``import_candidates``). So a child's imports are
        inputs of the waived module. The walk from a child follows its whole closure, which
        is more than the one hop the check reads.
        """
        child_root = module.with_suffix("")
        if not child_root.is_dir():
            return []
        return sorted(
            child
            for child in child_root.rglob("*.yaml")
            if not child.name.endswith(".test.yaml") and child.is_file()
        )

    def key(self, path: Path) -> _AliasKey | None:
        """Return a dependency's comparison key, or None outside the checkout.

        A dependency is compared at its repository-relative location, as the
        read set records it. A changed path matches the dependency exactly
        when the dependency's key is one of the changed path's keys.
        """

        if path not in self._keys:
            relative = self.relative(path)
            self._keys[path] = (
                None if relative is None else self.aliases.key(self.root / relative)
            )
        return self._keys[path]

    def _is_regular(self, path: Path) -> bool:
        """Return whether ``path`` is a regular file; refuse any other entry."""

        if path not in self._regular:
            try:
                mode = os.lstat(path).st_mode
            except (FileNotFoundError, NotADirectoryError):
                self._regular[path] = False
            else:
                if not stat.S_ISREG(mode):
                    # The validator's resolver refuses a directory, a symlink
                    # or a special file at a dependency path. Selection must
                    # not guess what such a tree validates as.
                    raise ValueError(
                        "unsafe RuleSpec dependency candidate: "
                        f"{self.relative(path) or path.name}"
                    )
                self._regular[path] = True
        return self._regular[path]

    def content_root(self, path: Path) -> Path | None:
        """Return the jurisdiction root of ``path``, resolved once per directory."""

        directory = path.parent
        if directory not in self._content_roots:
            self._content_roots[directory] = find_policy_repo_root(path)
        return self._content_roots[directory]

    def upstream_roots(self, content_root: Path, jurisdiction: str) -> frozenset[Path]:
        """Return the placement-search roots of one jurisdiction, resolved once."""

        cache_key = (content_root, jurisdiction)
        if cache_key not in self._upstream_roots:
            roots = (
                set(
                    _candidate_upstream_rulespec_roots(
                        content_root,
                        rulespec_dependency_roots=self.dependency_roots,
                    )
                )
                if content_root.is_dir()
                else set()
            )
            # Include nonexistent ancestor jurisdictions as search roots too:
            # adding their first module changes upstream placement validation.
            prefix_parts = jurisdiction.split("-")
            roots.update(
                self.root / "-".join(prefix_parts[:length])
                for length in range(1, len(prefix_parts) + 1)
            )
            self._upstream_roots[cache_key] = frozenset(roots)
        return self._upstream_roots[cache_key]

    def identity_inputs(self) -> tuple[Path, ...]:
        if self._identity_inputs is None:
            self._identity_inputs = _git_identity_input_paths(
                self.root,
                git_boundary=self.git_boundary,
                git_config_inputs=self.git_config_inputs,
            )
        return self._identity_inputs

    def parsed(self, current: Path) -> _ParsedFile:
        """Parse one file's imports and canonical targets exactly once."""

        if current in self._parsed:
            return self._parsed[current]
        content = current.read_text(encoding="utf-8")
        payload = _safe_load_unique_keys(content)
        imports = _extract_import_items_from_content(content)
        declared_imports = payload.get("imports") if isinstance(payload, dict) else None
        if declared_imports is not None and not isinstance(declared_imports, list):
            raise ValueError(
                f"unclassifiable imports in {self.relative(current) or current.name}"
            )
        if isinstance(declared_imports, list) and any(
            not isinstance(item, str) for item in declared_imports
        ):
            raise ValueError(
                f"unclassifiable import item in {self.relative(current) or current.name}"
            )
        if isinstance(declared_imports, list):
            # The engine accepts inline YAML sequences too, while the
            # static line extractor intentionally handles block syntax.
            imports.extend(item for item in declared_imports if isinstance(item, str))
        unique_imports = tuple(dict.fromkeys(imports))
        for imported in unique_imports:
            import_base = imported.split("#", 1)[0].strip().strip("\"'")
            if not _rulespec_import_prefix_static(imported) and import_base.endswith(
                (".yaml", ".yml")
            ):
                raise ValueError(
                    f"ambiguous import {imported!r} in "
                    f"{self.relative(current) or current.name}"
                )
        # Proof import hashes and source_relation verification read targets
        # even when they are absent from the imports block. A target's rule
        # symbol does not change which file is read.
        targets: dict[tuple[str, str, Path], None] = {}
        for value in _yaml_strings(payload):
            target_ref = _parse_rulespec_target(value)
            if target_ref is not None:
                targets[
                    (target_ref.repo_name, target_ref.prefix, target_ref.relative_path)
                ] = None
        module_data = payload.get("module") if isinstance(payload, dict) else None
        result = _ParsedFile(
            imports=unique_imports,
            targets=tuple(targets),
            composition=isinstance(module_data, dict)
            and module_data.get("kind") == "composition",
        )
        self._parsed[current] = result
        return result

    def repo_roots(
        self, repo_name: str, prefix: str, resolution_root: Path
    ) -> tuple[Path, ...]:
        """Return the validator's candidate content roots, resolved once."""

        cache_key = (repo_name, prefix, resolution_root)
        if cache_key not in self._repo_roots:
            self._repo_roots[cache_key] = tuple(
                _candidate_rulespec_repo_roots(
                    repo_name,
                    resolution_root,
                    prefix=prefix,
                    rulespec_dependency_roots=self.dependency_roots,
                )
            )
        return self._repo_roots[cache_key]

    def target_candidates(
        self, target: tuple[str, str, Path], resolution_root: Path
    ) -> tuple[Path, ...]:
        """Return every path a canonical target can resolve to, present or not."""

        repo_name, prefix, relative_path = target
        return tuple(
            content_root / relative_path
            for content_root in self.repo_roots(repo_name, prefix, resolution_root)
        )

    def import_candidates(
        self, imported: str, *, rules_file: Path, resolution_root: Path
    ) -> tuple[Path, ...]:
        """Return the import resolver's ordered candidates, present or not.

        A jurisdiction-prefixed import routes through candidate content roots,
        which this reader resolves once per jurisdiction, and also through the
        unprefixed candidates that the static checks read. An unprefixed
        import depends on the importing file, so it keeps the validator's own
        candidate function.
        """

        if not _rulespec_import_prefix_static(imported):
            return tuple(
                _rulespec_import_file_candidates_static(
                    imported,
                    rules_file=rules_file,
                    policy_repo_path=resolution_root,
                    rulespec_dependency_roots=self.dependency_roots,
                )
            )
        normalized = _normalize_rulespec_import_path_static(imported)
        if not normalized:
            return ()
        normalized_path = Path(normalized)
        if normalized_path.is_absolute() or any(
            part in {"", ".", ".."} for part in normalized_path.parts
        ):
            raise UnsafeRulespecContextPath(
                f"RuleSpec import target is outside the active policy root: {imported}"
            )
        if (
            not normalized_path.parts
            or normalized_path.parts[0] not in RULESPEC_ATOMIC_MODULE_ROOTS
        ):
            return ()
        # Some static checks (the child-fragment check, transitive import
        # cover) drop the prefix and resolve the path as an unprefixed import
        # of the importing file. Keep those candidates too.
        unprefixed = tuple(
            _rulespec_import_file_candidates_static(
                normalized,
                rules_file=rules_file,
                policy_repo_path=resolution_root,
                rulespec_dependency_roots=self.dependency_roots,
            )
        )
        target_ref = _parse_rulespec_target(imported)
        if target_ref is None:
            return ()
        routed = self.target_candidates(
            (target_ref.repo_name, target_ref.prefix, target_ref.relative_path),
            resolution_root,
        )
        if not routed:
            # No checkout holds the jurisdiction: the import stays
            # unclassifiable, and its waiver is audited on every run.
            return ()
        return tuple(dict.fromkeys((*routed, *unprefixed)))

    def node(self, current: Path, content_root: Path) -> _Node:
        """Return one existing file's direct dependencies for one caller root."""

        cache_key = (current, content_root)
        if cache_key in self._nodes:
            return self._nodes[cache_key]
        parsed = self.parsed(current)
        current_root = self.content_root(current) or content_root
        # Engine import recursion routes from each imported module's own
        # jurisdiction; static source-relation recursion can retain the
        # original caller root. Cover both with the shared resolver.
        resolution_roots = tuple(dict.fromkeys((content_root, current_root)))
        dependencies: dict[Path, None] = {}
        for imported in parsed.imports:
            candidates_found = False
            for resolution_root in resolution_roots:
                candidates = self.import_candidates(
                    imported, rules_file=current, resolution_root=resolution_root
                )
                dependencies.update(dict.fromkeys(candidates))
                candidates_found |= bool(candidates)
            if not candidates_found:
                raise ValueError(
                    f"unclassifiable import {imported!r} in "
                    f"{self.relative(current) or current.name}"
                )
        for target in parsed.targets:
            for resolution_root in resolution_roots:
                dependencies.update(
                    dict.fromkeys(self.target_candidates(target, resolution_root))
                )
        # The validator's resolver reads one of these candidates. Following
        # every present candidate is a superset of whichever one it picks, and
        # keeping the absent ones covers a target that is added or deleted.
        node = _Node(
            dependencies=frozenset(dependencies),
            targets=tuple(
                candidate for candidate in dependencies if self._is_regular(candidate)
            ),
        )
        self._nodes[cache_key] = node
        return node

    def reachable(
        self, starts: Sequence[Path], content_root: Path
    ) -> Iterator[tuple[Path, _Node | None]]:
        """Walk every file the starts transitively read for one caller root."""

        pending = list(starts)
        seen: set[Path] = set()
        while pending:
            current = pending.pop()
            if current in seen:
                continue
            seen.add(current)
            if not self._is_regular(current):
                yield current, None
                continue
            node = self.node(current, content_root)
            yield current, node
            pending.extend(node.targets)

    def node_keys(self, current: Path, content_root: Path) -> frozenset[_AliasKey]:
        """Return the comparison keys of one file's direct dependencies.

        The file's own key is not needed: a walked file is either a start,
        which selection compares directly, or a candidate of the file that
        named it.
        """

        cache_key = (current, content_root)
        if cache_key not in self._node_keys:
            dependencies = (
                self.node(current, content_root).dependencies
                if self._is_regular(current)
                else frozenset()
            )
            self._node_keys[cache_key] = frozenset(
                key for path in dependencies if (key := self.key(path)) is not None
            )
        return self._node_keys[cache_key]

    def reachable_keys(
        self,
        starts: Sequence[Path],
        content_root: Path,
        wanted: frozenset[_AliasKey],
    ) -> set[_AliasKey]:
        """Return the wanted keys that the starts transitively read."""

        found: set[_AliasKey] = set()
        for current, _node in self.reachable(starts, content_root):
            found.update(self.node_keys(current, content_root) & wanted)
        return found

    def closure(self, module: Path, content_root: Path) -> set[Path]:
        cache_key = (module, content_root)
        if cache_key in self.closures:
            return self.closures[cache_key]
        dependencies: set[Path] = set()
        for current, node in self.reachable([module], content_root):
            dependencies.add(current)
            if node is not None:
                dependencies.update(node.dependencies)
        self.closures[cache_key] = dependencies
        return dependencies

    def waiver(self, path: str) -> tuple[Path, Path, Path, frozenset[Path], bool]:
        """Return a waiver's module, companion, root, search roots and kind."""

        _module_path(path)
        module = self.root / path
        content_root = self.content_root(module)
        if content_root is None:
            # Removed ledger entries can have an absent module. Their
            # lexical jurisdiction root still determines the search scope.
            content_root = self.root / PurePosixPath(path).parts[0]
        upstream_roots = self.upstream_roots(content_root, PurePosixPath(path).parts[0])
        companion = module.with_name(f"{module.stem}.test.yaml")
        composition = module.is_file() and self.parsed(module).composition
        return module, companion, content_root, upstream_roots, composition

    def shared_dependencies(self) -> set[Path]:
        """Return the inputs every waiver's validation reads."""

        return {
            self.root / DEFAULT_WAIVER_PATH,
            self.root / ".axiom" / "toolchain.toml",
            *self.identity_inputs(),
        }

    def country_modules(self) -> Iterator[Path]:
        """Yield every atomic module of every jurisdiction in the checkout."""

        for jurisdiction in jurisdiction_subdir_names(
            self.root, allow_composition_specs=True
        ):
            yield from self.modules(self.root / jurisdiction)

    def executable_facts(self, module: Path) -> frozenset[tuple[str, str]] | None:
        """Return one waived module's placement pairs, read once."""

        if module not in self._executable_facts:
            self._executable_facts[module] = (
                executable_rule_facts(module.read_bytes())
                if self._is_regular(module)
                else None
            )
        return self._executable_facts[module]

    def slot_keys(self, module: Path) -> frozenset[_AliasKey] | None:
        """Return the keys of every file the federal slot check reads, once.

        The validator's federal slot check (``find_program_slot_fill_issues``)
        takes each program whose state scope holds a module in the waived
        module's directory, and derives that program's federal slots from the
        program file and the federal scope's import closure. Those modules are
        neither in the waived module's import closure nor found by a
        directory scan, and a slot name is by definition one that no federal
        rule defines, so the placement pairs never match them. The files are
        those the derivation looks up, missing ones included; a change of one
        of them selects the waiver. An added file at a looked-up path changes
        the answer too; an added module already selects every waiver of its
        search roots, and here any looked-up path matches.

        ``None`` means that the files cannot be established; the caller must
        then treat every changed module as read.
        """

        if module not in self._slot_keys:
            self._slot_keys[module] = self._established_slot_keys(module)
        return self._slot_keys[module]

    def _established_slot_keys(self, module: Path) -> frozenset[_AliasKey] | None:
        try:
            located = checkout_and_target(self.root, module)
            if located is None:
                return frozenset()
            checkout, target_rel = located
            keys: set[_AliasKey] = set()
            # The programs depend only on the waived module's directory.
            directory = (checkout, target_rel.parent)
            if directory not in self._directory_programs:
                self._directory_programs[directory] = programs_for_target(
                    checkout, target_rel
                )
            for program in self._directory_programs[directory]:
                cache_key = (checkout, program)
                if cache_key not in self._program_slot_files:
                    # The validator skips a program whose slots it cannot
                    # derive; a change can then turn a skip into an issue.
                    # Here that raises, and every changed module selects.
                    self._program_slot_files[cache_key] = frozenset(
                        relative
                        for relative, _digest in program_slots(
                            checkout, program, with_state=False
                        ).files
                    )
                keys.update(
                    self.aliases.key(checkout / relative)
                    for relative in self._program_slot_files[cache_key]
                )
            return frozenset(keys)
        except Exception:  # noqa: BLE001 - unknown reads select every change
            return None

    def program_scope_keys(self, content_root: Path) -> frozenset[_AliasKey] | None:
        """Return the keys of every file a ProgramSpec scope reaches, once per root.

        Validating a composition does two things with the checkout beyond the
        composition module's own read set. It finds the owning ProgramSpec:
        the scan follows the scope targets of every ProgramSpec and their
        transitive imports. Then the composer builds the program from the
        owner's scope targets and their transitive imports. Both depend on a
        module only when a ProgramSpec scope reaches it, or would reach it
        if it existed. The walk keeps present and absent candidates, and it
        follows canonical targets as well as imports, which is a superset.

        ``None`` means that the scopes cannot be established, and the caller
        must then treat every module as read: a ProgramSpec that does not
        parse, or a scope entry that is not a canonical target.
        """

        if content_root in self._program_scope_keys:
            return self._program_scope_keys[content_root]
        keys = self._established_program_scope_keys(content_root)
        self._program_scope_keys[content_root] = keys
        return keys

    def _established_program_scope_keys(
        self, content_root: Path
    ) -> frozenset[_AliasKey] | None:
        program_root = self.root / RULESPEC_COMPOSITION_SPEC_ROOT
        starts: dict[Path, None] = {}
        keys: set[_AliasKey] = set()
        for program in sorted(program_root.rglob("*.yaml")):
            if (key := self.key(program)) is not None:
                keys.add(key)
            if not self._is_regular(program):
                return None
            try:
                payload = _safe_load_unique_keys(program.read_text(encoding="utf-8"))
            except (OSError, ValueError, yaml.YAMLError):
                return None
            if not isinstance(payload, dict):
                return None
            program_name = payload.get("program")
            scope = payload.get("scope")
            if scope is None:
                # No scope: the ownership scan never names this ProgramSpec
                # as an owner, so the validator never composes it.
                continue
            if not isinstance(program_name, str) or not isinstance(scope, dict):
                return None
            jurisdiction = program_name.strip().split("/", 1)[0]
            country = jurisdiction.split("-", 1)[0]
            for scope_name, entries in scope.items():
                if scope_name in {"exclude", "include", "jurisdictions"}:
                    continue
                if not isinstance(scope_name, str) or not isinstance(entries, list):
                    return None
                prefix = (
                    country
                    if scope_name == "federal"
                    else jurisdiction
                    if scope_name == "state"
                    else scope_name
                )
                for entry in entries:
                    if not isinstance(entry, str):
                        return None
                    raw_target = entry.strip()
                    target_ref = _parse_rulespec_target(
                        raw_target if ":" in raw_target else f"{prefix}:{raw_target}"
                    )
                    if target_ref is None:
                        return None
                    candidates = self.target_candidates(
                        (
                            target_ref.repo_name,
                            target_ref.prefix,
                            target_ref.relative_path,
                        ),
                        content_root,
                    )
                    if not candidates:
                        return None
                    starts.update(dict.fromkeys(candidates))
                    # The composer names a module by its path below a
                    # checkout root: "us:statutes/1" is rulespec-us/statutes/1
                    # there, not rulespec-us/us/statutes/1. Such a file makes
                    # the composer follow imports by its own rule, which this
                    # walk does not model. Without the file the composer
                    # reads nothing for the target; adding the file is a
                    # change of a key kept here.
                    for checkout in (self.root, *self.dependency_roots):
                        if checkout.name.removeprefix("rulespec-") != target_ref.prefix:
                            continue
                        for suffix in sorted(_YAML_SUFFIXES):
                            composer_file = (
                                checkout / target_ref.relative_path.with_suffix(suffix)
                            )
                            # Defence only: no test reaches this through
                            # a real audit, because checkout admission
                            # refuses a content directory at a checkout
                            # root. Removing it changes no test result.
                            if composer_file.is_symlink() or composer_file.exists():
                                return None
                            if (key := self.key(composer_file)) is not None:
                                keys.add(key)
        for start in starts:
            if (key := self.key(start)) is not None:
                keys.add(key)
        try:
            for current, _node in self.reachable(sorted(starts), content_root):
                keys.update(self.node_keys(current, content_root))
        except (ValueError, yaml.YAMLError):
            return None
        return frozenset(keys)

    def read_set(
        self, path: str, *, include_index_files: bool = True
    ) -> tuple[set[str], set[Path], bool]:
        module, companion, content_root, upstream_roots, composition = self.waiver(path)
        dependencies = {module, companion, *self.shared_dependencies()}
        if include_index_files:
            for upstream_root in upstream_roots:
                dependencies.update(self.modules(upstream_root))
        if module.is_file():
            dependencies.update(self.closure(module, content_root))
            for child in self.child_modules(module):
                dependencies.update(self.closure(child, content_root))
            if companion.is_file():
                # CI checks resolve absolute companion references against
                # their source modules, including targets the module never
                # imports. Inputs, outputs, relations and nested table rows
                # can all carry these references. Keep absent candidates as
                # well so deleting or adding a referenced module is covered.
                dependencies.update(self.closure(companion, content_root))
        if composition:
            # Program ownership scans every ProgramSpec and its transitive
            # scope before the owning program is composed. Country-wide
            # modules conservatively cover those discovered scope targets.
            program_root = self.root / RULESPEC_COMPOSITION_SPEC_ROOT
            dependencies.update(program_root.rglob("*.yaml"))
            for current, node in self.reachable(
                sorted(self.country_modules()), content_root
            ):
                dependencies.add(current)
                if node is not None:
                    dependencies.update(node.dependencies)
        relative_dependencies = {
            relative
            for dependency in dependencies
            if (relative := self.relative(dependency)) is not None
        }
        return relative_dependencies, set(upstream_roots), composition


def validation_waiver_read_set(
    path: str,
    *,
    root: Path,
    rulespec_dependency_roots: Sequence[Path] = (),
) -> set[str]:
    """Return repository read dependencies plus missing resolver candidates."""

    with _rulespec_resolution_cache_scope():
        return _ReadSets(root, rulespec_dependency_roots).read_set(path)[0]


def _waiver_selection_reasons(
    reader: _ReadSets,
    aliases: _PathAliases,
    path: str,
    *,
    meaningful: Sequence[tuple[str, str, str]],
    changed_keys: dict[str, frozenset[_AliasKey]],
    ancestor_keys: dict[str, frozenset[_AliasKey]],
    wanted: frozenset[_AliasKey],
    composer_load_changes: Mapping[str, str],
    parent_keys: Mapping[str, frozenset[_AliasKey]],
    changed_facts: Mapping[str, frozenset[tuple[str, str]] | str],
) -> list[str]:
    """Return why the changed paths select one waiver; empty when they do not."""

    module, companion, content_root, upstream_roots, composition = reader.waiver(path)
    starts = [module] if module.is_file() else []
    if starts and companion.is_file():
        starts.append(companion)
    if starts:
        # The child-fragment check reads what each child module imports.
        starts.extend(reader.child_modules(module))
    # The walk also proves that every import of this waiver's closure can be
    # classified, whatever changed. The inputs every waiver reads (the ledger,
    # the toolchain file, Git identity files) need no comparison here: none of
    # them can be a classified module or companion, and a change of any of
    # them already forced the full audit above.
    read_keys = reader.reachable_keys(starts, content_root, wanted)
    module_key = reader.key(module)
    companion_key = reader.key(companion)
    search_keys = frozenset(aliases.key(search_root) for search_root in upstream_roots)
    # The validator's directory scans around the waived module: its siblings
    # (the directory itself, not below), its child fragments, and every
    # module of a statute section that holds it.
    sibling_key = aliases.key(module.parent)
    # The rule-name check reads each module of a containing provision.
    above_keys = {aliases.key(above) for above in modules_above(module) or ()}
    below_keys = {aliases.key(module.with_suffix(""))}
    relative_parts = PurePosixPath(path).parts
    for index, part in enumerate(relative_parts):
        if index and part == "statutes" and len(relative_parts) - index >= 4:
            below_keys.add(
                aliases.key(reader.root.joinpath(*relative_parts[: index + 3]))
            )
            # The validator scans the section from two roots: the directory
            # that holds this `statutes`, and the jurisdiction root. For a
            # `statutes` below the jurisdiction's own, the second is
            # `<jurisdiction>/statutes/<a>/<b>` with the same `<a>/<b>`.
            below_keys.add(
                aliases.key(
                    reader.root.joinpath(
                        relative_parts[0], *relative_parts[index : index + 3]
                    )
                )
            )
    selected_reasons: list[str] = []
    for label, kind, matched in meaningful:
        keys = changed_keys[matched]
        if module_key in keys:
            selected_reasons.append(f"module changed: {label}")
        elif companion_key in keys:
            selected_reasons.append(f"companion changed: {label}")
        elif keys & read_keys:
            selected_reasons.append(f"validation reads changed path: {label}")
        elif kind == "module" and (reason := _slot_reason(reader, module, keys)):
            selected_reasons.append(f"{reason}: {label}")
        elif (
            kind == "module"
            and ancestor_keys[matched] & search_keys
            and (
                reason := _search_reason(
                    reader,
                    module,
                    above=bool(keys & above_keys),
                    sibling=sibling_key in parent_keys[matched],
                    below=bool(below_keys & ancestor_keys[matched]),
                    changed=changed_facts[matched],
                )
            )
        ):
            selected_reasons.append(f"{reason}: {label}")
        elif composition:
            # A module, a companion or a file of an unread class that the
            # waiver's own read set does not hold. The composer loads every
            # YAML file of the checkout, but the program it writes, and the
            # ProgramSpec that owns a composition, depend only on the files a
            # ProgramSpec scope reaches. Beyond those files, a changed YAML
            # file matters only when it can change whether the composer's
            # load succeeds.
            scope_keys = reader.program_scope_keys(content_root)
            if scope_keys is None:
                selected_reasons.append(
                    "ProgramSpec scopes could not be established; composition "
                    f"reads every changed path: {label}"
                )
            elif keys & scope_keys:
                selected_reasons.append(
                    f"a ProgramSpec scope reads changed path: {label}"
                )
            elif matched in composer_load_changes:
                selected_reasons.append(f"{composer_load_changes[matched]}: {label}")
    return selected_reasons


def _changed_module_facts(
    head: bytes,
    changed: str,
    base_content: Callable[[str], bytes | None] | None,
    *,
    existence_traced: bool = False,
) -> frozenset[tuple[str, str]] | str:
    """Return the placement pairs a changed module has or had, or why not.

    With ``existence_traced``, a per-waiver existence trace decides what an
    added path's existence tests can change
    (`validation_waiver_existence_trace`), and an added module is placed by
    its head pairs alone.
    """

    unknown = "validation searches changed module"
    now = executable_rule_facts(head)
    if now is None:
        return f"placement rules of changed module could not be established; {unknown}"
    if base_content is None:
        # As before this rule: every waiver of the search roots.
        return unknown
    earlier = base_content(changed)
    if earlier is None and existence_traced:
        return now
    if earlier is None:
        # An added module (and any directory it creates) changes the answer
        # of the validator's existence tests: cross-reference placeholders
        # and same-section subsection imports look up paths that the waived
        # module's text names, anywhere in the jurisdiction, with names
        # normalized. Those tests open nothing, so neither the location nor
        # the placement pairs bound them. As before this rule: every waiver
        # of the search roots. A deleted module already forces the full
        # audit.
        return f"changed module was added, and validation tests whether paths exist; {unknown}"
    before = executable_rule_facts(earlier)
    if before is None:
        return (
            "placement rules of the base version of changed module could not "
            f"be established; {unknown}"
        )
    return now | before


def _slot_reason(
    reader: _ReadSets, module: Path, keys: frozenset[_AliasKey]
) -> str | None:
    """Return why the federal slot check of a waived module reads a changed module."""

    slot_keys = reader.slot_keys(module)
    if slot_keys is None:
        return (
            "federal slot reads of the waived module could not be established; "
            "validation reads changed module"
        )
    if keys & slot_keys:
        return "federal slot check reads changed module"
    return None


def _search_reason(
    reader: _ReadSets,
    module: Path,
    *,
    above: bool,
    sibling: bool,
    below: bool,
    changed: frozenset[tuple[str, str]] | str,
) -> str | None:
    """Return why a changed module of a search root affects one waiver.

    The changed module is in the waiver's own jurisdiction or in an ancestor
    jurisdiction. The validator reads it for the waived module in five ways
    here: the rule-name check of the modules above and below, the sibling
    scan, the two child fragment scans, the same-section scan, and the
    upstream placement index. All but the last are decided by
    where the changed module is. The index compares only (name, signature)
    pairs. The sixth read, the federal slot check, is ``_slot_reason``.
    """

    if above or sibling or below:
        # A module above, a sibling, a child fragment, or a module of the
        # same section.
        return "validation searches changed module"
    if isinstance(changed, str):
        return changed
    own = reader.executable_facts(module)
    if own is None:
        return (
            "placement rules of the waived module could not be established; "
            "validation searches changed module"
        )
    shared = sorted(own & changed)
    if shared:
        return (
            f"validation searches changed module with executable rule `{shared[0][0]}`"
        )
    return None


def select_validation_waiver_scope(
    paths: Sequence[str],
    *,
    root: Path,
    changed_paths: set[str],
    rulespec_dependency_roots: Sequence[Path] = (),
    shared_execution_inputs: Sequence[Path] = (),
    base_content: Callable[[str], bytes | None] | None = None,
    existence_trace: Mapping[str, Any] | None = None,
    verifier_commit: str | None = None,
    base_tree_id: str | None = None,
) -> WaiverAuditScope:
    """Select only when every changed path has a proven dependency class.

    ``existence_trace`` is the per-waiver trace of a full audit of the
    protected base tree (``base_tree_id``) by the verifier commit that runs
    now (``verifier_commit``). With it, an added path selects a waiver only
    when that waiver's validation opened it, tested whether it or a directory
    it creates exists, or listed the directory it changes, or when the place
    and rule-name rules select it. A trace that cannot decide this run forces
    the full audit.

    ``base_content`` returns the bytes that a repository path had at the
    revision the changed paths are relative to, or ``None`` when the path did
    not exist there. A path of an unread class narrows the audit only when
    this proves that the path existed at the base: validation can test whether
    a path exists without opening it, and an added path changes that answer.
    A changed YAML file that no ProgramSpec scope reaches leaves a composition
    waiver unselected only when this also proves that the composer loaded the
    file's base version, or that the file is new.

    ``paths`` may be one partition of the ledger: each waiver is decided from
    its own read set and the changed paths, never from another waiver, so a
    partition's selection equals its share of the whole ledger's selection.
    A waiver whose own read set cannot be classified is selected. A failure
    that is not one waiver's (the checkout, Git, the filesystem) falls back to
    every path given.
    """

    ordered = tuple(sorted(set(paths)))
    root = Path(root).resolve()

    def full(reason: str) -> WaiverAuditScope:
        return WaiverAuditScope(
            "full",
            ordered,
            {path: [f"full audit fallback: {reason}"] for path in ordered},
            reason,
        )

    if "statutes" in root.parts:
        # For a module that is not under its jurisdiction's own `statutes`,
        # the validator finds a statute section from the module's absolute
        # path. Below a `statutes` directory that section can hold the whole
        # checkout, every jurisdiction included.
        return full(f"checkout is below a directory named statutes: {root}")

    trace: ExistenceTrace | None = None
    if existence_trace is not None:
        if base_content is None:
            return full("an existence trace needs the protected base tree")
        try:
            trace = load_existence_trace(
                existence_trace,
                verifier_commit=verifier_commit,
                base_tree_id=base_tree_id,
                checkout=root.name,
            )
        except ValueError as exc:
            return full(f"existence trace cannot decide this run: {exc}")

    if not changed_paths:
        # An empty change set cannot be told from a change set that was never
        # computed (a failed diff, a wrong base, an empty file). Selecting
        # nothing would then pass with no waiver checked. A true empty diff is
        # rare, and the full audit is correct for it.
        return full("no changed path was given")

    shared_input_candidates: set[Path] = set()
    try:
        for raw_input in shared_execution_inputs:
            if not isinstance(raw_input, (str, Path)):
                continue
            # Configured corpus/engine directories and composer executables
            # may live in otherwise inert documentation locations. Retain
            # both lexical and resolved candidates, including deleted inputs,
            # without loading or validating an execution dependency here.
            # Corpus and engine admission expand ~; composer admission keeps
            # it literal. Cover both existing input-resolution contracts.
            for input_path in (Path(raw_input), Path(raw_input).expanduser()):
                lexical = Path(os.path.abspath(input_path))
                shared_input_candidates.update((lexical, lexical.resolve(strict=False)))
    except (OSError, RuntimeError, ValueError) as exc:
        return full(f"could not establish configured execution input paths: {exc}")

    changed_kinds: dict[str, str] = {}
    manifest_modules: dict[str, str] = {}
    # Changed YAML files that can change whether the composer's corpus load
    # succeeds, with the reason. That load is shared by every program.
    composer_load_changes: dict[str, str] = {}
    # For each changed module: the placement pairs of its head and base
    # versions together, or the reason they are unknown.
    changed_facts: dict[str, frozenset[tuple[str, str]] | str] = {}
    # Over one change set: the composer loads and indexes all changed files in
    # one run, so the bounds hold for their sum.
    composer_bytes = 0
    composer_events = 0
    composer_work = 0
    # The same bounds over the base versions of those files: the composer
    # loaded them at the base, and a base load that failed or timed out
    # failed every composition there.
    base_bytes = 0
    base_events = 0
    base_work = 0
    aliases = _PathAliases()
    for changed in sorted(changed_paths):
        if any(
            part.lower().endswith(_YAML_NAME_ENDINGS)
            for part in PurePosixPath(changed).parts[:-1]
        ):
            # The composer and the validator list YAML files by name and
            # then read each match. A directory with such a name is listed
            # as a file and fails the read, whatever the changed file is.
            return full(
                f"changed path is below a directory named as a YAML file: {changed}"
            )
        kind = _changed_path_kind(changed)
        if kind is None:
            return full(f"unclassified or shared validation input changed: {changed}")
        module_relative = changed
        if kind == "companion":
            module_relative = changed.removesuffix(".test.yaml") + ".yaml"
        elif kind == "manifest":
            module_relative = str(_applied_manifest_module(changed))
        if (
            kind in {"module", "companion", "manifest"}
            and monorepo_checkout_name(PurePosixPath(module_relative).parts[0])
            != root.name
        ):
            return full(f"changed path belongs to another country: {changed}")
        try:
            _require_plain_changed_path(root, changed)
            if any(
                aliases.within(root / changed, candidate)
                for candidate in shared_input_candidates
            ):
                return full(f"configured execution input changed: {changed}")
            if aliases.identity(root / changed) is None:
                # A deleted path no longer proves which physical file its
                # spelling denoted. Its old aliases may affect any waiver.
                return full(f"could not establish changed path identity: {changed}")
            if kind == "unread":
                # No audit opens this path, but the read trace does not see
                # an existence test. Only a path that existed before and
                # exists now gives every such test its earlier answer.
                if base_content is None:
                    return full(
                        "path of a class that no audit reads changed, and the "
                        f"base revision was not given: {changed}"
                    )
                if base_content(changed) is None:
                    return full(
                        f"path of a class that no audit reads was added: {changed}"
                    )
            if kind in {"companion", "manifest"}:
                _require_plain_changed_path(root, module_relative)
                if not (root / module_relative).is_file():
                    if kind == "manifest":
                        # A manifest whose module is absent proves nothing
                        # about which validation inputs the change touched.
                        return full(
                            f"changed applied manifest has no RuleSpec module: {changed}"
                        )
                    return full(
                        f"changed path is not an adjacent RuleSpec companion: {changed}"
                    )
            if (
                kind in {"module", "companion", "manifest"}
                and (root / module_relative).is_file()
            ):
                if kind == "module":
                    # Before any parse of the changed module: its parse must
                    # not depend on the call depth or on the reader.
                    for label, content in (
                        ("", (root / changed).read_bytes()),
                        (
                            "the base version of ",
                            None if base_content is None else base_content(changed),
                        ),
                    ):
                        reason = (
                            None if content is None else plain_module_reason(content)
                        )
                        if reason is not None:
                            return full(
                                f"{label}changed module {reason}; its validation "
                                f"cannot be bounded: {changed}"
                            )
                payload = _safe_load_unique_keys(
                    (root / module_relative).read_text(encoding="utf-8")
                )
                if (
                    not isinstance(payload, dict)
                    or payload.get("format") != "rulespec/v1"
                ):
                    return full(f"changed path has no valid RuleSpec module: {changed}")
            if kind == "module":
                changed_facts[changed] = _changed_module_facts(
                    (root / changed).read_bytes(),
                    changed,
                    base_content,
                    existence_traced=trace is not None,
                )
            elif kind == "manifest":
                # A manifest stands for its module. When the module itself
                # did not change, its pairs are the same at the base.
                unchanged = executable_rule_facts((root / module_relative).read_bytes())
                changed_facts.setdefault(
                    module_relative,
                    unchanged
                    if unchanged is not None
                    else "placement rules of changed module could not be "
                    "established; validation searches changed module",
                )
            if composer_reads(changed):
                # The composer loads this file itself, whatever its class.
                head_bytes = (root / changed).read_bytes()
                composer_bytes += len(head_bytes)
                head_payload, head_events = None, 0
                if (
                    composer_bytes <= COMPOSER_FILE_BYTES_LIMIT
                    and composer_events <= COMPOSER_EVENT_LIMIT
                ):
                    # Parse only within the bounds that are left: a file over
                    # them selects every composition whatever it holds, so it
                    # is not parsed, or its parse stops at the event budget.
                    head_payload, head_events = _composer_payload(
                        head_bytes,
                        event_budget=COMPOSER_EVENT_LIMIT - composer_events,
                    )
                composer_events += head_events
                if head_payload is not None:
                    composer_work += composer_index_work(head_payload)
                if len(head_bytes) > COMPOSER_FILE_BYTES_LIMIT:
                    # The load of a very large file is not proven to end as
                    # the load of its earlier version did.
                    composer_load_changes[changed] = (
                        "composer loads a changed file over "
                        f"{COMPOSER_FILE_BYTES_LIMIT} bytes"
                    )
                elif composer_bytes > COMPOSER_FILE_BYTES_LIMIT:
                    composer_load_changes[changed] = (
                        "composer loads changed files of over "
                        f"{COMPOSER_FILE_BYTES_LIMIT} bytes in all"
                    )
                elif composer_events > COMPOSER_EVENT_LIMIT:
                    composer_load_changes[changed] = (
                        "composer parses changed files of over "
                        f"{COMPOSER_EVENT_LIMIT} YAML events in all"
                    )
                elif head_payload is None:
                    composer_load_changes[changed] = (
                        "composer cannot load changed file as a corpus file"
                    )
                elif composer_work > COMPOSER_INDEX_WORK_LIMIT:
                    composer_load_changes[changed] = (
                        "composer index work of the changed files is over "
                        f"{COMPOSER_INDEX_WORK_LIMIT}"
                    )
                elif base_content is None:
                    composer_load_changes[changed] = (
                        "composer loads changed file, and its base version "
                        "was not given"
                    )
                else:
                    earlier = base_content(changed)
                    if earlier is not None:
                        # As at the head, and within the bounds left for the
                        # base versions of the change set.
                        base_bytes += len(earlier)
                        base_payload, events_read = None, 0
                        if (
                            base_bytes <= COMPOSER_FILE_BYTES_LIMIT
                            and base_events <= COMPOSER_EVENT_LIMIT
                        ):
                            base_payload, events_read = _composer_payload(
                                earlier,
                                event_budget=COMPOSER_EVENT_LIMIT - base_events,
                            )
                        base_events += events_read
                        if base_payload is not None:
                            base_work += composer_index_work(base_payload)
                        if len(earlier) > COMPOSER_FILE_BYTES_LIMIT:
                            composer_load_changes[changed] = (
                                "composer loaded a base version over "
                                f"{COMPOSER_FILE_BYTES_LIMIT} bytes of changed file"
                            )
                        elif base_bytes > COMPOSER_FILE_BYTES_LIMIT:
                            composer_load_changes[changed] = (
                                "composer loaded base versions of changed files "
                                f"of over {COMPOSER_FILE_BYTES_LIMIT} bytes in all"
                            )
                        elif base_events > COMPOSER_EVENT_LIMIT:
                            composer_load_changes[changed] = (
                                "composer parsed base versions of changed files "
                                f"of over {COMPOSER_EVENT_LIMIT} YAML events in all"
                            )
                        elif base_payload is None:
                            composer_load_changes[changed] = (
                                "composer could not load the base version of "
                                "changed file"
                            )
                        elif base_work > COMPOSER_INDEX_WORK_LIMIT:
                            composer_load_changes[changed] = (
                                "composer index work of the base versions of "
                                f"changed files is over {COMPOSER_INDEX_WORK_LIMIT}"
                            )
        except (OSError, ValueError, yaml.YAMLError) as exc:
            if kind in {"module", "companion", "manifest"}:
                return full(f"could not classify changed {kind} {changed}: {exc}")
            return full(str(exc))
        changed_kinds[changed] = kind
        if kind == "manifest":
            manifest_modules[changed] = module_relative
    added: dict[str, AddedPath] = {}
    if trace is not None:
        assert base_content is not None
        base_is_directory = getattr(base_content, "is_directory", None)
        if not callable(base_is_directory):
            return full(
                "an existence trace needs a protected base tree that can say "
                "which directories the base has"
            )
        # Every added path is checked, of any kind: the trace rule only adds.
        added_names = frozenset(
            changed for changed in changed_kinds if base_content(changed) is None
        )
        for changed in sorted(added_names):
            try:
                added[changed] = added_path(base_is_directory, changed)
            except (OSError, ValueError) as exc:
                return full(
                    f"could not establish which directories added path "
                    f"changes: {changed}: {exc}"
                )
            shared = existence_reasons(trace.shared, added[changed])
            if shared:
                return full(f"shared by every waiver: {shared[0]}")
    # Each entry is (reason label, kind, repository path that is matched). A
    # manifest stands for its module; when the module changed too, the module
    # entry already selects everything the manifest could.
    meaningful: list[tuple[str, str, str]] = []
    for changed, kind in sorted(changed_kinds.items()):
        if kind == "inert":
            continue
        if kind == "manifest":
            module_relative = manifest_modules[changed]
            if changed_kinds.get(module_relative) == "module":
                continue
            meaningful.append(
                (
                    f"{module_relative} (applied manifest {changed})",
                    "module",
                    module_relative,
                )
            )
        else:
            meaningful.append((changed, kind, changed))
    reasons: dict[str, list[str]] = {}
    try:
        with _rulespec_routing_cache_scope(), _rulespec_resolution_cache_scope():
            # Checkout admission is a shared validation dependency even for
            # an empty selection: a symlink anywhere invalidates the tree.
            _reject_rulespec_checkout_symlinks(root, label="waiver audit checkout")
            reader = _ReadSets(root, rulespec_dependency_roots)
            config_changes = sorted(
                changed
                for changed in changed_paths
                if any(
                    aliases.same(root / changed, config)
                    for config in reader.git_config_inputs
                )
            )
            if config_changes:
                return full(f"Git configuration input changed: {config_changes[0]}")
            # This reader contains only fixed-tree dependency discovery;
            # fingerprints retain their independent validation scopes.
            changed_keys = {
                matched: aliases.existing_keys(root / matched)
                for _label, _kind, matched in meaningful
            }
            wanted = frozenset(key for keys in changed_keys.values() for key in keys)
            # Search-root membership is equivalent to materializing the
            # jurisdiction index for changed modules, including deletes.
            parent_keys = {
                matched: aliases.existing_keys((root / matched).parent)
                for _label, kind, matched in meaningful
                if kind == "module"
            }
            ancestor_keys = {
                matched: frozenset(
                    key
                    for ancestor in (root / matched, *(root / matched).parents)
                    for key in aliases.existing_keys(ancestor)
                )
                for _label, kind, matched in meaningful
                if kind == "module"
            }
            for path in ordered:
                try:
                    selected_reasons = _waiver_selection_reasons(
                        reader,
                        aliases,
                        path,
                        meaningful=meaningful,
                        changed_keys=changed_keys,
                        ancestor_keys=ancestor_keys,
                        wanted=wanted,
                        composer_load_changes=composer_load_changes,
                        parent_keys=parent_keys,
                        changed_facts=changed_facts,
                    )
                except (ValueError, yaml.YAMLError) as exc:
                    # A waiver whose own read set cannot be classified is
                    # audited, whatever changed. Every other waiver is still
                    # decided from its own established read set. A filesystem
                    # failure is not a property of one waiver's content: it
                    # leaves this handler and audits every path given.
                    detail = " ".join(str(exc).split())
                    selected_reasons = [
                        f"validation read set could not be established: {detail}"
                    ]
                if added and trace is not None:
                    probes = trace.waivers.get(path)
                    if probes is None:
                        selected_reasons.append(
                            "existence trace has no record of this waiver; "
                            "validation may test whether an added path exists: "
                            f"{min(added)}"
                        )
                    else:
                        for changed in sorted(added):
                            selected_reasons.extend(
                                existence_reasons(probes, added[changed])
                            )
                if selected_reasons:
                    reasons[path] = selected_reasons
    except (OSError, ValueError, yaml.YAMLError, _GitProbeError) as exc:
        return full(f"could not establish validation read set: {exc}")
    return WaiverAuditScope("incremental", tuple(reasons), reasons)
