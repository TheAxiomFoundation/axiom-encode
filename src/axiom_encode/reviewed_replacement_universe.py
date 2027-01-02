"""Whole-tree before/after validation of a reviewed replacement.

``UNIVERSE_VALIDATION_ENABLED`` is ``True``. While it is not exactly ``True``
every public function refuses before it reads anything. The replacement writer
(``cli.py``), the pin cascade and the timing trial
``scripts/time_whole_tree_validation.py`` import this module, each inside a
function. The writer and the pin cascade belong to the replacement lane, and
that lane is off (``REVIEWED_REPLACEMENT_ENABLED``).

Design: ``docs/reviewed-replacement-cross-jurisdiction.md``. The lane never
decides which units a replacement can affect. It compiles every module and
every program of the base tree B and of the candidate tree C with the real
tools, and compares the results:

- every atomic module of every recognized jurisdiction, with the validation
  engine (``compile --program <module> --rulespec-root <tree>``);
- every ProgramSpec under ``programs/``, composed by the pinned composer with
  the tree as its corpus root and compiled by the program engine with the
  exact command of rulespec-us ``tools/build_program_artifacts.py``.

Before any tool runs, ``reference_issues`` scans every YAML file of both
trees (section 4.0 of the design, "Trusted inputs and refusals"): every field
that an engine, the composer or the test executor resolves to a file must be
an exact canonical reference to a module unit of the tree. So every file any
tool reads is inside the tree and bound by the receipt's read set.

The comparison (section 4.4 of the design) uses only what the engines emit:
each compiled entry carries ``id = <module target>#<name>``. Entries outside
the primary must be byte-identical in every artifact; primary entries may
differ only where the ``replacement_check`` report declares a change
(``Permission``). A companion test runs on B and on C, case by case, unless
every file it can read is byte-identical on both trees
(``companion_input_closure``): then its outcome cannot differ. Composition
modules, tests whose input closure cannot be computed, and every test in
the full mode (``TESTS_ALL``) always run.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import stat
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Final, Iterable, Mapping

from .dated_rule_join import DatedRuleJoinError
from .program_year_join import check_composed_program, stage_joined_checkout

# --- The switch. ON. ----------------------------------------------------------
UNIVERSE_VALIDATION_ENABLED: Final[bool] = True
SWITCHED_OFF: Final = "reviewed replacement whole-tree validation is switched off"

REPORT_SCHEMA: Final = "axiom-encode/reviewed-replacement-universe/v1"
PROGRAMS_ROOT: Final = "programs"
UNIT_TIMEOUT_SECONDS: Final = 600
MAX_ARTIFACT_BYTES: Final = 256 * 1024 * 1024
# Fields of a compiled entry that do not change what the engine computes.
DESCRIPTIVE_ENTRY_FIELDS: Final = frozenset({"source", "source_url"})
# Fields of a compiled entry that other entries depend on (its interface).
INTERFACE_ENTRY_FIELDS: Final = frozenset(
    {"dtype", "entity", "period", "unit", "indexed_by", "semantics"}
)
_ENTRY_KINDS: Final = ("derived", "parameters")
# The origin label of a composed program's own rules (they carry no ``id``).
COMPOSITION_ORIGIN: Final = "<composition>"
_IDENTIFIER = re.compile(r"[a-z][a-z0-9_]*")


class UniverseError(ValueError):
    """The whole-tree validation refuses."""


def enabled() -> bool:
    """True only when the switch is exactly ``True``."""
    return UNIVERSE_VALIDATION_ENABLED is True


def _require_enabled() -> None:
    if not enabled():
        raise UniverseError(SWITCHED_OFF)


# --- Units ---------------------------------------------------------------------


@dataclass(frozen=True)
class Units:
    """Every unit of one tree: module paths and program spec paths."""

    modules: tuple[str, ...]
    programs: tuple[str, ...]


def _is_jurisdiction(name: str) -> bool:
    from .reviewed_replacement_receipt import is_jurisdiction

    return is_jurisdiction(name)


# Characters the tools rewrite or split a reference on (review round 7). The
# program engine (``rulespec.rs`` ``resolve_rulespec_import`` and
# ``import_target_to_rulespec_path``) trims whitespace and the quotes ``'``
# and ``"`` from both ends of an import, splits it at the first ``#`` (a
# fragment) and at the first ``:`` (the prefix), trims whitespace and ``/``
# from the path, trims whitespace and quotes again, and appends ``.yaml``
# unless the path ends in ``.yaml`` or ``.yml``. The composer
# (``core._target_for_repo_file``, ``_normalize_import``) builds a module's
# key from its path without its last suffix and strips whitespace and ``/``
# from the ends. Neither tool folds case, decodes percent-escapes or
# normalizes Unicode; the file system may fold case or Unicode forms.
_PATH_FORBIDDEN_CHARACTERS: Final = frozenset("'\"#`")


def path_issues(tree: Path) -> list[str]:
    """Paths under a jurisdiction or ``programs/`` that the tools would rewrite.

    The exact character rule for a module, test or program path in the lane:
    any Unicode character except the quotes ``'``, ``"`` and the backtick,
    ``#``, control characters, and except whitespace at either end of a path
    segment; the path is in Unicode form NFC; a module's name without
    ``.yaml`` does not itself end in ``.yaml`` or ``.yml``; and no two files
    of the tree are equal when case and Unicode form are folded (a
    case-insensitive or normalizing file system would serve one for the
    other). ``:`` inside a segment is allowed (the tools split at the first
    ``:`` only, which is the prefix's); so are inner spaces, percent signs
    and dots, which no tool rewrites.
    """
    import unicodedata

    tree = Path(tree)
    problems = []
    folded: dict[str, str] = {}
    for current, _directories, files in os.walk(tree, followlinks=False):
        for name in files:
            relative = (Path(current) / name).relative_to(tree).as_posix()
            key = unicodedata.normalize("NFC", relative).casefold()
            if key in folded:
                problems.append(
                    f"{relative} and {folded[key]} differ only in case or Unicode form"
                )
            folded[key] = relative
            parts = relative.split("/")
            if not (_is_jurisdiction(parts[0]) or parts[0] == PROGRAMS_ROOT):
                continue
            if len(parts) < 2:
                continue
            reasons = []
            if unicodedata.normalize("NFC", relative) != relative:
                reasons.append("is not in Unicode form NFC")
            # The last segment also without its suffix: the composer keys a
            # module by its path without ``.yaml``, and the engine trims that.
            last = parts[-1].rsplit(".", 1)[0] if "." in parts[-1] else parts[-1]
            for segment in [*parts, last]:
                if _PATH_FORBIDDEN_CHARACTERS & set(segment):
                    reasons.append("holds a quote, backtick or #")
                if any(unicodedata.category(ch) == "Cc" for ch in segment):
                    reasons.append("holds a control character")
                if segment != segment.strip():
                    reasons.append("has whitespace at a segment end")
            stem = relative[: -len(".yaml")] if relative.endswith(".yaml") else ""
            if stem.lower().endswith((".yaml", ".yml")):
                reasons.append("names a module whose name ends in a YAML suffix")
            if reasons:
                problems.append(
                    f"{relative}: the tools would rewrite its reference "
                    f"({'; '.join(sorted(set(reasons)))})"
                )
    return problems


def engine_import_target(raw: str) -> tuple[str, str]:
    """(prefix, file path) of an import exactly as the program engine reads it.

    ``rulespec.rs``: trim whitespace and quotes; cut at the first ``#``;
    trim; split at the first ``:``; trim whitespace and ``/`` from the path;
    trim whitespace and quotes again; append ``.yaml`` unless it ends in
    ``.yaml`` or ``.yml``.
    """
    target = raw.strip().strip("'\"")
    target = target.partition("#")[0].strip()
    prefix, _, relative = target.partition(":")
    relative = relative.strip().strip("/").strip().strip("'\"")
    if not relative.endswith((".yaml", ".yml")):
        relative += ".yaml"
    return prefix, relative


def enumerate_units(tree: Path) -> Units:
    """Every module and program of ``tree``, or refuse.

    No symlink anywhere in the tree. Modules: every ``*.yaml`` that is not a
    ``*.test.yaml`` under a top-level directory that the encoder recognizes as
    a jurisdiction, at any depth (``.axiom`` directories included); another
    YAML suffix there refuses. Programs: every file
    under ``programs/``, each of which must be a ``*.yaml`` ProgramSpec (a
    mapping with a string ``program``), the files the publishing build
    discovers. Any other file under ``programs/`` refuses: the lane cannot
    say whether a composer or a later build reads it.

    The path of every module, test and program must survive the tools'
    reference normalization unchanged (``path_issues``): the composer turns
    a module's file name into an import that the engine trims and splits, so
    a name they would change could make the engine load another file than
    the one the lane records (review round 7).
    """
    _require_enabled()
    import yaml

    root = Path(tree)
    modules: list[str] = []
    programs: list[str] = []
    problems = path_issues(root)
    if problems:
        raise UniverseError("; ".join(problems[:20]))
    for current, directories, files in os.walk(root, followlinks=False):
        base = Path(current)
        for name in [*directories, *files]:
            if (base / name).is_symlink():
                raise UniverseError(
                    f"tree entry {(base / name).relative_to(root)} is a symlink"
                )
        for name in files:
            path = base / name
            relative = PurePosixPath(path.relative_to(root).as_posix())
            parts = relative.parts
            if not stat.S_ISREG(path.lstat().st_mode):
                raise UniverseError(f"tree entry {relative} is not a regular file")
            if parts[0] == PROGRAMS_ROOT:
                if not name.endswith(".yaml") or name.endswith(".test.yaml"):
                    raise UniverseError(
                        f"{relative} under programs/ is not a .yaml ProgramSpec"
                    )
                try:
                    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
                except (UnicodeError, yaml.YAMLError) as exc:
                    raise UniverseError(f"{relative} is not YAML: {exc}") from exc
                if not isinstance(payload, dict) or not isinstance(
                    payload.get("program"), str
                ):
                    raise UniverseError(f"{relative} is not a ProgramSpec")
                programs.append(relative.as_posix())
                continue
            if len(parts) > 1 and _is_jurisdiction(parts[0]):
                # Every module the engines accept is a unit, inside a
                # ``.axiom`` directory too: no path component is excluded.
                lowered = name.lower()
                if lowered.endswith((".yml", ".yaml")) and not name.endswith(".yaml"):
                    raise UniverseError(
                        f"{relative} is a YAML file with another suffix than .yaml"
                    )
                if name.endswith(".yaml") and not name.endswith(".test.yaml"):
                    modules.append(relative.as_posix())
    return Units(tuple(sorted(modules)), tuple(sorted(programs)))


# --- Trusted inputs: the static reference scan -------------------------------------
#
# Every field that a tool of the lane resolves to a file, read from the tools'
# own source at their RuleSpec pins (design section 4.0):
#
# - program engine ``axiom_artifact_rules_engine_ref`` (``compile``,
#   ``rulespec.rs``): top-level ``extends`` (a filesystem path joined to the
#   file's directory; an absolute path replaces it) and top-level ``imports``
#   (``<prefix>:<path>`` searched under ``AXIOM_RULESPEC_REPO_ROOTS``, every
#   ancestor, ``_axiom`` and the working directory; anything else a relative
#   or absolute filesystem path, ``.yaml`` appended);
# - validation engine ``axiom_rules_engine_ref`` (``compile``): top-level
#   ``imports`` (exact ``<prefix>:<atomic root>/<path>[#fragment]`` under the
#   explicit ``--rulespec-root``; ``extends`` is refused);
# - composer ``axiom_compose_ref``: every ``*.yaml``/``*.yml`` under the root
#   is a corpus module, with its top-level ``imports``; a ProgramSpec's
#   ``program``, ``scope`` anchors (every key but ``jurisdictions``,
#   ``include``, ``exclude``; ``<prefix>:<path>`` or a path under the scope's
#   prefix) and ``scope.jurisdictions``;
# - test executor (``cli._execute_rulespec_test_file``,
#   ``companion_entities``): every ``<prefix>:<path>#<name>`` key of a case,
#   and the ``imports`` of the module it names.
#
# The scan refuses unless each of these is an exact canonical reference to a
# module unit of the tree: no ``extends`` at all, no relative, absolute,
# ``..``, home, environment or URL form, no suffix, no reference into an
# owner-manifest directory, no file outside ``Units.modules``. So every file
# that any tool reads is a module of the tree, and the tree is bound.

_SCOPE_FILTER_KEYS: Final = frozenset({"jurisdictions", "include", "exclude"})
_REFERENCE_FRAGMENT = re.compile(r"[A-Za-z0-9_.-]+")
_SEGMENT_FORBIDDEN = re.compile(r"[\s\\\"'#$%`*?<>|{}\[\]\x00-\x1f\x7f]")
_SHADOW_NAMES: Final = ("_axiom",)
_SHADOW_PREFIX: Final = "rulespec-"


def _reference_module(reference: object) -> str | None:
    """The tree path an exact ``<prefix>:<path>[#fragment]`` names, or None.

    Exact means: no surrounding or inner whitespace or quotes (the engines
    trim them, the composer strips slashes), a jurisdiction prefix, no
    empty, ``.``, ``..`` or ``~`` segment, no file suffix, and at most one
    plain fragment.
    """
    if not isinstance(reference, str):
        return None
    module, separator, fragment = reference.partition("#")
    if separator and _REFERENCE_FRAGMENT.fullmatch(fragment) is None:
        return None
    prefix, colon, relative = module.partition(":")
    if not colon or not _is_jurisdiction(prefix):
        return None
    segments = relative.split("/")
    if (
        len(segments) < 2
        or any(
            segment in {"", ".", ".."}
            or segment.startswith("~")
            or _SEGMENT_FORBIDDEN.search(segment) is not None
            for segment in segments
        )
        or segments[-1].lower().endswith((".yaml", ".yml", ".json", ".test"))
    ):
        return None
    return f"{prefix}/{relative}.yaml"


def _load_yaml_with_duplicates(text: str) -> tuple[object, list[tuple[bool, str]]]:
    """Parse one YAML document as PyYAML's safe loader does (merge keys
    included) and report every duplicated explicit mapping key as
    ``(at the top level, key)``. serde_yaml (both engines) refuses a
    duplicate where PyYAML (composer, test executor) keeps the last one.
    """
    import yaml

    duplicates: list[tuple[bool, str]] = []
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)(text)
    try:
        root = loader.get_single_node()

        def mapping(constructor, node, deep=False):
            seen = set()
            for key_node, _value in node.value:
                if key_node.tag == "tag:yaml.org,2002:merge":
                    continue
                key = constructor.construct_object(key_node, deep=True)
                try:
                    if key in seen:
                        duplicates.append((node is root, str(key)))
                    seen.add(key)
                except TypeError:
                    duplicates.append((node is root, repr(key)))
            return yaml.constructor.SafeConstructor.construct_mapping(
                constructor, node, deep=deep
            )

        loader.yaml_constructors = {
            **loader.yaml_constructors,
            "tag:yaml.org,2002:map": lambda c, n: mapping(c, n, deep=True),
        }
        data = loader.construct_document(root) if root is not None else None
    finally:
        loader.dispose()
    return data, duplicates


def _all_strings(node: object) -> Iterable[str]:
    """Every string of a parsed YAML value, mapping keys included."""
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for key, value in node.items():
            yield from _all_strings(key)
            yield from _all_strings(value)
    elif isinstance(node, list):
        for value in node:
            yield from _all_strings(value)


def _decoded_keys(node: object) -> set[object]:
    """Every decoded mapping key of a parsed YAML value, at any depth."""
    keys: set[object] = set()
    stack = [node]
    while stack:
        current = stack.pop()
        if isinstance(current, dict):
            for key, value in current.items():
                try:
                    keys.add(key)
                except TypeError:
                    keys.add(repr(key))
                stack.append(key)
                stack.append(value)
        elif isinstance(current, list):
            stack.extend(current)
    return keys


def reference_issues(tree: Path, units: Units) -> list[str]:
    """Why a tool could read a file of ``tree`` that is not a module unit.

    Every regular YAML file of the tree (any directory; ``.yaml`` and
    ``.yml``; test files included) must parse with unique keys, must not
    contain an ``extends`` key, and every reference field listed above must
    name a module of ``units``; a reference whose prefix is the tree's
    country must not also name a file at the tree root (the program engine
    tries the tree as a standalone repository first). No path component of
    the tree may be named ``_axiom`` or ``rulespec-*`` (a rule repository
    the program engine would search inside the tree). Install paths (the
    owner manifests) are ``.json`` and are never units, so no reference can
    name one; a reference into an owner-manifest directory refuses by name
    too.
    """
    _require_enabled()
    from .reviewed_replacement_receipt import MANIFEST_DIR

    tree = Path(tree)
    modules = set(units.modules)
    country = tree.name.removeprefix(_SHADOW_PREFIX)
    problems: list[str] = []

    def check(relative: str, label: str, reference: object) -> None:
        module = _reference_module(reference)
        if module is None:
            problems.append(
                f"{relative}: {label} {reference!r} is not an exact module reference"
            )
            return
        if module.partition("/")[2].startswith(MANIFEST_DIR + "/"):
            problems.append(
                f"{relative}: {label} {reference!r} reads an owner-manifest directory"
            )
            return
        if module not in modules:
            problems.append(
                f"{relative}: {label} {reference!r} names no module of the tree"
            )
            return
        prefix, _, rest = module.partition("/")
        if prefix == country and (tree / rest).exists():
            problems.append(
                f"{relative}: {label} {reference!r} is shadowed by {rest} at the tree root"
            )

    for current, directories, files in os.walk(tree, followlinks=False):
        base = Path(current)
        for name in [*directories, *files]:
            if name in _SHADOW_NAMES or name.startswith(_SHADOW_PREFIX):
                problems.append(
                    f"{(base / name).relative_to(tree).as_posix()} is named like a rule repository"
                )
        for name in files:
            if not name.lower().endswith((".yaml", ".yml")):
                continue
            path = base / name
            relative = path.relative_to(tree).as_posix()
            test_file = name.endswith((".test.yaml", ".test.yml"))
            try:
                text = path.read_text(encoding="utf-8")
                payload, duplicates = _load_yaml_with_duplicates(text)
            except Exception as exc:  # noqa: BLE001 - any parse failure refuses
                problems.append(f"{relative}: not YAML: {str(exc)[:200]}")
                continue
            # A duplicated key can hide a reference from one parser: refused
            # at the top level (where reference fields live) and anywhere in
            # a test file (where any key can be a reference).
            for top, key in duplicates:
                if top or test_file:
                    problems.append(f"{relative}: duplicated key {key!r}")
            # Decided on the decoded structure, never on raw text: an escaped
            # key (``"\u0065xtends"``) decodes to ``extends`` in every parser.
            if "extends" in _decoded_keys(payload):
                problems.append(f"{relative}: declares an extends key")
            if test_file:
                # The executor resolves every ``<prefix>:<path>#<name>``
                # string; any string with a ``#`` must be an exact one, so
                # no other spelling can be read as a reference.
                for value in _all_strings(payload):
                    if "#" in value:
                        check(relative, "test reference", value)
                continue
            if not isinstance(payload, dict):
                continue
            if payload.get("imports") is not None:
                imports = payload["imports"]
                if not isinstance(imports, list):
                    problems.append(f"{relative}: imports is not a list")
                else:
                    for item in imports:
                        check(relative, "import", item)
            if relative.startswith(PROGRAMS_ROOT + "/"):
                program = payload.get("program")
                scope = payload.get("scope") or {}
                if not isinstance(program, str) or not isinstance(scope, dict):
                    problems.append(f"{relative}: program or scope is malformed")
                    continue
                state = program.split("/", 1)[0]
                for key, anchors in scope.items():
                    if not isinstance(key, str) or not isinstance(anchors, list):
                        problems.append(f"{relative}: scope {key!r} is malformed")
                        continue
                    if key == "jurisdictions":
                        for item in anchors:
                            if not isinstance(item, str) or not _is_jurisdiction(item):
                                problems.append(
                                    f"{relative}: scope jurisdiction {item!r} is not one"
                                )
                        continue
                    if key in _SCOPE_FILTER_KEYS:
                        continue
                    prefix = {"federal": "us", "state": state}.get(key, key)
                    for anchor in anchors:
                        reference = (
                            anchor
                            if isinstance(anchor, str) and ":" in anchor
                            else f"{prefix}:{anchor}"
                        )
                        check(relative, "scope anchor", reference)
    return problems


# --- Tools -----------------------------------------------------------------------


@dataclass(frozen=True)
class Tools:
    """The three tools, each by path and the identity recorded in the receipt."""

    validation_engine: Path
    program_engine: Path
    composer: Path
    identities: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    # The bound engine checkout the encoder's test executor binds.
    validation_engine_checkout: Path | None = None


@dataclass(frozen=True)
class UnitResult:
    """One unit on one tree."""

    ok: bool
    error: str | None
    artifact_sha256: str | None
    artifact: Mapping | None = field(default=None, compare=False, repr=False)
    # The sha256 of the complete labelled diagnostic (every line), so two
    # failures are the same only when the whole output is.
    error_sha256: str | None = None
    # A program's own rules: the names of the composed document's ``rules``
    # (the composer's transformations). Only these may compile without an
    # ``id``; ``None`` for a module, where every entry must carry one.
    composition_rules: frozenset[str] | None = field(default=None, compare=False)
    # A program's composed imports as the pinned composer wrote them (its
    # dependency closure), when the composer succeeded; ``None`` otherwise.
    # The source of truth for which programs serve a module.
    composed_imports: frozenset[str] | None = field(default=None, compare=False)
    # The module files the program engine loads for that composed program:
    # the closure of its imports, resolved as the engine resolves them
    # (``engine_closure``); ``None`` when it cannot be established.
    loaded_modules: frozenset[str] | None = field(default=None, compare=False)


def _clean_env(**extra: str) -> dict[str, str]:
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("AXIOM_RULESPEC_REPO_ROOTS")
    }
    env.update(extra)
    return env


_MANGLED = re.compile(r"[^A-Za-z0-9_.-]+")
# The usual limit on one file name (NAME_MAX), in bytes.
_MAX_FILE_NAME: Final = 255


def _labelled(text: str, tree: Path, work: Path) -> str:
    """The whole diagnostic with the tree and work paths as fixed labels.

    Both trees are named ``rulespec-<country>`` but live in different
    directories, and every unit runs in its own work directory, so the same
    failure on B and C must read the same. The test executor also embeds the
    absolute path in file names with every other character replaced by
    ``_`` (``cli._safe_artifact_stem``); that form is labelled too.
    """
    text = text.strip()
    for path, label in ((work, "<work>"), (tree, "<tree>")):
        text = text.replace(str(path), label)
        text = text.replace(_MANGLED.sub("_", str(path)), label)
    return text


def _normalize(text: str, tree: Path, work: Path) -> str:
    """The first line of the labelled diagnostic, for people (bounded).

    The engine's warnings are passed over when an error follows them.
    """
    from .harness.import_load_guard import without_engine_warnings

    error = without_engine_warnings(_labelled(text, tree, work))
    return (error.splitlines() or [""])[0][:1000]


def _failure(prefix: str, text: str, tree: Path, work: Path) -> "UnitResult":
    labelled = prefix + _labelled(text, tree, work)
    return UnitResult(
        False,
        prefix + _normalize(text, tree, work),
        None,
        error_sha256=hashlib.sha256(labelled.encode("utf-8")).hexdigest(),
    )


def _read_artifact(path: Path) -> tuple[str, Mapping]:
    raw = path.read_bytes()
    if len(raw) > MAX_ARTIFACT_BYTES:
        raise UniverseError(f"compiled artifact {path.name} exceeds its byte bound")
    data = json.loads(raw)
    if not isinstance(data, dict) or not isinstance(data.get("program"), dict):
        raise UniverseError(f"compiled artifact {path.name} has no program")
    return hashlib.sha256(raw).hexdigest(), data


def _run(command: list[str], *, cwd: Path, env: Mapping[str, str]):
    try:
        return subprocess.run(
            command,
            cwd=cwd,
            env=dict(env),
            capture_output=True,
            text=True,
            check=False,
            timeout=UNIT_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired as exc:
        raise UniverseError(f"{command[0]} timed out on a unit") from exc


def compile_module(tools: Tools, tree: Path, module: str, work: Path) -> UnitResult:
    """Atomic compile of one module with the validation engine."""
    _require_enabled()
    output = work / "artifact.json"
    result = _run(
        [
            str(tools.validation_engine),
            "compile",
            "--program",
            str(tree / module),
            "--rulespec-root",
            str(tree),
            "--output",
            str(output),
        ],
        cwd=work,
        env=_clean_env(),
    )
    if result.returncode != 0:
        return _failure("", result.stderr + result.stdout, tree, work)
    digest, data = _read_artifact(output)
    return UnitResult(True, None, digest, data)


def compile_program(tools: Tools, tree: Path, spec: str, work: Path) -> UnitResult:
    """Compose one ProgramSpec and compile it as the publishing build does."""
    _require_enabled()
    composed = work / "composed.yaml"
    # The build joins two years of one document before it composes, and so does
    # this; the composer, the closure and the engine then read the staged tree.
    program_spec = tree / spec
    try:
        joined = stage_joined_checkout(tree, program_spec, work)
    except DatedRuleJoinError as exc:
        return _failure("join: ", str(exc), tree, work)
    if joined is not None:
        tree, program_spec = joined.root, joined.spec
    result = _run(
        [
            str(tools.composer),
            str(program_spec),
            "-o",
            str(composed),
            "--rulespec-root",
            str(tree),
        ],
        cwd=work,
        env=_clean_env(),
    )
    if result.returncode != 0:
        return _failure("compose: ", result.stderr + result.stdout, tree, work)
    if joined is not None:
        try:
            check_composed_program(joined, composed)
        except DatedRuleJoinError as exc:
            return _failure("join: ", str(exc), tree, work)
    imports = _composed_imports(composed)
    try:
        loaded = engine_closure(tree, imports)
    except UniverseError:
        loaded = None
    output = work / "artifact.json"
    result = _run(
        [
            str(tools.program_engine),
            "compile",
            "--program",
            str(composed),
            "--output",
            str(output),
        ],
        cwd=work,
        env=_clean_env(AXIOM_RULESPEC_REPO_ROOTS=str(tree)),
    )
    if result.returncode != 0:
        failure = _failure("compile: ", result.stderr + result.stdout, tree, work)
        return UnitResult(
            failure.ok,
            failure.error,
            None,
            error_sha256=failure.error_sha256,
            composed_imports=imports,
            loaded_modules=loaded,
        )
    digest, data = _read_artifact(output)
    if loaded is not None:
        # Cross-check with the engine's own evidence: every compiled entry's
        # origin module must be in the closure the lane computed.
        origins = {
            "{0}/{2}.yaml".format(*str(item.get("id")).partition("#")[0].partition(":"))
            for kind in _ENTRY_KINDS
            for item in data.get("program", {}).get(kind) or []
            if isinstance(item, dict) and item.get("id") is not None
        }
        missing = sorted(origins - loaded)
        if missing:
            raise UniverseError(
                f"{spec}: the engine compiled entries of modules outside the "
                f"import closure the lane computed: {', '.join(missing[:10])}"
            )
    return UnitResult(
        True,
        None,
        digest,
        data,
        composition_rules=_composed_rule_names(composed),
        composed_imports=imports,
        loaded_modules=loaded,
    )


_IMPORTS_CACHE: dict[tuple[str, int, int], object] = {}


def _module_imports(path: Path) -> object:
    """A module file's decoded top-level ``imports`` (cached by identity)."""
    import yaml

    status = path.stat()
    key = (str(path), status.st_mtime_ns, status.st_size)
    if key not in _IMPORTS_CACHE:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        _IMPORTS_CACHE[key] = (
            payload.get("imports") if isinstance(payload, dict) else None
        )
    return _IMPORTS_CACHE[key]


def engine_closure(tree: Path, roots: Iterable[str]) -> frozenset[str]:
    """The module files the program engine loads for these imports, or refuse.

    The engine (``rulespec.rs`` ``load_rulespec_document_inner``) loads every
    import of every loaded module, recursively; a canonical
    ``<prefix>:<path>`` resolves to the first existing file among, in the
    engine's order (``candidate_rule_repo_roots`` with the tree as the only
    repository root): ``<tree>/<path>.yaml`` when the tree is named
    ``rulespec-<prefix>`` (otherwise ``<tree>/rulespec-<prefix>/...``), then
    ``<tree>/<prefix>/<path>.yaml``. The composer's own imports can stop
    short of this closure (it indexes modules under its corpus keys), so the
    closure is computed here from the module files. An import that resolves
    to no file, to a file that is not a module unit of the tree, or that is
    not a canonical reference refuses.
    """
    tree = Path(tree)

    def is_module(path: str) -> bool:
        # The rule of ``enumerate_units`` (symlinks and other suffixes were
        # refused when the units were enumerated).
        parts = path.split("/")
        return (
            len(parts) > 1
            and _is_jurisdiction(parts[0])
            and path.endswith(".yaml")
            and not path.endswith(".test.yaml")
        )

    def resolve(target: str) -> str:
        # Exactly the engine's reading of the import; an import the engine
        # would read differently from its raw text refuses (composer-made
        # imports included: they come from file names).
        raw = target.partition("#")[0]
        if ":" not in raw:
            raise UniverseError(f"import {target!r} is not a canonical reference")
        prefix, relative = engine_import_target(target)
        if (
            not _is_jurisdiction(prefix)
            or not raw.partition(":")[2]
            or f"{prefix}:{raw.partition(':')[2]}" != raw
            or relative
            != (
                raw.partition(":")[2]
                if raw.endswith((".yaml", ".yml"))
                else raw.partition(":")[2] + ".yaml"
            )
        ):
            raise UniverseError(
                f"import {target!r} is not a canonical reference or the engine "
                "would read it differently"
            )
        legacy = (
            Path(relative)
            if tree.name == f"rulespec-{prefix}"
            else Path(f"rulespec-{prefix}") / relative
        )
        for candidate in (legacy, Path(prefix) / relative):
            if (tree / candidate).is_file():
                path = candidate.as_posix()
                if not is_module(path):
                    raise UniverseError(
                        f"import {target!r} loads {path}, which is not a module"
                    )
                return path
        raise UniverseError(f"import {target!r} resolves to no file of the tree")

    loaded: set[str] = set()
    pending = [resolve(item) for item in roots]
    while pending:
        path = pending.pop()
        if path in loaded:
            continue
        loaded.add(path)
        imports = _module_imports(tree / path)
        if imports is None:
            continue
        if not isinstance(imports, list) or not all(
            isinstance(item, str) for item in imports
        ):
            raise UniverseError(f"{path}: imports are malformed")
        pending.extend(resolve(item) for item in imports)
    return frozenset(loaded)


def _composed_imports(composed: Path) -> frozenset[str]:
    """The composed program's ``imports`` (module targets), or refuse."""
    import yaml

    payload = yaml.safe_load(composed.read_text(encoding="utf-8"))
    imports = payload.get("imports") if isinstance(payload, dict) else None
    if imports is None:
        return frozenset()
    if not isinstance(imports, list) or not all(isinstance(i, str) for i in imports):
        raise UniverseError("the composed program's imports are malformed")
    return frozenset(item.partition("#")[0].strip() for item in imports)


def served_modules(
    results: Mapping[str, "UnitResult"], units: "Units", country: str
) -> tuple[dict[str, list[str]], list[str]]:
    """({module: programs that load it}, programs with an unknown closure).

    A program serves every module the program engine loads for its composed
    program (``UnitResult.loaded_modules``, the closure of the composer's
    imports resolved as the engine resolves them), not only the modules the
    composer's own ``imports`` name (review round 6). A program whose
    composer run failed, or whose closure could not be established, is
    listed as unknown. ``country`` is kept for callers; the closure already
    holds tree paths.
    """
    served: dict[str, list[str]] = {}
    unknown = []
    for program in units.programs:
        loaded = results[program].loaded_modules
        if loaded is None:
            unknown.append(program)
            continue
        for module in loaded:
            served.setdefault(module, []).append(program)
    return {key: sorted(value) for key, value in sorted(served.items())}, unknown


def _composed_rule_names(composed: Path) -> frozenset[str]:
    """The names of the composed document's own rules, or refuse."""
    import yaml

    payload = yaml.safe_load(composed.read_text(encoding="utf-8"))
    rules = payload.get("rules") if isinstance(payload, dict) else None
    names = [
        rule.get("name") if isinstance(rule, dict) else None for rule in rules or []
    ]
    if not all(isinstance(name, str) and name for name in names) or len(
        set(names)
    ) != len(names):
        raise UniverseError("the composed program's own rules are not uniquely named")
    return frozenset(names)


WORK_DIRECTORY: Final = "work"


_PREFIX_TOKEN = re.compile(r"([a-z0-9_][a-z0-9_-]*):(?=[A-Za-z0-9_./-])")


def import_prefixes(tree: Path, units: "Units") -> set[str]:
    """Every prefix the tools could look up a rule repository for.

    A deliberate superset: every ``<prefix>:`` token followed by a path
    character anywhere in a unit's text, every jurisdiction directory, and
    every program id's jurisdiction and scope key.
    """
    _require_enabled()
    import yaml

    tree = Path(tree)
    prefixes: set[str] = set()
    for path in (*units.modules, *units.programs):
        text = (tree / path).read_text(encoding="utf-8", errors="replace")
        prefixes.update(_PREFIX_TOKEN.findall(text))
        # The decoded strings too: an escaped spelling hides from the text.
        try:
            decoded = _load_yaml_with_duplicates(text)[0]
        except Exception:  # noqa: BLE001 - the reference scan refuses it
            decoded = None
        for value in _all_strings(decoded):
            prefixes.update(_PREFIX_TOKEN.findall(value))
        prefixes.add(path.split("/", 1)[0])
    for spec in units.programs:
        try:
            payload = yaml.safe_load((tree / spec).read_text(encoding="utf-8"))
        except yaml.YAMLError:
            continue
        if not isinstance(payload, dict):
            continue
        program = str(payload.get("program", "")).strip()
        prefixes.add(program.split("/", 1)[0])
        scope = payload.get("scope")
        if isinstance(scope, dict):
            prefixes.update(str(key).strip() for key in scope)
    return {prefix for prefix in prefixes if prefix}


def isolation_issues(tree: Path, prefixes: set[str] | None = None) -> list[str]:
    """Why the tools could read rule files outside ``tree``, or nothing.

    The program engine looks for a rule repository at the
    ``AXIOM_RULESPEC_REPO_ROOTS`` roots it is given, then beside and inside
    every ancestor of an importing file and in its working directory, under
    the names ``rulespec-<prefix>``, ``rulespec-<country>`` and ``_axiom``.
    ``tree`` must be the only entry of its isolated parent next to the
    ``work`` directory where every compose and compile runs; no ancestor may
    be named like a rule repository; and no ancestor may hold an entry with
    one of those names for any prefix the tree could import
    (``import_prefixes``; every ``rulespec-`` name when ``prefixes`` is
    ``None``). The artifacts are checked afterwards too
    (``outside_origins``).
    """
    _require_enabled()
    tree = Path(tree).resolve()
    isolated = tree.parent
    if prefixes is None:
        refused = None
    else:
        countries = {prefix.split("-", 1)[0] for prefix in prefixes}
        refused = {"_axiom"} | {f"rulespec-{name}" for name in prefixes | countries}
    problems = []
    children = sorted(child.name for child in isolated.iterdir())
    if children not in ([tree.name], sorted([tree.name, WORK_DIRECTORY])):
        problems.append(f"{isolated} holds more than the tree and its work directory")
    for ancestor in [isolated, *isolated.parents]:
        if ancestor.name.startswith("rulespec-") or ancestor.name == "_axiom":
            problems.append(f"ancestor {ancestor} is named like a rule repository")
        if ancestor == isolated:
            continue
        try:
            names = [child.name for child in ancestor.iterdir()]
        except OSError as exc:
            problems.append(f"cannot list ancestor {ancestor}: {exc}")
            continue
        for name in names:
            if (
                refused is None and (name.startswith("rulespec-") or name == "_axiom")
            ) or (refused is not None and name in refused):
                problems.append(f"{ancestor / name} could be read as a rule repository")
    return problems


def outside_origins(
    artifact: Mapping,
    units: "Units",
    composition_rules: frozenset[str] | None = None,
) -> list[str]:
    """Origins of compiled entries that are not module files of the tree.

    An entry without an ``id`` has no origin module. Only a composed
    program's own rules may have none (``composition_rules``, the names of
    the composed document's rules); any other such entry came from a file
    without a ``rulespec-`` repository in its path, outside every tree, and
    refuses.
    """
    modules = set(units.modules)
    allowed = composition_rules or frozenset()
    found = set()
    for kind in _ENTRY_KINDS:
        for item in artifact.get("program", {}).get(kind) or []:
            ident = item.get("id") if isinstance(item, dict) else None
            if ident is None:
                name = item.get("name") if isinstance(item, dict) else None
                if name not in allowed:
                    found.add(f"<no origin>#{name}")
                continue
            if not isinstance(ident, str):
                found.add(f"<malformed id {ident!r}>")
                continue
            target = ident.partition("#")[0]
            jurisdiction, _, rest = target.partition(":")
            if f"{jurisdiction}/{rest}.yaml" not in modules:
                found.add(target)
    return sorted(found)


def run_tree(
    tools: Tools, tree: Path, units: Units, *, workers: int = 4
) -> dict[str, UnitResult]:
    """Compile every unit of ``tree``; keyed by tree-relative path.

    Refuses a tree that is not isolated (``isolation_issues``), runs every
    unit in a fresh directory under the isolated ``work`` directory, and
    refuses an artifact that holds an entry from outside the tree.
    """
    _require_enabled()
    tree = Path(tree).resolve()
    (tree.parent / WORK_DIRECTORY).mkdir(exist_ok=True)
    problems = isolation_issues(tree, import_prefixes(tree, units))
    if problems:
        raise UniverseError("the tree is not isolated: " + "; ".join(problems))

    def one(item: tuple[str, str]) -> tuple[str, UnitResult]:
        kind, path = item
        with tempfile.TemporaryDirectory(
            prefix="unit-", dir=tree.parent / WORK_DIRECTORY
        ) as temporary:
            work = Path(temporary).resolve()
            if kind == "module":
                result = compile_module(tools, tree, path, work)
            else:
                result = compile_program(tools, tree, path, work)
        if result.ok:
            outside = outside_origins(
                result.artifact or {}, units, result.composition_rules
            )
            if outside:
                raise UniverseError(
                    f"{path} compiled entries from outside the tree: "
                    + ", ".join(outside)
                )
        return path, result

    items = [("module", path) for path in units.modules] + [
        ("program", path) for path in units.programs
    ]
    with ThreadPoolExecutor(max(1, workers)) as pool:
        return dict(pool.map(one, items))


# --- Comparison --------------------------------------------------------------------


def _target_of(module: str) -> str:
    jurisdiction, _, rest = module.partition("/")
    return f"{jurisdiction}:{rest.removesuffix('.yaml')}"


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def split_entries(
    artifact: Mapping, primary_target: str
) -> tuple[dict[str, Mapping], dict[str, Mapping], str]:
    """(primary entries, other entries, canonical rest) of one artifact.

    The rest is the artifact without its entries, without ``engine_version``
    and ``metadata.provenance``, with ``metadata.evaluation_order`` and
    ``metadata.input_catalog`` restricted to what does not belong to the
    primary. Entries are keyed by their ``id``; a composed program's own rule
    has none and is keyed by its name under ``COMPOSITION_ORIGIN``; a
    malformed or duplicated key refuses.

    Each entry is returned with its effective definition: the runtime
    resolves an entry's ``unit`` against the program's unit table (the
    engines' ``ProgramSpec::to_program`` turns a currency's ``minor_units``
    into the precision of the entry's ``rounding``), so the unit definition
    the entry names is part of the entry (``EFFECTIVE_UNIT_FIELD``). The
    other program tables an entry resolves at runtime are relations and
    other entries, which are compared on their own (the rest and the
    entries).
    """
    program = artifact["program"]
    unit_table: dict[object, list] = {}
    for unit in program.get("units") or []:
        if isinstance(unit, dict):
            unit_table.setdefault(unit.get("name"), []).append(unit)
    primary: dict[str, Mapping] = {}
    other: dict[str, Mapping] = {}
    for kind in _ENTRY_KINDS:
        items = program.get(kind) or []
        if not isinstance(items, list):
            raise UniverseError(f"compiled {kind} is not a list")
        for item in items:
            ident = item.get("id") if isinstance(item, dict) else None
            if ident is None and isinstance(item, dict):
                # A rule of the composed program itself (a transformation):
                # no origin module. Keyed by name; it comes from the
                # ProgramSpec, whose bytes the replacement does not change.
                name = item.get("name")
                if not isinstance(name, str) or not name:
                    raise UniverseError("a composed program entry has no name")
                ident = f"{COMPOSITION_ORIGIN}#{name}"
            if not isinstance(ident, str) or "#" not in ident:
                raise UniverseError("a compiled entry has no target#name id")
            key = f"{kind}:{ident}"
            bucket = primary if ident.partition("#")[0] == primary_target else other
            if key in primary or key in other:
                raise UniverseError(f"compiled entry {ident} appears twice")
            if isinstance(item, dict) and "unit" in item:
                item = {**item, EFFECTIVE_UNIT_FIELD: unit_table.get(item["unit"])}
            bucket[key] = item
    primary_names = {key.partition("#")[2] for key in primary}
    rest = {key: value for key, value in artifact.items() if key != "engine_version"}
    rest["program"] = {
        key: value for key, value in program.items() if key not in _ENTRY_KINDS
    }
    metadata = dict(artifact.get("metadata") or {})
    metadata.pop("provenance", None)
    order = metadata.get("evaluation_order")
    if isinstance(order, list):
        metadata["evaluation_order"] = [
            name for name in order if name not in primary_names
        ]
    catalog = metadata.get("input_catalog")
    if isinstance(catalog, list):
        metadata["input_catalog"] = [
            item
            for item in catalog
            if not (
                isinstance(item, dict)
                and str(item.get("canonical_request_name", "")).startswith(
                    primary_target + "#"
                )
            )
        ]
    # fast_path is derived from the whole program; the loader recomputes it.
    metadata.pop("fast_path", None)
    rest["metadata"] = metadata
    # The unit table: the engine emits it only when the program has entries
    # (a primary whose last rule goes away drops it from its own artifact).
    # Every unit that an entry outside the primary names must stay identical;
    # other unit definitions belong to the primary.
    units = program.get("units")
    if isinstance(units, list):
        used = {text for entry in other.values() for text in _strings(entry)}
        rest["program"]["units"] = [
            unit
            for unit in units
            if not isinstance(unit, dict) or unit.get("name") in used
        ]
    return primary, other, _canonical(rest)


def _strings(node: object) -> Iterable[str]:
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for value in node.values():
            yield from _strings(value)
    elif isinstance(node, list):
        for value in node:
            yield from _strings(value)


@dataclass
class Comparison:
    """The outcome of comparing one unit on B and C."""

    path: str
    kind: str
    status: str  # identical, changed, newly-compiles, pre-existing-failure
    refusals: list[str] = field(default_factory=list)
    changed_primary_entries: list[str] = field(default_factory=list)
    holds_primary: bool = False


_DATE_FIELDS: Final = ("effective_from", "effective_to")
# The resolved unit definition an entry names (see ``split_entries``).
EFFECTIVE_UNIT_FIELD: Final = "<unit definition>"


def _timeline(entry: Mapping) -> list[tuple[str | None, str | None, str]]:
    """When each definition of a compiled entry applies, as merged segments.

    ``(start, end, definition)``; ``None`` is an open end. An entry without
    ``versions`` applies its ``expr`` at every date (the program engine
    compiles a single open-ended version that way). Adjacent segments with
    the same definition are merged.
    """
    # Fields that apply at every date are part of every segment's definition.
    everywhere = {key: entry.get(key) for key in ("rounding", EFFECTIVE_UNIT_FIELD)}
    versions = entry.get("versions")
    if not versions:
        return [(None, None, _canonical([entry.get("expr"), everywhere]))]
    ordered = sorted(
        (version for version in versions if isinstance(version, dict)),
        key=lambda version: str(version.get("effective_from") or ""),
    )
    if len(ordered) != len(versions):
        raise UniverseError("a compiled version is not a mapping")
    segments: list[tuple[str | None, str | None, str]] = []
    for index, version in enumerate(ordered):
        start = version.get("effective_from")
        end = version.get("effective_to")
        if end is None and index + 1 < len(ordered):
            end = ordered[index + 1].get("effective_from")
        definition = _canonical(
            [{k: v for k, v in version.items() if k not in _DATE_FIELDS}, everywhere]
        )
        if segments and segments[-1][1] == start and segments[-1][2] == definition:
            segments[-1] = (segments[-1][0], end, definition)
        else:
            segments.append((start, end, definition))
    return segments


def _before(
    segments: list[tuple[str | None, str | None, str]], date: str
) -> list[tuple[str | None, str | None, str]]:
    """The part of a timeline before ``date`` (ISO dates compare as text)."""
    clipped = []
    for start, end, definition in segments:
        if start is not None and start >= date:
            continue
        clipped.append((start, date if end is None or end > date else end, definition))
    return clipped


# Fields of a compiled entry that decide its value: the definitions, the
# rounding mode and the resolved unit definition (its precision). A change
# of any of them is a behaviour change and needs a dated behaviour
# declaration; rounding and unit apply at every date.
DEFINITION_ENTRY_FIELDS: Final = frozenset(
    {"expr", "versions", "rounding", EFFECTIVE_UNIT_FIELD}
)


@dataclass(frozen=True)
class Permission:
    """What the declarations of one primary export permit (section 4.4).

    One capability per declaration kind, never one flag for "the whole
    entry":

    - ``appear``: the entry may be added (``exports.added``);
    - ``disappear``: the entry may be removed (``exports.removed``);
    - ``fields``: compiled fields other than the definitions that may change
      (``exports.type_changed`` names them); ``None`` when none is declared;
    - ``definitions_from``: the definitions (``expr``, ``versions``) may
      change only from this date (a ``behavior_changes`` record); ``None``
      when no behaviour change is declared, so they may not change at all.

    Declarations combine by intersection (``combine``): a capability that
    only one declaration grants is kept with its own restriction, and the
    same capability declared twice keeps the stricter restriction. So no
    declaration can widen another one's restriction; an interface
    declaration never cancels a behaviour date.
    """

    appear: bool = False
    disappear: bool = False
    fields: frozenset[str] | None = None
    definitions_from: str | None = None

    def combine(self, other: "Permission") -> "Permission":
        if self.fields is None or other.fields is None:
            fields = self.fields if other.fields is None else other.fields
        else:
            fields = self.fields & other.fields
        dates = [d for d in (self.definitions_from, other.definitions_from) if d]
        return Permission(
            appear=self.appear or other.appear,
            disappear=self.disappear or other.disappear,
            fields=fields,
            definitions_from=max(dates) if dates else None,
        )


def _permissions(declared: object) -> dict[str, Permission]:
    """The declared permissions, or refuse anything else."""
    if not isinstance(declared, Mapping) or not all(
        isinstance(name, str) and isinstance(value, Permission)
        for name, value in declared.items()
    ):
        raise UniverseError("declared changes must map names to Permission records")
    return dict(declared)


def permission_refusals(
    path: str,
    ident: str,
    before: Mapping | None,
    after: Mapping | None,
    permission: Permission,
) -> list[str]:
    """Why a changed primary entry is not covered by its permission."""
    if before is None:
        if permission.appear:
            return []
        return [f"{path}: {ident} is added, but no addition is declared"]
    if after is None:
        if permission.disappear:
            return []
        return [f"{path}: {ident} is removed, but no removal is declared"]
    changed = {
        key
        for key in set(before) | set(after)
        if key not in DESCRIPTIVE_ENTRY_FIELDS and before.get(key) != after.get(key)
    }
    refusals = []
    undeclared = changed - DEFINITION_ENTRY_FIELDS - (permission.fields or frozenset())
    if undeclared:
        date = permission.definitions_from
        refusals.append(
            f"{path}: {ident} changed more than its definitions "
            f"({', '.join(sorted(undeclared))}), and no interface declaration "
            "names it" + (f"; its change is declared only from {date}" if date else "")
        )
    if changed & DEFINITION_ENTRY_FIELDS:
        date = permission.definitions_from
        if date is None:
            refusals.append(
                f"{path}: {ident} changed its definitions, but no behaviour "
                "change is declared"
            )
        elif _before(_timeline(before), date) != _before(_timeline(after), date):
            refusals.append(
                f"{path}: {ident} behaves differently before its declared "
                f"effective date {date}"
            )
    return refusals


def _reader_strings(artifact: Mapping, primary_target: str) -> set[str]:
    """Every string of an artifact's program outside the primary's entries."""
    program = artifact.get("program") or {}
    strings: set[str] = set()
    for key, value in program.items():
        if key in _ENTRY_KINDS and isinstance(value, list):
            for entry in value:
                ident = entry.get("id") if isinstance(entry, dict) else None
                if str(ident).partition("#")[0] != primary_target:
                    strings.update(_all_strings(entry))
        else:
            strings.update(_all_strings(value))
    return strings


def compare_unit(
    path: str,
    kind: str,
    base: UnitResult,
    candidate: UnitResult,
    *,
    primary_target: str,
    declared,
) -> Comparison:
    """Section 4.4 of the design for one unit.

    ``declared`` maps a primary rule name to its ``Permission`` (from
    ``declared_changes``). A changed primary entry must be covered by it:
    added or removed only when declared so, other fields only when an
    interface declaration names them, definitions only from the declared
    behaviour date, with the timeline before that date equal.
    """
    _require_enabled()
    declared = _permissions(declared)
    if base.ok and not candidate.ok:
        return Comparison(
            path,
            kind,
            "regression",
            [f"{path} compiled on the base and fails: {candidate.error}"],
        )
    if not base.ok and kind == "program":
        # A published program must compile on both trees: one that fails on
        # the base has no behaviour to compare with.
        return Comparison(
            path,
            kind,
            "pre-existing-failure" if not candidate.ok else "newly-compiles",
            [f"program {path} fails on the base and cannot be validated: {base.error}"],
        )
    if not base.ok and not candidate.ok:
        same = (
            base.error_sha256 == candidate.error_sha256
            if base.error_sha256 is not None or candidate.error_sha256 is not None
            else base.error == candidate.error
        )
        if not same:
            return Comparison(
                path,
                kind,
                "regression",
                [
                    f"{path} fails differently: {base.error!r} became {candidate.error!r}"
                ],
            )
        return Comparison(path, kind, "pre-existing-failure")
    assert candidate.artifact is not None
    c_primary, c_other, c_rest = split_entries(candidate.artifact, primary_target)
    if not base.ok:
        result = Comparison(path, kind, "newly-compiles")
        result.holds_primary = bool(c_primary)
        return result
    assert base.artifact is not None
    b_primary, b_other, b_rest = split_entries(base.artifact, primary_target)
    result = Comparison(path, kind, "identical")
    result.holds_primary = bool(b_primary or c_primary)
    if base.artifact_sha256 == candidate.artifact_sha256:
        return result
    result.status = "changed"
    if b_rest != c_rest:
        result.refusals.append(f"{path}: the artifact outside its entries changed")
    for key in sorted(set(b_other) | set(c_other)):
        if _canonical(b_other.get(key)) != _canonical(c_other.get(key)):
            result.refusals.append(f"{path}: entry {key} outside the primary changed")
    # Readers: every string of the artifact outside the primary's own entries
    # and outside the derived metadata (evaluation order, input catalog,
    # provenance), so a reference from any structure counts, not only from
    # another entry's ``expr`` (relation predicates, units, ...).
    readers = _reader_strings(base.artifact, primary_target) | _reader_strings(
        candidate.artifact, primary_target
    )
    for key in sorted(set(b_primary) | set(c_primary)):
        before, after = b_primary.get(key), c_primary.get(key)

        def strip(entry):
            return {
                k: v
                for k, v in (entry or {}).items()
                if k not in DESCRIPTIVE_ENTRY_FIELDS
            }

        if _canonical(strip(before)) == _canonical(strip(after)):
            continue
        ident = key.partition(":")[2]
        name = ident.partition("#")[2]
        result.changed_primary_entries.append(ident)
        if name not in declared:
            result.refusals.append(f"{path}: primary entry {ident} changed undeclared")
            continue
        interface_changed = (
            before is None
            or after is None
            or any(
                (before or {}).get(field_name) != (after or {}).get(field_name)
                for field_name in INTERFACE_ENTRY_FIELDS
            )
        )
        if interface_changed and (name in readers or ident in readers):
            result.refusals.append(
                f"{path}: the interface of {ident} changed and another entry reads it"
            )
        result.refusals.extend(
            permission_refusals(path, ident, before, after, declared[name])
        )
    return result


def declared_names(report: Mapping) -> set[str]:
    """Names whose primary entry may change, from a ``replacement_check`` report."""
    return set(declared_changes(report))


def declared_changes(report: Mapping) -> dict[str, Permission]:
    """{name: Permission} from a ``replacement_check`` report.

    Each declaration grants its own capability and they combine by
    ``Permission.combine``: a behaviour record permits the definitions to
    change from its date (the later of ``declared_effective_from`` and
    ``first_difference``, so the stricter one; a record with neither date
    permits nothing); ``added`` and ``removed`` permit the entry to appear
    or disappear; ``type_changed`` permits exactly its listed ``fields``.
    """
    permissions: dict[str, Permission] = {}

    def grant(name: object, permission: Permission) -> None:
        if not isinstance(name, str):
            return
        current = permissions.get(name)
        permissions[name] = (
            permission if current is None else current.combine(permission)
        )

    for item in report.get("behavior_changes") or []:
        if not isinstance(item, dict):
            continue
        dates = [
            str(value)
            for value in (
                item.get("declared_effective_from"),
                item.get("first_difference"),
            )
            if value
        ]
        grant(
            item.get("name"), Permission(definitions_from=max(dates) if dates else None)
        )
    exports = report.get("exports") or {}
    for item in exports.get("added") or []:
        grant(
            item.get("name") if isinstance(item, dict) else item,
            Permission(appear=True),
        )
    for item in exports.get("removed") or []:
        grant(
            item.get("name") if isinstance(item, dict) else item,
            Permission(disappear=True),
        )
    for item in exports.get("type_changed") or []:
        if not isinstance(item, dict):
            continue
        fields = item.get("fields")
        grant(
            item.get("name"),
            Permission(
                fields=frozenset(
                    str(value) for value in fields if isinstance(value, str)
                )
                if isinstance(fields, list)
                else frozenset()
            ),
        )
    return permissions


def compare_trees(
    base: Mapping[str, UnitResult],
    candidate: Mapping[str, UnitResult],
    units: Units,
    *,
    primary: str,
    declared: Mapping[str, Permission],
) -> dict:
    """The differential report of the whole tree, or refuse on any issue."""
    _require_enabled()
    primary_target = _target_of(primary)
    expected = set(units.modules) | set(units.programs)
    if set(base) != expected or set(candidate) != expected:
        raise UniverseError("the base and candidate results do not cover every unit")
    comparisons = []
    for path in sorted(expected):
        kind = "program" if path in units.programs else "module"
        if path == primary and kind == "module":
            # The primary itself: compiled on C is required; its own entries
            # are checked through every artifact that holds them.
            if not candidate[path].ok:
                comparisons.append(
                    Comparison(path, kind, "regression", [f"{path} does not compile"])
                )
                continue
        comparisons.append(
            compare_unit(
                path,
                kind,
                base[path],
                candidate[path],
                primary_target=primary_target,
                declared=declared,
            )
        )
    refusals = [refusal for item in comparisons for refusal in item.refusals]
    units_report = [
        {
            "path": item.path,
            "kind": item.kind,
            "status": item.status,
            "base_sha256": base[item.path].artifact_sha256,
            "candidate_sha256": candidate[item.path].artifact_sha256,
            "base_error": base[item.path].error,
            "candidate_error": candidate[item.path].error,
            "base_error_sha256": base[item.path].error_sha256,
            "candidate_error_sha256": candidate[item.path].error_sha256,
            "holds_primary": item.holds_primary,
            "changed_primary_entries": item.changed_primary_entries,
        }
        for item in comparisons
    ]
    country = primary.split("/", 1)[0].split("-", 1)[0]
    served = {}
    for label, results in (("base", base), ("candidate", candidate)):
        by_module, unknown = served_modules(results, units, country)
        served[label] = {"modules": by_module, "unknown_programs": unknown}
    return {
        "schema": REPORT_SCHEMA,
        "primary": primary,
        "passed": not refusals,
        "refusals": refusals,
        "units": units_report,
        # Which programs serve each module, from the pinned composer's own
        # output on each tree (``served_modules``).
        "served_by": served,
    }


# --- Companion tests ---------------------------------------------------------------


def _companion(module: str) -> str:
    return module.removesuffix(".yaml") + ".test.yaml"


def _digest_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def run_companion_tests(
    validation_engine_checkout: Path,
    tree: Path,
    module: str,
    composer: Path | None = None,
    owner: str | None = None,
) -> dict:
    """Per-case outcome of one module's companion test on one tree.

    Through the encoder's own executor (``cli._execute_rulespec_test_file``,
    the one ``axiom-encode test`` and validation use), with the bound
    validation engine. Returns ``{"file_error": str | None, "cases": {name:
    "pass" | "fail"}}``. Diagnostics carry the tree and the executor's
    private directory as fixed labels, so the same failure reads the same on
    B and C. Refuses (raises) when the executor's authorized roots are not
    exactly the tree, or when ``composer`` is not an executable file: the
    executor composes a composition module's companion through the bound
    composer, and a missing tool is a setup error, never a result.

    ``file_error_stage`` is the stage that failed, established by the code
    path, never inferred from the executor's counters:

    - ``atomic-compile``: the lane compiles a non-composition module itself,
      exactly as the executor does (same engine, file, roots, environment),
      before any case; its failure is the module's own compile failure, and
      the executor then runs on that compiled artifact;
    - for a composition module the lane runs the pipeline's composition
      path one step at a time: ``owner-resolution`` (not exactly one owning
      ProgramSpec), ``composer`` (the composer process failed, timed out or
      raised an OS error, or wrote no program), ``composed-compile`` (the
      composer produced a program and the engine refused to load or compile
      it);
    - ``run``: a file-level failure after the compile;
    - ``setup``: the executor or the test file raised.

    Only ``atomic-compile`` and ``composed-compile`` can stand for a
    module's own pre-existing failure.
    """
    _require_enabled()
    import yaml

    from . import cli
    from .harness.validator_pipeline import ValidatorPipeline

    tree = Path(tree).resolve()
    test_file = tree / _companion(module)
    root = tree / module.split("/", 1)[0]
    if composer is not None:
        resolved = Path(composer).resolve()
        if not resolved.is_file() or not os.access(resolved, os.X_OK):
            raise UniverseError(f"the composer {composer} is not an executable file")
    pipeline = ValidatorPipeline(
        policy_repo_path=root,
        axiom_rules_path=Path(validation_engine_checkout),
        local_corpus_release=None,
        enable_oracles=False,
        axiom_compose_path=composer,
    )
    # Evidence that the executor resolves references only in this tree: its
    # authorized roots are exactly the tree (no dependency roots).
    roots = tuple(Path(item).resolve() for item in pipeline._rulespec_compile_roots())
    if roots != (tree,):
        raise UniverseError(
            f"the test executor's roots are not exactly the tree: {roots}"
        )
    with tempfile.TemporaryDirectory(prefix="xj-tests-") as temporary:
        work = Path(temporary).resolve()

        def error(message: str, stage: str) -> dict:
            return {
                "file_error": _normalize(message, tree, work),
                "file_error_sha256": _digest_text(_labelled(message, tree, work)),
                "file_error_stage": stage,
                "cases": {},
            }

        try:
            cases = cli._load_rulespec_test_cases(test_file)
            # Exactly as the executor names a case: its name, or case_<index>.
            names = [
                str(
                    (case.get("name") if isinstance(case, dict) else None)
                    or f"case_{index}"
                )
                for index, case in enumerate(cases)
            ]
            if len(set(names)) != len(names):
                return {
                    "file_error": "companion test has duplicate case names",
                    "file_error_sha256": None,
                    "file_error_stage": "run",
                    "cases": {},
                }
            # The same file, decoded the same way, as the executor decides on.
            program_file = cli._rulespec_program_for_test_file(test_file)
            compile_file = cli._canonical_rulespec_compile_path(program_file, root)
            payload = cli._safe_load_unique_keys(compile_file.read_text())
            module_block = payload.get("module") if isinstance(payload, dict) else None
            composition = (
                isinstance(module_block, dict)
                and module_block.get("kind") == "composition"
            )
            compiled_cache: dict = {}
            binary = pipeline._axiom_rules_binary()
            env = pipeline._rulespec_engine_env()
            compiled_path = work / "module.json"
            checkout_cwd = (
                Path(validation_engine_checkout)
                if Path(validation_engine_checkout).exists()
                else None
            )
            program = compile_file
            if composition:
                # The pipeline's composition path, one step at a time, so the
                # failing stage is known from the code path: owner
                # resolution, the composer, the composed compile.
                with cli._rulespec_resolution_cache_scope():
                    if owner is not None:
                        # Owner decision 2026-12-05 (D1): a module with several
                        # owning ProgramSpecs is composed under each one the
                        # lane found (``composition_owners``); the pipeline's
                        # own composer call is kept, with that one owner.
                        chosen = (tree / owner,)
                        pipeline._owning_program_specs = (  # type: ignore[method-assign]
                            lambda _rules_file: chosen
                        )
                    owners = pipeline._owning_program_specs(compile_file)
                    if len(owners) != 1:
                        return error(
                            f"composition module {module} has "
                            f"{len(owners)} owning ProgramSpecs",
                            "owner-resolution",
                        )
                    composed, composed_file = pipeline._compose_rulespec_module(
                        compile_file, work
                    )
                if composed.returncode != 0 or composed_file is None:
                    return error(
                        composed.stderr.strip() or composed.stdout.strip(),
                        "composer",
                    )
                program = composed_file
            # The executor's own compile, run by the lane so that its failure
            # is known to be the module's (or its composed program's).
            compiled = cli.run_rulespec_compile(
                binary=binary,
                program=program,
                rulespec_roots=(
                    pipeline._composed_compile_roots(program) if composition else roots
                ),
                output=compiled_path,
                cwd=checkout_cwd,
                env=env,
                composed=composition,
                _execution_owner=pipeline if composition else None,
            )
            if compiled.returncode != 0:
                return error(
                    compiled.stderr.strip() or compiled.stdout.strip(),
                    "composed-compile" if composition else "atomic-compile",
                )
            compiled_cache[program_file] = (
                compiled_path,
                json.loads(compiled_path.read_text()),
            )
            with cli._rulespec_resolution_cache_scope():
                result = cli._execute_rulespec_test_file(
                    test_file,
                    binary=binary,
                    pipeline=pipeline,
                    axiom_rules_path=Path(validation_engine_checkout),
                    env=env,
                    rulespec_roots=roots,
                    tmp_path=work,
                    compiled_cache=compiled_cache,
                    policy_repo_path=root,
                )
        except (ValueError, OSError, RuntimeError, yaml.YAMLError) as exc:
            return error(str(exc), "setup")
        failures = result.get("failures") or []
        failed = {item.get("case") for item in failures}
        file_level = [
            str(item.get("message")) for item in failures if item.get("case") is None
        ]
        unknown = failed - set(names) - {None}
        if file_level or unknown:
            return error(
                "; ".join(file_level)
                or f"failures name unknown cases {sorted(unknown)}",
                "run",
            )
    return {
        "file_error": None,
        "file_error_sha256": None,
        "file_error_stage": None,
        # Keyed by position and name: a case is the same case only when both
        # agree, so a reordered or renamed case never stands in for another.
        "cases": {
            f"{index}:{name}": ("fail" if name in failed else "pass")
            for index, name in enumerate(names)
        },
    }


_TEST_BATCH: Final = 24
# Stages whose identical failure on both trees is the module's own failure.
_ACCEPTED_IDENTICAL_STAGES: Final = frozenset({"atomic-compile", "composed-compile"})
_TEST_WORKER = """\
import json, sys
payload = json.load(sys.stdin)
sys.path.insert(0, payload["package_root"])
from axiom_encode import reviewed_replacement_universe as universe
print(json.dumps(universe._run_test_batch(payload)))
"""


def owner_input_issues(tree: Path) -> list[str]:
    """Files the pipeline's owner resolver could not read, as refusals.

    The resolver (``ValidatorPipeline._owning_program_specs``) reads every
    ProgramSpec and the modules its scopes reach with
    ``_safe_load_unique_keys`` and silently skips a file it cannot read, so
    a read failure would look like an absent owner. The lane reads every
    ProgramSpec and every module of the tree with the same loader first; any
    failure refuses (review round 5).
    """
    _require_enabled()
    from . import cli

    tree = Path(tree)
    units = enumerate_units(tree)
    problems = []
    for relative in (*units.programs, *units.modules):
        try:
            cli._safe_load_unique_keys((tree / relative).read_text())
        except Exception as exc:  # noqa: BLE001 - any read failure refuses
            problems.append(
                f"{relative}: the owner resolver cannot read it: {str(exc)[:200]}"
            )
    return problems


def composition_owners(
    validation_engine_checkout: Path,
    tree: Path,
    module: str,
    composer: Path | None,
) -> list[str] | None:
    """The owning ProgramSpecs (tree paths) of a composition module, or None.

    ``None`` for a module that is not a composition. Through the pipeline's
    own owner resolver, as the executor resolves owners. One lookup walks
    the import closure of every ProgramSpec again; the lane uses
    ``composition_owner_index``, which gives the same answer for every
    composition module of a tree in one walk.
    """
    _require_enabled()
    from . import cli
    from .harness.validator_pipeline import ValidatorPipeline

    tree = Path(tree).resolve()
    if not is_composition_module(tree, module):
        return None
    pipeline = ValidatorPipeline(
        policy_repo_path=tree / module.split("/", 1)[0],
        axiom_rules_path=Path(validation_engine_checkout),
        local_corpus_release=None,
        enable_oracles=False,
        axiom_compose_path=composer,
    )
    compile_file = cli._canonical_rulespec_compile_path(
        tree / module, tree / module.split("/", 1)[0]
    )
    with cli._rulespec_resolution_cache_scope():
        found = pipeline._owning_program_specs(compile_file)
    return sorted(Path(item).resolve().relative_to(tree).as_posix() for item in found)


def is_composition_module(tree: Path, module: str) -> bool:
    """Whether ``module`` declares ``module.kind: composition``.

    Read with the loader the executor and the owner resolver use
    (``_safe_load_unique_keys``); a file it cannot read raises.
    """
    _require_enabled()
    from . import cli

    payload = cli._safe_load_unique_keys((Path(tree).resolve() / module).read_text())
    block = payload.get("module") if isinstance(payload, dict) else None
    return isinstance(block, dict) and block.get("kind") == "composition"


def composition_owner_index(
    validation_engine_checkout: Path,
    tree: Path,
    modules: Iterable[str],
    composer: Path | None,
) -> dict[str, list[str]]:
    """{composition module: its owning ProgramSpecs (tree paths)}, in one walk.

    The same answer as ``composition_owners`` for each module, by the same
    rule as the pipeline's resolver (``_owning_program_specs_snapshot``): a
    ProgramSpec under the checkout's ``programs/`` owns a module when the
    module's target is reachable from the spec's scope anchors through
    top-level ``imports``, each target resolved by the pipeline's own
    ``_resolve_rulespec_target_file`` and each file read by the pipeline's
    own loader; a target that does not resolve or a file that cannot be
    read has no edges, as there. The resolver walks every spec's closure
    again for each module (minutes per module on a whole tree); here each
    target is resolved and read once per tree, and each spec's whole closure
    is kept, so a module is owned exactly when its target is in it.

    Resolution is the same for every module only because every module's
    jurisdiction root has the tree as its checkout and the pipeline has no
    dependency roots; anything else refuses. Every file read and every
    directory the symlink audits walked must keep its first-observed stamp
    to the end, as in the resolver.
    """
    _require_enabled()
    import yaml

    from . import cli
    from .harness import validator_pipeline as vp

    tree = Path(tree).resolve()
    modules = sorted(set(modules))
    if not modules:
        return {}
    pipelines: dict[str, object] = {}
    targets: dict[str, str] = {}
    file_stamps: dict[Path, object] = {}
    directory_stamps: dict[Path, object] = {}
    try:
        with cli._rulespec_resolution_cache_scope():
            cache = vp._RULESPEC_RESOLUTION_CACHE.get()
            assert cache is not None

            def capture_audits() -> None:
                for audit in cache.symlink_audits.values():
                    for directory, stamp in audit.directory_stamps:
                        if directory_stamps.setdefault(directory, stamp) != stamp:
                            raise UniverseError(
                                "the tree changed while composition owners were read"
                            )

            def stamp_of(path: Path) -> object:
                stamp = vp._path_mutation_stamp(path)
                if stamp is None or path.is_symlink():
                    raise UniverseError(f"{path.name} is unsafe for the owner index")
                if file_stamps.setdefault(path, stamp) != stamp:
                    raise UniverseError(
                        "the tree changed while composition owners were read"
                    )
                return stamp

            def read_payload(path: Path) -> object:
                before = stamp_of(path)
                text = path.read_text()
                if vp._path_mutation_stamp(path) != before:
                    raise UniverseError(
                        "the tree changed while composition owners were read"
                    )
                return vp._safe_load_unique_keys(text)

            for module in modules:
                jurisdiction = module.split("/", 1)[0]
                pipeline = pipelines.get(jurisdiction)
                if pipeline is None:
                    pipeline = vp.ValidatorPipeline(
                        policy_repo_path=tree / jurisdiction,
                        axiom_rules_path=Path(validation_engine_checkout),
                        local_corpus_release=None,
                        enable_oracles=False,
                        axiom_compose_path=composer,
                    )
                    checkout = vp._rulespec_checkout_root_for_active_path(
                        pipeline.policy_repo_path
                    )
                    if checkout != tree or pipeline.rulespec_dependency_roots:
                        raise UniverseError(
                            f"{jurisdiction}: the owner resolver does not resolve "
                            "in exactly this tree"
                        )
                    pipelines[jurisdiction] = pipeline
                compile_file = cli._canonical_rulespec_compile_path(
                    tree / module, tree / jurisdiction
                )
                stamp_of(compile_file)
                relative = compile_file.resolve().relative_to(tree)
                targets[module] = (
                    f"{relative.parts[0]}:"
                    f"{Path(*relative.parts[1:]).with_suffix('').as_posix()}"
                )
            capture_audits()
            # Any pipeline resolves the same way (checked above).
            resolver = pipelines[min(pipelines)]
            edges: dict[str, tuple[str, ...]] = {}

            def imports_of(target: str) -> tuple[str, ...]:
                if target in edges:
                    return edges[target]
                found: tuple[str, ...] = ()
                target_ref = vp._parse_rulespec_target(target)
                target_file = (
                    None
                    if target_ref is None
                    else vp._resolve_rulespec_target_file(
                        target_ref,
                        resolver.policy_repo_path,
                        rulespec_dependency_roots=resolver.rulespec_dependency_roots,
                    )
                )
                capture_audits()
                if target_file is not None:
                    try:
                        payload = read_payload(target_file)
                    except (UniverseError, vp.UnsafeRulespecContextPath):
                        raise
                    except (OSError, ValueError, yaml.YAMLError):
                        payload = None
                    imports = (
                        payload.get("imports") if isinstance(payload, dict) else None
                    )
                    if isinstance(imports, list):
                        normalized = []
                        for imported in imports:
                            if not isinstance(imported, str):
                                continue
                            imported_ref = vp._parse_rulespec_target(imported)
                            if imported_ref is not None:
                                normalized.append(
                                    f"{imported_ref.prefix}:"
                                    f"{imported_ref.relative_path.with_suffix('').as_posix()}"
                                )
                        found = tuple(normalized)
                edges[target] = found
                return found

            programs_root = tree / vp.RULESPEC_COMPOSITION_SPEC_ROOT
            candidates = (
                sorted(programs_root.rglob("*.yaml")) if programs_root.is_dir() else []
            )
            closures: dict[str, set[str]] = {}
            for candidate in candidates:
                if candidate.is_symlink() or not candidate.is_file():
                    continue
                try:
                    payload = read_payload(candidate)
                except (UniverseError, vp.UnsafeRulespecContextPath):
                    raise
                except (OSError, ValueError, yaml.YAMLError):
                    continue
                if not isinstance(payload, dict):
                    continue
                program = payload.get("program")
                scope = payload.get("scope")
                if not isinstance(program, str) or not isinstance(scope, dict):
                    continue
                jurisdiction = program.strip().split("/", 1)[0]
                country = jurisdiction.split("-", 1)[0]
                pending: list[str] = []
                for scope_name, entries in scope.items():
                    if scope_name in {"exclude", "include", "jurisdictions"}:
                        continue
                    if not isinstance(scope_name, str) or not isinstance(entries, list):
                        continue
                    prefix = (
                        country
                        if scope_name == "federal"
                        else jurisdiction
                        if scope_name == "state"
                        else scope_name
                    )
                    for entry in entries:
                        if not isinstance(entry, str):
                            continue
                        raw = entry.strip()
                        target_ref = vp._parse_rulespec_target(
                            raw if ":" in raw else f"{prefix}:{raw}"
                        )
                        if target_ref is not None:
                            pending.append(
                                f"{target_ref.prefix}:"
                                f"{target_ref.relative_path.with_suffix('').as_posix()}"
                            )
                reachable: set[str] = set()
                while pending:
                    target = pending.pop()
                    if target in reachable:
                        continue
                    reachable.add(target)
                    pending.extend(imports_of(target))
                closures[candidate.resolve().relative_to(tree).as_posix()] = reachable
            if (
                vp._rulespec_checkout_root_for_active_path(tree / min(pipelines))
                != tree
            ):
                raise UniverseError("the owner index root changed while it was read")
            capture_audits()
            for directory, stamp in directory_stamps.items():
                if vp._path_mutation_stamp(directory) != stamp:
                    raise UniverseError(
                        "the tree changed while composition owners were read"
                    )
            for path, stamp in file_stamps.items():
                if path.is_symlink() or vp._path_mutation_stamp(path) != stamp:
                    raise UniverseError(
                        "the tree changed while composition owners were read"
                    )
    except vp.UnsafeRulespecContextPath as exc:
        raise UniverseError(f"the owner index cannot read the tree: {exc}") from exc
    return {
        module: sorted(
            program
            for program, reachable in closures.items()
            if targets[module] in reachable
        )
        for module in modules
    }


# --- Which companion tests can differ ------------------------------------------------

#: Every companion test runs on both trees (the full mode).
TESTS_ALL: Final = "all"
#: A companion test runs only when an input it can read differs (the default).
TESTS_AFFECTED: Final = "affected"
_TEST_MODES: Final = frozenset({TESTS_ALL, TESTS_AFFECTED})


class _InputClosures:
    """The input closure of companion tests on one tree, memoized per file.

    A file's references are every string of its parsed YAML (keys included)
    that is an exact module reference (``_reference_module``) naming a
    module file of the tree; each of its top-level ``imports`` must be one,
    and in a test file every string holding ``#`` must be one, or the file's
    references are unknown. A file that does not parse with unique keys at
    every depth has unknown references. Every such string counts, not only
    imports: the closure is a superset of what any tool follows.
    """

    def __init__(self, tree: Path) -> None:
        self.tree = Path(tree).resolve()
        self._references: dict[str, frozenset[str] | None] = {}
        self._closures: dict[str, frozenset[str] | None] = {}
        self._digests: dict[str, str] = {}

    def digest(self, relative: str) -> str:
        """The sha256 of a file of the tree (memoized)."""
        if relative not in self._digests:
            self._digests[relative] = hashlib.sha256(
                (self.tree / relative).read_bytes()
            ).hexdigest()
        return self._digests[relative]

    def _module_file(self, relative: str) -> bool:
        path = self.tree / relative
        return path.is_file() and not path.is_symlink()

    def references(self, relative: str) -> frozenset[str] | None:
        if relative in self._references:
            return self._references[relative]
        found: frozenset[str] | None = None
        try:
            text = (self.tree / relative).read_text(encoding="utf-8")
            payload, duplicates = _load_yaml_with_duplicates(text)
        except Exception:  # noqa: BLE001 - unknown references: the test runs
            payload, duplicates = None, [("?", "?")]
        if not duplicates:
            test_file = relative.endswith(".test.yaml")
            imports = payload.get("imports") if isinstance(payload, dict) else None
            named: set[str] = set()
            known = imports is None or (
                isinstance(imports, list)
                and all(
                    (module := _reference_module(item)) is not None
                    and self._module_file(module)
                    for item in imports
                )
            )
            for value in _all_strings(payload) if known else ():
                module = _reference_module(value)
                if module is None:
                    if test_file and "#" in value:
                        known = False
                        break
                    continue
                if self._module_file(module):
                    named.add(module)
                elif test_file:
                    known = False
                    break
            if known:
                found = frozenset(named)
        self._references[relative] = found
        return found

    def closure(self, module: str) -> frozenset[str] | None:
        """Every tree file the companion test of ``module`` can read, or None.

        The companion test file, the module, every module the test file
        names, and every module any of them names, transitively. ``None``
        when any of these files has unknown references.
        """
        if module in self._closures:
            return self._closures[module]
        test = _companion(module)
        roots = self.references(test)
        result: frozenset[str] | None = None
        if roots is not None and self._module_file(module):
            seen: set[str] = set()
            pending = [module, *sorted(roots)]
            known = True
            while pending:
                current = pending.pop()
                if current in seen:
                    continue
                seen.add(current)
                named = self.references(current)
                if named is None:
                    known = False
                    break
                pending.extend(named - seen)
            if known:
                result = frozenset({test, *seen})
        self._closures[module] = result
        return result


def _statically_runnable(tree: Path, module: str) -> bool:
    """The companion test passes the executor's static checks.

    Its cases load (``cli._load_rulespec_test_cases``), its case names (as
    the executor names them) are distinct, and no case expects a scoped
    refusal (which needs a corpus pipeline the lane does not give). A test
    that fails one of these errors at the run or setup stage when it runs,
    and such an error refuses even when identical on both trees; so only a
    test that passes them may be skipped.
    """
    from . import cli

    try:
        cases = cli._load_rulespec_test_cases(Path(tree) / _companion(module))
    except Exception:  # noqa: BLE001 - the test runs and reports it
        return False
    names = [
        str(case.get("name") or f"case_{index}") for index, case in enumerate(cases)
    ]
    return len(set(names)) == len(names) and not any(
        "expected_refusal" in case for case in cases
    )


# --- Reads of an executed test -------------------------------------------------------

_READS: list[set[str]] = []
_READ_HOOK_INSTALLED = False


def _record_open(event: str, args: tuple) -> None:
    if event != "open" or not _READS or not args:
        return
    path = args[0]
    if isinstance(path, int) or path is None:
        return
    try:
        _READS[-1].add(os.fsdecode(os.fspath(path)))
    except TypeError:
        return


@contextlib.contextmanager
def _recorded_reads():
    """Every path this process opens inside the block (an audit hook).

    The hook is installed once per process and records only while a block
    is open; it sees what Python opens, not what a tool subprocess reads.
    """
    global _READ_HOOK_INSTALLED
    if not _READ_HOOK_INSTALLED:
        sys.addaudithook(_record_open)
        _READ_HOOK_INSTALLED = True
    reads: set[str] = set()
    _READS.append(reads)
    try:
        yield reads
    finally:
        _READS.pop()


def _tree_files(paths: Iterable[str], tree: Path) -> list[str]:
    """The regular files of ``tree`` among ``paths``, tree-relative."""
    tree = Path(tree).resolve()
    found = set()
    for raw in paths:
        try:
            relative = Path(os.path.realpath(raw)).relative_to(tree)
        except ValueError:
            continue
        if relative.parts and (tree / relative).is_file():
            found.add(relative.as_posix())
    return sorted(found)


def _run_job(checkout: Path, composer: Path | None, job: tuple) -> object:
    kind, tree, module, owner = job
    if kind != "test":
        raise UniverseError(f"unknown lane job {kind!r}")
    with _recorded_reads() as reads:
        result = run_companion_tests(checkout, Path(tree), module, composer, owner)
    result = dict(result)
    # What the test opened inside the tree, so the parent can check the
    # input closure that decides which tests run (``check_companion_tests``).
    result["tree_reads"] = _tree_files(reads, Path(tree))
    return result


def _run_test_batch(payload: dict) -> list:
    """Run one batch of companion-test jobs in a worker process.

    The worker starts with its parent's switch state: the parent calls this
    only from ``check_companion_tests``, after ``_require_enabled``.
    """
    global UNIVERSE_VALIDATION_ENABLED
    UNIVERSE_VALIDATION_ENABLED = payload.get("enabled") is True  # type: ignore[misc]
    composer = Path(payload["composer"]) if payload.get("composer") else None
    return [
        _run_job(Path(payload["checkout"]), composer, tuple(job))
        for job in payload["jobs"]
    ]


def _run_tests_in_workers(
    checkout: Path,
    jobs: list[tuple],
    workers: int,
    composer: Path | None,
) -> list:
    """Every job's result, in order, from batches in worker processes.

    The executor is bound by Python (its checkout audits stat every directory
    per reference), so threads do not scale. Each batch runs in a fresh
    ``python -I`` process that imports this package from its own location;
    threads here only wait on those processes. A worker that fails, exits
    early or exceeds its time limit refuses: it never hangs the lane.
    """
    package_root = str(Path(__file__).resolve().parent.parent)
    batches = [jobs[i : i + _TEST_BATCH] for i in range(0, len(jobs), _TEST_BATCH)]

    def one(batch: list[tuple]) -> list:
        payload = {
            "enabled": enabled(),
            "package_root": package_root,
            "checkout": str(checkout),
            "composer": None if composer is None else str(composer),
            "jobs": [
                [kind, str(tree), module, owner] for kind, tree, module, owner in batch
            ],
        }
        try:
            result = subprocess.run(
                [sys.executable, "-I", "-c", _TEST_WORKER],
                input=json.dumps(payload),
                capture_output=True,
                text=True,
                check=False,
                timeout=UNIT_TIMEOUT_SECONDS * len(batch),
            )
        except subprocess.TimeoutExpired as exc:
            raise UniverseError("a companion-test worker timed out") from exc
        lines = result.stdout.strip().splitlines()
        if result.returncode != 0 or not lines:
            raise UniverseError(
                "a companion-test worker failed: "
                + (result.stderr.strip().splitlines() or ["no output"])[-1][:500]
            )
        outcome = json.loads(lines[-1])
        if not isinstance(outcome, list) or len(outcome) != len(batch):
            raise UniverseError("a companion-test worker returned another job count")
        return outcome

    with ThreadPoolExecutor(max(1, workers)) as pool:
        return [item for chunk in pool.map(one, batches) for item in chunk]


def _compare_companion(
    report: dict,
    accepted: list,
    unit: dict,
    owner: str | None,
    before: dict | None,
    after: dict,
) -> None:
    """The comparison of one module's companion test (under one owner)."""
    path = unit["path"]
    label = path if owner is None else f"{path} under {owner}"
    if owner is None:
        unit["tests"] = {"base": before, "candidate": after}
    else:
        unit.setdefault("tests", {})[owner] = {"base": before, "candidate": after}
    if after["file_error"] is not None:
        # An identical failure is accepted only for the stages where it is
        # the module's own failure: its atomic compile, or (owner decision
        # 2026-12-03, option C) the engine's compile of its composed program,
        # both established by the code path. Owner resolution, the composer,
        # a run failure, a setup error or a mixed pair refuse.
        stage = after.get("file_error_stage")
        if (
            unit["status"] == "pre-existing-failure"
            and before is not None
            and stage in _ACCEPTED_IDENTICAL_STAGES
            and before.get("file_error_stage") == stage
            and before["file_error_sha256"] is not None
            and before["file_error_sha256"] == after["file_error_sha256"]
        ):
            if stage == "composed-compile":
                accepted.append(
                    {
                        "path": path,
                        "owner": owner,
                        "diagnostic_sha256": after["file_error_sha256"],
                    }
                )
            return
        report["refusals"].append(
            f"{label}: companion test errors: {after['file_error']}"
        )
        return
    if before is not None and before["file_error"] is not None:
        if before.get("file_error_stage") == "composed-compile":
            # First compile: the replacement repairs the composed program, so
            # every companion case must run and pass on C.
            for key, outcome in sorted(after["cases"].items()):
                if outcome != "pass":
                    report["refusals"].append(
                        f"{label}: companion case {key.partition(':')[2]} fails "
                        "on C, where the composed program first compiles"
                    )
            return
        report["refusals"].append(
            f"{label}: companion test errors on the base: {before['file_error']}"
        )
        return
    if before is not None and set(before["cases"]) != set(after["cases"]):
        report["refusals"].append(f"{label}: companion cases differ between trees")
        return
    for key, outcome in sorted(after["cases"].items()):
        was = None if before is None else before["cases"].get(key)
        name = key.partition(":")[2]
        if outcome == "fail" and (was == "pass" or unit["status"] == "newly-compiles"):
            report["refusals"].append(f"{label}: companion case {name} fails on C")
        elif unit["status"] == "identical" and was != outcome:
            report["refusals"].append(
                f"{label}: companion case {name} changed from {was} to {outcome} "
                "although the module's artifact is identical"
            )


def check_companion_tests(
    validation_engine_checkout: Path,
    base_tree: Path,
    candidate_tree: Path,
    report: dict,
    *,
    composer: Path,
    workers: int = 1,
    tests: str = TESTS_AFFECTED,
) -> dict:
    """Run the companion tests whose outcome can differ; add refusals.

    Which tests run (``tests``): in the full mode (``TESTS_ALL``) every
    module with a companion test on either tree runs it. In the default mode
    (``TESTS_AFFECTED``) a test runs unless it provably cannot differ: the
    module is not a composition on either tree, its input closure
    (``_InputClosures.closure``: the test file, the module, every module the
    test file names, and every module any of them names, transitively) is
    known on both trees, is the same set of files, and every file of it is
    byte-identical on B and C. The test executor reads source declarations
    that the compiled artifacts omit (input declarations of any module a
    case names, and of that module's imports, review round 2), so the rule
    is on the files the test can read, never on artifacts. A composition
    module always runs (the composer reads the whole corpus), and so does a
    test whose closure is unknown, and so does a test that fails the
    executor's static checks (``_statically_runnable``). Each skipped test
    is listed with the digest of its inputs; a skipped module whose compiled
    artifact differs between the trees refuses (its closure missed an input
    of the engine), and every non-composition test with a known closure that
    runs (in both modes) is checked to have opened no file of the tree
    outside its closure, or the selection refuses.

    A test that runs, runs on B and on C (on C only for a module that newly
    compiles), and the outcomes are compared case by case:

    - a companion test present on one tree only refuses;
    - a test that errors on C refuses, unless the module itself fails to
      compile identically on both trees (status ``pre-existing-failure``)
      and the test errors identically on B, both times in the executor's
      compile of the module (``file_error_stage == "atomic-compile"``) or
      the engine's compile of its composed program (``composed-compile``,
      owner decision 2026-12-03, option C), the same stage and the same
      labelled diagnostic on both trees, established by the code path; the
      accepted composed-compile failures are listed in the report
      (``accepted_composed_compile_failures``). An identical first failure
      can hide a second fault, and these tests cannot run on either tree.
      When the composed program fails on B and compiles on C, every case
      must run and pass on C. Owner resolution, the composer, a setup
      error (a missing tool, an exception of the executor, a malformed test
      file) on both trees is not evidence that the trees agree: it refuses;
    - a test that errors on B but runs on C refuses (newly compiling modules
      aside);
    - different case sets refuse;
    - a case that passes on B and fails on C refuses; a module that newly
      compiles must pass every case on C;
    - for a module whose artifact is identical on both trees, any change of
      a case's outcome refuses: nothing in its compiled behaviour changed,
      so the difference comes from an input the replacement changed outside
      its declared changes.

    Duplicate case names refuse (``run_companion_tests``).
    """
    _require_enabled()
    if composer is None:
        raise UniverseError("companion tests need the bound composer")
    if tests not in _TEST_MODES:
        raise UniverseError(f"unknown companion-test mode {tests!r}")
    base_tree, candidate_tree = Path(base_tree), Path(candidate_tree)
    work = []
    for unit in report["units"]:
        if unit["kind"] != "module":
            continue
        path = unit["path"]
        on_base = (base_tree / _companion(path)).is_file()
        on_candidate = (candidate_tree / _companion(path)).is_file()
        if not on_base and not on_candidate:
            continue
        if on_base != on_candidate:
            report["refusals"].append(
                f"{path}: its companion test exists on one tree only"
            )
            continue
        work.append(unit)

    def run_jobs(jobs: list[tuple]) -> list:
        if workers <= 1:
            return [_run_job(validation_engine_checkout, composer, job) for job in jobs]
        return _run_tests_in_workers(
            validation_engine_checkout, jobs, workers, composer
        )

    # Owners of every composition module on both trees (owner decision
    # 2026-12-05, D1): a composition's companion runs under each owner. The
    # owners are the programs whose composed program, written by the pinned
    # composer, imports the module (``report["served_by"]``), together with
    # any further owner the pipeline's resolver names
    # (``composition_owner_index``); a module is unowned only when neither
    # names an owner (review round 5).
    served = report.get("served_by")
    owners: dict[tuple[Path, str], list[str] | None] = {}
    for tree in (base_tree, candidate_tree):
        compositions = []
        for unit in work:
            try:
                composition = is_composition_module(tree, unit["path"])
            except Exception as exc:  # noqa: BLE001 - an unreadable module refuses
                raise UniverseError(
                    f"{unit['path']}: the lane cannot read it to find its "
                    f"owners: {str(exc)[:300]}"
                ) from exc
            if composition:
                compositions.append(unit["path"])
            else:
                owners[(tree, unit["path"])] = None
        index = composition_owner_index(
            validation_engine_checkout, tree, compositions, composer
        )
        for path in compositions:
            owners[(tree, path)] = index[path]
    unowned = report.setdefault("unowned_composition_modules", [])
    owner_record = report.setdefault("composition_owners", [])
    runs: list[tuple[dict, str | None]] = []
    composition_paths = [
        unit["path"]
        for unit in work
        if owners[(base_tree, unit["path"])] is not None
        or owners[(candidate_tree, unit["path"])] is not None
    ]
    owner_inputs_ok = True
    if composition_paths:
        for label, tree in (("base", base_tree), ("candidate", candidate_tree)):
            problems = owner_input_issues(tree)
            if problems:
                owner_inputs_ok = False
                report["refusals"].extend(f"{label} tree: {p}" for p in problems)
            if not isinstance(served, dict) or not isinstance(served.get(label), dict):
                owner_inputs_ok = False
                report["refusals"].append(
                    f"{label} tree: no composer evidence of which programs serve "
                    "the composition modules"
                )
            elif served[label]["unknown_programs"]:
                owner_inputs_ok = False
                report["refusals"].append(
                    f"{label} tree: the composer did not compose "
                    f"{', '.join(served[label]['unknown_programs'])} (or the "
                    "lane could not resolve its engine load closure), so the "
                    "owners of composition modules are unknown"
                )
    closures = {
        base_tree: _InputClosures(base_tree),
        candidate_tree: _InputClosures(candidate_tree),
    }
    skipped: list[dict] = []
    for unit in work:
        path = unit["path"]
        on_base, on_candidate = (
            owners[(base_tree, path)],
            owners[(candidate_tree, path)],
        )
        if on_base is None and on_candidate is None:
            if tests == TESTS_AFFECTED:
                before = closures[base_tree].closure(path)
                after = closures[candidate_tree].closure(path)
                if (
                    before is not None
                    and before == after
                    and all(
                        closures[base_tree].digest(item)
                        == closures[candidate_tree].digest(item)
                        for item in sorted(before)
                    )
                    and _statically_runnable(base_tree, path)
                ):
                    digest = _digest_text(
                        "\n".join(
                            f"{item} {closures[base_tree].digest(item)}"
                            for item in sorted(before)
                        )
                    )
                    unit["tests"] = {
                        "skipped": "inputs byte-identical",
                        "inputs": len(before),
                        "inputs_sha256": digest,
                    }
                    skipped.append({"path": path, "inputs_sha256": digest})
                    if unit["status"] not in {"identical", "pre-existing-failure"}:
                        report["refusals"].append(
                            f"{path}: every input of its companion test is "
                            "byte-identical, but its compile result is "
                            f"{unit['status']}: the input closure missed a file "
                            "the engine reads"
                        )
                    continue
            runs.append((unit, None))
            continue
        if not owner_inputs_ok:
            report["refusals"].append(f"{path}: its owners cannot be established")
            continue
        on_base = sorted(
            set(on_base or []) | set(served["base"]["modules"].get(path, []))
        )
        on_candidate = sorted(
            set(on_candidate or []) | set(served["candidate"]["modules"].get(path, []))
        )
        if not on_base and not on_candidate:
            # Served by no program on either tree: recorded, not validated.
            unowned.append(path)
            continue
        if not on_base or not on_candidate:
            report["refusals"].append(
                f"{path}: has an owning ProgramSpec on one tree only"
            )
            continue
        if on_base != on_candidate:
            report["refusals"].append(
                f"{path}: its owning ProgramSpecs differ between trees: "
                f"{on_base} became {on_candidate}"
            )
            continue
        owner_record.append({"path": path, "owners": list(on_candidate)})
        runs.extend((unit, owner) for owner in on_candidate)

    jobs = [
        ("test", tree, unit["path"], owner)
        for unit, owner in runs
        for tree in (
            (candidate_tree,)
            if unit["status"] == "newly-compiles"
            else (candidate_tree, base_tree)
        )
    ]
    by_job = dict(
        zip(((tree, path, owner) for _k, tree, path, owner in jobs), run_jobs(jobs))
    )
    # The closure that selects tests must hold for every test that ran: a
    # test that opened a tree file outside its closure shows a read the
    # selection cannot see, so the selection refuses.
    for (tree, path, owner), outcome in by_job.items():
        reads = outcome.pop("tree_reads", None) if isinstance(outcome, dict) else None
        if owner is not None or owners[(tree, path)] is not None:
            continue
        closure = closures[tree].closure(path)
        if closure is None:
            continue
        outside = sorted(set(reads or ()) - closure)
        if reads is None or outside:
            label = "base" if tree == base_tree else "candidate"
            report["refusals"].append(
                f"{path}: its companion test on the {label} tree read "
                f"{', '.join(outside[:10]) or 'files it did not report'} outside "
                "its input closure, so the closure cannot select tests"
            )
    accepted = report.setdefault("accepted_composed_compile_failures", [])
    for unit, owner in runs:
        before = by_job.get((base_tree, unit["path"], owner))
        after = by_job[(candidate_tree, unit["path"], owner)]
        _compare_companion(report, accepted, unit, owner, before, after)
    report["companion_test_selection"] = {
        "mode": tests,
        "test_files": len(work),
        "runs": len(runs),
        "skipped": len(skipped),
        "skipped_sha256": _digest_text(
            json.dumps(
                sorted(skipped, key=lambda item: item["path"]),
                sort_keys=True,
                separators=(",", ":"),
            )
        ),
    }
    report["passed"] = not report["refusals"]
    return report


def recheck_determinism(
    tools: Tools, base_tree: Path, candidate_tree: Path, report: dict
) -> dict:
    """Compile every unit whose artifact changed once more on both trees.

    A consistency check, not a proof of determinism: a unit whose second
    compile gives another digest (on B or on C) refuses, but units whose
    results agreed are not compiled again, and an engine that gives the
    same wrong output twice is not detected.
    """
    _require_enabled()
    base_tree, candidate_tree = (
        Path(base_tree).resolve(),
        Path(candidate_tree).resolve(),
    )
    for unit in report["units"]:
        if unit["status"] not in {"changed", "newly-compiles"}:
            continue
        for label, tree, expected in (
            ("base", base_tree, unit["base_sha256"]),
            ("candidate", candidate_tree, unit["candidate_sha256"]),
        ):
            if expected is None:
                continue
            with tempfile.TemporaryDirectory(
                prefix="recheck-", dir=tree.parent / WORK_DIRECTORY
            ) as temporary:
                work = Path(temporary).resolve()
                again = (
                    compile_program(tools, tree, unit["path"], work)
                    if unit["kind"] == "program"
                    else compile_module(tools, tree, unit["path"], work)
                )
            if again.artifact_sha256 != expected:
                report["refusals"].append(
                    f"{unit['path']}: a second compile on the {label} tree gives "
                    "another artifact"
                )
    report["passed"] = not report["refusals"]
    return report


# --- Identities, the whole run, and the bound field -------------------------------

COMPOSER_ATTESTATION: Final = "runtime-attestation.json"
COMPOSER_ATTESTATION_SCHEMA: Final = "axiom-encode/trusted-axiom-compose/v1"
COMPOSER_ATTESTATION_MAX_BYTES: Final = 1024 * 1024
_SHA1_TEXT = re.compile(r"[0-9a-f]{40}")
_SHA256_TEXT = re.compile(r"[0-9a-f]{64}")


def _file_sha256(path: Path, label: str) -> str:
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise UniverseError(f"{label} {path} is not a regular file")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validation_engine_identity(binary: Path) -> dict:
    """{commit, sha256} of the bound validation engine, from its receipt."""
    _require_enabled()
    from .engine_binding import read_engine_binding_receipt

    digest = _file_sha256(binary, "validation engine")
    receipt = read_engine_binding_receipt(Path(binary))
    commit = receipt.get("engine_commit") if isinstance(receipt, dict) else None
    if (
        not isinstance(commit, str)
        or _SHA1_TEXT.fullmatch(commit) is None
        or receipt.get("binary_sha256") != digest
    ):
        raise UniverseError("the validation engine carries no binding receipt")
    return {"commit": commit, "sha256": digest}


def program_engine_identity(binary: Path, commit: str) -> dict:
    """{commit, sha256} of the program engine, as the attestation names it."""
    _require_enabled()
    if _SHA1_TEXT.fullmatch(str(commit)) is None:
        raise UniverseError("program engine commit is not a full SHA")
    return {"commit": commit, "sha256": _file_sha256(binary, "program engine")}


def composer_identity(launcher: Path, expected_commit: str) -> dict:
    """{commit, package_tree_sha256, launcher_sha256} of the composer.

    From the runtime attestation that ``provision_axiom_compose_runtime``
    writes beside the launcher; its commit must be the RuleSpec pin
    ``axiom_compose_ref``.
    """
    _require_enabled()
    launcher = Path(launcher)
    attestation = launcher.parent / COMPOSER_ATTESTATION
    # One bounded descriptor read (no final symlink, regular file only, size
    # capped, non-blocking): no window between a check and the read.
    from .runtime_attestation import _read_bounded_regular_text

    try:
        text = _read_bounded_regular_text(
            attestation, max_bytes=COMPOSER_ATTESTATION_MAX_BYTES
        )
    except (OSError, UnicodeError) as exc:
        raise UniverseError(f"the composer has no runtime attestation ({exc})") from exc
    try:
        payload = json.loads(text)
    except ValueError as exc:
        raise UniverseError(f"the composer attestation is not JSON: {exc}") from exc
    if (
        not isinstance(payload, dict)
        or payload.get("schema") != COMPOSER_ATTESTATION_SCHEMA
        or payload.get("commit") != expected_commit
        or not isinstance(payload.get("package_tree_sha256"), str)
        or _SHA256_TEXT.fullmatch(payload["package_tree_sha256"]) is None
    ):
        raise UniverseError(
            "the composer attestation is not the RuleSpec-pinned composer"
        )
    return {
        "commit": expected_commit,
        "package_tree_sha256": payload["package_tree_sha256"],
        "launcher_sha256": _file_sha256(launcher, "composer launcher"),
    }


def proof_import_pins(tree: Path, units: Units, primary: str) -> list[str]:
    """Modules of ``tree`` that pin a proof import of ``primary``.

    A proof atom ``import: {target: <primary target>#<name>, hash: ...}``
    pins the primary's bytes; the replacement makes that hash stale, and
    only a second unit could update it. Scans every module, at any nesting
    depth, so no resolver decides which modules can hold such a pin. A
    module that is not YAML refuses too.
    """
    _require_enabled()
    import yaml

    prefix = _target_of(primary) + "#"

    def pins(node: object) -> bool:
        if isinstance(node, dict):
            imported = node.get("import")
            if isinstance(imported, dict) and str(
                imported.get("target", "")
            ).startswith(prefix):
                return True
            return any(pins(value) for value in node.values())
        if isinstance(node, list):
            return any(pins(value) for value in node)
        return False

    found = []
    for module in units.modules:
        if module == primary:
            continue
        try:
            payload = yaml.safe_load((Path(tree) / module).read_text(encoding="utf-8"))
        except (UnicodeError, yaml.YAMLError):
            found.append(f"{module} cannot be read for proof-import pins")
            continue
        if pins(payload):
            found.append(f"{module} pins a proof import of {primary}")
    return found


def _tree_module_bytes(tree: Path, units: Units) -> dict[str, bytes]:
    return {module: (Path(tree) / module).read_bytes() for module in units.modules}


def pin_cascade_neutrality(
    tools: Tools,
    base_tree: Path,
    candidate_tree: Path,
    candidate: Mapping[str, UnitResult],
    cascade,
) -> tuple[list[dict], list[str]]:
    """Each refreshed pinner compiles exactly as it does with its stale pin.

    The pin refresh must change nothing the engine sees (``metadata.proof``
    is an ignored side channel). Each pinner is compiled once more on the
    candidate tree, at the same tree path, with its base bytes (the stale
    pins) in place of the refreshed bytes; the outcome (artifact digest, or
    the labelled failure) must equal the candidate's. The refreshed bytes
    are restored and checked afterwards.
    """
    _require_enabled()
    candidate_tree = Path(candidate_tree).resolve()
    entries = []
    refusals = []
    restored: dict[Path, bytes] = {}
    try:
        for pinner in cascade.pinners:
            target = candidate_tree / pinner.path
            if target.read_bytes() != pinner.after:
                raise UniverseError(f"{pinner.path} is not the refreshed pinner")
            restored[target] = pinner.after
            target.write_bytes((Path(base_tree) / pinner.path).read_bytes())
        for pinner in cascade.pinners:
            with tempfile.TemporaryDirectory(
                prefix="pin-neutral-", dir=candidate_tree.parent / WORK_DIRECTORY
            ) as temporary:
                stale = compile_module(
                    tools, candidate_tree, pinner.path, Path(temporary).resolve()
                )
            fresh = candidate[pinner.path]
            outcome = (
                f"artifact:{fresh.artifact_sha256}"
                if fresh.ok
                else f"failure:{fresh.error_sha256}"
            )
            if (stale.ok, stale.artifact_sha256, stale.error_sha256) != (
                fresh.ok,
                fresh.artifact_sha256,
                fresh.error_sha256,
            ):
                refusals.append(
                    f"{pinner.path}: the pin refresh changes what the validation "
                    "engine compiles"
                )
            entries.append({"path": pinner.path, "outcome": outcome})
    finally:
        for target, raw in restored.items():
            target.write_bytes(raw)
    for target, raw in restored.items():
        if target.read_bytes() != raw:
            raise UniverseError(f"{target.name} could not be restored")
    return entries, refusals


def engine_gate_view(result: "UnitResult") -> str | None:
    """What the engine gate compares of one compiled module, or None.

    The artifact without ``metadata.provenance`` (it records which files were
    read, so the swapped primary would differ by its bytes alone) and without
    the descriptive entry fields (``source``, ``source_url``), which the
    engine carries but does not compute with. Whether two duplicate
    parameters merge, which does read ``source``, shows in the versions or as
    a compile failure.
    """
    if not result.ok or result.artifact is None:
        return None
    artifact = json.loads(json.dumps(result.artifact))
    metadata = artifact.get("metadata")
    if isinstance(metadata, dict):
        metadata.pop("provenance", None)
    program = artifact.get("program")
    if isinstance(program, dict):
        for kind in _ENTRY_KINDS:
            for entry in program.get(kind) or []:
                if isinstance(entry, dict):
                    for name in DESCRIPTIVE_ENTRY_FIELDS:
                        entry.pop(name, None)
    return _canonical(artifact)


def pin_cascade_engine_gate(
    tools: Tools,
    candidate_tree: Path,
    *,
    primary: str,
    base_primary: bytes,
    cascade,
    candidate: Mapping[str, "UnitResult"] | None = None,
) -> tuple[dict, list[str]]:
    """Ask the engine whether every importer computes the same thing.

    Every importer of the cascade (each pinner at any depth and each stale
    importer) is compiled by the validation engine twice, at the same tree
    path: (A) with the replacement, (B) with the replacement swapped for the
    base stub (the base primary with only its retired source metadata
    removed, ``reviewed_replacement_pin_cascade.base_stub``). Pins do not
    matter (the engine ignores proof metadata). The two views
    (``engine_gate_view``) must be equal and both compiles must succeed.

    Environment: a module in an importer's import closure that the engine
    refuses only for its retired source metadata would make both compiles
    fail and leave nothing to compare. Every such module (other than the
    primary) is given its own stub, identically for A and B, so a difference
    can come only from the primary. A stub that cannot be built, or an
    importer that still does not compile on either side, refuses (the gate
    cannot decide). Every file is restored and checked afterwards.
    """
    _require_enabled()
    import time

    from . import reviewed_replacement_pin_cascade as _pin_cascade

    del candidate  # A is compiled here, in the same environment as B.
    candidate_tree = Path(candidate_tree).resolve()
    try:
        stub, steps = _pin_cascade.base_stub(base_primary, primary)
    except _pin_cascade.PinCascadeError as exc:
        return {"stub_steps": [], "environment": [], "importers": []}, [
            str(i) for i in exc.issues
        ]
    importers = sorted({importer for importer, _target in cascade.importers})
    files = {
        path.relative_to(candidate_tree).as_posix(): path
        for path in candidate_tree.rglob("*.yaml")
        if _pin_cascade.is_module_path(path.relative_to(candidate_tree).as_posix())
    }
    view = _pin_cascade._Tree({rel: path.read_bytes() for rel, path in files.items()})
    reach: set[str] = set(importers)
    for importer in importers:
        reach |= _pin_cascade.import_closure(view, importer)
    environment: dict[str, bytes] = {}
    environment_steps: dict[str, tuple[str, ...]] = {}
    for module in sorted(reach - {primary}):
        if module not in view.files:
            continue
        try:
            module_stub, module_steps = _pin_cascade.base_stub(
                view.files[module], module
            )
        except _pin_cascade.PinCascadeError as exc:
            return {"stub_steps": list(steps), "environment": [], "importers": []}, [
                str(i) for i in exc.issues
            ]
        if module_steps:
            environment[module] = module_stub
            environment_steps[module] = module_steps

    def compile_all() -> dict[str, tuple["UnitResult", float]]:
        results = {}
        for path in importers:
            started = time.monotonic()
            with tempfile.TemporaryDirectory(
                prefix="pin-engine-", dir=candidate_tree.parent / WORK_DIRECTORY
            ) as temporary:
                result = compile_module(
                    tools, candidate_tree, path, Path(temporary).resolve()
                )
            results[path] = (result, time.monotonic() - started)
        return results

    (candidate_tree.parent / WORK_DIRECTORY).mkdir(exist_ok=True)
    originals = {
        path: (candidate_tree / path).read_bytes() for path in [*environment, primary]
    }
    try:
        for path, raw in environment.items():
            (candidate_tree / path).write_bytes(raw)
        after = compile_all()
        (candidate_tree / primary).write_bytes(stub)
        before = compile_all()
    finally:
        for path, raw in originals.items():
            (candidate_tree / path).write_bytes(raw)
    for path, raw in originals.items():
        if (candidate_tree / path).read_bytes() != raw:
            raise UniverseError(f"{path} could not be restored after the engine gate")
    rows = []
    refusals = []
    for path in importers:
        a, a_seconds = after[path]
        b, b_seconds = before[path]
        a_view, b_view = engine_gate_view(a), engine_gate_view(b)
        identical = a_view is not None and a_view == b_view
        rows.append(
            {
                "path": path,
                "candidate": "artifact" if a.ok else "failure",
                "base_stub": "artifact" if b.ok else "failure",
                "candidate_sha256": None if a_view is None else _digest_text(a_view),
                "base_stub_sha256": None if b_view is None else _digest_text(b_view),
                "identical": identical,
                "seconds": round(a_seconds + b_seconds, 3),
            }
        )
        if a_view is None or b_view is None:
            refusals.append(
                f"{path}: the engine gate cannot decide: the importer does not "
                f"compile on the {'candidate' if a_view is None else 'base-stub'} "
                f"tree ({(a.error if a_view is None else b.error) or 'no artifact'})"
            )
        elif not identical:
            refusals.append(
                f"{path}: the importer compiles differently against the replacement "
                f"of {primary} than against its base"
            )
    return {
        "stub_steps": list(steps),
        "environment": [
            {"path": path, "steps": list(environment_steps[path])}
            for path in sorted(environment)
        ],
        "importers": rows,
    }, refusals


def validate_replacement(
    tools: Tools,
    base_tree: Path,
    candidate_tree: Path,
    *,
    primary: str,
    declared: Mapping[str, Permission],
    workers: int,
    pin_cascade=None,
    companion_tests: str = TESTS_AFFECTED,
) -> dict:
    """Every stage on both trees; the report, refusals included.

    ``companion_tests`` selects which companion tests run
    (``check_companion_tests``): ``TESTS_AFFECTED`` (default) runs every
    test whose inputs differ, every composition, every test whose input
    closure is unknown and every test that fails the executor's static
    checks; ``TESTS_ALL`` runs every test.

    Both trees must have exactly the same units: a replacement changes the
    bytes of one primary and its companion, never which files exist.

    ``pin_cascade`` (a ``reviewed_replacement_pin_cascade.Cascade``) is given
    only while the pin cascade switch is on. Then the blanket refusal of a
    pinned primary is replaced by the cascade's closure check on the
    candidate tree (every pin of a changed file is fresh or a recorded
    pre-existing stale pin), and each refreshed pinner must compile exactly
    as with its stale pins and pass the CI ``validate`` pin check.
    """
    _require_enabled()
    if pin_cascade is not None:
        from . import reviewed_replacement_pin_cascade as _pin_cascade

        if not _pin_cascade.enabled():
            raise UniverseError(_pin_cascade.SWITCHED_OFF)
    if tools.validation_engine_checkout is None:
        raise UniverseError("the validation engine checkout is not bound")
    # Tools embed the absolute tree path in names they write (a file name
    # can exceed the system's limit on one tree only), so both trees must
    # sit at paths of equal length.
    if len(str(Path(base_tree).resolve())) != len(str(Path(candidate_tree).resolve())):
        raise UniverseError("the base and candidate trees have paths of unequal length")
    units = enumerate_units(base_tree)
    # The test executor names each compiled artifact after the module's
    # whole absolute path (``cli._safe_artifact_stem``); a name over the
    # file-name limit fails the test on any tree for a reason that is not
    # the module's. Refuse such a layout instead of reading it as a result.
    for tree in (base_tree, candidate_tree):
        longest = max(
            (
                len(_MANGLED.sub("_", str(Path(tree).resolve() / module))) + 5
                for module in units.modules
            ),
            default=0,
        )
        if longest > _MAX_FILE_NAME:
            raise UniverseError(
                f"the tree path is too long for the test executor ({longest} > "
                f"{_MAX_FILE_NAME} bytes in an artifact name); materialize it "
                "in a shorter directory"
            )
    if enumerate_units(candidate_tree) != units:
        raise UniverseError("the candidate tree has other units than the base tree")
    if primary not in units.modules:
        raise UniverseError(f"{primary} is not a module of the tree")
    if pin_cascade is None:
        pinned = proof_import_pins(candidate_tree, units, primary)
        if pinned:
            raise UniverseError("; ".join(pinned))
    else:
        base_files = _tree_module_bytes(base_tree, units)
        candidate_files = _tree_module_bytes(candidate_tree, units)
        closure = _pin_cascade.closure_issues(candidate_files, pin_cascade)
        if closure:
            raise UniverseError("; ".join(str(item) for item in closure))
        changed = sorted(
            module
            for module in units.modules
            if base_files[module] != candidate_files[module]
        )
        expected = sorted({primary, *(item.path for item in pin_cascade.pinners)})
        if changed != expected:
            raise UniverseError(
                "the candidate tree changes other modules than the primary and its "
                f"pin cascade: {', '.join(sorted(set(changed) ^ set(expected)))}"
            )
    # Trusted inputs (design section 4.0): before any tool runs, every file
    # any tool can read must be a module of the tree, on both trees.
    for label, tree in (("base", base_tree), ("candidate", candidate_tree)):
        problems = reference_issues(tree, units)
        if problems:
            raise UniverseError(
                f"the {label} tree has references the lane cannot bind: "
                + "; ".join(problems[:20])
                + (f" (and {len(problems) - 20} more)" if len(problems) > 20 else "")
            )
    base = run_tree(tools, base_tree, units, workers=workers)
    candidate = run_tree(tools, candidate_tree, units, workers=workers)
    report = compare_trees(base, candidate, units, primary=primary, declared=declared)
    report = check_companion_tests(
        tools.validation_engine_checkout,
        base_tree,
        candidate_tree,
        report,
        composer=tools.composer,
        workers=workers,
        tests=companion_tests,
    )
    report = recheck_determinism(tools, base_tree, candidate_tree, report)
    if pin_cascade is not None:
        neutral, refusals = pin_cascade_neutrality(
            tools, base_tree, candidate_tree, candidate, pin_cascade
        )
        for entry in neutral:
            issues, unrelated = _pin_cascade.pinner_validate_issues(
                entry["path"],
                candidate_files=candidate_files,
                base_files=base_files,
                cascade=pin_cascade,
            )
            refusals.extend(str(item) for item in issues)
            entry["unrelated_stale_pins"] = len(unrelated)
        engine, engine_refusals = pin_cascade_engine_gate(
            tools,
            candidate_tree,
            primary=primary,
            base_primary=(Path(base_tree) / primary).read_bytes(),
            cascade=pin_cascade,
            candidate=candidate,
        )
        refusals.extend(engine_refusals)
        report["pin_cascade"] = {"neutral": neutral, "engine_gate": engine}
        report["refusals"].extend(refusals)
        report["passed"] = not report["refusals"]
    return report


def binding_field(
    report: Mapping,
    *,
    base_read_set: Mapping,
    candidate_read_set: Mapping,
    tools: Tools,
    declared: Mapping[str, Permission],
) -> dict:
    """The ``cross_jurisdiction`` field of the receipt, from a passed report.

    Dependents are the units whose artifact holds the primary or changed,
    read from the engines' artifacts; pre-existing failures are bound by
    count and digest; the whole report is bound by digest.
    """
    _require_enabled()
    if not report.get("passed"):
        raise UniverseError("a refused report cannot be bound")
    selection = report.get("companion_test_selection")
    if not isinstance(selection, dict) or not {
        "mode",
        "runs",
        "skipped",
        "skipped_sha256",
    } <= set(selection):
        raise UniverseError("the report does not record which companion tests ran")
    dependents = [
        {
            "path": unit["path"],
            "kind": unit["kind"],
            "status": unit["status"],
            "base_artifact_sha256": unit["base_sha256"],
            "candidate_artifact_sha256": unit["candidate_sha256"],
        }
        for unit in report["units"]
        if unit["path"] != report["primary"]
        and (unit["holds_primary"] or unit["status"] in {"changed", "newly-compiles"})
    ]
    failures = sorted(
        (unit["path"], unit.get("base_error_sha256") or "", unit["base_error"] or "")
        for unit in report["units"]
        if unit["status"] == "pre-existing-failure"
    )
    return {
        "schema": "axiom-encode/reviewed-replacement-whole-tree/v1",
        "base_read_set": dict(base_read_set),
        "candidate_read_set": dict(candidate_read_set),
        "tools": {name: dict(value) for name, value in tools.identities.items()},
        "report_sha256": hashlib.sha256(
            json.dumps(report, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "units": len(report["units"]),
        "declared_names": sorted(declared),
        "dependents": sorted(dependents, key=lambda item: item["path"]),
        "preexisting_failures": {
            "count": len(failures),
            "sha256": hashlib.sha256(
                json.dumps(failures, separators=(",", ":")).encode()
            ).hexdigest(),
        },
        # Owner decision 2026-12-03, option C: composition companions whose
        # identical composed-compile failure was accepted, for reviewers.
        "accepted_composed_compile_failures": sorted(
            (
                {
                    "path": item["path"],
                    "owner": item["owner"],
                    "diagnostic_sha256": item["diagnostic_sha256"],
                }
                for item in report.get("accepted_composed_compile_failures") or []
            ),
            key=lambda item: (item["path"], item["owner"]),
        ),
        # Owner decision 2026-12-05 (D1): composition modules served by no
        # program on either tree (recorded, not validated), and the owners
        # each owned composition module's companion ran under.
        "unowned_composition_modules": sorted(
            report.get("unowned_composition_modules") or []
        ),
        "composition_owners": sorted(
            (
                {"path": item["path"], "owners": sorted(item["owners"])}
                for item in report.get("composition_owners") or []
            ),
            key=lambda item: item["path"],
        ),
        # Which companion tests ran: the mode, the counts, and the digest of
        # the skipped tests with their input closures (the report lists them).
        "companion_tests": {
            "mode": selection["mode"],
            "runs": selection["runs"],
            "skipped": selection["skipped"],
            "skipped_sha256": selection["skipped_sha256"],
        },
    }
