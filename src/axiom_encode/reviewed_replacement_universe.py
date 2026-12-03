"""Whole-tree before/after validation of a reviewed replacement.

INACTIVE. ``UNIVERSE_VALIDATION_ENABLED`` is ``False``. While it is not
exactly ``True`` every public function refuses before it reads anything, and
nothing in ``src/``, ``scripts/`` or the workflows imports this module.

Design: ``docs/reviewed-replacement-cross-jurisdiction.md``. The lane never
decides which units a replacement can affect. It compiles every module and
every program of the base tree B and of the candidate tree C with the real
tools, and compares the results:

- every atomic module of every recognized jurisdiction, with the validation
  engine (``compile --program <module> --rulespec-root <tree>``);
- every ProgramSpec under ``programs/``, composed by the pinned composer with
  the tree as its corpus root and compiled by the program engine with the
  exact command of rulespec-us ``tools/build_program_artifacts.py``.

The comparison (section 4.4 of the design) uses only what the engines emit:
each compiled entry carries ``id = <module target>#<name>``. Entries outside
the primary must be byte-identical in every artifact; primary entries may
differ only where the ``replacement_check`` report declares a change. A unit
whose artifact and companion test are byte-equal on B and C is not executed
again: the engine run is a pure function of those bytes. Companion tests of
every other compiled module run on B and C, case by case.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Final, Iterable, Mapping

# --- The switch. OFF. ---------------------------------------------------------
UNIVERSE_VALIDATION_ENABLED: Final[bool] = False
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
    """
    _require_enabled()
    import yaml

    root = Path(tree)
    modules: list[str] = []
    programs: list[str] = []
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


def _clean_env(**extra: str) -> dict[str, str]:
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("AXIOM_RULESPEC_REPO_ROOTS")
    }
    env.update(extra)
    return env


def _labelled(text: str, tree: Path, work: Path) -> str:
    """The whole diagnostic with the tree and work paths as fixed labels.

    Both trees are named ``rulespec-<country>`` but live in different
    directories, and every unit runs in its own work directory, so the same
    failure on B and C must read the same.
    """
    return text.strip().replace(str(work), "<work>").replace(str(tree), "<tree>")


def _normalize(text: str, tree: Path, work: Path) -> str:
    """The first line of the labelled diagnostic, for people (bounded)."""
    return (_labelled(text, tree, work).splitlines() or [""])[0][:1000]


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
    result = _run(
        [
            str(tools.composer),
            str(tree / spec),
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
        return _failure("compile: ", result.stderr + result.stdout, tree, work)
    digest, data = _read_artifact(output)
    return UnitResult(True, None, digest, data)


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


def outside_origins(artifact: Mapping, units: "Units") -> list[str]:
    """Origins of compiled entries that are not module files of the tree."""
    modules = set(units.modules)
    found = set()
    for kind in _ENTRY_KINDS:
        for item in artifact.get("program", {}).get(kind) or []:
            ident = item.get("id") if isinstance(item, dict) else None
            if not isinstance(ident, str):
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
            outside = outside_origins(result.artifact or {}, units)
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
    """
    program = artifact["program"]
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


def _timeline(entry: Mapping) -> list[tuple[str | None, str | None, str]]:
    """When each definition of a compiled entry applies, as merged segments.

    ``(start, end, definition)``; ``None`` is an open end. An entry without
    ``versions`` applies its ``expr`` at every date (the program engine
    compiles a single open-ended version that way). Adjacent segments with
    the same definition are merged.
    """
    versions = entry.get("versions")
    if not versions:
        return [(None, None, _canonical(entry.get("expr")))]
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
            {k: v for k, v in version.items() if k not in _DATE_FIELDS}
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


def _declared_map(declared) -> dict[str, str | None]:
    """{name: earliest declared effective date, or None for the whole entry}."""
    if isinstance(declared, Mapping):
        return dict(declared)
    return {name: None for name in declared}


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

    ``declared`` maps a primary rule name to the earliest effective date of
    its declared change, or to ``None`` when the whole entry may change (an
    added, removed or interface-changed rule). A dated change may alter the
    entry only from that date: its timeline before the date and every field
    but the definitions must stay equal.
    """
    _require_enabled()
    declared = _declared_map(declared)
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
    readers = {
        text for entry in c_other.values() for text in _strings(entry.get("expr"))
    } | {text for entry in b_other.values() for text in _strings(entry.get("expr"))}
    for key in sorted(set(b_primary) | set(c_primary)):
        before, after = b_primary.get(key), c_primary.get(key)

        def strip(entry, extra=()):
            return {
                k: v
                for k, v in (entry or {}).items()
                if k not in DESCRIPTIVE_ENTRY_FIELDS and k not in extra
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
        date = declared[name]
        if date is None or before is None or after is None:
            continue
        if _canonical(strip(before, ("expr", "versions"))) != _canonical(
            strip(after, ("expr", "versions"))
        ):
            result.refusals.append(
                f"{path}: {ident} changed more than its definitions, but its change "
                f"is declared only from {date}"
            )
        elif _before(_timeline(before), date) != _before(_timeline(after), date):
            result.refusals.append(
                f"{path}: {ident} behaves differently before its declared "
                f"effective date {date}"
            )
    return result


def declared_names(report: Mapping) -> set[str]:
    """Names whose primary entry may change, from a ``replacement_check`` report."""
    return set(declared_changes(report))


def declared_changes(report: Mapping) -> dict[str, str | None]:
    """{name: earliest effective date of its declared change, or None}.

    Behaviour changes carry the record's ``effective_from`` (and the first
    real difference ``replacement_check`` found; the earlier one counts).
    Added, removed and interface-changed rules carry ``None``: the whole
    entry may change.
    """
    changes: dict[str, str | None] = {}
    for item in report.get("behavior_changes") or []:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str):
            continue
        dates = [
            str(value)
            for value in (
                item.get("declared_effective_from"),
                item.get("first_difference"),
            )
            if value
        ]
        changes[item["name"]] = min(dates) if dates else None
    exports = report.get("exports") or {}
    for key in ("added", "removed", "type_changed"):
        for item in exports.get(key) or []:
            # added/removed list names; type_changed lists {name, fields, ...}.
            name = item.get("name") if isinstance(item, dict) else item
            if isinstance(name, str):
                changes[name] = None
    return changes


def compare_trees(
    base: Mapping[str, UnitResult],
    candidate: Mapping[str, UnitResult],
    units: Units,
    *,
    primary: str,
    declared: set[str],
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
    return {
        "schema": REPORT_SCHEMA,
        "primary": primary,
        "passed": not refusals,
        "refusals": refusals,
        "units": units_report,
    }


# --- Companion tests ---------------------------------------------------------------


def _companion(module: str) -> str:
    return module.removesuffix(".yaml") + ".test.yaml"


def _digest_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_selection(tree: Path, units: "Units", primary: str) -> set[str]:
    """Modules whose companion tests can depend on the primary's source.

    The test executor reads input declarations from source YAML: the module
    itself, absolute references in the test, and the module's import closure.
    Compiled artifacts omit them, so equal artifacts prove nothing about the
    tests. This is a deliberate superset of that closure: a module is
    selected when its source or companion test names the primary's target or
    path, or when it imports a selected module at any depth. A relative
    import is resolved against the importer's directory; an import entry that
    is not a plain string, or a module that is not readable YAML, selects
    the module.
    """
    _require_enabled()
    import posixpath

    import yaml

    tree = Path(tree)
    target = _target_of(primary)
    stem = primary.removesuffix(".yaml").split("/", 1)[1]
    selected = {primary}
    imports: dict[str, set[str] | None] = {}
    for module in units.modules:
        texts = []
        for relative in (module, _companion(module)):
            file = tree / relative
            if file.is_file():
                texts.append(file.read_text(encoding="utf-8", errors="replace"))
        if any(target in text or stem in text for text in texts):
            selected.add(module)
        try:
            payload = yaml.safe_load(texts[0]) if texts else None
        except yaml.YAMLError:
            imports[module] = None
            continue
        entries = payload.get("imports") if isinstance(payload, dict) else None
        if entries is None:
            imports[module] = set()
            continue
        if not isinstance(entries, list):
            imports[module] = None
            continue
        candidates: set[str] | None = set()
        for entry in entries:
            if not isinstance(entry, str):
                candidates = None
                break
            reference = entry.split("#", 1)[0].strip()
            if ":" in reference:
                jurisdiction, _, rest = reference.partition(":")
                path = f"{jurisdiction.strip()}/{rest.strip().strip('/')}"
            else:
                path = posixpath.normpath(
                    posixpath.join(posixpath.dirname(module), reference)
                )
            candidates.update({path, path.removesuffix(".yaml") + ".yaml"})
        imports[module] = candidates
    changed = True
    while changed:
        changed = False
        for module, candidates in imports.items():
            if module in selected:
                continue
            if candidates is None or candidates & selected:
                selected.add(module)
                changed = True
    return selected


def run_companion_tests(
    validation_engine_checkout: Path, tree: Path, module: str
) -> dict:
    """Per-case outcome of one module's companion test on one tree.

    Through the encoder's own executor (``cli._execute_rulespec_test_file``,
    the one ``axiom-encode test`` and validation use), with the bound
    validation engine. Returns ``{"file_error": str | None, "cases": {name:
    "pass" | "fail"}}``.
    """
    _require_enabled()
    import yaml

    from . import cli
    from .harness.validator_pipeline import ValidatorPipeline

    tree = Path(tree).resolve()
    test_file = tree / _companion(module)
    root = tree / module.split("/", 1)[0]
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
                "cases": {},
            }
        pipeline = ValidatorPipeline(
            policy_repo_path=root,
            axiom_rules_path=Path(validation_engine_checkout),
            local_corpus_release=None,
            enable_oracles=False,
        )
        with tempfile.TemporaryDirectory(prefix="xj-tests-") as temporary:
            with cli._rulespec_resolution_cache_scope():
                result = cli._execute_rulespec_test_file(
                    test_file,
                    binary=pipeline._axiom_rules_binary(),
                    pipeline=pipeline,
                    axiom_rules_path=Path(validation_engine_checkout),
                    env=pipeline._rulespec_engine_env(),
                    rulespec_roots=pipeline._rulespec_compile_roots(),
                    tmp_path=Path(temporary),
                    compiled_cache={},
                    policy_repo_path=root,
                )
    except (ValueError, OSError, RuntimeError, yaml.YAMLError) as exc:
        return {
            "file_error": _normalize(str(exc), tree, tree),
            "file_error_sha256": _digest_text(_labelled(str(exc), tree, tree)),
            "cases": {},
        }
    failures = result.get("failures") or []
    failed = {item.get("case") for item in failures}
    file_level = [
        str(item.get("message")) for item in failures if item.get("case") is None
    ]
    unknown = failed - set(names) - {None}
    if file_level or unknown:
        message = (
            "; ".join(file_level) or f"failures name unknown cases {sorted(unknown)}"
        )
        return {
            "file_error": _normalize(message, tree, tree),
            "file_error_sha256": _digest_text(_labelled(message, tree, tree)),
            "cases": {},
        }
    return {
        "file_error": None,
        "file_error_sha256": None,
        # Keyed by position and name: a case is the same case only when both
        # agree, so a reordered or renamed case never stands in for another.
        "cases": {
            f"{index}:{name}": ("fail" if name in failed else "pass")
            for index, name in enumerate(names)
        },
    }


def check_companion_tests(
    validation_engine_checkout: Path,
    base_tree: Path,
    candidate_tree: Path,
    report: dict,
    selection: set[str] | None = None,
) -> dict:
    """Run the companion tests the report needs and add their refusals.

    Modules whose artifact changed or that compile on C only, and every
    module in ``selection`` (``test_selection``: equal artifacts do not mean
    equal test inputs), each with a companion test. A case that passes on B
    and fails on C refuses; a module that newly compiles must pass every
    case; a test file that cannot run on C refuses for a module whose
    artifact changed, and for any other selected module unless it fails
    identically on both trees (a pre-existing failure). Duplicate case names
    refuse.
    """
    _require_enabled()
    selection = set(selection or ())
    for unit in report["units"]:
        if unit["kind"] != "module":
            continue
        path = unit["path"]
        if (
            unit["status"] not in {"changed", "newly-compiles"}
            and path not in selection
        ):
            continue
        if not (Path(candidate_tree) / _companion(path)).is_file():
            continue
        after = run_companion_tests(validation_engine_checkout, candidate_tree, path)
        before = (
            run_companion_tests(validation_engine_checkout, base_tree, path)
            if unit["status"] != "newly-compiles"
            else None
        )
        unit["tests"] = {"base": before, "candidate": after}
        if after["file_error"] is not None:
            if (
                unit["status"] not in {"changed", "newly-compiles"}
                and before is not None
                and before["file_error"] is not None
                and before["file_error_sha256"] is not None
                and before["file_error_sha256"] == after["file_error_sha256"]
            ):
                continue  # the same pre-existing test failure on both trees
            report["refusals"].append(
                f"{path}: companion test errors: {after['file_error']}"
            )
            continue
        if before is not None and before["file_error"] is not None:
            report["refusals"].append(
                f"{path}: companion test errors on the base: {before['file_error']}"
            )
            continue
        if before is not None and set(before["cases"]) != set(after["cases"]):
            report["refusals"].append(f"{path}: companion cases differ between trees")
            continue
        for key, outcome in sorted(after["cases"].items()):
            was = None if before is None else before["cases"].get(key)
            if outcome == "fail" and (
                was == "pass" or unit["status"] == "newly-compiles"
            ):
                name = key.partition(":")[2]
                report["refusals"].append(f"{path}: companion case {name} fails on C")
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
    if attestation.is_symlink() or not attestation.is_file():
        raise UniverseError("the composer has no runtime attestation")
    try:
        payload = json.loads(attestation.read_text(encoding="utf-8"))
    except (UnicodeError, ValueError) as exc:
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


def validate_replacement(
    tools: Tools,
    base_tree: Path,
    candidate_tree: Path,
    *,
    primary: str,
    declared: set[str],
    workers: int,
) -> dict:
    """Every stage on both trees; the report, refusals included.

    Both trees must have exactly the same units: a replacement changes the
    bytes of one primary and its companion, never which files exist.
    """
    _require_enabled()
    if tools.validation_engine_checkout is None:
        raise UniverseError("the validation engine checkout is not bound")
    units = enumerate_units(base_tree)
    if enumerate_units(candidate_tree) != units:
        raise UniverseError("the candidate tree has other units than the base tree")
    if primary not in units.modules:
        raise UniverseError(f"{primary} is not a module of the tree")
    pinned = proof_import_pins(candidate_tree, units, primary)
    if pinned:
        raise UniverseError("; ".join(pinned))
    base = run_tree(tools, base_tree, units, workers=workers)
    candidate = run_tree(tools, candidate_tree, units, workers=workers)
    report = compare_trees(base, candidate, units, primary=primary, declared=declared)
    selection = test_selection(base_tree, units, primary) | test_selection(
        candidate_tree, units, primary
    )
    report = check_companion_tests(
        tools.validation_engine_checkout, base_tree, candidate_tree, report, selection
    )
    return recheck_determinism(tools, base_tree, candidate_tree, report)


def binding_field(
    report: Mapping,
    *,
    base_read_set: Mapping,
    candidate_read_set: Mapping,
    tools: Tools,
    declared: set[str],
) -> dict:
    """The ``cross_jurisdiction`` field of the receipt, from a passed report.

    Dependents are the units whose artifact holds the primary or changed,
    read from the engines' artifacts; pre-existing failures are bound by
    count and digest; the whole report is bound by digest.
    """
    _require_enabled()
    if not report.get("passed"):
        raise UniverseError("a refused report cannot be bound")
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
    }
