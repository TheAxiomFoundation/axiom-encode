#!/usr/bin/env python3
"""Replay the complete-source-unit analyzer over US failure fixtures, offline.

The committed benchmark (``tests/fixtures/us_replay_benchmark``) holds real
rejected US candidates from ``targeted-reencode-failure`` artifacts: the
candidate RuleSpec, its companion tests, the exact workspace ``source.txt``,
the workspace ``source-metadata.json``, the recorded pipeline ``issues.json``
and the context modules the candidate imports or names as deferral providers.
Replaying them needs no model, network, rules engine or corpus checkout, so
every validator or prompt PR can report a before/after number.

Commands::

    # Replay the committed fixtures with their context (the default).
    python scripts/replay_us_failure_bundles.py replay --out after.json

    # Replay without context: no imports, deferral providers or same-act aliases.
    python scripts/replay_us_failure_bundles.py replay --no-context --out raw.json

    # Replay extracted failure bundles (``<dir>/<run_id>/x`` or ``<dir>/<run_id>``).
    python -I scripts/replay_us_failure_bundles.py replay --bundles bundles/ \
        [--latest-per-citation] --out all.json

    # Compare two replay reports (for example main versus a PR branch).
    python scripts/replay_us_failure_bundles.py compare before.json after.json

    # Compare with held-out totals from a private split map.
    python scripts/replay_us_failure_bundles.py compare before.json after.json \
        --split split.json [--show-held-out]

    # Check or rewrite the committed snapshot of every fixture's findings.
    python scripts/replay_us_failure_bundles.py snapshot --check
    python scripts/replay_us_failure_bundles.py snapshot --base-ref origin/main \
        [--allow-regression ID=REASON ...]

    # The required CI gate: replay errors, refused clean or control fixtures,
    # and findings that differ from the committed snapshot all fail it.
    python scripts/replay_us_failure_bundles.py ci --base-ref origin/main \
        [--changed-since origin/main] [--jobs auto]

    # Add one extracted failure bundle as a committed fixture.
    python -I scripts/replay_us_failure_bundles.py extract bundles/<run_id>/x \
        [--rulespec-root <rulespec checkout at the bundle's rulespec_ref>]

Bundles are untrusted data. This script only parses them (JSON, safe YAML and
text); it never executes anything they contain, refuses symlinks, and keeps
every path inside the bundle it came from.

Only ``analyze_complete_source_unit`` runs. Compilation, companion-test
execution, oracles, proof-excerpt checks, reviewers and signing are out of
scope; see ``docs/us-replay-benchmark.md``.

A finding of a check declared ``enforcement="advisory"`` (see
``axiom_encode.checks``) does not refuse a candidate in the CI validator, so
the replay keeps it apart: a row's ``issues`` are its blocking findings and
decide clean or refused, and ``advisory`` lists the advisory ones. The snapshot
pins both.
"""

from __future__ import annotations

import argparse
import collections
import functools
import hashlib
import json
import re
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

import yaml

if TYPE_CHECKING:
    from axiom_encode.harness.imported_export_evidence import ResolvedImportedExport
    from axiom_encode.harness.stated_amounts import FindImport

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FIXTURE_ROOT = REPO_ROOT / "tests/fixtures/us_replay_benchmark"
SNAPSHOT_FILE = "snapshot.json"
FIXTURE_FILE = "fixture.json"
FIXTURE_SCHEMA = "axiom-encode/us-replay-fixture/v1"
REPORT_SCHEMA = "axiom-encode/us-replay-report/v1"
SNAPSHOT_SCHEMA = "axiom-encode/us-replay-snapshot/v2"
SNAPSHOT_SCHEMAS_READ = frozenset(
    {"axiom-encode/us-replay-snapshot/v1", SNAPSHOT_SCHEMA}
)
SNAPSHOT_REPO_PATH = "tests/fixtures/us_replay_benchmark/snapshot.json"
# A fixture's split. Committed fixtures are visible; held-out cases stay in a
# private fixture directory and carry ``"split": "held_out"``.
VISIBLE = "visible"
HELD_OUT = "held_out"
SPLITS = (VISIBLE, HELD_OUT)
# A fixture's ``recorded_verdict`` (default ``rejected``). Any other verdict
# marks a control: a candidate that production validation accepted.
REJECTED = "rejected"
# The replay-benchmark CI job replays the fixtures when a pull request
# changes one of these paths (a prefix ends with ``/``).
REPLAY_TRIGGER_PATHS = (
    "src/axiom_encode/harness/",
    "src/axiom_encode/bare_structure.py",
    "src/axiom_encode/corpus_resolver.py",
    "scripts/replay_us_failure_bundles.py",
    "tests/fixtures/us_replay_benchmark/",
    ".github/workflows/ci.yml",
    "pyproject.toml",
    "uv.lock",
)
RUN_URL = "https://github.com/TheAxiomFoundation/axiom-encode/actions/runs/{run_id}"
MAX_FILE_BYTES = 8 * 1024 * 1024
RULE_PATTERN = re.compile(r"\[([a-z][a-z0-9-]*:[a-z0-9-]+)\]")
DEFERRAL_TARGET_PATTERN = re.compile(
    r"[a-z]{2}(?:-[a-z0-9-]+)?:[A-Za-z0-9_./-]+#[A-Za-z_][A-Za-z0-9_]*"
)
PREFIX_PATTERN = re.compile(r"[a-z]{2}(?:-[a-z0-9]+)*")
RUN_ID_PATTERN = re.compile(r"[0-9]{1,20}")
SAFE_SEGMENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
CONTEXT_WORKSPACE = "workspace"
CONTEXT_NONE = "none"
ORIGIN_RULESPEC_REF = "rulespec_ref"
UNLABELED = "unlabeled"
# Failure classes v1 (design: encode failure classes and the pre-encode gate).
# A fixture may carry a hand label: ``expected_class``, an optional
# ``expected_subclass``, ``class_evidence`` and ``class_source``.
FAILURE_CLASSES: Mapping[str, frozenset[str]] = {
    "encoder": frozenset({"omission", "formula", "test", "harness"}),
    "validator_fp": frozenset(),
    "corpus": frozenset({"content", "metadata"}),
    "dependency": frozenset(),
    "selection": frozenset(),
    "engine": frozenset(),
    "migration": frozenset({"schema", "elided_excerpt"}),
    "process": frozenset(),
    "infra": frozenset(),
    "unknown": frozenset(),
}
CLASS_SOURCES = frozenset({"hand", "rule", "triage"})


class UnsafeBundlePath(ValueError):
    """A bundle path escapes its root, is a symlink, or is not a regular file."""


# --------------------------------------------------------------------------
# Issue classification
# --------------------------------------------------------------------------


def issue_rule(issue: str) -> str:
    """Bracketed rule tag of an analyzer issue, or ``other``."""

    match = RULE_PATTERN.search(issue)
    return match.group(1) if match else "other"


_DATE = r"\d{4}-\d{2}-\d{2}"
_LATE_OUTPUT = (
    r"(?:derived `[^`]+` has no formula version|parameter `[^`]+` has no version)"
)
# The words in which encoders 0.2.2541 to 0.2.2543 recorded a late start.
_PERIOD_BEFORE_START = re.compile(
    rf"Test case `.+?`: the period `.+?` begins on (?P<day>{_DATE}), "
    rf"before the start (?P<first>{_DATE}): {_LATE_OUTPUT}(?: and {_LATE_OUTPUT})* "
    r"at (?P=day)\. In this case, use (?:`.+?`, the first full period after the start"
    r"|a period that begins on or after `(?P=first)`, while every asserted output is in force)\."
)


def recorded_issue_rule(issue: str) -> str:
    """Classify a recorded pipeline issue, including untagged CI failures."""

    if _PERIOD_BEFORE_START.fullmatch(issue):
        return "tests:execution-failed"
    match = RULE_PATTERN.search(issue)
    if match:
        return match.group(1)
    lowered = issue.lower()
    if "proof source evidence not found" in lowered:
        return "proof:excerpt-not-found"
    if re.search(r"test case .* expected .* got", lowered):
        return "tests:wrong-expected-value"
    if "execution failed" in lowered:
        return "tests:execution-failed"
    if "yaml parse failed" in lowered:
        return "tests:yaml-parse"
    if "test input assignment missing" in lowered:
        return "tests:missing-input"
    if "compile" in lowered and "failed" in lowered:
        return "compile"
    if "ungrounded" in lowered or ("embedded" in lowered and "literal" in lowered):
        return "grounding:literal"
    if "oracle" in lowered:
        return "oracle"
    return "other"


def rule_counts(issues: Iterable[str], classify=issue_rule) -> dict[str, int]:
    counts = collections.Counter(classify(issue) for issue in issues)
    return dict(sorted(counts.items()))


# --------------------------------------------------------------------------
# Safe reading
# --------------------------------------------------------------------------


def _read_inside(root: Path, relative: str | PurePosixPath) -> bytes:
    """Read a regular, non-symlink file that stays under ``root``."""

    relative_path = PurePosixPath(str(relative))
    if (
        relative_path.is_absolute()
        or not relative_path.parts
        or any(part in {"", ".", ".."} for part in relative_path.parts)
    ):
        raise UnsafeBundlePath(f"unsafe relative path: {relative}")
    if root.is_symlink():
        raise UnsafeBundlePath(f"symlinked root: {root}")
    current = root
    for part in relative_path.parts:
        current = current / part
        if current.is_symlink():
            raise UnsafeBundlePath(f"symlink in bundle path: {current}")
    if not current.is_file():
        raise UnsafeBundlePath(f"not a regular file: {current}")
    if current.stat().st_size > MAX_FILE_BYTES:
        raise UnsafeBundlePath(f"file exceeds {MAX_FILE_BYTES} bytes: {current}")
    return current.read_bytes()


def _json_object(data: bytes, label: str) -> dict[str, Any]:
    payload = json.loads(data)
    if not isinstance(payload, dict):
        raise ValueError(f"{label} is not a JSON object")
    return payload


def _universal_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _rulespec_text(data: bytes) -> str:
    """Decode RuleSpec bytes as ``Path.read_text`` does in the CI validator."""

    return _universal_newlines(data.decode())


def _sha256(data: bytes | str) -> str:
    if isinstance(data, str):
        data = data.encode()
    return hashlib.sha256(data).hexdigest()


def _git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _declared_citations(content: str) -> list[str]:
    try:
        payload = yaml.safe_load(content)
    except yaml.YAMLError:
        return []
    module = payload.get("module") if isinstance(payload, dict) else None
    verification = (
        module.get("source_verification") if isinstance(module, dict) else None
    )
    paths = (
        verification.get("corpus_citation_path")
        if isinstance(verification, dict)
        else None
    )
    if isinstance(paths, str):
        return [paths]
    if not isinstance(paths, list):
        return []
    return [path for path in paths if isinstance(path, str)]


def _dashed(citation: str) -> str:
    return citation.replace("/", "-")


# --------------------------------------------------------------------------
# Replay cases
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ReplayCase:
    """One candidate module with everything the analyzer replay needs."""

    case_id: str
    run_id: str
    citation: str
    module_path: str
    candidate: str
    tests: str | None
    source: str
    source_metadata: Mapping[str, Any] | None
    policy_prefix: str | None
    # Each context module's exact text: its digest binds an import by identity.
    context: Mapping[str, str] = field(default_factory=dict)
    provenance: Mapping[str, Any] = field(default_factory=dict)


def _import_items(content: str) -> list[str]:
    from axiom_encode.harness.validator_pipeline import (
        _extract_import_items_from_content,
    )

    return _extract_import_items_from_content(content)


def _typed_import_items(content: str) -> list[str]:
    """Import items as ``_complete_source_unit_import_bindings`` reads them.

    Only the string items written in place under the one top-level
    ``imports`` key earn typed credit; text that looks like an imports block
    in a block scalar or under ``module:`` does not.
    """

    from axiom_encode.harness.validator_pipeline import (
        _strict_top_level_import_strings,
    )

    return _strict_top_level_import_strings(content)


def _deferral_targets(content: str) -> list[str]:
    """``blocked_by`` targets, parsed the way the CI validator parses them."""

    from axiom_encode.harness.validator_pipeline import _safe_load_unique_keys

    try:
        payload = _safe_load_unique_keys(content)
    except (ValueError, yaml.YAMLError):
        return []
    module = payload.get("module", {}) if isinstance(payload, dict) else {}
    records = module.get("deferred_outputs", []) if isinstance(module, dict) else []
    if not isinstance(records, list):
        return []
    return sorted(
        {
            target
            for record in records
            if isinstance(record, dict) and isinstance(record.get("blocked_by"), list)
            for target in record["blocked_by"]
            if isinstance(target, str) and DEFERRAL_TARGET_PATTERN.fullmatch(target)
        }
    )


def _context_key(target: str, policy_prefix: str | None) -> str | None:
    """Canonical ``prefix:path`` key for an import or deferral target.

    Returns ``None`` where the CI resolver would not resolve the target: an
    unsafe path, or a path outside the atomic RuleSpec module roots.
    """

    from axiom_encode.constants import RULESPEC_ATOMIC_MODULE_ROOTS

    target = target.split("#", 1)[0].strip().strip("\"'")
    if ":" not in target:
        # Unprefixed imports resolve inside the active checkout.
        if not policy_prefix:
            return None
        prefix, path = policy_prefix, target.strip().strip("/")
    else:
        # Prefixed targets follow ``_parse_rulespec_target``.
        prefix, _, path = target.partition(":")
        if path != path.strip() or path.startswith("/") or path.endswith("/"):
            return None
    if path.endswith(".yaml"):
        path = path[: -len(".yaml")]
    parts = path.split("/")
    if (
        not PREFIX_PATTERN.fullmatch(prefix)
        or not path
        or any(part in {"", ".", ".."} for part in parts)
        or parts[0] not in RULESPEC_ATOMIC_MODULE_ROOTS
    ):
        return None
    return f"{prefix}:{path}"


def _lacks_policy_prefix(target: str, policy_prefix: str | None) -> bool:
    """An unprefixed target the replay cannot place without a policy prefix."""

    return not policy_prefix and ":" not in target.split("#", 1)[0]


def referenced_context_keys(content: str, policy_prefix: str | None) -> list[str]:
    """Context modules a candidate needs: its imports and deferral providers."""

    # Context collection stays wide: the line reader for text the other CI
    # checks still read, plus the typed reader for flow and quoted forms.
    items = [*_import_items(content), *_typed_import_items(content)]
    targets = [item.rpartition("#")[0] for item in items]
    targets.extend(_deferral_targets(content))
    keys = [_context_key(target, policy_prefix) for target in targets if target]
    return sorted({key for key in keys if key is not None})


def import_symbol_contents(case: ReplayCase) -> tuple[list[tuple[str, str]], list[str]]:
    """Bind each directly imported symbol to its context module.

    Mirrors ``ValidatorPipeline._complete_source_unit_import_symbol_contents``:
    one binding per (resolved module, symbol); unresolved items are skipped
    (and reported here so a replay can say how much it could not resolve).
    """

    bindings: list[tuple[str, str]] = []
    unresolved: list[str] = []
    seen: set[tuple[str, str]] = set()
    for item in _typed_import_items(case.candidate):
        target, separator, symbol = item.rpartition("#")
        if not separator or not symbol or any(char.isspace() for char in item):
            continue
        if _lacks_policy_prefix(target, case.policy_prefix):
            unresolved.append(item)
            continue
        key = _context_key(target, case.policy_prefix)
        if key is None:
            continue
        content = case.context.get(key)
        if content is None:
            unresolved.append(item)
            continue
        if (key, symbol) in seen:
            continue
        seen.add((key, symbol))
        bindings.append((symbol, _universal_newlines(content)))
    return bindings, unresolved


def import_export_bindings(case: ReplayCase) -> tuple[ResolvedImportedExport, ...]:
    """Bind each directly imported export to its context module by identity.

    Follows ``ValidatorPipeline._complete_source_unit_import_bindings``, with no
    jurisdiction root and a relative ``resolved_path``: the rules that evaluate
    an imported Judgment read these, and they need the module's own bytes,
    digest and canonical target.
    """

    from axiom_encode.harness.imported_export_evidence import ResolvedImportedExport

    items = tuple(_typed_import_items(case.candidate))
    bindings = []
    for item in items:
        target, separator, symbol = item.rpartition("#")
        if not separator or not symbol or any(char.isspace() for char in item):
            continue
        key = _context_key(target, case.policy_prefix)
        content = case.context.get(key) if key is not None else None
        if content is None:
            continue
        bindings.append(
            ResolvedImportedExport(
                import_uri=item,
                canonical_target=f"{key}#{symbol}",
                export_name=symbol,
                resolved_path=f"{key}.yaml",
                jurisdiction_root=None,
                content_sha256=_sha256(content.encode()),
                content=content,
                consumer_imports=items,
            )
        )
    return tuple(bindings)


def import_finder(case: ReplayCase) -> FindImport:
    """Find the files behind an import in the case's own context modules."""

    def find(item: str, importer: str | None) -> tuple[str, str] | None:
        prefix = importer.partition(":")[0] if importer else case.policy_prefix
        key = _context_key(item, prefix)
        content = case.context.get(key) if key is not None else None
        return None if content is None else (f"{key}.yaml", content)

    return find


def resolved_deferral_outputs(case: ReplayCase) -> tuple[tuple[str, ...], list[str]]:
    """Mirror ``ValidatorPipeline._complete_source_unit_deferred_outputs``.

    Returns the resolved targets and the targets whose provider module is not
    in the case context (production may have resolved those).
    """

    from axiom_encode.harness.source_completeness import (
        _IRS_REV_PROC_2025_32_BEHAVIOR_EXPORTS,
    )
    from axiom_encode.harness.validator_pipeline import _safe_load_unique_keys

    resolved: list[str] = []
    unresolved: list[str] = []
    for target in _deferral_targets(case.candidate):
        key = _context_key(target, case.policy_prefix)
        if key is None:
            continue
        content = case.context.get(key)
        if content is None:
            unresolved.append(target)
            continue
        try:
            provider = _safe_load_unique_keys(_universal_newlines(content))
        except (ValueError, yaml.YAMLError):
            continue
        if not isinstance(provider, dict) or provider.get("format") != "rulespec/v1":
            continue
        rules = provider.get("rules")
        if not isinstance(rules, list):
            continue
        symbol = target.partition("#")[2]
        exports = [
            rule
            for rule in rules
            if isinstance(rule, dict) and rule.get("name") == symbol
        ]
        allowed_kinds = (
            {"derived"}
            if target in _IRS_REV_PROC_2025_32_BEHAVIOR_EXPORTS
            else {"parameter", "derived", "relation", "derived_relation"}
        )
        if len(exports) == 1 and exports[0].get("kind") in allowed_kinds:
            resolved.append(target)
    return tuple(resolved), unresolved


def _companion_cases(tests: str | None) -> list[object] | None:
    """Load companion tests the way the CI validator hands them to the analyzer."""

    from axiom_encode.harness.validator_pipeline import _safe_load_unique_keys

    if tests is None:
        return None
    try:
        payload = _safe_load_unique_keys(tests)
    except (ValueError, yaml.YAMLError):
        return None
    if isinstance(payload, dict) and isinstance(payload.get("cases"), list):
        payload = payload["cases"]
    return payload if isinstance(payload, list) else None


def replay_case(case: ReplayCase, *, use_context: bool = True) -> dict[str, Any]:
    """Run ``analyze_complete_source_unit`` on one case as the CI validator does.

    ``use_context=False`` leaves out imported symbol contents, import bindings,
    resolved deferral providers and same-act aliases from the source metadata.
    """

    from axiom_encode.checks import partition_by_enforcement
    from axiom_encode.harness.source_completeness import (
        analyze_complete_source_unit,
        collect_artifact_numeric_bindings,
    )
    from axiom_encode.harness.start_date_evidence import (
        start_date_evidence_from_metadata,
    )
    from axiom_encode.harness.validator_pipeline import (
        _authenticated_same_act_aliases_from_metadata,
        _numeric_profile_for_citation_path,
        extract_named_scalar_occurrences,
        extract_typed_numeric_inventory_occurrences_from_text,
        extract_typed_numeric_occurrences_from_text,
        numeric_value_is_grounded,
    )

    if use_context:
        bindings, unresolved_imports = import_symbol_contents(case)
        export_bindings = import_export_bindings(case)
        find_import = import_finder(case)
        deferral_outputs, unresolved_deferrals = resolved_deferral_outputs(case)
        aliases = _authenticated_same_act_aliases_from_metadata(
            dict(case.source_metadata) if case.source_metadata else None
        )
    else:
        bindings, unresolved_imports = [], []
        export_bindings = ()
        find_import = None
        deferral_outputs, unresolved_deferrals = (), []
        aliases = ()
    result: dict[str, Any] = {
        "id": case.case_id,
        "run_id": case.run_id,
        "citation": case.citation,
        "module": case.module_path,
        "imports_resolved": len(bindings),
        "imports_unresolved": unresolved_imports,
        "deferral_providers_resolved": list(deferral_outputs),
        "deferral_providers_unresolved": unresolved_deferrals,
        "split": case_split(case),
        "control": case_is_control(case),
        "expected_class": case.provenance.get("expected_class"),
        "expected_subclass": case.provenance.get("expected_subclass"),
    }
    try:
        profile = _numeric_profile_for_citation_path(case.citation)
        numeric_bindings = collect_artifact_numeric_bindings(
            case.candidate,
            extract_named_scalars=extract_named_scalar_occurrences,
            imported_symbol_contents=bindings,
        )
        analysis = analyze_complete_source_unit(
            case.candidate,
            case.source,
            corpus_citation_path=case.citation,
            test_cases=_companion_cases(case.tests),
            extract_numeric_occurrences=functools.partial(
                extract_typed_numeric_inventory_occurrences_from_text, profile=profile
            ),
            extract_numeric_grounding_occurrences=functools.partial(
                extract_typed_numeric_occurrences_from_text, profile=profile
            ),
            extract_named_scalars=extract_named_scalar_occurrences,
            numeric_value_is_grounded=numeric_value_is_grounded,
            artifact_numeric_values=tuple(value for _name, value in numeric_bindings),
            artifact_numeric_bindings=numeric_bindings,
            imported_symbol_contents=bindings,
            imported_export_bindings=export_bindings,
            find_import=find_import,
            resolved_dependency_outputs=deferral_outputs,
            authenticated_same_act_aliases=aliases,
            # A fixture records no amendment documents, so the replay reads
            # the start-date check as a run without amendment context.
            start_date_evidence=start_date_evidence_from_metadata(
                dict(case.source_metadata) if case.source_metadata else None
            ),
        )
    except Exception as exc:  # report, never hide
        result.update(
            issues=[],
            advisory=[],
            rules={},
            error=f"{type(exc).__name__}: {exc}"[:500],
        )
        return result
    # As in the CI validator: only what is positively advisory leaves the
    # blocking list.
    issues, advisory = partition_by_enforcement(analysis.issues)
    result.update(
        issues=issues, advisory=advisory, rules=rule_counts(issues), error=None
    )
    return result


# --------------------------------------------------------------------------
# Committed fixtures
# --------------------------------------------------------------------------


def fixture_label_errors(metadata: Mapping[str, Any]) -> list[str]:
    """Problems with the optional failure-class label of one fixture."""

    label_keys = ("expected_subclass", "class_evidence", "class_source")
    if "expected_class" not in metadata:
        present = [key for key in label_keys if key in metadata]
        return [f"{key} without expected_class" for key in present]
    errors: list[str] = []
    expected_class = metadata["expected_class"]
    if expected_class not in FAILURE_CLASSES:
        return [f"unknown expected_class {expected_class!r}"]
    if "expected_subclass" in metadata:
        subclass = metadata["expected_subclass"]
        if subclass not in FAILURE_CLASSES[expected_class]:
            errors.append(
                f"expected_subclass {subclass!r} is not a subclass of "
                f"{expected_class!r}"
            )
    evidence = metadata.get("class_evidence")
    if not isinstance(evidence, str) or not evidence.strip():
        errors.append("expected_class needs a non-empty class_evidence")
    if metadata.get("class_source") not in CLASS_SOURCES:
        errors.append(f"class_source must be one of {sorted(CLASS_SOURCES)}")
    return errors


def fixture_role_errors(metadata: Mapping[str, Any]) -> list[str]:
    """Problems with the optional ``split`` and ``recorded_verdict`` keys."""

    errors: list[str] = []
    if "split" in metadata and metadata["split"] not in SPLITS:
        errors.append(f"split must be one of {list(SPLITS)}")
    verdict = metadata.get("recorded_verdict", REJECTED)
    if not isinstance(verdict, str) or not verdict.strip():
        errors.append("recorded_verdict must be a non-empty string")
    return errors


def case_split(case: ReplayCase) -> str:
    return case.provenance.get("split", VISIBLE)


def case_is_control(case: ReplayCase) -> bool:
    """A control is a candidate that production validation did not reject."""

    return case.provenance.get("recorded_verdict", REJECTED) != REJECTED


def load_fixture(directory: Path) -> ReplayCase:
    """Load and authenticate one committed fixture directory."""

    metadata = _json_object(_read_inside(directory, FIXTURE_FILE), FIXTURE_FILE)
    if metadata.get("schema") != FIXTURE_SCHEMA:
        raise ValueError(f"{directory}: unexpected fixture schema")
    label_errors = fixture_label_errors(metadata) + fixture_role_errors(metadata)
    if label_errors:
        raise ValueError(f"{directory}: {'; '.join(label_errors)}")
    files: Mapping[str, str] = metadata["files"]
    raw: dict[str, bytes] = {}
    for relative, digest in files.items():
        data = _read_inside(directory, relative)
        if _sha256(data) != digest:
            raise ValueError(f"{directory}/{relative}: sha256 mismatch")
        raw[relative] = data
    on_disk = sorted(
        relative
        for path in directory.rglob("*")
        if path.is_file()
        and (relative := path.relative_to(directory).as_posix()) != FIXTURE_FILE
    )
    if on_disk != sorted(files):
        raise ValueError(
            f"{directory}: files on disk differ from {FIXTURE_FILE}: "
            f"{sorted(set(on_disk) ^ set(files))}"
        )
    source_metadata = (
        _json_object(raw["source-metadata.json"], "source-metadata.json")
        if "source-metadata.json" in raw
        else None
    )
    context = {
        key: raw[relative].decode()
        for key, relative in metadata["context_imports"].items()
    }
    return ReplayCase(
        case_id=directory.name,
        run_id=metadata["run_id"],
        citation=metadata["citation"],
        module_path=metadata["module_path"],
        candidate=_rulespec_text(raw["candidate.yaml"]),
        tests=(
            _rulespec_text(raw["candidate.test.yaml"])
            if "candidate.test.yaml" in raw
            else None
        ),
        source=raw["source.txt"].decode(),
        source_metadata=source_metadata,
        policy_prefix=metadata.get("policy_prefix"),
        context=context,
        provenance=metadata,
    )


def fixture_directories(root: Path) -> list[Path]:
    return sorted(path.parent for path in root.glob(f"*/{FIXTURE_FILE}"))


def load_fixtures(root: Path) -> list[ReplayCase]:
    return [load_fixture(directory) for directory in fixture_directories(root)]


# --------------------------------------------------------------------------
# Extracted failure bundles
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class BundleModule:
    """A rejected candidate module located inside an extracted bundle."""

    bundle_root: Path
    run_id: str
    bundle_citation: str
    citation: str
    lane: str
    module_path: str
    runner: str | None
    workspace: str
    metadata: Mapping[str, Any]
    recorded: Mapping[str, Any]

    @property
    def candidate_dir(self) -> str:
        return f"generated/{self.lane}/final-rejected-candidate"


def _bundle_root(path: Path) -> Path:
    root = path / "x" if (path / "x" / "metadata.json").is_file() else path
    if path.is_symlink() or root.is_symlink():
        raise UnsafeBundlePath(f"symlinked bundle root: {root}")
    return root


def _bundle_run_id(root: Path, metadata: Mapping[str, Any]) -> str:
    run_id = str(metadata.get("workflow_run_id") or "")
    if not RUN_ID_PATTERN.fullmatch(run_id):
        name = root.parent.name if root.name == "x" else root.name
        run_id = name if RUN_ID_PATTERN.fullmatch(name) else ""
    if not run_id:
        raise ValueError(f"{root}: cannot determine the workflow run id")
    return run_id


def discover_bundle_modules(path: Path) -> list[BundleModule]:
    """Find every rejected candidate module and its workspace in one bundle."""

    root = _bundle_root(path)
    metadata = _json_object(_read_inside(root, "metadata.json"), "metadata.json")
    run_id = _bundle_run_id(root, metadata)
    bundle_citation = str(metadata.get("citation") or "")
    found: list[BundleModule] = []
    generated = root / "generated"
    if not generated.is_dir() or generated.is_symlink():
        return found
    for lane_dir in sorted(generated.iterdir()):
        if lane_dir.is_symlink() or not SAFE_SEGMENT.fullmatch(lane_dir.name):
            continue
        candidate_dir = lane_dir / "final-rejected-candidate"
        if candidate_dir.is_symlink() or not (candidate_dir / "issues.json").is_file():
            continue
        recorded = _json_object(
            _read_inside(candidate_dir, "issues.json"), "issues.json"
        )
        workspaces_root = lane_dir / "_eval_workspaces"
        for module in sorted(candidate_dir.rglob("*.yaml")):
            if module.name.endswith(".test.yaml") or module.is_symlink():
                continue
            module_path = module.relative_to(candidate_dir).as_posix()
            content = _rulespec_text(_read_inside(candidate_dir, module_path))
            declared = _declared_citations(content)

            def workspace_for(citation: str) -> list[Path]:
                dashed = _dashed(citation)
                if (
                    not SAFE_SEGMENT.fullmatch(dashed)
                    or workspaces_root.is_symlink()
                    or not workspaces_root.is_dir()
                ):
                    return []
                return sorted(
                    runner_dir / dashed / "workspace"
                    for runner_dir in workspaces_root.iterdir()
                    if SAFE_SEGMENT.fullmatch(runner_dir.name)
                    and not runner_dir.is_symlink()
                    and (runner_dir / dashed / "workspace" / "source.txt").is_file()
                )

            ordered = ([bundle_citation] if bundle_citation in declared else []) + [
                citation for citation in declared if citation != bundle_citation
            ]
            citation = next((c for c in ordered if workspace_for(c)), None)
            if citation is None:
                continue
            workspaces = workspace_for(citation)
            runner = None
            candidate_bytes = _read_inside(candidate_dir, module_path)
            for workspace in workspaces:
                runner_name = workspace.parent.parent.name
                try:
                    generated_copy = _read_inside(
                        lane_dir, f"{runner_name}/{module_path}"
                    )
                except UnsafeBundlePath:
                    continue
                if generated_copy == candidate_bytes:
                    runner = runner_name
                    break
            chosen = next(
                (w for w in workspaces if w.parent.parent.name == runner),
                workspaces[0],
            )
            found.append(
                BundleModule(
                    bundle_root=root,
                    run_id=run_id,
                    bundle_citation=bundle_citation,
                    citation=citation,
                    lane=lane_dir.name,
                    module_path=module_path,
                    runner=runner,
                    workspace=chosen.relative_to(root).as_posix(),
                    metadata=metadata,
                    recorded=recorded,
                )
            )
    return found


def _bundle_context_map(
    module: BundleModule,
) -> tuple[dict[str, tuple[str, str]], str | None]:
    """Map ``prefix:path`` keys to ``(bundle path, fixture path)`` pairs.

    Visible context files come first. A file that the context budget withheld
    from the prompt (replaced by an interface view, or dropped) is read from
    the bundle's ``withheld-context`` copy, so replay sees the same providers
    as production validation. A bundle that records a withheld file without
    its real bytes is refused: a replay without the provider would report
    findings that production validation does not have.
    """

    root = module.bundle_root
    manifest_path = f"{module.workspace}/context-manifest.json"
    if not (root / manifest_path).is_file():
        return {}, None
    manifest = _json_object(_read_inside(root, manifest_path), "context-manifest.json")
    policy_prefix = manifest.get("policy_prefix")
    if not isinstance(policy_prefix, str) or not PREFIX_PATTERN.fullmatch(
        policy_prefix
    ):
        policy_prefix = None
    context_files = manifest.get("context_files", [])
    if not isinstance(context_files, list):
        raise ValueError("context-manifest.json context_files is not a list")
    mapping: dict[str, tuple[str, str]] = {}
    for item in context_files:
        if not isinstance(item, dict):
            continue
        import_path = item.get("import_path")
        workspace_path = item.get("workspace_path")
        if not isinstance(import_path, str) or not isinstance(workspace_path, str):
            continue
        if not workspace_path.startswith("context/") or not workspace_path.endswith(
            ".yaml"
        ):
            continue
        key = _context_key(import_path, policy_prefix)
        if key is not None:
            mapping.setdefault(
                key, (f"{module.workspace}/{workspace_path}", workspace_path)
            )
    budget = manifest.get("context_budget")
    if budget is None:
        return mapping, policy_prefix
    if not isinstance(budget, dict):
        raise ValueError("context-manifest.json context_budget is not an object")
    withheld = budget.get("withheld", [])
    if not isinstance(withheld, list) or not all(
        isinstance(record, dict) for record in withheld
    ):
        raise ValueError(
            "context-manifest.json context_budget.withheld is not a list of objects"
        )
    withheld_root = PurePosixPath(module.workspace).parent / "withheld-context"
    for record in withheld:
        import_path = record.get("import_path")
        workspace_path = record.get("workspace_path")
        if not isinstance(import_path, str) or not isinstance(workspace_path, str):
            continue
        if not workspace_path.startswith("context/") or not workspace_path.endswith(
            ".yaml"
        ):
            continue
        key = _context_key(import_path, policy_prefix)
        if key is None or key in mapping:
            continue
        relative = PurePosixPath(workspace_path)
        bundle_path = withheld_root / relative
        target = root.joinpath(*bundle_path.parts)
        if (
            any(part in {"", ".", ".."} for part in relative.parts)
            or target.is_symlink()
            or not target.is_file()
        ):
            raise ValueError(
                "bundle lacks the real bytes of a withheld context file "
                f"({workspace_path}); refusing a replay without its provider"
            )
        mapping[key] = (str(bundle_path), workspace_path)
    return mapping, policy_prefix


def _bundle_context_bytes(
    module: BundleModule, candidate: str, rulespec_root: Path | None
) -> tuple[dict[str, tuple[str, bytes]], str | None]:
    """Referenced context modules as ``key -> (fixture path, bytes)``.

    The workspace context comes first. ``rulespec_root`` (a RuleSpec checkout
    at the bundle's ``rulespec_ref``, laid out as ``<prefix>/<path>.yaml``)
    fills only keys that the workspace context lacks.
    """

    mapping, policy_prefix = _bundle_context_map(module)
    found: dict[str, tuple[str, bytes]] = {}
    for key in referenced_context_keys(candidate, policy_prefix):
        entry = mapping.get(key)
        if entry is not None:
            bundle_path, fixture_path = entry
            found[key] = (
                fixture_path,
                _read_inside(module.bundle_root, bundle_path),
            )
            continue
        if rulespec_root is None:
            continue
        prefix, _, path = key.partition(":")
        provider = rulespec_root / prefix / f"{path}.yaml"
        if not provider.exists() and not provider.is_symlink():
            continue
        # Raises on symlinks or non-files instead of silently skipping them.
        data = _read_inside(rulespec_root, f"{prefix}/{path}.yaml")
        found[key] = (f"providers/{prefix}/{path}.yaml", data)
    return found, policy_prefix


def bundle_case(
    module: BundleModule, *, rulespec_root: Path | None = None
) -> ReplayCase:
    """Build a replay case straight from an extracted bundle."""

    root = module.bundle_root
    candidate = _rulespec_text(
        _read_inside(root, f"{module.candidate_dir}/{module.module_path}")
    )
    tests_path = (
        f"{module.candidate_dir}/{module.module_path[: -len('.yaml')]}.test.yaml"
    )
    tests = (
        _rulespec_text(_read_inside(root, tests_path))
        if (root / tests_path).is_file()
        else None
    )
    source = _read_inside(root, f"{module.workspace}/source.txt").decode()
    source_metadata = (
        _json_object(
            _read_inside(root, f"{module.workspace}/source-metadata.json"),
            "source-metadata.json",
        )
        if (root / module.workspace / "source-metadata.json").is_file()
        else None
    )
    context, policy_prefix = _bundle_context_bytes(module, candidate, rulespec_root)
    return ReplayCase(
        case_id=f"{module.run_id}:{module.lane}:{module.module_path}",
        run_id=module.run_id,
        citation=module.citation,
        module_path=module.module_path,
        candidate=candidate,
        tests=tests,
        source=source,
        source_metadata=source_metadata,
        policy_prefix=policy_prefix,
        context={key: data.decode() for key, (_p, data) in context.items()},
    )


def bundle_paths(directory: Path) -> list[Path]:
    paths = []
    for child in sorted(directory.iterdir()):
        # A symlinked ``x`` is kept so that discovery reports it as a load error.
        if child.is_symlink() or not child.is_dir():
            continue
        if (child / "x" / "metadata.json").is_file() or (
            child / "metadata.json"
        ).is_file():
            paths.append(child)
    return paths


BUNDLE_ERRORS = (OSError, ValueError, UnicodeDecodeError, TypeError, AttributeError)


def load_bundle_cases(
    directory: Path, *, latest_per_citation: bool = False
) -> tuple[list[ReplayCase], list[dict[str, Any]]]:
    modules: list[BundleModule] = []
    errors: list[dict[str, Any]] = []
    for path in bundle_paths(directory):
        try:
            modules.extend(discover_bundle_modules(path))
        except BUNDLE_ERRORS as exc:
            errors.append(
                {"bundle": path.name, "error": f"{type(exc).__name__}: {exc}"}
            )
    if latest_per_citation:
        latest: dict[str, str] = {}
        for module in modules:
            if int(module.run_id) > int(latest.get(module.citation, "0")):
                latest[module.citation] = module.run_id
        modules = [m for m in modules if latest[m.citation] == m.run_id]
    cases = []
    for module in modules:
        try:
            cases.append(bundle_case(module))
        except BUNDLE_ERRORS as exc:
            errors.append(
                {
                    "bundle": module.run_id,
                    "module": module.module_path,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
    return cases, errors


def extract_fixture(
    module: BundleModule,
    fixture_root: Path,
    *,
    name: str | None = None,
    rulespec_root: Path | None = None,
) -> Path:
    """Copy one bundle module into a self-authenticating committed fixture."""

    root = module.bundle_root
    target = fixture_root / (name or module.run_id)
    if target.exists():
        raise FileExistsError(f"fixture already exists: {target}")
    candidate_bytes = _read_inside(root, f"{module.candidate_dir}/{module.module_path}")
    candidate = _rulespec_text(candidate_bytes)
    files: dict[str, bytes] = {
        "candidate.yaml": candidate_bytes,
        "source.txt": _read_inside(root, f"{module.workspace}/source.txt"),
        "issues.json": _read_inside(root, f"{module.candidate_dir}/issues.json"),
    }
    tests_path = (
        f"{module.candidate_dir}/{module.module_path[: -len('.yaml')]}.test.yaml"
    )
    if (root / tests_path).is_file():
        files["candidate.test.yaml"] = _read_inside(root, tests_path)
    if (root / module.workspace / "source-metadata.json").is_file():
        files["source-metadata.json"] = _read_inside(
            root, f"{module.workspace}/source-metadata.json"
        )
    context, policy_prefix = _bundle_context_bytes(module, candidate, rulespec_root)
    context_imports: dict[str, str] = {}
    context_origins: dict[str, str] = {}
    for key, (relative, data) in sorted(context.items()):
        files[relative] = data
        context_imports[key] = relative
        context_origins[key] = (
            ORIGIN_RULESPEC_REF
            if relative.startswith("providers/")
            else CONTEXT_WORKSPACE
        )
    inventory = {
        item["path"]: item["sha256"]
        for item in module.metadata.get("files", [])
        if isinstance(item, dict) and isinstance(item.get("path"), str)
    }
    candidate_inventory_sha = inventory.get(
        f"{module.lane}/final-rejected-candidate/{module.module_path}"
    )
    recorded_issues = [
        issue for issue in module.recorded.get("issues", []) if isinstance(issue, str)
    ]
    module_issues = [
        issue for issue in recorded_issues if issue.startswith(f"{module.module_path}:")
    ] or recorded_issues
    source_metadata = (
        _json_object(files["source-metadata.json"], "source-metadata.json")
        if "source-metadata.json" in files
        else {}
    )
    attestation = source_metadata.get("source_attestation")
    resolved_text_sha = (
        attestation.get("resolved_text_sha256")
        if isinstance(attestation, dict)
        else None
    )
    tests_sha = (
        _sha256(files["candidate.test.yaml"])
        if "candidate.test.yaml" in files
        else None
    )
    provenance = {
        "schema": FIXTURE_SCHEMA,
        "run_id": module.run_id,
        "run_url": RUN_URL.format(run_id=module.run_id),
        "bundle_citation": module.bundle_citation,
        "citation": module.citation,
        "lane": module.lane,
        "runner": module.runner,
        "module_path": module.module_path,
        "policy_prefix": policy_prefix,
        "encoder_commit": module.metadata.get("encoder_commit"),
        "encoder_version": module.recorded.get("encoder_version"),
        "attempt_count": module.recorded.get("attempt_count"),
        "corpus_ref": module.metadata.get("corpus_ref"),
        "rulespec_ref": module.metadata.get("rulespec_ref"),
        "failed_steps": module.metadata.get("failed_steps"),
        "candidate_matches_bundle_inventory": (
            candidate_inventory_sha == _sha256(candidate_bytes)
            if candidate_inventory_sha
            else None
        ),
        "candidate_matches_recorded_issues": (
            module.recorded.get("path") == module.module_path
            and module.recorded.get("rulespec_sha256") == _sha256(candidate_bytes)
            and module.recorded.get("tests_sha256") == tests_sha
        ),
        "source_matches_attestation": (
            resolved_text_sha == _sha256(files["source.txt"])
            if resolved_text_sha
            else None
        ),
        "recorded_rules": rule_counts(module_issues, classify=recorded_issue_rule),
        "context_imports": context_imports,
        "context_origins": context_origins,
        # Git blob ids let a reviewer check provider bytes against rulespec_ref
        # (``gh api .../contents/<path>?ref=<rulespec_ref>`` returns ``sha``).
        "provider_git_blob_sha1": {
            relative: _git_blob_sha1(files[relative])
            for key, relative in context_imports.items()
            if context_origins[key] == ORIGIN_RULESPEC_REF
        },
        "files": {path: _sha256(data) for path, data in sorted(files.items())},
    }
    for relative, data in files.items():
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
    (target / FIXTURE_FILE).write_text(json.dumps(provenance, indent=2) + "\n")
    return target


# --------------------------------------------------------------------------
# Reports and split-aware comparison
# --------------------------------------------------------------------------


def _replay_worker(item: tuple[ReplayCase, bool]) -> dict[str, Any]:
    case, use_context = item
    started = time.perf_counter()
    result = replay_case(case, use_context=use_context)
    result["seconds"] = round(time.perf_counter() - started, 3)
    return result


def replay_cases(
    cases: Sequence[ReplayCase], *, use_context: bool = True, jobs: int = 1
) -> list[dict[str, Any]]:
    """Replay every case, in order; ``jobs`` > 1 uses worker processes."""

    items = [(case, use_context) for case in cases]
    if jobs <= 1 or len(items) <= 1:
        return [_replay_worker(item) for item in items]
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=min(jobs, len(items))) as pool:
        return list(pool.map(_replay_worker, items))


def _slice_summary(results: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    return {
        "cases": len(results),
        "clean": sum(1 for r in results if not r["issues"] and not r["error"]),
        "refused": sum(1 for r in results if r["issues"] and not r["error"]),
        "errors": sum(1 for r in results if r["error"]),
        "issues": sum(len(r["issues"]) for r in results),
    }


def build_report(
    cases: Sequence[ReplayCase],
    *,
    use_context: bool = True,
    errors: Sequence[Mapping[str, Any]] = (),
    jobs: int = 1,
) -> dict[str, Any]:
    from axiom_encode import __version__

    started = time.perf_counter()
    results = replay_cases(cases, use_context=use_context, jobs=jobs)
    rule_totals: collections.Counter[str] = collections.Counter()
    cases_with_rule: collections.Counter[str] = collections.Counter()
    expected_classes: collections.Counter[str] = collections.Counter()
    for result in results:
        rule_totals.update(result["rules"])
        cases_with_rule.update(result["rules"].keys())
        expected_classes[result.get("expected_class") or UNLABELED] += 1
    summary = {
        "cases": len(results),
        "clean": sum(1 for r in results if not r["issues"] and not r["error"]),
        "errors": sum(1 for r in results if r["error"]) + len(errors),
        "issues": sum(len(r["issues"]) for r in results),
        "advisory": sum(len(r.get("advisory") or ()) for r in results),
        "clean_with_advisory": sum(
            1
            for r in results
            if not r["issues"] and not r["error"] and r.get("advisory")
        ),
        "imports_resolved": sum(r["imports_resolved"] for r in results),
        "imports_unresolved": sum(len(r["imports_unresolved"]) for r in results),
        "deferral_providers_unresolved": sum(
            len(r["deferral_providers_unresolved"]) for r in results
        ),
        "rules": dict(sorted(rule_totals.items())),
        "cases_with_rule": dict(sorted(cases_with_rule.items())),
        "expected_classes": dict(sorted(expected_classes.items())),
        "splits": {
            split: _slice_summary([r for r in results if r.get("split") == split])
            for split in SPLITS
        },
        "controls": _slice_summary([r for r in results if r.get("control")]),
    }
    return {
        "schema": REPORT_SCHEMA,
        "encoder_version": __version__,
        "context": CONTEXT_WORKSPACE if use_context else CONTEXT_NONE,
        "seconds": round(time.perf_counter() - started, 1),
        "summary": summary,
        "cases": results,
        "load_errors": list(errors),
    }


def format_summary(report: Mapping[str, Any]) -> str:
    summary = report["summary"]
    lines = [
        f"replayed {summary['cases']} modules (context: {report['context']}): "
        f"{summary['clean']} clean, {summary['issues']} issues, "
        f"{summary['errors']} errors",
        f"imports resolved {summary['imports_resolved']}, unresolved "
        f"{summary['imports_unresolved']}; deferral providers unresolved "
        f"{summary['deferral_providers_unresolved']}",
    ]
    if summary.get("advisory"):
        lines.append(
            f"advisory findings (not refusing): {summary['advisory']}; clean "
            f"modules that carry one: {summary.get('clean_with_advisory', 0)}"
        )
    for name, part in [
        *((split, summary.get("splits", {}).get(split)) for split in SPLITS),
        ("controls", summary.get("controls")),
    ]:
        if part and part["cases"]:
            lines.append(
                f"{name}: {part['cases']} modules, {part['clean']} clean, "
                f"{part['issues']} issues, {part['errors']} errors"
            )
    lines.append(f"  {'rule':48} {'issues':>7} {'modules':>8}")
    for rule, count in sorted(summary["rules"].items(), key=lambda kv: (-kv[1], kv[0])):
        lines.append(f"  {rule:48} {count:7} {summary['cases_with_rule'][rule]:8}")
    expected_classes = summary.get("expected_classes") or {}
    if set(expected_classes) - {UNLABELED}:
        lines.append(f"  {'expected class (hand label)':48} {'modules':>7}")
        for name, count in sorted(
            expected_classes.items(), key=lambda kv: (-kv[1], kv[0])
        ):
            lines.append(f"  {name:48} {count:7}")
    return "\n".join(lines)


def load_split_map(path: Path) -> dict[str, str]:
    """Read a case-id to split map.

    Accepts a JSON object ``{"<case_id>": "visible" | "held_out"}`` (also
    under a ``"cases"`` key) or a JSON-lines manifest whose rows carry
    ``case_id`` and ``split``.
    """

    text = path.read_text()
    mapping: dict[str, Any]
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        payload = None
    if isinstance(payload, dict):
        cases = payload.get("cases", payload)
        if not isinstance(cases, dict):
            raise ValueError(f"{path}: 'cases' is not an object")
        mapping = dict(cases)
    else:
        mapping = {}
        for number, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{number}: not an object")
            if "case_id" in row and "split" in row:
                mapping[str(row["case_id"])] = row["split"]
    bad = sorted(k for k, v in mapping.items() if v not in SPLITS)
    if bad:
        raise ValueError(f"{path}: split must be one of {list(SPLITS)}: {bad}")
    return {str(k): v for k, v in mapping.items()}


def _case_split(
    case_id: str, *rows: Mapping[str, Any] | None, split_of: Mapping[str, str]
) -> str:
    if case_id in split_of:
        return split_of[case_id]
    for row in rows:
        if row and row.get("split") in SPLITS:
            return row["split"]
    return VISIBLE


def compare_reports(
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    *,
    split_of: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Issue-level difference between two replay reports of the same cases.

    A case that errors on either side is listed under ``errored`` and left out
    of every count, so a crash never reads as removed issues. Each case falls
    in the split that ``split_of`` names, else the one its report row names,
    else ``visible``; ``splits`` holds the same counts per split.
    """

    split_of = split_of or {}
    before_cases = {r["id"]: r for r in before["cases"]}
    after_cases = {r["id"]: r for r in after["cases"]}
    shared = sorted(before_cases.keys() & after_cases.keys())
    split = {
        case_id: _case_split(
            case_id,
            after_cases.get(case_id),
            before_cases.get(case_id),
            split_of=split_of,
        )
        for case_id in before_cases.keys() | after_cases.keys()
    }
    errored = [
        {
            "id": case_id,
            "split": split[case_id],
            "before": before_cases[case_id]["error"],
            "after": after_cases[case_id]["error"],
        }
        for case_id in shared
        if before_cases[case_id]["error"] or after_cases[case_id]["error"]
    ]
    compared = [
        case_id
        for case_id in shared
        if not before_cases[case_id]["error"] and not after_cases[case_id]["error"]
    ]
    rows = []
    for case_id in compared:
        old = collections.Counter(before_cases[case_id]["issues"])
        new = collections.Counter(after_cases[case_id]["issues"])
        gone, came = old - new, new - old
        rows.append(
            {
                "id": case_id,
                "split": split[case_id],
                "citation": after_cases[case_id]["citation"],
                "control": bool(after_cases[case_id].get("control")),
                "before": sum(old.values()),
                "after": sum(new.values()),
                "removed": sorted(gone.elements()),
                "added": sorted(came.elements()),
                "newly_clean": bool(old) and not new,
                "newly_failing": bool(new) and not old,
            }
        )

    def totals(selected: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        removed = collections.Counter(
            issue_rule(issue) for row in selected for issue in row["removed"]
        )
        added = collections.Counter(
            issue_rule(issue) for row in selected for issue in row["added"]
        )
        return {
            "compared": len(selected),
            "issues_before": sum(row["before"] for row in selected),
            "issues_after": sum(row["after"] for row in selected),
            "clean_before": sum(1 for row in selected if not row["before"]),
            "clean_after": sum(1 for row in selected if not row["after"]),
            "removed_by_rule": dict(removed.most_common()),
            "added_by_rule": dict(added.most_common()),
            "newly_clean": [row["id"] for row in selected if row["newly_clean"]],
            "newly_failing": [row["id"] for row in selected if row["newly_failing"]],
        }

    diff = totals(rows)
    diff.update(
        errored=errored,
        only_before=sorted(before_cases.keys() - after_cases.keys()),
        only_after=sorted(after_cases.keys() - before_cases.keys()),
        changed=[
            {
                key: row[key]
                for key in row
                if key not in ("newly_clean", "newly_failing")
            }
            for row in rows
            if row["removed"] or row["added"]
        ],
        splits={
            name: totals([row for row in rows if row["split"] == name])
            for name in SPLITS
        },
    )
    return diff


def format_comparison(diff: Mapping[str, Any], *, show_held_out: bool = False) -> str:
    """Text form of ``compare_reports``.

    Held-out cases appear only in the per-split totals unless
    ``show_held_out``: fix authors must not tune to them case by case.
    """

    lines = [
        f"compared modules: {diff['compared']}",
        f"issues: {diff['issues_before']} -> {diff['issues_after']}; "
        f"clean modules: {diff['clean_before']} -> {diff['clean_after']}",
        f"removed issues by rule: {diff['removed_by_rule']}",
        f"added issues by rule:   {diff['added_by_rule']}",
        f"newly clean: {len(diff['newly_clean'])}  newly failing: "
        f"{len(diff['newly_failing'])}",
    ]
    for name in SPLITS:
        part = diff["splits"][name]
        if part["compared"]:
            lines.append(
                f"{name}: {part['compared']} modules, issues "
                f"{part['issues_before']} -> {part['issues_after']}, clean "
                f"{part['clean_before']} -> {part['clean_after']}, newly clean "
                f"{len(part['newly_clean'])}, newly failing "
                f"{len(part['newly_failing'])}"
            )

    def shown(item: Mapping[str, Any]) -> bool:
        return show_held_out or item.get("split") != HELD_OUT

    if diff["errored"]:
        lines.append(f"ERRORED (not compared): {len(diff['errored'])}")
        lines.extend(
            f"  {item['id']}: before={item['before']!r} after={item['after']!r}"
            for item in diff["errored"]
            if shown(item)
        )
    if diff["only_before"] or diff["only_after"]:
        lines.append(
            f"not compared: {len(diff['only_before'])} only before, "
            f"{len(diff['only_after'])} only after"
        )
    hidden = 0
    for change in diff["changed"]:
        if not shown(change):
            hidden += 1
            continue
        lines.append(
            f"  {change['id']} ({change['citation']}): "
            f"{change['before']} -> {change['after']}"
        )
    if hidden:
        lines.append(f"  ({hidden} changed held-out modules not listed)")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# The snapshot: expected findings per fixture, and the CI gate
# --------------------------------------------------------------------------


def snapshot_from_report(
    report: Mapping[str, Any], allowed_regressions: Mapping[str, str] | None = None
) -> dict[str, Any]:
    """The committed snapshot: every fixture's exact findings.

    A replay error or a load error is never pinned; it fails the gate. A
    fixture with advisory findings pins them under ``advisory_findings``; the
    key (and the ``advisory`` total) is absent when there is none.
    """

    if report["context"] != CONTEXT_WORKSPACE:
        raise ValueError("the snapshot pins the replay with workspace context")
    broken = [r["id"] for r in report["cases"] if r["error"]]
    if broken or report.get("load_errors"):
        raise ValueError(
            f"replay errors are never pinned: {broken + list(report.get('load_errors') or [])}"
        )
    if any(r.get("split", VISIBLE) != VISIBLE for r in report["cases"]):
        raise ValueError("the committed snapshot pins visible fixtures only")
    advisory_total = sum(len(r.get("advisory") or ()) for r in report["cases"])
    return {
        "schema": SNAPSHOT_SCHEMA,
        "context": report["context"],
        "totals": {
            "cases": report["summary"]["cases"],
            "clean": report["summary"]["clean"],
            "issues": report["summary"]["issues"],
            "rules": report["summary"]["rules"],
            **({"advisory": advisory_total} if advisory_total else {}),
        },
        "allowed_regressions": dict(sorted((allowed_regressions or {}).items())),
        "cases": {
            result["id"]: {
                "citation": result["citation"],
                "control": bool(result.get("control")),
                "issues": len(result["issues"]),
                "rules": result["rules"],
                "error": None,
                "findings": sorted(result["issues"]),
                **(
                    {"advisory_findings": sorted(result["advisory"])}
                    if result.get("advisory")
                    else {}
                ),
            }
            for result in sorted(report["cases"], key=lambda r: r["id"])
        },
    }


def _check_snapshot(snapshot: Any, label: str) -> Mapping[str, Any]:
    if (
        not isinstance(snapshot, dict)
        or snapshot.get("schema") not in SNAPSHOT_SCHEMAS_READ
        or not isinstance(snapshot.get("cases"), dict)
    ):
        raise ValueError(f"{label} is not a US replay snapshot")
    return snapshot


def snapshot_drift(
    snapshot: Mapping[str, Any], report: Mapping[str, Any], *, limit: int = 20
) -> list[str]:
    """Every way a replay differs from the committed snapshot's findings.

    Any line here means the fixtures' findings changed without the snapshot
    being rewritten. At most ``limit`` findings are printed per direction
    and case.
    """

    snapshot = _check_snapshot(snapshot, "the committed snapshot")
    if snapshot.get("schema") != SNAPSHOT_SCHEMA:
        return [f"the committed snapshot is {snapshot.get('schema')}; rewrite it"]
    lines: list[str] = []
    pinned = snapshot["cases"]
    current = {r["id"]: r for r in report["cases"]}
    for case_id in sorted(pinned.keys() | current.keys()):
        if case_id not in current:
            lines.append(f"{case_id}: pinned fixture is missing from the replay")
            continue
        if case_id not in pinned:
            lines.append(f"{case_id}: fixture is not pinned in the snapshot")
            continue
        result = current[case_id]
        if result["error"]:
            lines.append(f"{case_id}: replay error {result['error']!r}")
            continue
        for label, old, new in (
            (
                "",
                collections.Counter(pinned[case_id].get("findings", [])),
                collections.Counter(result["issues"]),
            ),
            (
                " advisory",
                collections.Counter(pinned[case_id].get("advisory_findings", [])),
                collections.Counter(result.get("advisory") or ()),
            ),
        ):
            for sign, items in (("-", old - new), ("+", new - old)):
                elements = sorted(items.elements())
                for finding in elements[:limit]:
                    lines.append(f"{case_id}{label} {sign} {finding}")
                if len(elements) > limit:
                    lines.append(
                        f"{case_id}{label} {sign} ... {len(elements) - limit} more"
                    )
        if bool(pinned[case_id].get("control")) != bool(result.get("control")):
            lines.append(f"{case_id}: control flag changed")
    return lines


def _guard_failures(
    base: Mapping[str, Any] | None, report: Mapping[str, Any]
) -> dict[str, str]:
    """Guarded fixtures that this change refuses or removes, by case id.

    A guarded fixture is one that the base snapshot pins with no finding and
    no error, or a control that the base snapshot does not pin. A fixture
    that is clean only because its findings are advisory is not guarded: the
    replay did not accept it without a warning, so a later change may refuse
    it again (the snapshot rewrite still shows that change).
    """

    base_cases = (
        _check_snapshot(base, "the base snapshot")["cases"] if base is not None else {}
    )
    current = {r["id"]: r for r in report["cases"]}
    guarded = {
        case_id
        for case_id, row in base_cases.items()
        if not row.get("issues")
        and not row.get("findings")
        and not row.get("advisory_findings")
        and not row.get("error")
    }
    guarded |= {
        case_id
        for case_id, row in current.items()
        if row.get("control") and case_id not in base_cases
    }
    failures: dict[str, str] = {}
    for case_id in sorted(guarded):
        row = current.get(case_id)
        if row is None:
            failures[case_id] = f"{case_id}: clean fixture was removed"
        elif row["error"]:
            failures[case_id] = f"{case_id}: clean fixture now errors: {row['error']}"
        elif row["issues"]:
            kind = "control" if row.get("control") else "clean fixture"
            failures[case_id] = (
                f"{case_id} ({row['citation']}): {kind} is now refused with "
                f"{len(row['issues'])} findings, e.g. {sorted(row['issues'])[0][:200]}"
            )
    return failures


def guard_violations(
    base: Mapping[str, Any] | None,
    report: Mapping[str, Any],
    allowed: Mapping[str, str] | None = None,
) -> list[str]:
    """Clean or control fixtures that this change refuses or removes.

    The change may refuse or remove a guarded fixture (see
    ``_guard_failures``) only when ``allowed`` (the change's own
    ``allowed_regressions``) gives a non-blank reason for that fixture.
    """

    allowed = {k: v for k, v in (allowed or {}).items() if str(v).strip()}
    return [
        message
        for case_id, message in _guard_failures(base, report).items()
        if case_id not in allowed
    ]


def unneeded_allowances(
    base: Mapping[str, Any] | None,
    report: Mapping[str, Any],
    allowed: Mapping[str, str] | None,
) -> list[str]:
    """``allowed_regressions`` entries that excuse no guard failure.

    A stale reason would silently excuse a later regression of that fixture,
    so the snapshot may carry only the reasons this change needs.
    """

    return sorted(set(allowed or {}) - set(_guard_failures(base, report)))


def read_snapshot_at(ref: str, *, repo: Path = REPO_ROOT) -> dict[str, Any] | None:
    """The committed snapshot at a git ref, or None when that ref has none.

    A ref that git cannot resolve raises, so the gate fails closed.
    """

    import subprocess

    resolved = subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "rev-parse",
            "--verify",
            "--quiet",
            f"{ref}^{{commit}}",
        ],
        capture_output=True,
        text=True,
    )
    if resolved.returncode != 0:
        raise ValueError(f"git cannot resolve the base ref {ref!r}")
    commit = resolved.stdout.strip()
    listed = subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "ls-tree",
            "--name-only",
            commit,
            "--",
            SNAPSHOT_REPO_PATH,
        ],
        capture_output=True,
        text=True,
    )
    if listed.returncode != 0:
        raise ValueError(f"git cannot list {SNAPSHOT_REPO_PATH} at {ref!r}")
    if listed.stdout.strip() != SNAPSHOT_REPO_PATH:
        return None
    shown = subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "show",
            f"{resolved.stdout.strip()}:{SNAPSHOT_REPO_PATH}",
        ],
        capture_output=True,
        text=True,
    )
    if shown.returncode != 0:
        raise ValueError(f"git cannot read {SNAPSHOT_REPO_PATH} at {ref!r}")
    return json.loads(shown.stdout)


def changed_paths(base: str, *, repo: Path = REPO_ROOT) -> list[str]:
    import subprocess

    diff = subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "diff",
            "-z",
            "--no-renames",
            "--name-only",
            base,
            "HEAD",
        ],
        capture_output=True,
        check=True,
    )
    return [name for name in diff.stdout.decode().split("\0") if name]


def analyzer_module_paths(*, repo: Path = REPO_ROOT) -> list[str]:
    """Repository paths of every ``axiom_encode`` module the replay loads.

    A change to any of them can change findings, so it triggers the replay
    even outside ``REPLAY_TRIGGER_PATHS``.
    """

    import axiom_encode.harness.source_completeness  # noqa: F401
    import axiom_encode.harness.validator_pipeline  # noqa: F401

    root = repo.resolve()
    paths = set()
    for name, module in list(sys.modules.items()):
        if name != "axiom_encode" and not name.startswith("axiom_encode."):
            continue
        filename = getattr(module, "__file__", None)
        if not filename:
            continue
        try:
            paths.add(Path(filename).resolve().relative_to(root).as_posix())
        except ValueError:
            continue
    return sorted(paths)


def replay_is_needed(paths: Iterable[str], extra: Iterable[str] = ()) -> bool:
    extra = set(extra)
    return any(
        path in extra
        or any(
            path.startswith(trigger) if trigger.endswith("/") else path == trigger
            for trigger in REPLAY_TRIGGER_PATHS
        )
        for path in paths
    )


def _parse_allowed(items: Sequence[str]) -> dict[str, str]:
    allowed: dict[str, str] = {}
    for item in items:
        case_id, sep, reason = item.partition("=")
        if not sep or not case_id.strip() or not reason.strip():
            raise ValueError(f"--allow-regression needs ID=REASON, got {item!r}")
        allowed[case_id.strip()] = reason.strip()
    return allowed


def _snapshot_as_report(snapshot: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "cases": [
            {
                "id": case_id,
                "citation": row.get("citation"),
                "control": bool(row.get("control")),
                "issues": list(row.get("findings", [])),
                "error": row.get("error"),
            }
            for case_id, row in snapshot["cases"].items()
        ]
    }


def gate_markdown(
    report: Mapping[str, Any],
    base: Mapping[str, Any] | None,
    failures: Mapping[str, Sequence[str]],
) -> str:
    """Step summary of one gate run: verdict, totals and changed fixtures."""

    summary = report["summary"]
    failed = [name for name, lines in failures.items() if lines]
    lines = [
        "## Replay benchmark",
        "",
        f"**{'FAILED: ' + ', '.join(failed) if failed else 'passed'}**",
        "",
        f"{summary['cases']} fixtures, {summary['clean']} clean, "
        f"{summary['issues']} findings, {summary['errors']} errors, "
        f"{report.get('seconds', '?')} s.",
        "",
    ]
    for name, items in failures.items():
        if items:
            lines += [f"### {name}", "", "```"]
            lines += [item[:400] for item in items[:60]]
            if len(items) > 60:
                lines.append(f"... {len(items) - 60} more")
            lines += ["```", ""]
    if base is not None and base.get("schema") == SNAPSHOT_SCHEMA:
        diff = compare_reports(_snapshot_as_report(base), report)
        lines += [
            "### Against the base branch's snapshot",
            "",
            f"Findings {diff['issues_before']} -> {diff['issues_after']}; clean "
            f"fixtures {diff['clean_before']} -> {diff['clean_after']}.",
            "",
        ]
        if diff["changed"]:
            lines += [
                "| fixture | citation | before | after | removed | added |",
                "|---|---|---:|---:|---:|---:|",
            ]
            lines += [
                f"| `{c['id']}` | `{c['citation']}` | {c['before']} | {c['after']} "
                f"| {len(c['removed'])} | {len(c['added'])} |"
                for c in diff["changed"]
            ]
            lines.append("")
    return "\n".join(lines) + "\n"


def run_gate(
    fixtures: Path,
    *,
    base_snapshot: Mapping[str, Any] | None,
    jobs: int = 1,
) -> tuple[dict[str, Any], dict[str, list[str]]]:
    """Replay the committed fixtures and collect every gate failure."""

    snapshot_path = fixtures / SNAPSHOT_FILE
    failures: dict[str, list[str]] = {
        "replay errors": [],
        "clean or control fixtures refused": [],
        "findings differ from the committed snapshot": [],
    }
    try:
        cases = load_fixtures(fixtures)
    except (*BUNDLE_ERRORS, KeyError) as exc:
        failures["replay errors"].append(f"fixture load error: {exc}")
        cases = []
    report = build_report(cases, jobs=jobs)
    failures["replay errors"] += [
        f"{r['id']}: {r['error']}" for r in report["cases"] if r["error"]
    ]
    failures["replay errors"] += [
        f"{r['id']}: unresolved import or deferral provider "
        f"{r['imports_unresolved'] + r['deferral_providers_unresolved']}"
        for r in report["cases"]
        if r["imports_unresolved"] or r["deferral_providers_unresolved"]
    ]
    failures["replay errors"] += [
        f"{r['id']}: committed fixtures must be visible, not {r['split']}"
        for r in report["cases"]
        if r.get("split", VISIBLE) != VISIBLE
    ]
    snapshot: Mapping[str, Any] | None = None
    if snapshot_path.is_file():
        snapshot = json.loads(snapshot_path.read_text())
        failures["findings differ from the committed snapshot"] = snapshot_drift(
            snapshot, report
        )
    else:
        failures["findings differ from the committed snapshot"] = [
            f"no snapshot at {snapshot_path}"
        ]
    if (
        snapshot is not None
        and not failures["findings differ from the committed snapshot"]
    ):
        try:
            expected = snapshot_from_report(
                report, snapshot.get("allowed_regressions") or {}
            )
        except ValueError:
            expected = None
        if expected is not None and expected != snapshot:
            failures["findings differ from the committed snapshot"].append(
                "snapshot.json is not what the snapshot command writes for this "
                "replay (a hand edit?); rewrite it"
            )
    # Only the reasons this change adds count: a reason the base already
    # carries (a regression accepted earlier) neither excuses a new failure
    # nor counts as stale; the next snapshot rewrite drops it.
    inherited = (base_snapshot or {}).get("allowed_regressions") or {}
    allowed = {
        case_id: reason
        for case_id, reason in (
            (snapshot or {}).get("allowed_regressions") or {}
        ).items()
        if inherited.get(case_id) != reason
    }
    failures["clean or control fixtures refused"] = guard_violations(
        base_snapshot, report, allowed
    )
    if base_snapshot is not None:
        failures["clean or control fixtures refused"] += [
            f"allowed_regressions names {case_id}, which does not regress against "
            "the base; drop it (rewrite the snapshot without that reason)"
            for case_id in unneeded_allowances(base_snapshot, report, allowed)
        ]
    return report, failures


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def _write_json(path: str | None, payload: Mapping[str, Any]) -> None:
    if path:
        Path(path).write_text(json.dumps(payload, indent=1) + "\n")


def _jobs(value: str) -> int:
    import os

    try:
        jobs = (os.cpu_count() or 1) if value == "auto" else int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("--jobs takes a number or 'auto'") from None
    if jobs < 1:
        raise argparse.ArgumentTypeError("--jobs must be at least 1")
    return jobs


def _cmd_replay(args: argparse.Namespace) -> int:
    if args.bundles:
        cases, errors = load_bundle_cases(
            Path(args.bundles), latest_per_citation=args.latest_per_citation
        )
    else:
        cases, errors = load_fixtures(Path(args.fixtures)), []
    report = build_report(
        cases, use_context=not args.no_context, errors=errors, jobs=args.jobs
    )
    _write_json(args.out, report)
    print(format_summary(report))
    print(f"{report['seconds']} s")
    for error in errors:
        print(f"  load error: {error}", file=sys.stderr)
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    before = json.loads(Path(args.before).read_text())
    after = json.loads(Path(args.after).read_text())
    split_of = load_split_map(Path(args.split)) if args.split else None
    diff = compare_reports(before, after, split_of=split_of)
    if args.json:
        if not args.show_held_out:
            diff = hide_held_out(diff, split_of or {}, before, after)
        print(json.dumps(diff, indent=1))
    else:
        print(format_comparison(diff, show_held_out=args.show_held_out))
    return 0


def hide_held_out(
    diff: Mapping[str, Any],
    split_of: Mapping[str, str],
    before: Mapping[str, Any],
    after: Mapping[str, Any],
) -> dict[str, Any]:
    """``diff`` with every held-out case id replaced by a count."""

    before_rows = {r["id"]: r for r in before["cases"]}
    after_rows = {r["id"]: r for r in after["cases"]}
    held_out = {
        case_id
        for case_id in before_rows.keys() | after_rows.keys()
        if _case_split(
            case_id,
            after_rows.get(case_id),
            before_rows.get(case_id),
            split_of=split_of,
        )
        == HELD_OUT
    }

    def visible(ids: Sequence[str]) -> list[str]:
        return [case_id for case_id in ids if case_id not in held_out]

    out = dict(diff)
    out["changed"] = [c for c in diff["changed"] if c["id"] not in held_out]
    out["errored"] = [e for e in diff["errored"] if e["id"] not in held_out]
    for key in ("newly_clean", "newly_failing", "only_before", "only_after"):
        out[key] = visible(diff[key])
        out[f"{key}_held_out"] = len(diff[key]) - len(out[key])
    splits = dict(diff["splits"])
    part = dict(splits[HELD_OUT])
    for key in ("newly_clean", "newly_failing"):
        part[key] = len(part[key])
    splits[HELD_OUT] = part
    out["splits"] = splits
    return out


def _base_snapshot(ref: str | None, fallback: Path) -> dict[str, Any] | None:
    if ref:
        return read_snapshot_at(ref)
    return json.loads(fallback.read_text()) if fallback.is_file() else None


def _cmd_snapshot(args: argparse.Namespace) -> int:
    root = Path(args.fixtures)
    snapshot_path = root / SNAPSHOT_FILE
    try:
        allowed = _parse_allowed(args.allow_regression)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1
    report = build_report(load_fixtures(root), jobs=args.jobs)
    committed = (
        json.loads(snapshot_path.read_text()) if snapshot_path.is_file() else None
    )
    if args.check:
        if committed is None:
            print(f"no snapshot at {snapshot_path}", file=sys.stderr)
            return 1
        drift = snapshot_drift(committed, report)
        for line in drift:
            print(line)
        return 1 if drift else 0
    errors = [f"{r['id']}: {r['error']}" for r in report["cases"] if r["error"]]
    errors += [
        f"{r['id']}: unresolved import or deferral provider "
        f"{r['imports_unresolved'] + r['deferral_providers_unresolved']}"
        for r in report["cases"]
        if r["imports_unresolved"] or r["deferral_providers_unresolved"]
    ]
    if errors:
        print("replay errors are never pinned:", *errors, sep="\n  ", file=sys.stderr)
        return 1
    try:
        base = _base_snapshot(args.base_ref, snapshot_path)
    except ValueError as exc:
        print(f"{exc}; pass --base-ref with a ref that exists", file=sys.stderr)
        return 1
    violations = guard_violations(base, report, allowed)
    if violations:
        print(
            "refusing: clean or control fixtures would be refused or removed. "
            "Fix the regression, or rerun with --allow-regression ID=REASON for "
            "each and explain it in the PR body:",
            *violations,
            sep="\n  ",
            file=sys.stderr,
        )
        return 1
    unused = unneeded_allowances(base, report, allowed)
    if unused:
        print(
            f"--allow-regression names fixtures that do not regress: {unused}",
            file=sys.stderr,
        )
        return 1
    if committed is not None:
        for line in snapshot_drift(committed, report, limit=5):
            print(line)
    snapshot_path.write_text(
        json.dumps(snapshot_from_report(report, allowed), indent=1, ensure_ascii=False)
        + "\n"
    )
    print(format_summary(report))
    print(f"wrote {snapshot_path}")
    return 0


def _cmd_ci(args: argparse.Namespace) -> int:
    if args.changed_since:
        paths = changed_paths(args.changed_since)
        if not replay_is_needed(paths, analyzer_module_paths()):
            print(
                "The change touches no replay trigger path and no module the replay loads; the replay "
                "benchmark passes without a replay."
            )
            return 0
    try:
        base = read_snapshot_at(args.base_ref) if args.base_ref else None
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.base_ref and base is None:
        print(
            f"The base {args.base_ref} has no snapshot; the clean-fixture guard is skipped."
        )
    report, failures = run_gate(Path(args.fixtures), base_snapshot=base, jobs=args.jobs)
    _write_json(args.out, report)
    print(format_summary(report))
    print(f"{report['seconds']} s")
    if args.summary:
        with open(args.summary, "a", encoding="utf-8") as handle:
            handle.write(gate_markdown(report, base, failures))
    status = 0
    for name, items in failures.items():
        if not items:
            continue
        status = 1
        print(f"::error::replay benchmark: {name} ({len(items)})")
        for item in items:
            print(f"  {item}")
    if failures["findings differ from the committed snapshot"]:
        print(
            "If the change is intended, rewrite the snapshot with\n"
            "  uv run python scripts/replay_us_failure_bundles.py snapshot "
            "--base-ref origin/main\n"
            "commit tests/fixtures/us_replay_benchmark/snapshot.json, and explain "
            "every changed fixture in the PR body."
        )
    return status


def _cmd_extract(args: argparse.Namespace) -> int:
    modules = discover_bundle_modules(Path(args.bundle))
    if args.module:
        modules = [m for m in modules if m.module_path == args.module]
    if not modules:
        print("no replayable candidate module found", file=sys.stderr)
        return 1
    if len(modules) > 1 and not args.module:
        print(
            "bundle has several candidate modules; pass --module: "
            + ", ".join(m.module_path for m in modules),
            file=sys.stderr,
        )
        return 1
    rulespec_root = Path(args.rulespec_root) if args.rulespec_root else None
    if rulespec_root is not None and (
        rulespec_root.is_symlink() or not rulespec_root.is_dir()
    ):
        print(
            f"--rulespec-root is not a real directory: {rulespec_root}", file=sys.stderr
        )
        return 1
    target = extract_fixture(
        modules[0], Path(args.fixtures), name=args.name, rulespec_root=rulespec_root
    )
    size = sum(p.stat().st_size for p in target.rglob("*") if p.is_file())
    print(f"wrote {target} ({size} bytes)")
    case = load_fixture(target)
    unresolved = import_symbol_contents(case)[1] + resolved_deferral_outputs(case)[1]
    for item in unresolved:
        print(f"WARNING unresolved import or deferral provider: {item}")
    if unresolved:
        print(
            "delete the fixture and rerun extract with --rulespec-root <RuleSpec "
            "checkout at the run's rulespec_ref>",
            file=sys.stderr,
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n", 1)[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    jobs_help = "worker processes (a number or 'auto'; default 1)"

    replay = commands.add_parser("replay", help="replay fixtures or bundles")
    replay.add_argument("--fixtures", default=str(DEFAULT_FIXTURE_ROOT))
    replay.add_argument("--bundles", help="directory of extracted failure bundles")
    replay.add_argument("--latest-per-citation", action="store_true")
    replay.add_argument(
        "--no-context",
        action="store_true",
        help="leave out imports, deferral providers and same-act aliases",
    )
    replay.add_argument("--out", help="write the full JSON report here")
    replay.add_argument("--jobs", type=_jobs, default=1, help=jobs_help)
    replay.set_defaults(func=_cmd_replay)

    compare = commands.add_parser("compare", help="compare two replay reports")
    compare.add_argument("before")
    compare.add_argument("after")
    compare.add_argument("--json", action="store_true")
    compare.add_argument(
        "--split",
        help="case-id to split map (JSON object or JSON-lines manifest rows)",
    )
    compare.add_argument(
        "--show-held-out",
        action="store_true",
        help="also list held-out cases one by one (default: totals only)",
    )
    compare.set_defaults(func=_cmd_compare)

    snapshot = commands.add_parser(
        "snapshot", help="check or rewrite the committed snapshot of findings"
    )
    snapshot.add_argument("--fixtures", default=str(DEFAULT_FIXTURE_ROOT))
    snapshot.add_argument("--check", action="store_true")
    snapshot.add_argument(
        "--base-ref",
        help=(
            "git ref whose snapshot guards clean and control fixtures, e.g. "
            "origin/main (default: the snapshot file before the rewrite)"
        ),
    )
    snapshot.add_argument(
        "--allow-regression",
        action="append",
        default=[],
        metavar="ID=REASON",
        help="record a reason to refuse or remove a clean or control fixture",
    )
    snapshot.add_argument("--jobs", type=_jobs, default=1, help=jobs_help)
    snapshot.set_defaults(func=_cmd_snapshot)

    ci = commands.add_parser("ci", help="the required replay-benchmark CI gate")
    ci.add_argument("--fixtures", default=str(DEFAULT_FIXTURE_ROOT))
    ci.add_argument("--base-ref", help="git ref of the base branch's snapshot")
    ci.add_argument(
        "--changed-since",
        help="pass without a replay when the diff from this ref to HEAD touches no trigger path",
    )
    ci.add_argument("--jobs", type=_jobs, default=1, help=jobs_help)
    ci.add_argument("--out", help="write the full JSON report here")
    ci.add_argument("--summary", help="append a Markdown summary to this file")
    ci.set_defaults(func=_cmd_ci)

    extract = commands.add_parser("extract", help="add a bundle as a fixture")
    extract.add_argument("bundle", help="extracted bundle (<run_id>/x or <run_id>)")
    extract.add_argument("--fixtures", default=str(DEFAULT_FIXTURE_ROOT))
    extract.add_argument("--module", help="candidate module path to extract")
    extract.add_argument("--name", help="fixture directory name (default: run id)")
    extract.add_argument(
        "--rulespec-root",
        help=(
            "RuleSpec checkout at the bundle's rulespec_ref (<prefix>/<path>.yaml); "
            "fills imports and deferral providers missing from the workspace context"
        ),
    )
    extract.set_defaults(func=_cmd_extract)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
