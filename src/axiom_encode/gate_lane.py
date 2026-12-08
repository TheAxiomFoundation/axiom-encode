"""Hosted-gate commands moved out of ``axiom_encode.cli``.

Code-owner protected. This module holds the implementation of the
``validate``, ``validation-waivers``, ``proof-validate``, ``test``,
``oracle-coverage`` and ``checks`` subcommands, which the org RuleSpec gate
runs, and the helpers they reach. It is the closure of those handlers over
the former ``cli.py`` top level, moved without edits: nothing here imports
``axiom_encode.cli``. ``axiom_encode.signing_cli`` registers and dispatches
the subcommands; ``axiom_encode.cli`` imports the names it still uses from
here.
"""

import argparse
import concurrent.futures
import contextlib
import copy
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import traceback
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable

# receipt is pinned to an exact version and artifact hashes in uv.lock. Any
# upgrade must rerun this repository's signature tests at the new pin first.
import yaml
from axiom_oracles.bridges.coverage import (
    build_policyengine_coverage_report,
)

from axiom_encode import __version__
from axiom_encode.companion_entities import (
    assign_generated_fixture_ids,
    cross_entity_input_findings,
    declared_input_entities,
    flat_input_entity_id,
    require_distinct_entity_ids,
)
from axiom_encode.companion_relations import executable_relation_directions

from . import validation_waiver_partition as _waiver_partition
from . import validation_waivers as _validation_waivers
from .checks import (
    registry_document,
)
from .constants import (
    RULESPEC_ATOMIC_MODULE_ROOTS,
    RULESPEC_FILE_SUFFIX,
    RULESPEC_TEST_FILE_SUFFIX,
)
from .corpus_resolver import (
    CorpusResolutionError,
    LocalCorpusRelease,
    resolve_local_corpus_source,
)
from .harness.policyengine_runtime import (
    PolicyEngineRuntime,
    PolicyEngineRuntimeError,
)
from .harness.proof_validator import (
    MoneyAtomRatchet,
    ProofValidationResult,
    emit_money_atom_ratchet,
    evaluate_money_atoms,
    find_noncanonical_corpus_citation_path_issues,
    load_money_atom_ratchet,
    proof_source_citation_paths,
    validate_rulespec_proofs,
)
from .harness.validator_pipeline import (
    ValidatorPipeline,
    _authoritative_corpus_scope,
    _canonical_rulespec_compile_path,
    _resolve_rulespec_import_file_static,
    _rulespec_declared_relation_slots,
    _rulespec_import_prefix_static,
    _rulespec_public_item_keys,
    _rulespec_resolution_cache_scope,
    _safe_load_unique_keys,
)
from .numeric_equality import rulespec_numeric_values_equal
from .oracles.policyengine.pending import (
    PendingDeclarationError,
    apply_pending_to_report,
    load_pending_declarations,
)
from .repo_routing import (
    _rulespec_routing_cache_scope,
    canonical_rulespec_root_identity,
    find_policy_repo_root,
    is_composition_policy_repo_root,
    jurisdiction_subdir_names,
)
from .rules_engine_compat import run_rulespec_compile
from .runtime_attestation import (
    _RUNTIME_ATTESTATION_FILENAME as _RUNTIME_ATTESTATION_FILENAME,
)
from .runtime_attestation import (
    _RUNTIME_ATTESTATION_SCHEMA as _RUNTIME_ATTESTATION_SCHEMA,
)
from .signing_cli import (
    resolve_explicit_existing_directory as _resolve_explicit_existing_directory,
)
from .signing_lane import (
    _RULESPEC_ENGINE_PERIOD_KINDS,
    RULESPEC_WORKFLOW_TOOLCHAIN_RELATIVE,
    _resolve_optional_axiom_compose_path,
    _rulespec_dependency_roots_from_args,
    _rulespec_file_for_absolute_module_ref,
    _rulespec_table_row_entity_id,
    _snake_case,
)
from .toolchain import (
    load_rulespec_local_corpus_release,
)
from .validation_waiver_scope import WaiverAuditScope, select_validation_waiver_scope
from .validation_waiver_shadow import (
    SHADOW_SCHEMA,
    append_shadow_summary,
    compare_incremental_shadow,
    remove_stale_shadow_record,
    shadow_output_path_issue,
    shadow_summary_line,
    write_shadow_record,
)


def _load_policyengine_runtime_for_rulespec_roots(
    raw_runtime_root: object,
    policy_repo_roots: Sequence[Path],
) -> PolicyEngineRuntime:
    """Admit one explicit runtime for the exact active RuleSpec roots."""

    if not isinstance(raw_runtime_root, Path):
        raise PolicyEngineRuntimeError(
            "PolicyEngine oracle requires --policyengine-runtime-root with an "
            "explicit absolute checkout path"
        )
    roots = tuple(Path(root) for root in policy_repo_roots)
    if not roots:
        raise PolicyEngineRuntimeError(
            "PolicyEngine oracle requires at least one active RuleSpec root"
        )
    runtime = PolicyEngineRuntime.for_rulespec_root(
        raw_runtime_root,
        policy_repo_root=roots[0],
    )
    for root in roots[1:]:
        runtime.assert_matches_rulespec_root(root)
    runtime.assert_unchanged()
    return runtime


def _canonical_validation_checkout_root(rulespec_file: Path) -> Path:
    """Require one canonical primary RuleSpec module and return its checkout."""
    content_root = find_policy_repo_root(rulespec_file)
    if content_root is None:
        raise ValueError(
            f"RuleSpec module is not inside a canonical country checkout: {rulespec_file}"
        )
    resolved_file = rulespec_file.resolve()
    try:
        relative = resolved_file.relative_to(content_root.resolve())
    except ValueError as exc:
        raise ValueError(
            f"RuleSpec module is not inside its canonical jurisdiction root: {rulespec_file}"
        ) from exc
    if (
        resolved_file.suffix != RULESPEC_FILE_SUFFIX
        or resolved_file.name.endswith(RULESPEC_TEST_FILE_SUFFIX)
        or len(relative.parts) < 2
        or relative.parts[0] not in RULESPEC_ATOMIC_MODULE_ROOTS
    ):
        raise ValueError(
            "RuleSpec module must be a primary .yaml file under exactly one of "
            f"{sorted(RULESPEC_ATOMIC_MODULE_ROOTS)} inside "
            "rulespec-<country>/<jurisdiction>: "
            f"{rulespec_file}"
        )
    if content_root.name not in jurisdiction_subdir_names(
        content_root.parent,
        allow_composition_specs=True,
    ):
        raise ValueError(
            "validation requires the country-monorepo layout "
            f"(<rulespec-country>/<jurisdiction>/...): {rulespec_file}"
        )
    return content_root.parent


def _resolve_validation_repo_roots(
    rulespec_file: Path,
    axiom_rules_path: Path,
) -> tuple[Path, Path]:
    """Resolve validation against one exact content root and engine checkout."""
    checkout_root = _canonical_validation_checkout_root(rulespec_file)
    policy_repo_root = find_policy_repo_root(rulespec_file)
    if policy_repo_root is None or policy_repo_root.parent != checkout_root:
        raise ValueError(
            f"RuleSpec module is not inside a canonical country checkout: {rulespec_file}"
        )
    engine_root = _resolve_explicit_existing_directory(
        axiom_rules_path,
        label="Axiom rules engine",
    )
    return policy_repo_root, engine_root


def _reviewer_score_map(scores) -> dict[str, float | None]:
    """Normalize reviewer scores from flat attrs or ReviewResults.reviews."""
    reviewer_names = [
        "rulespec_reviewer",
        "formula_reviewer",
        "parameter_reviewer",
        "integration_reviewer",
    ]
    values = {name: getattr(scores, name, None) for name in reviewer_names}

    for review in getattr(scores, "reviews", []) or []:
        name = getattr(review, "reviewer", "")
        if name not in values:
            continue
        checked = getattr(review, "items_checked", 0) or 0
        passed = getattr(review, "items_passed", 0) or 0
        if checked > 0:
            values[name] = round(passed / checked * 10, 1)
        else:
            values[name] = 10.0 if getattr(review, "passed", False) else 0.0

    return values


def _add_complete_source_unit_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--require-complete-source-unit",
        action="store_true",
        default=False,
        help=(
            "Require complete encoding or precise typed deferral of the "
            "authoritative corpus source unit (default: off)"
        ),
    )


def _add_policyengine_runtime_root_argument(
    parser: argparse.ArgumentParser,
) -> None:
    parser.add_argument(
        "--policyengine-runtime-root",
        type=Path,
        default=None,
        help=(
            "Absolute path to the exact clean official PolicyEngine checkout "
            "and checkout-owned .venv used for PolicyEngine oracle evidence"
        ),
    )


def _format_counter(counter: dict[str, int]) -> str:
    if not counter:
        return "none"
    return ", ".join(f"{key}={value}" for key, value in counter.items())


def cmd_validate(args):
    """Validate one or more RuleSpec YAML files in a single process."""

    with _rulespec_resolution_cache_scope():
        return _cmd_validate_with_resolution_cache(args)


def _cmd_validate_with_resolution_cache(args):
    """Validate files while sharing successful checkout admissions."""

    missing = [file for file in args.files if not file.exists()]
    if missing:
        for file in missing:
            print(f"File not found: {file}")
        sys.exit(1)
    if args.oracle not in {None, "policyengine"}:
        raise ValueError(f"Unsupported validate oracle '{args.oracle}'")

    enable_oracles = args.oracle == "policyengine"
    oracle_validators = ("policyengine",) if enable_oracles else None

    # Pipelines are reused across files sharing repo roots so per-process
    # setup (registry load, repo resolution) is paid once, not per file.
    pipelines: dict[tuple[Path, Path], ValidatorPipeline] = {}
    policyengine_runtimes: dict[tuple[Path, Path], PolicyEngineRuntime | None] = {}
    json_outputs = []
    failed_files = []
    for index, file in enumerate(args.files):
        rulespec_file = file.resolve()
        roots = _resolve_validation_repo_roots(
            rulespec_file,
            args.axiom_rules_path,
        )
        pipeline = pipelines.get(roots)
        if pipeline is None:
            policy_repo_root, axiom_rules_path = roots
            corpus_release = load_rulespec_local_corpus_release(
                policy_repo_root,
                args.corpus_path,
            )
            policyengine_runtime = (
                _load_policyengine_runtime_for_rulespec_roots(
                    getattr(args, "policyengine_runtime_root", None),
                    (policy_repo_root,),
                )
                if enable_oracles
                else None
            )
            pipeline = ValidatorPipeline(
                policy_repo_path=policy_repo_root,
                axiom_rules_path=axiom_rules_path,
                axiom_compose_path=_resolve_optional_axiom_compose_path(
                    getattr(args, "axiom_compose_path", None)
                ),
                enable_oracles=enable_oracles,
                oracle_validators=oracle_validators,
                policyengine_runtime=policyengine_runtime,
                local_corpus_release=corpus_release,
                rulespec_dependency_roots=_rulespec_dependency_roots_from_args(args),
                require_complete_source_unit=(
                    getattr(args, "require_complete_source_unit", False) is True
                ),
                axiom_rules_engine_ref=getattr(args, "axiom_rules_engine_ref", None),
            )
            pipelines[roots] = pipeline
            policyengine_runtimes[roots] = policyengine_runtime
        if not args.json and index:
            print()
        all_passed, output = _validate_one(
            args,
            pipeline,
            rulespec_file,
            policyengine_runtime=policyengine_runtimes[roots],
        )
        if output is not None:
            json_outputs.append(output)
        if not all_passed:
            failed_files.append(file)

    if args.json:
        if len(args.files) == 1:
            print(json.dumps(json_outputs[0], indent=2))
        else:
            print(json.dumps(json_outputs, indent=2))
    elif failed_files and len(args.files) > 1:
        print(f"\n{len(failed_files)} of {len(args.files)} file(s) failed:")
        for file in failed_files:
            print(f"  - {file}")

    sys.exit(1 if failed_files else 0)


def _validate_one(
    args,
    pipeline,
    rulespec_file,
    *,
    policyengine_runtime: PolicyEngineRuntime | None,
):
    """Validate a single file; return (all_passed, JSON payload or None)."""
    result = pipeline.validate(rulespec_file, skip_reviewers=args.skip_reviewers)
    scores = result.to_review_results()
    review_scores = (
        {
            "rulespec_reviewer": None,
            "formula_reviewer": None,
            "parameter_reviewer": None,
            "integration_reviewer": None,
        }
        if args.skip_reviewers
        else _reviewer_score_map(scores)
    )

    errors = []
    for name, vr in result.results.items():
        if vr.error:
            errors.append(f"{name}: {vr.error}")
    oracle_issues = None
    if args.oracle:
        oracle_issues = {}
        for name, vr in result.results.items():
            issues = getattr(vr, "issues", None)
            if name == "policyengine" and isinstance(issues, list):
                if issues:
                    oracle_issues[name] = issues
        if not oracle_issues:
            oracle_issues = None
    oracle_coverage = None
    if args.oracle:
        oracle_coverage = {}
        for name, vr in result.results.items():
            coverage = getattr(vr, "details", {}).get("coverage")
            if name == "policyengine" and isinstance(coverage, dict):
                oracle_coverage[name] = coverage
        if not oracle_coverage:
            oracle_coverage = None

    # Check oracle results against minimum match rate
    oracle_passed = True
    if args.oracle:
        min_match = args.min_match
        pe_result = result.results.get("policyengine")
        if pe_result and pe_result.score is not None and pe_result.score < min_match:
            oracle_passed = False
            errors.append(
                f"PolicyEngine: {pe_result.score:.1%} < {min_match:.0%} required"
            )
        if getattr(args, "require_oracle_classification", False) is True:
            if not oracle_coverage:
                oracle_passed = False
                errors.append(
                    "Oracle classification required but no oracle coverage was reported"
                )
            else:
                for name, coverage in oracle_coverage.items():
                    unmapped = int(coverage.get("unmapped", 0) or 0)
                    if unmapped:
                        oracle_passed = False
                        errors.append(
                            f"{name}: {unmapped} unclassified oracle output(s)"
                        )

    # Overall pass requires regular checks AND oracle checks (if enabled)
    all_passed = result.all_passed and oracle_passed
    oracle_runtime = None
    if args.oracle:
        if policyengine_runtime is None:
            raise PolicyEngineRuntimeError(
                "PolicyEngine validation output requires one admitted runtime identity"
            )
        oracle_runtime = {
            "policyengine": {
                "identity": policyengine_runtime.canonical_identity(),
                "identity_sha256": policyengine_runtime.identity_sha256,
            }
        }

    if args.json:
        return all_passed, {
            "file": str(rulespec_file),
            "ci_pass": result.ci_pass,
            "scores": {
                "rulespec_reviewer": review_scores["rulespec_reviewer"],
                "formula_reviewer": review_scores["formula_reviewer"],
                "parameter_reviewer": review_scores["parameter_reviewer"],
                "integration_reviewer": review_scores["integration_reviewer"],
            },
            "oracle_scores": {
                "policyengine": scores.policyengine_match,
            }
            if args.oracle
            else None,
            "oracle_passed": oracle_passed if args.oracle else None,
            "oracle_issues": oracle_issues,
            "oracle_coverage": oracle_coverage,
            "oracle_runtime": oracle_runtime,
            "all_passed": all_passed,
            "errors": errors,
            "duration_ms": result.total_duration_ms,
        }
    else:
        print(f"File: {rulespec_file}")
        print(f"CI: {'✓' if result.ci_pass else '✗'}")
        if not args.skip_reviewers:
            print(
                "Scores: "
                f"RuleSpec {review_scores['rulespec_reviewer']}/10 | "
                f"Formula {review_scores['formula_reviewer']}/10 | "
                f"Param {review_scores['parameter_reviewer']}/10 | "
                f"Integration {review_scores['integration_reviewer']}/10"
            )
        if args.oracle:
            runtime_provenance = oracle_runtime["policyengine"]
            print(
                "PolicyEngine runtime identity: "
                + json.dumps(
                    runtime_provenance["identity"],
                    sort_keys=True,
                    separators=(",", ":"),
                )
            )
            print(
                "PolicyEngine runtime identity SHA-256: "
                f"{runtime_provenance['identity_sha256']}"
            )
            pe_score = scores.policyengine_match
            min_match = args.min_match
            if pe_score is not None:
                status = "✓" if pe_score >= min_match else "✗"
                print(f"PolicyEngine: {status} {pe_score:.1%} (min: {min_match:.0%})")
            if oracle_coverage:
                for name, coverage in oracle_coverage.items():
                    print(
                        f"{name} coverage: comparable={coverage.get('comparable', 0)} "
                        f"passed={coverage.get('passed', 0)} "
                        f"failed={coverage.get('failed', 0)} "
                        f"unmapped={coverage.get('unmapped', 0)} "
                        f"unsupported={coverage.get('unsupported', 0)}"
                    )
        print(f"Result: {'✓ PASSED' if all_passed else '✗ FAILED'}")
        if errors:
            for err in errors:
                print(f"  - {err}")
        if oracle_issues:
            for name, issues in oracle_issues.items():
                for issue in issues[:10]:
                    print(f"  - {name}: {issue}")
                if len(issues) > 10:
                    print(f"  - {name}: ... {len(issues) - 10} more oracle issue(s)")

    return all_passed, None


def _validation_waiver_module_path(
    module: Path,
    *,
    root: Path,
) -> tuple[Path, str]:
    """Resolve one module using the canonical waiver-schema path contract."""
    return _validation_waivers.resolve_validation_waiver_module(
        root,
        Path(module).as_posix(),
    )


def _validation_waiver_companion_path(module: Path) -> Path:
    """Return the canonical adjacent companion path for a RuleSpec module."""
    return module.with_name(f"{module.stem}.test.yaml")


def _validation_waiver_validate_outcome(result) -> dict[str, Any]:
    """Extract only deterministic, complete failed-validator details."""
    validators: dict[str, dict[str, Any]] = {}
    for name, validation in sorted(result.results.items()):
        if bool(validation.passed):
            continue
        validators[str(name)] = {
            "passed": False,
            "issues": [str(issue) for issue in (validation.issues or [])],
            "error": str(validation.error) if validation.error is not None else None,
        }
    passed = bool(result.all_passed)
    if (passed and validators) or (not passed and not validators):
        raise RuntimeError(
            "ValidatorPipeline returned an inconsistent aggregate validation result"
        )
    return {"passed": passed, "validators": validators}


def _validation_waiver_companion_outcome(
    module: Path,
    *,
    root: Path,
    policy_repo_path: Path,
    binary: Path,
    pipeline: ValidatorPipeline | None = None,
    axiom_rules_path: Path,
    env: dict[str, str],
    rulespec_roots: Sequence[Path],
    tmp_path: Path,
    compiled_cache: dict[Path, tuple[Path, dict]],
) -> dict[str, Any]:
    """Execute an adjacent companion independently, including parse failures."""
    companion = _validation_waiver_companion_path(module)
    relative = companion.relative_to(root).as_posix()
    if companion.is_symlink():
        raise ValueError(f"RuleSpec companion must not be a symlink: {relative}")
    if not companion.exists():
        return {
            "present": False,
            "path": relative,
            "passed": True,
            "cases": 0,
            "failures": [],
        }
    if not companion.is_file():
        raise ValueError(f"RuleSpec companion is not a file: {relative}")

    try:
        result = _execute_rulespec_test_file(
            companion,
            binary=binary,
            pipeline=pipeline,
            axiom_rules_path=axiom_rules_path,
            env=env,
            rulespec_roots=rulespec_roots,
            tmp_path=tmp_path,
            compiled_cache=compiled_cache,
            policy_repo_path=policy_repo_path,
        )
    except (ValueError, yaml.YAMLError) as error:
        result = {
            "cases": 0,
            "compiled": 0,
            "failures": [
                {
                    "file": relative,
                    "case": None,
                    "message": f"{type(error).__name__}: {error}",
                }
            ],
        }
    failures = [
        {
            "file": str(failure.get("file") or relative),
            "case": (str(failure["case"]) if failure.get("case") is not None else None),
            "message": str(failure.get("message") or "companion test failed"),
        }
        for failure in result.get("failures", [])
    ]
    return {
        "present": True,
        "path": relative,
        "passed": not failures,
        "cases": int(result.get("cases", 0) or 0),
        "failures": failures,
    }


def _validation_waiver_path_replacements(
    *,
    root: Path,
    axiom_rules_paths: list[Path],
    binaries: list[Path],
    tmp_path: Path,
    rulespec_roots: Sequence[Path],
    pipelines: list[ValidatorPipeline],
) -> dict[str, str]:
    """Return runtime-specific path prefixes that must not enter a fingerprint."""
    replacements: dict[str, str] = {}

    def add_path(path: str | Path, replacement: str, *, override: bool = False) -> None:
        raw = str(path)
        resolved = str(Path(path).resolve())
        for value in (raw, resolved):
            if override:
                replacements[value] = replacement
            else:
                replacements.setdefault(value, replacement)

    add_path(Path.home(), "<home>")
    add_path(tempfile.gettempdir(), "<system-tmp>")
    for rulespec_root in rulespec_roots:
        add_path(rulespec_root, "<rulespec-root>")
    corpus_paths = {
        str(pipeline.local_corpus_release.root)
        for pipeline in pipelines
        if pipeline.local_corpus_release is not None
    }
    for corpus_path in sorted(path for path in corpus_paths if path):
        add_path(corpus_path, "<corpus>", override=True)
    add_path(Path(__file__).resolve().parents[2], "<encoder>", override=True)
    add_path(root, "<repo>", override=True)
    for axiom_rules_path in axiom_rules_paths:
        add_path(axiom_rules_path, "<engine>", override=True)
    for binary in binaries:
        add_path(binary, "<engine-binary>", override=True)
    add_path(tmp_path, "<tmp>", override=True)
    for pipeline in pipelines:
        compose_path = getattr(pipeline, "axiom_compose_path", None)
        if compose_path is not None:
            add_path(compose_path, "<axiom-compose>", override=True)
    return dict(sorted(replacements.items(), key=lambda item: (-len(item[0]), item[0])))


@contextlib.contextmanager
def _validation_waiver_module_timing(
    relative: str,
    *,
    enabled: bool,
    progress: _waiver_partition.WaiverAuditProgress | None = None,
) -> Iterator[None]:
    """Log the initial audit's validation/companion/fingerprint time, off stdout.

    Batch setup and isolated discrepancy rechecks are excluded. Rechecks and
    public fingerprint commands do not opt in, so an audited module has one
    timing line even when its outcome needs to be confirmed in isolation.
    A ``progress`` tracker, which only the parent's serial executor passes,
    also records the module's start and end for heartbeats.
    """
    if progress is not None:
        progress.start(relative)
    try:
        if not enabled:
            yield
            return
        started = time.perf_counter()
        try:
            yield
        finally:
            elapsed = time.perf_counter() - started
            # One write per line avoids interleaving partial lines from workers.
            sys.stderr.write(f"validation-waivers audit: {relative} {elapsed:.3f}s\n")
            sys.stderr.flush()
    finally:
        if progress is not None:
            progress.finish(relative)


def _fingerprint_validation_waiver_modules(
    modules: list[Path],
    *,
    root: Path,
    corpus_path: Path,
    axiom_rules_path: Path,
    axiom_compose_path: Path | None = None,
    rulespec_dependency_roots: Sequence[Path] = (),
    corpus_release: LocalCorpusRelease | None = None,
    log_timings: bool = False,
    progress: _waiver_partition.WaiverAuditProgress | None = None,
) -> list[dict[str, Any]]:
    """Execute validation and companions against one canonical checkout root.

    Holds only the ROUTING cache across the batch (path -> checkout-root
    admission: successful probes only, invalidated against filesystem and
    git-config fingerprints — partition-invariant under the audit's
    fixed-tree, fixed-process-environment execution model). Deliberately NOT the full `_rulespec_resolution_cache_scope`:
    that scope reuses an enclosing cache when nested, so holding one across
    the batch leaks per-module resolution/identity state between neighbors
    and makes failure messages — and therefore waiver fingerprints — depend
    on how the batch was partitioned (observed: 5/3,099 rulespec-us waiver
    fingerprints changed between chunk layouts). Each module's
    `ValidatorPipeline.validate` opens its own fresh resolution scope, so
    every fingerprint equals the module's standalone value regardless of
    batch composition or worker fan-out.

    The batch does share one `LocalCorpusRelease`, whose corpus resolution
    cache persists across modules. Unlike the filesystem admissions above,
    every value it retains is a pure function of release-verified bytes and
    its lookup key, and nothing that failed to load is retained, so reuse
    cannot change a message or a fingerprint
    (tests/test_validator_corpus_cache.py).
    """

    with _rulespec_routing_cache_scope():
        return _fingerprint_validation_waiver_modules_impl(
            modules,
            root=root,
            corpus_path=corpus_path,
            axiom_rules_path=axiom_rules_path,
            axiom_compose_path=axiom_compose_path,
            rulespec_dependency_roots=rulespec_dependency_roots,
            corpus_release=corpus_release,
            log_timings=log_timings,
            progress=progress,
        )


def _fingerprint_validation_waiver_modules_impl(
    modules: list[Path],
    *,
    root: Path,
    corpus_path: Path,
    axiom_rules_path: Path,
    axiom_compose_path: Path | None = None,
    rulespec_dependency_roots: Sequence[Path] = (),
    corpus_release: LocalCorpusRelease | None = None,
    log_timings: bool = False,
    progress: _waiver_partition.WaiverAuditProgress | None = None,
) -> list[dict[str, Any]]:
    """Fingerprint every module; each validate opens its own resolution scope."""

    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError(f"RuleSpec repository root does not exist: {root}")

    resolved_modules: dict[str, tuple[Path, Path]] = {}
    for module in modules:
        resolved, relative = _validation_waiver_module_path(module, root=root)
        canonical_root = _canonical_validation_checkout_root(resolved).resolve()
        if canonical_root != root:
            raise ValueError(
                f"waiver root must be the canonical country checkout: {canonical_root}"
            )
        content_root = find_policy_repo_root(resolved)
        if content_root is None or content_root.parent.resolve() != root:
            raise ValueError(
                f"waiver module is not inside one canonical jurisdiction root: {resolved}"
            )
        resolved_modules[relative] = (resolved, content_root)

    engine_root = _resolve_explicit_existing_directory(
        axiom_rules_path,
        label="Axiom rules engine",
    )
    if corpus_release is None:
        corpus_release = load_rulespec_local_corpus_release(root, corpus_path)
    pipelines = {
        content_root: ValidatorPipeline(
            policy_repo_path=content_root,
            axiom_rules_path=engine_root,
            axiom_compose_path=axiom_compose_path,
            enable_oracles=False,
            local_corpus_release=corpus_release,
            rulespec_dependency_roots=rulespec_dependency_roots,
        )
        for content_root in sorted(
            {content_root for _module, content_root in resolved_modules.values()}
        )
    }
    if not pipelines:
        return []
    binary = next(iter(pipelines.values()))._axiom_rules_binary()
    engine_envs = {
        content_root: pipeline._rulespec_engine_env()
        for content_root, pipeline in pipelines.items()
    }
    compile_roots = {
        content_root: pipeline._rulespec_compile_roots()
        for content_root, pipeline in pipelines.items()
    }

    fingerprints: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        compiled_cache: dict[Path, tuple[Path, dict]] = {}
        replacements = _validation_waiver_path_replacements(
            root=root,
            axiom_rules_paths=[engine_root],
            binaries=[binary],
            tmp_path=tmp_path,
            rulespec_roots=tuple(
                dict.fromkeys(
                    root for roots in compile_roots.values() for root in roots
                )
            ),
            pipelines=list(pipelines.values()),
        )
        for relative, (module, content_root) in sorted(resolved_modules.items()):
            with _validation_waiver_module_timing(
                relative, enabled=log_timings, progress=progress
            ):
                pipeline = pipelines[content_root]
                env = engine_envs[content_root]
                rulespec_roots = compile_roots[content_root]
                pipeline_result = pipeline.validate(module, skip_reviewers=True)
                validate_outcome = _validation_waiver_validate_outcome(pipeline_result)
                companion_outcome = _validation_waiver_companion_outcome(
                    module,
                    root=root,
                    policy_repo_path=content_root,
                    binary=binary,
                    pipeline=pipeline,
                    axiom_rules_path=engine_root,
                    env=env,
                    rulespec_roots=rulespec_roots,
                    tmp_path=tmp_path,
                    compiled_cache=compiled_cache,
                )
                canonical_bytes = _validation_waivers.canonicalize_outcome(
                    validate_outcome,
                    companion_outcome,
                    replacements=replacements,
                )
                digest = _validation_waivers.fingerprint_outcome(
                    validate_outcome,
                    companion_outcome,
                    replacements=replacements,
                )
                fingerprints.append(
                    {
                        "path": relative,
                        "passed": bool(validate_outcome["passed"])
                        and bool(companion_outcome["passed"]),
                        "fingerprint": digest,
                        "outcome": json.loads(canonical_bytes.decode("utf-8")),
                    }
                )
    return fingerprints


_WAIVER_AUDIT_WORKERS_ENV = "AXIOM_ENCODE_WAIVER_AUDIT_WORKERS"

_WAIVER_AUDIT_WORKERS_MAX = 32


def _waiver_audit_worker_count(module_count: int) -> int:
    """Resolve the audit's process fan-out; 1 means the serial code path."""
    raw = os.environ.get(_WAIVER_AUDIT_WORKERS_ENV)
    if raw is not None:
        try:
            configured = int(raw)
        except ValueError as exc:
            raise ValueError(
                f"{_WAIVER_AUDIT_WORKERS_ENV} must be an integer: {raw!r}"
            ) from exc
        if configured < 0:
            raise ValueError(f"{_WAIVER_AUDIT_WORKERS_ENV} must not be negative")
        workers = min(configured or 1, _WAIVER_AUDIT_WORKERS_MAX)
    else:
        workers = min(8, os.cpu_count() or 1)
    return max(1, min(workers, module_count))


def _fingerprint_waiver_chunk(
    paths: list[str],
    root: str,
    corpus_path: str,
    axiom_rules_path: str,
    rulespec_dependency_roots: tuple[str, ...],
    release_identity: tuple[str, str, str, object],
    axiom_compose_path: str | None = None,
) -> list[dict[str, Any]]:
    """Worker entrypoint: fingerprint one chunk against a pre-attested release.

    The parent process resolved the release identity through the trusted
    signing broker; workers re-verify the signed release object against that
    same trust root (a single key or the v3 keyring, passed through opaquely)
    and never hold any signing capability.
    """
    corpus_root, release_name, content_sha256, public_key = release_identity
    corpus_release = LocalCorpusRelease(
        Path(corpus_root),
        release_name,
        content_sha256,
        public_key,
    )
    return _fingerprint_validation_waiver_modules(
        [Path(path) for path in paths],
        root=Path(root),
        corpus_path=Path(corpus_path),
        axiom_rules_path=Path(axiom_rules_path),
        axiom_compose_path=Path(axiom_compose_path) if axiom_compose_path else None,
        rulespec_dependency_roots=tuple(
            Path(path) for path in rulespec_dependency_roots
        ),
        corpus_release=corpus_release,
        log_timings=True,
    )


@dataclass
class _WaiverAuditTaskResult:
    """Private transport; only rows enter the public fingerprint result."""

    rows: list[dict[str, Any]]
    stderr: str
    error: Exception | None = None


def _fingerprint_waiver_task(*args: Any) -> _WaiverAuditTaskResult:
    """Return worker diagnostics to the parent, including on validation failure.

    A caller such as CI parity may redirect stderr into a StringIO. Forked
    workers inherit private copies of that buffer, so only the parent can
    reliably emit their timings into the caller's stream. Capture diagnostics
    without changing the fingerprint rows or the phase measured by the serial
    executor. Each task still has the chunk entrypoint's fresh standalone setup.
    """
    output = io.StringIO()
    try:
        with contextlib.redirect_stderr(output):
            rows = _fingerprint_waiver_chunk(*args)
    except Exception as error:
        # Returning the exception preserves its type/message, while the note
        # retains the worker traceback that a normal failed Future would carry.
        error.add_note(traceback.format_exc())
        return _WaiverAuditTaskResult([], output.getvalue(), error)
    return _WaiverAuditTaskResult(rows, output.getvalue())


def _wait_for_waiver_tasks(
    futures: Sequence[concurrent.futures.Future], timeout: float
) -> set[concurrent.futures.Future]:
    """Return the in-flight tasks that finish within ``timeout`` seconds.

    An empty set means the wait timed out and a heartbeat is due.
    """
    done, _pending = concurrent.futures.wait(
        futures, timeout=timeout, return_when=concurrent.futures.FIRST_COMPLETED
    )
    return done


def _fingerprint_validation_waiver_modules_parallel(
    modules: list[Path],
    *,
    root: Path,
    corpus_path: Path,
    axiom_rules_path: Path,
    axiom_compose_path: Path | None = None,
    rulespec_dependency_roots: Sequence[Path] = (),
    costs: _waiver_partition.WaiverAuditCosts | None = None,
) -> list[dict[str, Any]]:
    """Fingerprint waiver modules across worker processes.

    Keep one module per task in flight on every worker, and hand the next
    unstarted module to the first worker that frees up. Modules start longest
    first by ``costs`` (path order without a table), which shortens the
    shard's makespan without changing what any module computes. With two or
    more workers, every task runs the serial executor with fresh pipelines,
    temporary directory, and compile cache, so a task is the standalone
    execution, independent of worker assignment, start order or neighbors,
    with process-specific paths canonicalized out of its outcome. With one
    worker, a single serial call shares that setup across the batch, as
    before. Either way validate opens a fresh resolution scope per module.

    The parent prints a start line for each module it hands to a worker (a
    not-started line for one a broken pool refuses) and, every
    ``_waiver_partition.HEARTBEAT_SECONDS``, a heartbeat naming each running
    module and its elapsed time, so a long module never leaves the log silent.

    A worker failure fails the whole audit. For per-module failures after
    batch setup, the error is the one the interleaved split would have
    raised, whatever the start or completion order; input the old split's
    per-slice preflight rejected first (a path outside a canonical checkout,
    say) can surface a different error, which still rejects the audit.
    Results are re-sorted so output order matches the serial code path
    exactly.
    """
    ordered = sorted(str(module) for module in modules)
    workers = _waiver_audit_worker_count(len(ordered))
    if workers <= 1:
        _waiver_partition.write_audit_line(
            f"validation-waivers audit plan: {len(ordered)} module(s) on 1 "
            "worker, in path order"
        )
        progress = _waiver_partition.WaiverAuditProgress(len(ordered))
        with _waiver_partition.heartbeat_thread(
            progress, interval=_waiver_partition.HEARTBEAT_SECONDS
        ):
            return _fingerprint_validation_waiver_modules(
                [Path(module) for module in ordered],
                root=root,
                corpus_path=corpus_path,
                axiom_rules_path=axiom_rules_path,
                axiom_compose_path=axiom_compose_path,
                rulespec_dependency_roots=rulespec_dependency_roots,
                log_timings=True,
                progress=progress,
            )

    corpus_release = load_rulespec_local_corpus_release(
        Path(root).resolve(), corpus_path
    )
    release_identity = (
        str(corpus_release.root),
        corpus_release.name,
        corpus_release.content_sha256,
        corpus_release.public_key,
    )
    dependency_roots = tuple(str(path) for path in rulespec_dependency_roots)
    index_of_path = {path: index for index, path in enumerate(ordered)}
    start_order = _waiver_partition.audit_order(ordered, costs)
    if costs is None:
        order_text = "in path order"
    else:
        estimate = sum(costs.cost(path) for path in ordered) / 1000
        order_text = (
            f"longest estimated cost first ({estimate:.0f}s of module time, "
            f"cost table sha256:{costs.sha256[:12]})"
        )
    _waiver_partition.write_audit_line(
        f"validation-waivers audit plan: {len(ordered)} module(s) on {workers} "
        f"worker(s), {order_text}"
    )
    progress = _waiver_partition.WaiverAuditProgress(len(ordered))

    def failure_rank(path: str) -> tuple[int, int]:
        # The interleaved split this replaced raised the first failing module
        # of the lowest failing slice (slice index % workers, position
        # index // workers). Rank failures the same way so the reported error
        # never depends on start or completion order.
        index = index_of_path[path]
        return (index % workers, index // workers)

    results: list[dict[str, Any]] = []
    failures: list[tuple[tuple[int, int], Exception]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        unstarted = iter(start_order)
        in_flight: dict[concurrent.futures.Future, str] = {}

        def start_next() -> bool:
            path = next(unstarted, None)
            if path is None:
                return False
            try:
                future = pool.submit(
                    _fingerprint_waiver_task,
                    [path],
                    str(root),
                    str(corpus_path),
                    str(axiom_rules_path),
                    dependency_roots,
                    release_identity,
                    str(axiom_compose_path) if axiom_compose_path else None,
                )
            except Exception as error:
                # A broken pool refuses new work. Record the refusal for this
                # module, as a failed future would, and keep going so every
                # remaining module is accounted for. The module never ran, so
                # it gets a refusal line instead of a start line.
                _waiver_partition.write_audit_line(
                    f"{_waiver_partition.AUDIT_LINE_PREFIX} not started: {path}: "
                    f"{type(error).__name__}: {error}"
                )
                failures.append((failure_rank(path), error))
                return True
            # The parent collects results only in this loop, after this
            # returns, so the start line always precedes the module's finish.
            progress.start(path)
            in_flight[future] = path
            return True

        next_heartbeat = time.monotonic() + _waiver_partition.HEARTBEAT_SECONDS
        while True:
            while len(in_flight) < workers and start_next():
                pass
            if not in_flight:
                break
            done = _wait_for_waiver_tasks(
                list(in_flight), max(0.0, next_heartbeat - time.monotonic())
            )
            if not done or time.monotonic() >= next_heartbeat:
                progress.heartbeat()
                next_heartbeat = time.monotonic() + _waiver_partition.HEARTBEAT_SECONDS
            for future in sorted(done, key=lambda item: index_of_path[in_flight[item]]):
                path = in_flight.pop(future)
                progress.finish(path)
                try:
                    task = future.result()
                except Exception as error:
                    failures.append((failure_rank(path), error))
                    continue
                sys.stderr.write(task.stderr)
                sys.stderr.flush()
                if task.error is not None:
                    failures.append((failure_rank(path), task.error))
                results.extend(task.rows)

    # Every module runs even after a failure. Drain every receipt first so
    # completed modules' captured diagnostics are never discarded.
    if failures:
        raise min(failures, key=lambda failure: failure[0])[1]

    returned = sorted(result["path"] for result in results)
    if returned != ordered:
        expected_set = set(ordered)
        returned_set = set(returned)
        missing = sorted(expected_set - returned_set)[:5]
        unexpected = sorted(returned_set - expected_set)[:5]
        duplicated = sorted(
            {path for path in returned_set if returned.count(path) > 1}
        )[:5]
        raise RuntimeError(
            "validation waiver audit workers returned a corrupted module set: "
            f"expected {len(ordered)}, got {len(returned)}; "
            f"missing={missing} unexpected={unexpected} duplicated={duplicated}"
        )
    return sorted(results, key=lambda result: result["path"])


def _validation_waiver_repo_relative_path(raw: str, *, label: str) -> str:
    """Validate and normalize an opinionated POSIX repository-relative path."""
    value = str(raw)
    if not value:
        raise ValueError(f"{label} must not be empty")
    if _validation_waivers._contains_control_or_format(value):
        raise ValueError(
            f"{label} must not contain control characters or Unicode format "
            f"characters: {raw!r}"
        )
    if value != value.strip():
        raise ValueError(f"{label} must not contain surrounding whitespace: {raw!r}")
    if "\\" in value:
        raise ValueError(f"{label} must use POSIX separators: {raw}")
    if value.startswith("/") or value.endswith("/"):
        raise ValueError(f"{label} must be a canonical repository-relative path: {raw}")
    parts = value.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise ValueError(f"{label} must be a canonical repository-relative path: {raw}")
    return "/".join(parts)


def _validation_waiver_changed_paths(path: Path) -> set[str]:
    """Read the strict one-repository-relative-path-per-line transition input."""
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"changed-paths input must be a regular file: {path}")
    changed: set[str] = set()
    for line_number, raw in enumerate(path.read_text().split("\n"), 1):
        if raw == "":
            continue
        changed.add(
            _validation_waiver_repo_relative_path(
                raw,
                label=f"changed path line {line_number}",
            )
        )
    return changed


def _emit_validation_waiver_error(args, error: Exception | str) -> None:
    message = str(error)
    selection = getattr(args, "_validation_waiver_audit_selection", None)
    if getattr(args, "json", False):
        report = {"success": False, "errors": [message]}
        if getattr(args, "validation_waivers_command", None) == "audit":
            report["scope"] = "full"
            if selection is not None:
                report.update(selection)
        print(json.dumps(report, indent=2))
    else:
        if selection is not None:
            _print_validation_waiver_selection(selection, stream=sys.stderr)
        print(f"validation-waivers: {message}", file=sys.stderr)


def _cmd_validation_waivers_fingerprint(args) -> int:
    root = Path(args.root).resolve()
    results = _fingerprint_validation_waiver_modules(
        list(args.modules),
        root=root,
        corpus_path=args.corpus_path,
        axiom_rules_path=args.axiom_rules_path,
        axiom_compose_path=_resolve_optional_axiom_compose_path(
            getattr(args, "axiom_compose_path", None)
        ),
        rulespec_dependency_roots=_rulespec_dependency_roots_from_args(args),
    )
    if args.json:
        print(
            json.dumps(
                {
                    "success": True,
                    "root": str(root),
                    "modules": results,
                },
                indent=2,
            )
        )
    else:
        for result in results:
            state = "passes" if result["passed"] else "fails"
            print(f"{result['path']}: {result['fingerprint']} ({state})")
    return 0


def _cmd_validation_waivers_active_paths(args) -> int:
    root = Path(args.root).resolve()
    waiver_file = root / _validation_waivers.DEFAULT_WAIVER_PATH
    waivers = _validation_waivers.load_validation_waivers(
        waiver_file,
        repo_root=root,
    )
    paths = sorted(waivers.active_paths)
    if args.json:
        print(json.dumps(paths, indent=2))
    else:
        for path in paths:
            print(path)
    return 0


def _cmd_validation_waivers_audit_costs(args) -> int:
    """Write the cost table that balances and orders later partitioned audits."""
    observations: dict[str, list[int]] = {}
    all_plans: list[_waiver_partition.AuditPlan] = []
    for log in args.logs:
        if log == "-":
            lines = sys.stdin.read().splitlines()
        else:
            with open(log, encoding="utf-8", errors="replace") as handle:
                lines = handle.read().splitlines()
        found = _waiver_partition.timing_observations(lines)
        timed = sum(len(values) for values in found.values())
        plans = _waiver_partition.audit_plans(lines)
        all_plans.extend(plans)
        planned = sum(plan.execute for plan in plans) if plans else None
        name = "stdin" if log == "-" else log
        # A table that lacks a shard's modules still builds, and those modules
        # take its median cost, so say when a log does not account for its
        # shard. The plan line tells a shard that owns no modules apart from a
        # failed download, which has neither plan nor timing lines.
        if planned is None and not timed:
            print(
                f"warning: {name} has no 'validation-waivers audit: <path> "
                "<seconds>s' lines and no audit plan line; if its shard audited "
                "modules, they are missing from the table and will take its "
                "median cost",
                file=sys.stderr,
            )
        elif planned is not None and timed != planned:
            print(
                f"warning: {name} has {timed} timing line(s), but its audit plan "
                f"says {planned} module(s) execute; modules missing from the "
                "table will take its median cost",
                file=sys.stderr,
            )
        for path, values in found.items():
            observations.setdefault(path, []).extend(values)
    baselines = None
    if args.jobs_json is not None:
        baselines = _waiver_partition.partition_baselines_from_jobs(
            _waiver_partition.load_jobs_listing(
                Path(args.jobs_json).read_text(encoding="utf-8")
            ),
            workers=args.workers,
            audit_step=args.audit_step,
        )
    # A log left out entirely leaves no trace in the others, except that the
    # run's plan lines say how many shards it had.
    for gap in _waiver_partition.plan_coverage_gaps(all_plans, baselines or ()):
        print(
            f"warning: {gap}; modules of missing shards will take the table's "
            "median cost",
            file=sys.stderr,
        )
    rendered = _waiver_partition.render_waiver_audit_costs(
        observations, baselines=baselines, source=args.source
    )
    output = Path(args.output)
    temporary = output.with_name(f".{output.name}.tmp")
    temporary.write_bytes(rendered)
    temporary.replace(output)
    summary = {
        "success": True,
        "output": str(output),
        "modules": len(observations),
        "partition_baselines": len(baselines or {}),
        "sha256": hashlib.sha256(rendered).hexdigest(),
    }
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"Wrote {output}: {summary['modules']} module cost(s), "
            f"{summary['partition_baselines']} partition baseline(s), "
            f"sha256 {summary['sha256']}"
        )
    return 0


def _validation_waiver_audit_partition(
    classified: Sequence[tuple[str, str]],
    *,
    partition_key: str,
    partition_keys_json: str,
    costs: _waiver_partition.WaiverAuditCosts | None = None,
) -> tuple[list[tuple[str, str]], int, int]:
    """Select one deterministic, exhaustive partition of waiver paths.

    Every key's audit job computes the same owners from the same complete
    ledger, keys and cost table, so each path is audited exactly once. Without
    a cost table the owners are the legacy round-robin over the sorted ledger;
    with one they balance measured module time (`validation_waiver_partition`).
    """
    try:
        raw_partition_keys = json.loads(partition_keys_json)
    except json.JSONDecodeError as exc:
        raise ValueError("--partition-keys-json must be valid JSON") from exc
    if (
        not isinstance(raw_partition_keys, list)
        or not raw_partition_keys
        or any(not isinstance(key, str) or not key for key in raw_partition_keys)
    ):
        raise ValueError(
            "--partition-keys-json must be a non-empty JSON array of strings"
        )
    partition_keys = sorted(raw_partition_keys)
    if len(set(partition_keys)) != len(partition_keys):
        raise ValueError("--partition-keys-json must not contain duplicate keys")
    if partition_key not in partition_keys:
        raise ValueError(
            "--partition-key must occur exactly once in --partition-keys-json"
        )
    partition_index = partition_keys.index(partition_key)
    mismatch = _waiver_partition.baseline_key_mismatch(partition_keys, costs)
    if mismatch is not None:
        _waiver_partition.write_audit_line(mismatch)
    owners = _waiver_partition.assign_waiver_owners(
        [path for path, _kind in classified], partition_keys, costs
    )
    selected = [item for item in classified if owners[item[0]] == partition_key]
    return selected, partition_index, len(partition_keys)


def _validation_waiver_ledger_differs(
    head: _validation_waivers.ValidationWaiverSet,
    base: _validation_waivers.ValidationWaiverSet,
    *,
    head_file: Path,
    base_file: Path,
) -> bool:
    """Return whether the head ledger is anything but the protected base ledger.

    Both the parsed records and the bytes are compared. An unreadable file
    counts as a difference.
    """

    if dict(head.entries) != dict(base.entries):
        return True
    try:
        return head_file.read_bytes() != base_file.read_bytes()
    except OSError:
        return True


def _cmd_validation_waivers_audit(args) -> int:
    if hasattr(args, "_validation_waiver_audit_selection"):
        del args._validation_waiver_audit_selection
    if hasattr(args, "_validation_waiver_shadow_done"):
        del args._validation_waiver_shadow_done
    root = Path(args.root).resolve()
    requested_scope = getattr(args, "scope", "full")
    if requested_scope not in {"full", "incremental"}:
        raise ValueError("--scope must be full or incremental")
    if not root.is_dir():
        raise ValueError(f"RuleSpec repository root does not exist: {root}")
    waiver_path = _validation_waivers.DEFAULT_WAIVER_PATH
    waiver_file = root / waiver_path

    protected_base_path = getattr(args, "protected_base", None)
    changed_paths_file = getattr(args, "changed_paths", None)
    if protected_base_path is None or changed_paths_file is None:
        raise ValueError("--protected-base and --changed-paths are required")

    head = _validation_waivers.load_validation_waivers(
        waiver_file,
        repo_root=root,
    )
    base = _validation_waivers.load_validation_waivers(
        Path(protected_base_path),
        repo_root=root,
        allow_expired=True,
        require_paths=False,
    )
    changed_paths = _validation_waiver_changed_paths(Path(changed_paths_file))
    verifier_restate = bool(getattr(args, "verifier_restate", False))
    if verifier_restate:
        # A restate is sound only because this run then compares every head
        # record with what the running verifier observes.
        if requested_scope != "full":
            raise ValueError("--verifier-restate requires --scope full")
        if RULESPEC_WORKFLOW_TOOLCHAIN_RELATIVE.as_posix() not in changed_paths:
            raise ValueError(
                "--verifier-restate requires a change of "
                f"{RULESPEC_WORKFLOW_TOOLCHAIN_RELATIVE.as_posix()}"
            )
    transition_issues = _validation_waivers.protected_base_transition_issues(
        base,
        head,
        changed_paths=changed_paths,
        waiver_path=waiver_path,
        **({"verifier_restate": True} if verifier_restate else {}),
    )

    if transition_issues:
        report = {
            "success": False,
            "root": str(root),
            "waivers": waiver_path,
            "checked": 0,
            "results": [],
            "errors": list(transition_issues),
            "scope": "full",
        }
        if requested_scope == "incremental":
            report.update(
                selected=0,
                total_waivers=len(
                    set(head.active_paths)
                    | set(head.pending_paths)
                    | set(base.active_paths)
                ),
                selection_reasons={},
                fallback_reason="protected base transition checks failed",
            )
        _print_validation_waiver_audit_report(report, as_json=args.json)
        _validation_waiver_incremental_shadow(
            args,
            full_report=report,
            unavailable="protected base transition checks failed",
        )
        return 1

    active_paths = set(head.active_paths)
    pending_only_paths = set(head.pending_paths) - active_paths
    removed_active_paths = set(base.active_paths) - active_paths
    classified: dict[str, str] = {path: "active" for path in active_paths}
    classified.update({path: "pending" for path in pending_only_paths})
    for path in removed_active_paths:
        classified.setdefault(path, "removed")
    classified = dict(sorted(classified.items()))
    # Ownership must use the complete ledger, independent of each shard's
    # dependency discovery. A local full fallback must not shift a waiver to
    # a different shard that selected a smaller incremental scope.
    all_classified = list(classified.items())
    total_waivers = len(all_classified)
    partition_key = getattr(args, "partition_key", None)
    partition_keys_json = getattr(args, "partition_keys_json", None)
    if (partition_key is None) != (partition_keys_json is None):
        raise ValueError(
            "--partition-key and --partition-keys-json must be provided together"
        )
    # The table only places and orders work; no fingerprint or verdict reads it.
    costs = _waiver_partition.load_waiver_audit_costs(root)
    partition: dict[str, Any] | None = None
    owned_count = len(all_classified)
    if partition_key is not None:
        owned, partition_index, partition_count = _validation_waiver_audit_partition(
            all_classified,
            partition_key=partition_key,
            partition_keys_json=partition_keys_json,
            costs=costs,
        )
        owned_count = len(owned)
        classified = dict(owned)
        partition = {
            "key": partition_key,
            "index": partition_index,
            "count": partition_count,
            "total_paths": len(all_classified),
        }
        if costs is not None:
            # Without a table the report keeps its legacy bytes.
            partition["cost_table_sha256"] = costs.sha256

    def _select_incremental(owned: Sequence[str]) -> WaiverAuditScope:
        # Select within this job's own partition only. Each waiver is decided
        # from its own read set, so the partition's selection is its share of
        # the whole ledger's selection, at a cost that follows the partition.
        selection = select_validation_waiver_scope(
            list(owned),
            root=root,
            changed_paths=changed_paths,
            rulespec_dependency_roots=_rulespec_dependency_roots_from_args(args),
            shared_execution_inputs=tuple(
                Path(value)
                for value in (
                    args.corpus_path,
                    args.axiom_rules_path,
                    getattr(args, "axiom_compose_path", None),
                )
                if isinstance(value, (str, Path))
            ),
        )
        if selection.scope == "incremental" and _validation_waiver_ledger_differs(
            head, base, head_file=waiver_file, base_file=Path(protected_base_path)
        ):
            # The incremental scope proves only that unselected waivers kept
            # their result. A ledger that differs from the protected base
            # changes what every result is compared with, so nothing may stay
            # unchecked. This reads the two ledgers themselves: the changed
            # paths come from the caller, and the list may omit the ledger.
            reason = (
                f"{waiver_path} differs from the protected base ledger and is "
                "not among the changed paths"
            )
            selection = WaiverAuditScope(
                "full",
                tuple(owned),
                {path: [f"full audit fallback: {reason}"] for path in owned},
                reason,
            )
        return selection

    scope = "full"
    selection_reasons: dict[str, list[str]] = {}
    fallback_reason = None
    if requested_scope == "incremental":
        selection = _select_incremental(list(classified))
        scope = selection.scope
        selection_reasons = selection.reasons
        fallback_reason = selection.fallback_reason
        # A selection can only narrow this job's own partition, never widen it.
        classified = {
            path: classified[path] for path in selection.paths if path in classified
        }
        args._validation_waiver_audit_selection = {
            "scope": scope,
            "selected": len(classified),
            "total_waivers": total_waivers,
            "selection_reasons": {path: selection_reasons[path] for path in classified},
        }
        if fallback_reason is not None:
            args._validation_waiver_audit_selection["fallback_reason"] = fallback_reason

    deleted_removed: set[str] = set()
    missing_required: set[str] = set()
    executable_paths: list[Path] = []
    for path, kind in classified.items():
        module = root / path
        if module.is_file():
            executable_paths.append(Path(path))
        elif kind == "removed" and not module.exists() and not module.is_symlink():
            deleted_removed.add(path)
        else:
            missing_required.add(path)

    if partition is None:
        owner_text = f"audit owns all {owned_count} waiver path(s)"
    else:
        assignment = "round-robin" if costs is None else "cost-balanced"
        owner_text = (
            f"partition {partition_key} ({partition['index'] + 1} of "
            f"{partition['count']}, {assignment}) owns {owned_count} of "
            f"{len(all_classified)} waiver path(s)"
        )
    _waiver_partition.write_audit_line(
        f"validation-waivers audit plan: {owner_text}; {len(classified)} "
        f"selected, {len(executable_paths)} to execute"
    )
    executed = (
        _fingerprint_validation_waiver_modules_parallel(
            executable_paths,
            root=root,
            corpus_path=args.corpus_path,
            axiom_rules_path=args.axiom_rules_path,
            axiom_compose_path=_resolve_optional_axiom_compose_path(
                getattr(args, "axiom_compose_path", None)
            ),
            rulespec_dependency_roots=_rulespec_dependency_roots_from_args(args),
            costs=costs,
        )
        if executable_paths
        else []
    )
    executed_by_path = {result["path"]: result for result in executed}

    # Isolated recheck: concurrent fan-out occasionally perturbs a module's
    # outcome (engine subprocesses under load), which would turn a transient
    # flake into a waiver-audit accusation. Any result that disagrees with
    # its ledger expectation is re-executed alone — the module's standalone
    # value is the partition-invariant definition of truth — and only a
    # discrepancy that survives isolation is reported. Real drift and stale
    # waivers survive; load flakes do not.
    def _expectation_met(path: str, kind: str, actual: dict[str, Any]) -> bool:
        if kind == "active":
            expected = head.entries[path].active.fingerprint
            return (not actual["passed"]) and actual["fingerprint"] == expected
        return bool(actual["passed"])

    discrepant = sorted(
        path
        for path, kind in classified.items()
        if path in executed_by_path
        and not _expectation_met(path, kind, executed_by_path[path])
    )
    # Recheck budget: sized for transient flakes (observed ~1 per 3,099
    # modules per run), not for a broadly wrong ledger. Exceeding it means
    # something systemic — a bad ledger, toolchain skew, or load
    # instability — and re-running thousands of modules serially would
    # also blow the hosted-runner window, so fail with one explicit
    # systemic error instead of per-row accusations that isolation never
    # confirmed.
    # A matrix partition is already a bounded slice of the full ledger, so
    # isolating every discrepancy cannot recreate the multi-thousand-module
    # serial timeout this cutoff protects against. Preserve the strict budget
    # for unpartitioned audits, but require exact isolated evidence for every
    # accusation in a partitioned audit.
    recheck_budget = (
        len(executed_by_path)
        if partition is not None
        else max(16, -(-len(executed_by_path) // 100))
    )
    systemic_discrepancy = len(discrepant) > recheck_budget
    if discrepant and not systemic_discrepancy:
        recheck_progress = _waiver_partition.WaiverAuditProgress(
            len(discrepant), prefix=_waiver_partition.RECHECK_LINE_PREFIX
        )
        with _waiver_partition.heartbeat_thread(
            recheck_progress, interval=_waiver_partition.HEARTBEAT_SECONDS
        ):
            rechecked = _fingerprint_validation_waiver_modules(
                [Path(path) for path in discrepant],
                root=root,
                corpus_path=args.corpus_path,
                axiom_rules_path=args.axiom_rules_path,
                axiom_compose_path=_resolve_optional_axiom_compose_path(
                    getattr(args, "axiom_compose_path", None)
                ),
                rulespec_dependency_roots=_rulespec_dependency_roots_from_args(args),
                progress=recheck_progress,
            )
        for result in rechecked:
            result["isolated_recheck"] = True
            executed_by_path[result["path"]] = result

    results: list[dict[str, Any]] = []
    errors: list[str] = []
    if systemic_discrepancy:
        sample = ", ".join(discrepant[:10])
        errors.append(
            "systemic audit discrepancy: "
            f"{len(discrepant)} of {len(executed_by_path)} executed modules "
            f"violate their waiver expectations (isolated-recheck budget is "
            f"{recheck_budget}); refusing per-module accusations that "
            f"isolation never confirmed — first paths: {sample}"
        )

    for path, kind in classified.items():
        if path in deleted_removed:
            results.append(
                {
                    "path": path,
                    "kind": kind,
                    "success": True,
                    "module_deleted": True,
                }
            )
            continue
        if path in missing_required:
            message = f"{path}: declared {kind} waiver module does not exist"
            errors.append(message)
            results.append(
                {
                    "path": path,
                    "kind": kind,
                    "success": False,
                    "error": message,
                }
            )
            continue

        actual = executed_by_path[path]
        result_record = {
            "path": path,
            "kind": kind,
            "passed": actual["passed"],
            "fingerprint": actual["fingerprint"],
            "outcome": actual["outcome"],
        }
        if actual.get("isolated_recheck"):
            result_record["isolated_recheck"] = True
        error: str | None = None
        if kind == "active":
            expected = head.entries[path].active.fingerprint
            result_record["expected_fingerprint"] = expected
            if actual["passed"]:
                error = f"{path}: active validation waiver is stale; module now passes"
            elif actual["fingerprint"] != expected:
                error = (
                    f"{path}: validation failure fingerprint drifted; expected "
                    f"{expected}, got {actual['fingerprint']}"
                )
        elif kind == "pending" and not actual["passed"]:
            error = f"{path}: pending waiver requires the current module to pass"
        elif kind == "removed" and not actual["passed"]:
            error = f"{path}: removed active waiver still has a failing module"
        if systemic_discrepancy and error is not None:
            # The systemic error already fails the audit; per-module
            # accusations that isolation never confirmed are recorded as
            # unverified rather than asserted.
            result_record["success"] = False
            result_record["unverified_discrepancy"] = True
            results.append(result_record)
            continue
        result_record["success"] = error is None
        if error is not None:
            result_record["error"] = error
            errors.append(error)
        results.append(result_record)

    report = {
        "success": not errors,
        "root": str(root),
        "waivers": waiver_path,
        "checked": len(results),
        "results": results,
        "errors": errors,
        "scope": scope,
    }
    if requested_scope == "incremental":
        report.update(
            selected=len(classified),
            total_waivers=total_waivers,
            selection_reasons={path: selection_reasons[path] for path in classified},
        )
        if fallback_reason is not None:
            report["fallback_reason"] = fallback_reason
    if partition is not None:
        report["partition"] = partition
    _print_validation_waiver_audit_report(report, as_json=args.json)
    # Report-only: the selection runs after the full audit has finished and
    # printed, so it cannot change the audit's results, report or exit code.
    if requested_scope != "full":
        shadow_unavailable = "the shadow compares a --scope full audit"
    elif verifier_restate:
        shadow_unavailable = "a verifier restate requires the full audit"
    else:
        shadow_unavailable = None
    _validation_waiver_incremental_shadow(
        args,
        full_report=report,
        select=lambda: _select_incremental(list(classified)),
        unavailable=shadow_unavailable,
    )
    return 0 if report["success"] else 1


# Every path-typed input of `validation-waivers audit` besides `--root` and the
# shadow outputs. The shadow never writes to, or inside, any of them.
_VALIDATION_WAIVER_AUDIT_PATH_INPUTS = (
    "protected_base",
    "changed_paths",
    "corpus_path",
    "axiom_rules_path",
    "axiom_compose_path",
    "rulespec_dependency_root",
)


def _validation_waiver_shadow_partition(args) -> dict[str, Any]:
    """The partition a shadow record belongs to, from the arguments alone."""

    key = getattr(args, "partition_key", None)
    if key is None:
        return {"key": None, "count": 1}
    count: int | None = None
    try:
        keys = json.loads(getattr(args, "partition_keys_json", None) or "null")
        if isinstance(keys, list):
            count = len(keys)
    except ValueError:
        count = None
    return {"key": key, "count": count}


def _validation_waiver_shadow_binding(args) -> dict[str, Any]:
    """What ties a shadow record to one run: revision, inputs and verifier."""

    def digest(value: object) -> str | None:
        if value is None:
            return None
        try:
            return "sha256:" + hashlib.sha256(Path(value).read_bytes()).hexdigest()
        except OSError:
            return None

    head_commit: str | None = None
    root = getattr(args, "root", None)
    if root is not None:
        try:
            # No GIT_* variable (GIT_DIR, GIT_WORK_TREE, ...) may point the
            # probe at another repository.
            completed = subprocess.run(
                ["git", "-C", str(root), "rev-parse", "--show-toplevel", "HEAD"],
                capture_output=True,
                timeout=30,
                check=False,
                env={"PATH": os.environ.get("PATH", os.defpath)},
            )
            lines = completed.stdout.decode("utf-8").splitlines()
            # Only the root's own checkout counts, never an enclosing one.
            if (
                completed.returncode == 0
                and len(lines) == 2
                and os.path.samefile(lines[0], root)
                and re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", lines[1])
            ):
                head_commit = lines[1]
        except (OSError, ValueError, subprocess.SubprocessError):
            # UnicodeDecodeError is a ValueError. Only head_commit is lost.
            head_commit = None
    return {
        "encoder_version": __version__,
        "head_commit": head_commit,
        "github_sha": os.environ.get("GITHUB_SHA"),
        "protected_base_sha256": digest(getattr(args, "protected_base", None)),
        "changed_paths_sha256": digest(getattr(args, "changed_paths", None)),
    }


def _validation_waiver_incremental_shadow(
    args,
    *,
    full_report: dict[str, Any] | None,
    select: Callable[[], WaiverAuditScope] | None = None,
    unavailable: str | None = None,
) -> None:
    """Write the report-only comparison of the incremental selection.

    It runs only when `--incremental-shadow-report` is given. It never raises
    an `Exception` and never changes the audit's exit code: every failure
    becomes an `inconclusive` record, or, if the record cannot be written,
    diagnostic lines. An interrupt or a kill leaves no record; a collector
    must treat a missing record as unsafe.
    """

    record_path = getattr(args, "incremental_shadow_report", None)
    if record_path is None or getattr(args, "_validation_waiver_shadow_done", False):
        return
    args._validation_waiver_shadow_done = True
    record_path = Path(record_path)
    summary_path = getattr(args, "incremental_shadow_summary", None)
    try:
        selection: dict[str, Any] | None = None
        selection_error = unavailable
        seconds: float | None = None
        if selection_error is None and select is None:
            selection_error = "incremental selection was not computed"
        if selection_error is None and select is not None:
            started = time.monotonic()
            try:
                chosen = select()
                selection = {"scope": chosen.scope, "paths": list(chosen.paths)}
                if chosen.fallback_reason is not None:
                    selection["fallback_reason"] = chosen.fallback_reason
            except Exception as error:
                selection_error = f"{type(error).__name__}: {error}"
            seconds = time.monotonic() - started
        record = compare_incremental_shadow(
            full_report=full_report,
            selection=selection,
            selection_error=selection_error,
            selection_seconds=seconds,
            partition=_validation_waiver_shadow_partition(args),
            binding=_validation_waiver_shadow_binding(args),
        )
        if unavailable is not None and not any(
            unavailable in error for error in record["errors"]
        ):
            record["errors"].append(unavailable)
    except Exception as error:
        record = {
            "schema": SHADOW_SCHEMA,
            "verdict": "inconclusive",
            "unsafe": True,
            "report_only": True,
            "partition": _validation_waiver_shadow_partition(args),
            "errors": [f"shadow comparison failed: {type(error).__name__}: {error}"],
        }

    # Never write into the checked repository, over an input of the audit,
    # or through a symbolic link. A refused path leaves the record in the log.
    root = getattr(args, "root", None)
    inputs: list[Path] = []
    for name in _VALIDATION_WAIVER_AUDIT_PATH_INPUTS:
        value = getattr(args, name, None)
        values = value if isinstance(value, (list, tuple)) else [value]
        inputs.extend(Path(item) for item in values if item is not None)
    refused: list[str] = []
    try:
        for target in (record_path, summary_path):
            if target is None:
                continue
            issue = shadow_output_path_issue(
                Path(target), root=None if root is None else Path(root), inputs=inputs
            )
            if issue is not None:
                refused.append(issue)
    except Exception as error:
        refused.append(f"output paths cannot be checked: {error}")
    if refused:
        record = {
            **record,
            "verdict": "inconclusive",
            "unsafe": True,
            "errors": [*record.get("errors", []), *refused],
        }

    line = "validation-waivers " + shadow_summary_line(record)
    if refused:
        line += "; record and summary not written: output path refused"
    else:
        try:
            write_shadow_record(record_path, record)
        except Exception as error:
            line += f"; record not written: {error}"
            try:
                if remove_stale_shadow_record(record_path):
                    line += "; the record of an earlier run at that path was removed"
            except Exception:
                pass
        if summary_path is not None:
            try:
                append_shadow_summary(Path(summary_path), record)
            except Exception as error:
                line += f"; summary not written: {error}"
    try:
        _waiver_partition.write_audit_line(line)
        # The same record in the log, for a run whose record file cannot be
        # written or collected.
        _waiver_partition.write_audit_line(
            "validation-waivers incremental shadow record: "
            + json.dumps(record, sort_keys=True, separators=(",", ":"))
        )
    except Exception:
        pass


def _print_validation_waiver_audit_report(
    report: dict[str, Any],
    *,
    as_json: bool,
) -> None:
    if as_json:
        print(json.dumps(report, indent=2))
        return
    if "selected" in report:
        _print_validation_waiver_selection(report)
    if report["success"]:
        print(f"Validation waiver audit passed ({report['checked']} path(s) checked)")
        return
    print(
        f"Validation waiver audit failed ({len(report['errors'])} error(s))",
        file=sys.stderr,
    )
    for error in report["errors"]:
        print(f"- {error}", file=sys.stderr)


def _print_validation_waiver_selection(report: dict[str, Any], *, stream=None) -> None:
    print(
        f"Audit scope: {report['scope']}; selected {report['selected']} "
        f"of {report['total_waivers']} waiver path(s)",
        file=stream,
    )
    if "fallback_reason" in report:
        print(f"Full audit fallback: {report['fallback_reason']}", file=stream)
    for path, reasons in report["selection_reasons"].items():
        print(f"{path}: {'; '.join(reasons)}", file=stream)


def cmd_validation_waivers(args) -> None:
    """Dispatch strict validation waiver maintenance and audit commands."""
    try:
        command = args.validation_waivers_command
        if command == "fingerprint":
            exit_code = _cmd_validation_waivers_fingerprint(args)
        elif command == "audit":
            exit_code = _cmd_validation_waivers_audit(args)
        elif command == "active-paths":
            exit_code = _cmd_validation_waivers_active_paths(args)
        elif command == "audit-costs":
            exit_code = _cmd_validation_waivers_audit_costs(args)
        else:
            raise ValueError(f"unknown validation-waivers command: {command}")
    except Exception as error:
        _emit_validation_waiver_error(args, error)
        exit_code = 2
        if getattr(args, "validation_waivers_command", None) == "audit":
            _validation_waiver_incremental_shadow(
                args,
                full_report=None,
                unavailable=f"the full audit did not complete: {error}",
            )
    sys.exit(exit_code)


def _money_atom_display_path(file: Path) -> str:
    """Return the canonical checkout-relative path for a RuleSpec module."""
    resolved = file.resolve()
    checkout_root = _canonical_validation_checkout_root(resolved).resolve()
    return resolved.relative_to(checkout_root).as_posix()


def cmd_proof_validate(args):
    """Validate explicit RuleSpec proof trees for one or more files."""
    missing = [file for file in args.files if not file.exists()]
    if missing:
        for file in missing:
            print(f"File not found: {file}")
        sys.exit(1)

    rulespec_files = [file.resolve() for file in args.files]
    for rulespec_file in rulespec_files:
        _canonical_validation_checkout_root(rulespec_file)

    money_atom_files = [
        (
            _money_atom_display_path(rulespec_file),
            rulespec_file.read_text(encoding="utf-8"),
        )
        for rulespec_file in rulespec_files
    ]
    for display_path, content in money_atom_files:
        try:
            payload = yaml.safe_load(content)
        except (yaml.YAMLError, ValueError):
            continue
        identity_issues = find_noncanonical_corpus_citation_path_issues(payload)
        if identity_issues:
            raise ValueError(f"{display_path}: {identity_issues[0]}")

    if getattr(args, "emit_ratchet", False):
        sys.stdout.write(emit_money_atom_ratchet(money_atom_files))
        sys.exit(0)

    money_atoms_only = getattr(args, "money_atoms_only", False)
    require_money_atoms = (
        getattr(args, "require_money_atoms", False) or money_atoms_only
    )
    money_run = None
    if require_money_atoms:
        ratchet = MoneyAtomRatchet.empty()
        ratchet_file = getattr(args, "ratchet_file", None)
        if ratchet_file is not None:
            if not ratchet_file.exists():
                print(f"Ratchet file not found: {ratchet_file}")
                sys.exit(1)
            try:
                ratchet = load_money_atom_ratchet(
                    ratchet_file.read_text(encoding="utf-8")
                )
            except ValueError as exc:
                print(f"Ratchet file invalid: {exc}")
                sys.exit(1)
        money_run = evaluate_money_atoms(money_atom_files, ratchet)

    if money_atoms_only:
        _emit_money_atoms_only(money_run, args.json)
        sys.exit(1 if not money_run.passed else 0)

    corpus_path = Path(args.corpus_path).expanduser()
    releases: dict[Path, LocalCorpusRelease] = {}
    source_text_cache: dict[tuple[str, str], str | None] = {}
    source_error_cache: dict[tuple[str, str], str] = {}

    json_outputs = []
    failed_files = []
    for index, rulespec_file in enumerate(rulespec_files):
        content = money_atom_files[index][1]
        rulespec_root = _canonical_validation_checkout_root(rulespec_file).resolve()
        corpus_release = releases.get(rulespec_root)
        if corpus_release is None:
            corpus_release = load_rulespec_local_corpus_release(
                rulespec_root,
                corpus_path,
            )
            releases[rulespec_root] = corpus_release
        with _authoritative_corpus_scope(corpus_release):
            proof_paths = proof_source_citation_paths(content)
            for citation_path in proof_paths:
                cache_key = (corpus_release.content_sha256, citation_path)
                if cache_key in source_text_cache:
                    continue
                try:
                    source_text_cache[cache_key] = resolve_local_corpus_source(
                        citation_path,
                        corpus_release,
                    ).proof_evidence_text
                except CorpusResolutionError as exc:
                    source_text_cache[cache_key] = None
                    source_error_cache[cache_key] = (
                        "Proof corpus resolution failed for "
                        f"`{citation_path}`: {type(exc).__name__}: {exc}"
                    )
            source_texts = {
                citation_path: source_text_cache[
                    (corpus_release.content_sha256, citation_path)
                ]
                for citation_path in proof_paths
            }
            result = validate_rulespec_proofs(
                content,
                source_texts=source_texts,
            )
            resolution_issues = [
                source_error_cache[(corpus_release.content_sha256, citation_path)]
                for citation_path in proof_paths
                if (corpus_release.content_sha256, citation_path) in source_error_cache
            ]
        if resolution_issues:
            result = ProofValidationResult(
                passed=False,
                issues=[*result.issues, *resolution_issues],
                atoms_checked=result.atoms_checked,
                proof_required=result.proof_required,
            )
        if not result.passed:
            failed_files.append(rulespec_file)

        if args.json:
            entry = {
                "file": str(rulespec_file),
                "passed": result.passed,
                "proof_required": result.proof_required,
                "atoms_checked": result.atoms_checked,
                "issues": result.issues,
            }
            if money_run is not None:
                file_result = money_run.files[index]
                entry["money_atoms"] = {
                    "obligations": file_result.obligation_count,
                    "missing": file_result.missing_count,
                    "missing_atoms": [
                        {
                            "rule": obligation.rule_name,
                            "path": obligation.path,
                            "kind": obligation.kind,
                            "reason": obligation.reason,
                        }
                        for obligation in file_result.report.missing
                    ],
                }
            json_outputs.append(entry)
        else:
            if index:
                print()
            print(f"File: {rulespec_file}")
            print(f"Proofs required: {'yes' if result.proof_required else 'no'}")
            print(f"Atoms checked: {result.atoms_checked}")
            print(f"Result: {'✓ PASSED' if result.passed else '✗ FAILED'}")
            for issue in result.issues:
                print(f"  - {issue}")
            if money_run is not None:
                file_result = money_run.files[index]
                print(
                    f"Money atoms: {file_result.missing_count} missing of "
                    f"{file_result.obligation_count} monetary obligation(s)"
                )
                for obligation in file_result.report.missing:
                    print(
                        f"  - missing money proof atom: rule "
                        f"`{obligation.rule_name}` needs a proof atom at "
                        f"`{obligation.path}` ({obligation.reason})."
                    )

    if args.json:
        if len(args.files) == 1:
            print(json.dumps(json_outputs[0], indent=2))
        else:
            print(json.dumps(json_outputs, indent=2))
    elif failed_files and len(args.files) > 1:
        print(f"\n{len(failed_files)} of {len(args.files)} file(s) failed:")
        for file in failed_files:
            print(f"  - {file}")

    money_atoms_over_budget = False
    if money_run is not None and not args.json:
        money_atoms_over_budget = _report_money_atom_verdict(money_run)
    elif money_run is not None:
        money_atoms_over_budget = not money_run.passed

    sys.exit(1 if (failed_files or money_atoms_over_budget) else 0)


def _emit_money_atoms_only(money_run, as_json: bool) -> None:
    """Report only the money-atom result (base proof validation skipped)."""
    if as_json:
        payload = {
            "money_atoms_only": True,
            "passed": money_run.passed,
            "total_obligations": money_run.total_obligations,
            "total_missing": money_run.total_missing,
            "files": [
                {
                    "file": file_result.path,
                    "obligations": file_result.obligation_count,
                    "missing": file_result.missing_count,
                    "missing_atoms": [
                        {
                            "rule": obligation.rule_name,
                            "path": obligation.path,
                            "kind": obligation.kind,
                            "reason": obligation.reason,
                        }
                        for obligation in file_result.report.missing
                    ],
                }
                for file_result in money_run.files
                if file_result.obligation_count
            ],
        }
        print(json.dumps(payload, indent=2))
        return

    for file_result in money_run.files:
        if not file_result.report.missing:
            continue
        print(f"File: {file_result.path}")
        for obligation in file_result.report.missing:
            print(
                f"  - missing money proof atom: rule "
                f"`{obligation.rule_name}` needs a proof atom at "
                f"`{obligation.path}` ({obligation.reason})."
            )
    _report_money_atom_verdict(money_run)


def _report_money_atom_verdict(money_run) -> bool:
    """Print the money-atom ratchet verdict; return True when over budget."""
    print()
    print(
        f"Money-atom summary: {money_run.total_missing} monetary value(s) "
        f"lack a proof atom citing a provision across "
        f"{money_run.total_obligations} monetary obligation(s)."
    )
    if money_run.passed:
        allowance = (
            money_run.ratchet.total_allowed
            if money_run.ratchet.total_allowed is not None
            else 0
        )
        print(f"Money-atom check: ✓ PASSED (within ratchet allowance of {allowance}).")
        return False

    print("Money-atom check: ✗ FAILED (over ratchet allowance).")
    for path, (found, allowed) in sorted(money_run.over_budget_paths.items()):
        print(f"  - {path}: {found} missing money atoms, ratchet allows {allowed}.")
    if money_run.total_over_budget is not None:
        found, allowed = money_run.total_over_budget
        print(
            f"  - repository total (untracked files): {found} missing money "
            f"atoms, ratchet total_allowed is {allowed}."
        )
    print(
        "  Fix: add `metadata.proof.atoms` citing a provision to the monetary "
        "rules above, or raise the ratchet only for a documented backlog."
    )
    return True


@_rulespec_routing_cache_scope()
def cmd_test(args):
    """Execute companion tests from one exact jurisdiction content root."""
    root = _resolve_explicit_existing_directory(
        args.root,
        label="RuleSpec jurisdiction content root",
    )
    if canonical_rulespec_root_identity(root) is None:
        raise ValueError(
            "--root must be an exact RuleSpec jurisdiction content root "
            "(rulespec-<country>/<jurisdiction>): "
            f"{root}"
        )
    test_files = _discover_rulespec_test_files(args.paths, root=root)
    if not test_files:
        message = f"No RuleSpec companion tests found under {root}"
        if args.json:
            print(
                json.dumps(
                    {
                        "success": False,
                        "root": str(root),
                        "test_files": 0,
                        "cases": 0,
                        "failures": [{"file": None, "case": None, "message": message}],
                    },
                    indent=2,
                )
            )
        else:
            print(message)
        sys.exit(1)

    for test_file in test_files:
        program_file = _rulespec_program_for_test_file(test_file)
        _canonical_validation_checkout_root(program_file)
        canonical_content_root = find_policy_repo_root(program_file)
        if canonical_content_root is None:
            raise ValueError(
                f"RuleSpec module is not inside a canonical country checkout: "
                f"{program_file}"
            )
        canonical_content_root = canonical_content_root.resolve()
        if canonical_content_root != root:
            raise ValueError(
                "--root must be the exact RuleSpec jurisdiction content root: "
                f"{canonical_content_root}"
            )

    axiom_rules_path = _resolve_explicit_existing_directory(
        args.axiom_rules_path,
        label="Axiom rules engine",
    )
    pipeline = ValidatorPipeline(
        policy_repo_path=root,
        axiom_rules_path=axiom_rules_path,
        axiom_compose_path=_resolve_optional_axiom_compose_path(
            getattr(args, "axiom_compose_path", None)
        ),
        local_corpus_release=(
            load_rulespec_local_corpus_release(root, args.corpus_path)
            if args.corpus_path is not None
            else None
        ),
        enable_oracles=False,
        rulespec_dependency_roots=_rulespec_dependency_roots_from_args(args),
    )
    binary = pipeline._axiom_rules_binary()
    rulespec_env = pipeline._rulespec_engine_env()
    rulespec_roots = pipeline._rulespec_compile_roots()

    failures: list[dict[str, str | None]] = []
    case_count = 0
    compiled_count = 0
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        compiled_cache: dict[Path, tuple[Path, dict]] = {}
        for test_file in test_files:
            # Keep resolution state local to this module, as in waiver audits.
            with _rulespec_resolution_cache_scope():
                result = _execute_rulespec_test_file(
                    test_file,
                    binary=binary,
                    pipeline=pipeline,
                    axiom_rules_path=Path(axiom_rules_path),
                    env=rulespec_env,
                    rulespec_roots=rulespec_roots,
                    tmp_path=tmp_path,
                    compiled_cache=compiled_cache,
                    policy_repo_path=root,
                )
            case_count += result["cases"]
            compiled_count += result["compiled"]
            failures.extend(result["failures"])

    payload = {
        "success": not failures,
        "root": str(root),
        "test_files": len(test_files),
        "cases": case_count,
        "compiled_programs": compiled_count,
        "failures": failures,
    }
    if args.json:
        print(json.dumps(payload, indent=2, default=str))
    elif failures:
        print(
            f"RuleSpec companion tests failed: "
            f"{len(failures)} failure(s) across {case_count} case(s)"
        )
        for failure in failures[:50]:
            label = failure.get("file") or "<unknown file>"
            case_name = failure.get("case") or "<unknown case>"
            print(f"- {label} :: {case_name} :: {failure.get('message')}")
        if len(failures) > 50:
            print(f"- ... {len(failures) - 50} more failure(s)")
    else:
        print(
            f"RuleSpec companion tests passed: "
            f"{len(test_files)} file(s), {case_count} case(s)"
        )
    sys.exit(0 if not failures else 1)


_RULESPEC_TEST_DISCOVERY_IGNORED_PARTS = frozenset(
    {
        ".git",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".venv",
        "__pycache__",
        "_axiom",
        "axiom-rules-engine",
        "node_modules",
    }
)


def _discover_rulespec_test_files(paths: list[Path], *, root: Path) -> list[Path]:
    candidates = paths or [root]
    test_files: list[Path] = []
    for candidate in candidates:
        path = Path(candidate)
        if not path.is_absolute():
            path = (root / path).resolve()
        if path.is_dir():
            test_files.extend(
                file
                for file in path.rglob("*.test.yaml")
                if not _is_ignored_rulespec_test_discovery_path(file, root=root)
            )
        elif _is_rulespec_test_file(
            path
        ) and not _is_ignored_rulespec_test_discovery_path(path, root=root):
            test_files.append(path)
    return sorted(set(test_files))


def _is_ignored_rulespec_test_discovery_path(path: Path, *, root: Path) -> bool:
    try:
        parts = path.resolve().relative_to(root.resolve()).parts
    except ValueError:
        parts = path.parts
    return any(part in _RULESPEC_TEST_DISCOVERY_IGNORED_PARTS for part in parts)


def _is_rulespec_test_file(path: Path) -> bool:
    return path.name.endswith(RULESPEC_TEST_FILE_SUFFIX)


def _rulespec_program_for_test_file(path: Path) -> Path:
    if path.name.endswith(".test.yaml"):
        return path.with_name(path.name.removesuffix(".test.yaml") + ".yaml")
    raise ValueError(f"{path} is not a RuleSpec companion test file")


def _execute_rulespec_test_file(
    test_file: Path,
    *,
    binary: Path,
    pipeline: ValidatorPipeline | None = None,
    axiom_rules_path: Path,
    env: dict[str, str],
    rulespec_roots: Sequence[Path],
    tmp_path: Path,
    compiled_cache: dict[Path, tuple[Path, dict]],
    policy_repo_path: Path | None = None,
    execution_capture: object | None = None,
) -> dict:
    failures: list[dict[str, str | None]] = []
    program_file = _rulespec_program_for_test_file(test_file)
    if not program_file.exists():
        return {
            "cases": 0,
            "compiled": 0,
            "failures": [
                {
                    "file": str(test_file),
                    "case": None,
                    "message": f"missing adjacent RuleSpec file {program_file}",
                }
            ],
        }

    cases = _load_rulespec_test_cases(test_file)
    has_refusals = any("expected_refusal" in case for case in cases)
    if has_refusals and execution_capture is None:
        from .harness.same_case_execution import compilation_snapshot

        if pipeline is None or pipeline.local_corpus_release is None:
            raise ValueError("scoped refusals require an authenticated corpus pipeline")
        scoped_pipeline = copy.copy(pipeline)
        scoped_pipeline.require_complete_source_unit = True
        with compilation_snapshot(scoped_pipeline, program_file) as capture:
            from .harness.scoped_execution import adapter

            if capture is None or adapter(capture) is None:
                raise ValueError("scoped refusal snapshot/source binding unavailable")
            snapshot_program = capture.snapshot_root / capture.root_relative
            return _execute_rulespec_test_file(
                snapshot_program.with_name(test_file.name),
                binary=binary,
                pipeline=scoped_pipeline,
                axiom_rules_path=axiom_rules_path,
                env=env,
                rulespec_roots=(capture.snapshot_root,),
                tmp_path=tmp_path,
                compiled_cache={},
                policy_repo_path=capture.snapshot_root / pipeline.policy_repo_path.name,
                execution_capture=capture,
            )
    compiled = (
        None if execution_capture is not None else compiled_cache.get(program_file)
    )
    compiled_count = 0
    if compiled is None:
        if not rulespec_roots:
            raise ValueError("RuleSpec engine compilation requires an explicit root")
        compile_file = (
            _canonical_rulespec_compile_path(program_file, policy_repo_path)
            if policy_repo_path is not None and execution_capture is None
            else program_file
        )
        compiled_path = tmp_path / (_safe_artifact_stem(program_file) + ".json")
        payload = _safe_load_unique_keys(compile_file.read_text())
        module = payload.get("module") if isinstance(payload, dict) else None
        if isinstance(module, dict) and module.get("kind") == "composition":
            if pipeline is None:
                raise ValueError(
                    "composition companion requires an explicit validation pipeline"
                )
            result, _artifact = pipeline._compile_rulespec_to_artifact(
                program_file, compiled_path
            )
        else:
            result = run_rulespec_compile(
                binary=binary,
                program=compile_file,
                rulespec_roots=rulespec_roots,
                output=compiled_path,
                cwd=axiom_rules_path if axiom_rules_path.exists() else None,
                env=env,
            )
        if result.returncode != 0:
            return {
                "cases": 0,
                "compiled": 0,
                "failures": [
                    {
                        "file": str(test_file),
                        "case": None,
                        "message": result.stderr.strip() or result.stdout.strip(),
                    }
                ],
            }
        artifact = json.loads(compiled_path.read_text())
        compiled_cache[program_file] = (compiled_path, artifact)
        compiled = (compiled_path, artifact)
        compiled_count = 1

    compiled_path, artifact = compiled
    if execution_capture is not None:
        execution_capture.compiled(compiled_path)
        from .harness.scoped_execution import context_ready

        if not context_ready(execution_capture):
            raise ValueError("compiled scoped refusal context could not be minted")
    item_policy_repo_path = (
        policy_repo_path or find_policy_repo_root(program_file) or program_file.parent
    )
    parameter_by_id: dict[str, dict] = {}
    for parameter in artifact.get("program", {}).get("parameters", []):
        if not isinstance(parameter, dict) or not parameter.get("id"):
            continue
        for key in _rulespec_public_item_keys(
            parameter,
            policy_repo_path=item_policy_repo_path,
        ):
            parameter_by_id[key] = parameter
    derived_by_id: dict[str, dict] = {}
    for derived in artifact.get("program", {}).get("derived", []):
        if not isinstance(derived, dict) or not derived.get("id"):
            continue
        for key in _rulespec_public_item_keys(
            derived,
            policy_repo_path=item_policy_repo_path,
        ):
            derived_by_id[key] = derived
    derived_ids = set(derived_by_id)
    declared_relation_names = {
        str(relation.get("name"))
        for relation in artifact.get("program", {}).get("relations", [])
        if isinstance(relation, dict) and relation.get("name")
    }
    declared_relation_slots = _rulespec_declared_relation_slots(artifact)

    for index, case in enumerate(cases):
        case_name = str(case.get("name") or f"case_{index}")
        try:
            failures.extend(
                _execute_rulespec_test_case(
                    test_file,
                    case,
                    case_name=case_name,
                    compiled_path=compiled_path,
                    binary=binary,
                    axiom_rules_path=axiom_rules_path,
                    env=env,
                    parameter_by_id=parameter_by_id,
                    derived_ids=derived_ids,
                    derived_by_id=derived_by_id,
                    declared_relation_names=declared_relation_names,
                    declared_relation_slots=declared_relation_slots,
                    compiled_relations=artifact.get("program", {}).get("relations", []),
                    policy_repo_path=item_policy_repo_path,
                    rulespec_roots=rulespec_roots,
                    execution_capture=execution_capture,
                    case_index=index + 1,
                )
            )
        except Exception as error:
            failures.append(
                {"file": str(test_file), "case": case_name, "message": str(error)}
            )

    if execution_capture is not None:
        from .harness.scoped_execution import observation

        if (
            not failures
            and observation(execution_capture.evidence(), program_file.read_text())
            is None
        ):
            failures.append(
                {
                    "file": str(test_file),
                    "case": None,
                    "message": "incomplete fresh scoped execution/refusal pairs",
                }
            )
        if failures:
            execution_capture.records.clear()
            from .harness.scoped_execution import clear_private

            clear_private(execution_capture)
    return {"cases": len(cases), "compiled": compiled_count, "failures": failures}


def _load_rulespec_test_cases(path: Path) -> list[dict]:
    data = yaml.safe_load(path.read_text())
    if isinstance(data, list):
        cases = data
    elif isinstance(data, dict) and isinstance(data.get("cases"), list):
        cases = data["cases"]
    else:
        raise ValueError(f"{path} must contain a case list or a mapping with `cases`")
    invalid = [index for index, case in enumerate(cases) if not isinstance(case, dict)]
    if invalid:
        raise ValueError(f"{path} contains non-mapping test case(s): {invalid}")
    return cases


def _execute_rulespec_test_case(
    test_file: Path,
    case: dict,
    *,
    case_name: str,
    compiled_path: Path,
    binary: Path,
    axiom_rules_path: Path,
    env: dict[str, str],
    parameter_by_id: dict[str, dict],
    derived_ids: set[str],
    derived_by_id: dict[str, dict],
    declared_relation_names: set[str],
    declared_relation_slots: dict[str, tuple[str, ...]],
    compiled_relations: list[dict] | None = None,
    policy_repo_path: Path,
    rulespec_roots: Sequence[Path] = (),
    request_only: bool = False,
    execution_capture: object | None = None,
    case_index: int | None = None,
) -> list[dict[str, str | None]] | dict:
    failures: list[dict[str, str | None]] = []
    period = _rulespec_period_spec(case.get("period", "2026-01"))
    interval = {"start": period["start"], "end": period["end"]}
    root_entity_id = case.get("entity_id") if execution_capture is not None else "case"
    expected = case.get("output") or {}
    refusal_output = None
    if "expected_refusal" in case:
        if request_only or execution_capture is None:
            raise ValueError(
                "refusal requires actual authenticated execution, not request_only"
            )
        from .harness.scoped_execution import refusal_target

        refusal_output = refusal_target(execution_capture, case, case_index)
        if refusal_output is None:
            raise ValueError("invalid scoped refusal case/source identity")
    query_outputs = [refusal_output] if refusal_output is not None else list(expected)
    expected_entities = {
        str(derived_by_id[str(output)].get("entity") or "Case")
        for output in query_outputs
        if str(output) in derived_by_id
    }
    if len(expected_entities) > 1:
        raise ValueError(
            "mixes derived output entities "
            f"({', '.join(sorted(expected_entities))}); put outputs for each "
            "entity in separate test cases."
        )
    query_entity = next(
        (
            str(derived_by_id[str(output)].get("entity") or "Case")
            for output in query_outputs
            if str(output) in derived_by_id
        ),
        "Case",
    )
    executable_directions = executable_relation_directions(
        derived_by_id,
        query_outputs,
        period,
        query_entity,
        declared_relation_slots,
        compiled_relations,
    )
    inputs: list[dict] = []
    relations: list[dict] = []
    flat_inputs: dict[str, object] = {}
    flat_input_records: list[dict] = []
    generated_relation_rows: list[tuple[str, list[str], int, list[dict]]] = []
    generated_table_rows: list[tuple[str, list[str], int, list[dict]]] = []
    occupied_entity_ids = {root_entity_id: {query_entity}}
    module_file = _rulespec_program_for_test_file(test_file)
    input_entities = declared_input_entities(
        module_file,
        (
            str(key)
            for key, value in (case.get("input") or {}).items()
            if not isinstance(value, (dict, list))
        ),
        resolve_reference=lambda key: _rulespec_file_for_absolute_module_ref(
            key,
            policy_repo_path=policy_repo_path,
            rulespec_dependency_roots=rulespec_roots,
        ),
        resolve_import=lambda target, current: _resolve_rulespec_import_file_static(
            target,
            rules_file=current,
            policy_repo_path=(
                policy_repo_path
                if _rulespec_import_prefix_static(target)
                else find_policy_repo_root(current) or policy_repo_path
            ),
            rulespec_dependency_roots=rulespec_roots,
        ),
    )

    related_row_index = 0
    for key, value in (case.get("input") or {}).items():
        key = str(key)
        flat_inputs[key] = value
        if isinstance(value, list) and "#relation." in key:
            relation_name = _rulespec_test_relation_request_name(
                key,
                policy_repo_path=policy_repo_path,
            )
            relation_names = [relation_name]
            if "#relation." in relation_name:
                unqualified_name = relation_name.rsplit("#relation.", 1)[1]
                if (
                    unqualified_name
                    and unqualified_name in declared_relation_names
                    and unqualified_name not in relation_names
                ):
                    relation_names.append(unqualified_name)
            slots = declared_relation_slots.get(
                relation_name
            ) or declared_relation_slots.get(
                unqualified_name if "#relation." in relation_name else relation_name
            )
            current_slot = None
            if slots is not None:
                matching_slots = [
                    slot for slot, entity in enumerate(slots) if entity == query_entity
                ]
                if not matching_slots:
                    raise ValueError(
                        f"relation `{key}` has declared slots {slots!r}, "
                        f"neither of which matches query entity `{query_entity}`"
                    )
                if len(matching_slots) == 1:
                    current_slot = matching_slots[0]
            related_entity = (
                slots[1 - current_slot]
                if slots is not None and current_slot is not None
                else query_entity
                if slots is not None
                else "Entity"
            )
            matches = {
                executable_directions[name]
                for name in relation_names
                if name in executable_directions
            }
            if len(matches) > 1:
                raise ValueError(f"conflicting executable relation aliases for {key}")
            direction = next(iter(matches), None)
            if direction is not None:
                current_slot, executable_entity = direction
                if executable_entity is not None:
                    related_entity = executable_entity
            for local_row_index, row in enumerate(value, 1):
                related_id = (
                    f"{root_entity_id}-{key}-{local_row_index}"
                    if execution_capture is not None
                    else f"related_{related_row_index}"
                )
                related_row_index += 1
                relation_tuple = [related_id, root_entity_id]
                if current_slot == 0:
                    relation_tuple.reverse()
                for current_relation_name in relation_names:
                    relations.append(
                        {
                            "name": current_relation_name,
                            "tuple": relation_tuple,
                            "interval": interval,
                        }
                    )
                if not isinstance(row, dict):
                    failures.append(
                        {
                            "file": str(test_file),
                            "case": case_name,
                            "message": f"relation row for {key} is not a mapping",
                        }
                    )
                    continue
                input_start = len(inputs)
                for row_key, row_value in row.items():
                    inputs.append(
                        {
                            "name": str(row_key),
                            "entity": related_entity,
                            "entity_id": related_id,
                            "interval": interval,
                            "value": _rulespec_scalar_value(row_value),
                        }
                    )
                generated_relation_rows.append(
                    (
                        related_entity,
                        relation_tuple,
                        1 if current_slot == 0 else 0,
                        inputs[input_start:],
                    )
                )
        else:
            input_entity = input_entities.get(key, query_entity)
            record = {
                "name": key,
                "entity": input_entity,
                "entity_id": root_entity_id,
                "interval": interval,
                "value": _rulespec_scalar_value(value),
            }
            inputs.append(record)
            flat_input_records.append(record)

    table_rows_by_entity: dict[str, list[tuple[list[str], dict]]] = {}
    tables = case.get("tables")
    if tables is not None:
        if not isinstance(tables, dict):
            failures.append(
                {
                    "file": str(test_file),
                    "case": case_name,
                    "message": "`tables` must be a mapping",
                }
            )
            return failures
        for table_entity, rows in tables.items():
            table_entity = str(table_entity)
            if not isinstance(rows, list):
                failures.append(
                    {
                        "file": str(test_file),
                        "case": case_name,
                        "message": f"`tables.{table_entity}` must be a list",
                    }
                )
                return failures
            resolved_rows: list[tuple[list[str], dict]] = []
            row_id_keys = {"id", "entity_id", f"{_snake_case(table_entity)}_id"}
            for row_index, row in enumerate(rows, 1):
                if not isinstance(row, dict):
                    failures.append(
                        {
                            "file": str(test_file),
                            "case": case_name,
                            "message": (
                                f"`tables.{table_entity}` row #{row_index} "
                                "must be a mapping"
                            ),
                        }
                    )
                    return failures
                row_id = _rulespec_table_row_entity_id(table_entity, row, row_index)
                row_ids = [row_id]
                resolved_rows.append((row_ids, row))
                explicit_id = any(key in row for key in row_id_keys)
                if explicit_id:
                    occupied_entity_ids.setdefault(row_id, set()).add(table_entity)
                input_start = len(inputs)
                for row_key, row_value in row.items():
                    key = str(row_key)
                    if key in row_id_keys:
                        continue
                    flat_inputs[key] = row_value
                    inputs.append(
                        {
                            "name": key,
                            "entity": table_entity,
                            "entity_id": row_id,
                            "interval": interval,
                            "value": _rulespec_scalar_value(row_value),
                        }
                    )
                if not explicit_id:
                    generated_table_rows.append(
                        (table_entity, row_ids, 0, inputs[input_start:])
                    )
            table_rows_by_entity[table_entity] = resolved_rows

    require_distinct_entity_ids(occupied_entity_ids)
    assign_generated_fixture_ids(generated_table_rows, occupied_entity_ids)
    assign_generated_fixture_ids(generated_relation_rows, occupied_entity_ids)
    flat_entity_ids: dict[str, str] = {}
    for record in flat_input_records:
        input_entity = record["entity"]
        if input_entity not in flat_entity_ids:
            entity_id = flat_input_entity_id(
                input_entity,
                query_entity,
                root_entity_id,
                reserved_entity_ids=(
                    entity_id
                    for entity_id, entities in occupied_entity_ids.items()
                    if entities - {input_entity}
                ),
            )
            flat_entity_ids[input_entity] = entity_id
            occupied_entity_ids.setdefault(entity_id, set()).add(input_entity)
        record["entity_id"] = flat_entity_ids[input_entity]

    parameter_expected = {
        str(key): value
        for key, value in expected.items()
        if str(key) in parameter_by_id
    }
    derived_expected = {
        str(key): value
        for key, value in expected.items()
        if str(key) not in parameter_by_id
    }

    for output, expected_value in ({} if request_only else parameter_expected).items():
        try:
            actual_value = _rulespec_parameter_value(
                parameter_by_id[output], flat_inputs, period["start"]
            )
        except Exception as error:
            failures.append(
                {
                    "file": str(test_file),
                    "case": case_name,
                    "message": f"{output}: {error}",
                }
            )
            continue
        if not _rulespec_scalar_matches(actual_value, expected_value):
            failures.append(
                {
                    "file": str(test_file),
                    "case": case_name,
                    "message": (
                        f"{output}: expected {expected_value!r}, got {actual_value!r}"
                    ),
                }
            )

    derived_queries = [
        output for output in query_outputs if output not in parameter_by_id
    ]
    unknown = [output for output in derived_queries if output not in derived_ids]
    for output in unknown:
        failures.append(
            {
                "file": str(test_file),
                "case": case_name,
                "message": f"unknown executable output {output}",
            }
        )
    derived_expected = {
        output: value
        for output, value in derived_expected.items()
        if output in derived_ids
    }
    derived_queries = [output for output in derived_queries if output in derived_ids]
    if not derived_queries and not request_only:
        return failures

    output_entities = {
        output: str(derived_by_id.get(output, {}).get("entity") or "Case")
        for output in derived_queries
    }
    list_outputs = {
        output
        for output, expected_value in derived_expected.items()
        if isinstance(expected_value, list)
    }
    query_entity = (
        output_entities[next(iter(list_outputs))]
        if list_outputs
        else output_entities.get(next(iter(derived_queries), ""), query_entity)
    )
    if any(output_entities[output] != query_entity for output in list_outputs):
        failures.append(
            {
                "file": str(test_file),
                "case": case_name,
                "message": "row-ordered outputs must use one entity type",
            }
        )
        return failures
    table_rows = table_rows_by_entity.get(query_entity, [])
    query_entity_ids = [root_entity_id]
    if table_rows:
        query_entity_ids = [row_ids[0] for row_ids, _row in table_rows]
        for output in list_outputs:
            expected_value = derived_expected[output]
            if len(expected_value) != len(table_rows):
                failures.append(
                    {
                        "file": str(test_file),
                        "case": case_name,
                        "message": (
                            f"{output}: expected {len(expected_value)} row "
                            f"value(s), but tables.{query_entity} has "
                            f"{len(table_rows)} row(s)"
                        ),
                    }
                )
                return failures
    elif list_outputs:
        failures.append(
            {
                "file": str(test_file),
                "case": case_name,
                "message": (
                    f"row-ordered output list requires `tables.{query_entity}` rows"
                ),
            }
        )
        return failures

    runtime_output_by_expected = {
        output: str(derived_by_id.get(output, {}).get("id") or output)
        for output in derived_queries
    }
    request = {
        "mode": "explain",
        "dataset": {"inputs": inputs, "relations": relations},
        "queries": [
            {
                "entity_id": entity_id,
                "period": period,
                "outputs": list(runtime_output_by_expected.values()),
            }
            for entity_id in query_entity_ids
        ],
    }
    if request_only:
        if failures:
            raise ValueError(json.dumps(failures))
        parameter_outcomes = {}
        for output in parameter_expected:
            try:
                parameter_outcomes[output] = {
                    "value": _rulespec_parameter_value(
                        parameter_by_id[output], flat_inputs, period["start"]
                    )
                }
            except Exception as error:
                parameter_outcomes[output] = {"error": str(error)}
        request["_companion_parameters"] = parameter_outcomes
        return request
    result = subprocess.run(
        [str(binary), "run-compiled", "--artifact", str(compiled_path)],
        input=json.dumps(request),
        capture_output=True,
        text=True,
        timeout=60,
        cwd=str(axiom_rules_path) if axiom_rules_path.exists() else None,
        env=env,
    )
    if refusal_output is not None:
        if failures or not execution_capture.stage_refusal(
            case,
            request,
            result.returncode,
            result.stdout,
            result.stderr,
            binary,
            compiled_path,
            case_index,
        ):
            failures.append(
                {
                    "file": str(test_file),
                    "case": case_name,
                    "message": "execution did not satisfy exact scoped refusal",
                }
            )
        return failures
    if result.returncode != 0:
        message = result.stderr.strip() or result.stdout.strip()
        findings = cross_entity_input_findings(
            message,
            case.get("input") or {},
            input_entities,
            output_entities,
            declared_relation_slots,
        )
        failures.append(
            {
                "file": str(test_file),
                "case": case_name,
                "message": " ".join(
                    [_translate_rulespec_engine_envelope_error(message), *findings]
                ),
            }
        )
        return failures

    if execution_capture is not None:
        from .harness.capital_gift_execution import _unique_json

        response = json.loads(result.stdout, object_pairs_hook=_unique_json)
    else:
        response = json.loads(result.stdout)
    if execution_capture is not None:
        execution_capture.stage(
            case, request, response, binary, compiled_path, case_index
        )
    results = response["results"]
    for output, expected_value in derived_expected.items():
        if isinstance(expected_value, list):
            for row_index, row_expected_value in enumerate(expected_value):
                outputs = results[row_index]["outputs"]
                runtime_output = runtime_output_by_expected[output]
                actual = outputs.get(output) or outputs.get(runtime_output)
                if actual is None:
                    failures.append(
                        {
                            "file": str(test_file),
                            "case": case_name,
                            "message": (
                                f"missing output {output}; got {sorted(outputs)}"
                            ),
                        }
                    )
                elif not _rulespec_output_matches(actual, row_expected_value):
                    failures.append(
                        {
                            "file": str(test_file),
                            "case": case_name,
                            "message": (
                                f"{output}[{row_index}]: expected "
                                f"{row_expected_value!r}, got {actual!r}"
                            ),
                        }
                    )
            continue
        outputs = results[0]["outputs"]
        runtime_output = runtime_output_by_expected[output]
        actual = outputs.get(output) or outputs.get(runtime_output)
        if actual is None:
            failures.append(
                {
                    "file": str(test_file),
                    "case": case_name,
                    "message": f"missing output {output}; got {sorted(outputs)}",
                }
            )
        elif not _rulespec_output_matches(actual, expected_value):
            failures.append(
                {
                    "file": str(test_file),
                    "case": case_name,
                    "message": f"{output}: expected {expected_value!r}, got {actual!r}",
                }
            )
    return failures


def _rulespec_test_relation_request_name(
    key: str,
    *,
    policy_repo_path: Path,
) -> str:
    return key


def _safe_artifact_stem(path: Path) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(path.resolve()))


def _rulespec_period_spec(value) -> dict[str, str]:
    if isinstance(value, dict):
        start = value.get("start")
        end = value.get("end")
        period = {
            "period_kind": str(value.get("period_kind", "period")),
            "start": start.isoformat() if hasattr(start, "isoformat") else str(start),
            "end": end.isoformat() if hasattr(end, "isoformat") else str(end),
        }
        if period["period_kind"] == "custom" and value.get("name") is not None:
            period["name"] = str(value["name"])
        return _validate_rulespec_period_spec(period)
    if isinstance(value, int) or (
        isinstance(value, str) and len(value) == 4 and value.isdigit()
    ):
        year = int(value)
        return _validate_rulespec_period_spec(
            {
                "period_kind": "tax_year",
                "start": f"{year:04d}-01-01",
                "end": f"{year:04d}-12-31",
            }
        )
    if isinstance(value, str) and re.fullmatch(r"\d{4}-\d{2}", value):
        year = int(value[:4])
        month = int(value[5:])
        next_year, next_month = (year + 1, 1) if month == 12 else (year, month + 1)
        next_start = date(next_year, next_month, 1)
        end = date.fromordinal(next_start.toordinal() - 1)
        return _validate_rulespec_period_spec(
            {
                "period_kind": "month",
                "start": f"{year:04d}-{month:02d}-01",
                "end": end.isoformat(),
            }
        )
    if isinstance(value, date):
        return _validate_rulespec_period_spec(
            {
                "period_kind": "day",
                "start": value.isoformat(),
                "end": value.isoformat(),
            }
        )
    raise ValueError(f"unsupported period shorthand: {value!r}")


def _validate_rulespec_period_spec(period: dict[str, str]) -> dict[str, str]:
    period_kind = period["period_kind"]
    if period_kind not in _RULESPEC_ENGINE_PERIOD_KINDS:
        accepted = "|".join(_RULESPEC_ENGINE_PERIOD_KINDS)
        raise ValueError(
            f"period.period_kind: {period_kind!r} is not one of {accepted}"
        )
    return period


_SERDE_ENVELOPE_SCHEMA_ERROR_SIGNATURES = (
    r"unknown variant `[^`]+`, expected [^\r\n]+",
    r"unknown field `[^`]+`, expected [^\r\n]+",
    r"missing field `[^`]+`",
    r"duplicate field `[^`]+`",
    r"invalid type: [^\r\n]+, expected [^\r\n]+",
    r"invalid value: [^\r\n]+, expected [^\r\n]+",
    r"invalid length \d+, expected [^\r\n]+",
)

_SERDE_ENVELOPE_SCHEMA_ERROR = re.compile(
    "|".join(
        f"(?:{signature})" for signature in _SERDE_ENVELOPE_SCHEMA_ERROR_SIGNATURES
    ),
    re.IGNORECASE,
)

_SERDE_JSON_COORDINATES = re.compile(r"[ \t]+at line \d+ column \d+")


def _translate_rulespec_engine_envelope_error(message: str) -> str:
    """Replace internal-JSON coordinates on recognized serde envelope errors."""
    if not _SERDE_ENVELOPE_SCHEMA_ERROR.search(message):
        return message
    cleaned = _SERDE_JSON_COORDINATES.sub("", message)
    if cleaned == message:
        return message
    return (
        f"{cleaned} (the engine envelope is generated; check the companion "
        "fixture fields)"
    )


def _rulespec_scalar_value(value) -> dict:
    if isinstance(value, bool):
        return {"kind": "bool", "value": value}
    if isinstance(value, int):
        return {"kind": "integer", "value": value}
    if isinstance(value, float):
        return {"kind": "decimal", "value": str(value)}
    if isinstance(value, date):
        return {"kind": "date", "value": value.isoformat()}
    if isinstance(value, str):
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            return {"kind": "date", "value": value}
        return {"kind": "text", "value": value}
    raise ValueError(f"unsupported scalar value: {value!r}")


def _rulespec_parameter_value(
    parameter: dict, case_inputs: dict[str, object], period_start: str
) -> dict:
    versions = sorted(
        parameter.get("versions") or [], key=lambda item: str(item["effective_from"])
    )
    chosen = None
    for version in versions:
        if str(version["effective_from"]) <= period_start:
            chosen = version
    if chosen is None:
        if not versions:
            raise KeyError("no parameter versions")
        chosen = versions[0]
    values = chosen.get("values") or {}
    key = "0"
    indexed_by = parameter.get("indexed_by")
    if indexed_by:
        raw_index = _rulespec_case_input_value(case_inputs, indexed_by)
        if raw_index is None:
            raise KeyError(f"missing parameter index input {indexed_by}")
        if isinstance(raw_index, (int, float)) and not isinstance(raw_index, bool):
            key = str(int(raw_index))
        else:
            key = str(raw_index)
    if key not in values:
        raise KeyError(f"missing parameter value key {key}")
    return values[key]


def _rulespec_case_input_value(
    case_inputs: dict[str, object], reference: str
) -> object | None:
    reference = str(reference)
    candidates = [reference]
    fragment = reference.split("#", 1)[-1]
    if not fragment.startswith("input."):
        candidates.append(f"dummy#input.{fragment}")
    for candidate in candidates:
        if candidate in case_inputs:
            return case_inputs[candidate]
    suffix = f"#input.{fragment.removeprefix('input.')}"
    matches = [value for key, value in case_inputs.items() if str(key).endswith(suffix)]
    if len(matches) == 1:
        return matches[0]
    return None


def _rulespec_scalar_matches(actual_value: dict, expected) -> bool:
    kind = actual_value.get("kind")
    value = actual_value.get("value")
    if (
        kind in {"integer", "decimal"}
        and isinstance(expected, (int, float))
        and not isinstance(expected, bool)
    ):
        return rulespec_numeric_values_equal(
            Decimal(str(value)),
            Decimal(str(expected)),
            actual_kind=kind,
            expected_kind="integer" if isinstance(expected, int) else "decimal",
        )
    if kind == "date" and isinstance(expected, date):
        return value == expected.isoformat()
    if isinstance(expected, date):
        expected = expected.isoformat()
    return value == expected


def _rulespec_output_matches(actual: dict, expected) -> bool:
    if actual.get("kind") == "judgment":
        return actual.get("outcome") == expected
    return _rulespec_scalar_matches(actual.get("value") or {}, expected)


def cmd_oracle_coverage(args):
    """Show oracle coverage classification for one canonical checkout."""
    if args.oracle != "policyengine":
        print(f"Unsupported oracle: {args.oracle}")
        sys.exit(2)

    root = _resolve_composition_rulespec_checkout(args.root)
    fail_on_empty = getattr(args, "fail_on_empty", False) is True
    include_program_surfaces = getattr(args, "include_program_surfaces", False) is True
    fail_on_pending_program_surfaces = (
        getattr(args, "fail_on_pending_program_surfaces", False) is True
    )
    fail_on_unvalidated_microcosm_surfaces = (
        getattr(args, "fail_on_unvalidated_populace_surfaces", False) is True
    )
    fail_on_incomplete_comparable = (
        getattr(args, "fail_on_incomplete_comparable", False) is True
    )
    fail_on_stale_pending = getattr(args, "fail_on_stale_pending", False) is True
    fail_on_pending = getattr(args, "fail_on_pending", False) is True
    report = build_policyengine_coverage_report(
        root,
        program=args.program,
        include_program_surfaces=include_program_surfaces,
    )

    # Reclassify declared-pending outputs (oracle-coverage-pending.yaml) from
    # ``unmapped`` to ``pending_classification`` before any pass/fail decision.
    # Production release gates use ``--fail-on-pending`` so a declaration stays
    # visible as debt but cannot substitute for a final oracle disposition.
    try:
        pending_summary = apply_pending_to_report(
            report, load_pending_declarations(root)
        )
    except PendingDeclarationError as error:
        print(f"oracle-coverage-pending error: {error}", file=sys.stderr)
        sys.exit(2)
    stale_pending = list(pending_summary.get("stale") or [])

    unmapped = int(report["status_counts"].get("unmapped", 0))
    pending_classification = int(
        report["status_counts"].get("pending_classification", 0)
    )
    untested_comparable = int(report.get("untested_comparable", 0))
    incomplete_comparable = int(report["status_counts"].get("incomplete_comparable", 0))
    pending_program_surfaces = int(
        (report.get("program_surfaces") or {}).get("active_pending_surfaces", 0)
    )
    unvalidated_microcosm_surfaces = int(
        (report.get("program_surfaces") or {}).get("unvalidated_populace_surfaces", 0)
    )
    # "Nothing to gate": the classifier found no executable outputs at --root. A
    # coverage gate with nothing to classify vacuously satisfies every
    # `--fail-on-*` threshold — 0 unmapped, 0 untested — so it passes without
    # vouching for any oracle parity. That is the residual fail-open behind
    # axiom-encode#1113: a mis-pointed `--root` (or a name-shaped non-checkout)
    # yields an empty report and the gate goes green. `--fail-on-empty` turns an
    # empty report into a loud failure. It is opt-in because a brand-new
    # jurisdiction repo (e.g. rulespec-tz before its first module merges) is
    # legitimately empty, and its push-to-main coverage gate must still pass.
    # Adopt it on whole-repo gates of repos known to carry content. It does NOT
    # help changed-file gates on established repos: there, whole-repo
    # total_outputs stays nonzero even when the changed-file filter matches
    # nothing — that gate must reject an empty post-filter item set instead
    # (tracked follow-up; see PR #1148 discussion).
    #
    # The decision keys off executable outputs ONLY. Program surfaces are the
    # fixed global PolicyEngine variable manifest — independent of --root — so
    # `--include-program-surfaces` attaches a nonzero surface count to *any*
    # root, including an empty one. Counting surfaces here would let global
    # surfaces vouch for root content and reopen the vacuous pass.
    total_outputs = int(report.get("total_outputs", 0))
    no_gateable_content = total_outputs == 0
    should_fail = (
        (args.fail_on_unmapped and unmapped)
        or (fail_on_pending and pending_classification)
        or (args.fail_on_untested_comparable and untested_comparable)
        or (fail_on_incomplete_comparable and incomplete_comparable)
        or (fail_on_stale_pending and stale_pending)
        or (fail_on_empty and no_gateable_content)
        or (
            fail_on_pending_program_surfaces
            and include_program_surfaces
            and pending_program_surfaces
        )
        or (
            fail_on_unvalidated_microcosm_surfaces
            and include_program_surfaces
            and unvalidated_microcosm_surfaces
        )
    )
    if fail_on_empty and no_gateable_content:
        print(
            "oracle-coverage: --fail-on-empty is set but the classifier found no "
            f"executable outputs to gate at {report['root']}. A coverage gate "
            "with nothing to classify cannot vouch for oracle parity; verify "
            "--root is the intended canonical checkout.",
            file=sys.stderr,
        )
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
        sys.exit(1 if should_fail else 0)

    print("PolicyEngine oracle coverage")
    print(f"Root: {report['root']}")
    if args.program:
        print(f"Program: {args.program}")
    print(f"Executable outputs: {report['total_outputs']}")
    print(f"Status: {_format_counter(report['status_counts'])}")
    if pending_summary.get("declared"):
        print(
            "Declared pending classification: "
            f"{len(pending_summary['applied'])} applied of "
            f"{pending_summary['declared']} declared "
            f"({_format_counter(pending_summary['sources'])})"
        )
        if stale_pending:
            print(f"Stale pending declarations ({len(stale_pending)}) — remove them:")
            for row in stale_pending[: args.limit]:
                print(f"  - {row['legal_id']}: {row['reason']}")
    print(f"Untested comparable outputs: {untested_comparable}")
    print(f"Incomplete comparable outputs: {incomplete_comparable}")
    print(f"Programs: {_format_counter(report['program_counts'])}")
    if report.get("program_surfaces"):
        surfaces = report["program_surfaces"]
        print(
            "PolicyEngine program surfaces: "
            f"{surfaces['total_surfaces']} "
            f"status={_format_counter(surfaces['status_counts'])} "
            f"pending={surfaces['pending_surfaces']} "
            f"active_pending={surfaces.get('active_pending_surfaces', 0)} "
            f"unvalidated_microcosm={surfaces.get('unvalidated_populace_surfaces', 0)}"
        )
        print(
            "PolicyEngine surface priorities: "
            f"{_format_counter(surfaces['priority_counts'])}"
        )
        if surfaces.get("populace_validation_counts"):
            print(
                "PolicyEngine Microcosm validation: "
                f"{_format_counter(surfaces['populace_validation_counts'])}"
            )
        policybench = surfaces.get("policybench")
        if policybench:
            print(
                "PolicyBench weights: "
                f"{policybench.get('weighting')} "
                f"snapshot={policybench.get('snapshot')}"
            )
        if surfaces.get("lifecycle_counts"):
            print(
                "PolicyEngine surface lifecycles: "
                f"{_format_counter(surfaces['lifecycle_counts'])}"
            )
    print()

    for repo in report["repos"]:
        print(
            f"{repo['repo']}: "
            f"outputs={repo['total_outputs']} "
            f"status={_format_counter(repo['status_counts'])}"
        )

    unmapped_items = [
        item for item in report["items"] if item.get("status") == "unmapped"
    ]
    if unmapped_items:
        print()
        print(f"Unmapped outputs (first {args.limit}):")
        for item in unmapped_items[: args.limit]:
            print(f"  - {item['legal_id']}")
        if len(unmapped_items) > args.limit:
            print(f"  - ... {len(unmapped_items) - args.limit} more")

    untested_items = [
        item
        for item in report["items"]
        if item.get("status") == "comparable" and not item.get("tested")
    ]
    if untested_items:
        print()
        print(f"Untested comparable outputs (first {args.limit}):")
        for item in untested_items[: args.limit]:
            print(f"  - {item['legal_id']}")
        if len(untested_items) > args.limit:
            print(f"  - ... {len(untested_items) - args.limit} more")

    incomplete_items = [
        item
        for item in report["items"]
        if item.get("status") == "incomplete_comparable"
    ]
    if incomplete_items:
        print()
        print(f"Incomplete comparable outputs (first {args.limit}):")
        for item in incomplete_items[: args.limit]:
            print(f"  - {item['legal_id']}")
            for issue in (item.get("upstream_completeness_issues") or [])[:3]:
                print(f"    - {issue}")
        if len(incomplete_items) > args.limit:
            print(f"  - ... {len(incomplete_items) - args.limit} more")

    program_surfaces = report.get("program_surfaces") or {}
    pending_surface_items = [
        item
        for item in program_surfaces.get("actionable_surfaces")
        or program_surfaces.get("items", [])
        if item.get("axiom_status")
        in {
            "deferred_jurisdiction",
            "pending_oracle_mapping",
            "pending_rulespec_encoding",
            "pending_source_ingestion",
        }
        and item.get("lifecycle", "active") == "active"
    ]
    if pending_surface_items:
        print()
        print(f"Active pending PolicyEngine program surfaces (first {args.limit}):")
        for item in pending_surface_items[: args.limit]:
            state = f" [{item['state']}]" if item.get("state") else ""
            weight = item.get("policybench_household_weight")
            weight_prefix = (
                f"{weight:.2f}% " if isinstance(weight, (int, float)) else ""
            )
            print(
                f"  - {weight_prefix}{item['variable']}{state}: "
                f"{item['axiom_status']} ({item['program_id']})"
            )
        if len(pending_surface_items) > args.limit:
            print(f"  - ... {len(pending_surface_items) - args.limit} more")

    unvalidated_microcosm_items = (report.get("program_surfaces") or {}).get(
        "unvalidated_populace_items"
    ) or []
    if unvalidated_microcosm_items:
        print()
        print(
            "Active wired PolicyEngine program surfaces without Microcosm "
            f"validation (first {args.limit}):"
        )
        for item in unvalidated_microcosm_items[: args.limit]:
            state = f" [{item['state']}]" if item.get("state") else ""
            weight = item.get("policybench_household_weight")
            weight_prefix = (
                f"{weight:.2f}% " if isinstance(weight, (int, float)) else ""
            )
            print(
                f"  - {weight_prefix}{item['variable']}{state}: "
                f"{item.get('populace_validation_status') or 'not_configured'} "
                f"({item['program_id']})"
            )
        if len(unvalidated_microcosm_items) > args.limit:
            print(f"  - ... {len(unvalidated_microcosm_items) - args.limit} more")

    sys.exit(1 if should_fail else 0)


def _resolve_composition_rulespec_checkout(raw_path: Path) -> Path:
    """Resolve an exact country checkout while admitting top-level ProgramSpecs."""

    checkout = _resolve_explicit_existing_directory(
        raw_path,
        label="RuleSpec checkout",
    )
    if not is_composition_policy_repo_root(checkout):
        raise ValueError(
            "RuleSpec checkout must be the exact canonical rulespec-<country> "
            f"checkout; got {checkout}"
        )
    return checkout


def cmd_checks(args):
    """Print the declared validator checks of this encoder version."""
    document = registry_document()
    if args.json or args.out is not None:
        text = json.dumps(document, ensure_ascii=False, indent=2, sort_keys=True)
        if args.out is not None:
            args.out.write_text(text + "\n", encoding="utf-8")
        else:
            print(text)
        return
    print(
        f"{len(document['checks'])} checks, encoder {document['encoder_version']}, "
        f"registry {document['registry_sha256'][:12]}"
    )
    for check in document["checks"]:
        print(f"{check['id']}  [{check['cause']}]  {check['title']}")
