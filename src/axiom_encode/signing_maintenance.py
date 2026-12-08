"""Signing-lane maintenance commands moved out of ``axiom_encode.cli``.

Code-owner protected. This module holds the implementation of the
``retire``, ``migrate-rulespec-paths``, ``verifier-identity``,
``refresh-applied-manifest``, ``bind-source-verification``, ``review-record``,
``manifest-census``, ``migration-inventory``,
``migration-cascade-proof-hashes`` and ``normalize-proof-atom-kinds``
subcommands and the helpers they reach. It is the closure of those handlers
over the former ``cli.py`` top level, moved without edits: nothing here
imports ``axiom_encode.cli``. ``axiom_encode.signing_cli`` registers and
dispatches the subcommands; ``axiom_encode.cli`` imports the names it still
uses from here.
"""

import argparse
import copy
import difflib
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, NamedTuple

# receipt is pinned to an exact version and artifact hashes in uv.lock. Any
# upgrade must rerun this repository's signature tests at the new pin first.
import yaml
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from yaml.nodes import MappingNode, ScalarNode, SequenceNode

from axiom_encode import __version__

from . import validation_waivers as _validation_waivers
from .concepts import (
    auto_repair_test_yaml_canonical_violations,
    load_concept_registry,
    validate_generated_against_registry,
)
from .constants import (
    RULESPEC_ATOMIC_MODULE_ROOTS,
    RULESPEC_FILE_SUFFIX,
    RULESPEC_FILESYSTEM_ROOTS,
    RULESPEC_TEST_FILE_SUFFIX,
)
from .corpus_resolver import (
    AmbiguousCorpusSourceError,
    CorpusDescendantStructureError,
    CorpusLayoutError,
    CorpusResolutionError,
    CorpusRowStructureError,
    CorpusSourceNotFoundError,
    InactiveCorpusSourceError,
    InvalidCorpusReleaseError,
    LocalCorpusRelease,
    UnsafeCorpusPathError,
    read_bounded_regular_file,
    require_canonical_corpus_citation_path,
    resolve_local_corpus_source,
)
from .generalist_review_record import (
    EMPTY_DEFERRED_COMPANION_TEST,
    GENERALIST_REVIEW_FIELD,
    AppliedPair,
    GeneralistReviewState,
    ReviewRequirementRefused,
    applied_pair,
    build_generalist_review_record,
    deferred_module_needs_empty_companion_test,
    review_requirement_refusal,
)
from .harness.evals import (
    ValidationRetryCandidate,
    _preserves_companion_test_cases,
    _rulespec_root_execution_identity,
    resolve_corpus_source_unit,
)
from .harness.proof_validator import (
    find_plural_corpus_citation_path_issues,
)
from .harness.validator_pipeline import (
    _authoritative_rulespec_dependency_scope,
    _normalize_rulespec_dependency_roots,
)
from .legacy_replacement import (
    EXACT_DEPENDENT_TOOL as APPLIED_ENCODING_LEGACY_EXACT_DEPENDENT_TOOL,
)
from .legacy_replacement import (
    LEGACY_MANUAL_OWNER_CLASS as APPLIED_ENCODING_LEGACY_MANUAL_OWNER_CLASS,
)
from .legacy_replacement import (
    LEGACY_OWNER_CLASS as APPLIED_ENCODING_LEGACY_OWNER_CLASS,
)
from .legacy_replacement import (
    RECEIPT_SCHEMA as APPLIED_ENCODING_LEGACY_REPLACEMENT_RECEIPT_SCHEMA,
)
from .legacy_replacement import (
    RECEIPT_SCHEMA_V1 as APPLIED_ENCODING_LEGACY_REPLACEMENT_RECEIPT_SCHEMA_V1,
)
from .legacy_replacement import (
    RECEIPT_SCHEMA_V2 as APPLIED_ENCODING_LEGACY_REPLACEMENT_RECEIPT_SCHEMA_V2,
)
from .legacy_replacement import (
    RECEIPT_SCHEMA_V3 as APPLIED_ENCODING_LEGACY_REPLACEMENT_RECEIPT_SCHEMA_V3,
)
from .legacy_replacement import (
    RECEIPT_SCHEMA_V4 as APPLIED_ENCODING_LEGACY_REPLACEMENT_RECEIPT_SCHEMA_V4,
)
from .legacy_replacement import (
    RECEIPT_SCHEMA_V5 as APPLIED_ENCODING_LEGACY_REPLACEMENT_RECEIPT_SCHEMA_V5,
)
from .legacy_replacement import (
    RECEIPT_SCHEMA_V6 as APPLIED_ENCODING_LEGACY_REPLACEMENT_RECEIPT_SCHEMA_V6,
)
from .legacy_replacement import (
    RECEIPT_SCHEMA_V7 as APPLIED_ENCODING_LEGACY_REPLACEMENT_RECEIPT_SCHEMA_V7,
)
from .legacy_replacement import (
    RETAINED_SUCCESSOR_TOOL as APPLIED_ENCODING_LEGACY_RETAINED_SUCCESSOR_TOOL,
)
from .legacy_replacement import (
    TOOL as APPLIED_ENCODING_LEGACY_REPLACEMENT_TOOL,
)
from .legacy_replacement import (
    LegacyReplacementContract as _LegacyReplacementContract,
)
from .legacy_replacement import (
    receipt_identity_payload,
    receipt_identity_sha256,
    source_bound_dependent_proof_imports,
)
from .proof_hash_migration import (
    apply_proof_hash_cascade,
    build_proof_hash_cascade_plan,
    render_proof_hash_cascade_plan,
)
from .repo_routing import (
    canonical_rulespec_repo_name,
    canonical_rulespec_root_identity,
    is_rulespec_source_checkout_root,
    jurisdiction_subdir_names,
)
from .rulespec_path_migration import (
    MIGRATION_TOOL as APPLIED_ENCODING_PATH_MIGRATION_TOOL,
)
from .rulespec_path_migration import (
    RECEIPT_DIR as APPLIED_ENCODING_PATH_MIGRATION_RECEIPT_DIR,
)
from .rulespec_path_migration import (
    RECEIPT_SCHEMA as APPLIED_ENCODING_PATH_MIGRATION_RECEIPT_SCHEMA,
)
from .rulespec_path_migration import (
    PathMigrationPlanError,
    companion_path,
    exact_reference_replacements,
    load_plan_bytes,
    rewrite_exact_references,
)
from .runtime_attestation import (
    _RUNTIME_ATTESTATION_FILENAME as _RUNTIME_ATTESTATION_FILENAME,
)
from .runtime_attestation import (
    _RUNTIME_ATTESTATION_SCHEMA as _RUNTIME_ATTESTATION_SCHEMA,
)
from .signing_broker import (
    SigningBroker,
    SigningBrokerError,
)
from .signing_cli import (
    resolve_canonical_rulespec_checkout as _resolve_canonical_rulespec_checkout,
)
from .signing_cli import (
    resolve_explicit_existing_directory as _resolve_explicit_existing_directory,
)
from .signing_lane import (
    _APPLY_VALIDATION_SNAPSHOT_ATTR,
    _IMMUTABLE_RULESPEC_SHA256_ATTR,
    _LEGACY_REPLACEMENT_APPLY_MANIFEST_FIELDS,
    _LEGACY_REPLACEMENT_RECEIPT_FIELDS,
    _MANIFEST_ONLY_REFRESH_ATTR,
    _SHA256_HEX_PATTERN,
    _UNRECEIPTED_RETIREMENT_RECEIPT_DIRS,
    APPLIED_ENCODING_DELETED_MARKER,
    APPLIED_ENCODING_ENCODER_BACKENDS,
    APPLIED_ENCODING_GENERATED_BACKENDS,
    APPLIED_ENCODING_LEGACY_REPLACEMENT_RECEIPT_DIR,
    APPLIED_ENCODING_MANIFEST_DIR,
    APPLIED_ENCODING_MANIFEST_SCHEMA,
    APPLIED_ENCODING_MODEL_TOOL,
    APPLIED_ENCODING_RETIRE_TOOL,
    APPLIED_ENCODING_UNRECEIPTED_RETIRE_TOOL,
    APPLY_IDENTITY_SOURCE_TRUSTED_RUNTIME,
    VALIDATION_WAIVER_BINDINGS_FIELD,
    _all_applied_encoding_manifest_paths,
    _all_protected_rulespec_yaml_paths,
    _applied_encoding_manifest_path,
    _applied_encoding_manifest_root_prefix,
    _applied_encoding_manifest_signature_issue,
    _applied_encoding_manifest_verifier,
    _applied_manifest_exact_schema_issues,
    _apply_transaction_file_snapshot,
    _atomic_replace_bytes,
    _build_applied_manifest_file_waiver_bindings,
    _canonical_apply_relative_path,
    _current_guard_encoder_execution_identity,
    _encoder_git_history_admission_issue,
    _encoder_identity_binding_core,
    _enforce_no_apply_collision,
    _ensure_safe_apply_target,
    _generated_result_source_attestation,
    _historical_apply_verifier,
    _historical_artifact_signature_issue,
    _immutable_rulespec_digest_issue,
    _install_apply_transaction,
    _is_protected_rulespec_yaml_path,
    _is_source_checkout_jurisdiction_content_root,
    _isolated_apply_manifest_signer,
    _legacy_destination_predecessor_issues,
    _legacy_replacement_authoritative_map,
    _legacy_replacement_reference_inventory_issues,
    _load_applied_encoding_manifest_entries,
    _load_verified_applied_encoding_manifest_payload,
    _load_verified_path_migration_receipt,
    _manifest_coverage_by_file,
    _manifest_primary_source_verifications,
    _migration_corpus_citations,
    _normalized_manifest_backend,
    _promotion_generalist_review,
    _proof_atoms_from_rule,
    _protected_table_verifies_with_main,
    _read_only_guard_encoder_execution_identity,
    _recover_apply_transaction,
    _relative_generated_output_path,
    _relative_output_to_anchor,
    _require_applied_encoding_manifest_signer,
    _require_applied_manifest_not_shrunk,
    _require_apply_post_install_closure,
    _require_clean_axiom_encode_git_provenance,
    _require_legacy_replacement_clean_checkout,
    _require_unchanged_successful_apply_validation,
    _resolve_optional_axiom_compose_path,
    _result_codex_cli_provenance,
    _result_legacy_replacement_contract,
    _result_replacement_overlay_scope,
    _rulespec_apply_content_root,
    _rulespec_dependency_roots_from_args,
    _rulespec_migration_base_blob,
    _rulespec_migration_base_identity,
    _rulespec_migration_clean_ambient_git,
    _rulespec_migration_git,
    _rulespec_migration_git_bytes,
    _rulespec_migration_tracked_files,
    _rulespec_test_path,
    _run_generated_encoding_overlay_validation,
    _sha256_file,
    _sign_applied_encoding_manifest,
    _source_attestation_binding_issues,
    _source_attestation_structure_issues,
    _source_verification_citation_paths,
    _stamp_generated_source_attestation_for_apply,
    _strict_legacy_replacement_map,
    _target_protected_workflow_toolchain_table,
    _target_uses_per_file_waiver_bindings,
    _unreceipted_retirement_base_issues,
    _unreceipted_retirement_ownership_issues,
    _validated_encoder_producer_floor,
    _validation_waiver_set_for_sha256,
)
from .toolchain import (
    VALIDATION_WAIVER_SET_SHA256_FIELD,
    load_rulespec_local_corpus_release,
    load_rulespec_toolchain,
    local_corpus_release_verification,
    protected_process_signal_active,
    verify_rulespec_validation_waiver_set,
)


def _utc_now_iso() -> str:
    """Render an RFC3339 UTC timestamp without fractional seconds."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _proof_atom_kind_normalization_module_paths(checkout: Path) -> list[Path]:
    """Select primary atomic modules without validating unrelated checkout YAML."""
    modules: list[Path] = []
    country = checkout.name.removeprefix("rulespec-")
    jurisdiction_pattern = re.compile(rf"{re.escape(country)}(?:-[a-z0-9]+)*")
    for child in checkout.iterdir():
        if child.is_symlink() and jurisdiction_pattern.fullmatch(child.name):
            raise ValueError(
                f"RuleSpec jurisdiction root must not be a symlink: {child}"
            )
    jurisdiction_names = jurisdiction_subdir_names(
        checkout, allow_composition_specs=True
    )
    for jurisdiction_name in sorted(jurisdiction_names):
        content_root = checkout / jurisdiction_name
        for root_name in sorted(RULESPEC_ATOMIC_MODULE_ROOTS):
            module_root = content_root / root_name
            if module_root.is_symlink():
                raise ValueError(
                    f"RuleSpec atomic module root must not be a symlink: {module_root}"
                )
            if not module_root.exists():
                continue
            if not module_root.is_dir():
                raise ValueError(
                    f"RuleSpec atomic module root must be a directory: {module_root}"
                )
            for candidate in sorted(module_root.rglob("*")):
                if candidate.is_symlink():
                    raise ValueError(
                        f"RuleSpec atomic module content must not contain symlinks: "
                        f"{candidate}"
                    )
                if (
                    candidate.is_file()
                    and candidate.suffix == RULESPEC_FILE_SUFFIX
                    and not candidate.name.endswith(RULESPEC_TEST_FILE_SUFFIX)
                ):
                    modules.append(candidate)
    return modules


def build_proof_atom_kind_normalization_report(root: Path) -> dict[str, object]:
    """Normalize repairable proof kinds across one canonical RuleSpec checkout."""
    checkout = _resolve_canonical_rulespec_checkout(Path(root))
    modules = _proof_atom_kind_normalization_module_paths(checkout)
    repairs: list[dict[str, object]] = []
    unclassified: list[dict[str, object]] = []
    errors: list[dict[str, str]] = []
    changed_files: set[str] = set()

    for rules_file in modules:
        relative_path = rules_file.relative_to(checkout).as_posix()
        result = _normalize_invalid_proof_atom_kinds_file(rules_file)
        if result.error is not None:
            errors.append({"path": relative_path, "error": result.error})
        if result.repairs:
            changed_files.add(relative_path)
        for repair in result.repairs:
            repairs.append(
                {
                    "path": relative_path,
                    "rule": repair.rule,
                    "atom_index": repair.atom_index,
                    "old_kind": repair.old_kind,
                    "new_kind": repair.new_kind,
                }
            )
        for issue in result.unclassified:
            unclassified.append(
                {
                    "path": relative_path,
                    "rule": issue.rule,
                    "atom_index": issue.atom_index,
                    "kind": "custom",
                    "reason": issue.reason,
                }
            )

    return {
        "root": str(checkout),
        "files_scanned": len(modules),
        "files_changed": len(changed_files),
        "repair_count": len(repairs),
        "unclassified_count": len(unclassified),
        "error_count": len(errors),
        "repairs": repairs,
        "unclassified": unclassified,
        "errors": errors,
    }


def cmd_normalize_proof_atom_kinds(args) -> None:
    """Rewrite only classifiable invalid proof atom kinds in existing modules."""
    try:
        report = build_proof_atom_kind_normalization_report(args.root)
    except ValueError as exc:
        print(f"Proof atom kind normalization error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print("Proof atom kind normalization")
        print(f"Root: {report['root']}")
        print(
            f"Files: {report['files_scanned']} scanned; "
            f"{report['files_changed']} changed"
        )
        print(f"Repairs: {report['repair_count']}")
        for repair in report["repairs"]:
            print(
                f"  {repair['path']}: {repair['rule']}[{repair['atom_index']}]:"
                f"{repair['old_kind']}->{repair['new_kind']}"
            )
        print(f"Unclassified custom atoms: {report['unclassified_count']}")
        for issue in report["unclassified"]:
            print(
                f"  {issue['path']}: {issue['rule']}[{issue['atom_index']}]: "
                f"{issue['reason']}"
            )
        print(f"File errors: {report['error_count']}")
        for error in report["errors"]:
            print(f"  {error['path']}: {error['error']}")

    if report["unclassified_count"] or report["error_count"]:
        sys.exit(1)


def _rulespec_module_paths(checkout: Path) -> list[Path]:
    """Return only atomic modules from one explicit country checkout."""

    checkout = _resolve_canonical_rulespec_checkout(checkout)
    flat_roots = [checkout / root for root in sorted(RULESPEC_ATOMIC_MODULE_ROOTS)]
    invalid_flat_roots = [
        path for path in flat_roots if path.exists() or path.is_symlink()
    ]
    if invalid_flat_roots:
        raise ValueError(
            "RuleSpec checkout contains repository-root atomic content; atomic roots must "
            "live under rulespec-<country>/<jurisdiction>/<content-root>: "
            + ", ".join(str(path) for path in invalid_flat_roots)
        )

    country = checkout.name.removeprefix("rulespec-")
    jurisdiction_pattern = re.compile(rf"{re.escape(country)}(?:-[a-z0-9]+)*")
    modules: list[Path] = []
    for content_root in sorted(checkout.iterdir()):
        if content_root.is_symlink():
            raise ValueError(
                f"RuleSpec checkout content must not contain symlinks: {content_root}"
            )
        root_markers = [
            content_root / root_name
            for root_name in sorted(RULESPEC_FILESYSTEM_ROOTS)
            if (content_root / root_name).exists()
            or (content_root / root_name).is_symlink()
        ]
        if jurisdiction_pattern.fullmatch(content_root.name) is None:
            if root_markers:
                raise ValueError(
                    "RuleSpec content roots must be under a matching direct "
                    f"jurisdiction directory: {content_root}"
                )
            continue
        if not content_root.is_dir():
            raise ValueError(
                "RuleSpec jurisdiction roots must be regular direct directories: "
                f"{content_root}"
            )
        if canonical_rulespec_root_identity(content_root) is None:
            raise ValueError(f"Noncanonical RuleSpec jurisdiction root: {content_root}")
        for candidate in sorted(content_root.rglob("*")):
            if candidate.is_symlink():
                raise ValueError(
                    f"RuleSpec content must not contain symlinks: {candidate}"
                )
            if not candidate.is_file():
                continue
            relative = candidate.relative_to(content_root)
            yaml_like = candidate.suffix.lower() in {".yaml", ".yml"}
            if yaml_like and candidate.suffix != RULESPEC_FILE_SUFFIX:
                raise ValueError(
                    f"RuleSpec content must use the exact .yaml extension: {candidate}"
                )
            if candidate.suffix != RULESPEC_FILE_SUFFIX:
                continue
            if not relative.parts or relative.parts[0] not in RULESPEC_FILESYSTEM_ROOTS:
                raise ValueError(
                    "RuleSpec YAML must be beneath exactly one canonical filesystem "
                    f"root {sorted(RULESPEC_FILESYSTEM_ROOTS)}: {candidate}"
                )
            if relative.parts[0] not in RULESPEC_ATOMIC_MODULE_ROOTS:
                continue
            if candidate.name.endswith(RULESPEC_TEST_FILE_SUFFIX):
                continue
            modules.append(candidate)
    return modules


def _module_corpus_citations(checkout: Path):
    """Yield RuleSpec module paths and declared corpus citations."""
    for path in _rulespec_module_paths(checkout):
        try:
            payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, yaml.YAMLError) as exc:
            yield path, None, "invalid-rulespec", str(exc)
            continue
        if not isinstance(payload, dict) or payload.get("format") != "rulespec/v1":
            yield (
                path,
                None,
                "invalid-rulespec",
                "protected RuleSpec must declare format: rulespec/v1",
            )
            continue
        plural_issues = find_plural_corpus_citation_path_issues(payload)
        if plural_issues:
            yield path, None, "invalid-rulespec", "; ".join(plural_issues)
            continue
        module = payload.get("module")
        verification = (
            module.get("source_verification") if isinstance(module, dict) else None
        )
        if not isinstance(verification, dict):
            yield (
                path,
                None,
                "invalid-rulespec",
                "module.source_verification must be an object",
            )
            continue
        singular = verification.get("corpus_citation_path")
        if not isinstance(singular, str) or not singular:
            yield (
                path,
                None,
                "invalid-rulespec",
                "module.source_verification.corpus_citation_path must be one "
                "non-empty string",
            )
            continue
        try:
            canonical = require_canonical_corpus_citation_path(singular)
        except CorpusResolutionError as exc:
            yield path, None, "invalid-rulespec", str(exc)
            continue
        if canonical != singular:
            yield (
                path,
                None,
                "invalid-rulespec",
                "module.source_verification.corpus_citation_path must be "
                "byte-exact canonical identity",
            )
            continue
        yield path, singular, None, None


def _migration_failure_reason(exc: CorpusResolutionError) -> str:
    if isinstance(exc, AmbiguousCorpusSourceError):
        return "duplicated"
    if isinstance(exc, CorpusLayoutError):
        return "missing-layout"
    if isinstance(exc, InactiveCorpusSourceError):
        return "inactive-only"
    if isinstance(exc, CorpusDescendantStructureError):
        return "malformed-descendants"
    if isinstance(exc, CorpusRowStructureError):
        return exc.reason
    if isinstance(exc, CorpusSourceNotFoundError):
        return "absent"
    return "resolution-error"


def _run_migration_inventory(
    checkouts: list[Path],
    corpus_root: Path,
) -> tuple[list[dict[str, str]], dict[Path, LocalCorpusRelease]]:
    """Run one audit bound to each checkout's pinned release object."""

    corpus = Path(corpus_root).expanduser().resolve()
    failures: list[dict[str, str]] = []
    releases: dict[Path, LocalCorpusRelease] = {}
    for raw_checkout in checkouts:
        checkout = _resolve_canonical_rulespec_checkout(
            Path(raw_checkout),
            label="Migration inventory RuleSpec checkout",
        )
        if checkout in releases:
            raise ValueError(
                f"Migration inventory checkout was supplied more than once: {checkout}"
            )
        release = load_rulespec_local_corpus_release(checkout, corpus)
        releases[checkout] = release
        for module_path, citation, scan_reason, detail in _module_corpus_citations(
            checkout
        ):
            relative = module_path.relative_to(checkout).as_posix()
            if scan_reason is not None:
                continue
            assert citation is not None
            try:
                requested = require_canonical_corpus_citation_path(citation)
                if requested != citation:
                    raise CorpusResolutionError(
                        "corpus citation is not byte-exact canonical identity"
                    )
                resolved = resolve_local_corpus_source(
                    requested,
                    release,
                )
            except InvalidCorpusReleaseError:
                raise
            except CorpusResolutionError as exc:
                failures.append(
                    {
                        "checkout": str(checkout),
                        "module": relative,
                        "citation": citation,
                        "release": release.name,
                        "release_content_sha256": release.content_sha256,
                        "reason": _migration_failure_reason(exc),
                        "detail": f"{type(exc).__name__}: {exc}",
                    }
                )
                continue
            if (
                resolved.release_name != release.name
                or resolved.release_content_sha256 != release.content_sha256
            ):
                raise InvalidCorpusReleaseError(
                    f"Release object {release.name!r} changed during "
                    "migration inventory"
                )
            if resolved.citation_path != requested:
                if not resolved.slice_required:
                    raise CorpusResolutionError(
                        "Resolver returned a different corpus path without an "
                        "attested parent slice"
                    )
                failures.append(
                    {
                        "checkout": str(checkout),
                        "module": relative,
                        "citation": citation,
                        "release": release.name,
                        "release_content_sha256": release.content_sha256,
                        "reason": "parent-slice-dependency",
                        "detail": f"resolved through {resolved.citation_path}",
                    }
                )
    for checkout, release in releases.items():
        final_release = load_rulespec_local_corpus_release(checkout, corpus)
        if final_release.content_sha256 != release.content_sha256:
            raise InvalidCorpusReleaseError(
                f"Release object {release.name!r} changed during migration inventory"
            )
    return failures, releases


def _migration_inventory_report(
    checkouts: list[Path], corpus_root: Path
) -> dict[str, object]:
    """Build the reproducible release-migration census and completeness metadata."""

    failures, releases = _run_migration_inventory(checkouts, corpus_root)
    resolved_checkouts = [
        _resolve_canonical_rulespec_checkout(
            Path(path),
            label="Migration inventory RuleSpec checkout",
        )
        for path in checkouts
    ]
    scanned_modules = 0
    incomplete_rulespec_count = 0
    incomplete_reasons: list[str] = []
    checkout_metadata: list[dict[str, object]] = []
    for checkout in resolved_checkouts:
        module_rows = list(_module_corpus_citations(checkout))
        checkout_module_count = len(_rulespec_module_paths(checkout))
        scanned_modules += checkout_module_count
        if checkout_module_count == 0:
            incomplete_reasons.append(
                f"{checkout}: migration inventory found zero canonical RuleSpec modules"
            )
        for path, _citation, reason, detail in module_rows:
            if reason is not None:
                incomplete_rulespec_count += 1
                incomplete_reasons.append(
                    f"{checkout}:{path.relative_to(checkout)}: {reason}: {detail or ''}"
                )
        rulespec_identity = _rulespec_root_execution_identity(checkout)
        checkout_identity = rulespec_identity["checkout_identity"]
        assert isinstance(checkout_identity, dict)
        checkout_metadata.append(
            {
                "path": str(checkout),
                "checkout_identity": checkout_identity,
                "rulespec_content_sha256": rulespec_identity["content_sha256"],
                "release": releases[checkout].name,
                "release_content_sha256": releases[checkout].content_sha256,
                "release_selector_sha256": releases[checkout].selector_sha256,
            }
        )
        if checkout_identity.get("kind") != "git":
            incomplete_reasons.append(
                f"{checkout}: migration inventory requires a git checkout identity"
            )
    return {
        "failures": failures,
        "count": len(failures),
        "resolution_finding_count": len(failures),
        "scanned_modules": scanned_modules,
        "checkouts": checkout_metadata,
        "releases": {
            str(checkout): {
                "name": release.name,
                "content_sha256": release.content_sha256,
                "selector_sha256": release.selector_sha256,
            }
            for checkout, release in sorted(
                releases.items(), key=lambda item: str(item[0])
            )
        },
        "complete": not incomplete_reasons,
        "incomplete_scan_reasons": incomplete_reasons,
        "incomplete_scan_reason_count": len(incomplete_reasons),
        "incomplete_rulespec_count": incomplete_rulespec_count,
    }


def cmd_migration_inventory(args):
    """Print release-migration failures as JSON or a compact operator table."""
    report = _migration_inventory_report(
        args.checkouts,
        args.corpus_path,
    )
    rows = report["failures"]
    failed = bool(rows) or not report["complete"]
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
        if failed:
            raise SystemExit(1)
        return
    if not report["complete"]:
        print("Migration inventory scan is incomplete.")
        for reason in report["incomplete_scan_reasons"]:
            print(f"- {reason}")
    if not rows and report["complete"]:
        print("No module citation failures under configured release objects.")
        return
    if rows:
        print(
            "CHECKOUT\tMODULE\tCITATION\tRELEASE\tRELEASE_CONTENT_SHA256"
            "\tREASON\tDETAIL"
        )
        for row in rows:
            print(
                "\t".join(
                    row[key]
                    for key in (
                        "checkout",
                        "module",
                        "citation",
                        "release",
                        "release_content_sha256",
                        "reason",
                        "detail",
                    )
                )
            )
        print(f"{len(rows)} module citation failure(s).")
    raise SystemExit(1)


def cmd_migration_cascade_proof_hashes(args) -> int:
    """Audit or apply proof hashes caused by an exact ancestor migration."""
    if args.apply and args.report is None:
        print("--report is required with --apply", file=sys.stderr)
        return 2
    if args.check and args.report is not None:
        print("--report is only valid with --apply", file=sys.stderr)
        return 2
    try:
        plan = build_proof_hash_cascade_plan(args.root, args.base_ref)
        if args.check:
            print(render_proof_hash_cascade_plan(plan, as_json=args.json))
            return 1 if plan.eligible else 0
        payload = apply_proof_hash_cascade(plan, args.report)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        print(f"proof hash cascade failed: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(f"eligible_replacements={payload['eligible_replacements']}")
        print(f"ignored_mismatches={payload['ignored_mismatches']}")
        print(f"applied_files={len(payload['applied_files'])}")
        print(f"report={args.report}")
    return 0


def _historical_manifest_refresh_inputs(
    repo_path: Path,
    rulespec_path_raw: str,
    *,
    signing_broker: SigningBroker,
) -> tuple[Path, Path | None, Path, dict[str, object]]:
    """Admit only unchanged HEAD bytes covered by one historical signature."""

    rulespec_path = Path(rulespec_path_raw)
    roots = tuple(sorted(RULESPEC_ATOMIC_MODULE_ROOTS))
    if (
        rulespec_path.is_absolute()
        or rulespec_path.as_posix() != rulespec_path_raw
        or any(part in {"", ".", ".."} for part in rulespec_path.parts)
        or len(rulespec_path.parts) < 3
        or rulespec_path.parts[1] not in roots
        or rulespec_path.suffix != RULESPEC_FILE_SUFFIX
        or rulespec_path.name.endswith(RULESPEC_TEST_FILE_SUFFIX)
        or not _is_protected_rulespec_yaml_path(rulespec_path, roots=roots)
    ):
        raise ValueError(
            "manifest refresh path must be a canonical checkout-relative primary "
            "RuleSpec module"
        )

    content_root = repo_path / rulespec_path.parts[0]
    if not content_root.is_dir():
        raise ValueError("manifest refresh jurisdiction root is missing")
    manifest_path = repo_path / _applied_encoding_manifest_path(rulespec_path)
    companion_relative = _rulespec_test_path(rulespec_path)
    companion_path = repo_path / companion_relative

    status = subprocess.check_output(
        [
            "git",
            "-C",
            str(repo_path),
            "status",
            "--porcelain=v1",
            "-z",
            "--untracked-files=all",
            "--ignored=matching",
        ]
    )
    if status:
        raise ValueError(
            "manifest refresh requires a completely clean RuleSpec checkout"
        )

    def head_bound_file(relative: Path, *, label: str, max_bytes: int) -> bytes:
        path = repo_path / relative
        try:
            raw = read_bounded_regular_file(
                repo_path,
                path,
                label=label,
                max_bytes=max_bytes,
            )
            head_raw = subprocess.check_output(
                ["git", "-C", str(repo_path), "show", f"HEAD:{relative.as_posix()}"]
            )
        except (OSError, subprocess.CalledProcessError, UnsafeCorpusPathError) as exc:
            raise ValueError(f"{label} must be a regular file tracked at HEAD") from exc
        if raw != head_raw:
            raise ValueError(f"{label} differs from HEAD")
        return raw

    rulespec_raw = head_bound_file(
        rulespec_path,
        label="manifest refresh RuleSpec",
        max_bytes=10 * 1024 * 1024,
    )
    companion_raw = (
        head_bound_file(
            companion_relative,
            label="manifest refresh companion",
            max_bytes=10 * 1024 * 1024,
        )
        if companion_path.exists()
        else None
    )
    manifest_relative = manifest_path.relative_to(repo_path)
    manifest_raw = head_bound_file(
        manifest_relative,
        label="historical apply manifest",
        max_bytes=1024 * 1024,
    )
    try:
        payload = json.loads(manifest_raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("historical apply manifest is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise ValueError("historical apply manifest is not a JSON object")
    issues = _applied_manifest_exact_schema_issues(
        payload,
        manifest_label=manifest_relative.as_posix(),
    )
    signing_broker = _historical_apply_verifier(
        signing_broker,
        repo_path,
        manifest_relative,
        manifest_raw,
        payload,
    )
    signature_issue = _applied_encoding_manifest_signature_issue(
        payload,
        signing_broker,
    )
    if signature_issue:
        issues.append(f"historical apply manifest {signature_issue}")
    if (
        payload.get("tool") != APPLIED_ENCODING_MODEL_TOOL
        or payload.get("backend") not in APPLIED_ENCODING_ENCODER_BACKENDS
    ):
        issues.append("historical apply manifest is not a model apply manifest")
    citation = payload.get("citation")
    if not isinstance(citation, str) or not citation:
        issues.append("historical apply manifest citation is invalid")

    expected_files = {
        rulespec_path.as_posix(): hashlib.sha256(rulespec_raw).hexdigest(),
    }
    if companion_raw is not None:
        expected_files[companion_relative.as_posix()] = hashlib.sha256(
            companion_raw
        ).hexdigest()
    applied_files = payload.get("applied_files")
    actual_files = {
        item.get("path"): item.get("sha256")
        for item in applied_files or []
        if isinstance(item, dict)
        and isinstance(item.get("path"), str)
        and isinstance(item.get("sha256"), str)
    }
    if (
        not isinstance(applied_files, list)
        or len(actual_files) != len(applied_files)
        or actual_files != expected_files
    ):
        issues.append(
            "historical apply manifest does not exclusively cover the exact "
            "current RuleSpec and companion bytes"
        )
    if issues:
        raise ValueError("; ".join(issues))
    return (
        repo_path / rulespec_path,
        companion_path if companion_raw is not None else None,
        manifest_path,
        payload,
    )


def cmd_refresh_applied_manifest(args):
    """Revalidate unchanged historical bytes and replace only their manifest."""

    engine_ref = getattr(args, "axiom_rules_engine_ref", None)
    if (
        not isinstance(engine_ref, str)
        or re.fullmatch(r"[0-9a-f]{40}", engine_ref) is None
    ):
        raise ValueError("manifest refresh requires a full lowercase engine commit SHA")

    repo_path = _resolve_canonical_rulespec_checkout(
        args.repo,
        label="RuleSpec checkout",
    )
    axiom_rules_path = _resolve_explicit_existing_directory(
        args.axiom_rules_path,
        label="Axiom rules engine",
    )
    axiom_compose_path = _resolve_optional_axiom_compose_path(
        getattr(args, "axiom_compose_path", None)
    )
    corpus_path = _resolve_explicit_existing_directory(
        args.corpus_path,
        label="Axiom Corpus",
    )
    dependency_roots = _normalize_rulespec_dependency_roots(
        _rulespec_dependency_roots_from_args(args)
    )
    _recover_apply_transaction(repo_path)
    with _authoritative_rulespec_dependency_scope(dependency_roots):
        with _isolated_apply_manifest_signer(preflight=True) as signing_broker:
            rulespec_file, companion_file, manifest_path, historical = (
                _historical_manifest_refresh_inputs(
                    repo_path,
                    args.rulespec_path,
                    signing_broker=signing_broker,
                )
            )
            citation = str(historical["citation"])
            relative_checkout_path = rulespec_file.relative_to(repo_path)
            content_root = repo_path / relative_checkout_path.parts[0]
            relative_output = Path(*relative_checkout_path.parts[1:])
            local_corpus_release = load_rulespec_local_corpus_release(
                repo_path,
                corpus_path,
            )
            _verifications, rulespec_root = _manifest_primary_source_verifications(
                manifest_root=repo_path,
                applied_files=[
                    rulespec_file,
                    *([companion_file] if companion_file is not None else []),
                ],
            )
            runner = historical.get("runner")
            if (
                not isinstance(runner, str)
                or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", runner) is None
            ):
                raise ValueError("historical apply manifest runner is unsafe")
            before = {
                relative_checkout_path: rulespec_file.read_bytes(),
            }
            if companion_file is not None:
                before[companion_file.relative_to(repo_path)] = (
                    companion_file.read_bytes()
                )

            with tempfile.TemporaryDirectory() as temporary:
                output_root = Path(temporary)
                source_unit = resolve_corpus_source_unit(
                    citation,
                    local_corpus_release,
                )
                normalized_source = source_unit.body.replace("\r\n", "\n").replace(
                    "\r", "\n"
                )
                source_attestation = {
                    **source_unit.source_attestation,
                    "generation_input_sha256": hashlib.sha256(
                        normalized_source.encode("utf-8")
                    ).hexdigest(),
                    "rulespec_root": rulespec_root,
                }
                context_root = output_root / "manifest-refresh-context"
                context_root.mkdir()
                source_text_file = context_root / "source.txt"
                source_text_file.write_text(
                    normalized_source,
                    encoding="utf-8",
                    newline="",
                )
                context_manifest = context_root / "context-manifest.json"
                context_manifest.write_text(
                    json.dumps(
                        {
                            "source_text_file": source_text_file.name,
                            "source_metadata": {
                                "source_attestation": source_attestation,
                            },
                        },
                        indent=2,
                        sort_keys=True,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                generated_file = output_root / runner / relative_output
                generated_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(rulespec_file, generated_file)
                generated_companion = _rulespec_test_path(generated_file)
                if companion_file is not None:
                    shutil.copyfile(companion_file, generated_companion)
                result = argparse.Namespace(
                    output_file=str(generated_file),
                    runner=runner,
                    backend=str(historical["backend"]),
                    model=str(historical["model"]),
                    tool=APPLIED_ENCODING_MODEL_TOOL,
                    citation=citation,
                    generation_prompt_sha256=historical.get("generation_prompt_sha256"),
                    codex_cli_version=historical.get("codex_cli_version"),
                    codex_cli_sha256=historical.get("codex_cli_sha256"),
                    trace_file=None,
                    context_manifest_file=str(context_manifest),
                    context_manifest_sha256=_sha256_file(context_manifest),
                    source_attestation=source_attestation,
                )
                setattr(result, _MANIFEST_ONLY_REFRESH_ATTR, True)
                setattr(
                    result,
                    _IMMUTABLE_RULESPEC_SHA256_ATTR,
                    hashlib.sha256(before[relative_checkout_path]).hexdigest(),
                )
                valid, validation_issues, supplemental_files = (
                    _run_generated_encoding_overlay_validation(
                        result,
                        output_root=output_root,
                        policy_repo_path=content_root,
                        axiom_rules_path=axiom_rules_path,
                        axiom_rules_engine_ref=engine_ref,
                        axiom_compose_path=axiom_compose_path,
                        local_corpus_release=local_corpus_release,
                        rulespec_dependency_roots=dependency_roots,
                        amendment_documents=source_unit.amendment_documents,
                        amendment_source_texts={
                            document.citation_path: document.body
                            for document in source_unit.amendment_documents
                        },
                    )
                )
                if not valid:
                    raise RuntimeError(
                        "unchanged RuleSpec failed current overlay validation: "
                        + "; ".join(validation_issues)
                    )
                if supplemental_files:
                    raise RuntimeError(
                        "manifest-only refresh produced supplemental RuleSpec changes"
                    )
                generated_after = {relative_checkout_path: generated_file.read_bytes()}
                if companion_file is not None:
                    generated_after[companion_file.relative_to(repo_path)] = (
                        generated_companion.read_bytes()
                    )
                if generated_after != before:
                    raise RuntimeError(
                        "manifest-only refresh validation changed RuleSpec bytes"
                    )
                applied = _apply_generated_encoding_result(
                    result,
                    output_root=output_root,
                    policy_repo_path=content_root,
                    corpus_path=corpus_path,
                    run_id=args.run_id,
                    signing_broker=signing_broker,
                )

            after = {
                relative: (repo_path / relative).read_bytes() for relative in before
            }
            if after != before:
                raise RuntimeError("manifest-only refresh changed live RuleSpec bytes")
            expected_manifest = manifest_path.relative_to(repo_path).as_posix()
            changed_records = {
                record
                for record in subprocess.check_output(
                    [
                        "git",
                        "-C",
                        str(repo_path),
                        "status",
                        "--porcelain=v1",
                        "-z",
                        "--untracked-files=all",
                        "--ignored=matching",
                    ]
                ).split(b"\0")
                if record
            }
            if changed_records != {b" M " + os.fsencode(expected_manifest)}:
                changed_paths = {
                    os.fsdecode(record[3:]) if len(record) >= 4 else repr(record)
                    for record in changed_records
                }
                raise RuntimeError(
                    "manifest-only refresh changed paths other than its manifest: "
                    + ", ".join(sorted(changed_paths))
                )
            expected_applied = [rulespec_file]
            if companion_file is not None:
                expected_applied.append(companion_file)
            expected_applied.append(manifest_path)
            if applied != expected_applied:
                # The apply result order is part of the fail-closed publication scope.
                raise RuntimeError(
                    "manifest-only refresh returned an unexpected apply set"
                )
            print(f"refreshed {expected_manifest}")


def _scheduled_dependent_manifest_issue(
    repo_path: Path,
    *,
    primary: str,
    live_hashes: Mapping[str, str],
    signing_broker: SigningBroker | Ed25519PublicKey,
    expected_waiver_set_sha256: str,
    expected_encoder_identity: Mapping[str, str],
    local_corpus_release: LocalCorpusRelease | None = None,
    expected_source_citation: str | None = None,
) -> str | None:
    """Fully verify the fresh v5 manifest that resolves one scheduled group."""

    manifest_path = _applied_encoding_manifest_path(Path(primary))
    try:
        manifest_raw = read_bounded_regular_file(
            repo_path,
            repo_path / manifest_path,
            label="resolved scheduled dependent apply manifest",
            max_bytes=1024 * 1024,
            required_mode=0o644,
        )
        json.loads(manifest_raw.decode("utf-8"))
    except (
        OSError,
        UnsafeCorpusPathError,
        UnicodeError,
        json.JSONDecodeError,
        RecursionError,
    ):
        return "has no readable fresh v5 model manifest"
    verified, _root_prefix, _digest, issues = (
        _load_verified_applied_encoding_manifest_payload(
            repo_path,
            manifest_path.as_posix(),
            signing_broker=signing_broker,
            expected_waiver_set_sha256=expected_waiver_set_sha256,
            expected_encoder_identity=expected_encoder_identity,
            local_corpus_release=local_corpus_release,
        )
    )
    if verified is None or issues:
        return "fresh v5 model manifest failed full verification"
    if (
        verified.get("tool") != APPLIED_ENCODING_MODEL_TOOL
        or verified.get("backend") not in APPLIED_ENCODING_ENCODER_BACKENDS
    ):
        return "resolved manifest is not a fresh model encoding"
    if expected_source_citation is not None:
        attestation = verified.get("source_attestation")
        if (
            not isinstance(attestation, dict)
            or attestation.get("requested_corpus_citation_path")
            != expected_source_citation
        ):
            return "fresh v5 model manifest has the wrong source citation"
    applied_files = verified.get("applied_files")
    actual_hashes = (
        {
            str(item["path"]): str(item["sha256"])
            for item in applied_files
            if isinstance(item, dict)
            and set(item) == {"path", "sha256"}
            and isinstance(item.get("path"), str)
            and isinstance(item.get("sha256"), str)
        }
        if isinstance(applied_files, list)
        else {}
    )
    if any(actual_hashes.get(path) != digest for path, digest in live_hashes.items()):
        return "fresh v5 model manifest does not bind every resolved file"
    return None


def _legacy_replacement_pending_paths(
    repo_path: Path,
    *,
    local_corpus_release: LocalCorpusRelease | None = None,
) -> list[str]:
    """Return signed-replacement scheduled files still at their bound base bytes."""

    pending: list[str] = []
    manifest_root = repo_path / APPLIED_ENCODING_MANIFEST_DIR
    candidates: list[tuple[str, dict[str, object], bytes]] = []
    if manifest_root.is_dir():
        for manifest_path in sorted(manifest_root.rglob("*.json")):
            manifest_label = manifest_path.relative_to(repo_path).as_posix()
            try:
                manifest_raw = read_bounded_regular_file(
                    repo_path,
                    manifest_path,
                    label="legacy replacement pending-state manifest",
                    max_bytes=4 * 1024 * 1024,
                    required_mode=0o644,
                )
                payload = json.loads(manifest_raw.decode("utf-8"))
            except (
                OSError,
                UnsafeCorpusPathError,
                UnicodeError,
                json.JSONDecodeError,
                RecursionError,
            ):
                continue
            if (
                not isinstance(payload, dict)
                or payload.get("tool") != APPLIED_ENCODING_LEGACY_REPLACEMENT_TOOL
            ):
                continue
            candidates.append((manifest_label, payload, manifest_raw))
    receipt_root = repo_path / APPLIED_ENCODING_LEGACY_REPLACEMENT_RECEIPT_DIR
    receipt_candidates = (
        sorted(receipt_root.rglob("*.json")) if receipt_root.is_dir() else []
    )
    if not candidates and not receipt_candidates:
        return pending
    try:
        signing_broker = _applied_encoding_manifest_verifier()
    except SigningBrokerError:
        signing_broker = None
    if signing_broker is None:
        return sorted(
            {
                *[f"invalid:{label}" for label, _payload, _raw in candidates],
                *[
                    f"invalid:{path.relative_to(repo_path).as_posix()}"
                    for path in receipt_candidates
                ],
            }
        )
    bound_receipts: set[Path] = set()
    for manifest_label, payload, manifest_raw in candidates:
        if (
            set(payload) != _LEGACY_REPLACEMENT_APPLY_MANIFEST_FIELDS
            or _historical_artifact_signature_issue(
                payload, signing_broker, repo_path, manifest_label, manifest_raw
            )
        ):
            pending.append(f"invalid:{manifest_label}")
            continue
        binding = payload.get("replacement")
        receipt_path = (
            binding.get("receipt_path") if isinstance(binding, dict) else None
        )
        receipt_relative = (
            Path(receipt_path) if isinstance(receipt_path, str) else Path()
        )
        if (
            not isinstance(binding, dict)
            or set(binding)
            != {
                "receipt_path",
                "receipt_sha256",
                "legacy_manifest_path",
                "legacy_manifest_sha256",
            }
            or not isinstance(receipt_path, str)
            or receipt_relative.is_absolute()
            or receipt_relative.as_posix() != receipt_path
            or receipt_relative.parent
            != APPLIED_ENCODING_LEGACY_REPLACEMENT_RECEIPT_DIR
            or receipt_relative.suffix != ".json"
            or any(part in {"", ".", ".."} for part in receipt_relative.parts)
        ):
            pending.append(f"invalid:{manifest_label}")
            continue
        try:
            receipt_raw = read_bounded_regular_file(
                repo_path,
                repo_path / receipt_relative,
                label="legacy replacement pending-state receipt",
                max_bytes=4 * 1024 * 1024,
                required_mode=0o644,
            )
            receipt = json.loads(receipt_raw.decode("utf-8"))
        except (
            OSError,
            UnsafeCorpusPathError,
            UnicodeError,
            json.JSONDecodeError,
            RecursionError,
        ):
            pending.append(f"invalid:{manifest_label}")
            continue
        if (
            not isinstance(receipt, dict)
            or set(receipt) != _LEGACY_REPLACEMENT_RECEIPT_FIELDS
            or receipt.get("schema_version")
            not in {
                APPLIED_ENCODING_LEGACY_REPLACEMENT_RECEIPT_SCHEMA_V1,
                APPLIED_ENCODING_LEGACY_REPLACEMENT_RECEIPT_SCHEMA_V2,
                APPLIED_ENCODING_LEGACY_REPLACEMENT_RECEIPT_SCHEMA_V3,
                APPLIED_ENCODING_LEGACY_REPLACEMENT_RECEIPT_SCHEMA_V4,
                APPLIED_ENCODING_LEGACY_REPLACEMENT_RECEIPT_SCHEMA_V5,
                APPLIED_ENCODING_LEGACY_REPLACEMENT_RECEIPT_SCHEMA_V6,
                APPLIED_ENCODING_LEGACY_REPLACEMENT_RECEIPT_SCHEMA_V7,
                APPLIED_ENCODING_LEGACY_REPLACEMENT_RECEIPT_SCHEMA,
            }
            or receipt.get("tool") != APPLIED_ENCODING_LEGACY_REPLACEMENT_TOOL
            or hashlib.sha256(receipt_raw).hexdigest() != binding.get("receipt_sha256")
            or _historical_artifact_signature_issue(
                receipt, signing_broker, repo_path, receipt_relative, receipt_raw
            )
        ):
            pending.append(f"invalid:{manifest_label}")
            continue
        replacement = receipt.get("replacement") if isinstance(receipt, dict) else None
        receipt_model_manifest = receipt.get("replacement_manifest")
        scheduled = (
            replacement.get("scheduled_dependents")
            if isinstance(replacement, dict)
            else None
        )
        repository = receipt.get("repository")
        execution = receipt.get("validation_execution")
        expected_encoder_identity = (
            execution.get("axiom_encode") if isinstance(execution, dict) else None
        )
        if (
            not isinstance(repository, dict)
            or set(repository) != {"base_commit", "head_commit", "base_tree"}
            or not isinstance(repository.get("base_commit"), str)
            or re.fullmatch(r"[0-9a-f]{40}", repository["base_commit"]) is None
            or repository.get("head_commit") != repository["base_commit"]
            or not isinstance(repository.get("base_tree"), str)
            or re.fullmatch(r"[0-9a-f]{40}", repository["base_tree"]) is None
            or not isinstance(expected_encoder_identity, dict)
            or not isinstance(receipt_model_manifest, dict)
            or replacement.get("live_files")
            != receipt_model_manifest.get("applied_files")
            or not isinstance(scheduled, list)
        ):
            pending.append(f"invalid:{manifest_label}")
            continue
        base_commit = str(repository["base_commit"])
        try:
            actual_base_tree = _rulespec_migration_git(
                repo_path,
                "rev-parse",
                f"{base_commit}^{{tree}}",
            ).strip()
        except RuntimeError:
            pending.append(f"invalid:{manifest_label}")
            continue
        if actual_base_tree != repository["base_tree"]:
            pending.append(f"invalid:{manifest_label}")
            continue
        authoritative_replacements, authority_issues = (
            _legacy_replacement_authoritative_map(
                repo_path,
                base_commit=base_commit,
                manifest_label=manifest_label,
                legacy=receipt.get("legacy"),
                replacement=replacement,
            )
        )
        if authoritative_replacements is None or authority_issues:
            pending.append(f"invalid:{manifest_label}")
            continue
        if receipt.get("schema_version") in {
            APPLIED_ENCODING_LEGACY_REPLACEMENT_RECEIPT_SCHEMA_V3,
            APPLIED_ENCODING_LEGACY_REPLACEMENT_RECEIPT_SCHEMA_V4,
            APPLIED_ENCODING_LEGACY_REPLACEMENT_RECEIPT_SCHEMA_V5,
            APPLIED_ENCODING_LEGACY_REPLACEMENT_RECEIPT_SCHEMA_V6,
            APPLIED_ENCODING_LEGACY_REPLACEMENT_RECEIPT_SCHEMA_V7,
            APPLIED_ENCODING_LEGACY_REPLACEMENT_RECEIPT_SCHEMA,
        } and _legacy_destination_predecessor_issues(
            repo_path,
            base_commit=base_commit,
            authoritative_replacements=authoritative_replacements,
            legacy=receipt.get("legacy"),
            replacement=replacement,
        ):
            pending.append(f"invalid:{manifest_label}")
            continue
        inventory_issues = _legacy_replacement_reference_inventory_issues(
            repo_path,
            base_commit=base_commit,
            authoritative_replacements=authoritative_replacements,
            legacy=receipt.get("legacy"),
            replacement=replacement,
            allow_pending_scheduled=True,
        )
        if inventory_issues:
            pending.append(f"invalid:{manifest_label}")
            continue
        bound_receipts.add(receipt_relative)
        seen_primaries: set[str] = set()
        seen_files: set[str] = set()
        for dependent in scheduled:
            source_bound_citation = (
                dependent.get("source_citation")
                if isinstance(dependent, dict)
                else None
            )
            source_bound = source_bound_citation is not None
            if (
                not isinstance(dependent, dict)
                or set(dependent)
                != (
                    {"primary", "files", "source_citation"}
                    if source_bound
                    else {"primary", "files"}
                )
                or not isinstance(dependent.get("primary"), str)
                or not isinstance(dependent.get("files"), list)
                or not dependent["files"]
                or (
                    source_bound
                    and (
                        replacement.get("source") != replacement.get("destination")
                        or not isinstance(source_bound_citation, str)
                        or not source_bound_citation
                        or len(dependent["files"]) != 1
                    )
                )
            ):
                pending.append(f"invalid:{manifest_label}")
                continue
            primary = str(dependent["primary"])
            primary_path = Path(primary)
            files = dependent["files"]
            if (
                primary in seen_primaries
                or primary_path.is_absolute()
                or primary_path.as_posix() != primary
                or any(part in {"", ".", ".."} for part in primary_path.parts)
                or not _is_protected_rulespec_yaml_path(
                    primary_path,
                    roots=tuple(sorted(RULESPEC_ATOMIC_MODULE_ROOTS)),
                )
                or primary_path.name.endswith(RULESPEC_TEST_FILE_SUFFIX)
            ):
                pending.append(f"invalid:{manifest_label}")
                continue
            seen_primaries.add(primary)
            group_pending: list[str] = []
            group_live_hashes: dict[str, str] = {}
            group_invalid = False
            for evidence in files:
                if (
                    not isinstance(evidence, dict)
                    or set(evidence) != {"path", "before_sha256", "replacements"}
                    or not isinstance(evidence.get("path"), str)
                    or not isinstance(evidence.get("before_sha256"), str)
                    or not isinstance(evidence.get("replacements"), list)
                    or (not evidence["replacements"] and not source_bound)
                ):
                    group_invalid = True
                    continue
                path = str(evidence["path"])
                before = str(evidence["before_sha256"])
                live_relative = Path(path)
                if (
                    path in seen_files
                    or live_relative.is_absolute()
                    or live_relative.as_posix() != path
                    or any(part in {"", ".", ".."} for part in live_relative.parts)
                    or _SHA256_HEX_PATTERN.fullmatch(before) is None
                    or live_relative not in {primary_path, companion_path(primary_path)}
                    or (
                        source_bound
                        and (
                            live_relative != primary_path
                            or evidence["replacements"] != []
                        )
                    )
                ):
                    group_invalid = True
                    continue
                seen_files.add(path)
                replacements = evidence["replacements"]
                if (
                    not source_bound
                    and _strict_legacy_replacement_map(replacements) is None
                ):
                    group_invalid = True
                    continue
                try:
                    base_raw = _rulespec_migration_base_blob(
                        repo_path,
                        base_commit,
                        live_relative,
                    )
                    if source_bound:
                        source_path = Path(str(replacement["source"]))
                        old_primary_raw = _rulespec_migration_base_blob(
                            repo_path, base_commit, source_path
                        )
                        source_bound_dependent_proof_imports(
                            base_raw,
                            primary=source_path,
                            primary_sha256=hashlib.sha256(old_primary_raw).hexdigest(),
                            source_citation=source_bound_citation,
                        )
                        base_counts = []
                    else:
                        _base_rewritten, base_counts = rewrite_exact_references(
                            base_raw,
                            authoritative_replacements,
                        )
                except (RuntimeError, PathMigrationPlanError, ValueError):
                    group_invalid = True
                    continue
                if (
                    hashlib.sha256(base_raw).hexdigest() != before
                    or list(base_counts) != replacements
                ):
                    group_invalid = True
                    continue
                try:
                    live_raw = read_bounded_regular_file(
                        repo_path,
                        repo_path / live_relative,
                        label="legacy replacement scheduled dependent",
                        max_bytes=16 * 1024 * 1024,
                        required_mode=0o644,
                    )
                except (OSError, UnsafeCorpusPathError):
                    group_invalid = True
                    continue
                live_sha256 = hashlib.sha256(live_raw).hexdigest()
                if live_sha256 == before:
                    group_pending.append(path)
                    continue
                try:
                    if source_bound:
                        new_primary_raw = read_bounded_regular_file(
                            repo_path,
                            repo_path / source_path,
                            label="source-bound primary live file",
                            max_bytes=16 * 1024 * 1024,
                            required_mode=0o644,
                        )
                        source_bound_dependent_proof_imports(
                            live_raw,
                            primary=source_path,
                            primary_sha256=hashlib.sha256(new_primary_raw).hexdigest(),
                            source_citation=source_bound_citation,
                        )
                        remaining = ()
                    else:
                        _rewritten, remaining = rewrite_exact_references(
                            live_raw, authoritative_replacements
                        )
                except (
                    OSError,
                    UnsafeCorpusPathError,
                    PathMigrationPlanError,
                    ValueError,
                ):
                    remaining = ({"invalid": True},)
                if remaining:
                    group_invalid = True
                    continue
                group_live_hashes[path] = live_sha256
            if group_pending and group_live_hashes:
                group_invalid = True
            if group_invalid:
                pending.append(f"invalid:{primary}")
                continue
            if group_pending:
                pending.extend(group_pending)
                continue
            manifest_issue = _scheduled_dependent_manifest_issue(
                repo_path,
                primary=primary,
                live_hashes=group_live_hashes,
                signing_broker=signing_broker,
                expected_waiver_set_sha256=str(
                    payload.get(VALIDATION_WAIVER_SET_SHA256_FIELD) or ""
                ),
                expected_encoder_identity=expected_encoder_identity,
                local_corpus_release=local_corpus_release,
                expected_source_citation=(
                    source_bound_citation if source_bound else None
                ),
            )
            if manifest_issue:
                pending.append(f"invalid:{primary}")
    for receipt_path in receipt_candidates:
        receipt_label = receipt_path.relative_to(repo_path).as_posix()
        receipt_relative = Path(receipt_label)
        try:
            receipt_raw = read_bounded_regular_file(
                repo_path,
                receipt_path,
                label="legacy replacement receipt census",
                max_bytes=4 * 1024 * 1024,
                required_mode=0o644,
            )
            receipt = json.loads(receipt_raw.decode("utf-8"))
        except (
            OSError,
            UnsafeCorpusPathError,
            UnicodeError,
            json.JSONDecodeError,
            RecursionError,
        ):
            pending.append(f"invalid:{receipt_label}")
            continue
        if (
            receipt_relative.parent != APPLIED_ENCODING_LEGACY_REPLACEMENT_RECEIPT_DIR
            or _SHA256_HEX_PATTERN.fullmatch(receipt_relative.stem) is None
            or not isinstance(receipt, dict)
            or set(receipt) != _LEGACY_REPLACEMENT_RECEIPT_FIELDS
            or receipt.get("schema_version")
            not in {
                APPLIED_ENCODING_LEGACY_REPLACEMENT_RECEIPT_SCHEMA_V1,
                APPLIED_ENCODING_LEGACY_REPLACEMENT_RECEIPT_SCHEMA_V2,
                APPLIED_ENCODING_LEGACY_REPLACEMENT_RECEIPT_SCHEMA_V3,
                APPLIED_ENCODING_LEGACY_REPLACEMENT_RECEIPT_SCHEMA_V4,
                APPLIED_ENCODING_LEGACY_REPLACEMENT_RECEIPT_SCHEMA_V5,
                APPLIED_ENCODING_LEGACY_REPLACEMENT_RECEIPT_SCHEMA_V6,
                APPLIED_ENCODING_LEGACY_REPLACEMENT_RECEIPT_SCHEMA_V7,
                APPLIED_ENCODING_LEGACY_REPLACEMENT_RECEIPT_SCHEMA,
            }
            or receipt.get("tool") != APPLIED_ENCODING_LEGACY_REPLACEMENT_TOOL
            or _historical_artifact_signature_issue(
                receipt, signing_broker, repo_path, receipt_relative, receipt_raw
            )
            or receipt_relative not in bound_receipts
        ):
            pending.append(f"invalid:{receipt_label}")
    return sorted(set(pending))


def _manifest_census(
    repo_path: Path,
    *,
    roots: tuple[str, ...],
    expected_encoder_checkout: Path | None = None,
    local_corpus_release: LocalCorpusRelease | None = None,
) -> dict[str, object]:
    """Compute model-generated and unmanifested rule-file counts.

    A file is ``encoder`` when a signature-valid manifest with a genuine
    encoder backend (codex/openai/claude) records its current sha256;
    otherwise it is ``unmanifested``. Legacy and unknown manifest backends are
    invalid under the v5 hard cut and never receive a compatibility census
    category. Companion ``.test.yaml`` files are counted alongside their main
    rule file.
    """
    repo_path = _resolve_canonical_rulespec_checkout(repo_path)
    pending_legacy = _legacy_replacement_pending_paths(
        repo_path,
        local_corpus_release=local_corpus_release,
    )
    if pending_legacy:
        raise RuntimeError(
            "manifest census is unavailable while a signed legacy replacement "
            "has scheduled dependents pending: " + ", ".join(pending_legacy)
        )
    _rulespec_module_paths(repo_path)
    protected = _all_protected_rulespec_yaml_paths(repo_path, roots=roots)
    manifest_paths = _all_applied_encoding_manifest_paths(repo_path, roots=roots)
    surviving = [path for path in manifest_paths if (repo_path / path).exists()]
    try:
        expected_encoder_identity = _read_only_guard_encoder_execution_identity(
            expected_encoder_checkout
        )
    except RuntimeError:
        if expected_encoder_checkout is not None:
            raise
        entries, coverage = {}, {}
    else:
        path_migration_receipt_proof_cache: dict[tuple[str, str], tuple[str, ...]] = {}
        entries, _issues = _load_applied_encoding_manifest_entries(
            repo_path,
            surviving,
            roots=roots,
            local_corpus_release=local_corpus_release,
            expected_encoder_identity=expected_encoder_identity,
            path_migration_receipt_proof_cache=(path_migration_receipt_proof_cache),
        )
        coverage = _manifest_coverage_by_file(
            repo_path,
            surviving,
            roots=roots,
            local_corpus_release=local_corpus_release,
            expected_encoder_identity=expected_encoder_identity,
            path_migration_receipt_proof_cache=(path_migration_receipt_proof_cache),
        )
    encoder = unmanifested = 0
    unmanifested_paths: list[str] = []
    for path in protected:
        current = repo_path / path
        expected_hashes = entries.get(path)
        covered = bool(
            expected_hashes
            and current.exists()
            and APPLIED_ENCODING_DELETED_MARKER not in expected_hashes
            and _sha256_file(current) in expected_hashes
        )
        if covered and any(
            record["is_generated"] is True for record in coverage.get(path, [])
        ):
            encoder += 1
        else:
            unmanifested += 1
            unmanifested_paths.append(path)
    total = len(protected)
    encoder_pct = round(100.0 * encoder / total, 1) if total else 0.0
    return {
        "repo": _repo_census_label(repo_path),
        "roots": list(roots),
        "total": total,
        "encoder": encoder,
        "unmanifested": unmanifested,
        "encoder_pct": encoder_pct,
        "unmanifested_paths": unmanifested_paths,
    }


def _repo_census_label(repo_path: Path) -> str:
    return canonical_rulespec_repo_name(repo_path) or repo_path.name


def _manifest_census_badge(census: dict[str, object]) -> dict[str, object]:
    """Render a Shields endpoint badge JSON for the encoder-generated share."""
    pct = census.get("encoder_pct", 0.0)
    total = census.get("total", 0)
    if not total:
        color = "lightgrey"
    elif isinstance(pct, (int, float)) and pct >= 90:
        color = "brightgreen"
    elif isinstance(pct, (int, float)) and pct >= 50:
        color = "yellow"
    else:
        color = "orange"
    return {
        "schemaVersion": 1,
        "label": "encoder-generated",
        "message": f"{pct}% ({census.get('encoder', 0)}/{total})",
        "color": color,
    }


def cmd_bind_source_verification(args) -> int:
    """Bind one existing candidate module to its resolver-attested source."""

    try:
        local_roots = _local_verification_encode_roots(args)
        if local_roots is None:
            return _bind_source_verification_in_checkout(args)
        with local_corpus_release_verification(
            local_roots.corpus_release_public_key,
            retired_public_keys=local_roots.retired_corpus_release_public_keys,
            apply_public_key=local_roots.apply_public_key,
            eval_public_key=local_roots.eval_public_key,
        ):
            return _bind_source_verification_in_checkout(args)
    except (ValueError, RuntimeError, OSError) as exc:
        # A wrong checkout, corpus or citation is an operator error, not a
        # crash: one line, nothing written, a status apart from "unbound".
        print("status=error")
        print(f"error={exc}")
        return 2


def _bind_source_verification_in_checkout(args) -> int:
    """Resolve the attestation as a promotion does, then bind by a minimal edit.

    The corpus release is the one the checkout's toolchain lock pins, and the
    source is resolved by the resolver the promotion uses, so the pin written
    here is the pin the protected binding check recomputes. The module is the
    citation's canonical path. Only that file can change, and only in the two
    lines of ``module.source_verification``.
    """

    from .corpus_resolver import require_canonical_corpus_citation_path
    from .prepare_signed_backfill import citation_rulespec_path
    from .source_verification_binding import (
        SourceBindingError,
        bind_source_verification,
    )

    repo_path = _resolve_explicit_existing_directory(
        args.repo,
        label="RuleSpec checkout",
    )
    corpus_path = _resolve_explicit_existing_directory(
        args.corpus_path,
        label="Axiom Corpus",
    )
    citation = require_canonical_corpus_citation_path(str(args.citation))
    expected_pin = getattr(args, "expect_source_sha256", None)
    if expected_pin is not None and (
        re.fullmatch(r"[0-9a-f]{64}", str(expected_pin)) is None
    ):
        raise ValueError(
            "--expect-source-sha256 must be 64 lowercase hexadecimal characters"
        )
    relative = Path(citation_rulespec_path(citation))
    if relative.is_absolute() or any(
        part in {"", ".", ".."} for part in relative.parts
    ):
        raise ValueError("citation does not name a canonical RuleSpec module path")
    corpus_release = load_rulespec_local_corpus_release(repo_path, corpus_path)
    source_unit = resolve_corpus_source_unit(citation, corpus_release)
    attestation = dict(source_unit.source_attestation)
    module_file = repo_path / relative
    try:
        raw = read_bounded_regular_file(
            repo_path,
            module_file,
            label="candidate RuleSpec",
            max_bytes=10 * 1024 * 1024,
        )
        mode = stat.S_IMODE(os.lstat(module_file).st_mode)
    except (OSError, UnsafeCorpusPathError) as exc:
        raise ValueError(
            "candidate RuleSpec is not a regular file in the checkout: "
            + relative.as_posix()
        ) from exc
    print(f"citation={citation}")
    print(f"module={relative.as_posix()}")
    print(f"corpus_release={corpus_release.name} ({corpus_release.content_sha256})")
    print(f"attested_source_sha256={attestation.get('source_sha256')}")
    expected = getattr(args, "expect_source_sha256", None)
    if expected is None:
        # The resolver attests the body the pinned corpus release stores now.
        # It cannot know which body the candidate was encoded from.
        print(
            "warning=NO --expect-source-sha256: this pin attests the source as "
            f"corpus release {corpus_release.name} stores it now. Compare "
            "attested_source_sha256 with the source attestation of the encode "
            "run before you push; if they differ, encode the candidate again"
        )
    elif expected != attestation.get("source_sha256"):
        print(f"expected_source_sha256={expected}")
        print("status=refused:source_changed")
        print(
            "error=the corpus release pinned by this checkout attests another "
            "source body than the one the candidate was encoded from; do not "
            "re-pin it, encode the candidate again from the current source"
        )
        return 1
    else:
        print(f"expected_source_sha256={expected}")
    print(f"old_sha256={hashlib.sha256(raw).hexdigest()}")
    try:
        binding = bind_source_verification(raw, attestation)
    except SourceBindingError as exc:
        print(f"status=refused:{exc.kind}")
        print(f"error={exc}")
        return 1
    print(f"new_sha256={hashlib.sha256(binding.content).hexdigest()}")
    for line in difflib.unified_diff(
        raw.decode("utf-8").splitlines(),
        binding.content.decode("utf-8").splitlines(),
        lineterm="",
        n=0,
    ):
        if line[:1] in "+-" and line[:3] not in ("+++", "---"):
            print(f"diff={line}")
    if not binding.changed:
        print("status=already_bound")
        return 0
    if args.check:
        print("status=unbound")
        return 1
    _atomic_replace_bytes(module_file, binding.content, mode=mode)
    print("status=bound:" + ",".join(binding.edits))
    return 0


def _review_record_unit_bytes(
    repo_path: Path, citation: str
) -> tuple[str, Path, bytes, bytes, str]:
    """Return a unit's citation, module path, committed bytes and HEAD.

    The bytes are the files as committed at HEAD, and the working files must
    equal them: the record binds what the candidate branch holds, never an
    uncommitted edit.
    """

    from .corpus_resolver import require_canonical_corpus_citation_path
    from .prepare_signed_backfill import citation_rulespec_path

    citation = require_canonical_corpus_citation_path(str(citation))
    relative = Path(citation_rulespec_path(citation))
    if relative.is_absolute() or any(
        part in {"", ".", ".."} for part in relative.parts
    ):
        raise ValueError("citation does not name a canonical RuleSpec module path")
    environment = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}
    try:
        head = subprocess.check_output(
            ["git", "-C", str(repo_path), "rev-parse", "HEAD"],
            text=True,
            env=environment,
        ).strip()
        members = []
        for member in (relative, _rulespec_test_path(relative)):
            committed = subprocess.check_output(
                ["git", "-C", str(repo_path), "show", f"HEAD:{member.as_posix()}"],
                env=environment,
                stderr=subprocess.DEVNULL,
            )
            working = read_bounded_regular_file(
                repo_path,
                repo_path / member,
                label="candidate file",
                max_bytes=10 * 1024 * 1024,
            )
            if working != committed:
                raise ValueError(
                    f"{member.as_posix()} differs from the commit at HEAD; "
                    "commit the candidate first"
                )
            members.append(committed)
    except (OSError, subprocess.CalledProcessError, UnsafeCorpusPathError) as exc:
        raise ValueError(
            "the module and its companion test must be regular files committed "
            f"at HEAD: {relative.as_posix()}"
        ) from exc
    return citation, relative, members[0], members[1], head


def _review_record_encoder_commit() -> str | None:
    """The commit of the encoder source checkout that runs, when it has one."""

    root = Path(__file__).resolve().parents[2]
    if not (root / ".git").exists():
        return None
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
            env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"},
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return commit if re.fullmatch(r"[0-9a-f]{40}", commit) else None


def _create_review_record(args) -> int:
    """Review one candidate unit and always leave a record; 0 only for a pass.

    Once the two files of the unit are read, every outcome writes the record
    file: a passed review, a review that did not pass, and an attempt that
    gave no usable record (status ``error``, with the reason). The raw
    reviewer output is written beside it as ``<record file>.raw.txt``.
    Exit status 1 for every record that is not ``passed``.
    """

    from .candidate_review_record import (
        DEFAULT_MAX_FINDING_CHARS,
        ReviewRecordError,
        build_candidate_review_record,
        build_error_record,
        canonical_json,
        review_calls,
    )

    repo_path = _resolve_explicit_existing_directory(
        args.repo, label="RuleSpec checkout"
    )
    corpus_path = _resolve_explicit_existing_directory(
        args.corpus_path, label="Axiom Corpus"
    )
    out = Path(args.out)
    raw_out = out.with_name(out.name + ".raw.txt")
    for target in (out, raw_out):
        if target.exists() or target.is_symlink():
            raise ValueError(f"the record file already exists: {target.name}")
    if not out.parent.is_dir():
        raise ValueError("the directory of the record file does not exist")
    resolved_out = out.parent.resolve() / out.name
    if repo_path.resolve() in resolved_out.parents:
        raise ValueError("the record file must be outside the RuleSpec checkout")
    if type(args.attempt) is not int or not 1 <= args.attempt <= 999_999_999:
        raise ValueError("--attempt must be a positive number")
    run_id = None if args.run_id is None else str(args.run_id)
    if (
        run_id is not None
        and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,99}", run_id) is None
    ):
        raise ValueError(
            "--run-id may hold letters, digits and . _ : - only (at most 100)"
        )
    max_chars = getattr(args, "max_finding_chars", None)
    max_chars = DEFAULT_MAX_FINDING_CHARS if max_chars is None else max_chars
    citation, relative, rulespec, companion, head = _review_record_unit_bytes(
        repo_path, args.citation
    )
    # From here on the unit is known, so the attempt leaves a record.
    common = {
        "citation": citation,
        "rulespec_path": relative.as_posix(),
        "rulespec": rulespec,
        "companion": companion,
        "reviewed_commit": head,
        "encoder_version": __version__,
        "encoder_commit": _review_record_encoder_commit(),
        "run_id": run_id,
        "attempt": args.attempt,
    }
    review_record: dict[str, object] | None = None
    issues: object = None
    calls: list[dict[str, object]] = []
    raw_output: object = None
    try:
        source_unit = resolve_corpus_source_unit(
            citation, load_rulespec_local_corpus_release(repo_path, corpus_path)
        )
        # The source text as the promotion gives it to its reviewer.
        normalized_source = source_unit.body.replace("\r\n", "\n").replace("\r", "\n")
        review_record, review = _promotion_generalist_review(
            source_text=normalized_source,
            cwd=repo_path / relative.parts[0],
            applied={relative: rulespec, _rulespec_test_path(relative): companion},
            rulespec_relative=relative,
        )
        issues = review.issues if isinstance(review.issues, list) else []
        raw_output = review.raw_output
        calls = review_calls(
            review.details,
            passed=review.passed,
            score=review.score,
            prompt_sha256=review.prompt_sha256,
        )
        record = build_candidate_review_record(
            **common,
            generalist_review=review_record,
            issues=issues,
            calls=calls,
            raw_output=raw_output,
            max_finding_chars=max_chars,
        )
    except Exception as exc:  # noqa: BLE001 - every failure is kept as a record
        reason = (
            str(exc)
            if isinstance(exc, ReviewRecordError)
            else f"{type(exc).__name__}: {exc}"
        )
        record = build_error_record(
            **common,
            error=reason,
            generalist_review=review_record,
            issues=issues,
            calls=calls,
            raw_output=raw_output,
            max_finding_chars=max_chars,
        )
    if isinstance(raw_output, str):
        with open(raw_out, "x", encoding="utf-8") as handle:
            handle.write(raw_output)
    with open(out, "x", encoding="utf-8") as handle:
        handle.write(canonical_json(record) + "\n")
    print(f"citation={citation}")
    print(f"module={relative.as_posix()}")
    print(f"rulespec_sha256={record['reviewed']['rulespec_sha256']}")
    print(f"companion_sha256={record['reviewed']['companion_sha256']}")
    print(f"reviewer_calls={len(record['calls'])}")
    print(f"findings={len(record['findings'])}")
    print(f"record_file={out}")
    if isinstance(raw_output, str):
        print(f"raw_output_file={raw_out}")
    if record["error"]:
        print(f"error={record['error']}")
    print(f"status={record['status']}")
    return 0 if record["status"] == "passed" else 1


def cmd_review_record(args) -> int:
    """Create, render or verify a candidate review record.

    Exit status: 0 for a passed review (create), a rendered block (render) or
    an admitted set of units (verify); 1 when the review did not pass or a
    unit is not admitted; 2 for an operator error.
    """

    from .candidate_review_record import (
        ReviewRecordError,
        extract_records,
        load_record_file_text,
        record_sha256,
        render_blocks,
        require_passed_unit_records,
    )

    try:
        if args.review_record_command == "create":
            local_roots = _local_verification_encode_roots(args)
            if local_roots is None:
                return _create_review_record(args)
            with local_corpus_release_verification(
                local_roots.corpus_release_public_key,
                retired_public_keys=local_roots.retired_corpus_release_public_keys,
                apply_public_key=local_roots.apply_public_key,
                eval_public_key=local_roots.eval_public_key,
            ):
                return _create_review_record(args)
        if args.review_record_command == "render":
            text = render_blocks(
                [
                    load_record_file_text(Path(path).read_text(encoding="utf-8"))
                    for path in args.record_file
                ]
            )
            if args.out is None:
                sys.stdout.write(text)
            else:
                with open(args.out, "x", encoding="utf-8") as handle:
                    handle.write(text)
            return 0
        repo_path = _resolve_explicit_existing_directory(
            args.repo, label="RuleSpec checkout"
        )
        if args.body_file is not None:
            records = extract_records(Path(args.body_file).read_text(encoding="utf-8"))
        else:
            records = [
                load_record_file_text(Path(path).read_text(encoding="utf-8"))
                for path in args.record_file
            ]
        units = []
        for requested in args.citation:
            citation, relative, rulespec, companion, _head = _review_record_unit_bytes(
                repo_path, requested
            )
            units.append(
                (
                    citation,
                    relative.as_posix(),
                    hashlib.sha256(rulespec).hexdigest(),
                    hashlib.sha256(companion).hexdigest(),
                )
            )
        try:
            admitted = require_passed_unit_records(
                records, units, encoder_version=__version__
            )
        except ReviewRecordError as exc:
            print("status=refused")
            print(f"error={exc}")
            return 1
        for record in admitted:
            print(
                f"admitted={record['citation']} record_sha256={record_sha256(record)}"
            )
        print("status=admitted")
        return 0
    except (ValueError, RuntimeError, OSError) as exc:
        print("status=error")
        print(f"error={exc}")
        return 2


def cmd_manifest_census(args):
    """Report model-generated / unmanifested coverage."""
    repo_path = _resolve_canonical_rulespec_checkout(
        args.repo,
        label="RuleSpec checkout",
    )
    roots = tuple(sorted(RULESPEC_ATOMIC_MODULE_ROOTS))
    corpus_path = args.corpus_path
    local_corpus_release = (
        load_rulespec_local_corpus_release(repo_path, Path(corpus_path))
        if corpus_path is not None
        else None
    )
    census = _manifest_census(
        repo_path,
        roots=roots,
        expected_encoder_checkout=getattr(args, "expected_encoder_checkout", None),
        local_corpus_release=local_corpus_release,
    )
    census["captured_at"] = (
        datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    )
    if getattr(args, "badge", False):
        output = json.dumps(_manifest_census_badge(census), indent=2) + "\n"
    elif getattr(args, "json", False):
        output = json.dumps(census, indent=2, sort_keys=True) + "\n"
    else:
        output = (
            f"{census['repo']}: {census['encoder_pct']}% encoder-generated "
            f"({census['encoder']}/{census['total']}); "
            f"unmanifested={census['unmanifested']}\n"
        )
    out_path = getattr(args, "out", None)
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(output)
        print(f"wrote {out_path}")
    else:
        print(output, end="")


def _generated_proof_atom_kind(rule: dict[str, object]) -> str:
    if str(rule.get("kind") or "").strip() == "parameter":
        return "parameter"
    return "formula"


def _migration_manifest_destination(
    manifest_path: Path,
    replacements: Mapping[str, str],
) -> Path:
    raw, counts = rewrite_exact_references(
        manifest_path.as_posix().encode("utf-8"),
        replacements,
    )
    if any(not str(item.get("from", "")).endswith(".yaml") for item in counts):
        raise RuntimeError("Manifest path migration used a non-path replacement")
    destination = Path(raw.decode("utf-8"))
    if (
        destination.is_absolute()
        or destination.suffix != ".json"
        or any(part in {"", ".", ".."} for part in destination.parts)
        or _applied_encoding_manifest_root_prefix(
            destination,
            roots=tuple(sorted(RULESPEC_ATOMIC_MODULE_ROOTS)),
        )
        is None
    ):
        raise RuntimeError("Path migration produced a noncanonical manifest path")
    return destination


def cmd_migrate_rulespec_paths(args) -> None:
    """Apply one broker-authenticated, path-only v5 RuleSpec migration."""

    with _rulespec_migration_clean_ambient_git():
        _cmd_migrate_rulespec_paths(args)


def _cmd_migrate_rulespec_paths(args) -> None:
    """Implementation under a command-wide sanitized Git environment."""

    repo_path = _resolve_canonical_rulespec_checkout(
        args.policy_repo_path,
        label="RuleSpec checkout",
    )
    _recover_apply_transaction(repo_path)
    signing_broker = _require_applied_encoding_manifest_signer()
    local_corpus_release = load_rulespec_local_corpus_release(
        repo_path,
        Path(args.corpus_path),
    )
    waiver_sha256 = verify_rulespec_validation_waiver_set(repo_path)
    expected_encoder_identity = _current_guard_encoder_execution_identity()
    encoder_provenance = _require_clean_axiom_encode_git_provenance()
    head_commit, base_tree = _rulespec_migration_base_identity(repo_path)

    try:
        plan_path = Path(os.path.abspath(Path(args.plan).expanduser()))
        resolved_plan = plan_path.resolve(strict=True)
        if resolved_plan != plan_path:
            raise UnsafeCorpusPathError(
                "migration plan or one of its ancestors is a symlink"
            )
        plan_raw = read_bounded_regular_file(
            Path(plan_path.anchor),
            plan_path,
            label="RuleSpec path migration plan",
            max_bytes=1024 * 1024,
        )
    except (OSError, UnsafeCorpusPathError) as exc:
        raise SystemExit(f"Cannot read migration plan safely: {exc}") from exc
    try:
        plan = load_plan_bytes(plan_raw)
    except PathMigrationPlanError as exc:
        raise SystemExit(f"Invalid migration plan: {exc}") from exc
    if plan.base_commit != head_commit:
        raise SystemExit(
            f"Migration plan base_commit {plan.base_commit} does not match "
            f"RuleSpec HEAD {head_commit}"
        )

    tracked = _rulespec_migration_tracked_files(repo_path)
    roots = tuple(sorted(RULESPEC_ATOMIC_MODULE_ROOTS))
    primary_moves = {move.source: move.destination for move in plan.moves}
    file_moves: dict[Path, Path] = {}
    existing_companions: set[Path] = set()
    for source, destination in primary_moves.items():
        if source not in tracked:
            raise SystemExit(f"Migration source is not tracked: {source.as_posix()}")
        if tracked[source] != "100644":
            raise SystemExit(
                f"Migration source is not a regular 0644 file: {source.as_posix()}"
            )
        if (repo_path / source).is_symlink():
            raise SystemExit(f"Migration source is a symlink: {source.as_posix()}")
        if (
            destination in tracked
            or (repo_path / destination).exists()
            or (repo_path / destination).is_symlink()
        ):
            raise SystemExit(
                f"Migration destination collides with an existing path: "
                f"{destination.as_posix()}"
            )
        file_moves[source] = destination
        old_companion = companion_path(source)
        if old_companion in tracked:
            if (
                tracked[old_companion] != "100644"
                or (repo_path / old_companion).is_symlink()
            ):
                raise SystemExit(
                    f"Migration companion is not a regular 0644 file: "
                    f"{old_companion.as_posix()}"
                )
            new_companion = companion_path(destination)
            if (
                new_companion in tracked
                or (repo_path / new_companion).exists()
                or (repo_path / new_companion).is_symlink()
            ):
                raise SystemExit(
                    f"Migration companion destination collides: "
                    f"{new_companion.as_posix()}"
                )
            existing_companions.add(old_companion)
            file_moves[old_companion] = new_companion

    try:
        replacements = exact_reference_replacements(
            plan.moves,
            existing_companions=existing_companions,
        )
    except PathMigrationPlanError as exc:
        raise SystemExit(f"Invalid migration replacement set: {exc}") from exc

    manifest_prefix = APPLIED_ENCODING_MANIFEST_DIR.parts
    receipt_prefix = APPLIED_ENCODING_PATH_MIGRATION_RECEIPT_DIR.parts
    planned_files: dict[Path, bytes | None] = {}
    expected_originals: dict[Path, str | None] = {}
    rewrite_records: list[dict[str, object]] = []
    move_records: list[dict[str, object]] = []
    protected_changed: set[Path] = set()
    skipped_manifest_matches: list[Path] = []
    for relative, mode in sorted(tracked.items(), key=lambda item: item[0].as_posix()):
        absolute = repo_path / relative
        if relative.parts[: len(manifest_prefix)] == manifest_prefix:
            if mode != "100644":
                raise SystemExit(
                    f"Tracked migration manifest is not a regular 0644 file: "
                    f"{relative.as_posix()}"
                )
            try:
                raw = read_bounded_regular_file(
                    repo_path,
                    absolute,
                    label=f"tracked migration manifest {relative.as_posix()}",
                    max_bytes=4 * 1024 * 1024,
                )
            except UnsafeCorpusPathError as exc:
                raise SystemExit(str(exc)) from exc
            if any(old.encode("utf-8") in raw for old in replacements):
                skipped_manifest_matches.append(relative)
            continue
        if relative.parts[: len(receipt_prefix)] == receipt_prefix:
            if mode != "100644":
                raise SystemExit(
                    f"Prior migration receipt is not a regular 0644 file: "
                    f"{relative.as_posix()}"
                )
            try:
                prior_receipt_raw = read_bounded_regular_file(
                    repo_path,
                    absolute,
                    label=f"prior migration receipt {relative.as_posix()}",
                    max_bytes=4 * 1024 * 1024,
                )
            except UnsafeCorpusPathError as exc:
                raise SystemExit(str(exc)) from exc
            if any(old.encode("utf-8") in prior_receipt_raw for old in replacements):
                raise SystemExit(
                    f"Prior migration receipt still references a moved identity: "
                    f"{relative.as_posix()}"
                )
            continue
        if mode not in {"100644", "100755"}:
            raw = _rulespec_migration_git_bytes(
                repo_path,
                "show",
                f"HEAD:{relative.as_posix()}",
            )
            if any(old.encode("utf-8") in raw for old in replacements):
                raise SystemExit(
                    f"Durable reference occurs in non-regular tracked path: "
                    f"{relative.as_posix()}"
                )
            continue
        if absolute.is_symlink() or not absolute.is_file():
            raise SystemExit(
                f"Tracked migration input is not a trusted regular file: "
                f"{relative.as_posix()}"
            )
        raw = read_bounded_regular_file(
            repo_path,
            absolute,
            label=f"tracked migration input {relative.as_posix()}",
            max_bytes=16 * 1024 * 1024,
        )
        try:
            rewritten, counts = rewrite_exact_references(raw, replacements)
        except PathMigrationPlanError as exc:
            raise SystemExit(f"Cannot rewrite {relative.as_posix()}: {exc}") from exc
        destination = file_moves.get(relative, relative)
        if relative in file_moves:
            planned_files[relative] = None
            expected_originals[absolute] = hashlib.sha256(raw).hexdigest()
            planned_files[destination] = rewritten
            expected_originals[repo_path / destination] = None
            move_records.append(
                {
                    "from": relative.as_posix(),
                    "to": destination.as_posix(),
                    "from_sha256": hashlib.sha256(raw).hexdigest(),
                    "to_sha256": hashlib.sha256(rewritten).hexdigest(),
                    "kind": (
                        "companion"
                        if relative.name.endswith(".test.yaml")
                        else "primary"
                    ),
                }
            )
            protected_changed.add(relative)
        elif counts:
            planned_files[relative] = rewritten
            expected_originals[absolute] = hashlib.sha256(raw).hexdigest()
        if counts:
            if mode != "100644":
                raise SystemExit(
                    f"Migration cannot rewrite non-0644 tracked file: "
                    f"{relative.as_posix()}"
                )
            if relative.suffix in {".yaml", ".yml"} and (
                _migration_corpus_citations(raw)
                != _migration_corpus_citations(rewritten)
            ):
                raise SystemExit(
                    f"Migration would alter legal corpus citations in "
                    f"{relative.as_posix()}"
                )
            rewrite_records.append(
                {
                    "path": destination.as_posix(),
                    "before_sha256": hashlib.sha256(raw).hexdigest(),
                    "after_sha256": hashlib.sha256(rewritten).hexdigest(),
                    "replacements": list(counts),
                }
            )
            if _is_protected_rulespec_yaml_path(relative, roots=roots):
                protected_changed.add(relative)

    if not planned_files:
        raise SystemExit("Migration plan produces no file changes")

    all_manifest_paths = _all_applied_encoding_manifest_paths(repo_path, roots=roots)
    planning_receipt_proof_cache: dict[tuple[str, str], tuple[str, ...]] = {}
    coverage = _manifest_coverage_by_file(
        repo_path,
        all_manifest_paths,
        roots=roots,
        local_corpus_release=local_corpus_release,
        expected_encoder_identity=expected_encoder_identity,
        expected_waiver_set_sha256=waiver_sha256,
        path_migration_receipt_proof_cache=planning_receipt_proof_cache,
    )
    owner_paths: set[str] = set()
    for protected in sorted(protected_changed):
        owners = coverage.get(protected.as_posix(), [])
        generated_owners = [
            owner for owner in owners if owner.get("is_generated") is True
        ]
        if len(owners) != 1 or len(generated_owners) != 1:
            labels = sorted(str(owner.get("manifest")) for owner in owners)
            detail = ", ".join(labels) if labels else "none"
            raise SystemExit(
                f"Cannot migrate {protected.as_posix()}: expected exactly one "
                f"authenticated generated v5 owner, found {detail}"
            )
        owner_paths.add(str(generated_owners[0]["manifest"]))

    unmatched_manifest_refs = sorted(
        set(skipped_manifest_matches) - {Path(path) for path in owner_paths}
    )
    if unmatched_manifest_refs:
        raise SystemExit(
            "Migration would leave partial durable references in unrelated signed "
            "manifests: "
            + ", ".join(path.as_posix() for path in unmatched_manifest_refs)
        )

    prior_groups: dict[str, tuple[dict[str, object], str, Path]] = {}
    manifest_receipt_records: list[dict[str, object]] = []
    for owner_path in sorted(owner_paths):
        if tracked.get(Path(owner_path)) != "100644":
            raise SystemExit(
                f"Prior migration manifest is not a regular 0644 file: {owner_path}"
            )
        payload, _root_prefix, digest, issues = (
            _load_verified_applied_encoding_manifest_payload(
                repo_path,
                owner_path,
                historical_verification=True,
                roots=roots,
                signing_broker=signing_broker,
                expected_waiver_set_sha256=waiver_sha256,
                local_corpus_release=local_corpus_release,
                expected_encoder_identity=expected_encoder_identity,
                path_migration_receipt_proof_cache=planning_receipt_proof_cache,
            )
        )
        if issues or payload is None or digest is None:
            raise SystemExit(
                f"Cannot migrate invalid prior manifest {owner_path}: "
                + "; ".join(issues)
            )
        if _normalized_manifest_backend(payload) not in (
            APPLIED_ENCODING_GENERATED_BACKENDS
        ):
            raise SystemExit(f"Cannot migrate non-model provenance in {owner_path}")
        destination = next(
            (
                _applied_encoding_manifest_path(new_primary)
                for old_primary, new_primary in primary_moves.items()
                if Path(owner_path) == _applied_encoding_manifest_path(old_primary)
            ),
            _migration_manifest_destination(Path(owner_path), replacements),
        )
        if destination != Path(owner_path) and (
            destination in tracked
            or (repo_path / destination).exists()
            or (repo_path / destination).is_symlink()
        ):
            raise SystemExit(
                f"Replacement manifest destination collides: {destination.as_posix()}"
            )
        prior_groups[owner_path] = (payload, digest, destination)
        manifest_receipt_records.append(
            {
                "prior_path": owner_path,
                "prior_sha256": digest,
                "replacement_path": destination.as_posix(),
            }
        )

    receipt_relative = (
        APPLIED_ENCODING_PATH_MIGRATION_RECEIPT_DIR / f"{plan.sha256}.json"
    )
    if (
        receipt_relative in tracked
        or (repo_path / receipt_relative).exists()
        or (repo_path / receipt_relative).is_symlink()
    ):
        raise SystemExit(
            f"Migration receipt already exists: {receipt_relative.as_posix()}"
        )
    receipt_payload: dict[str, object] = {
        "schema_version": APPLIED_ENCODING_PATH_MIGRATION_RECEIPT_SCHEMA,
        "generated_at": _utc_now_iso(),
        "tool": APPLIED_ENCODING_PATH_MIGRATION_TOOL,
        "plan_sha256": plan.sha256,
        "plan": dict(plan.payload),
        "repository": {
            "base_commit": plan.base_commit,
            "head_commit": head_commit,
            "base_tree": base_tree,
        },
        "axiom_encode_version": __version__,
        "axiom_encode_git": encoder_provenance,
        VALIDATION_WAIVER_SET_SHA256_FIELD: waiver_sha256,
        "corpus_release": {
            "name": local_corpus_release.name,
            "content_sha256": local_corpus_release.content_sha256,
            "selector_sha256": local_corpus_release.selector_sha256,
        },
        "moves": sorted(move_records, key=lambda item: str(item["from"])),
        "rewrites": sorted(rewrite_records, key=lambda item: str(item["path"])),
        "manifests": manifest_receipt_records,
    }
    _sign_applied_encoding_manifest(receipt_payload, signing_broker)
    receipt_bytes = (
        json.dumps(receipt_payload, indent=2, sort_keys=True) + "\n"
    ).encode()
    receipt_sha256 = hashlib.sha256(receipt_bytes).hexdigest()
    planned_files[receipt_relative] = receipt_bytes
    expected_originals[repo_path / receipt_relative] = None

    for owner_path, (prior, prior_digest, destination) in prior_groups.items():
        prior_entries = prior.get("applied_files")
        assert isinstance(prior_entries, list)
        new_entries: list[dict[str, object]] = []
        for item in prior_entries:
            assert isinstance(item, dict)
            old_path = Path(str(item["path"]))
            live_path = file_moves.get(old_path, old_path)
            if old_path in file_moves:
                new_entries.append({"path": old_path.as_posix(), "deleted": True})
            live_bytes = planned_files.get(live_path)
            if live_bytes is None:
                live_bytes = read_bounded_regular_file(
                    repo_path,
                    repo_path / live_path,
                    label=f"migration manifest file {live_path.as_posix()}",
                    max_bytes=10 * 1024 * 1024,
                )
            new_entries.append(
                {
                    "path": live_path.as_posix(),
                    "sha256": hashlib.sha256(live_bytes).hexdigest(),
                }
            )
        replacement_payload: dict[str, object] = {
            "schema_version": APPLIED_ENCODING_MANIFEST_SCHEMA,
            "generated_at": _utc_now_iso(),
            "tool": APPLIED_ENCODING_PATH_MIGRATION_TOOL,
            "axiom_encode_version": __version__,
            "axiom_encode_git": encoder_provenance,
            VALIDATION_WAIVER_SET_SHA256_FIELD: waiver_sha256,
            "applied_files": new_entries,
            "migrated_manifest": prior,
            "migration": {
                "receipt_path": receipt_relative.as_posix(),
                "receipt_sha256": receipt_sha256,
                "plan_sha256": plan.sha256,
                "prior_manifest_path": owner_path,
                "prior_manifest_sha256": prior_digest,
            },
            "source_attestation": prior["source_attestation"],
        }
        _sign_applied_encoding_manifest(replacement_payload, signing_broker)
        replacement_bytes = (
            json.dumps(replacement_payload, indent=2, sort_keys=True) + "\n"
        ).encode()
        old_manifest = Path(owner_path)
        if old_manifest != destination:
            planned_files[old_manifest] = None
        planned_files[destination] = replacement_bytes
        expected_originals[repo_path / old_manifest] = prior_digest
        if old_manifest != destination:
            expected_originals[repo_path / destination] = None

    transaction_files = [
        (repo_path / relative, raw)
        for relative, raw in sorted(
            planned_files.items(), key=lambda item: item[0].as_posix()
        )
    ]
    for target, _raw in transaction_files:
        _ensure_safe_apply_target(repo_path, target)

    expected_release_identity = (
        local_corpus_release.root,
        local_corpus_release.name,
        local_corpus_release.content_sha256,
        local_corpus_release.selector_sha256,
    )

    def locked_contract() -> LocalCorpusRelease:
        if verify_rulespec_validation_waiver_set(repo_path) != waiver_sha256:
            raise RuntimeError("Migration waiver set changed after validation")
        locked_release = load_rulespec_local_corpus_release(
            repo_path,
            Path(args.corpus_path),
        )
        if (
            locked_release.root,
            locked_release.name,
            locked_release.content_sha256,
            locked_release.selector_sha256,
        ) != expected_release_identity:
            raise RuntimeError("Migration corpus release changed after validation")
        return locked_release

    def pre_install_check() -> None:
        locked_contract()
        locked_head, locked_tree = _rulespec_migration_base_identity(repo_path)
        if (locked_head, locked_tree) != (head_commit, base_tree):
            raise RuntimeError("RuleSpec base identity changed after planning")
        pre_install_receipt_proof_cache: dict[tuple[str, str], tuple[str, ...]] = {}
        for owner_path, (
            expected_payload,
            expected_digest,
            _destination,
        ) in prior_groups.items():
            verified, _prefix, digest, issues = (
                _load_verified_applied_encoding_manifest_payload(
                    repo_path,
                    owner_path,
                    historical_verification=True,
                    roots=roots,
                    signing_broker=signing_broker,
                    expected_waiver_set_sha256=waiver_sha256,
                    local_corpus_release=local_corpus_release,
                    expected_encoder_identity=expected_encoder_identity,
                    path_migration_receipt_proof_cache=(
                        pre_install_receipt_proof_cache
                    ),
                )
            )
            if issues or verified != expected_payload or digest != expected_digest:
                raise RuntimeError(
                    f"Migration manifest changed after validation: {owner_path}"
                )

    def post_install_check() -> None:
        locked_release = locked_contract()
        post_install_receipt_proof_cache: dict[tuple[str, str], tuple[str, ...]] = {}
        verified_receipt, digest, issues = _load_verified_path_migration_receipt(
            repo_path,
            receipt_relative.as_posix(),
            signing_broker=signing_broker,
            expected_waiver_set_sha256=waiver_sha256,
            local_corpus_release=locked_release,
            proof_cache=post_install_receipt_proof_cache,
        )
        if issues or verified_receipt != receipt_payload or digest != receipt_sha256:
            raise RuntimeError(
                "Migration receipt failed post-install verification: "
                + "; ".join(issues)
            )
        for _owner, (_prior, _digest, destination) in prior_groups.items():
            verified, _prefix, _manifest_digest, manifest_issues = (
                _load_verified_applied_encoding_manifest_payload(
                    repo_path,
                    destination.as_posix(),
                    historical_verification=True,
                    roots=roots,
                    signing_broker=signing_broker,
                    expected_waiver_set_sha256=waiver_sha256,
                    local_corpus_release=locked_release,
                    expected_encoder_identity=expected_encoder_identity,
                    path_migration_receipt_proof_cache=(
                        post_install_receipt_proof_cache
                    ),
                )
            )
            if verified is None or manifest_issues:
                raise RuntimeError(
                    f"Migration manifest failed post-install verification: "
                    f"{destination}: {'; '.join(manifest_issues)}"
                )

    _install_apply_transaction(
        transaction_files,
        checkout_root=repo_path,
        expected_originals=expected_originals,
        pre_install_check=pre_install_check,
        post_install_check=post_install_check,
    )
    for record in sorted(move_records, key=lambda item: str(item["from"])):
        print(f"migrated {record['from']} -> {record['to']}")
    print(f"signed {receipt_relative.as_posix()}")
    for _owner, (_prior, _digest, destination) in prior_groups.items():
        print(f"signed {destination.as_posix()}")


def cmd_retire(args):
    """Delete live RuleSpec files and sign deletion entries for the guard."""
    repo_path = _resolve_canonical_rulespec_checkout(
        args.policy_repo_path,
        label="RuleSpec checkout",
    )
    # A prior killed retirement may have removed the very target named by this
    # invocation, so recover before corpus, manifest, or target-existence checks.
    _recover_apply_transaction(repo_path)
    local_corpus_release = load_rulespec_local_corpus_release(
        repo_path,
        Path(args.corpus_path),
    )
    signing_broker = _require_applied_encoding_manifest_signer()
    roots = tuple(sorted(RULESPEC_ATOMIC_MODULE_ROOTS))
    waiver_sha256 = verify_rulespec_validation_waiver_set(repo_path)
    expected_encoder_identity = _current_guard_encoder_execution_identity()

    selected_targets: list[Path] = []
    for raw in args.paths:
        relative = Path(raw)
        if relative.is_absolute():
            try:
                relative = relative.relative_to(repo_path)
            except ValueError:
                raise SystemExit(
                    f"{raw} is not inside the policy repo {repo_path}"
                ) from None
        if not _is_protected_rulespec_yaml_path(relative, roots=roots):
            raise SystemExit(f"{relative.as_posix()} is not a protected RuleSpec path")
        if len(relative.suffixes) >= 2 and relative.suffixes[-2:] == [
            ".test",
            ".yaml",
        ]:
            raise SystemExit(
                f"{relative.as_posix()} is a companion test; retire its primary "
                "RuleSpec file so both files remain covered by one signed deletion"
            )
        if not (repo_path / relative).exists():
            raise SystemExit(f"{relative.as_posix()} does not exist")
        selected_targets.append(relative)

    seen: set[str] = set()
    unique_selected_targets: list[Path] = []
    for target in selected_targets:
        if target.as_posix() not in seen:
            seen.add(target.as_posix())
            unique_selected_targets.append(target)

    unreceipted = getattr(args, "unreceipted", False)
    unreceipted_groups: dict[Path, dict[str, object]] = {}
    retirement_base = (
        _rulespec_migration_git(repo_path, "rev-parse", "HEAD").strip()
        if unreceipted
        else None
    )
    all_manifest_paths = _all_applied_encoding_manifest_paths(repo_path, roots=roots)
    planning_receipt_proof_cache: dict[tuple[str, str], tuple[str, ...]] = {}
    retirement_groups: dict[
        Path,
        tuple[list[Path], dict[str, object], str],
    ] = {}
    for target in unique_selected_targets:
        target_parts = target.parts
        if (
            len(target_parts) < 3
            or target_parts[1] not in RULESPEC_ATOMIC_MODULE_ROOTS
            or canonical_rulespec_root_identity(repo_path / target_parts[0]) is None
        ):
            raise SystemExit(
                f"Cannot retire {target.as_posix()}: target is not under one "
                "canonical RuleSpec jurisdiction root"
            )

        if unreceipted:
            companion = target.with_name(target.stem + ".test.yaml")
            covered = [target, companion]
            manifest_path = repo_path / _applied_encoding_manifest_path(target)
            deletion_entries = []
            for entry in covered:
                _ensure_safe_apply_target(repo_path, repo_path / entry)
                try:
                    raw = read_bounded_regular_file(
                        repo_path,
                        repo_path / entry,
                        label="unreceipted retirement target",
                        max_bytes=4 * 1024 * 1024,
                        required_mode=0o644,
                    )
                except (OSError, UnsafeCorpusPathError) as exc:
                    raise SystemExit(
                        f"Cannot retire {entry.as_posix()}: primary and companion "
                        f"must both be safe regular files: {exc}"
                    ) from exc
                deletion_entries.append(
                    {
                        "path": entry.as_posix(),
                        "deleted": True,
                        "sha256": hashlib.sha256(raw).hexdigest(),
                    }
                )
            planned = {
                "base_commit": retirement_base,
                "applied_files": deletion_entries,
            }
            label = manifest_path.relative_to(repo_path).as_posix()
            issues = _unreceipted_retirement_base_issues(
                planned,
                repo_path=repo_path,
                manifest_label=label,
                base_ref=retirement_base,
                roots=roots,
                proof_cache=planning_receipt_proof_cache,
            )
            issues.extend(
                _unreceipted_retirement_current_ownership_issues(
                    planned,
                    repo_path=repo_path,
                    manifest_label=label,
                    roots=roots,
                )
            )
            if issues:
                raise SystemExit(
                    "Cannot retire unreceipted module: " + "; ".join(issues)
                )
            unreceipted_groups[manifest_path] = planned
            continue

        direct_manifest = _applied_encoding_manifest_path(target).as_posix()
        candidates = [
            direct_manifest,
            *[path for path in all_manifest_paths if path != direct_manifest],
        ]
        matching_groups: list[tuple[Path, list[Path], dict[str, object], str]] = []
        for candidate in candidates:
            candidate_path = repo_path / candidate
            if not candidate_path.exists():
                continue
            payload, _root_prefix, manifest_sha256, issues = (
                _load_verified_applied_encoding_manifest_payload(
                    repo_path,
                    candidate,
                    historical_verification=True,
                    roots=roots,
                    signing_broker=signing_broker,
                    expected_waiver_set_sha256=waiver_sha256,
                    local_corpus_release=local_corpus_release,
                    expected_encoder_identity=expected_encoder_identity,
                    path_migration_receipt_proof_cache=(planning_receipt_proof_cache),
                )
            )
            if issues or payload is None or manifest_sha256 is None:
                continue
            if (
                _normalized_manifest_backend(payload)
                not in APPLIED_ENCODING_GENERATED_BACKENDS
            ):
                continue
            entries = payload.get("applied_files")
            if not isinstance(entries, list):
                continue
            covered = [
                Path(str(entry["path"]))
                for entry in entries
                if isinstance(entry, dict)
                and isinstance(entry.get("path"), str)
                and entry.get("deleted") is not True
            ]
            if target not in covered:
                continue
            if (
                not covered
                or len({path.as_posix() for path in covered}) != len(covered)
                or any(
                    not _is_protected_rulespec_yaml_path(path, roots=roots)
                    for path in covered
                )
            ):
                raise SystemExit(
                    f"Cannot retire {target.as_posix()}: its model manifest covers "
                    "a noncanonical RuleSpec path"
                )
            matching_groups.append((candidate_path, covered, payload, manifest_sha256))

        if len(matching_groups) != 1:
            detail = "missing or invalid" if not matching_groups else "ambiguous"
            raise SystemExit(
                f"Cannot retire {target.as_posix()}: its current apply manifest "
                f"group is {detail}"
            )
        manifest_path, covered, retired_manifest, manifest_sha256 = matching_groups[0]
        existing_group = retirement_groups.get(manifest_path)
        if existing_group is not None and (
            existing_group[0] != covered or existing_group[2] != manifest_sha256
        ):
            raise SystemExit(
                f"Cannot retire {target.as_posix()}: manifest group changed during "
                "retirement planning"
            )
        retirement_groups[manifest_path] = (
            covered,
            retired_manifest,
            manifest_sha256,
        )

    # Every member of a generated group must have that manifest as its sole
    # current owner. Otherwise retiring a selected primary could silently leave
    # an overlapping supplemental manifest stale.
    if retirement_groups:
        coverage = _manifest_coverage_by_file(
            repo_path,
            all_manifest_paths,
            roots=roots,
            local_corpus_release=local_corpus_release,
            expected_encoder_identity=expected_encoder_identity,
            path_migration_receipt_proof_cache=planning_receipt_proof_cache,
        )
        for manifest_path, (covered, _payload, _digest) in retirement_groups.items():
            expected_owner = manifest_path.relative_to(repo_path).as_posix()
            for covered_path in covered:
                owners = coverage.get(covered_path.as_posix(), [])
                if len(owners) != 1 or owners[0].get("manifest") != expected_owner:
                    owner_labels = sorted(
                        str(owner.get("manifest") or "<unknown>") for owner in owners
                    )
                    detail = ", ".join(owner_labels) if owner_labels else "none"
                    raise SystemExit(
                        f"Cannot retire {covered_path.as_posix()}: expected sole "
                        f"manifest owner {expected_owner}, found {detail}"
                    )

    # Stage every signed deletion manifest before mutating any live path.
    encoder_provenance = _require_clean_axiom_encode_git_provenance()
    transaction_files: list[tuple[Path, bytes | None]] = []
    manifest_paths: list[Path] = []
    unique_targets: list[Path] = []
    expected_originals: dict[Path, str | None] = {}
    for manifest_path, (
        covered,
        retired_manifest,
        manifest_sha256,
    ) in retirement_groups.items():
        payload = {
            "schema_version": APPLIED_ENCODING_MANIFEST_SCHEMA,
            "generated_at": _utc_now_iso(),
            "tool": APPLIED_ENCODING_RETIRE_TOOL,
            "reason": args.reason,
            "axiom_encode_version": __version__,
            "axiom_encode_git": encoder_provenance,
            VALIDATION_WAIVER_SET_SHA256_FIELD: waiver_sha256,
            "applied_files": [
                {"path": entry.as_posix(), "deleted": True} for entry in covered
            ],
            "retired_manifest": retired_manifest,
            "source_attestation": retired_manifest["source_attestation"],
        }
        _sign_applied_encoding_manifest(payload, signing_broker)
        transaction_files.append(
            (
                manifest_path,
                (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode(),
            )
        )
        manifest_paths.append(manifest_path)
        expected_originals[manifest_path] = manifest_sha256
        retired_entries = retired_manifest.get("applied_files")
        assert isinstance(retired_entries, list)
        retired_digests = {
            Path(str(entry["path"])): str(entry["sha256"])
            for entry in retired_entries
            if isinstance(entry, dict)
            and isinstance(entry.get("path"), str)
            and isinstance(entry.get("sha256"), str)
        }
        for entry in covered:
            if entry not in unique_targets:
                unique_targets.append(entry)
            expected_originals[repo_path / entry] = retired_digests[entry]
    for manifest_path, planned in unreceipted_groups.items():
        payload = {
            "schema_version": APPLIED_ENCODING_MANIFEST_SCHEMA,
            "generated_at": _utc_now_iso(),
            "tool": APPLIED_ENCODING_UNRECEIPTED_RETIRE_TOOL,
            "reason": args.reason,
            "axiom_encode_version": __version__,
            "axiom_encode_git": encoder_provenance,
            VALIDATION_WAIVER_SET_SHA256_FIELD: waiver_sha256,
            **planned,
        }
        _sign_applied_encoding_manifest(payload, signing_broker)
        transaction_files.append(
            (
                manifest_path,
                (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode(),
            )
        )
        manifest_paths.append(manifest_path)
        expected_originals[manifest_path] = None
        for entry in planned["applied_files"]:
            target = Path(entry["path"])
            unique_targets.append(target)
            expected_originals[repo_path / target] = entry["sha256"]
    transaction_files.extend((repo_path / target, None) for target in unique_targets)

    for target, _raw in transaction_files:
        _ensure_safe_apply_target(repo_path, target)

    def locked_retirement_contract() -> tuple[str, LocalCorpusRelease]:
        locked_waiver = verify_rulespec_validation_waiver_set(repo_path)
        locked_release = load_rulespec_local_corpus_release(
            repo_path,
            Path(args.corpus_path),
        )
        expected_release_identity = (
            local_corpus_release.root,
            local_corpus_release.name,
            local_corpus_release.content_sha256,
            local_corpus_release.selector_sha256,
        )
        locked_release_identity = (
            locked_release.root,
            locked_release.name,
            locked_release.content_sha256,
            locked_release.selector_sha256,
        )
        if locked_waiver != waiver_sha256:
            raise RuntimeError("Retirement waiver set changed after validation")
        if locked_release_identity != expected_release_identity:
            raise RuntimeError("Retirement corpus release changed after validation")
        return locked_waiver, locked_release

    def pre_install_check() -> None:
        locked_waiver, locked_release = locked_retirement_contract()
        locked_retirement_base = (
            _rulespec_migration_git(repo_path, "rev-parse", "HEAD").strip()
            if unreceipted_groups
            else None
        )
        for manifest_path, planned in unreceipted_groups.items():
            label = manifest_path.relative_to(repo_path).as_posix()
            issues = _unreceipted_retirement_base_issues(
                planned,
                repo_path=repo_path,
                manifest_label=label,
                base_ref=locked_retirement_base,
                roots=roots,
                proof_cache=planning_receipt_proof_cache,
            )
            issues.extend(
                _unreceipted_retirement_current_ownership_issues(
                    planned,
                    repo_path=repo_path,
                    manifest_label=label,
                    roots=roots,
                )
            )
            if issues:
                raise RuntimeError("Retirement ownership changed: " + "; ".join(issues))
        pre_install_receipt_proof_cache: dict[tuple[str, str], tuple[str, ...]] = {}
        for manifest_path, (
            _covered,
            expected_payload,
            expected_digest,
        ) in retirement_groups.items():
            verified, _root_prefix, digest, issues = (
                _load_verified_applied_encoding_manifest_payload(
                    repo_path,
                    manifest_path.relative_to(repo_path).as_posix(),
                    historical_verification=True,
                    roots=roots,
                    signing_broker=signing_broker,
                    expected_waiver_set_sha256=locked_waiver,
                    local_corpus_release=locked_release,
                    expected_encoder_identity=expected_encoder_identity,
                    path_migration_receipt_proof_cache=(
                        pre_install_receipt_proof_cache
                    ),
                )
            )
            if verified != expected_payload or digest != expected_digest or issues:
                raise RuntimeError(
                    f"Retirement group changed after validation: {manifest_path}"
                )

    def post_install_check() -> None:
        locked_waiver, locked_release = locked_retirement_contract()
        post_install_receipt_proof_cache: dict[tuple[str, str], tuple[str, ...]] = {}
        for manifest_path in manifest_paths:
            verified, _root_prefix, _digest, issues = (
                _load_verified_applied_encoding_manifest_payload(
                    repo_path,
                    manifest_path.relative_to(repo_path).as_posix(),
                    historical_verification=True,
                    signing_broker=signing_broker,
                    expected_waiver_set_sha256=locked_waiver,
                    local_corpus_release=locked_release,
                    expected_encoder_identity=expected_encoder_identity,
                    path_migration_receipt_proof_cache=(
                        planning_receipt_proof_cache
                        if unreceipted
                        else post_install_receipt_proof_cache
                    ),
                )
            )
            if verified is None or issues:
                raise RuntimeError(
                    f"Retirement manifest failed post-install verification: "
                    f"{manifest_path}: {'; '.join(issues)}"
                )

    _install_apply_transaction(
        transaction_files,
        checkout_root=repo_path,
        expected_originals=expected_originals,
        pre_install_check=pre_install_check,
        post_install_check=post_install_check,
    )

    for target in unique_targets:
        print(f"retired {target.as_posix()}")
    for manifest in manifest_paths:
        print(f"signed {manifest.relative_to(repo_path).as_posix()}")


def _unreceipted_retirement_current_ownership_issues(
    payload: Mapping[str, object],
    *,
    repo_path: Path,
    manifest_label: str,
    roots: tuple[str, ...],
) -> list[str]:
    """Check uncommitted receipt owners without following filesystem links."""

    del roots
    reasons: list[str] = []
    inventory: dict[Path, bytes] = {}
    try:
        parents = [repo_path] + [
            child
            for child in repo_path.iterdir()
            if re.fullmatch(r"[a-z]{2}(?:-[a-z0-9_]+)*", child.name)
        ]
    except OSError as exc:
        return [f"{manifest_label} cannot establish unreceipted ownership: {exc}"]
    for parent in parents:
        for directory in _UNRECEIPTED_RETIREMENT_RECEIPT_DIRS:
            cursor = repo_path
            relative = (parent / directory).relative_to(repo_path)
            for part in relative.parts:
                cursor /= part
                try:
                    mode = cursor.lstat().st_mode
                except FileNotFoundError:
                    break
                except OSError as exc:
                    reasons.append(
                        f"{manifest_label} cannot establish unreceipted ownership: {exc}"
                    )
                    break
                if not stat.S_ISDIR(mode):
                    reasons.append(
                        f"{manifest_label} cannot establish unreceipted ownership: {cursor.relative_to(repo_path).as_posix()} is not a regular receipt directory"
                    )
                    break
            else:

                def unreadable(exc: OSError) -> None:
                    reasons.append(
                        f"{manifest_label} cannot establish unreceipted ownership: {exc}"
                    )

                for current, children, names in os.walk(
                    cursor, followlinks=False, onerror=unreadable
                ):
                    for name in list(children):
                        child = Path(current) / name
                        try:
                            regular = stat.S_ISDIR(child.lstat().st_mode)
                        except OSError:
                            regular = False
                        if not regular:
                            children.remove(name)
                            reasons.append(
                                f"{manifest_label} cannot establish unreceipted ownership: {child.relative_to(repo_path).as_posix()} is not a regular receipt directory"
                            )
                    for name in names:
                        if Path(name).suffix != ".json":
                            continue
                        path = Path(current) / name
                        try:
                            inventory[path.relative_to(repo_path)] = (
                                read_bounded_regular_file(
                                    repo_path,
                                    path,
                                    label="unreceipted ownership receipt",
                                    max_bytes=16 * 1024 * 1024,
                                    required_mode=0o644,
                                )
                            )
                        except (OSError, UnsafeCorpusPathError) as exc:
                            reasons.append(
                                f"{manifest_label} cannot establish unreceipted ownership: {exc}"
                            )
    return reasons + _unreceipted_retirement_ownership_issues(
        payload,
        manifest_label=manifest_label,
        inventory=inventory,
        location="in the working tree",
    )


def _target_admits_generalist_review_record(policy_repo_path: Path) -> bool:
    """Return whether new manifests for this repository carry the review record.

    A verifier older than #2146 rejects the field. The record is written only
    when the target's protected base verifies with the main encoder, which is
    never older than the encoder that writes, and sets no
    ``encoder_verifier_hold``: a hold verifies with one exact earlier commit,
    which may predate the field. The value comes from protected Git objects,
    so ``policy_repo_path`` must be inside the real checkout, not a staged
    copy of it; a malformed value refuses to sign.

    The mode and the hold come from one read of the protected table, that is
    from one protected commit: with two reads, a ref update between them
    could pair the mode of one commit with the hold of another.
    """

    table = _target_protected_workflow_toolchain_table(policy_repo_path)
    if not _protected_table_verifies_with_main(table):
        return False
    return table is not None and table.get("encoder_verifier_hold") is None


VERIFIER_IDENTITY_SCHEMA = "axiom-encode/verifier-identity/v1"

VERIFIER_MODE_ENCODER_MAIN = "encoder-main-changed-files"


def verifier_identity_record(
    expected_encoder_checkout: Path | None,
    *,
    producer_floor: str,
) -> dict[str, object]:
    """Return the record of an encoder-main changed-file verifier (#2093).

    The running encoder must be a clean checkout on official first-parent
    main, and the producer floor must be that commit or an ancestor of it.
    Raise when either is not proven.
    """

    floor = _validated_encoder_producer_floor(producer_floor)
    identity = _read_only_guard_encoder_execution_identity(expected_encoder_checkout)
    checkout = getattr(identity, "history_checkout", None)
    if checkout is None:
        raise RuntimeError("the verifier needs a Git checkout with main history")
    commit = identity["commit"]
    # The record names the running code, not only a checkout with the same
    # version string: the running package or its runtime attestation must
    # be this exact commit.
    running = _current_guard_encoder_execution_identity()
    if running.get("commit") != commit:
        raise RuntimeError(
            "the running encoder commit does not match the verifier checkout"
        )
    issue = _encoder_git_history_admission_issue(
        checkout, pin=floor, producer=commit, allow_equal=True
    )
    if issue:
        raise RuntimeError(f"the running encoder is not an admitted verifier: {issue}")
    return {
        "schema": VERIFIER_IDENTITY_SCHEMA,
        "mode": VERIFIER_MODE_ENCODER_MAIN,
        "verifier": {
            "repository": identity["repository"],
            "commit": commit,
            "version": identity["version"],
        },
        "producer_floor": floor,
    }


def cmd_verifier_identity(args) -> int:
    try:
        record = verifier_identity_record(
            getattr(args, "expected_encoder_checkout", None),
            producer_floor=args.encoder_producer_floor,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"verifier-identity: {exc}", file=sys.stderr)
        return 1
    text = json.dumps(record, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        Path(args.output).write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    return 0


class _LocalVerificationRoots(NamedTuple):
    corpus_release_public_key: str
    retired_corpus_release_public_keys: tuple[str, ...]
    apply_public_key: str | None
    eval_public_key: str | None


def _local_verification_encode_roots(args) -> _LocalVerificationRoots | None:
    """Return the verification-only public roots an encode was given, if any.

    Only explicit string arguments count; the roots are never read from the
    environment. The run is refused with --apply and under any protected
    signal (an attached signing broker, the trusted runtime, CI), so a
    protected run always keeps its own trust roots.
    """

    def _string_or_none(name: str) -> str | None:
        value = getattr(args, name, None)
        return value if isinstance(value, str) else None

    corpus_key = _string_or_none("corpus_release_public_key")
    raw_retired = getattr(args, "corpus_release_retired_public_key", None)
    retired = (
        tuple(value for value in raw_retired if isinstance(value, str))
        if isinstance(raw_retired, (list, tuple))
        else ()
    )
    apply_key = _string_or_none("apply_public_key")
    eval_key = _string_or_none("eval_public_key")
    if corpus_key is None:
        if retired or apply_key is not None or eval_key is not None:
            raise ValueError(
                "--corpus-release-retired-public-key, --apply-public-key and "
                "--eval-public-key require --corpus-release-public-key"
            )
        return None
    if getattr(args, "apply", False) is not False:
        raise ValueError(
            "encode --corpus-release-public-key is a verification-only local "
            "run and cannot --apply; land changes through the protected workflow"
        )
    if protected_process_signal_active():
        raise ValueError(
            "encode --corpus-release-public-key is a verification-only local "
            "run; it cannot run under an attached signing broker, the trusted "
            "runtime or CI"
        )
    return _LocalVerificationRoots(corpus_key, retired, apply_key, eval_key)


def _review_applied_pairs(
    rulespec_files: Sequence[Path], *, manifest_root: Path
) -> list[AppliedPair]:
    """Digest each RuleSpec file with its companion test, as they are now.

    Each pair carries the module's path under ``manifest_root``, the path the
    manifest lists it at. A file that cannot be read, or that is not under
    the root, contributes no pair, so a verdict cannot be bound to it.
    """

    pairs: list[AppliedPair] = []
    for path in rulespec_files:
        if path.name.endswith(RULESPEC_TEST_FILE_SUFFIX):
            continue
        test_path = _rulespec_test_path(path)
        try:
            manifest_path = path.relative_to(manifest_root).as_posix()
            rulespec = path.read_bytes()
            test = test_path.read_bytes() if test_path.is_file() else None
        except (OSError, ValueError):
            continue
        pairs.append(applied_pair(rulespec, test, rulespec_path=manifest_path))
    return pairs


_GENERALIST_REVIEW_STATE_ATTR = "_axiom_generalist_review_state"

# The record the manifest writer built against the files it signs.
_GENERALIST_REVIEW_APPLIED_RECORD_ATTR = "_axiom_generalist_review_applied_record"

_PRESERVED_COMPANION_TESTS_ATTR = "_axiom_preserved_companion_tests"

_REQUIRED_TEST_CASE_CONTRACTS_ATTR = "_axiom_required_test_case_contracts"

_PRESERVED_REPAIR_COMPANION_ATTR = "_axiom_preserved_repair_companion"


def _preserved_repair_companion_record(
    result: Any, test_file: Path
) -> dict[str, object] | None:
    """Check final bytes against the original seed, independently of retry context."""
    candidate = vars(result).get(_PRESERVED_REPAIR_COMPANION_ATTR)
    if candidate is None:
        return None
    from .repair_companion import preserved_companion_record

    if not isinstance(candidate, ValidationRetryCandidate) or candidate.tests is None:
        raise RuntimeError("Retained companion preservation state is malformed")
    try:
        record = preserved_companion_record(
            candidate.tests, test_file.read_bytes().decode("utf-8")
        )
    except (OSError, UnicodeError, ValueError) as exc:
        raise RuntimeError(f"Cannot apply repair: {exc}") from exc
    return {**record, "original_rulespec_sha256": candidate.rulespec_sha256}


def _immutable_planned_rulespec_digest_issue(
    result: Any,
    planned: Mapping[Path, bytes],
    relative_output: Path,
) -> str | None:
    """Return an issue when planned apply bytes replace an immutable RuleSpec."""

    expected = vars(result).get(_IMMUTABLE_RULESPEC_SHA256_ATTR)
    if expected is None:
        return None
    primary = planned.get(_canonical_apply_relative_path(relative_output))
    if primary is None or hashlib.sha256(primary).hexdigest() != expected:
        return "Tests-only repair changed the planned hash-bound RuleSpec bytes"
    return None


def _tests_only_companion_preservation_issue(
    result: Any,
    test_file: Path,
) -> str | None:
    """Return an issue when apply-time repairs escape the signed test contract."""

    attributes = vars(result)
    original = attributes.get(_PRESERVED_COMPANION_TESTS_ATTR)
    contracts = attributes.get(_REQUIRED_TEST_CASE_CONTRACTS_ATTR)
    if original is None and contracts is None:
        return None
    if not isinstance(original, str) or not isinstance(contracts, tuple):
        return "Tests-only repair companion preservation state is malformed"
    try:
        proposed = test_file.read_text()
    except (OSError, UnicodeError):
        return "Tests-only repair could not verify the final companion tests"
    if not _preserves_companion_test_cases(original, proposed, contracts):
        return "Tests-only repair changed companion tests outside the bound contract"
    return None


def _exact_dependent_review_refusal(result: object, *, required: bool) -> str | None:
    """Refuse required review until finalized migration files are reviewed."""

    contract = _result_legacy_replacement_contract(result)
    if (
        required
        and isinstance(contract, _LegacyReplacementContract)
        and contract.exact_dependents
    ):
        return (
            "encode --require-review cannot apply a legacy replacement with "
            "rewritten exact dependents: their finalized files are not covered "
            "by the generalist review"
        )
    return None


def _require_locked_legacy_replacement_base(
    checkout_root: Path,
    contract: _LegacyReplacementContract,
) -> None:
    """Recheck the complete immutable-base admission while the apply lock is held."""

    locked_head, locked_tree = _rulespec_migration_base_identity(checkout_root)
    if locked_head != contract.base_commit or locked_tree != contract.base_tree:
        raise RuntimeError(
            "Legacy replacement RuleSpec HEAD/tree changed after planning"
        )
    _require_legacy_replacement_clean_checkout(checkout_root)


class _ProofAtomKindRepair(NamedTuple):
    rule: str
    atom_index: int
    old_kind: str
    new_kind: str


class _UnclassifiedProofAtomKind(NamedTuple):
    rule: str
    atom_index: int
    reason: str


class _ProofAtomKindNormalizationResult(NamedTuple):
    content: str
    repairs: tuple[_ProofAtomKindRepair, ...]
    unclassified: tuple[_UnclassifiedProofAtomKind, ...]
    error: str | None


class _CustomProofAtomKindDerivation(NamedTuple):
    kind: str | None
    reason: str | None
    version_indices: tuple[int, ...]


class _ProofAtomKindCandidate(NamedTuple):
    rule: dict[str, object]
    atom: dict[str, object]
    rule_node: object
    atom_node: object
    node_path: tuple[object, ...]
    rule_name: str
    atom_index: int


_GENERATED_PROOF_RULE_KINDS = frozenset({"parameter", "derived", "derived_relation"})

_VERSION_OUTPUT_PROOF_PATH = re.compile(r"^versions\[(\d+)\]\.(?:formula|values)\b")


def _yaml_unique_mapping_value(node: object, key: str) -> object | None:
    if not isinstance(node, MappingNode):
        return None
    matches = [
        value_node
        for key_node, value_node in node.value
        if isinstance(key_node, ScalarNode) and key_node.value == key
    ]
    if len(matches) != 1:
        return None
    return matches[0]


def _yaml_node_reference_counts(root_node: object) -> Counter[int]:
    """Count every composed-node edge so aliases can be rejected before surgery."""
    references: Counter[int] = Counter()
    expanded: set[int] = set()
    pending = [root_node]
    while pending:
        node = pending.pop()
        references[id(node)] += 1
        if id(node) in expanded:
            continue
        expanded.add(id(node))
        if isinstance(node, MappingNode):
            for key_node, value_node in node.value:
                pending.extend((key_node, value_node))
        elif isinstance(node, SequenceNode):
            pending.extend(node.value)
    return references


def _yaml_mapping_has_unique_scalar_keys(node: object) -> bool:
    if not isinstance(node, MappingNode):
        return False
    keys: list[str] = []
    for key_node, _ in node.value:
        if not isinstance(key_node, ScalarNode):
            return False
        keys.append(key_node.value)
    return len(keys) == len(set(keys))


def _yaml_node_contains_merge_key(node: object) -> bool:
    """Return whether a composed derivation node contains a YAML merge key."""
    pending = [node]
    visited: set[int] = set()
    while pending:
        current = pending.pop()
        if current is None or id(current) in visited:
            continue
        visited.add(id(current))
        if isinstance(current, MappingNode):
            for key_node, value_node in current.value:
                if isinstance(key_node, ScalarNode) and (
                    key_node.value == "<<" or key_node.tag == "tag:yaml.org,2002:merge"
                ):
                    return True
                pending.extend((key_node, value_node))
        elif isinstance(current, SequenceNode):
            pending.extend(current.value)
    return False


def _proof_atom_nodes_from_rule_node(
    rule: dict[str, object],
    rule_node: object,
) -> tuple[object, tuple[object, ...]]:
    """Follow the same metadata/top-level proof route as the parsed rule."""
    node_path: list[object] = [rule_node]
    metadata = rule.get("metadata")
    use_metadata_proof = isinstance(metadata, dict) and isinstance(
        metadata.get("proof"), dict
    )
    if use_metadata_proof:
        metadata_node = _yaml_unique_mapping_value(rule_node, "metadata")
        node_path.append(metadata_node)
        proof_node = _yaml_unique_mapping_value(metadata_node, "proof")
    else:
        proof_node = _yaml_unique_mapping_value(rule_node, "proof")
    node_path.append(proof_node)
    atoms_node = _yaml_unique_mapping_value(proof_node, "atoms")
    node_path.append(atoms_node)
    return atoms_node, tuple(node_path)


def _proof_derivation_nodes(
    rule_node: object,
    version_indices: tuple[int, ...],
) -> tuple[object, ...]:
    versions_node = _yaml_unique_mapping_value(rule_node, "versions")
    nodes: list[object] = [versions_node]
    if not isinstance(versions_node, SequenceNode):
        return tuple(nodes)
    for version_index in version_indices:
        version_node = (
            versions_node.value[version_index]
            if version_index < len(versions_node.value)
            else None
        )
        nodes.append(version_node)
    return tuple(nodes)


def _yaml_node_path_is_unambiguous(
    node_path: tuple[object, ...],
    reference_counts: Counter[int],
) -> bool:
    for node in node_path:
        if node is None or reference_counts[id(node)] != 1:
            return False
        if isinstance(node, MappingNode) and not _yaml_mapping_has_unique_scalar_keys(
            node
        ):
            return False
    return True


def _proof_version_output_kind(
    rule: dict[str, object],
    version: object,
) -> tuple[str | None, str | None]:
    if not isinstance(version, dict):
        return None, "selected version is not a mapping"

    has_formula = "formula" in version
    has_values = "values" in version
    if has_formula and has_values:
        return None, "selected version declares both formula and values"
    if has_values:
        if not isinstance(version.get("values"), dict):
            return None, "selected version values are not a mapping"
        if str(rule.get("kind") or "").strip() != "parameter":
            return None, "versioned values belong to a non-parameter rule"
        return "parameter_table", None
    if has_formula:
        if version.get("formula") is None:
            return None, "selected version formula is null"
        return _generated_proof_atom_kind(rule), None
    return None, "selected version declares neither formula nor values"


def _derived_custom_proof_atom_kind(
    rule: dict[str, object],
    atom: dict[str, object],
) -> _CustomProofAtomKindDerivation:
    rule_kind = str(rule.get("kind") or "").strip()
    if rule_kind not in _GENERATED_PROOF_RULE_KINDS:
        return _CustomProofAtomKindDerivation(
            None,
            f"unsupported rule kind {rule_kind or '<missing>'}",
            (),
        )

    versions = rule.get("versions")
    if not isinstance(versions, list) or not versions:
        return _CustomProofAtomKindDerivation(
            None, "rule has no non-empty versions list", ()
        )

    path = str(atom.get("path") or "").strip()
    if not path:
        return _CustomProofAtomKindDerivation(None, "proof atom path is missing", ())
    normalized_path = re.sub(r"\s+", "", path).rstrip(".")
    normalized_path = re.sub(r"^versions\.", "versions[0].", normalized_path)
    match = _VERSION_OUTPUT_PROOF_PATH.match(normalized_path)
    if match is not None:
        version_index = int(match.group(1))
        if version_index >= len(versions):
            return _CustomProofAtomKindDerivation(
                None,
                f"proof atom path selects missing version {version_index}",
                (),
            )
        kind, reason = _proof_version_output_kind(rule, versions[version_index])
        return _CustomProofAtomKindDerivation(kind, reason, (version_index,))

    if normalized_path != "versions":
        return _CustomProofAtomKindDerivation(
            None, "proof atom path does not identify a generated output", ()
        )

    version_kinds: list[str] = []
    for version_index, version in enumerate(versions):
        version_kind, reason = _proof_version_output_kind(rule, version)
        if version_kind is None:
            return _CustomProofAtomKindDerivation(
                None,
                f"broad versions path is not classifiable: {reason}",
                tuple(range(version_index + 1)),
            )
        version_kinds.append(version_kind)
    if len(set(version_kinds)) != 1:
        return _CustomProofAtomKindDerivation(
            None,
            "broad versions path spans mixed formula and values outputs",
            tuple(range(len(versions))),
        )
    return _CustomProofAtomKindDerivation(
        version_kinds[0], None, tuple(range(len(versions)))
    )


def _replacement_for_proof_kind_scalar(
    content: str,
    node: object,
    *,
    old_kind: str,
    new_kind: str,
) -> tuple[int, int, str] | None:
    if not isinstance(node, ScalarNode):
        return None
    if not isinstance(node.value, str) or node.value.strip() != old_kind:
        return None
    start = node.start_mark.index
    end = node.end_mark.index
    scalar = content[start:end]
    if scalar == old_kind:
        replacement = new_kind
    elif scalar == f"'{old_kind}'":
        replacement = f"'{new_kind}'"
    elif scalar == f'"{old_kind}"':
        replacement = f'"{new_kind}"'
    else:
        return None
    return start, end, replacement


def _normalize_invalid_proof_atom_kinds(
    content: str,
) -> _ProofAtomKindNormalizationResult:
    """Normalize known invalid proof kinds without rewriting unrelated YAML bytes."""
    try:
        payload = yaml.safe_load(content) or {}
        root_node = yaml.compose(content)
    except (yaml.YAMLError, ValueError) as exc:
        return _ProofAtomKindNormalizationResult(content, (), (), str(exc))
    if not isinstance(payload, dict) or not isinstance(root_node, MappingNode):
        return _ProofAtomKindNormalizationResult(content, (), (), None)

    rules = payload.get("rules")
    rules_node = _yaml_unique_mapping_value(root_node, "rules")
    if not isinstance(rules, list):
        return _ProofAtomKindNormalizationResult(content, (), (), None)
    rule_nodes = rules_node.value if isinstance(rules_node, SequenceNode) else []

    reference_counts = _yaml_node_reference_counts(root_node)
    candidates: list[_ProofAtomKindCandidate] = []
    for rule_index, rule in enumerate(rules):
        if not isinstance(rule, dict):
            continue
        rule_name = str(rule.get("name") or f"rules[{rule_index}]").strip()
        rule_name = rule_name or f"rules[{rule_index}]"
        atoms = _proof_atoms_from_rule(rule)
        if not isinstance(atoms, list):
            continue
        rule_node = rule_nodes[rule_index] if rule_index < len(rule_nodes) else None
        atoms_node, proof_node_path = _proof_atom_nodes_from_rule_node(rule, rule_node)
        atom_nodes = atoms_node.value if isinstance(atoms_node, SequenceNode) else []
        for atom_index, atom in enumerate(atoms):
            if not isinstance(atom, dict):
                continue
            kind = str(atom.get("kind") or "").strip()
            if kind not in {"custom", "rate", "threshold"}:
                continue
            atom_node = atom_nodes[atom_index] if atom_index < len(atom_nodes) else None
            candidates.append(
                _ProofAtomKindCandidate(
                    rule,
                    atom,
                    rule_node,
                    atom_node,
                    (root_node, rules_node, *proof_node_path, atom_node),
                    rule_name,
                    atom_index,
                )
            )

    span_counts: Counter[tuple[int, int]] = Counter()
    for candidate in candidates:
        kind_node = _yaml_unique_mapping_value(candidate.atom_node, "kind")
        if isinstance(kind_node, ScalarNode):
            span_counts[(kind_node.start_mark.index, kind_node.end_mark.index)] += 1

    replacements: list[tuple[int, int, str]] = []
    repairs: list[_ProofAtomKindRepair] = []
    unclassified: list[_UnclassifiedProofAtomKind] = []
    for candidate in candidates:
        old_kind = str(candidate.atom.get("kind") or "").strip()
        derivation_nodes: tuple[object, ...] = ()
        if old_kind in {"rate", "threshold"}:
            new_kind, reason = "parameter", None
        else:
            derivation = _derived_custom_proof_atom_kind(candidate.rule, candidate.atom)
            new_kind, reason = derivation.kind, derivation.reason
            derivation_nodes = _proof_derivation_nodes(
                candidate.rule_node, derivation.version_indices
            )
            if any(_yaml_node_contains_merge_key(node) for node in derivation_nodes):
                new_kind = None
                reason = "YAML merge key appears on the rule/version derivation route"
        if new_kind is None:
            unclassified.append(
                _UnclassifiedProofAtomKind(
                    candidate.rule_name,
                    candidate.atom_index,
                    reason or "rule structure is not classifiable",
                )
            )
            continue

        kind_node = _yaml_unique_mapping_value(candidate.atom_node, "kind")
        if not _yaml_node_path_is_unambiguous(
            (*candidate.node_path, kind_node, *derivation_nodes), reference_counts
        ):
            if old_kind == "custom":
                unclassified.append(
                    _UnclassifiedProofAtomKind(
                        candidate.rule_name,
                        candidate.atom_index,
                        "YAML proof atom route is ambiguous or aliased",
                    )
                )
            continue
        replacement = _replacement_for_proof_kind_scalar(
            content,
            kind_node,
            old_kind=old_kind,
            new_kind=new_kind,
        )
        if replacement is None or span_counts[(replacement[0], replacement[1])] != 1:
            if old_kind == "custom":
                unclassified.append(
                    _UnclassifiedProofAtomKind(
                        candidate.rule_name,
                        candidate.atom_index,
                        "kind scalar cannot be rewritten safely",
                    )
                )
            continue
        replacements.append(replacement)
        repairs.append(
            _ProofAtomKindRepair(
                candidate.rule_name, candidate.atom_index, old_kind, new_kind
            )
        )

    normalized = content
    for start, end, replacement in sorted(replacements, reverse=True):
        normalized = normalized[:start] + replacement + normalized[end:]
    return _ProofAtomKindNormalizationResult(
        normalized,
        tuple(repairs),
        tuple(unclassified),
        None,
    )


def _normalize_invalid_proof_atom_kinds_file(
    rules_file: Path,
) -> _ProofAtomKindNormalizationResult:
    try:
        original_bytes = rules_file.read_bytes()
        original = original_bytes.decode("utf-8")
    except (OSError, UnicodeError) as exc:
        return _ProofAtomKindNormalizationResult("", (), (), str(exc))
    result = _normalize_invalid_proof_atom_kinds(original)
    if result.content != original:
        normalized_bytes = result.content.encode("utf-8")
        try:
            mode = stat.S_IMODE(rules_file.stat().st_mode)
            _atomic_replace_bytes(
                rules_file,
                normalized_bytes,
                mode=mode,
            )
        except (OSError, RuntimeError, UnicodeError) as exc:
            try:
                current_bytes = rules_file.read_bytes()
            except OSError as read_exc:
                return _ProofAtomKindNormalizationResult(
                    "",
                    (),
                    (),
                    f"{exc}; failed to verify target after write error: {read_exc}",
                )
            if current_bytes == normalized_bytes:
                return _ProofAtomKindNormalizationResult(
                    result.content,
                    result.repairs,
                    result.unclassified,
                    f"{exc} (normalized bytes were installed, but directory "
                    "durability could not be confirmed)",
                )
            if current_bytes != original_bytes:
                return _ProofAtomKindNormalizationResult(
                    "",
                    (),
                    (),
                    f"{exc}; target bytes no longer match original or normalized content",
                )
            return _ProofAtomKindNormalizationResult(original, (), (), str(exc))
    return result


def _enforce_canonical_concept_registry(
    *,
    candidate_files: list[Path],
    relative_output: Path,
    policy_repo_path: Path | None = None,
) -> list[Path]:
    """Refuse to apply a generated encoding that violates the concept registry.

    Raises RuntimeError listing every violation so the encoder caller can
    surface them. Returns repaired test files. Run before any file copy so a
    bad encode never lands in the live rules repo.
    """
    registry = load_concept_registry()
    apply_anchor = _relative_output_to_anchor(
        relative_output,
        policy_repo_path=policy_repo_path,
    )
    files = [f for f in candidate_files if f and f.exists()]
    repaired = auto_repair_test_yaml_canonical_violations(
        files,
        registry,
        apply_anchor=apply_anchor,
    )
    if repaired:
        print(
            "  apply=auto_repaired_test_yaml_canonical_refs:"
            + ",".join(p.name for p in repaired)
        )
    violations = validate_generated_against_registry(
        files, registry, apply_anchor=apply_anchor
    )
    if not violations:
        return repaired
    lines = [str(v) for v in violations]
    raise RuntimeError(
        "Canonical concept registry violations — refusing to apply:\n  "
        + "\n  ".join(lines)
    )


def _supplemental_source_attestation_issues(
    supplemental_files: dict[Path, str],
    *,
    attestation: dict[str, object] | None,
    require_source_verification: bool = False,
) -> list[str]:
    """Reject supplemental RuleSpecs that cannot share the primary source pin.

    An apply manifest currently carries one primary source attestation.  It
    must not cover an automatically repaired dependent whose own corpus path or
    stored-body hash points somewhere else.  Test companions are not RuleSpec
    modules and therefore do not participate in source pinning.
    """

    issues: list[str] = []
    for relative_path, content in sorted(
        supplemental_files.items(), key=lambda item: item[0].as_posix()
    ):
        if relative_path.suffix != RULESPEC_FILE_SUFFIX or relative_path.name.endswith(
            RULESPEC_TEST_FILE_SUFFIX
        ):
            continue
        try:
            payload = yaml.safe_load(content)
        except (UnicodeError, yaml.YAMLError, ValueError) as exc:
            if require_source_verification:
                issues.append(f"{relative_path.as_posix()} is not valid YAML: {exc}")
            continue
        if not isinstance(payload, dict):
            if require_source_verification:
                issues.append(
                    f"{relative_path.as_posix()} must be a RuleSpec YAML mapping"
                )
            continue
        if payload.get("format") != "rulespec/v1":
            if require_source_verification:
                issues.append(
                    f"{relative_path.as_posix()} must declare format: rulespec/v1"
                )
            continue
        module = payload.get("module")
        verification = (
            module.get("source_verification") if isinstance(module, dict) else None
        )
        if not isinstance(verification, dict):
            if require_source_verification:
                issues.append(
                    f"{relative_path.as_posix()} is missing module.source_verification"
                )
            continue
        source_pinned = bool(_source_verification_citation_paths(verification)) or (
            "source_sha256" in verification
        )
        if not source_pinned and not require_source_verification:
            continue
        label = relative_path.as_posix()
        if attestation is None:
            issues.append(
                f"{label} declares source_verification without the primary "
                "resolver source_attestation"
            )
            continue
        issues.extend(
            f"{label}: {issue}"
            for issue in _source_attestation_binding_issues(attestation, verification)
        )
    return issues


def _planned_apply_file_bytes(
    output_file: Path,
    *,
    relative_output: Path,
    supplemental_files: Mapping[Path, str],
) -> tuple[dict[Path, bytes], bool]:
    """Materialize the exact validated bytes to install under one content root."""

    planned: dict[Path, bytes] = {
        _canonical_apply_relative_path(relative_output): output_file.read_bytes()
    }
    test_source = _rulespec_test_path(output_file)
    relative_test = _rulespec_test_path(relative_output)
    wrote_empty_companion_test = False
    if test_source.is_file():
        planned[_canonical_apply_relative_path(relative_test)] = (
            test_source.read_bytes()
        )
    elif _needs_empty_deferred_companion_test(output_file):
        planned[_canonical_apply_relative_path(relative_test)] = (
            EMPTY_DEFERRED_COMPANION_TEST
        )
        wrote_empty_companion_test = True

    roots = tuple(sorted(RULESPEC_ATOMIC_MODULE_ROOTS))
    for raw_path, content in supplemental_files.items():
        path = _canonical_apply_relative_path(raw_path)
        if not _is_protected_rulespec_yaml_path(path, roots=roots):
            raise RuntimeError(
                f"Supplemental apply path is not protected RuleSpec YAML: {path}"
            )
        if not isinstance(content, str):
            raise RuntimeError(f"Supplemental apply content is not text: {path}")
        planned[path] = content.encode("utf-8")
    return planned, wrote_empty_companion_test


def _require_planned_apply_bytes_match_validation_snapshot(
    result,
    planned: Mapping[Path, bytes],
    *,
    relative_output: Path,
    wrote_empty_companion_test: bool,
) -> None:
    """Reject bytes captured during a swap-and-restore after validation."""

    snapshot = getattr(result, _APPLY_VALIDATION_SNAPSHOT_ATTR, None)
    if not isinstance(snapshot, dict):
        raise RuntimeError("Apply validation snapshot is missing")
    output = snapshot.get("output")
    test = snapshot.get("test")
    supplemental = snapshot.get("supplemental")
    if (
        not isinstance(output, dict)
        or not isinstance(test, dict)
        or not isinstance(supplemental, list)
    ):
        raise RuntimeError("Apply validation snapshot has malformed artifact bindings")

    expected: dict[Path, str] = {}
    canonical_output = _canonical_apply_relative_path(relative_output)
    output_sha256 = output.get("sha256")
    if not isinstance(output_sha256, str):
        raise RuntimeError("Apply validation snapshot lacks generated output digest")
    expected[canonical_output] = output_sha256

    relative_test = _canonical_apply_relative_path(
        _rulespec_test_path(canonical_output)
    )
    if test.get("exists") is True:
        test_sha256 = test.get("sha256")
        if not isinstance(test_sha256, str):
            raise RuntimeError("Apply validation snapshot lacks companion test digest")
        expected[relative_test] = test_sha256
    elif wrote_empty_companion_test:
        expected[relative_test] = hashlib.sha256(
            EMPTY_DEFERRED_COMPANION_TEST
        ).hexdigest()

    for item in supplemental:
        if not isinstance(item, dict):
            raise RuntimeError(
                "Apply validation snapshot has malformed supplemental binding"
            )
        raw_path = item.get("path")
        sha256 = item.get("sha256")
        if not isinstance(raw_path, str) or not isinstance(sha256, str):
            raise RuntimeError(
                "Apply validation snapshot has malformed supplemental binding"
            )
        expected[_canonical_apply_relative_path(Path(raw_path))] = sha256

    actual = {
        _canonical_apply_relative_path(path): hashlib.sha256(raw).hexdigest()
        for path, raw in planned.items()
    }
    if actual != expected:
        raise RuntimeError(
            "Cannot apply generated RuleSpec: planned bytes do not match the "
            "successful overlay validation snapshot"
        )


def _planned_manifest_source_verifications(
    content_root: Path,
    planned: Mapping[Path, bytes],
) -> tuple[list[tuple[str, dict[str, object]]], str]:
    """Load source bindings only from the already snapshot-checked apply bytes."""

    root_identity = canonical_rulespec_root_identity(content_root)
    if root_identity is None:
        raise RuntimeError("Cannot derive canonical RuleSpec root for staged manifest")
    verifications: list[tuple[str, dict[str, object]]] = []
    for raw_relative, raw in planned.items():
        relative = _canonical_apply_relative_path(raw_relative)
        if not _is_protected_rulespec_yaml_path(
            relative,
            roots=tuple(sorted(RULESPEC_ATOMIC_MODULE_ROOTS)),
        ) or relative.name.endswith(RULESPEC_TEST_FILE_SUFFIX):
            continue
        label = (Path(content_root.name) / relative).as_posix()
        try:
            rulespec = yaml.safe_load(raw.decode("utf-8"))
        except (UnicodeError, yaml.YAMLError, RecursionError) as exc:
            raise RuntimeError(
                f"Cannot attest planned apply bytes for {label}: invalid YAML"
            ) from exc
        if not isinstance(rulespec, dict) or rulespec.get("format") != "rulespec/v1":
            raise RuntimeError(
                f"Cannot attest planned apply bytes for {label}: expected rulespec/v1"
            )
        plural_source_issues = find_plural_corpus_citation_path_issues(rulespec)
        if plural_source_issues:
            raise RuntimeError(
                f"Cannot attest planned apply bytes for {label}: "
                + "; ".join(plural_source_issues)
            )
        module = rulespec.get("module")
        verification = (
            module.get("source_verification") if isinstance(module, dict) else None
        )
        if not isinstance(verification, dict):
            raise RuntimeError(
                f"Cannot attest planned apply bytes for {label}: missing "
                "module.source_verification"
            )
        if not _source_verification_citation_paths(verification):
            raise RuntimeError(
                f"Cannot attest planned apply bytes for {label}: missing corpus source"
            )
        verifications.append((label, verification))
    if not verifications:
        raise RuntimeError(
            "Cannot attest a staged manifest without a protected primary RuleSpec"
        )
    return verifications, root_identity


def _expected_planned_manifest_source_attestation(
    *,
    result_metadata: Mapping[str, object],
    content_root: Path,
    planned: Mapping[Path, bytes],
    local_corpus_release: LocalCorpusRelease,
) -> dict[str, object]:
    """Resolve the exact attestation allowed for snapshot-checked apply bytes."""

    backend = str(result_metadata.get("backend") or "").strip().lower()
    if backend not in APPLIED_ENCODING_GENERATED_BACKENDS:
        raise RuntimeError(f"Cannot attest non-generated backend {backend!r}")
    verifications, rulespec_root = _planned_manifest_source_verifications(
        content_root,
        planned,
    )
    provided_raw = result_metadata.get("source_attestation")
    provided = copy.deepcopy(provided_raw) if isinstance(provided_raw, dict) else None
    if backend in APPLIED_ENCODING_ENCODER_BACKENDS:
        if provided is None:
            raise RuntimeError(
                "Cannot attest model-generated planned bytes without source_attestation"
            )
        candidate_paths = [str(provided["requested_corpus_citation_path"])]
    else:
        candidate_paths = sorted(
            {
                citation_path
                for _relative, verification in verifications
                for citation_path in _source_verification_citation_paths(verification)
            }
        )

    failures: list[str] = []
    for citation_path in candidate_paths:
        candidate = _resolver_attestation_for_manifest_source(
            citation_path,
            local_corpus_release=local_corpus_release,
            rulespec_root=rulespec_root,
        )
        if provided is not None:
            mismatched_fields = [
                field
                for field, expected in candidate.items()
                if field != "rulespec_root" and provided.get(field) != expected
            ]
            if mismatched_fields:
                raise RuntimeError(
                    "Validated source_attestation differs from the exact signed "
                    "corpus release: " + ", ".join(sorted(mismatched_fields))
                )
        binding_issues = [
            f"{relative}: {issue}"
            for relative, verification in verifications
            for issue in _source_attestation_binding_issues(
                candidate,
                verification,
                require_source_sha256=(backend in APPLIED_ENCODING_ENCODER_BACKENDS),
            )
        ]
        if not binding_issues:
            return candidate
        failures.extend(binding_issues)
    raise RuntimeError(
        "Cannot bind staged manifest source attestation to planned bytes: "
        + "; ".join(dict.fromkeys(failures))
    )


def _stage_signed_apply_manifest(
    result,
    *,
    output_root: Path,
    content_root: Path,
    corpus_path: Path,
    relative_output: Path,
    planned: Mapping[Path, bytes],
    run_id: str | None,
    signing_broker: SigningBroker,
    axiom_encode_git: dict[str, object],
    allow_shrink: bool = False,
) -> tuple[Path, bytes]:
    """Build and sign the complete manifest in an isolated canonical checkout."""

    checkout_root = _rulespec_checkout_root(content_root)
    toolchain = load_rulespec_toolchain(content_root)
    if toolchain.root != checkout_root:
        raise RuntimeError("RuleSpec toolchain root changed during apply staging")

    with tempfile.TemporaryDirectory(
        dir=checkout_root.parent,
        prefix=f".{checkout_root.name}-apply-stage-",
    ) as temporary:
        staged_checkout = Path(temporary) / checkout_root.name
        staged_content_root = staged_checkout / content_root.name
        staged_content_root.mkdir(parents=True)
        for config_relative in (
            Path(".axiom/toolchain.toml"),
            Path("known-validation-gaps.yaml"),
        ):
            source = checkout_root / config_relative
            raw = read_bounded_regular_file(
                checkout_root,
                source,
                label=f"RuleSpec apply staging file {config_relative}",
                max_bytes=2_000_000,
            )
            target = staged_checkout / config_relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)

        staged_applied: list[Path] = []
        for relative_path, raw in planned.items():
            target = staged_content_root / relative_path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)
            staged_applied.append(target)

        staged_manifest = _write_applied_encoding_manifest(
            result,
            output_root=output_root,
            policy_repo_path=staged_content_root,
            corpus_path=corpus_path,
            relative_output=relative_output,
            applied_files=staged_applied,
            run_id=run_id,
            signing_broker=signing_broker,
            axiom_encode_git=axiom_encode_git,
            existing_manifest_path=(
                None
                if _result_legacy_replacement_contract(result) is not None
                else (
                    checkout_root
                    / _applied_encoding_manifest_path(
                        Path(content_root.name) / relative_output
                    )
                )
            ),
            allow_shrink=allow_shrink,
            # The staged checkout holds no Git objects; the record gate reads
            # the protected base of the real one.
            review_record_gate_root=content_root,
        )
        manifest_relative = staged_manifest.relative_to(staged_checkout)
        return manifest_relative, staged_manifest.read_bytes()


def _stage_signed_legacy_replacement_provenance(
    result,
    *,
    contract: _LegacyReplacementContract,
    checkout_root: Path,
    content_root: Path,
    planned: Mapping[Path, bytes],
    model_manifest_relative: Path,
    model_manifest_bytes: bytes,
    signing_broker: SigningBroker,
    axiom_encode_git: Mapping[str, object],
    local_corpus_release: LocalCorpusRelease,
) -> tuple[Path, bytes, Path, bytes, dict[Path, bytes]]:
    """Wrap one fresh v5 model manifest in an authenticated replacement proof."""

    if (
        contract.provision_index_base is not None
        and not contract.provision_index_finalized
    ):
        raise RuntimeError("Cannot sign replacement with a pending provision index")

    try:
        model_manifest = json.loads(model_manifest_bytes.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise RuntimeError("Fresh replacement model manifest is invalid JSON") from exc
    if not isinstance(model_manifest, dict):
        raise RuntimeError("Fresh replacement model manifest is not an object")
    if (
        model_manifest.get("schema_version") != APPLIED_ENCODING_MANIFEST_SCHEMA
        or model_manifest.get("tool") != APPLIED_ENCODING_MODEL_TOOL
        or model_manifest.get("backend") not in APPLIED_ENCODING_ENCODER_BACKENDS
    ):
        raise RuntimeError(
            "Legacy replacement requires a fresh current-v5 model apply manifest"
        )
    if _applied_encoding_manifest_signature_issue(model_manifest, signing_broker):
        raise RuntimeError("Fresh replacement model manifest signature is invalid")

    model_manifest_sha256 = hashlib.sha256(model_manifest_bytes).hexdigest()
    expected_live_hashes = {
        (Path(content_root.name) / relative).as_posix(): hashlib.sha256(raw).hexdigest()
        for relative, raw in planned.items()
    }
    model_live_files = model_manifest.get("applied_files")
    model_live_hashes = (
        {
            str(item["path"]): str(item["sha256"])
            for item in model_live_files
            if isinstance(item, dict)
            and set(item) == {"path", "sha256"}
            and isinstance(item.get("path"), str)
            and isinstance(item.get("sha256"), str)
        }
        if isinstance(model_live_files, list)
        else {}
    )
    if model_live_hashes != expected_live_hashes or len(model_live_hashes) != len(
        model_live_files or []
    ):
        raise RuntimeError(
            "Fresh replacement model manifest does not bind exact planned live files"
        )
    live_files = copy.deepcopy(model_live_files)
    live_paths = {str(item["path"]) for item in live_files}
    rewrite_files = [
        {
            "path": rewrite.path.as_posix(),
            "sha256": rewrite.after_sha256,
        }
        for rewrite in contract.rewrites
    ]
    metadata_files = [
        {
            "path": rewrite.path.as_posix(),
            "sha256": rewrite.after_sha256,
        }
        for rewrite in contract.metadata_reconciliations
    ]
    deleted_files = [
        {"path": item.path.as_posix(), "deleted": True}
        for item in contract.deleted_files
        if item.path.as_posix() not in live_paths
    ]
    deleted_files.extend(
        {"path": item.path.as_posix(), "deleted": True}
        for successor in contract.retained_successors
        for item in successor.legacy_files
    )
    scheduled_dependents = [
        {
            "primary": dependent.primary.as_posix(),
            "files": [
                {
                    "path": item.path.as_posix(),
                    "before_sha256": item.before_sha256,
                    "replacements": list(item.replacements),
                }
                for item in dependent.files
            ],
        }
        | (
            {"source_citation": dependent.source_citation}
            if dependent.source_citation is not None
            else {}
        )
        for dependent in contract.scheduled_dependents
    ]
    exact_dependents = [
        {
            "primary": dependent.primary.as_posix(),
            "legacy_manifest": {
                "path": dependent.legacy_manifest.path.as_posix(),
                "sha256": dependent.legacy_manifest.sha256,
            },
            "legacy_files": [
                {"path": item.path.as_posix(), "sha256": item.sha256}
                for item in dependent.legacy_files
            ],
            "live_files": [
                {"path": item.path.as_posix(), "sha256": item.sha256}
                for item in dependent.live_files
            ],
            "concept_replacements": list(dependent.concept_replacements),
            "source_verification_migration": (
                {
                    "legacy_corpus_citation_paths": list(
                        dependent.source_verification_migration.legacy_corpus_citation_paths
                    ),
                    "corpus_citation_path": (
                        dependent.source_verification_migration.corpus_citation_path
                    ),
                }
                if dependent.source_verification_migration is not None
                else None
            ),
            "rewrites": [
                {
                    "path": item.path.as_posix(),
                    "before_sha256": item.before_sha256,
                    "after_sha256": item.after_sha256,
                    "replacements": list(item.replacements),
                    "proof_import_repairs": item.proof_import_repairs,
                    "proof_excerpt_reanchors": list(item.proof_excerpt_reanchors),
                }
                for item in dependent.rewrites
            ],
        }
        for dependent in contract.exact_dependents
    ]
    destination_predecessor_files = [
        {"path": item.path.as_posix(), "sha256": item.sha256}
        for item in contract.destination_predecessor_files
    ]
    retained_successors: list[dict[str, object]] = []
    for successor in contract.retained_successors:
        try:
            legacy_payload = json.loads(successor.legacy_manifest.raw.decode("utf-8"))
            successor_payload = json.loads(
                successor.successor_manifest.raw.decode("utf-8")
            )
        except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
            raise RuntimeError(
                "Retained-successor evidence changed after contract admission"
            ) from exc
        owner_class = (
            APPLIED_ENCODING_LEGACY_MANUAL_OWNER_CLASS
            if isinstance(legacy_payload, dict)
            and (
                legacy_payload.get("tool") == "axiom-encode sign-applied-files"
                or legacy_payload.get("backend") == "manual"
            )
            else APPLIED_ENCODING_LEGACY_OWNER_CLASS
        )
        retained_successors.append(
            {
                "source": successor.source.as_posix(),
                "destination": successor.destination.as_posix(),
                "legacy_owner_class": owner_class,
                "legacy_manifest": {
                    "path": successor.legacy_manifest.path.as_posix(),
                    "sha256": successor.legacy_manifest.sha256,
                },
                "legacy_files": [
                    {"path": item.path.as_posix(), "sha256": item.sha256}
                    for item in successor.legacy_files
                ],
                "successor_manifest": {
                    "path": successor.successor_manifest.path.as_posix(),
                    "sha256": successor.successor_manifest.sha256,
                    "payload": successor_payload,
                },
                "successor_files": [
                    {"path": item.path.as_posix(), "sha256": item.sha256}
                    for item in successor.successor_files
                ],
            }
        )
    metadata_reconciliations = [
        {
            "path": item.path.as_posix(),
            "before_sha256": item.before_sha256,
            "after_sha256": item.after_sha256,
            "operations": list(item.replacements),
        }
        for item in contract.metadata_reconciliations
    ]
    post_migration_waiver_sha256 = next(
        (
            item.after_sha256
            for item in contract.metadata_reconciliations
            if item.path == Path("known-validation-gaps.yaml")
        ),
        verify_rulespec_validation_waiver_set(checkout_root),
    )
    receipt_identity = receipt_identity_payload(
        base_commit=contract.base_commit,
        base_tree=contract.base_tree,
        legacy_manifest_sha256=contract.legacy_manifest.sha256,
        model_manifest_sha256=model_manifest_sha256,
        live_files=live_files,
        deleted_files=deleted_files,
        rewrites=[
            {
                "path": item.path.as_posix(),
                "before_sha256": item.before_sha256,
                "after_sha256": item.after_sha256,
                "replacements": list(item.replacements),
            }
            for item in contract.rewrites
        ],
        scheduled_dependents=scheduled_dependents,
        exact_dependents=exact_dependents,
        destination_predecessor_class=contract.destination_predecessor_class,
        destination_predecessor_files=destination_predecessor_files,
        retained_successors=retained_successors,
        metadata_reconciliations=metadata_reconciliations,
    )
    receipt_id = receipt_identity_sha256(receipt_identity)
    receipt_relative = (
        APPLIED_ENCODING_LEGACY_REPLACEMENT_RECEIPT_DIR / f"{receipt_id}.json"
    )
    validation_execution = model_manifest.get("validation_execution")
    if not isinstance(validation_execution, dict):
        raise RuntimeError(
            "Fresh replacement model manifest lacks validation execution provenance"
        )
    receipt = {
        "schema_version": APPLIED_ENCODING_LEGACY_REPLACEMENT_RECEIPT_SCHEMA,
        "generated_at": _utc_now_iso(),
        "tool": APPLIED_ENCODING_LEGACY_REPLACEMENT_TOOL,
        "repository": {
            "base_commit": contract.base_commit,
            "head_commit": contract.base_commit,
            "base_tree": contract.base_tree,
        },
        "axiom_encode_version": __version__,
        "axiom_encode_git": dict(axiom_encode_git),
        VALIDATION_WAIVER_SET_SHA256_FIELD: post_migration_waiver_sha256,
        "corpus_release": {
            "name": local_corpus_release.name,
            "content_sha256": local_corpus_release.content_sha256,
            "selector_sha256": local_corpus_release.selector_sha256,
        },
        "validation_execution": copy.deepcopy(validation_execution),
        "legacy": {
            "owner_class": APPLIED_ENCODING_LEGACY_OWNER_CLASS,
            "trusted_generated_provenance": False,
            "manifest": {
                "path": contract.legacy_manifest.path.as_posix(),
                "sha256": contract.legacy_manifest.sha256,
            },
            "files": [
                {"path": item.path.as_posix(), "sha256": item.sha256}
                for item in contract.deleted_files
            ],
        },
        "replacement": {
            "source": contract.source.as_posix(),
            "destination": contract.destination.as_posix(),
            "model_manifest_path": model_manifest_relative.as_posix(),
            "model_manifest_sha256": model_manifest_sha256,
            "live_files": live_files,
            "rewrites": receipt_identity["rewrites"],
            "scheduled_dependents": scheduled_dependents,
            "exact_dependents": exact_dependents,
            "destination_predecessor_class": (contract.destination_predecessor_class),
            "destination_predecessor_files": destination_predecessor_files,
            "retained_successors": retained_successors,
            "metadata_reconciliations": metadata_reconciliations,
        },
        "replacement_manifest": model_manifest,
    }
    _sign_applied_encoding_manifest(receipt, signing_broker)
    receipt_bytes = (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode(
        "utf-8"
    )
    receipt_sha256 = hashlib.sha256(receipt_bytes).hexdigest()

    exact_dependent_manifests: dict[Path, bytes] = {}
    for dependent in contract.exact_dependents:
        dependent_manifest_relative = _applied_encoding_manifest_path(dependent.primary)
        exact_manifest = {
            "schema_version": APPLIED_ENCODING_MANIFEST_SCHEMA,
            "generated_at": _utc_now_iso(),
            "tool": APPLIED_ENCODING_LEGACY_EXACT_DEPENDENT_TOOL,
            "axiom_encode_version": __version__,
            "axiom_encode_git": dict(axiom_encode_git),
            VALIDATION_WAIVER_SET_SHA256_FIELD: receipt[
                VALIDATION_WAIVER_SET_SHA256_FIELD
            ],
            "applied_files": [
                {"path": item.path.as_posix(), "sha256": item.sha256}
                for item in dependent.live_files
            ],
            "legacy_migration": {
                "receipt_path": receipt_relative.as_posix(),
                "receipt_sha256": receipt_sha256,
                "primary": dependent.primary.as_posix(),
                "legacy_manifest_path": dependent.legacy_manifest.path.as_posix(),
                "legacy_manifest_sha256": dependent.legacy_manifest.sha256,
            },
        }
        _sign_applied_encoding_manifest(exact_manifest, signing_broker)
        exact_dependent_manifests[dependent_manifest_relative] = (
            json.dumps(exact_manifest, indent=2, sort_keys=True) + "\n"
        ).encode("utf-8")

    for successor, evidence in zip(
        contract.retained_successors,
        retained_successors,
        strict=True,
    ):
        successor_manifest_relative = successor.successor_manifest.path
        retained_manifest = {
            "schema_version": APPLIED_ENCODING_MANIFEST_SCHEMA,
            "generated_at": _utc_now_iso(),
            "tool": APPLIED_ENCODING_LEGACY_RETAINED_SUCCESSOR_TOOL,
            "axiom_encode_version": __version__,
            "axiom_encode_git": dict(axiom_encode_git),
            VALIDATION_WAIVER_SET_SHA256_FIELD: receipt[
                VALIDATION_WAIVER_SET_SHA256_FIELD
            ],
            "applied_files": [
                {"path": item.path.as_posix(), "sha256": item.sha256}
                for item in successor.successor_files
            ],
            "legacy_migration": {
                "receipt_path": receipt_relative.as_posix(),
                "receipt_sha256": receipt_sha256,
                "source": successor.source.as_posix(),
                "destination": successor.destination.as_posix(),
                "legacy_manifest_path": successor.legacy_manifest.path.as_posix(),
                "legacy_manifest_sha256": successor.legacy_manifest.sha256,
                "successor_manifest_sha256": successor.successor_manifest.sha256,
            },
            "retained_successor_manifest": copy.deepcopy(
                evidence["successor_manifest"]["payload"]
            ),
        }
        _sign_applied_encoding_manifest(retained_manifest, signing_broker)
        exact_dependent_manifests[successor_manifest_relative] = (
            json.dumps(retained_manifest, indent=2, sort_keys=True) + "\n"
        ).encode("utf-8")

    outer_manifest = {
        "schema_version": APPLIED_ENCODING_MANIFEST_SCHEMA,
        "generated_at": _utc_now_iso(),
        "tool": APPLIED_ENCODING_LEGACY_REPLACEMENT_TOOL,
        "axiom_encode_version": __version__,
        "axiom_encode_git": dict(axiom_encode_git),
        VALIDATION_WAIVER_SET_SHA256_FIELD: receipt[VALIDATION_WAIVER_SET_SHA256_FIELD],
        "applied_files": [
            *live_files,
            *rewrite_files,
            *metadata_files,
            *deleted_files,
        ],
        "replacement_manifest": model_manifest,
        "replacement": {
            "receipt_path": receipt_relative.as_posix(),
            "receipt_sha256": receipt_sha256,
            "legacy_manifest_path": contract.legacy_manifest.path.as_posix(),
            "legacy_manifest_sha256": contract.legacy_manifest.sha256,
        },
        "source_attestation": copy.deepcopy(model_manifest["source_attestation"]),
    }
    _sign_applied_encoding_manifest(outer_manifest, signing_broker)
    outer_bytes = (json.dumps(outer_manifest, indent=2, sort_keys=True) + "\n").encode(
        "utf-8"
    )
    return (
        model_manifest_relative,
        outer_bytes,
        receipt_relative,
        receipt_bytes,
        exact_dependent_manifests,
    )


def _staged_manifest_expected_waiver_bindings(
    content_root: Path,
    *,
    covered_paths: set[str],
    validated_waiver_set_sha256: object,
) -> dict[str, object]:
    """Return the per-file waiver bindings the validated ledger implies."""

    try:
        toolchain_root = load_rulespec_toolchain(content_root).root
        waivers = _validation_waiver_set_for_sha256(
            toolchain_root, validated_waiver_set_sha256
        )
        return _validation_waivers.build_file_waiver_bindings(waivers, covered_paths)
    except (OSError, ValueError) as exc:
        raise RuntimeError(
            f"Apply validation snapshot waiver ledger is unavailable: {exc}"
        ) from exc


def _require_staged_manifest_matches_validation_snapshot(
    result,
    manifest_bytes: bytes,
    *,
    output_root: Path,
    content_root: Path,
    planned: Mapping[Path, bytes],
    run_id: str | None,
    signing_broker: SigningBroker,
    axiom_encode_git: Mapping[str, object],
    local_corpus_release: LocalCorpusRelease,
) -> None:
    """Reject a manifest built from transient bytes or execution metadata."""

    snapshot = getattr(result, _APPLY_VALIDATION_SNAPSHOT_ATTR, None)
    if not isinstance(snapshot, dict):
        raise RuntimeError("Apply validation snapshot is missing")
    try:
        payload = json.loads(manifest_bytes.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise RuntimeError("Staged apply manifest is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise RuntimeError("Staged apply manifest must be a JSON object")
    signature_issue = _applied_encoding_manifest_signature_issue(
        payload,
        signing_broker,
    )
    if signature_issue:
        raise RuntimeError(f"Staged apply manifest {signature_issue}")

    result_metadata = snapshot.get("result_metadata")
    validation_execution = snapshot.get("validation_execution")
    manifest_validation_execution = snapshot.get("manifest_validation_execution")
    output = snapshot.get("output")
    trace = snapshot.get("trace")
    context = snapshot.get("context_manifest")
    if (
        not isinstance(result_metadata, dict)
        or not isinstance(validation_execution, dict)
        or not isinstance(manifest_validation_execution, dict)
        or not isinstance(output, dict)
        or not isinstance(trace, dict)
        or not isinstance(context, dict)
    ):
        raise RuntimeError("Apply validation snapshot has malformed manifest bindings")

    release_identity = (
        local_corpus_release.name,
        local_corpus_release.content_sha256,
        local_corpus_release.selector_sha256,
    )
    expected_release_identity = (
        snapshot.get("corpus_release"),
        snapshot.get("corpus_release_content_sha256"),
        snapshot.get("corpus_release_selector_sha256"),
    )
    if release_identity != expected_release_identity:
        raise RuntimeError(
            "Staged apply manifest used a different signed corpus release"
        )

    policy_identity = validation_execution.get("policy_root_identity")
    encoder_identity = validation_execution.get("axiom_encode_identity")
    if not isinstance(policy_identity, dict) or not isinstance(encoder_identity, dict):
        raise RuntimeError("Apply validation snapshot lacks execution provenance")
    encoder_kind = encoder_identity.get("kind")
    if (
        encoder_kind not in ("git", APPLY_IDENTITY_SOURCE_TRUSTED_RUNTIME)
        or encoder_identity.get("dirty") is not False
    ):
        raise RuntimeError(
            "Cannot sign an apply manifest from an uncommitted encoder execution"
        )
    # Path B (axiom_encode_git) and Path A (encoder_identity) are two views of the
    # same encoder identity and must agree on root/commit/version. In
    # trusted-runtime mode the shared "root" is the attestation path Path A also
    # recorded as its "path", so this cross-check holds unchanged for both modes.
    if (
        axiom_encode_git.get("root") != encoder_identity.get("path")
        or axiom_encode_git.get("commit") != encoder_identity.get("commit")
        or axiom_encode_git.get("dirty_tracked") is not False
        or axiom_encode_git.get("version") != encoder_identity.get("version")
    ):
        raise RuntimeError(
            "Staged apply manifest encoder provenance does not match overlay validation"
        )
    if encoder_kind == APPLY_IDENTITY_SOURCE_TRUSTED_RUNTIME and (
        axiom_encode_git.get("identity_source") != APPLY_IDENTITY_SOURCE_TRUSTED_RUNTIME
        or encoder_identity.get("identity_source")
        != APPLY_IDENTITY_SOURCE_TRUSTED_RUNTIME
    ):
        raise RuntimeError(
            "Staged apply manifest encoder provenance does not match overlay validation"
        )

    expected_source_attestation = _expected_planned_manifest_source_attestation(
        result_metadata=result_metadata,
        content_root=content_root,
        planned=planned,
        local_corpus_release=local_corpus_release,
    )
    expected_applied_files = [
        {
            "path": (Path(content_root.name) / relative).as_posix(),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
        for relative, raw in planned.items()
    ]
    manifest_only_refresh = vars(result).get(_MANIFEST_ONLY_REFRESH_ATTR) is True
    expected_fields = {
        "schema_version": APPLIED_ENCODING_MANIFEST_SCHEMA,
        "tool": result_metadata.get("tool"),
        "axiom_encode_version": __version__,
        "axiom_encode_git": dict(axiom_encode_git),
        "generation_prompt_sha256": result_metadata.get("generation_prompt_sha256"),
        "run_id": run_id,
        "citation": result_metadata.get("citation"),
        "runner": result_metadata.get("runner"),
        "backend": result_metadata.get("backend"),
        "model": result_metadata.get("model"),
        "generated_output_root": str(output_root),
        "generated_output_file": output.get("path"),
        "generated_output_sha256": output.get("sha256"),
        "trace_file": trace.get("path") or None,
        "trace_sha256": trace.get("sha256"),
        "context_manifest_file": (
            None if manifest_only_refresh else context.get("path") or None
        ),
        "context_manifest_sha256": (
            None if manifest_only_refresh else context.get("sha256")
        ),
        "applied_files": expected_applied_files,
        "source_attestation": expected_source_attestation,
        "validation_execution": manifest_validation_execution,
    }
    if result_metadata.get("codex_cli_version") is not None:
        expected_fields["codex_cli_version"] = result_metadata["codex_cli_version"]
        expected_fields["codex_cli_sha256"] = result_metadata["codex_cli_sha256"]
    # The writer chose the waiver shape from the target's protected base
    # (#2092); either shape must describe the validated ledger exactly.
    if VALIDATION_WAIVER_BINDINGS_FIELD in payload:
        if VALIDATION_WAIVER_SET_SHA256_FIELD in payload:
            raise RuntimeError("Staged apply manifest carries both waiver shapes")
        expected_fields[VALIDATION_WAIVER_BINDINGS_FIELD] = (
            _staged_manifest_expected_waiver_bindings(
                content_root,
                covered_paths={item["path"] for item in expected_applied_files},
                validated_waiver_set_sha256=policy_identity.get(
                    "validation_waiver_set_sha256"
                ),
            )
        )
    else:
        expected_fields[VALIDATION_WAIVER_SET_SHA256_FIELD] = policy_identity.get(
            "validation_waiver_set_sha256"
        )
    mismatched = [
        field
        for field, expected in expected_fields.items()
        if payload.get(field) != expected
    ]
    if mismatched:
        raise RuntimeError(
            "Staged apply manifest does not match the successful validation "
            "snapshot: " + ", ".join(sorted(mismatched))
        )


def _apply_transaction_file_digest(path: Path) -> str | None:
    """Return a regular file digest, ``None`` for absence, and reject indirection."""

    snapshot = _apply_transaction_file_snapshot(path)
    if snapshot is None:
        return None
    _raw, digest, _mode = snapshot
    return digest


def _apply_generated_encoding_result(
    result,
    *,
    output_root: Path,
    policy_repo_path: Path,
    corpus_path: Path,
    run_id: str | None = None,
    supplemental_files: dict[Path, str] | None = None,
    signing_broker: SigningBroker | None = None,
    allow_shrink: bool = False,
) -> list[Path]:
    """Validate, pre-sign, and transactionally install one generated encoding."""
    output_file = Path(str(getattr(result, "output_file", "") or ""))
    relative_output = _relative_generated_output_path(result, output_root=output_root)
    content_root = _rulespec_apply_content_root(policy_repo_path, relative_output)
    checkout_root = _rulespec_checkout_root(content_root)
    review_state = vars(result).get(_GENERALIST_REVIEW_STATE_ATTR)
    if isinstance(review_state, GeneralistReviewState):
        review_refusal = _exact_dependent_review_refusal(
            result, required=review_state.required
        )
        if review_refusal is not None:
            raise ReviewRequirementRefused(review_refusal)
    # Direct internal callers receive the same killed-process recovery ordering
    # as the public encode --apply entrypoint.
    _recover_apply_transaction(checkout_root)
    signing_broker = signing_broker or _require_applied_encoding_manifest_signer()
    axiom_encode_git = _require_clean_axiom_encode_git_provenance()
    backend = str(getattr(result, "backend", "") or "").strip().lower()
    supplemental_files = dict(supplemental_files or {})
    legacy_replacement = _result_legacy_replacement_contract(result)
    if legacy_replacement is not None and not isinstance(
        legacy_replacement,
        _LegacyReplacementContract,
    ):
        raise RuntimeError("Legacy replacement contract is malformed")

    supplemental_source_issues = _supplemental_source_attestation_issues(
        supplemental_files,
        attestation=_generated_result_source_attestation(result),
        require_source_verification=backend in APPLIED_ENCODING_ENCODER_BACKENDS,
    )
    if supplemental_source_issues:
        raise RuntimeError(
            "Cannot apply supplemental source-verifying RuleSpec(s): "
            + "; ".join(supplemental_source_issues)
        )
    immutable_issue = _immutable_rulespec_digest_issue(result, output_file)
    if immutable_issue is not None:
        raise RuntimeError(immutable_issue)
    _stamp_generated_source_attestation_for_apply(result, output_file)
    immutable_issue = _immutable_rulespec_digest_issue(result, output_file)
    if immutable_issue is not None:
        raise RuntimeError(immutable_issue)

    _enforce_canonical_concept_registry(
        candidate_files=[output_file, _rulespec_test_path(output_file)],
        relative_output=relative_output,
        policy_repo_path=policy_repo_path,
    )
    companion_issue = _tests_only_companion_preservation_issue(
        result,
        _rulespec_test_path(output_file),
    )
    if companion_issue is not None:
        raise RuntimeError(companion_issue)
    _preserved_repair_companion_record(result, _rulespec_test_path(output_file))

    local_corpus_release = load_rulespec_local_corpus_release(
        content_root,
        corpus_path,
    )
    _require_unchanged_successful_apply_validation(
        result,
        output_root=output_root,
        policy_repo_path=content_root,
        relative_output=relative_output,
        supplemental_files=supplemental_files,
        local_corpus_release=local_corpus_release,
    )
    _enforce_no_apply_collision(
        source_file=output_file,
        target_file=content_root / relative_output,
        authorized_replacement=_result_replacement_overlay_scope(result),
        relative_output=relative_output,
        rules_repo_path=content_root,
    )
    planned, wrote_empty_companion_test = _planned_apply_file_bytes(
        output_file,
        relative_output=relative_output,
        supplemental_files=supplemental_files,
    )
    immutable_issue = _immutable_planned_rulespec_digest_issue(
        result,
        planned,
        relative_output,
    )
    if immutable_issue is not None:
        raise RuntimeError(immutable_issue)
    _require_planned_apply_bytes_match_validation_snapshot(
        result,
        planned,
        relative_output=relative_output,
        wrote_empty_companion_test=wrote_empty_companion_test,
    )
    manifest_relative, manifest_bytes = _stage_signed_apply_manifest(
        result,
        output_root=output_root,
        content_root=content_root,
        corpus_path=corpus_path,
        relative_output=relative_output,
        planned=planned,
        run_id=run_id,
        signing_broker=signing_broker,
        axiom_encode_git=axiom_encode_git,
        allow_shrink=allow_shrink,
    )
    model_manifest_bytes = manifest_bytes
    # Re-open the live toolchain and every evidence artifact after manifest
    # construction so a concurrent mutation cannot be smuggled into install.
    final_corpus_release = load_rulespec_local_corpus_release(
        content_root,
        corpus_path,
    )
    _require_staged_manifest_matches_validation_snapshot(
        result,
        manifest_bytes,
        output_root=output_root,
        content_root=content_root,
        planned=planned,
        run_id=run_id,
        signing_broker=signing_broker,
        axiom_encode_git=axiom_encode_git,
        local_corpus_release=final_corpus_release,
    )
    _require_unchanged_successful_apply_validation(
        result,
        output_root=output_root,
        policy_repo_path=content_root,
        relative_output=relative_output,
        supplemental_files=supplemental_files,
        local_corpus_release=final_corpus_release,
    )

    receipt_relative: Path | None = None
    receipt_bytes: bytes | None = None
    exact_dependent_manifest_bytes: dict[Path, bytes] = {}
    if legacy_replacement is not None:
        (
            manifest_relative,
            manifest_bytes,
            receipt_relative,
            receipt_bytes,
            exact_dependent_manifest_bytes,
        ) = _stage_signed_legacy_replacement_provenance(
            result,
            contract=legacy_replacement,
            checkout_root=checkout_root,
            content_root=content_root,
            planned=planned,
            model_manifest_relative=manifest_relative,
            model_manifest_bytes=model_manifest_bytes,
            signing_broker=signing_broker,
            axiom_encode_git=axiom_encode_git,
            local_corpus_release=final_corpus_release,
        )

    applied = [content_root / relative_path for relative_path in planned]
    manifest_path = checkout_root / manifest_relative
    transaction_files = [
        *[
            (content_root / relative_path, raw)
            for relative_path, raw in planned.items()
        ],
        (manifest_path, manifest_bytes),
    ]
    if legacy_replacement is not None:
        assert receipt_relative is not None
        assert receipt_bytes is not None
        transaction_files.extend(
            (checkout_root / rewrite.path, rewrite.raw)
            for rewrite in legacy_replacement.rewrites
        )
        transaction_files.extend(
            (checkout_root / rewrite.path, rewrite.raw)
            for rewrite in legacy_replacement.metadata_reconciliations
        )
        transaction_files.extend(
            (checkout_root / item.path, item.raw)
            for dependent in legacy_replacement.exact_dependents
            for item in dependent.live_files
        )
        transaction_files.extend(
            (checkout_root / path, raw)
            for path, raw in exact_dependent_manifest_bytes.items()
        )
        written_targets = {
            target for target, raw in transaction_files if raw is not None
        }
        transaction_files.extend(
            (checkout_root / item.path, None)
            for item in legacy_replacement.deleted_files
            if checkout_root / item.path not in written_targets
        )
        transaction_files.extend(
            (checkout_root / item.path, None)
            for successor in legacy_replacement.retained_successors
            for item in successor.legacy_files
            if checkout_root / item.path not in written_targets
        )
        old_manifest_path = checkout_root / legacy_replacement.legacy_manifest.path
        if old_manifest_path not in written_targets:
            transaction_files.append((old_manifest_path, None))
        transaction_files.extend(
            (checkout_root / successor.legacy_manifest.path, None)
            for successor in legacy_replacement.retained_successors
            if checkout_root / successor.legacy_manifest.path not in written_targets
        )
        transaction_files.append((checkout_root / receipt_relative, receipt_bytes))
    for target, _raw in transaction_files:
        _ensure_safe_apply_target(checkout_root, target)

    snapshot = getattr(result, _APPLY_VALIDATION_SNAPSHOT_ATTR, None)
    snapshot_execution = (
        snapshot.get("validation_execution") if isinstance(snapshot, dict) else None
    )
    expected_policy_files = (
        snapshot_execution.get("policy_content_files")
        if isinstance(snapshot_execution, dict)
        else None
    )
    if not isinstance(expected_policy_files, dict):
        raise RuntimeError("Apply validation snapshot lacks original file identities")
    expected_originals: dict[Path, str | None] = {
        content_root / relative_path: expected_policy_files.get(
            _canonical_apply_relative_path(relative_path).as_posix()
        )
        for relative_path in planned
    }
    expected_originals[manifest_path] = _apply_transaction_file_digest(manifest_path)
    if legacy_replacement is not None:
        for item in legacy_replacement.destination_predecessor_files:
            expected_originals[checkout_root / item.path] = item.sha256
        for rewrite in legacy_replacement.rewrites:
            expected_originals[checkout_root / rewrite.path] = rewrite.before_sha256
        for rewrite in legacy_replacement.metadata_reconciliations:
            expected_originals[checkout_root / rewrite.path] = rewrite.before_sha256
        for item in legacy_replacement.deleted_files:
            expected_originals[checkout_root / item.path] = item.sha256
        expected_originals[checkout_root / legacy_replacement.legacy_manifest.path] = (
            legacy_replacement.legacy_manifest.sha256
        )
        for dependent in legacy_replacement.exact_dependents:
            for item in dependent.legacy_files:
                expected_originals[checkout_root / item.path] = item.sha256
            expected_originals[checkout_root / dependent.legacy_manifest.path] = (
                dependent.legacy_manifest.sha256
            )
        for successor in legacy_replacement.retained_successors:
            for item in successor.legacy_files:
                expected_originals[checkout_root / item.path] = item.sha256
            for item in successor.successor_files:
                expected_originals[checkout_root / item.path] = item.sha256
            expected_originals[checkout_root / successor.legacy_manifest.path] = (
                successor.legacy_manifest.sha256
            )
            expected_originals[checkout_root / successor.successor_manifest.path] = (
                successor.successor_manifest.sha256
            )
        assert receipt_relative is not None
        expected_originals[checkout_root / receipt_relative] = None
    new_manifest_applied_files = {
        (Path(content_root.name) / relative_path).as_posix()
        for relative_path in planned
    }

    def pre_install_check() -> None:
        # The transaction lock is now held. Recheck the live destination so a
        # concurrent manifest expansion after staging cannot be overwritten.
        if legacy_replacement is not None:
            _require_locked_legacy_replacement_base(
                checkout_root,
                legacy_replacement,
            )
        if legacy_replacement is None:
            _require_applied_manifest_not_shrunk(
                manifest_path,
                new_applied_files=new_manifest_applied_files,
                allow_shrink=allow_shrink,
            )
        locked_release = load_rulespec_local_corpus_release(
            content_root,
            corpus_path,
        )
        _require_staged_manifest_matches_validation_snapshot(
            result,
            model_manifest_bytes,
            output_root=output_root,
            content_root=content_root,
            planned=planned,
            run_id=run_id,
            signing_broker=signing_broker,
            axiom_encode_git=axiom_encode_git,
            local_corpus_release=locked_release,
        )
        _require_unchanged_successful_apply_validation(
            result,
            output_root=output_root,
            policy_repo_path=content_root,
            relative_output=relative_output,
            supplemental_files=supplemental_files,
            local_corpus_release=locked_release,
        )

    def post_install_check() -> None:
        _require_apply_post_install_closure(
            result,
            output_root=output_root,
            policy_repo_path=content_root,
            relative_output=relative_output,
            supplemental_files=supplemental_files,
            corpus_path=corpus_path,
            planned=planned,
            manifest_path=manifest_path,
            manifest_bytes=manifest_bytes,
            legacy_replacement=legacy_replacement,
            receipt_path=(
                checkout_root / receipt_relative
                if receipt_relative is not None
                else None
            ),
            receipt_bytes=receipt_bytes,
            exact_dependent_manifest_bytes=exact_dependent_manifest_bytes,
            signing_broker=signing_broker,
        )

    _install_apply_transaction(
        transaction_files,
        checkout_root=checkout_root,
        expected_originals=expected_originals,
        pre_install_check=pre_install_check,
        post_install_check=post_install_check,
        historical_manifest_deletions=(
            frozenset({checkout_root / legacy_replacement.legacy_manifest.path})
            if legacy_replacement is not None
            else frozenset()
        ),
    )
    applied.append(manifest_path)
    if receipt_relative is not None:
        applied.append(checkout_root / receipt_relative)
    if legacy_replacement is not None:
        applied.extend(
            checkout_root / item.path
            for dependent in legacy_replacement.exact_dependents
            for item in dependent.live_files
        )
        applied.extend(checkout_root / path for path in exact_dependent_manifest_bytes)
    if wrote_empty_companion_test:
        print("  apply=generated_empty_deferred_companion_test")
    return applied


def _needs_empty_deferred_companion_test(output_file: Path) -> bool:
    """Return whether a generated deferred module needs an empty test companion."""
    try:
        payload = yaml.safe_load(output_file.read_text())
    except (OSError, yaml.YAMLError, ValueError):
        return False
    # The reviewer call uses the same rule, so it shows the reviewer the
    # companion exactly when this plan writes it.
    return deferred_module_needs_empty_companion_test(payload)


def _resolver_attestation_for_manifest_source(
    citation_path: str,
    *,
    local_corpus_release: LocalCorpusRelease,
    rulespec_root: str,
) -> dict[str, object]:
    """Resolve one source and add only deterministic writer-owned bindings."""

    try:
        canonical_citation = require_canonical_corpus_citation_path(citation_path)
    except CorpusResolutionError as exc:
        raise ValueError(
            "Manifest source citation must be an exact canonical corpus identity: "
            f"{exc}"
        ) from exc
    source_unit = resolve_corpus_source_unit(
        canonical_citation,
        local_corpus_release,
    )
    normalized_source = source_unit.body.replace("\r\n", "\n").replace("\r", "\n")
    return {
        **source_unit.source_attestation,
        "generation_input_sha256": hashlib.sha256(
            normalized_source.encode("utf-8")
        ).hexdigest(),
        "rulespec_root": rulespec_root,
    }


def _resolver_owned_manifest_source_attestation(
    result,
    *,
    manifest_root: Path,
    applied_files: Sequence[Path],
    local_corpus_release: LocalCorpusRelease,
) -> dict[str, object]:
    """Return the single resolver attestation binding every covered RuleSpec."""

    backend = str(getattr(result, "backend", "") or "").strip().lower()
    if backend not in APPLIED_ENCODING_GENERATED_BACKENDS:
        raise RuntimeError(f"Cannot sign non-generated backend {backend!r}")
    verifications, rulespec_root = _manifest_primary_source_verifications(
        manifest_root=manifest_root,
        applied_files=applied_files,
    )
    provided = _generated_result_source_attestation(result)
    candidate_paths: list[str]
    if backend in APPLIED_ENCODING_ENCODER_BACKENDS:
        if provided is None:
            raise RuntimeError(
                "Cannot sign a model-generated RuleSpec without resolver "
                "source_attestation"
            )
        structure_issues = _source_attestation_structure_issues(provided)
        if structure_issues:
            raise RuntimeError(
                "Cannot sign a model result with incomplete source_attestation: "
                + "; ".join(structure_issues)
            )
        candidate_paths = [str(provided["requested_corpus_citation_path"])]
    else:
        candidate_paths = sorted(
            {
                citation_path
                for _relative, verification in verifications
                for citation_path in _source_verification_citation_paths(verification)
            }
        )

    candidate_failures: list[str] = []
    for citation_path in candidate_paths:
        try:
            candidate = _resolver_attestation_for_manifest_source(
                citation_path,
                local_corpus_release=local_corpus_release,
                rulespec_root=rulespec_root,
            )
        except ValueError as exc:
            candidate_failures.append(f"{citation_path}: {exc}")
            continue
        if provided is not None:
            mismatched_fields = [
                field
                for field, expected in candidate.items()
                if field != "rulespec_root" and provided.get(field) != expected
            ]
            if mismatched_fields:
                raise RuntimeError(
                    "Cannot sign a model result whose source_attestation differs "
                    "from the explicit signed corpus release: "
                    + ", ".join(sorted(mismatched_fields))
                )
        binding_issues = [
            f"{relative}: {issue}"
            for relative, verification in verifications
            for issue in _source_attestation_binding_issues(
                candidate,
                verification,
                require_source_sha256=(backend in APPLIED_ENCODING_ENCODER_BACKENDS),
            )
        ]
        if not binding_issues:
            return candidate
        candidate_failures.extend(binding_issues)

    detail = "; ".join(dict.fromkeys(candidate_failures))
    raise RuntimeError(
        "Cannot sign one source_attestation that binds every covered protected "
        f"RuleSpec{': ' + detail if detail else ''}"
    )


def _write_applied_encoding_manifest(
    result,
    *,
    output_root: Path,
    policy_repo_path: Path,
    corpus_path: Path,
    relative_output: Path,
    applied_files: list[Path],
    axiom_encode_git: dict[str, object],
    signing_broker: SigningBroker,
    run_id: str | None = None,
    existing_manifest_path: Path | None = None,
    allow_shrink: bool = False,
    review_record_gate_root: Path | None = None,
) -> Path:
    """Record that live RuleSpec files were installed by the encoder."""
    content_root = _rulespec_apply_content_root(policy_repo_path, relative_output)
    manifest_root, manifest_relative_output = _resolve_applied_manifest_placement(
        content_root=content_root,
        relative_output=relative_output,
    )
    manifest_path = manifest_root / _applied_encoding_manifest_path(
        manifest_relative_output
    )
    context_manifest_raw = str(getattr(result, "context_manifest_file", "") or "")
    trace_file_raw = str(getattr(result, "trace_file", "") or "")
    output_file_raw = str(getattr(result, "output_file", "") or "")
    context_manifest = (
        Path(context_manifest_raw).resolve() if context_manifest_raw else None
    )
    trace_file = Path(trace_file_raw).resolve() if trace_file_raw else None
    output_file = Path(output_file_raw).resolve() if output_file_raw else None
    tool = getattr(result, "tool", None)
    if not isinstance(tool, str) or not tool.strip():
        tool = APPLIED_ENCODING_MODEL_TOOL
    backend = str(getattr(result, "backend", "") or "").strip().lower()
    encoder_execution_identity = _current_guard_encoder_execution_identity()
    if backend not in APPLIED_ENCODING_ENCODER_BACKENDS:
        raise RuntimeError(f"Cannot sign non-generated backend {backend!r}")
    if tool != APPLIED_ENCODING_MODEL_TOOL:
        raise RuntimeError(
            "Cannot sign a model-generated RuleSpec with a non-allowlisted tool"
        )
    unique_applied_files: list[Path] = []
    seen_applied_paths: set[str] = set()
    for path in applied_files:
        relative_path = path.relative_to(manifest_root).as_posix()
        if Path(relative_path).suffix != RULESPEC_FILE_SUFFIX:
            raise RuntimeError(
                "Cannot sign an applied RuleSpec manifest containing a file "
                f"without the canonical {RULESPEC_FILE_SUFFIX} extension: "
                f"{relative_path}"
            )
        if relative_path in seen_applied_paths:
            continue
        seen_applied_paths.add(relative_path)
        unique_applied_files.append(path)
    _require_applied_manifest_not_shrunk(
        existing_manifest_path or manifest_path,
        new_applied_files=seen_applied_paths,
        allow_shrink=allow_shrink,
    )
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    local_corpus_release = load_rulespec_local_corpus_release(
        policy_repo_path,
        corpus_path,
    )
    source_attestation = _resolver_owned_manifest_source_attestation(
        result,
        manifest_root=manifest_root,
        applied_files=unique_applied_files,
        local_corpus_release=local_corpus_release,
    )
    codex_cli_version, codex_cli_sha256 = _result_codex_cli_provenance(result)
    if backend == "codex" and (codex_cli_version is None or codex_cli_sha256 is None):
        raise RuntimeError("Codex backend result has no trusted CLI provenance")
    manifest_only_refresh = vars(result).get(_MANIFEST_ONLY_REFRESH_ATTR) is True
    payload = {
        "schema_version": APPLIED_ENCODING_MANIFEST_SCHEMA,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "tool": tool,
        "axiom_encode_version": __version__,
        "axiom_encode_git": axiom_encode_git,
        "generation_prompt_sha256": getattr(result, "generation_prompt_sha256", None),
        "run_id": run_id,
        "citation": str(getattr(result, "citation", "") or ""),
        "runner": str(getattr(result, "runner", "") or ""),
        "backend": backend,
        "model": str(getattr(result, "model", "") or ""),
        "generated_output_root": str(output_root),
        "generated_output_file": str(output_file) if output_file is not None else None,
        "generated_output_sha256": _sha256_file(output_file)
        if output_file is not None and output_file.is_file()
        else None,
        "trace_file": str(trace_file) if trace_file is not None else None,
        "trace_sha256": _sha256_file(trace_file)
        if trace_file is not None and trace_file.is_file()
        else None,
        "context_manifest_file": (
            None
            if manifest_only_refresh
            else str(context_manifest)
            if context_manifest is not None
            else None
        ),
        "context_manifest_sha256": (
            None
            if manifest_only_refresh
            else _sha256_file(context_manifest)
            if context_manifest is not None and context_manifest.is_file()
            else None
        ),
        "applied_files": [
            {
                "path": path.relative_to(manifest_root).as_posix(),
                "sha256": _sha256_file(path),
            }
            for path in unique_applied_files
        ],
    }
    if codex_cli_version is not None:
        payload["codex_cli_version"] = codex_cli_version
        payload["codex_cli_sha256"] = codex_cli_sha256
    payload["source_attestation"] = source_attestation
    validation_snapshot = getattr(
        result,
        _APPLY_VALIDATION_SNAPSHOT_ATTR,
        None,
    )
    validation_execution = (
        validation_snapshot.get("manifest_validation_execution")
        if isinstance(validation_snapshot, dict)
        else None
    )
    if not isinstance(validation_execution, dict):
        raise RuntimeError(
            "Cannot sign a model-generated RuleSpec without bound validation "
            "execution provenance"
        )
    if _encoder_identity_binding_core(
        validation_execution.get("axiom_encode")
    ) != _encoder_identity_binding_core(encoder_execution_identity):
        raise RuntimeError(
            "Cannot sign model validation from a different encoder commit or version"
        )
    payload["validation_execution"] = copy.deepcopy(validation_execution)
    preservation = _preserved_repair_companion_record(
        result, manifest_root / _rulespec_test_path(manifest_relative_output)
    )
    if preservation is not None:
        payload["repair_companion_preservation"] = preservation
    validated_policy = validation_execution.get("policy_pre_apply")
    per_file_shape = _target_uses_per_file_waiver_bindings(policy_repo_path)
    review_state = vars(result).get(_GENERALIST_REVIEW_STATE_ATTR)
    if review_state is not None:
        # The record is built against the files this manifest signs, so a
        # verdict on other content is recorded as unavailable, never as passed.
        if not isinstance(review_state, GeneralistReviewState):
            raise RuntimeError("Generalist review state is malformed")
        review_record = build_generalist_review_record(
            review_state,
            _review_applied_pairs(unique_applied_files, manifest_root=manifest_root),
            [
                (str(item["path"]), str(item["sha256"]))
                for item in payload["applied_files"]
            ],
            # The reviewer read this encode's own module, which the manifest
            # lists at this path. A dependent at another path stays
            # unreviewed, also when its bytes equal a reviewed file.
            reviewed_rulespec_path=manifest_relative_output.as_posix(),
        )
        # The encode outcome reports this record, also when the target's
        # manifest cannot carry it or the requirement refuses below.
        setattr(
            result,
            _GENERALIST_REVIEW_APPLIED_RECORD_ATTR,
            copy.deepcopy(review_record),
        )
        if review_state.required:
            refusal = review_requirement_refusal(review_record)
            if refusal is not None:
                raise ReviewRequirementRefused(refusal)
        # The protected base is read from the real checkout: a staged copy
        # has no Git objects, so it can never show that the target opted in.
        if _target_admits_generalist_review_record(
            review_record_gate_root or policy_repo_path
        ):
            payload[GENERALIST_REVIEW_FIELD] = review_record
    if per_file_shape:
        payload[VALIDATION_WAIVER_BINDINGS_FIELD] = (
            _build_applied_manifest_file_waiver_bindings(
                policy_repo_path,
                # Admission checks live files only; deleted entries carry no
                # waiver.
                covered_paths={
                    str(item["path"])
                    for item in payload["applied_files"]
                    if item.get("deleted") is not True
                },
                validated_waiver_set_sha256=(
                    validated_policy.get("validation_waiver_set_sha256")
                    if isinstance(validated_policy, dict)
                    else None
                ),
            )
        )
    else:
        # A pinned verifier admits only the repository waiver-set digest.
        payload[VALIDATION_WAIVER_SET_SHA256_FIELD] = (
            verify_rulespec_validation_waiver_set(policy_repo_path)
        )
    _sign_applied_encoding_manifest(payload, signing_broker)
    manifest_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return manifest_path


def _rulespec_checkout_root(content_root: Path) -> Path:
    """Return the country checkout for one exact content or checkout root."""

    root = Path(content_root)
    if is_rulespec_source_checkout_root(root):
        return root.resolve()
    if _is_source_checkout_jurisdiction_content_root(root):
        return root.parent.resolve()
    resolved = root.resolve()
    identity = canonical_rulespec_root_identity(resolved)
    if identity is None:
        raise ValueError(
            "RuleSpec root must use the canonical rulespec-<country> checkout "
            f"or rulespec-<country>/<jurisdiction> layout: {resolved}"
        )
    return resolved.parent


def _resolve_applied_manifest_placement(
    *, content_root: Path, relative_output: Path
) -> tuple[Path, Path]:
    """Return the one checkout-root manifest placement for an applied module."""
    content_root = Path(content_root).resolve()
    checkout_root = _rulespec_checkout_root(content_root)
    relative_output = Path(relative_output)
    if content_root == checkout_root:
        return checkout_root, relative_output
    if relative_output.parts and relative_output.parts[0] == content_root.name:
        relative_output = Path(*relative_output.parts[1:])
    return checkout_root, Path(content_root.name) / relative_output
