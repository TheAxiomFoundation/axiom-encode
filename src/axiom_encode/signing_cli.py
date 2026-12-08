"""Standalone ``CODEOWNERS``-protected CLI commands for signing and admission.

Subcommands hosted here are dispatched directly from
:mod:`axiom_encode.entrypoint` before :mod:`axiom_encode.cli` is imported,
narrowing the code executed by signing-lane commands as the signing boundary
is factored out of ``cli.py``. ``guard-generated``,
``promote-reviewed-candidate``, ``signed-import-inventory``,
``apply-reviewed-repair`` and ``migrate-retired-source-metadata`` run their
implementation from :mod:`axiom_encode.signing_lane` (and
:mod:`axiom_encode.reviewed_repair_patch`); ``prepare_signed_backfill.py``
reads its legacy-replacement helpers from there too, so no command here
imports ``cli.py``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import MappingProxyType

from .engine_binding import (
    ENGINE_PIN_FIELD,
    EngineBindingError,
    EnginePin,
    engine_binding_receipt_path,
    load_declared_engine_pin,
    require_engine_ref_sha,
    resolve_pinned_engine_binary,
)
from .repo_routing import is_composition_policy_repo_root


def resolve_explicit_existing_directory(raw_path: Path, *, label: str) -> Path:
    """Return one caller-supplied directory without following symlink authority."""

    raw = Path(os.path.abspath(Path(raw_path).expanduser()))
    cursor = Path(raw.anchor)
    for part in raw.parts[1:]:
        cursor /= part
        if cursor.is_symlink():
            raise ValueError(f"{label} path contains a symlink: {raw}")
    try:
        resolved = raw.resolve(strict=True)
    except OSError as exc:
        raise ValueError(f"{label} path does not exist: {raw}") from exc
    if not resolved.is_dir():
        raise ValueError(f"{label} path is not a directory: {raw}")
    return resolved


def resolve_canonical_rulespec_checkout(
    raw_path: Path,
    *,
    label: str = "RuleSpec checkout",
) -> Path:
    """Resolve one explicitly authorized canonical country checkout."""

    checkout = resolve_explicit_existing_directory(raw_path, label=label)
    if not is_composition_policy_repo_root(checkout):
        raise ValueError(
            f"{label} must be the exact canonical rulespec-<country> checkout; "
            f"got {checkout}"
        )
    return checkout


def _add_required_corpus_path_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--corpus-path",
        type=Path,
        required=True,
        help="Canonical axiom-corpus checkout bound by the RuleSpec toolchain",
    )


def configure_engine_bind_parser(parser: argparse.ArgumentParser) -> None:
    """Attach ``engine-bind`` arguments to ``parser``."""

    parser.add_argument(
        "--axiom-rules-engine-path",
        dest="axiom_rules_path",
        metavar="AXIOM_RULES_ENGINE_PATH",
        type=Path,
        required=True,
        help="Exact axiom-rules-engine checkout (no sibling discovery)",
    )
    pin_source = parser.add_mutually_exclusive_group(required=True)
    pin_source.add_argument(
        "--policy-repo",
        type=Path,
        help=(
            "Policy repo whose .axiom/toolchain.toml declares the "
            f"{ENGINE_PIN_FIELD} engine pin"
        ),
    )
    pin_source.add_argument(
        "--pin",
        help="Full 40-hex axiom-rules-engine commit SHA to bind against",
    )
    parser.add_argument(
        "--no-build",
        action="store_true",
        help="Fail instead of building when no receipted binary matches the pin",
    )


def register_engine_bind_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register the ``engine-bind`` subparser on a parent CLI parser."""

    parser = subparsers.add_parser(
        "engine-bind",
        help=(
            "Verify (and build on demand) an axiom-rules-engine binary "
            "against a declared engine pin, writing a binding receipt"
        ),
    )
    configure_engine_bind_parser(parser)


def cmd_engine_bind(
    args: argparse.Namespace,
    *,
    resolve_directory: Callable[..., Path] | None = None,
    resolve_binary: Callable[..., Path] | None = None,
) -> None:
    """Bind an engine binary to a declared pin and write its binding receipt."""

    dir_resolver = (
        resolve_explicit_existing_directory
        if resolve_directory is None
        else resolve_directory
    )
    binary_resolver = (
        resolve_pinned_engine_binary if resolve_binary is None else resolve_binary
    )
    try:
        engine_root = dir_resolver(
            args.axiom_rules_path,
            label="Axiom rules engine",
        )
        if args.pin is not None:
            pin = EnginePin(
                sha=require_engine_ref_sha(args.pin, description="--pin"),
                source=Path("<cli>"),
            )
        else:
            policy_repo = dir_resolver(
                args.policy_repo,
                label="RuleSpec checkout",
            )
            pin = load_declared_engine_pin(policy_repo)
            if pin is None:
                raise EngineBindingError(
                    f"No [toolchain].{ENGINE_PIN_FIELD} engine pin is declared "
                    f"at or above: {policy_repo}"
                )
        binary = binary_resolver(
            engine_root,
            pin,
            allow_build=not args.no_build,
        )
    except (ValueError, OSError) as exc:
        print(f"Engine binding failed: {exc}", file=sys.stderr)
        sys.exit(1)
    print(
        json.dumps(
            {
                "binary": str(binary),
                "engine_commit": pin.sha,
                "receipt": str(engine_binding_receipt_path(binary)),
            },
            indent=2,
        )
    )
    sys.exit(0)


def run_engine_bind(argv: Sequence[str]) -> int | None:
    """Standalone entrypoint for ``axiom-encode engine-bind``."""

    parser = argparse.ArgumentParser(prog="axiom-encode engine-bind")
    configure_engine_bind_parser(parser)
    args = parser.parse_args(list(argv))
    cmd_engine_bind(args)
    return 0


def configure_stage_signed_backfill_parser(parser: argparse.ArgumentParser) -> None:
    """Attach ``stage-signed-backfill`` arguments to ``parser``."""

    parser.add_argument(
        "--repo",
        type=Path,
        required=True,
        help="Exact canonical rulespec-<country> checkout to stage",
    )
    _add_required_corpus_path_argument(parser)


def register_stage_signed_backfill_parser(
    subparsers: argparse._SubParsersAction,
) -> None:
    """Register the ``stage-signed-backfill`` subparser on a parent CLI parser."""

    parser = subparsers.add_parser(
        "stage-signed-backfill",
        help=(
            "Reverify and stage exactly the signed RuleSpec publication set "
            "under a protected signing broker"
        ),
    )
    configure_stage_signed_backfill_parser(parser)


def cmd_stage_signed_backfill(
    args: argparse.Namespace,
    *,
    resolver: Callable[..., Path] | None = None,
) -> None:
    """Stage only the live paths authorized by signed apply evidence."""

    from .prepare_signed_backfill import stage_authorized_changes

    resolve_checkout = (
        resolve_canonical_rulespec_checkout if resolver is None else resolver
    )
    repo_path = resolve_checkout(
        args.repo,
        label="RuleSpec checkout",
    )
    stage_authorized_changes(repo_path, corpus_root=Path(args.corpus_path))


def run_stage_signed_backfill(argv: Sequence[str]) -> int:
    """Standalone entrypoint for ``axiom-encode stage-signed-backfill``."""

    parser = argparse.ArgumentParser(prog="axiom-encode stage-signed-backfill")
    configure_stage_signed_backfill_parser(parser)
    args = parser.parse_args(list(argv))
    cmd_stage_signed_backfill(args)
    return 0


def configure_admission_registry_parser(parser: argparse.ArgumentParser) -> None:
    """Attach ``admission-registry`` subcommands to ``parser``."""

    sub = parser.add_subparsers(dest="admission_registry_command", required=True)
    export_parser = sub.add_parser(
        "export",
        help="Export the registry of one exact protected commit from Git objects",
    )
    export_parser.add_argument("--repo", type=Path, required=True)
    export_parser.add_argument("--commit", required=True)
    export_parser.add_argument("--output", type=Path, required=True)
    check_parser = sub.add_parser(
        "check",
        help="Check a RuleSpec checkout's working-tree registry (for its own PR CI)",
    )
    check_parser.add_argument("--repo", type=Path, required=True)


def register_admission_registry_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register the ``admission-registry`` subparser on a parent CLI parser."""

    parser = subparsers.add_parser(
        "admission-registry",
        help=(
            "Export or check the reviewed admissions registry of a RuleSpec "
            "repository (.axiom/admissions)"
        ),
    )
    configure_admission_registry_parser(parser)


def cmd_admission_registry(args: argparse.Namespace) -> int:
    """Export a protected registry, or check a checkout's registry files."""

    from . import rulespec_admission_registry as registry_module

    try:
        if args.admission_registry_command == "export":
            registry = registry_module.export_registry(
                args.repo, args.commit, args.output
            )
        else:
            registry = registry_module.check_working_tree_registry(args.repo)
    except (OSError, ValueError) as exc:
        print(f"admission-registry: {exc}", file=sys.stderr)
        return 1
    print(
        f"admission registry {registry.country} at {registry.commit}: "
        f"{len(registry.coverage_exemptions)} coverage exemptions"
    )
    # Recorded in check output so a result names the registry it used.
    print(f"admission registry digest: {registry.digest}")
    return 0


def run_admission_registry(argv: Sequence[str]) -> int:
    """Standalone entrypoint for ``axiom-encode admission-registry``."""

    parser = argparse.ArgumentParser(prog="axiom-encode admission-registry")
    configure_admission_registry_parser(parser)
    args = parser.parse_args(list(argv))
    return cmd_admission_registry(args)


# Signing-lane subcommands whose implementation lives in ``signing_lane`` (or
# ``reviewed_repair_patch``). Each parser below is the parser ``cli.main``
# registered before the split, argument for argument; ``cli.main`` registers it
# through the ``register_*`` function so ``axiom-encode --help`` is unchanged,
# and ``entrypoint.main`` runs it through ``run_*`` without importing
# ``axiom_encode.cli``.


def configure_guard_generated_parser(parser: argparse.ArgumentParser) -> None:
    """Attach ``guard-generated`` arguments to ``parser``."""

    from .signing_lane import (
        _add_expected_encoder_checkout_argument,
    )

    parser.add_argument(
        "--repo",
        type=Path,
        required=True,
        help="Exact canonical rulespec-<country> checkout to inspect",
    )
    parser.add_argument(
        "--base-ref",
        default=None,
        help="Git base ref/SHA for changed-file detection",
    )
    parser.add_argument(
        "--head-ref",
        default="HEAD",
        help="Git head ref/SHA for changed-file detection",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Verify every existing RuleSpec YAML file, not only git changes",
    )
    parser.add_argument(
        "--retrospective",
        action="store_true",
        help="Audit an exact historical HEAD at or before the trusted frozen cutoff",
    )
    _add_required_corpus_path_argument(parser)
    _add_expected_encoder_checkout_argument(parser)
    parser.add_argument(
        "--json", action="store_true", help="Output guard result as JSON"
    )
    parser.add_argument("--producer-review-guidance-ref")
    parser.add_argument("--producer-review-guidance-citation")
    parser.add_argument("--producer-review-guidance-context-root", type=Path)
    parser.add_argument(
        "--preserved-repair-companion",
        nargs=3,
        metavar=("CITATION", "SEED_RULESPEC_SHA256", "SEED_TESTS_SHA256"),
        help="Require a signed companion-preservation record for this exact repair",
    )
    parser.add_argument(
        "--candidate-status",
        action="store_true",
        help=(
            "Also report, from Git metadata only, whether the change set is an "
            "unadmitted reviewed candidate, admitted, or invalid; the guard's "
            "checks and exit code do not change"
        ),
    )


def register_guard_generated_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register the ``guard-generated`` subparser on a parent CLI parser."""

    parser = subparsers.add_parser(
        "guard-generated",
        help="Reject RuleSpec changes that were not installed by axiom-encode --apply",
    )
    configure_guard_generated_parser(parser)


def run_guard_generated_args(args: argparse.Namespace) -> None:
    """Run ``guard-generated`` on parsed arguments (also ``cli.main``'s dispatch)."""

    from .signing_lane import cmd_guard_generated

    cmd_guard_generated(args)


def run_guard_generated(argv: Sequence[str]) -> None:
    """Standalone entrypoint for ``axiom-encode guard-generated``."""

    args = _parse_standalone("guard-generated", configure_guard_generated_parser, argv)
    run_guard_generated_args(args)


def configure_apply_reviewed_repair_parser(parser: argparse.ArgumentParser) -> None:
    """Attach ``apply-reviewed-repair`` arguments to ``parser``."""

    for option in (
        "repo",
        "patch-checkout",
        "corpus-path",
        "seed-rulespec",
        "seed-tests",
        "seed-archive",
    ):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument(
        "--axiom-rules-engine-path", dest="axiom_rules_path", type=Path, required=True
    )
    for option in ("patch-id", "source-bundle-json", "run-id"):
        parser.add_argument("--" + option, required=True)


def register_apply_reviewed_repair_parser(
    subparsers: argparse._SubParsersAction,
) -> None:
    """Register the ``apply-reviewed-repair`` subparser on a parent CLI parser."""

    parser = subparsers.add_parser(
        "apply-reviewed-repair",
        help="Validate and sign an exact code-reviewed repair package without a model",
    )
    configure_apply_reviewed_repair_parser(parser)


def run_apply_reviewed_repair_args(args: argparse.Namespace) -> None:
    """Run ``apply-reviewed-repair`` on parsed arguments (also ``cli.main``'s dispatch)."""

    from .reviewed_repair_patch import apply_reviewed_repair

    apply_reviewed_repair(args)


def run_apply_reviewed_repair(argv: Sequence[str]) -> None:
    """Standalone entrypoint for ``axiom-encode apply-reviewed-repair``."""

    args = _parse_standalone(
        "apply-reviewed-repair", configure_apply_reviewed_repair_parser, argv
    )
    run_apply_reviewed_repair_args(args)


def configure_promote_reviewed_candidate_parser(
    parser: argparse.ArgumentParser,
) -> None:
    """Attach ``promote-reviewed-candidate`` arguments to ``parser``."""

    from .signing_lane import (
        _add_rulespec_dependency_root_argument,
    )

    parser.add_argument(
        "--repo",
        type=Path,
        required=True,
        help="Exact clean canonical rulespec-<country> reviewed checkout",
    )
    parser.add_argument(
        "--rulespec-path",
        required=True,
        help="Exact checkout-relative primary RuleSpec module",
    )
    parser.add_argument(
        "--citation",
        required=True,
        help="Exact canonical corpus citation bound by the reviewed module",
    )
    parser.add_argument(
        "--reviewed-rulespec-ref",
        required=True,
        help="Exact allowlisted reviewed RuleSpec commit checked out at HEAD",
    )
    parser.add_argument(
        "--axiom-rules-engine-path",
        dest="axiom_rules_path",
        metavar="AXIOM_RULES_ENGINE_PATH",
        type=Path,
        required=True,
        help="Exact axiom-rules-engine checkout (no sibling discovery)",
    )
    parser.add_argument(
        "--axiom-compose-path",
        type=Path,
        help="Explicit axiom-compose executable for composition modules",
    )
    from . import reviewed_replacement_receipt as _replacement_receipt

    if _replacement_receipt.enabled():
        # Exposed only with both replacement switches on: switched off, the
        # parser, its help and its errors are those of main, and the admission
        # module is not imported.
        from . import reviewed_replacement_admission as _replacement_admission

        if _replacement_admission.REVIEWED_REPLACEMENT_ENABLED is True:
            parser.add_argument(
                "--replace",
                action="store_true",
                help=("Reviewed same-path replacement of a module already on main"),
            )
    parser.add_argument(
        "--require-review",
        action="store_true",
        help=(
            "Run the generalist model reviewer on the exact candidate bytes "
            "after validation and sign only when it passes every file in "
            "full. A candidate that does not fit one reviewer call is "
            "reviewed in chunks; above the chunk caps the review is partial "
            "and the promotion is refused. Off by default: without the flag "
            "no reviewer runs"
        ),
    )
    parser.add_argument(
        "--review-record-file",
        type=Path,
        default=None,
        help=(
            "Use with --require-review. Write the generalist review record "
            "of this promotion to this new JSON file, also when the review "
            "does not pass. The path must be absolute, outside the RuleSpec "
            "checkout, and must not exist. Keep the file with the run's "
            "retained output: the promotion manifest does not carry the "
            "record"
        ),
    )
    parser.add_argument(
        "--run-attempt",
        default=None,
        help=(
            "Use with --review-record-file. The attempt number of the "
            "workflow run (a positive decimal number), written to the review "
            "record file so that a rerun of a refused review is visible"
        ),
    )
    parser.add_argument(
        "--require-review-record",
        type=Path,
        default=None,
        metavar="FILE",
        help=(
            "Sign only when FILE (an absolute path; the "
            "axiom-encode/candidate-review-record-read/v1 document that the "
            "signing workflow wrote from the candidate pull request body) "
            "holds, for every unit, exactly one review record with the "
            "status passed whose citation, module path and SHA-256 of the "
            "module and of the companion equal the bytes to be signed. No "
            "reviewer runs. Off by default: without the flag no record is "
            "read"
        ),
    )
    _add_required_corpus_path_argument(parser)
    _add_rulespec_dependency_root_argument(parser)
    parser.add_argument(
        "--run-id",
        default=None,
        help="Optional protected workflow run identifier recorded in the manifest",
    )


def register_promote_reviewed_candidate_parser(
    subparsers: argparse._SubParsersAction,
) -> None:
    """Register the ``promote-reviewed-candidate`` subparser on a parent CLI parser."""

    parser = subparsers.add_parser(
        "promote-reviewed-candidate",
        help=(
            "Validate and sign one exact allowlisted reviewed RuleSpec head "
            "without model regeneration"
        ),
    )
    configure_promote_reviewed_candidate_parser(parser)


def run_promote_reviewed_candidate_args(args: argparse.Namespace) -> None:
    """Run ``promote-reviewed-candidate`` on parsed arguments (also ``cli.main``'s dispatch)."""

    from .signing_lane import cmd_promote_reviewed_candidate

    cmd_promote_reviewed_candidate(args)


def run_promote_reviewed_candidate(argv: Sequence[str]) -> None:
    """Standalone entrypoint for ``axiom-encode promote-reviewed-candidate``."""

    args = _parse_standalone(
        "promote-reviewed-candidate", configure_promote_reviewed_candidate_parser, argv
    )
    run_promote_reviewed_candidate_args(args)


def configure_signed_import_inventory_parser(parser: argparse.ArgumentParser) -> None:
    """Attach ``signed-import-inventory`` arguments to ``parser``."""

    from .signing_lane import (
        _add_expected_encoder_checkout_argument,
    )

    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--base-ref", required=True)
    parser.add_argument(
        "--rulespec-path",
        action="append",
        required=True,
        help="Exact checkout-relative primary RuleSpec module; may be repeated",
    )
    _add_required_corpus_path_argument(parser)
    _add_expected_encoder_checkout_argument(parser)
    parser.add_argument("--json", action="store_true", help="Output inventory as JSON")


def register_signed_import_inventory_parser(
    subparsers: argparse._SubParsersAction,
) -> None:
    """Register the ``signed-import-inventory`` subparser on a parent CLI parser."""

    parser = subparsers.add_parser(
        "signed-import-inventory",
        help=(
            "Verify existing historical signed-v5 RuleSpec modules at an "
            "immutable base and emit reusable import evidence"
        ),
    )
    configure_signed_import_inventory_parser(parser)


def run_signed_import_inventory_args(args: argparse.Namespace) -> None:
    """Run ``signed-import-inventory`` on parsed arguments (also ``cli.main``'s dispatch)."""

    from .signing_lane import cmd_signed_import_inventory

    cmd_signed_import_inventory(args)


def run_signed_import_inventory(argv: Sequence[str]) -> None:
    """Standalone entrypoint for ``axiom-encode signed-import-inventory``."""

    args = _parse_standalone(
        "signed-import-inventory", configure_signed_import_inventory_parser, argv
    )
    run_signed_import_inventory_args(args)


def configure_migrate_retired_source_metadata_parser(
    parser: argparse.ArgumentParser,
) -> None:
    """Attach ``migrate-retired-source-metadata`` arguments to ``parser``."""

    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument(
        "--policy-repo-path",
        type=Path,
        required=True,
        help="Exact canonical rulespec-<country> checkout",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Write replayable postimages and an unsigned receipt in a scratch checkout",
    )
    _add_required_corpus_path_argument(parser)


def register_migrate_retired_source_metadata_parser(
    subparsers: argparse._SubParsersAction,
) -> None:
    """Register the ``migrate-retired-source-metadata`` subparser on a parent CLI parser."""

    parser = subparsers.add_parser(
        "migrate-retired-source-metadata",
        help="Deterministically remove retired source-verification metadata",
    )
    configure_migrate_retired_source_metadata_parser(parser)


def run_migrate_retired_source_metadata_args(args: argparse.Namespace) -> None:
    """Run ``migrate-retired-source-metadata`` on parsed arguments (also ``cli.main``'s dispatch)."""

    from .signing_lane import cmd_migrate_retired_source_metadata

    cmd_migrate_retired_source_metadata(args)


def run_migrate_retired_source_metadata(argv: Sequence[str]) -> None:
    """Standalone entrypoint for ``axiom-encode migrate-retired-source-metadata``."""

    args = _parse_standalone(
        "migrate-retired-source-metadata",
        configure_migrate_retired_source_metadata_parser,
        argv,
    )
    run_migrate_retired_source_metadata_args(args)


# Signing-lane maintenance subcommands whose implementation lives in
# ``signing_maintenance``. Parsers copied argument for argument from ``cli.main``
# (registered there through ``register_*``); ``entrypoint.main`` runs them through
# ``run_*`` without importing ``axiom_encode.cli``.


def configure_normalize_proof_atom_kinds_parser(
    parser: argparse.ArgumentParser,
) -> None:
    """Attach ``normalize-proof-atom-kinds`` arguments to ``parser``."""

    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Exact canonical rulespec-<country> checkout to rewrite",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output a machine-readable normalization report",
    )


def register_normalize_proof_atom_kinds_parser(
    subparsers: argparse._SubParsersAction,
) -> None:
    """Register the ``normalize-proof-atom-kinds`` subparser on a parent CLI parser."""

    parser = subparsers.add_parser(
        "normalize-proof-atom-kinds",
        help=(
            "Normalize classifiable invalid proof atom kinds in place; custom atoms "
            "whose rule/version derivation route uses YAML merge keys are left "
            "unclassified"
        ),
    )
    configure_normalize_proof_atom_kinds_parser(parser)


def run_normalize_proof_atom_kinds_args(args: argparse.Namespace) -> None:
    """Run ``normalize-proof-atom-kinds`` on parsed arguments (also ``cli.main``'s dispatch)."""

    from .signing_maintenance import cmd_normalize_proof_atom_kinds

    cmd_normalize_proof_atom_kinds(args)


def run_normalize_proof_atom_kinds(argv: Sequence[str]) -> None:
    """Standalone entrypoint for ``axiom-encode normalize-proof-atom-kinds``."""

    args = _parse_standalone(
        "normalize-proof-atom-kinds", configure_normalize_proof_atom_kinds_parser, argv
    )
    run_normalize_proof_atom_kinds_args(args)


def configure_migration_inventory_parser(parser: argparse.ArgumentParser) -> None:
    """Attach ``migration-inventory`` arguments to ``parser``."""

    parser.add_argument(
        "checkouts", nargs="+", type=Path, help="RuleSpec checkout roots to scan"
    )
    parser.add_argument(
        "--corpus-path", required=True, type=Path, help="Axiom corpus checkout"
    )
    parser.add_argument(
        "--json", action="store_true", help="Emit machine-readable JSON"
    )


def register_migration_inventory_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register the ``migration-inventory`` subparser on a parent CLI parser."""

    parser = subparsers.add_parser(
        "migration-inventory",
        help="Report RuleSpec corpus citations that fail a pinned release object",
    )
    configure_migration_inventory_parser(parser)


def run_migration_inventory_args(args: argparse.Namespace) -> None:
    """Run ``migration-inventory`` on parsed arguments (also ``cli.main``'s dispatch)."""

    from .signing_maintenance import cmd_migration_inventory

    cmd_migration_inventory(args)


def run_migration_inventory(argv: Sequence[str]) -> None:
    """Standalone entrypoint for ``axiom-encode migration-inventory``."""

    args = _parse_standalone(
        "migration-inventory", configure_migration_inventory_parser, argv
    )
    run_migration_inventory_args(args)


def configure_migration_cascade_proof_hashes_parser(
    parser: argparse.ArgumentParser,
) -> None:
    """Attach ``migration-cascade-proof-hashes`` arguments to ``parser``."""

    parser.add_argument(
        "--root",
        required=True,
        type=Path,
        help="Clean canonical rulespec-<country> checkout",
    )
    parser.add_argument(
        "--base-ref",
        required=True,
        help="Ancestor commit whose target hashes must match every rewritten hash",
    )
    proof_hash_cascade_mode = parser.add_mutually_exclusive_group(required=True)
    proof_hash_cascade_mode.add_argument(
        "--check",
        action="store_true",
        help="Report eligible migration-induced stale hashes without writing",
    )
    proof_hash_cascade_mode.add_argument(
        "--apply",
        action="store_true",
        help="Rewrite only exact base-matching hashes and write an audit report",
    )
    parser.add_argument(
        "--report",
        type=Path,
        help="Required with --apply; JSON path under .axiom/migrations",
    )
    parser.add_argument(
        "--json", action="store_true", help="Emit machine-readable output"
    )


def register_migration_cascade_proof_hashes_parser(
    subparsers: argparse._SubParsersAction,
) -> None:
    """Register the ``migration-cascade-proof-hashes`` subparser on a parent CLI parser."""

    parser = subparsers.add_parser(
        "migration-cascade-proof-hashes",
        help=(
            "Cascade proof-import hashes changed by a base-bound repository migration"
        ),
    )
    configure_migration_cascade_proof_hashes_parser(parser)


def run_migration_cascade_proof_hashes_args(args: argparse.Namespace) -> int | None:
    """Run ``migration-cascade-proof-hashes`` on parsed arguments (also ``cli.main``'s dispatch)."""

    from .signing_maintenance import cmd_migration_cascade_proof_hashes

    return cmd_migration_cascade_proof_hashes(args)


def run_migration_cascade_proof_hashes(argv: Sequence[str]) -> int | None:
    """Standalone entrypoint for ``axiom-encode migration-cascade-proof-hashes``."""

    args = _parse_standalone(
        "migration-cascade-proof-hashes",
        configure_migration_cascade_proof_hashes_parser,
        argv,
    )
    return run_migration_cascade_proof_hashes_args(args)


def configure_verifier_identity_parser(parser: argparse.ArgumentParser) -> None:
    """Attach ``verifier-identity`` arguments to ``parser``."""

    from .signing_lane import (
        _add_encoder_producer_floor_argument,
    )

    parser.add_argument(
        "--expected-encoder-checkout",
        type=Path,
        default=None,
        help="Clean axiom-encode checkout with complete main history",
    )
    _add_encoder_producer_floor_argument(parser, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Also write the JSON record to this file",
    )


def register_verifier_identity_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register the ``verifier-identity`` subparser on a parent CLI parser."""

    parser = subparsers.add_parser(
        "verifier-identity",
        help=(
            "Prove that the running encoder is a changed-file verifier on official "
            "first-parent main at or after the producer floor, and print its record"
        ),
    )
    configure_verifier_identity_parser(parser)


def run_verifier_identity_args(args: argparse.Namespace) -> int | None:
    """Run ``verifier-identity`` on parsed arguments (also ``cli.main``'s dispatch)."""

    from .signing_maintenance import cmd_verifier_identity

    return cmd_verifier_identity(args)


def run_verifier_identity(argv: Sequence[str]) -> int | None:
    """Standalone entrypoint for ``axiom-encode verifier-identity``."""

    args = _parse_standalone(
        "verifier-identity", configure_verifier_identity_parser, argv
    )
    return run_verifier_identity_args(args)


def configure_refresh_applied_manifest_parser(parser: argparse.ArgumentParser) -> None:
    """Attach ``refresh-applied-manifest`` arguments to ``parser``."""

    from .signing_lane import (
        _add_rulespec_dependency_root_argument,
    )

    parser.add_argument(
        "--repo",
        type=Path,
        required=True,
        help="Exact clean canonical rulespec-<country> checkout",
    )
    parser.add_argument(
        "--rulespec-path",
        required=True,
        help="Exact checkout-relative primary RuleSpec module",
    )
    parser.add_argument(
        "--axiom-rules-engine-path",
        dest="axiom_rules_path",
        metavar="AXIOM_RULES_ENGINE_PATH",
        type=Path,
        required=True,
        help="Exact axiom-rules-engine checkout (no sibling discovery)",
    )
    parser.add_argument(
        "--axiom-rules-engine-ref",
        required=True,
        help="Exact immutable engine commit used to validate the refresh",
    )
    parser.add_argument(
        "--axiom-compose-path",
        type=Path,
        help="Explicit axiom-compose executable for composition modules",
    )
    _add_required_corpus_path_argument(parser)
    _add_rulespec_dependency_root_argument(parser)
    parser.add_argument(
        "--run-id",
        default=None,
        help="Optional protected workflow run identifier recorded in the manifest",
    )


def register_refresh_applied_manifest_parser(
    subparsers: argparse._SubParsersAction,
) -> None:
    """Register the ``refresh-applied-manifest`` subparser on a parent CLI parser."""

    parser = subparsers.add_parser(
        "refresh-applied-manifest",
        help=(
            "Revalidate and re-sign one byte-identical historical RuleSpec "
            "without model regeneration"
        ),
    )
    configure_refresh_applied_manifest_parser(parser)


def run_refresh_applied_manifest_args(args: argparse.Namespace) -> None:
    """Run ``refresh-applied-manifest`` on parsed arguments (also ``cli.main``'s dispatch)."""

    from .signing_maintenance import cmd_refresh_applied_manifest

    cmd_refresh_applied_manifest(args)


def run_refresh_applied_manifest(argv: Sequence[str]) -> None:
    """Standalone entrypoint for ``axiom-encode refresh-applied-manifest``."""

    args = _parse_standalone(
        "refresh-applied-manifest", configure_refresh_applied_manifest_parser, argv
    )
    run_refresh_applied_manifest_args(args)


def configure_bind_source_verification_parser(parser: argparse.ArgumentParser) -> None:
    """Attach ``bind-source-verification`` arguments to ``parser``."""

    parser.add_argument(
        "--repo",
        type=Path,
        required=True,
        help="RuleSpec policy checkout that holds the candidate module",
    )
    parser.add_argument(
        "--citation",
        required=True,
        help="Exact canonical corpus citation of the candidate module",
    )
    _add_required_corpus_path_argument(parser)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify only: exit 1 when the module is not bound; write nothing",
    )
    parser.add_argument(
        "--expect-source-sha256",
        default=None,
        metavar="HEX",
        help=(
            "The source_sha256 of the source attestation that the encode run "
            "recorded for this candidate. The command refuses unless the corpus "
            "release pinned by the checkout still attests exactly this source "
            "body. Use it for every existing candidate: without it the pin "
            "attests the current corpus release, which may hold another body "
            "than the one the candidate was encoded from"
        ),
    )
    parser.add_argument(
        "--corpus-release-public-key",
        default=None,
        help=(
            "Verification-only local run: verify the pinned corpus release "
            "with this public root, as encode --corpus-release-public-key does"
        ),
    )
    parser.add_argument(
        "--corpus-release-retired-public-key",
        action="append",
        default=[],
        help="With --corpus-release-public-key, a retired corpus release key",
    )
    parser.add_argument(
        "--apply-public-key",
        default=None,
        help="With --corpus-release-public-key, the apply-manifest public root",
    )
    parser.add_argument(
        "--eval-public-key",
        default=None,
        help="With --corpus-release-public-key, the eval-evidence public root",
    )


def register_bind_source_verification_parser(
    subparsers: argparse._SubParsersAction,
) -> None:
    """Register the ``bind-source-verification`` subparser on a parent CLI parser."""

    parser = subparsers.add_parser(
        "bind-source-verification",
        help=(
            "Set module.source_verification.corpus_citation_path and "
            "source_sha256 of one existing candidate module to the "
            "resolver-attested values by a minimal text edit (no model, no "
            "network write, no signing)"
        ),
    )
    configure_bind_source_verification_parser(parser)


def run_bind_source_verification_args(args: argparse.Namespace) -> int | None:
    """Run ``bind-source-verification`` on parsed arguments (also ``cli.main``'s dispatch)."""

    from .signing_maintenance import cmd_bind_source_verification

    return cmd_bind_source_verification(args)


def run_bind_source_verification(argv: Sequence[str]) -> int | None:
    """Standalone entrypoint for ``axiom-encode bind-source-verification``."""

    args = _parse_standalone(
        "bind-source-verification", configure_bind_source_verification_parser, argv
    )
    return run_bind_source_verification_args(args)


def configure_review_record_parser(parser: argparse.ArgumentParser) -> None:
    """Attach ``review-record`` arguments to ``parser``."""

    review_record_commands = parser.add_subparsers(
        dest="review_record_command", required=True
    )
    review_record_create = review_record_commands.add_parser(
        "create",
        help=(
            "Run the generalist reviewer on one candidate unit of a checkout, "
            "on the exact committed bytes, and write its review record with "
            "every finding. Signs nothing and changes no file of the checkout"
        ),
    )
    review_record_create.add_argument(
        "--repo",
        type=Path,
        required=True,
        help="RuleSpec checkout of the candidate branch",
    )
    review_record_create.add_argument(
        "--citation",
        required=True,
        help="Exact canonical corpus citation of the candidate unit",
    )
    _add_required_corpus_path_argument(review_record_create)
    review_record_create.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New JSON file for the record; it must not exist",
    )
    review_record_create.add_argument(
        "--run-id",
        default=None,
        help="Identifier of the local run that this review belongs to",
    )
    review_record_create.add_argument(
        "--attempt",
        type=int,
        default=1,
        help=(
            "Which review of this candidate this is, counted from 1. Give 2 "
            "for the second review of the same unit, and so on"
        ),
    )
    review_record_create.add_argument(
        "--max-finding-chars",
        type=int,
        default=None,
        help="Cut each finding text at this length (default 1000, at most 4000)",
    )
    review_record_create.add_argument(
        "--corpus-release-public-key",
        default=None,
        help=(
            "Verification-only local run: verify the pinned corpus release "
            "with this public root, as encode --corpus-release-public-key does"
        ),
    )
    review_record_create.add_argument(
        "--corpus-release-retired-public-key",
        action="append",
        default=[],
        help="With --corpus-release-public-key, a retired corpus release key",
    )
    review_record_create.add_argument(
        "--apply-public-key",
        default=None,
        help="With --corpus-release-public-key, the apply-manifest public root",
    )
    review_record_create.add_argument(
        "--eval-public-key",
        default=None,
        help="With --corpus-release-public-key, the eval-evidence public root",
    )
    review_record_render = review_record_commands.add_parser(
        "render",
        help=(
            "Render record files as the fixed block for the body of the "
            "candidate pull request"
        ),
    )
    review_record_render.add_argument(
        "--record-file",
        type=Path,
        action="append",
        required=True,
        help="A record file written by review-record create; repeat per unit",
    )
    review_record_render.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Write the block to this file instead of standard output",
    )
    review_record_verify = review_record_commands.add_parser(
        "verify",
        help=(
            "Check, as the signing run does, that a pull request body or "
            "record files hold one passed record for each named unit, bound "
            "to the committed bytes of a checkout. Exit 1 when one does not"
        ),
    )
    review_record_verify.add_argument(
        "--repo",
        type=Path,
        required=True,
        help="RuleSpec checkout at the candidate head",
    )
    review_record_verify.add_argument(
        "--citation",
        action="append",
        required=True,
        help="Citation of a unit to check; repeat for every unit of a batch",
    )
    review_record_source = review_record_verify.add_mutually_exclusive_group(
        required=True
    )
    review_record_source.add_argument(
        "--body-file",
        type=Path,
        default=None,
        help="A file with the text of the candidate pull request body",
    )
    review_record_source.add_argument(
        "--record-file",
        type=Path,
        action="append",
        default=None,
        help="A record file written by review-record create; repeat per unit",
    )


def register_review_record_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register the ``review-record`` subparser on a parent CLI parser."""

    parser = subparsers.add_parser(
        "review-record",
        help=(
            "Create, render or verify the published review record of a "
            "reviewed candidate unit (axiom-encode/candidate-review-record/v1)"
        ),
    )
    configure_review_record_parser(parser)


def run_review_record_args(args: argparse.Namespace) -> int | None:
    """Run ``review-record`` on parsed arguments (also ``cli.main``'s dispatch)."""

    from .signing_maintenance import cmd_review_record

    return cmd_review_record(args)


def run_review_record(argv: Sequence[str]) -> int | None:
    """Standalone entrypoint for ``axiom-encode review-record``."""

    args = _parse_standalone("review-record", configure_review_record_parser, argv)
    return run_review_record_args(args)


def configure_manifest_census_parser(parser: argparse.ArgumentParser) -> None:
    """Attach ``manifest-census`` arguments to ``parser``."""

    from .signing_lane import (
        _add_expected_encoder_checkout_argument,
    )

    parser.add_argument(
        "--repo",
        type=Path,
        required=True,
        help="Exact canonical rulespec-<country> checkout",
    )
    parser.add_argument(
        "--corpus-path",
        type=Path,
        default=None,
        help=(
            "Canonical axiom-corpus checkout bound by the RuleSpec toolchain; "
            "required to census manifests backed by signed-v6 exact-dependent "
            "replacement receipts"
        ),
    )
    _add_expected_encoder_checkout_argument(parser)
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit the full census as JSON instead of a summary line",
    )
    parser.add_argument(
        "--badge",
        action="store_true",
        help=(
            "Emit a Shields endpoint badge JSON (encoder-generated share) "
            "instead of the full census"
        ),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Write the JSON/badge output to this path (durable badge file)",
    )


def register_manifest_census_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register the ``manifest-census`` subparser on a parent CLI parser."""

    parser = subparsers.add_parser(
        "manifest-census",
        help=(
            "Report model-generated vs unmanifested coverage "
            "for a rulespec repo's rule-bearing files (provenance drift stat)"
        ),
    )
    configure_manifest_census_parser(parser)


def run_manifest_census_args(args: argparse.Namespace) -> None:
    """Run ``manifest-census`` on parsed arguments (also ``cli.main``'s dispatch)."""

    from .signing_maintenance import cmd_manifest_census

    cmd_manifest_census(args)


def run_manifest_census(argv: Sequence[str]) -> None:
    """Standalone entrypoint for ``axiom-encode manifest-census``."""

    args = _parse_standalone("manifest-census", configure_manifest_census_parser, argv)
    run_manifest_census_args(args)


def configure_retire_parser(parser: argparse.ArgumentParser) -> None:
    """Attach ``retire`` arguments to ``parser``."""

    parser.add_argument(
        "paths",
        nargs="+",
        help=(
            "Repo-relative RuleSpec YAML paths to retire "
            "(companion .test.yaml files are included automatically)"
        ),
    )
    parser.add_argument(
        "--policy-repo-path",
        type=Path,
        required=True,
        help="Exact canonical rulespec-<country> checkout",
    )
    parser.add_argument(
        "--reason",
        required=True,
        help="Why the files are being retired (recorded in the manifest)",
    )
    parser.add_argument(
        "--unreceipted",
        action="store_true",
        help=(
            "Explicitly retire a primary and companion that no manifest or "
            "receipt covers at HEAD; sign their exact deleted byte hashes"
        ),
    )
    _add_required_corpus_path_argument(parser)


def register_retire_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register the ``retire`` subparser on a parent CLI parser."""

    parser = subparsers.add_parser(
        "retire",
        help=(
            "Retire live RuleSpec files: delete them and record signed "
            "deletion entries in their encoder apply manifests. This is the "
            "non-manual path for removing live RuleSpec files."
        ),
    )
    configure_retire_parser(parser)


def run_retire_args(args: argparse.Namespace) -> None:
    """Run ``retire`` on parsed arguments (also ``cli.main``'s dispatch)."""

    from .signing_maintenance import cmd_retire

    cmd_retire(args)


def run_retire(argv: Sequence[str]) -> None:
    """Standalone entrypoint for ``axiom-encode retire``."""

    args = _parse_standalone("retire", configure_retire_parser, argv)
    run_retire_args(args)


def configure_migrate_rulespec_paths_parser(parser: argparse.ArgumentParser) -> None:
    """Attach ``migrate-rulespec-paths`` arguments to ``parser``."""

    parser.add_argument(
        "--plan",
        type=Path,
        required=True,
        help="Exact-schema JSON move plan bound to the current RuleSpec HEAD",
    )
    parser.add_argument(
        "--policy-repo-path",
        type=Path,
        required=True,
        help="Exact canonical rulespec-<country> checkout",
    )
    _add_required_corpus_path_argument(parser)


def register_migrate_rulespec_paths_parser(
    subparsers: argparse._SubParsersAction,
) -> None:
    """Register the ``migrate-rulespec-paths`` subparser on a parent CLI parser."""

    parser = subparsers.add_parser(
        "migrate-rulespec-paths",
        help=(
            "Transactionally normalize authenticated v5 RuleSpec paths and "
            "their exact durable references"
        ),
    )
    configure_migrate_rulespec_paths_parser(parser)


def run_migrate_rulespec_paths_args(args: argparse.Namespace) -> None:
    """Run ``migrate-rulespec-paths`` on parsed arguments (also ``cli.main``'s dispatch)."""

    from .signing_maintenance import cmd_migrate_rulespec_paths

    cmd_migrate_rulespec_paths(args)


def run_migrate_rulespec_paths(argv: Sequence[str]) -> None:
    """Standalone entrypoint for ``axiom-encode migrate-rulespec-paths``."""

    args = _parse_standalone(
        "migrate-rulespec-paths", configure_migrate_rulespec_paths_parser, argv
    )
    run_migrate_rulespec_paths_args(args)


# Hosted-gate subcommands whose implementation lives in ``gate_lane``. Parsers
# copied argument for argument from ``cli.main`` (registered there through
# ``register_*``); ``entrypoint.main`` runs them through ``run_*`` without
# importing ``axiom_encode.cli``.


def configure_validate_parser(parser: argparse.ArgumentParser) -> None:
    """Attach ``validate`` arguments to ``parser``."""

    from .gate_lane import (
        _add_complete_source_unit_argument,
        _add_policyengine_runtime_root_argument,
    )
    from .signing_lane import (
        _add_rulespec_dependency_root_argument,
    )

    parser.add_argument(
        "files",
        type=Path,
        nargs="+",
        help="Paths to RuleSpec YAML files (--json emits an array for multiple files)",
    )
    parser.add_argument("--json", action="store_true", help="Output as JSON")
    parser.add_argument("--skip-reviewers", action="store_true")
    parser.add_argument(
        "--corpus-path",
        type=Path,
        required=True,
        help="Canonical axiom-corpus checkout bound by the RuleSpec toolchain",
    )
    parser.add_argument(
        "--axiom-rules-engine-path",
        dest="axiom_rules_path",
        type=Path,
        required=True,
        help="Exact axiom-rules-engine checkout (no workspace discovery)",
    )
    parser.add_argument(
        "--axiom-rules-engine-ref",
        dest="axiom_rules_engine_ref",
        default=None,
        help=(
            "Full 40-hex axiom-rules-engine commit that overrides the "
            "toolchain-declared engine pin"
        ),
    )
    parser.add_argument(
        "--oracle",
        choices=["policyengine"],
        help="Run external validation against oracles",
    )
    _add_policyengine_runtime_root_argument(parser)
    parser.add_argument(
        "--min-match",
        type=float,
        default=0.95,
        help="Minimum match rate for oracle validation (default: 0.95)",
    )
    parser.add_argument(
        "--require-oracle-classification",
        action="store_true",
        help="Fail oracle validation when oracle coverage reports unclassified legal IDs",
    )
    _add_complete_source_unit_argument(parser)
    parser.add_argument(
        "--axiom-compose-path",
        type=Path,
        help="Exact axiom-compose executable for composition modules (no discovery)",
    )
    _add_rulespec_dependency_root_argument(parser)


def register_validate_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register the ``validate`` subparser on a parent CLI parser."""

    parser = subparsers.add_parser(
        "validate", help="Validate RuleSpec YAML files (CI + reviewer agents)"
    )
    configure_validate_parser(parser)


def run_validate_args(args: argparse.Namespace) -> None:
    """Run ``validate`` on parsed arguments (also ``cli.main``'s dispatch)."""

    from .gate_lane import cmd_validate

    cmd_validate(args)


def run_validate(argv: Sequence[str]) -> None:
    """Standalone entrypoint for ``axiom-encode validate``."""

    args = _parse_standalone("validate", configure_validate_parser, argv)
    run_validate_args(args)


def configure_validation_waivers_parser(parser: argparse.ArgumentParser) -> None:
    """Attach ``validation-waivers`` arguments to ``parser``."""

    from . import validation_waiver_partition as _waiver_partition
    from .signing_lane import (
        _add_rulespec_dependency_root_argument,
    )

    validation_waivers_subparsers = parser.add_subparsers(
        dest="validation_waivers_command",
        required=True,
    )
    validation_waivers_fingerprint_parser = validation_waivers_subparsers.add_parser(
        "fingerprint",
        help="Run validation and companion tests and fingerprint their failures",
    )
    validation_waivers_fingerprint_parser.add_argument(
        "modules",
        type=Path,
        nargs="+",
        help="Repository-relative RuleSpec module paths to fingerprint",
    )
    validation_waivers_fingerprint_parser.add_argument(
        "--corpus-path",
        type=Path,
        required=True,
        help="Canonical axiom-corpus checkout bound by the RuleSpec toolchain",
    )
    validation_waivers_fingerprint_parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Exact canonical rulespec-<country> checkout",
    )
    validation_waivers_fingerprint_parser.add_argument(
        "--axiom-rules-engine-path",
        dest="axiom_rules_path",
        type=Path,
        required=True,
        help="Exact axiom-rules-engine checkout (no sibling discovery)",
    )
    validation_waivers_fingerprint_parser.add_argument(
        "--json",
        action="store_true",
        help="Output deterministic outcomes and fingerprints as JSON",
    )
    validation_waivers_fingerprint_parser.add_argument(
        "--axiom-compose-path",
        type=Path,
        help="Exact axiom-compose executable for composition modules (no discovery)",
    )
    _add_rulespec_dependency_root_argument(validation_waivers_fingerprint_parser)
    validation_waivers_audit_parser = validation_waivers_subparsers.add_parser(
        "audit",
        help="Audit every active and pending validation waiver in a repository",
    )
    validation_waivers_audit_parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Exact canonical rulespec-<country> checkout",
    )
    validation_waivers_audit_parser.add_argument(
        "--corpus-path",
        type=Path,
        required=True,
        help="Canonical axiom-corpus checkout bound by the RuleSpec toolchain",
    )
    validation_waivers_audit_parser.add_argument(
        "--protected-base",
        type=Path,
        required=True,
        help="Strict waiver YAML from the protected base revision",
    )
    validation_waivers_audit_parser.add_argument(
        "--changed-paths",
        type=Path,
        required=True,
        help="File containing one repository-relative changed path per line",
    )
    validation_waivers_audit_parser.add_argument(
        "--scope",
        choices=("full", "incremental"),
        default="full",
        help="Audit all waivers (default) or conservatively select changed read sets",
    )
    validation_waivers_audit_parser.add_argument(
        "--incremental-shadow-report",
        type=Path,
        help=(
            "Report only, with --scope full: after the full audit, compute the "
            "incremental selection of the same partition and write a JSON "
            "comparison here; never changes the exit code"
        ),
    )
    validation_waivers_audit_parser.add_argument(
        "--incremental-shadow-summary",
        type=Path,
        help=(
            "With --incremental-shadow-report: also append one Markdown line "
            "here, for example $GITHUB_STEP_SUMMARY"
        ),
    )
    validation_waivers_audit_parser.add_argument(
        "--verifier-restate",
        action="store_true",
        help=(
            "The change switches the verifier mode: allow only a mechanical "
            "restate of the ledger (active fingerprints restated, active-only "
            "entries removed), and audit every waiver"
        ),
    )
    validation_waivers_audit_parser.add_argument(
        "--partition-key",
        help="This audit job's key in --partition-keys-json",
    )
    validation_waivers_audit_parser.add_argument(
        "--partition-keys-json",
        help=(
            "JSON array of every audit job key; the sorted waiver set is "
            "distributed exactly once across these keys"
        ),
    )
    validation_waivers_audit_parser.add_argument(
        "--axiom-rules-engine-path",
        dest="axiom_rules_path",
        type=Path,
        required=True,
        help="Exact axiom-rules-engine checkout (no sibling discovery)",
    )
    validation_waivers_audit_parser.add_argument(
        "--json",
        action="store_true",
        help="Output the complete audit report as JSON",
    )
    validation_waivers_audit_parser.add_argument(
        "--axiom-compose-path",
        type=Path,
        help="Exact axiom-compose executable for composition modules (no discovery)",
    )
    _add_rulespec_dependency_root_argument(validation_waivers_audit_parser)
    validation_waivers_costs_parser = validation_waivers_subparsers.add_parser(
        "audit-costs",
        help=(
            "Build the waiver audit cost table from an audit run's timing lines "
            f"(commit it at {_waiver_partition.COST_TABLE_PATH})"
        ),
    )
    validation_waivers_costs_parser.add_argument(
        "--log",
        dest="logs",
        action="append",
        required=True,
        help=(
            "Log with 'validation-waivers audit: <path> <seconds>s' lines, such as "
            "`gh run view <run> --log` output; repeatable, '-' reads stdin. Pass "
            "every shard's log: a shard left out leaves its modules at the "
            "table's median cost"
        ),
    )
    validation_waivers_costs_parser.add_argument(
        "--jobs-json",
        type=Path,
        help=(
            "The same run's GitHub Actions jobs listing (gh api --paginate "
            "[--slurp] repos/<owner>/<repo>/actions/runs/<run>/jobs); records "
            "each shard's non-audit time as its partition baseline"
        ),
    )
    validation_waivers_costs_parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help=(
            "Audit workers per shard in that run; converts a shard's non-audit "
            "time to module time (default 4)"
        ),
    )
    validation_waivers_costs_parser.add_argument(
        "--audit-step",
        default=_waiver_partition.DEFAULT_AUDIT_STEP_NAME,
        help="Name of the workflow step that runs the audit",
    )
    validation_waivers_costs_parser.add_argument(
        "--source",
        help="Provenance recorded in the table, such as the run's URL",
    )
    validation_waivers_costs_parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Where to write the table",
    )
    validation_waivers_costs_parser.add_argument(
        "--json",
        action="store_true",
        help="Output a JSON summary",
    )
    validation_waivers_paths_parser = validation_waivers_subparsers.add_parser(
        "active-paths",
        help="Print repository-relative paths with active validation waivers",
    )
    validation_waivers_paths_parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Exact canonical rulespec-<country> checkout",
    )
    validation_waivers_paths_parser.add_argument(
        "--json",
        action="store_true",
        help="Output the paths as a JSON array",
    )


def register_validation_waivers_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register the ``validation-waivers`` subparser on a parent CLI parser."""

    parser = subparsers.add_parser(
        "validation-waivers",
        help="Fingerprint and audit strictly declared RuleSpec validation waivers",
    )
    configure_validation_waivers_parser(parser)


def run_validation_waivers_args(args: argparse.Namespace) -> None:
    """Run ``validation-waivers`` on parsed arguments (also ``cli.main``'s dispatch)."""

    from .gate_lane import cmd_validation_waivers

    cmd_validation_waivers(args)


def check_validation_waivers_args(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> None:
    """Reject ``validation-waivers audit`` shadow options that do not combine.

    Moved verbatim from ``cli.main``; ``parser.error`` exits 2.
    """

    from .validation_waiver_shadow import same_output_path

    if getattr(args, "validation_waivers_command", None) == "audit":
        shadow_report = getattr(args, "incremental_shadow_report", None)
        shadow_summary = getattr(args, "incremental_shadow_summary", None)
        if shadow_summary is not None and shadow_report is None:
            parser.error(
                "--incremental-shadow-summary requires --incremental-shadow-report"
            )
        if shadow_summary is not None and same_output_path(
            Path(shadow_summary), Path(shadow_report)
        ):
            parser.error(
                "--incremental-shadow-summary and --incremental-shadow-report "
                "must be different files"
            )


def run_validation_waivers(argv: Sequence[str]) -> None:
    """Standalone entrypoint for ``axiom-encode validation-waivers``."""

    parser = argparse.ArgumentParser(prog="axiom-encode validation-waivers")
    configure_validation_waivers_parser(parser)
    args = _parse_standalone(
        "validation-waivers", configure_validation_waivers_parser, argv
    )
    check_validation_waivers_args(parser, args)
    run_validation_waivers_args(args)


def configure_proof_validate_parser(parser: argparse.ArgumentParser) -> None:
    """Attach ``proof-validate`` arguments to ``parser``."""

    parser.add_argument(
        "files",
        type=Path,
        nargs="+",
        help="Paths to RuleSpec YAML files (--json emits an array for multiple files)",
    )
    parser.add_argument("--json", action="store_true", help="Output as JSON")
    parser.add_argument(
        "--corpus-path",
        type=Path,
        required=True,
        help=("Canonical axiom-corpus checkout used to resolve direct proof sources"),
    )
    parser.add_argument(
        "--require-money-atoms",
        action="store_true",
        help=(
            "Also derive money proof obligations: every policy-bearing monetary "
            "value (currency parameters, currency parameter-table cells, and "
            "currency literals in derived formulas) must carry a proof atom "
            "citing a provision. Fails when the missing count exceeds the "
            "ratchet allowance (zero when no --ratchet-file is given)."
        ),
    )
    parser.add_argument(
        "--ratchet-file",
        type=Path,
        default=None,
        help=(
            "YAML ratchet allowing a known money-atom backlog "
            "({total_allowed: N} or per-path counts). Used with "
            "--require-money-atoms."
        ),
    )
    parser.add_argument(
        "--money-atoms-only",
        action="store_true",
        help=(
            "Run only the money-atom obligation check; skip base proof-tree "
            "validation. Use for a repo-wide money-atom gate that must not "
            "re-report unrelated proof issues on unchanged files. Implies "
            "--require-money-atoms."
        ),
    )
    parser.add_argument(
        "--emit-ratchet",
        action="store_true",
        help=(
            "Print a seed money-atom ratchet YAML for the given files and exit "
            "0 without running proof validation."
        ),
    )


def register_proof_validate_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register the ``proof-validate`` subparser on a parent CLI parser."""

    parser = subparsers.add_parser(
        "proof-validate",
        help="Validate explicit RuleSpec proof trees without reviewers or oracles",
    )
    configure_proof_validate_parser(parser)


def run_proof_validate_args(args: argparse.Namespace) -> None:
    """Run ``proof-validate`` on parsed arguments (also ``cli.main``'s dispatch)."""

    from .gate_lane import cmd_proof_validate

    cmd_proof_validate(args)


def run_proof_validate(argv: Sequence[str]) -> None:
    """Standalone entrypoint for ``axiom-encode proof-validate``."""

    args = _parse_standalone("proof-validate", configure_proof_validate_parser, argv)
    run_proof_validate_args(args)


def configure_oracle_coverage_parser(parser: argparse.ArgumentParser) -> None:
    """Attach ``oracle-coverage`` arguments to ``parser``."""

    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Exact canonical rulespec-<country> checkout",
    )
    parser.add_argument(
        "--oracle",
        choices=["policyengine"],
        default="policyengine",
        help="Oracle registry to inspect",
    )
    parser.add_argument(
        "--program",
        default=None,
        help="Restrict report to a program label such as snap or tax",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=25,
        help="Maximum unmapped outputs to print in text mode",
    )
    parser.add_argument(
        "--fail-on-unmapped",
        action="store_true",
        help="Exit non-zero when any executable output is unmapped",
    )
    parser.add_argument(
        "--fail-on-empty",
        action="store_true",
        help=(
            "Exit non-zero when the classifier finds zero executable outputs at "
            "--root — a coverage gate with nothing to classify would otherwise "
            "pass vacuously. Keys off executable outputs only (not the global "
            "program-surface manifest). Opt-in so legitimately-empty new "
            "jurisdiction repos still pass their bootstrap gate"
        ),
    )
    parser.add_argument(
        "--fail-on-pending",
        action="store_true",
        help=(
            "Exit non-zero when any executable output is declared as pending "
            "classification"
        ),
    )
    parser.add_argument(
        "--fail-on-untested-comparable",
        action="store_true",
        help="Exit non-zero when a comparable output is absent from companion tests",
    )
    parser.add_argument(
        "--fail-on-incomplete-comparable",
        action="store_true",
        help=(
            "Exit non-zero when a direct oracle mapping still depends on "
            "unresolved upstream placeholder references"
        ),
    )
    parser.add_argument(
        "--include-program-surfaces",
        action="store_true",
        help="Include PolicyEngine program-variable surface wiring coverage",
    )
    parser.add_argument(
        "--fail-on-pending-program-surfaces",
        action="store_true",
        help=(
            "Exit non-zero when an included PolicyEngine program variable is "
            "pending RuleSpec encoding, pending oracle mapping, or deferred"
        ),
    )
    parser.add_argument(
        "--fail-on-unvalidated-populace-surfaces",
        action="store_true",
        help=(
            "Exit non-zero when an included active wired PolicyEngine program "
            "surface lacks validated Microcosm comparison metadata"
        ),
    )
    parser.add_argument(
        "--fail-on-stale-pending",
        action="store_true",
        help=(
            "Exit non-zero when an oracle-coverage-pending.yaml declaration is "
            "stale (its output is no longer unmapped and must be removed)"
        ),
    )
    parser.add_argument("--json", action="store_true", help="Output as JSON")


def register_oracle_coverage_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register the ``oracle-coverage`` subparser on a parent CLI parser."""

    parser = subparsers.add_parser(
        "oracle-coverage",
        help="Classify RuleSpec executable outputs against oracle registries",
    )
    configure_oracle_coverage_parser(parser)


def run_oracle_coverage_args(args: argparse.Namespace) -> None:
    """Run ``oracle-coverage`` on parsed arguments (also ``cli.main``'s dispatch)."""

    from .gate_lane import cmd_oracle_coverage

    cmd_oracle_coverage(args)


def run_oracle_coverage(argv: Sequence[str]) -> None:
    """Standalone entrypoint for ``axiom-encode oracle-coverage``."""

    args = _parse_standalone("oracle-coverage", configure_oracle_coverage_parser, argv)
    run_oracle_coverage_args(args)


def configure_checks_parser(parser: argparse.ArgumentParser) -> None:
    """Attach ``checks`` arguments to ``parser``."""

    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit the axiom-encode/check-registry/v1 document",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Write the JSON document to this path instead of stdout",
    )


def register_checks_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register the ``checks`` subparser on a parent CLI parser."""

    parser = subparsers.add_parser(
        "checks",
        help=(
            "List the declared validator checks (id, requirement, why, fix, "
            "cause, code site) of this encoder version"
        ),
    )
    configure_checks_parser(parser)


def run_checks_args(args: argparse.Namespace) -> None:
    """Run ``checks`` on parsed arguments (also ``cli.main``'s dispatch)."""

    from .gate_lane import cmd_checks

    cmd_checks(args)


def run_checks(argv: Sequence[str]) -> None:
    """Standalone entrypoint for ``axiom-encode checks``."""

    args = _parse_standalone("checks", configure_checks_parser, argv)
    run_checks_args(args)


def configure_test_parser(parser: argparse.ArgumentParser) -> None:
    """Attach ``test`` arguments to ``parser``."""

    from .signing_lane import (
        _add_rulespec_dependency_root_argument,
    )

    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        help="RuleSpec .test.yaml files or directories to test",
    )
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help=(
            "Exact RuleSpec jurisdiction content root "
            "(rulespec-<country>/<jurisdiction>) used when no paths are supplied"
        ),
    )
    parser.add_argument(
        "--axiom-rules-engine-path",
        dest="axiom_rules_path",
        metavar="AXIOM_RULES_ENGINE_PATH",
        type=Path,
        required=True,
        help="Exact axiom-rules-engine checkout (no sibling discovery)",
    )
    parser.add_argument("--json", action="store_true", help="Output as JSON")
    parser.add_argument(
        "--corpus-path",
        type=Path,
        help="Authenticated local corpus release required for scoped refusal cases",
    )
    parser.add_argument(
        "--axiom-compose-path",
        type=Path,
        help="Exact axiom-compose executable for composition modules (no discovery)",
    )
    _add_rulespec_dependency_root_argument(parser)


def register_test_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register the ``test`` subparser on a parent CLI parser."""

    parser = subparsers.add_parser(
        "test", help="Execute RuleSpec companion .test.yaml cases"
    )
    configure_test_parser(parser)


def run_test_args(args: argparse.Namespace) -> None:
    """Run ``test`` on parsed arguments (also ``cli.main``'s dispatch)."""

    from .gate_lane import cmd_test

    cmd_test(args)


def run_test(argv: Sequence[str]) -> None:
    """Standalone entrypoint for ``axiom-encode test``."""

    args = _parse_standalone("test", configure_test_parser, argv)
    run_test_args(args)


# Model-eval subcommands whose implementation lives in ``eval_lane``. Parsers
# copied argument for argument from ``cli.main`` (registered there through
# ``register_*``); ``entrypoint.main`` runs them through ``run_*`` without
# importing ``axiom_encode.cli``.


def configure_eval_parser(parser: argparse.ArgumentParser) -> None:
    """Attach ``eval`` arguments to ``parser``."""

    from .eval_lane import (
        DEFAULT_GPT_RUNNER,
        _add_gpt_backend_argument,
    )
    from .gate_lane import (
        _add_complete_source_unit_argument,
    )
    from .signing_lane import (
        _add_rulespec_dependency_root_argument,
    )

    parser.add_argument("citations", nargs="+", help="Citation(s) to encode")
    parser.add_argument(
        "--runner",
        action="append",
        default=[],
        help=f"Runner spec [name=]backend:model. Defaults to claude:opus and {DEFAULT_GPT_RUNNER}",
    )
    _add_gpt_backend_argument(parser)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/tmp/axiom_encode-evals"),
        help="Directory for eval artifacts and traces",
    )
    parser.add_argument(
        "--corpus-path",
        type=Path,
        required=True,
        help="Canonical axiom-corpus checkout bound by the RuleSpec toolchain",
    )
    parser.add_argument(
        "--axiom-rules-engine-path",
        dest="axiom_rules_path",
        metavar="AXIOM_RULES_ENGINE_PATH",
        type=Path,
        required=True,
        help="Exact axiom-rules-engine checkout (no sibling discovery)",
    )
    parser.add_argument(
        "--policy-repo-path",
        type=Path,
        required=True,
        help="Exact canonical rulespec-<country> checkout (no discovery)",
    )
    parser.add_argument(
        "--mode",
        choices=["cold", "repo-augmented"],
        default="repo-augmented",
        help="Whether the eval gets only source text or a logged bundle of repo precedent files",
    )
    parser.add_argument(
        "--allow-context",
        action="append",
        default=[],
        help="Extra file path to copy into the repo-augmented eval workspace (repeatable)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON summary",
    )
    parser.add_argument(
        "--skip-reviewers",
        action="store_true",
        help="Skip LLM reviewer checks after deterministic validation",
    )
    _add_complete_source_unit_argument(parser)
    _add_rulespec_dependency_root_argument(parser)


def register_eval_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register the ``eval`` subparser on a parent CLI parser."""

    parser = subparsers.add_parser(
        "eval", help="Compare model runners on one or more citations"
    )
    configure_eval_parser(parser)


def run_eval_args(args: argparse.Namespace) -> None:
    """Run ``eval`` on parsed arguments (also ``cli.main``'s dispatch)."""

    from .eval_lane import cmd_eval

    cmd_eval(args)


def run_eval(argv: Sequence[str]) -> None:
    """Standalone entrypoint for ``axiom-encode eval``."""

    args = _parse_standalone("eval", configure_eval_parser, argv)
    run_eval_args(args)


def configure_eval_source_parser(parser: argparse.ArgumentParser) -> None:
    """Attach ``eval-source`` arguments to ``parser``."""

    from .eval_lane import (
        DEFAULT_GPT_RUNNER,
        _add_gpt_backend_argument,
    )
    from .gate_lane import (
        _add_complete_source_unit_argument,
    )
    from .signing_lane import (
        _add_rulespec_dependency_root_argument,
    )

    parser.add_argument(
        "corpus_citation_path",
        help="Corpus citation path for the authoritative source unit",
    )
    parser.add_argument(
        "--runner",
        action="append",
        default=[],
        help=f"Runner spec [name=]backend:model. Defaults to claude:opus and {DEFAULT_GPT_RUNNER}",
    )
    _add_gpt_backend_argument(parser)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/tmp/axiom_encode-evals"),
        help="Directory for eval artifacts and traces",
    )
    parser.add_argument(
        "--axiom-rules-engine-path",
        dest="axiom_rules_path",
        metavar="AXIOM_RULES_ENGINE_PATH",
        type=Path,
        required=True,
        help="Exact axiom-rules-engine checkout (no sibling discovery)",
    )
    parser.add_argument(
        "--corpus-path",
        type=Path,
        required=True,
        help="Canonical axiom-corpus checkout bound by the RuleSpec toolchain",
    )
    parser.add_argument(
        "--policy-repo-path",
        type=Path,
        required=True,
        help="Exact canonical rulespec-<country> checkout (no discovery)",
    )
    parser.add_argument(
        "--mode",
        choices=["cold", "repo-augmented"],
        default="repo-augmented",
        help="Whether the eval gets only source text or a logged bundle of explicit precedent files",
    )
    parser.add_argument(
        "--allow-context",
        action="append",
        default=[],
        help="Extra file path to copy into the repo-augmented eval workspace (repeatable)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON summary",
    )
    parser.add_argument(
        "--skip-reviewers",
        action="store_true",
        help="Skip LLM reviewer checks after deterministic validation",
    )
    parser.add_argument(
        "--policyengine-rule-hint",
        dest="policyengine_rule_hint",
        default=None,
        help="Canonical rule name to use as the PolicyEngine oracle target for this source slice",
    )
    _add_complete_source_unit_argument(parser)
    _add_rulespec_dependency_root_argument(parser)


def register_eval_source_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register the ``eval-source`` subparser on a parent CLI parser."""

    parser = subparsers.add_parser(
        "eval-source",
        help="Compare model runners on one corpus-backed source unit",
    )
    configure_eval_source_parser(parser)


def run_eval_source_args(args: argparse.Namespace) -> None:
    """Run ``eval-source`` on parsed arguments (also ``cli.main``'s dispatch)."""

    from .eval_lane import cmd_eval_source

    cmd_eval_source(args)


def run_eval_source(argv: Sequence[str]) -> None:
    """Standalone entrypoint for ``axiom-encode eval-source``."""

    args = _parse_standalone("eval-source", configure_eval_source_parser, argv)
    run_eval_source_args(args)


def configure_eval_suite_parser(parser: argparse.ArgumentParser) -> None:
    """Attach ``eval-suite`` arguments to ``parser``."""

    from .gate_lane import (
        _add_policyengine_runtime_root_argument,
    )

    parser.add_argument(
        "manifest",
        type=Path,
        help="Path to a YAML manifest describing the benchmark suite",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/tmp/axiom_encode-suite-evals"),
        help="Directory for suite artifacts and traces",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume a partially completed suite in the same output directory",
    )
    parser.add_argument(
        "--auto-resume-attempts",
        type=int,
        default=0,
        help="Retry and resume a suite after unexpected failures up to this many times",
    )
    parser.add_argument(
        "--auto-resume-delay-seconds",
        type=int,
        default=5,
        help="Seconds to wait before an automatic eval-suite resume attempt",
    )
    parser.add_argument(
        "--corpus-path",
        type=Path,
        required=True,
        help="Canonical axiom-corpus checkout bound by the RuleSpec toolchain",
    )
    parser.add_argument(
        "--axiom-rules-engine-path",
        dest="axiom_rules_path",
        metavar="AXIOM_RULES_ENGINE_PATH",
        type=Path,
        required=True,
        help="Exact axiom-rules-engine checkout (no sibling discovery)",
    )
    parser.add_argument(
        "--policy-repo-path",
        type=Path,
        required=True,
        help="Exact RuleSpec country checkout containing every suite jurisdiction",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON summary",
    )
    parser.add_argument(
        "--skip-reviewers",
        action="store_true",
        help=(
            "Skip LLM reviewer checks after deterministic validation; "
            "repeat this flag when resuming a suite created with it"
        ),
    )
    parser.add_argument(
        "--admission-score",
        action="store_true",
        help="Record production admission beside the four readiness gates",
    )
    parser.add_argument(
        "--axiom-compose-path",
        type=Path,
        help="Exact axiom-compose executable for admission of compositions",
    )
    _add_policyengine_runtime_root_argument(parser)


def register_eval_suite_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register the ``eval-suite`` subparser on a parent CLI parser."""

    parser = subparsers.add_parser(
        "eval-suite",
        help="Run a manifest-driven benchmark suite and evaluate readiness gates",
    )
    configure_eval_suite_parser(parser)


def run_eval_suite_args(args: argparse.Namespace) -> None:
    """Run ``eval-suite`` on parsed arguments (also ``cli.main``'s dispatch)."""

    from .eval_lane import cmd_eval_suite

    cmd_eval_suite(args)


def run_eval_suite(argv: Sequence[str]) -> None:
    """Standalone entrypoint for ``axiom-encode eval-suite``."""

    args = _parse_standalone("eval-suite", configure_eval_suite_parser, argv)
    run_eval_suite_args(args)


def configure_eval_suite_revalidate_parser(parser: argparse.ArgumentParser) -> None:
    """Attach ``eval-suite-revalidate`` arguments to ``parser``."""

    from .gate_lane import (
        _add_policyengine_runtime_root_argument,
    )

    parser.add_argument(
        "source_output",
        type=Path,
        help="Path to an existing eval-suite output directory containing suite-results.jsonl",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional manifest override (defaults to the manifest path recorded in suite-run.json)",
    )
    parser.add_argument(
        "--axiom-rules-engine-path",
        dest="axiom_rules_path",
        metavar="AXIOM_RULES_ENGINE_PATH",
        type=Path,
        required=True,
        help="Exact axiom-rules-engine checkout (no sibling discovery)",
    )
    parser.add_argument(
        "--policy-repo-path",
        type=Path,
        required=True,
        help="Exact RuleSpec country checkout containing every suite jurisdiction",
    )
    parser.add_argument(
        "--corpus-path",
        type=Path,
        required=True,
        help="Canonical axiom-corpus checkout bound by the RuleSpec toolchain",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON summary",
    )
    _add_policyengine_runtime_root_argument(parser)


def register_eval_suite_revalidate_parser(
    subparsers: argparse._SubParsersAction,
) -> None:
    """Register the ``eval-suite-revalidate`` subparser on a parent CLI parser."""

    parser = subparsers.add_parser(
        "eval-suite-revalidate",
        help="Re-run validators for an existing eval-suite output without regenerating artifacts",
    )
    configure_eval_suite_revalidate_parser(parser)


def run_eval_suite_revalidate_args(args: argparse.Namespace) -> None:
    """Run ``eval-suite-revalidate`` on parsed arguments (also ``cli.main``'s dispatch)."""

    from .eval_lane import cmd_eval_suite_revalidate

    cmd_eval_suite_revalidate(args)


def run_eval_suite_revalidate(argv: Sequence[str]) -> None:
    """Standalone entrypoint for ``axiom-encode eval-suite-revalidate``."""

    args = _parse_standalone(
        "eval-suite-revalidate", configure_eval_suite_revalidate_parser, argv
    )
    run_eval_suite_revalidate_args(args)


def configure_eval_suite_report_parser(parser: argparse.ArgumentParser) -> None:
    """Attach ``eval-suite-report`` arguments to ``parser``."""

    from .gate_lane import (
        _add_policyengine_runtime_root_argument,
    )

    parser.add_argument(
        "result_json",
        type=Path,
        help="Canonical results.json inside a complete eval-suite output directory",
    )
    parser.add_argument(
        "--axiom-rules-engine-path",
        dest="axiom_rules_path",
        metavar="AXIOM_RULES_ENGINE_PATH",
        type=Path,
        required=True,
        help="Exact axiom-rules-engine checkout used to revalidate result verdicts",
    )
    parser.add_argument(
        "--policy-repo-path",
        type=Path,
        required=True,
        help="Exact RuleSpec country checkout used to revalidate result verdicts",
    )
    parser.add_argument(
        "--corpus-path",
        type=Path,
        required=True,
        help="Canonical axiom-corpus checkout bound by the RuleSpec toolchain",
    )
    parser.add_argument(
        "--left-runner",
        default=None,
        help="Runner name to treat as the left column (defaults to first runner in the payload)",
    )
    parser.add_argument(
        "--right-runner",
        default=None,
        help="Runner name to treat as the right column (defaults to second runner in the payload)",
    )
    parser.add_argument(
        "--markdown-out",
        type=Path,
        default=None,
        help="Optional path to write the rendered Markdown report",
    )
    parser.add_argument(
        "--csv-out",
        type=Path,
        default=None,
        help="Optional path to write a case-level comparison CSV",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON summary instead of Markdown",
    )
    _add_policyengine_runtime_root_argument(parser)


def register_eval_suite_report_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register the ``eval-suite-report`` subparser on a parent CLI parser."""

    parser = subparsers.add_parser(
        "eval-suite-report",
        help="Render a paper-ready comparison report from eval-suite JSON output",
    )
    configure_eval_suite_report_parser(parser)


def run_eval_suite_report_args(args: argparse.Namespace) -> None:
    """Run ``eval-suite-report`` on parsed arguments (also ``cli.main``'s dispatch)."""

    from .eval_lane import cmd_eval_suite_report

    cmd_eval_suite_report(args)


def run_eval_suite_report(argv: Sequence[str]) -> None:
    """Standalone entrypoint for ``axiom-encode eval-suite-report``."""

    args = _parse_standalone(
        "eval-suite-report", configure_eval_suite_report_parser, argv
    )
    run_eval_suite_report_args(args)


def configure_eval_suite_archive_parser(parser: argparse.ArgumentParser) -> None:
    """Attach ``eval-suite-archive`` arguments to ``parser``."""

    from .gate_lane import (
        _add_policyengine_runtime_root_argument,
    )

    parser.add_argument(
        "source_output",
        type=Path,
        help="Path to an eval-suite output directory containing suite-run.json",
    )
    parser.add_argument(
        "--archive-root",
        type=Path,
        default=None,
        help=(
            "Destination root for archived suite outputs "
            "(defaults to AXIOM_ENCODE_EVAL_ARCHIVE_ROOT or ./artifacts/eval-suites)"
        ),
    )
    parser.add_argument(
        "--name",
        default=None,
        help="Optional archive directory name (defaults to the source directory name)",
    )
    parser.add_argument(
        "--axiom-rules-engine-path",
        dest="axiom_rules_path",
        metavar="AXIOM_RULES_ENGINE_PATH",
        type=Path,
        required=True,
        help="Exact axiom-rules-engine checkout (no sibling discovery)",
    )
    parser.add_argument(
        "--policy-repo-path",
        type=Path,
        required=True,
        help="Exact RuleSpec country checkout containing every suite jurisdiction",
    )
    parser.add_argument(
        "--corpus-path",
        type=Path,
        required=True,
        help="Canonical axiom-corpus checkout bound by the RuleSpec toolchain",
    )
    _add_policyengine_runtime_root_argument(parser)
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable archive metadata",
    )


def register_eval_suite_archive_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register the ``eval-suite-archive`` subparser on a parent CLI parser."""

    parser = subparsers.add_parser(
        "eval-suite-archive",
        help="Copy an eval-suite output tree into the durable local archive registry",
    )
    configure_eval_suite_archive_parser(parser)


def run_eval_suite_archive_args(args: argparse.Namespace) -> None:
    """Run ``eval-suite-archive`` on parsed arguments (also ``cli.main``'s dispatch)."""

    from .eval_lane import cmd_eval_suite_archive

    cmd_eval_suite_archive(args)


def run_eval_suite_archive(argv: Sequence[str]) -> None:
    """Standalone entrypoint for ``axiom-encode eval-suite-archive``."""

    args = _parse_standalone(
        "eval-suite-archive", configure_eval_suite_archive_parser, argv
    )
    run_eval_suite_archive_args(args)


def _parse_standalone(
    command: str,
    configure: Callable[[argparse.ArgumentParser], None],
    argv: Sequence[str],
) -> argparse.Namespace:
    """Parse ``argv`` as ``cli.main`` parsed this subcommand.

    The namespace carries ``command`` as the subparser form did, and the
    producer floor is installed (or an inherited one cleared) exactly as
    ``cli.main`` does before every dispatch.
    """

    from .signing_lane import _apply_encoder_producer_floor_argument

    parser = argparse.ArgumentParser(prog=f"axiom-encode {command}")
    configure(parser)
    args = parser.parse_args(list(argv), namespace=argparse.Namespace(command=command))
    _apply_encoder_producer_floor_argument(args)
    return args


SIGNING_CLI_COMMANDS: Mapping[str, Callable[[Sequence[str]], int | None]] = (
    MappingProxyType(
        {
            "admission-registry": run_admission_registry,
            "apply-reviewed-repair": run_apply_reviewed_repair,
            "bind-source-verification": run_bind_source_verification,
            "checks": run_checks,
            "engine-bind": run_engine_bind,
            "eval": run_eval,
            "eval-source": run_eval_source,
            "eval-suite": run_eval_suite,
            "eval-suite-archive": run_eval_suite_archive,
            "eval-suite-report": run_eval_suite_report,
            "eval-suite-revalidate": run_eval_suite_revalidate,
            "guard-generated": run_guard_generated,
            "manifest-census": run_manifest_census,
            "migrate-retired-source-metadata": run_migrate_retired_source_metadata,
            "migrate-rulespec-paths": run_migrate_rulespec_paths,
            "migration-cascade-proof-hashes": run_migration_cascade_proof_hashes,
            "migration-inventory": run_migration_inventory,
            "normalize-proof-atom-kinds": run_normalize_proof_atom_kinds,
            "oracle-coverage": run_oracle_coverage,
            "promote-reviewed-candidate": run_promote_reviewed_candidate,
            "proof-validate": run_proof_validate,
            "refresh-applied-manifest": run_refresh_applied_manifest,
            "retire": run_retire,
            "review-record": run_review_record,
            "signed-import-inventory": run_signed_import_inventory,
            "stage-signed-backfill": run_stage_signed_backfill,
            "test": run_test,
            "validate": run_validate,
            "validation-waivers": run_validation_waivers,
            "verifier-identity": run_verifier_identity,
        }
    )
)


def dispatch_signing_command(argv: Sequence[str]) -> tuple[bool, int | None]:
    """Dispatch a signing-lane subcommand without importing ``axiom_encode.cli``."""

    if not argv:
        return False, None
    handler = SIGNING_CLI_COMMANDS.get(argv[0])
    if handler is None:
        return False, None
    return True, handler(argv[1:])
