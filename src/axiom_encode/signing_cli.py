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
            "engine-bind": run_engine_bind,
            "guard-generated": run_guard_generated,
            "migrate-retired-source-metadata": run_migrate_retired_source_metadata,
            "promote-reviewed-candidate": run_promote_reviewed_candidate,
            "signed-import-inventory": run_signed_import_inventory,
            "stage-signed-backfill": run_stage_signed_backfill,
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
