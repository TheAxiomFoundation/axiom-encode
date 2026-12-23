"""Standalone ``CODEOWNERS``-protected CLI commands for signing and admission.

Subcommands hosted here are dispatched directly from
:mod:`axiom_encode.entrypoint` before :mod:`axiom_encode.cli` is imported,
narrowing the code executed by signing-lane commands as the signing boundary
is factored out of ``cli.py``. Note: ``stage-signed-backfill`` avoids
importing ``cli.py`` for standard staging; legacy-replacement staging paths in
``prepare_signed_backfill.py`` still lazily import legacy helpers from
``cli.py`` until PR 2 extracts those shared helpers.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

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


SIGNING_CLI_COMMANDS: dict[str, Callable[[Sequence[str]], int | None]] = {
    "admission-registry": run_admission_registry,
    "engine-bind": run_engine_bind,
    "stage-signed-backfill": run_stage_signed_backfill,
}


def dispatch_signing_command(argv: Sequence[str]) -> tuple[bool, int | None]:
    """Dispatch a signing-lane subcommand without importing ``axiom_encode.cli``."""

    if not argv:
        return False, None
    handler = SIGNING_CLI_COMMANDS.get(argv[0])
    if handler is None:
        return False, None
    return True, handler(argv[1:])
