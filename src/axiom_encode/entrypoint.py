"""Console-script dispatch for the ``axiom-encode`` command.

``pyproject.toml`` points the ``axiom-encode`` script here. Subcommands
implemented outside :mod:`axiom_encode.cli` are dispatched first; every
other invocation delegates to :func:`axiom_encode.cli.main` with
``sys.argv`` untouched, so the main command surface behaves exactly as if
it were registered directly.
"""

from __future__ import annotations

import sys


def main() -> int | None:
    # Supervised runs start Python with -I, which ignores PYTHONUNBUFFERED, so
    # stdout on a pipe is block-buffered; flush progress lines as they happen.
    from axiom_encode.encode_timing import line_buffer_stdout

    line_buffer_stdout()
    # This must run before importing ``axiom_encode.cli``. Production private
    # keys remain inside external signers; the mutable Python process that can
    # later launch model subprocesses receives only a confined broker capability.
    from axiom_encode.signing_broker import (
        attach_signing_broker_from_environment,
        reject_direct_private_signing_environment,
    )

    reject_direct_private_signing_environment()
    attach_signing_broker_from_environment()

    argv = sys.argv[1:]
    dispatch_argv = argv[1:] if len(argv) >= 2 and argv[0] == "--" else argv
    if dispatch_argv and dispatch_argv[0] in {
        "admission-registry",
        "engine-bind",
        "stage-signed-backfill",
    }:
        from axiom_encode.signing_cli import dispatch_signing_command

        handled, result = dispatch_signing_command(dispatch_argv)
        if handled:
            return result
    if dispatch_argv and dispatch_argv[0] == "check-source-staleness":
        from axiom_encode.source_hash import run_check_source_staleness

        return run_check_source_staleness(dispatch_argv[1:])
    if dispatch_argv and dispatch_argv[0] == "corpus-fetch":
        from axiom_encode.corpus_materialize import run_corpus_fetch

        return run_corpus_fetch(dispatch_argv[1:])
    if dispatch_argv and dispatch_argv[0] == "export-core-build-spec":
        from axiom_encode.core_export import run_export_core_build_spec

        return run_export_core_build_spec(dispatch_argv[1:])
    if dispatch_argv and dispatch_argv[0] == "corpus-attestation-carry":
        from axiom_encode.corpus_attestation_carry import (
            run_corpus_attestation_carry,
        )

        return run_corpus_attestation_carry(dispatch_argv[1:])
    if dispatch_argv and dispatch_argv[0] == "queue":
        from axiom_encode.encode_queue.cli import run_queue

        return run_queue(dispatch_argv[1:])
    if dispatch_argv and dispatch_argv[0] == "contributor":
        from axiom_encode.encode_queue.kit import run_contributor

        return run_contributor(dispatch_argv[1:])
    if dispatch_argv and dispatch_argv[0] == "repin-allowance":
        from axiom_encode.repin_allowance import run_repin_allowance

        return run_repin_allowance(dispatch_argv[1:])
    if dispatch_argv and dispatch_argv[0] == "program-entity-reads":
        from axiom_encode.program_entity_reads import run_program_entity_reads

        return run_program_entity_reads(dispatch_argv[1:])
    if dispatch_argv and dispatch_argv[0] == "programs":
        from axiom_encode.program_assemble import run_programs

        return run_programs(dispatch_argv[1:])
    from axiom_encode.cli import main as cli_main

    return cli_main()


if __name__ == "__main__":  # pragma: no cover - exercised by attachment tests
    raise SystemExit(main())
