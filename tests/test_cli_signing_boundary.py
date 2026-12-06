"""Pin the boundary between the signing lane and the unprotected encoder CLI.

``CODEOWNERS`` protects the signing lane file by file: a change to a protected
file needs a code-owner review, and a change to any other file needs none.
``axiom_encode.cli`` (protected) registers every ``axiom-encode`` subcommand.
The encoder-only subcommands it registers from ``axiom_encode.encoder_cli``
(not protected) are listed in ``ENCODER_COMMANDS`` below. Every other
subcommand is a signing-lane subcommand, so a new subcommand is signing-lane
until a reviewed change to this protected file says otherwise.

This file fails when:

1. a signing-lane subcommand is registered by an unprotected file, is
   registered twice, or is handled by a function that lives in an unprotected
   file (``command_problems``);
2. an unprotected module registers a subcommand name, or an alias, that is a
   signing-lane name (``shadow_problems``);
3. an unprotected module imports a name from a protected module, or uses an
   attribute of a protected module, that the allow-list here does not name, or
   assigns to an attribute of a protected module (``import_problems``);
4. ``entrypoint.main`` runs anything before it rejects a private signing
   environment and attaches the broker, dispatches a signing-lane subcommand to
   an unprotected module, or the package ``__init__`` (which runs before
   ``entrypoint.main``) imports a module the allow-list does not name
   (``entrypoint_problems``);
5. an unprotected module names an environment variable or a path that the
   signing lane trusts, beyond the uses the allow-list names
   (``trusted_name_problems``);
6. a workflow that selects a key-bearing environment, or the pinned copies of
   the org RuleSpec gate, invokes an encoder subcommand, or runs a module or a
   script that ``CODEOWNERS`` does not protect (``workflow_problems``).

Every check is a function of a repository root, so the mutation tests at the
end plant each violation in a copy and assert that the check reports it.

It is a tripwire, not the control. It reads source text with ``ast``; it does
not see code that builds a name at run time (``getattr`` with a computed
string, ``importlib``, string concatenation, ``os.environ`` iteration), and
the encoder package as a whole still runs in the signing job (see the header
of ``.github/CODEOWNERS``). Its own protection comes from ``CODEOWNERS``.
"""

from __future__ import annotations

import argparse
import ast
import functools
import importlib.util
import inspect
import re
import shutil
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "axiom_encode"
PACKAGE_DIR = Path("src") / PACKAGE

_spec = importlib.util.spec_from_file_location(
    "_codeowners_tripwire", Path(__file__).with_name("test_codeowners.py")
)
assert _spec is not None and _spec.loader is not None
_codeowners = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_codeowners)

# Top-level subcommands whose registration and handler may live in unprotected
# code. A positive list: a subcommand missing here is signing-lane.
ENCODER_COMMANDS = frozenset(
    {
        # Moved from cli.py to encoder_cli.py: reports, telemetry, sessions.
        "calibration",
        "classify",
        "cloud-queue",
        "compile",
        "concepts-audit",
        "eval-board",
        "interval-table-audit",
        "inventory",
        "log",
        "log-event",
        "oracle-candidates",
        "oracle-coverage-pending",
        "program-scope-sync",
        "run-log-export",
        "run-log-publish",
        "run-log-spec",
        "run-log-staleness",
        "runs",
        "session-end",
        "session-show",
        "session-start",
        "session-stats",
        "sessions",
        "snap-readiness",
        "stats",
        "sync-agent-sessions",
        "sync-applied-runs",
        "sync-transcripts",
        "transcript-stats",
        # Unprotected before this file existed; registered or dispatched by
        # protected code, handled in their own modules.
        "admission-score",
        "check-source-staleness",
        "ci",
        "corpus-fetch",
        "drift-check",
        "export-core-build-spec",
        "judge-disposition",
        "judge-fidelity",
        "judge-fidelity-screen",
        "judge-grid",
        "medicaid-populace-compare",
        "new-jurisdiction",
        "preclassify",
        "publish-drift-report",
        "snap-populace-compare",
        "tax-populace-compare",
        "uk-populace-compare",
        "uk-populace-coverage",
        "uk-populace-hbai-coverage",
        "us-populace-compare",
    }
)

# The protected dispatchers: they register subcommands and pick handlers.
CLI_FILE = "src/axiom_encode/cli.py"
ENTRYPOINT_FILE = "src/axiom_encode/entrypoint.py"
INIT_FILE = "src/axiom_encode/__init__.py"

# Names the signing lane trusts. The AXIOM_* names are read from these
# protected modules; EXPECTED_TRUSTED_ENVIRONMENT pins that the reading finds
# at least these, so an empty reading cannot pass.
TRUSTED_NAME_SOURCES = (
    "src/axiom_encode/signing_broker.py",
    "src/axiom_encode/_trusted_signing_bootstrap.py",
    "src/axiom_encode/runtime_attestation.py",
)
EXPECTED_TRUSTED_ENVIRONMENT = frozenset(
    {
        "AXIOM_CORPUS_RELEASE_PUBLIC_KEY",
        "AXIOM_ENCODE_APPLY_SIGNING_KEY",
        "AXIOM_ENCODE_APPLY_SIGNING_PRIVATE_KEY",
        "AXIOM_ENCODE_APPLY_SIGNING_PUBLIC_KEY",
        "AXIOM_ENCODE_EVAL_SIGNING_PRIVATE_KEY",
        "AXIOM_ENCODE_EVAL_SIGNING_PUBLIC_KEY",
        "AXIOM_ENCODE_SIGNING_BROKER_ACTIVE",
        "AXIOM_ENCODE_SIGNING_BROKER_FD",
        "AXIOM_ENCODE_SIGNING_BROKER_PID",
        "AXIOM_ENCODE_TRUSTED_RUNTIME",
    }
)
TRUSTED_PATH_TOKENS = frozenset(
    {
        "/opt/axiom-verification",
        "runtime-attestation.json",
        "signing-trust-roots",
        "AXIOM_SIGNING_HEAD_ONLY",
    }
)

# Workflow files that run with a key-bearing environment are found by their
# ``environment:`` key. These pinned copies of the org RuleSpec gate are
# checked too: the gate's subcommands decide whether a landing passes.
GATE_WORKFLOW_GLOB = "src/axiom_encode/ci_parity_workflows/*.yml"
# Modules and scripts that a key-bearing workflow runs although CODEOWNERS
# does not protect them, each with its reason. Positive list.
WORKFLOW_UNPROTECTED_RUNS = {
    # Both only record an infra-issue line for telemetry. They run from the
    # same unprotected encoder package as everything else in the signing job
    # (see the header of .github/CODEOWNERS). Protecting them is open.
    "axiom_encode.infra_checks": "telemetry recorder",
    "scripts/infra_issue.py": "telemetry recorder",
}

# What package __init__ may import (it runs before entrypoint.main).
ALLOWED_INIT_IMPORTS = frozenset(
    {
        "axiom_encode.encode_timing",
        "axiom_encode.constants",
        "axiom_encode.harness",
    }
)

# Every name an unprotected module takes from a protected module, as
# "<unprotected file> <protected module>.<name>". "<module>" means the file
# imports the module object; "*" means it uses that object other than
# through a named attribute.
# Generated by ``python tests/test_cli_signing_boundary.py`` and then reviewed;
# a new entry needs a code-owner review because this file is protected.
ALLOWED_PROTECTED_IMPORTS = frozenset(
    {
        "src/axiom_encode/ci_parity.py axiom_encode.cli.<module>",
        "src/axiom_encode/ci_parity.py axiom_encode.cli.main",
        "src/axiom_encode/ci_parity.py axiom_encode.engine_binding.write_engine_binding_receipt",
        "src/axiom_encode/ci_parity.py axiom_encode.version_provenance.<module>",
        "src/axiom_encode/ci_parity.py axiom_encode.version_provenance.show_file",
        "src/axiom_encode/ci_parity.py axiom_encode.version_provenance.unversioned_changes",
        "src/axiom_encode/corpus_resolver.py axiom_encode.statute.citation_to_citation_path",
        "src/axiom_encode/encoder_cli.py axiom_encode.cli.<module>",
        "src/axiom_encode/encoder_cli.py axiom_encode.cli._add_required_corpus_path_argument",
        "src/axiom_encode/encoder_cli.py axiom_encode.cli._add_rulespec_dependency_root_argument",
        "src/axiom_encode/encoder_cli.py axiom_encode.cli._format_counter",
        "src/axiom_encode/encoder_cli.py axiom_encode.cli._resolve_composition_rulespec_checkout",
        "src/axiom_encode/encoder_cli.py axiom_encode.cli._resolve_optional_axiom_compose_path",
        "src/axiom_encode/encoder_cli.py axiom_encode.cli._resolve_validation_repo_roots",
        "src/axiom_encode/encoder_cli.py axiom_encode.cli._rulespec_dependency_roots_from_args",
        "src/axiom_encode/encoder_cli.py axiom_encode.cli._rulespec_module_paths",
        "src/axiom_encode/encoder_cli.py axiom_encode.signing_cli.resolve_canonical_rulespec_checkout",
        "src/axiom_encode/harness/admission.py axiom_encode.cli.<module>",
        "src/axiom_encode/harness/admission.py axiom_encode.cli.APPLIED_ENCODING_ENCODER_BACKENDS",
        "src/axiom_encode/harness/admission.py axiom_encode.cli._apply_overlay_copy_ignore",
        "src/axiom_encode/harness/admission.py axiom_encode.cli._generated_artifact_guard_issue",
        "src/axiom_encode/harness/admission.py axiom_encode.cli._generated_result_source_attestation",
        "src/axiom_encode/harness/admission.py axiom_encode.cli._generated_result_source_metadata",
        "src/axiom_encode/harness/admission.py axiom_encode.cli._normalize_rulespec_dependency_roots",
        "src/axiom_encode/harness/admission.py axiom_encode.cli._resolve_optional_axiom_compose_path",
        "src/axiom_encode/harness/admission.py axiom_encode.cli._rulespec_apply_content_root",
        "src/axiom_encode/harness/admission.py axiom_encode.cli._rulespec_test_path",
        "src/axiom_encode/harness/admission.py axiom_encode.cli._safe_load_unique_keys",
        "src/axiom_encode/harness/admission.py axiom_encode.cli._source_attestation_structure_issues",
        "src/axiom_encode/harness/admission.py axiom_encode.cli._validate_generated_encoding_candidate_in_policy_overlay_with_release",
        "src/axiom_encode/harness/admission.py axiom_encode.cli.yaml",
        "src/axiom_encode/harness/admission.py axiom_encode.engine_binding._engine_binary_candidates",
        "src/axiom_encode/harness/admission.py axiom_encode.engine_binding.load_declared_engine_pin",
        "src/axiom_encode/harness/admission.py axiom_encode.engine_binding.resolve_pinned_engine_binary",
        "src/axiom_encode/harness/admission_cli.py axiom_encode.cli.<module>",
        "src/axiom_encode/harness/admission_cli.py axiom_encode.cli._rulespec_test_path",
        "src/axiom_encode/harness/backends.py axiom_encode.harness.eval_evidence.scrub_attestation_signing_keys",
        "src/axiom_encode/harness/coverage_exemptions.py axiom_encode.rulespec_admission_registry.AdmissionRegistryError",
        "src/axiom_encode/harness/coverage_exemptions.py axiom_encode.rulespec_admission_registry.active_registry_root",
        "src/axiom_encode/harness/coverage_exemptions.py axiom_encode.rulespec_admission_registry.load_registry",
        "src/axiom_encode/harness/evals.py axiom_encode.cli.*",
        "src/axiom_encode/harness/evals.py axiom_encode.cli.<module>",
        "src/axiom_encode/harness/evals.py axiom_encode.cli._append_generated_derived_output_tests_in_overlay",
        "src/axiom_encode/harness/evals.py axiom_encode.cli._append_generated_judgment_positive_tests_in_overlay",
        "src/axiom_encode/harness/evals.py axiom_encode.cli._append_generated_zero_branch_tests_if_missing",
        "src/axiom_encode/harness/evals.py axiom_encode.cli._nonexact_proof_excerpt_targets",
        "src/axiom_encode/harness/evals.py axiom_encode.cli._parse_scalar_relation_row_issue",
        "src/axiom_encode/harness/evals.py axiom_encode.cli._quote_unquoted_source_scalars",
        "src/axiom_encode/harness/evals.py axiom_encode.cli._relative_output_to_anchor",
        "src/axiom_encode/harness/evals.py axiom_encode.cli._relative_rulespec_import_target",
        "src/axiom_encode/harness/evals.py axiom_encode.cli._repair_mixed_derived_entity_output_tests",
        "src/axiom_encode/harness/evals.py axiom_encode.cli._repair_proof_import_hashes",
        "src/axiom_encode/harness/evals.py axiom_encode.cli._repair_scalar_relation_rows",
        "src/axiom_encode/harness/evals.py axiom_encode.cli._repo_jurisdiction_prefix",
        "src/axiom_encode/harness/evals.py axiom_encode.cli._try_repair_generated_nonexact_proof_excerpts",
        "src/axiom_encode/harness/evals.py axiom_encode.harness.eval_evidence.isolated_eval_evidence_signer",
        "src/axiom_encode/harness/evals.py axiom_encode.harness.eval_evidence.scrub_attestation_signing_keys",
        "src/axiom_encode/harness/evals.py axiom_encode.harness.eval_evidence.sign_eval_evidence",
        "src/axiom_encode/harness/evals.py axiom_encode.harness.eval_evidence.verify_eval_evidence_signature",
        "src/axiom_encode/harness/evals.py axiom_encode.rulespec_citation_paths._CFR_CITATION_RE",
        "src/axiom_encode/harness/evals.py axiom_encode.rulespec_citation_paths._RULEMAKING_OUTPUT_ROOT",
        "src/axiom_encode/harness/evals.py axiom_encode.rulespec_citation_paths._RULEMAKING_SOURCE_TOKEN",
        "src/axiom_encode/harness/evals.py axiom_encode.rulespec_citation_paths._RULESPEC_OUTPUT_ROOT_BY_SOURCE_TOKEN",
        "src/axiom_encode/harness/evals.py axiom_encode.rulespec_citation_paths._RULESPEC_SOURCE_ROOT_TOKENS",
        "src/axiom_encode/harness/evals.py axiom_encode.rulespec_citation_paths._UK_LEGISLATION_DOMAIN_TOKEN",
        "src/axiom_encode/harness/evals.py axiom_encode.rulespec_citation_paths._UK_LEGISLATION_SECTION_TOKENS",
        "src/axiom_encode/harness/evals.py axiom_encode.rulespec_citation_paths._USC_CITATION_RE",
        "src/axiom_encode/harness/evals.py axiom_encode.rulespec_citation_paths._canonical_uk_legislation_tail",
        "src/axiom_encode/harness/evals.py axiom_encode.rulespec_citation_paths._canonical_us_regulation_tail",
        "src/axiom_encode/harness/evals.py axiom_encode.rulespec_citation_paths._cfr_citation_to_corpus_citation_path",
        "src/axiom_encode/harness/evals.py axiom_encode.rulespec_citation_paths._citation_to_corpus_citation_path",
        "src/axiom_encode/harness/evals.py axiom_encode.rulespec_citation_paths._dotted_leaf_to_nested_yaml_path",
        "src/axiom_encode/harness/evals.py axiom_encode.rulespec_citation_paths._expand_louisiana_title_section_tail",
        "src/axiom_encode/harness/evals.py axiom_encode.rulespec_citation_paths._looks_like_corpus_citation_path",
        "src/axiom_encode/harness/evals.py axiom_encode.rulespec_citation_paths._mapped_relative_rulespec_path",
        "src/axiom_encode/harness/evals.py axiom_encode.rulespec_citation_paths._names_rulemaking_output",
        "src/axiom_encode/harness/evals.py axiom_encode.rulespec_citation_paths._preserve_dotted_leaf_filename",
        "src/axiom_encode/harness/evals.py axiom_encode.rulespec_citation_paths._preserve_state_statute_dotted_leaf",
        "src/axiom_encode/harness/evals.py axiom_encode.rulespec_citation_paths._resolve_eval_output_path",
        "src/axiom_encode/harness/evals.py axiom_encode.rulespec_citation_paths._source_identifier_to_relative_rulespec_path",
        "src/axiom_encode/harness/evals.py axiom_encode.signing_broker.SigningBroker",
        "src/axiom_encode/harness/evals.py axiom_encode.statute.CitationParts",
        "src/axiom_encode/harness/evals.py axiom_encode.statute.citation_to_citation_path",
        "src/axiom_encode/harness/evals.py axiom_encode.statute.citation_to_relative_rulespec_path",
        "src/axiom_encode/harness/evals.py axiom_encode.statute.normalize_rulespec_path_segment",
        "src/axiom_encode/harness/evals.py axiom_encode.statute.parse_usc_citation",
        "src/axiom_encode/harness/source_completeness.py axiom_encode.harness.reviewed_alternative_lists.ReviewedAlternativeList",
        "src/axiom_encode/harness/source_completeness.py axiom_encode.harness.reviewed_alternative_lists.reviewed_alternative_lists_for",
        "src/axiom_encode/harness/source_completeness.py axiom_encode.statute.CitationParts",
        "src/axiom_encode/harness/source_completeness.py axiom_encode.statute.normalize_rulespec_path_segment",
        "src/axiom_encode/harness/source_completeness.py axiom_encode.statute.parse_usc_citation",
        "src/axiom_encode/harness/validator_pipeline.py axiom_encode.engine_binding.ENGINE_PIN_FIELD",
        "src/axiom_encode/harness/validator_pipeline.py axiom_encode.engine_binding.EnginePin",
        "src/axiom_encode/harness/validator_pipeline.py axiom_encode.engine_binding.load_declared_engine_pin",
        "src/axiom_encode/harness/validator_pipeline.py axiom_encode.engine_binding.require_engine_ref_sha",
        "src/axiom_encode/harness/validator_pipeline.py axiom_encode.engine_binding.resolve_pinned_engine_binary",
        "src/axiom_encode/harness/validator_pipeline.py axiom_encode.harness.eval_evidence.scrub_attestation_signing_keys",
        "src/axiom_encode/harness/validator_pipeline.py axiom_encode.signing_broker.supervisor_codex_home",
        "src/axiom_encode/harness/validator_pipeline.py axiom_encode.statute.citation_to_citation_path",
        "src/axiom_encode/harness/validator_pipeline.py axiom_encode.statute.normalize_rulespec_path_segment",
        "src/axiom_encode/harness/validator_pipeline.py axiom_encode.statute.parse_usc_citation",
        "src/axiom_encode/judges/regeneration.py axiom_encode.cli._load_verified_applied_encoding_manifest_payload",
        "src/axiom_encode/judges/regeneration.py axiom_encode.statute.citation_to_relative_rulespec_path",
        "src/axiom_encode/oracles/snapscreener.py axiom_encode.harness.eval_evidence.scrub_attestation_signing_keys",
        "src/axiom_encode/producer_review_guidance.py axiom_encode.prepare_signed_backfill.split_atomic_source_input",
        "src/axiom_encode/program_engine.py axiom_encode.cli.<module>",
        "src/axiom_encode/program_engine.py axiom_encode.cli._TRUSTED_RUNTIME_ENV",
        "src/axiom_encode/program_engine.py axiom_encode.cli._load_trusted_runtime_attestation",
        "src/axiom_encode/repair_companion.py axiom_encode.cli._applied_encoding_manifest_signature_issue",
        "src/axiom_encode/repair_companion.py axiom_encode.cli._applied_encoding_manifest_verifier",
        "src/axiom_encode/repair_companion.py axiom_encode.cli._load_verified_applied_encoding_manifest_payload",
        "src/axiom_encode/repair_companion.py axiom_encode.prepare_signed_backfill.citation_rulespec_path",
        "src/axiom_encode/retired_apply.py axiom_encode.signing_broker.scrub_private_signing_environment",
        "src/axiom_encode/retired_source_metadata_workflow.py axiom_encode.cli._rulespec_migration_git_environment",
        "src/axiom_encode/retired_source_metadata_workflow.py axiom_encode.cli.retired_source_metadata_change_set",
        "src/axiom_encode/reviewed_replacement.py axiom_encode.signing_broker.scrub_private_signing_environment",
        "src/axiom_encode/reviewed_replacement_admission.py axiom_encode.reviewed_pr_admission.AdmissionError",
        "src/axiom_encode/reviewed_replacement_admission.py axiom_encode.reviewed_pr_admission.INDEX_PATH",
        "src/axiom_encode/reviewed_replacement_admission.py axiom_encode.reviewed_pr_admission._leaf_entries",
        "src/axiom_encode/reviewed_replacement_admission.py axiom_encode.reviewed_pr_admission._object",
        "src/axiom_encode/reviewed_replacement_admission.py axiom_encode.reviewed_pr_admission._pages",
        "src/axiom_encode/reviewed_replacement_admission.py axiom_encode.reviewed_pr_admission._pr_identity",
        "src/axiom_encode/reviewed_replacement_admission.py axiom_encode.reviewed_pr_admission._require_immutable_delta",
        "src/axiom_encode/reviewed_replacement_admission.py axiom_encode.reviewed_pr_admission.github_json",
        "src/axiom_encode/reviewed_replacement_admission.py axiom_encode.reviewed_pr_admission.require_candidate_source_pin",
        "src/axiom_encode/run_log_export.py axiom_encode.cli._load_verified_applied_encoding_manifest_payload",
        "src/axiom_encode/source_verification_binding.py axiom_encode.reviewed_pr_admission.<module>",
        "src/axiom_encode/source_verification_binding.py axiom_encode.reviewed_pr_admission.AdmissionError",
        "src/axiom_encode/source_verification_binding.py axiom_encode.reviewed_pr_admission.plain_scalar_is_string",
        "src/axiom_encode/source_verification_binding.py axiom_encode.reviewed_pr_admission.read_candidate_source_pin",
        "src/axiom_encode/supabase_sync.py axiom_encode.cli._load_verified_applied_encoding_manifest_payload",
        "src/axiom_encode/toolchain.py axiom_encode.signing_broker.<module>",
        "src/axiom_encode/toolchain.py axiom_encode.signing_broker.SigningBrokerError",
        "src/axiom_encode/toolchain.py axiom_encode.signing_broker._active_broker",
        "src/axiom_encode/toolchain.py axiom_encode.signing_broker._trusted_subprocess_base_environment",
        "src/axiom_encode/toolchain.py axiom_encode.signing_broker.get_signing_broker",
    }
)

# Every use of a trusted name in an unprotected module, as "<file> <name>".
ALLOWED_TRUSTED_NAME_USES = frozenset(
    {
        "src/axiom_encode/ci_parity.py /opt/axiom-verification",
        "src/axiom_encode/ci_parity.py AXIOM_ENCODE_APPLY_SIGNING_PUBLIC_KEY",
        "src/axiom_encode/ci_parity.py AXIOM_ENCODE_EVAL_SIGNING_PUBLIC_KEY",
        "src/axiom_encode/codex_cli.py AXIOM_ENCODE_TRUSTED_RUNTIME",
        "src/axiom_encode/corpus_release.py AXIOM_CORPUS_RELEASE_PUBLIC_KEY",
        "src/axiom_encode/harness/backends.py AXIOM_ENCODE_TRUSTED_RUNTIME",
        "src/axiom_encode/infra_checks.py AXIOM_SIGNING_HEAD_ONLY",
        "src/axiom_encode/toolchain.py AXIOM_ENCODE_TRUSTED_RUNTIME",
    }
)


# --------------------------------------------------------------------------
# Repository reading


def _rules(root: Path):
    text = (root / ".github" / "CODEOWNERS").read_text(encoding="utf-8")
    rules, problems = _codeowners.parse(text)
    assert problems == [], problems
    return rules


def is_protected(rules, path: str) -> bool:
    return _codeowners.owners_of(rules, path) == _codeowners.CODE_OWNERS


def _package_files(root: Path) -> list[str]:
    base = root / PACKAGE_DIR
    return sorted(
        path.relative_to(root).as_posix()
        for path in base.rglob("*.py")
        if "__pycache__" not in path.parts
    )


def _parse(root: Path, path: str) -> ast.Module:
    return _parse_text((root / path).read_text(encoding="utf-8"), path)


@functools.lru_cache(maxsize=4096)
def _parse_text(text: str, path: str) -> ast.Module:
    # Cached by content: the checks only read trees, and the mutation copies
    # share every file but one with the repository.
    return ast.parse(text, filename=path)


def _module_of(path: str) -> str:
    parts = Path(path).with_suffix("").parts
    assert parts[0] == "src", path
    parts = parts[1:]
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _file_of(root: Path, module: str) -> str | None:
    base = Path("src", *module.split("."))
    for candidate in (base.with_suffix(".py"), base / "__init__.py"):
        if (root / candidate).is_file():
            return candidate.as_posix()
    return None


def _resolve_from(path: str, node: ast.ImportFrom) -> str:
    """The absolute module an ``ImportFrom`` in ``path`` names."""

    if node.level == 0:
        return node.module or ""
    package = _module_of(path)
    if not path.endswith("__init__.py"):
        package = package.rpartition(".")[0]
    for _ in range(node.level - 1):
        package = package.rpartition(".")[0]
    return f"{package}.{node.module}" if node.module else package


def _imports(root: Path, path: str, tree: ast.AST) -> Iterator[tuple[str, str, str]]:
    """Yield (bound name, module, attribute or "") for every import in ``tree``.

    ``from m import x as y`` yields (y, m, x) when ``m.x`` is not a module, and
    (y, m.x, "") when it is one. ``import a.b as c`` yields (c, a.b, "").
    """

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            module = _resolve_from(path, node)
            for alias in node.names:
                bound = alias.asname or alias.name
                submodule = f"{module}.{alias.name}"
                if _file_of(root, submodule) is not None:
                    yield bound, submodule, ""
                else:
                    yield bound, module, alias.name
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    yield alias.asname, alias.name, ""
                else:
                    yield alias.name.split(".")[0], alias.name, ""


def _protected_modules(root: Path, rules) -> dict[str, str]:
    return {
        _module_of(path): path
        for path in _package_files(root)
        if is_protected(rules, path)
    }


# --------------------------------------------------------------------------
# 1 and 2: registrations and handlers


def _add_parser_names(tree: ast.AST) -> Iterator[tuple[str, ast.Call]]:
    """Yield every constant name or alias passed to an ``add_parser`` call."""

    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_parser"
        ):
            if node.args and isinstance(node.args[0], ast.Constant):
                yield str(node.args[0].value), node
            for keyword in node.keywords:
                if keyword.arg == "aliases" and isinstance(
                    keyword.value, (ast.List, ast.Tuple, ast.Set)
                ):
                    for element in keyword.value.elts:
                        if isinstance(element, ast.Constant):
                            yield str(element.value), node


def _top_level_registrations(tree: ast.AST, parameter: str) -> list[str]:
    """Names added through ``<parameter>.add_parser`` in one function."""

    names = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_parser"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == parameter
        ):
            if node.args and isinstance(node.args[0], ast.Constant):
                names.append(str(node.args[0].value))
            else:
                names.append("<non-constant name>")
            for keyword in node.keywords:
                if keyword.arg == "aliases":
                    names.append("<alias>")
    return names


def _function(tree: ast.Module, name: str) -> ast.FunctionDef | None:
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    return None


def _bindings(root: Path, path: str, scopes: list[ast.AST]) -> dict:
    """Map each name bound by an import in ``scopes`` to (module, attribute)."""

    bound = {}
    for scope in scopes:
        for name, module, attribute in _imports(root, path, scope):
            bound[name] = (module, attribute)
    return bound


def _resolve_callable(root, path, tree, bindings, func) -> tuple[str, str] | None:
    """Return (file, function name) for a called name, or None if unknown."""

    if isinstance(func, ast.Name):
        if _function(tree, func.id) is not None:
            return path, func.id
        if func.id in bindings:
            module, attribute = bindings[func.id]
            target = _file_of(root, module)
            if target is not None and attribute:
                return target, attribute
        return None
    if (
        isinstance(func, ast.Attribute)
        and isinstance(func.value, ast.Name)
        and func.value.id in bindings
    ):
        module, attribute = bindings[func.value.id]
        target = _file_of(root, f"{module}.{attribute}" if attribute else module)
        if target is not None:
            return target, func.attr
    return None


def _registrar_names(root, target: str, function: str, depth: int = 0) -> list[str]:
    tree = _parse(root, target)
    node = _function(tree, function)
    if node is None or not node.args.args:
        return ["<unreadable registrar>"]
    parameter = node.args.args[0].arg
    names = _top_level_registrations(node, parameter)
    if depth < 2:
        bindings = _bindings(root, target, [tree, node])
        for call in ast.walk(node):
            if (
                isinstance(call, ast.Call)
                and any(
                    isinstance(arg, ast.Name) and arg.id == parameter
                    for arg in call.args
                )
                and not (
                    isinstance(call.func, ast.Attribute)
                    and call.func.attr == "add_parser"
                )
            ):
                resolved = _resolve_callable(root, target, tree, bindings, call.func)
                if resolved is None:
                    names.append("<unresolved registrar>")
                else:
                    names.extend(_registrar_names(root, *resolved, depth + 1))
    return names


def registrations(root: Path) -> dict[str, list[str]]:
    """Map each top-level subcommand to the files that register it."""

    tree = _parse(root, CLI_FILE)
    main = _function(tree, "main")
    assert main is not None
    bindings = _bindings(root, CLI_FILE, [tree, main])
    found: dict[str, list[str]] = {}
    for name in _top_level_registrations(main, "subparsers"):
        found.setdefault(name, []).append(CLI_FILE)
    for call in ast.walk(main):
        if (
            isinstance(call, ast.Call)
            and any(
                isinstance(arg, ast.Name) and arg.id == "subparsers"
                for arg in call.args
            )
            and not (
                isinstance(call.func, ast.Attribute) and call.func.attr == "add_parser"
            )
        ):
            resolved = _resolve_callable(root, CLI_FILE, tree, bindings, call.func)
            if resolved is None:
                found.setdefault("<unresolved registrar>", []).append(CLI_FILE)
                continue
            for name in _registrar_names(root, *resolved):
                found.setdefault(name, []).append(resolved[0])
    # Subcommands that entrypoint.main dispatches before cli.main parses
    # anything; entrypoint (protected) is where they are selected.
    for name in _entrypoint_branches(root):
        found.setdefault(name, [ENTRYPOINT_FILE])
    return found


def _command_tests(test: ast.expr) -> tuple[list[str], ast.expr | None]:
    """Return the command names an ``if`` test selects, and a set expression."""

    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        for value in test.values:
            names, expression = _command_tests(value)
            if names or expression is not None:
                return names, expression
        return [], None
    if not isinstance(test, ast.Compare) or len(test.ops) != 1:
        return [], None
    left, op, right = test.left, test.ops[0], test.comparators[0]
    selector = (isinstance(left, ast.Attribute) and left.attr == "command") or (
        isinstance(left, ast.Subscript)
        and isinstance(left.value, ast.Name)
        and left.value.id == "argv"
    )
    if not selector:
        return [], None
    if isinstance(op, ast.Eq) and isinstance(right, ast.Constant):
        return [str(right.value)], None
    if isinstance(op, ast.In):
        if isinstance(right, (ast.Set, ast.List, ast.Tuple)):
            return [
                str(e.value) for e in right.elts if isinstance(e, ast.Constant)
            ], None
        return [], right
    return [], None


def _branches(tree: ast.AST) -> Iterator[tuple[ast.If, list[str], ast.expr | None]]:
    for node in ast.walk(tree):
        if isinstance(node, ast.If):
            names, expression = _command_tests(node.test)
            if names or expression is not None:
                yield node, names, expression


def _called(root, path, tree, scopes, body) -> list[tuple[str, str]]:
    """Return (file, function) for every resolvable call in ``body``."""

    bindings = _bindings(root, path, [*scopes, *body])
    calls = []
    for statement in body:
        for node in ast.walk(statement):
            if isinstance(node, ast.Call):
                resolved = _resolve_callable(root, path, tree, bindings, node.func)
                if resolved is not None:
                    calls.append(resolved)
    return calls


def _frozenset_literal(root: Path, path: str, name: str) -> list[str]:
    for node in _parse(root, path).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        ):
            return [
                str(n.value)
                for n in ast.walk(node.value)
                if isinstance(n, ast.Constant) and isinstance(n.value, str)
            ]
    return []


def handlers(root: Path) -> dict[str, list[tuple[str, str]]]:
    """Map each subcommand that ``cli.main`` dispatches to its handlers."""

    tree = _parse(root, CLI_FILE)
    main = _function(tree, "main")
    assert main is not None
    found: dict[str, list[tuple[str, str]]] = {}
    bindings = _bindings(root, CLI_FILE, [tree, main])
    for branch, names, expression in _branches(main):
        calls = _called(root, CLI_FILE, tree, [tree, main], branch.body)
        if expression is not None:
            # ``args.command in <module>.COMMANDS``: the set lives in a module.
            if (
                isinstance(expression, ast.Attribute)
                and isinstance(expression.value, ast.Name)
                and expression.value.id in bindings
            ):
                module, attribute = bindings[expression.value.id]
                target = _file_of(
                    root, f"{module}.{attribute}" if attribute else module
                )
                if target is not None:
                    names = _frozenset_literal(root, target, expression.attr)
            if not names:
                found.setdefault("<unreadable command set>", []).append((CLI_FILE, "?"))
        for name in names:
            found.setdefault(name, []).extend(calls)
    return found


def _entrypoint_branches(root: Path) -> dict[str, list[tuple[str, str]]]:
    tree = _parse(root, ENTRYPOINT_FILE)
    main = _function(tree, "main")
    assert main is not None
    found: dict[str, list[tuple[str, str]]] = {}
    for branch, names, expression in _branches(main):
        calls = _called(root, ENTRYPOINT_FILE, tree, [tree, main], branch.body)
        if expression is not None:
            found.setdefault("<unreadable command set>", []).append(
                (ENTRYPOINT_FILE, "?")
            )
        for name in names:
            found.setdefault(name, []).extend(calls)
    return found


_DISPATCH_PLUMBING = frozenset({"exit", "print_help", "error"})
# Calls in a signing-lane dispatch branch that reach an unprotected file and
# are not the handler, as "<command> <file> <function>". Positive list.
SIGNING_BRANCH_UNPROTECTED_CALLS = frozenset(
    {
        # Compares two argument paths before cmd_validation_waivers runs.
        "validation-waivers src/axiom_encode/validation_waiver_shadow.py "
        "same_output_path",
    }
)


def command_problems(root: Path) -> list[str]:
    rules = _rules(root)
    problems = []
    registered = registrations(root)
    handled = handlers(root)
    for name, calls in _entrypoint_branches(root).items():
        handled.setdefault(name, []).extend(calls)
    for name in sorted(registered):
        if name.startswith("<"):
            problems.append(f"{name} in {sorted(set(registered[name]))}")
            continue
        files = registered[name]
        if len(files) != 1:
            problems.append(f"{name!r} is registered {len(files)} times: {files}")
        if name in ENCODER_COMMANDS:
            continue
        for file in files:
            if not is_protected(rules, file):
                problems.append(f"signing-lane {name!r} is registered in {file}")
        calls = [
            (file, function)
            for file, function in handled.get(name, [])
            if function not in _DISPATCH_PLUMBING
        ]
        if not calls:
            problems.append(f"signing-lane {name!r} has no readable handler")
        for file, function in calls:
            if not is_protected(rules, file) and (
                f"{name} {file} {function}" not in SIGNING_BRANCH_UNPROTECTED_CALLS
            ):
                problems.append(
                    f"signing-lane {name!r} is handled by {function} in {file}"
                )
    for name in sorted(set(handled) - set(registered)):
        problems.append(f"{name!r} is dispatched but not registered")
    return problems


def shadow_problems(root: Path) -> list[str]:
    rules = _rules(root)
    signing = set(registrations(root)) - ENCODER_COMMANDS
    problems = []
    for path in _package_files(root):
        if is_protected(rules, path):
            continue
        for name, node in _add_parser_names(_parse(root, path)):
            if name in signing:
                problems.append(
                    f"{path}:{node.lineno} registers the signing-lane name {name!r}"
                )
    return problems


# --------------------------------------------------------------------------
# 3: imports from protected modules


def protected_imports(root: Path) -> tuple[set[tuple[str, str, str]], list[str]]:
    """Return what unprotected modules take from protected ones, and writes."""

    rules = _rules(root)
    protected = _protected_modules(root, rules)
    used: set[tuple[str, str, str]] = set()
    writes: list[str] = []
    for path in _package_files(root):
        if is_protected(rules, path):
            continue
        tree = _parse(root, path)
        aliases: dict[str, str] = {}
        for bound, module, attribute in _imports(root, path, tree):
            if module in protected:
                if attribute:
                    used.add((path, module, attribute))
                else:
                    # Importing the module object is itself a use to list.
                    used.add((path, module, "<module>"))
                    aliases[bound] = module
        if not aliases:
            continue
        attribute_bases = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                if node.value.id in aliases:
                    attribute_bases.add(id(node.value))
                    used.add((path, aliases[node.value.id], node.attr))
                    if isinstance(node.ctx, (ast.Store, ast.Del)):
                        writes.append(
                            f"{path}:{node.lineno} assigns "
                            f"{aliases[node.value.id]}.{node.attr}"
                        )
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in {"setattr", "delattr", "getattr", "vars"}
                and node.args
                and isinstance(node.args[0], ast.Name)
                and node.args[0].id in aliases
            ):
                attribute_bases.add(id(node.args[0]))
                module = aliases[node.args[0].id]
                if (
                    node.func.id == "getattr"
                    and len(node.args) >= 2
                    and isinstance(node.args[1], ast.Constant)
                    and isinstance(node.args[1].value, str)
                ):
                    # A read of one named attribute, like ``module.name``.
                    used.add((path, module, node.args[1].value))
                else:
                    writes.append(
                        f"{path}:{node.lineno} calls {node.func.id} on {module}"
                    )
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Name)
                and node.id in aliases
                and isinstance(node.ctx, ast.Load)
                and id(node) not in attribute_bases
            ):
                used.add((path, aliases[node.id], "*"))
    return used, writes


def import_problems(root: Path) -> list[str]:
    used, writes = protected_imports(root)
    problems = list(writes)
    for path, module, name in sorted(used):
        if f"{path} {module}.{name}" not in ALLOWED_PROTECTED_IMPORTS:
            problems.append(f"{path} uses {module}.{name}, which is not allow-listed")
    return problems


# --------------------------------------------------------------------------
# 4: entrypoint order and the package __init__


def _is_call_to(statement: ast.stmt, name: str) -> bool:
    return (
        isinstance(statement, ast.Expr)
        and isinstance(statement.value, ast.Call)
        and isinstance(statement.value.func, ast.Name)
        and statement.value.func.id == name
        and not statement.value.args
        and not statement.value.keywords
    )


def entrypoint_problems(root: Path) -> list[str]:
    rules = _rules(root)
    problems = []
    tree = _parse(root, ENTRYPOINT_FILE)
    allowed_module_level = {"__future__", "sys"}
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            modules = (
                [alias.name for alias in node.names]
                if isinstance(node, ast.Import)
                else [_resolve_from(ENTRYPOINT_FILE, node)]
            )
            for module in modules:
                if module not in allowed_module_level:
                    problems.append(f"entrypoint imports {module} at module level")
        elif isinstance(node, (ast.FunctionDef, ast.If)) or (
            isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
        ):
            continue
        else:
            problems.append(f"entrypoint runs {ast.unparse(node)[:60]!r} at import")
    main = _function(tree, "main")
    if main is None:
        return [*problems, "entrypoint has no main()"]
    body = [
        statement
        for statement in main.body
        if not (
            isinstance(statement, ast.Expr)
            and isinstance(statement.value, ast.Constant)
        )
    ]
    head = body[:3]
    expected_import = (
        len(head) == 3
        and isinstance(head[0], ast.ImportFrom)
        and _resolve_from(ENTRYPOINT_FILE, head[0]) == f"{PACKAGE}.signing_broker"
        and {alias.name for alias in head[0].names}
        == {
            "attach_signing_broker_from_environment",
            "reject_direct_private_signing_environment",
        }
        and all(alias.asname is None for alias in head[0].names)
    )
    if not (
        expected_import
        and _is_call_to(head[1], "reject_direct_private_signing_environment")
        and _is_call_to(head[2], "attach_signing_broker_from_environment")
    ):
        problems.append(
            "entrypoint.main must first import from signing_broker, then reject a "
            "private signing environment, then attach the broker"
        )
    if not is_protected(rules, "src/axiom_encode/signing_broker.py"):
        problems.append("signing_broker.py is not protected")
    for name, calls in _entrypoint_branches(root).items():
        if name in ENCODER_COMMANDS:
            continue
        for file, function in calls:
            if not is_protected(rules, file):
                problems.append(
                    f"entrypoint dispatches signing-lane {name!r} to {function} in {file}"
                )
    init = _parse(root, INIT_FILE)
    for node in init.body:
        if isinstance(node, ast.ImportFrom):
            module = _resolve_from(INIT_FILE, node)
            targets = [
                f"{module}.{alias.name}"
                if _file_of(root, f"{module}.{alias.name}")
                else module
                for alias in node.names
            ]
        elif isinstance(node, ast.Import):
            targets = [alias.name for alias in node.names]
        elif (
            isinstance(node, ast.Assign)
            and all(
                isinstance(t, ast.Name) and t.id in {"__version__", "__all__"}
                for t in node.targets
            )
            and isinstance(node.value, (ast.Constant, ast.List))
        ):
            continue
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue
        else:
            problems.append(f"__init__ runs {ast.unparse(node)[:60]!r} at import")
            continue
        for target in targets:
            if target not in ALLOWED_INIT_IMPORTS:
                problems.append(f"__init__ imports {target}, not allow-listed")
    return problems


# --------------------------------------------------------------------------
# 5: trusted environment names and paths


def trusted_names(root: Path) -> set[str]:
    names = set()
    for path in TRUSTED_NAME_SOURCES:
        for node in ast.walk(_parse(root, path)):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if re.fullmatch(r"AXIOM_[A-Z0-9_]+", node.value):
                    names.add(node.value)
    return names | set(TRUSTED_PATH_TOKENS)


def trusted_name_uses(root: Path) -> set[tuple[str, str]]:
    rules = _rules(root)
    names = trusted_names(root)
    uses = set()
    for path in _package_files(root):
        if is_protected(rules, path):
            continue
        for node in ast.walk(_parse(root, path)):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                for name in names:
                    if name in node.value:
                        uses.add((path, name))
    return uses


def trusted_name_problems(root: Path) -> list[str]:
    problems = []
    missing = EXPECTED_TRUSTED_ENVIRONMENT - trusted_names(root)
    if missing:
        problems.append(f"the protected sources no longer name {sorted(missing)}")
    for path, name in sorted(trusted_name_uses(root)):
        if f"{path} {name}" in ALLOWED_TRUSTED_NAME_USES:
            continue
        problems.append(f"{path} names {name!r}, which is not allow-listed")
    return problems


# --------------------------------------------------------------------------
# 6: workflows

_INVOCATION = re.compile(
    r"(?:/opt/axiom-verification/axiom-encode|-m[ \t]+axiom_encode\.entrypoint"
    r"|(?:^|[;&|(]|\buv[ \t]+run|\$\()[ \t]*axiom-encode)"
    r"(?:[ \t]*\\?[ \t]*\n[ \t]*)?[ \t]+([a-z][a-z0-9-]*)",
    re.MULTILINE,
)
_MODULE_RUN = re.compile(r"-m[ \t]+(axiom_encode(?:\.[a-z_0-9]+)+)")
_SCRIPT_RUN = re.compile(r"(?<![\w/.-])(?:axiom-encode/)?(scripts/[A-Za-z0-9_]+\.py)\b")
_ENVIRONMENT_KEY = re.compile(r"^[ \t]+environment:", re.MULTILINE)


def _without_comment_lines(text: str) -> str:
    """Drop whole-line YAML and shell comments; prose there runs nothing."""

    return "\n".join(
        "" if line.lstrip().startswith("#") else line for line in text.split("\n")
    )


def key_bearing_workflows(root: Path) -> list[str]:
    return sorted(
        path.relative_to(root).as_posix()
        for path in (root / ".github" / "workflows").glob("*.y*ml")
        if _ENVIRONMENT_KEY.search(path.read_text(encoding="utf-8"))
    )


def workflow_invocations(text: str) -> list[str]:
    return [match.group(1) for match in _INVOCATION.finditer(text)]


def workflow_problems(root: Path) -> list[str]:
    rules = _rules(root)
    registered = set(registrations(root))
    problems = []
    keyed = key_bearing_workflows(root)
    if ".github/workflows/targeted-signed-reencode.yml" not in keyed:
        problems.append("the signing workflow is not found as key-bearing")
    gates = sorted(
        path.relative_to(root).as_posix() for path in root.glob(GATE_WORKFLOW_GLOB)
    )
    if not gates:
        problems.append("no pinned org gate workflow found")
    for path in [*keyed, *gates]:
        text = _without_comment_lines((root / path).read_text(encoding="utf-8"))
        for name in workflow_invocations(text):
            if name not in registered:
                problems.append(f"{path} invokes unknown subcommand {name!r}")
            elif name in ENCODER_COMMANDS:
                problems.append(f"{path} invokes the encoder subcommand {name!r}")
        if path in gates:
            continue
        for module in sorted(set(_MODULE_RUN.findall(text))):
            target = _file_of(root, module)
            if module in WORKFLOW_UNPROTECTED_RUNS:
                continue
            if target is None or not is_protected(rules, target):
                problems.append(f"{path} runs module {module}, which is not protected")
        for script in sorted(set(_SCRIPT_RUN.findall(text))):
            if script not in WORKFLOW_UNPROTECTED_RUNS and not is_protected(
                rules, script
            ):
                problems.append(f"{path} runs {script}, which is not protected")
    return problems


# --------------------------------------------------------------------------
# Tests on the real repository


def test_every_signing_lane_command_is_registered_and_handled_in_protected_code():
    assert command_problems(ROOT) == []
    registered = registrations(ROOT)
    # The reading found the real surface, not an empty one.
    for name in ("encode", "guard-generated", "promote-reviewed-candidate", "log"):
        assert name in registered, name
    assert not ENCODER_COMMANDS - set(registered)


def test_no_unprotected_module_registers_a_signing_lane_name():
    assert shadow_problems(ROOT) == []


def test_unprotected_modules_use_only_allow_listed_protected_names():
    assert import_problems(ROOT) == []


def test_entrypoint_rejects_and_attaches_before_anything_else():
    assert entrypoint_problems(ROOT) == []


def test_unprotected_modules_name_trusted_variables_only_where_allow_listed():
    assert trusted_name_problems(ROOT) == []


def test_key_bearing_and_gate_workflows_reach_only_protected_code():
    assert workflow_problems(ROOT) == []
    assert ".github/workflows/targeted-signed-reencode.yml" in key_bearing_workflows(
        ROOT
    )


def test_the_ast_reading_matches_the_parser_that_runs(monkeypatch):
    """Build the real parser and compare who registered each subcommand."""

    from axiom_encode import cli

    seen: dict[str, list[str]] = {}
    original = argparse._SubParsersAction.add_parser
    top: list[argparse._SubParsersAction] = []

    def add_parser(self, name, **kwargs):
        if not top:
            top.append(self)
        if self is top[0]:
            caller = inspect.stack()[1].filename
            relative = Path(caller).resolve().relative_to(ROOT.resolve()).as_posix()
            seen.setdefault(name, []).append(relative)
        return original(self, name, **kwargs)

    class Built(Exception):
        pass

    def parse_args(self, *args, **kwargs):
        raise Built

    monkeypatch.setattr(argparse._SubParsersAction, "add_parser", add_parser)
    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", parse_args)
    monkeypatch.setattr(sys, "argv", ["axiom-encode"])
    with pytest.raises(Built):
        cli.main()
    expected = {
        name: [file for file in files if file != ENTRYPOINT_FILE]
        for name, files in registrations(ROOT).items()
    }
    expected = {name: files for name, files in expected.items() if files}
    assert seen == expected
    rules = _rules(ROOT)
    for name, files in seen.items():
        if name not in ENCODER_COMMANDS:
            assert all(is_protected(rules, file) for file in files), name


def test_encoder_cli_default_db_matches_cli():
    from axiom_encode import cli, encoder_cli

    assert encoder_cli.DEFAULT_DB == cli.DEFAULT_DB


def test_the_boundary_files_are_protected():
    rules = _rules(ROOT)
    for path in (
        "tests/test_cli_signing_boundary.py",
        "tests/test_codeowners.py",
        CLI_FILE,
        ENTRYPOINT_FILE,
        "src/axiom_encode/signing_cli.py",
    ):
        assert is_protected(rules, path), path
    assert not is_protected(rules, "src/axiom_encode/encoder_cli.py")


# --------------------------------------------------------------------------
# Mutation tests: plant each violation in a copy


@pytest.fixture(scope="module")
def pristine(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("pristine")
    shutil.copytree(
        ROOT / "src" / PACKAGE,
        root / "src" / PACKAGE,
        ignore=lambda directory, names: [
            name
            for name in names
            if name == "__pycache__"
            or (
                not name.endswith((".py", ".yml"))
                and not (Path(directory) / name).is_dir()
            )
        ],
    )
    shutil.copytree(ROOT / ".github", root / ".github")
    shutil.copytree(ROOT / "scripts", root / "scripts")
    return root


@pytest.fixture
def copy(pristine, tmp_path) -> Path:
    root = tmp_path / "repo"
    shutil.copytree(pristine, root)
    return root


def _append(root: Path, path: str, text: str) -> None:
    with (root / path).open("a", encoding="utf-8") as stream:
        stream.write("\n" + text + "\n")


def _replace(root: Path, path: str, old: str, new: str, count: int = 1) -> None:
    target = root / path
    text = target.read_text(encoding="utf-8")
    assert old in text, (path, old)
    target.write_text(text.replace(old, new, count), encoding="utf-8")


ENCODER_CLI = "src/axiom_encode/encoder_cli.py"


def test_the_pristine_copy_passes(pristine):
    assert command_problems(pristine) == []
    assert shadow_problems(pristine) == []
    assert import_problems(pristine) == []
    assert entrypoint_problems(pristine) == []
    assert trusted_name_problems(pristine) == []
    assert workflow_problems(pristine) == []


@pytest.mark.parametrize(
    "planted",
    [
        "from .cli import _apply_generated_encoding_result\n",
        "from axiom_encode.signing_broker import get_signing_broker\n",
        "def _x():\n    from . import cli\n\n    return cli._promote_reviewed_candidate\n",
        "def _x():\n    from . import cli as c\n\n    return c\n",
        "import axiom_encode.reviewed_pr_admission as admission\n",
    ],
    ids=["from-cli", "from-broker", "attribute", "module-escapes", "import-as"],
)
def test_an_unlisted_protected_import_fails(copy, planted):
    _append(copy, ENCODER_CLI, planted)
    assert import_problems(copy) != []


@pytest.mark.parametrize(
    "planted",
    [
        "def _x():\n    from . import cli\n\n    cli.cmd_encode = print\n",
        "def _x():\n    from . import cli\n\n    setattr(cli, 'cmd_encode', print)\n",
        "def _x():\n    from . import cli\n\n    del cli.cmd_encode\n",
        "def _x(n):\n    from . import cli\n\n    return getattr(cli, n)\n",
    ],
    ids=["assign", "setattr", "delete", "computed-getattr"],
)
def test_writing_to_a_protected_module_fails(copy, planted):
    _append(copy, ENCODER_CLI, planted)
    assert import_problems(copy) != []


@pytest.mark.parametrize(
    "planted",
    [
        'subparsers.add_parser("guard-generated", help="x")',
        'subparsers.add_parser("logs", aliases=["encode"])',
    ],
    ids=["name", "alias"],
)
def test_registering_a_signing_lane_name_in_unprotected_code_fails(copy, planted):
    _replace(
        copy,
        ENCODER_CLI,
        "def register_log_parser(subparsers) -> None:\n",
        "def register_log_parser(subparsers) -> None:\n    " + planted + "\n",
    )
    assert shadow_problems(copy) != []
    assert command_problems(copy) != []


def test_a_new_unlisted_command_in_unprotected_code_fails(copy):
    _replace(
        copy,
        ENCODER_CLI,
        "def register_log_parser(subparsers) -> None:\n",
        "def register_log_parser(subparsers) -> None:\n"
        '    subparsers.add_parser("sign-anything")\n',
    )
    assert command_problems(copy) != []


def test_a_signing_lane_handler_in_unprotected_code_fails(copy):
    _replace(
        copy,
        CLI_FILE,
        "        cmd_guard_generated(args)\n",
        "        cmd_log(args)\n",
    )
    assert command_problems(copy) != []


def test_a_signing_lane_handler_file_losing_protection_fails(copy):
    _replace(
        copy,
        ".github/CODEOWNERS",
        "/src/axiom_encode/reviewed_repair_patch.py @PavelMakarchuk @MaxGhenis\n",
        "",
    )
    assert command_problems(copy) != []


def test_cli_losing_protection_fails(copy):
    _replace(
        copy,
        ".github/CODEOWNERS",
        "/src/axiom_encode/cli.py @PavelMakarchuk @MaxGhenis\n",
        "",
    )
    assert command_problems(copy) != []


def test_unprotected_code_before_the_broker_attaches_fails(copy):
    _replace(
        copy,
        ENTRYPOINT_FILE,
        "    from axiom_encode.signing_broker import (\n",
        "    from axiom_encode.encode_timing import line_buffer_stdout\n\n"
        "    line_buffer_stdout()\n"
        "    from axiom_encode.signing_broker import (\n",
    )
    assert entrypoint_problems(copy) != []


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("import sys\n", "import sys\n\nimport axiom_encode.encoder_cli\n"),
        (
            "    reject_direct_private_signing_environment()\n"
            "    attach_signing_broker_from_environment()\n",
            "    attach_signing_broker_from_environment()\n"
            "    reject_direct_private_signing_environment()\n",
        ),
        (
            '    if argv and argv[0] == "corpus-fetch":\n',
            '    if argv and argv[0] == "encode":\n'
            "        from axiom_encode.encoder_cli import cmd_log\n\n"
            "        return cmd_log(argv)\n"
            '    if argv and argv[0] == "corpus-fetch":\n',
        ),
    ],
    ids=["module-import", "order", "signing-dispatch-to-unprotected"],
)
def test_entrypoint_mutations_fail(copy, old, new):
    _replace(copy, ENTRYPOINT_FILE, old, new)
    assert entrypoint_problems(copy) != [] or command_problems(copy) != []


def test_a_new_package_init_import_fails(copy):
    _replace(
        copy,
        INIT_FILE,
        "from .constants import (",
        "from . import encoder_cli as _encoder_cli  # noqa: F401\nfrom .constants import (",
    )
    assert entrypoint_problems(copy) != []


@pytest.mark.parametrize(
    "planted",
    [
        'X = "AXIOM_ENCODE_SIGNING_BROKER_FD"\n',
        'X = f"{1}AXIOM_ENCODE_APPLY_SIGNING_PRIVATE_KEY"\n',
        'X = "/opt/axiom-verification/python"\n',
    ],
    ids=["broker-fd", "private-key-in-f-string", "verification-root"],
)
def test_naming_a_trusted_variable_in_unprotected_code_fails(copy, planted):
    _append(copy, ENCODER_CLI, planted)
    assert trusted_name_problems(copy) != []


@pytest.mark.parametrize(
    "planted",
    [
        "/opt/axiom-verification/axiom-encode log --db x",
        "/opt/axiom-verification/axiom-encode \\\n              sessions",
        "python -m axiom_encode.encoder_cli",
        "python axiom-encode/scripts/check_locked_builds.py",
        "/opt/axiom-verification/axiom-encode no-such-command",
    ],
    ids=["encoder-command", "continued-line", "module", "script", "unknown"],
)
def test_a_signing_workflow_reaching_unprotected_code_fails(copy, planted):
    _replace(
        copy,
        ".github/workflows/targeted-signed-reencode.yml",
        "jobs:\n",
        "jobs:\n  planted: |\n    " + planted.replace("\n", "\n    ") + "\n",
    )
    assert workflow_problems(copy) != []


def test_the_gate_copy_invoking_an_encoder_command_fails(copy):
    gate = sorted(copy.glob(GATE_WORKFLOW_GLOB))[0]
    gate.write_text(
        gate.read_text(encoding="utf-8")
        + "\n        planted: /opt/axiom-verification/axiom-encode inventory\n",
        encoding="utf-8",
    )
    assert workflow_problems(copy) != []


def test_removing_the_environment_key_does_not_hide_the_signing_workflow(copy):
    path = copy / ".github/workflows/targeted-signed-reencode.yml"
    text = path.read_text(encoding="utf-8")
    path.write_text(_ENVIRONMENT_KEY.sub("    no-environment:", text), encoding="utf-8")
    assert workflow_problems(copy) != []


if __name__ == "__main__":  # pragma: no cover - prints the allow-lists to review
    used, _writes = protected_imports(ROOT)
    print("ALLOWED_PROTECTED_IMPORTS = frozenset(\n    {")
    for path, module, name in sorted(used):
        print(f'        "{path} {module}.{name}",')
    print("    }\n)")
    print("ALLOWED_TRUSTED_NAME_USES = frozenset(\n    {")
    for path, name in sorted(trusted_name_uses(ROOT)):
        print(f'        "{path} {name}",')
    print("    }\n)")
