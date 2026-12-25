"""Trusted-runtime attestation loading without importing ``axiom_encode.cli``.

This module is the shared ``CODEOWNERS``-protected reader for
``runtime-attestation.json`` written by ``provision_verification_supervisor.py``
inside the root-owned verification runtime prefix.
"""

from __future__ import annotations

import json
import os
import re
import stat
import sys
from pathlib import Path
from typing import Any

APPLIED_ENCODING_OFFICIAL_REPOSITORY = "github.com/TheAxiomFoundation/axiom-encode"
TRUSTED_RUNTIME_ENV = "AXIOM_ENCODE_TRUSTED_RUNTIME"
RUNTIME_ATTESTATION_FILENAME = "runtime-attestation.json"
RUNTIME_ATTESTATION_SCHEMA = "axiom-encode/trusted-runtime-attestation/v1"
_MAX_ATTESTATION_BYTES = 1024 * 1024

# Backwards-compatible aliases used by existing callers and tests.
_TRUSTED_RUNTIME_ENV = TRUSTED_RUNTIME_ENV
_RUNTIME_ATTESTATION_FILENAME = RUNTIME_ATTESTATION_FILENAME
_RUNTIME_ATTESTATION_SCHEMA = RUNTIME_ATTESTATION_SCHEMA


def runtime_attestation_path() -> Path:
    """Return the attestation path inside this interpreter's own prefix."""

    return Path(sys.base_prefix) / RUNTIME_ATTESTATION_FILENAME


_runtime_attestation_path = runtime_attestation_path


def _read_bounded_regular_text(path: Path, *, max_bytes: int) -> str:
    """Read one regular file without following a final symlink or blocking."""

    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags)
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode):
            raise OSError("not a regular file")
        with os.fdopen(descriptor, "rb") as stream:
            descriptor = -1
            raw = stream.read(max_bytes + 1)
    finally:
        if descriptor >= 0:
            os.close(descriptor)
    if len(raw) > max_bytes:
        raise OSError(f"exceeds maximum size of {max_bytes} bytes")
    return raw.decode("utf-8")


def read_bounded_attestation_json(path: Path) -> dict[str, Any]:
    """Read and parse one attestation JSON object from a bounded regular file."""

    target = Path(path)
    try:
        raw = _read_bounded_regular_text(target, max_bytes=_MAX_ATTESTATION_BYTES)
    except (OSError, UnicodeDecodeError) as exc:
        raise RuntimeError(
            "Cannot apply generated RuleSpec: the trusted-runtime marker is set "
            f"but the runtime attestation is unreadable at {target}: {exc}"
        ) from exc
    try:
        payload = json.loads(raw)
    except (json.JSONDecodeError, ValueError) as exc:
        raise RuntimeError(
            f"Cannot apply generated RuleSpec: the runtime attestation at {target} "
            f"is not valid JSON: {exc}"
        ) from exc
    if not isinstance(payload, dict):
        raise RuntimeError(
            f"Cannot apply generated RuleSpec: the runtime attestation at {target} "
            "is not a JSON object"
        )
    return payload


def load_trusted_runtime_attestation_document(
    path: Path | None = None,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Read and validate the attestation from one bounded regular descriptor.

    Returns ``(summary, payload)`` where ``summary`` is the validated
    ``axiom_encode`` identity record and ``payload`` is the full parsed JSON
    object from the exact same descriptor read.
    """

    target = runtime_attestation_path() if path is None else Path(path)
    payload = read_bounded_attestation_json(target)
    if payload.get("schema") != RUNTIME_ATTESTATION_SCHEMA:
        raise RuntimeError(
            "Cannot apply generated RuleSpec: the runtime attestation schema "
            f"{payload.get('schema')!r} is not {RUNTIME_ATTESTATION_SCHEMA!r}"
        )
    provisioned_at = payload.get("provisioned_at")
    if not isinstance(provisioned_at, str) or not provisioned_at:
        raise RuntimeError(
            "Cannot apply generated RuleSpec: the runtime attestation is missing "
            "a provisioned_at timestamp"
        )
    encoder = payload.get("axiom_encode")
    if not isinstance(encoder, dict):
        raise RuntimeError(
            "Cannot apply generated RuleSpec: the runtime attestation lacks an "
            "axiom_encode identity object"
        )
    origin_repository = encoder.get("origin_repository")
    commit = encoder.get("commit")
    version = encoder.get("version")
    package_tree_sha256 = encoder.get("package_tree_sha256")
    if origin_repository != APPLIED_ENCODING_OFFICIAL_REPOSITORY:
        raise RuntimeError(
            "Cannot apply generated RuleSpec: the runtime attestation origin "
            f"{origin_repository!r} is not {APPLIED_ENCODING_OFFICIAL_REPOSITORY!r}"
        )
    if not isinstance(commit, str) or re.fullmatch(r"[0-9a-f]{40}", commit) is None:
        raise RuntimeError(
            "Cannot apply generated RuleSpec: the runtime attestation commit "
            f"{commit!r} is not a full 40-hex Git SHA"
        )
    if not isinstance(version, str) or not version:
        raise RuntimeError(
            "Cannot apply generated RuleSpec: the runtime attestation is missing "
            "the attested encoder version"
        )
    if (
        not isinstance(package_tree_sha256, str)
        or re.fullmatch(r"[0-9a-f]{64}", package_tree_sha256) is None
    ):
        raise RuntimeError(
            "Cannot apply generated RuleSpec: the runtime attestation "
            "package_tree_sha256 is not a 64-hex digest"
        )
    summary = {
        "origin_repository": origin_repository,
        "commit": commit,
        "provisioned_at": provisioned_at,
        "version": version,
        "package_tree_sha256": package_tree_sha256,
        "path": str(target),
    }
    return summary, payload


def load_trusted_runtime_attestation(path: Path | None = None) -> dict[str, str]:
    """Read and validate the root-written runtime attestation, or fail closed.

    Every failure raises so a present marker can never silently degrade to a
    weaker identity. Unknown sibling members (reserved for encode#1158) are
    tolerated for forward compatibility.
    """

    summary, _payload = load_trusted_runtime_attestation_document(path=path)
    return summary


_load_trusted_runtime_attestation = load_trusted_runtime_attestation


# The reviewed replacement members (docs/reviewed-pr-promotion.md, "Reviewed
# replacement (inactive)"). The provisioner writes both only for a run that
# the replacement preflight admitted; every other attestation has neither.
REVIEWED_REPLACEMENT_ADMISSION_KEY = "reviewed_replacement_admission"
REVIEWED_REPLACEMENT_RUN_KEY = "reviewed_replacement_run"
# The hosted lane always writes the review binding (its dispatch requires a
# review record), so this reader requires all six members.
REVIEWED_REPLACEMENT_ADMISSION_MEMBERS = frozenset(
    {
        "workflow_commit",
        "selector",
        "record",
        "generator",
        "behavior_change_record",
        "replacement_review_binding",
    }
)
# Generator evidence digests that stand for no evidence. Equal to
# ``reviewed_replacement_run.PLACEHOLDER_EVIDENCE_SHA256`` (a test keeps them
# equal); repeated so that this protected reader imports no lane module.
_PLACEHOLDER_EVIDENCE_SHA256 = frozenset(
    {
        "0" * 64,
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    }
)
_REPLACEMENT_SELECTOR_FIELDS = frozenset(
    {"country", "pr", "head", "citation", "rulespec_path", "branch", "actor", "run_id"}
)


def reviewed_replacement_admission_problems(payload: dict[str, Any]) -> list[str]:
    """What is wrong with the replacement members of one attestation, or nothing.

    Shape only, and the agreement of the two members: the writer member holds
    exactly the six members the writer reads; its ``workflow_commit`` is the
    attestation's (or the encoder commit when the run names none); the run
    admission names the same workflow commit, selector and record. Neither
    member present is not a problem here: a caller that needs them uses
    ``load_reviewed_replacement_admission``.
    """

    member = payload.get(REVIEWED_REPLACEMENT_ADMISSION_KEY)
    run = payload.get(REVIEWED_REPLACEMENT_RUN_KEY)
    if member is None and run is None:
        return []
    if not isinstance(member, dict) or not isinstance(run, dict):
        return [
            "the attestation holds one reviewed replacement member without the other"
        ]
    problems: list[str] = []
    if set(member) != REVIEWED_REPLACEMENT_ADMISSION_MEMBERS:
        problems.append("the reviewed replacement admission members are not exact")
        return problems
    encoder = payload.get("axiom_encode")
    expected_commit = payload.get(
        "workflow_commit",
        encoder.get("commit") if isinstance(encoder, dict) else None,
    )
    commit = member["workflow_commit"]
    if (
        not isinstance(commit, str)
        or re.fullmatch(r"[0-9a-f]{40}", commit) is None
        or commit != expected_commit
    ):
        problems.append(
            "the reviewed replacement admission is for another workflow commit"
        )
    selector = member["selector"]
    if not isinstance(selector, dict) or set(selector) != _REPLACEMENT_SELECTOR_FIELDS:
        problems.append("the reviewed replacement selector fields are not exact")
    record = member["record"]
    if not isinstance(record, dict) or record.get("authorizes_signing") is not False:
        problems.append("the reviewed replacement record is not an admission record")
    generator = member["generator"]
    if (
        not isinstance(generator, dict)
        or set(generator) != {"identity", "evidence_sha256"}
        or not isinstance(generator["evidence_sha256"], str)
        or re.fullmatch(r"[0-9a-f]{64}", generator["evidence_sha256"]) is None
    ):
        problems.append("the reviewed replacement generator is malformed")
    elif generator["evidence_sha256"] in _PLACEHOLDER_EVIDENCE_SHA256:
        problems.append(
            "the reviewed replacement generator evidence is a placeholder digest"
        )
    behavior = member["behavior_change_record"]
    if behavior is not None and not isinstance(behavior, dict):
        problems.append("the reviewed replacement behaviour-change record is malformed")
    binding = member["replacement_review_binding"]
    if not isinstance(binding, dict) or binding.get("schema") != (
        "axiom-encode/replacement-review-binding/v1"
    ):
        problems.append("the reviewed replacement review binding is malformed")
    if (
        run.get("workflow_commit") != commit
        or run.get("selector") != selector
        or run.get("record") != record
    ):
        problems.append(
            "the reviewed replacement run admission differs from the writer member"
        )
    return problems


def load_reviewed_replacement_admission(
    path: Path | None = None,
) -> dict[str, Any]:
    """The writer member of a replacement run, read once and checked, or refuse."""

    _summary, payload = load_trusted_runtime_attestation_document(path=path)
    if REVIEWED_REPLACEMENT_ADMISSION_KEY not in payload:
        raise RuntimeError("the runtime attestation holds no reviewed replacement")
    problems = reviewed_replacement_admission_problems(payload)
    if problems:
        raise RuntimeError("; ".join(problems))
    return payload[REVIEWED_REPLACEMENT_ADMISSION_KEY]
