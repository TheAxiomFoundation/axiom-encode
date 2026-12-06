"""Trusted-runtime attestation loading without importing ``axiom_encode.cli``.

This module is the single ``CODEOWNERS``-protected reader for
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
