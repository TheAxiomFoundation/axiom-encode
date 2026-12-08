"""The program engine of the signing runtime.

rulespec-us pins two engines in ``.axiom/workflow-toolchain.toml``:
``axiom_rules_engine_ref`` validates modules, and
``axiom_artifact_rules_engine_ref`` compiles the composed programs that the
repository publishes and the API serves. The validation engine cannot compile
every published program (see ``docs/reviewed-replacement-cross-jurisdiction.md``,
"Engines"), so a check that must validate what is served needs the program
engine as well.

The signing workflow can build and bind that engine and the provisioner
installs it root-owned inside the runtime prefix (the tree the signing
supervisor validates) and records it in the runtime attestation (member
``program_rules_engine``). This module reads it back.

No module of the package imports this one yet. The signing workflow calls
``trusted_program_rules_engine`` once after provisioning, in the lanes that
declare the pin, to check that the runtime it built attests the engine.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
import sys
import tomllib
from pathlib import Path
from typing import Final

from . import runtime_attestation

TOOLCHAIN_FILE: Final = Path(".axiom/workflow-toolchain.toml")
TOOLCHAIN_TABLE: Final = "workflow_toolchain"
PROGRAM_ENGINE_PIN_KEY: Final = "axiom_artifact_rules_engine_ref"
ATTESTATION_MEMBER: Final = "program_rules_engine"
DIRECTORY: Final = "program-rules-engine"
BINARY: Final = "axiom-rules-engine"
_MEMBER_KEYS: Final = frozenset({"commit", "sha256", "path"})
_MAX_TOOLCHAIN_BYTES: Final = 64 * 1024
_MAX_ENGINE_BYTES: Final = 512 * 1024 * 1024
_SHA1 = re.compile(r"[0-9a-f]{40}")
_SHA256 = re.compile(r"[0-9a-f]{64}")


class ProgramEngineError(ValueError):
    """The program engine is not declared, not provisioned or not intact."""


def _read_regular(
    path: Path, *, max_bytes: int, label: str
) -> tuple[bytes, os.stat_result]:
    """Bytes of one regular file, bounded, without blocking or following a link."""
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise ProgramEngineError(f"cannot open {label} {path}: {exc}") from exc
    status = os.fstat(descriptor)
    if not stat.S_ISREG(status.st_mode):
        os.close(descriptor)
        raise ProgramEngineError(f"{label} {path} is not a regular file")
    with os.fdopen(descriptor, "rb") as stream:
        raw = stream.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise ProgramEngineError(f"{label} {path} exceeds its byte bound")
    return raw, status


def _require_protected(path: Path, owner: int) -> None:
    """The supervisor's rules for one entry, rechecked on the returned path.

    The runtime prefix and everything in it are validated by the signing
    supervisor before the encoder starts (``validateTrustedTree``). This
    rechecks the two entries below the prefix that the reader returns, so a
    layout that the supervisor did not see (a run outside it) still refuses:
    no symlink, the prefix's owner, no group or other write, no setuid,
    setgid or sticky bit.
    """
    status = os.lstat(path)
    if stat.S_ISLNK(status.st_mode):
        raise ProgramEngineError(f"{path} is a symlink")
    if status.st_uid != owner:
        raise ProgramEngineError(f"{path} is not owned by the runtime's owner")
    if status.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
        raise ProgramEngineError(f"{path} is writable by group or others")
    if status.st_mode & (stat.S_ISUID | stat.S_ISGID | stat.S_ISVTX):
        raise ProgramEngineError(f"{path} carries a setuid, setgid or sticky bit")


def declared_program_engine_ref(rulespec_checkout: Path) -> str:
    """The RuleSpec pin of the program engine, or refuse.

    Read from ``.axiom/workflow-toolchain.toml`` of the checkout, the file
    that ``program-artifacts.yml`` reads. A missing file, table or key, or a
    value that is not a full lowercase commit, refuses: there is no default.
    """

    raw, _status = _read_regular(
        Path(rulespec_checkout) / TOOLCHAIN_FILE,
        max_bytes=_MAX_TOOLCHAIN_BYTES,
        label="workflow toolchain",
    )
    try:
        data = tomllib.loads(raw.decode("utf-8"))
    except (UnicodeError, tomllib.TOMLDecodeError) as exc:
        raise ProgramEngineError(f"workflow toolchain is not TOML: {exc}") from exc
    table = data.get(TOOLCHAIN_TABLE)
    value = table.get(PROGRAM_ENGINE_PIN_KEY) if isinstance(table, dict) else None
    if not isinstance(value, str) or _SHA1.fullmatch(value) is None:
        raise ProgramEngineError(
            f"workflow toolchain declares no full {PROGRAM_ENGINE_PIN_KEY}"
        )
    return value


def trusted_program_rules_engine(expected_commit: str) -> Path:
    """The attested program engine binary at ``expected_commit``, or refuse.

    Requires the trusted runtime (the attestation the provisioner wrote, read
    once through ``runtime_attestation.load_trusted_runtime_attestation_document``,
    the single bounded reader of that file). The member must name
    exactly ``expected_commit``, the fixed install path beside the runtime
    prefix, and the sha256 of the bytes that are there now. The binary must
    not be writable by group or others.
    """

    if _SHA1.fullmatch(str(expected_commit)) is None:
        raise ProgramEngineError("expected program engine commit is not a full SHA")
    if os.environ.get(runtime_attestation.TRUSTED_RUNTIME_ENV) != "1":
        raise ProgramEngineError("the program engine requires the trusted runtime")
    # The one bounded reader: the identity is validated and the member parsed
    # from the same single read of one descriptor; nothing reopens the file.
    try:
        _identity, attestation = (
            runtime_attestation.load_trusted_runtime_attestation_document()
        )
    except RuntimeError as exc:
        raise ProgramEngineError(f"runtime attestation refused: {exc}") from exc
    member = (
        attestation.get(ATTESTATION_MEMBER) if isinstance(attestation, dict) else None
    )
    if not isinstance(member, dict) or set(member) != _MEMBER_KEYS:
        raise ProgramEngineError("the runtime attestation records no program engine")
    if member["commit"] != expected_commit:
        raise ProgramEngineError(
            f"the attested program engine is {member['commit']!r}, not the "
            f"RuleSpec pin {expected_commit}"
        )
    if (
        not isinstance(member["sha256"], str)
        or _SHA256.fullmatch(member["sha256"]) is None
    ):
        raise ProgramEngineError("the attested program engine digest is malformed")
    # Inside the runtime prefix, the tree the supervisor validates.
    prefix = Path(sys.base_prefix)
    expected_path = prefix / DIRECTORY / BINARY
    if member["path"] != str(expected_path):
        raise ProgramEngineError(
            "the attested program engine is not at its fixed install path"
        )
    try:
        owner = os.lstat(prefix).st_uid
        _require_protected(expected_path.parent, owner)
        _require_protected(expected_path, owner)
    except OSError as exc:
        raise ProgramEngineError(f"cannot inspect the program engine: {exc}") from exc
    engine, _status = _read_regular(
        expected_path, max_bytes=_MAX_ENGINE_BYTES, label="program engine"
    )
    if hashlib.sha256(engine).hexdigest() != member["sha256"]:
        raise ProgramEngineError("the program engine differs from its attested digest")
    # A path, not a copy or a descriptor: the engine and its directory are
    # owned by the runtime's owner (root in production) and not writable by
    # anyone else, so the unprivileged encoder that execs it cannot change it
    # between this check and the exec; a private copy would be writable by
    # that same process.
    return expected_path
