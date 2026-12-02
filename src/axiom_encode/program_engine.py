"""The program engine of the signing runtime.

rulespec-us pins two engines in ``.axiom/workflow-toolchain.toml``:
``axiom_rules_engine_ref`` validates modules, and
``axiom_artifact_rules_engine_ref`` compiles the composed programs that the
repository publishes and the API serves. The validation engine cannot compile
every published program (see ``docs/reviewed-replacement-cross-jurisdiction.md``,
"Engines"), so a check that must validate what is served needs the program
engine as well.

The signing workflow can build and bind that engine and the provisioner
installs it root-owned beside the runtime and records it in the runtime
attestation (member ``program_rules_engine``). This module reads it back.

NOTHING CALLS THIS MODULE YET. It changes no existing lane.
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
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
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
    through ``cli._load_trusted_runtime_attestation``). The member must name
    exactly ``expected_commit``, the fixed install path beside the runtime
    prefix, and the sha256 of the bytes that are there now. The binary must
    not be writable by group or others.
    """

    import json

    from . import cli

    if _SHA1.fullmatch(str(expected_commit)) is None:
        raise ProgramEngineError("expected program engine commit is not a full SHA")
    if os.environ.get(cli._TRUSTED_RUNTIME_ENV) != "1":
        raise ProgramEngineError("the program engine requires the trusted runtime")
    runtime = cli._load_trusted_runtime_attestation()
    raw, _status = _read_regular(
        Path(runtime["path"]), max_bytes=1024 * 1024, label="runtime attestation"
    )
    try:
        attestation = json.loads(raw.decode("utf-8"))
    except (UnicodeError, ValueError) as exc:
        raise ProgramEngineError(f"runtime attestation is not JSON: {exc}") from exc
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
    # The attestation lives in <destination>/python; the engine beside it.
    expected_path = Path(sys.base_prefix).parent / DIRECTORY / BINARY
    if member["path"] != str(expected_path):
        raise ProgramEngineError(
            "the attested program engine is not at its fixed install path"
        )
    engine, status = _read_regular(
        expected_path, max_bytes=_MAX_ENGINE_BYTES, label="program engine"
    )
    if status.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
        raise ProgramEngineError("the program engine is writable by group or others")
    if hashlib.sha256(engine).hexdigest() != member["sha256"]:
        raise ProgramEngineError("the program engine differs from its attested digest")
    return expected_path
