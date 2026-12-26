"""Two locks on changed rule files, beside ``axiom-encode guard-generated``.

1. **Place.** A changed or new YAML file that holds rules has to stand under
   ``legislation``, ``policies``, ``regulations`` or ``statutes``, where the guard
   looks. Another folder name would otherwise lead around it.
2. **Record.** A changed or new file in these folders needs a signed record that
   names its path and its sha256 and goes back to a run of the encoder. A record
   that says ``manual_exception``, or one that only renews such a record, doesn't
   count.

What a valid record is stands elsewhere, once: ``program_assemble.signing_evidence``
reads the records and verifies their signatures, and the guard's own
``_applied_manifest_counts_as_generated`` says whether one goes back to a run. The
corpus release, the waivers and the encoder's version stay with the guard.

Files that a change leaves alone are never looked at.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
from base64 import b64encode
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import yaml
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    PublicFormat,
    load_pem_public_key,
)

from axiom_encode import cli, program_assemble
from axiom_encode.constants import RULESPEC_ATOMIC_MODULE_ROOTS
from axiom_encode.program_check.change import REGULAR, Change, CheckError
from axiom_encode.program_check.programs import is_program_path, is_yaml, load_yaml

RECORDS = ".axiom/encoding-manifests"
ROOTS = tuple(sorted(RULESPEC_ATOMIC_MODULE_ROOTS))
FOLDERS = f"{', '.join(ROOTS[:-1])} or {ROOTS[-1]}"


def problems(change: Change, public_key: str | None) -> list[str]:
    return [*misplaced(change), *unsigned(change, public_key)]


def _guarded(path: str) -> bool:
    """Whether the encoder's guard looks at this path."""
    return cli._is_protected_rulespec_yaml_path(Path(path), roots=ROOTS)


def _present(change: Change) -> list[str]:
    return [path for path in change.changed if path in change.head.entries]


# --- place ------------------------------------------------------------------


def holds_rules(document: Any) -> bool:
    if not isinstance(document, dict):
        return False
    rules = document.get("rules")
    return str(document.get("format")).startswith("rulespec/") or (
        isinstance(rules, list) and any(isinstance(rule, dict) for rule in rules)
    )


def misplaced(change: Change) -> Iterator[str]:
    paths = [
        path
        for path in _present(change)
        if is_yaml(path) and not _guarded(path) and not is_program_path(path)
    ]
    change.head.fetch(paths)
    for path in paths:
        try:
            found = holds_rules(load_yaml(change.head.read(path) or b""))
        except yaml.YAMLError:
            yield f"{path}: not readable as YAML, so it can't be told whether it holds rules"
            continue
        if found:
            yield f"{path}: holds rules, but isn't a .yaml file under {FOLDERS}"


# --- record -----------------------------------------------------------------


def _verifier(public_key: str | None) -> Any:
    """The encoder's trust root, from raw base64 or PEM."""
    text = (public_key or "").strip().replace("\\n", "\n")
    if not text:
        raise CheckError("no public key is set, so no signed record can be verified")
    try:
        if text.startswith("-----BEGIN PUBLIC KEY-----"):
            key = load_pem_public_key(text.encode())
            text = b64encode(key.public_bytes(Encoding.Raw, PublicFormat.Raw)).decode()
        return program_assemble._apply_verifier(text)
    except ValueError as error:
        raise CheckError(f"the public key isn't readable: {error}") from None


def _records(change: Change, digests: list[str]) -> list[str]:
    """The records that mention one of these sha256."""
    return [
        path
        for path in change.head.mentioning(digests, RECORDS)
        if path.endswith(".json") and change.head.entries[path].mode == REGULAR
    ]


def unsigned(change: Change, public_key: str | None) -> list[str]:
    paths = [path for path in _present(change) if _guarded(path)]
    if not paths:
        return []
    verifier = _verifier(public_key)
    change.head.fetch(paths)
    wanted = {
        path: hashlib.sha256(change.head.read(path) or b"").hexdigest()
        for path in paths
    }
    records = _records(change, list(wanted.values()))
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name).resolve()
        for path in records:
            file = folder / path
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(change.head.read(path) or b"")
        evidence = program_assemble.signing_evidence(folder, wanted, verifier)
    if evidence.failures:
        raise CheckError("; ".join(evidence.failures))
    found = []
    for path, digest in wanted.items():
        signed = evidence.signed.get((path, digest), [])
        if any(_from_a_run(change, record) for record in signed):
            continue
        if signed:
            reason = f"{signed[0]} only renews a record that no run of the encoder made"
        elif weak := evidence.weak.get((path, digest)):
            reason = f"no signed record; {weak[0]}"
        else:
            reason = "no signed record names it with this content"
        found.append(f"{path}: {reason}")
    return found


def _from_a_run(change: Change, record: str) -> bool:
    payload = json.loads(change.head.read(record) or b"")
    return cli._applied_manifest_counts_as_generated(payload)
