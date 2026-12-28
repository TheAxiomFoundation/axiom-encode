"""Two locks on changed rule files, beside ``axiom-encode guard-generated``.

1. **Place.** A changed or new YAML file that holds rules has to stand under
   ``legislation``, ``policies``, ``regulations`` or ``statutes``, where the guard
   looks. Another folder name would otherwise lead around it.
2. **Record.** A changed or new file in these folders needs a signed record that
   names its path and its sha256, and the record has to be one that the guard takes:
   from a run of the encoder, a reviewed repair, a migration, or a pin refresh. A
   record that says ``manual_exception`` doesn't count.

What a valid record is stands elsewhere, once: ``program_assemble`` says which files a
record lists and whether its signature counts, and the guard's own functions say what
a record goes back to. The corpus release, the waivers, the encoder's version
and the replay of a migration stay with the guard.

Files that a change leaves alone are never looked at.
"""

from __future__ import annotations

import hashlib
import json
from base64 import b64encode
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import yaml
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    PublicFormat,
    load_pem_public_key,
)

from axiom_encode import cli, program_assemble
from axiom_encode import reviewed_replacement_pin_cascade as cascade
from axiom_encode import reviewed_replacement_receipt as receipts
from axiom_encode.constants import RULESPEC_ATOMIC_MODULE_ROOTS
from axiom_encode.program_check.change import REGULAR, Change, CheckError, Commit
from axiom_encode.program_check.programs import (
    CHAPTER_RULES,
    is_program_path,
    is_yaml,
    load_yaml,
)

RECORDS = ".axiom/encoding-manifests"
FROM_THE_ENCODER = (
    cascade.OWNER_GENERATED,
    cascade.OWNER_PIN_REFRESH_OF_GENERATED,
)
#: ``(path, sha256)`` -> the signed records that name this file with this content.
Signed = Mapping[tuple[str, str], list[str]]
ROOTS = tuple(sorted(RULESPEC_ATOMIC_MODULE_ROOTS))
FOLDERS = f"{', '.join(ROOTS[:-1])} or {ROOTS[-1]}"


def problems(change: Change, public_key: str | None) -> list[str]:
    return [*misplaced(change), *unsigned(change, public_key)]


def _guarded(path: str) -> bool:
    """Whether the encoder's guard looks at this path."""
    return cli._is_protected_rulespec_yaml_path(Path(path), roots=ROOTS)


def stands_at_the_root(main: Commit) -> bool:
    """``policies/x.yaml`` instead of ``us/policies/x.yaml``, in the whole repository.

    Main decides this, not the change, and one file in a folder for a jurisdiction is
    enough to say no. So a pull request can't switch the check off with it.
    """
    guarded = [path for path in main.entries if _guarded(path)]
    return bool(guarded) and all(path.split("/")[0] in ROOTS for path in guarded)


def _present(change: Change) -> list[str]:
    return [path for path in change.changed if path in change.after.entries]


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
    change.after.fetch(paths)
    for path in paths:
        try:
            found = holds_rules(load_yaml(change.after.read(path) or b""))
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
        for path in change.after.mentioning(digests, RECORDS)
        if path.endswith(".json") and change.after.entries[path].mode == REGULAR
    ]


def _sha256(commit: Commit, path: str) -> str:
    return hashlib.sha256(commit.read(path) or b"").hexdigest()


def _payload(change: Change, record: str) -> dict[str, Any]:
    try:
        payload = json.loads(change.after.read(record) or b"")
    except (ValueError, RecursionError) as error:
        raise CheckError(f"the record {record} does not parse: {error}") from None
    if not isinstance(payload, dict):
        raise CheckError(f"{record} is no record of signed files")
    return payload


def unsigned(change: Change, public_key: str | None) -> list[str]:
    paths = [path for path in _present(change) if _guarded(path)]
    if not paths:
        return []
    verifier = _verifier(public_key)
    change.after.fetch(paths)
    wanted = {path: _sha256(change.after, path) for path in paths}
    signed: dict[tuple[str, str], list[str]] = {}
    weak: dict[tuple[str, str], str] = {}
    for record in _records(change, list(wanted.values())):
        payload = _payload(change, record)
        # Any signed record counts here, also one that names no run of the encoder:
        # ``_not_taken`` asks the guard about it.
        why = program_assemble._signature_issue(payload, verifier)
        for path, digests in program_assemble._claims(payload, wanted).items():
            if wanted[path] not in digests:
                continue
            if why is None:
                signed.setdefault((path, wanted[path]), []).append(record)
            else:
                weak.setdefault((path, wanted[path]), f"{record} ({why})")
    found = []
    for path, digest in wanted.items():
        records = signed.get((path, digest), [])
        reasons = [_not_taken(change, path, r, signed) for r in records]
        if None in reasons:
            continue
        if reasons:
            reason = reasons[0]
        elif (path, digest) in weak:
            reason = f"no signed record; {weak[path, digest]}"
        else:
            reason = "no signed record names it with this content"
        if path.startswith(f"{CHAPTER_RULES}/"):
            reason += (
                "; the tariff generator writes this file, and nobody signs that yet"
            )
        elif not reasons:
            reason += (
                ". The encoder writes this file and signs its record: "
                "axiom-encode encode CITATION --apply"
            )
        found.append(f"{path}: {reason}")
    return found


def _not_taken(change: Change, path: str, record: str, signed: Signed) -> str | None:
    """Why the guard wouldn't take this signed record; None if it would."""
    payload = json.loads(change.after.read(record) or b"")
    if cli._applied_manifest_counts_as_generated(payload):
        return None
    tool = payload.get("tool")
    if tool == cli.APPLIED_ENCODING_PIN_REFRESH_TOOL:
        refresh = payload.get(cli._PIN_REFRESH_FIELD_NAME)
        prior = refresh.get("prior_owner_class") if isinstance(refresh, dict) else None
        if not cli._pin_refresh_owner_satisfies_provenance(
            {"pin_refresh_prior": prior}
        ):
            return f"{record} renews pins, but doesn't say who made the file"
        if prior in FROM_THE_ENCODER:
            return None
        if why := _not_the_pins_alone(change, path, record, payload, signed):
            return (
                "the encoder didn't make this file, so only its import pins may "
                f"change, and only with the replacement of a file that it pins: {why}"
            )
        return None
    if tool == cli.RETIRED_SOURCE_METADATA_TOOL:
        if _brings_its_receipt(change, payload.get("retired_source_metadata")):
            return None
        return (
            f"{record} migrates metadata of a file that the encoder didn't make, and "
            "that counts only in the change that brings the migration's receipt"
        )
    return f"{record} is signed, but names nothing that the encoder made"


def _not_the_pins_alone(
    change: Change, path: str, record: str, payload: dict[str, Any], signed: Signed
) -> str | None:
    """Why a pin refresh isn't main's file with new pins from this very replacement.

    The encoder's functions prove it: main's bytes with the recorded pins replaced are
    the bytes of the change, and the signed record of the replacement lists this file
    with the same pins.
    """
    issues = cascade.pin_refresh_issues(
        payload,
        manifest_label=record,
        manifest_path=record,
        read_head=lambda name: (change.after.read(name), []),
        # Main itself, whatever commit the record names.
        read_recorded_base=lambda _commit, name: (change.before.read(name), []),
    )
    if issues:
        return issues[0]
    refresh = payload[cli._PIN_REFRESH_FIELD_NAME]
    if path != refresh["pinner_path"]:
        return f"{record} renews pins in {refresh['pinner_path']} only"
    replaced, receipt = refresh["replacement_path"], refresh["replacement_receipt_path"]
    if receipt not in signed.get((replaced, _sha256(change.after, replaced)), ()):
        return f"this change brings no signed replacement of {replaced}"
    for pin in refresh["rewrites"]:
        target = pin["target_path"]
        now = [f"sha256:{_sha256(c, target)}" for c in (change.before, change.after)]
        if now != [pin["old_hash"], pin["new_hash"]]:
            return f"the pin in line {pin['line']} isn't the one of {target}"
    replacement = json.loads(change.after.read(receipt) or b"")
    issues = receipts.binding_issues(
        replacement, manifest_label=receipt, manifest_path=receipt
    ) or cascade.pin_refresh_receipt_issues(
        refresh,
        manifest_label=record,
        read_receipt_binding=lambda _path: replacement[receipts.BINDING_FIELD],
    )
    return issues[0] if issues else None


def _brings_its_receipt(change: Change, binding: Any) -> bool:
    """Whether this change is the migration, not a later one that points to it."""
    path = binding.get("receipt_path") if isinstance(binding, dict) else None
    if not isinstance(path, str) or path in change.before.entries:
        return False
    if Path(path).parent != Path(cli.RETIRED_SOURCE_METADATA_RECEIPT_DIR):
        return False
    receipt = change.after.read(path)
    if receipt is None:
        return False
    return hashlib.sha256(receipt).hexdigest() == binding.get("receipt_sha256")
