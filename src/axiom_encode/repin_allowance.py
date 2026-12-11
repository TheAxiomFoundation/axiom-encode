"""Staged one-time allowances for manifest issues of a corpus re-pin.

A corpus re-pin can change the text of a unit that a landed module encodes.
Its signed manifest then fails the guard on the new release, and only a
reviewed replacement signed on that release can fix it. That replacement
cannot land before the re-pin, and the re-pin pull request admits only its
three configuration files. A staged allowance lets the re-pin land with
exactly those issues, once, and keeps them visible as a debt until the
replacement clears it.

The record lives in the protected base of the RuleSpec repository, in
``.axiom/repin-manifest-allowances.yaml``, and is added by its own pull
request before the re-pin (as pending waiver records are)::

    schema: axiom-encode/repin-manifest-allowances/v1
    allowances:
      - module: us/regulations/7-cfr/273/4.yaml
        manifest: .axiom/encoding-manifests/us/regulations/7-cfr/273/4.json
        from_release: {name: <release A>, content_sha256: <64 hex>}
        to_release: {name: <release B>, content_sha256: <64 hex>}
        issue_fingerprints: ["sha256:<64 hex>", ...]
        owner: "@<GitHub login>"
        reason: <why the replacement cannot land before the re-pin>
        expires: "YYYY-MM-DD"

Rules (each one is enforced here; the shared validator calls these commands):

* Paths are exact: no glob, prefix, ``..`` or absolute path, and the manifest
  is the module's own canonical manifest path.
* ``admit`` (manifest audit ratchet of a re-pin): an added guard issue is
  admitted only when the record is in the protected base, the pull request
  leaves the record file byte-identical, the change is exactly the three
  re-pin files, the base pins ``from_release`` and the head pins
  ``to_release`` (name and content digest), the record has not expired, the
  issue names the record's manifest, and its fingerprint is listed.
* Single use: after the re-pin merges, the base pins ``to_release``, so no
  later pull request can be admitted by the same record.
* ``check-change`` (every pull request and push that runs the guard):
  records are immutable; a new record must be staged (the head pins its
  ``from_release``) and expire within ``MAX_DAYS`` days; a spent record (the
  head pins ``to_release``) is an outstanding debt, reported as a warning,
  and may be removed only by a change that also changes its manifest (the
  reviewed replacement, which the guard then checks); an expired record, or
  one whose releases the head pins neither, fails the check.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import re
import sys
import tomllib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ALLOWANCE_PATH = ".axiom/repin-manifest-allowances.yaml"
SCHEMA = "axiom-encode/repin-manifest-allowances/v1"
REPIN_PATHS = frozenset(
    {
        ".axiom/workflow-toolchain.toml",
        ".axiom/toolchain.toml",
        "known-validation-gaps.yaml",
    }
)
MANIFEST_ROOT = ".axiom/encoding-manifests/"
MAX_DAYS = 30
MAX_BYTES = 256 * 1024
_FINGERPRINT_DOMAIN = b"axiom-encode/guard-issue-fingerprint/v1\n"
_RECORD_KEYS = frozenset(
    {
        "module",
        "manifest",
        "from_release",
        "to_release",
        "issue_fingerprints",
        "owner",
        "reason",
        "expires",
    }
)
_PATH_RE = re.compile(r"[a-z0-9][a-z0-9_.-]*(/[a-z0-9][a-z0-9_.-]*)*")
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_FINGERPRINT_RE = re.compile(r"sha256:[0-9a-f]{64}")
_OWNER_RE = re.compile(r"@[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_RELEASE_NAME_RE = re.compile(r"[a-z0-9][a-z0-9.-]{0,199}")


class AllowanceError(ValueError):
    """A record file that is not exactly the documented shape."""


def guard_issue_fingerprint(issue: str) -> str:
    """The fingerprint of one guard issue text (domain-separated sha256)."""

    if not isinstance(issue, str) or not issue:
        raise AllowanceError("a guard issue must be a non-empty string")
    return (
        "sha256:"
        + hashlib.sha256(_FINGERPRINT_DOMAIN + issue.encode("utf-8")).hexdigest()
    )


@dataclass(frozen=True)
class Release:
    name: str
    content_sha256: str


@dataclass(frozen=True)
class Allowance:
    module: str
    manifest: str
    from_release: Release
    to_release: Release
    issue_fingerprints: frozenset[str]
    owner: str
    reason: str
    expires: _dt.date

    @property
    def key(self) -> tuple[str, Release]:
        return (self.manifest, self.to_release)

    def names_issue(self, issue: str) -> bool:
        return issue.startswith(self.manifest + " ") and (
            guard_issue_fingerprint(issue) in self.issue_fingerprints
        )


class _UniqueLoader(yaml.SafeLoader):
    pass


def _unique_mapping(loader, node, deep=False):
    result: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        if key_node.tag == "tag:yaml.org,2002:merge":
            raise AllowanceError("YAML merge keys are not allowed")
        key = loader.construct_object(key_node, deep=deep)
        if not isinstance(key, str) or key in result:
            raise AllowanceError(f"duplicate or non-string key {key!r}")
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


_UniqueLoader.add_constructor("tag:yaml.org,2002:map", _unique_mapping)


def _exact_path(value: object, field: str, suffix: str) -> str:
    if (
        not isinstance(value, str)
        or not value.endswith(suffix)
        or _PATH_RE.fullmatch(value) is None
    ):
        raise AllowanceError(
            f"{field} must be an exact repository path ending in {suffix} "
            "(no glob, prefix, '..' or absolute path)"
        )
    return value


def _release(value: object, field: str) -> Release:
    if not isinstance(value, Mapping) or set(value) != {"name", "content_sha256"}:
        raise AllowanceError(f"{field} must have exactly name and content_sha256")
    name, sha = value["name"], value["content_sha256"]
    if not isinstance(name, str) or _RELEASE_NAME_RE.fullmatch(name) is None:
        raise AllowanceError(f"{field}.name is not a release name")
    if not isinstance(sha, str) or _SHA256_RE.fullmatch(sha) is None:
        raise AllowanceError(f"{field}.content_sha256 must be 64 lowercase hex")
    return Release(name, sha)


def _record(value: object) -> Allowance:
    if not isinstance(value, Mapping) or set(value) != _RECORD_KEYS:
        raise AllowanceError(
            "each allowance must have exactly: " + ", ".join(sorted(_RECORD_KEYS))
        )
    module = _exact_path(value["module"], "module", ".yaml")
    if module.endswith(".test.yaml") or module.startswith("."):
        raise AllowanceError("module must be a RuleSpec module path")
    manifest = value["manifest"]
    expected = MANIFEST_ROOT + module[: -len(".yaml")] + ".json"
    if manifest != expected:
        raise AllowanceError(f"manifest must be the module's own manifest {expected}")
    from_release = _release(value["from_release"], "from_release")
    to_release = _release(value["to_release"], "to_release")
    if from_release == to_release or (
        from_release.content_sha256 == to_release.content_sha256
    ):
        raise AllowanceError("from_release and to_release must differ")
    fingerprints = value["issue_fingerprints"]
    if (
        not isinstance(fingerprints, list)
        or not fingerprints
        or any(
            not isinstance(item, str) or _FINGERPRINT_RE.fullmatch(item) is None
            for item in fingerprints
        )
        or len(set(fingerprints)) != len(fingerprints)
    ):
        raise AllowanceError(
            "issue_fingerprints must be a non-empty list of distinct sha256 fingerprints"
        )
    owner = value["owner"]
    if not isinstance(owner, str) or _OWNER_RE.fullmatch(owner) is None:
        raise AllowanceError("owner must be one GitHub login, as @login")
    reason = value["reason"]
    if not isinstance(reason, str) or not reason.strip() or len(reason) > 1000:
        raise AllowanceError(
            "reason must be a non-empty string of at most 1000 characters"
        )
    expires = value["expires"]
    if not isinstance(expires, str) or _DATE_RE.fullmatch(expires) is None:
        raise AllowanceError('expires must be a quoted "YYYY-MM-DD" date')
    try:
        expiry = _dt.date.fromisoformat(expires)
    except ValueError as exc:
        raise AllowanceError(f"expires is not a date: {exc}") from exc
    return Allowance(
        module,
        manifest,
        from_release,
        to_release,
        frozenset(fingerprints),
        owner,
        reason,
        expiry,
    )


def parse_allowances(raw: bytes | None) -> tuple[Allowance, ...]:
    """Parse a record file strictly; ``None`` (no file) is no record."""

    if raw is None:
        return ()
    if len(raw) > MAX_BYTES:
        raise AllowanceError("the allowance file is too large")
    try:
        document = yaml.load(raw.decode("utf-8"), Loader=_UniqueLoader)
    except (UnicodeError, yaml.YAMLError) as exc:
        raise AllowanceError(f"the allowance file is not strict YAML: {exc}") from exc
    if not isinstance(document, Mapping) or set(document) != {"schema", "allowances"}:
        raise AllowanceError(
            "the allowance file must have exactly schema and allowances"
        )
    if document["schema"] != SCHEMA:
        raise AllowanceError(f"schema must be {SCHEMA}")
    if not isinstance(document["allowances"], list):
        raise AllowanceError("allowances must be a list")
    records = tuple(_record(item) for item in document["allowances"])
    keys = [record.key for record in records]
    manifests = [record.manifest for record in records]
    if len(set(keys)) != len(keys) or len(set(manifests)) != len(manifests):
        raise AllowanceError("one record per manifest")
    return records


def pinned_release(raw: bytes | None) -> Release | None:
    """The corpus release a ``.axiom/toolchain.toml`` pins, else None."""

    if raw is None:
        return None
    try:
        table = tomllib.loads(raw.decode("utf-8"))["toolchain"]
        name = table["axiom_corpus_release"]
        sha = table["axiom_corpus_release_content_sha256"]
    except (UnicodeError, tomllib.TOMLDecodeError, KeyError, TypeError):
        return None
    if not isinstance(name, str) or not isinstance(sha, str):
        return None
    return Release(name, sha)


@dataclass(frozen=True)
class Admission:
    admitted: tuple[str, ...]
    refused: tuple[str, ...]
    reasons: tuple[str, ...]


def admit(
    *,
    base_allowances: bytes | None,
    head_allowances: bytes | None,
    base_toolchain: bytes | None,
    head_toolchain: bytes | None,
    changed_files: Iterable[str],
    added_issues: Sequence[str],
    today: _dt.date,
) -> Admission:
    """Which added guard issues of one change a staged record admits."""

    added = tuple(added_issues)

    def none(reason: str) -> Admission:
        return Admission((), added, (reason,))

    if base_allowances is None:
        return none("the protected base holds no allowance record")
    if head_allowances != base_allowances:
        return none("the change modifies the allowance record file")
    try:
        records = parse_allowances(base_allowances)
    except AllowanceError as exc:
        return none(f"the protected base allowance file is invalid: {exc}")
    if set(changed_files) != REPIN_PATHS:
        return none("the change is not exactly the three corpus re-pin files")
    base_pin, head_pin = pinned_release(base_toolchain), pinned_release(head_toolchain)
    if base_pin is None or head_pin is None:
        return none("a toolchain does not name a corpus release")
    admitted: list[str] = []
    reasons: list[str] = []
    for record in records:
        if record.from_release != base_pin or record.to_release != head_pin:
            reasons.append(f"{record.manifest}: not the re-pin this record names")
            continue
        if today > record.expires:
            reasons.append(f"{record.manifest}: the record expired {record.expires}")
            continue
        admitted.extend(issue for issue in added if record.names_issue(issue))
    admitted_set = set(admitted)
    return Admission(
        tuple(sorted(admitted_set)),
        tuple(issue for issue in added if issue not in admitted_set),
        tuple(reasons),
    )


@dataclass(frozen=True)
class ChangeCheck:
    errors: tuple[str, ...]
    debts: tuple[str, ...]
    staged: tuple[str, ...]


def check_change(
    *,
    base_allowances: bytes | None,
    head_allowances: bytes | None,
    head_toolchain: bytes | None,
    changed_files: Iterable[str],
    today: _dt.date,
) -> ChangeCheck:
    """Lifecycle of the record file in one change, and the open debt."""

    errors: list[str] = []
    try:
        base = {record.key: record for record in parse_allowances(base_allowances)}
    except AllowanceError as exc:
        base = {}
        errors.append(f"the protected base allowance file is invalid: {exc}")
    try:
        head = {record.key: record for record in parse_allowances(head_allowances)}
    except AllowanceError as exc:
        return ChangeCheck((*errors, f"the allowance file is invalid: {exc}"), (), ())
    pin = pinned_release(head_toolchain)
    changed = set(changed_files)
    debts: list[str] = []
    staged: list[str] = []
    for key, record in base.items():
        if key in head:
            if head[key] != record:
                errors.append(f"{record.manifest}: an allowance record is immutable")
        elif pin == record.to_release and record.manifest not in changed:
            errors.append(
                f"{record.manifest}: a spent allowance is cleared only by the "
                "change that replaces its manifest"
            )
    for key, record in head.items():
        if key not in base:
            if pin != record.from_release:
                errors.append(
                    f"{record.manifest}: a new allowance must be staged while "
                    "the corpus pin is its from_release"
                )
            if not today <= record.expires <= today + _dt.timedelta(days=MAX_DAYS):
                errors.append(
                    f"{record.manifest}: a new allowance must expire within "
                    f"{MAX_DAYS} days"
                )
        if today > record.expires:
            errors.append(
                f"{record.manifest}: the re-pin allowance expired {record.expires}; "
                "land the reviewed replacement and remove the record"
            )
        elif pin == record.to_release:
            debts.append(
                f"{record.manifest}: outstanding re-pin debt until the reviewed "
                f"replacement lands (owner {record.owner}, expires {record.expires})"
            )
        elif pin == record.from_release:
            staged.append(
                f"{record.manifest}: staged for the re-pin to "
                f"{record.to_release.name} (expires {record.expires})"
            )
        else:
            errors.append(
                f"{record.manifest}: the corpus pin is neither of the record's "
                "releases; remove the record"
            )
    return ChangeCheck(tuple(errors), tuple(debts), tuple(staged))


def _read_optional(path: str | None) -> bytes | None:
    if path is None:
        return None
    file = Path(path)
    if file.is_symlink():
        raise AllowanceError(f"{path} is a symlink")
    if not file.exists():
        return None
    if not file.is_file() or file.stat().st_size > MAX_BYTES:
        raise AllowanceError(f"{path} is not a small regular file")
    return file.read_bytes()


def _today(value: str | None) -> _dt.date:
    if value is None:
        return _dt.datetime.now(_dt.UTC).date()
    return _dt.date.fromisoformat(value)


def _changed(path: str) -> list[str]:
    payload = json.loads(Path(path).read_bytes())
    if not isinstance(payload, list) or any(not isinstance(i, str) for i in payload):
        raise AllowanceError("changed files must be a JSON list of strings")
    return payload


def run_repin_allowance(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="axiom-encode repin-allowance",
        description="Staged one-time allowances for manifest issues of a corpus re-pin.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    fingerprint = sub.add_parser(
        "fingerprint", help="print the fingerprints of guard issues naming a manifest"
    )
    fingerprint.add_argument(
        "--guard-json", required=True, help="guard-generated --json of the head"
    )
    fingerprint.add_argument(
        "--base-guard-json", help="guard-generated --json of the base (new issues only)"
    )
    fingerprint.add_argument("--manifest", required=True)
    admission = sub.add_parser(
        "admit", help="added guard issues a staged record admits"
    )
    change = sub.add_parser(
        "check-change", help="record lifecycle and open debt of one change"
    )
    for item in (admission, change):
        item.add_argument(
            "--base-allowances", help="record file of the protected base (absent: none)"
        )
        item.add_argument(
            "--head-allowances", help="record file of the head (absent: none)"
        )
        item.add_argument("--head-toolchain", required=True)
        item.add_argument("--changed-files-json", required=True)
        item.add_argument("--today", help="UTC date (default: now)")
    admission.add_argument("--base-toolchain", required=True)
    admission.add_argument("--added-issues-json", required=True)
    args = parser.parse_args(list(argv))
    try:
        if args.command == "fingerprint":
            head = json.loads(Path(args.guard_json).read_bytes())["issues"]
            base = (
                set(json.loads(Path(args.base_guard_json).read_bytes())["issues"])
                if args.base_guard_json
                else set()
            )
            _exact_path(args.manifest.removeprefix(MANIFEST_ROOT), "manifest", ".json")
            issues = sorted(
                issue
                for issue in head
                if isinstance(issue, str)
                and issue.startswith(args.manifest + " ")
                and issue not in base
            )
            print(
                json.dumps(
                    [
                        {"fingerprint": guard_issue_fingerprint(i), "issue": i}
                        for i in issues
                    ],
                    indent=2,
                )
            )
            return 0
        today = _today(args.today)
        changed = _changed(args.changed_files_json)
        common = {
            "base_allowances": _read_optional(args.base_allowances),
            "head_allowances": _read_optional(args.head_allowances),
            "head_toolchain": _read_optional(args.head_toolchain),
            "changed_files": changed,
            "today": today,
        }
        if args.command == "admit":
            added = json.loads(Path(args.added_issues_json).read_bytes())
            if not isinstance(added, list) or any(
                not isinstance(i, str) for i in added
            ):
                raise AllowanceError("added issues must be a JSON list of strings")
            result = admit(
                base_toolchain=_read_optional(args.base_toolchain),
                added_issues=added,
                **common,
            )
            print(
                json.dumps(
                    {
                        "admitted": list(result.admitted),
                        "refused": list(result.refused),
                        "reasons": list(result.reasons),
                    },
                    indent=2,
                )
            )
            return 0
        result = check_change(**common)
        for line in result.staged:
            print(f"::notice::Re-pin allowance {line}")
        for line in result.debts:
            print(f"::warning::Re-pin allowance {line}")
        for line in result.errors:
            print(f"::error::Re-pin allowance {line}", file=sys.stderr)
        return 1 if result.errors else 0
    except (AllowanceError, OSError, ValueError, KeyError) as exc:
        print(f"repin-allowance: {exc}", file=sys.stderr)
        return 2
