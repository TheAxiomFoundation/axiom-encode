"""Read-only admission checks for a reviewed same-path RuleSpec replacement.

INACTIVE. Nothing imports this module, and every public entry point refuses
while ``REVIEWED_REPLACEMENT_ENABLED`` is not exactly ``True``. It authorizes
no signing: the record it builds says so (``authorizes_signing: False``).

The reviewed-PR promotion lane (``reviewed_pr_admission``) admits only NEW
modules. This module checks the other case, a candidate pull request that
MODIFIES one primary that is already on ``main`` at the same path, and resolves
and classifies the predecessor's owner manifest on the base commit. It does
not verify any signature, write a receipt, validate dependents, or change a
guard reader or a workflow. See ``docs/local-reviewed-replacements.md``,
"Slice 1-2: replacement admission (inactive)".

All reads go through the same ``fetch`` abstraction (GitHub JSON for one API
path) as ``verify_reviewed_pr``, so the checks run unchanged on a fake API.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import re
import urllib.parse
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Callable, Final, Mapping

from .legacy_replacement import (
    LEGACY_GENERATED_BACKENDS,
    LEGACY_GENERATED_TOOL,
    legacy_v1_manifest_issues,
)
from .reviewed_pr_admission import (
    INDEX_PATH,
    AdmissionError,
    _leaf_entries,
    _object,
    _pages,
    _pr_identity,
    _require_immutable_delta,
    github_json,
    require_candidate_source_pin,
)

# --- The switch. OFF. ---------------------------------------------------------
#
# A constant on encoder main, read at call time: no environment variable, CLI
# flag, dispatch input or repository setting turns it. While it is not exactly
# ``True`` every public entry point below refuses with ``SWITCHED_OFF`` before
# it reads anything. Turning it on is a reviewed change of this line, and is
# not enough by itself: nothing calls this module yet.
REVIEWED_REPLACEMENT_ENABLED: Final[bool] = False
SWITCHED_OFF: Final = "reviewed replacement admission is switched off"

RECORD_SCHEMA: Final = "axiom-encode/reviewed-rulespec-replacement-admission/v1"

# The manifest layouts that ``cli._legacy_replacement_base_manifest_path``
# knows. Mirrored here (that function lives in cli.py, which this module must
# not import); a test compares both on a table of paths.
MANIFEST_DIR: Final = ".axiom/encoding-manifests"

CLASS_V5_SIGNED: Final = "v5-signed"
CLASS_V1_GENERATED: Final = "v1-generated"
CLASS_V1_MANUAL: Final = "v1-manual"
CLASS_UNSUPPORTED: Final = "unsupported"
V5_SCHEMA: Final = "axiom-encode/applied-rulespec/v5"
V6_SCHEMA: Final = "axiom-encode/applied-rulespec/v6"
V1_SCHEMA: Final = "axiom-encode/applied-rulespec/v1"
V5_SIGNATURE_ALGORITHM: Final = "ed25519-domain-v1"
# The historical deterministic repair shape: no axiom-encode source writes
# or reads it. It is named so the refusal says what it is.
DETERMINISTIC_REPAIR_RUNNER: Final = "deterministic-repair"

MAX_MODULE_BYTES: Final = 10 * 1024 * 1024
MAX_MANIFEST_BYTES: Final = 4 * 1024 * 1024

_SHA1 = re.compile(r"[0-9a-f]{40}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_PATH = re.compile(r"[A-Za-z0-9._/-]+")


def _require_enabled() -> None:
    if REVIEWED_REPLACEMENT_ENABLED is not True:
        raise AdmissionError(SWITCHED_OFF)


def _safe_path(value: object) -> bool:
    return (
        isinstance(value, str)
        and 0 < len(value) <= 512
        and _PATH.fullmatch(value) is not None
        and not any(part in {"", ".", ".."} for part in value.split("/"))
    )


@dataclass(frozen=True)
class ReplacementSelector:
    """One candidate pull request that replaces one primary in place.

    The fields and their checks are those of ``PromotionSelector`` without the
    signing-run binding (``actor``, ``run_id``), which the wiring slice adds.
    """

    country: str
    pr: int
    head: str
    citation: str
    rulespec_path: str
    branch: str

    def __post_init__(self):
        if not isinstance(self.country, str) or not re.fullmatch(
            r"[a-z]{2}", self.country
        ):
            raise AdmissionError("invalid country")
        if type(self.pr) is not int or self.pr <= 0:
            raise AdmissionError("invalid candidate PR number")
        if not isinstance(self.head, str) or not _SHA1.fullmatch(self.head):
            raise AdmissionError("candidate head must be an exact commit")
        if not all(
            _safe_path(value)
            for value in (self.citation, self.rulespec_path, self.branch)
        ):
            raise AdmissionError("invalid candidate selector path or branch")
        if not self.citation.startswith(
            self.country + "/"
        ) and not self.citation.startswith(self.country + "-"):
            raise AdmissionError("citation country differs from candidate country")
        if not self.rulespec_path.endswith(".yaml") or self.rulespec_path.endswith(
            ".test.yaml"
        ):
            raise AdmissionError("candidate must name a primary YAML")

    @property
    def repository(self) -> str:
        return f"TheAxiomFoundation/rulespec-{self.country}"

    @property
    def companion(self) -> str:
        return self.rulespec_path.removesuffix(".yaml") + ".test.yaml"


# --- Scope -------------------------------------------------------------------


def _is_signing_owned(path: str) -> bool:
    """A manifest, receipt or other ``.axiom`` path that only signing writes."""
    parts = path.split("/")
    return ".axiom" in parts and path != INDEX_PATH


def replacement_scope_issue(
    selector: ReplacementSelector,
    files: list[dict],
    base_tree: dict,
    head_tree: dict,
    comparison: dict,
) -> str | None:
    """Name what makes the change set not one same-path replacement, or None.

    The change set must be exactly: the primary, ``modified`` and on ``main``
    as a regular 100644 blob; its companion ``modified``, ``added`` or
    unchanged (but present at the head); and at most the derived index
    ``INDEX_PATH`` (``added`` or ``modified``), exactly as the new-module lane
    permits it. Nothing is removed or renamed. No other ``.axiom`` path
    (manifests, receipts, registries) changes: the signing run writes those.
    The PR file list, the comparison and the complete tree delta must agree,
    and every changed entry is a regular 100644 blob
    (``_require_immutable_delta``).
    """
    _require_enabled()
    try:
        _leaf_entries(base_tree)
        _leaf_entries(head_tree)
    except AdmissionError as exc:
        return str(exc)
    status: dict[str, object] = {}
    for item in files:
        path = item.get("filename") if isinstance(item, dict) else None
        if not isinstance(path, str) or path in status:
            return "candidate PR lists an invalid or duplicate changed file"
        status[path] = item.get("status")
    for path in sorted(status):
        if status[path] not in {"added", "modified"}:
            return (
                f"candidate PR {status[path]!s} {path}; a replacement removes "
                "and renames nothing"
            )
    for path in sorted(status):
        if _is_signing_owned(path):
            return (
                f"candidate PR changes {path}; manifests, receipts and other "
                ".axiom paths are written by the signing run, not the candidate"
            )
    primary, companion = selector.rulespec_path, selector.companion
    for path in sorted(status):
        if path not in {primary, companion, INDEX_PATH}:
            return (
                f"candidate PR changes {path}, which is outside the replacement "
                f"of {primary}"
            )
    base_all = {entry["path"]: entry for entry in base_tree["tree"]}
    base_primary = base_all.get(primary)
    if base_primary is None:
        return (
            f"{primary} is not on main; a new module is promoted through the "
            "reviewed-PR promotion lane, not as a replacement"
        )
    if base_primary.get("type") != "blob" or base_primary.get("mode") != "100644":
        return f"{primary} on main is not a regular 100644 blob"
    if status.get(primary) != "modified":
        return f"candidate PR does not modify {primary}"
    base_companion = base_all.get(companion)
    if base_companion is not None and (
        base_companion.get("type") != "blob" or base_companion.get("mode") != "100644"
    ):
        return f"{companion} on main is not a regular 100644 blob"
    if companion in status:
        expected = "added" if base_companion is None else "modified"
        if status[companion] != expected:
            return f"candidate PR must show {companion} as {expected}"
    try:
        head_entries = _require_immutable_delta(base_tree, head_tree, files, comparison)
    except AdmissionError as exc:
        return str(exc)
    if companion not in head_entries:
        return f"candidate has no companion {companion}"
    for path in (primary, companion):
        entry = head_entries[path]
        if entry.get("type") != "blob" or entry.get("mode") != "100644":
            return f"candidate {path} is not a regular 100644 blob"
    return None


# --- Content -----------------------------------------------------------------


def _git_blob_sha(raw: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest()


def _read_blob(
    fetch: Callable[[str], object],
    root: str,
    path: str,
    ref: str,
    entry: Mapping[str, object],
    *,
    max_bytes: int,
) -> bytes:
    """The exact bytes of one tree entry, bound to its Git blob id."""
    if entry.get("type") != "blob" or entry.get("mode") != "100644":
        raise AdmissionError(f"{path} at {ref[:12]} is not a regular 100644 blob")
    blob = _object(
        fetch(f"{root}/contents/{urllib.parse.quote(path, safe='/')}?ref={ref}"),
        "file content",
    )
    if (
        blob.get("type") != "file"
        or blob.get("path") != path
        or blob.get("encoding") != "base64"
        or blob.get("sha") != entry.get("sha")
    ):
        raise AdmissionError(
            f"{path} at {ref[:12]} is not the regular file of its tree"
        )
    try:
        raw = base64.b64decode("".join(blob["content"].splitlines()), validate=True)
    except (KeyError, TypeError, AttributeError, binascii.Error, ValueError) as exc:
        raise AdmissionError(f"{path} content encoding is invalid") from exc
    if len(raw) != blob.get("size") or len(raw) > max_bytes:
        raise AdmissionError(f"{path} content size differs or exceeds its bound")
    # Stronger than the new-module lane: the bytes must hash to the tree's
    # blob id, so the content response cannot substitute other bytes.
    if _git_blob_sha(raw) != entry.get("sha"):
        raise AdmissionError(f"{path} content does not hash to its Git blob")
    return raw


# --- Predecessor owner -------------------------------------------------------


def _owner_manifest_candidates(primary: str) -> tuple[str, str, str]:
    """The canonical, jurisdiction and historical-root owner paths, in order.

    Mirrors ``cli._legacy_replacement_base_manifest_path``: ``source`` needs at
    least three parts and no empty, ``.`` or ``..`` part; each candidate is
    the manifest directory joined with the path (whole, under the jurisdiction,
    or without the jurisdiction) and its last suffix replaced by ``.json``.
    """
    if (
        not isinstance(primary, str)
        or primary.startswith("/")
        or any(part in {"", ".", ".."} for part in primary.split("/"))
        or PurePosixPath(primary).as_posix() != primary
        or len(PurePosixPath(primary).parts) < 3
    ):
        raise AdmissionError("replacement primary has no canonical jurisdiction path")
    source = PurePosixPath(primary)
    directory = PurePosixPath(MANIFEST_DIR)
    rest = PurePosixPath(*source.parts[1:])
    canonical = (directory / source).with_suffix(".json")
    jurisdiction = (PurePosixPath(source.parts[0]) / directory / rest).with_suffix(
        ".json"
    )
    historical_root = (directory / rest).with_suffix(".json")
    return canonical.as_posix(), jurisdiction.as_posix(), historical_root.as_posix()


def predecessor_owner(
    fetch: Callable[[str], object],
    repository: str,
    base_commit: str,
    primary: str,
    *,
    base_tree: dict | None = None,
) -> dict:
    """The one owner manifest of ``primary`` in the base tree, or refuse.

    Exactly one of the three layouts must be present (as any tree entry, as
    ``git ls-tree`` sees it); zero or several refuse. The owner must be a
    regular 100644 blob. Returns its path, blob id, sha256, size and bytes.
    """
    _require_enabled()
    if not re.fullmatch(r"TheAxiomFoundation/rulespec-[a-z]{2}", repository):
        raise AdmissionError("invalid replacement repository")
    if not _SHA1.fullmatch(str(base_commit)):
        raise AdmissionError("base must be an exact commit")
    root = "/repos/" + repository
    if base_tree is None:
        base_tree = _object(
            fetch(f"{root}/git/trees/{base_commit}?recursive=1"), "base tree"
        )
    _leaf_entries(base_tree)  # complete, well formed, no duplicate paths
    entries = {entry["path"]: entry for entry in base_tree["tree"]}
    candidates = _owner_manifest_candidates(primary)
    present = [path for path in candidates if path in entries]
    if len(present) != 1:
        raise AdmissionError(
            f"{primary} has {len(present)} owner manifests on main "
            f"({', '.join(present) or 'none'}); a replacement needs exactly one"
        )
    path = present[0]
    raw = _read_blob(
        fetch, root, path, base_commit, entries[path], max_bytes=MAX_MANIFEST_BYTES
    )
    return {
        "path": path,
        "blob_sha": entries[path]["sha"],
        "sha256": hashlib.sha256(raw).hexdigest(),
        "size": len(raw),
        "raw": raw,
    }


# --- Predecessor class -------------------------------------------------------


def _v1_label(payload: Mapping[str, object]) -> str | None:
    """The class ``legacy_v1_manifest_issues`` dispatches a payload to."""
    tool, backend = payload.get("tool"), payload.get("backend")
    if (
        tool == "axiom-encode sign-applied-files"
        or backend == "manual"
        or payload.get("runner") == "manual-attestation"
    ):
        return CLASS_V1_MANUAL
    if tool == LEGACY_GENERATED_TOOL or (
        isinstance(backend, str) and backend in LEGACY_GENERATED_BACKENDS
    ):
        return CLASS_V1_GENERATED
    return None


def _v5_issues(
    payload: Mapping[str, object],
    *,
    expected_files: Mapping[str, str],
    expected_citation: str,
) -> list[str]:
    """What a pure reader can check of a v5 manifest without the trust root."""
    refusals = []
    signature = payload.get("signature")
    if not isinstance(signature, dict) or set(signature) != {
        "algorithm",
        "key_id",
        "value",
    }:
        refusals.append("v5 signature is missing or malformed")
    else:
        if signature.get("algorithm") != V5_SIGNATURE_ALGORITHM:
            refusals.append("v5 signature algorithm is unsupported")
        key_id = signature.get("key_id")
        if not isinstance(key_id, str) or not re.fullmatch(
            r"sha256:[0-9a-f]{64}", key_id
        ):
            refusals.append("v5 signature key id is malformed")
        try:
            value = base64.b64decode(str(signature.get("value")), validate=True)
        except (binascii.Error, ValueError):
            value = b""
        if not isinstance(signature.get("value"), str) or len(value) != 64:
            refusals.append("v5 signature value is not 64 base64 bytes")
    tool = payload.get("tool")
    if not isinstance(tool, str) or not tool:
        refusals.append("v5 manifest names no tool")
    if payload.get("citation") != expected_citation:
        refusals.append("v5 manifest citation differs from the replacement citation")
    actual: dict[str, str] = {}
    entries = payload.get("applied_files")
    if not isinstance(entries, list):
        refusals.append("v5 applied_files is malformed")
    else:
        for index, entry in enumerate(entries):
            if (
                not isinstance(entry, dict)
                or set(entry) != {"path", "sha256"}
                or not isinstance(entry.get("path"), str)
                or not isinstance(entry.get("sha256"), str)
                or not _SHA256.fullmatch(entry["sha256"])
                or entry["path"] in actual
            ):
                refusals.append(f"v5 applied_files[{index}] is malformed")
                continue
            actual[entry["path"]] = entry["sha256"]
    if actual != dict(expected_files):
        refusals.append("v5 manifest does not bind the exact old primary/test bytes")
    return refusals


def classify_predecessor(
    raw: bytes,
    *,
    expected_files: Mapping[str, str],
    primary: str,
    citation: str,
) -> dict:
    """Classify the owner manifest bytes of an in-place replacement.

    ``expected_files`` maps the checkout-relative primary and companion paths
    that exist on the base to their sha256. Classes:

    - ``v5-signed``: ``applied-rulespec/v5`` with a well-formed ed25519
      signature object, the replacement citation and the exact old bytes.
      The signature itself is NOT verified here (that needs the apply trust
      root; the signing slice does it), nor the v5 exact field set of its
      tool; the result says ``signature_verified: False``.
    - ``v1-manual`` / ``v1-generated``: ``legacy_v1_manifest_issues`` admits
      it, called as the in-place legacy replacement calls it. Its HMAC is
      never verified by any reader; it is shape evidence only.
    - ``unsupported`` with the reasons: anything else, including the
      ``deterministic-repair`` v1 shape, a v6 label (its reader is off) and
      a v1 manifest whose class refuses it.
    """
    _require_enabled()

    def result(label: str, reasons: list[str], payload: object) -> dict:
        fields = payload if isinstance(payload, dict) else {}
        return {
            "class": label,
            "reasons": reasons,
            "signature_verified": False,
            "schema_version": fields.get("schema_version"),
            "tool": fields.get("tool"),
            "backend": fields.get("backend"),
            "runner": fields.get("runner"),
        }

    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
        return result(CLASS_UNSUPPORTED, ["owner manifest is not UTF-8 JSON"], None)
    if not isinstance(payload, dict):
        return result(
            CLASS_UNSUPPORTED, ["owner manifest is not a JSON object"], payload
        )
    schema = payload.get("schema_version")
    if schema == V5_SCHEMA:
        issues = _v5_issues(
            payload, expected_files=expected_files, expected_citation=citation
        )
        return result(CLASS_UNSUPPORTED if issues else CLASS_V5_SIGNED, issues, payload)
    if schema == V6_SCHEMA:
        return result(
            CLASS_UNSUPPORTED,
            ["applied-rulespec/v6 owner: its reader is switched off"],
            payload,
        )
    if schema != V1_SCHEMA:
        return result(
            CLASS_UNSUPPORTED, [f"owner manifest schema {schema!r} is unknown"], payload
        )
    label = _v1_label(payload)
    if label is None:
        reason = "legacy ownership manifest class is unsupported"
        if payload.get("runner") == DETERMINISTIC_REPAIR_RUNNER:
            reason = (
                "deterministic-repair v1 owner (backend "
                f"{payload.get('backend')!r}, tool {payload.get('tool')!r}): "
                "neither the manual nor the generated v1 class admits it"
            )
        return result(CLASS_UNSUPPORTED, [reason], payload)
    issues = legacy_v1_manifest_issues(
        payload,
        expected_files=expected_files,
        expected_primary_path=primary,
        expected_citation=citation,
        jurisdiction_prefix=primary.split("/", 1)[0],
        allow_unmarked_manual_exception=True,
        allow_in_place_module_citation=True,
    )
    if issues:
        return result(
            CLASS_UNSUPPORTED, [f"{label} shape refused: {i}" for i in issues], payload
        )
    return result(label, [], payload)


# --- Record ------------------------------------------------------------------


def replacement_admission_record(
    *,
    repository: str,
    pr: int,
    base_commit: str,
    candidate_commit: str,
    citation: str,
    rulespec_path: str,
    old_primary_sha256: str,
    new_primary_sha256: str,
    old_companion_sha256: str | None,
    new_companion_sha256: str,
    predecessor_path: str,
    predecessor_sha256: str,
    predecessor_class: str,
) -> dict:
    """The record of one admitted replacement. Authorizes no signing.

    Keys are in sorted order at every level and there is no timestamp, so
    ``json.dumps`` of equal inputs gives equal bytes.
    """
    _require_enabled()
    if predecessor_class not in {CLASS_V5_SIGNED, CLASS_V1_GENERATED, CLASS_V1_MANUAL}:
        raise AdmissionError("an unsupported predecessor cannot be recorded")
    for value in (
        old_primary_sha256,
        new_primary_sha256,
        new_companion_sha256,
        predecessor_sha256,
    ):
        if not isinstance(value, str) or not _SHA256.fullmatch(value):
            raise AdmissionError("record digest is not 64 lowercase hex")
    if old_companion_sha256 is not None and not _SHA256.fullmatch(
        str(old_companion_sha256)
    ):
        raise AdmissionError("record digest is not 64 lowercase hex")
    for value in (base_commit, candidate_commit):
        if not isinstance(value, str) or not _SHA1.fullmatch(value):
            raise AdmissionError("record commit is not exact")
    if old_primary_sha256 == new_primary_sha256:
        raise AdmissionError("a replacement must change the primary bytes")
    return {
        "authorizes_signing": False,
        "base_commit": base_commit,
        "candidate_commit": candidate_commit,
        "citation": citation,
        "companion": {
            "new_sha256": new_companion_sha256,
            "old_sha256": old_companion_sha256,
        },
        "pr": pr,
        "predecessor": {
            "class": predecessor_class,
            "path": predecessor_path,
            "sha256": predecessor_sha256,
            "signature_verified": False,
        },
        "primary": {
            "new_sha256": new_primary_sha256,
            "old_sha256": old_primary_sha256,
        },
        "repository": repository,
        "rulespec_path": rulespec_path,
        "schema": RECORD_SCHEMA,
    }


# --- The verifier ------------------------------------------------------------


def verify_replacement_candidate(
    selector: ReplacementSelector,
    *,
    fetch: Callable[[str], object] = github_json,
) -> dict:
    """Read live GitHub state and admit one same-path replacement, or refuse.

    Checks: the PR identity (open, unmerged, exact head and branch, same
    repository, base ``main``); the PR base is the current main head; the
    candidate is ``ahead`` of it with that merge base; the branch tip is the
    head; the scope (``replacement_scope_issue``); the old and new primary
    and companion bytes, each bound to its Git blob id; the candidate source
    pin; the one predecessor owner and its class; and that the PR did not
    move during the reads. Reviews, the signing run and the dispatcher are
    NOT checked here: the wiring slice binds them as the promotion lane does.
    """
    _require_enabled()
    root = "/repos/" + selector.repository
    pr_path = f"{root}/pulls/{selector.pr}"
    before = _object(fetch(pr_path), "PR")
    base, author_id = _pr_identity(before, selector)
    main = _object(fetch(root + "/git/ref/heads/main"), "main ref")
    if _object(main.get("object"), "main object").get("sha") != base:
        raise AdmissionError("PR base is not the current main head")
    comparison = _object(
        fetch(f"{root}/compare/{base}...{selector.head}"), "candidate ancestry"
    )
    if (
        comparison.get("status") != "ahead"
        or _object(comparison.get("merge_base_commit"), "merge base").get("sha") != base
    ):
        raise AdmissionError("candidate must descend from the current main head")
    branch = urllib.parse.quote(selector.branch, safe="")
    tip = _object(fetch(root + "/git/ref/heads/" + branch), "candidate ref")
    if _object(tip.get("object"), "candidate object").get("sha") != selector.head:
        raise AdmissionError("candidate branch moved")
    files = _pages(fetch, pr_path + "/files")
    if before.get("changed_files") != len(files):
        raise AdmissionError("candidate PR file count differs from its file list")
    base_tree = _object(fetch(f"{root}/git/trees/{base}?recursive=1"), "base tree")
    head_tree = _object(
        fetch(f"{root}/git/trees/{selector.head}?recursive=1"), "candidate tree"
    )
    base_entries = _leaf_entries(base_tree)
    head_entries = _leaf_entries(head_tree)
    issue = replacement_scope_issue(selector, files, base_tree, head_tree, comparison)
    if issue is not None:
        raise AdmissionError(issue)

    primary, companion = selector.rulespec_path, selector.companion
    old_primary = _read_blob(
        fetch, root, primary, base, base_entries[primary], max_bytes=MAX_MODULE_BYTES
    )
    new_primary = _read_blob(
        fetch,
        root,
        primary,
        selector.head,
        head_entries[primary],
        max_bytes=MAX_MODULE_BYTES,
    )
    new_companion = _read_blob(
        fetch,
        root,
        companion,
        selector.head,
        head_entries[companion],
        max_bytes=MAX_MODULE_BYTES,
    )
    old_companion: bytes | None = None
    if companion in base_entries:
        if base_entries[companion]["sha"] == head_entries[companion]["sha"]:
            old_companion = new_companion  # unchanged: the same blob id
        else:
            old_companion = _read_blob(
                fetch,
                root,
                companion,
                base,
                base_entries[companion],
                max_bytes=MAX_MODULE_BYTES,
            )
    require_candidate_source_pin(new_primary, selector.citation)

    def digest(raw: bytes) -> str:
        return hashlib.sha256(raw).hexdigest()

    expected_files = {primary: digest(old_primary)}
    if old_companion is not None:
        expected_files[companion] = digest(old_companion)
    owner = predecessor_owner(
        fetch, selector.repository, base, primary, base_tree=base_tree
    )
    verdict = classify_predecessor(
        owner["raw"],
        expected_files=expected_files,
        primary=primary,
        citation=selector.citation,
    )
    if verdict["class"] == CLASS_UNSUPPORTED:
        raise AdmissionError(
            f"predecessor owner {owner['path']} is unsupported: "
            + "; ".join(verdict["reasons"])
        )

    after = _object(fetch(pr_path), "PR recheck")
    if _pr_identity(after, selector) != (base, author_id):
        raise AdmissionError("candidate PR moved during admission")

    return replacement_admission_record(
        repository=selector.repository,
        pr=selector.pr,
        base_commit=base,
        candidate_commit=selector.head,
        citation=selector.citation,
        rulespec_path=primary,
        old_primary_sha256=digest(old_primary),
        new_primary_sha256=digest(new_primary),
        old_companion_sha256=None if old_companion is None else digest(old_companion),
        new_companion_sha256=digest(new_companion),
        predecessor_path=owner["path"],
        predecessor_sha256=owner["sha256"],
        predecessor_class=verdict["class"],
    )
