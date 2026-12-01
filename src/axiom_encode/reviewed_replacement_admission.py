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
import unicodedata
import urllib.parse
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Callable, Final, Iterable, Mapping, Sequence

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

# v2 (owner decision of 2026-12-01): the base bytes are the authority; the
# record carries the full owner census as evidence instead of one owner class.
RECORD_SCHEMA: Final = "axiom-encode/reviewed-rulespec-replacement-admission/v2"

# The manifest layouts that ``cli._legacy_replacement_base_manifest_path``
# knows. Mirrored here (that function lives in cli.py, which this module must
# not import); a test compares both on a table of paths.
MANIFEST_DIR: Final = ".axiom/encoding-manifests"

# Evidence labels of one owner manifest. None of them refuses or authorizes.
LABEL_V5_SIGNED_SHAPE: Final = "v5-signed-shape"
LABEL_V1_MANUAL: Final = "v1-manual"
LABEL_V1_GENERATED: Final = "v1-generated"
LABEL_DETERMINISTIC_REPAIR: Final = "deterministic-repair"
LABEL_OTHER: Final = "other"
LABEL_UNPARSEABLE: Final = "unparseable"
# Coverage of one manifest at an owner position, from its ``applied_files``
# read for its layout, against the admitted pair (primary and companion).
COVERAGE_EXACT: Final = "exact"  # covers only paths of the pair
COVERAGE_PARTIAL: Final = "partial"  # covers the pair and other paths
COVERAGE_UNRELATED: Final = "unrelated"  # covers no path of the pair
COVERAGE_UNREADABLE: Final = "unreadable"  # coverage cannot be determined
LABELS: Final = frozenset(
    {
        LABEL_V5_SIGNED_SHAPE,
        LABEL_V1_MANUAL,
        LABEL_V1_GENERATED,
        LABEL_DETERMINISTIC_REPAIR,
        LABEL_OTHER,
        LABEL_UNPARSEABLE,
    }
)
V5_SCHEMA: Final = "axiom-encode/applied-rulespec/v5"
V6_SCHEMA: Final = "axiom-encode/applied-rulespec/v6"
V1_SCHEMA: Final = "axiom-encode/applied-rulespec/v1"
V5_SIGNATURE_ALGORITHM: Final = "ed25519-domain-v1"
# The historical deterministic repair shape: no axiom-encode source writes
# or reads it. It gets its own evidence label.
DETERMINISTIC_REPAIR_RUNNER: Final = "deterministic-repair"

# Read through the Git blob API (base64, up to 100 MB), not the contents API,
# which omits the content of a file over 1 MB.
MAX_MODULE_BYTES: Final = 10 * 1024 * 1024
MAX_MANIFEST_BYTES: Final = 4 * 1024 * 1024

# The id of the empty Git tree. GitHub's tree API can list it as an entry.
EMPTY_TREE_SHA: Final = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"

LAYOUT_CANONICAL: Final = "canonical"
LAYOUT_JURISDICTION: Final = "jurisdiction"
LAYOUT_HISTORICAL_ROOT: Final = "historical-root"
LAYOUTS: Final = (LAYOUT_CANONICAL, LAYOUT_JURISDICTION, LAYOUT_HISTORICAL_ROOT)

_SHA1 = re.compile(r"[0-9a-f]{40}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_PATH = re.compile(r"[A-Za-z0-9._/-]+")


def _require_enabled() -> None:
    if REVIEWED_REPLACEMENT_ENABLED is not True:
        raise AdmissionError(SWITCHED_OFF)


def _fold_segment(segment: str) -> str:
    """One path segment as a case-insensitive, normalising filesystem sees it."""
    return unicodedata.normalize("NFKC", segment).casefold().rstrip(". ")


def _fold(path: str) -> str:
    return "/".join(_fold_segment(part) for part in path.split("/"))


def _plain_path(path: str) -> bool:
    """ASCII, the selector character set, and no segment ending in a dot.

    Such a path folds only by case, so ``_fold`` decides every alias of it.
    """
    return (
        _safe_path(path)
        and path.isascii()
        and not any(part.endswith(".") for part in path.split("/"))
    )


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
        if not _plain_path(self.rulespec_path) or any(
            _fold_segment(part) == ".axiom" for part in self.rulespec_path.split("/")
        ):
            raise AdmissionError("candidate primary is not a plain module path")

    @property
    def repository(self) -> str:
        return f"TheAxiomFoundation/rulespec-{self.country}"

    @property
    def companion(self) -> str:
        return self.rulespec_path.removesuffix(".yaml") + ".test.yaml"


# --- Scope -------------------------------------------------------------------


def _is_signing_owned(path: str) -> bool:
    """A manifest, receipt or other ``.axiom`` path that only signing writes.

    Any segment that folds to ``.axiom`` (``.AXIOM``, ``.axiom.``, a
    compatibility form) counts; only the exact canonical index is exempt.
    """
    return path != INDEX_PATH and any(
        _fold_segment(part) == ".axiom" for part in path.split("/")
    )


def _case_collision_issue(admitted: Iterable[str], *trees: dict) -> str | None:
    """A tree path that folds to an admitted path or one of its directories.

    Two such Git paths cannot stay distinct on a case-insensitive or
    normalising checkout, so the bytes that were bound may not be the bytes a
    checkout holds.
    """
    folded: dict[str, str] = {}
    for path in admitted:
        parts = path.split("/")
        for end in range(1, len(parts) + 1):
            prefix = "/".join(parts[:end])
            folded[_fold(prefix)] = prefix
    for tree in trees:
        for entry in tree["tree"]:
            path = entry["path"]
            exact = folded.get(_fold(path))
            if exact is not None and exact != path:
                return f"{path} collides with {exact} under case folding"
    return None


def _terminal_trees(tree: dict) -> dict[str, str]:
    """Tree entries with no listed child, or with the empty tree id.

    ``_leaf_entries`` keeps only non-tree entries, so the immutable delta of
    ``_require_immutable_delta`` cannot see an empty directory appear, vanish
    or change. Such a directory can stand at an owner manifest path (a second
    owner) or under ``.axiom``. This module refuses every change of one.
    """
    entries = tree["tree"]
    parents = set()
    for entry in entries:
        parts = entry["path"].split("/")
        parents.update("/".join(parts[:end]) for end in range(1, len(parts)))
    return {
        entry["path"]: entry["sha"]
        for entry in entries
        if entry["type"] == "tree"
        and (entry["path"] not in parents or entry["sha"] == EMPTY_TREE_SHA)
    }


def _entry_kind_issue(tree: dict, label: str) -> str | None:
    """Only blobs and ``040000`` trees; no submodule or other entry kind."""
    for entry in tree["tree"]:
        if entry["type"] == "tree" and entry["mode"] == "040000":
            continue
        if entry["type"] == "blob":
            continue
        return f"{label} tree holds {entry['path']}, which is not a blob or a directory"
    return None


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
    for tree, label in ((base_tree, "base"), (head_tree, "candidate")):
        kind = _entry_kind_issue(tree, label)
        if kind is not None:
            return kind
    base_empty, head_empty = _terminal_trees(base_tree), _terminal_trees(head_tree)
    if base_empty != head_empty:
        changed = sorted(
            path
            for path in base_empty.keys() | head_empty.keys()
            if base_empty.get(path) != head_empty.get(path)
        )
        return (
            f"candidate adds, removes or changes the empty directory {changed[0]}; "
            "a replacement changes no directory entry"
        )
    status: dict[str, object] = {}
    for item in files:
        path = item.get("filename") if isinstance(item, dict) else None
        if not isinstance(path, str) or path in status:
            return "candidate PR lists an invalid or duplicate changed file"
        status[path] = item.get("status")
    for path in sorted(status):
        if not _plain_path(path):
            return (
                f"candidate PR changes {path!r}, which is not a plain ASCII path "
                "without a trailing-dot segment"
            )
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
    # The index, when it changes, is admitted too: no tree path may fold to it
    # or to one of its directories.
    admitted = (primary, companion) + ((INDEX_PATH,) if INDEX_PATH in status else ())
    collision = _case_collision_issue(admitted, base_tree, head_tree)
    if collision is not None:
        return collision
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
    """The exact bytes of one tree entry, read by its Git blob id.

    The Git blob API serves any size up to 100 MB as base64 (the contents API
    omits the content over 1 MB). The size is checked against the bound
    before decoding, and the bytes must hash to the blob id.
    """
    sha = entry.get("sha")
    if (
        entry.get("type") != "blob"
        or entry.get("mode") != "100644"
        or not isinstance(sha, str)
        or not _SHA1.fullmatch(sha)
    ):
        raise AdmissionError(f"{path} at {ref[:12]} is not a regular 100644 blob")
    blob = _object(fetch(f"{root}/git/blobs/{sha}"), "Git blob")
    size = blob.get("size")
    if blob.get("sha") != sha or blob.get("encoding") != "base64":
        raise AdmissionError(f"{path} at {ref[:12]} is not the blob of its tree")
    if type(size) is not int or size < 0 or size > max_bytes:
        raise AdmissionError(f"{path} content size differs or exceeds its bound")
    try:
        raw = base64.b64decode("".join(blob["content"].splitlines()), validate=True)
    except (KeyError, TypeError, AttributeError, binascii.Error, ValueError) as exc:
        raise AdmissionError(f"{path} content encoding is invalid") from exc
    if len(raw) != size:
        raise AdmissionError(f"{path} content size differs or exceeds its bound")
    if _git_blob_sha(raw) != sha:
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


def predecessor_census(
    fetch: Callable[[str], object],
    repository: str,
    base_commit: str,
    primary: str,
    *,
    base_tree: dict | None = None,
) -> list[dict]:
    """Every owner manifest of ``primary`` in the base tree: zero or more.

    Owner decision, 2026-12-01: the bytes on protected main are the authority
    for the predecessor; an owner manifest of any class, or none, is evidence
    and the replacement receipt supersedes every one of them. So the census
    lists each of the three layouts that is present, in layout order, and
    refuses only tree-shape attacks: a tree path that folds to a layout path
    but is not exactly it, a tree path that folds to one of an owner's
    directories, or an owner that is not a regular 100644 blob. Each entry
    has path, layout, blob id, sha256, size and the bytes (``raw``).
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
    folded = {_fold(path) for path in candidates}
    for path in sorted(entries):
        if _fold(path) in folded and path not in candidates:
            raise AdmissionError(f"{path} is a case variant of an owner manifest path")
    census = []
    for layout, path in zip(LAYOUTS, candidates):
        if path not in entries:
            continue
        collision = _case_collision_issue((path,), base_tree)
        if collision is not None:
            raise AdmissionError(collision)
        raw = _read_blob(
            fetch, root, path, base_commit, entries[path], max_bytes=MAX_MANIFEST_BYTES
        )
        census.append(
            {
                "path": path,
                "layout": layout,
                "blob_sha": entries[path]["sha"],
                "sha256": hashlib.sha256(raw).hexdigest(),
                "size": len(raw),
                "raw": raw,
            }
        )
    return census


# --- Predecessor class -------------------------------------------------------


def _v1_label(payload: Mapping[str, object]) -> str | None:
    """The class ``legacy_v1_manifest_issues`` dispatches a payload to."""
    tool, backend = payload.get("tool"), payload.get("backend")
    if (
        tool == "axiom-encode sign-applied-files"
        or backend == "manual"
        or payload.get("runner") == "manual-attestation"
    ):
        return LABEL_V1_MANUAL
    if tool == LEGACY_GENERATED_TOOL or (
        isinstance(backend, str) and backend in LEGACY_GENERATED_BACKENDS
    ):
        return LABEL_V1_GENERATED
    return None


def _layout_binding_issue(
    payload: Mapping[str, object],
    *,
    expected_files: Mapping[str, str],
    layout: str,
    primary: str,
) -> str | None:
    """Whether ``applied_files``, read for the owner's layout, binds the old bytes.

    As the existing readers resolve them (the merge guard's manifest-area
    prefix and the verified loader's root prefix): an entry of a manifest under the
    repository root ``.axiom`` (canonical and historical-root layouts) is a
    repository path; an entry of a manifest under ``<jurisdiction>/.axiom``
    is relative to that jurisdiction. The resolved map must equal
    ``expected_files`` exactly.
    """
    if layout not in LAYOUTS:
        raise AdmissionError("unknown owner manifest layout")
    prefix = primary.split("/", 1)[0] + "/" if layout == LAYOUT_JURISDICTION else ""
    entries = payload.get("applied_files")
    if not isinstance(entries, list):
        return "applied_files is malformed"
    resolved: dict[str, str] = {}
    for index, entry in enumerate(entries):
        if (
            not isinstance(entry, dict)
            or set(entry) != {"path", "sha256"}
            or not isinstance(entry.get("path"), str)
            or not isinstance(entry.get("sha256"), str)
            or not _SHA256.fullmatch(entry["sha256"])
            or prefix + entry["path"] in resolved
        ):
            return f"applied_files[{index}] is malformed"
        resolved[prefix + entry["path"]] = entry["sha256"]
    if resolved != dict(expected_files):
        return (
            f"applied_files read for the {layout} layout do not bind the exact "
            "old primary/test bytes"
        )
    return None


def _strict_json(raw: bytes) -> object:
    """Parse JSON, refusing duplicate keys and non-finite numbers."""

    def pairs(items: list[tuple[str, object]]) -> dict:
        keys = [key for key, _ in items]
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate JSON key")
        return dict(items)

    def constant(name: str) -> object:
        raise ValueError(f"non-finite JSON number {name}")

    def number(text: str) -> float:
        value = float(text)
        if value in (float("inf"), float("-inf")):
            raise ValueError("non-finite JSON number")
        return value

    return json.loads(
        raw.decode("utf-8"),
        object_pairs_hook=pairs,
        parse_constant=constant,
        parse_float=number,
    )


def _v5_issues(
    payload: Mapping[str, object],
    *,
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
    return refusals


def owner_evidence(
    raw: bytes,
    *,
    expected_files: Mapping[str, str],
    primary: str,
    citation: str,
    layout: str,
) -> dict:
    """An evidence label for one census entry. It never refuses.

    ``expected_files`` maps the checkout-relative primary and companion paths
    on the base to their sha256. The result has ``label``, ``reasons``
    (why a stricter class does not fit), ``signature_verified: False`` (no
    signature is verified here) and ``binds_current_bytes``: whether its
    ``applied_files``, read for ``layout`` as the existing readers read them,
    name exactly the base bytes (``None`` when unparseable). Labels:

    - ``v5-signed-shape``: ``applied-rulespec/v5`` with a well-formed ed25519
      signature object (the signature itself is not verified);
    - ``v1-manual`` / ``v1-generated``: ``legacy_v1_manifest_issues``, called
      as the in-place legacy replacement calls it, admits it;
    - ``deterministic-repair``: the v1 shape with that runner, which no
      reader accepts;
    - ``other``: any other JSON object, with the reasons;
    - ``unparseable``: not strict UTF-8 JSON (a duplicate key, a non-finite
      number, invalid UTF-8) or not an object. It is recorded, not refused:
      the receipt binds the digest of the bytes and supersedes them, and no
      decision reads their content, so a reader that parses them differently
      cannot change what is decided. Refusing would leave a malformed owner
      that no replacement could ever supersede.
    """
    _require_enabled()
    if layout not in LAYOUTS:
        raise AdmissionError("unknown owner manifest layout")

    def result(label: str, reasons: list[str], binds: bool | None) -> dict:
        return {
            "label": label,
            "reasons": reasons,
            "signature_verified": False,
            "binds_current_bytes": binds,
        }

    try:
        payload = _strict_json(raw)
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        return result(LABEL_UNPARSEABLE, [f"not strict UTF-8 JSON: {exc}"], None)
    if not isinstance(payload, dict):
        return result(LABEL_UNPARSEABLE, ["not a JSON object"], None)
    binding = _layout_binding_issue(
        payload, expected_files=expected_files, layout=layout, primary=primary
    )
    binds = binding is None
    reasons = [] if binds else [binding]
    schema = payload.get("schema_version")
    if schema == V5_SCHEMA:
        shape = _v5_issues(payload, expected_citation=citation)
        signature = [reason for reason in shape if "signature" in reason]
        label = LABEL_OTHER if signature else LABEL_V5_SIGNED_SHAPE
        return result(label, shape + reasons, binds)
    if schema != V1_SCHEMA:
        return result(LABEL_OTHER, [f"schema {schema!r}"] + reasons, binds)
    if payload.get("runner") == DETERMINISTIC_REPAIR_RUNNER:
        return result(LABEL_DETERMINISTIC_REPAIR, reasons, binds)
    shape = _v1_label(payload)
    if shape is None:
        return result(
            LABEL_OTHER, ["no legacy v1 class admits this shape"] + reasons, binds
        )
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
            LABEL_OTHER,
            [f"{shape} shape refused: {i}" for i in issues] + reasons,
            binds,
        )
    return result(shape, reasons, binds)


# --- Coverage ----------------------------------------------------------------


def owner_coverage(
    raw: bytes, *, layout: str, primary: str
) -> tuple[str, tuple[str, ...]]:
    """What a manifest at an owner position covers, and the paths outside the pair.

    Coverage is the set of ``applied_files`` paths that are not marked
    ``deleted: true`` (as ``cli._require_applied_manifest_not_shrunk`` counts
    them), resolved for the layout as the existing readers resolve them: a
    root ``.axiom`` manifest lists repository paths; a
    ``<jurisdiction>/.axiom`` manifest lists paths relative to that
    jurisdiction. The pair is the primary and its companion.

    - ``exact``: covers at least one path of the pair and nothing else;
    - ``partial``: covers a path of the pair and other paths (returned);
    - ``unrelated``: covers no path of the pair (for example a manifest at the
      historical-root position of another jurisdiction's module, or a stale
      pre-monorepo manifest whose paths no longer name this module);
    - ``unreadable``: not strict UTF-8 JSON, not an object, no
      ``applied_files`` list, or an entry without a string ``path``.
    """
    if layout not in LAYOUTS:
        raise AdmissionError("unknown owner manifest layout")
    try:
        payload = _strict_json(raw)
    except (UnicodeDecodeError, ValueError, RecursionError):
        return COVERAGE_UNREADABLE, ()
    entries = payload.get("applied_files") if isinstance(payload, dict) else None
    if not isinstance(entries, list):
        return COVERAGE_UNREADABLE, ()
    prefix = primary.split("/", 1)[0] + "/" if layout == LAYOUT_JURISDICTION else ""
    covered = set()
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            return COVERAGE_UNREADABLE, ()
        if entry.get("deleted") is not True:
            covered.add(prefix + entry["path"])
    pair = {primary, primary.removesuffix(".yaml") + ".test.yaml"}
    if not covered & pair:
        return COVERAGE_UNRELATED, ()
    others = tuple(sorted(covered - pair))
    return (COVERAGE_PARTIAL if others else COVERAGE_EXACT), others


# --- Record ------------------------------------------------------------------


_OWNER_KEYS: Final = frozenset(
    {
        "path",
        "layout",
        "blob_sha",
        "sha256",
        "size",
        "evidence",
        "reasons",
        "signature_verified",
        "binds_current_bytes",
        "coverage",
    }
)
_IGNORED_KEYS: Final = frozenset(
    {"path", "layout", "blob_sha", "sha256", "size", "coverage"}
)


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
    owners: Sequence[Mapping[str, object]],
    ignored_at_position: Sequence[Mapping[str, object]] = (),
) -> dict:
    """The record of one admitted replacement. Authorizes no signing.

    ``predecessor`` is the authority the receipt binds: the base commit and
    the old primary and companion digests read from it, plus the owners to
    supersede (``owners``: coverage ``exact``, or ``unreadable`` at a
    position that names exactly this module; evidence only) and the manifests
    that stand at an owner position but cover none of the pair
    (``ignored_at_position``: coverage ``unrelated``; never touched, bound by
    digest so the receipt and guard can require them unchanged). The old
    digests also stay under ``primary`` and ``companion`` beside the new
    ones. Keys are in sorted order at every level, owners in path order, and
    there is no timestamp, so ``json.dumps`` of equal inputs gives equal bytes.
    """
    _require_enabled()
    for value in (old_primary_sha256, new_primary_sha256, new_companion_sha256):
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
    layouts = dict(zip(_owner_manifest_candidates(rulespec_path), LAYOUTS))
    census = []
    for owner in owners:
        item = {key: owner.get(key) for key in sorted(_OWNER_KEYS)}
        if (
            set(owner) - {"raw"} != _OWNER_KEYS
            or layouts.get(str(item["path"])) != item["layout"]
            or not _SHA1.fullmatch(str(item["blob_sha"]))
            or not _SHA256.fullmatch(str(item["sha256"]))
            or type(item["size"]) is not int
            or item["evidence"] not in LABELS
            or not isinstance(item["reasons"], list)
            or item["signature_verified"] is not False
            or item["binds_current_bytes"] not in (True, False, None)
            or item["coverage"] not in (COVERAGE_EXACT, COVERAGE_UNREADABLE)
            or (
                item["coverage"] == COVERAGE_UNREADABLE
                and item["layout"] == LAYOUT_HISTORICAL_ROOT
            )
        ):
            raise AdmissionError("record owner census entry is malformed")
        census.append(item)
    census.sort(key=lambda item: str(item["path"]))
    ignored = []
    for entry in ignored_at_position:
        item = {key: entry.get(key) for key in sorted(_IGNORED_KEYS)}
        if (
            set(entry) - {"raw"} != _IGNORED_KEYS
            or layouts.get(str(item["path"])) != item["layout"]
            or not _SHA1.fullmatch(str(item["blob_sha"]))
            or not _SHA256.fullmatch(str(item["sha256"]))
            or type(item["size"]) is not int
            or item["coverage"] != COVERAGE_UNRELATED
        ):
            raise AdmissionError("record ignored manifest entry is malformed")
        ignored.append(item)
    ignored.sort(key=lambda item: str(item["path"]))
    paths = [item["path"] for item in census + ignored]
    if len(set(paths)) != len(paths):
        raise AdmissionError("record owner census names a path twice")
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
            "base_commit": base_commit,
            "companion_sha256": old_companion_sha256,
            "ignored_at_position": ignored,
            "owners": census,
            "primary_sha256": old_primary_sha256,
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
    pin; the owner census on the base (zero or more owners, each labelled as
    evidence; none refuses); and that the PR did not move during the reads. Reviews, the signing run and the dispatcher are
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
    census = predecessor_census(
        fetch, selector.repository, base, primary, base_tree=base_tree
    )
    owners = []
    ignored = []
    for owner in census:
        # Defence in depth: the scope check already refuses every changed
        # .axiom path, so the head adds no alias of an owner the base lacks.
        collision = _case_collision_issue((owner["path"],), head_tree)
        if collision is not None:
            raise AdmissionError(collision)
        coverage, others = owner_coverage(
            owner["raw"], layout=owner["layout"], primary=primary
        )
        if coverage == COVERAGE_PARTIAL:
            # No silent coverage shrink (cli._require_applied_manifest_not_shrunk):
            # superseding this manifest would retire ownership of other files.
            raise AdmissionError(
                f"owner manifest {owner['path']} also covers "
                f"{', '.join(others)}; a replacement cannot retire it whole, and "
                "shrinking it needs the remainder signed (a later slice)"
            )
        if coverage == COVERAGE_UNRELATED:
            ignored.append(
                {key: owner[key] for key in _IGNORED_KEYS - {"coverage"}}
                | {"coverage": coverage}
            )
            continue
        if coverage == COVERAGE_UNREADABLE and owner["layout"] == (
            LAYOUT_HISTORICAL_ROOT
        ):
            raise AdmissionError(
                f"owner manifest {owner['path']} cannot be read for coverage, and "
                "its historical-root position does not name the jurisdiction, so "
                "it may belong to another module"
            )
        evidence = owner_evidence(
            owner["raw"],
            expected_files=expected_files,
            primary=primary,
            citation=selector.citation,
            layout=owner["layout"],
        )
        owners.append(
            {
                "path": owner["path"],
                "layout": owner["layout"],
                "blob_sha": owner["blob_sha"],
                "sha256": owner["sha256"],
                "size": owner["size"],
                "evidence": evidence["label"],
                "reasons": evidence["reasons"],
                "signature_verified": False,
                "binds_current_bytes": evidence["binds_current_bytes"],
                "coverage": coverage,
            }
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
        owners=owners,
        ignored_at_position=ignored,
    )
