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
import subprocess
import unicodedata
import urllib.parse
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Callable, Collection, Final, Iterable, Mapping, Sequence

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
# v3 = v2 plus the derived ``pin_cascade``, only for a replacement whose
# primary other modules pin, and only while the pin cascade switch
# (``reviewed_replacement_pin_cascade``) is on. Without a cascade a record is v2.
RECORD_SCHEMA_V3: Final = "axiom-encode/reviewed-rulespec-replacement-admission/v3"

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
# A historical-root manifest that names a path of the pair only when its
# jurisdiction-relative entries are read under the primary's jurisdiction,
# and is not beyond doubt this module's owner (see ``owner_coverage``).
COVERAGE_AMBIGUOUS: Final = "ambiguous"
# A first path part that names a jurisdiction directory, as the merge guard
# reads one (``cli._OWNER_LAYOUT_JURISDICTION``; a test keeps them equal).
_JURISDICTION_PART: Final = re.compile(r"[a-z]{2}(?:-[a-z0-9_]+)*")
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


def _cascade_enabled() -> bool:
    """The pin cascade switch and the three lane switches, read at call time."""
    from . import reviewed_replacement_pin_cascade as pin_cascade

    return pin_cascade.enabled()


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
    permits it. With a pin cascade the index may not change: the receipt does
    not name it, so ``verify_publication`` would refuse it after signing.
    Nothing is removed or renamed. No other ``.axiom`` path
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
    # With the pin cascade switch on, other changed modules may be pin
    # refreshes; whether each is exactly the derived refresh is decided by
    # ``verify_replacement_candidate``. Switched off, nothing changes here.
    extra = tuple(
        path for path in sorted(status) if path not in {primary, companion, INDEX_PATH}
    )
    cascade = bool(extra) and _cascade_enabled()
    # The index, when it changes, is admitted too: no tree path may fold to it
    # or to one of its directories.
    admitted = (
        (primary, companion)
        + ((INDEX_PATH,) if INDEX_PATH in status else ())
        + (extra if cascade else ())
    )
    collision = _case_collision_issue(admitted, base_tree, head_tree)
    if collision is not None:
        return collision
    for path in sorted(status):
        if path not in {primary, companion, INDEX_PATH}:
            if not cascade:
                return (
                    f"candidate PR changes {path}, which is outside the replacement "
                    f"of {primary}"
                )
            if not _is_refreshable_module(path) or status[path] != "modified":
                return (
                    f"candidate PR changes {path}, which is neither the replacement "
                    f"of {primary} nor a modified module its pin cascade may refresh"
                )
    if cascade and INDEX_PATH in status:
        return (
            f"candidate PR changes {INDEX_PATH} together with a pin cascade; a "
            "cascade receipt does not name the index, so it cannot be published"
        )
    base_all = {entry["path"]: entry for entry in base_tree["tree"]}
    for path in extra if cascade else ():
        entry = base_all.get(path)
        if (
            entry is None
            or entry.get("type") != "blob"
            or entry.get("mode") != "100644"
        ):
            return f"pin cascade path {path} on main is not a regular 100644 blob"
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
    for path in (primary, companion) + (extra if cascade else ()):
        entry = head_entries.get(path)
        if (
            entry is None
            or entry.get("type") != "blob"
            or entry.get("mode") != "100644"
        ):
            return f"candidate {path} is not a regular 100644 blob"
    return None


def _is_refreshable_module(path: str) -> bool:
    """A module unit (not a companion, not a ``.axiom`` path) with a plain path.

    It stands under a RuleSpec root, as the publication requires of every
    path it stages, so no signature is made for a pinner that cannot publish.
    """
    from . import reviewed_replacement_pin_cascade as pin_cascade
    from .prepare_signed_backfill import RULESPEC_ATOMIC_ROOTS

    parts = path.split("/")
    return (
        _plain_path(path)
        and pin_cascade.is_module_path(path)
        and len(parts) > 2
        and parts[1] in RULESPEC_ATOMIC_ROOTS
        and not any(_fold_segment(part) == ".axiom" for part in path.split("/"))
    )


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
      number, invalid UTF-8) or not an object. The label itself never
      refuses, but the verifier refuses such an owner first: its coverage
      is ``unreadable`` (``owner_coverage``), so what a whole-manifest
      supersession would retire cannot be known.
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
    raw: bytes,
    *,
    layout: str,
    primary: str,
    citation: str | None = None,
    tree_paths: Collection[str] | None = None,
) -> tuple[str, tuple[str, ...]]:
    """What a manifest at an owner position covers, and the paths outside the pair.

    Coverage is the set of ``applied_files`` paths that are not marked
    ``deleted: true`` (as ``cli._require_applied_manifest_not_shrunk`` counts
    them), resolved for the layout as the existing readers resolve them: a
    root ``.axiom`` manifest lists repository paths; a
    ``<jurisdiction>/.axiom`` manifest lists paths relative to that
    jurisdiction. A historical-root manifest (``.axiom/encoding-manifests/
    <path without the jurisdiction>``) may be a pre-monorepo owner that lists
    paths without the jurisdiction (``statutes/7/2014/a.yaml``): an entry
    that is not a path of the pair and does not start with a jurisdiction
    directory is read under the primary's jurisdiction, as the merge guard's
    old-layout owner reader reads it (``cli._old_layout_owner_coverage``). The
    pair is the primary and its companion.

    - ``exact``: covers at least one path of the pair and nothing else;
    - ``partial``: covers a path of the pair and other paths (returned);
    - ``unrelated``: covers no path of the pair (for example a manifest of
      another jurisdiction's module that names it by its full path);
    - ``ambiguous``: a historical-root manifest that names a path of the pair
      only through a jurisdiction-relative entry, and is not beyond doubt
      this module's owner: its ``citation`` is not exactly ``citation`` (or
      ``citation`` is not given), or the base tree (``tree_paths``, every
      path of it; not given counts as unknown) holds another file at that
      relative path, at the repository root or under another jurisdiction
      (two candidate modules; those paths are returned). Refused: superseding
      it could retire another module's owner, and leaving it would leave a
      second owner that the merge guard counts for this module;
    - ``unreadable``: not strict UTF-8 JSON, not an object, no
      ``applied_files`` list, or an entry without a string ``path``. Refused
      in every layout: a manifest whose coverage cannot be read may also claim
      other files, so superseding it whole could retire an unrelated claim.

    ``reviewed_replacement_receipt.covers_pair`` reads an owner position with
    the same paths; a test keeps the two in agreement.
    """
    _require_enabled()
    if layout not in LAYOUTS:
        raise AdmissionError("unknown owner manifest layout")
    try:
        payload = _strict_json(raw)
    except (UnicodeDecodeError, ValueError, RecursionError):
        return COVERAGE_UNREADABLE, ()
    entries = payload.get("applied_files") if isinstance(payload, dict) else None
    if not isinstance(entries, list):
        return COVERAGE_UNREADABLE, ()
    jurisdiction = primary.split("/", 1)[0]
    prefix = jurisdiction + "/" if layout == LAYOUT_JURISDICTION else ""
    pair = {primary, primary.removesuffix(".yaml") + ".test.yaml"}
    covered = set()
    relative = {}  # resolved path -> the entry as written
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            return COVERAGE_UNREADABLE, ()
        if entry.get("deleted") is True:
            continue
        path = entry["path"]
        if (
            layout == LAYOUT_HISTORICAL_ROOT
            and path not in pair
            and not _JURISDICTION_PART.fullmatch(path.split("/", 1)[0])
        ):
            relative[f"{jurisdiction}/{path}"] = path
            path = f"{jurisdiction}/{path}"
        covered.add(prefix + path)
    if not covered & pair:
        return COVERAGE_UNRELATED, ()
    named_relatively = sorted(set(relative) & pair)
    if named_relatively:
        if citation is None or payload.get("citation") != citation:
            return COVERAGE_AMBIGUOUS, ()
        if tree_paths is None:
            return COVERAGE_AMBIGUOUS, ()
        present = frozenset(tree_paths)
        others_jurisdictions = sorted(
            {
                path.split("/", 1)[0]
                for path in present
                if "/" in path
                and path.split("/", 1)[0] != jurisdiction
                and _JURISDICTION_PART.fullmatch(path.split("/", 1)[0])
            }
        )
        rivals = sorted(
            candidate
            for resolved in named_relatively
            for candidate in [
                relative[resolved],
                *(f"{other}/{relative[resolved]}" for other in others_jurisdictions),
            ]
            if candidate in present
        )
        if rivals:
            return COVERAGE_AMBIGUOUS, tuple(rivals)
    others = tuple(sorted(covered - pair))
    return (COVERAGE_PARTIAL if others else COVERAGE_EXACT), others


def ambiguous_owner_refusal(path: str, rivals: Sequence[str]) -> str:
    """The refusal of a manifest whose coverage is ``ambiguous``."""
    return (
        f"owner manifest {path} names this module only through paths without "
        "the jurisdiction (a pre-monorepo owner), and it is not this module's "
        "owner beyond doubt: "
        + (
            f"another file has the same relative path ({', '.join(rivals)})"
            if rivals
            else "its citation is not exactly the citation of the replaced "
            "module, or no citation or no base tree is known"
        )
        + "; a replacement can neither supersede it nor leave it"
    )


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
    pin_cascade: Mapping[str, object] | None = None,
) -> dict:
    """The record of one admitted replacement. Authorizes no signing.

    With ``pin_cascade`` (only while the pin cascade switch is on) the record
    is v3: v2 plus the derived pinners and each pinner's owner census
    (``pin_cascade_record``).

    ``predecessor`` is the authority the receipt binds: the base commit and
    the old primary and companion digests read from it, plus the owners to
    supersede (``owners``: coverage ``exact`` only; evidence only) and the manifests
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
            or item["coverage"] != COVERAGE_EXACT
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
    if pin_cascade is not None:
        if not _cascade_enabled():
            raise AdmissionError("reviewed replacement pin cascade is switched off")
        problems = pin_cascade_record_problems(pin_cascade, rulespec_path)
        if problems:
            raise AdmissionError("; ".join(problems))
    record = {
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
    if pin_cascade is not None:
        record["pin_cascade"] = json.loads(json.dumps(pin_cascade))
        record["schema"] = RECORD_SCHEMA_V3
    return record


_CASCADE_OWNER_KEYS: Final = frozenset(
    {"path", "layout", "blob_sha", "sha256", "size", "evidence", "owner_class"}
)
_CASCADE_IGNORED_KEYS: Final = frozenset(
    {"path", "layout", "blob_sha", "sha256", "size"}
)
_EVIDENCE_TEXT = re.compile(r"[A-Za-z0-9._:/@+=; -]{1,1000}")


def pin_cascade_record_problems(record: object, primary: str) -> list[str]:
    """The exact shape of a v3 record's ``pin_cascade``."""
    from . import reviewed_replacement_pin_cascade as pin_cascade

    if not isinstance(record, dict) or set(record) != {"schema", "pinners", "owners"}:
        return ["record pin_cascade does not have the exact fields"]
    if record["schema"] != pin_cascade.CASCADE_SCHEMA:
        return ["record pin_cascade schema is unknown"]
    pinners = record["pinners"]
    shaped = {
        "schema": pin_cascade.CASCADE_SCHEMA,
        "pinners": pinners,
        "preexisting_stale": [],
        "guarded": [],
        "owners": [
            {
                "pinner_path": item.get("pinner_path"),
                "companion_sha256": item.get("companion_sha256"),
                "prior_owner_class": item.get("prior_owner_class"),
                "superseded_manifests": [
                    {
                        "path": owner.get("path"),
                        "sha256": owner.get("sha256"),
                        "layout": owner.get("layout"),
                        "evidence": owner.get("evidence"),
                        "owner_class": owner.get("owner_class"),
                    }
                    for owner in item.get("superseded_manifests") or []
                    if isinstance(owner, dict)
                ],
                "ignored_at_position": [
                    {"path": entry.get("path"), "sha256": entry.get("sha256")}
                    for entry in item.get("ignored_at_position") or []
                    if isinstance(entry, dict)
                ],
            }
            for item in record["owners"]
            if isinstance(item, dict)
        ]
        if isinstance(record["owners"], list)
        else None,
        "neutral": [
            {
                "path": item.get("path"),
                "outcome": "artifact:" + "0" * 64,
                "unrelated_stale_pins": 0,
            }
            for item in pinners
            if isinstance(item, dict)
        ]
        if isinstance(pinners, list)
        else None,
        # Admission runs no engine: the gate's record exists only in the receipt.
        "engine_gate": {
            "validation_engine_commit": "0" * 40,
            "stub_steps": [],
            "environment": [],
            "importers": [],
        },
    }
    problems = [
        str(item) for item in pin_cascade.cascade_record_issues(shaped, "record")
    ]
    for item in record["owners"] if isinstance(record["owners"], list) else []:
        if not isinstance(item, dict) or set(item) != {
            "pinner_path",
            "companion_sha256",
            "superseded_manifests",
            "ignored_at_position",
            "prior_owner_class",
        }:
            problems.append("record pin_cascade owner entry is malformed")
            continue
        if item["pinner_path"] in {
            primary,
            primary.removesuffix(".yaml") + ".test.yaml",
        }:
            problems.append("record pin_cascade names the primary as a pinner")
        for owner in item["superseded_manifests"] or []:
            if (
                not isinstance(owner, dict)
                or set(owner) != _CASCADE_OWNER_KEYS
                or not _SHA1.fullmatch(str(owner["blob_sha"]))
                or type(owner["size"]) is not int
                or not _EVIDENCE_TEXT.fullmatch(str(owner["evidence"]))
            ):
                problems.append("record pin_cascade superseded owner is malformed")
        for entry in item["ignored_at_position"] or []:
            if (
                not isinstance(entry, dict)
                or set(entry) != _CASCADE_IGNORED_KEYS
                or not _SHA1.fullmatch(str(entry["blob_sha"]))
                or type(entry["size"]) is not int
            ):
                problems.append("record pin_cascade ignored owner is malformed")
    return problems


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
            owner["raw"],
            layout=owner["layout"],
            primary=primary,
            citation=selector.citation,
            tree_paths=base_entries,
        )
        if coverage == COVERAGE_AMBIGUOUS:
            raise AdmissionError(ambiguous_owner_refusal(owner["path"], others))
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
        if coverage != COVERAGE_EXACT:
            # Unreadable (or any unknown class): its coverage, and so what a
            # whole-manifest supersession would retire, cannot be known.
            raise AdmissionError(
                f"owner manifest {owner['path']} cannot be read for coverage "
                f"({coverage}); a replacement cannot supersede it whole"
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

    extra = sorted(
        item["filename"]
        for item in files
        if item["filename"] not in {primary, companion, INDEX_PATH}
    )
    pin_cascade = (
        _admit_pin_cascade(
            fetch,
            selector,
            root=root,
            base=base,
            base_tree=base_tree,
            head_tree=head_tree,
            base_entries=base_entries,
            head_entries=head_entries,
            old_primary=old_primary,
            new_primary=new_primary,
            extra=extra,
        )
        if extra
        else None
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
        pin_cascade=pin_cascade,
    )


def _admit_pin_cascade(
    fetch: Callable[[str], object],
    selector: ReplacementSelector,
    *,
    root: str,
    base: str,
    base_tree: dict,
    head_tree: dict,
    base_entries: Mapping[str, Mapping],
    head_entries: Mapping[str, Mapping],
    old_primary: bytes,
    new_primary: bytes,
    extra: Sequence[str],
) -> dict:
    """The derived pin cascade of the PR's other changed modules, or refuse.

    Only reached with the pin cascade switch on (the scope check refuses any
    other changed path otherwise). From the base and head bytes of the
    primary and of each other changed module, the cascade is derived by
    code (``reviewed_replacement_pin_cascade.derive_cascade``): each other
    module must be a pinner whose head bytes are exactly its derived pin
    refresh, and every name it imports must keep its meaning. Whether the
    PR holds every pinner of the whole tree is checked by the signing run,
    which derives the cascade from the complete base tree and refuses unless
    it equals this record. Each pinner's owner census is read like the
    primary's.
    """
    from . import reviewed_replacement_pin_cascade as pin_cascade
    from .reviewed_replacement_receipt import evidence_label

    if not _cascade_enabled():
        raise AdmissionError(pin_cascade.SWITCHED_OFF)
    primary = selector.rulespec_path
    base_files = {primary: old_primary}
    head_files = {}
    for path in extra:
        base_files[path] = _read_blob(
            fetch, root, path, base, base_entries[path], max_bytes=MAX_MODULE_BYTES
        )
        head_files[path] = _read_blob(
            fetch,
            root,
            path,
            selector.head,
            head_entries[path],
            max_bytes=MAX_MODULE_BYTES,
        )
    try:
        cascade = pin_cascade.derive_cascade(base_files, primary, new_primary)
        problems = pin_cascade.candidate_issues(
            cascade,
            changed_paths=extra,
            candidate_bytes=head_files.get,
            admitted_paths=(),
        )
        semantic, _guarded = pin_cascade.semantic_issues(
            base_files, cascade, new_primary=new_primary
        )
    except pin_cascade.PinCascadeError as exc:
        raise AdmissionError(str(exc)) from exc
    if problems or semantic:
        raise AdmissionError("; ".join(str(item) for item in [*problems, *semantic]))
    owners = []
    for pinner in cascade.pinners:
        companion = pinner.path.removesuffix(".yaml") + ".test.yaml"
        companion_sha256 = None
        if companion in base_entries:
            if (
                head_entries.get(companion, {}).get("sha")
                != base_entries[companion]["sha"]
            ):
                raise AdmissionError(f"pin cascade changes the companion {companion}")
            companion_sha256 = hashlib.sha256(
                _read_blob(
                    fetch,
                    root,
                    companion,
                    base,
                    base_entries[companion],
                    max_bytes=MAX_MODULE_BYTES,
                )
            ).hexdigest()
        elif companion in head_entries:
            raise AdmissionError(f"pin cascade adds the companion {companion}")
        superseded = []
        ignored = []
        for owner in predecessor_census(
            fetch, selector.repository, base, pinner.path, base_tree=base_tree
        ):
            collision = _case_collision_issue((owner["path"],), head_tree)
            if collision is not None:
                raise AdmissionError(collision)
            # No citation of a pinner is admitted here, so a pre-monorepo
            # owner that names a pinner only by a relative path is ambiguous.
            coverage, others = owner_coverage(
                owner["raw"],
                layout=owner["layout"],
                primary=pinner.path,
                citation=None,
                tree_paths=base_entries,
            )
            if coverage == COVERAGE_AMBIGUOUS:
                raise AdmissionError(
                    f"pinner {pinner.path}: "
                    + ambiguous_owner_refusal(owner["path"], others)
                )
            entry = {
                "path": owner["path"],
                "layout": owner["layout"],
                "blob_sha": owner["blob_sha"],
                "sha256": owner["sha256"],
                "size": owner["size"],
            }
            if coverage == COVERAGE_UNRELATED:
                ignored.append(entry)
            elif coverage == COVERAGE_EXACT:
                superseded.append(
                    entry
                    | {
                        "evidence": evidence_label(owner["raw"]),
                        "owner_class": pin_cascade.owner_class(owner["raw"]),
                    }
                )
            elif coverage == COVERAGE_PARTIAL:
                raise AdmissionError(
                    f"owner manifest {owner['path']} of pinner {pinner.path} also "
                    f"covers {', '.join(others)}; a pin refresh cannot retire it whole"
                )
            else:
                raise AdmissionError(
                    f"owner manifest {owner['path']} of pinner {pinner.path} cannot "
                    f"be read for coverage ({coverage})"
                )
        canonical = _owner_manifest_candidates(pinner.path)[0]
        if any(item["path"] == canonical for item in ignored):
            raise AdmissionError(
                f"the canonical owner position of pinner {pinner.path} holds a "
                "manifest of another module"
            )
        refused = pin_cascade.owner_class_issues(pinner.path, superseded)
        if refused:
            raise AdmissionError("; ".join(str(item) for item in refused))
        owners.append(
            {
                "companion_sha256": companion_sha256,
                "prior_owner_class": pin_cascade.prior_owner_class(superseded),
                "ignored_at_position": sorted(ignored, key=lambda item: item["path"]),
                "pinner_path": pinner.path,
                "superseded_manifests": sorted(
                    superseded, key=lambda item: item["path"]
                ),
            }
        )
    return {
        "owners": owners,
        "pinners": cascade.pinner_records(),
        "schema": pin_cascade.CASCADE_SCHEMA,
    }


# --- Writer re-verification ----------------------------------------------------
#
# The writer verifies the attested admission again before it signs, twice.
# Of the reads of ``verify_replacement_candidate`` only four can change while
# a signing run is open: the pull request (read first and again last), the
# main ref and the candidate branch ref. Every other read names an immutable
# object by its id: the comparison of the two commits, the PR's file list at
# that exact head and base (the PR read checks both), the two trees and the
# blobs. The root provisioner read those from GitHub in full and attested the
# record they give. The writer's re-verification runs the same verifier, with
# every check, but serves those reads from its own checkout of the candidate
# (``local_immutable_reader``), as the new-module lane rereads only mutable
# state (docs/reviewed-pr-promotion.md, "Reviewed replacement (inactive)",
# "Read budget"). The rebuilt record must equal the attested one.
LIVE_REREADS: Final = 4
# GitHub's own bound for one blob read; a blob over it cannot be read there.
_LOCAL_BLOB_BOUND: Final = 100 * 1024 * 1024


# One local Git command; the network reads it replaces had their own bounds.
_LOCAL_GIT_SECONDS: Final = 300


def _local_git(repo: Path, *arguments: str) -> subprocess.CompletedProcess:
    # The writer's ``git``: in the protected runtime, the trusted Git wrapper,
    # which admits exactly these command forms and runs Git without replace
    # refs, grafts or lazy fetches (GIT_NO_REPLACE_OBJECTS, GIT_GRAFT_FILE,
    # GIT_NO_LAZY_FETCH), so a commit or tree lists what its id names. Only
    # blobs are re-hashed by the verifier.
    try:
        return subprocess.run(
            ["git", "-C", str(repo), *arguments],
            capture_output=True,
            check=False,
            timeout=_LOCAL_GIT_SECONDS,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise AdmissionError(
            f"the checkout cannot run git {arguments[0]}: {type(exc).__name__}"
        ) from exc


def local_immutable_reader(
    repo: Path, *, repository: str, pr: int, base: str, head: str
) -> Callable[[str], object]:
    """GitHub's answer for the immutable reads of one admission, from Git.

    Only the objects of the admission of ``base`` and ``head`` are served,
    as the JSON that the GitHub API gives for them and that the verifier
    reads: the comparison ``base...head``, the pages of the PR's file list,
    the recursive tree of either commit, and a blob listed in either tree.
    Any other path refuses, so a moved PR base or head cannot be read here.
    The file list is the tree delta of the two commits, which is what the
    verifier requires GitHub's lists to equal. Under the trusted Git wrapper
    nothing is read from the network and no replace ref or graft applies.
    Each tree and the delta are listed once per reader.
    """
    _require_enabled()
    if not re.fullmatch(r"TheAxiomFoundation/rulespec-[a-z]{2}", str(repository)):
        raise AdmissionError("invalid replacement repository")
    if type(pr) is not int or pr <= 0:
        raise AdmissionError("invalid candidate PR number")
    for value in (base, head):
        if not isinstance(value, str) or not _SHA1.fullmatch(value):
            raise AdmissionError("base and head must be exact commits")
    root = "/repos/" + repository
    files_path = re.compile(
        re.escape(f"{root}/pulls/{pr}/files") + r"\?per_page=100&page=([1-9][0-9]?)"
    )
    blob_path = re.compile(re.escape(f"{root}/git/blobs/") + r"([0-9a-f]{40})")
    trees: dict[str, dict] = {}

    def tree(commit: str) -> dict:
        if commit not in trees:
            listed = _local_git(
                repo, "ls-tree", "-r", "-t", "-l", "-z", "--full-tree", commit
            )
            if listed.returncode != 0:
                raise AdmissionError(
                    f"the checkout cannot list the tree of {commit[:12]}"
                )
            entries = []
            for item in filter(None, listed.stdout.split(b"\0")):
                meta, tab, name = item.partition(b"\t")
                fields = meta.split()
                try:
                    path = name.decode("utf-8")
                    mode, kind, sha, size = (field.decode("ascii") for field in fields)
                except (UnicodeDecodeError, ValueError) as exc:
                    raise AdmissionError(
                        f"the checkout lists an unreadable entry in {commit[:12]}"
                    ) from exc
                if tab != b"\t" or not _SHA1.fullmatch(sha):
                    raise AdmissionError(
                        f"the checkout lists an unreadable entry in {commit[:12]}"
                    )
                entry: dict[str, object] = {
                    "path": path,
                    "mode": mode,
                    "type": kind,
                    "sha": sha,
                }
                if kind == "blob":
                    if not size.isdigit():
                        raise AdmissionError(
                            f"the checkout lists an unreadable entry in {commit[:12]}"
                        )
                    entry["size"] = int(size)
                entries.append(entry)
            trees[commit] = {"sha": commit, "truncated": False, "tree": entries}
        return trees[commit]

    def leaves(commit: str) -> dict[str, tuple]:
        return {
            str(entry["path"]): (entry["type"], entry["mode"], entry["sha"])
            for entry in tree(commit)["tree"]
            if entry["type"] != "tree"
        }

    def delta() -> list[dict]:
        old, new = leaves(base), leaves(head)
        changed = []
        for path in sorted(old.keys() | new.keys()):
            if old.get(path) == new.get(path):
                continue
            status = (
                "added"
                if path not in old
                else "removed"
                if path not in new
                else "modified"
            )
            changed.append({"filename": path, "status": status})
        return changed

    def read(path: str) -> object:
        if path == f"{root}/compare/{base}...{head}":
            ancestor = _local_git(repo, "merge-base", "--is-ancestor", base, head)
            if ancestor.returncode not in (0, 1):
                raise AdmissionError("the checkout cannot compare the candidate")
            if ancestor.returncode == 1:
                return {"status": "diverged", "merge_base_commit": {"sha": None}}
            return {
                "status": "identical" if base == head else "ahead",
                "merge_base_commit": {"sha": base},
                "files": delta(),
            }
        page = files_path.fullmatch(path)
        if page is not None:
            first = (int(page.group(1)) - 1) * 100
            return delta()[first : first + 100]
        for commit in (base, head):
            if path == f"{root}/git/trees/{commit}?recursive=1":
                return json.loads(json.dumps(tree(commit)))
        listed_blob = blob_path.fullmatch(path)
        if listed_blob is not None:
            sha = listed_blob.group(1)
            sizes = {
                entry["sha"]: entry["size"]
                for commit in (base, head)
                for entry in tree(commit)["tree"]
                if entry["type"] == "blob"
            }
            if sha not in sizes:
                raise AdmissionError(
                    f"blob {sha[:12]} is not in a tree of this admission"
                )
            if sizes[sha] > _LOCAL_BLOB_BOUND:
                raise AdmissionError(f"blob {sha[:12]} exceeds the blob read bound")
            raw = _local_git(repo, "cat-file", "blob", sha)
            if raw.returncode != 0:
                raise AdmissionError(f"the checkout cannot read blob {sha[:12]}")
            return {
                "sha": sha,
                "size": len(raw.stdout),
                "encoding": "base64",
                "content": base64.b64encode(raw.stdout).decode("ascii"),
            }
        raise AdmissionError(
            "the writer's re-verification reads no such immutable object: " + path
        )

    return read


def reverify_replacement_candidate(
    selector: ReplacementSelector,
    record: Mapping[str, object],
    *,
    checkout: Path,
    fetch: Callable[[str], object] | None = None,
) -> Mapping[str, object]:
    """The writer's live re-verification of an attested admission, or refuse.

    ``verify_replacement_candidate`` runs whole, with every check. Its reads
    of the pull request and of the main and candidate branch refs go to
    GitHub (``fetch``, by default ``github_json``; ``LIVE_REREADS`` reads).
    Its reads of the objects named by id go to ``checkout``, the writer's
    checkout of the candidate, for the base of the attested ``record`` and
    the selector's head only. The record it rebuilds must equal ``record``:
    the same base, head, PR, digests of every byte read and owner census.
    """
    _require_enabled()
    if not isinstance(selector, ReplacementSelector):
        raise AdmissionError("replacement selector is not a replacement selector")
    if (
        not isinstance(record, Mapping)
        or record.get("candidate_commit") != selector.head
    ):
        raise AdmissionError("attested replacement record is not for this head")
    live = github_json if fetch is None else fetch
    immutable = local_immutable_reader(
        Path(checkout),
        repository=selector.repository,
        pr=selector.pr,
        base=str(record.get("base_commit")),
        head=selector.head,
    )
    root = "/repos/" + selector.repository
    mutable = {
        f"{root}/pulls/{selector.pr}",
        root + "/git/ref/heads/main",
        root + "/git/ref/heads/" + urllib.parse.quote(selector.branch, safe=""),
    }

    def read(path: str) -> object:
        return live(path) if path in mutable else immutable(path)

    if verify_replacement_candidate(selector, fetch=read) != record:
        raise AdmissionError("reviewed replacement admission is no longer current")
    return record
