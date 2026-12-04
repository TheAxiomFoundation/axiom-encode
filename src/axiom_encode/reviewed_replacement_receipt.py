"""The signed receipt of a reviewed same-path RuleSpec replacement.

INACTIVE. ``REVIEWED_REPLACEMENT_RECEIPT_ENABLED`` is ``False``. While it is
not exactly ``True``, no reader in ``cli`` calls this module and the field
below is an unsupported field of the reviewed-candidate v5 manifest, refused
with the error that the readers give today.

Design basis (owner decision, 2026-12-01): the
bytes on protected main are the authority for the predecessor. The receipt
binds those exact bytes by digest. An existing owner manifest of any class
(verified v5, legacy v1 manual or generated, deterministic-repair,
codex-manual, manual-apply-manifest) or no owner at all is evidence only, and
the receipt supersedes it.

Form. The receipt is one more signed field, ``reviewed_replacement``, of the
ordinary reviewed-candidate v5 manifest (tool
``axiom-encode promote-reviewed-candidate``) at the canonical owner path
``.axiom/encoding-manifests/<path>.json``. It is not a separate file: one
owner record names the path, and the readers that already verify, count and
classify a reviewed-candidate manifest need no new tool. The readers check
the field only where the field adds a claim:

- ``binding_issues``: the field is internally exact and agrees with the
  signed payload around it (citation, candidate commit, applied files,
  validator identity). It needs no base, so it runs in every guard mode.
- ``base_issues``: at the guard's base commit, the predecessor primary and
  companion have the recorded old digests, the owner census over the three
  manifest layouts equals the recorded superseded owners, and the recorded
  base is an ancestor of the guard's base.
- ``head_issues``: no manifest layout other than the new canonical owner
  names the path in the head tree, and every recorded dependent has its
  recorded bytes.

See ``docs/local-reviewed-replacements.md``, "Slices 3-4".
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path, PurePosixPath
from typing import Callable, Final, Iterable, Mapping

# --- The switch. OFF. ---------------------------------------------------------
#
# A constant on encoder main, read at call time. Turning it on is a reviewed
# change of this line in an encoder version that rulespec-us pins for its
# guard. The writer needs this switch AND the admission switch
# (``reviewed_replacement_admission.REVIEWED_REPLACEMENT_ENABLED``).
REVIEWED_REPLACEMENT_RECEIPT_ENABLED: Final[bool] = False
SWITCHED_OFF: Final = "reviewed replacement receipt is switched off"

BINDING_FIELD: Final = "reviewed_replacement"
BINDING_SCHEMA: Final = "axiom-encode/reviewed-rulespec-replacement/v1"
# The tool of the manifest that carries the field. Equal to
# ``cli.APPLIED_ENCODING_REVIEWED_CANDIDATE_TOOL`` (a test pins it); defined
# here so that this module does not import the CLI.
TOOL: Final = "axiom-encode promote-reviewed-candidate"
MANIFEST_DIR: Final = ".axiom/encoding-manifests"
LAYOUT_CANONICAL: Final = "canonical"
LAYOUT_JURISDICTION: Final = "jurisdiction"
LAYOUT_HISTORICAL_ROOT: Final = "historical-root"
LAYOUTS: Final = (LAYOUT_CANONICAL, LAYOUT_JURISDICTION, LAYOUT_HISTORICAL_ROOT)
FORM_SAME_PATH: Final = "same_path"

_SHA1 = re.compile(r"[0-9a-f]{40}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_REPOSITORY = re.compile(r"TheAxiomFoundation/rulespec-[a-z]{2}")
_EVIDENCE = re.compile(r"[A-Za-z0-9._:/@+ -]{1,200}")
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def is_jurisdiction(name: str) -> bool:
    """The encoder's jurisdiction recognizer (``repo_routing``), for one name.

    ``us``, ``us-az``, ``us-x``: a two-letter country, then hyphenated
    lowercase parts. The same rule that decides a canonical jurisdiction
    content root, so this module never uses a stricter or looser one.
    """
    from .repo_routing import _is_jurisdiction_dir_name

    country = name.split("-", 1)[0]
    return re.fullmatch(r"[a-z]{2}", country) is not None and (
        _is_jurisdiction_dir_name(name, country)
    )


_BINDING_KEYS: Final = frozenset(
    {
        "schema",
        "repository",
        "pr",
        "base_commit",
        "candidate_commit",
        "rulespec_path",
        "predecessor",
        "candidate",
        "admission_record_sha256",
        "replacement_check",
        "dependents",
        "generator",
        "validator",
    }
)
_PREDECESSOR_KEYS: Final = frozenset(
    {
        "primary_sha256",
        "companion_sha256",
        "superseded_manifests",
        "ignored_at_position",
    }
)
_SUPERSEDED_KEYS: Final = frozenset({"path", "sha256", "layout", "evidence"})
_CANDIDATE_KEYS: Final = frozenset({"primary_sha256", "companion_sha256"})
_CHECK_KEYS: Final = frozenset(
    {
        "report_sha256",
        "declared_changes_sha256",
        "form",
        "removed_exports",
        "added_exports",
    }
)
_DEPENDENT_KEYS: Final = frozenset({"path", "sha256", "kind", "companion_sha256"})
_DEPENDENT_KINDS: Final = frozenset({"importer", "program", "co-scoped"})
_IGNORED_KEYS: Final = frozenset({"path", "sha256"})
_GENERATOR_KEYS: Final = frozenset({"identity", "evidence_sha256"})
_VALIDATOR_KEYS: Final = frozenset({"axiom_encode_version", "axiom_encode_commit"})


class ReceiptError(ValueError):
    """A replacement receipt cannot be built."""


def enabled() -> bool:
    """True only when the switch is exactly ``True``."""
    return REVIEWED_REPLACEMENT_RECEIPT_ENABLED is True


def _require_enabled() -> None:
    if not enabled():
        raise ReceiptError(SWITCHED_OFF)


def _digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def canonical_json_sha256(value: object) -> str:
    """The sha256 of sorted-key compact JSON, for records bound by digest."""
    return _digest(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )


def companion_path(primary: str) -> str:
    return primary.removesuffix(".yaml") + ".test.yaml"


def owner_layout_paths(primary: str) -> tuple[str, str, str]:
    """The canonical, jurisdiction and historical-root owner manifest paths.

    The same rule as ``cli._legacy_replacement_base_manifest_path`` and
    ``reviewed_replacement_admission._owner_manifest_candidates`` (a test
    keeps the three equal). Raises ``ValueError`` for a path without a
    jurisdiction and two more parts.
    """
    if (
        not isinstance(primary, str)
        or primary.startswith("/")
        or any(part in {"", ".", ".."} for part in primary.split("/"))
        or PurePosixPath(primary).as_posix() != primary
        or len(PurePosixPath(primary).parts) < 3
        or not primary.endswith(".yaml")
        or primary.endswith(".test.yaml")
    ):
        raise ValueError("replacement primary has no canonical jurisdiction path")
    source = PurePosixPath(primary)
    directory = PurePosixPath(MANIFEST_DIR)
    rest = PurePosixPath(*source.parts[1:])
    return (
        (directory / source).with_suffix(".json").as_posix(),
        (PurePosixPath(source.parts[0]) / directory / rest)
        .with_suffix(".json")
        .as_posix(),
        (directory / rest).with_suffix(".json").as_posix(),
    )


def evidence_label(raw: bytes) -> str:
    """A short, non-authoritative label of one superseded owner's bytes.

    Evidence only: nothing reads it to decide. ``unparsed`` when the bytes
    are not a JSON object.
    """
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeError, ValueError, RecursionError):
        return "unparsed"
    if not isinstance(payload, dict):
        return "unparsed"
    parts = []
    for key in ("schema_version", "tool", "backend", "runner"):
        value = payload.get(key)
        if isinstance(value, str) and _EVIDENCE.fullmatch(value):
            parts.append(f"{key}={value}")
    return "; ".join(parts) or "unlabelled"


# --- Build -------------------------------------------------------------------


def build_binding(
    *,
    repository: str,
    pr: int,
    base_commit: str,
    candidate_commit: str,
    rulespec_path: str,
    old_primary_sha256: str,
    old_companion_sha256: str | None,
    new_primary_sha256: str,
    new_companion_sha256: str,
    superseded_manifests: Iterable[Mapping[str, str]],
    ignored_at_position: Iterable[Mapping[str, str]] = (),
    admission_record_sha256: str,
    replacement_check_report_sha256: str,
    declared_changes_sha256: str | None,
    removed_exports: Iterable[str],
    added_exports: Iterable[str] = (),
    dependents: Iterable[Mapping[str, str]],
    generator: Mapping[str, str],
    axiom_encode_version: str,
    axiom_encode_commit: str,
) -> dict:
    """The ``reviewed_replacement`` field of one replacement manifest."""
    _require_enabled()
    binding = {
        "schema": BINDING_SCHEMA,
        "repository": repository,
        "pr": pr,
        "base_commit": base_commit,
        "candidate_commit": candidate_commit,
        "rulespec_path": rulespec_path,
        "predecessor": {
            "primary_sha256": old_primary_sha256,
            "companion_sha256": old_companion_sha256,
            "ignored_at_position": sorted(
                (
                    {"path": item["path"], "sha256": item["sha256"]}
                    for item in ignored_at_position
                ),
                key=lambda item: item["path"],
            ),
            "superseded_manifests": sorted(
                (dict(item) for item in superseded_manifests),
                key=lambda item: item["path"],
            ),
        },
        "candidate": {
            "primary_sha256": new_primary_sha256,
            "companion_sha256": new_companion_sha256,
        },
        "admission_record_sha256": admission_record_sha256,
        "replacement_check": {
            "report_sha256": replacement_check_report_sha256,
            "declared_changes_sha256": declared_changes_sha256,
            "form": FORM_SAME_PATH,
            "removed_exports": sorted(removed_exports),
            "added_exports": sorted(added_exports),
        },
        "dependents": sorted(
            (dict(item) for item in dependents), key=lambda item: item["path"]
        ),
        "generator": dict(generator),
        "validator": {
            "axiom_encode_version": axiom_encode_version,
            "axiom_encode_commit": axiom_encode_commit,
        },
    }
    problems = _shape_issues(binding)
    if problems:
        raise ReceiptError("; ".join(problems))
    return binding


# --- Read --------------------------------------------------------------------


def _is_sha256(value: object) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _is_sha1(value: object) -> bool:
    return isinstance(value, str) and _SHA1.fullmatch(value) is not None


def _safe_repo_path(value: object) -> bool:
    return (
        isinstance(value, str)
        and 0 < len(value) <= 512
        and not value.startswith("/")
        and PurePosixPath(value).as_posix() == value
        and not any(part in {"", ".", ".."} for part in value.split("/"))
        and value.isascii()
    )


def _shape_issues(binding: object) -> list[str]:
    """The field's own shape; no payload, base or head."""
    if not isinstance(binding, dict) or set(binding) != _BINDING_KEYS:
        return ["reviewed_replacement does not have the exact v1 fields"]
    issues: list[str] = []
    if binding["schema"] != BINDING_SCHEMA:
        issues.append(f"reviewed_replacement schema is not {BINDING_SCHEMA}")
    if not isinstance(binding["repository"], str) or not _REPOSITORY.fullmatch(
        binding["repository"]
    ):
        issues.append("reviewed_replacement repository is not a RuleSpec repository")
    if type(binding["pr"]) is not int or binding["pr"] <= 0:
        issues.append("reviewed_replacement pr is not a positive number")
    for key in ("base_commit", "candidate_commit"):
        if not _is_sha1(binding[key]):
            issues.append(f"reviewed_replacement {key} is not an exact commit")
    if binding["base_commit"] == binding["candidate_commit"]:
        issues.append("reviewed_replacement candidate equals its base")
    primary = binding["rulespec_path"]
    try:
        layouts = owner_layout_paths(primary)
    except ValueError:
        issues.append("reviewed_replacement rulespec_path is not a primary path")
        layouts = ()
    if not _safe_repo_path(primary):
        issues.append("reviewed_replacement rulespec_path is not a safe path")

    predecessor = binding["predecessor"]
    if not isinstance(predecessor, dict) or set(predecessor) != _PREDECESSOR_KEYS:
        issues.append("reviewed_replacement predecessor does not have exact fields")
    else:
        if not _is_sha256(predecessor["primary_sha256"]):
            issues.append("reviewed_replacement predecessor primary digest is invalid")
        if predecessor["companion_sha256"] is not None and not _is_sha256(
            predecessor["companion_sha256"]
        ):
            issues.append(
                "reviewed_replacement predecessor companion digest is invalid"
            )
        owners = predecessor["superseded_manifests"]
        if not isinstance(owners, list):
            issues.append("reviewed_replacement superseded_manifests is not a list")
        else:
            paths = []
            for index, owner in enumerate(owners):
                if not isinstance(owner, dict) or set(owner) != _SUPERSEDED_KEYS:
                    issues.append(
                        f"reviewed_replacement superseded_manifests[{index}] "
                        "does not have exact fields"
                    )
                    continue
                paths.append(owner["path"])
                if owner["path"] not in layouts:
                    issues.append(
                        f"reviewed_replacement superseded owner {owner['path']!r} "
                        "is not an owner layout of the path"
                    )
                elif owner["layout"] != LAYOUTS[layouts.index(owner["path"])]:
                    issues.append(
                        f"reviewed_replacement superseded owner {owner['path']} "
                        "names the wrong layout"
                    )
                if not _is_sha256(owner["sha256"]):
                    issues.append(
                        f"reviewed_replacement superseded owner digest is invalid "
                        f"at index {index}"
                    )
                if not isinstance(owner["evidence"], str) or not (
                    0 < len(owner["evidence"]) <= 1000
                ):
                    issues.append(
                        f"reviewed_replacement superseded owner evidence is invalid "
                        f"at index {index}"
                    )
            if paths != sorted(set(paths)):
                issues.append(
                    "reviewed_replacement superseded_manifests are not sorted "
                    "and distinct"
                )
            ignored = predecessor["ignored_at_position"]
            ignored_paths = []
            if not isinstance(ignored, list):
                issues.append("reviewed_replacement ignored_at_position is not a list")
            else:
                for index, item in enumerate(ignored):
                    if (
                        not isinstance(item, dict)
                        or set(item) != _IGNORED_KEYS
                        or item["path"] not in layouts[1:]
                        or not _is_sha256(item["sha256"])
                    ):
                        issues.append(
                            "reviewed_replacement ignored_at_position"
                            f"[{index}] is invalid"
                        )
                        continue
                    ignored_paths.append(item["path"])
                if ignored_paths != sorted(set(ignored_paths)) or set(
                    ignored_paths
                ) & set(paths):
                    issues.append(
                        "reviewed_replacement ignored_at_position is not sorted, "
                        "distinct and disjoint from the superseded owners"
                    )

    candidate = binding["candidate"]
    if not isinstance(candidate, dict) or set(candidate) != _CANDIDATE_KEYS:
        issues.append("reviewed_replacement candidate does not have exact fields")
    else:
        for key in _CANDIDATE_KEYS:
            if not _is_sha256(candidate[key]):
                issues.append(f"reviewed_replacement candidate {key} is invalid")
        if (
            isinstance(predecessor, dict)
            and predecessor.get("primary_sha256") == candidate["primary_sha256"]
        ):
            issues.append("reviewed_replacement does not change the primary bytes")

    if not _is_sha256(binding["admission_record_sha256"]):
        issues.append("reviewed_replacement admission_record_sha256 is invalid")
    check = binding["replacement_check"]
    if not isinstance(check, dict) or set(check) != _CHECK_KEYS:
        issues.append("reviewed_replacement replacement_check is not exact")
    else:
        if not _is_sha256(check["report_sha256"]):
            issues.append("reviewed_replacement replacement_check report is invalid")
        if check["declared_changes_sha256"] is not None and not _is_sha256(
            check["declared_changes_sha256"]
        ):
            issues.append(
                "reviewed_replacement replacement_check declared changes is invalid"
            )
        for key in ("removed_exports", "added_exports"):
            names = check[key]
            if (
                not isinstance(names, list)
                or names != sorted(set(names))
                or not all(
                    isinstance(name, str) and _IDENTIFIER.fullmatch(name)
                    for name in names
                )
            ):
                issues.append(
                    f"reviewed_replacement replacement_check {key} is invalid"
                )
        if check["form"] != FORM_SAME_PATH:
            issues.append(
                "reviewed_replacement replacement_check form is not same_path"
            )

    dependents = binding["dependents"]
    if not isinstance(dependents, list):
        issues.append("reviewed_replacement dependents is not a list")
    else:
        dependent_paths = []
        for index, item in enumerate(dependents):
            if (
                not isinstance(item, dict)
                or set(item) != _DEPENDENT_KEYS
                or not _safe_repo_path(item["path"])
                or not _is_sha256(item["sha256"])
                or item["kind"] not in _DEPENDENT_KINDS
                or item["path"] == primary
                or not (
                    item["companion_sha256"] is None
                    or _is_sha256(item["companion_sha256"])
                )
                or (item["kind"] == "program" and item["companion_sha256"] is not None)
            ):
                issues.append(f"reviewed_replacement dependents[{index}] is invalid")
                continue
            dependent_paths.append(item["path"])
        if dependent_paths != sorted(set(dependent_paths)):
            issues.append("reviewed_replacement dependents are not sorted and distinct")

    generator = binding["generator"]
    if (
        not isinstance(generator, dict)
        or set(generator) != _GENERATOR_KEYS
        or not isinstance(generator["identity"], str)
        or not _EVIDENCE.fullmatch(generator["identity"])
        or not _is_sha256(generator["evidence_sha256"])
    ):
        issues.append("reviewed_replacement generator is invalid")
    validator = binding["validator"]
    if (
        not isinstance(validator, dict)
        or set(validator) != _VALIDATOR_KEYS
        or not isinstance(validator["axiom_encode_version"], str)
        or not validator["axiom_encode_version"]
        or not _is_sha1(validator["axiom_encode_commit"])
    ):
        issues.append("reviewed_replacement validator is invalid")
    elif isinstance(generator, dict) and generator.get("identity") in {
        "axiom-encode",
        TOOL,
    }:
        # The generator made the bytes; the central encoder validated and
        # signed them. One identity cannot stand for both.
        issues.append("reviewed_replacement generator names the central validator")
    return issues


def binding_issues(
    payload: Mapping[str, object], *, manifest_label: str, manifest_path: str
) -> list[str]:
    """Issues of one manifest's ``reviewed_replacement`` field, or none.

    Needs no base: the field is exact, the manifest sits at the canonical
    owner path of the replaced primary, and the signed payload around the
    field agrees with it (tool, candidate commit, the two applied files and
    their new digests, the validator identity).
    """
    _require_enabled()
    binding = payload.get(BINDING_FIELD)
    issues = [f"{manifest_label} {issue}" for issue in _shape_issues(binding)]
    if issues:
        return issues
    assert isinstance(binding, dict)
    primary = binding["rulespec_path"]
    companion = companion_path(primary)
    if payload.get("tool") != TOOL:
        issues.append(f"{manifest_label} reviewed_replacement is on another tool")
    if manifest_path != owner_layout_paths(primary)[0]:
        issues.append(
            f"{manifest_label} reviewed_replacement is not at the canonical "
            f"owner path of {primary}"
        )
    if payload.get("reviewed_rulespec_ref") != binding["candidate_commit"]:
        issues.append(
            f"{manifest_label} reviewed_replacement candidate commit differs "
            "from reviewed_rulespec_ref"
        )
    applied = payload.get("applied_files")
    expected = {
        primary: binding["candidate"]["primary_sha256"],
        companion: binding["candidate"]["companion_sha256"],
    }
    if not isinstance(applied, list) or len(applied) != 2:
        issues.append(
            f"{manifest_label} reviewed_replacement needs exactly the primary "
            "and its companion as applied files"
        )
    else:
        found = {
            item.get("path"): item.get("sha256")
            for item in applied
            if isinstance(item, dict) and set(item) == {"path", "sha256"}
        }
        if found != expected:
            issues.append(
                f"{manifest_label} reviewed_replacement candidate digests differ "
                "from its applied files"
            )
    git = payload.get("axiom_encode_git")
    validator = binding["validator"]
    if (
        payload.get("axiom_encode_version") != validator["axiom_encode_version"]
        or not isinstance(git, dict)
        or git.get("commit") != validator["axiom_encode_commit"]
    ):
        issues.append(
            f"{manifest_label} reviewed_replacement validator identity differs "
            "from the signing encoder"
        )
    if any(item["path"] == companion for item in binding["dependents"]):
        issues.append(f"{manifest_label} reviewed_replacement lists its companion")
    return issues


# Reader callbacks: ``read`` returns (bytes or None when absent, issues).
ReadBytes = Callable[[str], "tuple[bytes | None, list[str]]"]


def base_issues(
    binding: Mapping[str, object],
    *,
    manifest_label: str,
    read_base: ReadBytes,
    recorded_base_is_ancestor: bool,
) -> list[str]:
    """Issues of the field against the guard's base commit.

    The predecessor primary and companion at the base have the recorded old
    digests; the owner census over the three manifest layouts at the base
    equals the recorded superseded owners, path for path and digest for
    digest (a missing or an extra owner refuses); and the recorded base is
    an ancestor of the guard's base (a merge queue may advance main, but
    only without changing any of these bytes).
    """
    _require_enabled()
    issues: list[str] = []
    if not recorded_base_is_ancestor:
        issues.append(
            f"{manifest_label} reviewed_replacement base is stale: the recorded "
            "base is not an ancestor of this change's base"
        )
    primary = str(binding["rulespec_path"])
    predecessor = binding["predecessor"]
    assert isinstance(predecessor, dict)
    for path, expected, label in (
        (primary, predecessor["primary_sha256"], "primary"),
        (companion_path(primary), predecessor["companion_sha256"], "companion"),
    ):
        raw, faults = read_base(path)
        issues.extend(f"{manifest_label} {fault}" for fault in faults)
        actual = None if raw is None else _digest(raw)
        if not faults and actual != expected:
            issues.append(
                f"{manifest_label} reviewed_replacement predecessor {label} "
                f"digest differs from the bytes of {path} at the base"
            )
    recorded = {
        owner["path"]: owner["sha256"]
        for owner in [
            *predecessor["superseded_manifests"],
            *predecessor["ignored_at_position"],
        ]
    }
    census: dict[str, str] = {}
    for path in owner_layout_paths(primary):
        raw, faults = read_base(path)
        issues.extend(f"{manifest_label} {fault}" for fault in faults)
        if raw is not None:
            census[path] = _digest(raw)
    if census != recorded:
        missing = sorted(set(census) - set(recorded))
        extra = sorted(set(recorded) - set(census))
        changed = sorted(
            path
            for path in set(census) & set(recorded)
            if census[path] != recorded[path]
        )
        issues.append(
            f"{manifest_label} reviewed_replacement superseded owners differ from "
            "the base census"
            + (f"; unrecorded {', '.join(missing)}" if missing else "")
            + (f"; absent {', '.join(extra)}" if extra else "")
            + (f"; changed {', '.join(changed)}" if changed else "")
        )
    return issues


def persistent_issues(
    binding: Mapping[str, object],
    *,
    manifest_label: str,
    manifest_path: str,
    read_head: ReadBytes,
    export_readers: Callable[[str], "dict[str, set[str]]"],
    co_scope_names: Callable[[str], "dict[str, set[str]]"] | None = None,
) -> list[str]:
    """Invariants of an installed receipt, checked in every guard mode.

    No owner layout other than ``manifest_path`` names the primary (read
    explicitly, changed or not); the primary and companion still have the
    receipt's new digests; and no current module or program reads an export
    that the receipt's declared removals removed, unless the current primary
    defines that name again. Recorded dependent bytes are NOT persistent: a
    later reviewed change of a dependent is legitimate.
    """
    _require_enabled()
    issues: list[str] = []
    primary = str(binding["rulespec_path"])
    predecessor = binding["predecessor"]
    assert isinstance(predecessor, dict)
    ignored = {item["path"] for item in predecessor["ignored_at_position"]}
    for path in owner_layout_paths(primary):
        if path == manifest_path:
            continue
        raw, faults = read_head(path)
        issues.extend(f"{manifest_label} {fault}" for fault in faults)
        if raw is None:
            continue
        if path not in ignored:
            issues.append(
                f"{manifest_label} reviewed_replacement leaves superseded owner "
                f"{path} in the head"
            )
        elif covers_pair(raw, path=path, primary=primary) is not False:
            # A manifest of another module may stand at this position, but
            # it must never name this module (or become unreadable).
            issues.append(
                f"{manifest_label} reviewed_replacement manifest {path} at an "
                "owner position now names this module or cannot be read"
            )
    candidate = binding["candidate"]
    assert isinstance(candidate, dict)
    for path, expected in (
        (primary, candidate["primary_sha256"]),
        (companion_path(primary), candidate["companion_sha256"]),
    ):
        raw, faults = read_head(path)
        issues.extend(f"{manifest_label} {fault}" for fault in faults)
        if not faults and (raw is None or _digest(raw) != expected):
            issues.append(
                f"{manifest_label} reviewed_replacement {path} differs from its "
                "signed digest"
            )
    check = binding["replacement_check"]
    assert isinstance(check, dict)
    removed = set(check["removed_exports"])
    if removed:
        try:
            readers = export_readers(primary)
        except (ValueError, OSError) as exc:
            return issues + [
                f"{manifest_label} reviewed_replacement cannot census the "
                f"readers of {primary}: {exc}"
            ]
        for name in sorted(removed & set(readers)):
            issues.append(
                f"{manifest_label} reviewed_replacement removed export {name}, "
                f"which {', '.join(sorted(readers[name]))} still read"
            )
    added = set(check["added_exports"])
    if added and co_scope_names is not None:
        try:
            taken = co_scope_names(primary)
        except (ValueError, OSError) as exc:
            return issues + [
                f"{manifest_label} reviewed_replacement cannot census the "
                f"program scopes of {primary}: {exc}"
            ]
        for name in sorted(added & set(taken)):
            issues.append(
                f"{manifest_label} reviewed_replacement added export {name}, "
                f"which {', '.join(sorted(taken[name]))} also define in a shared "
                "program scope"
            )
    return issues


def installation_issues(
    binding: Mapping[str, object],
    *,
    manifest_label: str,
    read_head: ReadBytes,
    head_closure: Callable[[str], "list[dict]"],
) -> list[str]:
    """Assertions of the change that installs a receipt (PR or diff mode).

    The complete dependent closure recomputed from the head tree (every
    transitive importer and every scoping program, in every jurisdiction)
    equals the recorded one, path and kind, and every recorded dependent has
    its recorded bytes. A dependent added by main or by the same change
    after signing therefore refuses until the replacement is signed again.
    """
    _require_enabled()
    issues: list[str] = []
    dependents = binding["dependents"]
    assert isinstance(dependents, list)
    try:
        closure = head_closure(str(binding["rulespec_path"]))
    except (ValueError, OSError) as exc:
        return [
            f"{manifest_label} reviewed_replacement cannot recompute its "
            f"dependents: {exc}"
        ]
    recorded = {(item["path"], item["kind"]) for item in dependents}
    current = {(item["path"], item["kind"]) for item in closure}
    if recorded != current:
        missing = sorted(f"{path} ({kind})" for path, kind in current - recorded)
        extra = sorted(f"{path} ({kind})" for path, kind in recorded - current)
        issues.append(
            f"{manifest_label} reviewed_replacement dependents differ from the "
            "head closure"
            + (f"; unrecorded {', '.join(missing)}" if missing else "")
            + (f"; no longer dependent {', '.join(extra)}" if extra else "")
        )
    for item in dependents:
        raw, faults = read_head(item["path"])
        issues.extend(f"{manifest_label} {fault}" for fault in faults)
        if not faults and (raw is None or _digest(raw) != item["sha256"]):
            issues.append(
                f"{manifest_label} reviewed_replacement dependent {item['path']} "
                "changed after validation"
            )
        if item["kind"] == "program":
            continue
        # Validation ran the dependent's companion tests too: a test added
        # or changed after signing was never run against the new bytes.
        companion = companion_path(item["path"])
        raw, faults = read_head(companion)
        issues.extend(f"{manifest_label} {fault}" for fault in faults)
        if (
            not faults
            and (None if raw is None else _digest(raw)) != item["companion_sha256"]
        ):
            issues.append(
                f"{manifest_label} reviewed_replacement dependent companion "
                f"{companion} changed after validation"
            )
    predecessor = binding["predecessor"]
    assert isinstance(predecessor, dict)
    for item in predecessor["ignored_at_position"]:
        raw, faults = read_head(item["path"])
        issues.extend(f"{manifest_label} {fault}" for fault in faults)
        if not faults and (raw is None or _digest(raw) != item["sha256"]):
            issues.append(
                f"{manifest_label} reviewed_replacement ignored manifest "
                f"{item['path']} changed in the installing change"
            )
    return issues


def covers_pair(raw: bytes, *, path: str, primary: str) -> bool | None:
    """Whether a manifest's live ``applied_files`` name the primary or companion.

    Paths are read for the manifest's layout as the existing readers read
    them (a ``<jurisdiction>/.axiom`` manifest lists jurisdiction-relative
    paths). ``None`` when it cannot be read. The same rule as
    ``reviewed_replacement_admission.owner_coverage``.
    """
    try:
        payload = strict_loads(raw)
    except (UnicodeError, ValueError, RecursionError):
        return None
    entries = payload.get("applied_files") if isinstance(payload, dict) else None
    if not isinstance(entries, list):
        return None
    layouts = owner_layout_paths(primary)
    prefix = primary.split("/", 1)[0] + "/" if path == layouts[1] else ""
    covered = set()
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            return None
        if entry.get("deleted") is not True:
            covered.add(prefix + entry["path"])
    return bool(covered & {primary, companion_path(primary)})


# --- Dependents --------------------------------------------------------------


def _program_jurisdiction(program: object, spec_relative: PurePosixPath) -> str:
    name = program.get("program") if isinstance(program, dict) else None
    if isinstance(name, str) and is_jurisdiction(name.split("/", 1)[0]):
        return name.split("/", 1)[0]
    return spec_relative.parts[1] if len(spec_relative.parts) > 2 else ""


# --- The admissible shape of a replacement (first version) -------------------
#
# FAIL CLOSED. A first-version replacement is admissible only when all hold:
#
# 1. One module is replaced at its own path, with its companion.
# 2. Every module that the traversal reaches (importers at any depth, and
#    every module of a program scope that holds the primary, with its
#    recursive imports) is a module file in a recognized jurisdiction that
#    loads and parses; anything unresolved refuses. An import never resolves
#    to "no imports".
# 3. No importer at any depth is outside the primary's jurisdiction (overlay
#    validation covers that jurisdiction only).
# 4. No program of the primary's country lacks an explicit scope: the
#    composer discovers such a program's modules itself, and the encoder
#    cannot call that discovery, so it could include the primary unseen.
# 5. No program whose resolved scope holds the primary reads (outputs,
#    transformations) a rule name that the old or the new primary defines,
#    and no other module of that scope reads one by bare name: overlay
#    validation executes importers only, not programs ("unsupported program
#    dependency").
# 6. No added rule takes a name that a resolved scope already defines; no
#    removed rule has a reader.
# 7. Not a composition file; no dependent pins a proof-import hash of the
#    primary (refused as supplemental changes by validation).


def _load_module(repo: Path, path: str, rc) -> object:
    """Load one reached module directly, or refuse."""
    parts = path.split("/")
    if (
        len(parts) < 2
        or not is_jurisdiction(parts[0])
        or not path.endswith(".yaml")
        or path.endswith(".test.yaml")
    ):
        raise rc.ReplacementCheckError(
            f"reached module {path!r} is not in a recognized jurisdiction"
        )
    file = rc._Tree(repo).file(path)
    if file is None:
        raise rc.ReplacementCheckError(
            f"reached module {path} is not a module file of the tree"
        )
    return rc._load_yaml(file, "module")


def _imports_of(repo: Path, path: str, rc, cache: dict) -> set[str]:
    """The module paths one module imports; every target must resolve."""
    if path not in cache:
        payload = _load_module(repo, path, rc)
        targets = set()
        for owner, module, _name in rc._import_targets(
            payload, path.split("/", 1)[0], path
        ):
            if not is_jurisdiction(owner):
                raise rc.ReplacementCheckError(
                    f"{path} imports {owner}:{module}, whose jurisdiction is not "
                    "recognized"
                )
            targets.add(f"{owner}/{module}.yaml")
        cache[path] = targets
    return cache[path]


def _module_inventory(repo: Path) -> list[str]:
    """Every module file under a recognized jurisdiction directory."""
    paths = []
    for top in sorted(repo.iterdir()):
        if not top.is_dir() or top.is_symlink() or not is_jurisdiction(top.name):
            continue
        for file in sorted(top.rglob("*.yaml")):
            if file.name.endswith(".test.yaml"):
                continue
            paths.append(file.relative_to(repo).as_posix())
    return paths


def resolved_program_scopes(
    repo: Path, primary: str, cache: dict | None = None
) -> list[tuple[str, dict, set[str]]]:
    """Every program whose resolved scope holds ``primary``, or refuse.

    The resolved scope of a program is its explicit scope entries plus every
    module they import, recursively, each loaded directly. A program of the
    primary's country without an explicit scope refuses (rule 4). Returns
    (program path, spec, resolved modules). The ONE resolution used by the
    dependent closure, the collision check, the removed-export census and
    the program-dependency refusal, in the writer and in the guard. The
    encoder has no composer scope resolver (axiom-compose is external).
    """
    from . import replacement_check as rc

    repo = Path(repo)
    cache = {} if cache is None else cache
    country = primary.split("-", 1)[0].split("/", 1)[0]
    programs_root = repo / "programs"
    specs = sorted(programs_root.rglob("*.yaml")) if programs_root.is_dir() else []
    result = []
    for spec in specs:
        program = rc._load_yaml(spec, "program spec")
        relative = spec.relative_to(repo).as_posix()
        if not isinstance(program, dict):
            raise rc.ReplacementCheckError(f"program spec is not a mapping: {relative}")
        rc._check_program_shape(program, relative)
        jurisdiction = _program_jurisdiction(program, PurePosixPath(relative))
        if not program.get("scope"):
            if not jurisdiction or jurisdiction.split("-", 1)[0] == country:
                raise rc.ReplacementCheckError(
                    f"{relative} has no explicit scope; the composer discovers "
                    "its modules, so it could include the replaced module"
                )
            continue
        resolved: set[str] = set()
        frontier = list(rc._program_scope_paths(program, spec, repo))
        while frontier:
            module = frontier.pop()
            if module in resolved:
                continue
            resolved.add(module)
            frontier.extend(_imports_of(repo, module, rc, cache))
        if primary in resolved:
            result.append((relative, program, resolved))
    return result


def unsupported_program_dependencies(
    repo: Path, primary: str, names: Iterable[str]
) -> list[str]:
    """Rule 5: program-level readers of the primary's rule names.

    ``names`` are the rule names of the old and the new primary. A program
    whose resolved scope holds the primary and names one of them, or another
    module of that scope (not an importer of the primary, which validation
    executes) that reads one by bare name, is a dependency that overlay
    validation does not execute.
    """
    from . import replacement_check as rc

    repo = Path(repo)
    names = set(names)
    importers = {
        item["path"]
        for item in dependent_closure(repo, primary)
        if item["kind"] == "importer"
    }
    refusals = []
    for relative, program, resolved in resolved_program_scopes(repo, primary):
        read = rc._program_read_names(program) & names
        if read:
            refusals.append(f"{relative} reads {', '.join(sorted(read))}")
        for member in sorted(resolved - importers - {primary}):
            payload = _load_module(repo, member, rc)
            if not isinstance(payload, dict) or not isinstance(
                payload.get("rules"), list
            ):
                continue
            rules = rc._module_rules(payload, member)
            read = (rc._formula_identifiers(rules) - set(rules)) & names
            if read:
                refusals.append(
                    f"{member} (via {relative}) reads {', '.join(sorted(read))} "
                    "by bare name"
                )
    return refusals


def dependent_closure(repo: Path, primary: str) -> list[dict]:
    """Every module and program that depends on ``primary`` in a tree.

    Importers: the transitive importer closure over every module of every
    recognized jurisdiction, each loaded and resolved (rule 2). Programs:
    every program whose resolved scope (``resolved_program_scopes``) holds
    ``primary``. Co-scoped: every other module of those resolved scopes.
    Each entry has ``path``, ``kind`` (``importer``, ``program`` or
    ``co-scoped``) and ``jurisdiction``. Raises ``ValueError`` (a refusal)
    for anything it cannot load, parse or resolve.
    """
    from . import replacement_check as rc

    repo = Path(repo)
    cache: dict[str, set[str]] = {}
    imports = {
        path: _imports_of(repo, path, rc, cache) for path in _module_inventory(repo)
    }
    if primary not in imports:
        raise rc.ReplacementCheckError(f"{primary} is not a module of the tree")
    closure = {primary}
    frontier = [primary]
    while frontier:
        target = frontier.pop()
        for module, targets in imports.items():
            if target in targets and module not in closure:
                closure.add(module)
                frontier.append(module)
    entries = [
        {"path": path, "kind": "importer", "jurisdiction": path.split("/", 1)[0]}
        for path in sorted(closure - {primary})
    ]
    co_scoped: set[str] = set()
    for relative, program, resolved in resolved_program_scopes(repo, primary, cache):
        entries.append(
            {
                "path": relative,
                "kind": "program",
                "jurisdiction": _program_jurisdiction(program, PurePosixPath(relative)),
            }
        )
        co_scoped.update(resolved)
    for path in sorted(co_scoped - closure):
        entries.append(
            {"path": path, "kind": "co-scoped", "jurisdiction": path.split("/", 1)[0]}
        )
    return entries


def foreign_dependents(primary: str, closure: Iterable[Mapping[str, str]]) -> list[str]:
    """Dependents outside the primary's jurisdiction, at any depth.

    Overlay validation covers the primary's jurisdiction only, so the writer
    refuses these. A program is foreign when its ``program:`` id names
    another jurisdiction; its ``programs/`` path says nothing about that.
    """
    jurisdiction = primary.split("/", 1)[0]
    return sorted(
        f"{item['path']} ({item['kind']}, {item['jurisdiction']})"
        for item in closure
        if item["jurisdiction"] != jurisdiction and item["kind"] != "co-scoped"
    )


def export_readers(repo: Path, primary: str) -> dict[str, set[str]]:
    """{rule name of no current definition: readers} for ``primary``.

    Readers are modules that import ``primary`` (a named import, or a whole
    import whose formulas name the identifier) and programs that scope it
    (every name the spec names). Names the current primary defines are left
    out. Raises ``ValueError`` for anything it cannot parse or resolve.
    """
    from . import replacement_check as rc

    repo = Path(repo)
    jurisdiction, module = rc._anchor(primary)
    current = repo / primary
    defined = (
        set(rc._module_rules(rc._load_yaml(current, "replaced module"), primary))
        if current.is_file()
        else set()
    )
    readers: dict[str, set[str]] = {}
    for relative in _module_inventory(repo):
        if relative == primary:
            continue
        payload = _load_module(repo, relative, rc)
        targets = [
            target
            for target in rc._import_targets(
                payload, relative.split("/", 1)[0], relative
            )
            if target[:2] == (jurisdiction, module)
        ]
        names = {name for *_, name in targets if name is not None}
        if any(name is None for *_, name in targets) and isinstance(
            payload.get("rules"), list
        ):
            rules = rc._module_rules(payload, relative)
            names |= rc._formula_identifiers(rules) - set(rules)
        for name in names:
            readers.setdefault(name, set()).add(relative)
    for relative, program, resolved in resolved_program_scopes(repo, primary):
        for name in rc._program_read_names(program):
            readers.setdefault(name, set()).add(relative)
        # A module of the resolved scope reads by bare name what the
        # composer binds.
        for member in sorted(resolved - {primary}):
            payload = _load_module(repo, member, rc)
            if not isinstance(payload, dict) or not isinstance(
                payload.get("rules"), list
            ):
                continue
            rules = rc._module_rules(payload, member)
            for name in rc._formula_identifiers(rules) - set(rules):
                readers.setdefault(name, set()).add(f"{member} (via {relative})")
    return {name: found for name, found in readers.items() if name not in defined}


def co_scope_names(repo: Path, primary: str) -> dict[str, set[str]]:
    """{name: definers} in every program scope that holds ``primary``.

    The names that ``replacement_check`` treats as taken: transformations
    of each scoping program and rules of each other module of its scope.
    A rule the replacement added must not take one of them.
    """
    from . import replacement_check as rc

    repo = Path(repo)
    taken: dict[str, set[str]] = {}
    for relative, program, resolved in resolved_program_scopes(repo, primary):
        for name in rc._program_defined_names(program):
            taken.setdefault(name, set()).add(relative)
        for member in sorted(resolved - {primary}):
            payload = _load_module(repo, member, rc)
            if not isinstance(payload, dict) or not isinstance(
                payload.get("rules"), list
            ):
                continue
            rules = rc._module_rules(payload, member)
            for name in rules:
                taken.setdefault(name, set()).add(f"{member} (via {relative})")
    return taken


def strict_loads(raw: bytes) -> object:
    """JSON with no duplicate key and no non-finite number, or ``ValueError``."""

    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"duplicate key {key!r}")
            result[key] = value
        return result

    def constant(name):
        raise ValueError(f"non-finite number {name}")

    def number(text):
        value = float(text)
        if not math.isfinite(value):
            raise ValueError(f"non-finite number {text}")
        return value

    return json.loads(
        raw.decode("utf-8"),
        object_pairs_hook=pairs,
        parse_constant=constant,
        parse_float=number,
    )


def superseded_claims(
    payload: Mapping[str, object], replacement_bases: Mapping[str, tuple]
) -> list[str]:
    """Base manifests that failed verification and this payload supersedes.

    For the guard's claimant table: each recorded superseded owner that is a
    replacement base with the recorded digest. The claimant is then fully
    verified before it authenticates anything.
    """
    _require_enabled()
    if payload.get("tool") != TOOL:
        return []
    binding = payload.get(BINDING_FIELD)
    if _shape_issues(binding):
        return []
    assert isinstance(binding, dict)
    claimed = []
    for owner in binding["predecessor"]["superseded_manifests"]:
        base = replacement_bases.get(owner["path"])
        if base and base[0] == owner["sha256"]:
            claimed.append(owner["path"])
    return claimed
