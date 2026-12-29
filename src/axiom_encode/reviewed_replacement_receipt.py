"""The signed receipt of a reviewed same-path RuleSpec replacement.

``REVIEWED_REPLACEMENT_RECEIPT_ENABLED`` is ``True``: the readers accept a
signed receipt. No writer makes one while
``reviewed_replacement_admission.REVIEWED_REPLACEMENT_ENABLED`` is ``False``.
While the switch is not exactly ``True``, no reader in ``cli`` calls this module and the field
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
  manifest layouts equals the recorded superseded owners, the recorded base
  is an ancestor of the guard's base, and the recorded base commit's read
  set is the bound one.
- ``installation_issues``: the installing head's read set (every tree entry
  but the exact install paths) is the bound candidate read set, and the
  guard's actual base has the bound base read set.
  There is no dependent resolver: whole-tree validation
  (``reviewed_replacement_universe``) compiled every module and program of
  both trees, and any later change of a read path refuses installation.
- ``persistent_issues``: no other owner layout names the path, and the
  primary and companion keep their signed digests.

See ``docs/local-reviewed-replacements.md``, "Slices 3-4".
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import PurePosixPath
from typing import Callable, Final, Iterable, Mapping

from .checks import ValidationIssue, declare_check

# --- The switch. ON. ----------------------------------------------------------
#
# A constant on encoder main, read at call time. Turning it on is a reviewed
# change of this line in an encoder version that rulespec-us pins for its
# guard. The writer needs this switch AND the admission switch
# (``reviewed_replacement_admission.REVIEWED_REPLACEMENT_ENABLED``).
REVIEWED_REPLACEMENT_RECEIPT_ENABLED: Final[bool] = True
SWITCHED_OFF: Final = "reviewed replacement receipt is switched off"

BINDING_FIELD: Final = "reviewed_replacement"
BINDING_SCHEMA: Final = "axiom-encode/reviewed-rulespec-replacement/v2"
WHOLE_TREE_SCHEMA: Final = "axiom-encode/reviewed-replacement-whole-tree/v1"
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
        "cross_jurisdiction",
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
_WHOLE_TREE_KEYS: Final = frozenset(
    {
        "schema",
        "base_read_set",
        "candidate_read_set",
        "tools",
        "report_sha256",
        "units",
        "declared_names",
        "dependents",
        "preexisting_failures",
        "accepted_composed_compile_failures",
        "unowned_composition_modules",
        "composition_owners",
        "companion_tests",
    }
)
_COMPANION_TESTS_KEYS: Final = frozenset({"mode", "runs", "skipped", "skipped_sha256"})
_COMPANION_TEST_MODES: Final = frozenset({"all", "affected"})
_READ_SET_KEYS: Final = frozenset({"sha256", "count"})
_TOOL_KEYS: Final = {
    "validation_engine": frozenset({"commit", "sha256"}),
    "program_engine": frozenset({"commit", "sha256"}),
    "composer": frozenset({"commit", "package_tree_sha256", "launcher_sha256"}),
}
_DEPENDENT_KEYS: Final = frozenset(
    {"path", "kind", "status", "base_artifact_sha256", "candidate_artifact_sha256"}
)
_DEPENDENT_KINDS: Final = frozenset({"module", "program"})
_DEPENDENT_STATUSES: Final = frozenset({"identical", "changed", "newly-compiles"})
_IGNORED_KEYS: Final = frozenset({"path", "sha256"})
_GENERATOR_KEYS: Final = frozenset({"identity", "evidence_sha256"})
# Generator evidence digests that stand for no evidence (all zeros, the
# digest of empty input). The evidence is a dispatcher claim the lane cannot
# verify against an encoder run; a receipt never signs a placeholder.
# Equal to ``reviewed_replacement_run.PLACEHOLDER_EVIDENCE_SHA256`` (a test
# keeps them equal); repeated here so this reader imports no run module.
_PLACEHOLDER_EVIDENCE_SHA256: Final = frozenset(
    {
        "0" * 64,
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    }
)
_VALIDATOR_KEYS: Final = frozenset({"axiom_encode_version", "axiom_encode_commit"})


_CHECK_WHY: Final = (
    "A replacement receipt is the only authority that lets signed bytes of a "
    "module already on main be replaced; any field that does not hold could "
    "replace, revert or leave behind bytes that no validation covered."
)
_CHECK_FIX: Final = (
    "Do not edit the receipt or the files it binds by hand: sign the "
    "replacement again through promote-reviewed-candidate --replace on the "
    "current main, so that admission, whole-tree validation and the receipt "
    "describe the same trees."
)
_CHECK_SITE: Final = "axiom_encode/reviewed_replacement_receipt.py"
CHECK_RECEIPT_SHAPE = declare_check(
    "manifest:reviewed-replacement/shape",
    title="Reviewed replacement receipt is malformed or disagrees with its manifest",
    requires=(
        "The reviewed_replacement field has the exact fields and values of its "
        "schema, and the signed manifest around it names the same candidate "
        "commit, applied files, owner path and validator."
    ),
    why=_CHECK_WHY,
    fix=_CHECK_FIX,
    cause="encoder_output",
    gate="manifest",
    site=f"{_CHECK_SITE}:binding_issues",
)
CHECK_RECEIPT_BASE = declare_check(
    "manifest:reviewed-replacement/base",
    title="Reviewed replacement receipt does not match the protected base",
    requires=(
        "At the guard's base, the predecessor bytes, the owner census and the "
        "recorded base commit's read set are the ones the receipt binds, and "
        "the recorded base is an ancestor of the guard's base."
    ),
    why=_CHECK_WHY,
    fix=_CHECK_FIX,
    cause="encoder_output",
    gate="manifest",
    site=f"{_CHECK_SITE}:base_issues",
)
CHECK_RECEIPT_INSTALLATION = declare_check(
    "manifest:reviewed-replacement/installation",
    title="The installing change differs from the validated candidate tree",
    requires=(
        "Every tree entry except the exact install paths is, in the "
        "installing head, exactly the entry of the candidate tree that "
        "whole-tree validation read, and ignored owner-position manifests are "
        "unchanged."
    ),
    why=_CHECK_WHY,
    fix=_CHECK_FIX,
    cause="encoder_output",
    gate="manifest",
    site=f"{_CHECK_SITE}:installation_issues",
)
CHECK_RECEIPT_PERSISTENT = declare_check(
    "manifest:reviewed-replacement/persistent",
    title="An installed reviewed replacement no longer holds",
    requires=(
        "No owner manifest layout other than the receipt's names the replaced "
        "module, and the module and its companion keep their signed digests."
    ),
    why=_CHECK_WHY,
    fix=_CHECK_FIX,
    cause="encoder_output",
    gate="manifest",
    site=f"{_CHECK_SITE}:persistent_issues",
)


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
    cross_jurisdiction: Mapping[str, object],
    generator: Mapping[str, str],
    axiom_encode_version: str,
    axiom_encode_commit: str,
    pin_cascade: Mapping[str, object] | None = None,
) -> dict:
    """The ``reviewed_replacement`` field of one replacement manifest.

    ``pin_cascade`` (``reviewed_replacement_pin_cascade.cascade_record``) is
    added only for a replacement whose primary other modules pin, and only
    while the pin cascade switch is on; without it the field is exactly v2.
    """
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
        "cross_jurisdiction": json.loads(json.dumps(cross_jurisdiction)),
        "generator": dict(generator),
        "validator": {
            "axiom_encode_version": axiom_encode_version,
            "axiom_encode_commit": axiom_encode_commit,
        },
    }
    if pin_cascade is not None:
        binding["pin_cascade"] = json.loads(json.dumps(pin_cascade))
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


def _pin_cascade_admitted(binding: object) -> bool:
    """A ``pin_cascade`` key is part of the shape only with its switch on."""
    from . import reviewed_replacement_pin_cascade as pin_cascade

    return (
        isinstance(binding, dict)
        and "pin_cascade" in binding
        and pin_cascade.readers_enabled()
    )


def _shape_issues(binding: object) -> list[str]:
    """The field's own shape; no payload, base or head."""
    keys = _BINDING_KEYS | (
        {"pin_cascade"} if _pin_cascade_admitted(binding) else frozenset()
    )
    if not isinstance(binding, dict) or set(binding) != keys:
        return [
            ValidationIssue(
                "reviewed_replacement does not have the exact v1 fields",
                check=CHECK_RECEIPT_SHAPE,
            )
        ]
    issues: list[str] = []
    if binding["schema"] != BINDING_SCHEMA:
        issues.append(
            ValidationIssue(
                f"reviewed_replacement schema is not {BINDING_SCHEMA}",
                check=CHECK_RECEIPT_SHAPE,
            )
        )
    if not isinstance(binding["repository"], str) or not _REPOSITORY.fullmatch(
        binding["repository"]
    ):
        issues.append(
            ValidationIssue(
                "reviewed_replacement repository is not a RuleSpec repository",
                check=CHECK_RECEIPT_SHAPE,
            )
        )
    if type(binding["pr"]) is not int or binding["pr"] <= 0:
        issues.append(
            ValidationIssue(
                "reviewed_replacement pr is not a positive number",
                check=CHECK_RECEIPT_SHAPE,
            )
        )
    for key in ("base_commit", "candidate_commit"):
        if not _is_sha1(binding[key]):
            issues.append(
                ValidationIssue(
                    f"reviewed_replacement {key} is not an exact commit",
                    check=CHECK_RECEIPT_SHAPE,
                )
            )
    if binding["base_commit"] == binding["candidate_commit"]:
        issues.append(
            ValidationIssue(
                "reviewed_replacement candidate equals its base",
                check=CHECK_RECEIPT_SHAPE,
            )
        )
    primary = binding["rulespec_path"]
    try:
        layouts = owner_layout_paths(primary)
    except ValueError:
        issues.append(
            ValidationIssue(
                "reviewed_replacement rulespec_path is not a primary path",
                check=CHECK_RECEIPT_SHAPE,
            )
        )
        layouts = ()
    if not _safe_repo_path(primary):
        issues.append(
            ValidationIssue(
                "reviewed_replacement rulespec_path is not a safe path",
                check=CHECK_RECEIPT_SHAPE,
            )
        )

    predecessor = binding["predecessor"]
    if not isinstance(predecessor, dict) or set(predecessor) != _PREDECESSOR_KEYS:
        issues.append(
            ValidationIssue(
                "reviewed_replacement predecessor does not have exact fields",
                check=CHECK_RECEIPT_SHAPE,
            )
        )
    else:
        if not _is_sha256(predecessor["primary_sha256"]):
            issues.append(
                ValidationIssue(
                    "reviewed_replacement predecessor primary digest is invalid",
                    check=CHECK_RECEIPT_SHAPE,
                )
            )
        if predecessor["companion_sha256"] is not None and not _is_sha256(
            predecessor["companion_sha256"]
        ):
            issues.append(
                ValidationIssue(
                    "reviewed_replacement predecessor companion digest is invalid",
                    check=CHECK_RECEIPT_SHAPE,
                )
            )
        owners = predecessor["superseded_manifests"]
        if not isinstance(owners, list):
            issues.append(
                ValidationIssue(
                    "reviewed_replacement superseded_manifests is not a list",
                    check=CHECK_RECEIPT_SHAPE,
                )
            )
        else:
            paths = []
            for index, owner in enumerate(owners):
                if not isinstance(owner, dict) or set(owner) != _SUPERSEDED_KEYS:
                    issues.append(
                        ValidationIssue(
                            f"reviewed_replacement superseded_manifests[{index}] "
                            "does not have exact fields",
                            check=CHECK_RECEIPT_SHAPE,
                        )
                    )
                    continue
                paths.append(owner["path"])
                if owner["path"] not in layouts:
                    issues.append(
                        ValidationIssue(
                            f"reviewed_replacement superseded owner {owner['path']!r} "
                            "is not an owner layout of the path",
                            check=CHECK_RECEIPT_SHAPE,
                        )
                    )
                elif owner["layout"] != LAYOUTS[layouts.index(owner["path"])]:
                    issues.append(
                        ValidationIssue(
                            f"reviewed_replacement superseded owner {owner['path']} "
                            "names the wrong layout",
                            check=CHECK_RECEIPT_SHAPE,
                        )
                    )
                if not _is_sha256(owner["sha256"]):
                    issues.append(
                        ValidationIssue(
                            f"reviewed_replacement superseded owner digest is invalid "
                            f"at index {index}",
                            check=CHECK_RECEIPT_SHAPE,
                        )
                    )
                if not isinstance(owner["evidence"], str) or not (
                    0 < len(owner["evidence"]) <= 1000
                ):
                    issues.append(
                        ValidationIssue(
                            f"reviewed_replacement superseded owner evidence is invalid "
                            f"at index {index}",
                            check=CHECK_RECEIPT_SHAPE,
                        )
                    )
            if paths != sorted(set(paths)):
                issues.append(
                    ValidationIssue(
                        "reviewed_replacement superseded_manifests are not sorted "
                        "and distinct",
                        check=CHECK_RECEIPT_SHAPE,
                    )
                )
            ignored = predecessor["ignored_at_position"]
            ignored_paths = []
            if not isinstance(ignored, list):
                issues.append(
                    ValidationIssue(
                        "reviewed_replacement ignored_at_position is not a list",
                        check=CHECK_RECEIPT_SHAPE,
                    )
                )
            else:
                for index, item in enumerate(ignored):
                    if (
                        not isinstance(item, dict)
                        or set(item) != _IGNORED_KEYS
                        or item["path"] not in layouts[1:]
                        or not _is_sha256(item["sha256"])
                    ):
                        issues.append(
                            ValidationIssue(
                                "reviewed_replacement ignored_at_position"
                                f"[{index}] is invalid",
                                check=CHECK_RECEIPT_SHAPE,
                            )
                        )
                        continue
                    ignored_paths.append(item["path"])
                if ignored_paths != sorted(set(ignored_paths)) or set(
                    ignored_paths
                ) & set(paths):
                    issues.append(
                        ValidationIssue(
                            "reviewed_replacement ignored_at_position is not sorted, "
                            "distinct and disjoint from the superseded owners",
                            check=CHECK_RECEIPT_SHAPE,
                        )
                    )

    candidate = binding["candidate"]
    if not isinstance(candidate, dict) or set(candidate) != _CANDIDATE_KEYS:
        issues.append(
            ValidationIssue(
                "reviewed_replacement candidate does not have exact fields",
                check=CHECK_RECEIPT_SHAPE,
            )
        )
    else:
        for key in _CANDIDATE_KEYS:
            if not _is_sha256(candidate[key]):
                issues.append(
                    ValidationIssue(
                        f"reviewed_replacement candidate {key} is invalid",
                        check=CHECK_RECEIPT_SHAPE,
                    )
                )
        if (
            isinstance(predecessor, dict)
            and predecessor.get("primary_sha256") == candidate["primary_sha256"]
        ):
            issues.append(
                ValidationIssue(
                    "reviewed_replacement does not change the primary bytes",
                    check=CHECK_RECEIPT_SHAPE,
                )
            )

    if not _is_sha256(binding["admission_record_sha256"]):
        issues.append(
            ValidationIssue(
                "reviewed_replacement admission_record_sha256 is invalid",
                check=CHECK_RECEIPT_SHAPE,
            )
        )
    check = binding["replacement_check"]
    if not isinstance(check, dict) or set(check) != _CHECK_KEYS:
        issues.append(
            ValidationIssue(
                "reviewed_replacement replacement_check is not exact",
                check=CHECK_RECEIPT_SHAPE,
            )
        )
    else:
        if not _is_sha256(check["report_sha256"]):
            issues.append(
                ValidationIssue(
                    "reviewed_replacement replacement_check report is invalid",
                    check=CHECK_RECEIPT_SHAPE,
                )
            )
        if check["declared_changes_sha256"] is not None and not _is_sha256(
            check["declared_changes_sha256"]
        ):
            issues.append(
                ValidationIssue(
                    "reviewed_replacement replacement_check declared changes is invalid",
                    check=CHECK_RECEIPT_SHAPE,
                )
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
                    ValidationIssue(
                        f"reviewed_replacement replacement_check {key} is invalid",
                        check=CHECK_RECEIPT_SHAPE,
                    )
                )
        if check["form"] != FORM_SAME_PATH:
            issues.append(
                ValidationIssue(
                    "reviewed_replacement replacement_check form is not same_path",
                    check=CHECK_RECEIPT_SHAPE,
                )
            )

    issues.extend(_whole_tree_issues(binding["cross_jurisdiction"]))
    if "pin_cascade" in binding:
        from . import reviewed_replacement_pin_cascade as pin_cascade

        record = binding["pin_cascade"]
        issues.extend(
            ValidationIssue(str(item), check=CHECK_RECEIPT_SHAPE)
            for item in pin_cascade.cascade_record_issues(
                record, "reviewed_replacement"
            )
        )
        if not issues:
            # Every field read here has its shape: any earlier issue refuses.
            issues.extend(
                ValidationIssue(str(item), check=CHECK_RECEIPT_SHAPE)
                for item in pin_cascade.rewrite_target_issues(
                    record,
                    "reviewed_replacement",
                    primary=primary,
                    old_sha256=predecessor["primary_sha256"],
                    new_sha256=candidate["primary_sha256"],
                )
            )
        engine = record.get("engine_gate") if isinstance(record, dict) else None
        whole_tools = (
            binding["cross_jurisdiction"].get("tools")
            if isinstance(binding["cross_jurisdiction"], dict)
            else None
        )
        if isinstance(engine, dict) and (
            not isinstance(whole_tools, dict)
            or not isinstance(whole_tools.get("validation_engine"), dict)
            or engine.get("validation_engine_commit")
            != whole_tools["validation_engine"].get("commit")
        ):
            issues.append(
                ValidationIssue(
                    "reviewed_replacement pin_cascade engine_gate names another "
                    "validation engine than the whole-tree validation",
                    check=CHECK_RECEIPT_SHAPE,
                )
            )
        if isinstance(record, dict) and isinstance(record.get("owners"), list):
            # A pinner's owner census can never name the primary's own
            # owner paths, and no pinner is the primary or its companion.
            primary_paths = set(layouts) | {primary, companion_path(primary)}
            for item in record["owners"]:
                if not isinstance(item, dict):
                    continue
                named = {item.get("pinner_path")} | {
                    owner.get("path")
                    for key in ("superseded_manifests", "ignored_at_position")
                    for owner in item.get(key) or []
                    if isinstance(owner, dict)
                }
                if named & primary_paths:
                    issues.append(
                        ValidationIssue(
                            "reviewed_replacement pin_cascade names the primary "
                            "or one of its owner paths",
                            check=CHECK_RECEIPT_SHAPE,
                        )
                    )

    generator = binding["generator"]
    if (
        not isinstance(generator, dict)
        or set(generator) != _GENERATOR_KEYS
        or not isinstance(generator["identity"], str)
        or not _EVIDENCE.fullmatch(generator["identity"])
        or not _is_sha256(generator["evidence_sha256"])
    ):
        issues.append(
            ValidationIssue(
                "reviewed_replacement generator is invalid", check=CHECK_RECEIPT_SHAPE
            )
        )
    elif generator["evidence_sha256"] in _PLACEHOLDER_EVIDENCE_SHA256:
        issues.append(
            ValidationIssue(
                "reviewed_replacement generator evidence is a placeholder digest",
                check=CHECK_RECEIPT_SHAPE,
            )
        )
    validator = binding["validator"]
    if (
        not isinstance(validator, dict)
        or set(validator) != _VALIDATOR_KEYS
        or not isinstance(validator["axiom_encode_version"], str)
        or not validator["axiom_encode_version"]
        or not _is_sha1(validator["axiom_encode_commit"])
    ):
        issues.append(
            ValidationIssue(
                "reviewed_replacement validator is invalid", check=CHECK_RECEIPT_SHAPE
            )
        )
    elif isinstance(generator, dict) and generator.get("identity") in {
        "axiom-encode",
        TOOL,
    }:
        # The generator made the bytes; the central encoder validated and
        # signed them. One identity cannot stand for both.
        issues.append(
            ValidationIssue(
                "reviewed_replacement generator names the central validator",
                check=CHECK_RECEIPT_SHAPE,
            )
        )
    return issues


def _whole_tree_issues(value: object) -> list[str]:
    """The exact shape of the ``cross_jurisdiction`` field."""
    label = "reviewed_replacement cross_jurisdiction"
    if not isinstance(value, dict) or set(value) != _WHOLE_TREE_KEYS:
        return [
            ValidationIssue(
                f"{label} does not have the exact fields", check=CHECK_RECEIPT_SHAPE
            )
        ]
    issues: list[str] = []
    if value["schema"] != WHOLE_TREE_SCHEMA:
        issues.append(
            ValidationIssue(
                f"{label} schema is not {WHOLE_TREE_SCHEMA}", check=CHECK_RECEIPT_SHAPE
            )
        )
    for key in ("base_read_set", "candidate_read_set"):
        item = value[key]
        if (
            not isinstance(item, dict)
            or set(item) != _READ_SET_KEYS
            or not _is_sha256(item["sha256"])
            or type(item["count"]) is not int
            or item["count"] <= 0
        ):
            issues.append(
                ValidationIssue(f"{label} {key} is invalid", check=CHECK_RECEIPT_SHAPE)
            )
    tools = value["tools"]
    if not isinstance(tools, dict) or set(tools) != set(_TOOL_KEYS):
        issues.append(
            ValidationIssue(
                f"{label} tools do not have the exact fields", check=CHECK_RECEIPT_SHAPE
            )
        )
    else:
        for name, keys in _TOOL_KEYS.items():
            tool = tools[name]
            if (
                not isinstance(tool, dict)
                or set(tool) != keys
                or not _is_sha1(tool["commit"])
                or not all(_is_sha256(tool[key]) for key in keys - {"commit"})
            ):
                issues.append(
                    ValidationIssue(
                        f"{label} tool {name} is invalid", check=CHECK_RECEIPT_SHAPE
                    )
                )
    if not _is_sha256(value["report_sha256"]):
        issues.append(
            ValidationIssue(
                f"{label} report_sha256 is invalid", check=CHECK_RECEIPT_SHAPE
            )
        )
    if type(value["units"]) is not int or value["units"] <= 0:
        issues.append(
            ValidationIssue(f"{label} units is invalid", check=CHECK_RECEIPT_SHAPE)
        )
    names = value["declared_names"]
    if (
        not isinstance(names, list)
        or names != sorted(set(names))
        or not all(isinstance(n, str) and _IDENTIFIER.fullmatch(n) for n in names)
    ):
        issues.append(
            ValidationIssue(
                f"{label} declared_names is invalid", check=CHECK_RECEIPT_SHAPE
            )
        )
    dependents = value["dependents"]
    if not isinstance(dependents, list):
        issues.append(
            ValidationIssue(
                f"{label} dependents is not a list", check=CHECK_RECEIPT_SHAPE
            )
        )
    else:
        paths = []
        for index, item in enumerate(dependents):
            if (
                not isinstance(item, dict)
                or set(item) != _DEPENDENT_KEYS
                or not _safe_repo_path(item["path"])
                or item["kind"] not in _DEPENDENT_KINDS
                or item["status"] not in _DEPENDENT_STATUSES
                or not _is_sha256(item["candidate_artifact_sha256"])
                or not (
                    _is_sha256(item["base_artifact_sha256"])
                    or (
                        item["base_artifact_sha256"] is None
                        and item["status"] == "newly-compiles"
                    )
                )
            ):
                issues.append(
                    ValidationIssue(
                        f"{label} dependents[{index}] is invalid",
                        check=CHECK_RECEIPT_SHAPE,
                    )
                )
                continue
            paths.append(item["path"])
        if paths != sorted(set(paths)):
            issues.append(
                ValidationIssue(
                    f"{label} dependents are not sorted and distinct",
                    check=CHECK_RECEIPT_SHAPE,
                )
            )
    failures = value["preexisting_failures"]
    if (
        not isinstance(failures, dict)
        or set(failures) != _READ_SET_KEYS
        or not _is_sha256(failures["sha256"])
        or type(failures["count"]) is not int
        or failures["count"] < 0
    ):
        issues.append(
            ValidationIssue(
                f"{label} preexisting_failures is invalid", check=CHECK_RECEIPT_SHAPE
            )
        )
    # Composition companions whose identical composed-compile failure was
    # accepted (owner decision 2026-12-03, option C): listed for reviewers.
    accepted = value["accepted_composed_compile_failures"]
    if (
        not isinstance(accepted, list)
        or not all(
            isinstance(item, dict)
            and set(item) == {"path", "owner", "diagnostic_sha256"}
            and _safe_repo_path(item["path"])
            and _safe_repo_path(item["owner"])
            and _is_sha256(item["diagnostic_sha256"])
            for item in accepted
        )
        or [(item["path"], item["owner"]) for item in accepted]
        != sorted({(item["path"], item["owner"]) for item in accepted})
    ):
        issues.append(
            ValidationIssue(
                f"{label} accepted_composed_compile_failures is invalid",
                check=CHECK_RECEIPT_SHAPE,
            )
        )
    # Which companion tests ran (``reviewed_replacement_universe``): the
    # mode, the counts, and the digest of the skipped tests. ``all`` skips
    # none.
    selection = value["companion_tests"]
    if (
        not isinstance(selection, dict)
        or set(selection) != _COMPANION_TESTS_KEYS
        or not isinstance(selection["mode"], str)
        or selection["mode"] not in _COMPANION_TEST_MODES
        or type(selection["runs"]) is not int
        or selection["runs"] < 0
        or type(selection["skipped"]) is not int
        or selection["skipped"] < 0
        or (selection["mode"] == "all" and selection["skipped"] != 0)
        or not _is_sha256(selection["skipped_sha256"])
    ):
        issues.append(
            ValidationIssue(
                f"{label} companion_tests is invalid", check=CHECK_RECEIPT_SHAPE
            )
        )
    # Owner decision 2026-12-05 (D1): unowned composition modules and the
    # owners each owned composition's companion ran under.
    unowned = value["unowned_composition_modules"]
    if (
        not isinstance(unowned, list)
        or not all(_safe_repo_path(item) for item in unowned)
        or unowned != sorted(set(unowned))
    ):
        issues.append(
            ValidationIssue(
                f"{label} unowned_composition_modules is invalid",
                check=CHECK_RECEIPT_SHAPE,
            )
        )
    owners = value["composition_owners"]
    if (
        not isinstance(owners, list)
        or not all(
            isinstance(item, dict)
            and set(item) == {"path", "owners"}
            and _safe_repo_path(item["path"])
            and isinstance(item["owners"], list)
            and item["owners"]
            and all(_safe_repo_path(owner) for owner in item["owners"])
            and item["owners"] == sorted(set(item["owners"]))
            for item in owners
        )
        or [item["path"] for item in owners]
        != sorted({item["path"] for item in owners})
    ):
        issues.append(
            ValidationIssue(
                f"{label} composition_owners is invalid", check=CHECK_RECEIPT_SHAPE
            )
        )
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
    issues = [
        ValidationIssue(
            f"{manifest_label} {issue}",
            check=getattr(issue, "check", None) or CHECK_RECEIPT_SHAPE,
        )
        for issue in _shape_issues(binding)
    ]
    if issues:
        return issues
    assert isinstance(binding, dict)
    primary = binding["rulespec_path"]
    companion = companion_path(primary)
    if payload.get("tool") != TOOL:
        issues.append(
            ValidationIssue(
                f"{manifest_label} reviewed_replacement is on another tool",
                check=CHECK_RECEIPT_SHAPE,
            )
        )
    if manifest_path != owner_layout_paths(primary)[0]:
        issues.append(
            ValidationIssue(
                f"{manifest_label} reviewed_replacement is not at the canonical "
                f"owner path of {primary}",
                check=CHECK_RECEIPT_SHAPE,
            )
        )
    if payload.get("reviewed_rulespec_ref") != binding["candidate_commit"]:
        issues.append(
            ValidationIssue(
                f"{manifest_label} reviewed_replacement candidate commit differs "
                "from reviewed_rulespec_ref",
                check=CHECK_RECEIPT_SHAPE,
            )
        )
    applied = payload.get("applied_files")
    expected = {
        primary: binding["candidate"]["primary_sha256"],
        companion: binding["candidate"]["companion_sha256"],
    }
    if not isinstance(applied, list) or len(applied) != 2:
        issues.append(
            ValidationIssue(
                f"{manifest_label} reviewed_replacement needs exactly the primary "
                "and its companion as applied files",
                check=CHECK_RECEIPT_SHAPE,
            )
        )
    else:
        found = {
            item.get("path"): item.get("sha256")
            for item in applied
            if isinstance(item, dict) and set(item) == {"path", "sha256"}
        }
        if found != expected:
            issues.append(
                ValidationIssue(
                    f"{manifest_label} reviewed_replacement candidate digests differ "
                    "from its applied files",
                    check=CHECK_RECEIPT_SHAPE,
                )
            )
    git = payload.get("axiom_encode_git")
    validator = binding["validator"]
    if (
        payload.get("axiom_encode_version") != validator["axiom_encode_version"]
        or not isinstance(git, dict)
        or git.get("commit") != validator["axiom_encode_commit"]
    ):
        issues.append(
            ValidationIssue(
                f"{manifest_label} reviewed_replacement validator identity differs "
                "from the signing encoder",
                check=CHECK_RECEIPT_SHAPE,
            )
        )
    return issues


# Reader callbacks: ``read`` returns (bytes or None when absent, issues).
ReadBytes = Callable[[str], "tuple[bytes | None, list[str]]"]


def install_paths(binding: Mapping[str, object]) -> frozenset[str]:
    """The exact paths the install writes or deletes, from the binding.

    The canonical owner path (written) and every superseded owner path
    (deleted). These and only these are left out of a read set; every other
    path, other manifests and ``.axiom`` files included, is bound.
    """
    primary = str(binding["rulespec_path"])
    predecessor = binding["predecessor"]
    assert isinstance(predecessor, dict)
    paths = {owner_layout_paths(primary)[0]} | {
        owner["path"] for owner in predecessor["superseded_manifests"]
    }
    if "pin_cascade" in binding:
        # Each refreshed pinner's canonical owner (written) and its
        # superseded owners (deleted); the pinner files themselves are in
        # the candidate tree and stay bound.
        from . import reviewed_replacement_pin_cascade as pin_cascade

        paths |= pin_cascade.install_paths(binding["pin_cascade"])
    return frozenset(paths)


def read_set(listing: bytes, install: frozenset[str]) -> dict:
    """The digest of every entry of a tree except the install's own paths.

    ``listing`` is the output of ``git ls-tree -r -l -z --full-tree
    <commit>``, the command the writer already uses. Every entry counts
    (mode, type, object id and size, so a symlink or a submodule changes
    the digest) except the exact paths in ``install`` (``install_paths``).
    Raises ``ValueError`` for a malformed listing.
    """
    entries = []
    for record in listing.split(b"\0"):
        if not record:
            continue
        meta, separator, raw_path = record.partition(b"\t")
        fields = meta.split()
        if separator != b"\t" or len(fields) != 4 or not raw_path:
            raise ValueError(f"malformed tree entry: {record!r}")
        try:
            path = raw_path.decode("utf-8")
        except UnicodeError as exc:
            raise ValueError("tree entry path is not UTF-8") from exc
        if path in install:
            continue
        entries.append(b" ".join(fields) + b"\t" + raw_path)
    entries.sort(key=lambda item: item.partition(b"\t")[2])
    paths = [item.partition(b"\t")[2] for item in entries]
    if len(paths) != len(set(paths)):
        raise ValueError("tree listing names a path twice")
    if not entries:
        raise ValueError("tree listing is empty")
    return {
        "sha256": _digest(b"\0".join(entries) + b"\0"),
        "count": len(entries),
    }


def base_issues(
    binding: Mapping[str, object],
    *,
    manifest_label: str,
    read_base: ReadBytes,
    recorded_base_is_ancestor: bool,
    installation_base_read_set: Callable[[], dict],
) -> list[str]:
    """Issues of the field against the guard's base commit.

    The predecessor primary and companion at the base have the recorded old
    digests; the owner census over the three manifest layouts at the base
    equals the recorded superseded owners, path for path and digest for
    digest (a missing or an extra owner refuses); the recorded base is an
    ancestor of the guard's base; and the read set of the guard's actual
    base (the tree the change is installed onto) equals the bound base read
    set. If main moved, a read path differs and installation refuses, so
    installing the candidate can never revert a change that whole-tree
    validation did not see.
    """
    _require_enabled()
    issues: list[str] = []
    if not recorded_base_is_ancestor:
        issues.append(
            ValidationIssue(
                f"{manifest_label} reviewed_replacement base is stale: the recorded "
                "base is not an ancestor of this change's base",
                check=CHECK_RECEIPT_BASE,
            )
        )
    primary = str(binding["rulespec_path"])
    predecessor = binding["predecessor"]
    assert isinstance(predecessor, dict)
    for path, expected, label in (
        (primary, predecessor["primary_sha256"], "primary"),
        (companion_path(primary), predecessor["companion_sha256"], "companion"),
    ):
        raw, faults = read_base(path)
        issues.extend(
            ValidationIssue(f"{manifest_label} {fault}", check=CHECK_RECEIPT_BASE)
            for fault in faults
        )
        actual = None if raw is None else _digest(raw)
        if not faults and actual != expected:
            issues.append(
                ValidationIssue(
                    f"{manifest_label} reviewed_replacement predecessor {label} "
                    f"digest differs from the bytes of {path} at the base",
                    check=CHECK_RECEIPT_BASE,
                )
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
        issues.extend(
            ValidationIssue(f"{manifest_label} {fault}", check=CHECK_RECEIPT_BASE)
            for fault in faults
        )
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
            ValidationIssue(
                f"{manifest_label} reviewed_replacement superseded owners differ from "
                "the base census"
                + (f"; unrecorded {', '.join(missing)}" if missing else "")
                + (f"; absent {', '.join(extra)}" if extra else "")
                + (f"; changed {', '.join(changed)}" if changed else ""),
                check=CHECK_RECEIPT_BASE,
            )
        )
    record = binding.get("pin_cascade")
    if isinstance(record, dict):
        # Replay what the engine gate stubbed, without an engine: the stub
        # steps of the base primary and of each stubbed neighbour follow from
        # their bytes at the base.
        from . import reviewed_replacement_pin_cascade as pin_cascade

        engine = record["engine_gate"]
        # The engine the gate ran must be the one the base pins.
        toolchain, faults = read_base(".axiom/workflow-toolchain.toml")
        issues.extend(
            ValidationIssue(f"{manifest_label} {fault}", check=CHECK_RECEIPT_BASE)
            for fault in faults
        )
        if not faults:
            issues.extend(
                ValidationIssue(
                    f"{manifest_label} reviewed_replacement {item}",
                    check=CHECK_RECEIPT_BASE,
                )
                for item in pin_cascade.engine_commit_issues(
                    {"commit": engine["validation_engine_commit"]}, toolchain
                )
            )
        expected_stubs = [(primary, list(engine["stub_steps"]))] + [
            (item["path"], list(item["steps"])) for item in engine["environment"]
        ]
        for path, steps in expected_stubs:
            raw, faults = read_base(path)
            issues.extend(
                ValidationIssue(f"{manifest_label} {fault}", check=CHECK_RECEIPT_BASE)
                for fault in faults
            )
            if faults:
                continue
            try:
                replayed = (
                    None if raw is None else list(pin_cascade.base_stub(raw, path)[1])
                )
            except pin_cascade.PinCascadeError:
                replayed = None
            if replayed != steps:
                issues.append(
                    ValidationIssue(
                        f"{manifest_label} reviewed_replacement engine gate stub "
                        f"steps of {path} do not replay from its base bytes",
                        check=CHECK_RECEIPT_BASE,
                    )
                )
        befores = {item["path"]: item["before_sha256"] for item in record["pinners"]}
        for item in record["owners"]:
            pinner = item["pinner_path"]
            for path, expected, label in (
                (pinner, befores.get(pinner), "pinner"),
                (companion_path(pinner), item["companion_sha256"], "pinner companion"),
            ):
                raw, faults = read_base(path)
                issues.extend(
                    ValidationIssue(
                        f"{manifest_label} {fault}", check=CHECK_RECEIPT_BASE
                    )
                    for fault in faults
                )
                if not faults and (None if raw is None else _digest(raw)) != expected:
                    issues.append(
                        ValidationIssue(
                            f"{manifest_label} reviewed_replacement {label} digest "
                            f"differs from the bytes of {path} at the base",
                            check=CHECK_RECEIPT_BASE,
                        )
                    )
            recorded_pinner = {
                owner["path"]: owner["sha256"]
                for owner in [
                    *item["superseded_manifests"],
                    *item["ignored_at_position"],
                ]
            }
            pinner_census: dict[str, str] = {}
            for path in owner_layout_paths(pinner):
                raw, faults = read_base(path)
                issues.extend(
                    ValidationIssue(
                        f"{manifest_label} {fault}", check=CHECK_RECEIPT_BASE
                    )
                    for fault in faults
                )
                if raw is not None:
                    pinner_census[path] = _digest(raw)
            if pinner_census != recorded_pinner:
                issues.append(
                    ValidationIssue(
                        f"{manifest_label} reviewed_replacement superseded owners of "
                        f"pinner {pinner} differ from the base census",
                        check=CHECK_RECEIPT_BASE,
                    )
                )
    whole = binding["cross_jurisdiction"]
    assert isinstance(whole, dict)
    try:
        actual_set = installation_base_read_set()
    except (ValueError, OSError) as exc:
        issues.append(
            ValidationIssue(
                f"{manifest_label} reviewed_replacement cannot read the "
                f"installation base tree: {exc}",
                check=CHECK_RECEIPT_BASE,
            )
        )
    else:
        if actual_set != whole["base_read_set"]:
            issues.append(
                ValidationIssue(
                    f"{manifest_label} reviewed_replacement installation base "
                    "differs from the validated base tree",
                    check=CHECK_RECEIPT_BASE,
                )
            )
    return issues


def persistent_issues(
    binding: Mapping[str, object],
    *,
    manifest_label: str,
    manifest_path: str,
    read_head: ReadBytes,
) -> list[str]:
    """Invariants of an installed receipt, checked in every guard mode.

    No owner layout other than ``manifest_path`` names the primary (read
    explicitly, changed or not; a manifest recorded in
    ``ignored_at_position`` may stay but must never name this module); and
    the primary and companion still have the receipt's new digests. Nothing
    else is persistent: every other file may change later through its own
    reviewed change, which rulespec-us CI compiles and tests. The receipt
    claims nothing about later trees.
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
        issues.extend(
            ValidationIssue(f"{manifest_label} {fault}", check=CHECK_RECEIPT_PERSISTENT)
            for fault in faults
        )
        if raw is None:
            continue
        if path not in ignored:
            issues.append(
                ValidationIssue(
                    f"{manifest_label} reviewed_replacement leaves superseded owner "
                    f"{path} in the head",
                    check=CHECK_RECEIPT_PERSISTENT,
                )
            )
        elif covers_pair(raw, path=path, primary=primary) is not False:
            # A manifest of another module may stand at this position, but
            # it must never name this module (or become unreadable).
            issues.append(
                ValidationIssue(
                    f"{manifest_label} reviewed_replacement manifest {path} at an "
                    "owner position now names this module or cannot be read",
                    check=CHECK_RECEIPT_PERSISTENT,
                )
            )
    candidate = binding["candidate"]
    assert isinstance(candidate, dict)
    for path, expected in (
        (primary, candidate["primary_sha256"]),
        (companion_path(primary), candidate["companion_sha256"]),
    ):
        raw, faults = read_head(path)
        issues.extend(
            ValidationIssue(f"{manifest_label} {fault}", check=CHECK_RECEIPT_PERSISTENT)
            for fault in faults
        )
        if not faults and (raw is None or _digest(raw) != expected):
            issues.append(
                ValidationIssue(
                    f"{manifest_label} reviewed_replacement {path} differs from its "
                    "signed digest",
                    check=CHECK_RECEIPT_PERSISTENT,
                )
            )
    return issues


def installation_issues(
    binding: Mapping[str, object],
    *,
    manifest_label: str,
    read_head: ReadBytes,
    head_read_set: Callable[[], dict],
) -> list[str]:
    """Assertions of the change that installs a receipt (PR or diff mode).

    The read set of the installing head equals the bound candidate read set:
    every path that whole-tree validation read has, in the head, exactly the
    entry it had in the validated candidate tree. Only the owner manifest
    directories are outside it. No dependent is recomputed: any change of any
    read path after validation refuses, and the replacement is signed again.
    Every manifest recorded in ``ignored_at_position`` is unchanged too.
    """
    _require_enabled()
    issues: list[str] = []
    whole = binding["cross_jurisdiction"]
    assert isinstance(whole, dict)
    try:
        actual_set = head_read_set()
    except (ValueError, OSError) as exc:
        return [
            ValidationIssue(
                f"{manifest_label} reviewed_replacement cannot read the head tree: "
                f"{exc}",
                check=CHECK_RECEIPT_INSTALLATION,
            )
        ]
    if actual_set != whole["candidate_read_set"]:
        issues.append(
            ValidationIssue(
                f"{manifest_label} reviewed_replacement head differs from the "
                "validated candidate tree outside the install paths",
                check=CHECK_RECEIPT_INSTALLATION,
            )
        )
    predecessor = binding["predecessor"]
    assert isinstance(predecessor, dict)
    for item in predecessor["ignored_at_position"]:
        raw, faults = read_head(item["path"])
        issues.extend(
            ValidationIssue(
                f"{manifest_label} {fault}", check=CHECK_RECEIPT_INSTALLATION
            )
            for fault in faults
        )
        if not faults and (raw is None or _digest(raw) != item["sha256"]):
            issues.append(
                ValidationIssue(
                    f"{manifest_label} reviewed_replacement ignored manifest "
                    f"{item['path']} changed in the installing change",
                    check=CHECK_RECEIPT_INSTALLATION,
                )
            )
    return issues


def covers_pair(raw: bytes, *, path: str, primary: str) -> bool | None:
    """Whether a manifest's live ``applied_files`` name the primary or companion.

    Paths are read for the manifest's layout as the existing readers read
    them (a ``<jurisdiction>/.axiom`` manifest lists jurisdiction-relative
    paths). An entry of a manifest at the historical-root position names the
    pair also when it is read under the primary's jurisdiction (a
    pre-monorepo owner lists ``statutes/7/2014/a.yaml``), as the merge
    guard's old-layout owner reader may read it. ``None`` when it cannot be
    read. The same paths as ``reviewed_replacement_admission.owner_coverage``,
    which admits no manifest it would count here as ignored (it supersedes
    an exact pre-monorepo owner and refuses an ambiguous one).
    """
    try:
        payload = strict_loads(raw)
    except (UnicodeError, ValueError, RecursionError):
        return None
    entries = payload.get("applied_files") if isinstance(payload, dict) else None
    if not isinstance(entries, list):
        return None
    layouts = owner_layout_paths(primary)
    jurisdiction = primary.split("/", 1)[0]
    prefix = jurisdiction + "/" if path == layouts[1] else ""
    covered = set()
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            return None
        if entry.get("deleted") is not True:
            covered.add(prefix + entry["path"])
            if path == layouts[2]:
                covered.add(f"{jurisdiction}/{entry['path']}")
    return bool(covered & {primary, companion_path(primary)})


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
