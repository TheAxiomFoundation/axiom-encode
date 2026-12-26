"""Scope of a reviewed replacement that splits one module into child modules.

INACTIVE. ``REPLACEMENT_SPLIT_ENABLED`` is ``False``. While it is not exactly
``True``, or while the lane switch
(``reviewed_replacement_admission.REVIEWED_REPLACEMENT_ENABLED``) is not
exactly ``True``, every public entry point refuses before it reads anything.
While this module's own switch is off the admission module is not imported. Nothing in ``src/``, ``scripts/`` or
a workflow calls this module. It authorizes no signing: the record it builds
says so (``authorizes_signing: False``).

``reviewed_replacement_admission`` admits one shape: one primary modified at
its own path. This module checks the scope of the second shape, a candidate
pull request that REMOVES one module that is on ``main`` and ADDS the modules
that replace it at child paths of the removed module (a section file becomes
paragraph files). It reads the change set and the two Git trees only. It does
not read file content, resolve owners of the removed module, prove that an
edit of a dependent is the derived one, validate anything, or write a
receipt. Those are later slices; until they exist the record names every
dependent as unproven. See ``docs/local-reviewed-replacements.md``, "Split
scope (inactive)".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Sequence

from .checks import IssueSubject, ValidationIssue, declare_check
from .constants import RULESPEC_ATOMIC_MODULE_ROOTS

# --- The switch. OFF. ---------------------------------------------------------
#
# A constant on encoder main, read at call time: no environment variable, CLI
# flag, dispatch input or repository setting turns it. Turning it on is a
# reviewed change of this line, and is not enough by itself: the lane switch
# must be on too, and nothing calls this module yet.
REPLACEMENT_SPLIT_ENABLED: Final[bool] = False
SWITCHED_OFF: Final = "reviewed replacement split scope is switched off"

SCOPE_SCHEMA: Final = "axiom-encode/reviewed-rulespec-replacement-split-scope/v1"
# The most new modules of one split. It bounds the record and the reads of
# the later content slice; it is not a budget of any run. A larger split
# needs a reviewed change of this constant.
MAX_SPLIT_UNITS: Final[int] = 64

# What a modified path outside the split may be. Each is only named here: a
# later slice must prove that its bytes are exactly the derived edit.
DEPENDENT_MODULE: Final = "module"
DEPENDENT_COMPANION: Final = "companion"
DEPENDENT_PROGRAM: Final = "program"
PROGRAM_ROOT: Final = "programs"

CHECK_SPLIT_SCOPE = declare_check(
    "manifest:reviewed-replacement/split-scope",
    title="A reviewed replacement split changes paths outside its scope",
    requires=(
        "The candidate removes exactly the replaced module and its companion, "
        "adds only new modules with their companions at child paths of the "
        "replaced module, none of which has an owner on main, and otherwise "
        "only modifies modules, companions and program files that exist on "
        "main."
    ),
    why=(
        "A split deletes signed bytes from main. A change set that removes "
        "another file, adds a module outside the replaced section, takes a "
        "path that another manifest owns, or changes a manifest or a ledger "
        "would land under the replacement's signature without its own review."
    ),
    fix=(
        "Keep the candidate to the removed module, its companion, the new "
        "child modules with their companions, and the importers that must "
        "name the new paths. Land every other change in its own pull request; "
        "then admit the replacement again on current main."
    ),
    cause="encoder_output",
    gate="manifest",
    site="axiom_encode/reviewed_replacement_split.py:split_scope",
)


class SplitScopeError(ValueError):
    """The change set is not one split. Carries typed issues."""

    def __init__(self, issues: Sequence[ValidationIssue]):
        self.issues = list(issues)
        super().__init__("; ".join(str(issue) for issue in self.issues))


def switch_on() -> bool:
    """True only when this module's own switch is exactly ``True``."""
    return REPLACEMENT_SPLIT_ENABLED is True


def enabled() -> bool:
    """True only when this switch and the lane switch are exactly on."""
    if not switch_on():
        return False
    from . import reviewed_replacement_admission as admission

    return admission.REVIEWED_REPLACEMENT_ENABLED is True


def _split_scope_issue(message: str, *, module: str | None = None) -> ValidationIssue:
    return ValidationIssue(
        message, check=CHECK_SPLIT_SCOPE, subject=IssueSubject(module=module)
    )


def _require_enabled() -> None:
    if not enabled():
        raise SplitScopeError([_split_scope_issue(SWITCHED_OFF)])


@dataclass(frozen=True)
class SplitScope:
    """The paths of one split, as the change set and the trees show them."""

    replaced: str
    # ``None`` when the replaced module has no companion on main.
    replaced_companion: str | None
    # The new primaries, sorted; each has its companion in the candidate.
    added: tuple[str, ...]
    # (path, kind) of every other modified path, sorted by path.
    dependents: tuple[tuple[str, str], ...]
    index_changed: bool

    def record(self) -> dict:
        return {
            "added": [
                {"companion": _companion(path), "path": path} for path in self.added
            ],
            "authorizes_signing": False,
            "dependents": [
                {"kind": kind, "path": path, "proven": False}
                for path, kind in self.dependents
            ],
            "index_changed": self.index_changed,
            "replaced": {
                "companion": self.replaced_companion,
                "path": self.replaced,
            },
            "schema": SCOPE_SCHEMA,
        }


def _companion(primary: str) -> str:
    return primary.removesuffix(".yaml") + ".test.yaml"


def child_prefix(primary: str) -> str:
    """``us/regulations/7-cfr/273/4.yaml`` -> ``us/regulations/7-cfr/273/4/``."""
    return primary.removesuffix(".yaml") + "/"


def _is_country_module(path: str, country: str, is_jurisdiction) -> bool:
    """A module of ``country``: ``<jurisdiction>/<root>/.../<name>.yaml``.

    The jurisdiction is the country or starts with ``<country>-``; the root
    is one of ``RULESPEC_ATOMIC_MODULE_ROOTS``; at least three parts; no part
    starts with a dot (so no ``.github``, no empty stem); not a companion.
    """
    parts = path.split("/")
    return (
        len(parts) >= 3
        and (parts[0] == country or parts[0].startswith(country + "-"))
        and is_jurisdiction(parts[0])
        and parts[1] in RULESPEC_ATOMIC_MODULE_ROOTS
        and not any(part.startswith(".") for part in parts)
        and path.endswith(".yaml")
        and not path.endswith(".test.yaml")
    )


def _dependent_kind(path: str, country: str, is_jurisdiction) -> str | None:
    parts = path.split("/")
    if not path.endswith(".yaml") or any(part.startswith(".") for part in parts):
        return None
    if parts[0] == PROGRAM_ROOT:
        return None if path.endswith(".test.yaml") else DEPENDENT_PROGRAM
    if path.endswith(".test.yaml"):
        owner = path.removesuffix(".test.yaml") + ".yaml"
        return (
            DEPENDENT_COMPANION
            if _is_country_module(owner, country, is_jurisdiction)
            else None
        )
    return (
        DEPENDENT_MODULE if _is_country_module(path, country, is_jurisdiction) else None
    )


def split_scope(
    selector,
    files: list[dict],
    base_tree: dict,
    head_tree: dict,
    comparison: dict,
) -> SplitScope:
    """The scope of one split, or ``SplitScopeError`` with typed findings.

    Malformed input, a bad path or status, a case collision and a disagreeing
    tree delta each refuse alone; the findings about what is removed, added
    and modified are reported together.

    ``selector`` is a ``ReplacementSelector`` that names the module to remove.
    The change set must be exactly:

    - the replaced primary, on ``main`` as a regular 100644 blob, ``removed``;
      its companion ``removed`` too when it is on ``main``;
    - one to ``MAX_SPLIT_UNITS`` new modules, each ``added`` with its
      companion, each at a child path of the replaced module
      (``child_prefix``), none with an owner manifest on ``main`` in any of
      the three owner layouts, none nesting in or containing a module
      under that prefix that is not one of them, on either tree, and no two
      of them nesting in each other;
    - dependents: ``modified`` modules and companions of the selector's
      country under a module root, and program files under ``programs/``,
      that are regular 100644 blobs on ``main``; a companion's module is on
      ``main`` too. This function only names them;
    - at most the derived index ``INDEX_PATH`` (``added`` or ``modified``), as
      the new-module lane did until #3050.

    Nothing else is removed, nothing is renamed, and no other ``.axiom`` path
    and no top-level file changes: the signing run writes manifests, receipts
    and the waiver ledger. The path, tree-shape and case-folding rules are
    those of ``replacement_scope_issue``, applied to every path of the split,
    and the PR file list, the comparison and the complete tree delta must
    agree (``_require_immutable_delta``).
    """
    _require_enabled()
    from . import reviewed_replacement_admission as admission
    from .reviewed_pr_admission import (
        INDEX_PATH,
        AdmissionError,
        _leaf_entries,
        _require_immutable_delta,
    )
    from .reviewed_replacement_receipt import is_jurisdiction

    def refuse(message: str, *, module: str | None = None):
        raise SplitScopeError([_split_scope_issue(message, module=module)])

    # Structural refusals first: nothing below is meaningful on such input.
    if (
        not isinstance(selector, admission.ReplacementSelector)
        or not isinstance(files, list)
        or not isinstance(base_tree, dict)
        or not isinstance(head_tree, dict)
        or not isinstance(comparison, dict)
        or not isinstance(selector.rulespec_path, str)
        or not isinstance(selector.country, str)
    ):
        refuse("split scope input is malformed")
    try:
        _leaf_entries(base_tree)
        _leaf_entries(head_tree)
    except AdmissionError as exc:
        refuse(str(exc))
    except TypeError:
        # An entry field that cannot be compared (a list where text belongs).
        refuse("Git tree cannot be inspected completely")
    for tree, label in ((base_tree, "base"), (head_tree, "candidate")):
        kind = admission._entry_kind_issue(tree, label)
        if kind is not None:
            refuse(kind)
    base_empty = admission._terminal_trees(base_tree)
    head_empty = admission._terminal_trees(head_tree)
    if base_empty != head_empty:
        changed = sorted(
            path
            for path in base_empty.keys() | head_empty.keys()
            if base_empty.get(path) != head_empty.get(path)
        )
        refuse(
            f"candidate adds, removes or changes the empty directory {changed[0]}; "
            "a split changes no empty directory entry"
        )
    status: dict[str, object] = {}
    for item in files:
        path = item.get("filename") if isinstance(item, dict) else None
        if not isinstance(path, str) or path in status:
            refuse("candidate PR lists an invalid or duplicate changed file")
        state = item.get("status")
        # Text or absent only; anything else cannot be a status.
        status[path] = state if isinstance(state, str) else None

    primary, companion = selector.rulespec_path, selector.companion
    country = selector.country
    if not _is_country_module(primary, country, is_jurisdiction):
        refuse(
            f"{primary} is not a module of a {country} jurisdiction; a split "
            "replaces a module",
            module=primary,
        )
    prefix = child_prefix(primary)
    base_all = {entry["path"]: entry for entry in base_tree["tree"]}
    issues: list[ValidationIssue] = []

    def regular(entry: object) -> bool:
        return (
            isinstance(entry, dict)
            and entry.get("type") == "blob"
            and entry.get("mode") == "100644"
        )

    for path in sorted(status):
        if not admission._plain_path(path):
            issues.append(
                _split_scope_issue(
                    f"candidate PR changes {path!r}, which is not a plain ASCII "
                    "path without a trailing-dot segment",
                    module=path,
                )
            )
        elif status[path] not in {"added", "modified", "removed"}:
            issues.append(
                _split_scope_issue(
                    f"candidate PR shows {path} as {status[path]!s}; a split only "
                    "adds, modifies and removes, and renames nothing",
                    module=path,
                )
            )
        elif admission._is_signing_owned(path):
            issues.append(
                _split_scope_issue(
                    f"candidate PR changes {path}; manifests, receipts and other "
                    ".axiom paths are written by the signing run, not the candidate",
                    module=path,
                )
            )
    if issues:
        raise SplitScopeError(issues)

    # The replaced module and its companion.
    if not regular(base_all.get(primary)):
        issues.append(
            _split_scope_issue(
                f"{primary} is not a regular 100644 blob on main; a split "
                "replaces a module that is on main",
                module=primary,
            )
        )
    primary_removed = status.get(primary) == "removed"
    if not primary_removed:
        issues.append(
            _split_scope_issue(
                f"candidate PR does not remove {primary}; a module that stays at "
                "its path is replaced in place, not split",
                module=primary,
            )
        )
    base_companion = base_all.get(companion)
    if base_companion is None:
        if companion in status:
            issues.append(
                _split_scope_issue(
                    f"candidate PR changes {companion}, which is not on main; the "
                    "tests of a split belong to its new modules",
                    module=companion,
                )
            )
    elif not regular(base_companion):
        issues.append(
            _split_scope_issue(
                f"{companion} on main is not a regular 100644 blob", module=companion
            )
        )
    elif primary_removed and status.get(companion) != "removed":
        issues.append(
            _split_scope_issue(
                f"candidate PR removes {primary} but not its companion {companion}",
                module=companion,
            )
        )
    replaced = {primary} | ({companion} if base_companion is not None else set())

    if status.get(INDEX_PATH) == "modified" and not regular(base_all.get(INDEX_PATH)):
        issues.append(
            _split_scope_issue(
                f"{INDEX_PATH} on main is not a regular 100644 blob",
                module=INDEX_PATH,
            )
        )

    added: list[str] = []
    companions: list[str] = []
    dependents: list[tuple[str, str]] = []
    for path in sorted(status):
        if path in replaced or path == companion or path == INDEX_PATH:
            continue
        state = status[path]
        if state == "removed":
            issues.append(
                _split_scope_issue(
                    f"candidate PR removes {path}; a split removes only {primary} "
                    "and its companion",
                    module=path,
                )
            )
        elif state == "added":
            if not path.startswith(prefix):
                issues.append(
                    _split_scope_issue(
                        f"candidate PR adds {path}, which is not a module or a "
                        f"companion under {prefix}",
                        module=path,
                    )
                )
            elif path.endswith(".test.yaml"):
                owner = path.removesuffix(".test.yaml") + ".yaml"
                if (
                    not _is_country_module(owner, country, is_jurisdiction)
                    or status.get(owner) != "added"
                ):
                    issues.append(
                        _split_scope_issue(
                            f"candidate PR adds the companion {path} without its "
                            f"module {owner}",
                            module=path,
                        )
                    )
                else:
                    companions.append(path)
            elif not _is_country_module(path, country, is_jurisdiction):
                issues.append(
                    _split_scope_issue(
                        f"candidate PR adds {path}, which is not a module path",
                        module=path,
                    )
                )
            else:
                if status.get(_companion(path)) != "added":
                    issues.append(
                        _split_scope_issue(
                            f"candidate PR adds {path} without its companion "
                            f"{_companion(path)}",
                            module=path,
                        )
                    )
                added.append(path)
        else:  # modified
            kind = _dependent_kind(path, country, is_jurisdiction)
            if kind is None:
                issues.append(
                    _split_scope_issue(
                        f"candidate PR modifies {path}, which is not a module, a "
                        "companion or a program file; the signing run writes the "
                        "waiver ledger, and every other change needs its own "
                        "pull request",
                        module=path,
                    )
                )
            elif not regular(base_all.get(path)):
                issues.append(
                    _split_scope_issue(
                        f"dependent {path} on main is not a regular 100644 blob",
                        module=path,
                    )
                )
            elif kind == DEPENDENT_COMPANION and not regular(
                base_all.get(path.removesuffix(".test.yaml") + ".yaml")
            ):
                issues.append(
                    _split_scope_issue(
                        f"candidate PR modifies the companion {path}, whose module "
                        "is not a regular 100644 blob on main",
                        module=path,
                    )
                )
            else:
                dependents.append((path, kind))
    if INDEX_PATH in status and status[INDEX_PATH] == "removed":
        issues.append(
            _split_scope_issue(f"candidate PR removes {INDEX_PATH}", module=INDEX_PATH)
        )
    if primary_removed and not added:
        issues.append(
            _split_scope_issue(
                f"candidate PR adds no module under {prefix}; removing {primary} "
                "without a replacement is a deletion, not a split",
                module=primary,
            )
        )
    if len(added) > MAX_SPLIT_UNITS:
        issues.append(
            _split_scope_issue(
                f"candidate PR adds {len(added)} modules under {prefix}; one split "
                f"admits at most {MAX_SPLIT_UNITS}",
                module=primary,
            )
        )

    # A new path that a manifest on main already owns is not a new module.
    owner_paths: list[str] = []
    head_all = {entry["path"] for entry in head_tree["tree"]}
    for path in added:
        candidates = admission._owner_manifest_candidates(path)
        owner_paths.extend(candidates)
        for owner in candidates:
            if owner in base_all or owner in head_all:
                issues.append(
                    _split_scope_issue(
                        f"{path} already has the owner manifest {owner}; a split "
                        "adds only modules that no manifest owns",
                        module=path,
                    )
                )
    # A new module neither nests in nor contains a module under the prefix
    # that is not part of the split, on either tree: such a module stays, and
    # the split would land a second module for the same text.
    added_set = set(added)
    staying = sorted(
        path
        for path in base_all.keys() | head_all
        if path.startswith(prefix)
        and path.endswith(".yaml")
        and not path.endswith(".test.yaml")
        and path not in added_set
    )
    for path in added:
        for other in staying:
            if path.startswith(child_prefix(other)) or other.startswith(
                child_prefix(path)
            ):
                issues.append(
                    _split_scope_issue(
                        f"candidate PR adds {path}, which nests in or contains "
                        f"the module {other} that is not part of the split",
                        module=path,
                    )
                )
    # Two new modules do not nest in each other either: the outer one would
    # state the text of the inner one a second time.
    for path in added:
        for other in added:
            if other != path and other.startswith(child_prefix(path)):
                issues.append(
                    _split_scope_issue(
                        f"candidate PR adds {path} and {other}, which nests in it; "
                        "the new modules of a split do not nest in each other",
                        module=path,
                    )
                )
    if issues:
        raise SplitScopeError(issues)
    # Every changed path has exactly one class; nothing rides along unnamed.
    # Defensive: the classification above already guarantees it.
    named = (
        replaced
        | set(added)
        | set(companions)
        | {path for path, _kind in dependents}
        | ({INDEX_PATH} if INDEX_PATH in status else set())
    )
    if set(status) != named or sorted(companions) != sorted(
        _companion(path) for path in added
    ):
        refuse("candidate PR changes a path that the split does not name")

    admitted = (
        tuple(sorted(replaced))
        + tuple(added)
        + tuple(companions)
        + tuple(path for path, _kind in dependents)
        + ((INDEX_PATH,) if INDEX_PATH in status else ())
        + tuple(owner_paths)
    )
    collision = admission._case_collision_issue(admitted, base_tree, head_tree)
    if collision is not None:
        refuse(collision)
    # The delta also refuses every changed head entry that is not a regular
    # 100644 blob, and a removed path that the head still holds.
    try:
        _require_immutable_delta(base_tree, head_tree, files, comparison)
    except AdmissionError as exc:
        refuse(str(exc))
    return SplitScope(
        replaced=primary,
        replaced_companion=companion if base_companion is not None else None,
        added=tuple(added),
        dependents=tuple(dependents),
        index_changed=INDEX_PATH in status,
    )
