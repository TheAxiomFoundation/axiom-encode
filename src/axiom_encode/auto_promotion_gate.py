"""Decide whether one candidate may be promoted and signed with no person.

SWITCHED OFF, AND NOTHING CALLS IT. This module is the pure decision of
"automatic promotion" (docs/automatic-promotion-signing.md): it takes facts
that a caller has read and returns a decision with every reason for a
refusal. It reads no network, no file, no clock and no environment variable,
and it holds no credential. No workflow, command or script imports it.

Two locks keep it closed when a later change adds a caller:

* ``AUTO_PROMOTION_ENABLED`` is a constant on encoder main, read at call
  time. Only exactly ``True`` opens it.
* ``TRUSTED_REVIEW_PUBLISHERS`` enrols nobody. A candidate needs a passed
  review status that an enrolled identity created; with nobody enrolled no
  candidate has one.

Every rule is a positive, structural statement of what must hold. A fact that
is missing, of the wrong type or marked as not completely read refuses: the
gate never treats "could not read" as "nothing found".
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final, Mapping, Sequence

# The one switch. Read at call time; no environment variable, CLI flag,
# dispatch input or repository setting turns it.
AUTO_PROMOTION_ENABLED: Final[bool] = False

# Who may publish the result of the trusted review: numeric GitHub id to
# login, type ``User``. GitHub records the creator of a commit status and a
# status cannot be edited or deleted, so the creator is the authentication of
# the review result. EMPTY: nobody is enrolled.
TRUSTED_REVIEW_PUBLISHERS: Final[Mapping[int, str]] = {}

# The commit status that carries the review result, on the exact candidate
# head commit. Its description is ``REVIEW_DESCRIPTION_PREFIX`` followed by
# the SHA-256 of the canonical list of review records of every unit.
REVIEW_STATUS_CONTEXT: Final = "axiom/candidate-review"
REVIEW_DESCRIPTION_PREFIX: Final = "records-sha256:"

# The oldest encoder version whose review is accepted. Raise it in a reviewed
# change whenever the reviewer (prompt, source text given to it, verdict
# rule) changes in a way that makes earlier reviews unequal to present ones.
REVIEW_MIN_ENCODER_VERSION: Final = "0.2.2435"

# The most units of one automatic promotion. Not above the limit of one
# signing run (``reviewed_pr_admission.MAX_PROMOTION_UNITS``); a test pins
# that relation.
MAX_AUTO_UNITS: Final[int] = 6

_SHA1 = re.compile(r"[0-9a-f]{40}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_VERSION = re.compile(r"(0|[1-9][0-9]{0,8})\.(0|[1-9][0-9]{0,8})\.(0|[1-9][0-9]{0,8})")
_REPOSITORY = re.compile(r"TheAxiomFoundation/rulespec-[a-z]{2}")
_MODULE_SUFFIX: Final = ".yaml"
_COMPANION_SUFFIX: Final = ".test.yaml"


@dataclass(frozen=True)
class Unit:
    """One module of the candidate, with the facts read for it."""

    module_path: object
    companion_path: object
    module_sha256: object
    companion_sha256: object
    # Executable rules in the module at the candidate head.
    rule_count: object
    # From the unit's review record.
    record_status: object
    record_module_sha256: object
    record_companion_sha256: object
    record_encoder_version: object


@dataclass(frozen=True)
class ChangedFile:
    path: object
    status: object


@dataclass(frozen=True)
class CommitStatus:
    """One commit status of the candidate head, as GitHub returns it."""

    context: object
    state: object
    description: object
    creator_id: object
    creator_login: object
    creator_type: object


@dataclass(frozen=True)
class Facts:
    """Everything the decision reads. The caller reads; this module decides."""

    # Candidate pull request.
    repository: object
    pr_state: object
    pr_draft: object
    head_repository: object
    base_repository: object
    base_ref: object
    base_sha: object
    head_sha: object
    # The RuleSpec main branch and the comparison main...head.
    main_head_sha: object
    compare_status: object
    compare_merge_base_sha: object
    # The complete list of changed files, and whether the list is complete.
    changed_files: object
    changed_files_complete: object
    units: object
    # The SHA-256 of the canonical list of the units' review records.
    records_sha256: object
    # Every status of ``head_sha``, and whether the list is complete.
    statuses: object
    statuses_complete: object
    # Reviews: an outstanding changes-requested review, and completeness.
    changes_requested: object
    reviews_complete: object
    # The encoder: main head covered by a version bump, and its version.
    encoder_head_versioned: object
    signing_encoder_version: object
    # Entries in the RuleSpec merge queue.
    merge_queue_entries: object
    # Signing runs already started for ``head_sha`` by the automatic lane.
    prior_dispatches: object


@dataclass(frozen=True)
class Decision:
    dispatch: bool
    reasons: tuple[str, ...]


def _version(value: object) -> tuple[int, int, int] | None:
    if not isinstance(value, str):
        return None
    match = _VERSION.fullmatch(value)
    if match is None:
        return None
    return (int(match[1]), int(match[2]), int(match[3]))


def _is_sha1(value: object) -> bool:
    return isinstance(value, str) and _SHA1.fullmatch(value) is not None


def _is_sha256(value: object) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _count(value: object) -> int | None:
    """A non-negative integer count; ``bool`` is not a count."""

    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _companion_of(module_path: str) -> str:
    return module_path[: -len(_MODULE_SUFFIX)] + _COMPANION_SUFFIX


def _pull_request_reasons(facts: Facts) -> list[str]:
    reasons: list[str] = []
    repository = facts.repository
    if not isinstance(repository, str) or _REPOSITORY.fullmatch(repository) is None:
        return ["the repository is not a RuleSpec repository of the organization"]
    if facts.pr_state != "open":
        reasons.append("the candidate pull request is not open")
    if facts.pr_draft is not False:
        reasons.append("the candidate pull request is a draft")
    if facts.head_repository != repository or facts.base_repository != repository:
        reasons.append(
            "the candidate head and base are not both in the RuleSpec repository"
        )
    if facts.base_ref != "main":
        reasons.append("the candidate base branch is not main")
    return reasons


def _main_reasons(facts: Facts) -> list[str]:
    shas = (
        facts.head_sha,
        facts.base_sha,
        facts.main_head_sha,
        facts.compare_merge_base_sha,
    )
    if not all(_is_sha1(sha) for sha in shas):
        return ["a commit of the candidate or of main was not read"]
    reasons: list[str] = []
    if facts.base_sha != facts.main_head_sha:
        reasons.append("the candidate base is not the current main head")
    if (
        facts.compare_status != "ahead"
        or facts.compare_merge_base_sha != facts.main_head_sha
    ):
        reasons.append("the candidate does not contain the current main head")
    return reasons


def _units(facts: Facts) -> tuple[Unit, ...] | None:
    units = facts.units
    if not isinstance(units, (list, tuple)):
        return None
    if not 1 <= len(units) <= MAX_AUTO_UNITS:
        return None
    if not all(isinstance(unit, Unit) for unit in units):
        return None
    return tuple(units)


def _scope_reasons(facts: Facts, units: Sequence[Unit]) -> list[str]:
    reasons: list[str] = []
    expected: set[str] = set()
    for unit in units:
        module = unit.module_path
        if (
            not isinstance(module, str)
            or not module.endswith(_MODULE_SUFFIX)
            or module.endswith(_COMPANION_SUFFIX)
            or unit.companion_path != _companion_of(module)
        ):
            return ["a unit is not one module with its own companion test file"]
        expected.update((module, _companion_of(module)))
    if len(expected) != 2 * len(units):
        return ["two units name the same file"]
    files = facts.changed_files
    if facts.changed_files_complete is not True or not isinstance(files, (list, tuple)):
        return ["the list of changed files was not completely read"]
    if not all(isinstance(entry, ChangedFile) for entry in files):
        return ["the list of changed files was not completely read"]
    paths = [entry.path for entry in files]
    if len(paths) != len(expected) or set(paths) != expected:
        reasons.append(
            "the candidate changes a file that is not a unit's module or "
            "companion, or lacks one of them"
        )
    if any(entry.status != "added" for entry in files):
        reasons.append("a changed file is not a new file")
    return reasons


def _unit_reasons(facts: Facts, units: Sequence[Unit]) -> list[str]:
    reasons: list[str] = []
    signing = _version(facts.signing_encoder_version)
    floor = _version(REVIEW_MIN_ENCODER_VERSION)
    if signing is None or floor is None:
        reasons.append("the signing encoder version was not read")
    for unit in units:
        name = unit.module_path
        rules = _count(unit.rule_count)
        if rules is None:
            reasons.append(f"{name}: the rule count was not read")
        elif rules < 1:
            reasons.append(f"{name}: the module has no executable rule")
        if not (_is_sha256(unit.module_sha256) and _is_sha256(unit.companion_sha256)):
            reasons.append(f"{name}: the file digests were not read")
            continue
        if unit.record_status != "passed":
            reasons.append(f"{name}: no review record with the status passed")
            continue
        if (
            unit.record_module_sha256 != unit.module_sha256
            or unit.record_companion_sha256 != unit.companion_sha256
        ):
            reasons.append(f"{name}: the review record is for other bytes")
        reviewed = _version(unit.record_encoder_version)
        if reviewed is None:
            reasons.append(f"{name}: the review record names no encoder version")
        elif signing is not None and floor is not None:
            if not floor <= reviewed <= signing:
                reasons.append(
                    f"{name}: the review is from an encoder version outside "
                    f"{REVIEW_MIN_ENCODER_VERSION} to the signing version"
                )
    return reasons


def _enrolled_publisher(status: CommitStatus) -> bool:
    identity = status.creator_id
    if isinstance(identity, bool) or not isinstance(identity, int):
        return False
    login = TRUSTED_REVIEW_PUBLISHERS.get(identity)
    return (
        login is not None
        and status.creator_login == login
        and status.creator_type == "User"
    )


def _review_status_reasons(facts: Facts) -> list[str]:
    statuses = facts.statuses
    if facts.statuses_complete is not True or not isinstance(statuses, (list, tuple)):
        return ["the commit statuses of the candidate head were not completely read"]
    if not all(isinstance(status, CommitStatus) for status in statuses):
        return ["the commit statuses of the candidate head were not completely read"]
    if not _is_sha256(facts.records_sha256):
        return ["the digest of the review records was not computed"]
    # Statuses of the review context by an account that is not enrolled carry
    # no weight in either direction: every account with write access can
    # create one.
    trusted = [
        status
        for status in statuses
        if status.context == REVIEW_STATUS_CONTEXT and _enrolled_publisher(status)
    ]
    if not trusted:
        return ["no review status by an enrolled publisher on the candidate head"]
    # One review attempt for one head: a second trusted status, of any state,
    # refuses. A failed review therefore cannot be followed by a passed one
    # on the same commit.
    if len(trusted) != 1:
        return ["more than one review status by an enrolled publisher on this head"]
    status = trusted[0]
    reasons: list[str] = []
    if status.state != "success":
        reasons.append("the trusted review status is not success")
    if status.description != REVIEW_DESCRIPTION_PREFIX + str(facts.records_sha256):
        reasons.append(
            "the trusted review status is for other review records than the "
            "candidate shows"
        )
    return reasons


def _repository_state_reasons(facts: Facts) -> list[str]:
    reasons: list[str] = []
    if facts.reviews_complete is not True or facts.changes_requested is not False:
        reasons.append(
            "a changes-requested review is outstanding, or the reviews were "
            "not completely read"
        )
    if facts.encoder_head_versioned is not True:
        reasons.append("the encoder main head is not covered by a version bump")
    queued = _count(facts.merge_queue_entries)
    if queued is None:
        reasons.append("the RuleSpec merge queue was not read")
    elif queued != 0:
        reasons.append("the RuleSpec merge queue is not empty")
    prior = _count(facts.prior_dispatches)
    if prior is None:
        reasons.append("earlier automatic signing runs of this head were not read")
    elif prior != 0:
        reasons.append("an automatic signing run was already started for this head")
    return reasons


def decide(facts: Facts) -> Decision:
    """Return the decision for one candidate, with every reason to refuse.

    ``dispatch`` is ``True`` only when the switch is exactly ``True`` and no
    rule refuses. The reasons are complete: a caller can show all of them at
    once.
    """

    if AUTO_PROMOTION_ENABLED is not True:
        return Decision(False, ("automatic promotion is switched off",))
    if not isinstance(facts, Facts):
        return Decision(False, ("the facts were not read",))
    reasons = _pull_request_reasons(facts) + _main_reasons(facts)
    units = _units(facts)
    if units is None:
        reasons.append(f"the candidate does not hold 1 to {MAX_AUTO_UNITS} units")
    else:
        reasons += _scope_reasons(facts, units)
        reasons += _unit_reasons(facts, units)
    reasons += _review_status_reasons(facts)
    reasons += _repository_state_reasons(facts)
    return Decision(not reasons, tuple(reasons))
