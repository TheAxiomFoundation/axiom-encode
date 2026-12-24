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

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Final, Mapping, Sequence

from axiom_encode import candidate_review_record
from axiom_encode.rulespec_citation_paths import (
    RULESPEC_ATOMIC_ROOTS,
    citation_rulespec_path,
)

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
# ``records_digest``: the SHA-256 of the canonical JSON list of the units'
# review records, in the order of their module paths. The gate computes that
# digest itself from the same records that it judges.
REVIEW_STATUS_CONTEXT: Final = "axiom/candidate-review"
REVIEW_DESCRIPTION_PREFIX: Final = "records-sha256:"

# The oldest encoder version whose review is accepted. Raise it in a reviewed
# change whenever the reviewer (prompt, source text given to it, verdict
# rule) changes in a way that makes earlier reviews unequal to present ones.
REVIEW_MIN_ENCODER_VERSION: Final = "0.2.2436"

# The most units of one automatic promotion. Not above the limit of one
# signing run (``reviewed_pr_admission.MAX_PROMOTION_UNITS``); a test pins
# that relation. One below that limit, to keep room in the anonymous request
# budget of the run (docs/reviewed-pr-promotion.md) for the status pages.
MAX_AUTO_UNITS: Final[int] = 5

_SHA1 = re.compile(r"[0-9a-f]{40}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_VERSION = re.compile(r"(0|[1-9][0-9]{0,8})\.(0|[1-9][0-9]{0,8})\.(0|[1-9][0-9]{0,8})")
_REPOSITORY = re.compile(r"TheAxiomFoundation/rulespec-[a-z]{2}")
_MODULE_SUFFIX: Final = ".yaml"
_COMPANION_SUFFIX: Final = ".test.yaml"
# A module path: a jurisdiction (the repository's country, or the country
# with one subdivision), one of the RuleSpec roots, then one or more further
# segments. No segment starts with a dot, so no hidden directory and no
# ``..``; a leading ``/`` gives an empty first segment and is refused.
_JURISDICTION = re.compile(r"[a-z]{2}(-[a-z]{2})?")
_SEGMENT = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9._-]{0,254}")
# A citation as the signing admission's selector takes it
# (``reviewed_pr_admission.PromotionSelector``): the same characters, no
# empty, ``.`` or ``..`` segment, and the repository's country first.
_CITATION = re.compile(r"[A-Za-z0-9._/-]{1,512}")


@dataclass(frozen=True)
class Unit:
    """One module of the candidate, with the facts read for it."""

    citation: object
    module_path: object
    companion_path: object
    # SHA-256 of the two files at the candidate head.
    module_sha256: object
    companion_sha256: object
    # Executable rules in the module at the candidate head.
    rule_count: object
    # The unit's review record (``axiom-encode/candidate-review-record/v1``)
    # as parsed JSON. The gate checks it and takes its digest; the caller
    # passes no field of it separately.
    record: object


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
    # Every status of ``head_sha`` from the LIST endpoint
    # (``/commits/{sha}/statuses``, every page), and whether the list is
    # complete. Never the combined endpoint: it shows only the newest status
    # of a context and would hide an earlier failed review.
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
    # A signing run that decides again counts the other runs, never itself.
    prior_dispatches: object
    # Sign at landing time: a manifest binds the corpus release, so a new pin
    # makes every signature that has not landed stale. Numbers of the open
    # pull requests that are not a draft and change a corpus pin file, and of
    # all open pull requests, drafts included, that hold an encoding manifest
    # which can land on the present pin (the signing lane opens its pull
    # requests as drafts).
    corpus_pin_pull_requests: object
    signed_pull_requests: object


@dataclass(frozen=True)
class Decision:
    dispatch: bool
    reasons: tuple[str, ...]


def _text(value: object) -> bool:
    """Exactly ``str``: a subclass could answer comparisons as it likes."""

    return type(value) is str


def _version(value: object) -> tuple[int, int, int] | None:
    if not _text(value):
        return None
    match = _VERSION.fullmatch(value)
    if match is None:
        return None
    return (int(match[1]), int(match[2]), int(match[3]))


def _is_sha1(value: object) -> bool:
    return _text(value) and _SHA1.fullmatch(value) is not None


def _is_sha256(value: object) -> bool:
    return _text(value) and _SHA256.fullmatch(value) is not None


def _sequence(value: object) -> tuple | None:
    """A copy of an exact ``list`` or ``tuple``, or ``None``.

    Compared by identity: ``type(x) in (list, tuple)`` uses ``==`` on the
    type, which a metaclass can answer as it likes. The copy is taken once,
    and every rule reads only the copy, so a collection cannot show one set
    of entries to a check and another to the use.
    """

    if type(value) is list or type(value) is tuple:
        return tuple(value)
    return None


def _count(value: object) -> int | None:
    """A non-negative integer count; ``bool`` is not a count."""

    if type(value) is not int or value < 0:
        return None
    return value


def _pull_request_numbers(value: object) -> tuple[int, ...] | None:
    """Pull request numbers, or ``None``; ``bool`` is not a number."""

    numbers = _sequence(value)
    if numbers is None or not all(type(item) is int and item > 0 for item in numbers):
        return None
    return numbers


def _named(numbers: Sequence[int]) -> str:
    """At most five pull requests by number, and how many more there are."""

    shown = ", ".join(f"#{number}" for number in numbers[:5])
    more = len(numbers) - 5
    return f"{shown} and {more} more" if more > 0 else shown


def _companion_of(module_path: str) -> str:
    return module_path[: -len(_MODULE_SUFFIX)] + _COMPANION_SUFFIX


def _is_module_path(path: object, country: str) -> bool:
    if not _text(path):
        return False
    assert isinstance(path, str)
    if not path.endswith(_MODULE_SUFFIX) or path.endswith(_COMPANION_SUFFIX):
        return False
    segments = path.split("/")
    if len(segments) < 3 or len(path) > 512:
        return False
    if not all(_SEGMENT.fullmatch(segment) for segment in segments):
        return False
    jurisdiction = segments[0]
    return (
        _JURISDICTION.fullmatch(jurisdiction) is not None
        and jurisdiction[:2] == country
        and segments[1] in RULESPEC_ATOMIC_ROOTS
    )


def _is_citation(citation: object, country: str) -> bool:
    if not _text(citation):
        return False
    assert isinstance(citation, str)
    return (
        _CITATION.fullmatch(citation) is not None
        and not any(part in ("", ".", "..") for part in citation.split("/"))
        and (citation.startswith(country + "/") or citation.startswith(country + "-"))
    )


def _is_path_of_citation(module_path: str, citation: str) -> bool:
    """Whether the module lies at the one RuleSpec path of its citation.

    The path rule that ``review-record create`` and the signing helpers use.
    Without it a review of one source unit could admit a module at the path
    of another one.
    """

    try:
        return citation_rulespec_path(citation).as_posix() == module_path
    except Exception:  # noqa: BLE001 - a citation without a path refuses
        return False


def _plain_record(record: object) -> dict | None:
    """A copy of ``record`` made only of plain JSON values, or ``None``.

    The gate judges and digests this copy and nothing else, so an object that
    answers comparisons or iteration as it likes has no effect, and a value
    that is not JSON refuses. Every ``Exception`` of a hostile object refuses.
    """

    try:
        plain = json.loads(candidate_review_record.canonical_json(record))
    except Exception:  # noqa: BLE001 - any failure to serialize refuses
        return None
    return plain if type(plain) is dict else None


def records_digest(records: Sequence[object]) -> str:
    """The digest that a trusted review status names for these records."""

    text = candidate_review_record.canonical_json(list(records))
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def _pull_request_reasons(facts: Facts) -> list[str]:
    reasons: list[str] = []
    repository = facts.repository
    # One two-letter country: the form of the lane's ``country`` input. A
    # repository of one subdivision is not a target of this lane.
    if not _text(repository) or _REPOSITORY.fullmatch(str(repository)) is None:
        return ["the repository is not a RuleSpec repository of the organization"]
    if not (_text(facts.pr_state) and facts.pr_state == "open"):
        reasons.append("the candidate pull request is not open")
    if facts.pr_draft is not False:
        reasons.append("the candidate pull request is a draft")
    for value in (facts.head_repository, facts.base_repository):
        if not (_text(value) and value == repository):
            reasons.append(
                "the candidate head and base are not both in the RuleSpec repository"
            )
            break
    if not (_text(facts.base_ref) and facts.base_ref == "main"):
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
        not (_text(facts.compare_status) and facts.compare_status == "ahead")
        or facts.compare_merge_base_sha != facts.main_head_sha
        or facts.head_sha == facts.main_head_sha
    ):
        reasons.append("the candidate does not contain the current main head")
    return reasons


def _units(facts: Facts) -> tuple[Unit, ...] | None:
    units = _sequence(facts.units)
    if units is None:
        return None
    if not 1 <= len(units) <= MAX_AUTO_UNITS:
        return None
    if not all(type(unit) is Unit for unit in units):
        return None
    return units


def _scope_reasons(facts: Facts, units: Sequence[Unit]) -> list[str]:
    country = str(facts.repository)[-2:]
    expected: set[str] = set()
    for unit in units:
        module = unit.module_path
        if not _is_module_path(module, country):
            return ["a unit's module is not a RuleSpec module path of this repository"]
        assert isinstance(module, str)
        companion = unit.companion_path
        if not (_text(companion) and companion == _companion_of(module)):
            return ["a unit is not one module with its own companion test file"]
        expected.update((module, _companion_of(module)))
    # Also by letter case: two such files are one file on a checkout that
    # ignores case.
    if len({path.lower() for path in expected}) != 2 * len(units):
        return ["two units name the same file"]
    files = _sequence(facts.changed_files)
    unread = ["the list of changed files was not completely read"]
    if facts.changed_files_complete is not True or files is None:
        return unread
    if not all(
        type(entry) is ChangedFile and _text(entry.path) and _text(entry.status)
        for entry in files
    ):
        return unread
    reasons: list[str] = []
    paths = [entry.path for entry in files]
    # The index file that the owner-dispatch admission also admits is not a
    # unit's file: a candidate that changes it is refused here.
    if len(paths) != len(expected) or set(paths) != expected:
        reasons.append(
            "the candidate changes a file that is not a unit's module or "
            "companion, or lacks one of them"
        )
    if any(entry.status != "added" for entry in files):
        reasons.append("a changed file is not a new file")
    return reasons


def _unit_reasons(
    facts: Facts, units: Sequence[Unit]
) -> tuple[list[str], list[tuple[str, dict]]]:
    """Rules for each unit, and the plain record of every admitted unit.

    Called only after the scope rule accepted, so every module path is text.
    """

    signing = _version(facts.signing_encoder_version)
    floor = _version(REVIEW_MIN_ENCODER_VERSION)
    if signing is None or floor is None:
        return ["the signing encoder version was not read"], []
    country = str(facts.repository)[-2:]
    reasons: list[str] = []
    admitted: list[tuple[str, dict]] = []
    # The signing selector takes one unit per citation; two units of one
    # citation (also by letter case) are refused before it is asked.
    citations = [
        str(unit.citation).lower()
        for unit in units
        if _is_citation(unit.citation, country)
    ]
    if len(set(citations)) != len(citations):
        reasons.append("two units name the same citation")
    for unit in units:
        name = str(unit.module_path)
        rules = _count(unit.rule_count)
        if rules is None:
            reasons.append(f"{name}: the rule count was not read")
        elif rules < 1:
            reasons.append(f"{name}: the module has no executable rule")
        citation = unit.citation
        if not _is_citation(citation, country):
            reasons.append(f"{name}: the citation was not read")
            continue
        if not _is_path_of_citation(name, str(citation)):
            reasons.append(f"{name}: the module is not at the path of its citation")
        if not (_is_sha256(unit.module_sha256) and _is_sha256(unit.companion_sha256)):
            reasons.append(f"{name}: the file digests were not read")
            continue
        record = _plain_record(unit.record)
        if record is None:
            reasons.append(f"{name}: the review record is not plain JSON")
            continue
        try:
            issues = candidate_review_record.unit_record_issues(
                record,
                citation=str(citation),
                rulespec_path=name,
                rulespec_sha256=str(unit.module_sha256),
                companion_sha256=str(unit.companion_sha256),
                encoder_version=str(facts.signing_encoder_version),
            )
        except Exception:  # noqa: BLE001 - a reader that fails refuses
            reasons.append(f"{name}: the review record was not judged")
            continue
        if issues:
            reasons.append(f"{name}: no admitting review record: " + "; ".join(issues))
            continue
        reviewed = _version(record["encoder"]["version"])
        if reviewed is None or reviewed < floor:
            reasons.append(
                f"{name}: the review is from an encoder version older than "
                f"{REVIEW_MIN_ENCODER_VERSION}"
            )
            continue
        admitted.append((name, record))
    return reasons, admitted


def _readable_status(status: object) -> bool:
    """A status whose every field has its type: text, and an identity that
    is either complete (``int`` id, text login and type) or absent (all
    ``None``, a deleted account). Anything else is not read, and a list
    that holds it is not completely read: a malformed earlier status must
    not be skipped as if it were another account's."""

    if type(status) is not CommitStatus:
        return False
    if not (_text(status.context) and _text(status.state)):
        return False
    if status.description is not None and not _text(status.description):
        return False
    identity = (status.creator_id, status.creator_login, status.creator_type)
    if all(part is None for part in identity):
        return True
    return (
        type(status.creator_id) is int
        and _text(status.creator_login)
        and _text(status.creator_type)
    )


def _enrolled_publisher(status: CommitStatus) -> bool:
    identity = status.creator_id
    if type(identity) is not int:
        return False
    login = TRUSTED_REVIEW_PUBLISHERS.get(identity)
    return (
        login is not None
        and _text(status.creator_login)
        and status.creator_login == login
        and _text(status.creator_type)
        and status.creator_type == "User"
    )


def _review_status_reasons(
    facts: Facts, records: Sequence[tuple[str, dict]] | None
) -> list[str]:
    statuses = _sequence(facts.statuses)
    unread = ["the commit statuses of the candidate head were not completely read"]
    if facts.statuses_complete is not True or statuses is None:
        return unread
    if not all(_readable_status(status) for status in statuses):
        return unread
    # Statuses of the review context by an account that is not enrolled carry
    # no weight in either direction: every account with write access can
    # create one.
    trusted = [
        status
        for status in statuses
        if _text(status.context)
        and status.context == REVIEW_STATUS_CONTEXT
        and _enrolled_publisher(status)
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
    if not (_text(status.state) and status.state == "success"):
        reasons.append("the trusted review status is not success")
    if records is None:
        return reasons
    # The digest of the same plain records that the unit rules judged, in the
    # order of their module paths.
    try:
        expected = REVIEW_DESCRIPTION_PREFIX + records_digest(
            [record for _, record in sorted(records, key=lambda item: item[0])]
        )
    except Exception:  # noqa: BLE001 - a digest that fails refuses
        return reasons + ["the digest of the review records was not computed"]
    if not (_text(status.description) and status.description == expected):
        reasons.append(
            "the trusted review status is for other review records than the "
            "candidate shows"
        )
    return reasons


def landing_reasons(pin_changes: object, signed_units: object) -> list[str]:
    """Why a new signature must wait for a landing; the dispatcher asks too."""

    reasons = []
    pins = _pull_request_numbers(pin_changes)
    if pins is None:
        reasons.append("the open changes of the corpus pin were not read")
    elif pins:
        reasons.append(
            "a ready pull request changes the corpus pin, or has too many files "
            f"to tell: {_named(pins)}"
        )
    signed = _pull_request_numbers(signed_units)
    if signed is None:
        reasons.append("the signed units that have not landed were not read")
    elif signed:
        reasons.append(
            "another signed unit has not landed, or a pull request may hold one: "
            f"{_named(signed)}"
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
    reasons += landing_reasons(
        facts.corpus_pin_pull_requests, facts.signed_pull_requests
    )
    return reasons


def decide(facts: Facts) -> Decision:
    """Return the decision for one candidate, with the reasons to refuse.

    ``dispatch`` is ``True`` only when the switch is exactly ``True`` and no
    rule refuses. Independent rules report together. A rule that needs an
    earlier one (the unit rules need a readable repository and scope) is not
    evaluated after that one refused.
    """

    if AUTO_PROMOTION_ENABLED is not True:
        return Decision(False, ("automatic promotion is switched off",))
    if type(facts) is not Facts:
        return Decision(False, ("the facts were not read",))
    try:
        return _decide(facts)
    except Exception:  # noqa: BLE001 - facts that cannot be judged refuse
        return Decision(False, ("the facts were not read",))


def _decide(facts: Facts) -> Decision:
    reasons = _pull_request_reasons(facts)
    if not (_text(facts.repository) and _REPOSITORY.fullmatch(str(facts.repository))):
        return Decision(False, tuple(reasons))
    reasons += _main_reasons(facts)
    units = _units(facts)
    judged: Sequence[tuple[str, dict]] | None = None
    if units is None:
        reasons.append(f"the candidate does not hold 1 to {MAX_AUTO_UNITS} units")
    else:
        scope = _scope_reasons(facts, units)
        reasons += scope
        if not scope:
            unit_reasons, admitted = _unit_reasons(facts, units)
            reasons += unit_reasons
            if not unit_reasons:
                judged = admitted
    reasons += _review_status_reasons(facts, judged)
    reasons += _repository_state_reasons(facts)
    return Decision(not reasons, tuple(reasons))
