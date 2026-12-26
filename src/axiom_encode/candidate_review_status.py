"""The trusted review status of a candidate: read it, and plan to publish it.

NOBODY IS ENROLLED, SO NOTHING IS PUBLISHED. The plan in
docs/automatic-promotion-signing.md authenticates a review result by a commit
status on the exact candidate head: GitHub records who created a status, and
a status cannot be edited or deleted. This module holds the two halves that
need no credential of their own:

* ``read_statuses`` turns the LIST endpoint of commit statuses into the
  ``CommitStatus`` facts of ``auto_promotion_gate``. It never says "complete"
  for a list that it did not read to its end.
* ``plan_publication`` decides whether the review machine may publish one
  status for one head, and with which payload. It refuses unless the account
  that would create the status is enrolled in
  ``auto_promotion_gate.TRUSTED_REVIEW_PUBLISHERS``, which is empty.

Both are pure: the caller passes the function that reads GitHub and the data
that was read. The callers are ``scripts/publish_candidate_review.py`` (an
enrolled person's account, on the review machine) and
``scripts/plan_app_review_status.py`` (an enrolled GitHub App, in a workflow);
both plan with ``plan_publication``.

One review for one set of bytes, and a bounded number for one module: the
ledger is the review machine's own record. The same bytes are not published
with a second review, and one module (the same path or the same citation,
each in any letter case) gets at most ``MAX_REVIEWS_PER_MODULE`` different sets of
bytes published, so a contributor cannot repeat the review by changing a byte
or by renaming the file until it passes. ``count_reviews`` enters every
review the machine made before any other check, so a refusal afterwards does
not leave a review that was shown but not counted.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Callable, Final, Sequence

from axiom_encode import auto_promotion_gate as gate
from axiom_encode import candidate_review_record, reviewed_replacement_review

STATUSES_PER_PAGE: Final = 100
# The reader stops here and reports the list as not completely read. Every
# account with write access can add statuses; the bound keeps a flood from
# costing more than this many requests.
MAX_STATUS_PAGES: Final = 3
# The most different sets of bytes of one module that are reviewed.
MAX_REVIEWS_PER_MODULE: Final = 3
LEDGER_SCHEMA: Final = "axiom-encode/candidate-review-ledger/v2"
_LEDGER_ENTRY_FIELDS: Final = frozenset(
    {
        "citation",
        "module_path",
        "module_sha256",
        "companion_sha256",
        "encoder_version",
        "record_sha256",
        "status",
    }
)
_STATES: Final = ("success", "failure")
# A reviewed replacement (docs/reviewed-replacement-review-record.md): the
# status names one digest of the unit's review record AND its replacement
# review binding, under its own prefix, so that a new-module status never
# stands for a replacement and the other way round.
REPLACEMENT_DESCRIPTION_PREFIX: Final = "replacement-sha256:"
REPLACEMENT_STATUS_SCHEMA: Final = "axiom-encode/replacement-review-status/v1"
# Every status that a well-formed record can have: the ledger holds each
# review that ``count_reviews`` enters, so it must read each of them back.
_LEDGER_STATUSES: Final = frozenset(
    candidate_review_record.STATUSES | {candidate_review_record.STATUS_ERROR}
)


class PublishRefused(ValueError):
    """The review status of this head is not published."""


def _text(value: object) -> bool:
    return type(value) is str


def _status(entry: object) -> gate.CommitStatus | None:
    """One list entry as a fact, or ``None`` when it has another shape."""

    if type(entry) is not dict or "creator" not in entry:
        # A missing creator is not a deleted account: the entry has another
        # shape, so the list is not completely read.
        return None
    creator = entry["creator"]
    # GitHub gives ``null`` for a creator whose account no longer exists.
    # Such a status has no identity and can never be a trusted one.
    if creator is None:
        creator = {}
    elif (
        type(creator) is not dict
        or type(creator.get("id")) is not int
        or not _text(creator.get("login"))
        or not _text(creator.get("type"))
    ):
        # A creator whose identity cannot be read is not "nobody": the list
        # is not completely read.
        return None
    description = entry.get("description")
    if not (_text(entry.get("context")) and _text(entry.get("state"))):
        return None
    if description is not None and not _text(description):
        return None
    return gate.CommitStatus(
        context=entry["context"],
        state=entry["state"],
        description=description,
        creator_id=creator.get("id"),
        creator_login=creator.get("login"),
        creator_type=creator.get("type"),
    )


def read_statuses(
    fetch: Callable[[str], object], repository: str, sha: str
) -> tuple[tuple[gate.CommitStatus, ...], bool]:
    """Return (statuses, complete) for one commit, from the list endpoint.

    ``complete`` is ``True`` only when every page up to a page that is not
    full was read and every entry had the expected shape. A read that fails,
    a response that is not a list, an entry of another shape and a list
    longer than ``MAX_STATUS_PAGES`` pages all give ``False``; the gate
    refuses a list that is not complete.
    """

    statuses: list[gate.CommitStatus] = []
    for page in range(1, MAX_STATUS_PAGES + 1):
        path = (
            f"/repos/{repository}/commits/{sha}/statuses"
            f"?per_page={STATUSES_PER_PAGE}&page={page}"
        )
        try:
            entries = fetch(path)
        except Exception:  # noqa: BLE001 - a read that fails is not complete
            return tuple(statuses), False
        if type(entries) is not list or len(entries) > STATUSES_PER_PAGE:
            return tuple(statuses), False
        for entry in entries:
            status = _status(entry)
            if status is None:
                return tuple(statuses), False
            statuses.append(status)
        if len(entries) < STATUSES_PER_PAGE:
            return tuple(statuses), True
    return tuple(statuses), False


def trusted_review_statuses(
    statuses: Sequence[gate.CommitStatus],
) -> list[gate.CommitStatus]:
    """The review statuses among ``statuses`` that an enrolled publisher made.

    Every other status of the review context carries no weight: every
    account with write access can create one.
    """

    return [
        status
        for status in statuses
        if status.context == gate.REVIEW_STATUS_CONTEXT
        and gate._enrolled_publisher(status)
    ]


def replacement_review_digest(record: object, binding: object) -> str:
    """The digest that a replacement's trusted review status names.

    SHA-256 of the canonical JSON of the record, the binding and a schema
    string. The publisher and the replacement writer compute it from the same
    two plain JSON objects.
    """

    text = candidate_review_record.canonical_json(
        {
            "schema": REPLACEMENT_STATUS_SCHEMA,
            "record": record,
            "replacement_review_binding": binding,
        }
    )
    return hashlib.sha256(text.encode("ascii")).hexdigest()


# --- The review machine's ledger ---------------------------------------------


def empty_ledger() -> dict:
    return {"schema": LEDGER_SCHEMA, "entries": []}


def load_ledger(text: str) -> dict:
    """Read a ledger file. A ledger of another shape refuses: never guess."""

    try:
        ledger = json.loads(text)
    except (ValueError, RecursionError) as exc:
        raise PublishRefused("the ledger is not JSON") from exc
    if (
        type(ledger) is not dict
        or set(ledger) != {"schema", "entries"}
        or ledger["schema"] != LEDGER_SCHEMA
        or type(ledger["entries"]) is not list
    ):
        raise PublishRefused("the ledger has another schema")
    for entry in ledger["entries"]:
        if (
            type(entry) is not dict
            or set(entry) != _LEDGER_ENTRY_FIELDS
            or not all(_text(value) for value in entry.values())
            or not all(
                gate._is_sha256(entry[name])
                for name in ("module_sha256", "companion_sha256", "record_sha256")
            )
            or gate._version(entry["encoder_version"]) is None
            or entry["status"] not in _LEDGER_STATUSES
        ):
            raise PublishRefused("a ledger entry has another shape")
    keys = [json.dumps(entry, sort_keys=True) for entry in ledger["entries"]]
    if len(set(keys)) != len(keys):
        raise PublishRefused("the ledger holds one entry twice")
    return ledger


def _ledger_entry(record: dict) -> dict:
    return {
        "citation": record["citation"],
        "module_path": record["rulespec_path"],
        "module_sha256": record["reviewed"]["rulespec_sha256"],
        "companion_sha256": record["reviewed"]["companion_sha256"],
        "encoder_version": record["encoder"]["version"],
        "record_sha256": candidate_review_record.record_sha256(record),
        "status": record["status"],
    }


def _same_bytes(entry: dict, other: dict) -> bool:
    """The same module and companion bytes, at any path and citation: the
    same content under another name is not reviewed again."""

    return (
        entry["module_sha256"] == other["module_sha256"]
        and entry["companion_sha256"] == other["companion_sha256"]
    )


def _module_group(entries: Sequence[dict], entry: dict) -> list[dict]:
    """The entries of ``entry``'s module, in ledger order.

    Connected, not pairwise: an entry belongs when it shares a path or a
    citation (each in any letter case, as the gate compares them) with
    ``entry`` or with another entry of the group. A chain of renames that
    changes the path and the citation one at a time therefore stays one
    module.
    """

    paths = {entry["module_path"].lower()}
    citations = {entry["citation"].lower()}
    grew = True
    while grew:
        grew = False
        for item in entries:
            path, citation = item["module_path"].lower(), item["citation"].lower()
            if (path in paths or citation in citations) and not (
                path in paths and citation in citations
            ):
                paths.add(path)
                citations.add(citation)
                grew = True
    return [
        item
        for item in entries
        if item["module_path"].lower() in paths or item["citation"].lower() in citations
    ]


def _ledger_step(ledger: dict, record: dict) -> dict | None:
    """The entry to add for ``record``, ``None`` for a known one, or refuse.

    The ledger is read in its order, so a review that ``count_reviews``
    entered before the plan has its place and no more: the first current
    review of a set of bytes is the one that is published, a passed one only
    when no current review of these bytes has another result, and a set of
    bytes is published only when it is among the first
    ``MAX_REVIEWS_PER_MODULE`` sets of its module.
    """

    entry = _ledger_entry(record)
    floor = gate._version(gate.REVIEW_MIN_ENCODER_VERSION)
    assert floor is not None
    earlier = [item for item in ledger["entries"] if _same_bytes(item, entry)]
    # A review from before the floor no longer counts: the reviewer changed.
    current = [
        item
        for item in earlier
        if (gate._version(item["encoder_version"]) or (0, 0, 0)) >= floor
    ]
    if current and current[0]["record_sha256"] != entry["record_sha256"]:
        raise PublishRefused(
            f"{entry['module_path']}: these bytes were already reviewed; the "
            "stored record is published again, not a second review"
        )
    # ``count_reviews`` enters every record it is given, so a passed first
    # review can have a later one beside it. It then stands for nothing.
    if entry["status"] == candidate_review_record.STATUS_PASSED and any(
        item["status"] != candidate_review_record.STATUS_PASSED for item in current
    ):
        raise PublishRefused(
            f"{entry['module_path']}: another review of these bytes did not pass; "
            "a passed review of them is not published"
        )
    versions: list[tuple[str, str, str]] = []
    for item in _module_group(ledger["entries"], entry):
        version = (
            item["module_path"],
            item["module_sha256"],
            item["companion_sha256"],
        )
        if version not in versions:
            versions.append(version)
    these_bytes = (
        entry["module_path"],
        entry["module_sha256"],
        entry["companion_sha256"],
    )
    place = versions.index(these_bytes) if these_bytes in versions else len(versions)
    if place >= MAX_REVIEWS_PER_MODULE:
        raise PublishRefused(
            f"{entry['module_path']}: {MAX_REVIEWS_PER_MODULE} versions of this "
            "module were already reviewed; a further review needs a person"
        )
    return None if current else entry


def count_reviews(ledger: dict, records: Sequence[object]) -> dict:
    """The ledger with every well-formed review of ``records`` entered.

    The review machine calls this first, before it reads the candidate: a
    review that was made counts toward the limits even when the publication
    is refused afterwards (a new head, a closed candidate, a list that was
    not read). It refuses nothing and adds no entry twice; the plan then
    decides with this ledger. A record that is not well formed is not
    entered: the plan refuses it.
    """

    entries = list(ledger["entries"])
    for record in records:
        plain = gate._plain_record(record)
        if plain is None:
            continue
        try:
            if candidate_review_record.record_issues(plain):
                continue
        except Exception:  # noqa: BLE001 - a record that is not judged is not entered
            continue
        entry = _ledger_entry(plain)
        if entry not in entries:
            entries.append(entry)
    return {"schema": LEDGER_SCHEMA, "entries": entries}


# --- The plan of one publication ---------------------------------------------


@dataclass(frozen=True)
class Publisher:
    """The account that would create the status, as GitHub names it."""

    id: object
    login: object
    type: object


@dataclass(frozen=True)
class CommittedUnit:
    """One unit at the candidate head: its files and their digests."""

    citation: str
    module_path: str
    module_sha256: str
    companion_sha256: str


@dataclass(frozen=True)
class Publication:
    """What to send, and the ledger after it was sent."""

    payload: dict
    ledger: dict


def _enrolled(publisher: Publisher) -> bool:
    probe = gate.CommitStatus(
        context=gate.REVIEW_STATUS_CONTEXT,
        state="success",
        description=None,
        creator_id=publisher.id,
        creator_login=publisher.login,
        creator_type=publisher.type,
    )
    return gate._enrolled_publisher(probe)


def enrolled_app() -> Publisher | None:
    """The one enrolled GitHub App, or ``None`` when there is not exactly one.

    The App workflow states with it which account must create the status. Two
    enrolled Apps give ``None``: the plan would not know which one posts.
    """

    apps = [
        Publisher(identity, entry.login, "Bot")
        for identity, entry in gate.TRUSTED_REVIEW_PUBLISHERS.items()
        if type(entry) is gate.AppPublisher
    ]
    if len(apps) != 1 or not _enrolled(apps[0]):
        return None
    return apps[0]


def plan_publication(
    *,
    publisher: Publisher,
    units: Sequence[CommittedUnit],
    records: Sequence[object],
    body_records: Sequence[object],
    statuses: Sequence[gate.CommitStatus],
    statuses_complete: object,
    ledger: dict,
    replacement_binding: object = None,
) -> Publication:
    """Return the one status to create for this head, or refuse.

    ``units`` are the units that the records name, with the digests of the
    bytes committed for them at the candidate head (the gate, not this plan,
    refuses a head that holds a unit without a record); ``records`` are the
    review records to publish, one for each unit; ``body_records`` are the
    records read from the candidate pull request body; ``statuses`` are the
    statuses of the head.

    The state is ``success`` only when every record has the status
    ``passed``; a failed or errored review is published as ``failure``, so
    that it is on the head and in the ledger and cannot be repeated.

    ``replacement_binding`` is the replacement review binding of a reviewed
    replacement (one unit, a passed record): the status then names
    ``replacement_review_digest`` of the record and the binding.
    """

    if not _enrolled(publisher):
        raise PublishRefused(
            "the account that would create the status is not an enrolled "
            "review publisher"
        )
    if not 1 <= len(units) <= gate.MAX_AUTO_UNITS:
        raise PublishRefused(f"a head holds 1 to {gate.MAX_AUTO_UNITS} units")
    # Also by letter case, as the gate refuses them: a status for a head the
    # gate always refuses would spend the head's one trusted status.
    files = {
        path.lower()
        for unit in units
        for path in (str(unit.module_path), gate._companion_of(str(unit.module_path)))
    }
    if len(files) != 2 * len(units):
        raise PublishRefused("two units name the same module")
    if len({str(unit.citation).lower() for unit in units}) != len(units):
        raise PublishRefused("two units name the same citation")
    if statuses_complete is not True:
        raise PublishRefused("the statuses of the head were not completely read")
    if trusted_review_statuses(statuses):
        raise PublishRefused(
            "the head already has a review status by an enrolled publisher"
        )
    plain = [gate._plain_record(record) for record in records]
    if any(record is None for record in plain) or len(plain) != len(units):
        raise PublishRefused("exactly one plain JSON review record for each unit")
    floor = gate._version(gate.REVIEW_MIN_ENCODER_VERSION)
    assert floor is not None
    by_path: dict[str, dict] = {}
    for record in plain:
        assert record is not None
        try:
            issues = candidate_review_record.record_issues(record)
        except Exception as exc:  # noqa: BLE001 - a reader that fails refuses
            raise PublishRefused("a review record was not judged") from exc
        if issues:
            raise PublishRefused("a review record is malformed: " + "; ".join(issues))
        # The gate admits no review from before the floor: a status for one
        # would use the head's one status and could never admit.
        reviewed_with = gate._version(record["encoder"]["version"])
        if reviewed_with is None or reviewed_with < floor:
            raise PublishRefused(
                "a review record is from an encoder version older than "
                f"{gate.REVIEW_MIN_ENCODER_VERSION}"
            )
        by_path[record["rulespec_path"]] = record
    ordered: list[dict] = []
    for unit in sorted(units, key=lambda item: item.module_path):
        record = by_path.get(unit.module_path)
        if record is None:
            raise PublishRefused(f"{unit.module_path}: no review record")
        reviewed = record["reviewed"]
        if (
            record["citation"] != unit.citation
            or reviewed["rulespec_sha256"] != unit.module_sha256
            or reviewed["companion_sha256"] != unit.companion_sha256
        ):
            raise PublishRefused(
                f"{unit.module_path}: the review record is for another citation "
                "or for other bytes than the head holds"
            )
        ordered.append(record)
    # The signing run reads the records from the pull request body; the
    # status must name exactly what the body shows.
    shown = [gate._plain_record(record) for record in body_records]
    # Compared as the text that the gate digests: ``9`` and ``9.0`` are equal
    # values and different records.
    if None in shown or sorted(
        candidate_review_record.canonical_json(record) for record in shown
    ) != sorted(candidate_review_record.canonical_json(record) for record in ordered):
        raise PublishRefused(
            "the candidate pull request body does not show exactly these records"
        )
    entries = list(ledger["entries"])
    for record in ordered:
        entry = _ledger_step({"schema": LEDGER_SCHEMA, "entries": entries}, record)
        if entry is not None:
            entries.append(entry)
    passed = all(
        record["status"] == candidate_review_record.STATUS_PASSED for record in ordered
    )
    if replacement_binding is None:
        description = gate.REVIEW_DESCRIPTION_PREFIX + gate.records_digest(ordered)
    else:
        description = REPLACEMENT_DESCRIPTION_PREFIX + replacement_review_digest(
            ordered[0],
            _replacement_binding(replacement_binding, units, ordered, passed),
        )
    payload = {
        "context": gate.REVIEW_STATUS_CONTEXT,
        "state": _STATES[0] if passed else _STATES[1],
        "description": description,
    }
    return Publication(payload, {"schema": LEDGER_SCHEMA, "entries": entries})


def _replacement_binding(
    binding: object,
    units: Sequence[CommittedUnit],
    records: Sequence[dict],
    passed: bool,
) -> dict:
    """The plain binding of the one replaced unit, or refuse.

    Only what the review machine can see: the binding is the one written
    for this record (its review digest) and for the bytes at the head. The
    signing run verifies the rest against the predecessor on main.
    """

    plain = gate._plain_record(binding)
    if len(units) != 1 or len(records) != 1:
        raise PublishRefused("a replacement status is for exactly one unit")
    if not passed:
        raise PublishRefused("a replacement binding exists only for a passed review")
    (unit,) = units
    (record,) = records
    if (
        plain is None
        or plain.get("schema") != reviewed_replacement_review.BINDING_SCHEMA
        or plain.get("rulespec_path") != unit.module_path
        or plain.get("new")
        != {
            "rulespec_sha256": unit.module_sha256,
            "companion_sha256": unit.companion_sha256,
        }
        or plain.get("generalist_review_sha256")
        != reviewed_replacement_review.canonical_sha256(
            record.get(candidate_review_record.GENERALIST_REVIEW_FIELD)
        )
    ):
        raise PublishRefused(
            "the replacement binding is not the binding of this record and of "
            "the bytes at the head"
        )
    return plain
