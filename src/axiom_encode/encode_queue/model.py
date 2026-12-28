"""State machine and document schemas of the central encode queue.

Pure functions, no I/O. Four kinds of document hold the queue:

``packages.json``
    The priority list people maintain: one entry per (program, jurisdiction)
    package with a rank and a status.
``units/<package>.json``
    The derived membership of one package. Only ``build`` writes it.
``ledger/<package>.json``
    One entry per unit of the package that is not simply ``ready``: the
    lease, the owner and the outcome. One shard per package, so a write
    carries only the shard it changed.

``lists/<name>.json``
    A list that a person publishes as a whole (replace, never edit). The
    first is ``lists/holds.json``: units that must not be claimed, encoded
    or published now (:func:`validate_holds`, :class:`HoldIndex`). The
    second is ``lists/attempts.json``: the attempts of the owner's own
    encode chain (machine 1), so that one attempt per unit holds across
    machine 1 and the queue (:func:`validate_attempts`,
    :class:`AttemptIndex`).

A unit with no ledger entry is ``ready``. The state of a unit is always read
through :func:`effective_state`, so an expired lease returns the unit to
``ready`` with no sweeper process.

Every document is validated when it is read (:func:`validate_packages`,
:func:`validate_units`, :func:`validate_ledger`, :func:`validate_holds`,
:func:`validate_attempts`).
The queue branch can be
edited by anyone with write access, so no stored value is trusted: unknown
fields are refused, citations must match the citation grammar, and the
RuleSpec target path is never stored. :func:`target_path` recomputes it from
the citation each time.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime, timedelta
from typing import Any

PACKAGES_SCHEMA = "axiom-encode/central-queue/packages/v1"
UNITS_SCHEMA = "axiom-encode/central-queue/units/v2"
LEDGER_SCHEMA = "axiom-encode/central-queue/ledger/v2"
HOLDS_SCHEMA = "axiom-encode/central-queue/holds/v1"
ATTEMPTS_SCHEMA = "axiom-encode/central-queue/attempts/v1"
CLAIMS_SCHEMA = "axiom-encode/central-queue/direct-claims/v1"
HOLDS_GUARD_SCHEMA = "axiom-encode/central-queue/holds-guard/v1"

PACKAGES_DOC = "packages.json"
HOLDS_LIST = "holds"
ATTEMPTS_LIST = "attempts"
# The direct claims of parties outside the packages (``claim --citation``).
CLAIMS_LIST = "direct_claims"
# The input of the hold list's shrink guard: per source, the holds that its
# files named at the last publish, before a ``scope: all`` publish left out
# the rows below a held row of the same source. Not part of the list: no
# reader of the list opens it (readers go through ``lists/holds.json`` and
# the shards it names), so code that does not know it is not affected. It
# is written in the commit of the hold index and names the list it counts
# (``list_sha256``); a guard file of another list is not used.
HOLDS_GUARD_DOC = "lists/holds-guard.json"

READY = "ready"
RESERVED = "reserved"
ENCODING = "encoding"
CANDIDATE = "candidate"
SIGNING = "signing"
IN_TRAIN = "in_train"
LANDED = "landed"
REFUSED = "refused"
BLOCKED = "blocked"

STATES = (
    READY,
    RESERVED,
    ENCODING,
    CANDIDATE,
    SIGNING,
    IN_TRAIN,
    LANDED,
    REFUSED,
    BLOCKED,
)
# States that hold a lease: the owner must heartbeat or the unit returns.
ACTIVE_LEASE_STATES = (RESERVED, ENCODING)

# from-state -> states a report may move the unit to.
TRANSITIONS: dict[str, tuple[str, ...]] = {
    READY: (BLOCKED,),
    RESERVED: (ENCODING, CANDIDATE, REFUSED, BLOCKED, READY),
    ENCODING: (CANDIDATE, REFUSED, BLOCKED, READY),
    CANDIDATE: (SIGNING, IN_TRAIN, LANDED, REFUSED, BLOCKED, READY),
    SIGNING: (IN_TRAIN, LANDED, CANDIDATE, REFUSED, BLOCKED, READY),
    IN_TRAIN: (LANDED, CANDIDATE, REFUSED, BLOCKED, READY),
    REFUSED: (READY, BLOCKED),
    BLOCKED: (READY,),
    LANDED: (),
}

PACKAGE_ACTIVE = "active"
PACKAGE_PAUSED = "paused"
PACKAGE_BLOCKED = "blocked"
PACKAGE_STATUSES = (PACKAGE_ACTIVE, PACKAGE_PAUSED, PACKAGE_BLOCKED)

DEFAULT_LEASE_SECONDS = 30 * 60
MIN_LEASE_SECONDS = 60
MAX_LEASE_SECONDS = 6 * 60 * 60
# The lease clock is the server's (the store gives the time). The grace
# covers the delay between a decision and its commit.
LEASE_GRACE_SECONDS = 120
# A refused unit is ready again under another encoder version, this many
# times in all. After that it is blocked until a person requeues it.
MAX_ATTEMPTS = 3
MAX_CLAIM_COUNT = 40
MAX_TEXT = 500
MAX_CITATION = 300

# A hold says that a unit must not be claimed, encoded or published now.
# ``queue``: the owner's queue holds (for example lost corpus text).
# ``signing``: the owner's holds from signing (for example a start date with
# no basis). The central queue treats both kinds the same; the kind says
# which list of the owner the hold came from.
HOLD_QUEUE = "queue"
HOLD_SIGNING = "signing"
HOLD_KINDS = (HOLD_QUEUE, HOLD_SIGNING)
# ``unit``: the hold names one unit. (A unit row that names no member of the
# queue but has members below it is published as one hold per such member,
# fail closed.) ``tree``: the hold names a corpus row;
# it holds that row, every unit below it (its text comes from the row) and
# every unit above it (a parent takes the text of its children). This is the
# rule of the owner's corpus hold file.
HOLD_MATCH_UNIT = "unit"
HOLD_MATCH_TREE = "tree"
HOLD_MATCHES = (HOLD_MATCH_UNIT, HOLD_MATCH_TREE)
# The matches whose row holds everything that a row of the same match on a
# citation below it holds (:class:`HoldIndex`): a ``unit`` row holds every
# unit below it, and a ``tree`` row also holds the units above it. A
# ``scope: all`` publish leaves out a row below a row of its own source
# with such a match (``publish_holds``). A new match that is not listed
# here drops nothing.
HOLD_MATCHES_CLOSING_BELOW = (HOLD_MATCH_UNIT, HOLD_MATCH_TREE)
# The category of a unit that a hold blocked after its claim. Not an attempt:
# the unit is ready again when the hold is removed (``publish_holds``).
HOLD_CATEGORY = "queue-hold"
# A list filtered to the queue stays small; a ``scope: all`` list holds
# every row of the owner's files (about 50,000 in December 2026).
MAX_HOLDS = 200_000
MAX_HOLD_CLASS = 120
# ``scope: all``: a published list that keeps every row of its files, also
# the rows outside the queue, so a party outside the queue can check any
# citation (``queue check``). Without the field the list keeps only the rows
# that apply to units of the queue. A ``scope: all`` list was not filtered,
# so a seed or build never makes it stale.
LIST_SCOPE_ALL = "all"
LIST_SCOPES = (LIST_SCOPE_ALL,)
# A published list, all its rows together, serialized as one document. The
# store keeps it in shards of at most 3 MB (``shards.py``); over this total a
# publish is refused, since every claim reads the whole list. A guard: a
# list over it is refused whole, never cut.
MAX_LIST_BYTES = 25_000_000
# An attempt of machine 1 (the owner's own encode chain), as the attempt
# list publishes it. ``candidate``: the unit is encoded there. ``refused``:
# a gate verdict that is not a candidate. ``blocked``: machine 1 stopped the
# unit before the model (for example a module on main cites it).
# ``unknown``: the attempt may have reached the model and its result is not
# known (a timeout, a crash, a limit); it blocks like a candidate (fail
# closed).
ATTEMPT_CANDIDATE = "candidate"
ATTEMPT_REFUSED = "refused"
ATTEMPT_BLOCKED = "blocked"
ATTEMPT_UNKNOWN = "unknown"
ATTEMPT_OUTCOMES = (
    ATTEMPT_CANDIDATE,
    ATTEMPT_REFUSED,
    ATTEMPT_BLOCKED,
    ATTEMPT_UNKNOWN,
)
# Outcomes that block a unit for every encoder version, also without
# ``one_attempt``: the unit is encoded, or may be.
ATTEMPT_EVERY_VERSION = (ATTEMPT_CANDIDATE, ATTEMPT_UNKNOWN)
# The list keeps one attempt per (citation, encoder version): the most
# blocking outcome of all rows, first here.
ATTEMPT_BLOCKING_ORDER = (
    ATTEMPT_CANDIDATE,
    ATTEMPT_UNKNOWN,
    ATTEMPT_REFUSED,
    ATTEMPT_BLOCKED,
)
# The kind of an attempt source. One kind today: the results of the owner's
# local runner.
ATTEMPT_KIND_LOCAL = "local-runner"
ATTEMPT_KINDS = (ATTEMPT_KIND_LOCAL,)
# One entry per (citation, encoder version). About 14,000 after the first
# month of machine 1; a publish over the cap is refused, which would leave
# new attempts unpublished, so the cap has a wide margin.
MAX_ATTEMPT_ENTRIES = 200_000
_SOURCE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}")
_SHA256_RE = re.compile(r"[0-9a-f]{64}")

_ID_RE = re.compile(r"[a-z0-9][a-z0-9._-]{0,62}")
_OWNER_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,62}")
_CATEGORY_RE = re.compile(r"[a-z0-9][a-z0-9_.:/-]{0,119}")
_VERSION_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]{0,39}")
_REQUEST_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{7,79}")
_LEASE_RE = re.compile(r"([a-z0-9][a-z0-9._-]{0,62}):[0-9a-f]{32}")
_REF_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,99}")
_JURISDICTION_RE = re.compile(r"[a-z]{2}(-[a-z0-9]{2,8})?")
# The characters that corpus citation paths use today. No control
# character, quote, backslash or shell metacharacter.
_SEGMENT_RE = re.compile(r"[A-Za-z0-9(][A-Za-z0-9 ._:()–-]*")


class QueueError(Exception):
    """A queue request that is refused. The queue is unchanged."""


class HoldListError(QueueError):
    """A claim that waits for the next publish of the hold list."""


class StaleHoldsError(HoldListError):
    """A claim on a package whose members changed since the hold list was
    published. The claim waits for the next publish."""


class DamagedHoldsError(HoldListError):
    """The stored hold list fails its check. Nothing is claimed until the
    next publish repairs it."""


class StaleAttemptsError(StaleHoldsError):
    """As :class:`StaleHoldsError`, for the attempt list of machine 1."""

    list_name = "attempts"


class DamagedAttemptsError(DamagedHoldsError):
    """As :class:`DamagedHoldsError`, for the attempt list of machine 1."""

    list_name = "attempts"


class DamagedClaimsError(DamagedHoldsError):
    """As :class:`DamagedHoldsError`, for the list of direct claims."""

    list_name = "direct_claims"


def utc_now() -> datetime:
    return datetime.now(UTC).replace(microsecond=0)


def format_time(moment: datetime) -> str:
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_time(text: Any) -> datetime:
    if not isinstance(text, str):
        raise QueueError(f"invalid time {text!r}")
    try:
        return datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)
    except ValueError:
        raise QueueError(f"invalid time {text!r}") from None


# ------------------------------------------------------------------ identifiers


def check_package_id(identifier: Any) -> str:
    if not isinstance(identifier, str) or not _ID_RE.fullmatch(identifier):
        raise QueueError(f"invalid package id: {identifier!r}")
    return identifier


def package_id(program: str, jurisdiction: str) -> str:
    if not isinstance(program, str) or not isinstance(jurisdiction, str):
        raise QueueError("program and jurisdiction must be text")
    return check_package_id(f"{program}-{jurisdiction}".lower())


def units_doc(package: str) -> str:
    return f"units/{check_package_id(package)}.json"


def ledger_doc(package: str) -> str:
    return f"ledger/{check_package_id(package)}.json"


def list_doc(name: str) -> str:
    """The document of a published list, for example ``lists/holds.json``."""

    return f"lists/{check_package_id(name)}.json"


def new_lease_id(package: str, token: str) -> str:
    return f"{check_package_id(package)}:{token}"


def lease_package(lease_id: Any) -> str:
    """The package of a lease id (``<package>:<32 hex>``)."""

    match = _LEASE_RE.fullmatch(lease_id) if isinstance(lease_id, str) else None
    if not match:
        raise QueueError(f"invalid lease id: {lease_id!r}")
    return match.group(1)


def check_owner(machine: Any, person: Any) -> dict[str, str]:
    for label, value in (("machine", machine), ("person", person)):
        if not isinstance(value, str) or not _OWNER_RE.fullmatch(value):
            raise QueueError(
                f"{label} must be 1-63 characters of letters, digits, '.', '_' or '-'"
            )
    return {"machine": machine, "person": person}


def check_person(person: Any) -> str:
    return check_owner("any", person)["person"]


def check_category(category: Any) -> str:
    if not isinstance(category, str) or not _CATEGORY_RE.fullmatch(category):
        raise QueueError(
            "a refused unit needs a category such as "
            "'validation/tests-coverage' (lower case, no spaces)"
        )
    return category


def check_version(version: Any) -> str:
    if not isinstance(version, str) or not _VERSION_RE.fullmatch(version):
        raise QueueError(f"invalid encoder version: {version!r}")
    return version


def check_request_id(request_id: Any) -> str:
    if not isinstance(request_id, str) or not _REQUEST_RE.fullmatch(request_id):
        raise QueueError(
            "request id must be 8-80 characters of letters, digits, '.', '_' or '-'"
        )
    return request_id


def check_lease_seconds(seconds: Any) -> int:
    if (
        not isinstance(seconds, int)
        or isinstance(seconds, bool)
        or not MIN_LEASE_SECONDS <= seconds <= MAX_LEASE_SECONDS
    ):
        raise QueueError(
            f"lease must be {MIN_LEASE_SECONDS} to {MAX_LEASE_SECONDS} seconds"
        )
    return seconds


def check_text(value: Any, label: str, *, required: bool = False) -> str:
    """Free text of bounded length on one line set (no control characters)."""

    if value is None:
        value = ""
    if not isinstance(value, str):
        raise QueueError(f"{label} must be text")
    value = value.strip()
    if len(value) > MAX_TEXT:
        raise QueueError(f"{label} is longer than {MAX_TEXT} characters")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise QueueError(f"{label} has a control character")
    if required and not value:
        raise QueueError(f"{label} is required")
    return value


def check_citation(citation: Any) -> str:
    """A corpus citation path: ``<jurisdiction>/<kind>/<segment>...``."""

    if not isinstance(citation, str) or not 0 < len(citation) <= MAX_CITATION:
        raise QueueError(f"invalid citation: {citation!r:.80}")
    segments = citation.split("/")
    if (
        len(segments) < 3
        or not _JURISDICTION_RE.fullmatch(segments[0])
        or any(
            not _SEGMENT_RE.fullmatch(segment)
            or segment != segment.strip()
            or set(segment) <= {"."}
            for segment in segments[1:]
        )
    ):
        raise QueueError(f"invalid citation: {citation!r:.80}")
    return citation


def target_path(citation: str) -> str:
    """The RuleSpec path of a unit, computed from its citation.

    The path is never read from a queue document.
    """

    from axiom_encode.rulespec_citation_paths import citation_rulespec_path

    check_citation(citation)
    try:
        path = citation_rulespec_path(citation)
    except ValueError as error:
        raise QueueError(f"{citation} has no RuleSpec path: {error}") from None
    text = path.as_posix()
    if path.is_absolute() or ".." in path.parts or not text.endswith(".yaml"):
        raise QueueError(f"{citation} has no safe RuleSpec path")
    return text


# -------------------------------------------------------------------- documents


def _keys(
    value: Any,
    where: str,
    required: dict[str, type | tuple[type, ...]],
    optional: dict[str, type | tuple[type, ...]] | None = None,
) -> dict[str, Any]:
    """Refuse a mapping with a missing, unknown or wrongly typed field."""

    optional = optional or {}
    if not isinstance(value, dict):
        raise QueueError(f"{where} is not a mapping")
    unknown = sorted(set(value) - set(required) - set(optional))
    if unknown:
        raise QueueError(f"{where} has unknown fields {unknown}")
    missing = sorted(set(required) - set(value))
    if missing:
        raise QueueError(f"{where} lacks fields {missing}")
    for key, item in value.items():
        expected = required.get(key) or optional[key]
        if isinstance(item, bool) and expected is not bool:
            raise QueueError(f"{where}.{key} has the wrong type")
        if not isinstance(item, expected):
            raise QueueError(f"{where}.{key} has the wrong type")
    return value


def _count(value: Any, where: str, *, minimum: int = 0) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise QueueError(f"{where} is not a count")
    return value


def empty_packages() -> dict[str, Any]:
    return {"schema": PACKAGES_SCHEMA, "packages": []}


def empty_ledger(package: str) -> dict[str, Any]:
    return {"schema": LEDGER_SCHEMA, "package": package, "units": {}}


# ``packages.json`` field ``holds``: set by the first hold publish. From then
# on a hold list must exist; a missing one counts as damaged. Code older than
# the hold list refuses this unknown field, so an older kit stops at the whole
# queue instead of claiming units it cannot check.
PACKAGES_HOLDS_FIELD = "holds"
HOLDS_REQUIRED = "required"
# ``packages.json`` field ``attempts``: the same marker for the attempt list,
# set by its first publish. A field of its own, not a second value of
# ``holds``: each list is required, repaired and cleared on its own, and code
# older than the attempt list refuses this unknown field, so an older kit
# stops at the whole queue instead of claiming units that machine 1 attempted.
PACKAGES_ATTEMPTS_FIELD = "attempts"
# ``packages.json`` field ``claims``: set by the first direct claim, so a
# lost ``lists/direct_claims.json`` is damage, not an empty list, and code older
# than direct claims stops at the whole queue.
PACKAGES_CLAIMS_FIELD = "direct_claims"
LIST_REQUIRED = HOLDS_REQUIRED
# Published list -> its marker field in ``packages.json``.
LIST_MARKERS = {
    HOLDS_LIST: PACKAGES_HOLDS_FIELD,
    ATTEMPTS_LIST: PACKAGES_ATTEMPTS_FIELD,
    CLAIMS_LIST: PACKAGES_CLAIMS_FIELD,
}


def validate_packages(document: Any) -> dict[str, Any]:
    where = PACKAGES_DOC
    _keys(
        document,
        where,
        {"schema": str, "packages": list},
        {"moved_to": str, **dict.fromkeys(LIST_MARKERS.values(), str)},
    )
    for field_name in LIST_MARKERS.values():
        if document.get(field_name, LIST_REQUIRED) != LIST_REQUIRED:
            raise QueueError(f"{where}.{field_name} must be {LIST_REQUIRED!r}")
    if document["schema"] != PACKAGES_SCHEMA:
        raise QueueError(f"{where} does not have schema {PACKAGES_SCHEMA}")
    if "moved_to" in document and not _REF_RE.fullmatch(document["moved_to"]):
        raise QueueError(f"{where}.moved_to is not a branch name")
    seen: set[str] = set()
    ranks: set[int] = set()
    for index, entry in enumerate(document["packages"]):
        item = f"{where}.packages[{index}]"
        _keys(
            entry,
            item,
            {
                "id": str,
                "program": str,
                "jurisdiction": str,
                "rank": int,
                "status": str,
                "unblock": str,
                "note": str,
                "added_by": str,
                "added_at": str,
            },
            {
                "status_by": str,
                "status_at": str,
                "assigned_to": str,
                "one_attempt": bool,
            },
        )
        if package_id(entry["program"], entry["jurisdiction"]) != entry["id"]:
            raise QueueError(f"{item}.id does not match program and jurisdiction")
        if entry["id"] in seen or entry["rank"] in ranks or entry["rank"] < 1:
            raise QueueError(f"{item} repeats an id or a rank")
        seen.add(entry["id"])
        ranks.add(entry["rank"])
        if entry["status"] not in PACKAGE_STATUSES:
            raise QueueError(f"{item}.status is unknown")
        check_text(entry["unblock"], f"{item}.unblock")
        check_text(entry["note"], f"{item}.note")
        check_person(entry["added_by"])
        parse_time(entry["added_at"])
        if "status_by" in entry:
            check_person(entry["status_by"])
        if "status_at" in entry:
            parse_time(entry["status_at"])
        if "assigned_to" in entry:
            check_person(entry["assigned_to"])
    return document


def validate_units(document: Any, package: str) -> dict[str, Any]:
    where = units_doc(package)
    _keys(
        document,
        where,
        {
            "schema": str,
            "package": str,
            "built_at": str,
            "inputs": dict,
            "on_main": int,
            "units": list,
        },
        {"documents": dict, "blocked": str},
    )
    if document["schema"] != UNITS_SCHEMA or document["package"] != package:
        raise QueueError(f"{where} does not have schema {UNITS_SCHEMA} for {package}")
    parse_time(document["built_at"])
    _count(document["on_main"], f"{where}.on_main")
    _keys(
        document["inputs"],
        f"{where}.inputs",
        {},
        {
            "corpus_ref": str,
            "rulespec_ref": str,
            "bundle_as_of": str,
            "open_prs_listed": bool,
            "worklist_sha256": str,
        },
    )
    if "worklist_sha256" in document["inputs"] and not re.fullmatch(
        r"[0-9a-f]{64}", document["inputs"]["worklist_sha256"]
    ):
        raise QueueError(f"{where}.inputs.worklist_sha256 is not a SHA-256")
    for key in ("corpus_ref", "rulespec_ref", "bundle_as_of"):
        check_text(document["inputs"].get(key), f"{where}.inputs.{key}")
    if "documents" in document:
        counts = _keys(
            document["documents"],
            f"{where}.documents",
            {"in_scope": int, "held": int, "missing": list},
        )
        _count(counts["in_scope"], f"{where}.documents.in_scope")
        _count(counts["held"], f"{where}.documents.held")
        for key in counts["missing"]:
            check_text(key, f"{where}.documents.missing", required=True)
    if "blocked" in document:
        check_text(document["blocked"], f"{where}.blocked", required=True)
    seen: set[str] = set()
    ranks: set[int] = set()
    for index, unit in enumerate(document["units"]):
        item = f"{where}.units[{index}]"
        _keys(
            unit,
            item,
            {"citation": str, "rank": int},
            {
                "document": str,
                "part": str,
                "heading": str,
                "source_chars": int,
                "money_or_percent": bool,
                "open_pr": int,
            },
        )
        check_citation(unit["citation"])
        if unit["citation"] in seen or unit["rank"] in ranks or unit["rank"] < 1:
            raise QueueError(f"{item} repeats a citation or a rank")
        seen.add(unit["citation"])
        ranks.add(unit["rank"])
        if "document" in unit:
            check_citation(unit["document"])
        check_text(unit.get("part"), f"{item}.part")
        check_text(unit.get("heading"), f"{item}.heading")
        if "open_pr" in unit:
            _count(unit["open_pr"], f"{item}.open_pr", minimum=1)
        if "source_chars" in unit:
            _count(unit["source_chars"], f"{item}.source_chars")
    return document


_ENTRY_OPTIONAL: dict[str, type | tuple[type, ...]] = {
    "owner": dict,
    "lease_id": str,
    "request_id": str,
    "claimed_at": str,
    "heartbeat_at": str,
    "lease_expires_at": str,
    "lease_seconds": int,
    "encoder_version": str,
    "refused_versions": list,
    "closed_lease_id": str,
    "superseded": bool,
    "category": str,
    "unblock": str,
    "candidate_pr": int,
    "signing_run": int,
    "train_pr": int,
    "note": str,
    "reported_by": str,
    "requeues": list,
}
_LEASE_FIELDS = (
    "owner",
    "lease_id",
    "request_id",
    "claimed_at",
    "heartbeat_at",
    "lease_expires_at",
    "lease_seconds",
    "encoder_version",
)


def validate_ledger(document: Any, package: str, now: datetime) -> dict[str, Any]:
    where = ledger_doc(package)
    _keys(document, where, {"schema": str, "package": str, "units": dict})
    if document["schema"] != LEDGER_SCHEMA or document["package"] != package:
        raise QueueError(f"{where} does not have schema {LEDGER_SCHEMA} for {package}")
    for citation, entry in document["units"].items():
        check_citation(citation)
        item = f"{where} entry {citation}"
        _keys(
            entry,
            item,
            {"state": str, "attempts": int, "updated_at": str},
            _ENTRY_OPTIONAL,
        )
        if entry["state"] not in STATES:
            raise QueueError(f"{item} has unknown state {entry['state']!r}")
        _count(entry["attempts"], f"{item}.attempts")
        parse_time(entry["updated_at"])
        for version in entry.get("refused_versions", []):
            check_version(version)
        if "owner" in entry:
            owner = _keys(
                entry["owner"], f"{item}.owner", {"machine": str, "person": str}
            )
            check_owner(owner["machine"], owner["person"])
        if "encoder_version" in entry:
            check_version(entry["encoder_version"])
        if "closed_lease_id" in entry and lease_package(entry["closed_lease_id"]) != (
            package
        ):
            raise QueueError(f"{item} has a lease id of another package")
        if "category" in entry:
            check_category(entry["category"])
        for key in ("unblock", "note"):
            check_text(entry.get(key), f"{item}.{key}")
        if "reported_by" in entry:
            check_person(entry["reported_by"])
        for number, audit in enumerate(entry.get("requeues", [])):
            where = f"{item}.requeues[{number}]"
            _keys(
                audit,
                where,
                {
                    "by": str,
                    "at": str,
                    "reason": str,
                    "override": bool,
                    "from_state": str,
                },
                {"from_category": str},
            )
            check_person(audit["by"])
            parse_time(audit["at"])
            check_text(audit["reason"], f"{where}.reason", required=True)
            if audit["from_state"] not in STATES:
                raise QueueError(f"{where}.from_state is unknown")
            if "from_category" in audit:
                check_category(audit["from_category"])
        for key in ("candidate_pr", "signing_run", "train_pr"):
            if key in entry:
                _count(entry[key], f"{item}.{key}", minimum=1)
        if entry["state"] in ACTIVE_LEASE_STATES:
            missing = [key for key in _LEASE_FIELDS if key not in entry]
            if missing:
                raise QueueError(f"{item} is a lease without {missing}")
            if lease_package(entry["lease_id"]) != package:
                raise QueueError(f"{item} has a lease id of another package")
            check_request_id(entry["request_id"])
            seconds = check_lease_seconds(entry["lease_seconds"])
            claimed = parse_time(entry["claimed_at"])
            beat = parse_time(entry["heartbeat_at"])
            expires = parse_time(entry["lease_expires_at"])
            # A lease never ends later than one lease length after its last
            # heartbeat, and no heartbeat is from the future.
            if (
                expires > beat + timedelta(seconds=seconds)
                or beat > now + timedelta(seconds=LEASE_GRACE_SECONDS)
                or claimed > beat
            ):
                raise QueueError(f"{item} has an invalid lease time")
        if entry["state"] == REFUSED and "category" not in entry:
            raise QueueError(f"{item} is refused without a category")
        if entry["state"] == BLOCKED and not entry.get("unblock"):
            raise QueueError(f"{item} is blocked without what unblocks it")
    return document


# ------------------------------------------------------------------------ holds


def check_hold_source(label: Any) -> str:
    """A source label: a file name without its folder, never a machine path."""

    if not isinstance(label, str) or not _SOURCE_RE.fullmatch(label):
        raise QueueError(
            f"invalid hold source label {label!r:.80}: 1-80 letters, digits, "
            "'.', '_' or '-'"
        )
    return label


def check_hold_class(value: Any, where: str) -> str:
    text = check_text(value, where, required=True)
    if len(text) > MAX_HOLD_CLASS:
        raise QueueError(f"{where} is longer than {MAX_HOLD_CLASS} characters")
    return text


def join_hold_classes(classes: list[str]) -> str:
    """The classes of rows that name the same citation, in one class."""

    unique = list(dict.fromkeys(c for c in classes if c))
    joined = "+".join(unique)
    if len(joined) <= MAX_HOLD_CLASS:
        return joined
    kept: list[str] = []
    for item in unique:
        left = len(unique) - len(kept) - 1
        if len("+".join([*kept, item]) + f"+{left} more") > MAX_HOLD_CLASS:
            break
        kept.append(item)
    if not kept:
        return unique[0][: MAX_HOLD_CLASS - 3] + "..."
    return "+".join(kept) + f"+{len(unique) - len(kept)} more"


def document_text(document: dict[str, Any]) -> str:
    """A document as the stores write it."""

    return json.dumps(document, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def document_bytes(document: dict[str, Any]) -> int:
    """The size of a document as the stores write it (UTF-8 bytes)."""

    return len(document_text(document).encode("utf-8"))


def check_list_size(document: dict[str, Any], label: str) -> int:
    """Refuse a list over :data:`MAX_LIST_BYTES`; return its size."""

    size = document_bytes(document)
    if size > MAX_LIST_BYTES:
        over = (
            f"the {label} is {size:,} bytes serialized, over the limit of "
            f"{MAX_LIST_BYTES:,} for a whole list (stored in shards of at most "
            "3,000,000 bytes, one jurisdiction each)"
        )
        if document.get("scope") == LIST_SCOPE_ALL:
            if "holds" in document:
                keeps = (
                    "A scope all hold list keeps every row of its files except "
                    "a row below a held row of its own file, so make the files "
                    "smaller: remove the rows that no longer apply, and the "
                    "rows that a row of another file already holds (a row on "
                    "a unit above them, or on the same citation)"
                )
            else:
                keeps = (
                    "A scope all attempt list keeps every entry of its results "
                    "files, so make them smaller: leave out the results files "
                    "and the entries that no longer apply"
                )
            raise QueueError(
                f"{over}. Nothing was written and the list is never cut. "
                f"{keeps}. A higher limit is a guard change"
            )
        raise QueueError(f"{over}; publish it filtered to the queue (no --scope)")
    return size


def check_list_scope(document: dict[str, Any], where: str) -> bool:
    """``True`` for a ``scope: all`` list. Such a list records no
    ``checked`` digests: it was not filtered against any member."""

    if "scope" not in document:
        return False
    if document["scope"] not in LIST_SCOPES:
        raise QueueError(f"{where}.scope must be one of {LIST_SCOPES}")
    if document["checked"]:
        raise QueueError(f"{where} has scope all and checked digests")
    return True


def units_digest(units: dict[str, Any] | None) -> str:
    """SHA-256 of the sorted unit citations of a units document.

    The hold list records it per package (``checked``): a claim knows from
    it whether the list was filtered against the current members.
    """

    citations = sorted(u["citation"] for u in (units or {}).get("units", []))
    return hashlib.sha256("\n".join(citations).encode()).hexdigest()


def empty_holds() -> dict[str, Any]:
    return {
        "schema": HOLDS_SCHEMA,
        "published_at": "",
        "published_by": "",
        "sources": {},
        "checked": {},
        "holds": [],
    }


def validate_holds(document: Any) -> dict[str, Any]:
    """``lists/holds.json``: the hold list, replaced as a whole by a publish."""

    where = list_doc(HOLDS_LIST)
    _keys(
        document,
        where,
        {
            "schema": str,
            "published_at": str,
            "published_by": str,
            "sources": dict,
            "checked": dict,
            "holds": list,
        },
        {"scope": str},
    )
    if document["schema"] != HOLDS_SCHEMA:
        raise QueueError(f"{where} does not have schema {HOLDS_SCHEMA}")
    parse_time(document["published_at"])
    check_person(document["published_by"])
    for label, source in document["sources"].items():
        check_hold_source(label)
        _keys(source, f"{where}.sources.{label}", {"kind": str, "match": str})
        if source["kind"] not in HOLD_KINDS:
            raise QueueError(f"{where}.sources.{label}.kind is unknown")
        if source["match"] not in HOLD_MATCHES:
            raise QueueError(f"{where}.sources.{label}.match is unknown")
    for package, digest in document["checked"].items():
        check_package_id(package)
        if not isinstance(digest, str) or not _SHA256_RE.fullmatch(digest):
            raise QueueError(f"{where}.checked.{package} is not a SHA-256")
    check_list_scope(document, where)
    if len(document["holds"]) > MAX_HOLDS:
        raise QueueError(f"{where} has more than {MAX_HOLDS} holds")
    seen: set[tuple[str, str]] = set()
    for index, entry in enumerate(document["holds"]):
        item = f"{where}.holds[{index}]"
        _keys(
            entry,
            item,
            {
                "citation": str,
                "class": str,
                "source": str,
                "added_at": str,
                "added_by": str,
            },
        )
        check_citation(entry["citation"])
        check_hold_class(entry["class"], f"{item}.class")
        if entry["source"] not in document["sources"]:
            raise QueueError(f"{item}.source is not a listed source")
        parse_time(entry["added_at"])
        check_person(entry["added_by"])
        key = (entry["citation"], entry["source"])
        if key in seen:
            raise QueueError(f"{item} repeats a citation of its source")
        seen.add(key)
    return document


def holds_list_digest(document: dict[str, Any]) -> str:
    """SHA-256 of a hold list as the stores write it (the whole list, header
    and rows together, in the order of its shards)."""

    return hashlib.sha256(document_text(document).encode("utf-8")).hexdigest()


def validate_holds_guard(document: Any) -> dict[str, Any]:
    """``lists/holds-guard.json``: the shrink guard's counts of one hold list."""

    where = HOLDS_GUARD_DOC
    _keys(document, where, {"schema": str, "list_sha256": str, "named": dict})
    if document["schema"] != HOLDS_GUARD_SCHEMA:
        raise QueueError(f"{where} does not have schema {HOLDS_GUARD_SCHEMA}")
    if not _SHA256_RE.fullmatch(document["list_sha256"]):
        raise QueueError(f"{where}.list_sha256 is not a SHA-256")
    for label, count in document["named"].items():
        check_hold_source(label)
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            raise QueueError(f"{where}.named.{label} is not a count")
    return document


def check_holds_guard_counts(guard: dict[str, Any], holds: dict[str, Any]) -> None:
    """A guard file of ``holds`` names each source of it, and at least the
    holds that the list stores of it (the drop only leaves rows out)."""

    stored: dict[str, int] = dict.fromkeys(holds["sources"], 0)
    for hold in holds["holds"]:
        stored[hold["source"]] += 1
    for label, count in sorted(stored.items()):
        named = guard["named"].get(label)
        if named is None:
            raise QueueError(f"{HOLDS_GUARD_DOC}.named has no count of {label}")
        if named < count:
            raise QueueError(
                f"{HOLDS_GUARD_DOC}.named.{label} is {named}, below the "
                f"{count} holds that the list stores of it"
            )


def citation_ancestors(citation: str) -> list[str]:
    """``a/b/c/d`` -> ``a/b/c``, ``a/b``, ``a`` (nearest first)."""

    parts = citation.split("/")
    return ["/".join(parts[:end]) for end in range(len(parts) - 1, 0, -1)]


class HoldIndex:
    """The holds that apply to a citation, from a validated hold document.

    A ``tree`` hold holds its row, every unit below it and every unit above
    it. A ``unit`` hold holds its unit and every unit below it (the text of
    a unit below is part of the held unit; fail closed), never a unit above
    it. ``None`` (no list published) holds nothing and checks nothing.
    """

    def __init__(self, document: dict[str, Any] | None):
        self.published = document is not None
        self.document = document or empty_holds()
        sources = self.document["sources"]
        self._exact: dict[str, list[dict[str, Any]]] = {}
        self._tree: dict[str, list[dict[str, Any]]] = {}
        self._tree_below: dict[str, list[dict[str, Any]]] = {}
        for entry in self.document["holds"]:
            source = sources[entry["source"]]
            hold = {**entry, "kind": source["kind"], "match": source["match"]}
            if source["match"] == HOLD_MATCH_TREE:
                self._tree.setdefault(entry["citation"], []).append(hold)
                for ancestor in citation_ancestors(entry["citation"]):
                    self._tree_below.setdefault(ancestor, []).append(hold)
            else:
                self._exact.setdefault(entry["citation"], []).append(hold)

    def holds_for(self, citation: str) -> list[dict[str, Any]]:
        """Every hold on ``citation``, in a stable order."""

        found = list(self._exact.get(citation, []))
        found += self._tree.get(citation, [])
        for ancestor in citation_ancestors(citation):
            found += self._exact.get(ancestor, [])  # the unit is below a unit hold
            found += self._tree.get(ancestor, [])  # the unit is below a row
        found += self._tree_below.get(citation, [])  # the unit is above a row
        unique = {(h["citation"], h["source"]): h for h in found}
        return [unique[key] for key in sorted(unique)]

    def checked(self, package: str) -> str | None:
        return self.document["checked"].get(package)

    def stale(self, package: str, units: dict[str, Any] | None) -> bool:
        """The list was published, but not for the current units of ``package``.

        A unit added by a later seed or build may be held by a row that the
        publish left out as outside the queue. Its claim waits for the next
        publish (fail closed).
        """

        return list_stale(self.published, self.document, package, units)


def list_stale(
    published: bool,
    document: dict[str, Any],
    package: str,
    units: dict[str, Any] | None,
) -> bool:
    """A published list that was filtered against other members of ``package``."""

    if not published or units is None:
        return False
    if document.get("scope") == LIST_SCOPE_ALL:
        return False  # not filtered: a new member has its rows already
    return document["checked"].get(package) != units_digest(units)


def hold_summary(holds: list[dict[str, Any]]) -> list[dict[str, str]]:
    return [
        {
            "citation": h["citation"],
            "kind": h["kind"],
            "class": h["class"],
            "source": h["source"],
        }
        for h in holds
    ]


def hold_unblock(holds: list[dict[str, Any]], citation: str | None = None) -> str:
    """What unblocks a unit that a hold blocked: it names the holds.

    A hold on another citation than ``citation`` (a ``tree`` row, or a
    ``unit`` row on a unit above it) is named with the row it is on, so the
    owner sees which row to remove.
    """

    named = "; ".join(
        f"{h['kind']} hold {h['class']} from {h['source']}"
        + (
            ""
            if h["match"] == HOLD_MATCH_UNIT
            and (citation is None or h["citation"] == citation)
            else f" on {h['citation']}"
        )
        for h in holds[:3]
    )
    if len(holds) > 3:
        named += f"; and {len(holds) - 3} more"
    text = (
        f"held ({named}); ready again when the queue owner removes the hold "
        "and publishes the hold list"
    )
    if len(text) > MAX_TEXT:
        text = text[: MAX_TEXT - 3] + "..."
    return text


# --------------------------------------------------------------------- attempts


def empty_attempts() -> dict[str, Any]:
    return {
        "schema": ATTEMPTS_SCHEMA,
        "published_at": "",
        "published_by": "",
        "sources": {},
        "checked": {},
        "attempts": [],
    }


def check_attempt_version(version: Any, where: str) -> str:
    """An encoder version, or ``""`` when machine 1 recorded none."""

    if version == "":
        return version
    try:
        return check_version(version)
    except QueueError:
        raise QueueError(f"{where} is not an encoder version") from None


def validate_attempts(document: Any) -> dict[str, Any]:
    """``lists/attempts.json``: machine 1's attempts, replaced as a whole."""

    where = list_doc(ATTEMPTS_LIST)
    _keys(
        document,
        where,
        {
            "schema": str,
            "published_at": str,
            "published_by": str,
            "sources": dict,
            "checked": dict,
            "attempts": list,
        },
        {"scope": str},
    )
    if document["schema"] != ATTEMPTS_SCHEMA:
        raise QueueError(f"{where} does not have schema {ATTEMPTS_SCHEMA}")
    parse_time(document["published_at"])
    check_person(document["published_by"])
    for label, source in document["sources"].items():
        check_hold_source(label)
        _keys(source, f"{where}.sources.{label}", {"kind": str}, {"named": int})
        if source["kind"] not in ATTEMPT_KINDS:
            raise QueueError(f"{where}.sources.{label}.kind is unknown")
        if source.get("named", 0) < 0:
            raise QueueError(f"{where}.sources.{label}.named is negative")
    for package, digest in document["checked"].items():
        check_package_id(package)
        if not isinstance(digest, str) or not _SHA256_RE.fullmatch(digest):
            raise QueueError(f"{where}.checked.{package} is not a SHA-256")
    check_list_scope(document, where)
    if len(document["attempts"]) > MAX_ATTEMPT_ENTRIES:
        raise QueueError(f"{where} has more than {MAX_ATTEMPT_ENTRIES} attempts")
    seen: set[tuple[str, str]] = set()
    for index, entry in enumerate(document["attempts"]):
        item = f"{where}.attempts[{index}]"
        _keys(
            entry,
            item,
            {
                "citation": str,
                "encoder_version": str,
                "outcome": str,
                "at": str,
                "sources": list,
            },
        )
        check_citation(entry["citation"])
        check_attempt_version(entry["encoder_version"], f"{item}.encoder_version")
        if entry["outcome"] not in ATTEMPT_OUTCOMES:
            raise QueueError(f"{item}.outcome is unknown")
        parse_time(entry["at"])
        named = entry["sources"]
        if not all(isinstance(label, str) for label in named):
            raise QueueError(f"{item}.sources has an element that is not a text")
        if not named or named != sorted(set(named)):
            raise QueueError(f"{item}.sources is not a sorted list of sources")
        for label in named:
            if label not in document["sources"]:
                raise QueueError(
                    f"{item}.sources names {label!r:.80}, not a listed source"
                )
        key = (entry["citation"], entry["encoder_version"])
        if key in seen:
            raise QueueError(f"{item} repeats a citation and version")
        seen.add(key)
    return document


# How an attempt applies to a unit: the unit itself, or a unit above or below
# the attempted citation (the tree rule of the corpus hold format).
ATTEMPT_MATCH_UNIT = "unit"
ATTEMPT_MATCH_TREE = "tree"
# Sources whose attempts block their own unit only, never the units above or
# below it: the landed citations that only modules with zero rules name
# (``landed_attempts.py --empty-output``). Such a module encodes nothing, so
# the text above and below it is not encoded; its own unit stays blocked (a
# new encode of it goes through the replacement lane). Only an entry of a
# version-less ``blocked`` attempt that no other source names counts; every
# other entry keeps the tree rule (fail closed). The label is a plain source
# of kind ``local-runner``, so code without this rule reads the same list and
# applies the tree rule to it (it blocks more, never less).
ATTEMPT_UNIT_ONLY_SOURCES = ("rulespec-main-empty",)


def attempt_unit_only(entry: dict[str, Any]) -> bool:
    """The attempt blocks its own unit only (:data:`ATTEMPT_UNIT_ONLY_SOURCES`)."""

    return (
        entry["outcome"] == ATTEMPT_BLOCKED
        and not entry["encoder_version"]
        and bool(entry["sources"])
        and all(label in ATTEMPT_UNIT_ONLY_SOURCES for label in entry["sources"])
    )


class AttemptIndex:
    """Machine 1's attempts that apply to a citation, from a validated document.

    An attempt applies to its own unit and, by the tree rule of the corpus
    hold format, to every unit above or below the attempted citation, for
    every outcome: the text of the units overlaps, so an encode of one is
    an encode of the other's text (fail closed). The one exception is an
    attempt that only a source of :data:`ATTEMPT_UNIT_ONLY_SOURCES` names
    (:func:`attempt_unit_only`): it applies to its own unit only. ``None``
    (no list published) blocks nothing and checks nothing.
    """

    def __init__(self, document: dict[str, Any] | None):
        self.published = document is not None
        self.document = document or empty_attempts()
        self._own: dict[str, list[dict[str, Any]]] = {}
        self._by: dict[str, list[dict[str, Any]]] = {}
        self._below: dict[str, list[dict[str, Any]]] = {}
        for entry in self.document["attempts"]:
            self._own.setdefault(entry["citation"], []).append(entry)
            if attempt_unit_only(entry):
                continue  # its own unit only: not in the tree indexes
            self._by.setdefault(entry["citation"], []).append(entry)
            for ancestor in citation_ancestors(entry["citation"]):
                self._below.setdefault(ancestor, []).append(entry)

    def attempts_for(self, citation: str) -> list[dict[str, Any]]:
        """Every attempt that applies to ``citation``, each a copy with
        ``match``: ``unit`` (the unit itself) or ``tree`` (a unit above or
        below it). The unit's own attempts come first."""

        found = [
            {**e, "match": ATTEMPT_MATCH_UNIT} for e in self._own.get(citation, [])
        ]
        tree = []
        for ancestor in citation_ancestors(citation):
            tree += self._by.get(ancestor, [])  # the unit is below the attempt
        tree += self._below.get(citation, [])  # the unit is above the attempt
        tree.sort(key=lambda e: (e["citation"], e["encoder_version"]))
        return found + [{**e, "match": ATTEMPT_MATCH_TREE} for e in tree]

    def blocking(
        self, citation: str, encoder_version: str | None, *, one_attempt: bool
    ) -> list[dict[str, Any]]:
        """The attempts that keep ``citation`` from a claim by ``encoder_version``.

        The attempts of a unit above or below ``citation`` count the same
        way as its own (:meth:`attempts_for`).

        - ``one_attempt``: every attempt (the unit was attempted once).
        - Otherwise: a ``candidate`` or ``unknown`` attempt for every version;
          a ``refused`` or ``blocked`` one for its own version, and for every
          version when machine 1 recorded no version. ``encoder_version``
          ``None`` (a status with no version) counts every attempt, so the
          status never shows a unit ready that a version cannot claim.
        """

        found = self.attempts_for(citation)
        if one_attempt or encoder_version is None:
            return found
        return [
            entry
            for entry in found
            if entry["outcome"] in ATTEMPT_EVERY_VERSION
            or not entry["encoder_version"]
            or entry["encoder_version"] == encoder_version
        ]

    def stale(self, package: str, units: dict[str, Any] | None) -> bool:
        """As :meth:`HoldIndex.stale`: a unit added since the publish may
        have an attempt that the publish left out as outside the queue."""

        return list_stale(self.published, self.document, package, units)


def attempt_summary(entries: list[dict[str, Any]]) -> list[dict[str, str]]:
    keys = ("citation", "encoder_version", "outcome", "at", "sources", "match")
    return [{key: entry[key] for key in keys if key in entry} for entry in entries]


def attempt_sources_text(entry: dict[str, Any]) -> str:
    """The sources of an attempt entry, short: the first and a count."""

    named = entry["sources"]
    return named[0] + (f" and {len(named) - 1} more" if len(named) > 1 else "")


def attempt_by_tree(entries: list[dict[str, Any]]) -> bool:
    """The unit is blocked only by attempts on a unit above or below it."""

    return bool(entries) and all(e.get("match") == ATTEMPT_MATCH_TREE for e in entries)


def attempt_unblock(entries: list[dict[str, Any]]) -> str:
    """Why a unit attempted on machine 1 is not claimed: it names the attempts."""

    named = "; ".join(
        f"attempted on machine 1 at {e['encoder_version'] or 'an unknown version'} "
        f"({e['outcome']}, {attempt_sources_text(e)}, {e['at']}"
        + (
            f", on the overlapping unit {e['citation']}"
            if e.get("match") == ATTEMPT_MATCH_TREE
            else ""
        )
        + ")"
        for e in entries[:3]
    )
    if len(entries) > 3:
        named += f"; and {len(entries) - 3} more"
    text = (
        f"{named}; one attempt per unit across machine 1 and the queue, so the "
        "queue does not encode it again"
    )
    if len(text) > MAX_TEXT:
        text = text[: MAX_TEXT - 3] + "..."
    return text


# ---------------------------------------------------------------- direct claims

# A direct claim reserves one named citation for a party that encodes
# outside the packages (for example a direct signed encode). It is not a
# package lease: it lives in ``lists/direct_claims.json``, it may name a citation
# that no package lists, and it lasts hours to days, not minutes.
DIRECT_PREFIX = "direct"
_DIRECT_RE = re.compile(r"direct:[0-9a-f]{32}")
DEFAULT_HOLD_HOURS = 48
MIN_HOLD_HOURS = 1
MAX_HOLD_HOURS = 168
MAX_CLAIMS = 50_000
CLAIM_CLAIMED = "claimed"
CLAIM_RELEASED = "released"
CLAIM_REPORTED = "reported"
CLAIM_STATES = (CLAIM_CLAIMED, CLAIM_RELEASED, CLAIM_REPORTED)
# How a claim closed: by its owner (``release``, ``report``) or, after it
# expired, by another person (``sweep``).
CLAIM_CLOSE_KINDS = ("release", "report", "sweep")
# Why a claim was released. A release is the statement that the encode
# never reached the model; the queue trusts it, as it trusts a kit release.
RELEASE_CATEGORIES = (
    "not-dispatched",
    "run-stopped-before-model",
    "owner-sweep-no-run",
)
# Every row of the export for machine 1 blocks its unit, every unit above it
# and every unit below it (``match`` column; the queue's own tree rule).
EXPORT_MATCH_TREE = "tree"
# The derived state of a claim at a moment.
CLAIM_LIVE = "live"
CLAIM_EXPIRED = "expired"


def is_direct_lease(lease_id: Any) -> bool:
    return isinstance(lease_id, str) and bool(_DIRECT_RE.fullmatch(lease_id))


def new_claim_id(token: str) -> str:
    return f"{DIRECT_PREFIX}:{token}"


def check_hold_hours(hours: Any) -> int:
    if (
        isinstance(hours, bool)
        or not isinstance(hours, int)
        or not MIN_HOLD_HOURS <= hours <= MAX_HOLD_HOURS
    ):
        raise QueueError(
            f"a direct claim holds {MIN_HOLD_HOURS} to {MAX_HOLD_HOURS} hours"
        )
    return hours


def empty_claims() -> dict[str, Any]:
    return {"schema": CLAIMS_SCHEMA, "direct_claims": []}


_CLAIM_REQUIRED = {
    "citation": str,
    "claim_id": str,
    "request_id": str,
    "owner": dict,
    "claimed_at": str,
    "expires_at": str,
    "hold_seconds": int,
    "encoder_version": str,
    "state": str,
    "updated_at": str,
}
_CLAIM_OPTIONAL: dict[str, type | tuple[type, ...]] = {
    "heartbeat_at": str,
    "swept_at": str,
    "swept_by": str,
    "swept_note": str,
    "closed_at": str,
    "closed_by": str,
    "close_kind": str,
    "category": str,
    "outcome": str,
    "signing_run": int,
    "candidate_pr": int,
    "note": str,
}


def validate_claims(document: Any) -> dict[str, Any]:
    """``lists/direct_claims.json``: one entry per direct claim, kept after it closed."""

    where = list_doc(CLAIMS_LIST)
    _keys(document, where, {"schema": str, "direct_claims": list})
    if document["schema"] != CLAIMS_SCHEMA:
        raise QueueError(f"{where} does not have schema {CLAIMS_SCHEMA}")
    if len(document["direct_claims"]) > MAX_CLAIMS:
        raise QueueError(f"{where} has more than {MAX_CLAIMS} claims")
    ids: set[str] = set()
    for index, entry in enumerate(document["direct_claims"]):
        item = f"{where}.claims[{index}]"
        _keys(entry, item, _CLAIM_REQUIRED, _CLAIM_OPTIONAL)
        check_citation(entry["citation"])
        if not is_direct_lease(entry["claim_id"]) or entry["claim_id"] in ids:
            raise QueueError(f"{item}.claim_id is not a new direct claim id")
        ids.add(entry["claim_id"])
        check_request_id(entry["request_id"])
        check_owner(entry["owner"].get("machine"), entry["owner"].get("person"))
        if set(entry["owner"]) != {"machine", "person"}:
            raise QueueError(f"{item}.owner has unknown fields")
        claimed = parse_time(entry["claimed_at"])
        # The hold runs from the claim, or from the last heartbeat.
        start = parse_time(entry.get("heartbeat_at", entry["claimed_at"]))
        expires = parse_time(entry["expires_at"])
        seconds = entry["hold_seconds"]
        if (
            seconds % 3600
            or check_hold_hours(seconds // 3600) * 3600 != seconds
            or start < claimed
            or expires != start + timedelta(seconds=seconds)
        ):
            raise QueueError(
                f"{item} does not end its hold seconds after its claim or heartbeat"
            )
        parse_time(entry["updated_at"])
        check_version(entry["encoder_version"])
        if entry["state"] not in CLAIM_STATES:
            raise QueueError(f"{item}.state is unknown")
        closed = [k for k in ("closed_at", "closed_by", "close_kind") if k in entry]
        if entry["state"] == CLAIM_CLAIMED:
            extra = closed + [
                k for k in ("category", "outcome", "signing_run") if k in entry
            ]
            if extra:
                raise QueueError(f"{item} is claimed and has {extra}")
        else:
            if len(closed) != 3:
                raise QueueError(f"{item} is closed and lacks who and when")
            parse_time(entry["closed_at"])
            check_person(entry["closed_by"])
            if entry["close_kind"] not in CLAIM_CLOSE_KINDS:
                raise QueueError(f"{item}.close_kind is unknown")
        if entry["state"] == CLAIM_RELEASED and (
            entry.get("category") not in RELEASE_CATEGORIES or "outcome" in entry
        ):
            raise QueueError(f"{item} is released with no release category")
        if entry["state"] == CLAIM_REPORTED and (
            entry.get("outcome") not in ATTEMPT_OUTCOMES or "category" in entry
        ):
            raise QueueError(f"{item} is reported with no attempt outcome")
        swept = [k for k in ("swept_at", "swept_by") if k in entry]
        if swept and (len(swept) != 2 or entry["state"] != CLAIM_REPORTED):
            raise QueueError(f"{item} has a sweep record but is not a report after it")
        if swept:
            parse_time(entry["swept_at"])
            check_person(entry["swept_by"])
        if "swept_note" in entry and not swept:
            raise QueueError(f"{item} has a sweep note but no sweep record")
        check_text(entry.get("swept_note"), f"{item}.swept_note")
        for key in ("signing_run", "candidate_pr"):
            if key in entry:
                _count(entry[key], f"{item}.{key}", minimum=1)
        check_text(entry.get("note"), f"{item}.note")
    return document


def claim_state(entry: dict[str, Any], now: datetime) -> str:
    """``live``, ``expired`` (claimed, past its end and the grace),
    ``released`` or ``reported``."""

    if entry["state"] != CLAIM_CLAIMED:
        return entry["state"]
    end = parse_time(entry["expires_at"]) + timedelta(seconds=LEASE_GRACE_SECONDS)
    return CLAIM_LIVE if now <= end else CLAIM_EXPIRED


def claim_outcome(entry: dict[str, Any], now: datetime) -> str | None:
    """The attempt that a claim counts as: ``None`` while it is live or
    after a release; the reported outcome; ``unknown`` after an expiry with
    no report (the dispatch may have run; fail closed)."""

    state = claim_state(entry, now)
    if state == CLAIM_REPORTED:
        return entry["outcome"]
    if state == CLAIM_EXPIRED:
        return ATTEMPT_UNKNOWN
    return None


class ClaimIndex:
    """The direct claims that apply to a citation, by the tree rule.

    A claim applies to its citation, every unit above it and every unit
    below it: their text overlaps. ``None`` (no claim yet) blocks nothing.
    """

    def __init__(self, document: dict[str, Any] | None, now: datetime):
        self.published = document is not None
        self.document = document or empty_claims()
        self.now = now
        self._by: dict[str, list[dict[str, Any]]] = {}
        self._below: dict[str, list[dict[str, Any]]] = {}
        for entry in self.document["direct_claims"]:
            if entry["state"] == CLAIM_RELEASED:
                continue  # a release frees the unit
            self._by.setdefault(entry["citation"], []).append(entry)
            for ancestor in citation_ancestors(entry["citation"]):
                self._below.setdefault(ancestor, []).append(entry)

    def claims_for(self, citation: str) -> list[dict[str, Any]]:
        """Every claim that is not released on ``citation``, above it or
        below it, each a copy with ``relation`` and ``effective``."""

        found = [(e, "unit") for e in self._by.get(citation, [])]
        for ancestor in citation_ancestors(citation):
            found += [(e, "above") for e in self._by.get(ancestor, [])]
        found += [(e, "below") for e in self._below.get(citation, [])]
        found.sort(key=lambda pair: (pair[0]["citation"], pair[0]["claim_id"]))
        return [
            {**e, "relation": relation, "effective": claim_state(e, self.now)}
            for e, relation in found
        ]

    def blocking(
        self, citation: str, encoder_version: str | None, *, one_attempt: bool
    ) -> list[dict[str, Any]]:
        """The claims that keep ``citation`` from an encode now.

        A live claim always. A closed or expired claim by the rule of the
        attempt list (:meth:`AttemptIndex.blocking`), with its outcome.
        """

        blocking = []
        for entry in self.claims_for(citation):
            outcome = claim_outcome(entry, self.now)
            if entry["effective"] == CLAIM_LIVE:
                blocking.append(entry)
            elif (
                one_attempt
                or encoder_version is None
                or outcome in ATTEMPT_EVERY_VERSION
                or entry["encoder_version"] == encoder_version
            ):
                blocking.append({**entry, "outcome": outcome})
        return blocking

    def live_by_request(
        self, request_id: str, owner: dict[str, str]
    ) -> dict[str, Any] | None:
        for entry in self.document["direct_claims"]:
            if (
                entry["request_id"] == request_id
                and entry["owner"] == owner
                and claim_state(entry, self.now) == CLAIM_LIVE
            ):
                return entry
        return None


def claim_summary(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    keys = (
        "citation", "claim_id", "owner", "claimed_at", "expires_at",
        "encoder_version", "state", "effective", "outcome", "category",
        "signing_run", "candidate_pr", "relation",
    )  # fmt: skip
    return [{k: e[k] for k in keys if k in e} for e in entries]


def claim_unblock(entries: list[dict[str, Any]]) -> str:
    """Why a unit under a direct claim is not claimed: it names the claims."""

    named = "; ".join(
        f"direct claim {e['claim_id']} by {e['owner']['person']} on "
        f"{e['citation']} ({e['effective']}"
        + (f", {e['outcome']}" if e.get("outcome") else "")
        + f", until {e['expires_at']})"
        for e in entries[:3]
    )
    if len(entries) > 3:
        named += f"; and {len(entries) - 3} more"
    text = f"{named}; one encode per unit across the queue and direct claims"
    if len(text) > MAX_TEXT:
        text = text[: MAX_TEXT - 3] + "..."
    return text


# ------------------------------------------------------------------------ state


def lease_is_live(entry: dict[str, Any], now: datetime) -> bool:
    expires = entry.get("lease_expires_at")
    if not expires:
        return False
    return now <= parse_time(expires) + timedelta(seconds=LEASE_GRACE_SECONDS)


def effective_state(
    entry: dict[str, Any] | None,
    now: datetime,
    *,
    encoder_version: str | None = None,
    open_pr: int | None = None,
    one_attempt: bool = False,
) -> str:
    """The state of one unit at ``now``.

    ``entry`` is the ledger entry or ``None``. ``open_pr`` is the open
    candidate pull request that the last build found for the unit.
    ``encoder_version`` is the version of the worker that asks. A unit is
    never ready for a version that it was refused under, also after later
    claims and releases by other versions. A refusal with no recorded
    version (a person refused a candidate that the build derived from an
    open pull request) holds for every version, until a person sets the unit
    ready.

    ``one_attempt`` is the policy of the unit's package (``set_package_policy``):
    a unit is attempted once. It is blocked, for every encoder version, when
    it was refused once, or when a lease expired after the worker said the
    encode started (``encoding``): a stopped or crashed encode may have
    reached the model. A lease that expired while the unit was only
    ``reserved``, and a release, are not attempts. A person requeues a
    blocked unit with ``report --state ready``.
    """

    if entry is None:
        return CANDIDATE if open_pr else READY
    state = entry["state"]
    if state in ACTIVE_LEASE_STATES and lease_is_live(entry, now):
        return state
    if state in ACTIVE_LEASE_STATES or state in (READY, REFUSED):
        if one_attempt and (state in (ENCODING, REFUSED) or entry["attempts"] >= 1):
            return BLOCKED
        if entry["attempts"] >= MAX_ATTEMPTS:
            return BLOCKED
        refused_versions = entry.get("refused_versions", [])
        if state == REFUSED and (encoder_version is None or not refused_versions):
            return REFUSED
        if encoder_version is not None and encoder_version in refused_versions:
            return REFUSED
        return CANDIDATE if open_pr else READY
    return state


def blocked_reason(entry: dict[str, Any] | None, *, one_attempt: bool = False) -> str:
    """What unblocks a unit that :func:`effective_state` calls blocked."""

    if entry is None:
        return ""
    if one_attempt and entry["state"] == ENCODING:
        return (
            "one attempt per unit: the encode started and its lease expired "
            "(a stop or a crash); a person must requeue it"
        )
    if one_attempt and entry["state"] in (READY, REFUSED, RESERVED):
        return (
            f"one attempt per unit: attempted {entry['attempts']} times "
            f"(last category {entry.get('category')}); a person must requeue it"
        )
    if entry["state"] != BLOCKED:
        return (
            f"refused {entry['attempts']} times "
            f"(last category {entry.get('category')}); a person must requeue it"
        )
    return str(entry.get("unblock") or "")


def check_transition(current: str, target: str) -> None:
    if target not in TRANSITIONS.get(current, ()):
        raise QueueError(f"a unit cannot move from {current} to {target}")
