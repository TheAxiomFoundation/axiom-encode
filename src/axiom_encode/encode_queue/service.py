"""Operations of the central encode queue over a :class:`QueueStore`.

Every write is ``read snapshot -> change documents -> commit at the read
revision``. A lost race raises ``RevisionConflict`` in the store; the
operation then reads again and decides again, so it never acts on stale
state.

Worker operations (claim, heartbeat, report, release) go through
:meth:`EncodeQueue.apply`, which takes a list of operations and writes them
in **one commit**. A machine with several workers sends one batch per
interval, so the number of writes depends on the number of machines, not on
the number of workers or units.

Worker operations are idempotent. A claim carries a request id: the same
request id returns the same units. A claim with no request id gets one that
is made once, before the first attempt, and is in the answer. A report or a
release that is sent again after it was applied gets the same answer. So a
worker that got no answer repeats its request safely.

A unit has at most one live lease in the whole queue. A lease in the ledger
of any package blocks the claim of that unit in every package.
"""

from __future__ import annotations

import copy
import random
import time
import uuid
from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Any

from axiom_encode.encode_queue import model, shards
from axiom_encode.encode_queue.model import QueueError
from axiom_encode.encode_queue.store import (
    Document,
    QueueStore,
    RevisionConflict,
    Snapshot,
    git_blob_sha,
)

MAX_COMMIT_ATTEMPTS = 20
MAX_BATCH_OPERATIONS = 200

_Decision = tuple[str, Any]
# Published lists and their validators.
_LIST_VALIDATORS: dict[str, Callable[[Any], dict[str, Any]]] = {
    model.HOLDS_LIST: model.validate_holds,
    model.ATTEMPTS_LIST: model.validate_attempts,
    model.CLAIMS_LIST: model.validate_claims,
}
# The document of each published list: an index of shards (``shards.py``).
_SHARDED = {model.list_doc(name): name for name in _LIST_VALIDATORS}
# How a list is named in a refusal, and its publish command.
_LIST_NAMES = {
    model.HOLDS_LIST: ("hold list", "queue holds publish"),
    model.ATTEMPTS_LIST: ("attempt list of machine 1", "queue attempts publish"),
    model.CLAIMS_LIST: ("list of direct claims", "queue claim --citation"),
}
# Held units listed in one claim answer, at most.
MAX_HELD_LISTED = 40
_STALE_HOLDS = (
    "the hold list was published before the last seed or build of package "
    "{package}, so a new unit may be held without being listed; its units are "
    "not claimed until the queue owner publishes the hold list again "
    "(queue holds publish)"
)
_DAMAGED_HOLDS = (
    "the hold list fails its check; no unit is claimed until the queue owner "
    "publishes the hold list again (queue holds publish)"
)
_STALE_ATTEMPTS = (
    "the attempt list of machine 1 was published before the last seed or build "
    "of package {package}, so a new unit may have an attempt that is not "
    "listed; its units are not claimed until the queue owner publishes the "
    "attempt list again (queue attempts publish)"
)
_DAMAGED_ATTEMPTS = (
    "the attempt list of machine 1 fails its check; no unit is claimed until "
    "the queue owner publishes it again (queue attempts publish)"
)


_CLAIMS_NOT_OPEN = (
    "direct claims are not open in this queue yet: the queue owner runs "
    "`queue direct-claims init` as the last rollout step, after every runtime and "
    "kit reads direct claims (docs/central-queue-for-other-encoders.md)"
)
_DAMAGED_CLAIMS = (
    "the list of direct claims fails its check or is missing; no unit is "
    "claimed until the queue owner restores it from the branch history"
)


class _Work:
    """The documents of one snapshot, validated on first read."""

    def __init__(self, snapshot: Snapshot):
        self.snapshot = snapshot
        self.now = snapshot.now
        self.docs: dict[str, Document | None] = {}
        self.dirty: set[str] = set()

    def checkpoint(self) -> tuple[dict[str, Document | None], set[str]]:
        return copy.deepcopy(self.docs), set(self.dirty)

    def rollback(self, saved: tuple[dict[str, Document | None], set[str]]) -> None:
        self.docs, self.dirty = saved

    def packages(self) -> dict[str, Any]:
        if model.PACKAGES_DOC not in self.docs:
            document = self.snapshot.read(model.PACKAGES_DOC)
            if document is None:
                document = model.empty_packages()
            model.validate_packages(document)
            if document.get("moved_to"):
                raise QueueError(
                    f"this queue is closed; it moved to branch {document['moved_to']}"
                )
            self.docs[model.PACKAGES_DOC] = document
        return self.docs[model.PACKAGES_DOC]

    def ranked(self) -> list[dict[str, Any]]:
        return sorted(self.packages()["packages"], key=lambda p: p["rank"])

    def package(self, identifier: str) -> dict[str, Any]:
        for entry in self.packages()["packages"]:
            if entry["id"] == identifier:
                return entry
        raise QueueError(f"package {identifier} is not in the queue")

    def units(self, package: str) -> dict[str, Any] | None:
        path = model.units_doc(package)
        if path not in self.docs:
            document = self.snapshot.read(path)
            if document is not None:
                model.validate_units(document, package)
            self.docs[path] = document
        return self.docs[path]

    def ledger(self, package: str) -> dict[str, Any]:
        path = model.ledger_doc(package)
        if path not in self.docs:
            document = self.snapshot.read(path)
            if document is None:
                document = model.empty_ledger(package)
            model.validate_ledger(document, package, self.now)
            self.docs[path] = document
        return self.docs[path]

    def published_list(self, name: str) -> dict[str, Any] | None:
        """A published list (``lists/<name>.json``), validated, or ``None``."""

        path = model.list_doc(name)
        if path not in self.docs:
            document = self.snapshot.read(path)
            if document is not None:
                shards.check_file(_text(self.snapshot, path), path)
                if shards.is_index(document):
                    document = shards.join(
                        name, document, name, lambda p: _text(self.snapshot, p)
                    )
                # Else one file, as written before shards: read as it is.
                _LIST_VALIDATORS[name](document)
            self.docs[path] = document
        return self.docs[path]

    def readable_list(self, name: str) -> dict[str, Any] | None:
        """The list, or ``None`` when it is missing or fails its check."""

        try:
            return self.published_list(name)
        except QueueError:
            return None

    def replace_list(
        self, name: str, document: dict[str, Any], *, volatile: tuple[str, ...]
    ) -> bool:
        """Put ``document`` in place of the list ``name``. ``False``: no change.

        Two documents that differ only in the ``volatile`` fields (the time
        and the person of the publish) are the same list: nothing is written.
        A stored list that fails its check is replaced: a publish repairs it.
        """

        _LIST_VALIDATORS[name](document)
        model.check_list_size(document, _LIST_NAMES[name][0])
        # The order of the shards, so that a reader sees this same document.
        document = shards.ordered(name, document, name)
        previous = self.readable_list(name)

        def kept(doc: dict[str, Any]) -> dict[str, Any]:
            return {k: v for k, v in doc.items() if k not in volatile}

        if previous is not None and kept(previous) == kept(document):
            return False
        self.docs[model.list_doc(name)] = document
        self.touch(model.list_doc(name))
        return True

    def list_required(self, name: str) -> bool:
        """The queue has had the list ``name``: one must exist from now on."""

        marker = model.LIST_MARKERS[name]
        return self.packages().get(marker) == model.LIST_REQUIRED

    def holds_required(self) -> bool:
        return self.list_required(model.HOLDS_LIST)

    def list_lost(self, name: str) -> str | None:
        """Why the stored list ``name`` cannot be trusted, or ``None``."""

        label = _LIST_NAMES[name][0]
        try:
            document = self.published_list(name)
        except QueueError as error:
            return f"the {label} is damaged: {error}"
        if document is None and self.list_required(name):
            return (
                f"the {label} is missing, but packages.json says the queue "
                f"has one ({model.LIST_MARKERS[name]}: required)"
            )
        return None

    def hold_list_lost(self) -> str | None:
        return self.list_lost(model.HOLDS_LIST)

    def attempt_index(self) -> model.AttemptIndex:
        lost = self.list_lost(model.ATTEMPTS_LIST)
        if lost:
            raise model.DamagedAttemptsError(lost)
        document = self.published_list(model.ATTEMPTS_LIST)
        cached = getattr(self, "_attempt_index", None)
        if cached is None or cached[0] is not document:
            self._attempt_index = (document, model.AttemptIndex(document))
        return self._attempt_index[1]

    def hold_index(self) -> model.HoldIndex:
        lost = self.hold_list_lost()
        if lost:
            raise model.DamagedHoldsError(lost)
        document = self.published_list(model.HOLDS_LIST)
        cached = getattr(self, "_hold_index", None)
        if cached is None or cached[0] is not document:
            self._hold_index = (document, model.HoldIndex(document))
        return self._hold_index[1]

    def claim_index(self) -> model.ClaimIndex:
        """The direct claims. A damaged list, or a missing one that the queue
        requires, refuses (fail closed): a lost claim must not free its unit."""

        lost = self.list_lost(model.CLAIMS_LIST)
        if lost:
            raise model.DamagedClaimsError(lost)
        document = self.published_list(model.CLAIMS_LIST)
        cached = getattr(self, "_claim_index", None)
        if cached is None or cached[0] is not document:
            self._claim_index = (document, model.ClaimIndex(document, self.now))
        return self._claim_index[1]

    def touch(self, path: str) -> None:
        self.dirty.add(path)

    def changes(self) -> dict[str, Document | None]:
        return {path: self.docs[path] for path in sorted(self.dirty)}


def _text(snapshot: Snapshot, path: str) -> str | None:
    """The stored text of ``path`` (a snapshot without ``text`` gives the
    document as the stores write it)."""

    reader = getattr(snapshot, "text", None)
    if reader is not None:
        return reader(path)
    document = snapshot.read(path)
    return None if document is None else model.document_text(document)


def _stored(snapshot: Snapshot, path: str, document: Document) -> bool:
    """``path`` holds exactly ``document`` in ``snapshot``: the git blob sha
    when the snapshot has one (no download), else the bytes."""

    data = model.document_text(document).encode("utf-8")
    blob = getattr(snapshot, "blob", None)
    if blob is not None:
        return blob(path) == git_blob_sha(data)
    try:
        text = _text(snapshot, path)
    except QueueError:
        return False
    return text is not None and text.encode("utf-8") == data


def _lay_out(
    snapshot: Snapshot, changes: dict[str, Document | None]
) -> tuple[dict[str, Document | None], dict[str, Document]]:
    """The files of ``changes``: each list becomes its index, and every file
    in the shard form of that list that the new index does not name is
    deleted (old shards and the orphans of a stopped publish; a deletion
    carries no bytes). Also returns the shards that the store does not hold
    yet."""

    files: dict[str, Document | None] = {}
    missing: dict[str, Document] = {}
    present = snapshot.paths()
    for path, document in changes.items():
        name = _SHARDED.get(path)
        if name is None:
            files[path] = document
            continue
        on_branch = {p for p in present if shards.is_shard_path(name, p)}
        written: dict[str, Document] = {}
        if document is None:
            files[path] = None
        else:
            index, written = shards.split(name, document, name)
            files[path] = index
            for shard_path, shard in written.items():
                if shard_path not in on_branch or not _stored(
                    snapshot, shard_path, shard
                ):
                    missing[shard_path] = shard
        files.update(dict.fromkeys(sorted(on_branch - set(written))))
    return files, missing


def _plan(
    files: dict[str, Document | None], missing: dict[str, Document]
) -> list[dict[str, Document | None]]:
    """The commits of one decision, in order: all in one when they fit in
    :data:`shards.MAX_COMMIT_BYTES`, else the new shards in batches that fit
    and the rest (the indexes, the deletions and the other documents) last."""

    if not missing or _additions({**missing, **files}) <= shards.MAX_COMMIT_BYTES:
        return [{**missing, **files}]
    batches: list[dict[str, Document | None]] = [{}]
    size = 0
    for path in sorted(missing):
        shard_size = _additions({path: missing[path]})
        if batches[-1] and size + shard_size > shards.MAX_COMMIT_BYTES:
            batches.append({})
            size = 0
        batches[-1][path] = missing[path]
        size += shard_size
    return [*batches, files]


def _covered_holds(
    classes: dict[tuple[str, str], list[str]], sources: dict[str, dict[str, str]]
) -> set[tuple[str, str]]:
    """The holds (citation, source) on a citation below a hold of the same
    source, when that source's match closes the units below
    (:data:`model.HOLD_MATCHES_CLOSING_BELOW`). The hold above holds all
    that they hold (:class:`model.HoldIndex`), so a ``scope: all`` list
    leaves them out. Derived from the rows of this publish only: when the
    row above goes, the rows below it are in the next list again. A row
    below a hold of another source is kept (its own source and class are
    shown by ``queue check``)."""

    held: dict[str, set[str]] = {}
    for citation, label in classes:
        held.setdefault(label, set()).add(citation)
    return {
        (citation, label)
        for citation, label in classes
        if sources[label]["match"] in model.HOLD_MATCHES_CLOSING_BELOW
        and any(a in held[label] for a in model.citation_ancestors(citation))
    }


def _read_holds_guard(
    work: _Work, previous: dict[str, Any] | None, *, repair: bool
) -> dict[str, Any] | None:
    """The guard file of the stored hold list ``previous``, or ``None`` when
    there is none or it names another list (``list_sha256``).

    A guard file that is not valid, or that names ``previous`` with a count
    below the stored holds of a source, refuses the publish (unless
    ``repair``): a damaged file must not weaken the shrink guard without a
    word. With ``repair`` it counts as absent and the publish writes a new
    one.
    """

    try:
        document = work.snapshot.read(model.HOLDS_GUARD_DOC)
        if document is not None:
            model.validate_holds_guard(document)
            if previous is None or document["list_sha256"] != model.holds_list_digest(
                previous
            ):
                return None
            model.check_holds_guard_counts(document, previous)
    except QueueError as error:
        if repair:
            return None
        raise QueueError(
            f"{model.HOLDS_GUARD_DOC}, the shrink guard's counts of the hold "
            f"list, is damaged: {error}. Check the hold files, then publish "
            "with repair; the guard then counts the stored holds"
        ) from None
    return document


def _holds_before(
    previous: dict[str, Any] | None, guard: dict[str, Any] | None
) -> tuple[dict[str, int], dict[str, str]]:
    """Per source of the stored hold list: the holds that its files named at
    the last publish, and how the shrink guard knows it.

    - ``exact``: the guard file of that list gives the count.
    - ``stored``: the stored holds are the count. That is so when there is no
      list, a list filtered to the queue (it leaves out nothing), a source
      with no stored hold or with a match that drops nothing, and a
      ``scope: all`` list that still has a row below a held row of the same
      source in any source: this code leaves out every such row of every
      source, so the whole list was written without the drop.
    - ``refused``: a ``scope: all`` list without such a row and without a
      guard file of it. Its rows below a held row may have been left out, so
      the count is unknown; a publish is refused unless ``repair``, which
      counts the stored holds.
    """

    before: dict[str, int] = {}
    for hold in (previous or {}).get("holds", []):
        before[hold["source"]] = before.get(hold["source"], 0) + 1
    if previous is None:
        return before, {}
    sources = previous["sources"]
    if guard is not None:
        for label in sources:
            before[label] = guard["named"].get(label, before.get(label, 0))
        return before, dict.fromkeys(sources, "exact")
    modes = dict.fromkeys(sources, "stored")
    if previous.get("scope") != model.LIST_SCOPE_ALL:
        return before, modes
    keys = {(h["citation"], h["source"]) for h in previous["holds"]}
    if _covered_holds(keys, sources):
        return before, modes  # written by code that kept every row
    for label, source in sources.items():
        if before.get(label) and source["match"] in model.HOLD_MATCHES_CLOSING_BELOW:
            modes[label] = "refused"
    return before, modes


def _additions(changes: dict[str, Document | None]) -> int:
    return sum(
        shards.text_bytes(model.document_text(d))
        for d in changes.values()
        if d is not None
    )


def _field(op: dict[str, Any], key: str, kind: type, default: Any = None) -> Any:
    value = op.get(key, default)
    if value is None:
        return None
    if isinstance(value, bool) and kind is not bool:
        raise QueueError(f"operation field {key} has the wrong type")
    if not isinstance(value, kind):
        raise QueueError(f"operation field {key} has the wrong type")
    return value


_SWEEP_LOGIN_BOUND = (
    "a sweep runs only through `queue release --sweep`, which binds --person "
    "to the gh login; queue apply never sweeps"
)
_LOGIN_BOUND_OPS = {
    name: "direct claims open only through `queue direct-claims init`, which binds "
    "--person to the gh login; queue apply never opens them"
    for name in ("claims_init", "init_claims", "claims-init", "direct_claims_init")
}

_OP_FIELDS = {
    "claim": {
        "machine", "person", "encoder_version", "count", "package",
        "lease_seconds", "request_id",
    },
    "heartbeat": {"machine", "person", "leases", "encoding"},
    "release": {"machine", "person", "citation", "lease_id"},
    "direct_claim": {
        "machine", "person", "citation", "encoder_version", "hold_hours",
        "request_id",
    },
    "direct_heartbeat": {"machine", "person", "citation", "claim_id", "hold_hours"},
    "direct_release": {
        "machine", "person", "citation", "claim_id", "category", "sweep", "note",
    },
    "direct_report": {
        "machine", "person", "citation", "claim_id", "outcome", "signing_run",
        "candidate_pr", "note",
    },
    "report": {
        "machine", "person", "citation", "state", "lease_id", "category",
        "unblock", "candidate_pr", "signing_run", "train_pr", "note",
        "reason", "override_one_attempt",
    },
}  # fmt: skip


def _hold_block_only(entry: dict[str, Any]) -> bool:
    """A unit that a hold blocked, with nothing else to remember."""

    return (
        entry["state"] == model.BLOCKED
        and entry.get("category") == model.HOLD_CATEGORY
        and entry["attempts"] == 0
        and not entry.get("refused_versions")
        and not entry.get("requeues")
    )


def _hold_blocked(
    entry: dict[str, Any],
    holds: list[dict[str, Any]],
    now: datetime,
    citation: str | None = None,
) -> dict[str, Any]:
    """The ledger entry of a unit that a hold blocked after its claim.

    The lease ends (``closed_lease_id``), so its owner's repeated report of
    the same block is answered and any other use of the lease is refused.
    ``attempts`` does not change: the encode never started.
    """

    blocked: dict[str, Any] = {
        "state": model.BLOCKED,
        "attempts": entry["attempts"],
        "category": model.HOLD_CATEGORY,
        "unblock": model.hold_unblock(holds, citation),
        "updated_at": model.format_time(now),
    }
    if entry.get("lease_id"):
        blocked["closed_lease_id"] = entry["lease_id"]
    for key in ("owner", "encoder_version", "refused_versions", "requeues"):
        if entry.get(key):
            blocked[key] = entry[key]
    return blocked


def _hold_freed(entry: dict[str, Any], now: datetime) -> dict[str, Any] | None:
    """The entry of a hold-blocked unit after its hold was removed.

    ``None`` (no entry, plain ``ready``) when there is nothing to remember.
    Else ``ready`` with the earlier attempts, refused versions and requeues.
    """

    if _hold_block_only(entry):
        return None
    freed: dict[str, Any] = {
        "state": model.READY,
        "attempts": entry["attempts"],
        "updated_at": model.format_time(now),
    }
    for key in ("refused_versions", "requeues"):
        if entry.get(key):
            freed[key] = entry[key]
    return freed


def _check_scope(scope: str | None) -> bool:
    """``True`` for ``scope="all"``; ``None`` is the filter to the queue."""

    if scope is None:
        return False
    if scope not in model.LIST_SCOPES:
        raise QueueError(f"scope must be one of {model.LIST_SCOPES}")
    return True


def _relation(other: str, citation: str) -> str | None:
    """How ``other`` relates to ``citation``: the same unit, a unit above
    it (an ancestor), a unit below it (a descendant), or ``None``."""

    if other == citation:
        return "unit"
    if citation.startswith(other + "/"):
        return "above"
    if other.startswith(citation + "/"):
        return "below"
    return None


def _tree_index(work: _Work) -> dict[str, set[str]]:
    """Citation -> the packages whose ledger has a live lease on it, or an
    expired ``encoding`` lease (an encode that may have reached the model;
    the direct claim counts it as attempted too)."""

    index: dict[str, set[str]] = {}
    for package in work.ranked():
        for citation, entry in work.ledger(package["id"])["units"].items():
            if entry["state"] == model.ENCODING or (
                entry["state"] in model.ACTIVE_LEASE_STATES
                and model.lease_is_live(entry, work.now)
            ):
                index.setdefault(citation, set()).add(package["id"])
    return index


def _below_index(index: dict[str, set[str]]) -> dict[str, set[str]]:
    """Citation -> the packages of :func:`_tree_index` on a unit below it."""

    below: dict[str, set[str]] = {}
    for citation, packages in index.items():
        for ancestor in model.citation_ancestors(citation):
            below.setdefault(ancestor, set()).update(packages)
    return below


def _tree_leased(
    citation: str,
    package: str,
    index: dict[str, set[str]],
    below: dict[str, set[str]],
) -> bool:
    """A lease in another package (live, or an expired ``encoding`` one) on
    ``citation`` itself or on a unit above or below it."""

    if index.get(citation, set()) - {package}:
        return True
    if below.get(citation, set()) - {package}:
        return True
    return any(
        index.get(ancestor, set()) - {package}
        for ancestor in model.citation_ancestors(citation)
    )


def _claim_answer(entry: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "citation", "claim_id", "request_id", "owner", "claimed_at",
        "expires_at", "encoder_version", "state", "category", "outcome",
        "signing_run", "candidate_pr", "closed_by", "close_kind", "swept_at",
        "swept_by", "swept_note",
    )  # fmt: skip
    return {k: entry[k] for k in keys if k in entry}


def _tree_members(work: _Work, citation: str) -> list[tuple[str, dict[str, Any], str]]:
    """(unit, package, relation) of every member of a package on, above or
    below ``citation``."""

    found = []
    for package in work.ranked():
        for unit in (work.units(package["id"]) or {}).get("units", []):
            relation = _relation(unit["citation"], citation)
            if relation is not None:
                found.append((unit["citation"], package, relation))
    return found


def _queue_members(work: _Work) -> tuple[list[str], set[str], dict[str, str]]:
    """The packages, the units of the queue (members and ledger units), and
    the digest of the members per package, for the filter of a published list."""

    packages = [p["id"] for p in work.ranked()]
    members: set[str] = set()
    checked: dict[str, str] = {}
    for package in packages:
        units = work.units(package)
        if units is not None:
            checked[package] = model.units_digest(units)
            members.update(u["citation"] for u in units["units"])
        members.update(work.ledger(package)["units"])
    return packages, members, checked


def _merge_attempts(
    rows: list[dict[str, str]],
) -> tuple[dict[tuple[str, str], dict], dict[str, set[tuple[str, str]]]]:
    """One attempt per (citation, encoder version), over every source.

    The outcome is the most blocking of all rows
    (:data:`model.ATTEMPT_BLOCKING_ORDER`: candidate, unknown, refused,
    blocked), ``at`` is the latest time of all rows, and ``sources`` lists
    every source with a row of the pair (sorted), so a guard judges the
    entry by all of them. So the list never grows with repeated runs of one
    unit, and a repeat never makes a unit less blocked (fail closed).

    Also returns, per source, the (citation, version) pairs that it named:
    the guards compare these, because one source's row may win the entry
    of another's.
    """

    rank = _ATTEMPT_RANK
    merged: dict[tuple[str, str], dict] = {}
    by: dict[tuple[str, str], set[str]] = {}
    named: dict[str, set[tuple[str, str]]] = {}
    for row in rows:
        key = (row["citation"], row["encoder_version"])
        named.setdefault(row["source"], set()).add(key)
        by.setdefault(key, set()).add(row["source"])
        old = merged.get(key)
        if old is None or rank[row["outcome"]] < rank[old["outcome"]]:
            outcome = row["outcome"]
        else:
            outcome = old["outcome"]
        merged[key] = {
            "citation": row["citation"],
            "encoder_version": row["encoder_version"],
            "outcome": outcome,
            "at": row["at"] if old is None else max(old["at"], row["at"]),
        }
    for key, entry in merged.items():
        entry["sources"] = sorted(by[key])
    return merged, named


_ATTEMPT_RANK = {o: i for i, o in enumerate(model.ATTEMPT_BLOCKING_ORDER)}


def _remembers(entry: dict[str, Any] | None, now: Any) -> bool:
    """A ledger entry that a membership change must not erase."""

    if entry is None:
        return False
    if entry["state"] in model.ACTIVE_LEASE_STATES and model.lease_is_live(entry, now):
        return True
    if entry["state"] == model.ENCODING:
        return True  # an expired encode: maybe attempted
    if entry.get("requeues"):
        return True  # the audit of a requeue is never erased
    if _hold_block_only(entry):
        return False  # a hold blocked the unit before any attempt
    return entry["attempts"] > 0 or entry["state"] not in (
        model.READY,
        model.RESERVED,
    )


class EncodeQueue:
    def __init__(
        self,
        store: QueueStore,
        *,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self._store = store
        self._sleep = sleep

    # ------------------------------------------------------------------ core

    def _transact(self, decide: Callable[[_Work], _Decision]) -> Any:
        for attempt in range(MAX_COMMIT_ATTEMPTS):
            work = _Work(self._store.snapshot())
            message, result = decide(work)
            changes = work.changes()
            if not changes:
                return result
            commits = _plan(*_lay_out(work.snapshot, changes))
            # One decision, written as a chain: each commit expects the
            # revision that the one before it made, and the index goes
            # last. The shards before it change nothing that a reader sees.
            # Only another writer in between (a conflict) makes a new
            # decision on a new snapshot; its index commit deletes the
            # shards of this one that it does not name.
            revision = work.snapshot.revision
            try:
                for number, files in enumerate(commits[:-1], start=1):
                    revision = self._store.commit(
                        revision,
                        files,
                        f"{message[:150]} (list shards {number} of {len(commits) - 1})",
                    )
                self._store.commit(revision, commits[-1], message)
            except RevisionConflict:
                self._sleep(random.uniform(0.1, 1.0) * min(attempt + 1, 8))  # noqa: S311
                continue
            return result
        raise QueueError(
            f"the queue store stayed busy for {MAX_COMMIT_ATTEMPTS} attempts; try again"
        )

    def _find_unit(self, work: _Work, citation: str) -> tuple[str, dict[str, Any]]:
        model.check_citation(citation)
        for package in work.ranked():
            units = work.units(package["id"])
            for unit in (units or {}).get("units", []):
                if unit["citation"] == citation:
                    return package["id"], unit
        raise QueueError(f"{citation} is not a unit of the queue")

    @staticmethod
    def _live_leases(work: _Work) -> dict[str, tuple[str, dict[str, Any]]]:
        """Citation -> (package, ledger entry) of every live lease.

        All packages are read, also paused and blocked ones. A build can
        move a unit to another package while its lease stays in the ledger
        of the old one, so a lease counts wherever it is.
        """

        leases: dict[str, tuple[str, dict[str, Any]]] = {}
        for package in work.ranked():
            for citation, entry in work.ledger(package["id"])["units"].items():
                if entry["state"] in model.ACTIVE_LEASE_STATES and (
                    model.lease_is_live(entry, work.now)
                ):
                    leases.setdefault(citation, (package["id"], entry))
        return leases

    # -------------------------------------------------------------- packages

    def add_package(
        self,
        program: str,
        jurisdiction: str,
        *,
        person: str,
        before: str | None = None,
        note: str = "",
    ) -> dict[str, Any]:
        """Add a (program, jurisdiction) package to the priority list.

        The package goes to the end of the list, or in front of ``before``.
        It has no units until the next ``build``.
        """

        identifier = model.package_id(program, jurisdiction)
        model.check_person(person)
        note = model.check_text(note, "note")

        def decide(work: _Work) -> _Decision:
            ordered = work.ranked()
            if any(p["id"] == identifier for p in ordered):
                raise QueueError(f"package {identifier} is already in the queue")
            entry = {
                "id": identifier,
                "program": program.lower(),
                "jurisdiction": jurisdiction.lower(),
                "status": model.PACKAGE_ACTIVE,
                "unblock": "",
                "note": note,
                "added_by": person,
                "added_at": model.format_time(work.now),
            }
            self._insert(ordered, entry, before)
            work.packages()["packages"] = ordered
            work.touch(model.PACKAGES_DOC)
            return f"queue: add package {identifier} ({person})", entry

        return self._transact(decide)

    @staticmethod
    def _insert(
        ordered: list[dict[str, Any]], entry: dict[str, Any], before: str | None
    ) -> None:
        if before is None:
            ordered.append(entry)
        else:
            index = next((i for i, p in enumerate(ordered) if p["id"] == before), None)
            if index is None:
                raise QueueError(f"package {before} is not in the queue")
            ordered.insert(index, entry)
        for rank, package in enumerate(ordered, start=1):
            package["rank"] = rank

    def move_package(
        self, package: str, *, person: str, before: str | None = None
    ) -> list[str]:
        """Move a package in front of ``before``, or to the end. Returns the order."""

        model.check_person(person)

        def decide(work: _Work) -> _Decision:
            ordered = work.ranked()
            entry = work.package(package)
            if before == package:
                raise QueueError("a package cannot move in front of itself")
            ordered.remove(entry)
            self._insert(ordered, entry, before)
            work.packages()["packages"] = ordered
            work.touch(model.PACKAGES_DOC)
            return (
                f"queue: move package {package} ({person})",
                [p["id"] for p in ordered],
            )

        return self._transact(decide)

    def set_package_status(
        self, package: str, status: str, *, person: str, unblock: str = ""
    ) -> dict[str, Any]:
        """Set a package active, paused or blocked.

        A blocked package must say what unblocks it. Units of a package that
        is not active are never claimed; live leases run to their end.
        """

        model.check_person(person)
        if status not in model.PACKAGE_STATUSES:
            raise QueueError(f"status must be one of {model.PACKAGE_STATUSES}")
        unblock = model.check_text(unblock, "unblock")
        if status == model.PACKAGE_BLOCKED and not unblock:
            raise QueueError("a blocked package must say what unblocks it")

        def decide(work: _Work) -> _Decision:
            entry = work.package(package)
            entry["status"] = status
            entry["unblock"] = unblock if status != model.PACKAGE_ACTIVE else ""
            entry["status_by"] = person
            entry["status_at"] = model.format_time(work.now)
            work.touch(model.PACKAGES_DOC)
            return f"queue: package {package} {status} ({person})", entry

        return self._transact(decide)

    def set_package_policy(
        self,
        package: str,
        *,
        person: str,
        assigned_to: str | None = None,
        unassign: bool = False,
        one_attempt: bool | None = None,
    ) -> dict[str, Any]:
        """Set who may claim a package and how often a unit is attempted.

        - ``assigned_to``: only workers whose person is this login claim the
          units of the package. A package with no assignee is open to every
          worker. ``unassign`` opens it again. This is how pools are split
          between machines: a unit belongs to one package, and a package to
          one person, so two people never get the same unit.
        - ``one_attempt``: ``True`` blocks a unit after its first attempt
          (see :func:`model.effective_state`); ``False`` restores the default
          of three refusals under different encoder versions.

        The person is a label, like the owner of a lease: write access to the
        store is the trust boundary.
        """

        model.check_person(person)
        if assigned_to is not None:
            model.check_person(assigned_to)
            if unassign:
                raise QueueError("give an assignee or unassign, not both")
        if assigned_to is None and not unassign and one_attempt is None:
            raise QueueError(
                "nothing to change: give an assignee, unassign or a policy"
            )

        def decide(work: _Work) -> _Decision:
            entry = work.package(package)
            if assigned_to is not None:
                entry["assigned_to"] = assigned_to
            if unassign:
                entry.pop("assigned_to", None)
            if one_attempt is True:
                entry["one_attempt"] = True
            elif one_attempt is False:
                entry.pop("one_attempt", None)
            entry["status_by"] = person
            entry["status_at"] = model.format_time(work.now)
            work.touch(model.PACKAGES_DOC)
            return f"queue: package {package} policy ({person})", entry

        return self._transact(decide)

    # ----------------------------------------------------------------- build

    def apply_build(
        self,
        built: dict[str, dict[str, Any]],
        *,
        person: str,
        ancestry: Callable[[str, str], bool | None] | None = None,
        keep_attempted: bool = False,
    ) -> dict[str, Any]:
        """Replace the derived membership with the result of a build.

        ``built`` maps a package id to its units document
        (:func:`axiom_encode.encode_queue.build.derive_package`). Packages
        that are not in ``built`` keep their units.

        - A unit belongs to one package: the highest-ranked one that lists
          it. It is removed from the others.
        - A ledger entry whose unit left the membership (it landed on main,
          or it left the pinned corpus) is removed, so a landed unit
          disappears.
        - A unit under a live lease is never removed. Its entry is marked
          ``superseded``; the owner sees that in the answer to its next
          heartbeat or report and stops. The entry goes at release, at
          report, or at the first build after the lease expired.
        - A unit that moved to a higher-ranked package while it is under a
          live lease keeps that one lease, superseded, in the ledger of the
          old package. Nobody claims the unit in the new package until the
          lease is released, reported or expired (see ``_claim``).
        - An expired lease on a unit that is still a member is kept, so the
          late report of a slow worker is still accepted while nobody
          claimed the unit again.
        - A build never goes back in RuleSpec history. When the previous
          build of a package recorded a RuleSpec commit
          (``inputs.rulespec_ref``), the new build must name the same commit
          or a descendant. ``ancestry(previous, new)`` answers ``True``
          (same or descendant), ``False`` or ``None`` (cannot be decided).
          Everything but ``True`` refuses the build: a stale checkout would
          put landed units back as ready. There is no override.
        - ``keep_attempted`` (a seeded worklist, ``queue seed``): a member of
          the previous membership that has a ledger entry stays a member,
          after the new units, when the new list leaves it out. So a new
          worklist cannot drop the memory of an attempt, a lease or an
          outcome, and a unit attempted once is never offered again by a
          later list.
        """

        model.check_person(person)

        def decide(work: _Work) -> _Decision:
            known = [p["id"] for p in work.ranked()]
            one_attempt = {p["id"]: bool(p.get("one_attempt")) for p in work.ranked()}
            unknown = sorted(set(built) - set(known))
            if unknown:
                raise QueueError(f"build has packages that are not queued: {unknown}")
            seen: set[str] = set()
            sizes: dict[str, int] = {}
            removed: list[str] = []
            superseded: list[str] = []
            for package in known:
                path = model.units_doc(package)
                if package in built:
                    document = copy.deepcopy(built[package])
                    if keep_attempted:
                        self._keep_attempted(work, package, document)
                    document = model.validate_units(document, package)
                    self._check_build_order(
                        package, work.units(package), document, ancestry
                    )
                    work.docs[path] = document
                    work.touch(path)
                else:
                    document = work.units(package)
                if document is None:
                    continue
                kept = [u for u in document["units"] if u["citation"] not in seen]
                if len(kept) != len(document["units"]):
                    document["units"] = kept
                    work.touch(path)
                seen.update(u["citation"] for u in kept)
                if package in built:
                    sizes[package] = len(kept)
                members = {u["citation"] for u in kept}
                ledger = work.ledger(package)
                for citation in sorted(ledger["units"]):
                    entry = ledger["units"][citation]
                    live = entry["state"] in model.ACTIVE_LEASE_STATES and (
                        model.lease_is_live(entry, work.now)
                    )
                    if citation in members:
                        if entry.pop("superseded", None):
                            work.touch(model.ledger_doc(package))
                        if (
                            entry["state"] == model.READY
                            and entry["attempts"] == 0
                            and not entry.get("refused_versions")
                            and not entry.get("requeues")
                        ):
                            # Nothing to remember about this ready unit. An
                            # expired lease stays: its owner may still
                            # report (see ``_held``).
                            del ledger["units"][citation]
                            work.touch(model.ledger_doc(package))
                        continue
                    if live:
                        if not entry.get("superseded"):
                            entry["superseded"] = True
                            superseded.append(citation)
                            work.touch(model.ledger_doc(package))
                        continue
                    if one_attempt.get(package) and _remembers(entry, work.now):
                        raise QueueError(
                            f"the build would erase the attempt of {citation} in "
                            f"the one-attempt package {package} (it left the "
                            "package, for example it landed on main by another "
                            "route, or another package lists it first); keep it in "
                            "the list, or requeue it (report --state ready) first"
                        )
                    del ledger["units"][citation]
                    removed.append(citation)
                    work.touch(model.ledger_doc(package))
            result = {
                "packages": sorted(built),
                "units": sizes,
                "ledger_entries_removed": removed,
                "leases_superseded": superseded,
            }
            return f"queue: build {len(built)} packages ({person})", result

        return self._transact(decide)

    @staticmethod
    def _keep_attempted(work: _Work, package: str, document: dict[str, Any]) -> None:
        previous = work.units(package)
        if previous is None or not isinstance(document.get("units"), list):
            return
        ledger = work.ledger(package)["units"]
        listed = {u.get("citation") for u in document["units"]}
        rank = max((u.get("rank", 0) for u in document["units"]), default=0)
        for unit in sorted(previous["units"], key=lambda u: u["rank"]):
            entry = ledger.get(unit["citation"])
            if unit["citation"] in listed or not _remembers(entry, work.now):
                continue
            rank += 1
            document["units"].append({**unit, "rank": rank})

    @staticmethod
    def _check_build_order(
        package: str,
        previous: dict[str, Any] | None,
        document: dict[str, Any],
        ancestry: Callable[[str, str], bool | None] | None,
    ) -> None:
        """Refuse a build from a RuleSpec commit behind the previous build."""

        before = ((previous or {}).get("inputs") or {}).get("rulespec_ref") or ""
        if not before:
            return  # the first build, or no commit was recorded
        new = document["inputs"].get("rulespec_ref") or ""
        if not new:
            raise QueueError(
                f"build of {package} names no RuleSpec commit; the previous "
                f"build was at {before}"
            )
        if new == before:
            return
        verdict = ancestry(before, new) if ancestry is not None else None
        if verdict is True:
            return
        if verdict is False:
            raise QueueError(
                f"build of {package} is refused: RuleSpec commit {new} is older "
                f"than or not a descendant of {before}, the commit of the "
                "previous build. Update the RuleSpec checkout and build again."
            )
        raise QueueError(
            f"build of {package} is refused: RuleSpec commit {new} cannot be "
            f"compared with {before}, the commit of the previous build. Use a "
            "full checkout that has both commits."
        )

    # ----------------------------------------------------------------- holds

    def publish_holds(
        self,
        sources: dict[str, dict[str, str]],
        rows: list[dict[str, str]],
        *,
        person: str,
        drop_sources: tuple[str, ...] | list[str] = (),
        clear: bool = False,
        allow_shrink: bool = False,
        repair: bool = False,
        scope: str | None = None,
    ) -> dict[str, Any]:
        """Replace the hold list with ``rows``, in one commit.

        ``sources`` maps a source label to its ``kind`` and ``match``;
        ``rows`` are ``{"citation", "class", "source"}``. Rows of one source
        that name the same citation are one hold; their classes are joined.
        The list keeps only the rows that apply to a unit of the queue (a
        member of a package, or a unit with a ledger entry): the owner's hold
        files hold tens of thousands of rows for every jurisdiction, and
        every claim reads the list. A ``unit`` row that names no unit of the
        queue but has units of the queue below it is kept as one hold per
        such unit (fail closed; counted in ``held_below``). The list records,
        per package, the digest of the members it was filtered against
        (``checked``); a later seed or build that changes the members stops
        the claims of that package until the next publish.

        ``scope="all"`` keeps every row, also the rows outside the queue,
        so a party outside the queue can check any citation
        (:meth:`check`). The list then records no ``checked`` digest and is
        never stale. A ``unit`` row holds its unit and the units below it
        (:class:`model.HoldIndex`). The filtered list also names each member
        below a held member as a hold of its own, so that code which reads a
        unit hold as one unit holds them too; a list with ``scope: all``
        keeps the row as the file names it, except a row on a citation below
        a row of the same source (:func:`_covered_holds`): the row above
        holds all that it holds. That is derived from ``rows`` at each
        publish, never from the list before, so the row is back when the row
        above it goes. The list itself keeps its format, so code that does
        not know this rule reads it as before.

        Guards, because a publish replaces the whole list:

        - a source of the published list that is not in ``sources`` is
          refused unless ``drop_sources`` names it;
        - a source whose holds shrink by more than 20 percent is refused
          unless ``allow_shrink``. The guard counts the holds that the files
          name (``named``, before the rows below a held row are left out),
          against the ``named`` of the last publish in its guard file
          (:data:`model.HOLDS_GUARD_DOC`, written in the commit of the
          index). Without a guard file of that list it counts the stored
          holds where they are the count, and refuses (unless ``repair``) a
          ``scope: all`` list whose dropped rows it cannot know
          (:func:`_holds_before`; ``per_source[label]["guard"]``). A damaged
          guard file refuses the publish unless ``repair``;
        - only ``clear`` (with no source) publishes an empty list;
        - when the stored list fails its check, or is missing although
          ``packages.json`` says the queue has one, every publish (``clear``
          too) is refused unless ``repair``: the guards above cannot compare,
          and a held unit that was never claimed has no ledger entry that
          shows its hold. The answer lists the units a repair freed
          (``repair_freed``).

        The first publish sets ``holds: required`` in ``packages.json``; from
        then on a missing list counts as damaged. Code older than the hold
        list refuses that field, so older kits stop at the whole queue. Only
        ``clear`` with ``repair`` removes the field again.

        In the same commit:

        - a unit under a ``reserved`` lease (live or expired) that is held
          now is blocked (category ``queue-hold``, ``attempts`` unchanged),
          and its lease ends;
        - a unit that a hold blocked and that no hold names any more is
          ready again (its earlier attempts and requeues stay); one that is
          still held gets the ``unblock`` text of its holds now;
        - a unit that is ``encoding`` is left alone (its encode started); it
          is listed in ``encoding_held``.

        A hold that was already published keeps its ``added_at`` and
        ``added_by``. When nothing changes, nothing is written
        (``"changed": false``).
        """

        model.check_person(person)
        scope_all = _check_scope(scope)
        if clear and (sources or rows):
            raise QueueError("clear publishes an empty list; give no source with it")
        if not clear and not sources:
            raise QueueError(
                "a publish with no source would empty the hold list; use clear"
            )
        drops = set(drop_sources)
        for label in drops:
            model.check_hold_source(label)
            if label in sources:
                raise QueueError(f"source {label} is both published and dropped")
        for label, source in sources.items():
            model.check_hold_source(label)
            if source.get("kind") not in model.HOLD_KINDS:
                raise QueueError(
                    f"source {label}: kind must be one of {model.HOLD_KINDS}"
                )
            if source.get("match") not in model.HOLD_MATCHES:
                raise QueueError(
                    f"source {label}: match must be one of {model.HOLD_MATCHES}"
                )
        keyed: dict[tuple[str, str], list[str]] = {}
        for row in rows:
            if row.get("source") not in sources:
                raise QueueError(
                    f"hold row of an unknown source: {row.get('source')!r}"
                )
            model.check_citation(row.get("citation"))
            hold_class = model.check_hold_class(row.get("class"), "hold class")
            keyed.setdefault((row["citation"], row["source"]), []).append(hold_class)

        def decide(work: _Work) -> _Decision:
            now = work.now
            packages, members, checked = _queue_members(work)
            below: dict[str, list[str]] = {}  # ancestor -> members below it
            for citation in sorted(members):
                for ancestor in model.citation_ancestors(citation):
                    below.setdefault(ancestor, []).append(citation)
            lost = work.hold_list_lost()
            if lost and not repair:
                raise QueueError(
                    f"{lost}; no guard can compare this publish with the "
                    "list it replaces. Check the hold files, then publish "
                    "with repair"
                )
            previous = None if lost else work.readable_list(model.HOLDS_LIST)
            # A clear has no shrink guard, so neither an unknown count nor a
            # damaged guard file stops it (``repair`` keeps its own meaning:
            # with ``clear`` it removes the ``holds: required`` marker).
            before, guard_of = _holds_before(
                previous, _read_holds_guard(work, previous, repair=repair or clear)
            )
            ambiguous = sorted(k for k, v in guard_of.items() if v == "refused")
            if ambiguous and not repair and not clear:
                raise QueueError(
                    "the stored hold list is a scope all list with no guard "
                    f"file of it ({model.HOLDS_GUARD_DOC} is missing or names "
                    "another list), so the holds that the files of "
                    f"{ambiguous} named before the rows below a held row were "
                    "left out are unknown, and the shrink guard cannot "
                    "compare. Check the hold files, then publish with repair; "
                    "the guard then counts the stored holds"
                )
            if previous is not None and not clear:
                missing = sorted(set(previous["sources"]) - set(sources) - drops)
                if missing:
                    raise QueueError(
                        f"the published list has sources {missing} that this "
                        "publish leaves out; give their files, or drop them "
                        "by name (drop source)"
                    )
                unknown = sorted(drops - set(previous["sources"]))
                if unknown:
                    raise QueueError(
                        f"dropped sources {unknown} are not in the published list"
                    )
            earlier = {
                (h["citation"], h["source"]): h
                for h in (previous or {}).get("holds", [])
            }
            classes: dict[tuple[str, str], list[str]] = {}
            outside: dict[str, int] = dict.fromkeys(sources, 0)
            held_below: dict[str, int] = dict.fromkeys(sources, 0)
            for (citation, label), row_classes in sorted(keyed.items()):
                if scope_all:
                    targets = [citation]  # every row, as the file names it
                elif sources[label]["match"] == model.HOLD_MATCH_TREE:
                    applies = (
                        citation in members
                        or citation in below
                        or any(a in members for a in model.citation_ancestors(citation))
                    )
                    targets = [citation] if applies else []
                elif citation in members:
                    # The unit and, by name, each member below it: code that
                    # reads a unit hold as one unit (an older kit) holds them
                    # too.
                    targets = [citation, *below.get(citation, [])]
                    held_below[label] += len(targets) - 1
                else:
                    targets = below.get(citation, [])
                    held_below[label] += len(targets)
                if not targets:
                    outside[label] += 1
                for target in targets:
                    classes.setdefault((target, label), []).extend(row_classes)
            named: dict[str, int] = dict.fromkeys(sources, 0)
            for _citation, label in classes:
                named[label] += 1
            covered = _covered_holds(classes, sources) if scope_all else set()
            for key in covered:
                del classes[key]
            kept: list[dict[str, Any]] = []
            for (citation, label), row_classes in sorted(classes.items()):
                hold_class = model.join_hold_classes(row_classes)
                entry = {
                    "citation": citation,
                    "class": hold_class,
                    "source": label,
                    "added_at": model.format_time(now),
                    "added_by": person,
                }
                old = earlier.get((citation, label))
                if old is not None and old["class"] == hold_class:
                    entry["added_at"] = old["added_at"]
                    entry["added_by"] = old["added_by"]
                kept.append(entry)
            if len(kept) > model.MAX_HOLDS:
                raise QueueError(
                    f"{len(kept)} holds "
                    + (
                        "to store (the rows of the files, without a row below "
                        "a held row of the same source)"
                        if scope_all
                        else "apply to units of the queue"
                    )
                    + f"; at most {model.MAX_HOLDS}"
                )
            stored: dict[str, int] = dict.fromkeys(sources, 0)
            for hold in kept:
                stored[hold["source"]] += 1
            # The guard compares what the files name (``named``), never what
            # is stored: leaving out a covered row is no loss, and it must
            # not hide one.
            per_source = {
                label: {
                    "before": before.get(label, 0),
                    "after": named.get(label, 0),
                    "guard": guard_of.get(label, "stored"),
                }
                for label in sorted(set(before) | set(named))
            }
            shrunk = sorted(
                label
                for label in sources
                if before.get(label, 0) and named[label] < 0.8 * before[label]
            )
            if shrunk and not allow_shrink:
                counts = ", ".join(
                    f"{label} {per_source[label]['before']} -> "
                    f"{per_source[label]['after']}"
                    for label in shrunk
                )
                raise QueueError(
                    f"the holds of {counts} shrink by more than 20 percent; "
                    "check the files, or allow the shrink"
                )
            document = {
                "schema": model.HOLDS_SCHEMA,
                "published_at": model.format_time(now),
                "published_by": person,
                "sources": {k: dict(v) for k, v in sorted(sources.items())},
                "checked": {} if scope_all else checked,
                "holds": kept,
            }
            if scope_all:
                document["scope"] = model.LIST_SCOPE_ALL
            changed = work.replace_list(
                model.HOLDS_LIST, document, volatile=("published_at", "published_by")
            )
            # The guard file of the list now stored (this one, or the one
            # before when only the time and person differ). It goes in the
            # commit of the index (``_plan`` writes the index and the other
            # documents last).
            new_guard = {
                "schema": model.HOLDS_GUARD_SCHEMA,
                "list_sha256": model.holds_list_digest(
                    work.docs[model.list_doc(model.HOLDS_LIST)]
                ),
                "named": {label: named[label] for label in sorted(sources)},
            }
            guard_changed = not _stored(work.snapshot, model.HOLDS_GUARD_DOC, new_guard)
            if guard_changed:
                work.docs[model.HOLDS_GUARD_DOC] = new_guard
                work.touch(model.HOLDS_GUARD_DOC)
            index = work.hold_index()
            blocked, freed, refreshed, encoding = [], [], [], []
            for package in packages:
                ledger = work.ledger(package)
                for citation in sorted(ledger["units"]):
                    entry = ledger["units"][citation]
                    on = index.holds_for(citation)
                    hold_block = (
                        entry["state"] == model.BLOCKED
                        and entry.get("category") == model.HOLD_CATEGORY
                    )
                    if entry["state"] == model.RESERVED and on:
                        ledger["units"][citation] = _hold_blocked(
                            entry, on, now, citation
                        )
                        blocked.append(citation)
                    elif hold_block and not on:
                        freed_entry = _hold_freed(entry, now)
                        if freed_entry is None:
                            del ledger["units"][citation]
                        else:
                            ledger["units"][citation] = freed_entry
                        freed.append(citation)
                    elif hold_block and entry["unblock"] != model.hold_unblock(
                        on, citation
                    ):
                        entry["unblock"] = model.hold_unblock(on, citation)
                        entry["updated_at"] = model.format_time(now)
                        refreshed.append(citation)
                    elif (
                        entry["state"] == model.ENCODING
                        and on
                        and model.lease_is_live(entry, now)
                    ):
                        encoding.append(citation)
                        continue
                    else:
                        continue
                    work.touch(model.ledger_doc(package))
            packages_doc = work.packages()
            marker = packages_doc.get(model.PACKAGES_HOLDS_FIELD)
            if clear and repair:
                if marker is not None:
                    del packages_doc[model.PACKAGES_HOLDS_FIELD]
                    work.touch(model.PACKAGES_DOC)
            elif marker is None:
                packages_doc[model.PACKAGES_HOLDS_FIELD] = model.HOLDS_REQUIRED
                work.touch(model.PACKAGES_DOC)
            marker_changed = marker != packages_doc.get(model.PACKAGES_HOLDS_FIELD)
            result = {
                "changed": changed
                or marker_changed
                or guard_changed
                or bool(blocked or freed or refreshed),
                "holds_required": model.PACKAGES_HOLDS_FIELD in packages_doc,
                "repair_freed": freed if lost else [],
                "holds": len(kept),
                "scope": model.LIST_SCOPE_ALL if scope_all else "queue",
                "per_source": per_source,
                "outside_queue": outside,
                "held_below": held_below,
                "covered": {
                    label: named[label] - stored[label] for label in sorted(sources)
                },
                "blocked": blocked,
                "freed": freed,
                "refreshed": refreshed,
                "encoding_held": encoding,
            }
            where = "in all (scope all)" if scope_all else "on units of the queue"
            return (f"queue: publish holds, {len(kept)} {where} ({person})", result)

        return self._transact(decide)

    def hold_list(self) -> dict[str, Any] | None:
        """The published hold list (validated), or ``None`` when the queue
        never had one. A damaged list, or a missing one that the queue
        requires, raises :class:`model.DamagedHoldsError`."""

        work = _Work(self._store.snapshot())
        lost = work.hold_list_lost()
        if lost:
            raise model.DamagedHoldsError(lost)
        return work.published_list(model.HOLDS_LIST)

    def hold_index(self) -> model.HoldIndex:
        """The holds now, for a check right before an encode starts."""

        return _Work(self._store.snapshot()).hold_index()

    # -------------------------------------------------------------- attempts

    def publish_attempts(
        self,
        sources: dict[str, dict[str, str]],
        rows: list[dict[str, str]],
        *,
        person: str,
        drop_sources: tuple[str, ...] | list[str] = (),
        clear: bool = False,
        allow_shrink: bool = False,
        repair: bool = False,
        scope: str | None = None,
    ) -> dict[str, Any]:
        """Replace the attempt list of machine 1 with ``rows``, in one commit.

        ``sources`` maps a source label to its ``kind``; ``rows`` are
        ``{"citation", "encoder_version", "outcome", "at", "source"}``, one
        per attempt that machine 1 recorded. All rows of one citation and
        version are one entry, with the most blocking outcome
        (:func:`_merge_attempts`); each source records how many it named. As
        with the hold list, the list keeps only the attempts that apply to
        units of the queue (a member of a package, or a unit with a ledger
        entry) and records the digest of the members per package
        (``checked``): a later seed or build stops the claims of the changed
        package until the next publish. ``scope="all"`` keeps every entry
        (see :meth:`publish_holds`).

        The guards of :meth:`publish_holds`, with one stronger shrink guard,
        because an attempt is history and never goes away by itself:

        - a source of the published list that is not in ``sources`` is
          refused unless ``drop_sources`` names it;
        - a publish that would lose a published attempt of a unit that is
          still in the queue is refused unless ``allow_shrink``; a source that
          shrinks by more than 20 percent is refused the same way;
        - only ``clear`` (with no source) publishes an empty list;
        - over a stored list that fails its check, or is missing although
          ``packages.json`` says ``attempts: required``, every publish needs
          ``repair``.

        An attempt applies to its unit and to every unit above or below the
        attempted citation (the tree rule of the corpus hold format), for
        every outcome; the list keeps an attempt when any of those is a unit
        of the queue. ``held_by_tree`` counts the units of the queue that only
        the tree rule blocks.

        The first publish sets ``attempts: required`` in ``packages.json``;
        only ``clear`` with ``repair`` removes it. The publish changes no
        lease: a ``reserved`` unit attempted on machine 1 is stopped by the
        kit's check before the encode and by the heartbeat that starts the
        encode (``reserved_attempted`` lists them), and an ``encoding`` one
        is left alone (``encoding_attempted``).
        """

        model.check_person(person)
        scope_all = _check_scope(scope)
        if clear and (sources or rows):
            raise QueueError("clear publishes an empty list; give no source with it")
        if not clear and not sources:
            raise QueueError(
                "a publish with no source would empty the attempt list; use clear"
            )
        drops = set(drop_sources)
        for label in drops:
            model.check_hold_source(label)
            if label in sources:
                raise QueueError(f"source {label} is both published and dropped")
        for label, source in sources.items():
            model.check_hold_source(label)
            if source.get("kind") not in model.ATTEMPT_KINDS:
                raise QueueError(
                    f"source {label}: kind must be one of {model.ATTEMPT_KINDS}"
                )
        checked_rows = []
        for row in rows:
            if row.get("source") not in sources:
                raise QueueError(
                    f"attempt row of an unknown source: {row.get('source')!r}"
                )
            if row.get("outcome") not in model.ATTEMPT_OUTCOMES:
                raise QueueError(f"attempt row with outcome {row.get('outcome')!r}")
            checked_rows.append(
                {
                    "citation": model.check_citation(row.get("citation")),
                    "encoder_version": model.check_attempt_version(
                        row.get("encoder_version"), "attempt encoder version"
                    ),
                    "outcome": row["outcome"],
                    "at": model.format_time(model.parse_time(row.get("at"))),
                    "source": row["source"],
                }
            )
        merged, named = _merge_attempts(checked_rows)

        def decide(work: _Work) -> _Decision:
            now = work.now
            packages, members, checked = _queue_members(work)
            lost = work.list_lost(model.ATTEMPTS_LIST)
            if lost and not repair:
                raise QueueError(
                    f"{lost}; no guard can compare this publish with the "
                    "list it replaces. Check the result files, then publish "
                    "with repair"
                )
            previous = None if lost else work.readable_list(model.ATTEMPTS_LIST)
            # Per source: the (citation, version) pairs of queue units it
            # named at its last publish (``named``; an entry count for a list
            # written without it).
            before: dict[str, int] = {}
            for entry in (previous or {}).get("attempts", []):
                for label in entry["sources"]:
                    before[label] = before.get(label, 0) + 1
            for label, source in ((previous or {}).get("sources") or {}).items():
                if "named" in source:
                    before[label] = source["named"]
            if previous is not None and not clear:
                missing = sorted(set(previous["sources"]) - set(sources) - drops)
                if missing:
                    raise QueueError(
                        f"the published list has sources {missing} that this "
                        "publish leaves out; give their files, or drop them "
                        "by name (drop source)"
                    )
                unknown = sorted(drops - set(previous["sources"]))
                if unknown:
                    raise QueueError(
                        f"dropped sources {unknown} are not in the published list"
                    )
            # An attempt applies to its unit and to every unit above or
            # below it (the tree rule), so it is kept when any of them is a
            # unit of the queue.
            above_members = {
                ancestor for c in members for ancestor in model.citation_ancestors(c)
            }

            def applies(citation: str) -> bool:
                return (
                    scope_all
                    or citation in members
                    or citation in above_members
                    or any(a in members for a in model.citation_ancestors(citation))
                )

            kept = [dict(merged[k]) for k in sorted(merged) if applies(k[0])]
            outside: dict[str, int] = dict.fromkeys(sources, 0)
            after: dict[str, int] = dict.fromkeys(sources, 0)
            for label, keys in named.items():
                for citation, _version in keys:
                    if applies(citation):
                        after[label] += 1
                    else:
                        outside[label] += 1
            if len(kept) > model.MAX_ATTEMPT_ENTRIES:
                raise QueueError(
                    f"{len(kept)} attempts "
                    + ("in the files" if scope_all else "are of units of the queue")
                    + f"; at most {model.MAX_ATTEMPT_ENTRIES}"
                )
            per_source = {
                label: {"before": before.get(label, 0), "after": after.get(label, 0)}
                for label in sorted(set(before) | set(after))
            }
            # An entry is judged by all of its sources: dropping one of them
            # excuses a loss or a downgrade only when every source of the
            # entry is dropped.
            new = {(e["citation"], e["encoder_version"]): e for e in kept}
            lost_set, downgraded_set = set(), set()
            for entry in (previous or {}).get("attempts", []):
                key = (entry["citation"], entry["encoder_version"])
                if set(entry["sources"]) <= drops or not applies(entry["citation"]):
                    continue
                if key not in new:
                    lost_set.add(entry["citation"])
                elif (
                    _ATTEMPT_RANK[new[key]["outcome"]] > _ATTEMPT_RANK[entry["outcome"]]
                ) or (
                    # A move from the tree rule to its own unit only
                    # (model.ATTEMPT_UNIT_ONLY_SOURCES) blocks less too.
                    not model.attempt_unit_only(entry)
                    and model.attempt_unit_only(new[key])
                ):
                    downgraded_set.add(entry["citation"])
            lost_attempts = sorted(lost_set)
            downgraded = sorted(downgraded_set)
            shrunk = sorted(
                label
                for label in sources
                if before.get(label, 0) and after[label] < 0.8 * before[label]
            )
            if (
                (lost_attempts or downgraded or shrunk)
                and not allow_shrink
                and not clear
            ):
                what = []
                if lost_attempts:
                    shown = ", ".join(lost_attempts[:5])
                    more = len(lost_attempts) - 5
                    what.append(
                        f"it loses the published attempts of {len(lost_attempts)} "
                        f"units still in the queue ({shown}"
                        + (f", and {more} more" if more > 0 else "")
                        + ")"
                    )
                if downgraded:
                    shown = ", ".join(downgraded[:5])
                    more = len(downgraded) - 5
                    what.append(
                        f"it makes the attempts of {len(downgraded)} units less "
                        f"blocking ({shown}"
                        + (f", and {more} more" if more > 0 else "")
                        + ")"
                    )
                if shrunk:
                    what.append(
                        "the attempts of "
                        + ", ".join(
                            f"{label} {per_source[label]['before']} -> "
                            f"{per_source[label]['after']}"
                            for label in shrunk
                        )
                        + " shrink by more than 20 percent"
                    )
                raise QueueError(
                    "; ".join(what) + "; check the result files, or allow the shrink"
                )
            document = {
                "schema": model.ATTEMPTS_SCHEMA,
                "published_at": model.format_time(now),
                "published_by": person,
                "sources": {
                    k: {**v, "named": after[k]} for k, v in sorted(sources.items())
                },
                "checked": {} if scope_all else checked,
                "attempts": kept,
            }
            if scope_all:
                document["scope"] = model.LIST_SCOPE_ALL
            changed = work.replace_list(
                model.ATTEMPTS_LIST, document, volatile=("published_at", "published_by")
            )
            index = work.attempt_index()
            # Units of the queue that only the tree rule blocks: an attempt
            # on a unit above or below them, none on the unit itself.
            held_by_tree = sorted(
                c for c in members if model.attempt_by_tree(index.attempts_for(c))
            )
            policy = {p["id"]: bool(p.get("one_attempt")) for p in work.ranked()}
            reserved, encoding = [], []
            for package in packages:
                for citation, entry in sorted(work.ledger(package)["units"].items()):
                    live = entry["state"] in model.ACTIVE_LEASE_STATES and (
                        model.lease_is_live(entry, now)
                    )
                    if not live or not index.blocking(
                        citation,
                        entry.get("encoder_version"),
                        one_attempt=policy[package],
                    ):
                        continue
                    if entry["state"] == model.RESERVED:
                        reserved.append(citation)
                    else:
                        encoding.append(citation)
            packages_doc = work.packages()
            field_name = model.PACKAGES_ATTEMPTS_FIELD
            marker = packages_doc.get(field_name)
            if clear and repair:
                if marker is not None:
                    del packages_doc[field_name]
                    work.touch(model.PACKAGES_DOC)
            elif marker is None:
                packages_doc[field_name] = model.LIST_REQUIRED
                work.touch(model.PACKAGES_DOC)
            marker_changed = marker != packages_doc.get(field_name)
            result = {
                "changed": changed or marker_changed,
                "attempts_required": field_name in packages_doc,
                "attempts": len(kept),
                "scope": model.LIST_SCOPE_ALL if scope_all else "queue",
                "per_source": per_source,
                "outside_queue": outside,
                "held_by_tree": len(held_by_tree),
                "held_by_tree_units": held_by_tree[:MAX_HELD_LISTED],
                "reserved_attempted": reserved,
                "encoding_attempted": encoding,
            }
            where = "in all (scope all)" if scope_all else "on units of the queue"
            return (
                f"queue: publish attempts of machine 1, {len(kept)} {where} ({person})",
                result,
            )

        return self._transact(decide)

    def attempt_list(self) -> dict[str, Any] | None:
        """The published attempt list (validated), or ``None`` when the queue
        never had one. A damaged list, or a missing one that the queue
        requires, raises :class:`model.DamagedAttemptsError`."""

        work = _Work(self._store.snapshot())
        lost = work.list_lost(model.ATTEMPTS_LIST)
        if lost:
            raise model.DamagedAttemptsError(lost)
        return work.published_list(model.ATTEMPTS_LIST)

    def attempt_index(self) -> model.AttemptIndex:
        """Machine 1's attempts now, for a check right before an encode starts."""

        return _Work(self._store.snapshot()).attempt_index()

    def central_attempts(self, *, person: str | None = None) -> dict[str, Any]:
        """Every unit that the queue claimed, attempted or decided, for machine 1.

        One row per unit whose state is not plain ``ready``: claimed
        (``reserved``), ``encoding``, a candidate (also from an open pull
        request) or a later landing step, ``refused``, ``blocked``, or
        ``ready`` with an earlier attempt, a refused version or an expired
        ``encoding`` lease (``attempted``). With the encoder versions that
        the ledger names. Also one row per direct claim that is not
        released, with package ``direct`` and state ``direct-live``,
        ``direct-expired`` or ``direct-reported``. Also one row, state
        ``assigned``, per plain ``ready`` member of a package assigned to
        another person than ``person`` (every assigned package when it is
        ``None``), as :meth:`check` judges a member. Read only.
        """

        if person is not None:
            model.check_person(person)
        return self._central_rows(
            _Work(self._store.snapshot()), direct=True, assigned=True, person=person
        )

    @staticmethod
    def _central_rows(
        work: _Work,
        *,
        direct: bool = False,
        assigned: bool = False,
        person: str | None = None,
    ) -> dict[str, Any]:
        """The rows of :meth:`central_attempts` from one snapshot. ``direct``:
        with the rows of the direct claims. ``assigned``: with a row per
        plain ``ready`` member of a package assigned to another person than
        ``person``; :meth:`check` and a direct claim judge those members
        themselves, so they read the rows without them."""

        now = work.now
        rows: list[dict[str, Any]] = []
        seen: set[str] = set()
        for package in work.ranked():
            units = work.units(package["id"])
            ledger = work.ledger(package["id"])["units"]
            open_prs = {
                u["citation"]: u.get("open_pr") for u in (units or {}).get("units", [])
            }
            one_attempt = bool(package.get("one_attempt"))
            for citation in sorted(set(open_prs) | set(ledger)):
                entry = ledger.get(citation)
                if citation in seen:
                    continue
                state = model.effective_state(
                    entry,
                    now,
                    open_pr=open_prs.get(citation),
                    one_attempt=one_attempt,
                )
                # A lease that expired after its encode started may have
                # reached the model: an attempt, also with no report.
                attempted = bool(
                    entry
                    and (
                        entry["attempts"]
                        or entry.get("refused_versions")
                        or entry["state"] == model.ENCODING
                    )
                )
                if state == model.READY and not attempted:
                    continue
                seen.add(citation)
                versions = list((entry or {}).get("refused_versions", []))
                version = (entry or {}).get("encoder_version")
                if version and version not in versions:
                    versions.append(version)
                rows.append(
                    {
                        "citation": citation,
                        "package": package["id"],
                        "state": "attempted" if state == model.READY else state,
                        "attempts": (entry or {}).get("attempts", 0),
                        "versions": versions,
                        "category": (entry or {}).get("category") or "",
                        "candidate_pr": (entry or {}).get("candidate_pr")
                        or open_prs.get(citation),
                        "updated_at": (entry or {}).get("updated_at")
                        or (units or {}).get("built_at")
                        or model.format_time(now),
                        "match": model.EXPORT_MATCH_TREE,
                    }
                )
        if assigned:
            # A member of a package assigned to another person blocks every
            # other party (``check``, a direct claim). A member that has a
            # row already keeps it; a plain ``ready`` one gets this row.
            # ``apply_build`` keeps a unit in one package only (the first by
            # rank); ``seen`` keeps a hand-edited store to one row too.
            for package in work.ranked():
                assignee = package.get("assigned_to")
                if assignee is None or assignee == person:
                    continue
                units = work.units(package["id"])
                for unit in (units or {}).get("units", []):
                    citation = unit["citation"]
                    if citation in seen:
                        continue
                    seen.add(citation)
                    rows.append(
                        {
                            "citation": citation,
                            "package": package["id"],
                            "state": "assigned",
                            "attempts": 0,
                            "versions": [],
                            "category": "",
                            "candidate_pr": None,
                            "assigned_to": assignee,
                            # ``validate_units`` requires a parsed time.
                            "updated_at": units["built_at"],
                            "match": model.EXPORT_MATCH_TREE,
                        }
                    )
        if direct:
            # Every claim that is not released is a row of its own, also on
            # a citation that has a row already: a live claim never hides
            # behind a ledger row or an earlier reported claim.
            for claim in work.claim_index().document["direct_claims"]:
                effective = model.claim_state(claim, now)
                if effective == model.CLAIM_RELEASED:
                    continue
                rows.append(
                    {
                        "citation": claim["citation"],
                        "package": model.DIRECT_PREFIX,
                        "state": f"direct-{effective}",
                        "attempts": int(effective != model.CLAIM_LIVE),
                        "versions": [claim["encoder_version"]],
                        "category": model.claim_outcome(claim, now) or "",
                        "candidate_pr": claim.get("candidate_pr"),
                        "updated_at": claim["updated_at"],
                        "match": model.EXPORT_MATCH_TREE,
                    }
                )
        return {
            "revision": work.snapshot.revision,
            "at": model.format_time(now),
            "units": sorted(rows, key=lambda r: (r["citation"], r["state"])),
        }

    def check(
        self,
        citation: str,
        *,
        encoder_version: str | None = None,
        person: str | None = None,
    ) -> dict[str, Any]:
        """Everything that keeps ``citation`` from an encode now. Read only.

        For the citation, every unit above it and every unit below it: the
        holds and the attempts that apply to it (by the rules of
        :class:`model.HoldIndex` and :class:`model.AttemptIndex`), and the
        units of the queue that are claimed, encoding, decided or attempted
        (the rows of :meth:`central_attempts` except its ``assigned`` rows,
        which ``members`` judges here), the direct claims (live,
        expired or reported) and the members of a package. ``free`` is true
        when nothing of that blocks it: no hold, no attempt or direct claim
        that blocks ``encoder_version`` (every one when it is ``None``), no
        such unit of the queue, and no member of a package assigned to
        another person than ``person`` (every assigned package when it is
        ``None``). When the citation, a unit above it or a unit below it is
        a member of a ``one_attempt`` package, every attempt and every closed
        claim blocks (as a claim in that package would judge it). These are
        the checks of a direct claim (:meth:`_direct_blockers`), so ``free``
        means that a direct claim by ``person`` succeeds while
        ``claims_open`` is true. ``complete`` is true only when both
        lists are published with ``scope: all``; a list filtered to the queue
        does not name the rows outside it, so ``free`` then says nothing
        about a citation outside the queue.
        """

        model.check_citation(citation)
        if encoder_version is not None:
            model.check_version(encoder_version)
        if person is not None:
            model.check_person(person)
        work = _Work(self._store.snapshot())
        work.packages()  # a closed or damaged queue refuses
        holds = work.hold_index()
        attempts = work.attempt_index()
        tree_members = _tree_members(work, citation)
        one_attempt = any(p.get("one_attempt") for _u, p, _r in tree_members)
        claims = work.claim_index()
        direct = [
            {**summary, "relation": _relation(summary["citation"], citation)}
            for summary in model.claim_summary(claims.claims_for(citation))
        ]
        blocking_claims = claims.blocking(
            citation, encoder_version, one_attempt=one_attempt
        )
        held = [
            {**summary, "relation": _relation(summary["citation"], citation)}
            for summary in model.hold_summary(holds.holds_for(citation))
        ]
        tried = [
            {**summary, "relation": _relation(summary["citation"], citation)}
            for summary in model.attempt_summary(attempts.attempts_for(citation))
        ]
        blocking = attempts.blocking(citation, encoder_version, one_attempt=one_attempt)
        queue_rows = []
        for row in self._central_rows(work)["units"]:
            relation = _relation(row["citation"], citation)
            if relation is not None:
                queue_rows.append({**row, "relation": relation})
        members = [
            {
                "citation": unit,
                "package": package["id"],
                "assigned_to": package.get("assigned_to"),
                "one_attempt": bool(package.get("one_attempt")),
                "relation": relation,
            }
            for unit, package, relation in tree_members
        ]
        assigned = [
            m
            for m in members
            if m["assigned_to"] is not None and m["assigned_to"] != person
        ]

        def scope(index: Any) -> str | None:
            if not index.published:
                return None
            return index.document.get("scope", "queue")

        lists = {"holds": scope(holds), "attempts": scope(attempts)}
        return {
            "citation": citation,
            "encoder_version": encoder_version,
            "revision": work.snapshot.revision,
            "at": model.format_time(work.now),
            "free": not held
            and not blocking
            and not queue_rows
            and not assigned
            and not blocking_claims,
            "complete": all(v == model.LIST_SCOPE_ALL for v in lists.values()),
            "lists": lists,
            "holds": held,
            "attempts": tried,
            "blocking_attempts": len(blocking),
            "one_attempt": one_attempt,
            "direct_claims": direct,
            "blocking_claims": len(blocking_claims),
            "claims_open": work.list_required(model.CLAIMS_LIST),
            "queue": queue_rows,
            "members": members,
            "assigned_elsewhere": len(assigned),
        }

    # ------------------------------------------------------ worker operations

    def apply(self, operations: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Run worker operations in order and write them in one commit.

        Each operation is a mapping with ``op`` = ``claim``, ``heartbeat``,
        ``report`` or ``release`` and the fields of that operation. The
        result has one mapping per operation: ``{"ok": true, ...}`` or
        ``{"ok": false, "error": "..."}``. A refused operation changes
        nothing and does not stop the others.

        A ``direct_release`` with ``sweep`` and an operation that opens the
        direct claims are refused here: they run only through the
        login-bound commands ``queue release --sweep`` and ``queue claims
        init`` (:meth:`release_citation`, :meth:`init_claims`).
        """

        return self._apply(operations, login_bound=False)

    def _apply(
        self, operations: list[dict[str, Any]], *, login_bound: bool
    ) -> list[dict[str, Any]]:
        if not isinstance(operations, list) or not operations:
            raise QueueError("apply needs a list of operations")
        if len(operations) > MAX_BATCH_OPERATIONS:
            raise QueueError(f"apply takes at most {MAX_BATCH_OPERATIONS} operations")
        handlers = {
            "claim": self._claim,
            "heartbeat": self._heartbeat,
            "release": self._release,
            "report": self._report,
            "direct_claim": self._direct_claim,
            "direct_heartbeat": self._direct_heartbeat,
            "direct_release": self._direct_release,
            "direct_report": self._direct_report,
        }
        # A claim with no request id gets one here, once. ``decide`` runs
        # again after a write with no answer; with a new id per attempt it
        # would not find the lease of a write that landed late, and the
        # owner would hold two sets of units.
        operations = [
            {**op, "request_id": uuid.uuid4().hex}
            if isinstance(op, dict)
            and op.get("op") in ("claim", "direct_claim")
            and op.get("request_id") is None
            else op
            for op in operations
        ]

        def decide(work: _Work) -> _Decision:
            work.packages()  # a closed or damaged queue refuses the whole batch
            results = []
            counts: dict[str, int] = {}
            for op in operations:
                saved = work.checkpoint()
                try:
                    if isinstance(op, dict) and op.get("op") in _LOGIN_BOUND_OPS:
                        raise QueueError(_LOGIN_BOUND_OPS[op["op"]])
                    if not isinstance(op, dict) or op.get("op") not in handlers:
                        raise QueueError("operation needs op = " + "|".join(handlers))
                    if (
                        not login_bound
                        and op["op"] == "direct_release"
                        and op.get("sweep") not in (None, False)
                    ):
                        raise QueueError(_SWEEP_LOGIN_BOUND)
                    unknown = sorted(set(op) - _OP_FIELDS[op["op"]] - {"op"})
                    if unknown:
                        raise QueueError(f"operation has unknown fields {unknown}")
                    results.append({"ok": True, **handlers[op["op"]](work, op)})
                    counts[op["op"]] = counts.get(op["op"], 0) + 1
                except QueueError as error:
                    work.rollback(saved)
                    refusal = {"ok": False, "error": str(error)}
                    if isinstance(error, model.StaleHoldsError):
                        refusal["hold_list"] = "stale"
                    elif isinstance(error, model.DamagedHoldsError):
                        refusal["hold_list"] = "damaged"
                    if getattr(error, "list_name", None) is not None:
                        refusal["list"] = error.list_name
                    results.append(refusal)
            summary = ", ".join(f"{n} {name}" for name, n in sorted(counts.items()))
            owner = next(
                (
                    f"{op.get('machine')}/{op.get('person')}"
                    for op in operations
                    if isinstance(op, dict) and op.get("machine")
                ),
                "person",
            )
            return f"queue: {owner}: {summary}", results

        return self._transact(decide)

    def _one(self, op: dict[str, Any]) -> dict[str, Any]:
        # The commands that call this bind the person to the gh login (the
        # CLI), so a sweep may pass here; ``apply`` refuses it.
        result = self._apply(
            [{k: v for k, v in op.items() if v is not None}], login_bound=True
        )[0]
        if not result["ok"]:
            attempts = result.get("list") == model.ATTEMPTS_LIST
            if result.get("hold_list") == "stale":
                raise (model.StaleAttemptsError if attempts else model.StaleHoldsError)(
                    result["error"]
                )
            if result.get("hold_list") == "damaged":
                if result.get("list") == model.CLAIMS_LIST:
                    raise model.DamagedClaimsError(result["error"])
                raise (
                    model.DamagedAttemptsError if attempts else model.DamagedHoldsError
                )(result["error"])
            raise QueueError(result["error"])
        return result

    # ----------------------------------------------------------------- claim

    def claim(
        self,
        *,
        machine: str,
        person: str,
        encoder_version: str,
        count: int = 1,
        package: str | None = None,
        lease_seconds: int = model.DEFAULT_LEASE_SECONDS,
        request_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Reserve the next ``count`` ready units for one owner.

        Order: package rank, then unit rank. Skipped: packages that are not
        active, units with a live lease, a candidate, an outcome, or a block.
        Also skipped: a unit with a live lease in the ledger of another
        package, a unit on the hold list, a unit that machine 1 attempted
        (the attempt list), and every unit of a package whose members
        changed since the hold list or the attempt list was published
        (refused when ``package`` names it). The result can be shorter than ``count``, or
        empty. The same ``request_id`` returns the same units while their
        leases are held. A caller that can send the claim again passes its
        own id.
        """

        return self._one(
            {
                "op": "claim",
                "machine": machine,
                "person": person,
                "encoder_version": encoder_version,
                "count": count,
                "package": package,
                "lease_seconds": lease_seconds,
                "request_id": request_id,
            }
        )["claimed"]

    def preview_claim(
        self,
        *,
        machine: str,
        person: str,
        encoder_version: str,
        count: int,
        packages: list[str],
        lease_seconds: int = model.DEFAULT_LEASE_SECONDS,
        held: list[dict[str, Any]] | None = None,
        attempted: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """The units that ``claim`` would give now, package by package. No write.

        The same selection as ``claim`` (one ``claim`` per package, in order,
        until ``count`` units) runs on one snapshot and is thrown away: the
        queue is not committed, no lease exists, and the ``lease_id`` of each
        answer is a placeholder that no other operation accepts. A dry run
        uses it, so that it never claims on the live queue. The held units
        that the claim passes over are added to ``held``, and the units that
        machine 1 attempted to ``attempted``, when given.
        """

        work = _Work(self._store.snapshot())
        work.packages()  # a closed or damaged queue refuses, as in ``apply``
        claimed: list[dict[str, Any]] = []
        for package in packages:
            want = count - len(claimed)
            if want <= 0:
                break
            answer = self._claim(
                work,
                {
                    "op": "claim",
                    "machine": machine,
                    "person": person,
                    "encoder_version": encoder_version,
                    "count": want,
                    "package": package,
                    "lease_seconds": lease_seconds,
                    "request_id": f"preview-{uuid.uuid4().hex}",
                },
            )
            claimed += [{**x, "preview": True} for x in answer["claimed"]]
            if held is not None:
                held += answer["held"]
            if attempted is not None:
                attempted += answer["attempted"]
        return claimed

    def _claim(self, work: _Work, op: dict[str, Any]) -> dict[str, Any]:
        owner = model.check_owner(op.get("machine"), op.get("person"))
        version = model.check_version(op.get("encoder_version"))
        count = _field(op, "count", int, 1)
        if not 1 <= count <= model.MAX_CLAIM_COUNT:
            raise QueueError(f"count must be 1 to {model.MAX_CLAIM_COUNT}")
        lease_seconds = model.check_lease_seconds(
            _field(op, "lease_seconds", int, model.DEFAULT_LEASE_SECONDS)
        )
        # ``apply`` gave every claim a request id before the first attempt.
        request_id = model.check_request_id(op.get("request_id"))
        only = _field(op, "package", str)
        if only is not None:
            assignee = work.package(only).get("assigned_to")
            if assignee is not None and assignee != owner["person"]:
                raise QueueError(
                    f"package {only} is assigned to {assignee}; only that person "
                    "claims its units"
                )
        policy = {p["id"]: bool(p.get("one_attempt")) for p in work.ranked()}
        packages = [
            p["id"]
            for p in work.ranked()
            if (only is None or p["id"] == only)
            and p["status"] == model.PACKAGE_ACTIVE
            and p.get("assigned_to") in (None, owner["person"])
        ]
        now = work.now
        leases = self._live_leases(work)

        def answer(
            citation: str, package: str, entry: dict[str, Any]
        ) -> dict[str, Any]:
            return {
                "citation": citation,
                "package": package,
                "target_path": model.target_path(citation),
                "lease_id": entry["lease_id"],
                "lease_expires_at": entry["lease_expires_at"],
            }

        # The same request again: the same units, nothing new. Every package
        # is read: the package of the first answer can be paused by now, or
        # the unit can be in another package since a build.
        rank = {p["id"]: p["rank"] for p in work.ranked()}
        held = [
            answer(citation, package, entry)
            for citation, (package, entry) in sorted(
                leases.items(), key=lambda item: (rank[item[1][0]], item[0])
            )
            if entry["request_id"] == request_id and entry["owner"] == owner
        ]
        if held:
            return {"claimed": held, "request_id": request_id, "repeated": True}
        holds = work.hold_index()
        attempts = work.attempt_index()
        claims = work.claim_index()
        # Live leases by the units above them, for the tree rule: a unit
        # whose ancestor or descendant has a live lease in another package
        # is not handed out (their text overlaps).
        tree = _tree_index(work)
        leased_below = _below_index(tree)
        on_hold: list[dict[str, Any]] = []
        elsewhere: list[dict[str, Any]] = []
        directly: list[dict[str, Any]] = []
        claimed: list[dict[str, Any]] = []
        for package in packages:
            if len(claimed) == count:
                break
            units = work.units(package)
            if units is None or units.get("blocked"):
                continue
            if holds.stale(package, units):
                if only is not None:
                    raise model.StaleHoldsError(_STALE_HOLDS.format(package=package))
                continue
            if attempts.stale(package, units):
                if only is not None:
                    raise model.StaleAttemptsError(
                        _STALE_ATTEMPTS.format(package=package)
                    )
                continue
            ledger = work.ledger(package)
            for unit in sorted(units["units"], key=lambda u: u["rank"]):
                if len(claimed) == count:
                    break
                citation = unit["citation"]
                previous = ledger["units"].get(citation)
                state = model.effective_state(
                    previous,
                    now,
                    encoder_version=version,
                    open_pr=unit.get("open_pr"),
                    one_attempt=policy[package],
                )
                if state != model.READY:
                    continue
                if citation in leases:
                    continue  # a live lease in the ledger of another package
                if _tree_leased(citation, package, tree, leased_below):
                    continue  # a unit above or below is leased in another package
                on = holds.holds_for(citation)
                if on:
                    if len(on_hold) < MAX_HELD_LISTED:
                        on_hold.append(
                            {
                                "citation": citation,
                                "package": package,
                                "holds": model.hold_summary(on),
                            }
                        )
                    continue  # never hand out a held unit
                tried = attempts.blocking(
                    citation, version, one_attempt=policy[package]
                )
                if tried:
                    if len(elsewhere) < MAX_HELD_LISTED:
                        elsewhere.append(
                            {
                                "citation": citation,
                                "package": package,
                                "attempts": model.attempt_summary(tried),
                            }
                        )
                    continue  # attempted on machine 1: one attempt in all
                direct = claims.blocking(citation, version, one_attempt=policy[package])
                if direct:
                    if len(directly) < MAX_HELD_LISTED:
                        directly.append(
                            {
                                "citation": citation,
                                "package": package,
                                "direct_claims": model.claim_summary(direct),
                            }
                        )
                    continue  # claimed (or attempted) by a direct encode
                try:
                    model.target_path(citation)
                except QueueError:
                    continue  # never hand out a unit with no safe target
                entry: dict[str, Any] = {
                    "state": model.RESERVED,
                    "owner": owner,
                    "lease_id": model.new_lease_id(package, uuid.uuid4().hex),
                    "request_id": request_id,
                    "claimed_at": model.format_time(now),
                    "heartbeat_at": model.format_time(now),
                    "lease_expires_at": model.format_time(
                        now + timedelta(seconds=lease_seconds)
                    ),
                    "lease_seconds": lease_seconds,
                    "encoder_version": version,
                    "attempts": (previous or {}).get("attempts", 0),
                    "updated_at": model.format_time(now),
                }
                if (previous or {}).get("refused_versions"):
                    entry["refused_versions"] = previous["refused_versions"]
                if (previous or {}).get("requeues"):
                    entry["requeues"] = previous["requeues"]
                ledger["units"][citation] = entry
                leases[citation] = (package, entry)
                tree.setdefault(citation, set()).add(package)
                for ancestor in model.citation_ancestors(citation):
                    leased_below.setdefault(ancestor, set()).add(package)
                work.touch(model.ledger_doc(package))
                claimed.append(answer(citation, package, entry))
        return {
            "claimed": claimed,
            "request_id": request_id,
            "repeated": False,
            "held": on_hold,
            "attempted": elsewhere,
            "claimed_directly": directly,
        }

    # --------------------------------------------------------- direct claims

    def claim_citation(
        self,
        citation: str,
        *,
        machine: str,
        person: str,
        encoder_version: str,
        hold_hours: int = model.DEFAULT_HOLD_HOURS,
        request_id: str | None = None,
    ) -> dict[str, Any]:
        """Reserve one named citation for an encode outside the packages.

        For a party that encodes with a direct signed run. Refused when the
        citation, a unit above it or a unit below it is held, has an attempt
        that blocks ``encoder_version``, has a direct claim (live, reported
        or expired), is claimed, decided or attempted in the queue, or is a
        member of a package assigned to another person. The claim lasts
        ``hold_hours`` (1 to 168); its owner then reports the outcome or
        releases it. A claim that expires with no report counts as an
        attempt with outcome ``unknown``. The same ``request_id`` returns
        the same claim while it is live.
        """

        return self._one(
            {
                "op": "direct_claim",
                "citation": citation,
                "machine": machine,
                "person": person,
                "encoder_version": encoder_version,
                "hold_hours": hold_hours,
                "request_id": request_id,
            }
        )

    def heartbeat_citation(
        self,
        citation: str,
        claim_id: str,
        *,
        machine: str,
        person: str,
        hold_hours: int | None = None,
    ) -> dict[str, Any]:
        """Extend a live direct claim: it ends ``hold_hours`` from now."""

        return self._one(
            {
                "op": "direct_heartbeat",
                "citation": citation,
                "claim_id": claim_id,
                "machine": machine,
                "person": person,
                "hold_hours": hold_hours,
            }
        )

    def release_citation(
        self,
        citation: str,
        claim_id: str,
        *,
        machine: str,
        person: str,
        category: str,
        sweep: bool = False,
        note: str = "",
    ) -> dict[str, Any]:
        """Free a direct claim whose encode never reached the model.

        ``category`` says why: ``not-dispatched``, ``run-stopped-before-model``
        or, with ``sweep``, ``owner-sweep-no-run``. A sweep is the queue
        owner's release of another person's expired claim after the owner
        checked that no signing run exists for it.
        """

        return self._one(
            {
                "op": "direct_release",
                "citation": citation,
                "claim_id": claim_id,
                "machine": machine,
                "person": person,
                "category": category,
                "sweep": sweep or None,
                "note": note or None,
            }
        )

    def report_citation(
        self,
        citation: str,
        claim_id: str,
        *,
        machine: str,
        person: str,
        outcome: str,
        signing_run: int | None = None,
        candidate_pr: int | None = None,
        note: str = "",
    ) -> dict[str, Any]:
        """Record the outcome of a direct claim's encode: an attempt.

        ``candidate`` and ``unknown`` block every encoder version, ``refused``
        and ``blocked`` the claim's own version, by the rule of the attempt
        list. The unit, the units above it and the units below it stay
        blocked by that rule.
        """

        return self._one(
            {
                "op": "direct_report",
                "citation": citation,
                "claim_id": claim_id,
                "machine": machine,
                "person": person,
                "outcome": outcome,
                "signing_run": signing_run,
                "candidate_pr": candidate_pr,
                "note": note or None,
            }
        )

    def claim_list(self) -> dict[str, Any] | None:
        """The stored list of direct claims (validated), or ``None``."""

        work = _Work(self._store.snapshot())
        lost = work.list_lost(model.CLAIMS_LIST)
        if lost:
            raise model.DamagedClaimsError(lost)
        return work.published_list(model.CLAIMS_LIST)

    def claim_index(self) -> model.ClaimIndex:
        """The direct claims now, for a check right before an encode starts."""

        return _Work(self._store.snapshot()).claim_index()

    def _direct_blockers(
        self,
        work: _Work,
        citation: str,
        version: str,
        owner: dict[str, str],
    ) -> list[str]:
        """Why ``citation`` cannot be claimed directly now; empty: it can.

        The same checks as :meth:`check` (its ``free``). When the citation,
        a unit above it or a unit below it is a member of a ``one_attempt``
        package, every attempt and every closed claim blocks (fail closed).
        """

        tree_members = _tree_members(work, citation)
        one_attempt = any(p.get("one_attempt") for _u, p, _r in tree_members)
        reasons = []
        held = work.hold_index().holds_for(citation)
        if held:
            reasons.append(model.hold_unblock(held))
        tried = work.attempt_index().blocking(
            citation, version, one_attempt=one_attempt
        )
        if tried:
            reasons.append(model.attempt_unblock(tried))
        direct = work.claim_index().blocking(citation, version, one_attempt=one_attempt)
        if direct:
            reasons.append(model.claim_unblock(direct))
        for row in self._central_rows(work)["units"]:
            if _relation(row["citation"], citation) is not None:
                reasons.append(
                    f"{row['citation']} is {row['state']} in package {row['package']}"
                )
        for unit, package, _relation_name in tree_members:
            assignee = package.get("assigned_to")
            if assignee not in (None, owner["person"]):
                reasons.append(
                    f"{unit} is a member of package {package['id']}, "
                    f"assigned to {assignee}"
                )
        return reasons

    @staticmethod
    def _claims_document(work: _Work) -> dict[str, Any]:
        """A copy of the claims list to change (a new one before the first)."""

        document = work.published_list(model.CLAIMS_LIST)
        return copy.deepcopy(document) if document else model.empty_claims()

    @staticmethod
    def _store_claims(work: _Work, document: dict[str, Any]) -> None:
        if not work.list_required(model.CLAIMS_LIST):
            raise QueueError(_CLAIMS_NOT_OPEN)
        work.replace_list(model.CLAIMS_LIST, document, volatile=())

    def init_claims(self, *, person: str) -> dict[str, Any]:
        """Open direct claims: write the empty list and ``direct_claims: required``.

        The queue owner's last rollout step, after every runtime and kit
        reads direct claims: code older than them refuses the whole queue
        from then on. A second run changes nothing. A lost list is never
        made again here (that would free its claims): restore it from the
        branch history.
        """

        person = model.check_person(person)

        def decide(work: _Work) -> _Decision:
            document = work.published_list(model.CLAIMS_LIST)  # damaged: refused
            required = work.list_required(model.CLAIMS_LIST)
            if document is None and required:
                raise QueueError(
                    "the list of direct claims is missing, but packages.json "
                    "says the queue has one; restore it from the branch history"
                )
            changed = False
            if document is None:
                work.replace_list(model.CLAIMS_LIST, model.empty_claims(), volatile=())
                changed = True
            if not required:
                work.packages()[model.PACKAGES_CLAIMS_FIELD] = model.LIST_REQUIRED
                work.touch(model.PACKAGES_DOC)
                changed = True
            return f"queue: {person}: open direct claims", {
                "changed": changed,
                "claims_required": True,
            }

        return self._transact(decide)

    def _direct_claim(self, work: _Work, op: dict[str, Any]) -> dict[str, Any]:
        owner = model.check_owner(op.get("machine"), op.get("person"))
        citation = model.check_citation(op.get("citation"))
        version = model.check_version(op.get("encoder_version"))
        hours = model.check_hold_hours(
            _field(op, "hold_hours", int, model.DEFAULT_HOLD_HOURS)
        )
        request_id = model.check_request_id(op.get("request_id"))
        if not work.list_required(model.CLAIMS_LIST):
            raise QueueError(_CLAIMS_NOT_OPEN)
        now = work.now
        claims = work.claim_index()
        same = claims.live_by_request(request_id, owner)
        if same is not None:
            if same["citation"] != citation:
                raise QueueError(
                    f"request {request_id} already claimed {same['citation']}"
                )
            return {**_claim_answer(same), "repeated": True}
        reasons = self._direct_blockers(work, citation, version, owner)
        if reasons:
            listed = "; ".join(reasons[:5])
            if len(reasons) > 5:
                listed += f"; and {len(reasons) - 5} more"
            raise QueueError(f"{citation} is not free: {listed}")
        seconds = hours * 3600
        entry = {
            "citation": citation,
            "claim_id": model.new_claim_id(uuid.uuid4().hex),
            "request_id": request_id,
            "owner": owner,
            "claimed_at": model.format_time(now),
            "expires_at": model.format_time(now + timedelta(seconds=seconds)),
            "hold_seconds": seconds,
            "encoder_version": version,
            "state": model.CLAIM_CLAIMED,
            "updated_at": model.format_time(now),
        }
        document = self._claims_document(work)
        document["direct_claims"].append(entry)
        self._store_claims(work, document)
        return {**_claim_answer(entry), "repeated": False}

    @staticmethod
    def _find_claim(
        document: dict[str, Any], citation: Any, claim_id: Any
    ) -> dict[str, Any]:
        model.check_citation(citation)
        if not model.is_direct_lease(claim_id):
            raise QueueError(f"invalid direct claim id: {claim_id!r:.80}")
        for entry in document["direct_claims"]:
            if entry["claim_id"] == claim_id:
                if entry["citation"] != citation:
                    raise QueueError(f"claim {claim_id} is on {entry['citation']}")
                return entry
        raise QueueError(f"claim {claim_id} on {citation} is not in the queue")

    def _direct_heartbeat(self, work: _Work, op: dict[str, Any]) -> dict[str, Any]:
        owner = model.check_owner(op.get("machine"), op.get("person"))
        document = self._claims_document(work)
        entry = self._find_claim(document, op.get("citation"), op.get("claim_id"))
        if entry["owner"] != owner:
            raise QueueError(f"claim {entry['claim_id']} has another owner")
        state = model.claim_state(entry, work.now)
        if state != model.CLAIM_LIVE:
            raise QueueError(
                f"claim {entry['claim_id']} is {state}; an expired claim counts "
                "as outcome unknown until its owner reports or releases it"
            )
        hours = _field(op, "hold_hours", int)
        seconds = (
            model.check_hold_hours(hours) * 3600
            if hours is not None
            else entry["hold_seconds"]
        )
        now = model.format_time(work.now)
        entry.update(
            heartbeat_at=now,
            hold_seconds=seconds,
            expires_at=model.format_time(work.now + timedelta(seconds=seconds)),
            updated_at=now,
        )
        self._store_claims(work, document)
        return _claim_answer(entry)

    def _close_claim(
        self, work: _Work, op: dict[str, Any], *, kind: str
    ) -> tuple[dict[str, Any], dict[str, Any], bool]:
        """The claims document, the entry, and whether this repeats a close."""

        owner = model.check_owner(op.get("machine"), op.get("person"))
        document = self._claims_document(work)
        entry = self._find_claim(document, op.get("citation"), op.get("claim_id"))
        sweep = bool(_field(op, "sweep", bool, False))
        state = model.claim_state(entry, work.now)
        if sweep:
            if kind != "release":
                raise QueueError("only a release sweeps a claim")
            if entry["owner"] == owner:
                raise QueueError("release your own claim without --sweep")
            if state not in (model.CLAIM_EXPIRED, model.CLAIM_RELEASED):
                raise QueueError(
                    f"claim {entry['claim_id']} is {state}; a sweep frees only "
                    "an expired claim"
                )
        elif entry["owner"] != owner:
            raise QueueError(f"claim {entry['claim_id']} has another owner")
        return (
            document,
            entry,
            state
            == (model.CLAIM_RELEASED if kind == "release" else model.CLAIM_REPORTED),
        )

    def _direct_release(self, work: _Work, op: dict[str, Any]) -> dict[str, Any]:
        document, entry, repeated = self._close_claim(work, op, kind="release")
        category = op.get("category")
        sweep = bool(op.get("sweep"))
        if category not in model.RELEASE_CATEGORIES:
            raise QueueError(
                "a release needs category " + "|".join(model.RELEASE_CATEGORIES)
            )
        if sweep != (category == "owner-sweep-no-run"):
            raise QueueError("category owner-sweep-no-run goes with --sweep, only")
        if repeated:
            if entry.get("category") != category:
                raise QueueError(f"claim {entry['claim_id']} was already released")
            return {**_claim_answer(entry), "repeated": True}
        if entry["state"] == model.CLAIM_REPORTED:
            raise QueueError(
                f"claim {entry['claim_id']} was reported as {entry['outcome']}; "
                "a reported attempt is not released"
            )
        now = model.format_time(work.now)
        entry.update(
            state=model.CLAIM_RELEASED,
            category=category,
            closed_at=now,
            closed_by=model.check_person(op.get("person")),
            close_kind="sweep" if sweep else "release",
            updated_at=now,
        )
        note = model.check_text(op.get("note"), "note")
        if note:
            entry["note"] = note
        self._store_claims(work, document)
        return {**_claim_answer(entry), "repeated": False}

    def _direct_report(self, work: _Work, op: dict[str, Any]) -> dict[str, Any]:
        document, entry, repeated = self._close_claim(work, op, kind="report")
        outcome = op.get("outcome")
        if outcome not in model.ATTEMPT_OUTCOMES:
            raise QueueError(
                "a report needs outcome " + "|".join(model.ATTEMPT_OUTCOMES)
            )
        numbers = {}
        for key in ("signing_run", "candidate_pr"):
            value = _field(op, key, int)
            if value is not None:
                if value < 1:
                    raise QueueError(f"{key} must be a positive number")
                numbers[key] = value
        if repeated:
            if entry.get("outcome") != outcome:
                raise QueueError(
                    f"claim {entry['claim_id']} was already reported as "
                    f"{entry['outcome']}"
                )
            return {**_claim_answer(entry), "repeated": True}
        if entry["state"] == model.CLAIM_RELEASED:
            if entry["close_kind"] != "sweep":
                raise QueueError(
                    f"claim {entry['claim_id']} was released; claim the unit again"
                )
            # The owner swept a claim whose run did exist after all: the
            # real attempt is recorded and blocks again. Both events stay.
            entry["swept_at"] = entry.pop("closed_at")
            entry["swept_by"] = entry.pop("closed_by")
            entry.pop("category")
            swept_note = entry.pop("note", None)
            if swept_note:
                entry["swept_note"] = swept_note
        now = model.format_time(work.now)
        entry.update(
            state=model.CLAIM_REPORTED,
            outcome=outcome,
            closed_at=now,
            closed_by=entry["owner"]["person"],
            close_kind="report",
            updated_at=now,
            **numbers,
        )
        note = model.check_text(op.get("note"), "note")
        if note:
            entry["note"] = note
        self._store_claims(work, document)
        return {**_claim_answer(entry), "repeated": False}

    # ---------------------------------------------------------------- leases

    @staticmethod
    def _held(
        work: _Work, citation: Any, lease_id: Any, owner: dict[str, str]
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """The ledger shard and the entry of a lease the caller still holds.

        The caller proves the lease with its id and its owner identity. An
        expired lease that nobody claimed again is still the caller's: a
        slow encode keeps its result, also when a build ran in between.
        After another claim the entry carries another lease id. The one
        exception: a build removes the expired lease of a unit that left
        the package (it landed on main, or it moved to another package);
        that result has no place in the queue and the report is refused.
        An expired lease is also gone when the unit has a live lease in the
        ledger of another package.
        """

        model.check_citation(citation)
        ledger = work.ledger(model.lease_package(lease_id))
        entry = ledger["units"].get(citation)
        if (
            entry is None
            or entry.get("lease_id") != lease_id
            or entry["state"] not in model.ACTIVE_LEASE_STATES
        ):
            raise QueueError(
                f"lease {lease_id} on {citation} is gone: the lease expired and "
                "the unit was claimed again, or it was released. Stop this unit."
            )
        if entry["owner"] != owner:
            raise QueueError(f"lease {lease_id} on {citation} has another owner")
        if not model.lease_is_live(entry, work.now) and (
            citation in EncodeQueue._live_leases(work)
        ):
            # The unit moved to another package and was claimed there.
            raise QueueError(
                f"lease {lease_id} on {citation} is gone: the lease expired and "
                "the unit was claimed again in another package. Stop this unit."
            )
        return ledger, entry

    def heartbeat(
        self,
        leases: dict[str, str],
        *,
        machine: str,
        person: str,
        encoding: bool = False,
    ) -> dict[str, dict[str, Any]]:
        """Extend leases. ``leases`` maps citation to lease id.

        The answer has one result per lease. A valid lease is extended also
        when another lease of the call is lost:
        ``{"ok": true, "lease_expires_at": ..., "superseded": false}`` or
        ``{"ok": false, "error": ...}``. ``superseded`` means the unit left
        the queue (for example it landed on main) or moved to another
        package: stop it and release it. A superseded lease is never
        extended; it runs to the end it has.
        With ``encoding`` the units move from reserved to encoding.
        A ``reserved`` unit that is on the hold list is blocked instead
        (:data:`model.HOLD_CATEGORY`, no attempt) and its lease ends:
        ``{"ok": false, "held": true, ...}``. A ``reserved`` unit that
        machine 1 attempted (the attempt list) is not started either: its
        lease ends with no attempt, ``{"ok": false, "attempted": true, ...}``.
        """

        return self._one(
            {
                "op": "heartbeat",
                "machine": machine,
                "person": person,
                "leases": leases,
                "encoding": encoding,
            }
        )["leases"]

    def _heartbeat(self, work: _Work, op: dict[str, Any]) -> dict[str, Any]:
        owner = model.check_owner(op.get("machine"), op.get("person"))
        leases = _field(op, "leases", dict)
        if not leases:
            raise QueueError("heartbeat needs one lease or more")
        encoding = bool(_field(op, "encoding", bool, False))
        now = work.now
        results: dict[str, dict[str, Any]] = {}
        for citation, lease_id in sorted(leases.items()):
            try:
                ledger, entry = self._held(work, citation, lease_id, owner)
            except QueueError as error:
                results[str(citation)] = {"ok": False, "error": str(error)}
                continue
            if entry["state"] == model.RESERVED:
                # A unit that was held after its claim never starts: the
                # hold blocks it and frees the lease, with no attempt. An
                # ``encoding`` unit already started; its result is reported.
                on = work.hold_index().holds_for(citation)
                if on:
                    ledger["units"][citation] = _hold_blocked(entry, on, now, citation)
                    work.touch(model.ledger_doc(ledger["package"]))
                    results[citation] = {
                        "ok": False,
                        "held": True,
                        "error": f"{citation} is on the hold list: "
                        f"{model.hold_unblock(on, citation)}. Stop this unit.",
                    }
                    continue
                # A unit that machine 1 attempted since its claim never
                # starts here either: the lease ends with no attempt, and
                # the attempt list keeps the unit from every later claim.
                package = work.package(ledger["package"])
                tried = work.attempt_index().blocking(
                    citation,
                    entry.get("encoder_version"),
                    one_attempt=bool(package.get("one_attempt")),
                )
                if tried:
                    ledger["units"][citation] = self._closed(entry, lease_id, now)
                    work.touch(model.ledger_doc(ledger["package"]))
                    results[citation] = {
                        "ok": False,
                        "attempted": True,
                        "error": f"{citation}: {model.attempt_unblock(tried)}. "
                        "Stop this unit.",
                    }
                    continue
                # The same for a direct claim on the unit, above or below
                # it (made after this lease expired once).
                direct = work.claim_index().blocking(
                    citation,
                    entry.get("encoder_version"),
                    one_attempt=bool(package.get("one_attempt")),
                )
                if direct:
                    ledger["units"][citation] = self._closed(entry, lease_id, now)
                    work.touch(model.ledger_doc(ledger["package"]))
                    results[citation] = {
                        "ok": False,
                        "attempted": True,
                        "direct": True,
                        "error": f"{citation}: {model.claim_unblock(direct)}. "
                        "Stop this unit.",
                    }
                    continue
            seconds = entry["lease_seconds"]
            remaining = (
                model.parse_time(entry["lease_expires_at"]) - now
            ).total_seconds()
            flip = encoding and entry["state"] != model.ENCODING
            # A superseded lease is never extended: its owner must stop, and
            # a worker that does not stop cannot hold the unit for ever.
            # A lease with more than half its time left is not rewritten.
            if not entry.get("superseded") and (flip or remaining < seconds / 2):
                if flip:
                    entry["state"] = model.ENCODING
                entry["heartbeat_at"] = model.format_time(now)
                entry["lease_expires_at"] = model.format_time(
                    now + timedelta(seconds=seconds)
                )
                entry["updated_at"] = model.format_time(now)
                work.touch(model.ledger_doc(ledger["package"]))
            results[citation] = {
                "ok": True,
                "lease_expires_at": entry["lease_expires_at"],
                "superseded": bool(entry.get("superseded")),
            }
        return {"leases": results}

    @staticmethod
    def _requeue(
        work: _Work,
        package: str,
        ledger: dict[str, Any],
        citation: str,
        entry: dict[str, Any],
        current: str,
        op: dict[str, Any],
    ) -> dict[str, Any]:
        person = model.check_person(op.get("person"))
        reason = model.check_text(op.get("reason"), "reason", required=True)
        override = op.get("override_one_attempt") is True
        policy = work.package(package)
        if policy.get("assigned_to") == person:
            raise QueueError(
                f"{person} is the assignee of {package}; the assignee never "
                "requeues its own units (ask the queue owner)"
            )
        free = (
            entry.get("state") is None
            or (entry.get("state") == model.READY and entry["attempts"] == 0)
            or (
                entry.get("state") == model.BLOCKED
                and entry.get("category")
                in ("limit-before-verdict", model.HOLD_CATEGORY)
            )
        )
        if policy.get("one_attempt") and not free and not override:
            raise QueueError(
                f"{citation} got a gate verdict ({current}, category "
                f"{entry.get('category')}); a requeue in the one-attempt package "
                f"{package} needs --override-one-attempt"
            )
        audit = {
            "by": person,
            "at": model.format_time(work.now),
            "reason": reason,
            "override": bool(override and not free),
            "from_state": current,
        }
        if entry.get("category"):
            audit["from_category"] = entry["category"]
        ledger["units"][citation] = {
            "state": model.READY,
            "attempts": 0,
            "updated_at": model.format_time(work.now),
            "reported_by": person,
            "requeues": [*entry.get("requeues", []), audit],
        }
        return {"citation": citation, "state": model.READY, "requeue": audit}

    @staticmethod
    def _closed(entry: dict[str, Any], lease_id: str, now: datetime) -> dict[str, Any]:
        """What stays of a lease entry after the lease ended."""

        closed: dict[str, Any] = {
            "state": model.READY,
            "attempts": entry["attempts"],
            "closed_lease_id": lease_id,
            # The owner stays, so a repeated release is answered only to it.
            "owner": entry["owner"],
            "updated_at": model.format_time(now),
        }
        if entry.get("refused_versions"):
            closed["refused_versions"] = entry["refused_versions"]
        if entry.get("requeues"):
            closed["requeues"] = entry["requeues"]
        return closed

    @staticmethod
    def _check_closed_owner(
        entry: dict[str, Any], citation: str, lease_id: str, owner: dict[str, str]
    ) -> None:
        """A closed lease answers a repeated request of its owner only.

        An entry with no recorded owner answers nobody.
        """

        if entry.get("owner") != owner:
            raise QueueError(f"lease {lease_id} on {citation} has another owner")

    def release(
        self, citation: str, lease_id: str, *, machine: str, person: str
    ) -> dict[str, Any]:
        """Give a reserved or encoding unit back. It is ready at once."""

        return self._one(
            {
                "op": "release",
                "machine": machine,
                "person": person,
                "citation": citation,
                "lease_id": lease_id,
            }
        )

    def _release(self, work: _Work, op: dict[str, Any]) -> dict[str, Any]:
        owner = model.check_owner(op.get("machine"), op.get("person"))
        citation, lease_id = op.get("citation"), op.get("lease_id")
        model.check_citation(citation)
        package = model.lease_package(lease_id)
        answer = {"citation": citation, "state": model.READY}
        previous = work.ledger(package)["units"].get(citation)
        if (
            previous is not None
            and previous.get("closed_lease_id") == lease_id
            and previous["state"] == model.READY
        ):
            self._check_closed_owner(previous, citation, lease_id, owner)
            return {**answer, "repeated": True}
        ledger, entry = self._held(work, citation, lease_id, owner)
        if entry.get("superseded"):
            del ledger["units"][citation]
        else:
            ledger["units"][citation] = self._closed(entry, lease_id, work.now)
        work.touch(model.ledger_doc(package))
        return {**answer, "repeated": False}

    # ---------------------------------------------------------------- report

    def report(
        self,
        citation: str,
        state: str,
        *,
        lease_id: str | None = None,
        machine: str | None = None,
        person: str | None = None,
        category: str | None = None,
        unblock: str | None = None,
        candidate_pr: int | None = None,
        signing_run: int | None = None,
        train_pr: int | None = None,
        note: str = "",
        reason: str | None = None,
        override_one_attempt: bool = False,
    ) -> dict[str, Any]:
        """Record the outcome of an encode, or a later landing step.

        A worker that holds the lease passes ``lease_id`` with its machine
        and person, and reports ``candidate``, ``refused`` (with a category)
        or ``blocked`` (with what unblocks it). Landing steps (``signing``,
        ``in_train``, ``landed``, back to ``candidate``) and ``ready``
        (requeue, unblock) have no lease; they pass ``person``.

        A requeue (``ready`` with no lease) needs a ``reason``, which stays
        in the ledger entry (``requeues``). The assignee of the package
        never requeues its own units. In a one-attempt package a unit that
        got a gate verdict (anything but ``limit-before-verdict``) is
        requeued only with ``override_one_attempt``, recorded as an override.
        """

        return self._one(
            {
                "op": "report",
                "citation": citation,
                "state": state,
                "lease_id": lease_id,
                "machine": machine,
                "person": person,
                "category": category,
                "unblock": unblock,
                "candidate_pr": candidate_pr,
                "signing_run": signing_run,
                "train_pr": train_pr,
                "note": note or None,
                "reason": reason,
                "override_one_attempt": override_one_attempt or None,
            }
        )

    def _report(self, work: _Work, op: dict[str, Any]) -> dict[str, Any]:
        citation = model.check_citation(op.get("citation"))
        state = op.get("state")
        if state not in model.STATES or state in model.ACTIVE_LEASE_STATES:
            raise QueueError(f"report cannot set state {state!r}")
        lease_id = op.get("lease_id")
        category = op.get("category")
        if state == model.REFUSED or category is not None:
            model.check_category(category)
        unblock = model.check_text(
            op.get("unblock"), "unblock", required=state == model.BLOCKED
        )
        note = model.check_text(op.get("note"), "note")
        numbers = {}
        for key in ("candidate_pr", "signing_run", "train_pr"):
            value = _field(op, key, int)
            if value is not None:
                if value < 1:
                    raise QueueError(f"{key} must be a positive number")
                numbers[key] = value
        now = work.now
        if lease_id is not None:
            owner = model.check_owner(op.get("machine"), op.get("person"))
            package = model.lease_package(lease_id)
            ledger = work.ledger(package)
            previous = ledger["units"].get(citation)
            if previous is not None and previous.get("closed_lease_id") == lease_id:
                self._check_closed_owner(previous, citation, lease_id, owner)
                if previous["state"] == state:
                    # The same report again: the same answer, no write.
                    return {"citation": citation, **previous, "repeated": True}
                raise QueueError(
                    f"lease {lease_id} on {citation} was already closed "
                    f"as {previous['state']}"
                )
            ledger, entry = self._held(work, citation, lease_id, owner)
            if entry.get("superseded"):
                del ledger["units"][citation]
                work.touch(model.ledger_doc(package))
                return {
                    "citation": citation,
                    "state": "superseded",
                    "note": "the unit left the queue during the lease; "
                    "the result is not recorded",
                }
            current = entry["state"]
            open_pr = None
        else:
            person = model.check_person(op.get("person"))
            package, unit = self._find_unit(work, citation)
            ledger = work.ledger(package)
            entry = ledger["units"].get(citation)
            open_pr = unit.get("open_pr")
            current = model.effective_state(
                entry,
                now,
                open_pr=open_pr,
                one_attempt=bool(work.package(package).get("one_attempt")),
            )
            if current in model.ACTIVE_LEASE_STATES:
                raise QueueError(
                    f"{citation} is {current} under a live lease; "
                    "only the lease holder reports on it"
                )
            elsewhere = self._live_leases(work).get(citation)
            if elsewhere is not None:
                raise QueueError(
                    f"{citation} is under a live lease in package "
                    f"{elsewhere[0]}; only the lease holder reports on it"
                )
            if entry is None:
                entry = {"attempts": 0}
        if category == model.HOLD_CATEGORY:
            # Only the queue itself writes this category: a publish, or the
            # kit's check right before an encode starts. A hold block frees
            # itself when the hold goes, so no other report may claim one.
            holds = work.hold_index().holds_for(citation)
            if not (
                state == model.BLOCKED
                and lease_id is not None
                and current == model.RESERVED
                and holds
            ):
                raise QueueError(
                    f"category {model.HOLD_CATEGORY} is only for the lease "
                    f"holder of a reserved unit that is on the hold list now; "
                    f"{citation} is {current}"
                    + ("" if holds else " and not on the hold list")
                )
            model.check_transition(current, state)
            work.touch(model.ledger_doc(package))
            ledger["units"][citation] = _hold_blocked(entry, holds, now, citation)
            return {"citation": citation, **ledger["units"][citation]}
        model.check_transition(current, state)
        work.touch(model.ledger_doc(package))
        if state == model.READY and lease_id is None:
            # Requeue or unblock by a person: the unit starts again, with an
            # audit record.
            return self._requeue(work, package, ledger, citation, entry, current, op)
        if state == model.READY:
            ledger["units"][citation] = self._closed(entry, lease_id, now)
            return {"citation": citation, "state": model.READY}
        updated: dict[str, Any] = {
            "state": state,
            "attempts": entry["attempts"],
            "updated_at": model.format_time(now),
        }
        for key in (
            "owner",
            "encoder_version",
            "refused_versions",
            "candidate_pr",
            "signing_run",
            "train_pr",
            "requeues",
        ):
            if entry.get(key) is not None:
                updated[key] = entry[key]
        if lease_id is not None:
            updated["closed_lease_id"] = lease_id
        else:
            updated["reported_by"] = person
            if entry.get("closed_lease_id"):
                updated["closed_lease_id"] = entry["closed_lease_id"]
        if state == model.REFUSED:
            updated["attempts"] += 1
            updated["category"] = category
            version = entry.get("encoder_version")
            versions = list(entry.get("refused_versions", []))
            if version and version not in versions:
                versions.append(version)
            if versions:
                updated["refused_versions"] = versions
        if state == model.BLOCKED:
            updated["unblock"] = unblock
            if category:
                updated["category"] = category
        updated.update(numbers)
        if note:
            updated["note"] = note
        ledger["units"][citation] = updated
        return {"citation": citation, **updated}

    # ---------------------------------------------------------------- status

    def status(self, *, encoder_version: str | None = None) -> dict[str, Any]:
        """The whole queue at this moment, for people and for the ops page."""

        if encoder_version is not None:
            model.check_version(encoder_version)
        work = _Work(self._store.snapshot())
        now = work.now
        rows = []
        active = []
        leases = self._live_leases(work)
        damaged = None
        try:
            holds = work.hold_index()
        except QueueError as error:
            # A damaged list stops every claim; status still answers.
            damaged = str(error)
            holds = model.HoldIndex(None)
        attempts_damaged = None
        try:
            attempts = work.attempt_index()
        except QueueError as error:
            attempts_damaged = str(error)
            attempts = model.AttemptIndex(None)
        claims_damaged = None
        try:
            claims = work.claim_index()
        except QueueError as error:
            claims_damaged = str(error)
            claims = model.ClaimIndex(None, now)
        for package in work.ranked():
            units = work.units(package["id"])
            ledger = work.ledger(package["id"])["units"]
            counts = dict.fromkeys(model.STATES, 0)
            unit_rows = []
            holds_stale = damaged is not None or holds.stale(package["id"], units)
            attempts_stale = attempts_damaged is not None or attempts.stale(
                package["id"], units
            )
            stale = holds_stale or attempts_stale or claims_damaged is not None
            if damaged is not None:
                stale_text = _DAMAGED_HOLDS
            elif holds_stale:
                stale_text = _STALE_HOLDS.format(package=package["id"])
            elif attempts_damaged is not None:
                stale_text = _DAMAGED_ATTEMPTS
            elif attempts_stale:
                stale_text = _STALE_ATTEMPTS.format(package=package["id"])
            else:
                stale_text = _DAMAGED_CLAIMS
            package_open = (
                package["status"] == model.PACKAGE_ACTIVE
                and not (units or {}).get("blocked")
                and not stale
            )
            members = set()
            one_attempt = bool(package.get("one_attempt"))
            by_tree = 0
            for unit in sorted((units or {}).get("units", []), key=lambda u: u["rank"]):
                members.add(unit["citation"])
                entry = ledger.get(unit["citation"])
                state = model.effective_state(
                    entry,
                    now,
                    encoder_version=encoder_version,
                    open_pr=unit.get("open_pr"),
                    one_attempt=one_attempt,
                )
                moved = leases.get(unit["citation"])
                if (
                    state == model.READY
                    and moved is not None
                    and moved[0] != package["id"]
                ):
                    # The unit moved here while its lease is live in the
                    # ledger of another package. It is not ready: the row
                    # shows the lease. ``active`` has it once, from the
                    # ledger that holds it.
                    lease = moved[1]
                    counts[lease["state"]] += 1
                    unit_rows.append(
                        {
                            "citation": unit["citation"],
                            "state": lease["state"],
                            "owner": lease["owner"],
                            "claimed_at": lease["claimed_at"],
                            "heartbeat_at": lease["heartbeat_at"],
                            "lease_expires_at": lease["lease_expires_at"],
                            "lease_package": moved[0],
                        }
                    )
                    continue
                on = holds.holds_for(unit["citation"])
                held_text = ""
                if state == model.READY and on:
                    # Never claimed while held: shown as blocked by the hold.
                    state = model.BLOCKED
                    entry = None
                    held_text = model.hold_unblock(on, unit["citation"])
                tried = attempts.blocking(
                    unit["citation"], encoder_version, one_attempt=one_attempt
                )
                if state == model.READY and tried:
                    # Attempted on machine 1: never claimed here.
                    state = model.BLOCKED
                    entry = None
                    held_text = model.attempt_unblock(tried)
                    by_tree += model.attempt_by_tree(tried)
                direct = claims.blocking(
                    unit["citation"], encoder_version, one_attempt=one_attempt
                )
                if state == model.READY and direct:
                    # Claimed or attempted by a direct encode: never claimed.
                    state = model.BLOCKED
                    entry = None
                    held_text = model.claim_unblock(direct)
                if state == model.READY and not package_open:
                    state = model.BLOCKED
                    entry = None
                counts[state] += 1
                row = {"citation": unit["citation"], "state": state}
                if on:
                    row["holds"] = model.hold_summary(on)
                if tried:
                    row["machine_attempts"] = model.attempt_summary(tried)
                if direct:
                    row["direct_claims"] = model.claim_summary(direct)
                if state in model.ACTIVE_LEASE_STATES and entry:
                    row.update(
                        owner=entry["owner"],
                        claimed_at=entry["claimed_at"],
                        heartbeat_at=entry["heartbeat_at"],
                        lease_expires_at=entry["lease_expires_at"],
                    )
                    active.append({"package": package["id"], **row})
                elif state == model.REFUSED and entry:
                    row.update(
                        category=entry.get("category"),
                        refused_versions=entry.get("refused_versions", []),
                    )
                elif state == model.BLOCKED:
                    row["unblock"] = (
                        held_text
                        or model.blocked_reason(entry, one_attempt=one_attempt)
                        or package.get("unblock")
                        or (units or {}).get("blocked")
                        or (stale_text if stale else "")
                        or f"package is {package['status']}"
                    )
                elif entry:
                    for key in ("candidate_pr", "signing_run", "train_pr"):
                        if entry.get(key) is not None:
                            row[key] = entry[key]
                if state == model.CANDIDATE and unit.get("open_pr"):
                    row.setdefault("candidate_pr", unit["open_pr"])
                unit_rows.append(row)
            for citation, entry in sorted(ledger.items()):
                # A lease on a unit that left the membership (superseded).
                if (
                    citation not in members
                    and entry["state"] in model.ACTIVE_LEASE_STATES
                    and model.lease_is_live(entry, now)
                ):
                    active.append(
                        {
                            "package": package["id"],
                            "citation": citation,
                            "state": entry["state"],
                            "owner": entry["owner"],
                            "claimed_at": entry["claimed_at"],
                            "heartbeat_at": entry["heartbeat_at"],
                            "lease_expires_at": entry["lease_expires_at"],
                            "superseded": True,
                        }
                    )
            rows.append(
                {
                    "id": package["id"],
                    "rank": package["rank"],
                    "program": package["program"],
                    "jurisdiction": package["jurisdiction"],
                    "status": package["status"],
                    "assigned_to": package.get("assigned_to"),
                    "one_attempt": one_attempt,
                    "unblock": package.get("unblock")
                    or (units or {}).get("blocked")
                    or (stale_text if stale else ""),
                    "holds_stale": holds_stale,
                    "attempts_stale": attempts_stale,
                    "held_by_tree": by_tree,
                    "built": units is not None,
                    "built_at": (units or {}).get("built_at"),
                    "inputs": (units or {}).get("inputs"),
                    "landed_on_main": (units or {}).get("on_main", 0),
                    "counts": counts,
                    "units": unit_rows,
                }
            )
        return {
            "schema": "axiom-encode/central-queue/status/v1",
            "revision": work.snapshot.revision,
            "at": model.format_time(now),
            "active": active,
            "packages": rows,
            "holds": (
                {"damaged": damaged}
                if damaged is not None
                else {
                    "published_at": holds.document["published_at"],
                    "published_by": holds.document["published_by"],
                    "count": len(holds.document["holds"]),
                    "sources": holds.document["sources"],
                }
                if holds.published
                else None
            ),
            "attempts": (
                {"damaged": attempts_damaged}
                if attempts_damaged is not None
                else {
                    "published_at": attempts.document["published_at"],
                    "published_by": attempts.document["published_by"],
                    "count": len(attempts.document["attempts"]),
                    "sources": len(attempts.document["sources"]),
                    "held_by_tree": sum(r["held_by_tree"] for r in rows),
                }
                if attempts.published
                else None
            ),
            "direct_claims": (
                {"damaged": claims_damaged}
                if claims_damaged is not None
                else {
                    "count": len(claims.document["direct_claims"]),
                    "open": model.claim_summary(
                        [
                            {**c, "effective": model.claim_state(c, now)}
                            for c in claims.document["direct_claims"]
                            if model.claim_state(c, now)
                            in (model.CLAIM_LIVE, model.CLAIM_EXPIRED)
                        ]
                    ),
                }
                if claims.published
                else None
            ),
        }
