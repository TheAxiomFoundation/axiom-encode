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

from axiom_encode.encode_queue import model
from axiom_encode.encode_queue.model import QueueError
from axiom_encode.encode_queue.store import (
    Document,
    QueueStore,
    RevisionConflict,
    Snapshot,
)

MAX_COMMIT_ATTEMPTS = 20
MAX_BATCH_OPERATIONS = 200

_Decision = tuple[str, Any]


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

    def touch(self, path: str) -> None:
        self.dirty.add(path)

    def changes(self) -> dict[str, Document | None]:
        return {path: self.docs[path] for path in sorted(self.dirty)}


def _field(op: dict[str, Any], key: str, kind: type, default: Any = None) -> Any:
    value = op.get(key, default)
    if value is None:
        return None
    if isinstance(value, bool) and kind is not bool:
        raise QueueError(f"operation field {key} has the wrong type")
    if not isinstance(value, kind):
        raise QueueError(f"operation field {key} has the wrong type")
    return value


_OP_FIELDS = {
    "claim": {
        "machine", "person", "encoder_version", "count", "package",
        "lease_seconds", "request_id",
    },
    "heartbeat": {"machine", "person", "leases", "encoding"},
    "release": {"machine", "person", "citation", "lease_id"},
    "report": {
        "machine", "person", "citation", "state", "lease_id", "category",
        "unblock", "candidate_pr", "signing_run", "train_pr", "note",
        "reason", "override_one_attempt",
    },
}  # fmt: skip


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
            try:
                self._store.commit(work.snapshot.revision, changes, message)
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

    # ------------------------------------------------------ worker operations

    def apply(self, operations: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Run worker operations in order and write them in one commit.

        Each operation is a mapping with ``op`` = ``claim``, ``heartbeat``,
        ``report`` or ``release`` and the fields of that operation. The
        result has one mapping per operation: ``{"ok": true, ...}`` or
        ``{"ok": false, "error": "..."}``. A refused operation changes
        nothing and does not stop the others.
        """

        if not isinstance(operations, list) or not operations:
            raise QueueError("apply needs a list of operations")
        if len(operations) > MAX_BATCH_OPERATIONS:
            raise QueueError(f"apply takes at most {MAX_BATCH_OPERATIONS} operations")
        handlers = {
            "claim": self._claim,
            "heartbeat": self._heartbeat,
            "release": self._release,
            "report": self._report,
        }
        # A claim with no request id gets one here, once. ``decide`` runs
        # again after a write with no answer; with a new id per attempt it
        # would not find the lease of a write that landed late, and the
        # owner would hold two sets of units.
        operations = [
            {**op, "request_id": uuid.uuid4().hex}
            if isinstance(op, dict)
            and op.get("op") == "claim"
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
                    if not isinstance(op, dict) or op.get("op") not in handlers:
                        raise QueueError("operation needs op = " + "|".join(handlers))
                    unknown = sorted(set(op) - _OP_FIELDS[op["op"]] - {"op"})
                    if unknown:
                        raise QueueError(f"operation has unknown fields {unknown}")
                    results.append({"ok": True, **handlers[op["op"]](work, op)})
                    counts[op["op"]] = counts.get(op["op"], 0) + 1
                except QueueError as error:
                    work.rollback(saved)
                    results.append({"ok": False, "error": str(error)})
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
        result = self.apply([{k: v for k, v in op.items() if v is not None}])[0]
        if not result["ok"]:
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
        package. The result can be shorter than ``count``, or empty. The
        same ``request_id`` returns the same units while their leases are
        held. A caller that can send the claim again passes its own id.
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
    ) -> list[dict[str, Any]]:
        """The units that ``claim`` would give now, package by package. No write.

        The same selection as ``claim`` (one ``claim`` per package, in order,
        until ``count`` units) runs on one snapshot and is thrown away: the
        queue is not committed, no lease exists, and the ``lease_id`` of each
        answer is a placeholder that no other operation accepts. A dry run
        uses it, so that it never claims on the live queue.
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
        claimed: list[dict[str, Any]] = []
        for package in packages:
            if len(claimed) == count:
                break
            units = work.units(package)
            if units is None or units.get("blocked"):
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
                work.touch(model.ledger_doc(package))
                claimed.append(answer(citation, package, entry))
        return {"claimed": claimed, "request_id": request_id, "repeated": False}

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
                and entry.get("category") == "limit-before-verdict"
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
        for package in work.ranked():
            units = work.units(package["id"])
            ledger = work.ledger(package["id"])["units"]
            counts = dict.fromkeys(model.STATES, 0)
            unit_rows = []
            package_open = package["status"] == model.PACKAGE_ACTIVE and not (
                units or {}
            ).get("blocked")
            members = set()
            one_attempt = bool(package.get("one_attempt"))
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
                if state == model.READY and not package_open:
                    state = model.BLOCKED
                    entry = None
                counts[state] += 1
                row = {"citation": unit["citation"], "state": state}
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
                        model.blocked_reason(entry, one_attempt=one_attempt)
                        or package.get("unblock")
                        or (units or {}).get("blocked")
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
                    or "",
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
        }
