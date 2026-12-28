"""Contributor encode kit: the attempt list of machine 1.

A unit that machine 1 (the owner's local chain) attempted is never encoded
again by a contributor: not at the claim, and not when machine 1 publishes
its attempt between the claim and the encode. The known-bad tests write
``lists/attempts.json`` by hand and use only code that main already has.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import pytest

from axiom_encode.encode_queue import kit, model
from axiom_encode.encode_queue.service import EncodeQueue
from axiom_encode.encode_queue.store import LocalFileStore
from tests import test_contributor_kit as base
from tests.environment_assertions import hides_environment

# The fixtures and helpers of the kit tests.
_floor_at_test_version = base._floor_at_test_version
no_network = base.no_network
clock = base.clock
queue = base.queue
cite, claim, state_of, make_cfg = base.cite, base.claim, base.state_of, base.make_cfg
FakeRunner, ledger_entry, seeded = base.FakeRunner, base.ledger_entry, base.seeded
HELPER, VERSION, START = base.HELPER, base.VERSION, base.START
STAMP = START.strftime("%Y-%m-%dT%H:%M:%SZ")


def attempts_by_hand(
    store_root: Path,
    clock,
    entries: list[tuple[str, str]],
    *,
    version: str = VERSION,
    document: dict | None = None,
) -> None:
    """Write machine 1's attempt list straight into the store.

    ``entries`` are (citation, outcome). No queue code runs, so no lease is
    touched: only the kit's checks stand between the attempt and the encode.
    """

    store = LocalFileStore(store_root, clock=clock)
    snapshot = store.snapshot()
    checked = {}
    for path in snapshot.paths():
        if path.startswith("units/"):
            units = snapshot.read(path)
            members = sorted(u["citation"] for u in units["units"])
            checked[units["package"]] = hashlib.sha256(
                "\n".join(members).encode()
            ).hexdigest()
    document = document or {
        "schema": "axiom-encode/central-queue/attempts/v1",
        "published_at": STAMP,
        "published_by": "owner",
        "sources": {"machine-1": {"kind": "local-runner"}},
        "checked": checked,
        "attempts": [
            {
                "citation": citation,
                "encoder_version": version,
                "outcome": outcome,
                "at": STAMP,
                "sources": ["machine-1"],
            }
            for citation, outcome in entries
        ],
    }
    store.commit(snapshot.revision, {"lists/attempts.json": document}, "attempts")


def only_of(runner: FakeRunner) -> list[str]:
    argv = runner.calls[0].argv
    return argv[argv.index("--only") + 1].split(",")


def test_a_unit_attempted_on_machine_1_is_not_claimed_by_the_kit(
    queue: EncodeQueue, tmp_path: Path, clock
) -> None:
    pa = [cite("pa", n) for n in range(1, 6)]
    attempts_by_hand(tmp_path / "store", clock, [(pa[0], "refused")])
    runner = FakeRunner({})
    kit.Kit(
        make_cfg(tmp_path),
        queue,
        runner=runner,
        stamp="20261224T130000Z",
        out=lambda _: None,
    ).run(max_batches=1)
    assert pa[0] not in only_of(runner)
    assert only_of(runner) == pa[1:]
    assert state_of(queue, pa[0])["state"] == "blocked"


def test_an_attempt_published_after_the_claim_frees_the_lease_with_no_attempt(
    queue: EncodeQueue, tmp_path: Path, clock
) -> None:
    """Known-bad case: machine 1 publishes an attempt between claim and encode.

    The screen runs after the claim, so its pull request listing is the
    moment the attempt lands. Before this change the unit went to the
    runner: a second encode of a unit that machine 1 already attempted.
    """

    pa = [cite("pa", n) for n in range(1, 5)]

    def attempt_after_claim() -> dict:
        entry = ledger_entry(tmp_path, clock, "income_tax-us-pa", pa[0])
        assert entry["state"] == "reserved"
        attempts_by_hand(tmp_path / "store", clock, [(pa[0], "candidate")])
        return {}

    runner = FakeRunner({})
    lines: list[str] = []
    record = kit.Kit(
        make_cfg(tmp_path),
        queue,
        runner=runner,
        stamp="20261224T130001Z",
        out=lines.append,
        open_prs=attempt_after_claim,
    ).run(max_batches=1)
    assert pa[0] not in only_of(runner)
    assert only_of(runner) == pa[1:]
    # The lease is free and no central attempt was spent.
    entry = ledger_entry(tmp_path, clock, "income_tax-us-pa", pa[0])
    assert (entry["state"], entry["attempts"]) == ("ready", 0)
    [batch] = record["batches"]
    assert [x["citation"] for x in batch["attempted"]] == [pa[0]]
    assert batch["outcomes"]["attempted"] == 1
    assert any(
        "attempted on machine 1, not encoded" in line and pa[0] in line
        for line in lines
    )
    # The status says why, and no machine claims the unit again.
    row = state_of(queue, pa[0])
    assert row["state"] == "blocked"
    assert f"attempted on machine 1 at {VERSION}" in row["unblock"]
    other = {"machine": "contrib-2", "person": "helper"}
    assert pa[0] not in {u["citation"] for u in claim(queue, other, count=40)}


def test_the_queue_refuses_to_start_an_attempted_unit_without_the_kit_check(
    queue: EncodeQueue,
    tmp_path: Path,
    clock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The heartbeat that marks the units ``encoding`` is the second guard."""

    pa = [cite("pa", n) for n in range(1, 5)]
    monkeypatch.setattr(kit.Kit, "recheck_attempts", lambda self, leases: (leases, []))

    def attempt_after_claim() -> dict:
        attempts_by_hand(tmp_path / "store", clock, [(pa[2], "unknown")])
        return {}

    runner = FakeRunner({})
    record = kit.Kit(
        make_cfg(tmp_path),
        queue,
        runner=runner,
        stamp="20261224T130002Z",
        out=lambda _: None,
        open_prs=attempt_after_claim,
    ).run(max_batches=1)
    assert pa[2] not in only_of(runner)
    assert record["batches"][0]["outcomes"]["attempted"] == 1
    entry = ledger_entry(tmp_path, clock, "income_tax-us-pa", pa[2])
    assert (entry["state"], entry["attempts"]) == ("ready", 0)
    assert state_of(queue, pa[2])["state"] == "blocked"


def test_an_attempt_list_that_cannot_be_read_releases_the_batch(
    queue: EncodeQueue, tmp_path: Path, clock
) -> None:
    def damage_after_claim() -> dict:
        attempts_by_hand(tmp_path / "store", clock, [], document={"schema": "x"})
        return {}

    runner = FakeRunner({})
    record = kit.Kit(
        make_cfg(tmp_path),
        queue,
        runner=runner,
        stamp="20261224T130003Z",
        out=lambda _: None,
        open_prs=damage_after_claim,
    ).run(max_batches=3)
    assert runner.calls == []
    [batch] = record["batches"]
    assert "attempt list of machine 1 cannot be read" in batch["stop"][0]
    entry = ledger_entry(tmp_path, clock, "income_tax-us-pa", cite("pa", 1))
    assert (entry["state"], entry["attempts"]) == ("ready", 0)


def test_a_dry_run_names_an_attempted_unit_and_writes_nothing(
    queue: EncodeQueue, tmp_path: Path, clock
) -> None:
    attempts_by_hand(tmp_path / "store", clock, [(cite("pa", 1), "refused")])
    store = LocalFileStore(tmp_path / "store", clock=clock)
    before = store.snapshot().revision
    runner = FakeRunner({})
    lines: list[str] = []
    record = kit.Kit(
        make_cfg(tmp_path),
        queue,
        runner=runner,
        stamp="20261224T130004Z",
        out=lines.append,
    ).run(dry_run=True)
    assert store.snapshot().revision == before
    assert only_of(runner) == [cite("pa", n) for n in range(2, 6)]
    [batch] = record["batches"]
    assert [x["citation"] for x in batch["attempted"]] == [cite("pa", 1)]
    assert any("attempted on machine 1, not previewed" in line for line in lines)


def test_the_kit_refuses_a_package_whose_attempts_were_not_republished(
    queue: EncodeQueue, tmp_path: Path
) -> None:
    queue.publish_attempts({}, [], person="owner", clear=True)
    seeded(queue, "income_tax-us-pa", [cite("pa", n) for n in range(1, 8)])
    with pytest.raises(kit.KitError, match="queue attempts publish"):
        kit.Kit(make_cfg(tmp_path), queue).packages()
    queue.publish_attempts({}, [], person="owner", clear=True)
    assert kit.Kit(make_cfg(tmp_path), queue).packages()


def test_the_kit_refuses_a_damaged_attempt_list(
    queue: EncodeQueue, tmp_path: Path, clock
) -> None:
    attempts_by_hand(tmp_path / "store", clock, [], document={"schema": "x"})
    with pytest.raises(kit.KitError, match="attempt list of machine 1 is damaged"):
        kit.Kit(make_cfg(tmp_path), queue).packages()


def test_publish_skips_a_candidate_that_machine_1_has_as_a_candidate(
    queue: EncodeQueue,
    tmp_path: Path,
    clock,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pa = [cite("pa", n) for n in range(1, 5)]
    candidates = [
        kit.Candidate(
            citation=c,
            module=tmp_path / "m.yaml",
            test=tmp_path / "m.test.yaml",
            target_path=model.target_path(c),
        )
        for c in pa
    ]
    monkeypatch.setattr(kit, "reviewed_candidates", lambda run: candidates)
    published: list[str] = []

    @hides_environment
    def publish_one(cfg, args, candidate, records, env, stamp) -> None:
        published.append(candidate.citation)

    monkeypatch.setattr(kit, "_publish_one", publish_one)
    attempts_by_hand(
        tmp_path / "store",
        clock,
        [
            (pa[0], "candidate"),  # the same unit: a second pull request
            (f"{pa[1]}/a", "candidate"),  # a unit below it: the same text
            (pa[2], "refused"),  # machine 1 has no candidate: published
        ],
    )
    run = tmp_path / "results" / "run-20261224T130005Z"
    run.mkdir(parents=True)
    args = argparse.Namespace(run=run, citation=None, push=False)
    assert kit._publish(make_cfg(tmp_path), args) == 0
    assert published == [pa[2], pa[3]]
    out = capsys.readouterr().out
    assert out.count("not published, a candidate on machine 1") == 2
    assert f"on {pa[1]}/a" in out
