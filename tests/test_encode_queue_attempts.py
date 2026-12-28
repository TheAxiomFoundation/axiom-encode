"""Central encode queue: the attempt list of machine 1 and the export for it.

One record of attempts across the owner's local encode chain (machine 1) and
the central queue, so that one attempt per unit holds across both. The
known-bad tests write ``lists/attempts.json`` by hand and use only code that
main already has, so they fail on main's code (the list is ignored there).
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

import pytest

from axiom_encode.encode_queue import model
from axiom_encode.encode_queue.model import QueueError
from tests import test_encode_queue as base

# The fixtures and helpers of the queue tests (local and fake-GitHub stores).
clock = base.clock
github = base.github
store = base.store
make_queue, seed, claim, states, ledger = (
    base.make_queue,
    base.seed,
    base.claim,
    base.states,
    base.ledger,
)
A, B, C = base.A, base.B, base.C
V1, V2, START = base.V1, base.V2, base.START
STAMP = START.strftime("%Y-%m-%dT%H:%M:%SZ")


def attempts_by_hand(store, entries: list[dict], *, sources=None) -> None:
    """Write ``lists/attempts.json`` straight into the store.

    No new queue code runs, so the test also runs against main's code.
    ``checked`` holds the member digest of every package, so the list is not
    stale.
    """

    snapshot = store.snapshot()
    checked = {}
    for path in snapshot.paths():
        if path.startswith("units/"):
            units = snapshot.read(path)
            members = sorted(u["citation"] for u in units["units"])
            checked[units["package"]] = hashlib.sha256(
                "\n".join(members).encode()
            ).hexdigest()
    labels = sources or sorted({e["source"] for e in entries}) or ["machine-1"]
    document = {
        "schema": "axiom-encode/central-queue/attempts/v1",
        "published_at": STAMP,
        "published_by": "alice",
        "sources": {label: {"kind": "local-runner"} for label in labels},
        "checked": checked,
        "attempts": [stored(e) for e in entries],
    }
    store.commit(snapshot.revision, {"lists/attempts.json": document}, "hand")


def stored(row: dict) -> dict:
    """A publish row as the list stores it: ``sources`` for ``source``."""

    entry = {k: v for k, v in row.items() if k != "source"}
    entry["sources"] = [row["source"]]
    return entry


def entry(
    citation: str,
    outcome: str = "refused",
    version: str = V1,
    source: str = "run-1",
    at: str = STAMP,
) -> dict:
    return {
        "citation": citation,
        "encoder_version": version,
        "outcome": outcome,
        "at": at,
        "source": source,
    }


def publish(queue, entries: list[dict], *, person: str = "alice", **guards) -> dict:
    sources = {e["source"]: {"kind": "local-runner"} for e in entries}
    sources.update(guards.pop("sources", {}))
    return queue.publish_attempts(sources, entries, person=person, **guards)


# ------------------------------------------------------------- known-bad


def test_a_unit_refused_on_machine_1_is_not_claimable_in_a_one_attempt_package(
    store,
):
    queue = make_queue(store)
    seed(queue, {"snap-us-az": [A, B]})
    queue.set_package_policy("snap-us-az", person="alice", one_attempt=True)
    attempts_by_hand(store, [entry(A, "refused", V1)])
    assert [x["citation"] for x in claim(queue, count=2)] == [B]
    # One attempt for every version: a newer encoder does not get it either.
    assert claim(queue, machine="m2", count=2, encoder_version=V2) == []
    row = queue.status()["packages"][0]["units"][0]
    assert row["citation"] == A and row["state"] == "blocked"
    assert f"attempted on machine 1 at {V1}" in row["unblock"]
    assert ledger(queue).get(A) is None  # no central attempt was spent


def test_a_candidate_from_machine_1_is_not_claimable(store):
    queue = make_queue(store)
    seed(queue, {"snap-us-az": [A, B]})  # no one-attempt policy
    attempts_by_hand(store, [entry(A, "candidate", V1)])
    assert [x["citation"] for x in claim(queue, count=2, encoder_version=V2)] == [B]
    assert states(queue, encoder_version=V2)[A] == "blocked"


def test_without_one_attempt_a_machine_1_refusal_blocks_only_its_version(store):
    queue = make_queue(store)
    seed(queue, {"snap-us-az": [A, B]})
    attempts_by_hand(store, [entry(A, "refused", V1)])
    assert [x["citation"] for x in claim(queue, count=2, encoder_version=V1)] == [B]
    assert [x["citation"] for x in claim(queue, machine="m2", encoder_version=V2)] == [
        A
    ]


# ------------------------------------------------------------- the list


def test_unknown_and_unversioned_attempts_block_every_version(store):
    queue = make_queue(store)
    seed(queue, {"snap-us-az": [A, B, C]})
    attempts_by_hand(
        store,
        [entry(A, "unknown", V1), entry(B, "blocked", ""), entry(C, "blocked", V1)],
    )
    assert [x["citation"] for x in claim(queue, count=3, encoder_version=V2)] == [C]


def test_publishing_attempts_is_one_commit_and_idempotent(store, clock):
    queue = make_queue(store)
    seed(queue, {"snap-us-az": [A, B, C]})
    before = store.snapshot().revision
    outside = base.cite("z", "us-ga")
    result = publish(queue, [entry(A), entry(outside)])
    assert result["changed"] is True and result["attempts"] == 1
    assert result["outside_queue"] == {"run-1": 1}
    assert result["attempts_required"] is True
    after = store.snapshot().revision
    assert after != before
    assert store.snapshot().read("packages.json")["attempts"] == "required"
    assert queue.attempt_list()["attempts"] == [stored(entry(A))]
    clock.advance(3600)
    again = publish(queue, [entry(A), entry(outside)], person="bob")
    assert again["changed"] is False
    assert store.snapshot().revision == after


def test_a_published_attempt_keeps_the_unit_from_a_claim_and_a_preview(store):
    queue = make_queue(store)
    seed(queue, {"snap-us-az": [A, B, C]})
    queue.set_package_policy("snap-us-az", person="alice", one_attempt=True)
    publish(queue, [entry(B, "unknown")])
    attempted: list[dict] = []
    preview = queue.preview_claim(
        machine="m1",
        person="alice",
        encoder_version=V1,
        count=3,
        packages=["snap-us-az"],
        attempted=attempted,
    )
    assert [x["citation"] for x in preview] == [A, C]
    assert [x["citation"] for x in attempted] == [B]
    assert attempted[0]["attempts"][0]["outcome"] == "unknown"
    [answer] = queue.apply(
        [
            {
                "op": "claim",
                "count": 3,
                "encoder_version": V1,
                "machine": "m1",
                "person": "alice",
            }
        ]
    )
    assert [x["citation"] for x in answer["claimed"]] == [A, C]
    assert [x["citation"] for x in answer["attempted"]] == [B]


def test_rows_of_one_attempt_are_compacted_to_the_most_blocking(store):
    queue = make_queue(store)
    seed(queue, {"snap-us-az": [A, B, C]})
    early, late = "2026-11-25T10:00:00Z", "2026-11-25T11:00:00Z"
    sources = {"run-2": {"kind": "local-runner"}}
    publish(
        queue,
        [
            # The most blocking outcome wins; the time is the latest.
            entry(A, "unknown", at=early),
            entry(A, "refused", at=late),
            entry(B, "candidate", at=early),
            entry(B, "unknown", at=late, source="run-2"),
            entry(C, "blocked", at=early, source="run-2"),
            entry(C, "refused", at=late),
            # Another version is its own entry.
            entry(C, "refused", version=V2, at=early),
        ],
        sources=sources,
    )
    document = queue.attempt_list()
    found = {
        (e["citation"], e["encoder_version"]): (e["outcome"], e["at"], e["sources"])
        for e in document["attempts"]
    }
    assert found == {
        (A, V1): ("unknown", late, ["run-1"]),
        (B, V1): ("candidate", late, ["run-1", "run-2"]),
        (C, V1): ("refused", late, ["run-1", "run-2"]),
        (C, V2): ("refused", early, ["run-1"]),
    }
    # Each source records the pairs it named, also those another won.
    assert document["sources"]["run-2"]["named"] == 2
    assert document["sources"]["run-1"]["named"] == 4


def test_input_over_the_cap_that_compacts_under_it_is_accepted(
    store, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(model, "MAX_ATTEMPT_ENTRIES", 3)
    queue = make_queue(store)
    seed(queue, {"snap-us-az": [A, B, C]})
    runs = [f"run-{n}" for n in range(1, 5)]
    rows = [entry(c, "refused", source=r) for r in runs for c in (A, B, C)]
    sources = {r: {"kind": "local-runner"} for r in runs}
    result = queue.publish_attempts(sources, rows, person="alice")
    assert len(rows) == 12 and result["attempts"] == 3
    assert len(queue.attempt_list()["attempts"]) == 3
    # Four pairs after compaction are over the cap: refused.
    with pytest.raises(QueueError, match="at most 3"):
        queue.publish_attempts(
            sources, [*rows, entry(A, "refused", version=V2, source="run-1")],
            person="alice",
        )  # fmt: skip
    assert model.MAX_ATTEMPT_ENTRIES == 3
    monkeypatch.undo()
    assert model.MAX_ATTEMPT_ENTRIES == 200_000


def test_the_list_keeps_attempts_of_members_and_ledger_units_only(store):
    queue = make_queue(store)
    seed(queue, {"snap-us-az": [A, B]})
    [lease] = claim(queue)
    # A leaves the members under a live lease: its ledger entry stays.
    queue.apply_build(
        {"snap-us-az": base.units_document("snap-us-az", [B])}, person="alice"
    )
    assert ledger(queue)[A]["superseded"] is True
    names = [base.cite("z", "us-ga"), A, B]
    result = publish(queue, [entry(c) for c in names])
    kept = [e["citation"] for e in queue.attempt_list()["attempts"]]
    assert kept == [A, B]
    assert result["outside_queue"] == {"run-1": 1}
    assert lease["citation"] == A


def test_a_publish_that_leaves_out_a_source_is_refused(store):
    queue = make_queue(store)
    seed(queue, {"snap-us-az": [A, B]})
    publish(queue, [entry(A, source="run-1"), entry(B, source="run-2")])
    with pytest.raises(QueueError, match=r"sources \['run-2'\]"):
        publish(queue, [entry(A, source="run-1")])
    with pytest.raises(QueueError, match="not in the published list"):
        publish(queue, [entry(A, source="run-1")], drop_sources=["run-9", "run-2"])
    with pytest.raises(QueueError, match="both published and dropped"):
        publish(queue, [entry(A, source="run-1")], drop_sources=["run-1"])
    result = publish(queue, [entry(A, source="run-1")], drop_sources=["run-2"])
    assert result["per_source"]["run-2"] == {"before": 1, "after": 0}
    assert claim(queue, count=2)[0]["citation"] == B


def test_a_publish_that_loses_an_attempt_of_a_queue_unit_is_refused(store):
    queue = make_queue(store)
    seed(queue, {"snap-us-az": [A, B, C]})
    publish(queue, [entry(A), entry(B), entry(C), entry(A, version=V2)])
    # One attempt of four lost: under 20 percent, still refused.
    with pytest.raises(QueueError, match=r"loses the published attempts of 1 units"):
        publish(queue, [entry(A), entry(B), entry(C)])
    with pytest.raises(QueueError, match="shrink by more than 20 percent"):
        publish(queue, [entry(A)])
    result = publish(queue, [entry(A)], allow_shrink=True)
    assert result["per_source"]["run-1"] == {"before": 4, "after": 1}
    # An attempt whose unit left the queue goes with no guard.
    queue.apply_build(
        {"snap-us-az": base.units_document("snap-us-az", [B, C])}, person="a"
    )
    publish(queue, [entry(B), entry(C)])
    publish(queue, [entry(B), entry(C), entry(A)])  # A is outside the queue now
    publish(queue, [entry(B), entry(C)])


def test_only_clear_empties_the_list(store):
    queue = make_queue(store)
    seed(queue, {"snap-us-az": [A]})
    publish(queue, [entry(A)])
    with pytest.raises(QueueError, match="use clear"):
        queue.publish_attempts({}, [], person="alice")
    with pytest.raises(QueueError, match="give no source"):
        publish(queue, [entry(A)], clear=True)
    result = queue.publish_attempts({}, [], person="alice", clear=True)
    assert result["attempts"] == 0 and result["attempts_required"] is True
    assert [x["citation"] for x in claim(queue)] == [A]


def test_bad_publish_input_is_refused(store):
    queue = make_queue(store)
    seed(queue, {"snap-us-az": [A]})
    good = {"run-1": {"kind": "local-runner"}}
    for sources, rows, message in [
        ({"run-1": {"kind": "other"}}, [], "kind must be"),
        ({"bad/label": {"kind": "local-runner"}}, [], "invalid hold source label"),
        (good, [{**entry(A), "source": "run-2"}], "unknown source"),
        (good, [{**entry(A), "outcome": "clean_candidate"}], "outcome"),
        (good, [{**entry(A), "encoder_version": "a b"}], "not an encoder version"),
        (good, [{**entry(A), "at": "yesterday"}], "invalid time"),
        (good, [{**entry(A), "citation": "us-az/x/../y"}], "invalid citation"),
    ]:
        with pytest.raises(QueueError, match=message):
            queue.publish_attempts(sources, rows, person="alice")


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda d: d["attempts"][0].update(outcome="clean"), "outcome is unknown"),
        (lambda d: d["attempts"][0].update(sources=["other"]), "not a listed source"),
        (lambda d: d["attempts"][0].update(sources=[]), "not a sorted list"),
        (lambda d: d["attempts"][0].update(sources=["b", "a"]), "not a sorted list"),
        # Not a text: a QueueError, never a TypeError of the sort.
        (lambda d: d["attempts"][0].update(sources=[{}]), "not a text"),
        (lambda d: d["attempts"][0].update(sources=["run-1", 3]), "not a text"),
        (lambda d: d["attempts"].append(dict(d["attempts"][0])), "repeats a citation"),
        (lambda d: d["attempts"][0].update(encoder_version="-x"), "encoder version"),
        (lambda d: d["attempts"][0].update(path="/tmp/x"), "unknown fields"),
        (lambda d: d["sources"]["run-1"].update(kind="x"), "kind is unknown"),
        (lambda d: d.update(schema="other"), "does not have schema"),
    ],
)
def test_an_edited_attempt_list_is_refused(github, mutate, message):
    queue = make_queue(base.github_store(github))
    seed(queue, {"snap-us-az": [A, B]})
    publish(queue, [entry(A)])
    document = github.list_document("attempts")
    mutate(document)
    github.put_list("attempts", document)
    with pytest.raises(model.DamagedAttemptsError, match=message):
        claim(queue)
    with pytest.raises(model.DamagedAttemptsError, match=message):
        queue.attempt_list()
    status = queue.status()
    assert message in status["attempts"]["damaged"]
    assert all(p["attempts_stale"] for p in status["packages"])
    # Every publish over the damaged list waits for repair.
    with pytest.raises(QueueError, match="publish with repair"):
        publish(queue, [entry(A)])
    with pytest.raises(QueueError, match="publish with repair"):
        queue.publish_attempts({}, [], person="alice", clear=True)
    publish(queue, [entry(A)], repair=True)
    assert [x["citation"] for x in claim(queue)] == [B]


def test_a_missing_list_with_the_marker_stops_claims_until_a_repair(github):
    queue = make_queue(base.github_store(github))
    seed(queue, {"snap-us-az": [A, B]})
    publish(queue, [entry(A)])
    # Delete the list by hand: packages.json still says attempts: required.
    head = github.refs[base.BRANCH]
    tree = dict(github.trees[github.commits[head]["tree"]])
    del tree["central-queue/lists/attempts.json"]
    github.writes += 1
    github.trees[f"t{github.writes}"] = tree
    github.commits[f"c{github.writes}"] = {
        "tree": f"t{github.writes}",
        "parent": head,
        "message": "hand delete",
    }
    github.refs[base.BRANCH] = f"c{github.writes}"
    with pytest.raises(model.DamagedAttemptsError, match="attempts: required"):
        claim(queue)
    assert "missing" in queue.status()["attempts"]["damaged"]
    with pytest.raises(QueueError, match="publish with repair"):
        publish(queue, [entry(B)])
    # Only clear with repair removes the marker; the queue then works with
    # no list, as before the first publish.
    result = queue.publish_attempts({}, [], person="alice", clear=True, repair=True)
    assert result["attempts_required"] is False
    assert "attempts" not in github.document("packages.json")
    assert [x["citation"] for x in claim(queue, count=2)] == [A, B]


def test_the_marker_is_checked_like_every_field():
    document = {
        "schema": model.PACKAGES_SCHEMA,
        "packages": [],
        "attempts": "required",
    }
    assert model.validate_packages(document)
    with pytest.raises(QueueError, match="attempts must be 'required'"):
        model.validate_packages({**document, "attempts": "yes"})


def test_a_seed_after_a_publish_stops_claims_until_the_next_publish(store):
    queue = make_queue(store)
    seed(queue, {"snap-us-az": [A, B]})
    publish(queue, [entry(A)])
    queue.apply_build(
        {"snap-us-az": base.units_document("snap-us-az", [A, B, C])}, person="a"
    )
    with pytest.raises(model.StaleAttemptsError, match="queue attempts publish"):
        claim(queue, package="snap-us-az")
    assert claim(queue) == []  # without --package the package is skipped
    package = queue.status()["packages"][0]
    assert package["attempts_stale"] is True and package["holds_stale"] is False
    assert "attempt list" in package["unblock"]
    from axiom_encode.encode_queue.cli import _holds_warning

    assert any("queue attempts publish" in w for w in _holds_warning(queue))
    publish(queue, [entry(A)])
    assert [x["citation"] for x in claim(queue, count=3)] == [B, C]


def test_the_heartbeat_that_starts_an_encode_refuses_an_attempted_unit(store):
    queue = make_queue(store)
    seed(queue, {"snap-us-az": [A, B]})
    queue.set_package_policy("snap-us-az", person="alice", one_attempt=True)
    leases = claim(queue, count=2)
    result = publish(queue, [entry(A)])
    assert result["reserved_attempted"] == [A]
    assert ledger(queue)[A]["state"] == "reserved"  # a publish changes no lease
    beat = queue.heartbeat(
        {x["citation"]: x["lease_id"] for x in leases},
        machine="m1",
        person="alice",
        encoding=True,
    )
    assert beat[A]["ok"] is False and beat[A]["attempted"] is True
    assert "attempted on machine 1" in beat[A]["error"]
    assert beat[B]["ok"] is True
    entry_a = ledger(queue)[A]
    assert (entry_a["state"], entry_a["attempts"]) == ("ready", 0)
    assert entry_a["closed_lease_id"] == leases[0]["lease_id"]
    # The owner's release of the ended lease is answered as a repeat.
    again = queue.release(A, leases[0]["lease_id"], machine="m1", person="alice")
    assert again["repeated"] is True
    assert claim(queue, machine="m2") == []
    # An encode that started already is left alone and listed.
    result = publish(queue, [entry(A), entry(B)])
    assert result["encoding_attempted"] == [B]
    assert ledger(queue)[B]["state"] == "encoding"


def test_no_published_list_blocks_nothing(store):
    queue = make_queue(store)
    seed(queue, {"snap-us-az": [A, B]})
    assert queue.attempt_list() is None
    assert queue.status()["attempts"] is None
    assert [x["citation"] for x in claim(queue, count=2)] == [A, B]


# ------------------------------------------------------------- the CLI


def write_results(folder: Path, rows: list[dict]) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "results.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def runner_row(citation: str, outcome: str, version: str | None = V1, **extra):
    row = {
        "schema": "axiom-encode-bulk/attempt/v1",
        "citation": citation,
        "outcome": outcome,
        "encoder_version": version,
        "started_utc": "2026-11-25T09:00:00+00:00",
        "ended_utc": "2026-11-25T09:30:00+00:00",
        "attempt_dir": "/a/path/that/is/never/published",
    }
    row.update(extra)
    return row


@pytest.mark.parametrize(
    "outcome, published",
    [
        ("clean_candidate", "candidate"),
        ("refused", "refused"),
        ("deferred_module", "refused"),
        ("non_computational", "refused"),
        ("incomplete_output", "refused"),
        ("already_cited_on_main", "blocked"),
        ("context_incomplete", "blocked"),
        ("unknown", "unknown"),
        ("timeout", "unknown"),
        ("interrupted", "unknown"),
        ("infra_error", "unknown"),
        ("rate_limited", "unknown"),
        ("an_outcome_of_a_later_runner", "unknown"),
    ],
)
def test_runner_outcomes_map_to_attempt_outcomes(tmp_path, outcome, published):
    from axiom_encode.encode_queue.cli import read_results_file

    path = write_results(tmp_path / "run-1", [runner_row(A, outcome)])
    rows, counts = read_results_file(path, "run-1")
    assert rows == [
        {
            "citation": A,
            "encoder_version": V1,
            "outcome": published,
            "at": "2026-11-25T09:30:00Z",
            "source": "run-1",
        }
    ]
    assert counts["unmapped"] == (1 if outcome.startswith("an_") else 0)


def test_the_cli_publishes_runner_results(tmp_path, capsys):
    store_dir = tmp_path / "q"
    queue = make_queue(base.LocalFileStore(store_dir))
    seed(queue, {"snap-us-az": [A, B, C]})
    runs = tmp_path / "runs"
    one = write_results(
        runs / "q56-snap-r2445",
        [
            runner_row(A, "rate_limited"),
            runner_row(A, "refused"),
            runner_row(B, "already_cited_on_main", version=None),
            runner_row(B, "review_retry_not_run"),
            runner_row(base.cite("z", "us-ga"), "clean_candidate"),
        ],
    )
    two = write_results(runs / "q57-snap-r2445", [runner_row(C, "clean_candidate")])
    code, result = base.run(
        capsys, store_dir, "attempts", "publish", "--results", str(one), str(two),
        "--person", "alice",
    )  # fmt: skip
    assert code == 0 and result["attempts"] == 3
    assert result["read"]["q56-snap-r2445"] == {
        "files": 1,
        "rows": 4,
        "notes": 1,
        "unmapped": 0,
    }
    document = queue.attempt_list()
    assert set(document["sources"]) == {"q56-snap-r2445", "q57-snap-r2445"}
    assert {
        (e["citation"], e["outcome"], e["encoder_version"])
        for e in document["attempts"]
    } == {
        (A, "unknown", V1),  # rate_limited, then refused: the most blocking
        (B, "blocked", ""),
        (C, "candidate", V1),
    }
    assert "/a/path" not in json.dumps(document)
    # Same files again: no commit. A left-out run is refused.
    code, again = base.run(
        capsys, store_dir, "attempts", "publish", "--results", str(one), str(two),
        "--person", "bob",
    )  # fmt: skip
    assert code == 0 and again["changed"] is False
    code, err = run_err(
        capsys, store_dir, "attempts", "publish", "--results", str(one),
        "--person", "alice",
    )  # fmt: skip
    assert code == 1 and "q57-snap-r2445" in err
    # One label for several files: one source.
    code, merged = base.run(
        capsys, store_dir, "attempts", "publish",
        "--results", f"machine-1={one}", f"machine-1={two}",
        "--drop-source", "q56-snap-r2445", "--drop-source", "q57-snap-r2445",
        "--person", "alice",
    )  # fmt: skip
    assert code == 0 and merged["read"]["machine-1"]["files"] == 2
    code, text = base.run(capsys, store_dir, "attempts", "show")
    assert code == 0 and "3 attempts on units of the queue, 1 sources" in text
    code, shown = base.run(capsys, store_dir, "attempts", "show", "--json")
    assert shown["attempts"] == queue.attempt_list()
    code, status = base.run(capsys, store_dir, "status")
    assert "Attempt list of machine 1: 3 attempts" in status


def test_the_cli_refuses_a_bad_results_file(tmp_path, capsys):
    store_dir = tmp_path / "q"
    seed(make_queue(base.LocalFileStore(store_dir)), {"snap-us-az": [A]})
    bad = tmp_path / "bad"
    bad.mkdir()
    cases = {
        "torn": '{"citation": "us-az/manual/des/a", "outc',
        "list": "[1, 2]",
        "no-outcome": json.dumps({"citation": A}),
        "no-time": json.dumps({"citation": A, "outcome": "refused"}),
        "citation": json.dumps({**runner_row("us-az/x/../y", "refused")}),
        "version": json.dumps({**runner_row(A, "refused", version="a b")}),
    }
    for name, line in cases.items():
        path = bad / f"{name}.jsonl"
        path.write_text(line + "\n")
        code, err = run_err(
            capsys, store_dir, "attempts", "publish", "--results", str(path),
            "--person", "alice",
        )  # fmt: skip
        assert code == 1 and f"results file {name}" in err, name
    for argv in (
        ("attempts", "publish", "--person", "alice"),
        ("attempts", "publish", "--clear", "--results", str(path), "--person", "a"),
    ):
        code, err = run_err(capsys, store_dir, *argv)
        assert code == 1 and "queue: refused" in err
    assert make_queue(base.LocalFileStore(store_dir)).attempt_list() is None


# ------------------------------------------------------------- the export


def run_err(capsys, store_dir: Path, *argv: str) -> tuple[int, str]:
    code = base.run_queue(["--store-dir", str(store_dir), *argv])
    return code, capsys.readouterr().err


def central_states(queue, clock) -> None:
    """One unit in each state that the export lists, and three it leaves out."""

    citations = [base.cite(n) for n in "abcdefgh"]
    seed(queue, {"snap-us-az": citations})
    a, b, c, d, e, f, g, h = citations
    leases = {x["citation"]: x for x in claim(queue, count=8)}
    queue.heartbeat({b: leases[b]["lease_id"]}, encoding=True, **base.ME)
    queue.report(
        c, "candidate", lease_id=leases[c]["lease_id"], candidate_pr=7, **base.ME
    )
    queue.report(
        d, "refused", lease_id=leases[d]["lease_id"], category="ci/x", **base.ME
    )
    queue.report(
        e, "blocked", lease_id=leases[e]["lease_id"], unblock="later", **base.ME
    )
    for x in (f, g, h):  # a release is not an attempt: left out
        queue.release(x, leases[x]["lease_id"], **base.ME)
    # A unit claimed again and released again is still left out.
    [again] = claim(queue, package="snap-us-az", count=1)
    assert again["citation"] == f
    queue.release(f, again["lease_id"], **base.ME)


def test_the_export_lists_every_claimed_or_decided_unit(store, clock):
    from axiom_encode.encode_queue.cli import EXPORT_HEADER, export_tsv

    queue = make_queue(store)
    central_states(queue, clock)
    export = queue.central_attempts()
    by = {r["citation"]: r for r in export["units"]}
    a, b, c, d, e = (base.cite(n) for n in "abcde")
    assert {k: by[k]["state"] for k in by} == {
        a: "reserved",
        b: "encoding",
        c: "candidate",
        d: "refused",
        e: "blocked",
    }
    assert by[d]["versions"] == [V1] and by[d]["category"] == "ci/x"
    assert by[c]["candidate_pr"] == 7
    text = export_tsv(export)
    lines = text.splitlines()
    assert f"# rows: {len(export['units'])}" in lines
    assert "\t".join(EXPORT_HEADER) in lines
    assert all("\t" not in line for line in lines if line.startswith("#"))


def test_the_export_round_trips_through_the_hold_file_reader(store, clock, tmp_path):
    from axiom_encode.encode_queue.cli import export_tsv, read_hold_file

    queue = make_queue(store)
    central_states(queue, clock)
    export = queue.central_attempts()
    path = tmp_path / "central-attempts.tsv"
    path.write_text(export_tsv(export))
    match, rows = read_hold_file(path, "central-attempts")
    assert match == model.HOLD_MATCH_UNIT
    assert [r["citation"] for r in rows] == [r["citation"] for r in export["units"]]
    assert {r["class"] for r in rows} == {
        f"central-{r['state']}" for r in export["units"]
    }
    # Machine 1's filter checks each class like a corpus hold class.
    assert all(re.fullmatch(r"[a-z0-9][a-z0-9+-]*", r["class"]) for r in rows)


def test_an_attempted_unit_that_is_ready_again_is_exported(store):
    queue = make_queue(store)
    seed(queue, {"snap-us-az": [A, B]})  # three refusals, one per version
    [lease] = claim(queue)
    queue.report(A, "refused", lease_id=lease["lease_id"], category="x/y", **base.ME)
    [row] = queue.central_attempts()["units"]
    assert (row["citation"], row["state"], row["attempts"]) == (A, "refused", 1)
    [lease] = claim(queue, encoder_version=V2)
    assert lease["citation"] == A
    queue.release(A, lease["lease_id"], **base.ME)
    [row] = queue.central_attempts()["units"]
    assert (row["state"], row["versions"]) == ("attempted", [V1])


git = base.git


def state_branch(tmp_path: Path, store_dir: Path) -> Path:
    """A git repository whose branch central-queue-state holds the store."""

    repo = tmp_path / "remote"
    repo.mkdir()
    git(repo, "init", "--quiet", "-b", "main")
    git(repo, "checkout", "--quiet", "--orphan", "central-queue-state")
    shutil.copytree(
        store_dir, repo / "central-queue", ignore=shutil.ignore_patterns(".*")
    )
    git(repo, "add", "-A")
    git(repo, "commit", "--quiet", "-m", "state")
    return repo


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_the_export_reads_the_state_branch_with_git_fetch(tmp_path, capsys, clock):
    from axiom_encode.encode_queue.cli import export_tsv
    from axiom_encode.encode_queue.store import GitFetchStore

    store_dir = tmp_path / "q"
    queue = make_queue(base.LocalFileStore(store_dir, clock=clock))
    central_states(queue, clock)
    local = export_tsv(queue.central_attempts())
    repo = state_branch(tmp_path, store_dir)
    cache = tmp_path / "cache"
    argv = [
        "--branch", "central-queue-state", "attempts", "export", "--format", "tsv",
        "--git-remote", repo.as_uri(), "--git-cache", str(cache),
    ]  # fmt: skip
    assert base.run_queue(argv) == 0
    fetched = capsys.readouterr().out
    head = git(repo, "rev-parse", "HEAD")
    assert f"# revision: {head}" in fetched.splitlines()
    # The leases are read with this machine's clock: the test's reserved
    # lease has expired (not an attempt), its encoding lease counts as one.
    rows = {x.split("\t")[0]: x.split("\t")[1] for x in fetched.splitlines()[8:]}
    assert rows == {
        base.cite("b"): "central-attempted",
        base.cite("c"): "central-candidate",
        base.cite("d"): "central-refused",
        base.cite("e"): "central-blocked",
    }
    # With the store's clock, the same rows as the local read.
    reader = GitFetchStore(
        repo.as_uri(), "central-queue-state", cache_dir=cache, clock=clock
    )
    body = [x for x in local.splitlines() if not x.startswith("#")]
    again = export_tsv(make_queue(reader).central_attempts())
    assert [x for x in again.splitlines() if not x.startswith("#")] == body
    # The reader never writes, and --repo is refused for an export.
    snapshot = reader.snapshot()
    assert snapshot.revision == head and "packages.json" in snapshot.paths()
    with pytest.raises(QueueError, match="read only"):
        reader.commit(snapshot.revision, {"packages.json": {}}, "x")
    assert base.run_queue(["--repo", "example/repo", "attempts", "export"]) == 1
    assert "never the GitHub API" in capsys.readouterr().err
    for remote in ("-uhoh", "ext::sh -c x"):
        with pytest.raises(QueueError, match="invalid git remote"):
            GitFetchStore(remote, cache_dir=cache)


def test_the_export_over_a_local_store_writes_nothing(tmp_path, capsys, clock):
    store_dir = tmp_path / "q"
    queue = make_queue(base.LocalFileStore(store_dir, clock=clock))
    central_states(queue, clock)
    revision = (store_dir / ".revision").read_text()
    out = tmp_path / "out" / "central.tsv"
    code, result = base.run(
        capsys, store_dir, "attempts", "export", "--output", str(out)
    )
    # The CLI reads with this machine's clock: the reserved lease expired.
    assert code == 0 and result["rows"] == 4
    assert out.read_text().count("\n") == 8 + 4  # 7 comment lines, the header
    assert (store_dir / ".revision").read_text() == revision


# ------------------------------------------------------------- the tree rule


def test_an_attempt_blocks_the_units_above_and_below_it(store):
    queue = make_queue(store)
    p, q, r = base.cite("p"), base.cite("q"), base.cite("r")
    q1 = f"{q}/1"
    seed(queue, {"snap-us-az": [p, q, q1, r]})
    queue.set_package_policy("snap-us-az", person="alice", one_attempt=True)
    result = publish(
        queue,
        [
            entry(f"{p}/7", "refused"),  # below p, not a member: kept for p
            entry(q1, "blocked"),  # q1 itself, and q above it
            entry(base.cite("z", "us-ga"), "candidate"),  # outside the queue
        ],
    )
    assert result["attempts"] == 2 and result["outside_queue"] == {"run-1": 1}
    assert result["held_by_tree"] == 2
    assert result["held_by_tree_units"] == [p, q]
    assert [x["citation"] for x in claim(queue, count=4)] == [r]
    status = queue.status()
    [package] = status["packages"]
    assert package["held_by_tree"] == 2
    assert status["attempts"]["held_by_tree"] == 2
    rows = {row["citation"]: row for row in package["units"]}
    assert "on the overlapping unit" in rows[p]["unblock"]
    assert rows[p]["machine_attempts"][0]["match"] == "tree"
    assert rows[q1]["machine_attempts"][0]["match"] == "unit"
    assert "overlapping" not in rows[q1]["unblock"]
    # The attempt of a unit below the queue is guarded like the unit's own.
    with pytest.raises(QueueError, match="loses the published attempts"):
        publish(queue, [entry(q1, "blocked")])


def test_the_tree_rule_follows_the_version_rule_without_one_attempt(store):
    queue = make_queue(store)
    p, q = base.cite("p"), base.cite("q")
    seed(queue, {"snap-us-az": [p, q]})
    publish(queue, [entry(f"{p}/1", "refused", V1), entry(f"{q}/1", "unknown", V1)])
    assert claim(queue, count=2, encoder_version=V1) == []
    assert [x["citation"] for x in claim(queue, count=2, encoder_version=V2)] == [p]


def test_a_default_label_from_two_folders_is_refused(tmp_path, capsys):
    store_dir = tmp_path / "q"
    seed(make_queue(base.LocalFileStore(store_dir)), {"snap-us-az": [A, B]})
    one = write_results(tmp_path / "trial-a" / "run-r1", [runner_row(A, "refused")])
    two = write_results(tmp_path / "trial-b" / "run-r1", [runner_row(B, "refused")])
    who = ("--person", "alice")
    code, err = run_err(
        capsys, store_dir, "attempts", "publish", "--results", str(one), str(two), *who
    )
    assert code == 1 and "LABEL=FILE" in err and "run-r1" in err
    # A default label and the same label given by hand are refused too.
    code, err = run_err(
        capsys, store_dir, "attempts", "publish",
        "--results", str(one), f"run-r1={two}", *who,
    )  # fmt: skip
    assert code == 1 and "LABEL=FILE" in err
    assert make_queue(base.LocalFileStore(store_dir)).attempt_list() is None
    # The same file twice is one folder; labels by hand may repeat on purpose.
    code, result = base.run(
        capsys, store_dir, "attempts", "publish", "--results", str(one), str(one), *who
    )
    assert code == 0 and result["read"]["run-r1"]["files"] == 2
    code, result = base.run(
        capsys, store_dir, "attempts", "publish",
        "--results", f"run-r1={one}", f"run-r1={two}", *who,
    )  # fmt: skip
    assert code == 0 and result["attempts"] == 2


# ------------------------------------------------------------- export hardening


def test_the_export_reads_no_backend_from_the_environment(
    tmp_path, capsys, clock, monkeypatch: pytest.MonkeyPatch
):
    store_dir = tmp_path / "q"
    central_states(make_queue(base.LocalFileStore(store_dir, clock=clock)), clock)
    monkeypatch.setenv("AXIOM_ENCODE_QUEUE_DIR", str(store_dir))
    monkeypatch.setenv("AXIOM_ENCODE_QUEUE_REPO", "example/repo")
    # Other commands still take the defaults (here both: one backend only).
    assert base.run_queue(["status"]) == 1
    assert "choose one backend" in capsys.readouterr().err
    # The export takes neither: it needs a backend on its command line.
    assert base.run_queue(["attempts", "export"]) == 1
    err = capsys.readouterr().err
    assert "AXIOM_ENCODE_QUEUE_DIR" in err and "AXIOM_ENCODE_QUEUE_REPO" in err
    assert base.run_queue(["--store-dir", str(store_dir), "attempts", "export"]) == 0
    assert "# rows: " in capsys.readouterr().out


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_the_export_with_git_ignores_the_environment_and_removes_its_cache(
    tmp_path, capsys, clock, monkeypatch: pytest.MonkeyPatch
):
    from axiom_encode.encode_queue import cli

    store_dir = tmp_path / "q"
    central_states(make_queue(base.LocalFileStore(store_dir, clock=clock)), clock)
    repo = state_branch(tmp_path, store_dir)
    monkeypatch.setenv("AXIOM_ENCODE_QUEUE_REPO", "example/repo")
    monkeypatch.setenv("AXIOM_ENCODE_QUEUE_DIR", str(tmp_path / "elsewhere"))
    # A caller's GIT_DIR does not redirect the reader.
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "not-a-repo"))
    made: list[Path] = []

    def mkdtemp(prefix: str) -> str:
        made.append(tmp_path / f"{prefix}1")
        made[-1].mkdir()
        return str(made[-1])

    monkeypatch.setattr(cli.tempfile, "mkdtemp", mkdtemp)
    argv = [
        "--branch", "central-queue-state", "attempts", "export",
        "--git-remote", repo.as_uri(),
    ]  # fmt: skip
    assert base.run_queue(argv) == 0
    assert "# revision: " in capsys.readouterr().out
    assert made and not made[0].exists()


@pytest.mark.parametrize(
    "remote",
    [
        "-uhoh",
        "--upload-pack=touch x",
        "ext::sh -c touch% x",
        "fd::3",
        "ftp://example.invalid/repo.git",
        "http://example.invalid/repo.git",
        "example.invalid/repo.git",
        "",
    ],
)
def test_the_git_reader_refuses_a_remote_it_does_not_allow(tmp_path, remote):
    from axiom_encode.encode_queue.store import GitFetchStore

    with pytest.raises(QueueError, match="invalid git remote"):
        GitFetchStore(remote, cache_dir=tmp_path / "cache")
    assert not (tmp_path / "cache").exists()


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
@pytest.mark.parametrize(
    "branch", ["-x", "a..b", "a b", "a~1", "refs/heads/../x", "x.lock", "@{-1}", ""]
)
def test_the_git_reader_refuses_a_bad_branch(tmp_path, branch):
    from axiom_encode.encode_queue.store import GitFetchStore

    with pytest.raises(QueueError, match="invalid branch"):
        GitFetchStore(
            "https://example.invalid/repo.git", branch, cache_dir=tmp_path / "c"
        )


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_the_git_reader_refuses_a_cache_it_did_not_make(tmp_path, clock):
    from axiom_encode.encode_queue.store import GIT_CACHE_MARKER, GitFetchStore

    store_dir = tmp_path / "q"
    central_states(make_queue(base.LocalFileStore(store_dir, clock=clock)), clock)
    repo = state_branch(tmp_path, store_dir)

    def reader(cache: Path) -> GitFetchStore:
        return GitFetchStore(repo.as_uri(), "central-queue-state", cache_dir=cache)

    empty = tmp_path / "empty"
    empty.mkdir()
    plain = tmp_path / "plain"
    git(tmp_path, "init", "--quiet", str(plain))
    (plain / GIT_CACHE_MARKER).write_text("x")  # a marker on a work tree
    bare = tmp_path / "bare"
    git(tmp_path, "init", "--quiet", "--bare", str(bare))  # bare, no marker
    for cache in (empty, plain, bare, repo):
        with pytest.raises(QueueError, match="is not a cache of this command"):
            reader(cache).snapshot()
    assert list(empty.iterdir()) == []
    assert git(repo, "for-each-ref", "refs/axiom-queue") == ""
    # A cache that the reader made is reused.
    made = tmp_path / "made"
    first = reader(made).snapshot().revision
    assert (made / GIT_CACHE_MARKER).is_file()
    assert reader(made).snapshot().revision == first


# ------------------------------------------------------------- confirm review


def test_a_publish_that_makes_an_attempt_less_blocking_is_refused(store):
    queue = make_queue(store)
    seed(queue, {"snap-us-az": [A, B]})
    two = {"s2": {"kind": "local-runner"}}
    publish(
        queue, [entry(A, "candidate", source="s1"), entry(A, "refused", source="s2")]
    )
    [first] = queue.attempt_list()["attempts"]
    assert (first["outcome"], first["sources"]) == ("candidate", ["s1", "s2"])
    # s1 loses its candidate row: the entry would become refused.
    with pytest.raises(QueueError, match="less blocking"):
        publish(
            queue, [entry(B, "refused", source="s1"), entry(A, "refused", source="s2")]
        )
    # Dropping s1 does not excuse it: s2 also names the entry.
    with pytest.raises(QueueError, match="less blocking"):
        publish(queue, [entry(A, "refused", source="s2")], drop_sources=["s1"])
    assert queue.attempt_list()["attempts"] == [first]
    result = publish(
        queue, [entry(A, "refused", source="s2")], drop_sources=["s1"], sources=two,
        allow_shrink=True,
    )  # fmt: skip
    assert result["changed"] is True
    assert queue.attempt_list()["attempts"][0]["outcome"] == "refused"


def test_a_dropped_source_does_not_hide_a_loss_by_another_source(store):
    queue = make_queue(store)
    seed(queue, {"snap-us-az": [A, B, C]})
    publish(
        queue,
        [
            entry(A, source="s1"),
            entry(A, source="s2"),
            entry(B, source="s1"),
            entry(C, source="s2"),
        ],
    )
    # s1 is dropped and s2 leaves out A: A is lost by s2, refused.
    with pytest.raises(QueueError, match=rf"of 1 units still in the queue \({A}\)"):
        publish(queue, [entry(C, source="s2")], drop_sources=["s1"])
    # A unit that only the dropped source named goes with the drop (B).
    result = publish(
        queue, [entry(A, source="s2"), entry(C, source="s2")], drop_sources=["s1"]
    )
    kept = {e["citation"]: e["sources"] for e in queue.attempt_list()["attempts"]}
    assert kept == {A: ["s2"], C: ["s2"]}
    assert result["per_source"]["s1"] == {"before": 2, "after": 0}


def test_the_export_refuses_a_store_dir_that_is_not_a_store(tmp_path, capsys):
    typo = tmp_path / "no-such-store"
    assert base.run_queue(["--store-dir", str(typo), "attempts", "export"]) == 1
    assert "is not a queue store" in capsys.readouterr().err
    assert not typo.exists()
    empty = tmp_path / "empty"
    empty.mkdir()
    assert base.run_queue(["--store-dir", str(empty), "attempts", "export"]) == 1
    assert "is not a queue store" in capsys.readouterr().err
    assert list(empty.iterdir()) == []


@pytest.mark.parametrize(
    "remote",
    [
        "ssh://-oProxyCommand=touch%20x/repo.git",
        "ssh://git@-oProxyCommand=x/repo.git",
        "ssh://-l@example.invalid/repo.git",
        "git@-oProxyCommand=x:repo.git",
        "https://-x.example.invalid/repo.git",
    ],
)
def test_the_git_reader_refuses_a_host_or_user_that_starts_with_a_dash(
    tmp_path, remote
):
    from axiom_encode.encode_queue.store import GitFetchStore

    with pytest.raises(QueueError, match="invalid git remote"):
        GitFetchStore(remote, cache_dir=tmp_path / "cache")


# ------------------------------------------- members of an assigned package

DOC = base.cite("doc")


def export_rows(queue, **kwargs) -> list[dict[str, str]]:
    """The rows of the export's TSV, read by the header like machine 1's
    filter, after a check that ``# rows: N`` is the number of rows."""

    from axiom_encode.encode_queue.cli import export_tsv

    # No person: the call that main has too, so a known-bad test fails on
    # main by its assertion, not by the new argument.
    kwargs = {k: v for k, v in kwargs.items() if v is not None}
    lines = export_tsv(queue.central_attempts(**kwargs)).splitlines()
    [count] = [x for x in lines if x.startswith("# rows: ")]
    body = [x for x in lines if not x.startswith("#")]
    header = body[0].split("\t")
    rows = [dict(zip(header, x.split("\t"), strict=True)) for x in body[1:]]
    assert int(count.removeprefix("# rows: ")) == len(rows)
    return rows


def classes(rows: list[dict[str, str]]) -> dict[str, str]:
    by = {r["unit"]: r["class"] for r in rows}
    assert len(by) == len(rows)  # one row per unit: no duplicate
    return by


def test_the_export_names_a_ready_member_of_an_assigned_package(store):
    """Known-bad: main's export left out a ready member of a package assigned
    to another person, so a filter that reads the export let it through while
    ``queue check`` and a direct claim refuse it."""

    queue = make_queue(store)
    seed(queue, {"snap-us-az": [A], "tanf-us-az": [f"{DOC}/p1", f"{DOC}/p2"]})
    queue.set_package_policy("tanf-us-az", person="alice", assigned_to="carol")
    rows = export_rows(queue)
    assert classes(rows) == {
        f"{DOC}/p1": "central-assigned",
        f"{DOC}/p2": "central-assigned",
    }
    row = rows[0]
    assert row["match"] == "tree"
    assert "package tanf-us-az" in row["reason"]
    assert "assigned to carol" in row["reason"]
    assert queue.check(f"{DOC}/p1")["free"] is False
    # A ready member of a package with no assignee is no row.
    assert queue.check(A)["free"] is True
    queue.set_package_policy("tanf-us-az", person="alice", unassign=True)
    assert export_rows(queue) == []


def test_the_readers_own_assignment_is_no_row(store):
    """As ``check --person``: a member of a package assigned to the reader is
    no row for its assignment; one assigned to another person is."""

    queue = make_queue(store)
    seed(queue, {"tanf-us-az": [f"{DOC}/p1"], "wic-us-az": [B]})
    queue.set_package_policy("tanf-us-az", person="alice", assigned_to="carol")
    queue.set_package_policy("wic-us-az", person="alice", assigned_to="bob")
    assert classes(export_rows(queue)) == {
        f"{DOC}/p1": "central-assigned",
        B: "central-assigned",
    }
    assert classes(export_rows(queue, person="carol")) == {B: "central-assigned"}
    assert classes(export_rows(queue, person="bob")) == {
        f"{DOC}/p1": "central-assigned"
    }
    assert len(export_rows(queue, person="dave")) == 2
    with pytest.raises(QueueError):
        queue.central_attempts(person="a b")


def test_an_attempted_member_of_an_assigned_package_keeps_its_row(store):
    """A member with a row already keeps its row and class, also for the
    assignee; only a plain ready member gets the assigned row."""

    queue = make_queue(store)
    members = [f"{DOC}/{n}" for n in ("encoding", "refused", "released", "new")]
    seed(queue, {"tanf-us-az": members})
    encoding, refused, released, new = members
    leases = {x["citation"]: x["lease_id"] for x in claim(queue, count=3)}
    queue.heartbeat({encoding: leases[encoding]}, encoding=True, **base.ME)
    queue.report(
        refused, "refused", lease_id=leases[refused], category="x/y", **base.ME
    )
    queue.release(released, leases[released], **base.ME)
    queue.set_package_policy("tanf-us-az", person="alice", assigned_to="carol")
    assert classes(export_rows(queue)) == {
        encoding: "central-encoding",
        refused: "central-refused",
        released: "central-assigned",
        new: "central-assigned",
    }
    assert classes(export_rows(queue, person="carol")) == {
        encoding: "central-encoding",
        refused: "central-refused",
    }


def test_the_cli_export_takes_the_readers_person(tmp_path, capsys, clock):
    store_dir = tmp_path / "q"
    queue = make_queue(base.LocalFileStore(store_dir, clock=clock))
    seed(queue, {"tanf-us-az": [f"{DOC}/p1"]})
    queue.set_package_policy("tanf-us-az", person="alice", assigned_to="carol")
    argv = ["--store-dir", str(store_dir), "attempts", "export", "--format", "tsv"]
    assert base.run_queue(argv) == 0
    text = capsys.readouterr().out
    assert "# rows: 1" in text.splitlines()
    assert f"{DOC}/p1\tcentral-assigned\t" in text
    assert base.run_queue([*argv, "--person", "carol"]) == 0
    text = capsys.readouterr().out
    assert "# rows: 0" in text.splitlines() and "central-assigned" not in text


def related(row: str, citation: str) -> bool:
    """A ``tree`` row blocks its unit, every unit above it and below it."""

    return (
        row == citation
        or citation.startswith(row + "/")
        or row.startswith(citation + "/")
    )


def test_the_export_blocks_exactly_what_check_calls_not_free(store, clock):
    """Known-bad on main (a ready member of an assigned package): for every
    unit of a synthetic queue, its parents, a child and units outside, and
    for every reader, a tree row of the export applies to the unit exactly
    when ``queue check`` with that person says it is not free.

    The queue has an unassigned package in every lease state, assigned
    packages (one paused, one ``one_attempt``, one with an expired
    ``reserved`` lease), units nested across packages (``e``, ``e/sec``,
    ``e/sec/p``) and a live direct claim outside the queue."""

    queue = make_queue(store)
    snap = [f"{DOC}/{n}" for n in ("ready", "leased", "refused", "encoding")]
    tanf = [f"{B}/p1", f"{B}/p2"]
    wic = [f"{C}/x/once", f"{C}/y"]
    nested = base.cite("e")
    seed(
        queue,
        {
            "snap-us-az": snap,
            "tanf-us-az": tanf,
            "wic-us-az": wic,
            "medicaid-us-az": [nested],
            "ccdf-us-az": [f"{nested}/sec", f"{base.cite('f')}/once"],
            "liheap-us-az": [f"{nested}/sec/p", base.cite("g")],
        },
    )
    ready, _leased, refused, encoding = snap
    leases = {
        x["citation"]: x["lease_id"]
        for x in claim(queue, package="snap-us-az", count=4)
    }
    queue.release(ready, leases[ready], **base.ME)  # plain ready again
    queue.report(
        refused, "refused", lease_id=leases[refused], category="x/y", **base.ME
    )
    queue.heartbeat({encoding: leases[encoding]}, encoding=True, **base.ME)
    # A reserved lease in a package assigned later, which then expires.
    [short] = claim(queue, package="tanf-us-az", count=1, lease_seconds=60)
    assert short["citation"] == tanf[0]
    clock.advance(600)
    queue.set_package_policy("tanf-us-az", person="alice", assigned_to="carol")
    queue.set_package_policy("wic-us-az", person="alice", assigned_to="bob")
    queue.set_package_policy(
        "ccdf-us-az", person="alice", assigned_to="erin", one_attempt=True
    )
    queue.set_package_policy("liheap-us-az", person="alice", assigned_to="frank")
    queue.set_package_status("liheap-us-az", "paused", person="alice")
    [lease] = queue.claim(
        machine="m2", person="bob", encoder_version=V1, package="wic-us-az"
    )
    assert lease["citation"] in wic
    outside = "us-nh/manual/dhhs/fam/600/601"
    queue.init_claims(person="alice")
    queue.claim_citation(
        outside, machine="direct-line", person="bob", encoder_version=V1, hold_hours=6
    )
    units = {*snap, *tanf, *wic, nested, f"{nested}/sec", f"{nested}/sec/p"}
    units.update([f"{base.cite('f')}/once", base.cite("g")])
    for unit in list(units):
        # Every parent that is a citation (``us-az/manual`` is not one).
        units.update(x for x in model.citation_ancestors(unit) if x.count("/") >= 2)
        units.add(f"{unit}/child")
    units.update(
        [outside, f"{outside}/a", "us-nh/manual/dhhs/fam/600", "us-nh/manual/x/y"]
    )
    for person in (None, "alice", "bob", "carol", "dave", "erin", "frank"):
        rows = [r["unit"] for r in export_rows(queue, person=person)]
        for unit in sorted(units):
            blocked = any(related(row, unit) for row in rows)
            free = queue.check(unit, person=person)["free"]
            assert blocked is not free, (person, unit, rows)
    # The reader's own packages leave rows out: the exemption is exercised.
    assert len(export_rows(queue, person="erin")) < len(export_rows(queue))
