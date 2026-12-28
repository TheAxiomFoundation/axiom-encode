"""Central encode queue: lists with ``scope: all`` and ``queue check``.

A party outside the queue (for example a line of direct signed encodes)
must be able to check any citation against the owner's holds and machine
1's attempts. A list filtered to the queue cannot answer that: the owner's
first publish kept 0 of about 50,000 holds. The tests marked known-bad
fail on main: main has no ``scope``, no ``check``, and a ``unit`` hold there
holds one unit only.
"""

from __future__ import annotations

import json
import shutil
import time

import pytest

from axiom_encode.encode_queue import model, shards
from axiom_encode.encode_queue.model import QueueError
from tests import test_encode_queue as base
from tests import test_encode_queue_attempts as attempts_tests

clock = base.clock
github = base.github
store = base.store
make_queue, seed, claim = base.make_queue, base.seed, base.claim
A, B, C, V1, V2 = base.A, base.B, base.C, base.V1, base.V2
STAMP = attempts_tests.STAMP
entry = attempts_tests.entry

DOC = "us-az/manual/des/doc"
OUTSIDE = "us-nh/manual/dhhs/fam/600/601"


def hold_rows(citations, *, source="corpus-holds", hold_class="text-lost"):
    return [{"citation": c, "class": hold_class, "source": source} for c in citations]


def publish_holds(queue, citations, *, match=model.HOLD_MATCH_TREE, **kwargs):
    source = kwargs.pop("source", "corpus-holds")
    kind = kwargs.pop("kind", model.HOLD_QUEUE)
    return queue.publish_holds(
        {source: {"kind": kind, "match": match}},
        hold_rows(citations, source=source),
        person="alice",
        **kwargs,
    )


def publish_attempts(queue, entries, **kwargs):
    sources = {e["source"]: {"kind": "local-runner"} for e in entries}
    return queue.publish_attempts(sources, entries, person="alice", **kwargs)


def holds_by_hand(store, holds, *, sources) -> None:
    """Write ``lists/holds.json`` straight into the store (no new code)."""

    snapshot = store.snapshot()
    checked = {}
    for path in snapshot.paths():
        if path.startswith("units/"):
            units = snapshot.read(path)
            checked[units["package"]] = model.units_digest(units)
    document = {
        "schema": model.HOLDS_SCHEMA,
        "published_at": STAMP,
        "published_by": "alice",
        "sources": sources,
        "checked": checked,
        "holds": [
            {
                "citation": c,
                "class": "x",
                "source": s,
                "added_at": STAMP,
                "added_by": "alice",
            }
            for c, s in holds
        ],
    }
    store.commit(snapshot.revision, {"lists/holds.json": document}, "hand")


# ------------------------------------------------------------- known-bad


def test_a_unit_hold_holds_the_units_below_it(store):
    """Known-bad: on main a ``unit`` row on a member holds that member only,
    so a member below it is claimed although its text is part of the held
    unit."""

    queue = make_queue(store)
    seed(queue, {"snap-us-az": [f"{DOC}/p1", f"{DOC}/p2", f"{DOC}/p2/i"]})
    holds_by_hand(
        store,
        [(f"{DOC}/p2", "signing-start-dates")],
        sources={"signing-start-dates": {"kind": "signing", "match": "unit"}},
    )
    claimed = [x["citation"] for x in claim(queue, count=3)]
    assert claimed == [f"{DOC}/p1"]
    index = queue.hold_index()
    # Never a unit above: a unit hold is not a corpus row.
    assert index.holds_for(DOC) == []
    assert [h["citation"] for h in index.holds_for(f"{DOC}/p2/i/a")] == [f"{DOC}/p2"]


def test_a_scope_all_publish_keeps_the_rows_outside_the_queue(store):
    """Known-bad: main has no scope and filters every row to the queue."""

    queue = make_queue(store)
    seed(queue, {"snap-us-az": [A, B]})
    rows = [A, OUTSIDE, "us-tx/manual/hhsc/a/1"]
    filtered = publish_holds(queue, rows)
    assert (filtered["holds"], filtered["scope"]) == (1, "queue")
    result = publish_holds(queue, rows, scope="all")
    assert (result["holds"], result["scope"]) == (3, "all")
    assert result["outside_queue"] == {"corpus-holds": 0}
    document = queue.hold_list()
    assert document["scope"] == "all" and document["checked"] == {}
    assert sorted(h["citation"] for h in document["holds"]) == sorted(rows)
    # The claims of the queue behave as with the filtered list.
    assert [x["citation"] for x in claim(queue, count=2)] == [B]
    # Back to the filter: the list shrinks, so the guard asks first.
    with pytest.raises(QueueError, match="shrink by more than 20 percent"):
        publish_holds(queue, rows)
    assert publish_holds(queue, rows, allow_shrink=True)["holds"] == 1


def test_a_scope_all_list_is_never_stale(store):
    """Known-bad: main refuses the ``scope`` field, and a seed after a
    publish stops the claims of the package until the next publish."""

    queue = make_queue(store)
    seed(queue, {"snap-us-az": [A]})
    publish_holds(queue, [OUTSIDE, C], scope="all")
    outside = "us-ga/manual/dhs/x/1"
    publish_attempts(queue, [entry(outside)], scope="all")
    # A new member after the publish: its rows are on the list already.
    queue.apply_build(
        {"snap-us-az": base.units_document("snap-us-az", [A, B, C])},
        person="alice",
    )
    claimed = claim(queue, count=3, package="snap-us-az")
    assert [x["citation"] for x in claimed] == [A, B]
    assert outside in {e["citation"] for e in queue.attempt_list()["attempts"]}


def test_attempts_with_scope_all_keep_every_entry_and_block_by_the_tree(store):
    """Known-bad: main has no scope for attempts."""

    queue = make_queue(store)
    seed(queue, {"snap-us-az": [A]})
    rows = [
        entry(f"{OUTSIDE}/a", "candidate"),
        entry("us-tx/manual/hhsc/b", "refused"),
    ]
    filtered = publish_attempts(queue, rows)
    assert (filtered["attempts"], filtered["scope"]) == (0, "queue")
    result = publish_attempts(queue, rows, scope="all")
    assert (result["attempts"], result["scope"]) == (2, "all")
    index = queue.attempt_index()
    # The tree rule applies to citations outside the queue too.
    assert [e["citation"] for e in index.attempts_for(OUTSIDE)] == [f"{OUTSIDE}/a"]
    assert index.blocking("us-tx/manual/hhsc/b/1", V2, one_attempt=False) == []
    assert index.blocking("us-tx/manual/hhsc/b/1", V1, one_attempt=False)


def test_queue_check_names_what_keeps_a_citation_from_an_encode(store):
    """Known-bad: main has no ``check``."""

    queue = make_queue(store)
    seed(queue, {"snap-us-az": [f"{DOC}/p1", f"{DOC}/p2", f"{DOC}/p3"]})
    queue.set_package_policy("snap-us-az", person="alice", assigned_to="bob")
    publish_holds(queue, [f"{OUTSIDE}/b"], scope="all")
    publish_attempts(
        queue,
        [entry(OUTSIDE, "refused", V1), entry(f"{DOC}/p3/a", "candidate")],
        scope="all",
    )
    [lease] = queue.claim(machine="m2", person="bob", encoder_version=V1)
    assert lease["citation"] == f"{DOC}/p1"
    # A citation outside the queue: the hold below it and its own attempt.
    answer = queue.check(OUTSIDE)
    assert answer["complete"] is True and answer["free"] is False
    assert [(h["citation"], h["relation"]) for h in answer["holds"]] == [
        (f"{OUTSIDE}/b", "below")
    ]
    assert [(a["citation"], a["relation"]) for a in answer["attempts"]] == [
        (OUTSIDE, "unit")
    ]
    # The refusal blocks its own version only; the hold still blocks.
    other = queue.check(OUTSIDE, encoder_version=V2)
    assert (other["blocking_attempts"], other["free"]) == (0, False)
    # A unit of the queue: the live lease below it, and the members.
    answer = queue.check(DOC)
    assert answer["free"] is False
    assert [(r["citation"], r["state"], r["relation"]) for r in answer["queue"]] == [
        (f"{DOC}/p1", "reserved", "below")
    ]
    assert {m["citation"] for m in answer["members"]} == {
        f"{DOC}/p1",
        f"{DOC}/p2",
        f"{DOC}/p3",
    }
    assert {m["assigned_to"] for m in answer["members"]} == {"bob"}
    assert [a["relation"] for a in answer["attempts"]] == ["below"]
    # Nothing on it, above it or below it: free.
    answer = queue.check("us-wy/manual/dfs/snap/1")
    assert (answer["free"], answer["holds"], answer["queue"]) == (True, [], [])
    # A check writes nothing.
    revision = store.snapshot().revision
    queue.check(f"{DOC}/p2")
    assert store.snapshot().revision == revision
    with pytest.raises(QueueError, match="citation"):
        queue.check("not a citation")


def test_check_says_when_a_list_is_filtered_to_the_queue(store):
    queue = make_queue(store)
    seed(queue, {"snap-us-az": [A]})
    publish_holds(queue, [A, OUTSIDE])
    answer = queue.check(OUTSIDE)
    # The filtered list left the row out: free, but not complete.
    assert (answer["free"], answer["complete"]) == (True, False)
    assert answer["lists"] == {"holds": "queue", "attempts": None}


def test_a_list_over_the_byte_limit_is_refused_and_names_shards(store, monkeypatch):
    queue = make_queue(store)
    seed(queue, {"snap-us-az": [A]})
    monkeypatch.setattr(model, "MAX_LIST_BYTES", 2_000)
    rows = [f"us-ga/manual/dhs/page-{n}" for n in range(40)]
    revision = store.snapshot().revision
    with pytest.raises(QueueError, match="shards") as error:
        publish_holds(queue, rows, scope="all")
    assert "over the limit of 2,000" in str(error.value)
    assert store.snapshot().revision == revision
    with pytest.raises(QueueError, match="shards"):
        publish_attempts(queue, [entry(c) for c in rows], scope="all")


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda d: d.update(scope="queue"), "scope must be one of"),
        (lambda d: d.update(scope="all", checked={"snap-us-az": "0" * 64}), "checked"),
        (lambda d: d.update(scope=1), "wrong type"),
    ],
)
def test_an_edited_scope_is_refused(mutate, message):
    document = {
        "schema": model.HOLDS_SCHEMA,
        "published_at": STAMP,
        "published_by": "alice",
        "sources": {},
        "checked": {},
        "holds": [],
    }
    mutate(document)
    with pytest.raises(QueueError, match=message):
        model.validate_holds(document)
    attempts = {
        **{k: v for k, v in document.items() if k != "holds"},
        "schema": model.ATTEMPTS_SCHEMA,
        "attempts": [],
    }
    with pytest.raises(QueueError, match=message):
        model.validate_attempts(attempts)


def test_the_byte_count_is_the_size_that_the_store_writes(tmp_path, clock):
    local = base.LocalFileStore(tmp_path / "q", clock=clock)
    queue = make_queue(local)
    seed(queue, {"snap-us-az": [A]})
    publish_holds(queue, [OUTSIDE, "us-tx/manual/hhsc/1–4"], scope="all")
    # Each file is checked at the size the store writes it (UTF-8 bytes).
    for file in (tmp_path / "q" / "lists").rglob("*.json"):
        text = file.read_text()
        assert file.stat().st_size == shards.text_bytes(text)
        assert file.stat().st_size == model.document_bytes(json.loads(text))


def test_a_list_of_the_real_size_round_trips_through_the_local_store(tmp_path, clock):
    """About 50,000 holds (the owner's files in December 2026) and 14,000
    attempts, synthetic, with ``scope: all``: about 12 MB and 3 MB."""

    local = base.LocalFileStore(tmp_path / "q", clock=clock)
    queue = make_queue(local)
    seed(queue, {"snap-us-az": [A, B]})
    jurisdictions = [f"us-{a}{b}" for a in "abcdefg" for b in "aeiou"]
    tree = [
        f"{jurisdictions[n % len(jurisdictions)]}/manual/agency/"
        f"handbook-{n % 40}/section-{n}/part-{n % 7}"
        for n in range(38_000)
    ]
    units = [f"us-ga/manual/dhs/snap-manual/page-{n}" for n in range(12_000)]
    sources = {
        "corpus-holds": {"kind": "queue", "match": "tree"},
        "signing-start-dates": {"kind": "signing", "match": "unit"},
    }
    rows = [
        {
            "citation": c,
            "class": "corpus-text-loss:checkbox-state-not-in-text",
            "source": "corpus-holds",
        }
        for c in tree
    ] + [
        {"citation": c, "class": "signing-start-dates", "source": "signing-start-dates"}
        for c in units
    ]
    started = time.monotonic()
    result = queue.publish_holds(sources, rows, person="alice", scope="all")
    assert result["holds"] == 50_000
    files = list((tmp_path / "q" / "lists" / "holds").glob("*.json"))
    size = sum(f.stat().st_size for f in files)
    assert 10_000_000 < size < model.MAX_LIST_BYTES
    assert max(f.stat().st_size for f in files) <= shards.MAX_SHARD_BYTES
    attempts = [entry(c, "refused", V1, source="run-r2523") for c in tree[:14_000]]
    assert publish_attempts(queue, attempts, scope="all")["attempts"] == 14_000
    # A new reader of the same folder: every check passes, and the lookups
    # follow the tree rule.
    reader = make_queue(base.LocalFileStore(tmp_path / "q", clock=clock))
    document = reader.hold_list()
    assert len(document["holds"]) == 50_000 and document["scope"] == "all"
    index = reader.hold_index()
    assert index.holds_for(tree[123] + "/a")[0]["citation"] == tree[123]
    assert index.holds_for(units[5] + "/x")[0]["source"] == "signing-start-dates"
    answer = reader.check(tree[7], encoder_version=V2)
    assert answer["free"] is False and answer["blocking_attempts"] == 0
    # The same list again writes nothing.
    revision = local.snapshot().revision
    again = queue.publish_holds(sources, rows, person="bob", scope="all")
    assert again["changed"] is False and local.snapshot().revision == revision
    assert time.monotonic() - started < 120


# ------------------------------------------------------------------- CLI


def test_the_cli_publishes_with_scope_all_and_checks_a_citation(tmp_path, capsys):
    store_dir = tmp_path / "q"
    queue = make_queue(base.LocalFileStore(store_dir))
    seed(queue, {"snap-us-az": [A]})
    corpus = tmp_path / "corpus-holds.tsv"
    corpus.write_text(
        "# rows: 2\ncitation_path\thold\tclass\n"
        f"{OUTSIDE}\tcorpus-text-loss\tpage-line\n"
        f"{A}\tcorpus-text-loss\tpage-line\n"
    )
    who = ("--person", "alice")
    argv = ("holds", "publish", "--queue-file", str(corpus), "--scope", "all", *who)
    code, result = base.run(capsys, store_dir, *argv)
    assert code == 0 and result["holds"] == 2 and result["scope"] == "all"
    code, text = base.run(capsys, store_dir, "holds", "show")
    assert "2 holds for every citation (scope all;" in text
    code, answer = base.run(capsys, store_dir, "check", "--citation", f"{OUTSIDE}/a")
    assert code == 3 and answer["free"] is False  # printed, then exit 3
    assert answer["holds"][0]["class"] == "corpus-text-loss:page-line"
    assert answer["holds"][0]["relation"] == "above"
    code, _ = base.run(capsys, store_dir, "check", "--citation", "bad")
    assert code == 1


def test_check_reads_only_the_backend_on_its_command_line(
    tmp_path, capsys, monkeypatch: pytest.MonkeyPatch
):
    store_dir = tmp_path / "q"
    seed(make_queue(base.LocalFileStore(store_dir)), {"snap-us-az": [A]})
    monkeypatch.setenv("AXIOM_ENCODE_QUEUE_DIR", str(store_dir))
    assert base.run_queue(["check", "--citation", A]) == 1
    assert "queue check reads only the backend" in capsys.readouterr().err
    assert base.run_queue(["--repo", "example/repo", "check", "--citation", A]) == 1
    assert "never the GitHub API" in capsys.readouterr().err
    revision = (store_dir / ".revision").read_text()
    # Free, but no list covers every citation (complete false): exit 3.
    assert (
        base.run_queue(["--store-dir", str(store_dir), "check", "--citation", A]) == 3
    )
    assert json.loads(capsys.readouterr().out)["members"][0]["citation"] == A
    assert (store_dir / ".revision").read_text() == revision


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_check_reads_the_state_branch_with_git_fetch(tmp_path, capsys, clock):
    store_dir = tmp_path / "q"
    queue = make_queue(base.LocalFileStore(store_dir, clock=clock))
    seed(queue, {"snap-us-az": [A]})
    publish_holds(queue, [OUTSIDE], scope="all")
    publish_attempts(queue, [entry(f"{OUTSIDE}/x", "unknown", "")], scope="all")
    repo = attempts_tests.state_branch(tmp_path, store_dir)
    argv = [
        "--branch", "central-queue-state", "check", "--citation", OUTSIDE,
        "--git-remote", repo.as_uri(), "--git-cache", str(tmp_path / "cache"),
    ]  # fmt: skip
    assert base.run_queue(argv) == 3  # held: not free
    answer = json.loads(capsys.readouterr().out)
    assert answer["revision"] == base.git(repo, "rev-parse", "HEAD")
    assert [h["relation"] for h in answer["holds"]] == ["unit"]
    assert [a["relation"] for a in answer["attempts"]] == ["below"]
    assert answer["blocking_attempts"] == 1 and answer["complete"] is True


# ------------------------------------------------------- second review


def test_check_is_not_free_on_a_member_assigned_to_another_person(store):
    """Known-bad: the first head said ``free`` for a member of a package
    assigned to someone else, whose claim is refused to everyone else."""

    queue = make_queue(store)
    seed(queue, {"snap-us-az": [A], "tanf-us-az": [f"{DOC}/p1"]})
    queue.set_package_policy("tanf-us-az", person="alice", assigned_to="carol")
    for citation in (f"{DOC}/p1", DOC, f"{DOC}/p1/x"):
        answer = queue.check(citation, encoder_version=V1)
        assert answer["free"] is False and answer["assigned_elsewhere"] == 1
        assert queue.check(citation, encoder_version=V1, person="bob")["free"] is False
        assert queue.check(citation, encoder_version=V1, person="carol")["free"]
    assert queue.check(A, encoder_version=V1)["free"] is True


def test_check_uses_one_attempt_when_the_tree_has_a_one_attempt_member(store):
    """Known-bad: the first head judged attempts by version only, so a unit
    of a one-attempt package that machine 1 refused under V1 was free
    under V2, while its package claim refuses it."""

    queue = make_queue(store)
    seed(queue, {"snap-us-az": [DOC, B], "tanf-us-az": [f"{A}/p1"]})
    queue.set_package_policy("tanf-us-az", person="alice", one_attempt=True)
    publish_attempts(
        queue,
        [entry(DOC, "refused", V1), entry(A, "refused", V1, source="run-2")],
        scope="all",
    )
    # DOC: no one-attempt member on its tree, so V2 is free.
    assert queue.check(DOC, encoder_version=V2)["free"] is True
    # A: its child is a member of a one-attempt package: every attempt blocks.
    answer = queue.check(A, encoder_version=V2)
    assert answer["one_attempt"] is True and answer["free"] is False
    assert queue.check(f"{A}/p1", encoder_version=V2)["free"] is False
    assert claim(queue, package="tanf-us-az", encoder_version=V2) == []


def test_free_means_the_member_can_be_claimed(store, clock):
    """Property on a few states: for every member, ``free`` (for the person
    who claims) is true exactly when that person's package claim gives it."""

    queue = make_queue(store)
    units = [f"{DOC}/{n}" for n in ("ready", "held", "tried", "leased", "mine")]
    seed(
        queue,
        {
            "snap-us-az": units,
            "tanf-us-az": [f"{B}/theirs"],
            "wic-us-az": [f"{B}/x/once"],
        },
    )
    queue.set_package_policy("tanf-us-az", person="alice", assigned_to="carol")
    queue.set_package_policy("wic-us-az", person="alice", one_attempt=True)
    publish_holds(queue, [f"{DOC}/held"], scope="all")
    publish_attempts(
        queue,
        [
            entry(f"{DOC}/tried", "candidate", V1),
            entry(f"{B}/x", "refused", V1, source="run-2"),
        ],
        scope="all",
    )
    leased = claim(queue, package="snap-us-az", count=1)
    assert [x["citation"] for x in leased] == [f"{DOC}/ready"]
    members = [*units, f"{B}/theirs", f"{B}/x/once"]
    free = {
        c for c in members if queue.check(c, encoder_version=V2, person="alice")["free"]
    }
    claimed = {
        x["citation"] for x in claim(queue, machine="m2", count=10, encoder_version=V2)
    }
    assert free == claimed == {f"{DOC}/leased", f"{DOC}/mine"}


def test_check_exits_0_only_when_free_and_complete(tmp_path, capsys):
    store_dir = tmp_path / "q"
    queue = make_queue(base.LocalFileStore(store_dir))
    seed(queue, {"snap-us-az": [A]})
    code, answer = base.run(capsys, store_dir, "check", "--citation", OUTSIDE)
    assert code == 3 and answer["free"] is True and answer["complete"] is False
    publish_holds(queue, [B], scope="all")
    publish_attempts(queue, [entry(f"{B}/x")], scope="all")
    code, answer = base.run(capsys, store_dir, "check", "--citation", OUTSIDE)
    assert code == 0 and answer["free"] and answer["complete"]
    code, answer = base.run(capsys, store_dir, "check", "--citation", B)
    assert code == 3 and answer["free"] is False


def test_a_filtered_unit_hold_names_the_members_below_it(store):
    """Known-bad: the filtered list named only the held member, so code that
    reads a unit hold as one unit (an older kit) claimed the members below."""

    queue = make_queue(store)
    seed(queue, {"snap-us-az": [f"{DOC}/p2", f"{DOC}/p2/i", f"{DOC}/p2/i/a", A]})
    result = publish_holds(queue, [f"{DOC}/p2"], match=model.HOLD_MATCH_UNIT)
    listed = sorted(h["citation"] for h in queue.hold_list()["holds"])
    assert listed == [f"{DOC}/p2", f"{DOC}/p2/i", f"{DOC}/p2/i/a"]
    assert result["held_below"]["corpus-holds"] == 2
    # An exact reader (one unit per hold) now holds all three.
    exact = {h["citation"] for h in queue.hold_list()["holds"]}
    assert {x["citation"] for x in claim(queue, count=4)} - exact == {A}


# -------------------------------------------------------- third review


def test_a_member_held_by_a_row_above_it_names_that_row(store, clock):
    """Known-bad: the unblock text of a member held by a ``unit`` row on a
    unit above it did not name the row, so the owner could not find it."""

    queue = make_queue(store)
    seed(queue, {"snap-us-az": [f"{DOC}/p2", f"{DOC}/p2/i", A]})
    leased = claim(queue, count=3)
    assert {x["citation"] for x in leased} >= {f"{DOC}/p2/i"}
    publish_holds(queue, [f"{DOC}/p2"], match=model.HOLD_MATCH_UNIT, scope="all")
    ledger = base.ledger(queue)
    assert f" on {DOC}/p2;" not in ledger[f"{DOC}/p2"]["unblock"]
    assert f"on {DOC}/p2)" not in ledger[f"{DOC}/p2"]["unblock"]
    assert f" on {DOC}/p2)" in ledger[f"{DOC}/p2/i"]["unblock"]
    on = [{"kind": "signing", "class": "c", "source": "s", "match": "unit",
           "citation": DOC}]  # fmt: skip
    assert " on " not in model.hold_unblock(on)
    assert " on " not in model.hold_unblock(on, DOC)
    assert f" on {DOC})" in model.hold_unblock(on, f"{DOC}/x")
