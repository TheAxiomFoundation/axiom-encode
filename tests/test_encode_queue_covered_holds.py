"""Central encode queue: a ``scope: all`` hold list leaves out a row below a
held row of the same source.

A ``unit`` row holds its unit and every unit below it, and a ``tree`` row
also holds the units above it (``model.HoldIndex``). So a row on a citation
below a row of its own source holds nothing more, and the owner's files name
tens of thousands of such rows. The publish leaves them out, derived from
its own rows each time, and the shrink guard counts what the files name.
Those counts are in a guard file beside the list, never in the list: code
that has the shards (#3409) but not this rule reads a list with dropped rows
as before. The tests marked known-bad fail on main: main stores every row,
counts the stored rows in the shrink guard, and tells a ``scope: all``
publish over the byte limit to publish without the scope.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tarfile
from io import BytesIO
from pathlib import Path

import pytest

from axiom_encode.encode_queue import model, shards
from axiom_encode.encode_queue.model import QueueError
from tests import test_encode_queue as base
from tests import test_encode_queue_global_lists as lists

clock = base.clock
github = base.github
store = base.store
make_queue, seed, claim = base.make_queue, base.seed, base.claim
DOC = "us-az/manual/des/doc"
P = f"{DOC}/p2"
BELOW = [f"{P}/i", f"{P}/i/a", f"{P}/ii"]
OTHERS = [f"us-ga/manual/dhs/page-{n}" for n in range(8)]


def sources(*pairs):
    return {label: {"kind": "signing", "match": match} for label, match in pairs}


def rows(citations, source, hold_class=None):
    return [
        {"citation": c, "class": hold_class or source, "source": source}
        for c in citations
    ]


def stored(queue):
    return sorted((h["citation"], h["source"]) for h in queue.hold_list()["holds"])


def guard(store):
    return store.snapshot().read(model.HOLDS_GUARD_DOC)


def write_guard(store, document):
    snapshot = store.snapshot()
    store.commit(snapshot.revision, {model.HOLDS_GUARD_DOC: document}, "hand")


# ------------------------------------------------------------- known-bad


@pytest.mark.parametrize("match", model.HOLD_MATCHES)
def test_a_row_below_a_held_row_of_its_source_is_left_out(store, match):
    """Known-bad: main stores the rows below a held row of the same source,
    although the row above holds them."""

    queue = make_queue(store)
    seed(queue, {"snap-us-az": [*BELOW, f"{DOC}/p1"]})
    result = queue.publish_holds(
        sources(("s", match)), rows([P, *BELOW], "s"), person="alice", scope="all"
    )
    assert stored(queue) == [(P, "s")]
    assert result["holds"] == 1 and result["covered"] == {"s": 3}
    assert result["per_source"] == {"s": {"before": 0, "after": 4, "guard": "stored"}}
    # The list keeps its format; the counts are in the guard file.
    assert queue.hold_list()["sources"] == sources(("s", match))
    assert guard(store)["named"] == {"s": 4}
    assert guard(store)["list_sha256"] == model.holds_list_digest(queue.hold_list())
    # Every row left out is still held, by the row above it.
    index = queue.hold_index()
    for citation in BELOW:
        assert [h["citation"] for h in index.holds_for(citation)] == [P]
        assert queue.check(citation)["free"] is False
    assert [x["citation"] for x in claim(queue, count=4)] == [f"{DOC}/p1"]


def test_a_shrink_guard_on_stored_rows_would_refuse_the_first_publish(store):
    """Known-bad: the first publish after the change replaces a list that
    stored every row, with no guard file. A guard on the stored rows of the
    new list would refuse the drop (11 -> 1) as a loss; this guard counts
    what the files name (11 -> 11). Main fails here because it does not
    drop the rows (it stores 11)."""

    queue = make_queue(store)
    seed(queue, {"snap-us-az": [f"{DOC}/p1"]})
    children = [f"{P}/{n}" for n in range(10)]
    lists.holds_by_hand(
        store, [(c, "s") for c in [P, *children]], sources=sources(("s", "unit"))
    )
    result = queue.publish_holds(
        sources(("s", "unit")), rows([P, *children], "s"), person="alice", scope="all"
    )
    assert result["per_source"] == {"s": {"before": 11, "after": 11, "guard": "stored"}}
    assert stored(queue) == [(P, "s")]


def test_the_shrink_guard_counts_what_the_files_name(store):
    """A real loss is refused although the stored rows stay the same, and
    the drop of covered rows is never a loss."""

    queue = make_queue(store)
    seed(queue, {"snap-us-az": [f"{DOC}/p1"]})
    children = [f"{P}/{n}" for n in range(10)]
    src = sources(("s", "unit"))
    queue.publish_holds(src, rows([P, *children], "s"), person="alice", scope="all")
    assert stored(queue) == [(P, "s")]
    # 11 named -> 3 named: refused, although 1 row is stored before and after.
    with pytest.raises(QueueError, match="s 11 -> 3 shrink by more than 20 percent"):
        queue.publish_holds(
            src, rows([P, *children[:2]], "s"), person="alice", scope="all"
        )
    assert guard(store)["named"] == {"s": 11}
    # 11 -> 9 is no loss of more than 20 percent.
    result = queue.publish_holds(
        src, rows([P, *children[:8]], "s"), person="alice", scope="all"
    )
    assert result["per_source"]["s"] == {"before": 11, "after": 9, "guard": "exact"}
    result = queue.publish_holds(
        src, rows([P, *children[:2]], "s"), person="alice", scope="all",
        allow_shrink=True,
    )  # fmt: skip
    assert result["per_source"]["s"] == {"before": 9, "after": 3, "guard": "exact"}


def test_a_match_that_does_not_close_the_units_below_drops_nothing(store, monkeypatch):
    """Known-bad: main has no list of the matches that close the units
    below. A match outside it leaves out no row."""

    monkeypatch.setattr(model, "HOLD_MATCHES_CLOSING_BELOW", (model.HOLD_MATCH_UNIT,))
    queue = make_queue(store)
    seed(queue, {"snap-us-az": [f"{DOC}/p1"]})
    result = queue.publish_holds(
        sources(("t", "tree"), ("u", "unit")),
        rows([P, *BELOW], "t") + rows([P, *BELOW], "u"),
        person="alice",
        scope="all",
    )
    assert stored(queue) == sorted([(c, "t") for c in [P, *BELOW]] + [(P, "u")])
    assert result["covered"] == {"t": 0, "u": 3}
    assert guard(store)["named"] == {"t": 4, "u": 4}


def test_a_scope_all_list_over_the_limit_names_the_real_remedy(store, monkeypatch):
    """Known-bad: main told a ``scope: all`` publish over the limit to publish
    filtered to the queue, which loses every row outside the queue."""

    queue = make_queue(store)
    seed(queue, {"snap-us-az": [base.A]})
    monkeypatch.setattr(model, "MAX_LIST_BYTES", 2_000)
    citations = [f"us-ga/manual/dhs/page-{n}" for n in range(40)]
    revision = store.snapshot().revision
    with pytest.raises(QueueError) as error:
        lists.publish_holds(queue, citations, scope="all")
    text = str(error.value)
    assert "over the limit of 2,000" in text and "shards" in text
    assert "filtered to the queue" not in text and "no --scope" not in text
    assert "Nothing was written and the list is never cut" in text
    assert "make the files smaller" in text and "guard change" in text
    assert "hold list keeps every row of its files except a row below" in text
    assert "keeps every row of its files, so" not in text
    assert store.snapshot().revision == revision
    with pytest.raises(QueueError) as error:
        lists.publish_attempts(queue, [lists.entry(c) for c in citations], scope="all")
    text = str(error.value)
    assert "never cut" in text and "own file" not in text
    assert "attempt list keeps every entry of its results files" in text
    # A list filtered to the queue keeps its remedy.
    with pytest.raises(QueueError, match="publish it filtered to the queue"):
        model.check_list_size(
            {"holds": [{"citation": c} for c in citations] * 5}, "hold list"
        )


# ------------------------------------------------------------- what stays


def test_the_row_below_is_back_when_the_row_above_goes(store):
    """The drop is derived from this publish's rows, never carried from the
    list before."""

    queue = make_queue(store)
    seed(queue, {"snap-us-az": [f"{DOC}/p1"]})
    src = sources(("s", "unit"))
    keep = rows(OTHERS, "s")
    queue.publish_holds(
        src, keep + rows([P], "s") + rows([f"{P}/i"], "s", "own class"),
        person="alice", scope="all",
    )  # fmt: skip
    assert (f"{P}/i", "s") not in stored(queue)
    queue.publish_holds(
        src, keep + rows([f"{P}/i"], "s", "own class"), person="alice", scope="all"
    )
    holds = {h["citation"]: h for h in queue.hold_list()["holds"]}
    assert P not in holds and holds[f"{P}/i"]["class"] == "own class"
    assert guard(store)["named"] == {"s": 9}
    assert queue.check(f"{P}/i/a")["free"] is False
    assert queue.check(P)["free"] is True


@pytest.mark.parametrize(
    ("above", "below"),
    [("unit", "unit"), ("tree", "unit"), ("tree", "tree"), ("unit", "tree")],
)
def test_a_row_below_a_row_of_another_source_stays(store, above, below):
    queue = make_queue(store)
    seed(queue, {"snap-us-az": [f"{DOC}/p1"]})
    result = queue.publish_holds(
        sources(("x", above), ("y", below)),
        rows([P], "x") + rows([f"{P}/i"], "y"),
        person="alice",
        scope="all",
    )
    assert stored(queue) == [(P, "x"), (f"{P}/i", "y")]
    assert result["covered"] == {"x": 0, "y": 0}
    on = {h["source"] for h in queue.hold_index().holds_for(f"{P}/i")}
    assert on == {"x", "y"}


def test_a_tree_row_below_a_unit_row_still_holds_upward(store):
    """A ``unit`` row does not hold the units above it; a ``tree`` row below
    it does, so the ``tree`` row stays."""

    queue = make_queue(store)
    seed(queue, {"snap-us-az": [DOC, f"{DOC}/p1"]})
    queue.publish_holds(
        sources(("u", "unit"), ("t", "tree")),
        rows([P], "u") + rows([f"{P}/i"], "t"),
        person="alice",
        scope="all",
    )
    assert stored(queue) == [(P, "u"), (f"{P}/i", "t")]
    assert [h["source"] for h in queue.hold_index().holds_for(DOC)] == ["t"]
    assert [x["citation"] for x in claim(queue, count=2)] == [f"{DOC}/p1"]


@pytest.mark.parametrize("match", model.HOLD_MATCHES)
def test_every_match_that_drops_holds_all_that_the_row_below_holds(match):
    """A match drops the rows below only if a row of it holds every citation
    that a row of the same match below it holds. A new match fails here
    until it is listed in HOLD_MATCHES_CLOSING_BELOW or proved not to close."""

    def index(citation):
        return model.HoldIndex(
            {
                **model.empty_holds(),
                "sources": {"s": {"kind": "signing", "match": match}},
                "holds": [
                    {"citation": citation, "class": "c", "source": "s",
                     "added_at": "2026-12-28T00:00:00Z", "added_by": "alice"}
                ],
            }
        )  # fmt: skip

    above, below = index(P), index(f"{P}/i")
    probes = [
        *model.citation_ancestors(P), P, f"{P}/i", f"{P}/i/a", f"{P}/ii",
        f"{DOC}/p1", "us-ga/manual/dhs/page-1",
    ]  # fmt: skip
    closes = all(
        above.holds_for(c) for c in probes if below.holds_for(c)
    )  # every citation the row below holds, the row above holds too
    assert closes is (match in model.HOLD_MATCHES_CLOSING_BELOW)
    assert closes, f"{match} does not close the units below"


def test_a_list_filtered_to_the_queue_keeps_its_rows(store):
    """The drop is for ``scope: all`` only: a filtered list names each
    member below a held member (an exact reader holds them)."""

    queue = make_queue(store)
    seed(queue, {"snap-us-az": [P, *BELOW]})
    result = queue.publish_holds(
        sources(("s", "unit")), rows([P, f"{P}/i"], "s"), person="alice"
    )
    assert [c for c, _s in stored(queue)] == sorted([P, *BELOW])
    assert result["covered"] == {"s": 0}


# ------------------------------------------------------------ guard file


def scope_all_by_hand(store, holds, *, sources):
    """A ``scope: all`` hold list as code without the drop writes it: every
    row of the files, no guard file."""

    snapshot = store.snapshot()
    document = {
        "schema": model.HOLDS_SCHEMA,
        "published_at": "2026-12-28T00:00:00Z",
        "published_by": "alice",
        "scope": model.LIST_SCOPE_ALL,
        "sources": sources,
        "checked": {},
        "holds": [
            {"citation": c, "class": "x", "source": label,
             "added_at": "2026-12-28T00:00:00Z", "added_by": "alice"}
            for c, label in holds
        ],
    }  # fmt: skip
    store.commit(snapshot.revision, {"lists/holds.json": document}, "hand")


CHILDREN = [f"{P}/{n}" for n in range(10)]
LEAVES = OTHERS[:4]


def test_a_scope_all_list_with_a_row_below_a_held_row_was_never_trimmed(store):
    """Known-bad (case b): the first publish over the ``scope: all`` list of
    code without the drop (today's real first publish: about 22,600 such
    rows). One row below a held row of the same source, in any source,
    shows that the whole list was written without the drop, so its stored
    holds are the count of every source, a flat source too. The drop then
    passes, and a real loss is still refused."""

    queue = make_queue(store)
    seed(queue, {"snap-us-az": [f"{DOC}/p1"]})
    src = sources(("s", "unit"), ("f", "unit"))
    scope_all_by_hand(
        store, [(c, "s") for c in [P, *CHILDREN]] + [(c, "f") for c in LEAVES],
        sources=src,
    )  # fmt: skip
    rows_now = rows([P, *CHILDREN], "s") + rows(LEAVES, "f")
    with pytest.raises(QueueError, match="s 11 -> 3 shrink by more than 20"):
        queue.publish_holds(
            src, rows([P, *CHILDREN[:2]], "s") + rows(LEAVES, "f"),
            person="alice", scope="all",
        )  # fmt: skip
    result = queue.publish_holds(src, rows_now, person="alice", scope="all")
    assert result["per_source"] == {
        "f": {"before": 4, "after": 4, "guard": "stored"},
        "s": {"before": 11, "after": 11, "guard": "stored"},
    }
    assert stored(queue) == sorted([(P, "s")] + [(c, "f") for c in LEAVES])
    # From now on the guard file has the counts.
    again = queue.publish_holds(src, rows_now, person="alice", scope="all")
    assert again["per_source"]["s"]["guard"] == "exact"


@pytest.mark.parametrize("guard_file", ["missing", "of another list"])
def test_a_trimmed_list_without_its_guard_file_refuses_the_publish(store, guard_file):
    """Known-bad (case c): a trimmed list (P, 10 rows below it and 4 leaves:
    15 named, 5 stored) without a guard file of it. Counting the 5 stored
    holds would let a publish of the 4 leaves alone free P (4 is not below
    80 percent of 5). The count is unknown, so the publish is refused until
    repair; with the guard file it is refused as a shrink (15 -> 4)."""

    queue = make_queue(store)
    seed(queue, {"snap-us-az": [f"{DOC}/p1"]})
    src = sources(("s", "unit"))
    queue.publish_holds(
        src, rows([P, *CHILDREN, *LEAVES], "s"), person="alice", scope="all"
    )
    assert len(stored(queue)) == 5 and guard(store)["named"] == {"s": 15}
    with pytest.raises(QueueError, match="s 15 -> 4 shrink by more than 20"):
        queue.publish_holds(src, rows(LEAVES, "s"), person="alice", scope="all")
    if guard_file == "missing":
        write_guard(store, None)
    else:
        write_guard(store, {**guard(store), "list_sha256": "0" * 64})
    revision = store.snapshot().revision
    with pytest.raises(QueueError) as error:
        queue.publish_holds(src, rows(LEAVES, "s"), person="alice", scope="all")
    text = str(error.value)
    assert "scope all list with no guard file of it" in text
    assert "['s']" in text and "publish with repair" in text
    assert store.snapshot().revision == revision
    assert queue.check(P)["free"] is False
    # The same files again are refused too: the guard cannot know.
    with pytest.raises(QueueError, match="no guard file of it"):
        queue.publish_holds(
            src, rows([P, *CHILDREN, *LEAVES], "s"), person="alice", scope="all"
        )
    result = queue.publish_holds(
        src, rows([P, *CHILDREN, *LEAVES], "s"), person="alice", scope="all",
        repair=True,
    )  # fmt: skip
    assert result["per_source"]["s"] == {"before": 5, "after": 15, "guard": "refused"}
    assert guard(store)["named"] == {"s": 15}


@pytest.mark.parametrize("guard_file", ["missing", "damaged"])
@pytest.mark.parametrize("repair", [False, True])
def test_a_clear_needs_no_guard_count(store, guard_file, repair):
    """A clear has no shrink guard: case c and a damaged guard file do not
    stop it. ``holds: required`` stays as for a clear today, and only
    ``clear`` with ``repair`` removes it."""

    queue = make_queue(store)
    seed(queue, {"snap-us-az": [f"{DOC}/p1"]})
    src = sources(("s", "unit"))
    queue.publish_holds(
        src, rows([P, *CHILDREN, *LEAVES], "s"), person="alice", scope="all"
    )
    if guard_file == "missing":
        write_guard(store, None)
    else:
        write_guard(store, {**guard(store), "named": {"s": -1}})
    with pytest.raises(QueueError, match="repair"):
        queue.publish_holds(src, rows(LEAVES, "s"), person="alice", scope="all")
    marker = model.LIST_MARKERS[model.HOLDS_LIST]
    assert store.snapshot().read(model.PACKAGES_DOC)[marker] == model.LIST_REQUIRED
    cleared = queue.publish_holds({}, [], person="alice", clear=True, repair=repair)
    assert cleared["holds"] == 0 and queue.hold_list()["holds"] == []
    assert cleared["per_source"]["s"]["after"] == 0
    assert (marker in store.snapshot().read(model.PACKAGES_DOC)) is not repair
    assert queue.check(P)["free"] is True


def test_a_source_that_cannot_have_dropped_a_row_keeps_its_stored_count(store):
    """Case c is only for a source that can have dropped a row: one with a
    stored hold and a match that closes the units below. A filtered list
    (no scope) drops nothing either."""

    queue = make_queue(store)
    seed(queue, {"snap-us-az": [f"{DOC}/p1"]})
    src = sources(("s", "unit"), ("e", "unit"))
    queue.publish_holds(src, rows(LEAVES, "s"), person="alice", scope="all")
    write_guard(store, None)
    with pytest.raises(QueueError, match=r"\['s'\]"):  # not 'e': no stored hold
        queue.publish_holds(
            src, rows(LEAVES, "s") + rows(OTHERS[4:], "e"),
            person="alice", scope="all",
        )  # fmt: skip
    lists.holds_by_hand(store, [(c, "s") for c in LEAVES], sources=src)  # filtered
    result = queue.publish_holds(src, rows(LEAVES, "s"), person="alice", scope="all")
    assert result["per_source"]["s"] == {"before": 4, "after": 4, "guard": "stored"}


def test_a_guard_file_below_the_stored_holds_is_damaged(store):
    """The drop only leaves rows out, so a guard file of the stored list that
    counts fewer holds of a source than the list stores, or has no count of
    a source of the list, is damaged."""

    queue = make_queue(store)
    seed(queue, {"snap-us-az": [f"{DOC}/p1"]})
    src = sources(("s", "unit"), ("t", "unit"))
    queue.publish_holds(
        src, rows([P, *CHILDREN], "s") + rows(LEAVES, "t"),
        person="alice", scope="all",
    )  # fmt: skip
    good = guard(store)
    for named, message in (
        ({"s": 11, "t": 3}, "named.t is 3, below the 4 holds"),
        ({"s": 11}, "named has no count of t"),
    ):
        write_guard(store, {**good, "named": named})
        with pytest.raises(QueueError, match=message):
            queue.publish_holds(
                src, rows([P, *CHILDREN], "s") + rows(LEAVES, "t"),
                person="alice", scope="all",
            )  # fmt: skip


@pytest.mark.parametrize(
    "damaged",
    [
        {"schema": "other", "list_sha256": "0" * 64, "named": {}},
        {"schema": model.HOLDS_GUARD_SCHEMA, "list_sha256": "x", "named": {}},
        {"schema": model.HOLDS_GUARD_SCHEMA, "list_sha256": "0" * 64,
         "named": {"s": -1}},
        {"schema": model.HOLDS_GUARD_SCHEMA, "list_sha256": "0" * 64,
         "named": {"s": True}},
        {"schema": model.HOLDS_GUARD_SCHEMA, "list_sha256": "0" * 64},
    ],
)  # fmt: skip
def test_a_damaged_guard_file_refuses_the_publish_until_repair(store, damaged):
    """A damaged guard file must not weaken the guard without a word."""

    queue = make_queue(store)
    seed(queue, {"snap-us-az": [f"{DOC}/p1"]})
    src = sources(("s", "unit"))
    queue.publish_holds(src, rows([P, f"{P}/i"], "s"), person="alice", scope="all")
    write_guard(store, damaged)
    revision = store.snapshot().revision
    with pytest.raises(QueueError, match="holds-guard.json, the shrink guard's"):
        queue.publish_holds(src, rows([P], "s"), person="alice", scope="all")
    assert store.snapshot().revision == revision
    result = queue.publish_holds(
        src, rows([P], "s"), person="alice", scope="all", repair=True
    )
    # Repaired: no guard file to trust, so the stored holds count.
    assert result["per_source"]["s"] == {"before": 1, "after": 1, "guard": "refused"}
    assert guard(store)["named"] == {"s": 1}


def test_a_guard_file_that_is_no_json_refuses_the_publish(tmp_path, clock):
    local = base.LocalFileStore(tmp_path / "q", clock=clock)
    queue = make_queue(local)
    seed(queue, {"snap-us-az": [f"{DOC}/p1"]})
    src = sources(("s", "unit"))
    queue.publish_holds(src, rows([P], "s"), person="alice", scope="all")
    (tmp_path / "q" / model.HOLDS_GUARD_DOC).write_text("{not json")
    with pytest.raises(QueueError, match="is damaged: queue document"):
        queue.publish_holds(src, rows([P], "s"), person="alice", scope="all")
    # Readers never open it: a claim and a check work as before.
    assert queue.check(P)["free"] is False
    assert [x["citation"] for x in claim(queue, count=1)] == [f"{DOC}/p1"]


def test_the_guard_file_goes_in_the_commit_of_the_index(store, monkeypatch):
    """The shards go first, in their own commits; the index and the guard
    file go together, last. The cleanup of old shards never deletes it."""

    queue = make_queue(store)
    seed(queue, {"snap-us-az": [f"{DOC}/p1"]})
    commits = []
    original = store.commit

    def commit(revision, changes, message):
        commits.append(set(changes))
        return original(revision, changes, message)

    monkeypatch.setattr(store, "commit", commit)
    monkeypatch.setattr(shards, "MAX_COMMIT_BYTES", 1)  # one shard per commit
    src = sources(("s", "unit"))
    many = [f"us-{j}/manual/x/page-{n}" for j in ("ga", "tx", "nh") for n in range(5)]
    queue.publish_holds(src, rows(many, "s"), person="alice", scope="all")
    assert len(commits) == 4
    assert all(model.HOLDS_GUARD_DOC not in c for c in commits[:-1])
    assert {"lists/holds.json", model.HOLDS_GUARD_DOC} <= commits[-1]
    assert not shards.is_shard_path("holds", model.HOLDS_GUARD_DOC)
    commits.clear()
    queue.publish_holds(src, rows(many[:12], "s"), person="alice", scope="all",
                        allow_shrink=True)  # fmt: skip
    assert guard(store)["named"] == {"s": 12}
    # The same list again writes nothing, the guard file too.
    commits.clear()
    again = queue.publish_holds(src, rows(many[:12], "s"), person="bob", scope="all")
    assert again["changed"] is False and commits == []


def test_a_new_child_under_a_held_row_updates_only_the_guard_file(store):
    queue = make_queue(store)
    seed(queue, {"snap-us-az": [f"{DOC}/p1"]})
    src = sources(("s", "unit"))
    queue.publish_holds(src, rows([P], "s"), person="alice", scope="all")
    before = queue.hold_list()
    result = queue.publish_holds(
        src, rows([P, f"{P}/i"], "s"), person="bob", scope="all"
    )
    assert result["changed"] is True and queue.hold_list() == before
    assert guard(store) == {
        "schema": model.HOLDS_GUARD_SCHEMA,
        "list_sha256": model.holds_list_digest(before),
        "named": {"s": 2},
    }


# ------------------------------------------------------------ compatibility

_OLD_READER = r"""
import json, sys
sys.path.insert(0, sys.argv[1])
from axiom_encode.encode_queue import model
from axiom_encode.encode_queue.service import EncodeQueue
from axiom_encode.encode_queue.store import LocalFileStore
assert model.__file__.startswith(sys.argv[1]), model.__file__
assert not hasattr(model, "HOLDS_GUARD_DOC")
print(json.dumps(__import__("tests_decide").decide(
    EncodeQueue(LocalFileStore(sys.argv[2])), json.loads(sys.argv[3]),
    LocalFileStore(sys.argv[4]),
)))
"""

_DECIDE = r"""
def decide(queue, citations, claim_store):
    from axiom_encode.encode_queue.service import EncodeQueue

    document = queue.hold_list()  # refuses a damaged list
    index = queue.hold_index()
    exported = queue.central_attempts()
    claims = EncodeQueue(claim_store).claim(
        machine="m1", person="alice", encoder_version="0.0.1", count=10
    )
    claims = claims["claimed"] if isinstance(claims, dict) else claims
    return {
        "holds": len(document["holds"]),
        "held": {c: bool(index.holds_for(c)) for c in citations},
        "free": {c: queue.check(c)["free"] for c in citations},
        "export": sorted(u["citation"] for u in exported["units"]),
        "claimed": sorted(x["citation"] for x in claims),
    }
"""


# Main after the hold shards (#3409) and before this change: code that kits
# and machine 1 may still run when the first list with dropped rows is out.
_BEFORE_THIS_CHANGE = "9dbfbd2b5dcd4dbf0c003b047ed8b37ad390a0c1"


def _code_before_this_change(tmp_path):
    """``src/axiom_encode`` at :data:`_BEFORE_THIS_CHANGE`, from git (skip
    in a checkout without that commit)."""

    root = Path(__file__).resolve().parents[1]

    def git(*argv):
        return subprocess.run(
            ["git", "-C", str(root), *argv], capture_output=True, check=False
        )

    archive = git("archive", "--format=tar", _BEFORE_THIS_CHANGE, "src/axiom_encode")
    if archive.returncode != 0:
        pytest.skip(f"needs commit {_BEFORE_THIS_CHANGE[:12]} in the git history")
    target = tmp_path / "old"
    with tarfile.open(fileobj=BytesIO(archive.stdout)) as tar:
        tar.extractall(target, filter="data")
    model_text = (target / "src/axiom_encode/encode_queue/model.py").read_text()
    assert (
        "HOLDS_GUARD_DOC" not in model_text
        and "def join"
        in (target / "src/axiom_encode/encode_queue/shards.py").read_text()
    )
    return target / "src"


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_code_before_this_change_reads_a_list_with_dropped_rows(tmp_path, clock):
    """Known-bad (on this branch's first head, which wrote ``named`` into the
    list): code with the shards but without this rule must read a list with
    dropped rows. Every hold, check, claim and export decision of main's code
    equals this code's."""

    old_src = _code_before_this_change(tmp_path)
    folder = tmp_path / "q"
    queue = make_queue(base.LocalFileStore(folder, clock=clock))
    members = [f"{P}/i", f"{P}/x", f"{DOC}/p1", f"{DOC}/p3/a"]
    seed(queue, {"snap-us-az": members})
    queue.publish_holds(
        sources(("s", "unit"), ("t", "tree"), ("o", "unit")),
        rows([P, *BELOW], "s") + rows([f"{DOC}/p3", f"{DOC}/p3/a"], "t")
        + rows([f"{P}/i/a"], "o"),
        person="alice", scope="all",
    )  # fmt: skip
    assert result_holds(queue) == 3  # P, p3 (t), and p2/i/a of the other source
    assert (folder / model.HOLDS_GUARD_DOC).is_file()
    citations = [
        *members, P, *BELOW, DOC, f"{DOC}/p3", f"{P}/i/a/z", "us-ga/manual/x/y",
    ]  # fmt: skip
    for name in ("old-claims", "new-claims"):
        shutil.copytree(folder, tmp_path / name)
    (tmp_path / "helper").mkdir()
    (tmp_path / "helper" / "tests_decide.py").write_text(_DECIDE)
    old = subprocess.run(
        [sys.executable, "-I", "-c",
         f"import sys; sys.path.insert(0, {str(tmp_path / 'helper')!r})\n"
         + _OLD_READER,
         str(old_src), str(folder), json.dumps(citations),
         str(tmp_path / "old-claims")],
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert old.returncode == 0, old.stderr[-2000:]
    namespace = {}
    exec(_DECIDE, namespace)
    new = namespace["decide"](
        queue, citations, base.LocalFileStore(tmp_path / "new-claims", clock=clock)
    )
    old_answer = json.loads(old.stdout)
    assert old_answer["held"] == new["held"]
    assert old_answer["free"] == new["free"]
    assert old_answer["export"] == new["export"]
    assert old_answer["claimed"] == new["claimed"] == [f"{DOC}/p1"]
    assert old_answer["holds"] == new["holds"] == 3


def result_holds(queue):
    return len(queue.hold_list()["holds"])


_OLD_PUBLISH = r"""
import json, sys
sys.path.insert(0, sys.argv[1])
from axiom_encode.encode_queue import model
from axiom_encode.encode_queue.model import QueueError
from axiom_encode.encode_queue.service import EncodeQueue
from axiom_encode.encode_queue.store import LocalFileStore
assert model.__file__.startswith(sys.argv[1]), model.__file__
assert not hasattr(model, "HOLDS_GUARD_DOC")
try:
    result = EncodeQueue(LocalFileStore(sys.argv[2])).publish_holds(
        json.loads(sys.argv[3]), json.loads(sys.argv[4]), person="bob",
        scope="all", allow_shrink=sys.argv[5:] == ["allow_shrink"],
    )
except QueueError as error:
    print(json.dumps({"refused": str(error)}))
else:
    print(json.dumps({"holds": result["holds"], "per_source": result["per_source"]}))
"""


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_a_publish_by_code_before_this_change_is_never_a_silent_weak_guard(
    tmp_path, clock
):
    """This code, then code before it (9dbfbd2b5), then this code again. The
    old code reads the trimmed list and writes every row; the guard file
    stays but names the list before. The next publish of this code then
    knows the stored count (case b: the old list has rows below a held row)
    or refuses (case c: it has none), never a weak guard. The old code's own
    guard compares with the trimmed stored rows; that is the limit of code
    without this change, and it is in the docs."""

    old_src = _code_before_this_change(tmp_path)
    folder = tmp_path / "q"
    local = base.LocalFileStore(folder, clock=clock)
    queue = make_queue(local)
    seed(queue, {"snap-us-az": [f"{DOC}/p1"]})
    src = sources(("s", "unit"), ("f", "unit"))
    full = rows([P, *CHILDREN], "s") + rows(LEAVES, "f")

    def old_publish(publish_rows, *flags):
        done = subprocess.run(
            [sys.executable, "-I", "-c", _OLD_PUBLISH, str(old_src), str(folder),
             json.dumps(src), json.dumps(publish_rows), *flags],
            capture_output=True, text=True, check=False,
        )  # fmt: skip
        assert done.returncode == 0, done.stderr[-2000:]
        return json.loads(done.stdout)

    queue.publish_holds(src, full, person="alice", scope="all")
    trimmed = guard(local)
    assert trimmed["named"] == {"f": 4, "s": 11} and len(stored(queue)) == 5
    # The old code reads the trimmed list and stores every row.
    old = old_publish(full)
    assert old["holds"] == 15 and old["per_source"]["s"] == {"before": 1, "after": 11}
    assert guard(local) == trimmed  # kept: not a shard of the list
    assert trimmed["list_sha256"] != model.holds_list_digest(queue.hold_list())
    # Case b: the old list is complete, so its stored count is exact.
    with pytest.raises(QueueError, match="s 11 -> 3 shrink by more than 20"):
        queue.publish_holds(
            src, rows([P, *CHILDREN[:2]], "s") + rows(LEAVES, "f"),
            person="alice", scope="all",
        )  # fmt: skip
    result = queue.publish_holds(src, full, person="alice", scope="all")
    assert {k: v["guard"] for k, v in result["per_source"].items()} == {
        "f": "stored", "s": "stored",
    }  # fmt: skip
    assert len(stored(queue)) == 5 and guard(local)["named"] == {"f": 4, "s": 11}
    # The limit of the old code: over a trimmed list it compares with the 1
    # stored row of s, so it lets a loss of 11 -> 3 named holds through.
    old = old_publish(rows([P, *CHILDREN[:2]], "s") + rows(LEAVES, "f"))
    assert old["per_source"]["s"] == {"before": 1, "after": 3}
    # Case c: the old code wrote a list with no row below a held row; this
    # code cannot know whether rows were left out, so it refuses.
    old = old_publish(rows([P], "s") + rows(LEAVES, "f"), "allow_shrink")
    assert old["holds"] == 5, old
    with pytest.raises(QueueError, match="no guard file of it"):
        queue.publish_holds(src, full, person="alice", scope="all")
