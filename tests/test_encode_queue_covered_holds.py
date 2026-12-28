"""Central encode queue: a ``scope: all`` hold list leaves out a row below a
held row of the same source.

A ``unit`` row holds its unit and every unit below it, and a ``tree`` row
also holds the units above it (``model.HoldIndex``). So a row on a citation
below a row of its own source holds nothing more, and the owner's files name
tens of thousands of such rows. The publish leaves them out, derived from
its own rows each time, and the shrink guard counts what the files name.
The tests marked known-bad fail on main: main stores every row, counts the
stored rows in the shrink guard, and tells a ``scope: all`` publish over the
byte limit to publish without the scope.
"""

from __future__ import annotations

import pytest

from axiom_encode.encode_queue import model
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
    assert result["per_source"] == {"s": {"before": 0, "after": 4}}
    assert queue.hold_list()["sources"]["s"]["named"] == 4
    # Every row left out is still held, by the row above it.
    index = queue.hold_index()
    for citation in BELOW:
        assert [h["citation"] for h in index.holds_for(citation)] == [P]
        assert queue.check(citation)["free"] is False
    assert [x["citation"] for x in claim(queue, count=4)] == [f"{DOC}/p1"]


def test_a_shrink_guard_on_stored_rows_would_refuse_the_first_publish(store):
    """Known-bad: the first publish after the change replaces a list that
    stored every row (no ``named``). Main's guard compares stored rows, so
    it would refuse the drop (11 -> 1) as a loss."""

    queue = make_queue(store)
    seed(queue, {"snap-us-az": [f"{DOC}/p1"]})
    children = [f"{P}/{n}" for n in range(10)]
    lists.holds_by_hand(
        store, [(c, "s") for c in [P, *children]], sources=sources(("s", "unit"))
    )
    result = queue.publish_holds(
        sources(("s", "unit")), rows([P, *children], "s"), person="alice", scope="all"
    )
    assert result["per_source"] == {"s": {"before": 11, "after": 11}}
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
    assert queue.hold_list()["sources"]["s"]["named"] == 11
    # 11 -> 9 is no loss of more than 20 percent.
    result = queue.publish_holds(
        src, rows([P, *children[:8]], "s"), person="alice", scope="all"
    )
    assert result["per_source"]["s"] == {"before": 11, "after": 9}
    result = queue.publish_holds(
        src, rows([P, *children[:2]], "s"), person="alice", scope="all",
        allow_shrink=True,
    )  # fmt: skip
    assert result["per_source"]["s"] == {"before": 9, "after": 3}


def test_a_match_that_does_not_close_the_units_below_drops_nothing(
    store, monkeypatch
):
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
    assert "named" not in queue.hold_list()["sources"]["t"]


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
    assert "a row below a row of its own file is already left out" in text
    assert store.snapshot().revision == revision
    with pytest.raises(QueueError) as error:
        lists.publish_attempts(queue, [lists.entry(c) for c in citations], scope="all")
    assert "never cut" in str(error.value) and "own file" not in str(error.value)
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
    assert "named" not in queue.hold_list()["sources"]["s"]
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


def test_a_negative_named_count_is_refused():
    document = {
        **model.empty_holds(),
        "published_at": "2026-12-28T00:00:00Z",
        "published_by": "alice",
        "sources": {"s": {"kind": "signing", "match": "unit", "named": -1}},
    }
    with pytest.raises(QueueError, match="named is negative"):
        model.validate_holds(document)
    document["sources"]["s"]["named"] = True
    with pytest.raises(QueueError, match="wrong type"):
        model.validate_holds(document)
