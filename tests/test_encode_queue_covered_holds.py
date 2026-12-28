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
    assert result["per_source"] == {"s": {"before": 0, "after": 4}}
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
    assert guard(store)["named"] == {"s": 11}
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


def test_without_a_guard_file_the_guard_counts_the_stored_holds(store):
    """A missing guard file is the first publish after this change, or a
    list that older code wrote: the stored holds of the last list count."""

    queue = make_queue(store)
    seed(queue, {"snap-us-az": [f"{DOC}/p1"]})
    children = [f"{P}/{n}" for n in range(10)]
    src = sources(("s", "unit"))
    queue.publish_holds(src, rows([P, *children], "s"), person="alice", scope="all")
    write_guard(store, None)
    result = queue.publish_holds(
        src, rows([P, *children[:2]], "s"), person="alice", scope="all"
    )
    assert result["per_source"]["s"] == {"before": 1, "after": 3}
    assert guard(store)["named"] == {"s": 3}


def test_a_guard_file_of_another_list_is_not_used(store):
    queue = make_queue(store)
    seed(queue, {"snap-us-az": [f"{DOC}/p1"]})
    children = [f"{P}/{n}" for n in range(10)]
    src = sources(("s", "unit"))
    queue.publish_holds(src, rows([P, *children], "s"), person="alice", scope="all")
    old = guard(store)
    queue.publish_holds(
        src, rows([P, *children], "s") + rows(OTHERS, "s"),
        person="alice", scope="all",
    )  # fmt: skip
    write_guard(store, old)  # names the list before: 11 of 19
    result = queue.publish_holds(
        src, rows([P, *children], "s") + rows(OTHERS, "s"),
        person="alice", scope="all",
    )  # fmt: skip
    assert result["per_source"]["s"] == {"before": 9, "after": 19}
    assert guard(store)["list_sha256"] == model.holds_list_digest(queue.hold_list())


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
    assert result["per_source"]["s"] == {"before": 1, "after": 1}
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
