"""Published lists in shards (``encode_queue/shards.py``).

GitHub stores a ``createCommitOnBranch`` file of 4.1 MB and refuses one of
8.3 MB; the hold list for every citation is about 12 MB. Known-bad: main
writes each list as one file in one commit and lets a list of up to 25 MB
through, so the hold list cannot be published, and the landed import takes
the attempt list over the size that GitHub stores.
"""

from __future__ import annotations

import base64
import json
import re
import time

import pytest

from axiom_encode.encode_queue import model, shards
from axiom_encode.encode_queue.model import QueueError
from axiom_encode.encode_queue.store import GitHubBranchStore, LocalFileStore
from tests import test_encode_queue as base
from tests import test_encode_queue_attempts as attempts_tests
from tests import test_encode_queue_direct_claims as claims_tests

clock = base.clock
github = base.github
store = base.store
make_queue, seed, claim = base.make_queue, base.seed, base.claim
A, B = base.A, base.B
V1 = base.V1
entry = attempts_tests.entry

SOURCES = {"corpus-holds": {"kind": "queue", "match": "tree"}}


def hold_rows(citations: list[str]) -> list[dict]:
    return [
        {"citation": c, "class": "corpus-text-loss:checkbox", "source": "corpus-holds"}
        for c in citations
    ]


def citations(count: int, jurisdictions: list[str], width: int = 0) -> list[str]:
    pad = "x" * width
    return [
        f"{jurisdictions[n % len(jurisdictions)]}/manual/agency/"
        f"handbook-{n % 40}/section-{n}{pad}/part-{n % 7}"
        for n in range(count)
    ]


def publish(queue, cited: list[str], **kwargs) -> dict:
    return queue.publish_holds(
        SOURCES, hold_rows(cited), person="alice", scope="all", **kwargs
    )


def files(root, name: str = "holds") -> dict[str, int]:
    return {
        f.relative_to(root).as_posix(): f.stat().st_size
        for f in (root / "lists" / name).glob("*.json")
    }


class Recording(LocalFileStore):
    """A local store that records the additions of each commit, and can
    stop (a crash) on the commit that writes a list's index."""

    def __init__(self, *args, crash_on: str | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.payloads: list[int] = []
        self.crash_on = crash_on

    def commit(self, base_revision, changes, message):
        if self.crash_on is not None and self.crash_on in changes:
            raise RuntimeError("the machine stopped")
        self.payloads.append(
            sum(
                shards.text_bytes(model.document_text(d))
                for d in changes.values()
                if d is not None
            )
        )
        return super().commit(base_revision, changes, message)


def plant(root, name: str, number: int, shard: dict, *, rows: int | None = None):
    """Put ``shard`` in place of shard ``number`` of the list ``name``, with
    an index that names its digest (a hand edit that the digest check
    alone does not catch)."""

    index_file = root / "lists" / f"{name}.json"
    index = json.loads(index_file.read_text())
    text = model.document_text(shard)
    sha = shards.digest(text)
    path = shards.shard_path(name, shard["jurisdiction"], shard["part"], sha)
    (root / path).write_text(text)
    item = index["shards"][number]
    index["rows"] += (len(shard["rows"]) if rows is None else rows) - item["rows"]
    item.update(
        path=path, sha256=sha, rows=len(shard["rows"]) if rows is None else rows
    )
    index_file.write_text(model.document_text(index))


# ------------------------------------------------------------- known-bad


def test_a_missing_shard_refuses_the_whole_list(tmp_path, clock):
    local = LocalFileStore(tmp_path / "q", clock=clock)
    queue = make_queue(local)
    seed(queue, {"snap-us-az": [A]})
    publish(queue, ["us-tx/manual/hhsc/a", "us-nc/manual/b/c"])
    index = json.loads((tmp_path / "q" / "lists" / "holds.json").read_text())
    assert index["schema"] == shards.INDEX_SCHEMA and index["rows"] == 2
    assert [s["jurisdiction"] for s in index["shards"]] == ["us-nc", "us-tx"]
    (tmp_path / "q" / index["shards"][1]["path"]).unlink()
    with pytest.raises(model.DamagedHoldsError, match="is missing"):
        claim(queue)
    assert "is missing" in queue.status()["holds"]["damaged"]


def test_a_shard_with_other_bytes_refuses_the_whole_list(tmp_path, clock):
    """A digest that does not match: the shard was edited in place."""

    local = LocalFileStore(tmp_path / "q", clock=clock)
    queue = make_queue(local)
    seed(queue, {"snap-us-az": [A]})
    publish(queue, ["us-tx/manual/hhsc/a", "us-tx/manual/hhsc/b"])
    path = tmp_path / "q" / files(tmp_path / "q").popitem()[0]
    shard = json.loads(path.read_text())
    shard["rows"].pop()  # a hold taken away by hand
    path.write_text(model.document_text(shard))
    with pytest.raises(model.DamagedHoldsError, match="sha256 differs"):
        claim(queue)


def test_an_index_older_than_its_shard_refuses_the_list(tmp_path, clock):
    """The index names a digest, and the file at that name holds the bytes
    of a later shard (copied over it): refused, never read as the list."""

    local = LocalFileStore(tmp_path / "q", clock=clock)
    queue = make_queue(local)
    seed(queue, {"snap-us-az": [A]})
    publish(queue, ["us-tx/manual/hhsc/a"])
    old_index = (tmp_path / "q" / "lists" / "holds.json").read_text()
    (old_path,) = files(tmp_path / "q")
    publish(queue, ["us-tx/manual/hhsc/a", "us-tx/manual/hhsc/b"])
    (new_path,) = files(tmp_path / "q")
    assert old_path != new_path and not (tmp_path / "q" / old_path).exists()
    (tmp_path / "q" / old_path).write_text((tmp_path / "q" / new_path).read_text())
    (tmp_path / "q" / "lists" / "holds.json").write_text(old_index)
    with pytest.raises(model.DamagedHoldsError, match="sha256 differs"):
        claim(queue)


def test_a_row_count_or_a_row_of_another_jurisdiction_refuses_the_list(tmp_path, clock):
    local = LocalFileStore(tmp_path / "q", clock=clock)
    queue = make_queue(local)
    seed(queue, {"snap-us-az": [A]})
    publish(queue, ["us-tx/manual/hhsc/a", "us-tx/manual/hhsc/b"])
    root = tmp_path / "q"
    shard = json.loads((root / next(iter(files(root)))).read_text())
    plant(root, "holds", 0, shard, rows=1)
    with pytest.raises(model.DamagedHoldsError, match="has 2 rows, not 1"):
        claim(queue)
    shard["rows"][1] = {**shard["rows"][1], "citation": "us-nc/manual/b/c"}
    plant(root, "holds", 0, shard)
    with pytest.raises(model.DamagedHoldsError, match="outside jurisdiction us-tx"):
        claim(queue)


def test_a_file_over_the_guard_is_refused_to_write_and_to_read(tmp_path, clock):
    local = LocalFileStore(tmp_path / "q", clock=clock)
    queue = make_queue(local)
    seed(queue, {"snap-us-az": [A]})
    big = {"schema": "x", "rows": ["y" * 100] * 41_000}
    snapshot = local.snapshot()
    with pytest.raises(QueueError, match="over the file limit of 4,000,000"):
        local.commit(snapshot.revision, {"other/big.json": big}, "big")
    half = {"schema": "x", "rows": ["y" * 100] * 22_000}
    with pytest.raises(QueueError, match="over the limit of 4,000,000 per commit"):
        local.commit(snapshot.revision, {"a.json": half, "b.json": half}, "two")
    # A shard over the guard, put there by hand with a matching digest.
    publish(queue, ["us-tx/manual/hhsc/a"])
    root = tmp_path / "q"
    shard = json.loads((root / next(iter(files(root)))).read_text())
    shard["rows"] = hold_rows(citations(24_000, ["us-tx"], width=40))
    assert shards.text_bytes(model.document_text(shard)) > shards.MAX_FILE_BYTES
    plant(root, "holds", 0, shard)
    with pytest.raises(model.DamagedHoldsError, match="over the file limit"):
        claim(queue)


def test_a_jurisdiction_over_3_mb_splits_into_parts_the_same_way_each_time(
    tmp_path, clock
):
    cited = citations(40_000, ["us-ca"], width=10) + ["us-nc/manual/b/c"]
    document = {"schema": "s", "holds": hold_rows(sorted(cited))}
    index, written = shards.split("holds", document, "holds")
    again = shards.split("holds", json.loads(json.dumps(document)), "holds")
    assert (index, written) == again
    names = [e["path"] for e in index["shards"]]
    assert [re.sub(r"\.[0-9a-f]{16}\.json$", "", n) for n in names] == [
        "lists/holds/us-ca", "lists/holds/us-ca.1", "lists/holds/us-ca.2",
        "lists/holds/us-nc",
    ]  # fmt: skip
    sizes = [shards.text_bytes(model.document_text(d)) for d in written.values()]
    assert max(sizes) <= shards.MAX_SHARD_BYTES and sum(sizes) > 6_000_000
    # Joined in the order of the index, the shards are the list.
    texts = {p: model.document_text(d) for p, d in written.items()}
    assert shards.join("holds", index, "holds", texts.get) == document
    # Through a store: the same list again writes nothing.
    local = Recording(tmp_path / "q", clock=clock)
    queue = make_queue(local)
    seed(queue, {"snap-us-az": [A]})
    publish(queue, cited)
    stored = queue.hold_list()
    stored_index, stored_files = shards.split("holds", stored, "holds")
    assert sorted(files(tmp_path / "q")) == sorted(stored_files)
    assert [e["part"] for e in stored_index["shards"]] == [0, 1, 2, 0]
    assert len(stored["holds"]) == len(cited)
    commits = len(local.payloads)
    assert publish(queue, cited)["changed"] is False
    assert len(local.payloads) == commits


def test_a_stop_between_the_shards_and_the_index_keeps_the_old_list(tmp_path, clock):
    """The shards go first, in their own commits; a stop before the index
    leaves the old index and its shards, which read as before. Shards that
    no index names change nothing, and the next publish uses them."""

    local = Recording(tmp_path / "q", clock=clock)
    queue = make_queue(local)
    seed(queue, {"snap-us-az": [A, f"{B}/x"]})
    publish(queue, [A])
    before = queue.hold_list()
    old = files(tmp_path / "q")
    local.crash_on = "lists/holds.json"
    big = citations(26_000, ["us-tx", "us-nc"], width=10) + [B]
    with pytest.raises(RuntimeError, match="stopped"):
        publish(queue, big)
    written = files(tmp_path / "q")
    assert set(old) < set(written) and len(written) > len(old) + 1
    # Every reader still sees the old list, whole.
    reader = make_queue(LocalFileStore(tmp_path / "q", clock=clock))
    assert reader.hold_list() == before
    assert [x["citation"] for x in claim(reader)] == [f"{B}/x"]
    # The next publish writes no shard again: only the index (and the
    # deletion of the old shard).
    local.crash_on = None
    local.payloads.clear()
    assert publish(queue, big)["changed"] is True
    assert len(local.payloads) == 1 and local.payloads[0] < 100_000
    assert not set(old) & set(files(tmp_path / "q"))
    assert len(queue.hold_list()["holds"]) == len(big)


def test_lists_of_the_real_size_round_trip_in_commits_of_at_most_4_mb(
    tmp_path, clock, github
):
    """About 50,000 holds and 34,000 attempts (the landed import), synthetic,
    through the local store and the GitHub store, then read back through a
    new reader of each."""

    payloads: list[int] = []

    def api(method, path, payload):
        if path == "graphql":
            changes = payload["variables"]["input"]["fileChanges"]["additions"]
            payloads.append(sum(len(base64.b64decode(a["contents"])) for a in changes))
        return github(method, path, payload)

    jurisdictions = [f"us-{a}{b}" for a in "abcdefg" for b in "aeiou"] + ["us"]
    held = citations(50_000, jurisdictions)
    tried = sorted(citations(34_000, jurisdictions[::-1], width=3))
    stores = {
        "local": Recording(tmp_path / "q", clock=clock),
        "github": GitHubBranchStore(
            "example/repo", api=api, sleep=lambda _seconds: None
        ),
    }
    for label, backend in stores.items():
        started = time.monotonic()
        queue = make_queue(backend)
        seed(queue, {"snap-us-az": [A]})
        assert publish(queue, held)["holds"] == 50_000
        attempts = [entry(c, "refused", V1, source="rulespec-main") for c in tried]
        result = attempts_tests.publish(queue, attempts, scope="all")
        assert result["attempts"] == 34_000
        commits = payloads if label == "github" else backend.payloads
        assert commits and max(commits) <= shards.MAX_COMMIT_BYTES, label
        reader = make_queue(
            backend
            if label == "github"
            else LocalFileStore(tmp_path / "q", clock=clock)
        )
        assert [h["citation"] for h in reader.hold_list()["holds"]] == sorted(held)
        assert len(reader.attempt_list()["attempts"]) == 34_000
        assert reader.check(held[9])["free"] is False
        assert time.monotonic() - started < 240, label
    for size in files(tmp_path / "q").values():
        assert size <= shards.MAX_SHARD_BYTES
    assert max(files(tmp_path / "q", "attempts").values()) <= shards.MAX_SHARD_BYTES


def test_an_older_reader_refuses_the_index_and_never_reads_part_of_a_list(
    tmp_path, clock
):
    """Code before shards validates ``lists/<name>.json`` as the whole list:
    the index fails that check, so the older code counts the list as
    damaged and claims nothing (it never reads the shards)."""

    local = LocalFileStore(tmp_path / "q", clock=clock)
    queue = make_queue(local)
    claims_tests.seed_open(queue, {"snap-us-az": [A]})
    publish(queue, [B])
    attempts_tests.publish(queue, [entry(f"{B}/x")], scope="all")
    claims_tests.direct(queue, "us-tx/manual/hhsc/a")
    snapshot = local.snapshot()
    for name, validate in (
        ("holds", model.validate_holds),
        ("attempts", model.validate_attempts),
        ("direct_claims", model.validate_claims),
    ):
        index = snapshot.read(model.list_doc(name))
        assert shards.is_index(index)
        with pytest.raises(QueueError):
            validate(index)  # what the older code runs on this file


def test_a_lost_shard_of_the_direct_claims_refuses_claims_and_the_export(
    tmp_path, clock
):
    """The list of direct claims (up to 50,000 entries of 650 to 1,150
    bytes, so 30 to 58 MB) takes the same path; one claim is still one
    commit."""

    local = Recording(tmp_path / "q", clock=clock)
    queue = make_queue(local)
    claims_tests.seed_open(queue, {"snap-us-az": [A]})
    local.payloads.clear()
    claims_tests.direct(queue, "us-tx/manual/hhsc/a")
    assert len(local.payloads) == 1
    (path,) = files(tmp_path / "q", "direct_claims")
    (tmp_path / "q" / path).unlink()
    with pytest.raises(model.DamagedClaimsError, match="is missing"):
        claim(queue)
    with pytest.raises(model.DamagedClaimsError):
        queue.central_attempts()
    with pytest.raises(model.DamagedClaimsError):
        claims_tests.direct(queue, "us-nc/manual/b/c")


def test_the_git_fetch_reader_joins_the_same_shards(tmp_path, clock):
    store_dir = tmp_path / "q"
    queue = make_queue(LocalFileStore(store_dir, clock=clock))
    seed(queue, {"snap-us-az": [A]})
    publish(queue, ["us-tx/manual/hhsc/a", "us-nc/manual/b/c"])
    repo = attempts_tests.state_branch(tmp_path, store_dir)
    from axiom_encode.encode_queue.store import GitFetchStore

    reader = make_queue(
        GitFetchStore(
            repo.as_uri(), "central-queue-state", cache_dir=tmp_path / "cache"
        )
    )
    assert reader.hold_list() == queue.hold_list()


def test_a_hand_edited_index_never_makes_a_write_delete_another_file(tmp_path, clock):
    local = LocalFileStore(tmp_path / "q", clock=clock)
    queue = make_queue(local)
    seed(queue, {"snap-us-az": [A]})
    publish(queue, ["us-tx/manual/hhsc/a"])
    index_file = tmp_path / "q" / "lists" / "holds.json"
    index = json.loads(index_file.read_text())
    index["shards"].append({**index["shards"][0], "path": "packages.json"})
    index_file.write_text(model.document_text(index))
    assert shards.referenced("holds", index) == {index["shards"][0]["path"]}
    with pytest.raises(model.DamagedHoldsError):
        claim(queue)
    publish(queue, ["us-tx/manual/hhsc/b"], repair=True)
    assert (tmp_path / "q" / "packages.json").exists()
    assert [h["citation"] for h in queue.hold_list()["holds"]] == [
        "us-tx/manual/hhsc/b"
    ]
