"""Placing verified corpus release artifacts in a lock-file corpus checkout."""

from __future__ import annotations

import errno
import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import urllib.error
from contextlib import nullcontext
from datetime import UTC, datetime
from email.message import Message
from itertools import permutations
from pathlib import Path, PurePosixPath

import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

from axiom_encode import corpus_materialize as cm
from axiom_encode.corpus_release import (
    CorpusReleaseObjectError,
    VerifiedReleaseArtifact,
    verify_pinned_release_object_content,
)
from axiom_encode.corpus_resolver import (
    CorpusLayoutError,
    CorpusResolutionError,
    LocalCorpusRelease,
    UnmaterializedCorpusReleaseError,
    resolve_local_corpus_source,
)
from axiom_encode.encode_queue import kit
from tests.environment_assertions import Names, changed_names, hides_environment
from tests.process_limits import HANG_TIMEOUT_SECONDS
from tests.release_object_fixtures import (
    TEST_RELEASE_PUBLIC_KEY,
    write_test_release_object,
)

GIT = shutil.which("git")
needs_git = pytest.mark.skipif(GIT is None, reason="git is required")
RELEASE = "test-release"
VERSION = "2026-01-02-title-7"
CITATION = "us/statute/7/2014/e"
BODY = "The standard deduction is $198."
PROVISIONS = f"data/corpus/provisions/us/statute/{VERSION}.jsonl"
INVENTORY = f"data/corpus/inventory/us/statute/{VERSION}.json"
STATUTE = ("us", "statute", VERSION)
# A second scope in another jurisdiction x document class: the resolver reads
# every release scope of the bucket it is asked about, and only those.
REG_VERSION = "2026-01-02-7-cfr-273"
REG_CITATION = "us/regulation/7/273/9"
REG_BODY = "Income eligibility standards apply to every household."
REG_PROVISIONS = f"data/corpus/provisions/us/regulation/{REG_VERSION}.jsonl"
REGULATION = ("us", "regulation", REG_VERSION)
SCOPE_TEXT = {STATUTE: (CITATION, BODY), REGULATION: (REG_CITATION, REG_BODY)}


@pytest.fixture(autouse=True)
def _isolated_environment(tmp_path_factory, monkeypatch):
    """Keep the real cache, R2 credentials and fetch switches out of every test."""

    home = tmp_path_factory.mktemp("home")
    monkeypatch.setenv("HOME", str(home))
    for name in (
        cm.CACHE_ENV,
        cm.NO_FETCH_ENV,
        "R2_ACCESS_KEY_ID",
        "R2_SECRET_ACCESS_KEY",
        "R2_ENDPOINT",
        "R2_ACCOUNT_ID",
    ):
        monkeypatch.delenv(name, raising=False)
    cm._PRUNED_STAGING_DIRECTORIES.clear()


# ---------------------------------------------------------------- fakes


def _artifact(
    path: str, data: bytes, cls: str = "provisions"
) -> VerifiedReleaseArtifact:
    return VerifiedReleaseArtifact(
        cls,
        path,
        hashlib.sha256(data).hexdigest(),
        len(data),
        1 if cls == "provisions" else None,
    )


class FakeSource:
    """Serves bytes by sha256 with a scripted behavior per artifact."""

    def __init__(self, label: str, behaviors: dict[str, tuple[str, bytes]]):
        self.label = label
        self.behaviors = behaviors
        self.opened: list[str] = []

    def open(self, artifact):
        self.opened.append(artifact.path)
        kind, data = self.behaviors.get(artifact.sha256, ("absent", b""))
        if kind == "absent":
            return None
        if kind == "raises":
            raise cm.SourceError("scripted failure")
        if kind == "correct":
            payload = data
        elif kind == "wrong_bytes":
            payload = bytes(b ^ 0xFF for b in data) if data else b"x"
        elif kind == "truncated":
            payload = data[:-1]
        elif kind == "oversized":
            payload = data + b"!"
        else:  # pragma: no cover - test bug
            raise AssertionError(kind)
        return iter([payload[i : i + 7] for i in range(0, len(payload), 7)] or [b""])


def _factory(*sources):
    return lambda: nullcontext(list(sources))


def _no_sources():
    raise AssertionError("sources must not be opened when nothing is to be placed")


def _leftovers(root: Path) -> list[Path]:
    """Files in the staging directory, and hidden or temporary files in a scope.

    A completed pass leaves none; axiom-corpus's `corpus lock` refuses a
    scope holding a hidden or `.corpus-fetch-` file.
    """

    corpus = root / "data" / "corpus"
    if not corpus.is_dir():
        return []
    return sorted(
        path
        for path in corpus.rglob("*")
        if not path.is_dir()
        and (
            path.relative_to(corpus).parts[0] == ".corpus-fetch-tmp"
            or path.name.startswith(".")
            or path.name.endswith(".part")
            or cm.FETCH_TEMP_MARKER in path.name
        )
    )


def _files(root: Path) -> list[Path]:
    """Every file under ``root/data``: none after a pass that placed nothing."""

    data = root / "data"
    return sorted(p for p in data.rglob("*") if not p.is_dir()) if data.is_dir() else []


# ------------------------------------------------------------- lock files


def _lock_bytes(lock_path: PurePosixPath, entries: list[dict[str, object]]) -> bytes:
    """Canonical lock bytes, laid out as axiom-corpus's serialize_lock writes them."""

    header = [
        f'  "schema_version": {json.dumps(cm.LOCK_SCHEMA_VERSION)},',
        f'  "jurisdiction": {json.dumps(lock_path.parts[-3])},',
        f'  "document_class": {json.dumps(lock_path.parts[-2])},',
        f'  "version": {json.dumps(lock_path.stem)},',
        '  "files": [',
    ]
    body = ",\n".join(
        "    " + json.dumps(entry, ensure_ascii=True, separators=(", ", ": "))
        for entry in sorted(entries, key=lambda entry: str(entry["path"]))
    )
    return ("{\n" + "\n".join(header) + "\n" + body + "\n  ]\n}\n").encode("ascii")


def _write_locks(
    root: Path,
    pins: dict[str, bytes | tuple[str, int]],
    blobs: dict[str, str] | None = None,
) -> None:
    """Write (replace) the scope locks of ``pins``: path -> bytes or (sha256, size)."""

    by_lock: dict[PurePosixPath, list[dict[str, object]]] = {}
    for path, pinned in pins.items():
        if isinstance(pinned, bytes):
            sha256, size = hashlib.sha256(pinned).hexdigest(), len(pinned)
        else:
            sha256, size = pinned
        entry: dict[str, object] = {"path": path, "sha256": sha256, "size": size}
        if blobs and path in blobs:
            entry["git_blob"] = blobs[path]
        lock_path = cm.lock_path_for(path)
        assert lock_path is not None, path
        by_lock.setdefault(lock_path, []).append(entry)
    for lock_path, entries in by_lock.items():
        target = root / lock_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(_lock_bytes(lock_path, entries))


def _repin(root: Path, path: str, data: bytes) -> None:
    """Point one existing lock entry at other bytes, as a re-ingest does."""

    lock_path = cm.lock_path_for(path)
    payload = json.loads((root / lock_path).read_bytes())
    for entry in payload["files"]:
        if entry["path"] == path:
            entry["sha256"] = hashlib.sha256(data).hexdigest()
            entry["size"] = len(data)
            entry.pop("git_blob", None)
    (root / lock_path).write_bytes(_lock_bytes(lock_path, payload["files"]))


# Bytes axiom-corpus's own `serialize_lock` wrote (corpus/out-of-git at
# ebec4224, src/axiom_corpus/corpus/corpus_locks.py) for these entries.
AXIOM_CORPUS_LOCK_PATH = PurePosixPath(f".axiom/corpus-locks/us/statute/{VERSION}.json")
AXIOM_CORPUS_LOCK_ENTRIES = [
    (f"data/corpus/coverage/us/statute/{VERSION}.json", b"{}\n", None),
    (f"data/corpus/inventory/us/statute/{VERSION}.json", b"{}\n", "a" * 40),
    (PROVISIONS, b'{"row": 1}\n', "b" * 40),
    (
        f"data/corpus/sources/us/statute/{VERSION}/a/source.html",
        b"<html></html>\n",
        None,
    ),
]
AXIOM_CORPUS_LOCK = b"""{
  "schema_version": "axiom-corpus/corpus-lock/v1",
  "jurisdiction": "us",
  "document_class": "statute",
  "version": "2026-01-02-title-7",
  "files": [
    {"path": "data/corpus/coverage/us/statute/2026-01-02-title-7.json", "sha256": "ca3d163bab055381827226140568f3bef7eaac187cebd76878e0b63e9e442356", "size": 3},
    {"path": "data/corpus/inventory/us/statute/2026-01-02-title-7.json", "sha256": "ca3d163bab055381827226140568f3bef7eaac187cebd76878e0b63e9e442356", "size": 3, "git_blob": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"},
    {"path": "data/corpus/provisions/us/statute/2026-01-02-title-7.jsonl", "sha256": "e321f5d57c4844eb66b8b6b82c2049cbefcc7f6d9775eb37d6e42117b6c08173", "size": 11, "git_blob": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"},
    {"path": "data/corpus/sources/us/statute/2026-01-02-title-7/a/source.html", "sha256": "b0693dc92f76e08bf1485b3dd9b514a2e31dfd6f39422a6b60edb722671dc98f", "size": 14}
  ]
}
"""


def test_lock_reader_agrees_with_axiom_corpus_serialize_lock():
    expected = {
        path: cm.LockEntry(hashlib.sha256(data).hexdigest(), len(data), blob)
        for path, data, blob in AXIOM_CORPUS_LOCK_ENTRIES
    }
    assert cm._parse_scope_lock(AXIOM_CORPUS_LOCK, AXIOM_CORPUS_LOCK_PATH) == expected
    entries = []
    for path, data, blob in AXIOM_CORPUS_LOCK_ENTRIES:
        entry = {
            "path": path,
            "sha256": hashlib.sha256(data).hexdigest(),
            "size": len(data),
        }
        if blob:
            entry["git_blob"] = blob
        entries.append(entry)
    # The test helper writes byte-for-byte what axiom-corpus writes.
    assert _lock_bytes(AXIOM_CORPUS_LOCK_PATH, entries) == AXIOM_CORPUS_LOCK


# ------------------------------------------------------------ unit tests


def test_first_verifying_source_wins_and_bad_sources_are_skipped(tmp_path):
    data = b'{"citation_path": "x"}\n'
    art = _artifact(PROVISIONS, data)
    _write_locks(tmp_path, {PROVISIONS: data})
    bad = FakeSource("bad", {art.sha256: ("wrong_bytes", data)})
    good = FakeSource("good", {art.sha256: ("correct", data)})
    later = FakeSource("later", {art.sha256: ("correct", data)})

    report = cm.materialize_release_artifacts(
        tmp_path, [art], sources=_factory(bad, good, later)
    )

    assert report.ok and report.materialized == {PROVISIONS: "good"}
    placed = tmp_path / PROVISIONS
    assert placed.read_bytes() == data
    assert placed.is_file() and not placed.is_symlink()
    assert placed.stat().st_nlink == 1
    assert later.opened == []
    assert _leftovers(tmp_path) == []


def test_unverified_bytes_are_never_placed(tmp_path):
    data = b"row\n"
    art = _artifact(PROVISIONS, data)
    _write_locks(tmp_path, {PROVISIONS: data})
    sources = [
        FakeSource("a", {art.sha256: ("wrong_bytes", data)}),
        FakeSource("b", {art.sha256: ("truncated", data)}),
        FakeSource("c", {art.sha256: ("oversized", data)}),
        FakeSource("d", {art.sha256: ("raises", data)}),
        FakeSource("e", {}),
    ]

    report = cm.materialize_release_artifacts(
        tmp_path, [art], sources=_factory(*sources)
    )

    assert not report.ok
    reason = report.failed[PROVISIONS]
    for label in "abcde":
        assert f"{label}:" in reason
    assert "sha256 does not match" in reason
    assert "more than" in reason
    # No file, and no scope directory the attempt made; staging stays, empty.
    assert _files(tmp_path) == []
    assert not (tmp_path / "data" / "corpus" / "provisions").exists()
    assert (tmp_path / cm.FETCH_TEMP_DIR).is_dir()


def test_a_modified_file_the_lock_pins_is_left_untouched(tmp_path):
    data = b"release bytes\n"
    art = _artifact(PROVISIONS, data)
    _write_locks(tmp_path, {PROVISIONS: data})
    target = tmp_path / PROVISIONS
    target.parent.mkdir(parents=True)
    target.write_bytes(b"local edit\n")

    report = cm.materialize_release_artifacts(tmp_path, [art], sources=_no_sources)

    # Not a failure: the lock pins the release's bytes, the file is an edit.
    assert report.ok and "left untouched" in report.modified[PROVISIONS]
    assert "not yet locked" in report.modified[PROVISIONS]
    assert target.read_bytes() == b"local edit\n"


def test_present_files_open_no_source(tmp_path):
    """A present file is checked by size; no lock is needed to leave it alone."""

    data = b"row\n"
    art = _artifact(PROVISIONS, data)
    target = tmp_path / PROVISIONS
    target.parent.mkdir(parents=True)
    target.write_bytes(data)

    report = cm.materialize_release_artifacts(tmp_path, [art], sources=_no_sources)

    assert report.ok and report.present == [PROVISIONS] and not report.materialized


def test_verify_hashes_present_files(tmp_path):
    data = b"row one\n"
    art = _artifact(PROVISIONS, data)
    _write_locks(tmp_path, {PROVISIONS: data})
    target = tmp_path / PROVISIONS
    target.parent.mkdir(parents=True)
    target.write_bytes(b"row two\n")  # same size, other bytes

    assert cm.materialize_release_artifacts(tmp_path, [art], sources=_no_sources).ok
    report = cm.materialize_release_artifacts(
        tmp_path, [art], sources=_no_sources, verify=True
    )
    assert "sha256 differs" in report.modified[PROVISIONS]
    assert target.read_bytes() == b"row two\n"


def test_symlinked_directory_on_the_path_is_refused(tmp_path):
    root = tmp_path / "corpus"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (root / "data" / "corpus").mkdir(parents=True)
    (root / "data" / "corpus" / "provisions").symlink_to(elsewhere)
    data = b"row\n"
    art = _artifact(PROVISIONS, data)
    _write_locks(root, {PROVISIONS: data})

    report = cm.materialize_release_artifacts(
        root, [art], sources=_factory(FakeSource("s", {art.sha256: ("correct", data)}))
    )

    assert "symlink" in report.failed[PROVISIONS]
    assert list(elsewhere.rglob("*")) == []


def test_symlinked_destination_is_refused(tmp_path):
    data = b"row\n"
    art = _artifact(PROVISIONS, data)
    target = tmp_path / PROVISIONS
    target.parent.mkdir(parents=True)
    outside = tmp_path / "outside.jsonl"
    outside.write_bytes(data)
    target.symlink_to(outside)

    report = cm.materialize_release_artifacts(tmp_path, [art], sources=_no_sources)

    assert "symlink" in report.failed[PROVISIONS]


@pytest.mark.parametrize(
    "path",
    [
        "data/corpus/provisions/../x/y.jsonl",
        "data/corpus/other/us/statute/v.jsonl",
        "corpus/provisions/us/statute/v.jsonl",
        "data/corpus/provisions/us/statute/v\n.jsonl",
        "data/corpus/provisions//statute/v.jsonl",
    ],
)
def test_noncanonical_artifact_paths_are_refused(tmp_path, path):
    art = _artifact(path, b"x")
    report = cm.materialize_release_artifacts(tmp_path, [art], sources=_no_sources)
    assert "non-canonical" in report.failed[path]


def test_sources_artifacts_are_never_placed(tmp_path):
    """axiom-corpus fetches a scope's sources directory all or nothing."""

    path = f"data/corpus/sources/us/statute/{VERSION}/a/source.html"
    data = b"<html></html>\n"
    art = _artifact(path, data, "sources")
    _write_locks(tmp_path, {path: data})

    report = cm.materialize_release_artifacts(tmp_path, [art], sources=_no_sources)

    assert "does not place sources" in report.failed[path]
    assert not (tmp_path / "data").exists()


def test_root_must_be_an_absolute_real_directory(tmp_path):
    with pytest.raises(cm.CorpusMaterializationError, match="absolute"):
        cm.materialize_release_artifacts(Path("relative"), [], sources=_no_sources)
    link = tmp_path / "link"
    link.symlink_to(tmp_path)
    with pytest.raises(cm.CorpusMaterializationError, match="real directory"):
        cm.materialize_release_artifacts(link, [], sources=_no_sources)


def _racing(target: Path, written: bytes, data: bytes):
    class Racing:
        label = "racing"

        def open(self, artifact):
            def chunks():
                target.write_bytes(written)  # another process wins the race
                yield data

            return chunks()

    return Racing()


def test_concurrent_writer_with_the_same_file_is_accepted(tmp_path):
    data = b"row\n"
    art = _artifact(PROVISIONS, data)
    _write_locks(tmp_path, {PROVISIONS: data})
    target = tmp_path / PROVISIONS

    report = cm.materialize_release_artifacts(
        tmp_path, [art], sources=_factory(_racing(target, data, data))
    )

    assert report.ok and target.read_bytes() == data
    assert _leftovers(tmp_path) == []


@pytest.mark.parametrize("written", [b"different\n", b"ROW\n"])
def test_concurrent_writer_with_other_bytes_fails_closed(tmp_path, written):
    data = b"row\n"
    art = _artifact(PROVISIONS, data)
    _write_locks(tmp_path, {PROVISIONS: data})
    target = tmp_path / PROVISIONS

    report = cm.materialize_release_artifacts(
        tmp_path, [art], sources=_factory(_racing(target, written, data))
    )

    # Another size, or the same size with other bytes: never accepted as placed.
    assert "left untouched" in report.modified[PROVISIONS]
    assert not report.materialized
    assert target.read_bytes() == written
    assert _leftovers(tmp_path) == []


def test_unwritable_destination_is_reported_not_raised(tmp_path):
    data = b"row\n"
    art = _artifact(PROVISIONS, data)
    _write_locks(tmp_path, {PROVISIONS: data})
    parent = (tmp_path / PROVISIONS).parent
    parent.mkdir(parents=True)
    parent.chmod(0o555)
    try:
        report = cm.materialize_release_artifacts(
            tmp_path,
            [art],
            sources=_factory(FakeSource("s", {art.sha256: ("correct", data)})),
        )
    finally:
        parent.chmod(0o755)
    assert "cannot link verified bytes into place" in report.failed[PROVISIONS]
    assert not (tmp_path / PROVISIONS).exists()
    assert _leftovers(tmp_path) == []


def test_source_failing_mid_stream_falls_through_to_the_next(tmp_path):
    data = b"0123456789" * 3
    art = _artifact(PROVISIONS, data)
    _write_locks(tmp_path, {PROVISIONS: data})

    class Broken(io.BytesIO):
        def read(self, size=-1):
            if self.tell() >= 10:
                raise ConnectionResetError("peer reset")
            return super().read(min(size, 10))

    class Flaky:
        label = "flaky"

        def open(self, artifact):
            return cm._iter_handle(Broken(data))

    good = FakeSource("good", {art.sha256: ("correct", data)})
    report = cm.materialize_release_artifacts(
        tmp_path, [art], sources=_factory(Flaky(), good)
    )

    assert report.materialized == {PROVISIONS: "good"}
    assert (tmp_path / PROVISIONS).read_bytes() == data
    assert _leftovers(tmp_path) == []


# ------------------------------------------------------------ lock gate


def test_placement_needs_the_checkout_lock_to_pin_the_release_bytes(tmp_path):
    data = b"release row\n"
    art = _artifact(PROVISIONS, data)
    source = FakeSource("s", {art.sha256: ("correct", data)})

    def run():
        return cm.materialize_release_artifacts(
            tmp_path, [art], sources=_factory(source), release_commit="c" * 40
        )

    report = run()
    assert (
        "has no lock for scope us/statute/2026-01-02-title-7"
        in (report.skipped[PROVISIONS])
    )
    _write_locks(tmp_path, {INVENTORY: b"{}\n"})
    assert "does not list this path" in run().skipped[PROVISIONS]
    _write_locks(tmp_path, {PROVISIONS: b"re-ingested row\n", INVENTORY: b"{}\n"})
    report = run()
    reason = report.skipped[PROVISIONS]
    assert "pins other bytes" in reason and "c" * 40 in reason
    # A skip is not a failure, touches nothing and opens no source.
    assert report.ok and not report.materialized and not report.failed
    assert source.opened == []
    assert not (tmp_path / "data").exists()

    _write_locks(tmp_path, {PROVISIONS: data, INVENTORY: b"{}\n"})
    assert run().materialized == {PROVISIONS: "s"}
    assert (tmp_path / PROVISIONS).read_bytes() == data


def test_a_file_the_lock_pins_to_other_bytes_is_skipped_and_kept(tmp_path):
    """A checkout fetched at a later corpus commit: its lock's bytes stay put."""

    release = b"release row\n"
    fetched = b"re-ingested row, longer\n"
    art = _artifact(PROVISIONS, release)
    _write_locks(tmp_path, {PROVISIONS: fetched})
    target = tmp_path / PROVISIONS
    target.parent.mkdir(parents=True)
    target.write_bytes(fetched)

    for verify in (False, True):
        report = cm.materialize_release_artifacts(
            tmp_path, [art], sources=_no_sources, verify=verify
        )
        assert report.ok and "pins other bytes" in report.skipped[PROVISIONS]
        assert target.read_bytes() == fetched


def _mutated_lock(mutate) -> bytes:
    data = b"row\n"
    lock_path = cm.lock_path_for(PROVISIONS)
    payload = json.loads(
        _lock_bytes(
            lock_path,
            [
                {
                    "path": PROVISIONS,
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "size": len(data),
                }
            ],
        )
    )
    return mutate(payload)


def _dump(payload) -> bytes:
    return json.dumps(payload).encode()


def _with(**changes):
    return lambda payload: _dump({**payload, **changes})


def _with_entry(**changes):
    return lambda payload: _dump(
        {**payload, "files": [{**payload["files"][0], **changes}]}
    )


@pytest.mark.parametrize(
    ("mutate", "reason"),
    [
        (
            _with(schema_version="axiom-corpus/corpus-lock/v2"),
            "unsupported lock schema",
        ),
        (_with(jurisdiction="uk"), "scope does not match"),
        (_with(version="2026-01-03-title-7"), "scope does not match"),
        (_with(files=[]), "non-empty list"),
        (_with(files={}), "non-empty list"),
        (_with(extra=1), "lock keys"),
        (lambda p: _dump({k: v for k, v in p.items() if k != "version"}), "lock keys"),
        (lambda p: _dump({**p, "files": p["files"] * 2}), "lists a path twice"),
        (
            _with_entry(path=f"data/corpus/provisions/us/statute/{VERSION}x.jsonl"),
            "outside the scope",
        ),
        (_with_entry(size=True), "not a byte count"),
        (_with_entry(size=-1), "not a byte count"),
        (_with_entry(size="4"), "not a byte count"),
        (_with_entry(sha256="A" * 64), "not a sha256"),
        (_with_entry(git_blob="xyz"), "not an object id"),
        (_with_entry(git_blob="a" * 64), "not an object id"),
        (_with_entry(git_blob=None), "not an object id"),
        # Valid content in another layout, as axiom-corpus's parse_lock rejects.
        (_dump, "not in canonical form"),
        (
            lambda p: _lock_bytes(cm.lock_path_for(PROVISIONS), p["files"]).replace(
                b'  "version"', b'  "version": "other",\n  "version"', 1
            ),
            "not in canonical form",
        ),
        (_with_entry(mode="0644"), "each lock entry needs"),
        (lambda p: _dump({**p, "files": ["x"]}), "each lock entry needs"),
        (lambda p: _dump([p]), "lock keys"),
        (lambda p: b"{", "not a valid lock"),
        (lambda p: _dump(p).replace(b"us", "üs".encode()), "not a valid lock"),
        (lambda p: b"[" * 200_000, "not a valid lock"),
    ],
)
def test_an_invalid_lock_pins_nothing(tmp_path, mutate, reason):
    data = b"row\n"
    art = _artifact(PROVISIONS, data)
    lock = tmp_path / cm.lock_path_for(PROVISIONS)
    lock.parent.mkdir(parents=True)
    lock.write_bytes(_mutated_lock(mutate))

    report = cm.materialize_release_artifacts(tmp_path, [art], sources=_no_sources)

    assert reason in report.skipped[PROVISIONS]
    assert report.ok and not (tmp_path / "data").exists()


def test_an_unsorted_lock_or_an_invalid_scope_component_pins_nothing(tmp_path):
    data = b"row\n"
    art = _artifact(PROVISIONS, data)
    _write_locks(tmp_path, {PROVISIONS: data, INVENTORY: b"{}\n"})
    lock = tmp_path / cm.lock_path_for(PROVISIONS)
    lines = lock.read_bytes().decode().split("\n")
    entry_lines = [i for i, line in enumerate(lines) if line.startswith("    {")]
    a, b = entry_lines
    lines[a], lines[b] = lines[b].rstrip(",") + ",", lines[a].rstrip(",")
    lock.write_text("\n".join(lines))
    report = cm.materialize_release_artifacts(tmp_path, [art], sources=_no_sources)
    assert "not in canonical form" in report.skipped[PROVISIONS]

    upper = "data/corpus/provisions/XX/statute/v1.jsonl"
    upper_lock = tmp_path / ".axiom/corpus-locks/XX/statute/v1.json"
    upper_lock.parent.mkdir(parents=True)
    upper_lock.write_bytes(
        _lock_bytes(
            PurePosixPath(".axiom/corpus-locks/XX/statute/v1.json"),
            [
                {
                    "path": upper,
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "size": len(data),
                }
            ],
        )
    )
    report = cm.materialize_release_artifacts(
        tmp_path, [_artifact(upper, data)], sources=_no_sources
    )
    assert "invalid scope component" in report.skipped[upper]
    assert not (tmp_path / "data").exists()


def test_an_indirect_or_oversized_lock_pins_nothing(tmp_path, monkeypatch):
    data = b"row\n"
    art = _artifact(PROVISIONS, data)

    def skipped_because():
        report = cm.materialize_release_artifacts(tmp_path, [art], sources=_no_sources)
        assert not (tmp_path / "data").exists()
        return report.skipped[PROVISIONS]

    real = tmp_path / "real-lock.json"
    _write_locks(tmp_path, {PROVISIONS: data})
    lock = tmp_path / cm.lock_path_for(PROVISIONS)
    real.write_bytes(lock.read_bytes())
    lock.unlink()
    lock.symlink_to(real)
    assert "is a symlink" in skipped_because()

    lock.unlink()
    lock.mkdir()
    assert "not a regular file" in skipped_because()

    lock.rmdir()
    _write_locks(tmp_path, {PROVISIONS: data})
    limit = cm.MAX_LOCK_FILE_BYTES
    monkeypatch.setattr(cm, "MAX_LOCK_FILE_BYTES", 16)
    assert "exceeds 16 bytes" in skipped_because()
    monkeypatch.setattr(cm, "MAX_LOCK_FILE_BYTES", limit)

    locks = tmp_path / ".axiom" / "corpus-locks"
    moved = tmp_path / "moved-locks"
    locks.rename(moved)
    locks.symlink_to(moved)
    assert "is a symlink" in skipped_because()


def test_git_lock_source_reads_only_a_blob_pinned_to_the_release_bytes(tmp_path):
    data = b"row\n"
    art = _artifact(PROVISIONS, data)

    class Store:
        def __init__(self):
            self.opened: list[str] = []

        def open(self, name, size):
            self.opened.append(name)
            return iter([data])

    store = Store()
    assert cm.GitLockBlobSource(store, tmp_path).open(art) is None
    _write_locks(tmp_path, {PROVISIONS: b"other\n"}, {PROVISIONS: "b" * 40})
    assert cm.GitLockBlobSource(store, tmp_path).open(art) is None
    _write_locks(tmp_path, {PROVISIONS: data})
    assert cm.GitLockBlobSource(store, tmp_path).open(art) is None
    _write_locks(tmp_path, {PROVISIONS: data}, {PROVISIONS: "c" * 40})
    assert b"".join(cm.GitLockBlobSource(store, tmp_path).open(art)) == data
    assert store.opened == ["c" * 40]


def test_a_present_file_the_lock_pins_to_other_bytes_is_noted(tmp_path):
    """Same size, other bytes: nothing written, and the reason is kept for reads."""

    release = b"release row\n"
    reingested = b"re-ingest! \n"
    assert len(release) == len(reingested)
    art = _artifact(PROVISIONS, release)
    _write_locks(tmp_path, {PROVISIONS: reingested})
    target = tmp_path / PROVISIONS
    target.parent.mkdir(parents=True)
    target.write_bytes(reingested)

    report = cm.materialize_release_artifacts(
        tmp_path, [art], sources=_no_sources, release_commit="c" * 40
    )

    assert report.present == [PROVISIONS] and report.ok
    assert "present by size, but" in report.notes[PROVISIONS]
    assert "pins other bytes" in report.unplaced[PROVISIONS]
    assert target.read_bytes() == reingested


@pytest.mark.parametrize(
    "bad_path",
    [
        f"data/corpus/sources/us/statute/{VERSION}//a.html",
        f"data/corpus/sources/us/statute/{VERSION}/./a.html",
        f"data/corpus/sources/us/statute/{VERSION}/a/../a.html",
        f"data/corpus/sources/us/statute/{VERSION}/a\\b.html",
        f"data/corpus/sources/us/statute/{VERSION}/a\x01.html",
        f"data/corpus/sources/us/statute/{VERSION}/cafe\u0301.html",
        f"data/corpus/sources/us/statute/{VERSION}/a\u200b.html",
        f"data/corpus/sources/us/statute/{VERSION}/a/",
    ],
)
def test_a_lock_listing_a_noncanonical_path_pins_nothing(tmp_path, bad_path):
    """axiom-corpus's parse_lock rejects the whole lock; so does encode."""

    data = b"row\n"
    art = _artifact(PROVISIONS, data)
    _write_locks(tmp_path, {PROVISIONS: data, bad_path: b"<html></html>\n"})

    report = cm.materialize_release_artifacts(tmp_path, [art], sources=_no_sources)

    assert "not a canonical path" in report.skipped[PROVISIONS]
    assert not (tmp_path / "data").exists()


def test_verify_drops_the_note_for_a_file_holding_the_release_bytes(tmp_path):
    data = b"release row\n"
    art = _artifact(PROVISIONS, data)
    _write_locks(tmp_path, {PROVISIONS: b"re-ingest! \n"})
    target = tmp_path / PROVISIONS
    target.parent.mkdir(parents=True)
    target.write_bytes(data)

    assert (
        PROVISIONS
        in cm.materialize_release_artifacts(tmp_path, [art], sources=_no_sources).notes
    )
    verified = cm.materialize_release_artifacts(
        tmp_path, [art], sources=_no_sources, verify=True
    )
    assert verified.present == [PROVISIONS] and not verified.notes


def test_a_same_size_lock_rewrite_in_one_clock_tick_still_stops_placement(tmp_path):
    """The re-check compares the lock's bytes, not its size and mtime."""

    data = b"release row\n"
    other = b"re-ingest! \n"
    assert len(data) == len(other)
    art = _artifact(PROVISIONS, data)
    _write_locks(tmp_path, {PROVISIONS: data})
    lock = tmp_path / cm.lock_path_for(PROVISIONS)
    before = lock.stat()

    class Repinning:
        label = "repinning"

        def open(self, artifact):
            def chunks():
                yield data
                _repin(tmp_path, PROVISIONS, other)  # same inode, same size
                os.utime(lock, ns=(before.st_atime_ns, before.st_mtime_ns))

            return chunks()

    report = cm.materialize_release_artifacts(
        tmp_path, [art], sources=_factory(Repinning())
    )

    after = lock.stat()
    assert (after.st_ino, after.st_size, after.st_mtime_ns) == (
        before.st_ino,
        before.st_size,
        before.st_mtime_ns,
    )
    assert "during placement" in report.skipped[PROVISIONS]
    assert not (tmp_path / PROVISIONS).exists()


def test_a_lock_that_changes_mid_placement_stops_it(tmp_path):
    data = b"release row\n"
    art = _artifact(PROVISIONS, data)
    _write_locks(tmp_path, {PROVISIONS: data})

    class Repinning:
        label = "repinning"

        def open(self, artifact):
            def chunks():
                yield data
                # A `git pull` lands a re-ingest while the bytes are on the way.
                _repin(tmp_path, PROVISIONS, b"re-ingested row\n")

            return chunks()

    report = cm.materialize_release_artifacts(
        tmp_path, [art], sources=_factory(Repinning())
    )

    assert "during placement" in report.skipped[PROVISIONS]
    assert "pins other bytes" in report.skipped[PROVISIONS]
    assert not (tmp_path / PROVISIONS).exists()
    assert _files(tmp_path) == []


def test_a_scope_directory_another_process_removed_is_made_again(tmp_path):
    data = b"row\n"
    art = _artifact(PROVISIONS, data)
    _write_locks(tmp_path, {PROVISIONS: data})
    parent = (tmp_path / PROVISIONS).parent

    class Removing:
        label = "removing"

        def open(self, artifact):
            def chunks():
                yield data
                parent.rmdir()  # another process's failed attempt rolls back

            return chunks()

    report = cm.materialize_release_artifacts(
        tmp_path, [art], sources=_factory(Removing())
    )

    assert report.materialized == {PROVISIONS: "removing"}
    assert (tmp_path / PROVISIONS).read_bytes() == data
    assert _leftovers(tmp_path) == []


def test_a_failed_attempt_never_pulls_directories_from_a_concurrent_one(tmp_path):
    """B fails while A streams: A still places (staging stays; scope dirs return)."""

    import threading

    data = b"row\n"
    art = _artifact(PROVISIONS, data)
    _write_locks(tmp_path, {PROVISIONS: data})
    b_ensured, a_ensured, b_done = (threading.Event() for _ in range(3))

    class Absent:  # process B: no source holds the bytes
        label = "b"

        def open(self, artifact):
            b_ensured.set()
            assert a_ensured.wait(30)
            return None

    class Slow:  # process A: its source has them, slowly
        label = "a"

        def open(self, artifact):
            a_ensured.set()
            assert b_done.wait(30)
            return iter([data])

    results = {}

    def run(name, source, done=None):
        results[name] = cm.materialize_release_artifacts(
            tmp_path, [art], sources=_factory(source)
        )
        if done is not None:
            done.set()

    first = threading.Thread(target=run, args=("B", Absent(), b_done))
    first.start()
    assert b_ensured.wait(30)  # B has made the directories
    second = threading.Thread(target=run, args=("A", Slow()))
    second.start()
    first.join(60)
    second.join(60)

    assert "b: absent" in results["B"].failed[PROVISIONS]
    assert results["A"].materialized == {PROVISIONS: "a"}
    assert (tmp_path / PROVISIONS).read_bytes() == data
    assert _leftovers(tmp_path) == []


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
def test_an_uninspectable_path_is_reported_not_raised(tmp_path, capsys):
    data = b"row\n"
    art = _artifact(PROVISIONS, data)
    _write_locks(tmp_path, {PROVISIONS: data})
    sealed = tmp_path / "data" / "corpus" / "provisions" / "us"
    sealed.mkdir(parents=True)
    sealed.chmod(0)
    try:
        report = cm.materialize_release_artifacts(tmp_path, [art], sources=_no_sources)
    finally:
        sealed.chmod(0o755)
    assert "cannot inspect" in report.failed[PROVISIONS]


# ------------------------------------------------------------ staging


def test_temporary_bytes_stay_in_the_staging_directory(tmp_path):
    """Mid-stream, the only new file is a marked temporary outside every scope."""

    data = bytes(range(256)) * 4
    art = _artifact(PROVISIONS, data)
    _write_locks(tmp_path, {PROVISIONS: data})
    seen: list[list[str]] = []

    class Probe:
        label = "probe"

        def open(self, artifact):
            def chunks():
                for start in range(0, len(data), 100):
                    yield data[start : start + 100]
                    seen.append(
                        sorted(
                            path.relative_to(tmp_path).as_posix()
                            for path in (tmp_path / "data").rglob("*")
                            if not path.is_dir()
                        )
                    )

            return chunks()

    report = cm.materialize_release_artifacts(
        tmp_path, [art], sources=_factory(Probe())
    )

    assert report.materialized == {PROVISIONS: "probe"}
    assert seen and all(len(files) == 1 for files in seen)
    (temporary,) = {PurePosixPath(files[0]) for files in seen}
    assert temporary.parent == cm.FETCH_TEMP_DIR
    assert temporary.name.startswith(cm.FETCH_TEMP_MARKER)
    assert _leftovers(tmp_path) == []
    assert (tmp_path / PROVISIONS).stat().st_nlink == 1


_KILLED_CHILD = r"""
import sys
from contextlib import nullcontext
from pathlib import Path

from axiom_encode import corpus_materialize as cm
from axiom_encode.corpus_release import VerifiedReleaseArtifact

root, path, sha256, size = Path(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4])


class Stall:
    label = "stall"

    def open(self, artifact):
        def chunks():
            yield b"partial"
            print("streaming", flush=True)
            sys.stdin.readline()  # SIGKILLed while waiting here
            yield b"never"

        return chunks()


cm.materialize_release_artifacts(
    root,
    [VerifiedReleaseArtifact("provisions", path, sha256, size, 1)],
    sources=lambda: nullcontext([Stall()]),
)
"""


@pytest.mark.skipif(not hasattr(signal, "SIGKILL"), reason="needs SIGKILL")
def test_a_killed_placement_leaves_its_temporary_only_in_staging(tmp_path, monkeypatch):
    data = _rows_bytes()
    art = _artifact(PROVISIONS, data)
    _write_locks(tmp_path, {PROVISIONS: data, INVENTORY: b"{}\n"})
    child = subprocess.Popen(
        [
            sys.executable,
            "-c",
            _KILLED_CHILD,
            str(tmp_path),
            PROVISIONS,
            art.sha256,
            str(art.byte_count),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )
    try:
        assert child.stdout.readline() == b"streaming\n"
    finally:
        child.kill()
        child.wait(timeout=HANG_TIMEOUT_SECONDS)
        child.stdin.close()
        child.stdout.close()
    assert child.returncode == -signal.SIGKILL

    # The scope holds nothing `corpus lock` or signing would pick up ...
    assert list((tmp_path / PROVISIONS).parent.iterdir()) == []
    # ... and the leftover sits where axiom-corpus prunes, with its marker.
    (leftover,) = (tmp_path / cm.FETCH_TEMP_DIR).iterdir()
    assert leftover.name.startswith(cm.FETCH_TEMP_MARKER)
    # (Empty or partial: the kill lands before or after a buffered write.)
    assert b"partial".startswith(leftover.read_bytes())

    # The next pass places the file and keeps a fresh leftover ...
    good = FakeSource("good", {art.sha256: ("correct", data)})
    report = cm.materialize_release_artifacts(tmp_path, [art], sources=_factory(good))
    assert report.materialized == {PROVISIONS: "good"}
    assert (tmp_path / PROVISIONS).read_bytes() == data
    assert leftover.exists()
    # ... and a later process deletes it once it is a day old.
    monkeypatch.setattr(cm, "STALE_FETCH_TEMP_SECONDS", -60)
    cm._PRUNED_STAGING_DIRECTORIES.clear()
    inventory = _artifact(INVENTORY, b"{}\n", "inventory")
    report = cm.materialize_release_artifacts(
        tmp_path,
        [inventory],
        sources=_factory(FakeSource("s", {inventory.sha256: ("correct", b"{}\n")})),
    )
    assert report.materialized == {INVENTORY: "s"}
    assert not leftover.exists()


def test_prune_deletes_only_stale_marker_files_once_per_process(tmp_path, monkeypatch):
    staging = tmp_path / "staging"
    staging.mkdir()
    stale = staging / f"{cm.FETCH_TEMP_MARKER}x.jsonl.1.abc"
    stale.write_bytes(b"x")
    other = staging / "keep.txt"
    other.write_bytes(b"k")
    target = tmp_path / "target"
    target.write_bytes(b"t")
    link = staging / f"{cm.FETCH_TEMP_MARKER}link"
    link.symlink_to(target)
    directory = staging / f"{cm.FETCH_TEMP_MARKER}dir"
    directory.mkdir()

    cm._prune_stale_fetch_temporaries(staging)
    assert stale.exists()  # a fresh file is some live placement's
    monkeypatch.setattr(cm, "STALE_FETCH_TEMP_SECONDS", -60)
    cm._prune_stale_fetch_temporaries(staging)
    assert stale.exists()  # once per process and directory
    cm._PRUNED_STAGING_DIRECTORIES.clear()
    cm._prune_stale_fetch_temporaries(staging)
    assert not stale.exists()
    assert other.exists() and link.is_symlink() and directory.is_dir()
    assert target.read_bytes() == b"t"


def test_a_symlinked_staging_directory_is_refused(tmp_path):
    root = tmp_path / "corpus"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (root / "data" / "corpus").mkdir(parents=True)
    (root / cm.FETCH_TEMP_DIR).symlink_to(elsewhere)
    data = b"row\n"
    art = _artifact(PROVISIONS, data)
    _write_locks(root, {PROVISIONS: data})

    report = cm.materialize_release_artifacts(
        root, [art], sources=_factory(FakeSource("s", {art.sha256: ("correct", data)}))
    )

    assert "not a real directory" in report.failed[PROVISIONS]
    assert list(elsewhere.iterdir()) == []
    assert not (root / PROVISIONS).exists()


def _refuse_links(monkeypatch, code: int) -> None:
    @hides_environment
    def link(*_args, **_kwargs):
        raise OSError(code, os.strerror(code))

    monkeypatch.setattr(cm.os, "link", link)


@pytest.mark.skipif(
    cm._rename_noreplace() is None, reason="no no-replace rename on this platform"
)
def test_without_hard_links_a_no_replace_rename_places_the_file(tmp_path, monkeypatch):
    data = b"row\n"
    art = _artifact(PROVISIONS, data)
    inventory = _artifact(INVENTORY, b"{}\n", "inventory")
    _write_locks(tmp_path, {PROVISIONS: data, INVENTORY: b"{}\n"})
    _refuse_links(monkeypatch, errno.EPERM)

    report = cm.materialize_release_artifacts(
        tmp_path,
        [art],
        sources=_factory(FakeSource("s", {art.sha256: ("correct", data)})),
    )

    assert report.materialized == {PROVISIONS: "s"}
    assert (tmp_path / PROVISIONS).read_bytes() == data
    assert (tmp_path / PROVISIONS).stat().st_nlink == 1
    assert _leftovers(tmp_path) == []

    # The rename never replaces a file that appears meanwhile.
    target = tmp_path / INVENTORY
    report = cm.materialize_release_artifacts(
        tmp_path,
        [inventory],
        sources=_factory(_racing(target, b"[1]\n", b"{}\n")),
    )
    assert "left untouched" in report.modified[INVENTORY]
    assert target.read_bytes() == b"[1]\n"
    assert _leftovers(tmp_path) == []


@pytest.mark.parametrize(
    ("code", "rename", "reason"),
    [
        (errno.ENOTSUP, None, "no no-replace rename"),
        (errno.EXDEV, "unused", "different filesystems"),
        (errno.EIO, "unused", "cannot link verified bytes into place"),
    ],
)
def test_placement_that_could_replace_a_file_fails_closed(
    tmp_path, monkeypatch, code, rename, reason
):
    data = b"row\n"
    art = _artifact(PROVISIONS, data)
    _write_locks(tmp_path, {PROVISIONS: data})
    _refuse_links(monkeypatch, code)
    if rename is None:
        monkeypatch.setattr(cm, "_rename_noreplace", lambda: None)

    report = cm.materialize_release_artifacts(
        tmp_path,
        [art],
        sources=_factory(FakeSource("s", {art.sha256: ("correct", data)})),
    )

    assert reason in report.failed[PROVISIONS]
    assert _files(tmp_path) == []
    assert not (tmp_path / PROVISIONS).parent.exists()


def test_a_failed_no_replace_rename_is_reported(tmp_path, monkeypatch):
    data = b"row\n"
    art = _artifact(PROVISIONS, data)
    _write_locks(tmp_path, {PROVISIONS: data})
    _refuse_links(monkeypatch, errno.EMLINK)
    monkeypatch.setattr(
        cm, "_rename_noreplace", lambda: lambda _sf, _s, _tf, _t: errno.EACCES
    )

    report = cm.materialize_release_artifacts(
        tmp_path,
        [art],
        sources=_factory(FakeSource("s", {art.sha256: ("correct", data)})),
    )

    assert "no-replace rename failed" in report.failed[PROVISIONS]
    assert _files(tmp_path) == []
    assert not (tmp_path / PROVISIONS).parent.exists()


def test_fetch_switch_and_lock_detection(tmp_path):
    assert not cm.fetch_disabled({})
    assert not cm.fetch_disabled({cm.NO_FETCH_ENV: "0"})
    assert cm.fetch_disabled({cm.NO_FETCH_ENV: "1"})
    assert not cm.corpus_uses_lock_files(tmp_path)
    (tmp_path / ".axiom").mkdir()
    (tmp_path / ".axiom" / "corpus-locks").symlink_to(tmp_path)
    assert not cm.corpus_uses_lock_files(tmp_path)
    (tmp_path / ".axiom" / "corpus-locks").unlink()
    (tmp_path / ".axiom" / "corpus-locks").mkdir()
    assert cm.corpus_uses_lock_files(tmp_path)


@pytest.mark.parametrize(
    ("path", "lock"),
    [
        (f"data/corpus/provisions/us/statute/{VERSION}.jsonl", VERSION),
        (f"data/corpus/inventory/us/statute/{VERSION}.json", VERSION),
        (f"data/corpus/coverage/us/statute/{VERSION}.json", VERSION),
        (f"data/corpus/sources/us/statute/{VERSION}/a/b.html", VERSION),
        ("data/corpus/provisions/us/statute/v.json", None),
        ("data/corpus/inventory/us/statute/v.jsonl.bak", None),
        ("data/corpus/sources/us/statute/v", None),
        ("data/corpus/provisions/us/statute/.jsonl", None),
        ("data/corpus/anchors/us/statute/v.json", None),
    ],
)
def test_lock_path_for_maps_each_protected_path_to_its_scope_lock(path, lock):
    expected = (
        None if lock is None else cm.LOCK_ROOT / "us" / "statute" / f"{lock}.json"
    )
    assert cm.lock_path_for(path) == expected


def test_content_cache_source(tmp_path, monkeypatch):
    data = b"cached\n"
    art = _artifact(PROVISIONS, data)
    cache = tmp_path / "cache"
    monkeypatch.setenv(cm.CACHE_ENV, str(cache))
    assert cm.ContentCacheSource.from_environment() is None
    obj = cache / "objects" / "sha256" / art.sha256[:2] / art.sha256
    obj.parent.mkdir(parents=True)
    source = cm.ContentCacheSource.from_environment()
    assert source is not None and source.open(art) is None
    obj.write_bytes(data)
    assert b"".join(source.open(art)) == data
    obj.write_bytes(data + b"extra")
    with pytest.raises(cm.SourceError, match="cache object holds"):
        source.open(art)


# ------------------------------------------------------ property tests

BEHAVIORS = ("absent", "correct", "wrong_bytes", "truncated", "oversized", "raises")
_PROPERTY_SETTINGS = settings(
    max_examples=150,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)


@st.composite
def _scenarios(draw):
    count = draw(st.integers(min_value=1, max_value=5))
    payloads = draw(
        st.lists(
            st.binary(min_size=1, max_size=300),
            min_size=count,
            max_size=count,
            unique_by=lambda b: hashlib.sha256(b).hexdigest(),
        )
    )
    source_count = draw(st.integers(min_value=0, max_value=4))
    plan = [
        [draw(st.sampled_from(BEHAVIORS)) for _ in range(source_count)]
        for _ in payloads
    ]
    return payloads, plan


@_PROPERTY_SETTINGS
@given(_scenarios())
def test_property_placed_iff_some_source_verifies(scenario):
    """Fetch fidelity, fail-closed, source order and idempotence, for any sources."""

    payloads, plan = scenario
    with tempfile.TemporaryDirectory() as raw:
        root = Path(raw).resolve()
        artifacts = [
            _artifact(f"data/corpus/provisions/j{i}/statute/v{i}.jsonl", data)
            for i, data in enumerate(payloads)
        ]
        _write_locks(root, {art.path: data for art, data in zip(artifacts, payloads)})
        sources = [
            FakeSource(
                f"s{index}",
                {
                    art.sha256: (plan[a][index], payloads[a])
                    for a, art in enumerate(artifacts)
                },
            )
            for index in range(len(plan[0]))
        ]

        report = cm.materialize_release_artifacts(
            root, artifacts, sources=_factory(*sources)
        )

        for a, art in enumerate(artifacts):
            behaviors = plan[a]
            target = root / art.path
            if "correct" in behaviors:
                assert target.read_bytes() == payloads[a]
                assert report.materialized[art.path] == f"s{behaviors.index('correct')}"
                assert target.stat().st_nlink == 1
            else:
                assert art.path in report.failed
                # A failed placement leaves no file and no directory behind.
                assert not target.exists()
                assert not target.parent.exists()
        assert _leftovers(root) == []
        if not report.materialized:
            assert _files(root) == []
        assert report.selected == len(artifacts)
        assert len(report.materialized) + len(report.failed) == len(artifacts)

        # Idempotence: nothing left to fetch means no source is opened again.
        if report.ok:
            again = cm.materialize_release_artifacts(
                root, artifacts, sources=_no_sources
            )
            assert again.ok and sorted(again.present) == sorted(
                a.path for a in artifacts
            )


LOCK_STATES = ("no_lock", "unlisted", "release", "other_size", "other_bytes")
DESTINATIONS = ("missing", "release", "lock_bytes", "stray")


@st.composite
def _checkouts(draw):
    count = draw(st.integers(min_value=1, max_value=4))
    payloads = draw(
        st.lists(
            st.binary(min_size=1, max_size=64),
            min_size=count,
            max_size=count,
            unique_by=lambda b: hashlib.sha256(b).hexdigest(),
        )
    )
    rows = [
        (
            draw(st.sampled_from(LOCK_STATES)),
            draw(st.sampled_from(DESTINATIONS)),
            draw(st.booleans()),
        )
        for _ in payloads
    ]
    return payloads, rows


@_PROPERTY_SETTINGS
@given(_checkouts(), st.booleans())
def test_property_protected_paths_hold_only_their_lock_bytes(checkout, verify):
    """What axiom-corpus relies on: encode never writes bytes a lock does not pin.

    For any lock (none, not listing the path, pinning the release's bytes,
    pinning other bytes of another or the same size), any file already there
    and any source: a file is placed iff the lock pins the release's bytes,
    the path is empty and a source verifies; an existing file never changes;
    and every artifact is present, placed, skipped or failed as specified.
    """

    payloads, rows = checkout
    with tempfile.TemporaryDirectory() as raw:
        root = Path(raw).resolve()
        artifacts, before, pinned = [], {}, {}
        behaviors: dict[str, tuple[str, bytes]] = {}
        for i, (data, (lock_state, destination, source_ok)) in enumerate(
            zip(payloads, rows)
        ):
            art = _artifact(f"data/corpus/provisions/j{i}/statute/v{i}.jsonl", data)
            artifacts.append(art)
            other = {
                "other_size": data + b"~",
                "other_bytes": bytes(b ^ 0x01 for b in data),
            }.get(lock_state)
            sibling = f"data/corpus/inventory/j{i}/statute/v{i}.json"
            if lock_state == "unlisted":
                _write_locks(root, {sibling: b"{}\n"})
            elif lock_state != "no_lock":
                pinned[art.path] = data if lock_state == "release" else other
                _write_locks(root, {art.path: pinned[art.path], sibling: b"{}\n"})
            existing = {
                "missing": None,
                "release": data,
                "lock_bytes": other if other is not None else data + b"#",
                "stray": data + b"!!",
            }[destination]
            if existing is not None:
                (root / art.path).parent.mkdir(parents=True, exist_ok=True)
                (root / art.path).write_bytes(existing)
                before[art.path] = existing
            behaviors[art.sha256] = ("correct" if source_ok else "wrong_bytes", data)
        source = FakeSource("s", behaviors)

        report = cm.materialize_release_artifacts(
            root, artifacts, sources=_factory(source), verify=verify
        )

        opened = []
        for art, (lock_state, _destination, source_ok) in zip(artifacts, rows):
            target = root / art.path
            existing = before.get(art.path)
            same_size = existing is not None and len(existing) == art.byte_count
            same_bytes = existing is not None and hashlib.sha256(
                existing
            ).hexdigest() == (art.sha256)
            present = same_bytes or (same_size and not verify)
            pins_release = lock_state == "release"
            if existing is not None:
                assert target.read_bytes() == existing  # never replaced
            if present:
                assert art.path in report.present
                # A lock pinning other bytes is noted (unless hashing proved
                # the file holds the release's bytes), never written through.
                assert (art.path in report.notes) == (
                    lock_state in {"other_size", "other_bytes"} and not verify
                )
            elif not pins_release:
                assert "not placed:" in report.skipped[art.path]
                assert target.exists() == (existing is not None)
            elif existing is not None:
                assert "left untouched" in report.modified[art.path]
            else:
                opened.append(art.path)
                if source_ok:
                    assert report.materialized[art.path] == "s"
                    # The contract: placed bytes are the bytes the lock pins.
                    assert target.read_bytes() == pinned[art.path]
                else:
                    assert art.path in report.failed and not target.exists()
        assert source.opened == opened
        assert (
            report.selected
            == len(artifacts)
            == (
                len(report.present)
                + len(report.materialized)
                + len(report.skipped)
                + len(report.modified)
                + len(report.failed)
            )
        )
        assert _leftovers(root) == []


@_PROPERTY_SETTINGS
@given(
    entries=st.dictionaries(
        st.text(alphabet="abcdefghij0123456789-._", min_size=1, max_size=12).filter(
            lambda s: s not in {".", ".."}
        ),
        st.tuples(
            st.binary(max_size=32),
            st.one_of(
                st.none(),
                st.text(alphabet="0123456789abcdef", min_size=40, max_size=40),
            ),
        ),
        min_size=1,
        max_size=6,
    )
)
def test_property_lock_reader_round_trips_canonical_locks(entries):
    lock_path = cm.lock_path_for(PROVISIONS)
    paths = {
        f"data/corpus/sources/us/statute/{VERSION}/{name}": value
        for name, value in entries.items()
    }
    written = []
    for path, (data, blob) in paths.items():
        entry = {
            "path": path,
            "sha256": hashlib.sha256(data).hexdigest(),
            "size": len(data),
        }
        if blob:
            entry["git_blob"] = blob
        written.append(entry)

    parsed = cm._parse_scope_lock(_lock_bytes(lock_path, written), lock_path)

    assert parsed == {
        path: cm.LockEntry(hashlib.sha256(data).hexdigest(), len(data), blob)
        for path, (data, blob) in paths.items()
    }


_SEGMENT = st.text(
    alphabet="abcdefghijklmnopqrstuvwxyz0123456789-.", min_size=1, max_size=12
).filter(lambda s: s not in {".", ".."})


@settings(deadline=None)
@given(j=_SEGMENT, dc=_SEGMENT, v=_SEGMENT, leaf=_SEGMENT)
def test_property_every_scope_file_maps_to_one_lock(j, dc, v, leaf):
    expected = cm.LOCK_ROOT / j / dc / f"{v}.json"
    for path in (
        f"data/corpus/provisions/{j}/{dc}/{v}.jsonl",
        f"data/corpus/inventory/{j}/{dc}/{v}.json",
        f"data/corpus/coverage/{j}/{dc}/{v}.json",
        f"data/corpus/sources/{j}/{dc}/{v}/{leaf}",
        f"data/corpus/sources/{j}/{dc}/{v}/{leaf}/{leaf}",
    ):
        assert cm.lock_path_for(path) == expected


# ---------------------------------------------------------------- SigV4


def test_sigv4_matches_the_aws_s3_get_object_example():
    """AWS S3 SigV4 documentation example: GET Object with a Range header."""

    headers = cm.sigv4_headers(
        "GET",
        "https://examplebucket.s3.amazonaws.com/test.txt",
        access_key_id="AKIAIOSFODNN7EXAMPLE",
        secret_access_key="wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
        now=datetime(2013, 5, 24, tzinfo=UTC),
        region="us-east-1",
        headers={"Range": "bytes=0-9"},
    )

    assert headers["Authorization"] == (
        "AWS4-HMAC-SHA256 "
        "Credential=AKIAIOSFODNN7EXAMPLE/20130524/us-east-1/s3/aws4_request, "
        "SignedHeaders=host;range;x-amz-content-sha256;x-amz-date, "
        "Signature=f0e8bdb87c964420e857bd35b5d6ed310bd44f0170aba48dd91039c6036bdb41"
    )
    assert headers["x-amz-date"] == "20130524T000000Z"


_HEADER_NAME = st.text(
    alphabet="abcdefghijklmnopqrstuvwxyz-", min_size=1, max_size=10
).filter(lambda s: s not in {"host", "x-amz-date", "x-amz-content-sha256"})


@settings(deadline=None)
@given(
    extra=st.dictionaries(
        _HEADER_NAME, st.text(alphabet="abc 123", max_size=10), max_size=4
    ),
    secret=st.text(alphabet="abcdefXYZ/+0123", min_size=1, max_size=20),
)
def test_property_sigv4_ignores_header_case_and_order_but_not_secrets(extra, secret):
    now = datetime(2026, 9, 29, 12, tzinfo=UTC)
    url = "https://acct.r2.cloudflarestorage.com/axiom-corpus/objects/sha256/ab/abc"

    def sign(headers, key=secret):
        return cm.sigv4_headers(
            "GET",
            url,
            access_key_id="k",
            secret_access_key=key,
            now=now,
            headers=headers,
        )["Authorization"]

    reordered = {name.upper(): value for name, value in reversed(list(extra.items()))}
    assert sign(extra) == sign(reordered)
    assert sign(extra) != sign(extra, key=secret + "x")


# ------------------------------------------------------------------ R2


class _Response(io.BytesIO):
    def __init__(self, data: bytes, length: str | None = None):
        super().__init__(data)
        self.headers = Message()
        if length is not None:
            self.headers["Content-Length"] = length


class _ChunkedResponse(_Response):
    """A response http.client framed by its chunks; it ignores Content-Length."""

    chunked = True


class _Socket:
    def __init__(self, raw: bytes):
        self._file = io.BytesIO(raw)

    def makefile(self, mode, *args, **kwargs):
        return self._file


def _http_response(head: bytes, body: bytes):
    """A real http.client response to ``head`` and ``body``, read from memory."""

    import http.client

    answer = http.client.HTTPResponse(
        _Socket(b"HTTP/1.1 200 OK\r\n" + head + b"\r\n" + body)
    )
    answer.begin()
    return answer


def _http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        "https://r2.test/x", code, "error", Message(), io.BytesIO()
    )


def _r2(opener, **kwargs):
    return cm.R2ObjectSource(
        cm.R2Credentials("https://acct.r2.cloudflarestorage.com", "key-id", "secret"),
        "axiom-corpus",
        opener=opener,
        clock=lambda: datetime(2026, 9, 29, tzinfo=UTC),
        sleep=lambda _seconds: None,
        **kwargs,
    )


def test_r2_source_requests_the_content_addressed_key_with_sigv4():
    data = b"from r2\n"
    art = _artifact(PROVISIONS, data)
    seen = []

    def opener(request, timeout):
        seen.append(request)
        return _Response(data, str(len(data)))

    assert b"".join(_r2(opener).open(art)) == data
    (request,) = seen
    assert request.full_url == (
        "https://acct.r2.cloudflarestorage.com/axiom-corpus/objects/sha256/"
        f"{art.sha256[:2]}/{art.sha256}"
    )
    auth = request.get_header("Authorization")
    assert auth.startswith(
        "AWS4-HMAC-SHA256 Credential=key-id/20260929/auto/s3/aws4_request"
    )
    assert "secret" not in auth


def test_r2_source_absent_retry_and_failure_paths():
    data = b"x\n"
    art = _artifact(PROVISIONS, data)
    assert (
        _r2(lambda r, timeout: (_ for _ in ()).throw(_http_error(404))).open(art)
        is None
    )

    calls = []

    def flaky(request, timeout):
        calls.append(1)
        if len(calls) < 3:
            raise _http_error(503)
        return _Response(data, str(len(data)))

    assert b"".join(_r2(flaky).open(art)) == data and len(calls) == 3

    with pytest.raises(cm.SourceError, match="HTTP 403"):
        _r2(lambda r, timeout: (_ for _ in ()).throw(_http_error(403))).open(art)
    with pytest.raises(cm.SourceError, match="HTTP 503"):
        _r2(lambda r, timeout: (_ for _ in ()).throw(_http_error(503))).open(art)
    with pytest.raises(cm.SourceError, match="object holds 99 bytes"):
        _r2(lambda r, timeout: _Response(data, "99")).open(art)

    import http.client

    garbled = []

    def bad_status(request, timeout):
        garbled.append(1)
        raise http.client.BadStatusLine("HTTP/9 ???")

    with pytest.raises(cm.SourceError, match="BadStatusLine"):
        _r2(bad_status).open(art)
    assert len(garbled) == 3  # retried like any transport failure


def test_an_r2_credential_with_a_line_break_is_not_printed():
    """The real http.client refuses the header, before any connection."""

    source = cm.R2ObjectSource(
        cm.R2Credentials("https://127.0.0.1:1", "test-id\n", "test-secret"),
        "bucket",
        sleep=lambda _seconds: None,
    )
    with pytest.raises(cm.SourceError, match="cannot be sent") as error:
        source.open(_artifact(PROVISIONS, b"x\n"))
    assert "test-id" not in str(error.value) and "Signature" not in str(error.value)
    assert error.value.__cause__ is None and error.value.__suppress_context__


def test_r2_credentials_resolution(tmp_path):
    assert (
        cm.r2_credentials_from_environment({}, credential_path=tmp_path / "none")
        is None
    )
    stored = tmp_path / "r2.json"
    stored.write_text(
        json.dumps(
            {
                "access_key_id": "file-id",
                "secret_access_key": "file-secret",
                "account_id": "acct",
            }
        )
    )
    from_file = cm.r2_credentials_from_environment({}, credential_path=stored)
    assert from_file == cm.R2Credentials(
        "https://acct.r2.cloudflarestorage.com", "file-id", "file-secret"
    )
    assert "file-secret" not in repr(from_file)
    from_env = cm.r2_credentials_from_environment(
        {
            "R2_ACCESS_KEY_ID": "env-id",
            "R2_SECRET_ACCESS_KEY": "env-secret",
            "R2_ENDPOINT": "https://r2.test/",
        },
        credential_path=stored,
    )
    assert from_env == cm.R2Credentials("https://r2.test", "env-id", "env-secret")
    default = cm.r2_credentials_from_environment(
        {"R2_ACCESS_KEY_ID": "i", "R2_SECRET_ACCESS_KEY": "s"},
        credential_path=tmp_path / "none",
    )
    assert (
        default.endpoint
        == f"https://{cm.DEFAULT_R2_ACCOUNT_ID}.r2.cloudflarestorage.com"
    )
    assert (
        cm.r2_credentials_from_environment(
            {
                "R2_ACCESS_KEY_ID": "i",
                "R2_SECRET_ACCESS_KEY": "s",
                "R2_ENDPOINT": "http://r2.test",
            },
            credential_path=tmp_path / "none",
        )
        is None
    )


def test_release_sources_order_and_remote_switches(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    cache.mkdir()
    env = {
        cm.CACHE_ENV: str(cache),
        "R2_ACCESS_KEY_ID": "i",
        "R2_SECRET_ACCESS_KEY": "s",
    }

    def labels(**kwargs):
        with cm.release_sources(
            tmp_path, git_commit="a" * 40, r2_bucket="b", environ=env, **kwargs
        ) as sources:
            return [source.label for source in sources]

    assert labels() == ["cache", "git", "git-lock", "r2"]
    assert labels(remote=False) == ["cache", "git", "git-lock"]
    with cm.remote_fetch_disabled():
        assert labels() == ["cache", "git", "git-lock"]
    assert labels() == ["cache", "git", "git-lock", "r2"]


# ------------------------------------------------------------ git


def _git(repo: Path, *args: str, text: bool = True) -> str:
    return subprocess.run(
        [
            GIT,
            "-c",
            "user.name=Axiom test",
            "-c",
            "user.email=test@axiom.invalid",
            "-C",
            str(repo),
            *args,
        ],
        check=True,
        capture_output=True,
        text=text,
    ).stdout


def _rows_bytes(
    body: str = BODY,
    *,
    scope: tuple[str, str, str] = STATUTE,
    citation: str = CITATION,
) -> bytes:
    jurisdiction, document_class, version = scope
    row = {
        "id": f"row-{version}",
        "jurisdiction": jurisdiction,
        "document_class": document_class,
        "version": version,
        "source_path": f"sources/{jurisdiction}/{document_class}/{version}/source.xml",
        "source_as_of": "2026-01-02",
        "expression_date": "2026-01-01",
        "citation_path": citation,
        "body": body,
    }
    return (json.dumps(row, sort_keys=True) + "\n").encode()


def _write_scope(root: Path, scope: tuple[str, str, str]) -> None:
    jurisdiction, document_class, version = scope
    citation, body = SCOPE_TEXT[scope]
    prefix = f"{jurisdiction}/{document_class}"
    for relative, data in (
        (
            f"provisions/{prefix}/{version}.jsonl",
            _rows_bytes(body, scope=scope, citation=citation),
        ),
        (f"inventory/{prefix}/{version}.json", b"{}\n"),
        (f"coverage/{prefix}/{version}.json", b"{}\n"),
        (f"sources/{prefix}/{version}/fixture-source.txt", b"source\n"),
    ):
        path = root / "data" / "corpus" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def _commit_all(root: Path, message: str) -> str:
    _git(root, "add", "-f", "data")
    _git(root, "commit", "--quiet", "-m", message)
    return _git(root, "rev-parse", "HEAD").strip()


def _pre_switch_corpus(
    root: Path, scopes: tuple[tuple[str, str, str], ...] = (STATUTE,)
) -> tuple[str, str]:
    """A corpus repo whose protected files are tracked; returns (commit, release sha)."""

    root.mkdir(parents=True)
    _git(root, "init", "--quiet")
    (root / ".gitignore").write_text("data/\nreleases/\n")
    for scope in scopes:
        _write_scope(root, scope)
    _git(root, "add", ".gitignore")
    commit = _commit_all(root, "pre-switch corpus")
    release_sha = write_test_release_object(
        root, RELEASE, list(scopes), git_commit=commit
    )
    return commit, release_sha


def _switch(root: Path) -> str:
    """Move protected files into lock files (as `corpus migrate` does); returns commit."""

    tracked = _git(root, "ls-files", "data/corpus").splitlines()
    _write_locks(
        root,
        {path: (root / path).read_bytes() for path in tracked},
        {path: _git(root, "rev-parse", f"HEAD:{path}").strip() for path in tracked},
    )
    _git(root, "rm", "-r", "--cached", "--quiet", "data/corpus")
    _git(root, "add", str(cm.LOCK_ROOT))
    _git(root, "commit", "--quiet", "-m", "switch")
    shutil.rmtree(root / "data")
    return _git(root, "rev-parse", "HEAD").strip()


def _release(root: Path, sha: str) -> LocalCorpusRelease:
    return LocalCorpusRelease(root, RELEASE, sha, TEST_RELEASE_PUBLIC_KEY)


@needs_git
def test_lock_checkout_places_provisions_from_the_release_commit(tmp_path, capsys):
    root = tmp_path / "axiom-corpus"
    _, release_sha = _pre_switch_corpus(root)
    _switch(root)
    assert not (root / "data").exists()

    release = _release(root, release_sha)

    resolved = resolve_local_corpus_source(CITATION, release)
    assert resolved.body == BODY
    assert release.unplaced == {}
    placed = root / PROVISIONS
    assert placed.read_bytes() == _rows_bytes()
    assert placed.stat().st_nlink == 1
    assert "placed 1 corpus release artifact(s)" in capsys.readouterr().err
    # Only provisions: the resolver reads nothing else.
    assert not (root / "data" / "corpus" / "sources").exists()
    assert _leftovers(root) == []
    # data/ is ignored, so the checkout stays clean for provenance checks.
    assert _git(root, "status", "--porcelain") == ""

    # A second binding (a worker process) finds everything in place.
    again = _release(root, release_sha)
    assert again.content_sha256 == release.content_sha256
    assert "placed" not in capsys.readouterr().err


@needs_git
def test_a_scope_reingested_after_the_release_is_skipped_and_fails_only_when_read(
    tmp_path, capsys
):
    """The checkout's lock pins newer bytes: never write the release's over them."""

    root = tmp_path / "axiom-corpus"
    release_commit, release_sha = _pre_switch_corpus(root, (STATUTE, REGULATION))
    reingested = _rows_bytes("The standard deduction is $204 after a re-ingest.")
    (root / PROVISIONS).write_bytes(reingested)
    _commit_all(root, "re-ingest title 7")
    _switch(root)

    release = _release(root, release_sha)

    err = capsys.readouterr().err
    assert "placed 1 corpus release artifact(s)" in err
    assert "left 1 provisions artifact(s)" in err and release_commit in err
    assert set(release.unplaced) == {PROVISIONS}
    # The other scope reads; the re-ingested one fails when read, saying why.
    assert resolve_local_corpus_source(REG_CITATION, release).body == REG_BODY
    with pytest.raises(CorpusResolutionError, match="is missing") as caught:
        resolve_local_corpus_source(CITATION, release)
    assert "pins other bytes" in str(caught.value)
    assert release_commit in str(caught.value)
    # Nothing was written there: axiom-corpus sees the path as missing, not
    # as current, so `corpus fetch` fills it with the lock's bytes.
    assert not (root / PROVISIONS).exists()
    assert _leftovers(root) == []
    assert _git(root, "status", "--porcelain") == ""

    # After `corpus fetch` places the lock's bytes, binding keeps them.
    (root / PROVISIONS).parent.mkdir(parents=True)
    (root / PROVISIONS).write_bytes(reingested)
    again = _release(root, release_sha)
    assert (root / PROVISIONS).read_bytes() == reingested
    with pytest.raises(CorpusResolutionError, match="do not match") as caught:
        resolve_local_corpus_source(CITATION, again)
    assert "pins other bytes" in str(caught.value)

    # The documented way to read it: a worktree at the release's git.commit,
    # with the release object beside it.
    worktree = tmp_path / "axiom-corpus-at-release"
    _git(root, "worktree", "add", "--detach", "--quiet", str(worktree), release_commit)
    shutil.copytree(root / "releases", worktree / "releases")
    at_release = _release(worktree, release_sha)
    assert resolve_local_corpus_source(CITATION, at_release).body == BODY


@needs_git
def test_a_same_size_reingest_fails_on_read_with_the_reason(tmp_path):
    root = tmp_path / "axiom-corpus"
    release_commit, release_sha = _pre_switch_corpus(root)
    reingested = _rows_bytes("The standard deduction is $204.")
    assert len(reingested) == len(_rows_bytes())
    (root / PROVISIONS).write_bytes(reingested)
    _commit_all(root, "same-size re-ingest")
    _switch(root)
    (root / PROVISIONS).parent.mkdir(parents=True)
    (root / PROVISIONS).write_bytes(reingested)  # as `corpus fetch` leaves it

    release = _release(root, release_sha)

    with pytest.raises(CorpusResolutionError, match="do not match") as caught:
        resolve_local_corpus_source(CITATION, release)
    assert "present by size, but" in str(caught.value)
    assert release_commit in str(caught.value)
    assert (root / PROVISIONS).read_bytes() == reingested


@needs_git
def test_every_scope_skipped_still_binds_and_fails_on_read(tmp_path):
    root = tmp_path / "axiom-corpus"
    _, release_sha = _pre_switch_corpus(root)
    (root / PROVISIONS).write_bytes(
        _rows_bytes("A later, longer statement of the rule.")
    )
    _commit_all(root, "re-ingest")
    _switch(root)

    release = _release(root, release_sha)

    assert not (root / "data").exists()
    with pytest.raises(CorpusResolutionError, match="pins other bytes"):
        resolve_local_corpus_source(CITATION, release)


@needs_git
def test_release_cut_after_the_switch_reads_the_lock_git_blob(tmp_path):
    root = tmp_path / "axiom-corpus"
    _pre_switch_corpus(root)
    # Rebuild the release object over files still on disk, bound to the
    # post-switch commit, whose tree no longer contains data/corpus.
    shutil.rmtree(root / "releases")
    switched_tree_files = {
        p: (root / p).read_bytes() for p in _git(root, "ls-files", "data").splitlines()
    }
    post = _switch(root)
    for path, data in switched_tree_files.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_bytes(data)
    release_sha = write_test_release_object(root, RELEASE, [STATUTE], git_commit=post)
    shutil.rmtree(root / "data")

    report = cm.materialize_release_artifacts(
        root.resolve(),
        [
            a
            for a in cm.load_pinned_release(root, RELEASE, release_sha)[1].artifacts
            if a.artifact_class in cm.PLACEABLE_ARTIFACT_CLASSES
        ],
        sources=lambda: cm.release_sources(
            root.resolve(), git_commit=post, r2_bucket="axiom-corpus"
        ),
    )

    assert report.ok and not report.skipped
    assert set(report.source_counts()) == {"git-lock"}
    assert (root / PROVISIONS).read_bytes() == _rows_bytes()


@needs_git
def test_lock_checkout_without_any_source_fails_closed(tmp_path, monkeypatch):
    root = tmp_path / "axiom-corpus"
    _, release_sha = _pre_switch_corpus(root)
    _switch(root)
    shutil.rmtree(root / ".git")  # no history, no cache, no R2 credentials

    with pytest.raises(
        UnmaterializedCorpusReleaseError, match="Cannot place 1 of 1"
    ) as caught:
        _release(root, release_sha)
    assert "Where no source had the bytes" in str(caught.value)
    assert _files(root) == []

    monkeypatch.setenv(cm.NO_FETCH_ENV, "1")
    with pytest.raises(CorpusLayoutError, match="Canonical data/corpus/provisions"):
        _release(root, release_sha)


def _rulespec_pinning(parent: Path, release_sha: str) -> Path:
    """A RuleSpec checkout whose toolchain pins the test release."""

    root = parent / "rulespec-us"
    (root / ".axiom").mkdir(parents=True)
    (root / ".axiom" / "toolchain.toml").write_text(
        "[toolchain]\n"
        f'axiom_corpus_release = "{RELEASE}"\n'
        f'axiom_corpus_release_content_sha256 = "{release_sha}"\n'
        f'validation_waiver_set_sha256 = "{"0" * 64}"\n'
    )
    return root


@needs_git
@pytest.mark.parametrize("have", ["git", "nothing", "cache"])
def test_contributor_preflight_opens_the_release_as_an_encode_does(
    tmp_path, monkeypatch, have
):
    """The state names missing files when binding the release refuses.

    With a cache, the encode finds the files only because this placed them:
    the signing supervisor hides the cache from it.
    """

    root = tmp_path / "axiom-corpus"
    _, release_sha = _pre_switch_corpus(root, (STATUTE, REGULATION))
    rulespec = _rulespec_pinning(tmp_path, release_sha)
    _switch(root)
    if have != "git":
        shutil.rmtree(root / ".git")
    if have == "cache":
        for scope in (STATUTE, REGULATION):
            citation, body = SCOPE_TEXT[scope]
            data = _rows_bytes(body, scope=scope, citation=citation)
            digest = hashlib.sha256(data).hexdigest()
            cached = tmp_path / "cache" / "objects" / "sha256" / digest[:2] / digest
            cached.parent.mkdir(parents=True, exist_ok=True)
            cached.write_bytes(data)
        monkeypatch.setenv(cm.CACHE_ENV, str(tmp_path / "cache"))

    state = kit.corpus_release_state(root, rulespec)

    assert state["error"] is None and state["release"] == RELEASE
    assert (state["provisions"], state["present"]) == (2, 0)
    monkeypatch.delenv(cm.CACHE_ENV, raising=False)  # as in the supervised encode
    if have == "nothing":
        assert (state["placed"], state["missing"]) == (0, 2)
        assert set(state["first_missing"]) == {PROVISIONS, REG_PROVISIONS}
        with pytest.raises(UnmaterializedCorpusReleaseError):
            _release(root, release_sha)
        return
    assert (state["placed"], state["missing"]) == (2, 0)
    _release(root, release_sha)
    assert kit.corpus_release_state(root, rulespec)["present"] == 2


def test_contributor_preflight_reports_a_release_that_cannot_be_loaded(tmp_path):
    root = tmp_path / "axiom-corpus"
    root.mkdir()
    (tmp_path / "empty" / "rulespec-us").mkdir(parents=True)
    state = kit.corpus_release_state(root, tmp_path / "empty" / "rulespec-us")
    assert "toolchain" in state["error"]
    state = kit.corpus_release_state(root, _rulespec_pinning(tmp_path, "a" * 64))
    assert "Corpus release object not found" in state["error"]


@needs_git
def test_contributor_preflight_never_places_in_a_checkout_without_lock_files(
    tmp_path, monkeypatch
):
    root = tmp_path / "axiom-corpus"
    _, release_sha = _pre_switch_corpus(root)
    rulespec = _rulespec_pinning(tmp_path, release_sha)

    def never(*_args, **_kwargs):
        raise AssertionError("placement was called")

    monkeypatch.setattr(cm, "materialize_release_artifacts", never)
    state = kit.corpus_release_state(root, rulespec)
    assert state["error"] is None and state["uses_locks"] is False
    shutil.rmtree(root / "data")
    assert "no lock files" in kit.corpus_release_state(root, rulespec)["error"]
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (root / "data" / "corpus").mkdir(parents=True)
    (root / "data" / "corpus" / "provisions").symlink_to(elsewhere)
    assert "contains a symlink" in kit.corpus_release_state(root, rulespec)["error"]


@needs_git
def test_contributor_preflight_refuses_a_symlinked_parent_as_an_encode_does(tmp_path):
    root = tmp_path / "disk" / "axiom-corpus"
    _, release_sha = _pre_switch_corpus(root)
    rulespec = _rulespec_pinning(tmp_path, release_sha)
    (tmp_path / "kit").symlink_to(tmp_path / "disk")
    state = kit.corpus_release_state(tmp_path / "kit" / "axiom-corpus", rulespec)
    assert "Axiom Corpus path contains a symlink" in state["error"]
    (tmp_path / "rules").symlink_to(rulespec.parent)
    state = kit.corpus_release_state(root, tmp_path / "rules" / rulespec.name)
    assert "RuleSpec checkout path contains a symlink" in state["error"]
    assert kit.corpus_release_state(root, rulespec)["error"] is None


@needs_git
def test_contributor_preflight_counts_files_that_differ_as_unreadable(tmp_path):
    root = tmp_path / "axiom-corpus"
    _, release_sha = _pre_switch_corpus(root, (STATUTE, REGULATION))
    rulespec = _rulespec_pinning(tmp_path, release_sha)
    _switch(root)
    _repin(root, PROVISIONS, b"other bytes\n")  # re-ingested after the release
    state = kit.corpus_release_state(root, rulespec)
    assert (state["missing"], state["placed"], state["unreadable"]) == (0, 1, 1)
    assert set(state["first_unreadable"]) == {PROVISIONS}
    _release(root, release_sha)  # an encode opens it too


@needs_git
def test_contributor_preflight_uses_no_r2_variable(tmp_path, monkeypatch):
    root = tmp_path / "axiom-corpus"
    _, release_sha = _pre_switch_corpus(root)
    rulespec = _rulespec_pinning(tmp_path, release_sha)
    _switch(root)
    monkeypatch.setenv("R2_ACCESS_KEY_ID", "test")
    seen = []

    @hides_environment
    def sources(*_args, **keywords):
        names = keywords["environ"]
        seen.extend(n for n in ("HOME", "R2_ACCESS_KEY_ID") if n in names)
        return nullcontext([])

    monkeypatch.setattr(cm, "release_sources", sources)
    assert kit.corpus_release_state(root, rulespec)["missing"] == 1
    assert seen == ["HOME"]


@needs_git
def test_contributor_preflight_turns_an_os_error_into_a_refusal(tmp_path, monkeypatch):
    root = tmp_path / "axiom-corpus"
    _, release_sha = _pre_switch_corpus(root)
    rulespec = _rulespec_pinning(tmp_path, release_sha)
    _switch(root)

    @hides_environment
    def broken(*_args, **_keywords):
        raise IsADirectoryError("a folder in place of a cache object")

    monkeypatch.setattr(cm, "materialize_release_artifacts", broken)
    state = kit.corpus_release_state(root, rulespec)
    assert "a folder in place" in state["error"]


@needs_git
def test_a_locally_modified_provisions_file_fails_only_when_read(tmp_path, capsys):
    """Fresh extractor output not yet locked: other scopes still bind and read."""

    root = tmp_path / "axiom-corpus"
    _, release_sha = _pre_switch_corpus(root, (STATUTE, REGULATION))
    _switch(root)
    local = root / PROVISIONS
    local.parent.mkdir(parents=True)
    local.write_bytes(b"edited\n")

    release = _release(root, release_sha)

    assert "left 1 modified provisions file(s) untouched" in capsys.readouterr().err
    assert "left untouched" in release.unplaced[PROVISIONS]
    assert resolve_local_corpus_source(REG_CITATION, release).body == REG_BODY
    with pytest.raises(CorpusResolutionError, match="do not match") as caught:
        resolve_local_corpus_source(CITATION, release)
    assert "not yet locked" in str(caught.value)
    assert local.read_bytes() == b"edited\n"


@needs_git
def test_checkout_without_lock_files_is_never_written(tmp_path):
    """Pre-switch checkouts keep today's behavior: a missing file is an error."""

    root = tmp_path / "axiom-corpus"
    _, release_sha = _pre_switch_corpus(root)
    (root / PROVISIONS).unlink()

    release = _release(root, release_sha)
    with pytest.raises(Exception, match="Verified corpus release artifact is missing"):
        resolve_local_corpus_source(CITATION, release)
    assert not (root / PROVISIONS).exists()
    assert not (root / cm.FETCH_TEMP_DIR).exists()


@needs_git
def test_git_object_store_protocol(tmp_path):
    root = tmp_path / "axiom-corpus"
    commit, _ = _pre_switch_corpus(root)
    data = _rows_bytes()
    store = cm.GitObjectStore(root)
    try:
        assert b"".join(store.open(f"{commit}:{PROVISIONS}", len(data))) == data
        assert store.open(f"{commit}:data/corpus/missing.jsonl", 1) is None
        with pytest.raises(cm.SourceError, match="holds"):
            store.open(f"{commit}:{PROVISIONS}", len(data) + 1)
        with pytest.raises(cm.SourceError, match="not a blob"):
            store.open(f"{commit}:data/corpus", 1)
        # The process restarts cleanly after each refused object.
        assert b"".join(store.open(f"{commit}:{PROVISIONS}", len(data))) == data
        assert store.open(f"{commit}:{PROVISIONS}\n{commit}:x", len(data)) is None
        # Abandoning a stream mid-object resets the batch process too.
        stream = store.open(f"{commit}:{PROVISIONS}", len(data))
        stream.close()
        assert b"".join(store.open(f"{commit}:{PROVISIONS}", len(data))) == data
    finally:
        store.close()

    plain = tmp_path / "plain"
    plain.mkdir()
    missing = cm.GitObjectStore(plain)
    with pytest.raises(cm.SourceError, match="cannot read objects"):
        missing.open(f"{commit}:{PROVISIONS}", len(data))
    with pytest.raises(cm.SourceError, match="cannot read objects"):
        missing.open(f"{commit}:{PROVISIONS}", len(data))
    with pytest.raises(cm.SourceError, match="not on PATH"):
        cm.GitObjectStore(plain, git="").open("x", 1)


@needs_git
def test_trusted_supervisor_git_wrapper_allows_the_batch_reader(tmp_path):
    """Supervised validation reaches git only through this wrapper."""

    spec = importlib.util.spec_from_file_location(
        "provision_verification_supervisor",
        Path(__file__).parents[1] / "scripts" / "provision_verification_supervisor.py",
    )
    provisioner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(provisioner)
    tools = tmp_path / "tools"
    tools.mkdir()
    wrapper = provisioner._install_trusted_git_wrapper(
        tools,
        Path(sys.executable).resolve(),
        # The root-ownership policy (_resolve_trusted_git) is tested with the
        # provisioner; this test is about the wrapper's argument allowlist.
        Path(GIT).resolve(),
    )
    root = tmp_path / "axiom-corpus"
    commit, _ = _pre_switch_corpus(root)
    blob = _git(root, "rev-parse", f"{commit}:{PROVISIONS}").strip()
    data = _rows_bytes()

    store = cm.GitObjectStore(root, git=str(wrapper))
    try:
        assert b"".join(store.open(f"{commit}:{PROVISIONS}", len(data))) == data
        assert b"".join(store.open(blob, len(data))) == data
    finally:
        store.close()


# --------------------------------------------------------- release + CLI


@settings(
    max_examples=5,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(padding=st.integers(min_value=1, max_value=2048))
@example(padding=1)
def test_property_fetch_and_binding_accept_large_release_objects(tmp_path, padding):
    """Whitespace cannot make a supported union release unfetchable."""

    with tempfile.TemporaryDirectory(dir=tmp_path) as raw:
        root = Path(raw) / "axiom-corpus"
        provisions = root / PROVISIONS
        provisions.parent.mkdir(parents=True)
        provisions.write_bytes(_rows_bytes())
        release_sha = write_test_release_object(root, RELEASE, [STATUTE])
        release_path = root / "releases" / RELEASE / f"{release_sha}.json"
        with release_path.open("ab") as handle:
            handle.write(b" " * (16 * 1024 * 1024 + padding))

        _, verified = cm.load_pinned_release(root, RELEASE, release_sha)
        bound = LocalCorpusRelease(root, RELEASE, release_sha, TEST_RELEASE_PUBLIC_KEY)

        assert verified.content_sha256 == bound.content_sha256 == release_sha
        assert verified.artifacts == bound.artifacts


@needs_git
def test_pinned_release_content_binding(tmp_path):
    root = tmp_path / "axiom-corpus"
    commit, release_sha = _pre_switch_corpus(root)
    resolved_root, verified = cm.load_pinned_release(root, RELEASE, release_sha)
    assert resolved_root == root.resolve()
    assert verified.git_commit == commit and verified.r2_bucket == "axiom-corpus"

    payload = json.loads(
        (root / "releases" / RELEASE / f"{release_sha}.json").read_text()
    )
    with pytest.raises(CorpusReleaseObjectError, match="pinned name"):
        verify_pinned_release_object_content(
            payload, name="other-release", content_sha256=release_sha
        )
    payload["content"]["artifacts"][0]["sha256"] = "0" * 64
    with pytest.raises(CorpusReleaseObjectError):
        verify_pinned_release_object_content(
            payload, name=RELEASE, content_sha256=release_sha
        )


@needs_git
def test_corpus_fetch_cli_reports_retried_artifacts(tmp_path, capsys, monkeypatch):
    root = tmp_path / "axiom-corpus"
    _commit, release_sha = _pre_switch_corpus(root)
    _switch(root)
    argv = [
        "--corpus-path",
        str(root),
        "--release",
        RELEASE,
        "--content-sha256",
        release_sha,
        "--no-remote",
    ]
    real = cm.materialize_release_artifacts

    def with_a_retry(*args, **kwargs):
        report = real(*args, **kwargs)
        report.retried[PROVISIONS] = 2
        return report

    monkeypatch.setattr(cm, "materialize_release_artifacts", with_a_retry)

    assert cm.run_corpus_fetch(argv) == 0
    assert (
        "asked again after transient source errors: 1 artifact(s)"
        in capsys.readouterr().out
    )
    assert cm.run_corpus_fetch([*argv, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["retried"] == {PROVISIONS: 2}


@needs_git
def test_corpus_fetch_cli(tmp_path, capsys, monkeypatch):
    root = tmp_path / "axiom-corpus"
    release_commit, release_sha = _pre_switch_corpus(root)
    _switch(root)
    argv = [
        "--corpus-path",
        str(root),
        "--release",
        RELEASE,
        "--content-sha256",
        release_sha,
    ]

    assert cm.run_corpus_fetch([*argv, "--json", "--no-remote"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["materialized"] == 1 and payload["sources"] == {"git": 1}
    assert payload["skipped"] == {} and payload["failed"] == {}

    assert (
        cm.run_corpus_fetch([*argv, "--artifact-class", "inventory", "--verify"]) == 0
    )
    assert "1 placed" in capsys.readouterr().out
    assert (root / INVENTORY).read_text() == "{}\n"

    # Sources are fetched all or nothing, by axiom-corpus only.
    with pytest.raises(SystemExit):
        cm.run_corpus_fetch([*argv, "--artifact-class", "sources"])
    assert "invalid choice" in capsys.readouterr().err

    from axiom_encode import entrypoint

    monkeypatch.setattr(sys, "argv", ["axiom-encode", "corpus-fetch", *argv, "--json"])
    assert entrypoint.main() == 0
    assert json.loads(capsys.readouterr().out)["present"] == 1

    assert (
        cm.run_corpus_fetch(
            [
                "--corpus-path",
                str(root),
                "--release",
                RELEASE,
                "--content-sha256",
                "0" * 64,
            ]
        )
        == 2
    )
    assert "release object not found" in capsys.readouterr().err

    (root / PROVISIONS).write_bytes(b"edited\n")
    assert cm.run_corpus_fetch(argv) == 1
    captured = capsys.readouterr()
    assert "1 modified, 0 failed" in captured.out
    assert "left untouched" in captured.err
    assert cm.run_corpus_fetch([*argv, "--json"]) == 1
    assert PROVISIONS in json.loads(capsys.readouterr().out)["modified"]

    # A lock that pins other bytes: skipped, reported, and not a failure.
    (root / PROVISIONS).unlink()
    _repin(root, PROVISIONS, b"re-ingested\n")
    assert cm.run_corpus_fetch(argv) == 0
    captured = capsys.readouterr()
    assert "1 skipped, 0 modified, 0 failed" in captured.out
    assert "pins other bytes" in captured.err and release_commit in captured.err
    assert not (root / PROVISIONS).exists()
    assert cm.run_corpus_fetch([*argv, "--json"]) == 0
    assert PROVISIONS in json.loads(capsys.readouterr().out)["skipped"]

    with pytest.raises(SystemExit):
        cm.run_corpus_fetch(["--corpus-path", str(root), "--release", RELEASE])


# ------------------------------------------- hardening (#1742 review round 1)


def _swap_during_stream(action):
    """A source whose stream runs ``action`` after the staging file exists."""

    class Swapping:
        label = "swapping"

        def __init__(self, data: bytes):
            self.data = data

        def open(self, artifact):
            def chunks():
                yield self.data[:1]
                action()
                yield self.data[1:]

            return chunks()

    return Swapping


def test_a_directory_swapped_for_a_symlink_mid_placement_writes_nothing_outside(
    tmp_path,
):
    root = tmp_path / "corpus"
    root.mkdir()
    data = b"row\n"
    art = _artifact(PROVISIONS, data)
    _write_locks(root, {PROVISIONS: data})
    parent = (root / PROVISIONS).parent
    parent.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    moved = tmp_path / "moved"

    def swap():
        os.rename(parent, moved)
        parent.symlink_to(outside)

    report = cm.materialize_release_artifacts(
        root, [art], sources=_factory(_swap_during_stream(swap)(data))
    )

    assert "changed while the file was placed" in report.failed[PROVISIONS]
    assert list(outside.iterdir()) == []
    # Taking back the published name could delete another writer's replacement.
    # Preserve it in the moved directory, where it still holds verified bytes.
    assert list(moved.iterdir()) == [moved / Path(PROVISIONS).name]
    assert (moved / Path(PROVISIONS).name).read_bytes() == data
    assert (
        "a complete file may remain in a moved directory" in report.failed[PROVISIONS]
    )


def test_a_staged_file_swapped_for_a_symlink_is_never_published(tmp_path):
    root = tmp_path / "corpus"
    root.mkdir()
    data = b"row\n"
    art = _artifact(PROVISIONS, data)
    _write_locks(root, {PROVISIONS: data})
    attacker = tmp_path / "attacker"
    attacker.write_bytes(b"EVIL\n")
    staging = root / cm.FETCH_TEMP_DIR

    def swap():
        (staged,) = [p for p in staging.iterdir() if cm.FETCH_TEMP_MARKER in p.name]
        staged.unlink()
        staged.symlink_to(attacker)

    report = cm.materialize_release_artifacts(
        root, [art], sources=_factory(_swap_during_stream(swap)(data))
    )

    assert "replaced before it was published" in report.failed[PROVISIONS]
    assert not os.path.lexists(root / PROVISIONS)
    assert attacker.read_bytes() == b"EVIL\n" and attacker.stat().st_nlink == 1


@settings(
    max_examples=8,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(
    publication=st.sampled_from(["link", "rename"]), replacement=st.binary(max_size=64)
)
@example(publication="link", replacement=b"another writer\n")
@example(publication="rename", replacement=b"another writer\n")
def test_property_a_destination_replaced_after_publication_is_left_untouched(
    tmp_path, monkeypatch, publication, replacement
):
    """A successful syscall does not give us ownership of a later replacement."""

    with (
        tempfile.TemporaryDirectory(dir=tmp_path) as raw,
        monkeypatch.context() as patch,
    ):
        root = Path(raw)
        data = b"row\n"
        art = _artifact(PROVISIONS, data)
        _write_locks(root, {PROVISIONS: data})
        other = root / "other-writer"
        other.write_bytes(replacement)
        replacement_identity = cm._identity(other.stat())

        def replace_destination(target_dir_fd, target):
            os.replace(other, target, dst_dir_fd=target_dir_fd)

        if publication == "link":
            original_link = cm.os.link

            @hides_environment
            def link(*args, **kwargs):
                original_link(*args, **kwargs)
                replace_destination(kwargs["dst_dir_fd"], args[1])

            patch.setattr(cm.os, "link", link)
        else:
            rename_noreplace = cm._rename_noreplace()
            if rename_noreplace is None:
                pytest.skip("no no-replace rename on this platform")
            _refuse_links(patch, errno.EPERM)

            def rename(source_dir_fd, source, target_dir_fd, target):
                error = rename_noreplace(source_dir_fd, source, target_dir_fd, target)
                assert error == 0
                replace_destination(target_dir_fd, target)
                return error

            patch.setattr(cm, "_rename_noreplace", lambda: rename)

        report = cm.materialize_release_artifacts(
            root,
            [art],
            sources=_factory(FakeSource("s", {art.sha256: ("correct", data)})),
        )

        target = root / PROVISIONS
        assert target.exists()
        assert target.read_bytes() == replacement
        assert cm._identity(target.stat()) == replacement_identity
        assert (
            "changed after verified bytes were published; left untouched"
            in (report.failed[PROVISIONS])
        )
        assert report.materialized == {}
        assert report.bytes_materialized == 0
        assert report.present == []
        assert _leftovers(root) == []


_PLACEMENT_INTERLEAVINGS = tuple(
    operations
    for operations in permutations(
        ("publish", "reachability", "cleanup", "move", "replace")
    )
    if operations.index("publish")
    < operations.index("reachability")
    < operations.index("cleanup")
)


def _exercise_placement_interleaving(
    root, patch, publication, operations, data, replacement
):
    """Run real publication with external writes between the process's steps.

    When the old cleanup checks destination ownership, inject an external
    replacement immediately after that real stat. Without that check, the
    stream's close runs the same external action before staging cleanup.
    """

    if publication == "rename":
        if cm._rename_noreplace() is None:
            pytest.skip("no no-replace rename on this platform")
        _refuse_links(patch, errno.EPERM)

    art = _artifact(PROVISIONS, data)
    _write_locks(root, {PROVISIONS: data})
    destination = root / PROVISIONS
    moved = root / "moved-scope"
    other = root / "other-writer"
    replacement_identity = None
    if replacement is not None:
        other.write_bytes(replacement)
        replacement_identity = cm._identity(other.stat())
    scope = destination.parent
    pending = iter(operations)
    observed = []
    reachability_finished = False
    removed_foreign = []
    original_publish = cm._publish_no_replace_at
    original_identity_at_path = cm._identity_at_path
    original_identity_in = cm._identity_in
    original_unlink = cm.os.unlink

    def external_action(operation):
        nonlocal scope
        if operation == "move":
            os.rename(scope, moved)
            scope = moved
        elif operation == "replace":
            if replacement is not None:
                os.replace(other, scope / destination.name)
        else:
            raise AssertionError(f"unexpected operation: {operation}")

    def run_until(barrier):
        for operation in pending:
            observed.append(operation)
            if operation == barrier:
                return
            external_action(operation)
        raise AssertionError(f"missing barrier: {barrier}")

    def publish(*args, **kwargs):
        run_until("publish")
        published = original_publish(*args, **kwargs)
        run_until("reachability")
        return published

    def check_reachability(base, relative):
        nonlocal reachability_finished
        identity = original_identity_at_path(base, relative)
        reachability_finished = True
        return identity

    def stat_then_external_action(directory_fd, name):
        identity = original_identity_in(directory_fd, name)
        if (
            reachability_finished
            and name == destination.name
            and "cleanup" not in observed
        ):
            run_until("cleanup")
        return identity

    def record_unlink(path, *args, **kwargs):
        directory_fd = kwargs.get("dir_fd")
        if (
            path == destination.name
            and directory_fd is not None
            and replacement_identity is not None
            and original_identity_in(directory_fd, path) == replacement_identity
        ):
            removed_foreign.append(path)
        return original_unlink(path, *args, **kwargs)

    class Stream:
        def __init__(self):
            self.chunks = iter([data])

        def __iter__(self):
            return self

        def __next__(self):
            return next(self.chunks)

        def close(self):
            if "cleanup" not in observed:
                run_until("cleanup")
            # External operations may also happen after destination cleanup.
            for operation in pending:
                observed.append(operation)
                external_action(operation)

    class Source:
        label = "verified"

        def open(self, artifact):
            return Stream()

    patch.setattr(cm, "_publish_no_replace_at", publish)
    patch.setattr(cm, "_identity_at_path", check_reachability)
    patch.setattr(cm, "_identity_in", stat_then_external_action)
    patch.setattr(cm.os, "unlink", record_unlink)
    report = cm.materialize_release_artifacts(root, [art], sources=_factory(Source()))

    assert observed == list(operations)
    assert removed_foreign == [], "placement removed another writer's inode"
    residual_path = moved / destination.name
    assert residual_path.exists(), "placement removed the published name"
    if replacement is not None:
        assert cm._identity(residual_path.stat()) == replacement_identity
        assert residual_path.read_bytes() == replacement
    for target in (destination, residual_path):
        if target.exists() and cm._identity(target.stat()) != replacement_identity:
            assert target.stat().st_size == art.byte_count
            assert hashlib.sha256(target.read_bytes()).hexdigest() == art.sha256
    assert _leftovers(root) == []
    assert list(moved.iterdir()) == [residual_path]
    return report


@pytest.mark.parametrize("publication", ["link", "rename"])
def test_a_destination_replaced_after_cleanup_ownership_stat_survives(
    tmp_path, monkeypatch, publication
):
    """An inode check cannot authorize a later unlink of the destination name."""

    report = _exercise_placement_interleaving(
        tmp_path,
        monkeypatch,
        publication,
        ("publish", "move", "reachability", "replace", "cleanup"),
        b"verified release bytes\n",
        b"concurrent writer must survive\n",
    )

    assert "changed while the file was placed" in report.failed[PROVISIONS]
    assert report.materialized == {} and report.bytes_materialized == 0


@pytest.mark.parametrize("publication", ["link", "rename"])
@pytest.mark.parametrize("operations", _PLACEMENT_INTERLEAVINGS)
@settings(
    max_examples=5,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(
    data=st.binary(min_size=1, max_size=64),
    replacement=st.one_of(st.none(), st.binary(max_size=64)),
)
@example(data=b"row\n", replacement=b"other\n")
@example(data=b"row\n", replacement=b"row\n")
@example(data=b"row\n", replacement=None)
def test_property_placement_interleavings_preserve_other_writers(
    tmp_path, monkeypatch, publication, operations, data, replacement
):
    """Every legal ordering preserves external files and leaves only known bytes."""

    with (
        tempfile.TemporaryDirectory(dir=tmp_path) as raw,
        monkeypatch.context() as patch,
    ):
        _exercise_placement_interleaving(
            Path(raw), patch, publication, operations, data, replacement
        )


def test_destination_inspection_errors_are_reported_not_raised(tmp_path):
    data = b"row\n"
    art = _artifact(PROVISIONS, data)
    _write_locks(tmp_path, {PROVISIONS: data})
    scope = (tmp_path / PROVISIONS).parent
    scope.mkdir(parents=True)
    (tmp_path / PROVISIONS).write_bytes(data)
    scope.chmod(0o000)
    try:
        report = cm.materialize_release_artifacts(
            tmp_path, [art], sources=_no_sources, verify=True
        )
    finally:
        scope.chmod(0o755)
    assert PROVISIONS in report.failed
    assert "cannot" in report.failed[PROVISIONS]


@pytest.mark.parametrize(
    ("value", "disabled"),
    [
        ("", False),
        ("0", False),
        ("false", False),
        ("no", False),
        ("2", False),
        ("1", True),
        ("true", True),
        (" TRUE ", True),
        ("Yes", True),
    ],
)
def test_no_fetch_switch_reads_values_as_axiom_corpus_does(value, disabled):
    assert cm.fetch_disabled({cm.NO_FETCH_ENV: value}) is disabled


def test_a_fifo_in_the_cache_does_not_hang(tmp_path):
    data = b"row\n"
    art = _artifact(PROVISIONS, data)
    cache = tmp_path / "cache"
    obj = cache / "objects" / "sha256" / art.sha256[:2] / art.sha256
    obj.parent.mkdir(parents=True)
    os.mkfifo(obj)
    with pytest.raises(cm.SourceError, match="cache object"):
        cm.ContentCacheSource(cache).open(art)


def test_a_missing_home_skips_the_cache_and_the_credentials_file(monkeypatch):
    def no_home(self):
        raise RuntimeError("Could not determine home directory.")

    monkeypatch.setattr(Path, "expanduser", no_home)
    assert cm.ContentCacheSource.from_environment({}) is None
    assert cm.r2_credentials_from_environment({}) is None


def test_git_runs_without_inherited_overrides_and_never_lazy_fetches():
    clean = cm._git_environment(
        {
            "PATH": "/bin",
            "GIT_DIR": "/elsewhere/.git",
            "GIT_WORK_TREE": "/elsewhere",
            "GIT_OBJECT_DIRECTORY": "/elsewhere/objects",
            "GIT_ALTERNATE_OBJECT_DIRECTORIES": "/elsewhere/alt",
            "SSH_ASKPASS": "/bin/askpass",
        }
    )
    changed = changed_names(
        {
            "PATH": "/bin",
            "GIT_NO_LAZY_FETCH": "1",
            "GIT_NO_REPLACE_OBJECTS": "1",
            "GIT_TERMINAL_PROMPT": "0",
        },
        clean,
    )
    assert changed == []


@needs_git
def test_an_inherited_git_dir_does_not_redirect_the_object_reader(
    tmp_path, monkeypatch
):
    root = tmp_path / "axiom-corpus"
    commit, _ = _pre_switch_corpus(root)
    other = tmp_path / "other"
    other.mkdir()
    _git(other, "init", "--quiet")
    monkeypatch.setenv("GIT_DIR", str(other / ".git"))
    data = _rows_bytes()
    store = cm.GitObjectStore(root)
    try:
        assert b"".join(store.open(f"{commit}:{PROVISIONS}", len(data))) == data
    finally:
        store.close()


@needs_git
def test_a_partial_clone_is_read_locally_without_fetching(tmp_path):
    origin = tmp_path / "origin"
    commit, _ = _pre_switch_corpus(origin)
    _git(origin, "config", "uploadpack.allowFilter", "true")
    _git(origin, "config", "uploadpack.allowAnySHA1InWant", "true")
    clone = tmp_path / "clone"
    subprocess.run(
        [
            GIT,
            "clone",
            "--quiet",
            "--filter=blob:none",
            "--no-checkout",
            f"file://{origin}",
            str(clone),
        ],
        check=True,
        capture_output=True,
    )
    blob = _git(origin, "rev-parse", f"{commit}:{PROVISIONS}").strip()

    def present() -> bool:
        return (
            subprocess.run(
                [GIT, "-C", str(clone), "cat-file", "-e", blob],
                env=Names({**os.environ, "GIT_NO_LAZY_FETCH": "1"}),
                capture_output=True,
            ).returncode
            == 0
        )

    assert not present()
    data = _rows_bytes()
    store = cm.GitObjectStore(clone)
    try:
        assert store.open(blob, len(data)) is None
        assert store.open(f"{commit}:{PROVISIONS}", len(data)) is None
    finally:
        store.close()
    assert not present()


@needs_git
def test_git_reports_absent_objects_whose_names_contain_spaces(tmp_path):
    root = tmp_path / "axiom-corpus"
    commit, _ = _pre_switch_corpus(root)
    store = cm.GitObjectStore(root)
    try:
        assert store.open(f"{commit}:data/corpus/a b c.jsonl", 3) is None
        data = _rows_bytes()
        assert b"".join(store.open(f"{commit}:{PROVISIONS}", len(data))) == data
    finally:
        store.close()


@needs_git
def test_an_abandoned_stream_never_stops_a_newer_git_process(tmp_path):
    root = tmp_path / "axiom-corpus"
    commit, _ = _pre_switch_corpus(root)
    data = _rows_bytes()
    name = f"{commit}:{PROVISIONS}"
    store = cm.GitObjectStore(root)
    try:
        stale = store.open(name, len(data))
        next(stale)  # started, then abandoned
        fresh = store.open(name, len(data))  # restarts git
        stale.close()  # must not stop the new process
        assert b"".join(fresh) == data
        assert b"".join(store.open(name, len(data))) == data
    finally:
        store.close()


@needs_git
def test_a_file_another_process_placed_counts_as_present(tmp_path):
    data = b"row\n"
    art = _artifact(PROVISIONS, data)
    _write_locks(tmp_path, {PROVISIONS: data})
    target = tmp_path / PROVISIONS

    report = cm.materialize_release_artifacts(
        tmp_path, [art], sources=_factory(_racing(target, data, data))
    )

    assert report.ok and report.present == [PROVISIONS]
    assert report.materialized == {} and report.bytes_materialized == 0


def _place_in_child(root: str, release_sha: str, queue) -> None:
    from axiom_encode import corpus_materialize as child_cm

    resolved_root, verified = child_cm.load_pinned_release(
        Path(root), RELEASE, release_sha
    )
    report = child_cm.materialize_release_artifacts(
        resolved_root,
        [a for a in verified.artifacts if a.artifact_class == "provisions"],
        sources=lambda: child_cm.release_sources(
            resolved_root,
            git_commit=verified.git_commit,
            r2_bucket=verified.r2_bucket,
            remote=False,
        ),
    )
    queue.put(report.to_mapping())


@needs_git
def test_eight_processes_place_each_file_exactly_once(tmp_path):
    import multiprocessing

    root = tmp_path / "axiom-corpus"
    _, release_sha = _pre_switch_corpus(root, scopes=(STATUTE, REGULATION))
    _switch(root)
    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    processes = [
        context.Process(target=_place_in_child, args=(str(root), release_sha, queue))
        for _ in range(8)
    ]
    for process in processes:
        process.start()
    reports = [queue.get(timeout=HANG_TIMEOUT_SECONDS) for _ in processes]
    for process in processes:
        process.join(timeout=HANG_TIMEOUT_SECONDS)
        assert process.exitcode == 0

    assert all(not report["failed"] for report in reports)
    assert sum(report["materialized"] for report in reports) == 2
    assert sum(report["materialized"] + report["present"] for report in reports) == 16
    assert (root / PROVISIONS).read_bytes() == _rows_bytes()
    assert (root / PROVISIONS).stat().st_nlink == 1
    assert _leftovers(root) == []


@needs_git
def test_binding_a_checkout_without_locks_changes_no_file(tmp_path):
    root = tmp_path / "axiom-corpus"
    _, release_sha = _pre_switch_corpus(root, scopes=(STATUTE, REGULATION))
    (root / PROVISIONS).unlink()

    def snapshot() -> dict[str, tuple[int, int, int]]:
        return {
            str(path.relative_to(root)): (
                (info := path.lstat()).st_ino,
                info.st_size,
                info.st_mtime_ns,
            )
            for path in root.rglob("*")
            if ".git" not in path.relative_to(root).parts
        }

    before = snapshot()
    release = _release(root, release_sha)
    with pytest.raises(CorpusResolutionError):
        resolve_local_corpus_source(CITATION, release)
    resolve_local_corpus_source(REG_CITATION, release)
    assert snapshot() == before


# A model of git cat-file --batch use: every interleaving of reads,
# abandoned streams and refused objects keeps returning exact blob bytes.
_GIT_OPERATIONS = st.lists(
    st.sampled_from(
        ["read", "abandon", "abandon-unstarted", "missing", "tree", "wrong-size"]
    ),
    max_size=20,
)


@pytest.fixture(scope="module")
def _git_corpus(tmp_path_factory):
    if GIT is None:
        pytest.skip("git is required")
    root = tmp_path_factory.mktemp("stateful") / "axiom-corpus"
    commit, _ = _pre_switch_corpus(root, scopes=(STATUTE, REGULATION))
    return root, commit


@needs_git
@settings(
    max_examples=60,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(operations=_GIT_OPERATIONS)
def test_property_git_batch_reader_survives_any_interleaving(_git_corpus, operations):
    root, commit = _git_corpus
    expected = {
        PROVISIONS: _rows_bytes(),
        REG_PROVISIONS: _rows_bytes(REG_BODY, scope=REGULATION, citation=REG_CITATION),
    }
    store = cm.GitObjectStore(root)
    pending = []
    try:
        for index, operation in enumerate(operations):
            path = (PROVISIONS, REG_PROVISIONS)[index % 2]
            data = expected[path]
            name = f"{commit}:{path}"
            if operation == "read":
                assert b"".join(store.open(name, len(data))) == data
            elif operation == "abandon":
                stream = store.open(name, len(data))
                next(stream)
                pending.append(stream)
            elif operation == "abandon-unstarted":
                pending.append(store.open(name, len(data)))
            elif operation == "missing":
                assert store.open(f"{commit}:data/corpus/none.jsonl", 1) is None
            elif operation == "tree":
                with pytest.raises(cm.SourceError, match="not a blob"):
                    store.open(f"{commit}:data/corpus", 1)
            else:
                with pytest.raises(cm.SourceError, match="holds"):
                    store.open(name, len(data) + 1)
            if pending and index % 3 == 0:
                pending.pop(0).close()
        for stream in pending:
            stream.close()
        for path, data in expected.items():
            assert b"".join(store.open(f"{commit}:{path}", len(data))) == data
    finally:
        store.close()


# ------------------------------------------------------- directory listing


def test_listing_names_each_scope_file_of_one_class_in_one_directory(tmp_path):
    manual = "data/corpus/provisions/us-or/manual"
    _write_locks(
        tmp_path,
        {
            f"{manual}/v1.jsonl": b"one\n",
            "data/corpus/inventory/us-or/manual/v1.json": b"{}\n",
            "data/corpus/sources/us-or/manual/v1/a.html": b"a\n",
            # A scope whose lock lists no provisions file adds nothing.
            "data/corpus/coverage/us-or/manual/v2.json": b"{}\n",
            f"{manual}/v3.jsonl": b"three\n",
            # Other directories are not listed.
            "data/corpus/provisions/us-or/regulation/v1.jsonl": b"reg\n",
            "data/corpus/provisions/us-ut/manual/v1.jsonl": b"ut\n",
        },
    )
    # Files on disk do not change the listing.
    (tmp_path / manual).mkdir(parents=True)
    (tmp_path / manual / "stray.jsonl").write_bytes(b"stray\n")

    listing = cm.locked_directory_listing(tmp_path, "provisions", "us-or", "manual")

    assert listing == {
        f"{manual}/v1.jsonl": cm.LockEntry(hashlib.sha256(b"one\n").hexdigest(), 4),
        f"{manual}/v3.jsonl": cm.LockEntry(hashlib.sha256(b"three\n").hexdigest(), 6),
    }
    assert cm.locked_directory_listing(tmp_path, "coverage", "us-or", "manual") == {
        "data/corpus/coverage/us-or/manual/v2.json": cm.LockEntry(
            hashlib.sha256(b"{}\n").hexdigest(), 3
        )
    }
    assert cm.locked_directory_listing(tmp_path, "provisions", "us-wy", "manual") == {}
    assert cm.locked_directory_listing(tmp_path / "none", "provisions", "us", "x") == {}


def test_listing_ignores_names_that_are_not_lock_files(tmp_path):
    _write_locks(tmp_path, {PROVISIONS: b"row\n"})
    directory = tmp_path / cm.LOCK_ROOT / "us/statute"
    (directory / "README.md").write_text("notes\n")
    (directory / "nested").mkdir()
    # Hidden names are never locks, as axiom-corpus's load_locks skips them.
    (directory / ".notes.json").write_text("not a lock\n")
    (directory / ".DS_Store").write_bytes(b"\0")

    assert set(
        cm.locked_directory_listing(tmp_path, "provisions", "us", "statute")
    ) == {PROVISIONS}


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda lock: lock.write_bytes(lock.read_bytes().replace(b"  ]\n}\n", b"]}\n")),
        lambda lock: lock.write_bytes(b"{"),
        lambda lock: (lock.unlink(), lock.mkdir()),
        lambda lock: (
            lock.rename(lock.with_name("real.lock")),
            lock.symlink_to(lock.with_name("real.lock")),
        ),
    ],
    ids=["non-canonical", "not-json", "directory", "symlink"],
)
def test_listing_fails_closed_on_any_unusable_lock(tmp_path, corrupt):
    _write_locks(tmp_path, {PROVISIONS: b"row\n", REG_PROVISIONS: b"reg\n"})
    corrupt(tmp_path / cm.lock_path_for(PROVISIONS))

    with pytest.raises(cm.CorpusMaterializationError, match="lock"):
        cm.locked_directory_listing(tmp_path, "provisions", "us", "statute")
    # A sibling directory with valid locks still lists.
    assert set(
        cm.locked_directory_listing(tmp_path, "provisions", "us", "regulation")
    ) == {REG_PROVISIONS}


def test_listing_refuses_an_indirect_lock_directory(tmp_path):
    real = tmp_path / "real-locks"
    _write_locks(real, {PROVISIONS: b"row\n"})
    root = tmp_path / "checkout"
    (root / cm.LOCK_ROOT).mkdir(parents=True)
    (root / cm.LOCK_ROOT / "us").symlink_to(real / cm.LOCK_ROOT / "us")

    with pytest.raises(cm.CorpusMaterializationError, match="not a real directory"):
        cm.locked_directory_listing(root, "provisions", "us", "statute")


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (("sources", "us", "statute"), "not a single-file artifact class"),
        (("provisions", "../us", "statute"), "invalid scope component"),
        (("provisions", "us", "Statute"), "invalid scope component"),
    ],
)
def test_listing_refuses_other_classes_and_components(tmp_path, arguments, message):
    with pytest.raises(cm.CorpusMaterializationError, match=message):
        cm.locked_directory_listing(tmp_path, *arguments)


_LISTING_CLASSES = ("provisions", "inventory", "coverage", "sources")
_LISTING_DIRECTORIES = (("us-or", "manual"), ("us-ut", "manual"), ("us", "statute"))


@st.composite
def _locked_scopes(draw):
    scopes = draw(
        st.dictionaries(
            st.tuples(
                st.sampled_from(_LISTING_DIRECTORIES),
                st.from_regex(r"[a-z0-9][a-z0-9.-]{0,12}", fullmatch=True),
            ),
            st.sets(st.sampled_from(_LISTING_CLASSES), min_size=1),
            max_size=8,
        )
    )
    pins: dict[str, bytes] = {}
    for ((jurisdiction, document_class), version), classes in scopes.items():
        prefix = f"{jurisdiction}/{document_class}"
        for artifact_class in classes:
            path = {
                "provisions": f"data/corpus/provisions/{prefix}/{version}.jsonl",
                "inventory": f"data/corpus/inventory/{prefix}/{version}.json",
                "coverage": f"data/corpus/coverage/{prefix}/{version}.json",
                "sources": f"data/corpus/sources/{prefix}/{version}/s.html",
            }[artifact_class]
            pins[path] = path.encode()
    return pins


@settings(
    max_examples=100,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(_locked_scopes())
def test_property_listing_is_the_locked_files_of_that_class_and_directory(pins):
    """Invariant: a listing is exactly the lock entries of its class that sit
    directly in its directory, the files a fetched checkout would hold there."""

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        _write_locks(root, pins)
        for artifact_class in cm.PLACEABLE_ARTIFACT_CLASSES:
            for jurisdiction, document_class in _LISTING_DIRECTORIES:
                parent = f"data/corpus/{artifact_class}/{jurisdiction}/{document_class}"
                expected = {
                    path: cm.LockEntry(hashlib.sha256(data).hexdigest(), len(data))
                    for path, data in pins.items()
                    if path.rpartition("/")[0] == parent
                }
                assert (
                    cm.locked_directory_listing(
                        root, artifact_class, jurisdiction, document_class
                    )
                    == expected
                )


# ---------------------------------------------------------------- retries

# The shared validate-rulespec workflow runs `corpus-fetch --json` again only
# when every failed artifact's reason matches TRANSIENT_REASON and none matches
# WRONG_BYTES_REASON (TheAxiomFoundation/.github, "Place the pinned corpus
# release's provisions"). These copies pin the reasons this module writes to
# what that workflow reads.
TRANSIENT_REASON = re.compile(
    r"(?:^|; )r2: (?:HTTP (?:408|429|5[0-9][0-9]) for |request for \S+ failed: |read failed: )"
)
WRONG_BYTES_REASON = re.compile(
    r"sha256 does not match|supplied more than|supplied [0-9]+ bytes but|holds [0-9]+ bytes but"
)
TRANSIENT_OUTCOMES = ("transient", "broken")
FINAL_OUTCOMES = (
    "absent",
    "raises",
    "correct",
    "wrong_bytes",
    "truncated",
    "oversized",
)


class ScriptedSource:
    """Plays one scripted outcome per call for each artifact; the last repeats.

    ``transient`` fails before any byte; ``broken`` streams half the bytes and
    then fails transiently; the rest behave as in :class:`FakeSource`.
    """

    def __init__(self, label: str, scripts: dict[str, tuple[bytes, list[str]]]):
        self.label = label
        self.scripts = scripts
        self.calls: dict[str, int] = {}

    def open(self, artifact):
        data, outcomes = self.scripts.get(artifact.sha256, (b"", ["absent"]))
        call = self.calls.get(artifact.sha256, 0)
        self.calls[artifact.sha256] = call + 1
        outcome = outcomes[min(call, len(outcomes) - 1)]
        if outcome == "transient":
            raise cm.TransientSourceError("HTTP 503 for objects/sha256/scripted")
        if outcome == "broken":

            def broken():
                yield data[: len(data) // 2]
                raise cm.TransientSourceError("read failed: ConnectionResetError()")

            return broken()
        if outcome == "absent":
            return None
        if outcome == "raises":
            raise cm.SourceError("HTTP 403 for objects/sha256/scripted")
        payload = {
            "correct": data,
            "wrong_bytes": bytes(b ^ 0xFF for b in data),
            "truncated": data[:-1],
            "oversized": data + b"!",
        }[outcome]
        return iter([payload])


def _policy(now: list[float] | None = None, **kwargs):
    """A RetryPolicy on a fake clock (``now[0]``) that its waits advance;
    returns the policy and the list of its waits."""

    waits: list[float] = []
    now = [0.0] if now is None else now

    def sleep(seconds: float) -> None:
        waits.append(seconds)
        now[0] += seconds

    kwargs.setdefault("jitter", lambda: 1.0)
    return cm.RetryPolicy(sleep=sleep, clock=lambda: now[0], **kwargs), waits


def _scripted(tmp_path, data, *scripts, **policy):
    """Place PROVISIONS from sources scripted with ``scripts`` (one list each)."""

    art = _artifact(PROVISIONS, data)
    _write_locks(tmp_path, {PROVISIONS: data})
    sources = [
        ScriptedSource(f"s{index}", {art.sha256: (data, list(outcomes))})
        for index, outcomes in enumerate(scripts)
    ]
    retry, waits = _policy(**policy)
    report = cm.materialize_release_artifacts(
        tmp_path, [art], sources=_factory(*sources), retry=retry
    )
    return report, [source.calls.get(art.sha256, 0) for source in sources], waits


@pytest.mark.parametrize("failure", TRANSIENT_OUTCOMES)
def test_a_source_that_fails_transiently_then_serves_is_asked_again(tmp_path, failure):
    data = b'{"citation_path": "x"}\n'

    report, calls, waits = _scripted(tmp_path, data, [failure, failure, "correct"])

    assert report.ok and report.materialized == {PROVISIONS: "s0"}
    assert (tmp_path / PROVISIONS).read_bytes() == data
    assert calls == [3]
    assert waits == [4.0, 8.0]
    assert report.retried == {PROVISIONS: 2}
    assert report.to_mapping()["retried"] == {PROVISIONS: 2}
    assert _leftovers(tmp_path) == []


def test_a_source_that_always_fails_transiently_stops_at_the_policy_bound(tmp_path):
    data = b"row\n"

    report, calls, waits = _scripted(
        tmp_path, data, ["transient"], attempts=4, max_delay=10.0
    )

    assert not report.ok
    assert calls == [4]
    assert waits == [4.0, 8.0, 10.0]
    assert report.retried == {PROVISIONS: 3}
    assert report.failed[PROVISIONS] == (
        "s0: HTTP 503 for objects/sha256/scripted (asked 4 times)"
    )
    # Nothing placed, and no scope directory left from any attempt.
    assert _files(tmp_path) == []
    assert not (tmp_path / "data" / "corpus" / "provisions").exists()
    assert _leftovers(tmp_path) == []


@pytest.mark.parametrize("mismatch", ["wrong_bytes", "truncated", "oversized"])
@pytest.mark.parametrize("before", [[], ["transient"], ["broken"]])
def test_bytes_that_do_not_verify_are_never_retried_into_acceptance(
    tmp_path, mismatch, before
):
    """A source whose bytes failed verification is not asked again, even when
    its next answer would be the release's bytes."""

    data = b"0123456789\n"

    report, calls, waits = _scripted(
        tmp_path, data, [*before, mismatch, "correct"], attempts=5
    )

    assert not report.ok and PROVISIONS not in report.materialized
    assert calls == [len(before) + 1]
    assert len(waits) == len(before)
    assert WRONG_BYTES_REASON.search(report.failed[PROVISIONS])
    assert _files(tmp_path) == []
    assert _leftovers(tmp_path) == []


@pytest.mark.parametrize("final", ["absent", "raises"])
def test_absent_and_final_errors_are_not_retried(tmp_path, final):
    report, calls, waits = _scripted(tmp_path, b"row\n", [final, "correct"])

    assert not report.ok
    assert calls == [1]
    assert waits == [] and report.retried == {}


def test_a_retry_asks_only_the_sources_that_failed_transiently_in_order(tmp_path):
    data = b"row\n"

    report, calls, waits = _scripted(
        tmp_path,
        data,
        ["transient", "absent"],  # asked again; absent on the retry
        ["wrong_bytes", "correct"],  # final: would place if asked again
        ["absent", "correct"],  # final: would place if asked again
        ["transient", "correct"],  # asked again; places on the retry
    )

    assert report.materialized == {PROVISIONS: "s3"}
    assert calls == [2, 1, 1, 2]
    assert len(waits) == 1


def test_a_failure_lists_every_source_with_how_often_it_was_asked(tmp_path):
    report, _calls, _waits = _scripted(
        tmp_path, b"row\n", ["absent"], ["transient"], ["raises"], attempts=2
    )

    assert report.failed[PROVISIONS] == (
        "s0: absent; s1: HTTP 503 for objects/sha256/scripted (asked 2 times); "
        "s2: HTTP 403 for objects/sha256/scripted"
    )


def test_one_attempt_turns_retrying_off(tmp_path):
    report, calls, waits = _scripted(
        tmp_path, b"row\n", ["transient", "correct"], attempts=1
    )

    assert not report.ok
    assert calls == [1] and waits == [] and report.retried == {}


def test_the_retry_budget_is_shared_by_every_artifact_of_a_run(tmp_path):
    """An outage costs a run about one budget of waiting, not one per artifact."""

    payloads = [f"row {index}\n".encode() for index in range(5)]
    artifacts = [
        _artifact(f"data/corpus/provisions/j{index}/statute/v{index}.jsonl", data)
        for index, data in enumerate(payloads)
    ]
    _write_locks(tmp_path, {art.path: data for art, data in zip(artifacts, payloads)})
    source = ScriptedSource(
        "r2",
        {art.sha256: (data, ["transient"]) for art, data in zip(artifacts, payloads)},
    )
    retry, waits = _policy(attempts=10, budget=10.0)

    report = cm.materialize_release_artifacts(
        tmp_path, artifacts, sources=_factory(source), retry=retry
    )

    assert len(report.failed) == len(artifacts)
    assert waits == [4.0, 6.0]  # the second wait is cut to what is left
    assert sum(waits) <= 10.0
    assert [source.calls[art.sha256] for art in artifacts] == [3, 1, 1, 1, 1]
    assert report.retried == {artifacts[0].path: 2}


class TickingSource(ScriptedSource):
    """A ScriptedSource whose requests for an artifact take ``ticks[sha256]``
    seconds of the shared fake clock ``now``."""

    def __init__(self, label, scripts, now: list[float], ticks: dict[str, float]):
        super().__init__(label, scripts)
        self.now = now
        self.ticks = ticks

    def open(self, artifact):
        self.now[0] += self.ticks.get(artifact.sha256, 0.0)
        return super().open(artifact)


def _paths(count: int) -> list[tuple[VerifiedReleaseArtifact, bytes]]:
    payloads = [f"row {index}\n".encode() for index in range(count)]
    return [
        (_artifact(f"data/corpus/provisions/j{i}/statute/v{i}.jsonl", data), data)
        for i, data in enumerate(payloads)
    ]


def _run(tmp_path, pairs, *sources, **policy):
    _write_locks(tmp_path, {art.path: data for art, data in pairs})
    retry, waits = _policy(**policy)
    report = cm.materialize_release_artifacts(
        tmp_path, [art for art, _ in pairs], sources=_factory(*sources), retry=retry
    )
    return report, waits


@pytest.mark.parametrize("failure", TRANSIENT_OUTCOMES)
def test_downloads_between_two_failures_do_not_spend_the_budget(tmp_path, failure):
    """Failures far apart in a long fetch are each retried: only waits and
    retry passes are charged, not the first passes in between."""

    pairs = _paths(5)
    now = [0.0]
    scripts, ticks = {}, {}
    for index, (art, data) in enumerate(pairs):
        blip = index in (0, 4)
        scripts[art.sha256] = (data, [failure, "correct"] if blip else ["correct"])
        ticks[art.sha256] = 0.0 if blip else 100.0  # long downloads in between
    source = TickingSource("r2", scripts, now, ticks)

    report, waits = _run(tmp_path, pairs, source, now=now, budget=10.0)

    assert report.ok and len(report.materialized) == 5
    assert waits == [4.0, 4.0]
    assert report.retried == {pairs[0][0].path: 1, pairs[4][0].path: 1}


def test_retry_passes_spend_the_budget(tmp_path):
    """A retry pass that hangs (R2 timeouts) is charged, so a hanging source
    costs a run about one budget, not a budget per artifact."""

    (a0, d0), (a1, d1) = pairs = _paths(2)
    now = [0.0]
    source = TickingSource(
        "r2",
        {a0.sha256: (d0, ["transient"]), a1.sha256: (d1, ["transient", "correct"])},
        now,
        {a0.sha256: 100.0},
    )

    report, waits = _run(tmp_path, pairs, source, now=now, budget=60.0)

    # a0: 4 s wait, then a 100 s retry pass: the 60 s budget is spent.
    assert waits == [4.0]
    assert source.calls == {a0.sha256: 2, a1.sha256: 1}
    assert set(report.failed) == {a0.path, a1.path}


@pytest.mark.parametrize("ending", ["correct", "absent"])
def test_a_slow_retry_pass_that_ends_an_artifact_spends_the_budget(tmp_path, ending):
    """A retry pass after which no wait comes (it places, or finds nothing
    left to ask) is charged when the artifact ends."""

    (a0, d0), (a1, d1) = pairs = _paths(2)
    now = [0.0]
    source = TickingSource(
        "r2",
        {
            a0.sha256: (d0, ["transient", ending]),
            a1.sha256: (d1, ["transient", "correct"]),
        },
        now,
        {a0.sha256: 50.0},
    )

    report, waits = _run(tmp_path, pairs, source, now=now, budget=20.0)

    # a0: a 4 s wait and a 50 s retry pass spend the 20 s budget.
    assert waits == [4.0]
    assert source.calls == {a0.sha256: 2, a1.sha256: 1}
    assert a1.path in report.failed
    if ending == "correct":
        assert report.materialized == {a0.path: "r2"}
    else:
        assert a0.path in report.failed


def test_a_recovering_source_does_not_refill_the_budget(tmp_path):
    """R2 throttling every object, each served on its third try, costs a run
    one budget of waiting; artifacts after it fail fast for the workflow to
    rerun, instead of each waiting again."""

    pairs = _paths(3)
    source = ScriptedSource(
        "r2",
        {
            art.sha256: (data, ["transient", "transient", "correct"])
            for art, data in pairs
        },
    )

    report, waits = _run(tmp_path, pairs, source, budget=10.0)

    assert waits == [4.0, 6.0]  # the second wait is cut to what is left
    assert report.materialized == {pairs[0][0].path: "r2"}
    assert set(report.failed) == {pairs[1][0].path, pairs[2][0].path}
    assert [source.calls[art.sha256] for art, _ in pairs] == [3, 1, 1]


def test_retry_policy_defaults_and_bounds():
    policy = cm.RetryPolicy()
    assert (policy.attempts, policy.base_delay, policy.max_delay, policy.budget) == (
        3,
        4.0,
        30.0,
        60.0,
    )
    for bad in (
        {"attempts": 0},
        {"attempts": 2.0},
        {"base_delay": -1.0},
        {"max_delay": float("nan")},
        {"budget": -0.5},
        {"budget": float("inf")},
        {"attempts": True},
        {"budget": False},
        {"budget": 10**400},  # finite, but too large for a float
        {"max_delay": 1e300},  # finite, but more than time.sleep takes
        {"base_delay": 24 * 3600 + 1},
    ):
        with pytest.raises(ValueError):
            cm.RetryPolicy(**bad)
    edge = cm.RetryPolicy(base_delay=0, max_delay=24 * 3600, budget=24 * 3600)
    assert (edge.base_delay, edge.max_delay, edge.budget) == (0, 86400, 86400)
    # A huge retry number neither overflows nor passes the cap.
    assert cm.RetryPolicy(jitter=lambda: 1.0).delay(10**6) == 30.0
    # A jitter outside [0, 1], or NaN, falls back to the full delay.
    for odd in (float("nan"), -1.0, 2.0):
        assert cm.RetryPolicy(jitter=lambda odd=odd: odd).delay(1) == 4.0


def test_materialization_retries_with_the_default_policy(tmp_path, monkeypatch):
    """Callers that pass no policy (corpus-fetch, the resolver) get retries."""

    real = cm.RetryPolicy
    waits: list[float] = []

    def default_policy():
        return real(sleep=waits.append, clock=lambda: 0.0, jitter=lambda: 1.0)

    monkeypatch.setattr(cm, "RetryPolicy", default_policy)
    data = b"row\n"
    art = _artifact(PROVISIONS, data)
    _write_locks(tmp_path, {PROVISIONS: data})
    source = ScriptedSource("r2", {art.sha256: (data, ["transient", "correct"])})

    report = cm.materialize_release_artifacts(tmp_path, [art], sources=_factory(source))

    assert report.materialized == {PROVISIONS: "r2"}
    assert waits == [4.0]


def test_retry_delays_back_off_with_jitter_up_to_the_cap():
    assert cm.RetryPolicy(jitter=lambda: 0.0).delay(1) == 2.0
    assert cm.RetryPolicy(jitter=lambda: 1.0).delay(1) == 4.0
    assert cm.RetryPolicy(jitter=lambda: 1.0).delay(2) == 8.0
    assert cm.RetryPolicy(jitter=lambda: 1.0).delay(10) == 30.0
    assert cm.RetryPolicy(jitter=lambda: 0.0).delay(10) == 15.0


def test_r2_failures_are_transient_only_where_asking_again_can_help():
    data = b"0123456789\n"
    art = _artifact(PROVISIONS, data)

    def failing(code):
        return lambda r, timeout: (_ for _ in ()).throw(_http_error(code))

    for code in (408, 429, 500, 503, 520, 599):
        with pytest.raises(cm.TransientSourceError, match=f"HTTP {code} for"):
            _r2(failing(code)).open(art)
    for code in (400, 401, 403, 501, 505, 510, 511):
        with pytest.raises(cm.SourceError, match=f"HTTP {code}") as raised:
            _r2(failing(code)).open(art)
        assert not isinstance(raised.value, cm.TransientSourceError)
    with pytest.raises(cm.SourceError, match="object holds 99 bytes") as raised:
        _r2(lambda r, timeout: _Response(data, "99")).open(art)
    assert not isinstance(raised.value, cm.TransientSourceError)
    with pytest.raises(cm.TransientSourceError, match="request for .* failed"):
        _r2(lambda r, timeout: (_ for _ in ()).throw(TimeoutError("timed out"))).open(
            art
        )

    # A body framed by the release's Content-Length that ends short, or whose
    # read breaks, is transient, and the response is closed either way.
    short = _Response(data[:4], str(len(data)))
    with pytest.raises(cm.TransientSourceError, match="ended after 4 of 11 bytes"):
        b"".join(_r2(lambda r, timeout: short).open(art))
    assert short.closed

    import http.client

    class Broken(_Response):
        def read(self, size=-1):
            raise http.client.IncompleteRead(b"012", 8)

    broken = Broken(data, str(len(data)))
    with pytest.raises(cm.TransientSourceError, match="read failed: IncompleteRead"):
        b"".join(_r2(lambda r, timeout: broken).open(art))
    assert broken.closed
    # With no Content-Length, or with chunked framing, the client may have
    # held bytes the placement never saw, so a broken read is final.
    chunked = type("Chunked", (Broken,), {"chunked": True})
    for undeclared in (Broken(data), chunked(data, str(len(data)))):
        with pytest.raises(
            cm.SourceError, match="read failed: IncompleteRead"
        ) as raised:
            b"".join(_r2(lambda r, timeout, u=undeclared: u).open(art))
        assert not isinstance(raised.value, cm.TransientSourceError)
        assert undeclared.closed
    # With no Content-Length, or with chunked framing, a short body streams as
    # it is, for the placement to refuse as wrong bytes, and is closed too.
    for bare in (_Response(data[:4]), _ChunkedResponse(data[:4], str(len(data)))):
        assert b"".join(_r2(lambda r, timeout, bare=bare: bare).open(art)) == data[:4]
        assert bare.closed
    # A longer body streams on, for the placement to refuse.
    assert (
        b"".join(_r2(lambda r, timeout: _Response(data + b"!")).open(art))
        == data + b"!"
    )


def test_r2_reads_a_real_http_client_responses_framing():
    """The length and chunked checks read what http.client really sets."""

    data = b"0123456789\n"
    art = _artifact(PROVISIONS, data)

    def fetch(answer):
        return b"".join(_r2(lambda r, timeout: answer).open(art))

    # A Content-Length body that ends short: the connection dropped.
    short = _http_response(b"Content-Length: 11\r\n", data[:4])
    with pytest.raises(cm.TransientSourceError, match="ended after 4 of 11 bytes"):
        fetch(short)
    assert short.isclosed()
    # A chunked body that ends cleanly after 4 bytes sent all it had, whatever
    # Content-Length it also carries: the placement refuses it as wrong bytes.
    whole = _http_response(
        b"Content-Length: 11\r\nTransfer-Encoding: chunked\r\n",
        b"4\r\n" + data[:4] + b"\r\n0\r\n\r\n",
    )
    assert whole.chunked is True
    assert fetch(whole) == data[:4]
    # A chunked body that breaks off makes http.client raise. It is final:
    # http.client may hold a whole chunk the placement never sees.
    broken = _http_response(b"Transfer-Encoding: chunked\r\n", b"4\r\n0123\r\n8\r\n45")
    with pytest.raises(cm.SourceError, match="read failed: IncompleteRead") as raised:
        fetch(broken)
    assert not isinstance(raised.value, cm.TransientSourceError)
    # http.client leaves a broken chunked response open; the source closes it.
    assert broken.isclosed()
    # One whole chunk of 12 bytes for an 11-byte artifact, then the connection
    # drops: http.client keeps all 12 in its IncompleteRead, unseen.
    oversized = _http_response(
        b"Transfer-Encoding: chunked\r\n", b"c\r\n" + data + b"!\r\n"
    )
    with pytest.raises(
        cm.SourceError, match=r"IncompleteRead\(12 bytes read\)"
    ) as raised:
        fetch(oversized)
    assert not isinstance(raised.value, cm.TransientSourceError)
    # The same, with a Content-Length that matches the release: http.client
    # frames by the chunks and ignores it, so the break is still final.
    both = _http_response(
        b"Content-Length: 11\r\nTransfer-Encoding: chunked\r\n",
        b"c\r\n" + data + b"!\r\n",
    )
    with pytest.raises(
        cm.SourceError, match=r"IncompleteRead\(12 bytes read\)"
    ) as raised:
        fetch(both)
    assert not isinstance(raised.value, cm.TransientSourceError)


def test_an_r2_body_that_may_hide_extra_bytes_is_not_asked_again(tmp_path):
    """A chunked body that broke off after more bytes than the release lists
    never gets a second chance from the same source, even if the next answer
    would be right."""

    data = b"0123456789\n"
    art = _artifact(PROVISIONS, data)
    _write_locks(tmp_path, {PROVISIONS: data})
    answers = [
        _http_response(b"Transfer-Encoding: chunked\r\n", b"c\r\n" + data + b"!\r\n"),
        _http_response(b"Content-Length: 11\r\n", data),
    ]
    opens = []

    def opener(request, timeout):
        opens.append(1)
        return answers[len(opens) - 1]

    retry, waits = _policy()
    report = cm.materialize_release_artifacts(
        tmp_path, [art], sources=_factory(_r2(opener)), retry=retry
    )

    assert report.materialized == {}
    assert report.failed[PROVISIONS] == "r2: read failed: IncompleteRead(12 bytes read)"
    assert (len(opens), waits, report.retried) == (1, [], {})
    assert not (tmp_path / PROVISIONS).exists()
    assert _leftovers(tmp_path) == []


def test_r2_reasons_are_the_ones_the_shared_workflow_retries(tmp_path):
    """validate-rulespec reruns corpus-fetch on these reasons and never on bytes
    that do not match the release (see TRANSIENT_REASON)."""

    data = b"0123456789\n"
    art = _artifact(PROVISIONS, data)
    _write_locks(tmp_path, {PROVISIONS: data})
    retry, _waits = _policy(attempts=2)

    def place(opener):
        return cm.materialize_release_artifacts(
            tmp_path, [art], sources=_factory(_r2(opener)), retry=retry
        ).failed[PROVISIONS]

    for reason in (
        place(lambda r, timeout: (_ for _ in ()).throw(_http_error(503))),
        place(lambda r, timeout: (_ for _ in ()).throw(OSError("reset"))),
        place(lambda r, timeout: _Response(data[:4], str(len(data)))),
    ):
        assert TRANSIENT_REASON.search(reason), reason
        assert not WRONG_BYTES_REASON.search(reason), reason
    for reason in (
        place(lambda r, timeout: _Response(bytes(11), str(len(data)))),
        place(lambda r, timeout: _Response(data + b"!")),
        place(lambda r, timeout: _Response(data, "99")),
        place(lambda r, timeout: _Response(data[:4])),  # short, no Content-Length
        place(lambda r, timeout: _ChunkedResponse(data[:4], str(len(data)))),
    ):
        assert WRONG_BYTES_REASON.search(reason), reason
        assert not TRANSIENT_REASON.search(reason), reason
    # A broken read with no declared length is final here, and it still reads
    # "read failed:", so the workflow reruns the fetch as it did before this
    # source retried anything itself; the rerun verifies every byte again.
    broken = place(
        lambda r, timeout: _http_response(
            b"Transfer-Encoding: chunked\r\n", b"c\r\n" + data + b"!\r\n"
        )
    )
    assert "(asked" not in broken
    assert TRANSIENT_REASON.search(broken), broken
    assert not WRONG_BYTES_REASON.search(broken), broken


def test_an_r2_read_that_breaks_mid_stream_is_placed_on_a_retry(tmp_path):
    data = b"0123456789" * 3
    art = _artifact(PROVISIONS, data)
    _write_locks(tmp_path, {PROVISIONS: data})
    opens = []

    class Broken(_Response):
        def read(self, size=-1):
            if self.tell() >= 10:
                raise ConnectionResetError("peer reset")
            return super().read(min(size, 10))

    def opener(request, timeout):
        opens.append(1)
        body = Broken if len(opens) == 1 else _Response
        return body(data, str(len(data)))

    retry, waits = _policy()
    report = cm.materialize_release_artifacts(
        tmp_path, [art], sources=_factory(_r2(opener)), retry=retry
    )

    assert report.materialized == {PROVISIONS: "r2"}
    assert (tmp_path / PROVISIONS).read_bytes() == data
    assert len(opens) == 2 and len(waits) == 1
    assert report.retried == {PROVISIONS: 1}
    assert _leftovers(tmp_path) == []


def _model(
    scripts: list[list[str]], attempts: int, budget: float, spent: float, tick: float
) -> tuple[int | None, list[int], int, list[float], float]:
    """Reference placement of one artifact whose every request takes ``tick``
    seconds of a clock that otherwise only waits advance.

    Returns (placing source, calls per source, passes, waits, budget spent).
    Waits and retry passes are charged; first passes are not. Delays are the
    jitter-1 ceilings: 4, 8, 16 ... capped at 30.
    """

    calls = [0] * len(scripts)
    pending = list(range(len(scripts)))
    passes = 0
    waits: list[float] = []
    while pending:
        passes += 1
        transient = []
        elapsed = 0.0
        for index in pending:
            outcomes = scripts[index]
            outcome = outcomes[min(calls[index], len(outcomes) - 1)]
            calls[index] += 1
            elapsed += tick
            if outcome == "correct":
                if passes > 1:
                    spent += elapsed
                return index, calls, passes, waits, spent
            if outcome in TRANSIENT_OUTCOMES:
                transient.append(index)
        if passes > 1:
            spent += elapsed
        if not transient or passes >= attempts or budget - spent <= 0:
            break
        pause = min(30.0, 4.0 * 2 ** (passes - 1), budget - spent)
        waits.append(pause)
        spent += pause
        pending = transient
    return None, calls, passes, waits, spent


@st.composite
def _retry_scenarios(draw):
    count = draw(st.integers(min_value=1, max_value=3))
    payloads = draw(
        st.lists(
            st.binary(min_size=1, max_size=200),
            min_size=count,
            max_size=count,
            unique_by=lambda b: hashlib.sha256(b).hexdigest(),
        )
    )
    source_count = draw(st.integers(min_value=0, max_value=3))
    outcome = st.sampled_from(TRANSIENT_OUTCOMES + FINAL_OUTCOMES)
    plan = [
        [draw(st.lists(outcome, min_size=1, max_size=4)) for _ in range(source_count)]
        for _ in payloads
    ]
    attempts = draw(st.integers(min_value=1, max_value=4))
    # Whole seconds keep the fake clock's arithmetic exact; the largest budget
    # a policy takes, a day, is never spent here.
    budget = draw(st.one_of(st.integers(min_value=0, max_value=40), st.just(24 * 3600)))
    ticks = draw(
        st.lists(st.sampled_from([0, 1, 5, 30]), min_size=count, max_size=count)
    )
    return payloads, plan, attempts, float(budget), [float(t) for t in ticks]


@_PROPERTY_SETTINGS
@given(_retry_scenarios())
def test_property_retries_match_the_reference_and_place_only_verified_bytes(scenario):
    """For any scripted sources, attempts and budget: the placing source,
    every source's call count, the retried count and every wait match the
    reference model; a source is asked again only after a transient failure;
    the waits never exceed the budget; placed bytes are the release's."""

    payloads, plan, attempts, budget, ticks = scenario
    with tempfile.TemporaryDirectory() as raw:
        root = Path(raw).resolve()
        artifacts = [
            _artifact(f"data/corpus/provisions/j{i}/statute/v{i}.jsonl", data)
            for i, data in enumerate(payloads)
        ]
        _write_locks(root, {art.path: data for art, data in zip(artifacts, payloads)})
        source_count = len(plan[0])
        now = [0.0]
        tick_of = {art.sha256: ticks[a] for a, art in enumerate(artifacts)}
        sources = [
            TickingSource(
                f"s{index}",
                {
                    art.sha256: (payloads[a], plan[a][index])
                    for a, art in enumerate(artifacts)
                },
                now,
                tick_of,
            )
            for index in range(source_count)
        ]
        retry, waits = _policy(now, attempts=attempts, budget=budget)

        report = cm.materialize_release_artifacts(
            root, artifacts, sources=_factory(*sources), retry=retry
        )

        expected_waits: list[float] = []
        spent = 0.0
        for a, art in enumerate(artifacts):
            scripts = [plan[a][index] for index in range(source_count)]
            placer, calls, passes, model_waits, spent = _model(
                scripts, attempts, budget, spent, ticks[a]
            )
            expected_waits += model_waits
            assert [s.calls.get(art.sha256, 0) for s in sources] == calls
            for index, script in enumerate(scripts):
                answers = [script[min(k, len(script) - 1)] for k in range(calls[index])]
                # Every answer but the last was a transient failure.
                assert all(answer in TRANSIENT_OUTCOMES for answer in answers[:-1])
            assert report.retried.get(art.path, 0) == max(passes - 1, 0)
            target = root / art.path
            if placer is not None:
                assert report.materialized[art.path] == f"s{placer}"
                assert target.read_bytes() == payloads[a]
            else:
                assert art.path in report.failed
                assert not target.exists()
        assert waits == expected_waits
        assert sum(waits) <= budget
        assert _leftovers(root) == []
