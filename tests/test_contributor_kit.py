"""Contributor encode kit: pool split, one attempt per unit, runner mapping."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import threading
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from axiom_encode import engine_binding
from axiom_encode.encode_queue import kit, model
from axiom_encode.encode_queue.cli import run_queue, seed_document
from axiom_encode.encode_queue.model import QueueError
from axiom_encode.encode_queue.service import EncodeQueue
from axiom_encode.encode_queue.store import LocalFileStore
from axiom_encode.engine_binding import (
    ENGINE_BINARY_NAME,
    write_engine_binding_receipt,
)
from axiom_encode.repo_routing import (
    canonical_rulespec_root_identity,
    inspect_canonical_rulespec_checkout,
)
from axiom_encode.toolchain import load_rulespec_local_corpus_release
from tests.environment_assertions import hides_environment

START = datetime(2026, 12, 11, 12, 0, 0, tzinfo=UTC)
VERSION = "0.2.2435"
FLOOR = kit.CONTRIBUTOR_RUNTIME_FLOOR
FLOOR_COMMIT = kit.CONTRIBUTOR_RUNTIME_FLOOR_COMMIT


@pytest.fixture(autouse=True)
def _floor_at_test_version(monkeypatch: pytest.MonkeyPatch) -> None:
    # The fixtures install runtime VERSION; the floor tests set their own.
    monkeypatch.setattr(kit, "CONTRIBUTOR_RUNTIME_FLOOR", VERSION)


OWNER = {"machine": "main-1", "person": "owner"}
HELPER = {"machine": "contrib-1", "person": "helper"}


class Clock:
    def __init__(self) -> None:
        self.now = START

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: int) -> None:
        self.now += timedelta(seconds=seconds)


def cite(state: str, n: int) -> str:
    return f"us-{state}/statute/{n}"


def seeded(
    queue: EncodeQueue, package: str, citations: list[str], *, person: str = "owner"
) -> None:
    document, left_out = seed_document(
        package,
        [{"citation_path": c} for c in citations],
        worklist_sha256="0" * 64,
        main_modules=set(),
        main_cited=set(),
        open_prs={},
        now=START,
        inputs={"rulespec_ref": "a" * 40},
    )
    assert left_out == {"invalid": [], "repeated": [], "on_main": []}
    queue.apply_build({package: document}, person=person, keep_attempted=True)


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """No `gh` call and no RuleSpec scan in tests unless a test sets one."""

    monkeypatch.setattr(kit, "rulespec_open_prs", lambda: {})
    monkeypatch.setattr(kit, "units_on_main", lambda rulespec, citations: set())


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def queue(tmp_path: Path, clock: Clock) -> EncodeQueue:
    q = EncodeQueue(
        LocalFileStore(tmp_path / "store", clock=clock), sleep=lambda _: None
    )
    q.add_package("income_tax", "us-pa", person="owner")
    q.add_package("income_tax", "us-ny", person="owner")
    q.add_package("snap", "us-pa", person="owner")
    seeded(q, "income_tax-us-pa", [cite("pa", n) for n in range(1, 7)])
    seeded(q, "income_tax-us-ny", [cite("ny", n) for n in range(1, 4)])
    seeded(q, "snap-us-pa", [cite("pa", n) for n in range(50, 54)])
    for package in ("income_tax-us-pa", "income_tax-us-ny"):
        q.set_package_policy(
            package, person="owner", assigned_to="helper", one_attempt=True
        )
    q.set_package_policy(
        "snap-us-pa", person="owner", assigned_to="owner", one_attempt=True
    )
    return q


def claim(q: EncodeQueue, owner: dict, count: int = 1, **extra) -> list[dict]:
    return q.claim(**owner, encoder_version=VERSION, count=count, **extra)


def state_of(q: EncodeQueue, citation: str) -> dict:
    for package in q.status()["packages"]:
        for row in package["units"]:
            if row["citation"] == citation:
                return row
    raise AssertionError(citation)


# ------------------------------------------------------- pool split


def test_two_machines_never_get_the_same_unit(queue: EncodeQueue) -> None:
    mine = claim(queue, HELPER, count=40)
    theirs = claim(queue, OWNER, count=40)
    assert {u["package"] for u in mine} == {"income_tax-us-pa", "income_tax-us-ny"}
    assert {u["package"] for u in theirs} == {"snap-us-pa"}
    assert not {u["citation"] for u in mine} & {u["citation"] for u in theirs}
    assert claim(queue, HELPER, count=40) == []


def test_a_package_of_another_person_is_refused(queue: EncodeQueue) -> None:
    with pytest.raises(QueueError, match="assigned to owner"):
        claim(queue, HELPER, package="snap-us-pa")
    with pytest.raises(QueueError, match="assigned to helper"):
        claim(queue, OWNER, package="income_tax-us-pa")


def test_concurrent_claims_from_two_machines_have_no_duplicate(
    tmp_path: Path, clock: Clock
) -> None:
    store = LocalFileStore(tmp_path / "store", clock=clock)
    q = EncodeQueue(store, sleep=lambda _: None)
    q.add_package("income_tax", "us-pa", person="owner")
    seeded(q, "income_tax-us-pa", [cite("pa", n) for n in range(1, 31)])
    got: list[str] = []
    lock = threading.Lock()

    def worker(machine: str) -> None:
        client = EncodeQueue(store, sleep=lambda _: None)
        owner = {"machine": machine, "person": "helper"}
        while True:
            units = claim(client, owner, count=2)
            if not units:
                return
            with lock:
                got.extend(u["citation"] for u in units)

    threads = [threading.Thread(target=worker, args=(f"m{i}",)) for i in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(got) == sorted(cite("pa", n) for n in range(1, 31))
    assert len(got) == len(set(got))


def test_unassign_opens_a_package(queue: EncodeQueue) -> None:
    queue.set_package_policy("snap-us-pa", person="owner", unassign=True)
    assert claim(queue, HELPER, package="snap-us-pa")


# ------------------------------------------------------ one attempt


def test_an_expired_reserved_lease_is_not_an_attempt(
    queue: EncodeQueue, clock: Clock
) -> None:
    [unit] = claim(queue, HELPER)
    clock.advance(31 * 60 + model.LEASE_GRACE_SECONDS)
    other = {"machine": "contrib-2", "person": "helper"}
    [again] = claim(queue, other)
    assert again["citation"] == unit["citation"]


def test_a_crash_mid_unit_blocks_the_unit(queue: EncodeQueue, clock: Clock) -> None:
    [unit] = claim(queue, HELPER)
    queue.heartbeat({unit["citation"]: unit["lease_id"]}, **HELPER, encoding=True)
    clock.advance(31 * 60 + model.LEASE_GRACE_SECONDS)
    other = {"machine": "contrib-2", "person": "helper"}
    claimed = {u["citation"] for u in claim(queue, other, count=40)}
    assert unit["citation"] not in claimed
    row = state_of(queue, unit["citation"])
    assert row["state"] == "blocked"
    assert "encode started" in row["unblock"]
    with pytest.raises(QueueError, match="override-one-attempt"):
        queue.report(unit["citation"], "ready", person="owner", reason="power loss")
    queue.report(
        unit["citation"],
        "ready",
        person="owner",
        reason="power loss",
        override_one_attempt=True,
    )
    assert state_of(queue, unit["citation"])["state"] == "ready"


def test_a_refused_unit_is_never_offered_again(queue: EncodeQueue) -> None:
    [unit] = claim(queue, HELPER)
    queue.report(
        unit["citation"],
        "refused",
        lease_id=unit["lease_id"],
        **HELPER,
        category="ci:numeric-recall/value-unnamed",
    )
    later = {"machine": "contrib-2", "person": "helper"}
    claimed = queue.claim(**later, encoder_version="0.2.9999", count=40)
    assert unit["citation"] not in {u["citation"] for u in claimed}
    assert state_of(queue, unit["citation"])["state"] == "blocked"


def test_a_new_worklist_keeps_the_memory_of_an_attempt(queue: EncodeQueue) -> None:
    [unit] = claim(queue, HELPER)
    queue.report(
        unit["citation"], "refused", lease_id=unit["lease_id"], **HELPER, category="x"
    )
    seeded(queue, "income_tax-us-pa", [cite("pa", n) for n in range(5, 9)])
    row = state_of(queue, unit["citation"])
    assert row["state"] == "blocked"
    claimed = {u["citation"] for u in claim(queue, HELPER, count=40)}
    assert unit["citation"] not in claimed


def test_a_release_is_not_an_attempt(queue: EncodeQueue) -> None:
    [unit] = claim(queue, HELPER)
    queue.heartbeat({unit["citation"]: unit["lease_id"]}, **HELPER, encoding=True)
    queue.release(unit["citation"], unit["lease_id"], **HELPER)
    [again] = claim(queue, HELPER)
    assert again["citation"] == unit["citation"]


def test_a_package_without_the_policy_keeps_three_refusals(
    queue: EncodeQueue,
) -> None:
    queue.set_package_policy("income_tax-us-ny", person="owner", one_attempt=False)
    [unit] = claim(queue, HELPER, package="income_tax-us-ny")
    queue.report(
        unit["citation"], "refused", lease_id=unit["lease_id"], **HELPER, category="x"
    )
    claimed = queue.claim(
        **HELPER, encoder_version="0.2.9999", count=1, package="income_tax-us-ny"
    )
    assert claimed[0]["citation"] == unit["citation"]


# ----------------------------------------------------------- seed


def test_seed_leaves_out_units_on_main_and_invalid_rows() -> None:
    document, left_out = seed_document(
        "income_tax-us-ks",
        [
            {"citation_path": "us-ks/statute/79-32-296"},
            {"citation_path": "us-ks/statute/79-32-117"},
            {"citation_path": "us-ks/statute/79-32-117"},
            {"citation_path": "not a citation"},
            {"citation_path": "us-ks/statute/79-32-120"},
        ],
        worklist_sha256="1" * 64,
        main_modules={model.target_path("us-ks/statute/79-32-296")},
        main_cited={"us-ks/statute/79-32-120/a"},
        open_prs={},
        now=START,
        inputs={"rulespec_ref": "b" * 40},
    )
    assert [u["citation"] for u in document["units"]] == ["us-ks/statute/79-32-117"]
    assert left_out["on_main"] == [
        "us-ks/statute/79-32-296",
        "us-ks/statute/79-32-120",
    ]
    assert left_out["repeated"] == ["us-ks/statute/79-32-117"]
    assert left_out["invalid"] == ["not a citation"]
    model.validate_units(document, "income_tax-us-ks")


def test_a_unit_with_an_open_pull_request_is_a_candidate(queue: EncodeQueue) -> None:
    citation = cite("ny", 9)
    document, _ = seed_document(
        "income_tax-us-ny",
        [{"citation_path": citation}],
        worklist_sha256="2" * 64,
        main_modules=set(),
        main_cited=set(),
        open_prs={model.target_path(citation): 3556},
        now=START,
        inputs={"rulespec_ref": "a" * 40},
    )
    queue.apply_build(
        {"income_tax-us-ny": document}, person="owner", keep_attempted=True
    )
    assert state_of(queue, citation)["state"] == "candidate"


def test_a_seeded_package_is_not_rebuilt_unless_named(
    tmp_path: Path, clock: Clock, capsys: pytest.CaptureFixture[str]
) -> None:
    store = tmp_path / "store"
    q = EncodeQueue(LocalFileStore(store, clock=clock), sleep=lambda _: None)
    q.add_package("income_tax", "us-pa", person="owner")
    seeded(q, "income_tax-us-pa", [cite("pa", 1)])
    code = run_queue(
        [
            "--store-dir",
            str(store),
            "build",
            "--corpus",
            str(tmp_path),
            "--rulespec",
            str(tmp_path),
            "--person",
            "owner",
        ]
    )
    assert code == 1
    assert "no package" in capsys.readouterr().err


def test_policy_refuses_bad_input(queue: EncodeQueue) -> None:
    with pytest.raises(QueueError, match="not both"):
        queue.set_package_policy(
            "snap-us-pa", person="owner", assigned_to="helper", unassign=True
        )
    with pytest.raises(QueueError, match="nothing to change"):
        queue.set_package_policy("snap-us-pa", person="owner")
    with pytest.raises(QueueError, match="person must be"):
        queue.set_package_policy("snap-us-pa", person="owner", assigned_to="a b")


def test_an_edited_assignee_is_refused_on_read(queue: EncodeQueue) -> None:
    document = queue._store.snapshot().read("packages.json")  # noqa: SLF001
    document = json.loads(json.dumps(document))
    document["packages"][0]["assigned_to"] = "bad name!"
    with pytest.raises(QueueError, match="person must be"):
        model.validate_packages(document)
    document["packages"][0]["assigned_to"] = "helper"
    document["packages"][0]["one_attempt"] = "yes"
    with pytest.raises(QueueError):
        model.validate_packages(document)


# ------------------------------------------------------- the kit


def lease(citation: str = "us-pa/statute/1") -> dict:
    return {"citation": citation, "lease_id": "income_tax-us-pa:" + "0" * 32}


@pytest.mark.parametrize(
    ("result", "op", "state"),
    [
        (None, "release", None),
        ("rate_limited", "release", None),
        ("interrupted", "report", "blocked"),
        ("infra_error", "report", "blocked"),
        ("unrecorded", "report", "blocked"),
        ("clean_candidate", "report", "candidate"),
        ("refused", "report", "refused"),
        ("deferred_module", "report", "refused"),
        ("non_computational", "report", "refused"),
        ("already_cited_on_main", "report", "blocked"),
        ("context_incomplete", "report", "blocked"),
        ("timeout", "report", "blocked"),
        ("unknown", "report", "blocked"),
        ("incomplete_output", "report", "blocked"),
        ("infra_gave_up", "report", "blocked"),
    ],
)
def test_runner_results_map_to_queue_operations(result, op, state) -> None:
    unit = None if result is None else {"result": result}
    answer = kit.queue_operation(unit, lease(), HELPER)
    assert answer["op"] == op
    assert answer.get("state") == state
    if state == "blocked":
        assert answer["unblock"]


def test_a_page_stop_is_not_reported_as_an_attempt() -> None:
    answer = kit.queue_operation({"result": "context_incomplete"}, lease(), HELPER)
    assert answer["category"] == "context_incomplete"
    assert "before a model call" in answer["unblock"]
    assert "attempted" not in answer["unblock"]


def test_the_category_is_the_first_finding_id() -> None:
    unit = {
        "result": "refused",
        "finding_categories": [
            "ci:complete-source-unit:numeric-recall/value-unnamed",
            "x",
        ],
    }
    assert (
        kit.category_of(unit) == "ci:complete-source-unit:numeric-recall/value-unnamed"
    )
    assert kit.category_of({"finding_categories": ["Ünïcode !!"]}) == "n-code"
    assert kit.category_of({}) == "refused-without-finding-id"


def test_stop_rules_follow_the_live_guard() -> None:
    limited = {
        "units": [{"result": "clean_candidate"}],
        "parallel": {"pauses": [{"kind": "usage"}]},
    }
    assert kit.stop_reasons(limited, 1)[1] is True
    capacity = {
        "units": [{"result": "clean_candidate"}],
        "parallel": {"pauses": [{"kind": "capacity"}]},
    }
    assert kit.stop_reasons(capacity, 1) == ([], False)
    slow = {"units": [{"result": "timeout"}, {"result": "clean_candidate"}]}
    assert kit.stop_reasons(slow, 2)[1] is True
    same = {
        "units": [{"result": "refused", "finding_categories": ["c"]}] * 4
        + [{"result": "clean_candidate"}]
    }
    reasons, hard = kit.stop_reasons(same, 5)
    assert hard and "same check c" in reasons[0]


def test_api_key_variables_are_found_by_name_and_never_reach_the_runner() -> None:
    environ = {
        "HOME": "/h",
        "USER": "u",
        "PATH": "/usr/bin",
        "OPENAI_API_KEY": "x",
        "ANTHROPIC_BASE_URL": "x",
        "AXIOM_ENCODE_SUPABASE_SECRET_KEY": "x",
        "CODEX_API_KEY": "x",
        "GITHUB_TOKEN": "x",
    }
    assert kit.forbidden_env_names(environ) == [
        "ANTHROPIC_BASE_URL",
        "AXIOM_ENCODE_SUPABASE_SECRET_KEY",
        "CODEX_API_KEY",
        "OPENAI_API_KEY",
    ]
    names = sorted(kit.child_environment(environ))
    assert names == ["HOME", "LANG", "LOGNAME", "PATH", "USER"]


def test_busy_processes_and_power() -> None:
    lines = [
        "  10 /opt/axiom-verification-0.2.2435/axiom-encode-signing-supervisor --x",
        "  11 python3.11 -I runner_parallel.py --config c",
        "  12 zsh",
        "  13 python -I scripts/local_encode_runner/runner_parallel.py",
    ]
    assert [b.split()[0] for b in kit.busy_processes(lines, own_pid=13)] == ["10", "11"]
    power = kit.parse_power(
        "Now drawing from 'Battery Power'\n -InternalBattery-0 22%; discharging;",
        '"AppleClamshellState" = Yes',
    )
    assert power == {
        "on_ac": False,
        "discharging": True,
        "battery_percent": 22,
        "lid_closed": True,
    }


def make_cfg(tmp_path: Path, **extra) -> kit.KitConfig:
    runtime = tmp_path / "opt" / f"axiom-verification-{VERSION}"
    runtime.mkdir(parents=True, exist_ok=True)
    for name in ("corpus", "engine", "rulespec"):
        (tmp_path / name).mkdir(exist_ok=True)
    auth = tmp_path / "home" / ".codex" / "auth.json"
    auth.parent.mkdir(parents=True, exist_ok=True)
    auth.write_text(json.dumps({"auth_mode": "chatgpt"}))  # a test file, no credential
    values = dict(
        machine=HELPER["machine"],
        person=HELPER["person"],
        runtime_prefix=runtime,
        corpus_path=tmp_path / "corpus",
        corpus_ref="c" * 40,
        engine_path=tmp_path / "engine",
        engine_ref="e" * 40,
        rulespec_path=tmp_path / "rulespec",
        results_root=tmp_path / "results",
        store_dir=tmp_path / "store",
        codex_auth_file=auth,
        batch_size=4,
    )
    values.update(extra)
    return kit.KitConfig(**values)


# A build commit that the default probe's ancestry check accepts.
BUILT_FROM = "b" * 40


def attested(version: str = VERSION, commit: str | None = BUILT_FROM) -> dict:
    """What read_runtime_attestation returns for a runtime of ``version``."""

    return {
        "path": f"/opt/axiom-verification-{version}/python/runtime-attestation.json",
        "version": version,
        "commit": commit,
        "error": None,
    }


def probe(**extra) -> kit.Probe:
    values = dict(
        environ={"HOME": "/h", "PATH": "/usr/bin"},
        checkout_version=VERSION,
        ps_lines=[],
        free_gb=100.0,
        power={
            "on_ac": True,
            "discharging": False,
            "battery_percent": 90,
            "lid_closed": False,
        },
        own_pid=1,
        which=lambda tool: f"/usr/bin/{tool}",
        signing_version=VERSION,
        rulespec={
            "fetched": True,
            "head": "a" * 40,
            "origin_main": "a" * 40,
            "dirty": False,
            "origin_url": "https://github.com/TheAxiomFoundation/rulespec-us.git",
        },
        gh_login=None,
        runtime_attestation=attested(),
        is_ancestor=lambda older, newer: True,
        on_main_line=lambda commit: True,
        checkout={
            "head": "c" * 40,
            "shallow": False,
            "signing_merge": "d" * 40,
            "contains": True,
        },
        engine_error=lambda: None,
        open_corpus=lambda: {
            "release": "test-release",
            "error": None,
            "provisions": 3,
            "present": 3,
            "missing": 0,
        },
    )
    values.update(extra)
    if "declared_version" not in values:
        # The build commit declares the attested version unless a test says not.
        values["declared_version"] = (
            lambda commit, found=values["runtime_attestation"]: (found or {}).get(
                "version"
            )
        )
    return kit.Probe(**values)


def engine_checkout(tmp_path: Path) -> tuple[Path, str, Path]:
    """An engine checkout with a built binary that has no receipt."""

    engine = tmp_path / "bound-engine"
    engine.mkdir()
    git(engine, "init", "-q")
    (engine / ".gitignore").write_text("target/\n")
    git(engine, "add", ".gitignore")
    git(engine, "commit", "-q", "-m", "engine")
    binary = engine / "target" / "release" / ENGINE_BINARY_NAME
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"engine")
    return engine, git(engine, "rev-parse", "HEAD"), binary


def test_the_engine_needs_a_receipt_for_its_ref(tmp_path: Path) -> None:
    engine, ref, binary = engine_checkout(tmp_path)
    assert "no receipt" in kit.engine_error(engine, ref, tmp_path)

    write_engine_binding_receipt(binary, ref, "release")
    assert kit.engine_error(engine, ref, tmp_path) is None
    assert "40-hex" in kit.engine_error(engine, "main", tmp_path)

    git(engine, "commit", "-q", "--allow-empty", "-m", "moved")
    assert "not at engine_ref" in kit.engine_error(engine, ref, tmp_path)
    git(engine, "checkout", "-q", "--detach", ref)

    binary.write_bytes(b"another build")
    assert "do not match the receipt" in kit.engine_error(engine, ref, tmp_path)


def test_the_engine_check_refuses_what_the_encode_and_the_runner_refuse(
    tmp_path: Path,
) -> None:
    engine, ref, binary = engine_checkout(tmp_path)
    write_engine_binding_receipt(binary, ref, "release")

    (tmp_path / "leaf").symlink_to(engine)
    (tmp_path / "parent").symlink_to(tmp_path)
    for path in (tmp_path / "leaf", tmp_path / "parent" / engine.name):
        assert "symlink" in kit.engine_error(path, ref, tmp_path)

    plain = tmp_path / "plain"
    plain.mkdir()
    assert "git cannot read" in kit.engine_error(plain, ref, tmp_path)

    pins = tmp_path / "rules" / ".axiom" / "workflow-toolchain.toml"
    pins.parent.mkdir(parents=True)
    for pinned, refused in ((ref, False), ("f" * 40, True)):
        pins.write_text(f'[workflow_toolchain]\naxiom_rules_engine_ref = "{pinned}"\n')
        error = kit.engine_error(engine, ref, tmp_path / "rules")
        assert (error is not None and "rulespec-us pins" in error) is refused

    binary.parent.rename(engine / "target" / "debug")
    assert "release binary" in kit.engine_error(engine, ref, tmp_path)


def test_the_engine_check_never_builds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    @hides_environment
    def never(*_args, **_keywords) -> None:
        raise AssertionError("the engine was built")

    monkeypatch.setattr(engine_binding, "_build_pinned_release_binary", never)
    engine, ref, _ = engine_checkout(tmp_path)
    error = kit.engine_error(engine, ref, tmp_path)
    assert "building is disabled" in error
    assert error.count("engine-bind") == 1 and "run `cargo build" not in error


def test_preflight_refuses_an_engine_that_an_encode_refuses(tmp_path: Path) -> None:
    def never() -> dict:
        raise AssertionError("the corpus release was opened")

    cfg = make_cfg(tmp_path)
    ready = probe(engine_error=lambda: "no receipt", open_corpus=never)
    (problem,), report = kit.preflight(cfg, ready)
    assert f"the rules engine in {cfg.engine_path}: no receipt" in problem
    assert "engine-bind" in problem
    assert report["engine_error"] == "no receipt"

    ready.engine_error = kit.Probe.engine_error  # the field's default
    (problem,), _ = kit.preflight(cfg, ready)
    assert "it was not checked" in problem


def test_preflight_refuses_a_corpus_release_that_an_encode_cannot_open(
    tmp_path: Path,
) -> None:
    gap = {
        "release": "test-release",
        "error": None,
        "provisions": 1050,
        "missing": 690,
        "first_missing": {"data/corpus/provisions/us-ak/a.jsonl": "git: absent"},
    }
    problems, report = kit.preflight(make_cfg(tmp_path), probe(open_corpus=lambda: gap))
    (problem,) = problems
    assert "690 of 1050 provisions files" in problem
    assert "us-ak/a.jsonl (git: absent)" in problem
    assert report["corpus_release"] == gap

    problems, _ = kit.preflight(
        make_cfg(tmp_path), probe(open_corpus=lambda: {"error": "no release object"})
    )
    assert len(problems) == 1 and "no release object" in problems[0]


def test_preflight_refuses_when_nothing_opened_the_corpus_release(
    tmp_path: Path,
) -> None:
    ready = probe()
    ready.open_corpus = kit.Probe.open_corpus  # the field's default
    problems, _ = kit.preflight(make_cfg(tmp_path), ready)
    assert len(problems) == 1 and "it was not opened" in problems[0]


def test_preflight_refuses_when_no_provisions_file_can_be_read(tmp_path: Path) -> None:
    def state(unreadable: int) -> dict:
        return {
            "release": "test-release",
            "error": None,
            "provisions": 3,
            "missing": 0,
            "unreadable": unreadable,
            "first_unreadable": {"data/corpus/provisions/us/a.jsonl": "other bytes"},
        }

    cfg = make_cfg(tmp_path)
    problems, _ = kit.preflight(cfg, probe(open_corpus=lambda: state(3)))
    assert len(problems) == 1 and "us/a.jsonl (other bytes)" in problems[0]

    problems, report = kit.preflight(cfg, probe(open_corpus=lambda: state(1)))
    assert problems == []
    assert "1 of 3 provisions files" in (kit.corpus_release_warning(report) or "")

    _, report = kit.preflight(cfg, probe())
    assert kit.corpus_release_warning(report) is None


def test_the_live_probe_checks_the_configured_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(kit, "engine_error", lambda *found: repr(found))
    monkeypatch.setattr(kit, "_git_out", lambda *_args: None)  # no fetch
    monkeypatch.setattr(kit, "_gh_login", lambda: None)
    cfg = make_cfg(tmp_path)
    found = kit.Probe.live(cfg).engine_error()
    assert found == repr((cfg.engine_path, cfg.engine_ref, cfg.rulespec_path))


def test_the_live_probe_opens_the_configured_checkouts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = []
    monkeypatch.setattr(
        kit, "corpus_release_state", lambda *paths: seen.append(paths) or {}
    )
    monkeypatch.setattr(kit, "_git_out", lambda *_args: None)  # no fetch
    monkeypatch.setattr(kit, "_gh_login", lambda: None)
    cfg = make_cfg(tmp_path)
    kit.Probe.live(cfg).open_corpus()
    assert seen == [(cfg.corpus_path, cfg.rulespec_path, cfg.corpus_ref)]


def test_the_corpus_checkout_is_at_the_commit_that_the_runner_wants(
    tmp_path: Path,
) -> None:
    corpus, rules = tmp_path / "c", tmp_path / "rules"
    corpus.mkdir()
    assert "git cannot read" in kit.corpus_commit_error(corpus, "a" * 40, rules)
    git(corpus, "init", "-q")
    git(corpus, "commit", "-q", "--allow-empty", "-m", "corpus")
    head = git(corpus, "rev-parse", "HEAD")
    assert kit.corpus_commit_error(corpus, head, rules) is None
    assert "corpus_ref in the kit" in kit.corpus_commit_error(corpus, "a" * 40, rules)
    pins = rules / ".axiom" / "workflow-toolchain.toml"
    pins.parent.mkdir(parents=True)
    for text, refused in (
        ("", False),
        (f'[workflow_toolchain]\naxiom_corpus_ref = "{head}"\n', False),
        (f'[workflow_toolchain]\naxiom_corpus_ref = "{"f" * 40}"\n', True),
    ):
        pins.write_text(text)
        error = kit.corpus_commit_error(corpus, head, rules)
        assert (error is not None and "rulespec-us pins" in error) is refused
    # Another commit places nothing.
    state = kit.corpus_release_state(corpus, rules, "a" * 40)
    assert "corpus_ref in the kit" in state["error"] and "provisions" not in state
    pins.write_text("not toml")
    assert kit.corpus_release_state(corpus, rules, head)["error"]


def test_the_preflight_command_prints_the_corpus_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    state = {"error": None, "provisions": 3, "missing": 0, "unreadable": 1}
    ready = probe(open_corpus=lambda: state)
    cfg = make_cfg(tmp_path)
    monkeypatch.setattr(kit, "load_config", lambda _path: cfg)
    monkeypatch.setattr(kit.Probe, "live", lambda _cfg: ready)
    argv = ["--config", str(tmp_path / "contributor.toml"), "preflight"]
    assert kit.run_contributor(argv) == 0
    assert "kit: warning: 1 of 3 provisions files" in capsys.readouterr().err

    state["unreadable"] = 3
    assert kit.run_contributor(argv) == 1
    err = capsys.readouterr().err
    assert "kit: warning" not in err and "kit: refused: no provisions file" in err


@pytest.mark.parametrize(
    "case", ["no corpus", "rulespec behind", "rulespec dirty", "disk", "R2 variable"]
)
def test_preflight_places_no_corpus_file_on_a_machine_it_refuses_anyway(
    tmp_path: Path, case: str
) -> None:
    def never() -> dict:
        raise AssertionError("the corpus release was opened")

    cfg, extra = make_cfg(tmp_path), {}
    if case == "no corpus":
        cfg.corpus_path = tmp_path / "absent"
    elif case == "rulespec behind":
        extra["rulespec"] = {**probe().rulespec, "head": "9" * 40}
    elif case == "rulespec dirty":
        extra["rulespec"] = {**probe().rulespec, "dirty": True}
    elif case == "R2 variable":
        extra["environ"] = {"HOME": "/h", "R2_ACCESS_KEY_ID": "test"}
    else:
        extra["free_gb"] = 1.0
    problems, report = kit.preflight(cfg, probe(open_corpus=never, **extra))
    assert len(problems) == 1
    assert report["corpus_release"] is None


def test_preflight_passes_on_a_ready_machine(tmp_path: Path) -> None:
    problems, report = kit.preflight(make_cfg(tmp_path), probe())
    assert problems == []
    assert report["runtime_version"] == VERSION


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"checkout_version": "0.2.2436"}, "pull main"),
        ({"signing_version": "0.2.2434"}, "newer than the signing version"),
        ({"signing_version": None}, "signing version cannot be read"),
        ({"signing_version": "0.2."}, "signing version cannot be read"),
        ({"signing_version": "0..2"}, "signing version cannot be read"),
        ({"environ": {"OPENAI_API_KEY": "x"}}, "OPENAI_API_KEY"),
        (
            {
                "rulespec": {
                    "fetched": True,
                    "head": "b",
                    "origin_main": "a",
                    "dirty": False,
                }
            },
            "not at origin/main",
        ),
        (
            {
                "rulespec": {
                    "fetched": True,
                    "head": "a",
                    "origin_main": "a",
                    "dirty": True,
                }
            },
            "untracked files",
        ),
        (
            {"rulespec": {"fetched": False, "head": "a", "origin_main": "a"}},
            "cannot fetch",
        ),
        (
            {"ps_lines": ["5 axiom-encode-signing-supervisor --trusted"]},
            "another encode",
        ),
        ({"free_gb": 3.0}, "GB free"),
        (
            {
                "power": {
                    "on_ac": False,
                    "discharging": True,
                    "battery_percent": 10,
                    "lid_closed": False,
                }
            },
            "battery 10%",
        ),
        (
            {
                "power": {
                    "on_ac": True,
                    "discharging": False,
                    "battery_percent": 90,
                    "lid_closed": True,
                }
            },
            "lid is closed",
        ),
        ({"which": lambda tool: None}, "not on PATH"),
    ],
)
def test_preflight_refuses(tmp_path: Path, change: dict, message: str | None) -> None:
    problems, report = kit.preflight(make_cfg(tmp_path), probe(**change))
    assert any(message in p for p in problems), problems


def install(tmp_path: Path, version: str) -> Path:
    prefix = tmp_path / "opt" / f"axiom-verification-{version}"
    prefix.mkdir(parents=True, exist_ok=True)
    return prefix


def test_preflight_accepts_a_runtime_between_the_floor_and_main(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(kit, "CONTRIBUTOR_RUNTIME_FLOOR", "0.2.2440")
    for version in ("0.2.2440", "0.2.2445", "0.2.2450"):
        main = probe(
            checkout_version="0.2.2450",
            signing_version="0.2.2450",
            runtime_attestation=attested(version),
        )
        cfg = make_cfg(tmp_path, runtime_prefix=install(tmp_path, version))
        problems, report = kit.preflight(cfg, main)
        assert problems == [], (version, problems)
        assert report["runtime_version"] == version
        assert report["runtime_floor"] == "0.2.2440"
        assert report["signing_version"] == "0.2.2450"


@pytest.mark.parametrize(
    ("version", "message"),
    [
        ("0.2.2439", "older than the contributor runtime floor 0.2.2440"),
        ("0.2.2400", "older than the contributor runtime floor 0.2.2440"),
        ("0.2.2451", "newer than the signing version 0.2.2450"),
        ("0.3.0", "newer than the signing version 0.2.2450"),
    ],
)
def test_preflight_refuses_a_runtime_outside_the_floor_and_main(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: str, message: str
) -> None:
    monkeypatch.setattr(kit, "CONTRIBUTOR_RUNTIME_FLOOR", "0.2.2440")
    cfg = make_cfg(tmp_path, runtime_prefix=install(tmp_path, version))
    problems, _ = kit.preflight(
        cfg, probe(checkout_version="0.2.2450", signing_version="0.2.2450")
    )
    assert any(message in p for p in problems), problems


def test_the_floor_compares_versions_as_numbers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # As strings "0.2.10000" < "0.2.9999"; as versions it is newer.
    monkeypatch.setattr(kit, "CONTRIBUTOR_RUNTIME_FLOOR", "0.2.9999")
    cfg = make_cfg(tmp_path, runtime_prefix=install(tmp_path, "0.2.10000"))
    problems, _ = kit.preflight(
        cfg,
        probe(
            checkout_version="0.2.10000",
            signing_version="0.2.10000",
            runtime_attestation=attested("0.2.10000"),
        ),
    )
    assert problems == []


def test_the_declared_floor_is_a_released_version_of_main() -> None:
    from axiom_encode import __version__

    floor = kit.version_tuple(FLOOR)
    assert kit.version_tuple(kit.MINIMUM_RUNTIME_VERSION) <= floor
    assert floor <= kit.version_tuple(__version__)


def _repo_git(repo: Path, *argv: str) -> str:
    return subprocess.run(
        [
            "git",
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@example.invalid",
            "-c",
            "commit.gpgsign=false",
            *argv,
        ],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _commit_version(repo: Path, version: str, message: str) -> str:
    init = repo / "src" / "axiom_encode" / "__init__.py"
    init.parent.mkdir(parents=True, exist_ok=True)
    init.write_text(f'__version__ = "{version}"\n')
    _repo_git(repo, "add", "-A")
    _repo_git(repo, "commit", "-q", "-m", message)
    return _repo_git(repo, "rev-parse", "HEAD")


@pytest.fixture
def floor_history(tmp_path: Path) -> dict[str, Path | str]:
    """Main with a fix that lands between a bump's base and the bump's merge.

    On main's first-parent line: base, fix, merge, later, fix2, merge2. The
    merge's second parent is bump, the bump's own commit on base: the floor
    version, no fix. The same again above the floor: bump2 (0.2.2532) on
    later, merged as merge2 after fix2.
    """

    repo = tmp_path / "axiom-encode"
    repo.mkdir()
    _repo_git(repo, "init", "-q", "-b", "main")
    base = _commit_version(repo, "0.2.2530", "Bump encoder version to 0.2.2530")
    _repo_git(repo, "checkout", "-q", "-b", "automation/encoder-version-0.2.2531")
    bump = _commit_version(repo, "0.2.2531", "Bump encoder version to 0.2.2531")
    _repo_git(repo, "checkout", "-q", "main")
    (repo / "fix.py").write_text("FIXED = True\n")
    _repo_git(repo, "add", "-A")
    _repo_git(repo, "commit", "-q", "-m", "A validator fix")
    _repo_git(
        repo,
        "merge",
        "-q",
        "--no-ff",
        "-m",
        "Merge pull request #2 from TheAxiomFoundation/automation/encoder-version-0.2.2531",
        "automation/encoder-version-0.2.2531",
    )
    merge = _repo_git(repo, "rev-parse", "HEAD")
    (repo / "later.py").write_text("LATER = True\n")
    _repo_git(repo, "add", "-A")
    _repo_git(repo, "commit", "-q", "-m", "A later change")
    later = _repo_git(repo, "rev-parse", "HEAD")
    _repo_git(repo, "checkout", "-q", "-b", "automation/encoder-version-0.2.2532")
    bump2 = _commit_version(repo, "0.2.2532", "Bump encoder version to 0.2.2532")
    _repo_git(repo, "checkout", "-q", "main")
    (repo / "fix2.py").write_text("FIXED = 2\n")
    _repo_git(repo, "add", "-A")
    _repo_git(repo, "commit", "-q", "-m", "Another validator fix")
    fix2 = _repo_git(repo, "rev-parse", "HEAD")
    _repo_git(
        repo,
        "merge",
        "-q",
        "--no-ff",
        "-m",
        "Merge pull request #4 from TheAxiomFoundation/automation/encoder-version-0.2.2532",
        "automation/encoder-version-0.2.2532",
    )
    merge2 = _repo_git(repo, "rev-parse", "HEAD")
    return {
        "repo": repo,
        "base": base,
        "bump": bump,
        "merge": merge,
        "later": later,
        "bump2": bump2,
        "fix2": fix2,
        "merge2": merge2,
    }


def _floor_preflight(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    history: dict[str, Path | str],
    *,
    commit: str,
    version: str = "0.2.2531",
    floor: str = "0.2.2531",
) -> tuple[list[str], dict]:
    """Preflight of a runtime of ``version`` built from ``commit``, with the
    floor at the merge of the 0.2.2531 bump and main at 0.2.2532; ancestry,
    main's first-parent line and declared versions come from the git repo."""

    monkeypatch.setattr(kit, "CONTRIBUTOR_RUNTIME_FLOOR", floor)
    monkeypatch.setattr(kit, "CONTRIBUTOR_RUNTIME_FLOOR_COMMIT", history["merge"])
    repo = history["repo"]
    cfg = make_cfg(tmp_path, runtime_prefix=install(tmp_path, version))
    return kit.preflight(
        cfg,
        probe(
            checkout_version="0.2.2532",
            signing_version="0.2.2532",
            runtime_attestation=attested(version, commit=commit),
            is_ancestor=lambda older, newer: kit.commit_is_ancestor(repo, older, newer),
            on_main_line=lambda built: kit.on_first_parent_line(repo, built, "main"),
            declared_version=lambda built: kit.declared_version_at(repo, built),
        ),
    )


def test_preflight_refuses_a_runtime_built_from_the_bump_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, floor_history: dict
) -> None:
    # The known-bad runtime: the bump's own commit declares the floor version
    # but lacks the fix that landed before the bump's merge (0.2.2531 built
    # from 98b2aac instead of its merge 1cbafb9).
    problems, report = _floor_preflight(
        tmp_path, monkeypatch, floor_history, commit=floor_history["bump"]
    )
    assert report["runtime_version"] == "0.2.2531"
    assert len(problems) == 1, problems
    [problem] = problems
    assert "is not on origin/main's first-parent line" in problem
    assert "merge commit of main's version bump" in problem
    assert report["runtime_attested_commit"] == floor_history["bump"]
    assert report["runtime_floor_commit"] == floor_history["merge"]


def test_preflight_refuses_a_later_bumps_own_commit_above_the_floor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, floor_history: dict
) -> None:
    # The known-bad runtime above the floor: bump2 declares 0.2.2532 and
    # contains the floor commit, but lacks fix2, which landed before its merge.
    assert kit.commit_is_ancestor(
        floor_history["repo"], floor_history["merge"], floor_history["bump2"]
    )
    problems, report = _floor_preflight(
        tmp_path,
        monkeypatch,
        floor_history,
        commit=floor_history["bump2"],
        version="0.2.2532",
    )
    assert len(problems) == 1, problems
    assert "is not on origin/main's first-parent line" in problems[0]
    assert report["runtime_attested_commit"] == floor_history["bump2"]


def test_preflight_refuses_a_main_commit_that_declares_another_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, floor_history: dict
) -> None:
    # fix2 is on main's first-parent line and contains the floor commit, but
    # its __init__.py declares 0.2.2531, not the attested 0.2.2532.
    problems, _ = _floor_preflight(
        tmp_path,
        monkeypatch,
        floor_history,
        commit=floor_history["fix2"],
        version="0.2.2532",
    )
    [problem] = problems
    assert "src/axiom_encode/__init__.py declares '0.2.2531', not 0.2.2532" in problem


def test_preflight_refuses_a_main_commit_without_the_floor_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, floor_history: dict
) -> None:
    # base is on main's line and declares 0.2.2530, but the floor commit (the
    # 0.2.2531 merge) is not in it. A floor version below the floor commit's
    # version is artificial; it isolates the ancestry check.
    problems, _ = _floor_preflight(
        tmp_path,
        monkeypatch,
        floor_history,
        commit=floor_history["base"],
        version="0.2.2530",
        floor="0.2.2530",
    )
    [problem] = problems
    assert "does not contain the contributor runtime floor commit" in problem
    assert floor_history["merge"][:12] in problem


@pytest.mark.parametrize(
    ("built_from", "version"),
    [("merge", "0.2.2531"), ("later", "0.2.2531"), ("merge2", "0.2.2532")],
)
def test_preflight_accepts_a_runtime_built_from_a_merge_or_a_main_descendant(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    floor_history: dict,
    built_from: str,
    version: str,
) -> None:
    problems, report = _floor_preflight(
        tmp_path,
        monkeypatch,
        floor_history,
        commit=floor_history[built_from],
        version=version,
    )
    assert problems == []
    assert report["runtime_attested_commit"] == floor_history[built_from]


def test_preflight_refuses_a_build_commit_the_checkout_does_not_know(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, floor_history: dict
) -> None:
    problems, _ = _floor_preflight(
        tmp_path, monkeypatch, floor_history, commit="c" * 40
    )
    [problem] = problems
    assert "is not on origin/main's first-parent line" in problem


def test_preflight_refuses_when_main_or_the_floor_commit_cannot_be_read(
    tmp_path: Path,
) -> None:
    problems, _ = kit.preflight(
        make_cfg(tmp_path), probe(on_main_line=lambda commit: None)
    )
    [problem] = problems
    assert "first-parent line cannot be read" in problem
    problems, _ = kit.preflight(
        make_cfg(tmp_path), probe(is_ancestor=lambda older, newer: None)
    )
    [problem] = problems
    assert "does not know after a fetch of origin main" in problem
    assert BUILT_FROM[:12] in problem and BUILT_FROM not in problem


def test_a_failed_fetch_advises_a_fetch_not_a_new_install(tmp_path: Path) -> None:
    # An old origin/main may lack a good build commit: fetch, do not reinstall.
    cfg = make_cfg(tmp_path)
    for fetched, advice in (
        (False, "fetch origin main, then run preflight again"),
        (True, "install the runtime from the merge commit"),
        (None, "install the runtime from the merge commit"),
    ):
        problems, _ = kit.preflight(
            cfg, probe(main_fetched=fetched, on_main_line=lambda commit: False)
        )
        [problem] = problems
        assert "is not on origin/main's first-parent line" in problem
        assert advice in problem, (fetched, problem)
        problems, _ = kit.preflight(
            cfg,
            probe(main_fetched=fetched, is_ancestor=lambda older, newer: None),
        )
        [problem] = problems
        assert advice in problem, (fetched, problem)


@pytest.mark.parametrize(
    "commit", [None, "", "abc123", "B" * 40, "b" * 39, "b" * 41, "-" + "b" * 39]
)
def test_preflight_refuses_a_malformed_build_commit(
    tmp_path: Path, commit: str | None
) -> None:
    calls: list[tuple[str, str]] = []
    problems, _ = kit.preflight(
        make_cfg(tmp_path),
        probe(
            runtime_attestation=attested(commit=commit),
            is_ancestor=lambda older, newer: calls.append((older, newer)) or True,
        ),
    )
    [problem] = problems
    assert "not a 40-hex commit" in problem
    assert calls == []  # a malformed commit never reaches git


def test_preflight_refuses_an_attestation_of_another_version(tmp_path: Path) -> None:
    problems, _ = kit.preflight(
        make_cfg(tmp_path), probe(runtime_attestation=attested("0.2.2434"))
    )
    [problem] = problems
    assert f"names version '0.2.2434', not the folder version {VERSION}" in problem


def test_preflight_refuses_a_missing_or_unreadable_attestation(
    tmp_path: Path,
) -> None:
    cfg = make_cfg(tmp_path)
    missing = kit.read_runtime_attestation(cfg.runtime_prefix)
    problems, report = kit.preflight(cfg, probe(runtime_attestation=missing))
    assert any("runtime-attestation.json is missing" in p for p in problems)
    assert report["runtime_attested_commit"] is None
    problems, _ = kit.preflight(cfg, probe(runtime_attestation=None))
    assert any("was not read" in p for p in problems)
    path = cfg.runtime_prefix / kit.RUNTIME_ATTESTATION
    path.parent.mkdir(parents=True)
    for text, message in (
        ("{not json", "is unreadable (JSONDecodeError)"),
        ("[]", "is unreadable (RuntimeError)"),  # not a JSON object
        ('{"axiom_encode": "x"}', "has no axiom_encode object"),
    ):
        path.write_text(text)
        attestation = kit.read_runtime_attestation(cfg.runtime_prefix)
        problems, _ = kit.preflight(cfg, probe(runtime_attestation=attestation))
        assert any(message in p for p in problems), (text, problems)
        # The shared reader's own text ("Cannot apply generated RuleSpec") is
        # not shown.
        assert not any("Cannot apply" in p for p in problems), problems
    path.write_bytes(b'{"axiom_encode": "\xff"}')
    attestation = kit.read_runtime_attestation(cfg.runtime_prefix)
    assert attestation["error"] == "is unreadable (UnicodeDecodeError)"


def test_a_deeply_nested_attestation_is_unreadable_not_a_traceback(
    tmp_path: Path,
) -> None:
    cfg = make_cfg(tmp_path)
    path = cfg.runtime_prefix / kit.RUNTIME_ATTESTATION
    path.parent.mkdir(parents=True)
    depth = 30_000  # under the 1 MiB cap, over the parser's recursion limit
    path.write_text("[" * depth + "]" * depth)
    attestation = kit.read_runtime_attestation(cfg.runtime_prefix)
    assert attestation["error"] == "is unreadable (RecursionError)"
    problems, _ = kit.preflight(cfg, probe(runtime_attestation=attestation))
    [problem] = problems
    assert "runtime-attestation.json is unreadable (RecursionError)" in problem


def test_an_oversized_fifo_or_symlinked_attestation_is_refused(
    tmp_path: Path,
) -> None:
    # The shared bounded reader: a 1 MiB cap, a regular file, no final
    # symlink (O_NOFOLLOW) and no blocking open.
    cfg = make_cfg(tmp_path)
    path = cfg.runtime_prefix / kit.RUNTIME_ATTESTATION
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"axiom_encode": attested()}) + " " * (1 << 20))
    attestation = kit.read_runtime_attestation(cfg.runtime_prefix)
    assert attestation["error"].startswith("is unreadable (OSError: exceeds")
    problems, _ = kit.preflight(cfg, probe(runtime_attestation=attestation))
    [problem] = problems
    assert "runtime-attestation.json is unreadable (OSError" in problem
    assert "Cannot apply" not in problem
    path.unlink()
    os.mkfifo(path)  # an open for reading would block without O_NONBLOCK
    attestation = kit.read_runtime_attestation(cfg.runtime_prefix)
    assert attestation["error"] == "is unreadable (OSError: not a regular file)"
    path.unlink()
    for target in (Path("/dev/zero"), tmp_path / "nowhere"):
        path.symlink_to(target)
        attestation = kit.read_runtime_attestation(cfg.runtime_prefix)
        assert attestation["error"].startswith("is unreadable (OSError"), target
        assert attestation["commit"] is None
        path.unlink()


def test_the_attestation_is_read_from_the_provisioners_layout(tmp_path: Path) -> None:
    # The members that provision_verification_supervisor.py writes.
    cfg = make_cfg(tmp_path)
    path = cfg.runtime_prefix / "python" / "runtime-attestation.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {
                "schema": "axiom-encode/trusted-runtime-attestation/v1",
                "provisioned_at": "2026-12-24T00:00:00+00:00",
                "axiom_encode": {
                    "origin_repository": "github.com/TheAxiomFoundation/axiom-encode",
                    "commit": BUILT_FROM,
                    "version": VERSION,
                    "package_tree_sha256": "0" * 64,
                },
            }
        )
    )
    attestation = kit.read_runtime_attestation(cfg.runtime_prefix)
    assert attestation["version"] == VERSION
    assert attestation["commit"] == BUILT_FROM
    assert attestation["error"] is None
    problems, report = kit.preflight(cfg, probe(runtime_attestation=attestation))
    assert problems == []
    assert report["runtime_attested_commit"] == BUILT_FROM
    provisioner = (
        kit.REPO_ROOT / "scripts" / "provision_verification_supervisor.py"
    ).read_text()
    assert '_RUNTIME_ATTESTATION_FILENAME = "runtime-attestation.json"' in provisioner
    assert 'runtime = destination / "python"' in provisioner
    assert '"commit": encoder_commit,' in provisioner
    assert '"version": declared_version,' in provisioner


def _checkout_has(commit: str) -> bool:
    return (
        subprocess.run(
            ["git", "-C", str(kit.REPO_ROOT), "cat-file", "-e", f"{commit}^{{commit}}"],
            capture_output=True,
        ).returncode
        == 0
    )


def _assert_on_mains_line(repo: Path, commit: str, bump: str) -> None:
    """``commit`` is on the first-parent line of HEAD or of main; ``bump`` is not.

    HEAD has that line on main, in a pull request run and in the merge queue. A
    branch that merged main has main as the second parent, and a CI run that is
    dispatched on the branch checks out the branch itself: there only
    ``origin/main`` has the line. In each case HEAD contains ``commit``.
    """

    on_head = kit.on_first_parent_line(repo, commit, "HEAD") is True
    line = "HEAD" if on_head else kit.MAIN_REF
    assert kit.on_first_parent_line(repo, commit, line) is True
    assert kit.on_first_parent_line(repo, bump, line) is False
    assert kit.commit_is_ancestor(repo, commit, "HEAD") is True


def test_the_floor_commit_is_the_merge_of_the_floor_bump() -> None:
    assert kit.COMMIT_RX.fullmatch(FLOOR_COMMIT)
    shallow = _repo_git(kit.REPO_ROOT, "rev-parse", "--is-shallow-repository")
    if shallow == "true" or not _checkout_has(FLOOR_COMMIT):
        pytest.skip("the floor commit or its parents are not in this checkout")

    def at(ref: str) -> str:
        return _repo_git(kit.REPO_ROOT, "show", f"{ref}:src/axiom_encode/__init__.py")

    assert f'__version__ = "{FLOOR}"' in at(FLOOR_COMMIT)
    parents = _repo_git(kit.REPO_ROOT, "rev-list", "--parents", "-n", "1", FLOOR_COMMIT)
    _, first, bump = parents.split()
    subject = _repo_git(kit.REPO_ROOT, "log", "-1", "--format=%s", FLOOR_COMMIT)
    assert subject.startswith("Merge pull request #")
    assert f"/automation/encoder-version-{FLOOR}-" in subject
    # The bump App's merge: the bump declares the floor, main before it did not.
    assert f'__version__ = "{FLOOR}"' in at(bump)
    assert f'__version__ = "{FLOOR}"' not in at(first)
    # On main's first-parent line, and the bump's own commit lacks it.
    assert kit.commit_is_ancestor(kit.REPO_ROOT, FLOOR_COMMIT, bump) is False
    _assert_on_mains_line(kit.REPO_ROOT, FLOOR_COMMIT, bump)
    assert kit.declared_version_at(kit.REPO_ROOT, FLOOR_COMMIT) == FLOOR


def test_the_floor_commit_contains_the_list_shards() -> None:
    # The merge of #3409 (the central queue lists as an index and shards). It
    # declares `Contributor floor: raise`, so every runtime that passes
    # preflight must contain it, and so the floor commit must.
    shards = "f2227842df8bf4273ffd82be48f2e06e2bc22a4c"
    shallow = _repo_git(kit.REPO_ROOT, "rev-parse", "--is-shallow-repository")
    if shallow == "true" or not (_checkout_has(FLOOR_COMMIT) and _checkout_has(shards)):
        pytest.skip("the floor commit or the list-shards merge is not in this checkout")
    assert kit.commit_is_ancestor(kit.REPO_ROOT, shards, FLOOR_COMMIT) is True


def test_the_floor_line_check_on_main_and_on_a_branch(
    floor_history: dict[str, Path | str],
) -> None:
    repo = floor_history["repo"]
    base, merge, bump, bump2 = (
        str(floor_history[key]) for key in ("base", "merge", "bump", "bump2")
    )
    _repo_git(repo, "update-ref", kit.MAIN_REF, "main")
    _assert_on_mains_line(repo, merge, bump)
    with pytest.raises(AssertionError):  # in main, but not on its line
        _assert_on_mains_line(repo, bump, bump2)

    # A branch from before the floor that merges main: main is the second parent.
    _repo_git(repo, "checkout", "-q", "-b", "work", base)
    (repo / "work.py").write_text("WORK = True\n")
    _repo_git(repo, "add", "-A")
    _repo_git(repo, "commit", "-q", "-m", "work")
    with pytest.raises(AssertionError):  # the branch does not have the floor yet
        _assert_on_mains_line(repo, merge, bump)
    _repo_git(repo, "merge", "-q", "--no-ff", "-m", "Merge main", "main")
    assert kit.on_first_parent_line(repo, merge, "HEAD") is False
    _assert_on_mains_line(repo, merge, bump)
    with pytest.raises(AssertionError):  # the bump's own commit is still refused
        _assert_on_mains_line(repo, bump, bump2)
    with pytest.raises(AssertionError):  # and so is a bump that is on the line
        _assert_on_mains_line(repo, merge, base)
    _repo_git(repo, "update-ref", "-d", kit.MAIN_REF)
    with pytest.raises(AssertionError):  # without main's line nothing is proved
        _assert_on_mains_line(repo, merge, bump)


def _checkout_problems(tmp_path: Path, repo: Path, signing: str) -> list[str]:
    """Preflight problems about this axiom-encode checkout, read from ``repo``."""

    problems, report = kit.preflight(
        make_cfg(tmp_path),
        probe(
            checkout_version=signing,
            signing_version=signing,
            checkout=kit.checkout_state(repo, signing),
        ),
    )
    assert report["checkout_commit"] == kit.checkout_state(repo, signing)["head"]
    return [p for p in problems if "axiom-encode checkout" in p]


def _main_at(repo: Path, ref: str) -> None:
    _repo_git(repo, "update-ref", kit.MAIN_REF, ref)


def test_preflight_refuses_a_checkout_at_a_bumps_own_commit(
    tmp_path: Path, floor_history: dict
) -> None:
    # The known-bad checkout: bump2 declares main's version 0.2.2532, but it
    # lacks fix2, which merged between the bump's base and its merge (as
    # d204d9d8e, the 0.2.2574 bump's own commit, lacks #3409).
    repo = floor_history["repo"]
    _main_at(repo, "main")
    _repo_git(repo, "checkout", "-q", "--detach", floor_history["bump2"])
    assert kit.declared_version_at(repo, "HEAD") == "0.2.2532"
    [problem] = _checkout_problems(tmp_path, repo, "0.2.2532")
    assert floor_history["bump2"][:12] in problem
    assert floor_history["merge2"][:12] in problem
    assert "the merge of the 0.2.2532 version bump" in problem
    assert problem.endswith("pull main")


def test_preflight_accepts_a_checkout_at_the_bump_merge_or_later(
    tmp_path: Path, floor_history: dict
) -> None:
    repo = floor_history["repo"]
    _main_at(repo, "main")
    _repo_git(repo, "checkout", "-q", "--detach", floor_history["merge2"])
    assert (
        kit.checkout_state(repo, "0.2.2532")["signing_merge"] == floor_history["merge2"]
    )
    assert _checkout_problems(tmp_path, repo, "0.2.2532") == []
    # A later main commit and a branch on top of it contain the merge too.
    _repo_git(repo, "checkout", "-q", "main")
    (repo / "after.py").write_text("AFTER = True\n")
    _repo_git(repo, "add", "-A")
    _repo_git(repo, "commit", "-q", "-m", "A change after the bump")
    _main_at(repo, "main")
    _repo_git(repo, "checkout", "-q", "-b", "work")
    (repo / "work.py").write_text("WORK = True\n")
    _repo_git(repo, "add", "-A")
    _repo_git(repo, "commit", "-q", "-m", "Local work")
    state = kit.checkout_state(repo, "0.2.2532")
    assert state["signing_merge"] == floor_history["merge2"]
    assert _checkout_problems(tmp_path, repo, "0.2.2532") == []


def test_the_signing_merge_is_where_main_reached_the_version(
    floor_history: dict,
) -> None:
    repo = floor_history["repo"]
    _main_at(repo, "main")
    assert (
        kit.version_arrival(repo, kit.MAIN_REF, "0.2.2532") == floor_history["merge2"]
    )
    # A later commit that changes __init__.py but not the version is not it.
    init = repo / "src" / "axiom_encode" / "__init__.py"
    init.write_text(init.read_text() + "__all__ = []\n")
    _repo_git(repo, "commit", "-qam", "Export nothing")
    _main_at(repo, "main")
    assert (
        kit.version_arrival(repo, kit.MAIN_REF, "0.2.2532") == floor_history["merge2"]
    )
    # Main at an older version, a version main never had, and no main ref.
    _main_at(repo, floor_history["later"])
    assert kit.version_arrival(repo, kit.MAIN_REF, "0.2.2531") == floor_history["merge"]
    assert kit.version_arrival(repo, kit.MAIN_REF, "0.2.2532") is None
    _repo_git(repo, "update-ref", "-d", kit.MAIN_REF)
    assert kit.version_arrival(repo, kit.MAIN_REF, "0.2.2531") is None


def test_preflight_refuses_a_shallow_checkout(
    tmp_path: Path, floor_history: dict
) -> None:
    shallow = tmp_path / "shallow"
    _repo_git(
        tmp_path,
        "clone",
        "-q",
        "--depth",
        "1",
        f"file://{floor_history['repo']}",
        str(shallow),
    )
    _main_at(shallow, "HEAD")
    assert kit.checkout_state(shallow, "0.2.2532")["shallow"] is True
    [problem] = _checkout_problems(tmp_path, shallow, "0.2.2532")
    assert "is shallow" in problem
    assert "git fetch --unshallow" in problem
    assert problem.endswith("pull main")


def test_preflight_refuses_a_checkout_without_git_data(tmp_path: Path) -> None:
    folder = tmp_path / "no-git"
    folder.mkdir()
    state = kit.checkout_state(folder, "0.2.2532")
    assert state["head"] is None and state["contains"] is None
    [problem] = _checkout_problems(tmp_path, folder, "0.2.2532")
    assert "cannot read" in problem
    assert problem.endswith("pull main")


def test_preflight_refuses_a_checkout_when_mains_bump_merge_is_unknown(
    tmp_path: Path, floor_history: dict
) -> None:
    repo = floor_history["repo"]
    _repo_git(repo, "checkout", "-q", "--detach", floor_history["merge2"])
    # No origin/main in this checkout: the merge cannot be found.
    [problem] = _checkout_problems(tmp_path, repo, "0.2.2532")
    assert "cannot find the merge of the 0.2.2532 version bump" in problem
    assert problem.endswith("pull main")
    # A probe without the checkout state (None) fails closed too.
    problems, _ = kit.preflight(make_cfg(tmp_path), probe(checkout=None))
    assert any(
        "axiom-encode checkout" in p and p.endswith("pull main") for p in problems
    )


def test_a_claim_records_the_runtime_version_not_the_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str] = []

    class Queue:
        def claim(self, **kwargs):
            seen.append(kwargs["encoder_version"])
            return []

        def preview_claim(self, **kwargs):
            seen.append(kwargs["encoder_version"])
            return []

    cfg = make_cfg(tmp_path, runtime_prefix=install(tmp_path, "0.2.2433"))
    worker = kit.Kit(cfg, Queue())
    worker.claim(1, ["income_tax-us-pa"])
    worker.claim(1, ["income_tax-us-pa"], dry_run=True)
    assert seen == ["0.2.2433", "0.2.2433"]


def test_preflight_refuses_an_old_runtime_and_a_missing_login(tmp_path: Path) -> None:
    old = tmp_path / "opt" / "axiom-verification-0.2.2400"
    old.mkdir(parents=True)
    cfg = make_cfg(tmp_path, runtime_prefix=old)
    cfg.codex_auth_file = tmp_path / "missing.json"
    problems, _ = kit.preflight(
        cfg, probe(checkout_version="0.2.2400", signing_version="0.2.2400")
    )
    assert any("older than" in p for p in problems)
    assert any("codex login" in p for p in problems)


class FakeRunner:
    """Stands in for the local runner: writes attempt folders and a summary."""

    def __init__(self, results: dict[str, str | None]):
        self.results = results
        self.calls: list[kit.RunnerCall] = []

    @hides_environment
    def __call__(self, call: kit.RunnerCall, on_wait, every: float) -> int:
        self.calls.append(call)
        only = call.argv[call.argv.index("--only") + 1].split(",")
        call.output_root.mkdir(parents=True, exist_ok=True)
        units = []
        for citation in only:
            result = self.results.get(citation, "clean_candidate")
            if result is None:
                continue  # never started
            if result != "already_cited_on_main":  # the runner skips it unstarted
                folder = call.output_root / "workers" / "w1" / "units"
                (folder / kit.slugify(citation) / "attempt-1").mkdir(parents=True)
            units.append(
                {
                    "citation": citation,
                    "result": result,
                    "finding_categories": ["ci:check/x"] if result == "refused" else [],
                    "generalist_review": "yes",
                }
            )
        on_wait()
        (call.output_root / "summary.json").write_text(json.dumps({"units": units}))
        rows = [
            {
                "citation": u["citation"],
                "attempt": 0 if u["result"] == "already_cited_on_main" else 1,
                "outcome": u["result"],
            }
            for u in units
        ]
        (call.output_root / "results.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows)
        )
        return 0


def test_a_batch_reports_every_unit_and_releases_only_non_attempts(
    queue: EncodeQueue, tmp_path: Path
) -> None:
    pa = [cite("pa", n) for n in range(1, 5)]
    runner = FakeRunner(
        {pa[0]: "clean_candidate", pa[1]: "refused", pa[2]: "rate_limited", pa[3]: None}
    )
    lines: list[str] = []
    record = kit.Kit(
        make_cfg(tmp_path),
        queue,
        runner=runner,
        environ={"HOME": "/h", "PATH": "/usr/bin", "OPENAI_API_KEY": "x"},
        stamp="20261211T120000Z",
        out=lines.append,
    ).run(max_batches=1)
    passed = sorted(runner.calls[0].env)  # names only
    assert "OPENAI_API_KEY" not in passed
    assert "--dry-run" not in runner.calls[0].argv
    assert Counter(op["op"] for op in record["batches"][0]["operations"]) == {
        "report": 2,
        "release": 2,
    }
    assert state_of(queue, pa[0])["state"] == "candidate"
    assert state_of(queue, pa[1])["state"] == "blocked"
    assert state_of(queue, pa[2])["state"] == "ready"
    assert state_of(queue, pa[3])["state"] == "ready"
    assert any("results:" in line for line in lines)
    assert (tmp_path / "results" / "run-20261211T120000Z" / "kit-run.json").is_file()


def test_a_rate_limited_batch_stops_the_run(queue: EncodeQueue, tmp_path: Path) -> None:
    class Limited(FakeRunner):
        @hides_environment
        def __call__(self, call, on_wait, every):
            code = super().__call__(call, on_wait, every)
            path = call.output_root / "summary.json"
            data = json.loads(path.read_text())
            data["parallel"] = {"pauses": [{"kind": "usage_limit"}]}
            path.write_text(json.dumps(data))
            return code

    record = kit.Kit(
        make_cfg(tmp_path, batch_size=2),
        queue,
        runner=Limited({cite("pa", 1): "rate_limited", cite("pa", 2): None}),
        stamp="20261211T120001Z",
        out=lambda _: None,
    ).run(max_batches=5)
    assert len(record["batches"]) == 1
    assert "usage" in record["batches"][0]["stop"][0]
    assert state_of(queue, cite("pa", 1))["state"] == "ready"


def test_an_unknown_result_stops_the_run_and_names_its_encode_status(
    queue: EncodeQueue, tmp_path: Path
) -> None:
    # One unknown of five is under the slow-unit share: before, the run went on.
    class Unknown(FakeRunner):
        @hides_environment
        def __call__(self, call, on_wait, every):
            code = super().__call__(call, on_wait, every)
            path = call.output_root / "results.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            for row in rows:
                if row["outcome"] == "unknown":
                    row["status"] = "standalone_new_status"
                    row["outcome_detail"] = "exit 0 but proof is missing: x"
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            return code

    units = [cite("pa", n) for n in range(1, 6)]
    record = kit.Kit(
        make_cfg(tmp_path, batch_size=5),
        queue,
        runner=Unknown({units[0]: "unknown"}),
        stamp="20261211T120003Z",
        out=lambda _: None,
    ).run(max_batches=5)
    batch = record["batches"][0]
    assert len(record["batches"]) == 1
    message = " ".join(batch["stop"])
    assert units[0] in message
    assert "standalone_new_status" in message
    assert state_of(queue, units[0])["state"] == "blocked"


def test_a_dry_run_writes_nothing_to_the_queue(
    queue: EncodeQueue, tmp_path: Path, clock: Clock
) -> None:
    store = LocalFileStore(tmp_path / "store", clock=clock)
    before = store.snapshot().revision
    runner = FakeRunner({})
    lines: list[str] = []
    record = kit.Kit(
        make_cfg(tmp_path),
        queue,
        runner=runner,
        stamp="20261211T120002Z",
        out=lines.append,
    ).run(dry_run=True)
    assert store.snapshot().revision == before  # no claim, no release, no report
    assert "--dry-run" in runner.calls[0].argv
    [batch] = record["batches"]
    assert batch["operations"] == [] and batch["answers"] == []
    assert batch["outcomes"] == {"previewed": 4}
    only = runner.calls[0].argv[runner.calls[0].argv.index("--only") + 1]
    assert only.split(",") == [cite("pa", n) for n in range(1, 5)]
    assert all(state_of(queue, cite("pa", n))["state"] == "ready" for n in range(1, 5))
    assert not (tmp_path / "results" / "run-20261211T120002Z" / "claims.jsonl").exists()
    assert any("nothing claimed" in line for line in lines)


def test_a_dry_run_reports_nothing_for_a_screened_unit(
    queue: EncodeQueue, tmp_path: Path, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = LocalFileStore(tmp_path / "store", clock=clock)
    before = store.snapshot().revision
    monkeypatch.setattr(
        kit, "units_on_main", lambda rulespec, citations: {cite("pa", 1)}
    )
    runner = FakeRunner({})
    record = kit.Kit(
        make_cfg(tmp_path),
        queue,
        runner=runner,
        stamp="20261211T120003Z",
        out=lambda _: None,
    ).run(dry_run=True)
    assert store.snapshot().revision == before
    assert state_of(queue, cite("pa", 1))["state"] == "ready"
    only = runner.calls[0].argv[runner.calls[0].argv.index("--only") + 1]
    assert cite("pa", 1) not in only.split(",")
    assert record["batches"][0]["outcomes"] == {"previewed": 3}


def test_a_dry_run_with_every_unit_screened_says_so_and_writes_nothing(
    queue: EncodeQueue, tmp_path: Path, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = LocalFileStore(tmp_path / "store", clock=clock)
    before = store.snapshot().revision
    monkeypatch.setattr(
        kit, "units_on_main", lambda rulespec, citations: set(citations)
    )
    runner = FakeRunner({})
    lines: list[str] = []
    record = kit.Kit(
        make_cfg(tmp_path),
        queue,
        runner=runner,
        stamp="20261211T120004Z",
        out=lines.append,
    ).run(dry_run=True)
    assert store.snapshot().revision == before
    assert runner.calls == []
    [batch] = record["batches"]
    assert batch["outcomes"] == {"screened": 4}
    assert "screened out" in batch["stop"][0]
    assert all(x["preview"] for x in batch["claimed"])
    assert not any("nothing left to claim" in line for line in lines)


def test_a_dry_run_that_cannot_list_pull_requests_writes_nothing(
    queue: EncodeQueue, tmp_path: Path, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = LocalFileStore(tmp_path / "store", clock=clock)
    before = store.snapshot().revision

    def broken() -> dict:
        raise RuntimeError("gh is down")

    monkeypatch.setattr(kit, "rulespec_open_prs", broken)
    runner = FakeRunner({})
    record = kit.Kit(
        make_cfg(tmp_path),
        queue,
        runner=runner,
        stamp="20261211T120005Z",
        out=lambda _: None,
    ).run(dry_run=True)
    assert store.snapshot().revision == before
    assert runner.calls == []
    assert "cannot be listed" in record["batches"][0]["stop"][0]


def test_a_preview_claim_skips_what_a_claim_skips(
    queue: EncodeQueue, tmp_path: Path, clock: Clock
) -> None:
    # A unit held by a live lease, and an attempted unit under one_attempt.
    held = claim(queue, HELPER, 1, package="income_tax-us-pa")
    [refused] = claim(queue, HELPER, 1, package="income_tax-us-pa")
    queue.report(
        **HELPER,
        citation=refused["citation"],
        lease_id=refused["lease_id"],
        state="refused",
        category="ci:check/x",
    )
    store = LocalFileStore(tmp_path / "store", clock=clock)
    before = store.snapshot().revision
    preview = queue.preview_claim(
        **HELPER, encoder_version=VERSION, count=3, packages=["income_tax-us-pa"]
    )
    assert store.snapshot().revision == before
    real = claim(queue, HELPER, 3, package="income_tax-us-pa")
    assert [x["citation"] for x in preview] == [x["citation"] for x in real]
    assert held[0]["citation"] not in [x["citation"] for x in preview]
    assert refused["citation"] not in [x["citation"] for x in preview]


def test_a_preview_claim_matches_a_claim_and_commits_nothing(
    queue: EncodeQueue, tmp_path: Path, clock: Clock
) -> None:
    store = LocalFileStore(tmp_path / "store", clock=clock)
    before = store.snapshot().revision
    preview = queue.preview_claim(
        **HELPER,
        encoder_version=VERSION,
        count=8,
        packages=["income_tax-us-pa", "income_tax-us-ny"],
    )
    assert store.snapshot().revision == before
    assert all(x["preview"] for x in preview)
    claimed = []
    for package, want in (("income_tax-us-pa", 8), ("income_tax-us-ny", 2)):
        claimed += queue.claim(
            **HELPER, encoder_version=VERSION, count=want, package=package
        )
    assert [x["citation"] for x in preview] == [x["citation"] for x in claimed]


def test_a_lost_lease_is_not_reported(
    queue: EncodeQueue, tmp_path: Path, clock: Clock
) -> None:
    class Slow(FakeRunner):
        @hides_environment
        def __call__(self, call, on_wait, every):
            clock.advance(31 * 60 + model.LEASE_GRACE_SECONDS)
            # The encode outlived its lease: the unit is blocked as attempted.
            # The owner requeues it and another worker takes it.
            [row] = [
                r
                for p in queue.status()["packages"]
                for r in p["units"]
                if r["state"] == "blocked"
            ]
            queue.report(
                row["citation"],
                "ready",
                person="owner",
                reason="test",
                override_one_attempt=True,
            )
            claim(queue, {"machine": "contrib-2", "person": "helper"}, count=1)
            return super().__call__(call, on_wait, every)

    record = kit.Kit(
        make_cfg(tmp_path, batch_size=1),
        queue,
        runner=Slow({}),
        stamp="20261211T120003Z",
        out=lambda _: None,
    ).run(max_batches=1)
    assert record["batches"][0]["outcomes"] == {"lease_lost": 1}
    assert record["batches"][0]["operations"] == []


def test_the_kit_claims_only_assigned_packages(
    queue: EncodeQueue, tmp_path: Path
) -> None:
    with pytest.raises(kit.KitError, match="not assigned"):
        kit.Kit(make_cfg(tmp_path, packages=["snap-us-pa"]), queue).packages()
    stranger = make_cfg(tmp_path, person="someone")
    with pytest.raises(kit.KitError, match="no package"):
        kit.Kit(stranger, queue).packages()


def test_the_runner_config_has_one_attempt_and_no_retry(tmp_path: Path) -> None:
    text = kit.runner_config(
        make_cfg(tmp_path),
        run_name="r",
        output_root=tmp_path / "o",
        worklist=tmp_path / "w",
    )
    assert "max_attempts = 1" in text
    assert "feedback_retry = false" in text and "review_retry = false" in text
    assert str(tmp_path / "o" / "runner.lock") in text


def test_the_bundle_has_no_free_text(tmp_path: Path) -> None:
    cfg = make_cfg(tmp_path)
    run = tmp_path / "results" / "run-x"
    (run / "b001").mkdir(parents=True)
    (run / "kit-run.json").write_text(
        json.dumps({"stamp": "x", "batches": [{"name": "b001"}]})
    )
    (run / "b001" / "summary.json").write_text(
        json.dumps(
            {
                "units": [
                    {
                        "citation": cite("pa", 1),
                        "result": "refused",
                        "finding_categories": [
                            "ci:numeric-recall/value-unnamed",
                            "The source says: line one\nline two",
                        ],
                        "generalist_review": "no",
                        "generalist_score": 6.5,
                    }
                ]
            }
        )
    )
    data = kit.results_bundle(run, cfg)
    assert data["units"][0]["finding_categories"] == ["ci:numeric-recall/value-unnamed"]
    assert data["strings_left_out"] == 1


def git(cwd: Path, *argv: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *argv],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def test_publish_prepares_a_branch_with_only_the_module_and_test(
    tmp_path: Path,
) -> None:
    # Named like the repository: the reviewer reads the name after insteadOf.
    origin = tmp_path / "rulespec-us.git"
    seed = tmp_path / "seed"
    seed.mkdir()
    git(seed, "init", "-q", "-b", "main")
    (seed / "README.md").write_text("x\n")
    git(seed, "add", "-A")
    git(seed, "commit", "-q", "-m", "base")
    git(tmp_path, "clone", "-q", "--bare", str(seed), str(origin))
    checkout = tmp_path / "rulespec"
    git(tmp_path, "clone", "-q", str(origin), str(checkout))
    # The configured origin is the RuleSpec repository; fetches go to the
    # local bare copy.
    github = "https://github.com/TheAxiomFoundation/rulespec-us.git"
    git(checkout, "remote", "set-url", "origin", github)
    git(checkout, "config", f"url.{origin}.insteadOf", github)
    # The kit commits with the contributor's own git identity; CI has none.
    git(checkout, "config", "user.name", "t")
    git(checkout, "config", "user.email", "t@example.invalid")
    candidate_dir = tmp_path / "out"
    candidate_dir.mkdir()
    module = candidate_dir / "79-32-296.yaml"
    module.write_text("format: rulespec/v1\n")
    module.with_name("79-32-296.test.yaml").write_text("- name: t\n")
    citation = "us-ks/statute/79-32-296"
    prepared = kit.prepare_candidate_branch(
        checkout,
        kit.Candidate(
            citation=citation,
            module=module,
            test=module.with_name("79-32-296.test.yaml"),
            target_path=model.target_path(citation),
        ),
        "octocat",
    )
    assert prepared["branch"] == "contrib/octocat/us-ks-statute-79-32-296"
    worktree = Path(prepared["worktree"])
    # The rule that `review-record create` puts on its checkout.
    assert canonical_rulespec_root_identity(worktree / "us-ks") == "rulespec-us/us-ks"
    changed = git(worktree, "diff", "--name-only", "origin/main", "HEAD").splitlines()
    assert sorted(changed) == prepared["files"]
    assert len(changed) == 2
    with pytest.raises(kit.KitError, match="exists"):
        kit.prepare_candidate_branch(
            checkout,
            kit.Candidate(
                citation,
                module,
                module.with_name("79-32-296.test.yaml"),
                model.target_path(citation),
            ),
            "octocat",
        )


@pytest.mark.parametrize(
    "name",
    [
        "rulespec-contrib-octocat-us-ks-statute-79-32-296",
        "rulespec-us-contrib-octocat-us-ks-statute-79-32-296",
        "rulespec-us-record-us-ks-statute-79-32-296",
        "rulespec-us-2",
    ],
)
def test_the_reviewer_still_refuses_another_folder_name(
    tmp_path: Path, name: str
) -> None:
    """The kit follows the folder rule; the rule itself stays as strict."""

    citation = "us-ks/statute/79-32-296"
    checkout = _checkout_with_a_candidate_branch(tmp_path, citation, on_main=True)
    refusal = "exact canonical rulespec-<country> checkout"
    for folder, refused in ((name, True), ("rulespec-us", False)):
        worktree = tmp_path / "w" / folder
        git(checkout, "worktree", "add", "-q", "--detach", str(worktree), "origin/main")
        root = canonical_rulespec_root_identity(worktree / "us-ks")
        assert (root is None) is refused
        # The first step of `review-record create` that reads the checkout.
        with pytest.raises(Exception) as error:
            load_rulespec_local_corpus_release(worktree, tmp_path / "no-corpus")
        assert (refusal in str(error.value)) is refused
        # The name alone is enough to refuse it, whatever its origin is.
        rejection = "checkout-country-name" if refused else None
        assert inspect_canonical_rulespec_checkout(worktree).rejection == rejection


def test_a_failed_publish_leaves_no_folder_and_no_branch(tmp_path: Path) -> None:
    citation = "us-ks/statute/79-32-296"
    checkout = _checkout_with_a_candidate_branch(tmp_path, citation, on_main=True)
    candidate = _candidate(tmp_path, citation)
    before = sorted(path.name for path in tmp_path.iterdir())
    with pytest.raises(kit.KitError, match="already on main"):
        kit.prepare_candidate_branch(checkout, candidate, "octocat")
    assert sorted(path.name for path in tmp_path.iterdir()) == before
    assert git(checkout, "branch", "--list", "contrib/*") == ""


def _candidate(tmp_path: Path, citation: str) -> kit.Candidate:
    module = tmp_path / "m.yaml"
    module.write_text("format: rulespec/v1\n")
    test = module.with_name("m.test.yaml")
    test.write_text("- name: t\n")
    return kit.Candidate(citation, module, test, model.target_path(citation))


def test_a_failed_worktree_add_leaves_no_folder_and_no_branch(tmp_path: Path) -> None:
    citation = "us-ks/statute/79-32-296"
    checkout = _checkout_with_a_candidate_branch(tmp_path, citation)
    candidate = _candidate(tmp_path, citation)
    # Git makes the worktree and the branch, and then reports a failure.
    hook = checkout / ".git" / "hooks" / "post-checkout"
    hook.parent.mkdir(exist_ok=True)
    hook.write_text("#!/bin/sh\nexit 1\n")
    hook.chmod(0o755)
    before = sorted(path.name for path in tmp_path.iterdir())
    with pytest.raises(kit.KitError, match="git worktree add"):
        kit.prepare_candidate_branch(checkout, candidate, "octocat")
    assert sorted(path.name for path in tmp_path.iterdir()) == before
    assert git(checkout, "branch", "--list", "contrib/*") == ""
    hook.unlink()
    assert kit.prepare_candidate_branch(checkout, candidate, "octocat")


@pytest.mark.parametrize(
    "left",
    ["all", "empty folder", "branch", "deleted folder", "locked", "older kit"],
)
def test_the_refusal_of_a_second_publish_says_how_to_clear_it(
    tmp_path: Path, left: str
) -> None:
    citation = "us-ks/statute/79-32-296"
    checkout = _checkout_with_a_candidate_branch(tmp_path, citation)
    candidate = _candidate(tmp_path, citation)
    first = kit.prepare_candidate_branch(checkout, candidate, "octocat")
    worktree = Path(first["worktree"])
    if left in ("empty folder", "branch"):
        git(checkout, "worktree", "remove", "--force", str(worktree))
    if left == "empty folder":
        git(checkout, "branch", "-D", first["branch"])
    if left == "branch":
        worktree.parent.rmdir()
    if left == "deleted folder":
        shutil.rmtree(worktree.parent)
    if left == "locked":
        # What a killed `git worktree add` leaves.
        git(checkout, "worktree", "lock", "--reason", "initializing", str(worktree))
    if left == "older kit":
        # The worktree was the labelled folder itself.
        git(checkout, "worktree", "remove", str(worktree))
        worktree.parent.rmdir()
        git(checkout, "worktree", "add", "-q", str(worktree.parent), first["branch"])
    if left != "empty folder":
        with pytest.raises(kit.KitError, match="exists from an earlier run") as error:
            kit.prepare_candidate_branch(checkout, candidate, "octocat")
        commands = [
            line.strip()
            for line in str(error.value).splitlines()
            if line.startswith("  git ")
        ]
        assert len(commands) == 3
        for command in commands:
            subprocess.run(command, shell=True, capture_output=True)
    again = kit.prepare_candidate_branch(checkout, candidate, "octocat")
    assert again["files"] == first["files"]


def test_the_printed_commands_do_not_follow_a_symlink(tmp_path: Path) -> None:
    citation = "us-ks/statute/79-32-296"
    checkout = _checkout_with_a_candidate_branch(tmp_path, citation)
    other = tmp_path / "other"
    git(checkout, "worktree", "add", "-q", "--detach", str(other), "origin/main")
    folder = tmp_path / "rulespec-contrib-octocat-us-ks-statute-79-32-296"
    folder.symlink_to(other)
    with pytest.raises(kit.KitError, match="exists from an earlier run") as error:
        kit.prepare_candidate_branch(
            checkout, _candidate(tmp_path, citation), "octocat"
        )
    for line in str(error.value).splitlines():
        if line.startswith("  git "):
            subprocess.run(line, shell=True, capture_output=True)
    assert (other / ".git").is_file() and folder.is_symlink()


def test_two_units_of_one_long_chapter_do_not_share_a_branch() -> None:
    chapter = (
        "us-al/manual/dhr/poe/"
        "chapter-10-determining-household-eligibility-and-benefit-levels"
    )
    names = [kit.branch_name("Octocat", f"{chapter}/{n}") for n in (1000, 1001)]
    assert len(set(names)) == 2
    for name in names:
        owner, unit = name.removeprefix("contrib/").split("/")
        assert owner == "octocat" and len(unit) <= 80
        assert unit.startswith("us-al-manual-dhr-poe-chapter-10-determining")
    # A name that fits stays as it was.
    fits = "us-al/manual/" + "a" * 67
    assert kit.branch_name("o", fits) == f"contrib/o/us-al-manual-{'a' * 67}"
    assert kit.branch_name("o", fits + "a") != kit.branch_name("o", fits + "b")


def test_a_lock_file_that_cannot_be_written_is_a_refusal(tmp_path: Path) -> None:
    (tmp_path / "file").write_text("x")
    with pytest.raises(kit.KitError, match="cannot open the lock file"):
        kit.RunLock(tmp_path / "file" / "publish.lock")


@pytest.mark.parametrize("passes", [True, False])
def test_a_failed_review_leaves_only_its_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    passes: bool,
) -> None:
    citation = "us-ks/statute/79-32-296"
    # A path with a space: the printed commands must still be right.
    tmp_path = tmp_path / "my kit"
    tmp_path.mkdir()
    checkout = _checkout_with_a_candidate_branch(tmp_path, citation)
    candidate = _candidate(tmp_path, citation)
    calls: list[str | None] = []

    def commands(cfg, prepared, record, run_id) -> list[list[str]]:
        root = Path(prepared["worktree"]) / "us-ks"
        calls.append(canonical_rulespec_root_identity(root))
        body = json.dumps({"status": "passed" if passes else "failed"})
        code = (
            "import pathlib, sys; pathlib.Path(sys.argv[1]).write_text(sys.argv[2]); "
            f"raise SystemExit({0 if passes else 1})"
        )
        create = [sys.executable, "-c", code, str(record), body]
        return [create, [sys.executable, "-c", "print('block')"]]

    monkeypatch.setattr(kit, "review_record_commands", commands)
    cfg = make_cfg(tmp_path, rulespec_path=checkout)
    records = tmp_path / "records"
    records.mkdir()
    args = argparse.Namespace(run=tmp_path, push=False)

    def publish() -> None:
        # The stand-in reviewer needs nothing from the environment.
        kit._publish_one(cfg, args, candidate, records, {}, "s")  # noqa: SLF001

    if passes:
        publish()
    else:
        with pytest.raises(kit.KitError, match="did not pass"):
            publish()
    branches = git(checkout, "branch", "--list", "contrib/*")
    folders = list(tmp_path.glob("rulespec-contrib-*"))
    assert (bool(branches), len(folders)) == ((True, 1) if passes else (False, 0))
    # A second publish starts no second review: a person decides on that.
    printed = capsys.readouterr().out
    if passes:
        # A person copies these two lines into a shell.
        lines = [li for li in printed.splitlines() if li.startswith(("  git", "  gh"))]
        push, create = (shlex.split(line) for line in lines)
        assert push[2] == str(folders[0] / "rulespec-us")
        assert create[create.index("--title") + 1] == f"Encode {citation}"
    with pytest.raises(kit.KitError, match="this unit had a review call") as error:
        publish()
    [record] = records.glob("*.json")
    assert str(record) in str(error.value)
    assert calls == ["rulespec-us/us-ks"]


@pytest.mark.parametrize(
    ("record", "raw", "says"),
    [
        ('{"status": "failed"}', True, "did not pass"),
        ('{"status": "unavailable"}', False, r"no verdict \(status unavailable\)"),
        ('{"status": "error"}', False, r"no verdict \(status error\)"),
        ('{"status": "partial"}', True, "said yes but did not see everything"),
        ('{"status": "passed"}', True, "the review passed"),
        ("not json", False, r"no verdict \(status unreadable\)"),
        (None, True, "no record is there"),
    ],
)
def test_the_refusal_names_the_result_and_every_file_of_an_earlier_review(
    tmp_path: Path, record: str | None, raw: bool, says: str
) -> None:
    citation = "us-ks/statute/79-32-296"
    path = kit._record_path(tmp_path, citation)  # noqa: SLF001
    raw_path = path.with_name(path.name + ".raw.txt")
    if record is not None:
        path.write_text(record)
    if raw:
        raw_path.write_text("answer")
    with pytest.raises(kit.KitError, match=says) as error:
        kit._record_path(tmp_path, citation)  # noqa: SLF001
    left = list(tmp_path.iterdir())
    assert left and all(str(item) in str(error.value) for item in left)
    moved = tmp_path / "earlier"
    moved.mkdir()
    for item in left:
        item.rename(moved / item.name)
    assert kit._record_path(tmp_path, citation) == path  # noqa: SLF001


def test_a_review_that_wrote_no_record_is_not_called_a_failed_review(
    tmp_path: Path,
) -> None:
    says = kit._review_result(tmp_path / "none.json")  # noqa: SLF001
    assert "wrote no record" in says and "none.json" not in says


def test_two_publishes_of_one_checkout_do_not_run_at_once(tmp_path: Path) -> None:
    citation = "us-ks/statute/79-32-296"
    checkout = _checkout_with_a_candidate_branch(tmp_path, citation)
    cfg = make_cfg(tmp_path, rulespec_path=checkout)
    args = _record_args(citation, tmp_path / "r.md")
    lock = kit._publish_lock(checkout)  # noqa: SLF001
    try:
        with pytest.raises(kit.KitError, match="another kit run holds"):
            kit._record(cfg, args)  # noqa: SLF001
    finally:
        lock.close()
    assert not list(tmp_path.glob("rulespec-record-*"))
    # A refused record releases the lock.
    (tmp_path / "rulespec-record-us-ks-statute-79-32-296").write_text("x")
    with pytest.raises(kit.KitError, match=r"earlier run\. Remove it") as error:
        kit._record(cfg, args)  # noqa: SLF001
    assert "push that branch" not in str(error.value)
    kit._publish_lock(checkout).close()  # noqa: SLF001


def test_the_worklist_has_the_runner_columns(tmp_path: Path) -> None:
    path = tmp_path / "w.csv"
    kit.write_worklist(
        path,
        [
            {
                "citation": cite("pa", 1),
                "target_path": "us-pa/statutes/1.yaml",
                "package": "p",
            }
        ],
    )
    rows = list(csv.DictReader(path.open()))
    assert rows[0]["status"] == "untried" and rows[0]["run_set"] == "full"


FIXTURES = kit.RUNNER_DIR / "testing"

# The runner puts each worker's TMPDIR under the per-user temp folder of
# macOS, read with this call; elsewhere the runner refuses to start.
GETCONF_CALL = (
    'subprocess.run(["/usr/bin/getconf", "DARWIN_USER_TEMP_DIR"], '
    "capture_output=True, text=True,\n"
    "                             timeout=20, stdin=subprocess.DEVNULL)"
    ".stdout.strip()"
)


def runner_for_this_platform(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """On macOS, the unchanged runner. Elsewhere (CI), a copy of it whose
    per-user temp folder is a fresh folder under ``tmp_path``.

    The runner and its copies are macOS-only by design; the copy changes
    nothing else, and the replacement fails loudly if the runner changes.
    """

    if sys.platform == "darwin":
        return
    copy = tmp_path / "runner-copy"
    shutil.copytree(kit.RUNNER_DIR, copy)
    source = (copy / "runner_parallel.py").read_text()
    assert source.count(GETCONF_CALL) == 1, "the runner's temp-folder call changed"
    user_tmp = tmp_path / "user-tmp"
    user_tmp.mkdir()
    (copy / "runner_parallel.py").write_text(
        source.replace(GETCONF_CALL, repr(str(user_tmp)))
    )
    monkeypatch.setattr(kit, "RUNNER_DIR", copy)


def test_the_real_runner_with_the_fake_encoder(
    tmp_path: Path, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End to end: claim, the unchanged local runner, report. No model call.

    Worker 1 runs four units in order: clean, refused, a usage limit that
    repeats (the runner pauses, probes, then stops), and one that never
    starts. The clean unit becomes a candidate, the refused unit is blocked
    (one attempt), the limited unit is blocked (limit mid-attempt) and the
    unstarted unit is released. Off macOS, see
    :func:`runner_for_this_platform`.
    """

    runner_for_this_platform(tmp_path, monkeypatch)

    policy = tmp_path / "rulespec"
    policy.mkdir()
    (policy / "README.md").write_text("x\n")
    git(policy, "init", "-q", "-b", "main")
    git(policy, "add", "-A")
    git(policy, "commit", "-q", "-m", "base")
    registry = tmp_path / "check_registry.json"
    registry.write_text(
        json.dumps({"schema": "axiom-encode/check-registry/v1", "checks": []})
    )
    stamp = "20261211T130000Z"
    # The fake encoder writes a manual unit's module under policies/.
    pa = [f"us-xx/manual/agency/book/doc-one/block-{n}" for n in range(1, 5)]
    queue = EncodeQueue(LocalFileStore(tmp_path / "store", clock=clock))
    queue.add_package("income_tax", "us-xx", person="owner")
    seeded(queue, "income_tax-us-xx", pa)
    queue.set_package_policy(
        "income_tax-us-xx", person="owner", assigned_to="helper", one_attempt=True
    )
    root = tmp_path / "results" / f"run-{stamp}" / "b001"
    root.mkdir(parents=True)
    (root / "fake-scenario.json").write_text(
        json.dumps(
            {
                "default": "clean",
                "units": {pa[1]: ["refused"], pa[2]: ["rate_limit"]},
            }
        )
    )
    cfg = make_cfg(
        tmp_path,
        workers=1,
        login_status_check=False,
        runner_test_args=[
            "--fake-encoder",
            str(FIXTURES / "fake_encoder_parallel.py"),
            "--gap-seconds",
            "0.1",
            "--rate-limit-pause-seconds",
            "0.2",
        ],
        runner_test_config="\n".join(
            [
                f'check_registry = "{registry}"',
                "kill_grace_seconds = 1",
                "rate_limit_pause_max_min = 0.02",
            ]
        ),
    )
    home = tmp_path / "home"
    record = kit.Kit(
        cfg,
        queue,
        environ={"HOME": str(home), "USER": "tester", "PATH": "/usr/bin:/bin"},
        stamp=stamp,
        out=lambda _: None,
    ).run(max_batches=1)
    batch = record["batches"][0]
    assert batch["runner_exit"] is not None, batch
    assert state_of(queue, pa[0])["state"] == "candidate", batch
    assert state_of(queue, pa[1])["state"] == "blocked", batch
    # The fake limit comes after the encoder opened a run (it has a run id):
    # a limit mid-attempt, so the unit is blocked, not released.
    row = state_of(queue, pa[2])
    assert row["state"] == "blocked" and "limit mid-attempt" in row["unblock"], batch
    assert state_of(queue, pa[3])["state"] == "ready", batch
    assert batch["stop"], batch


def test_a_pending_unit_is_an_attempt_only_when_it_reached_the_model() -> None:
    limited = [{"attempt": 1, "outcome": "rate_limited"}]
    assert kit.final_unit({"result": "pending"}, limited) is None
    assert kit.final_unit({"result": "rate_limited"}, limited) is None
    assert kit.final_unit(None, [], started=False) is None
    assert kit.final_unit(None, [])["result"] == "unrecorded"
    later = limited + [{"attempt": 2, "outcome": "interrupted"}]
    assert kit.final_unit({"result": "interrupted"}, later)["result"] == "interrupted"
    infra = [{"attempt": 1, "outcome": "infra_error"}]
    assert kit.final_unit({"result": "pending"}, infra)["result"] == "infra_error"
    assert kit.final_unit({"result": "refused"}, [])["result"] == "refused"
    cited = {"result": "already_cited_on_main"}
    assert kit.final_unit(cited, [{"attempt": 0, "outcome": "x"}]) == cited


def test_a_citation_the_runner_refuses_is_blocked_not_attempted(
    tmp_path: Path, clock: Clock
) -> None:
    queue = EncodeQueue(LocalFileStore(tmp_path / "store", clock=clock))
    queue.add_package("income_tax", "us-la", person="owner")
    seeded(queue, "income_tax-us-la", ["us-la/statute/47:6104", "us-la/statute/47-1"])
    queue.set_package_policy(
        "income_tax-us-la", person="owner", assigned_to="helper", one_attempt=True
    )
    runner = FakeRunner({})
    kit.Kit(
        make_cfg(tmp_path),
        queue,
        runner=runner,
        stamp="20261211T140000Z",
        out=lambda _: None,
    ).run(max_batches=1)
    only = runner.calls[0].argv[runner.calls[0].argv.index("--only") + 1]
    assert only == "us-la/statute/47-1"
    row = state_of(queue, "us-la/statute/47:6104")
    assert row["state"] == "blocked" and "plain citation" in row["unblock"]


def test_the_kit_marks_every_unit_encoding_before_the_runner_starts(
    queue: EncodeQueue, tmp_path: Path, clock: Clock
) -> None:
    """A kit that dies mid-batch leaves attempts, never re-claimable units."""

    class Dies(FakeRunner):
        @hides_environment
        def __call__(self, call, on_wait, every):
            for unit in queue.status()["active"]:
                assert unit["state"] == "encoding"
            raise RuntimeError("the machine lost power")

    with pytest.raises(RuntimeError):
        kit.Kit(
            make_cfg(tmp_path, batch_size=2),
            queue,
            runner=Dies({}),
            stamp="20261211T150000Z",
            out=lambda _: None,
        ).run(max_batches=1)
    clock.advance(31 * 60 + model.LEASE_GRACE_SECONDS)
    other = {"machine": "contrib-2", "person": "helper"}
    claimed = {u["citation"] for u in claim(queue, other, count=40)}
    assert not claimed & {cite("pa", 1), cite("pa", 2)}
    assert state_of(queue, cite("pa", 1))["state"] == "blocked"


def test_an_interrupt_blocks_started_units_and_releases_the_rest(
    queue: EncodeQueue, tmp_path: Path
) -> None:
    class Interrupted(FakeRunner):
        @hides_environment
        def __call__(self, call, on_wait, every):
            super().__call__(call, on_wait, every)
            return kit.INTERRUPTED_EXIT

    record = kit.Kit(
        make_cfg(tmp_path, batch_size=2),
        queue,
        runner=Interrupted({cite("pa", 1): "interrupted", cite("pa", 2): None}),
        stamp="20261211T150001Z",
        out=lambda _: None,
    ).run(max_batches=5)
    assert len(record["batches"]) == 1 and "interrupted" in record["batches"][0]["stop"]
    assert state_of(queue, cite("pa", 1))["state"] == "blocked"
    assert state_of(queue, cite("pa", 2))["state"] == "ready"


def test_the_kit_refuses_a_package_without_one_attempt(
    queue: EncodeQueue, tmp_path: Path
) -> None:
    queue.set_package_policy("income_tax-us-ny", person="owner", one_attempt=False)
    with pytest.raises(kit.KitError, match="one-attempt"):
        kit.Kit(make_cfg(tmp_path), queue).packages()


def test_a_build_cannot_erase_an_attempt_in_a_one_attempt_package(
    queue: EncodeQueue,
) -> None:
    [unit] = claim(queue, HELPER)
    queue.report(
        unit["citation"], "refused", lease_id=unit["lease_id"], **HELPER, category="x"
    )
    # A higher-ranked package now lists the same unit: the move would drop
    # the attempt from the ledger.
    queue.add_package("eitc", "us-pa", person="owner", before="income_tax-us-pa")
    with pytest.raises(QueueError, match="erase the attempt"):
        seeded(queue, "eitc-us-pa", [unit["citation"]])


def test_a_new_worklist_drops_a_released_unit_it_leaves_out(queue: EncodeQueue) -> None:
    [unit] = claim(queue, HELPER)
    queue.release(unit["citation"], unit["lease_id"], **HELPER)
    seeded(queue, "income_tax-us-pa", [cite("pa", 9)])
    members = {
        row["citation"]
        for p in queue.status()["packages"]
        if p["id"] == "income_tax-us-pa"
        for row in p["units"]
    }
    assert unit["citation"] not in members


def test_a_unit_the_runner_skips_as_cited_is_blocked_not_claimed_again(
    queue: EncodeQueue, tmp_path: Path
) -> None:
    runner = FakeRunner({cite("pa", 1): "already_cited_on_main"})
    kit.Kit(
        make_cfg(tmp_path, batch_size=1),
        queue,
        runner=runner,
        stamp="20261211T160000Z",
        out=lambda _: None,
    ).run(max_batches=2)
    assert state_of(queue, cite("pa", 1))["state"] == "blocked"
    second = runner.calls[1].argv[runner.calls[1].argv.index("--only") + 1]
    assert second == cite("pa", 2)


def test_a_build_cannot_erase_a_blocked_or_candidate_unit(queue: EncodeQueue) -> None:
    [unit] = claim(queue, HELPER)
    queue.report(
        unit["citation"],
        "blocked",
        lease_id=unit["lease_id"],
        **HELPER,
        unblock="attempted once (timeout)",
    )
    queue.add_package("eitc", "us-pa", person="owner", before="income_tax-us-pa")
    with pytest.raises(QueueError, match="erase the attempt"):
        seeded(queue, "eitc-us-pa", [unit["citation"]])


def test_an_api_key_name_is_a_refusal_unless_allowed(tmp_path: Path) -> None:
    cfg = make_cfg(tmp_path)
    problems, report = kit.preflight(cfg, probe(environ={"OPENAI_API_KEY": "x"}))
    assert report["forbidden_env_names"] == ["OPENAI_API_KEY"]
    assert any(
        "--allow-env-names" in p and "x" not in p.split(":")[-1] for p in problems
    )
    cfg.allow_env_names = True
    problems, _ = kit.preflight(cfg, probe(environ={"OPENAI_API_KEY": "x"}))
    assert problems == []


def test_the_gh_login_must_be_the_configured_person(tmp_path: Path) -> None:
    cfg = make_cfg(tmp_path, store_dir=None, repo="TheAxiomFoundation/axiom-encode")
    problems, _ = kit.preflight(cfg, probe(gh_login="someone-else"))
    assert any("`gh` login" in p for p in problems)
    problems, _ = kit.preflight(cfg, probe(gh_login=HELPER["person"]))
    assert problems == []


def test_a_limit_after_the_encode_started_is_an_attempt() -> None:
    mid = [{"attempt": 1, "outcome": "rate_limited", "run_id": "3923299b"}]
    unit = kit.final_unit({"result": "pending"}, mid)
    assert unit["result"] == kit.LIMIT_BEFORE_VERDICT
    op = kit.queue_operation(unit, lease(), HELPER)
    assert op["state"] == "blocked" and "limit mid-attempt" in op["unblock"]
    tokens = [{"attempt": 1, "outcome": "rate_limited", "input_tokens": 900}]
    assert (
        kit.final_unit({"result": "rate_limited"}, tokens)["result"]
        == "limit-before-verdict"
    )
    none = [
        {"attempt": 1, "outcome": "rate_limited", "run_id": None, "input_tokens": 0}
    ]
    assert kit.final_unit({"result": "rate_limited"}, none) is None


def test_a_batch_skips_units_with_an_open_pr_or_on_main(
    queue: EncodeQueue, tmp_path: Path
) -> None:
    pa = [cite("pa", n) for n in range(1, 4)]
    runner = FakeRunner({})
    kit.Kit(
        make_cfg(tmp_path, batch_size=3),
        queue,
        runner=runner,
        stamp="20261211T170000Z",
        out=lambda _: None,
        open_prs=lambda: {model.target_path(pa[0]): 4100},
        on_main=lambda citations: {pa[1]},
    ).run(max_batches=1)
    only = runner.calls[0].argv[runner.calls[0].argv.index("--only") + 1].split(",")
    assert pa[0] not in only and pa[1] not in only and pa[2] in only
    row = state_of(queue, pa[0])
    assert row["state"] == "candidate" and row["candidate_pr"] == 4100
    assert state_of(queue, pa[1])["state"] == "blocked"


def test_a_failed_pr_listing_releases_the_batch(
    queue: EncodeQueue, tmp_path: Path
) -> None:
    def broken() -> dict:
        raise RuntimeError("no network")

    record = kit.Kit(
        make_cfg(tmp_path, batch_size=2),
        queue,
        runner=FakeRunner({}),
        stamp="20261211T170001Z",
        out=lambda _: None,
        open_prs=broken,
    ).run(max_batches=3)
    assert (
        len(record["batches"]) == 1
        and "cannot be listed" in record["batches"][0]["stop"][0]
    )
    assert state_of(queue, cite("pa", 1))["state"] == "ready"


def test_recover_closes_the_leases_of_a_crashed_run(
    queue: EncodeQueue, tmp_path: Path
) -> None:
    class Dies(FakeRunner):
        @hides_environment
        def __call__(self, call, on_wait, every):
            folder = call.output_root / "workers" / "w1" / "units"
            (folder / kit.slugify(cite("pa", 1)) / "attempt-1").mkdir(parents=True)
            raise RuntimeError("power loss")

    cfg = make_cfg(tmp_path, batch_size=2)
    with pytest.raises(RuntimeError):
        kit.Kit(
            cfg, queue, runner=Dies({}), stamp="20261211T170002Z", out=lambda _: None
        ).run(max_batches=1)
    run = cfg.results_root / "run-20261211T170002Z"
    assert len((run / "claims.jsonl").read_text().splitlines()) == 2
    assert kit.recover_run(run, cfg, queue) == {"blocked": 1, "released": 1}
    assert state_of(queue, cite("pa", 1))["state"] == "blocked"
    assert state_of(queue, cite("pa", 2))["state"] == "ready"
    assert kit.recover_run(run, cfg, queue) == {"already_closed": 2}


def test_the_batch_size_defaults_to_the_worker_count(tmp_path: Path) -> None:
    path = tmp_path / "c.toml"
    path.write_text(
        "\n".join(
            [
                'machine = "m"',
                'person = "p"',
                'runtime_prefix = "/opt/axiom-verification-0.2.2435"',
                'corpus_path = "c"',
                'corpus_ref = "r"',
                'engine_path = "e"',
                'engine_ref = "r"',
                'rulespec_path = "s"',
                'results_root = "o"',
                "workers = 3",
                "[queue]",
                'repo = "TheAxiomFoundation/axiom-encode"',
            ]
        )
    )
    cfg = kit.load_config(path)
    assert cfg.batch_size == 3
    assert cfg.branch == "central-queue-state"


def test_the_bundle_hashes_untyped_ids_and_drops_paths(tmp_path: Path) -> None:
    cfg = make_cfg(tmp_path)
    run = tmp_path / "results" / "run-y"
    (run / "b001").mkdir(parents=True)
    (run / "kit-run.json").write_text(
        json.dumps({"stamp": "y", "batches": [{"name": "b001"}]})
    )
    (run / "b001" / "summary.json").write_text(
        json.dumps(
            {
                "config": {
                    "pins": {"engine_ref": "abc", "corpus_path": "/home/x/corpus"}
                },
                "units": [
                    {
                        "citation": cite("pa", 1),
                        "result": "refused",
                        "finding_categories": ["untyped:the taxpayer may deduct the"],
                    }
                ],
            }
        )
    )
    data = kit.results_bundle(run, cfg)
    [finding] = data["units"][0]["finding_categories"]
    assert finding.startswith("untyped-sha256:") and "taxpayer" not in finding
    assert data["pins"] == {"engine_ref": "abc"}


def test_busy_matches_an_absolute_encoder_path() -> None:
    lines = [
        "7 /opt/axiom-verification-0.2.2435/python/bin/axiom-encode encode us-pa/x"
    ]
    assert kit.busy_processes(lines, own_pid=1)


def test_publish_refuses_a_fork() -> None:
    kit.check_origin("https://github.com/TheAxiomFoundation/rulespec-us.git")
    kit.check_origin("git@github.com:TheAxiomFoundation/rulespec-us.git")
    with pytest.raises(kit.KitError, match="not TheAxiomFoundation/rulespec-us"):
        kit.check_origin("https://github.com/someone/rulespec-us.git")


def test_one_attempt_set_after_an_earlier_refusal_blocks_the_unit(
    queue: EncodeQueue,
) -> None:
    """A unit refused once and later released (attempts 1, state ready)."""

    queue.set_package_policy("income_tax-us-ny", person="owner", one_attempt=False)
    [unit] = claim(queue, HELPER, package="income_tax-us-ny")
    queue.report(
        unit["citation"], "refused", lease_id=unit["lease_id"], **HELPER, category="x"
    )
    [again] = queue.claim(
        **HELPER, encoder_version="0.2.9999", count=1, package="income_tax-us-ny"
    )
    queue.release(again["citation"], again["lease_id"], **HELPER)
    queue.set_package_policy("income_tax-us-ny", person="owner", one_attempt=True)
    assert state_of(queue, unit["citation"])["state"] == "blocked"


def test_assigned_citations_lists_every_member(
    queue: EncodeQueue, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = queue._store.root  # noqa: SLF001
    assert run_queue(["--store-dir", str(store), "assigned-citations"]) == 0
    lines = capsys.readouterr().out.split()
    assert cite("pa", 1) in lines and cite("pa", 50) in lines and len(lines) == 13


def test_a_limit_after_a_verdict_is_labelled_so() -> None:
    row = {
        "attempt": 1,
        "outcome": "rate_limited",
        "run_id": "r",
        "compile": {"ok": True},
    }
    unit = kit.final_unit({"result": "pending"}, [row])
    assert unit["result"] == kit.LIMIT_AFTER_VERDICT
    op = kit.queue_operation(unit, lease(), HELPER)
    assert op["state"] == "blocked" and op["category"] == "limit-after-verdict"
    findings = {
        "attempt": 1,
        "outcome": "rate_limited",
        "run_id": "r",
        "finding_categories": ["ci:x"],
    }
    assert kit.final_unit(None, [findings])["result"] == kit.LIMIT_AFTER_VERDICT


def block_with(queue: EncodeQueue, category: str) -> str:
    [unit] = claim(queue, HELPER)
    queue.report(
        unit["citation"],
        "blocked",
        lease_id=unit["lease_id"],
        **HELPER,
        category=category,
        unblock="limit",
    )
    return unit["citation"]


def test_a_requeue_needs_a_reason_kept_in_the_ledger(queue: EncodeQueue) -> None:
    citation = block_with(queue, "limit-before-verdict")
    with pytest.raises(QueueError, match="reason is required"):
        queue.report(citation, "ready", person="owner")
    answer = queue.report(citation, "ready", person="owner", reason="limit reset")
    assert answer["requeue"]["reason"] == "limit reset"
    assert answer["requeue"]["override"] is False
    package = model.ledger_doc("income_tax-us-pa")
    entry = queue._store.snapshot().read(package)["units"][citation]  # noqa: SLF001
    assert entry["requeues"][0]["from_category"] == "limit-before-verdict"
    # The audit survives the next claim and a new worklist.
    [again] = claim(queue, HELPER)
    assert again["citation"] == citation
    entry = queue._store.snapshot().read(package)["units"][citation]  # noqa: SLF001
    assert entry["requeues"][0]["by"] == "owner"


def test_the_assignee_never_requeues_its_own_unit(queue: EncodeQueue) -> None:
    citation = block_with(queue, "limit-before-verdict")
    with pytest.raises(QueueError, match="assignee"):
        queue.report(citation, "ready", person="helper", reason="please")


def test_a_unit_with_a_verdict_needs_an_override_and_is_recorded(
    queue: EncodeQueue,
) -> None:
    citation = block_with(queue, "limit-after-verdict")
    with pytest.raises(QueueError, match="override-one-attempt"):
        queue.report(citation, "ready", person="owner", reason="retry")
    answer = queue.report(
        citation,
        "ready",
        person="owner",
        reason="validator fix 2600",
        override_one_attempt=True,
    )
    assert answer["requeue"]["override"] is True
    [unit] = claim(queue, HELPER)
    queue.report(
        unit["citation"], "refused", lease_id=unit["lease_id"], **HELPER, category="x"
    )
    with pytest.raises(QueueError, match="override-one-attempt"):
        queue.report(unit["citation"], "ready", person="owner", reason="again")


def test_an_edited_requeue_record_is_refused(queue: EncodeQueue) -> None:
    citation = block_with(queue, "limit-before-verdict")
    queue.report(citation, "ready", person="owner", reason="ok")
    package = model.ledger_doc("income_tax-us-pa")
    document = json.loads(json.dumps(queue._store.snapshot().read(package)))  # noqa: SLF001
    document["units"][citation]["requeues"][0]["override"] = "no"
    with pytest.raises(QueueError):
        model.validate_ledger(document, "income_tax-us-pa", START)


def test_recover_takes_the_run_lock(queue: EncodeQueue, tmp_path: Path) -> None:
    cfg = make_cfg(tmp_path)
    lock = kit.RunLock(cfg.lock_path)
    try:
        with pytest.raises(kit.KitError, match="another kit run"):
            kit.recover_run(tmp_path, cfg, queue)
    finally:
        lock.close()


def _checkout_with_a_candidate_branch(
    tmp_path: Path, citation: str, *, on_main: bool = False, extra: bool = False
) -> Path:
    """A RuleSpec checkout with the unit on branch ``cand``, or on ``main``."""

    # Named like the repository: the reviewer reads the name after insteadOf.
    origin = tmp_path / "rulespec-us.git"
    seed = tmp_path / "seed"
    seed.mkdir()
    git(seed, "init", "-q", "-b", "main")
    (seed / ".axiom").mkdir()
    (seed / ".axiom" / "toolchain.toml").write_text("[toolchain]\n")
    git(seed, "add", "-A")
    git(seed, "commit", "-q", "-m", "base")
    target = seed / model.target_path(citation)
    if not on_main:
        git(seed, "checkout", "-q", "-b", "cand")
    target.parent.mkdir(parents=True)
    target.write_text("format: rulespec/v1\n")
    target.with_name(target.name[:-5] + ".test.yaml").write_text("- name: t\n")
    if extra:
        (seed / "extra.txt").write_text("not part of the unit\n")
    git(seed, "add", "-A")
    git(seed, "commit", "-q", "-m", "candidate")
    git(tmp_path, "clone", "-q", "--bare", str(seed), str(origin))
    checkout = tmp_path / "rulespec"
    git(tmp_path, "clone", "-q", str(origin), str(checkout))
    github = "https://github.com/TheAxiomFoundation/rulespec-us.git"
    git(checkout, "remote", "set-url", "origin", github)
    git(checkout, "config", f"url.{origin}.insteadOf", github)
    # The kit commits with the contributor's own git identity; CI has none.
    git(checkout, "config", "user.name", "t")
    git(checkout, "config", "user.email", "t@example.invalid")
    return checkout


def _record_args(citation: str, out: Path) -> argparse.Namespace:
    return kit._parser().parse_args(  # noqa: SLF001
        ["record", "--branch", "cand", "--citation", citation, "--out", str(out)]
    )


def test_record_refuses_a_branch_with_other_files(tmp_path: Path) -> None:
    citation = "us-ks/statute/79-32-296"
    checkout = _checkout_with_a_candidate_branch(tmp_path, citation, extra=True)
    cfg = make_cfg(tmp_path, rulespec_path=checkout)
    with pytest.raises(kit.KitError, match="extra.txt"):
        kit._record(cfg, _record_args(citation, tmp_path / "r.md"))  # noqa: SLF001
    assert not (tmp_path / "rulespec-record-us-ks-statute-79-32-296").exists()


@pytest.mark.parametrize("passes", [True, False])
def test_record_reviews_in_a_checkout_that_the_reviewer_accepts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, passes: bool
) -> None:
    citation = "us-ks/statute/79-32-296"
    checkout = _checkout_with_a_candidate_branch(tmp_path, citation)
    seen: list[str | None] = []

    def commands(cfg, prepared, records, run_id) -> list[list[str]]:
        root = Path(prepared["worktree"]) / "us-ks"
        seen.append(canonical_rulespec_root_identity(root))
        create = [sys.executable, "-c", f"raise SystemExit({0 if passes else 1})"]
        return [create, [sys.executable, "-c", "print('block')"]]

    monkeypatch.setattr(kit, "review_record_commands", commands)
    cfg = make_cfg(tmp_path, rulespec_path=checkout)
    out = tmp_path / "r.md"
    if passes:
        assert kit._record(cfg, _record_args(citation, out)) == 0  # noqa: SLF001
        assert out.read_text() == "block\n"
    else:
        with pytest.raises(kit.KitError, match="wrote no record"):
            kit._record(cfg, _record_args(citation, out))  # noqa: SLF001
    assert seen == ["rulespec-us/us-ks"]
    assert not (tmp_path / "rulespec-record-us-ks-statute-79-32-296").exists()


def test_a_failed_render_after_a_review_names_the_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    citation = "us-ks/statute/79-32-296"
    checkout = _checkout_with_a_candidate_branch(tmp_path, citation)
    render = [sys.executable, "-c", "raise SystemExit('no block')"]

    def commands(cfg, prepared, record, run_id) -> list[list[str]]:
        code = "import pathlib, sys; pathlib.Path(sys.argv[1]).write_text(sys.argv[2])"
        body = json.dumps({"status": "passed"})
        return [[sys.executable, "-c", code, str(record), body], render]

    monkeypatch.setattr(kit, "review_record_commands", commands)
    cfg = make_cfg(tmp_path, rulespec_path=checkout)
    out = tmp_path / "r.md"
    with pytest.raises(kit.KitError, match="the review passed") as error:
        kit._record(cfg, _record_args(citation, out))  # noqa: SLF001
    assert "no block" in str(error.value) and shlex.join(render) in str(error.value)
    assert not out.exists()
    assert not list(tmp_path.glob("rulespec-record-*"))


def _runner_module():
    import importlib.util

    path = Path(kit.RUNNER_DIR) / "runner.py"
    spec = importlib.util.spec_from_file_location("contributor_kit_runner", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sample_encode_command(runner) -> list[str]:
    cfg = {
        "runtime_prefix": "/opt/axiom-verification-0.2.2440",
        "auth": {"codex_auth_file": "auth", "codex_auth_outbox": "outbox"},
        "model": "model",
        "corpus_path": "corpus",
        "engine_path": "engine",
        "policy_repo_path": "rulespec",
        "output_root": "out",
    }
    return runner.build_command(
        cfg, "x", Path("attempt"), "ref", ["findings"], required_imports=["module"]
    )


def test_the_runner_names_an_encode_flag_an_older_runtime_lacks() -> None:
    runner = _runner_module()
    cmd = _sample_encode_command(runner)
    flags = sorted({a for a in cmd[cmd.index("encode") + 1 :] if a.startswith("--")})
    full_help = "usage: axiom-encode encode CITATION\n" + "\n".join(
        f"  {flag} VALUE  help text" for flag in flags
    )
    assert runner.missing_encode_flags(cmd, full_help) == []
    older = full_help.replace("--emit-final-rejected-candidate", "--emit-other")
    assert runner.missing_encode_flags(cmd, older) == [
        "--emit-final-rejected-candidate"
    ]
    # A flag that only appears inside a longer flag name is not known.
    prefix_only = full_help.replace("--no-sync ", "--no-sync-later ")
    assert runner.missing_encode_flags(cmd, prefix_only) == ["--no-sync"]


def _parallel_runner_module():
    import importlib.util

    path = Path(kit.RUNNER_DIR) / "runner_parallel.py"
    spec = importlib.util.spec_from_file_location("contributor_kit_parallel", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_parallel_runner_refuses_a_runtime_that_lacks_an_encode_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The kit starts runner_parallel.py, whose help preflight is its own.
    import types

    parallel = _parallel_runner_module()
    serial = parallel.R
    cfg = {
        "runtime_prefix": "/opt/axiom-verification-0.2.2440",
        "auth": {"codex_auth_file": "auth", "codex_auth_outbox": "outbox"},
        "model": "model",
        "corpus_path": "corpus",
        "engine_path": "engine",
        "policy_repo_path": "rulespec",
        "output_root": "out",
    }
    sample = serial.build_command(cfg, "x", tmp_path, "ref", ["findings"])
    flags = sorted({a for a in sample[sample.index("encode") + 1 :] if a[:2] == "--"})
    helps = {
        "full": "\n".join(f"  {flag} VALUE" for flag in flags),
        "older": "\n".join(f"  {f} VALUE" for f in flags if f != "--no-sync"),
    }
    monkeypatch.setattr(serial, "child_env", lambda cfg, tmpdir: {})
    monkeypatch.setattr(serial, "assert_safe", lambda cmd, env, cfg: None)
    monkeypatch.setattr(
        serial.Runner, "make_tmpdir", lambda view, name: str(tmp_path / name)
    )
    runner = parallel.ParallelRunner.__new__(parallel.ParallelRunner)
    runner.fake = False
    runner.args = types.SimpleNamespace(skip_help_preflight=False)
    runner.views = [types.SimpleNamespace(cfg=cfg, root=tmp_path)]
    runner.pins = {"engine_ref": "ref"}
    runner.root = tmp_path
    for name, text in helps.items():

        @hides_environment
        def run(command, _text=text, **kwargs):
            return types.SimpleNamespace(returncode=0, stdout=_text, stderr="")

        monkeypatch.setattr(parallel.subprocess, "run", run)
        if name == "full":
            runner.help_preflight()
        else:
            with pytest.raises(serial.StartRefused, match="--no-sync"):
                runner.help_preflight()


def test_the_real_encode_parser_names_every_flag_the_runner_passes(
    tmp_path: Path,
) -> None:
    # A flag hidden from help (argparse.SUPPRESS) would refuse every start.
    runner = _runner_module()
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.argv = ['axiom-encode', 'encode', '--help'];"
            " from axiom_encode.entrypoint import main; main()",
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert (
        runner.missing_encode_flags(_sample_encode_command(runner), result.stdout) == []
    )


# ------------------------------------------------------------------ holds


def hold_by_hand(
    store_root: Path,
    clock: Clock,
    citations: list[str],
    *,
    source: str = "by-hand",
    document: dict | None = None,
) -> None:
    """Write the hold list straight into the store, as any writer can.

    No queue code runs: no lease is swept, so only the kit's own checks
    stand between the hold and the encode.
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
    stamp = START.strftime("%Y-%m-%dT%H:%M:%SZ")
    document = document or {
        "schema": "axiom-encode/central-queue/holds/v1",
        "published_at": stamp,
        "published_by": "owner",
        "sources": {source: {"kind": "queue", "match": "unit"}},
        "checked": checked,
        "holds": [
            {
                "citation": c,
                "class": "corpus-text-loss:text-lost",
                "source": source,
                "added_at": stamp,
                "added_by": "owner",
            }
            for c in citations
        ],
    }
    store.commit(snapshot.revision, {"lists/holds.json": document}, "hold")


def ledger_entry(tmp_path: Path, clock: Clock, package: str, citation: str) -> dict:
    snapshot = LocalFileStore(tmp_path / "store", clock=clock).snapshot()
    return snapshot.read(f"ledger/{package}.json")["units"][citation]


def test_a_unit_held_after_its_claim_is_not_encoded(
    queue: EncodeQueue, tmp_path: Path, clock: Clock
) -> None:
    """Known-bad case: a hold that arrives between the claim and the encode.

    The screen runs after the claim, so its pull request listing is the
    moment the hold lands. Before this change the held unit went to the
    runner and, under one attempt, spent its only attempt.
    """

    pa = [cite("pa", n) for n in range(1, 5)]

    def hold_after_claim() -> dict:
        assert ledger_entry(tmp_path, clock, "income_tax-us-pa", pa[0])["state"] == (
            "reserved"
        )
        hold_by_hand(tmp_path / "store", clock, [pa[0]])
        return {}

    runner = FakeRunner({})
    lines: list[str] = []
    record = kit.Kit(
        make_cfg(tmp_path),
        queue,
        runner=runner,
        stamp="20261224T120000Z",
        out=lines.append,
        open_prs=hold_after_claim,
    ).run(max_batches=1)
    only = runner.calls[0].argv[runner.calls[0].argv.index("--only") + 1]
    assert pa[0] not in only.split(",")
    assert only.split(",") == pa[1:]
    entry = ledger_entry(tmp_path, clock, "income_tax-us-pa", pa[0])
    assert (entry["state"], entry["attempts"]) == ("blocked", 0)
    assert entry["category"] == model.HOLD_CATEGORY
    assert "by-hand" in entry["unblock"]
    [batch] = record["batches"]
    assert [x["citation"] for x in batch["held"]] == [pa[0]]
    assert batch["outcomes"]["held"] == 1
    assert any("held, not encoded" in line and pa[0] in line for line in lines)
    # While the hold stands, no machine claims the unit again.
    other = {"machine": "contrib-2", "person": "helper"}
    assert pa[0] not in {u["citation"] for u in claim(queue, other, count=40)}


def test_a_hold_published_after_the_claim_frees_the_lease_with_no_attempt(
    queue: EncodeQueue, tmp_path: Path, clock: Clock
) -> None:
    pa = [cite("pa", n) for n in range(1, 5)]

    def publish_after_claim() -> dict:
        result = queue.publish_holds(
            {"corpus-holds": {"kind": "queue", "match": "tree"}},
            [{"citation": pa[1], "class": "text-lost", "source": "corpus-holds"}],
            person="owner",
        )
        assert result["blocked"] == [pa[1]]
        return {}

    runner = FakeRunner({})
    record = kit.Kit(
        make_cfg(tmp_path),
        queue,
        runner=runner,
        stamp="20261224T120001Z",
        out=lambda _: None,
        open_prs=publish_after_claim,
    ).run(max_batches=1)
    only = runner.calls[0].argv[runner.calls[0].argv.index("--only") + 1]
    assert pa[1] not in only.split(",")
    assert record["batches"][0]["outcomes"]["held"] == 1
    row = state_of(queue, pa[1])
    assert row["state"] == "blocked" and "corpus-holds" in row["unblock"]
    assert ledger_entry(tmp_path, clock, "income_tax-us-pa", pa[1])["attempts"] == 0
    # The hold is removed: the unit is claimable again, its attempt unspent.
    queue.publish_holds({}, [], person="owner", clear=True)
    assert pa[1] in {u["citation"] for u in claim(queue, HELPER, count=40)}


def test_the_queue_refuses_to_start_a_held_unit_without_the_kit_check(
    queue: EncodeQueue,
    tmp_path: Path,
    clock: Clock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The heartbeat that marks the units ``encoding`` is the second guard."""

    pa = [cite("pa", n) for n in range(1, 5)]
    monkeypatch.setattr(kit.Kit, "recheck_holds", lambda self, leases: (leases, [], []))

    def hold_after_claim() -> dict:
        hold_by_hand(tmp_path / "store", clock, [pa[2]])
        return {}

    runner = FakeRunner({})
    record = kit.Kit(
        make_cfg(tmp_path),
        queue,
        runner=runner,
        stamp="20261224T120002Z",
        out=lambda _: None,
        open_prs=hold_after_claim,
    ).run(max_batches=1)
    only = runner.calls[0].argv[runner.calls[0].argv.index("--only") + 1]
    assert pa[2] not in only.split(",")
    assert record["batches"][0]["outcomes"]["held"] == 1
    entry = ledger_entry(tmp_path, clock, "income_tax-us-pa", pa[2])
    assert (entry["state"], entry["attempts"]) == ("blocked", 0)


def test_a_hold_list_that_cannot_be_read_releases_the_batch(
    queue: EncodeQueue, tmp_path: Path, clock: Clock
) -> None:
    def damage_after_claim() -> dict:
        hold_by_hand(tmp_path / "store", clock, [], document={"schema": "other"})
        return {}

    runner = FakeRunner({})
    record = kit.Kit(
        make_cfg(tmp_path),
        queue,
        runner=runner,
        stamp="20261224T120003Z",
        out=lambda _: None,
        open_prs=damage_after_claim,
    ).run(max_batches=3)
    assert runner.calls == []
    [batch] = record["batches"]
    assert "hold list cannot be read" in batch["stop"][0]
    entry = ledger_entry(tmp_path, clock, "income_tax-us-pa", cite("pa", 1))
    assert (entry["state"], entry["attempts"]) == ("ready", 0)


def test_a_dry_run_names_a_held_unit_and_writes_nothing(
    queue: EncodeQueue, tmp_path: Path, clock: Clock
) -> None:
    queue.publish_holds(
        {"corpus-holds": {"kind": "queue", "match": "unit"}},
        [{"citation": cite("pa", 1), "class": "text-lost", "source": "corpus-holds"}],
        person="owner",
    )
    store = LocalFileStore(tmp_path / "store", clock=clock)
    before = store.snapshot().revision
    runner = FakeRunner({})
    lines: list[str] = []
    record = kit.Kit(
        make_cfg(tmp_path),
        queue,
        runner=runner,
        stamp="20261224T120004Z",
        out=lines.append,
    ).run(dry_run=True)
    assert store.snapshot().revision == before
    only = runner.calls[0].argv[runner.calls[0].argv.index("--only") + 1]
    assert only.split(",") == [cite("pa", n) for n in range(2, 6)]
    [batch] = record["batches"]
    assert [x["citation"] for x in batch["held"]] == [cite("pa", 1)]
    assert any("held, not previewed" in line for line in lines)


def test_the_kit_refuses_a_package_whose_holds_were_not_republished(
    queue: EncodeQueue, tmp_path: Path
) -> None:
    queue.publish_holds({}, [], person="owner", clear=True)
    seeded(queue, "income_tax-us-pa", [cite("pa", n) for n in range(1, 8)])
    with pytest.raises(kit.KitError, match="queue holds publish"):
        kit.Kit(make_cfg(tmp_path), queue).packages()
    queue.publish_holds({}, [], person="owner", clear=True)
    assert kit.Kit(make_cfg(tmp_path), queue).packages()


def test_publish_skips_a_candidate_on_the_hold_list(
    queue: EncodeQueue,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pa = [cite("pa", n) for n in range(1, 3)]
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
    queue.publish_holds(
        {"start-dates": {"kind": "signing", "match": "unit"}},
        [{"citation": pa[0], "class": "no start date", "source": "start-dates"}],
        person="owner",
    )
    run = tmp_path / "results" / "run-20261224T120005Z"
    run.mkdir(parents=True)
    args = argparse.Namespace(run=run, citation=None, push=False)
    assert kit._publish(make_cfg(tmp_path), args) == 0
    assert published == [pa[1]]
    assert "on the hold list" in capsys.readouterr().out


def test_a_seed_during_a_run_stops_it_and_gives_back_the_batch(
    queue: EncodeQueue, tmp_path: Path, clock: Clock
) -> None:
    """A build that changes a package mid-run: its holds wait for a publish.

    The second batch claims the last two Pennsylvania units, then New York
    is refused as stale. The kit gives the two back and stops the run.
    """

    pa = [cite("pa", n) for n in range(1, 7)]
    ny = [cite("ny", n) for n in range(1, 5)]
    queue.publish_holds(
        {"corpus-holds": {"kind": "queue", "match": "tree"}}, [], person="owner"
    )

    class SeedingRunner(FakeRunner):
        def __call__(self, call, on_wait, every):
            if not self.calls:
                seeded(queue, "income_tax-us-ny", ny)
            return super().__call__(call, on_wait, every)

    runner = SeedingRunner({})
    lines: list[str] = []
    record = kit.Kit(
        make_cfg(tmp_path),
        queue,
        runner=runner,
        stamp="20261224T120006Z",
        out=lines.append,
    ).run(max_batches=3)
    assert len(runner.calls) == 1
    first, stopped = record["batches"]
    assert [x["citation"] for x in first["claimed"]] == pa[:4]
    assert stopped["claimed"] == []
    [reason] = stopped["stop"]
    assert "income_tax-us-ny" in reason
    assert "after the queue owner's next hold publish" in reason
    saved = json.loads(
        (tmp_path / "results" / "run-20261224T120006Z" / "kit-run.json").read_text()
    )
    assert saved["batches"][-1]["stop"] == [reason]
    assert any(line.startswith("kit: stopped:") and reason in line for line in lines)
    # The units the stopped batch claimed are free again, with no attempt.
    for citation in pa[4:]:
        assert state_of(queue, citation)["state"] == "ready"
    # The next publish lets the run go on.
    queue.publish_holds(
        {"corpus-holds": {"kind": "queue", "match": "tree"}}, [], person="owner"
    )
    assert {u["citation"] for u in claim(queue, HELPER, count=40)} == set(pa[4:] + ny)


def test_a_refused_hold_report_releases_the_lease(
    queue: EncodeQueue,
    tmp_path: Path,
    clock: Clock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The kit read a hold that was gone when it reported: never encoded."""

    pa = [cite("pa", n) for n in range(1, 5)]
    stale_index = model.HoldIndex(
        {
            "schema": model.HOLDS_SCHEMA,
            "published_at": "2026-12-24T12:00:00Z",
            "published_by": "owner",
            "sources": {"gone": {"kind": "queue", "match": "unit"}},
            "checked": {},
            "holds": [
                {
                    "citation": pa[0],
                    "class": "x",
                    "source": "gone",
                    "added_at": "2026-12-24T12:00:00Z",
                    "added_by": "owner",
                }
            ],
        }
    )
    monkeypatch.setattr(queue, "hold_index", lambda: stale_index)
    runner = FakeRunner({})
    lines: list[str] = []
    record = kit.Kit(
        make_cfg(tmp_path),
        queue,
        runner=runner,
        stamp="20261224T120007Z",
        out=lines.append,
    ).run(max_batches=1)
    only = runner.calls[0].argv[runner.calls[0].argv.index("--only") + 1]
    assert only.split(",") == pa[1:]
    assert any("hold report on" in line and "released" in line for line in lines)
    assert state_of(queue, pa[0])["state"] == "ready"
    [batch] = record["batches"]
    assert batch["outcomes"].get("held") is None
    assert batch["outcomes"]["released"] == 1
    assert batch["held"] == [] and batch["released"] == [pa[0]]
    saved = json.loads(
        (tmp_path / "results" / "run-20261224T120007Z" / "kit-run.json").read_text()
    )
    assert saved["batches"][0]["released"] == [pa[0]]


def test_a_failed_hold_report_stops_the_batch(
    queue: EncodeQueue,
    tmp_path: Path,
    clock: Clock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pa = [cite("pa", n) for n in range(1, 5)]
    hold_by_hand(tmp_path / "store", clock, [])
    apply = queue.apply

    def failing_apply(ops):
        if any(op.get("category") == model.HOLD_CATEGORY for op in ops):
            raise QueueError("the store answered 502")
        return apply(ops)

    monkeypatch.setattr(queue, "apply", failing_apply)

    def hold_after_claim() -> dict:
        hold_by_hand(tmp_path / "store", clock, [pa[0]])
        return {}

    runner = FakeRunner({})
    record = kit.Kit(
        make_cfg(tmp_path),
        queue,
        runner=runner,
        stamp="20261224T120008Z",
        out=lambda _: None,
        open_prs=hold_after_claim,
    ).run(max_batches=2)
    assert runner.calls == []
    [batch] = record["batches"]
    assert batch["stop"] == [
        "the held units cannot be reported: the store answered 502"
    ]
    for citation in pa:
        assert state_of(queue, citation)["state"] in ("ready", "blocked")
        entry = (
            LocalFileStore(tmp_path / "store", clock=clock)
            .snapshot()
            .read("ledger/income_tax-us-pa.json")["units"]
            .get(citation)
        )
        assert entry is None or entry["state"] == "ready"


def damage_hold_list(store_root: Path, clock: Clock) -> None:
    store = LocalFileStore(store_root, clock=clock)
    snapshot = store.snapshot()
    store.commit(snapshot.revision, {"lists/holds.json": {"schema": "x"}}, "damage")


def test_a_damaged_hold_list_during_a_run_stops_it(
    queue: EncodeQueue, tmp_path: Path, clock: Clock
) -> None:
    pa = [cite("pa", n) for n in range(1, 7)]
    queue.publish_holds(
        {"corpus-holds": {"kind": "queue", "match": "tree"}}, [], person="owner"
    )

    class DamagingRunner(FakeRunner):
        def __call__(self, call, on_wait, every):
            if not self.calls:
                damage_hold_list(tmp_path / "store", clock)
            return super().__call__(call, on_wait, every)

    runner = DamagingRunner({})
    lines: list[str] = []
    record = kit.Kit(
        make_cfg(tmp_path),
        queue,
        runner=runner,
        stamp="20261224T120009Z",
        out=lines.append,
    ).run(max_batches=3)
    assert len(runner.calls) == 1
    first, stopped = record["batches"]
    assert [x["citation"] for x in first["claimed"]] == pa[:4]
    assert stopped["claimed"] == []
    assert stopped["stop"] == [
        "the hold list is damaged; run the kit again after the queue owner's "
        "next hold publish"
    ]
    saved = json.loads(
        (tmp_path / "results" / "run-20261224T120009Z" / "kit-run.json").read_text()
    )
    assert saved["batches"][-1]["stop"] == stopped["stop"]
    # A new run refuses at the start and names the damage.
    with pytest.raises(kit.KitError, match="the hold list is damaged"):
        kit.Kit(make_cfg(tmp_path), queue).packages()


def test_a_refused_release_is_logged_not_raised(
    queue: EncodeQueue, tmp_path: Path
) -> None:
    lines: list[str] = []
    k = kit.Kit(make_cfg(tmp_path), queue, out=lines.append)
    k._release(
        [{"citation": cite("pa", 1), "lease_id": "income_tax-us-pa.nolease0000"}]
    )
    assert any(
        line.startswith(f"kit: release of {cite('pa', 1)} refused") for line in lines
    )
