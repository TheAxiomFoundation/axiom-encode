"""Repository paths that no waiver audit reads, and the trace that checks them.

The incremental waiver scope classifies a few repository path classes as never
read by an audit, so a change of one does not force the full audit. These tests
pin the classes, the paths that stay unclassified, the conservative answer for
compositions, and the report-only read trace that names a path of such a class
when a real audit opens it. The executed check against the real reader is in
``tests/test_validation_waiver_read_set_live_trace.py``.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import shutil
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from axiom_encode import cli
from axiom_encode import validation_waiver_read_trace as read_trace
from axiom_encode import validation_waiver_scope as scope
from axiom_encode.validation_waiver_scope import (
    _changed_path_kind,
    audit_unread_class,
    audit_unread_paths_read,
    select_validation_waiver_scope,
)
from axiom_encode.validation_waiver_shadow import (
    apply_read_trace,
    compare_incremental_shadow,
    shadow_summary_line,
)
from tests.test_validation_waiver_audit_cli import _audit_args
from tests.test_validation_waiver_incremental_cli import audit_repo  # noqa: F401
from tests.test_validation_waiver_scope import _module
from tests.test_validation_waiver_scope_signed_pr import _composition, _signed_change
from tests.test_validation_waiver_shadow import _selector

UNREAD = (
    "LICENSE",
    "oracle-coverage-pending.yaml",
    "known-source-conflicts.yaml",
    "known-missing-money-atoms.yaml",
    "tests/test_program_inputs.py",
    "tests/fixtures/deep/case.yaml",
    "bulk/us-tanf-coverage-recipe.md",
)


@pytest.fixture(autouse=True)
def _no_trace_left_active():
    read_trace.stop()
    yield
    read_trace.stop()


def _file(root: Path, relative: str, text: str = "x\n") -> str:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return relative


@pytest.mark.parametrize("path", UNREAD)
def test_paths_of_an_unread_class_are_classified(path: str):
    assert audit_unread_class(path) is not None
    assert _changed_path_kind(path) == "unread"


@pytest.mark.parametrize(
    "path",
    [
        # A new, unknown file is never unread.
        "new-ledger.yaml",
        "scripts/tool.py",
        "tools/check.py",
        "sources/registry.yaml",
        "license",
        "LICENSE.txt",
        # The class is the exact root name or a top-level tree.
        "tests",
        "bulk",
        "docs/oracle-coverage-pending.yaml",
        "us-ca/oracle-coverage-pending.yaml",
        "us-ca/tests/test_x.py",
        "us/bulk/recipe.md",
        "nested/tests/test_x.py",
        # Shared surfaces keep forcing the full audit.
        ".axiom/tests/x.py",
        ".github/tests/x.py",
        "programs/tests/x.yaml",
        "known-validation-gaps.yaml",
        # Unsafe spellings.
        "tests/../us/statutes/a.yaml",
        "./LICENSE",
        "tests//x.py",
        " LICENSE",
    ],
)
def test_every_other_path_stays_unclassified(path: str):
    assert _changed_path_kind(path) is None


@pytest.mark.parametrize(
    "path", ["tests/statutes/a.yaml", "bulk/regulations/a.test.yaml"]
)
def test_a_module_shaped_path_in_an_unread_tree_is_not_a_module(path: str):
    # `tests` and `bulk` are not jurisdiction names, so nothing beneath them is
    # a module or a companion of the checkout.
    assert scope.JURISDICTION_RE.fullmatch(path.split("/")[0]) is None
    assert _changed_path_kind(path) == "unread"


def _existed(path: str) -> bytes | None:
    """Every changed path existed at the base."""
    return b"earlier: true\n"


def _select(*args, **kwargs):
    kwargs.setdefault("base_content", _existed)
    return select_validation_waiver_scope(*args, **kwargs)


def _repository(root: Path) -> tuple[str, str, str]:
    atomic = "us-az/policies/des/peer.yaml"
    federal = "us/statutes/federal.yaml"
    composition = "us/policies/tariff/composition.yaml"
    _module(root, atomic)
    _module(root, federal)
    _composition(root, composition)
    return atomic, federal, composition


def test_unread_change_selects_no_atomic_waiver(tmp_path: Path):
    root = tmp_path / "rulespec-us"
    atomic, federal, composition = _repository(root)
    changed = {
        _file(root, "tests/test_program_inputs.py"),
        _file(root, "LICENSE"),
        _file(root, "bulk/recipe.md"),
    }

    selection = _select(
        [atomic, federal, composition], root=root, changed_paths=changed
    )

    assert selection.scope == "incremental"
    assert selection.fallback_reason is None
    assert selection.paths == ()


def test_unread_yaml_selects_a_composition_only_when_the_composer_load_changes(
    tmp_path: Path,
):
    root = tmp_path / "rulespec-us"
    atomic, federal, composition = _repository(root)
    pending = _file(root, "oracle-coverage-pending.yaml", "pending: []\n")
    fixture = _file(root, "tests/fixtures/case.yml", "a: 1\n")
    changed = {pending, fixture, _file(root, "tests/test_x.py")}
    waivers = [atomic, federal, composition]

    loaded = _select(waivers, root=root, changed_paths=changed)
    # The composer loads every YAML file of the checkout and refuses a file
    # whose root is not a mapping: it then fails every composition.
    refused = _select(
        waivers,
        root=root,
        changed_paths=changed,
        base_content=lambda path: b"- a\n" if path == fixture else b"a: 1\n",
    )

    assert loaded.scope == refused.scope == "incremental"
    assert loaded.paths == ()
    assert refused.paths == (composition,)
    assert refused.reasons[composition] == [
        f"composer could not load the base version of changed file: {fixture}"
    ]


def test_train_with_the_pending_list_selects_what_its_modules_select(tmp_path: Path):
    root = tmp_path / "rulespec-us"
    atomic, federal, composition = _repository(root)
    sibling = "us-ca/statutes/sibling.yaml"
    _module(root, sibling)
    waivers = [atomic, federal, composition, sibling]
    signed = _signed_change(root, "us-az/policies/des/block-7.yaml")

    alone = _select(waivers, root=root, changed_paths=signed)
    train = _select(
        waivers,
        root=root,
        changed_paths=signed
        | {_file(root, "oracle-coverage-pending.yaml", "pending: []\n")},
    )

    assert alone.scope == train.scope == "incremental"
    # No ProgramSpec scope reaches the new module, so the composition is not
    # selected (tests/test_validation_waiver_scope_composition_closure.py).
    assert set(alone.paths) == set(train.paths) == {atomic}


def test_an_unknown_file_beside_an_unread_one_forces_the_full_audit(tmp_path: Path):
    root = tmp_path / "rulespec-us"
    waivers = list(_repository(root))
    changed = {
        _file(root, "oracle-coverage-pending.yaml", "pending: []\n"),
        _file(root, "new-ledger.yaml", "a: 1\n"),
    }

    selection = _select(waivers, root=root, changed_paths=changed)

    assert selection.scope == "full"
    assert selection.fallback_reason == (
        "unclassified or shared validation input changed: new-ledger.yaml"
    )
    assert set(selection.paths) == set(waivers)


def test_a_deleted_unread_path_forces_the_full_audit(tmp_path: Path):
    root = tmp_path / "rulespec-us"
    waivers = list(_repository(root))

    selection = _select(waivers, root=root, changed_paths={"tests/test_removed.py"})

    assert selection.scope == "full"
    assert "could not establish changed path identity" in selection.fallback_reason


@pytest.mark.parametrize("alias", ["symlink", "hard link"])
def test_an_aliased_unread_path_forces_the_full_audit(tmp_path: Path, alias: str):
    root = tmp_path / "rulespec-us"
    atomic, _federal, _composition_path = _repository(root)
    target = root / atomic
    link = root / "tests" / "alias.py"
    link.parent.mkdir(parents=True)
    if alias == "symlink":
        link.symlink_to(target)
    else:
        os.link(target, link)

    selection = _select([atomic], root=root, changed_paths={"tests/alias.py"})

    assert selection.scope == "full"


def test_an_unread_path_inside_an_execution_input_forces_the_full_audit(
    tmp_path: Path,
):
    root = tmp_path / "rulespec-us"
    atomic, _federal, _composition_path = _repository(root)
    changed = _file(root, "tests/engine/bin")

    selection = _select(
        [atomic],
        root=root,
        changed_paths={changed},
        shared_execution_inputs=(root / "tests" / "engine",),
    )

    assert selection.scope == "full"
    assert selection.fallback_reason == f"configured execution input changed: {changed}"


def test_an_unread_path_that_a_read_set_holds_selects_that_waiver(
    tmp_path: Path, monkeypatch
):
    """The class is a claim. A read set that names the path wins over it."""

    root = tmp_path / "rulespec-us"
    atomic, federal, _composition_path = _repository(root)
    changed = _file(root, "tests/data.py")
    original = scope._ReadSets.reachable_keys

    def reachable_keys(self, starts, content_root, wanted):
        keys = original(self, starts, content_root, wanted)
        if starts and starts[0] == root.resolve() / atomic:
            return keys | wanted
        return keys

    monkeypatch.setattr(scope._ReadSets, "reachable_keys", reachable_keys)

    selection = _select([atomic, federal], root=root, changed_paths={changed})

    assert selection.scope == "incremental"
    assert selection.paths == (atomic,)
    assert selection.reasons[atomic] == [f"validation reads changed path: {changed}"]


def test_audit_unread_paths_read_names_only_unread_classes():
    opened = {
        "us/statutes/a.yaml",
        "known-validation-gaps.yaml",
        ".axiom/toolchain.toml",
        "tests/fixtures/case.yaml",
        "oracle-coverage-pending.yaml",
        "README.md",
    }

    assert audit_unread_paths_read(opened) == [
        "oracle-coverage-pending.yaml",
        "tests/fixtures/case.yaml",
    ]
    assert (
        audit_unread_paths_read(opened - set(UNREAD) - {"tests/fixtures/case.yaml"})
        == []
    )


# --- the read trace -------------------------------------------------------


def test_trace_records_opens_under_the_root_only(tmp_path: Path):
    root = tmp_path / "rulespec-us"
    inside = root / _file(root, "tests/a.py")
    outside = tmp_path / "outside.txt"
    outside.write_text("x\n")

    assert not read_trace.active()
    inside.read_text()
    read_trace.start(root)
    assert read_trace.active()
    assert read_trace.drain() == frozenset()
    inside.read_text()
    outside.read_text()
    os.listdir(root / "tests")
    with os.scandir(root):
        pass
    # A listing reads names, not content, and is not recorded.
    assert read_trace.drain() == frozenset({"tests/a.py"})
    assert read_trace.drain() == frozenset()
    inside.read_text()
    assert read_trace.stop() == frozenset({"tests/a.py"})
    assert not read_trace.active()
    inside.read_text()
    assert read_trace.stop() == frozenset()


def test_trace_follows_a_link_to_the_real_path(tmp_path: Path):
    root = tmp_path / "rulespec-us"
    _file(root, "tests/a.py")
    alias = tmp_path / "alias"
    alias.symlink_to(root)

    read_trace.start(alias)
    (alias / "tests" / "a.py").read_text()

    assert read_trace.stop() == frozenset({"tests/a.py"})


def test_merge_is_ignored_without_an_active_trace(tmp_path: Path):
    read_trace.merge({"tests/a.py"})
    assert read_trace.stop() == frozenset()
    read_trace.start(tmp_path)
    read_trace.merge({"tests/a.py"})
    assert read_trace.stop() == frozenset({"tests/a.py"})


def _worker_reads(path: str) -> frozenset[str]:
    Path(path).read_text()
    return read_trace.drain()


def test_pool_arguments_make_workers_record(tmp_path: Path):
    root = tmp_path / "rulespec-us"
    target = root / _file(root, "tests/a.py")

    assert read_trace.pool_arguments() == {}
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=1, **read_trace.pool_arguments()
    ) as pool:
        assert pool.submit(_worker_reads, str(target)).result() == frozenset()
    read_trace.start(root)
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=1, **read_trace.pool_arguments()
    ) as pool:
        assert pool.submit(_worker_reads, str(target)).result() == frozenset(
            {"tests/a.py"}
        )


def test_worker_task_returns_what_it_opened(tmp_path: Path):
    root = tmp_path / "rulespec-us"
    target = root / _file(root, "tests/a.py")

    def chunk(*_args):
        target.read_text()
        return [{"path": "us/statutes/a.yaml"}]

    def failing(*_args):
        target.read_text()
        raise ValueError("boom")

    with patch.object(cli, "_fingerprint_waiver_chunk", side_effect=chunk):
        assert cli._fingerprint_waiver_task().opened == frozenset()
        read_trace.start(root)
        task = cli._fingerprint_waiver_task()
    assert task.opened == frozenset({"tests/a.py"})
    assert task.rows == [{"path": "us/statutes/a.yaml"}]
    with patch.object(cli, "_fingerprint_waiver_chunk", side_effect=failing):
        failed = cli._fingerprint_waiver_task()
    assert isinstance(failed.error, ValueError)
    assert failed.opened == frozenset({"tests/a.py"})


class _RecordingPool:
    """In-process stand-in for ProcessPoolExecutor that keeps its arguments."""

    created: list[dict] = []
    opened_by_path: dict[str, frozenset[str]] = {}

    def __init__(self, **kwargs):
        type(self).created.append(kwargs)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def submit(self, fn, chunk, *args):
        future: concurrent.futures.Future = concurrent.futures.Future()
        future.set_result(
            cli._WaiverAuditTaskResult(
                [{"path": chunk[0], "passed": False, "fingerprint": "fp"}],
                "",
                opened=type(self).opened_by_path.get(chunk[0], frozenset()),
            )
        )
        return future


def _run_pool(monkeypatch):
    from tests.test_validation_waiver_audit_parallel import _release_stub

    _RecordingPool.created = []
    _RecordingPool.opened_by_path = {
        "us/a.yaml": frozenset({"us/a.yaml"}),
        "us/b.yaml": frozenset({"us/b.yaml", "tests/b.py"}),
    }
    monkeypatch.setenv(cli._WAIVER_AUDIT_WORKERS_ENV, "2")
    with (
        patch.object(
            cli, "load_rulespec_local_corpus_release", return_value=_release_stub()
        ),
        patch.object(cli.concurrent.futures, "ProcessPoolExecutor", _RecordingPool),
    ):
        return cli._fingerprint_validation_waiver_modules_parallel(
            [Path("us/a.yaml"), Path("us/b.yaml")],
            root=Path("/repo"),
            corpus_path=Path("/corpus"),
            axiom_rules_path=Path("/engine"),
        )


def test_parallel_audit_collects_what_its_workers_opened(tmp_path, monkeypatch):
    read_trace.start(tmp_path)

    rows = _run_pool(monkeypatch)

    assert [row["path"] for row in rows] == ["us/a.yaml", "us/b.yaml"]
    assert _RecordingPool.created == [
        {
            "max_workers": 2,
            "initializer": read_trace.start,
            "initargs": (os.path.realpath(tmp_path),),
        }
    ]
    assert read_trace.stop() == frozenset({"us/a.yaml", "us/b.yaml", "tests/b.py"})


def test_parallel_audit_without_a_trace_creates_the_pool_as_before(monkeypatch):
    _run_pool(monkeypatch)

    assert _RecordingPool.created == [{"max_workers": 2}]
    assert read_trace.stop() == frozenset()


# --- the shadow record ----------------------------------------------------


def _agree_record():
    report = {
        "success": True,
        "scope": "full",
        "results": [{"path": "us/statutes/a.yaml", "success": True}],
        "errors": [],
    }
    return compare_incremental_shadow(
        full_report=report, selection={"scope": "incremental", "paths": []}
    )


def test_a_clean_trace_keeps_the_verdict():
    record = apply_read_trace(
        _agree_record(), {"us/statutes/a.yaml", "known-validation-gaps.yaml"}
    )

    assert record["verdict"] == "agree"
    assert record["unsafe"] is False
    assert record["errors"] == []
    assert record["read_trace"] == {"paths": 2, "unread_paths_read": []}


def test_an_unread_path_in_the_trace_makes_the_record_unsafe():
    before = _agree_record()
    record = apply_read_trace(
        before, {"us/statutes/a.yaml", "tests/b.py", "oracle-coverage-pending.yaml"}
    )

    assert before["verdict"] == "agree" and before["errors"] == []
    assert record["verdict"] == "inconclusive"
    assert record["unsafe"] is True
    assert record["read_trace"] == {
        "paths": 3,
        "unread_paths_read": ["oracle-coverage-pending.yaml", "tests/b.py"],
    }
    assert record["errors"] == [
        "the audit read 2 path(s) that the incremental scope classifies as "
        "never read, first: oracle-coverage-pending.yaml"
    ]
    assert "never read" in shadow_summary_line(record)


def _run_traced_audit(
    repo, capsys, tmp_path, *, reads=(), shadow=True, fail=False, selector_reads=()
):
    """Run the audit command with a fingerprint stand-in that opens ``reads``."""

    changed = _file(repo.root, "tests/test_changed.py")
    repo.changed_file.write_text(f"{changed}\n")
    args = _audit_args(
        repo.root, repo.base_file, repo.changed_file, repo.root / "corpus"
    )
    record_path = tmp_path / "shadow" / "record.json"
    record_path.parent.mkdir(exist_ok=True)
    if shadow:
        args.incremental_shadow_report = record_path
    seen: dict[str, object] = {}

    def fingerprint(paths, **kwargs):
        seen["active"] = read_trace.active()
        seen["pool"] = read_trace.pool_arguments()
        for path in paths:
            (repo.root / path).read_text()
        for relative in reads:
            (repo.root / relative).read_text()
        if fail:
            raise RuntimeError("worker failed")
        return [
            {
                "path": path.as_posix(),
                "passed": False,
                "fingerprint": repo.waivers.entries[path.as_posix()].active.fingerprint,
                "outcome": {},
            }
            for path in paths
        ]

    def select(paths, **kwargs):
        seen["active_in_selection"] = read_trace.active()
        for relative in selector_reads:
            (repo.root / relative).read_text()
        return _selector(set())(paths, **kwargs)

    with (
        patch.object(
            cli._validation_waivers,
            "load_validation_waivers",
            side_effect=[repo.waivers, repo.waivers],
        ),
        patch.object(
            cli._validation_waivers,
            "protected_base_transition_issues",
            return_value=(),
        ),
        patch.object(
            cli,
            "_fingerprint_validation_waiver_modules_parallel",
            side_effect=fingerprint,
        ),
        patch.object(cli, "select_validation_waiver_scope", side_effect=select),
    ):
        if fail:
            with pytest.raises(RuntimeError, match="worker failed"):
                cli._cmd_validation_waivers_audit(args)
            code = None
        else:
            code = cli._cmd_validation_waivers_audit(args)
    output = capsys.readouterr()
    record = json.loads(record_path.read_text()) if record_path.exists() else None
    return code, output.out, record, seen


def test_audit_with_the_shadow_traces_and_reports_a_clean_read(
    audit_repo,  # noqa: F811
    capsys,
    tmp_path,
):
    code, _out, record, seen = _run_traced_audit(audit_repo, capsys, tmp_path)

    assert code == 0
    assert seen["active"] is True
    assert seen["pool"] == {
        "initializer": read_trace.start,
        "initargs": (os.path.realpath(audit_repo.root),),
    }
    assert record["verdict"] == "agree"
    assert record["unsafe"] is False
    assert record["read_trace"] == {
        "paths": len(audit_repo.paths),
        "unread_paths_read": [],
    }
    assert not read_trace.active()


def test_audit_that_reads_an_unread_path_writes_an_unsafe_record(
    audit_repo,  # noqa: F811
    capsys,
    tmp_path,
):
    _file(audit_repo.root, "oracle-coverage-pending.yaml", "pending: []\n")
    plain_code, plain_out, _none, _seen = _run_traced_audit(
        audit_repo, capsys, tmp_path, shadow=False
    )
    code, out, record, _seen = _run_traced_audit(
        audit_repo, capsys, tmp_path, reads=("oracle-coverage-pending.yaml",)
    )

    # Report only: the audit's report and exit code are those of a run with no
    # shadow and no such read.
    assert (code, out) == (plain_code, plain_out)
    assert record["verdict"] == "inconclusive"
    assert record["unsafe"] is True
    assert record["read_trace"]["unread_paths_read"] == ["oracle-coverage-pending.yaml"]
    assert "never read" in record["errors"][-1]


def test_audit_without_the_shadow_never_traces(
    audit_repo,  # noqa: F811
    capsys,
    tmp_path,
):
    code, _out, record, seen = _run_traced_audit(
        audit_repo, capsys, tmp_path, shadow=False
    )

    assert code == 0
    assert record is None
    assert seen == {"active": False, "pool": {}}


def test_a_failed_audit_leaves_no_trace_active(
    audit_repo,  # noqa: F811
    capsys,
    tmp_path,
):
    _code, _out, _record, seen = _run_traced_audit(
        audit_repo, capsys, tmp_path, fail=True
    )

    assert seen["active"] is True
    assert not read_trace.active()
    assert read_trace.stop() == frozenset()


def test_the_shadow_selector_is_not_part_of_the_trace(
    audit_repo,  # noqa: F811
    capsys,
    tmp_path,
    monkeypatch,
):
    """The trace covers the audit's execution, not the report-only selector."""

    # In this process, so that the test sees what the selector observed.
    monkeypatch.delattr(cli.os, "fork")

    _file(audit_repo.root, "tests/selector_reads.py")
    code, _out, record, seen = _run_traced_audit(
        audit_repo, capsys, tmp_path, selector_reads=("tests/selector_reads.py",)
    )

    assert code == 0
    assert seen["active"] is True
    assert seen["active_in_selection"] is False
    assert record["verdict"] == "agree"
    assert record["read_trace"]["unread_paths_read"] == []


# An unread path narrows the audit only when the base revision proves that the
# path existed. The read trace does not see an existence test, and an added
# path changes the answer of one.


def test_unread_change_without_a_base_revision_forces_the_full_audit(tmp_path: Path):
    root = tmp_path / "rulespec-us"
    atomic, federal, composition = _repository(root)
    changed = {_file(root, "oracle-coverage-pending.yaml", "pending: []\n")}

    selection = select_validation_waiver_scope(
        [atomic, federal, composition], root=root, changed_paths=changed
    )

    assert selection.scope == "full"
    assert selection.paths == tuple(sorted([atomic, federal, composition]))
    assert selection.fallback_reason == (
        "path of a class that no audit reads changed, and the base revision "
        "was not given: oracle-coverage-pending.yaml"
    )


@pytest.mark.parametrize("path", UNREAD)
def test_an_added_unread_path_forces_the_full_audit(tmp_path: Path, path: str):
    root = tmp_path / "rulespec-us"
    atomic, federal, composition = _repository(root)
    changed = {_file(root, path)}
    asked: list[str] = []

    def absent(relative: str) -> bytes | None:
        asked.append(relative)
        return None

    selection = select_validation_waiver_scope(
        [atomic, federal, composition],
        root=root,
        changed_paths=changed,
        base_content=absent,
    )

    assert asked == [path]
    assert selection.scope == "full"
    assert selection.fallback_reason == (
        f"path of a class that no audit reads was added: {path}"
    )


def test_one_added_unread_path_among_earlier_ones_forces_the_full_audit(
    tmp_path: Path,
):
    root = tmp_path / "rulespec-us"
    atomic, federal, composition = _repository(root)
    earlier = _file(root, "tests/earlier.py")
    added = _file(root, "tests/new.py")

    selection = select_validation_waiver_scope(
        [atomic],
        root=root,
        changed_paths={earlier, added},
        base_content=lambda path: b"x\n" if path == earlier else None,
    )
    only_earlier = select_validation_waiver_scope(
        [atomic],
        root=root,
        changed_paths={earlier},
        base_content=lambda path: b"x\n" if path == earlier else None,
    )

    assert selection.scope == "full"
    assert only_earlier.scope == "incremental"
    assert only_earlier.paths == ()


def test_a_base_reader_that_refuses_a_path_forces_the_full_audit(tmp_path: Path):
    root = tmp_path / "rulespec-us"
    atomic, _federal, _composition_path = _repository(root)
    changed = {_file(root, "tests/a.py")}

    def refuse(relative: str) -> bytes | None:
        raise ValueError(f"protected base path is not a regular file: {relative}")

    selection = select_validation_waiver_scope(
        [atomic], root=root, changed_paths=changed, base_content=refuse
    )

    assert selection.scope == "full"
    assert selection.fallback_reason == (
        "protected base path is not a regular file: tests/a.py"
    )


def test_the_base_is_not_asked_about_a_companion_or_a_document(tmp_path: Path):
    root = tmp_path / "rulespec-us"
    atomic, _federal, _composition_path = _repository(root)
    _file(root, "README.md")
    _file(root, atomic.removesuffix(".yaml") + ".test.yaml", "cases: []\n")

    def never(relative: str) -> bytes | None:
        raise AssertionError(relative)

    selection = select_validation_waiver_scope(
        [atomic],
        root=root,
        changed_paths={atomic.removesuffix(".yaml") + ".test.yaml", "README.md"},
        base_content=never,
    )

    assert selection.scope == "incremental"
    assert selection.paths == (atomic,)


LEDGER = b"validate_failures: {}\n"


def _base_tree(tmp_path: Path) -> Path:
    tree = tmp_path / "base-tree"
    _file(tree, "known-validation-gaps.yaml", LEDGER.decode())
    _file(tree, "tests/a.py", "earlier\n")
    _file(tree, "LICENSE", "text\n")
    return tree


def test_base_tree_reader_returns_bytes_and_none_for_an_absent_path(tmp_path: Path):
    read = scope.protected_base_tree_reader(_base_tree(tmp_path), ledger=LEDGER)

    assert read("tests/a.py") == b"earlier\n"
    assert read("tests/absent.py") is None
    assert read("absent/tree/file.py") is None
    # A file at the base where the head has a directory: no such path.
    assert read("LICENSE/inside.py") is None


def test_base_tree_reader_refuses_a_tree_of_another_revision(tmp_path: Path):
    tree = _base_tree(tmp_path)

    with pytest.raises(ValueError, match="does not hold the protected base ledger"):
        scope.protected_base_tree_reader(tree, ledger=b"validate_failures: {x: 1}\n")
    (tree / "known-validation-gaps.yaml").unlink()
    with pytest.raises(ValueError, match="does not hold the protected base ledger"):
        scope.protected_base_tree_reader(tree, ledger=LEDGER)


def test_base_tree_reader_refuses_links_and_other_file_types(tmp_path: Path):
    tree = _base_tree(tmp_path)
    (tree / "tests" / "link.py").symlink_to(tree / "tests" / "a.py")
    (tree / "bulk").symlink_to(tree / "tests")
    (tree / "tests" / "directory.py").mkdir()
    read = scope.protected_base_tree_reader(tree, ledger=LEDGER)

    for path in ("tests/link.py", "bulk/a.py", "tests/directory.py"):
        with pytest.raises(ValueError, match="not a regular file"):
            read(path)
    for path in ("", "/etc/passwd", "tests/../LICENSE", "./LICENSE"):
        with pytest.raises(ValueError, match="not canonical"):
            read(path)


def test_base_tree_reader_refuses_a_missing_or_linked_tree(tmp_path: Path):
    tree = _base_tree(tmp_path)
    link = tmp_path / "linked-tree"
    link.symlink_to(tree)

    for candidate in (tmp_path / "missing", link, tree / "LICENSE"):
        with pytest.raises(ValueError, match="not a directory"):
            scope.protected_base_tree_reader(candidate, ledger=LEDGER)


def _incremental_audit(repo, capsys, tmp_path, *, tree, tree_id="computed"):
    changed = _file(repo.root, "tests/test_changed.py")
    repo.changed_file.write_text(f"{changed}\n")
    args = _audit_args(
        repo.root, repo.base_file, repo.changed_file, repo.root / "corpus"
    )
    args.scope = "incremental"
    if tree is not None:
        args.protected_base_tree = tree
        args.protected_base_tree_id = (
            scope.git_tree_id(tree) if tree_id == "computed" else tree_id
        )
    executed: list[str] = []

    def fingerprint(paths, **kwargs):
        executed.extend(path.as_posix() for path in paths)
        return [
            {
                "path": path.as_posix(),
                "passed": False,
                "fingerprint": repo.waivers.entries[path.as_posix()].active.fingerprint,
                "outcome": {},
            }
            for path in paths
        ]

    with (
        patch.object(
            cli._validation_waivers,
            "load_validation_waivers",
            side_effect=[repo.waivers, repo.waivers],
        ),
        patch.object(
            cli._validation_waivers,
            "protected_base_transition_issues",
            return_value=(),
        ),
        patch.object(
            cli,
            "_fingerprint_validation_waiver_modules_parallel",
            side_effect=fingerprint,
        ),
    ):
        code = cli._cmd_validation_waivers_audit(args)
    return code, json.loads(capsys.readouterr().out), executed


def test_audit_command_narrows_an_unread_change_only_with_the_base_tree(
    audit_repo,  # noqa: F811
    capsys,
    tmp_path,
):
    tree = tmp_path / "base-tree"
    _file(tree, "known-validation-gaps.yaml", audit_repo.base_file.read_text())
    _file(tree, "tests/test_changed.py", "earlier\n")

    code, report, executed = _incremental_audit(audit_repo, capsys, tmp_path, tree=tree)
    assert code == 0
    assert report["scope"] == "incremental"
    assert executed == []

    code, report, executed = _incremental_audit(audit_repo, capsys, tmp_path, tree=None)
    assert code == 0
    assert report["scope"] == "full"
    assert executed == list(audit_repo.paths)

    (tree / "tests" / "test_changed.py").unlink()
    code, report, executed = _incremental_audit(audit_repo, capsys, tmp_path, tree=tree)
    assert code == 0
    assert report["scope"] == "full"
    assert "was added: tests/test_changed.py" in report["fallback_reason"]
    assert executed == list(audit_repo.paths)


def test_audit_command_refuses_a_base_tree_of_another_revision(
    audit_repo,  # noqa: F811
    capsys,
    tmp_path,
):
    tree = tmp_path / "base-tree"
    _file(tree, "known-validation-gaps.yaml", "validate_failures: {other: 1}\n")

    with pytest.raises(ValueError, match="does not hold the protected base ledger"):
        _incremental_audit(audit_repo, capsys, tmp_path, tree=tree)


@pytest.mark.parametrize("tree_id", [None, "", "abc", "g" * 40, "A" * 40, "0" * 64])
def test_audit_command_refuses_a_base_tree_without_an_exact_tree_id(
    audit_repo,  # noqa: F811
    capsys,
    tmp_path,
    tree_id,
):
    tree = tmp_path / "base-tree"
    _file(tree, "known-validation-gaps.yaml", audit_repo.base_file.read_text())
    _file(tree, "tests/test_changed.py", "earlier\n")

    with pytest.raises(ValueError, match="needs --protected-base-tree-id"):
        _incremental_audit(audit_repo, capsys, tmp_path, tree=tree, tree_id=tree_id)


def test_audit_command_refuses_a_base_tree_with_another_tree_id(
    audit_repo,  # noqa: F811
    capsys,
    tmp_path,
):
    tree = tmp_path / "base-tree"
    _file(tree, "known-validation-gaps.yaml", audit_repo.base_file.read_text())
    _file(tree, "tests/test_changed.py", "earlier\n")
    tree_id = scope.git_tree_id(tree)
    # The ledger is still the protected base ledger; another file differs.
    _file(tree, "tests/test_changed.py", "another revision\n")

    with pytest.raises(ValueError, match="does not have the Git tree id"):
        _incremental_audit(audit_repo, capsys, tmp_path, tree=tree, tree_id=tree_id)


# Known-bad: the head checkout given as its own base. Its ledger is the base
# ledger, and every added path "existed at the base".
def test_audit_command_refuses_the_audited_checkout_as_the_base_tree(
    audit_repo,  # noqa: F811
    capsys,
    tmp_path,
):
    with pytest.raises(ValueError, match="not separate from the audited checkout"):
        _incremental_audit(audit_repo, capsys, tmp_path, tree=audit_repo.root)


def test_base_tree_reader_refuses_a_tree_that_is_not_separate_from_the_root(
    tmp_path: Path,
):
    root = tmp_path / "work" / "rulespec-us"
    for tree in (root, root / "nested" / "base", tmp_path / "work"):
        _file(tree, "known-validation-gaps.yaml", LEDGER.decode())
        with pytest.raises(ValueError, match="not separate from the audited"):
            scope.protected_base_tree_reader(tree, ledger=LEDGER, root=root)
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path / "work")
    with pytest.raises(ValueError, match="not separate from the audited"):
        scope.protected_base_tree_reader(
            alias / "rulespec-us" / "nested" / "base", ledger=LEDGER, root=root
        )
    separate = _base_tree(tmp_path)
    assert scope.protected_base_tree_reader(separate, ledger=LEDGER, root=root)


def test_git_tree_id_is_the_id_git_gives_the_same_files(tmp_path: Path):
    tree = tmp_path / "tree"
    _file(tree, "known-validation-gaps.yaml", LEDGER.decode())
    _file(tree, "a/b.txt", "one\n")
    # Git sorts a directory as if its name ended in a slash.
    _file(tree, "a.b/c", "two\n")
    _file(tree, "a-b", "three\n")
    _file(tree, "bin/run.sh", "#!/bin/sh\n")
    (tree / "bin" / "run.sh").chmod(0o755)
    (tree / "link").symlink_to("a/b.txt")
    (tree / "empty").mkdir()
    git = ["git", "-C", str(tree), "-c", "core.autocrlf=false"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "-A"], check=True)
    expected = subprocess.run(
        [*git, "write-tree"], check=True, capture_output=True, text=True
    ).stdout.strip()
    shutil.rmtree(tree / ".git")

    assert scope.git_tree_id(tree) == expected
    assert scope.protected_base_tree_reader(tree, ledger=LEDGER, tree_id=expected)
    (tree / "bin" / "run.sh").chmod(0o644)
    assert scope.git_tree_id(tree) != expected
    with pytest.raises(ValueError, match="does not have the Git tree id"):
        scope.protected_base_tree_reader(tree, ledger=LEDGER, tree_id=expected)
    assert scope.git_tree_id(tmp_path / "tree" / "empty") == (
        "4b825dc642cb6eb9a060e54bf8d69288fbee4904"
    )


def test_base_tree_reader_needs_the_exact_spelling_of_a_path(tmp_path, monkeypatch):
    read = scope.protected_base_tree_reader(_base_tree(tmp_path), ledger=LEDGER)
    real_lstat = os.lstat

    def folding_lstat(path, *args, **kwargs):
        # A filesystem that folds case: another spelling finds the file.
        path = Path(path)
        for name in os.listdir(path.parent) if path.parent.is_dir() else ():
            if name.lower() == path.name.lower():
                return real_lstat(path.parent / name, *args, **kwargs)
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr(scope.os, "lstat", folding_lstat)
    monkeypatch.setattr(Path, "read_bytes", lambda self: b"folded")

    assert read("LICENSE") == b"folded"
    assert read("license") is None
    assert read("Tests/a.py") is None
    assert read("tests/A.py") is None


# A directory whose name ends as a YAML file: the composer and the validator
# list it as a file and fail to read it, for every program and module.
@pytest.mark.parametrize(
    "changed",
    [
        "us-ny/statutes/dir.yaml/m.yaml",
        "us-ny/statutes/dir.yml/m.test.yaml",
        "docs/dir.yaml/readme.md",
        "docs/DIR.YAML/deep/readme.md",
        "tests/.yml/a.py",
    ],
)
def test_a_path_below_a_directory_named_as_a_yaml_file_forces_the_full_audit(
    tmp_path: Path, changed: str
):
    root = tmp_path / "rulespec-us"
    atomic, _federal, _composition_path = _repository(root)
    _file(root, changed, "format: rulespec/v1\nrules: []\n")

    selection = _select([atomic], root=root, changed_paths={changed})

    assert selection.scope == "full"
    assert selection.fallback_reason == (
        f"changed path is below a directory named as a YAML file: {changed}"
    )


def test_an_unread_yaml_suffix_in_another_case_is_a_composer_file(
    tmp_path: Path,
):
    root = tmp_path / "rulespec-us"
    atomic, _federal, composition = _repository(root)
    changed = {_file(root, "tests/fixtures/CASE.YAML", "a: 1\n")}

    selection = _select(
        [atomic, composition],
        root=root,
        changed_paths=changed,
        base_content=lambda path: b"- a\n",
    )

    assert selection.scope == "incremental"
    assert selection.paths == (composition,)


def test_a_real_checkout_has_the_tree_id_of_its_commit(tmp_path: Path):
    # Known-bad: the id counted `.git`, so a checkout never had the id of
    # `HEAD^{tree}` and the base tree of a workflow checkout was refused.
    tree = tmp_path / "tree"
    _file(tree, "known-validation-gaps.yaml", LEDGER.decode())
    _file(tree, "tests/a.py", "x = 1\n")
    git = [
        "git", "-C", str(tree), "-c", "core.autocrlf=false",
        "-c", "user.email=t@example.com", "-c", "user.name=T",
    ]  # fmt: skip
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "base"], check=True)
    expected = subprocess.run(
        [*git, "rev-parse", "HEAD^{tree}"], check=True, capture_output=True, text=True
    ).stdout.strip()

    assert (tree / ".git").is_dir()
    assert scope.git_tree_id(tree) == expected
    assert scope.protected_base_tree_reader(tree, ledger=LEDGER, tree_id=expected)
    # Only the entry at the top is Git's own. A `.git` below is content.
    _file(tree, "tests/.git", "not a repository\n")
    assert scope.git_tree_id(tree) != expected
