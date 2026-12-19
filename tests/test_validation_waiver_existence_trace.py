"""An added path selects a waiver only by what that waiver's validation looked for.

The incremental scope used to select every waiver of an added module's search
roots, because validation tests whether paths exist that a waived module's
text names (cross-reference placeholders, same-section subsection imports),
and those tests open nothing. On a train that adds a federal module that
selected every waiver. A full audit with a per-waiver trace now records, for
each waiver, the absent paths whose existence its validation tested
(``probed``), the files it opened and the directories it listed. An added path
selects a waiver when it is one of them, creates a probed directory, or
changes a listed directory; the place and rule-name rules still select too.

Known-bad cases, each of which must select or force the full audit:

- the #3899 shape: ``us/statutes/7/2024/e.yaml`` is added, and a waived
  module tests ``statutes/7/2024`` through the validator's own
  ``_rulespec_import_target_exists``;
- a nested addition that creates a probed directory two levels up;
- an existence test that the hooks do not cover (``os.access``);
- a trace from another verifier commit.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from axiom_encode import cli
from axiom_encode import validation_waiver_read_trace as read_trace
from axiom_encode.harness import validator_pipeline
from axiom_encode.validation_waiver_existence_trace import (
    EXISTENCE_TRACE_SCHEMA,
    build_existence_trace,
)
from axiom_encode.validation_waiver_scope import select_validation_waiver_scope
from tests import test_validation_waiver_read_set_live_trace as live
from tests.test_validation_waiver_incremental_cli import _run_audit
from tests.test_validation_waiver_incremental_cli import (
    audit_repo as _incremental_audit_repo,
)
from tests.test_validation_waiver_scope_rule_lookup import _rules, _write

audit_repo = _incremental_audit_repo

COMMIT = "a" * 40
OTHER_COMMIT = "b" * 40
TREE = "c" * 40

# The waived module whose validation tests statute paths that its text names.
PROBING = "us/statutes/7/2015/a.yaml"
# A waived module in another title that tests nothing.
QUIET = "us/statutes/26/32/a.yaml"
# A waived module beside which a module is added (the place rules select it).
NEIGHBOUR = "us/statutes/7/2020/b.yaml"
WAIVERS = [PROBING, QUIET, NEIGHBOUR]
# The #3899 shape: the first module of a statute section that did not exist.
NEW_3899 = "us/statutes/7/2024/e.yaml"


def _repository(root: Path) -> None:
    _write(root, PROBING, _rules(("snap_probe_rule", "0.1")))
    _write(root, QUIET, _rules(("earned_income_rate", "0.34")))
    _write(root, NEIGHBOUR, _rules(("neighbour_rule", "0.2")))


@pytest.fixture
def root(tmp_path: Path) -> Path:
    root = (tmp_path / "rulespec-us").resolve()
    _repository(root)
    return root


def _base(*added: str):
    """The base revision: every changed path existed, except ``added``."""

    def content(path: str) -> bytes | None:
        return None if path in added else b"format: rulespec/v1\nrules: []\n"

    return content


def _traced(root: Path, steps: dict[str, object]) -> dict[str, dict]:
    """Run each waiver's steps under the real trace; return its segments."""

    segments: dict[str, dict] = {}
    read_trace.start(root, probes=True)
    try:
        read_trace.drain_segment()
        for path, step in steps.items():
            step()  # type: ignore[operator]
            segments[path] = read_trace.drain_segment(read_trace.drain())
    finally:
        read_trace.stop()
    return segments


def _import_target_probe(root: Path, import_base: str):
    """The validator's own cross-reference placeholder existence test."""

    pipeline = object.__new__(validator_pipeline.ValidatorPipeline)
    pipeline.policy_repo_path = root / "us"

    def step() -> None:
        assert not pipeline._rulespec_import_target_exists(import_base)

    return step


def _nothing() -> None:
    return None


def _trace(segments: dict[str, dict], *, shared=None, commit=COMMIT, tree=TREE):
    return build_existence_trace(
        verifier_commit=commit,
        tree_id=tree,
        checkout="rulespec-us",
        shared=shared or {},
        waivers=segments,
    )


def _select(root: Path, added: tuple[str, ...], trace, **kwargs):
    return select_validation_waiver_scope(
        WAIVERS,
        root=root,
        changed_paths=set(added),
        base_content=_base(*added),
        existence_trace=trace,
        verifier_commit=kwargs.pop("verifier_commit", COMMIT),
        base_tree_id=kwargs.pop("base_tree_id", TREE),
        **kwargs,
    )


def _probing_trace(root: Path, import_base: str) -> dict:
    return _trace(
        _traced(
            root,
            {
                PROBING: _import_target_probe(root, import_base),
                QUIET: _nothing,
                NEIGHBOUR: _nothing,
            },
        )
    )


# The trace itself.


def test_the_real_placeholder_check_records_the_paths_it_tests(root: Path):
    segments = _traced(root, {PROBING: _import_target_probe(root, "7/2024")})

    # Both answers of the validator's test: the module file and the directory.
    assert segments[PROBING]["probed"] == [
        "us/statutes/7/2024",
        "us/statutes/7/2024.yaml",
    ]
    assert segments[PROBING]["unhooked"] == {}


def test_present_paths_and_paths_outside_the_root_are_not_probes(
    root: Path, tmp_path: Path
):
    def step() -> None:
        assert (root / PROBING).is_file()
        assert os.path.isdir(root / "us")
        assert not os.path.exists(tmp_path / "outside")
        assert not (root / PROBING).is_dir()  # present, as a file
        with pytest.raises(FileNotFoundError):
            os.stat(root / "us" / "absent.yaml")
        assert not os.path.isfile(root / "us-az" / "x.yaml")

    segments = _traced(root, {PROBING: step})

    assert segments[PROBING]["probed"] == ["us-az/x.yaml", "us/absent.yaml"]


# Known-bad: an existence test the hooks do not record.
def test_an_unhooked_existence_test_is_counted(root: Path):
    def step() -> None:
        assert not os.access(root / "us" / "statutes" / "7" / "2024", os.F_OK)
        with pytest.raises(FileNotFoundError):
            os.listdir(root / "us" / "statutes" / "7" / "2024")

    segments = _traced(root, {PROBING: step})

    assert segments[PROBING]["unhooked"] == {
        "os.access": 1,
        "os.listdir of an absent path": 1,
    }
    assert segments[PROBING]["probed"] == []


def find_sibling_rule_name_collision_issues(directory: Path) -> list[str]:
    """Stands in for the validator scan of the same name (a modeled listing)."""

    return sorted(os.listdir(directory))


def test_a_listing_inside_a_modeled_scan_is_kept_apart(root: Path):
    def step() -> None:
        find_sibling_rule_name_collision_issues(root / "us" / "statutes" / "7")
        os.listdir(root / "us" / "statutes" / "26")

    segments = _traced(root, {PROBING: step})

    assert segments[PROBING]["listed"] == ["us/statutes/26"]
    assert segments[PROBING]["listed_modeled"] == {"sibling": ["us/statutes/7"]}


def test_every_modeled_listing_names_a_validator_function():
    # A rename in the validator would silently turn a modeled scan into an
    # unmodeled listing (more selection, never less); keep the names exact.
    for name in read_trace.MODELED_LISTINGS:
        assert callable(
            getattr(validator_pipeline, name, None)
            or getattr(validator_pipeline.ValidatorPipeline, name, None)
        ), name


def test_a_probing_trace_audits_each_waiver_in_a_fresh_spawned_process(root: Path):
    read_trace.start(root, probes=True)
    try:
        arguments = read_trace.pool_arguments()
    finally:
        read_trace.stop()

    assert arguments["max_tasks_per_child"] == 1
    assert arguments["mp_context"].get_start_method() == "spawn"
    assert arguments["initargs"] == (os.path.realpath(root), True)


# The selection.


# Known-bad: the #3899 shape.
def test_an_added_module_creating_a_probed_directory_selects_the_waiver(root: Path):
    trace = _probing_trace(root, "7/2024")
    _write(root, NEW_3899, _rules(("unrelated_new_rule", "0.5")))

    selection = _select(root, (NEW_3899,), trace)

    assert selection.scope == "incremental"
    assert selection.paths == (PROBING,)
    assert selection.reasons[PROBING] == [
        "validation tested whether directory us/statutes/7/2024 exists, which "
        f"added path creates: {NEW_3899}"
    ]


def test_without_a_trace_an_added_module_still_selects_its_search_roots(root: Path):
    _write(root, NEW_3899, _rules(("unrelated_new_rule", "0.5")))

    selection = select_validation_waiver_scope(
        WAIVERS, root=root, changed_paths={NEW_3899}, base_content=_base(NEW_3899)
    )

    assert selection.paths == tuple(sorted(WAIVERS))


# Known-bad: a nested addition creates the probed directory two levels up.
def test_a_nested_addition_creating_a_probed_directory_selects_the_waiver(
    root: Path,
):
    trace = _probing_trace(root, "7/2024")
    nested = "us/statutes/7/2024/e/1.yaml"
    _write(root, nested, _rules(("unrelated_new_rule", "0.5")))

    selection = _select(root, (nested,), trace)

    assert selection.paths == (PROBING,)
    assert "directory us/statutes/7/2024 exists" in selection.reasons[PROBING][0]


def test_an_added_module_at_a_probed_path_selects_the_waiver(root: Path):
    trace = _probing_trace(root, "7/2015/z")
    added = "us/statutes/7/2015/z.yaml"
    _write(root, added, _rules(("unrelated_new_rule", "0.5")))

    selection = _select(root, (added,), trace)

    assert PROBING in selection.paths
    assert (
        f"validation tested whether added path exists: {added}"
        in selection.reasons[PROBING]
    )


def test_an_added_module_in_a_listed_directory_selects_the_waiver(root: Path):
    segments = _traced(
        root,
        {
            PROBING: lambda: os.listdir(root / "us" / "statutes" / "26"),
            QUIET: _nothing,
            NEIGHBOUR: _nothing,
        },
    )
    added = "us/statutes/26/99/a.yaml"
    _write(root, added, _rules(("unrelated_new_rule", "0.5")))

    selection = _select(root, (added,), _trace(segments))

    assert selection.paths == (PROBING,)
    assert selection.reasons[PROBING] == [
        "validation listed directory us/statutes/26, whose entries added path "
        f"changes: {added}"
    ]


# Positive: no waiver looked for the added module; only the place rules select.
def test_an_added_module_that_no_waiver_probed_selects_only_by_place(root: Path):
    trace = _probing_trace(root, "7/2024")
    added = "us/statutes/7/2020/c.yaml"  # a sibling of NEIGHBOUR
    _write(root, added, _rules(("unrelated_new_rule", "0.5")))

    selection = _select(root, (added,), trace)
    empty = _trace({path: {} for path in WAIVERS})
    place_only = _select(root, (added,), empty)

    assert selection.scope == place_only.scope == "incremental"
    assert selection.paths == place_only.paths == (NEIGHBOUR,)
    assert selection.reasons == place_only.reasons


def test_a_waiver_without_a_record_is_selected(root: Path):
    segments = _traced(root, {QUIET: _nothing, NEIGHBOUR: _nothing})
    _write(root, NEW_3899, _rules(("unrelated_new_rule", "0.5")))

    selection = _select(root, (NEW_3899,), _trace(segments))

    assert selection.paths == (PROBING,)
    assert "no record of this waiver" in selection.reasons[PROBING][0]


# Known-bad: an unhooked existence test forces the full audit.
def test_an_unhooked_existence_test_forces_the_full_audit(root: Path):
    segments = _traced(
        root,
        {
            PROBING: lambda: os.access(root / "us" / "statutes" / "7", os.F_OK),
            QUIET: _nothing,
            NEIGHBOUR: _nothing,
        },
    )
    _write(root, NEW_3899, _rules(("unrelated_new_rule", "0.5")))

    selection = _select(root, (NEW_3899,), _trace(segments))

    assert selection.scope == "full"
    assert "did not hook" in selection.fallback_reason


# Known-bad: a trace of another verifier commit forces the full audit.
def test_a_trace_from_another_verifier_commit_forces_the_full_audit(root: Path):
    trace = _probing_trace(root, "7/2024")
    added = "us/statutes/7/2020/c.yaml"
    _write(root, added, _rules(("unrelated_new_rule", "0.5")))

    selection = _select(root, (added,), trace, verifier_commit=OTHER_COMMIT)

    assert selection.scope == "full"
    assert "verifier commit" in selection.fallback_reason


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({"verifier_commit": None}, "verifier commit was not given"),
        ({"verifier_commit": "main"}, "verifier commit was not given"),
        ({"base_tree_id": "d" * 40}, "not of the protected base tree"),
        ({"base_tree_id": None}, "base tree id was not given"),
    ],
)
def test_a_trace_that_is_not_bound_to_this_run_forces_the_full_audit(
    root: Path, change, expected
):
    trace = _probing_trace(root, "7/2024")
    added = "us/statutes/7/2020/c.yaml"
    _write(root, added, _rules(("unrelated_new_rule", "0.5")))

    selection = _select(root, (added,), trace, **change)

    assert selection.scope == "full"
    assert expected in selection.fallback_reason


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda trace: trace.update(schema="other"),
        lambda trace: trace.update(checkout="rulespec-us-tn"),
        lambda trace: (
            trace.update(unhooked=0)
            or trace["waivers"][PROBING].update(unhooked={"os.access": 1})
        ),
        lambda trace: trace["waivers"][PROBING].update(probed=["../outside"]),
        lambda trace: trace["shared"].pop("listed"),
    ],
)
def test_a_malformed_trace_forces_the_full_audit(root: Path, corrupt):
    trace = _probing_trace(root, "7/2024")
    corrupt(trace)
    added = "us/statutes/7/2020/c.yaml"
    _write(root, added, _rules(("unrelated_new_rule", "0.5")))

    selection = _select(root, (added,), trace)

    assert selection.scope == "full"
    assert selection.fallback_reason.startswith("existence trace cannot decide")


def test_a_trace_without_the_base_tree_forces_the_full_audit(root: Path):
    trace = _probing_trace(root, "7/2024")
    added = "us/statutes/7/2020/c.yaml"
    _write(root, added, _rules(("unrelated_new_rule", "0.5")))

    selection = select_validation_waiver_scope(
        WAIVERS,
        root=root,
        changed_paths={added},
        existence_trace=trace,
        verifier_commit=COMMIT,
        base_tree_id=TREE,
    )

    assert selection.scope == "full"
    assert selection.fallback_reason == (
        "an existence trace needs the protected base tree"
    )


def test_an_added_path_in_the_shared_record_forces_the_full_audit(root: Path):
    shared = _traced(root, {"shared": _import_target_probe(root, "7/2024")})["shared"]
    segments = {path: {} for path in WAIVERS}
    _write(root, NEW_3899, _rules(("unrelated_new_rule", "0.5")))

    selection = _select(root, (NEW_3899,), _trace(segments, shared=shared))

    assert selection.scope == "full"
    assert selection.fallback_reason.startswith("shared by every waiver")


# The audit command writes the trace only on request, with a resolved commit.


def _write_trace_args(path: Path, commit: str | None = COMMIT) -> dict:
    return {"write_existence_trace": path, "verifier_commit": commit}


def test_the_full_audit_writes_one_record_per_waiver(audit_repo, capsys, tmp_path):
    output = tmp_path / "trace" / "existence.json"
    output.parent.mkdir()

    code, _report, executed = _run_audit(
        audit_repo, capsys, execution_inputs=_write_trace_args(output)
    )

    assert code == 0
    record = json.loads(output.read_text())
    assert record["schema"] == EXISTENCE_TRACE_SCHEMA
    assert record["verifier_commit"] == COMMIT
    assert record["checkout"] == "rulespec-us"
    assert len(record["tree_id"]) == 40
    assert record["unhooked"] == 0
    # The test double audits no waiver in a worker, so none has a record and
    # each would be selected for any added path.
    assert record["waivers"] == {}
    assert set(executed) == set(audit_repo.paths)


@pytest.mark.parametrize(
    ("inputs", "message"),
    [
        ({"verifier_commit": None}, "requires --verifier-commit"),
        ({"verifier_commit": "main"}, "requires --verifier-commit"),
        ({"scope": "incremental"}, "requires --scope full"),
    ],
)
def test_the_trace_needs_a_resolved_commit_and_a_full_audit(
    audit_repo, capsys, tmp_path, inputs, message
):
    arguments = _write_trace_args(tmp_path / "existence.json")
    arguments.update(inputs)

    with pytest.raises(ValueError, match=message):
        _run_audit(audit_repo, capsys, execution_inputs=arguments)


def test_the_trace_is_never_written_inside_the_checkout(audit_repo, capsys):
    arguments = _write_trace_args(audit_repo.root / "existence.json")

    with pytest.raises(ValueError, match="inside the checked repository"):
        _run_audit(audit_repo, capsys, execution_inputs=arguments)


class _RecordingExecutor:
    """Runs each task in-process and keeps the pool arguments it was given."""

    created: list[dict] = []

    def __init__(self, **kwargs):
        type(self).created.append(kwargs)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def submit(self, fn, *args):
        future = cli.concurrent.futures.Future()
        # A fresh process records only its own task.
        read_trace.drain()
        read_trace.drain_segment()
        future.set_result(fn(*args))
        return future


def test_a_probing_audit_keeps_one_record_per_waiver_even_on_one_worker(
    root: Path, monkeypatch
):
    def chunk(paths, root_text, *rest):
        (path,) = paths
        # The task's validation tests whether a path exists.
        os.path.exists(Path(root_text) / f"{path}.probe")
        return [{"path": path, "passed": True, "fingerprint": "f", "outcome": {}}]

    class Release:
        name = "release"
        content_sha256 = "0" * 64
        public_key = None

    Release.root = root
    monkeypatch.setenv(cli._WAIVER_AUDIT_WORKERS_ENV, "1")
    monkeypatch.setattr(cli, "_fingerprint_waiver_chunk", chunk)
    monkeypatch.setattr(
        cli, "load_rulespec_local_corpus_release", lambda *args: Release()
    )
    monkeypatch.setattr(
        cli.concurrent.futures, "ProcessPoolExecutor", _RecordingExecutor
    )
    _RecordingExecutor.created = []
    read_trace.start(root, probes=True)
    try:
        rows = cli._fingerprint_validation_waiver_modules_parallel(
            [Path(QUIET), Path(PROBING)],
            root=root,
            corpus_path=root,
            axiom_rules_path=root,
        )
        _shared, waivers = read_trace.waiver_segments()
    finally:
        read_trace.stop()

    assert [row["path"] for row in rows] == sorted([QUIET, PROBING])
    # One worker, yet not the serial path: each waiver in a fresh process.
    (arguments,) = _RecordingExecutor.created
    assert arguments["max_tasks_per_child"] == 1
    assert arguments["mp_context"].get_start_method() == "spawn"
    assert {path: record["probed"] for path, record in waivers.items()} == {
        PROBING: [f"{PROBING}.probe"],
        QUIET: [f"{QUIET}.probe"],
    }


# The real validator, with the real engine, on the live-trace repository.

traced_repository = live.traced_repository


@pytest.mark.parametrize("index", range(len(live._CASE.values)))
def test_real_validation_makes_no_unhooked_existence_test(
    traced_repository, index: int
):
    root, corpus, release, engine = traced_repository
    module = live._CASE.module_path(index)
    validator_pipeline._rulespec_executable_index_for_roots.cache_clear()
    read_trace.start(root, probes=True)
    try:
        read_trace.drain_segment()
        results = cli._fingerprint_validation_waiver_modules(
            [Path(module)],
            root=root,
            corpus_path=corpus,
            axiom_rules_path=engine,
            corpus_release=release,
        )
        segment = read_trace.drain_segment(read_trace.drain())
    finally:
        read_trace.stop()

    assert results[0]["path"] == module
    assert segment["unhooked"] == {}
    assert module in segment["opened"]
    # The placement index walk is a modeled listing, not a listed directory.
    assert "index" in segment["listed_modeled"]
    record = _trace({module: segment})
    assert record["unhooked"] == 0
