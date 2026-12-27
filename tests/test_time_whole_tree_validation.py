"""The whole-tree trial: inputs, a real candidate, the switch, the workflow.

No engine, no network: the stages of ``validate_replacement`` are fakes, called
through the real function, and a real candidate is a made-up module in a made-up
Git repository. No test runs the real validation.
"""

from __future__ import annotations

import json
import re
import shlex
import shutil
import subprocess
import sys
import threading
import types
from pathlib import Path

import pytest
import yaml

from axiom_encode import cli, replacement_check
from axiom_encode import reviewed_replacement_admission as admission
from axiom_encode import reviewed_replacement_universe as universe
from axiom_encode.reviewed_pr_admission import INDEX_PATH
from axiom_encode.reviewed_replacement_admission import EMPTY_TREE_SHA
from axiom_encode.reviewed_replacement_universe import Permission
from scripts import time_whole_tree_validation as trial
from tests.environment_assertions import raising

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "whole-tree-validation-timing.yml"
SHA = "a" * 40
RAN = {"file_error": None, "file_error_stage": None, "cases": {}}
COMPOSITION = "us/policies/demo.yaml"


class Clock:
    """A clock that a test moves."""

    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def saved(recorder) -> dict:
    return json.loads(recorder.path.read_text())


# --- Inputs ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "value", ["", "main", "a" * 39, "a" * 41, "A" * 40, SHA + "\n", "$(id)" + "a" * 35]
)
def test_a_malformed_commit_refuses(value):
    with pytest.raises(trial.TimingRefused):
        trial.commit(value)
    assert trial.main(["check-commit", value]) == 1


def test_a_full_commit_is_accepted():
    assert trial.main(["check-commit", SHA]) == 0


def _toolchain(root: Path, **pins: str) -> Path:
    (root / ".axiom").mkdir(parents=True)
    lines = "".join(f'{key} = "{value}"\n' for key, value in pins.items())
    (root / ".axiom" / "workflow-toolchain.toml").write_text(
        "[workflow_toolchain]\n" + lines
    )
    return root


def test_the_pins_come_from_the_rulespec_toolchain(tmp_path):
    pins = {key: str(n) * 40 for n, key in enumerate(trial.PINS.values(), 1)}
    assert trial.read_pins(_toolchain(tmp_path, **pins)) == {
        tool: pins[key] for tool, key in trial.PINS.items()
    }


@pytest.mark.parametrize("value", [None, "main", SHA + "\\nx=y"])
def test_a_missing_or_malformed_pin_refuses(tmp_path, value):
    pins = dict.fromkeys(trial.PINS.values(), SHA)
    if value is None:
        del pins["axiom_compose_ref"]
    else:
        pins["axiom_compose_ref"] = value
    with pytest.raises(trial.TimingRefused, match="axiom_compose_ref"):
        trial.read_pins(_toolchain(tmp_path, **pins))


def test_one_worker_refuses(tmp_path):
    args = trial._parser().parse_args(
        ["run", "--workers", "1", "--rulespec-commit", SHA]
        + ["--rulespec-checkout", str(tmp_path), "--program-engine", "x"]
        + ["--validation-engine-checkout", "x", "--composer", "x"]
        + ["--work", str(tmp_path / "w"), "--output", str(tmp_path / "o.json")]
    )
    with pytest.raises(trial.TimingRefused, match="2 workers"):
        trial.run(args)


# --- The stand-in candidate --------------------------------------------------------


@pytest.mark.parametrize("ending", ["\n", ""])
def test_the_stand_in_adds_one_comment_line_only(tmp_path, ending):
    # The measured module ends inside a block scalar, as this one does.
    before = "rules:\n  - name: a\n    formula: |-\n      b\n      and c" + ending
    path = tmp_path / trial.UNIT
    path.parent.mkdir(parents=True)
    path.write_text(before)
    trial.write_stand_in(tmp_path)
    after = path.read_bytes()
    assert after == before.rstrip("\n").encode() + b"\n" + trial.STAND_IN_LINE
    assert trial.STAND_IN_LINE.startswith(b"# ")
    assert trial.STAND_IN_LINE.count(b"\n") == 1
    assert yaml.safe_load(after) == yaml.safe_load(before)


def test_a_unit_that_is_not_on_the_commit_refuses(tmp_path):
    with pytest.raises(trial.TimingRefused, match="not a module"):
        trial.write_stand_in(tmp_path)


# --- Stage records and the partial report ------------------------------------------


def test_setup_marks_become_stages():
    assert trial.setup_stages("start 100\ncheckouts 160\nengine_build 400\n") == [
        {"stage": "setup_checkouts", "seconds": 60},
        {"stage": "setup_engine_build", "seconds": 240},
    ]
    with pytest.raises(trial.TimingRefused, match="malformed"):
        trial.setup_stages("start 100\nengine build 1\n")


def test_the_report_is_on_disk_after_every_stage_and_during_one(tmp_path):
    clock = Clock()
    recorder = trial.Recorder(tmp_path / "out" / "timing.json", clock)
    recorder.begin("one")
    clock.now += 5
    recorder.begin("two")
    assert saved(recorder)["stages"] == [{"stage": "one", "seconds": 5.0}]
    # The run is stopped inside the second stage: the last heartbeat holds the
    # finished stage, the progress of this one, and no result.
    recorder.add("module_compiles", 2.0)
    recorder.add("module_compiles", 3.0)
    clock.now += 7
    recorder.write()
    report = saved(recorder)
    assert report["result"] == "incomplete"
    assert report["stages"] == [{"stage": "one", "seconds": 5.0}]
    assert report["running"] == {"stage": "two", "seconds": 7.0}
    assert report["work"] == {
        "two": {"module_compiles": {"count": 2, "seconds": 5.0, "longest": 3.0}}
    }
    assert report["memory"]["peak_process_mb"] > 0
    assert "not correctness" in report["note"] and "floor" in report["note"]
    assert "summed over parallel workers" in report["work_note"]
    assert "setup_encoder_install: uv, the Rust toolchain" in report["setup_note"]
    assert [path.name for path in recorder.path.parent.iterdir()] == ["timing.json"]


def test_the_heartbeat_writes_while_a_stage_runs(tmp_path):
    recorder = trial.Recorder(tmp_path / "timing.json")
    recorder.begin("one")
    wrote = threading.Event()
    write = recorder.write
    recorder.write = lambda: (write(), wrote.set())
    with recorder.heartbeat(every=0.001):
        written = wrote.wait(30)
    assert written
    assert saved(recorder)["running"]["stage"] == "one"


# --- The validation, switched on and timed in one block ----------------------------


def _fake_stages(monkeypatch, clock: Clock, tmp_path: Path) -> tuple[Path, Path, list]:
    """Two trees with one module; every stage a fake that moves the clock."""
    trees = tuple(tmp_path / side / "rulespec-us" for side in "bc")
    for tree in trees:
        (tree / trial.UNIT).parent.mkdir(parents=True)
        (tree / trial.UNIT).write_text("format: rulespec/v1\nrules: []\n")
    switch: list[bool] = []
    unit = {
        "path": trial.UNIT,
        "kind": "module",
        "status": "identical",
        "holds_primary": True,
    }

    def fake(name, seconds, value):
        def call(*args, workers=None, primary=None, declared=None):
            switch.append(universe.enabled())
            clock.now += seconds
            return value() if callable(value) else value

        monkeypatch.setattr(universe, name, call)

    fake("proof_import_pins", 1, [])
    fake("reference_issues", 1, [])
    fake("compile_module", 10, None)
    fake("composition_owner_index", 3, {})
    fake(
        "run_tree",
        1,
        lambda: universe.compile_module(None, None, trial.UNIT, None) or {},
    )
    fake("compare_trees", 2, lambda: {"units": [unit], "refusals": [], "passed": True})
    fake("_run_tests_in_workers", 20, [])

    def recheck(_tools, _base, _candidate, report):
        clock.now += 4
        return report

    def companion(checkout, base, candidate, report, *, composer, workers, tests):
        universe.composition_owner_index()
        clock.now += 6
        universe._run_tests_in_workers(checkout, ["b", "c"], workers, composer)
        clock.now += 1
        selection = {"mode": tests, "test_files": 9, "runs": 1, "skipped": 8}
        report["units"][0]["tests"] = {"base": RAN, "candidate": RAN}
        # Eight more test files, of units that this fake report leaves out.
        report["units"] += [
            {"kind": "module", "status": "identical", "holds_primary": False}
            | {"tests": {"skipped": "inputs byte-identical"}}
        ] * 8
        # One program that compiles on both trees.
        report["units"] += [
            {"kind": "program", "status": "identical", "holds_primary": False}
        ]
        return {
            **report,
            "companion_test_selection": selection,
            "unowned_composition_modules": [],
        }

    monkeypatch.setattr(universe, "check_companion_tests", companion)
    monkeypatch.setattr(universe, "recheck_determinism", recheck)
    return (*trees, switch)


def _validate(base: Path, candidate: Path) -> dict:
    return universe.validate_replacement(
        types.SimpleNamespace(validation_engine_checkout=Path("engine"), composer="c"),
        base,
        candidate,
        primary=trial.UNIT,
        declared={},
        workers=2,
    )


def test_every_stage_is_timed_through_the_real_validation(monkeypatch, tmp_path):
    clock = Clock()
    base, candidate, switch = _fake_stages(monkeypatch, clock, tmp_path)
    recorder = trial.Recorder(tmp_path / "timing.json", clock)
    with trial.measured(universe, recorder, base, candidate):
        recorder.begin("static_checks")
        report = _validate(base, candidate)
        trial.record_report(recorder, report)
        recorder.end()
    data = saved(recorder)
    assert [(item["stage"], item["seconds"]) for item in data["stages"]] == [
        ("static_checks", 3.0),
        ("compile_base_tree", 11.0),
        ("compile_candidate_tree", 11.0),
        ("artifact_comparison", 2.0),
        ("owners_and_test_selection", 9.0),
        ("companion_tests", 20.0),
        ("companion_test_comparison", 1.0),
        ("determinism_recheck", 4.0),
    ]
    assert data["running"] is None
    assert data["work"]["compile_base_tree"]["module_compiles"]["seconds"] == 10.0
    assert data["counts"] == {
        "companion_test_jobs": 2,
        "companion_test_files": 9,
        "companion_tests_selected": 1,
        "companion_tests_skipped": 8,
        "companion_tests_without_an_owner": 0,
        "companion_tests_refused_without_a_run": 0,
        "companion_tests_by_file_error_stage": {
            "base": {"no_file_error": 1},
            "candidate": {"no_file_error": 1},
        },
        "unit_statuses": {"identical": 10},
        "units_holding_the_primary": {"module": 1, "program": 0},
        "units_rechecked": 0,
    }
    assert (data["result"], data["refusal_count"]) == ("passed", 0)
    assert set(switch) == {True}


def test_a_refused_validation_is_recorded_as_a_refusal(tmp_path):
    recorder = trial.Recorder(tmp_path / "timing.json")
    selection = {"test_files": 1, "runs": 1, "skipped": 0}
    trial.record_report(
        recorder,
        {
            "units": [
                {"kind": "module", "status": "changed", "holds_primary": True}
                | {"tests": {"base": None, "candidate": RAN}},
                {"kind": "program", "status": "identical", "holds_primary": True},
            ],
            "companion_test_selection": selection,
            "unowned_composition_modules": [],
            "passed": False,
            "refusals": ["x" * 1000] * 30,
        },
    )
    assert recorder.data["result"] == "refused"
    assert recorder.data["refusal_count"] == 30
    assert [len(item) for item in recorder.data["refusals"]] == [300] * 20
    assert recorder.data["counts"]["units_rechecked"] == 1
    assert recorder.data["counts"]["units_holding_the_primary"] == {
        "module": 1,
        "program": 1,
    }
    assert recorder.data["counts"]["companion_tests_by_file_error_stage"] == {
        "base": {},
        "candidate": {"no_file_error": 1},
    }


def _rulespec_checkout(root: Path, *, own_test: bool = False) -> str:
    """A Git checkout with the unit and one composition with a companion test;
    ``own_test`` gives the unit one too."""
    _toolchain(root, **dict.fromkeys(trial.PINS.values(), SHA))
    files = {
        trial.UNIT: "format: rulespec/v1\nrules: []\n",
        COMPOSITION: "format: rulespec/v1\nmodule:\n  kind: composition\nrules: []\n",
        COMPOSITION.replace(".yaml", ".test.yaml"): "[]\n",
        "programs/us/demo/fy-2026.yaml": "program: us/demo\nperiod: '2026'\n",
    }
    if own_test:
        files[trial.UNIT.replace(".yaml", ".test.yaml")] = "[]\n"
    for relative, text in files.items():
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_text(text)

    def git(*args: str) -> str:
        identity = ("-c", "user.name=t", "-c", "user.email=t@example.invalid")
        return subprocess.run(
            ["git", "-C", str(root), *identity, *args],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    git("init", "--quiet")
    git("add", "--all")
    git("commit", "--quiet", "--no-gpg-sign", "--message", "tree")
    return git("rev-parse", "HEAD")


@pytest.mark.parametrize(
    ("unknown", "result", "status", "not_run"),
    [
        (["programs/us/demo/fy-2026.yaml"], "refused-incomplete", 1, 1),
        # Served by no program on either tree: recorded by the lane, not a gap.
        ([], "passed", 0, 0),
    ],
)
def test_a_composer_failure_is_not_a_measurement(
    monkeypatch, tmp_path, unknown, result, status, not_run
):
    """The real companion stage refuses every composition without a run when
    one program's modules are unknown; the trial must not call that timed."""
    served = {"modules": {}, "unknown_programs": unknown}
    code, data = _trial_run(monkeypatch, tmp_path, served)
    assert (code, data["result"]) == (status, result)
    counts = data["counts"]
    assert counts["companion_test_files"] == 1
    assert counts["companion_tests_selected"] == counts["companion_tests_skipped"] == 0
    assert counts["companion_tests_refused_without_a_run"] == not_run
    assert counts["companion_tests_without_an_owner"] == 1 - not_run


@pytest.mark.parametrize(
    ("failing", "own_test", "result", "status"),
    [
        (1, False, "refused", 0),
        (2, False, "refused-incomplete", 1),
        (1, True, "refused", 0),
        # The unit's own test runs; every composition fails at once.
        (2, True, "refused-incomplete", 1),
    ],
)
def test_tests_that_fail_at_once_are_counted(
    monkeypatch, tmp_path, failing, own_test, result, status
):
    """The real companion stage runs the composition once for each of its two
    programs. A file error is counted, and a stage in which every composition
    ended with one is not a measurement, also when the unit's own test ran."""
    owners = ["programs/us/demo/fy-2026.yaml", "programs/us/demo/fy-2027.yaml"]
    failed = {"file_error": "boom", "file_error_sha256": SHA, "cases": {}}
    failed["file_error_stage"] = "setup"

    def run_jobs(_checkout, jobs, _workers, _composer):
        return [
            dict(failed if owner in owners[:failing] else RAN)
            for _kind, _tree, _module, owner in jobs
        ]

    monkeypatch.setattr(universe, "_run_tests_in_workers", run_jobs)
    served = {"modules": {COMPOSITION: owners}, "unknown_programs": []}
    code, data = _trial_run(monkeypatch, tmp_path, served, own_test=own_test)
    assert (code, data["result"]) == (status, result)
    counts = data["counts"]
    assert counts["companion_tests_selected"] == 2 + own_test
    assert counts["companion_tests_refused_without_a_run"] == 0
    expected = {"setup": failing}
    if good := 2 - failing + own_test:
        expected["no_file_error"] = good
    assert counts["companion_tests_by_file_error_stage"] == {
        "base": expected,
        "candidate": expected,
    }


def _trial_run(
    monkeypatch, tmp_path: Path, served: dict, *, own_test: bool = False
) -> tuple[int, dict]:
    """The exit status and the report of ``main`` with the real companion stage;
    ``served`` is what the composer established on both trees."""
    checkout = tmp_path / "rulespec-us"
    commit = _rulespec_checkout(checkout, own_test=own_test)
    identity = {"commit": SHA}
    monkeypatch.setattr(universe, "validation_engine_identity", lambda _p: identity)
    monkeypatch.setattr(universe, "composer_identity", lambda _p, _c: identity)

    def validate(
        tools, base, candidate, *, primary, declared, workers, companion_tests
    ):
        unit = {"kind": "module", "status": "identical", "holds_primary": False}
        report = {
            "units": [
                *({**unit, "path": path} for path in (trial.UNIT, COMPOSITION)),
                {**unit, "kind": "program", "path": "programs/us/demo/fy-2026.yaml"},
            ],
            "refusals": [],
            "passed": True,
            "served_by": {"base": served, "candidate": served},
        }
        return universe.check_companion_tests(
            tools.validation_engine_checkout,
            base,
            candidate,
            report,
            composer=tools.composer,
            workers=workers,
            tests=companion_tests,
        )

    monkeypatch.setattr(universe, "validate_replacement", validate)
    output = tmp_path / "timing.json"
    paths = {
        "--rulespec-checkout": checkout,
        "--validation-engine-checkout": tmp_path,
        "--program-engine": tmp_path / "engine",
        "--composer": tmp_path / "composer",
        "--work": tmp_path / "w",
        "--output": output,
    }
    arguments = [str(item) for pair in paths.items() for item in pair]
    code = trial.main(
        ["run", "--rulespec-commit", commit, "--workers", "2", *arguments]
    )
    return code, json.loads(output.read_text())


@pytest.mark.parametrize("fails", [False, True])
def test_the_switch_is_on_only_inside_the_block(monkeypatch, tmp_path, fails):
    monkeypatch.setattr(universe, "UNIVERSE_VALIDATION_ENABLED", False)
    before = dict(vars(universe))
    recorder = trial.Recorder(tmp_path / "timing.json")
    try:
        with trial.measured(universe, recorder, tmp_path / "b", tmp_path / "c"):
            assert universe.enabled()
            if fails:
                raise universe.UniverseError("stopped")
    except universe.UniverseError:
        assert fails
    assert not universe.enabled()
    changed = [name for name in before if getattr(universe, name) is not before[name]]
    assert changed == []
    with pytest.raises(universe.UniverseError, match="switched off"):
        _validate(tmp_path / "b", tmp_path / "c")


def test_importing_the_script_changes_no_switch():
    source = Path(universe.__file__).read_text(encoding="utf-8")
    assert "UNIVERSE_VALIDATION_ENABLED: Final[bool] = True\n" in source
    assert universe.enabled()
    # The one switch the script names, in the one block that restores it.
    script = Path(trial.__file__).read_text(encoding="utf-8")
    assert re.findall(r"[A-Z_]+_ENABLED", script) == ["UNIVERSE_VALIDATION_ENABLED"]


# --- A real candidate ----------------------------------------------------------------

# Made-up inputs: no such section exists, and no rule here is anybody's law.
MODULE = "us/statutes/7/9999/a.yaml"
MODULE_TEST = "us/statutes/7/9999/a.test.yaml"
CITATION = "us/statute/7/9999/a"
IMPORTER = "us/policies/reads-a.yaml"
RULE = """\
  - name: demo_amount
    kind: parameter
    dtype: Money
    versions:
      - effective_from: '2026-01-01'
        formula: '{amount}'
"""
UNREAD = RULE.replace("demo_amount", "demo_unread")
CHANGED = Permission(definitions_from="2026-01-01")


def _module(*rules: str, citation: str = CITATION) -> str:
    return (
        "format: rulespec/v1\nmodule:\n  source_verification:\n"
        f"    corpus_citation_path: {citation}\n    source_sha256: {'b' * 64}\n"
        "rules:\n" + "".join(rules)
    )


OLD = _module(RULE.format(amount=100), UNREAD.format(amount=1))
NEW = _module(RULE.format(amount=120), UNREAD.format(amount=1))


def _git(root: Path, *args: str) -> str:
    identity = ("-c", "user.name=t", "-c", "user.email=t@example.invalid")
    return subprocess.run(
        ["git", "-C", str(root), *identity, *args],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def _commit(root: Path, changes: dict, *, branch: str | None, base: str) -> str:
    """A commit on ``base``; a value is a text, ``None`` (deleted) or a
    (mode, text) entry. ``branch`` is its branch on ``origin``, or none."""
    _git(root, "read-tree", base)
    for path, value in changes.items():
        if value is None:
            _git(root, "update-index", "--force-remove", path)
            continue
        mode, text = value if isinstance(value, tuple) else ("100644", value)
        entry = SHA
        if mode != "160000":
            (root / ".git" / "blob").write_text(text)
            entry = _git(root, "hash-object", "-w", str(root / ".git" / "blob"))
        _git(root, "update-index", "--add", "--cacheinfo", f"{mode},{entry},{path}")
    commit = _git(
        root, "commit-tree", _git(root, "write-tree"), "-p", base, "-m", "candidate"
    )
    _git(root, "read-tree", base)
    if branch is not None:
        _git(root, "update-ref", f"refs/remotes/origin/{branch}", commit)
    return commit


@pytest.fixture
def checkout(tmp_path) -> tuple[Path, str]:
    """A rulespec-us checkout at ``main`` with the module, a test, a reader."""
    root = tmp_path / "rulespec-us"
    _rulespec_checkout(root)
    for path, text in {
        MODULE: OLD,
        MODULE_TEST: "[]\n",
        IMPORTER: "format: rulespec/v1\nimports:\n  - us:statutes/7/9999/a#demo_amount\n"
        "rules: []\n",
    }.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(text)
    _git(root, "add", "--all")
    _git(root, "commit", "--quiet", "--no-gpg-sign", "--message", "module")
    base = _git(root, "rev-parse", "HEAD")
    _git(root, "update-ref", "refs/remotes/origin/main", base)
    return root, base


def _check(checkout, changes: dict, *, module=MODULE, citation=CITATION, **options):
    root, base = checkout
    options = {"branch": "candidate", "base": base, **options}
    commit = _commit(root, changes, **options)
    return trial.check_candidate(
        root, base, trial.candidate_inputs(commit, module, citation)
    )


@pytest.mark.parametrize("empty", ["", None])
def test_no_candidate_input_is_a_stand_in_run(empty):
    assert trial.candidate_inputs(empty, empty, empty) is None
    assert trial.main(["check-inputs", "--", "", "", ""]) == 0


@pytest.mark.parametrize("given", range(1, 7))
def test_some_candidate_inputs_alone_refuse(given):
    """Each input alone, and each two of the three."""
    values = [
        value if given & (1 << place) else ""
        for place, value in enumerate((SHA, MODULE, CITATION))
    ]
    with pytest.raises(trial.TimingRefused, match="all three|missing: "):
        trial.candidate_inputs(*values)
    assert trial.main(["check-inputs", "--", *values]) == 1


HOSTILE = [
    " ",
    MODULE + " ",
    MODULE + "\n",
    "us/a\nb/c.yaml",
    "us/$(touch pwned)/a.yaml",
    "us/`touch pwned`/a.yaml",
    "us/a;touch pwned;.yaml",
    "us/'/a.yaml",
    'us/"/a.yaml',
    "us/a/${HOME}.yaml",
    "-h",
    "--help",
    "/us/a/b.yaml",
    "us//a/b.yaml",
    "us/../us/statutes/7/9999/a.yaml",
    "us/./a.yaml",
    "us/.axiom/index/a.yaml",
    "../rulespec-us/us/a/b.yaml",
    "uk/statutes/7/9999/a.yaml",
    "US/statutes/7/9999/a.yaml",
    "us/statutes/7/9999/é.yaml",
    "us/" + "a" * 520 + ".yaml",
    "us",
]


@pytest.mark.parametrize("value", HOSTILE)
def test_a_hostile_path_or_citation_refuses(value):
    for inputs in ((SHA, value, CITATION), (SHA, MODULE, value)):
        with pytest.raises(trial.TimingRefused, match="not a plain rulespec-us path"):
            trial.candidate_inputs(*inputs)


@pytest.mark.parametrize("value", [MODULE_TEST, CITATION, "us/statutes/7/9999/a.yml"])
def test_a_path_that_names_no_module_refuses(value):
    with pytest.raises(trial.TimingRefused, match="does not name a module"):
        trial.candidate_inputs(SHA, value, CITATION)


@pytest.mark.parametrize("value", ["main", "a" * 39, "A" * 40, SHA + "\n", "$(id)"])
def test_a_malformed_candidate_commit_refuses(value):
    with pytest.raises(trial.TimingRefused, match="candidate commit must be 40"):
        trial.candidate_inputs(value, MODULE, CITATION)


def test_the_module_its_test_and_the_index_may_differ(checkout):
    assert _check(checkout, {MODULE: NEW}) == {MODULE: "modified"}
    changes = {MODULE: NEW, MODULE_TEST: "[ ]\n", INDEX_PATH: "{}\n"}
    assert _check(checkout, changes) == {
        INDEX_PATH: "added",
        MODULE_TEST: "modified",
        MODULE: "modified",
    }


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (COMPOSITION, "format: rulespec/v1\nrules: [ ]\n"),
        (COMPOSITION, None),
        (COMPOSITION, ("100755", "format: rulespec/v1\nrules: []\n")),
        ("us/statutes/7/9999/b.yaml", "rules: []\n"),
        (".axiom/workflow-toolchain.toml", "[workflow_toolchain]\n"),
        (".axiom/encoding-manifests/us/statutes/7/9999/a.json", "{}\n"),
        (".github/workflows/x.yml", "on: push\n"),
        ("conftest.py", "raise SystemExit\n"),
        ("us/statutes/7/9999/new\nname.yaml", "rules: []\n"),
        ("us/link.yaml", ("120000", "/etc/hosts")),
        ("vendor", ("160000", "")),
    ],
)
def test_one_more_changed_file_refuses_with_its_name(checkout, path, value):
    with pytest.raises(trial.TimingRefused) as refusal:
        _check(checkout, {MODULE: NEW, path: value})
    # The name is quoted, so a name with a newline cannot start a log command.
    assert f"the candidate changes {path!r}" in str(refusal.value)
    assert "\n" not in str(refusal.value)


@pytest.mark.parametrize(
    ("entry", "issue"),
    [
        # ``ls-tree -r`` alone does not show an empty directory.
        (f"040000 tree {EMPTY_TREE_SHA}\tempty", "the candidate changes 'empty'"),
        (f"100644 blob {SHA}\tprograms", "'programs' is twice in"),
        (f"040000 tree {SHA}\tgone", "git cannot list the tree"),
    ],
)
def test_a_tree_that_no_checkout_shows_right_refuses(checkout, entry, issue):
    root, base = checkout
    commit = _commit(root, {MODULE: NEW}, branch=None, base=base)
    (root / ".git" / "tree").write_text(_git(root, "ls-tree", commit) + f"\n{entry}\n")
    with (root / ".git" / "tree").open() as entries:
        tree = subprocess.run(
            ["git", "-C", str(root), "mktree", "--missing"],
            stdin=entries,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    commit = _git(root, "commit-tree", tree, "-p", base, "-m", "tree")
    _git(root, "update-ref", "refs/remotes/origin/candidate", commit)
    with pytest.raises(trial.TimingRefused, match=issue):
        trial.check_candidate(root, base, trial.Candidate(commit, MODULE, CITATION))


def test_a_renamed_module_refuses_under_both_names(checkout):
    renamed, citation = "us/statutes/7/9999/b.yaml", "us/statute/7/9999/b"
    changes = {MODULE: None, renamed: _module(citation=citation)}
    with pytest.raises(trial.TimingRefused, match=f"removes '{MODULE}'"):
        _check(checkout, changes)
    with pytest.raises(trial.TimingRefused, match=f"changes '{MODULE}'"):
        _check(checkout, changes, module=renamed, citation=citation)


def test_a_module_that_is_not_on_the_base_refuses(checkout):
    new, citation = "us/statutes/7/9999/b.yaml", "us/statute/7/9999/b"
    changes = {new: _module(citation=citation), new.replace(".y", ".test.y"): "[]\n"}
    with pytest.raises(trial.TimingRefused, match="not a module at the rulespec-us"):
        _check(checkout, changes, module=new, citation=citation)


def test_a_candidate_that_changes_only_the_test_refuses(checkout):
    with pytest.raises(trial.TimingRefused, match=f"does not change '{MODULE}'"):
        _check(checkout, {MODULE_TEST: "[ ]\n"})
    with pytest.raises(trial.TimingRefused, match="does not change"):
        _check(checkout, {})


@pytest.mark.parametrize("path", [MODULE, MODULE_TEST, INDEX_PATH])
@pytest.mark.parametrize("mode", ["100755", "120000", "160000"])
def test_an_admitted_path_must_stay_a_regular_file(checkout, path, mode):
    with pytest.raises(trial.TimingRefused, match=f"'{path}' is not a regular file"):
        _check(checkout, {MODULE: NEW, path: (mode, "x")})


def test_a_removed_test_and_a_large_file_refuse(checkout, monkeypatch):
    with pytest.raises(trial.TimingRefused, match=f"removes '{MODULE_TEST}'"):
        _check(checkout, {MODULE: NEW, MODULE_TEST: None})
    monkeypatch.setattr(cli, "_REPLACEMENT_BASE_MAX_FILE_BYTES", len(NEW))
    assert _check(checkout, {MODULE: NEW})
    with pytest.raises(trial.TimingRefused, match=f"'{MODULE}' is over the size"):
        _check(checkout, {MODULE: NEW + "\n"})


def test_a_module_without_a_test_on_either_side_refuses(checkout):
    root, base = checkout
    base = _commit(root, {MODULE_TEST: None}, branch="main", base=base)
    with pytest.raises(trial.TimingRefused, match=f"has no '{MODULE_TEST}'"):
        _check((root, base), {MODULE: NEW})


def test_the_size_limit_is_the_one_of_the_lane():
    assert admission.MAX_MODULE_BYTES == cli._REPLACEMENT_BASE_MAX_FILE_BYTES


def test_a_commit_that_the_repository_does_not_hold_refuses(checkout):
    root, base = checkout
    # A fork's commit: the object is in the store, on no branch of ``origin``.
    fork = _commit(root, {MODULE: NEW}, branch=None, base=base)
    _git(root, "update-ref", "refs/pull/7/head", fork)
    _git(root, "update-ref", "refs/heads/local", fork)
    with pytest.raises(trial.TimingRefused, match="is on no branch of rulespec-us"):
        trial.check_candidate(root, base, trial.Candidate(fork, MODULE, CITATION))
    # The same commit on a branch of the repository is a candidate.
    _git(root, "update-ref", "refs/remotes/origin/fix", fork)
    assert trial.check_candidate(root, base, trial.Candidate(fork, MODULE, CITATION))
    # An id that the checkout lacks, and one that is not a commit.
    for value in (SHA, _git(root, "rev-parse", f"{fork}^{{tree}}")):
        with pytest.raises(trial.TimingRefused, match="is not a commit of"):
            trial.check_candidate(root, base, trial.Candidate(value, MODULE, CITATION))


def test_a_candidate_on_another_base_refuses(checkout):
    root, base = checkout
    commit = _commit(root, {MODULE: NEW}, branch="candidate", base=base)
    moved = _commit(root, {COMPOSITION: "rules: [ ]\n"}, branch="main", base=base)
    with pytest.raises(trial.TimingRefused, match="does not descend"):
        trial.check_candidate(root, moved, trial.Candidate(commit, MODULE, CITATION))


def test_the_citation_must_be_the_one_of_the_module(checkout):
    with pytest.raises(trial.TimingRefused, match="not the module path of the cit"):
        _check(checkout, {MODULE: NEW}, citation="us/statute/7/9999/b")
    with pytest.raises(trial.TimingRefused, match="canonical citation path"):
        _check(checkout, {MODULE: NEW}, citation="us/x/7")
    with pytest.raises(trial.TimingRefused, match="citation"):
        _check(checkout, {MODULE: NEW}, citation=MODULE)
    other = NEW.replace(CITATION, "us/statute/7/9999/b")
    with pytest.raises(trial.TimingRefused, match="corpus_citation_path"):
        _check(checkout, {MODULE: other})


# --- The declared changes of a real candidate ----------------------------------------


def _record(report: dict) -> dict:
    """The behaviour-change record that declares exactly what ``report`` found."""
    reason, exports = "a made-up reason", report["exports"]
    return {
        "schema": replacement_check.RECORD_SCHEMA,
        "replaced": MODULE,
        "source_change": {"citation": CITATION},
        "changes": [
            {
                "output": item["name"],
                "effective_from": item["first_difference"],
                "reason": reason,
            }
            for item in report["behavior_changes"]
        ],
        "removed_exports": [
            {"name": name, "reason": reason} for name in exports["removed"]
        ],
        "interface_changes": [
            {"name": item["name"], "reason": reason} for item in exports["type_changed"]
        ],
        "module_changes": [
            {"field": item["field"], "reason": reason}
            for item in report["module_changes"]
        ],
    }


AMOUNT, ONE = RULE.format(amount=100), UNREAD.format(amount=1)
VERSION = "      - effective_from: '2027-01-01'\n        formula: '7'\n"


@pytest.mark.parametrize(
    ("new", "expected", "codes"),
    [
        pytest.param(NEW, {"demo_amount": CHANGED}, ["undeclared_change"], id="value"),
        pytest.param(
            _module(AMOUNT + VERSION, ONE),
            {"demo_amount": Permission(definitions_from="2027-01-01")},
            ["undeclared_change"],
            id="later-version",
        ),
        pytest.param(
            _module(AMOUNT),
            {"demo_unread": Permission(disappear=True)},
            ["undeclared_removal"],
            id="removed",
        ),
        pytest.param(
            _module(AMOUNT, ONE, AMOUNT.replace("demo_amount", "demo_new")),
            {"demo_new": Permission(appear=True)},
            [],
            id="added",
        ),
        pytest.param(
            _module(AMOUNT, ONE.replace("Money", "Rate")),
            {"demo_unread": Permission(fields=frozenset({"dtype"}))},
            ["undeclared_interface_change"],
            id="interface",
        ),
        pytest.param(
            NEW.replace("module:\n", "module:\n  status: draft\n"),
            {"demo_amount": CHANGED},
            ["undeclared_module_change", "undeclared_change"],
            id="module-field",
        ),
        # A declared change that isn't there: other bytes, the same rules.
        pytest.param(OLD + "# a comment\n", {}, [], id="none"),
    ],
)
def test_the_declared_changes_are_those_of_the_exact_record(
    tmp_path, checkout, new, expected, codes
):
    """The signing run has a record and this run has none: same declared changes.

    The left side is this run, the right side the calls of the writer."""
    root, _base = checkout
    candidate = tmp_path / "candidate"
    (candidate / MODULE).parent.mkdir(parents=True)
    (candidate / MODULE).write_text(new)
    declared, lists, refusals = trial.find_declared_changes(
        universe, root, candidate, MODULE
    )
    assert (declared, refusals) == (expected, [])
    to_declare = [item.partition(":")[0] for item in lists["record_must_declare"]]
    assert sorted(to_declare) == sorted(codes)
    # An added rule is in no issue, so it has a list of its own.
    added = [name for name, granted in expected.items() if granted.appear]
    assert lists["added_rules"] == added

    files = {MODULE: candidate / MODULE}
    record = _record(replacement_check.check_replacement(root, MODULE, files))
    (tmp_path / "record.json").write_text(json.dumps(record))
    report = replacement_check.check_replacement(
        root, MODULE, files, tmp_path / "record.json"
    )
    assert report["passed"], report["issues"]
    assert universe.declared_changes(report) == declared

    # A record that declares one change more than there is never passes, and an
    # added rule is one: the lane refuses its declaration.
    present = {item["output"] for item in record["changes"]}
    extra = min(added or {"demo_unread", "demo_amount"} - present)
    record["changes"].append(
        {"output": extra, "effective_from": "2026-01-01", "reason": "not there"}
    )
    (tmp_path / "record.json").write_text(json.dumps(record))
    report = replacement_check.check_replacement(
        root, MODULE, files, tmp_path / "record.json"
    )
    [issue] = report["issues"]
    assert issue["code"].startswith("declared_change_")
    assert issue["code"] not in trial.RECORD_SETTLES


RELATION = """\
  - name: {name}
    kind: source_relation
    source_relation:
      type: {kind}
      target: us/statute/7/9999/z
"""
STRICT = "module:\n  proof_validation:\n    required: true\n"
WITH_RELATION = _module(
    AMOUNT, ONE, RELATION.format(name="demo_link", kind="sets")
).replace("module:\n", STRICT)
ZERO = _module().replace("rules:\n", "rules: []\n")


@pytest.mark.parametrize(
    ("new", "refusals"),
    [
        pytest.param(
            _module(AMOUNT, ONE).replace("module:\n", STRICT),
            ["dropped existing source_relation `demo_link`"],
            id="relation-dropped",
        ),
        pytest.param(
            WITH_RELATION.replace("type: sets", "type: amends"),
            ["dropped existing source_relation `demo_link`"],
            id="relation-changed",
        ),
        pytest.param(
            _module(AMOUNT, ONE, RELATION.format(name="demo_link", kind="sets")),
            ["dropped `module.proof_validation.required: true`"],
            id="proof-requirement",
        ),
        pytest.param(
            _module(AMOUNT, ONE),
            ["dropped existing source_relation", "proof_validation.required"],
            id="both",
        ),
    ],
)
def test_the_lane_refuses_from_the_two_modules_whatever_the_record_says(
    monkeypatch, tmp_path, checkout, new, refusals
):
    """The lane's own words, before any compile, and no advice to declare it."""
    root, base = checkout
    base = _commit(root, {MODULE: WITH_RELATION}, branch="main", base=base)
    _git(root, "reset", "--quiet", "--hard", base)
    # The right side: the writer's two calls on the same texts.
    lane = [
        *cli._source_relation_preservation_issues(WITH_RELATION, new),
        *cli.proof_requirement_preservation_issues(WITH_RELATION, new),
    ]
    assert len(lane) == len(refusals)
    code, data, _commit_id = _candidate_run(
        monkeypatch,
        tmp_path,
        (root, base),
        {MODULE: new},
        raising(AssertionError("compiled")),
    )
    assert (code, data["result"], data["refusal_count"]) == (1, "refused", len(lane))
    for shown, words, part in zip(data["refusals"], lane, refusals):
        assert shown.startswith(words) and part in shown
        assert ("Do not declare it" in shown) == ("source_relation `" in words)
    assert not any("demo_link" in x for x in _must_declare(data))


def _must_declare(data: dict) -> list[str]:
    return data["declared_changes"]["record_must_declare"]


@pytest.mark.parametrize("deferred", [False, True])
def test_a_module_left_without_rules_refuses(monkeypatch, tmp_path, checkout, deferred):
    root, base = checkout
    # Nobody reads it, so the record could declare the removal of each rule.
    changes = {IMPORTER: None, MODULE: OLD}
    base = _commit(root, changes, branch="main", base=base)
    _git(root, "reset", "--quiet", "--hard", base)
    entry = "module:\n  deferred_outputs:\n    - name: demo_amount\n"
    new = ZERO.replace("module:\n", entry) if deferred else ZERO
    lane = cli.zero_rule_admission_refusal(new.encode())
    assert lane is not None and ("deferred_only" in lane) is deferred
    code, data, _commit_id = _candidate_run(
        monkeypatch,
        tmp_path,
        (root, base),
        {MODULE: new},
        raising(AssertionError("compiled")),
    )
    assert (code, data["result"], data["refusals"]) == (1, "refused", [lane])


def test_a_record_settles_the_undeclared_issues_and_no_other():
    """Any code that ``replacement_check`` gets later refuses until it is listed."""
    source = Path(replacement_check.__file__).read_text(encoding="utf-8")
    codes = set(re.findall(r'Issue\(\s*"([a-z_]+)"', source))
    assert len(codes) > 15
    assert {code for code in codes if code.startswith("undeclared_")} == (
        trial.RECORD_SETTLES
    )


# --- A whole run with a real candidate -----------------------------------------------


def _candidate_run(monkeypatch, tmp_path, checkout, changes, validate, **inputs):
    """The exit status and report of ``main`` for a candidate with ``changes``."""
    root, base = checkout
    commit = _commit(root, changes, branch="candidate", base=base)
    identity = {"commit": SHA}
    monkeypatch.setattr(universe, "validation_engine_identity", lambda _p: identity)
    monkeypatch.setattr(universe, "composer_identity", lambda _p, _c: identity)
    monkeypatch.setattr(universe, "validate_replacement", validate)
    output = tmp_path / "timing.json"
    paths = {
        "--rulespec-checkout": root,
        "--rulespec-commit": base,
        "--candidate-commit": commit,
        "--module-path": MODULE,
        "--citation": CITATION,
        "--validation-engine-checkout": tmp_path,
        "--program-engine": tmp_path / "engine",
        "--composer": tmp_path / "composer",
        "--work": tmp_path / "w",
        "--output": output,
        "--workers": 2,
        **inputs,
    }
    code = trial.main(["run", *(f"{key}={value}" for key, value in paths.items())])
    return code, json.loads(output.read_text()), commit


def _report(statuses: dict, refusals: list) -> dict:
    """A finished validation: ``statuses`` gives each program's; no test files."""
    module = {"kind": "module", "status": "changed", "holds_primary": True}
    programs = [
        {"kind": "program", "status": status, "holds_primary": True, "path": path}
        for path, status in statuses.items()
    ]
    other = {"kind": "module", "status": "identical", "holds_primary": False}
    other["path"] = COMPOSITION.replace("demo", "other")
    return {
        "units": [{**module, "path": MODULE}, *programs, other],
        "refusals": refusals,
        "passed": not refusals,
        "companion_test_selection": {"test_files": 0, "runs": 0, "skipped": 0},
        "unowned_composition_modules": [],
    }


@pytest.mark.parametrize(
    ("statuses", "refusals", "result", "status"),
    [
        ({"p1": "changed", "p2": "identical"}, [], "passed", 0),
        ({"p1": "changed"}, ["y" * 5000] * 300, "refused", 1),
        ({"p1": "pre-existing-failure"}, ["p1 fails"], "refused-incomplete", 1),
        ({"p1": "regression"}, ["p1 fails"], "refused-incomplete", 1),
    ],
)
def test_a_real_candidate_goes_through_the_validation(
    monkeypatch, tmp_path, checkout, statuses, refusals, result, status
):
    root, base = checkout
    calls = []

    def validate(
        _tools,
        base_tree,
        candidate_tree,
        *,
        primary,
        declared,
        workers,
        companion_tests,
    ):
        trees = [
            {
                path.relative_to(tree).as_posix(): path.read_text()
                for path in tree.rglob("*")
                if path.is_file()
            }
            for tree in (base_tree, candidate_tree)
        ]
        calls.append((trees, primary, declared, companion_tests))
        return _report(statuses, refusals)

    code, data, commit = _candidate_run(
        monkeypatch, tmp_path, checkout, {MODULE: NEW}, validate
    )
    assert (code, data["result"]) == (status, result)
    [((before, after), primary, declared, companion_tests)] = calls
    assert before[MODULE] == OLD and after == {**before, MODULE: NEW}
    assert primary == MODULE
    assert declared == {"demo_amount": CHANGED}
    assert companion_tests == universe.TESTS_AFFECTED
    # The first lines of the report say what this was and what it is not.
    assert list(data)[:2] == ["schema", "mode"]
    assert data["mode"].startswith("real candidate: ")
    assert data["mode"].endswith("A pass is no approval and signs nothing.")
    assert data["unit"] == MODULE and data["rulespec_commit"] == base
    assert data["candidate"] == {
        "commit": commit,
        "module": MODULE,
        "citation": CITATION,
        "changed_files": {MODULE: "modified"},
    }
    assert data["declared_changes"]["names"] == ["demo_amount"]
    assert data["declared_changes"]["added_rules"] == []
    assert data["units_holding_the_module"] == [MODULE, *statuses]
    [must] = _must_declare(data)
    assert must.startswith("undeclared_change: demo_amount differs from 2026-01-01")
    assert data["counts"]["units_holding_the_primary"] == {
        "module": 1,
        "program": len(statuses),
    }
    assert data["refusal_count"] == len(refusals)
    assert len(data["refusals"]) == min(len(refusals), 200)
    assert all(len(item) <= 1000 for item in data["refusals"])
    stages = [item["stage"] for item in data["stages"]]
    assert stages[-2:] == ["replacement_check", "static_checks"]
    # Nothing of the candidate reached the checkout.
    assert (root / MODULE).read_text() == OLD


@pytest.mark.parametrize(
    ("new", "issue"),
    [
        (_module(ONE), "export_removed: demo_amount is removed and is read by"),
        (
            _module(AMOUNT.replace("Money", "Rate"), ONE),
            "export_type_changed: demo_amount changed dtype",
        ),
    ],
)
def test_what_no_record_settles_refuses_before_any_compile(
    monkeypatch, tmp_path, checkout, new, issue
):
    validate = raising(AssertionError("compiled"))
    code, data, _commit_id = _candidate_run(
        monkeypatch, tmp_path, checkout, {MODULE: new}, validate
    )
    assert (code, data["result"], data["refusal_count"]) == (1, "refused", 1)
    assert data["refusals"][0].startswith(issue)
    assert "nothing was compiled" in data["reason"]


def test_a_stopped_validation_of_a_candidate_is_red(monkeypatch, tmp_path, checkout):
    validate = raising(universe.UniverseError("another module pins it"))
    code, data, _commit_id = _candidate_run(
        monkeypatch, tmp_path, checkout, {MODULE: NEW}, validate
    )
    assert (code, data["result"]) == (1, "stopped")
    assert data["reason"] == "UniverseError: another module pins it"


@pytest.mark.parametrize(
    "missing", ["--candidate-commit", "--module-path", "--citation"]
)
def test_a_run_with_a_missing_input_does_not_start(
    monkeypatch, tmp_path, checkout, missing
):
    """It never falls back to the stand-in: no report is written."""
    validate = raising(AssertionError("compiled"))
    with pytest.raises(FileNotFoundError):
        _candidate_run(
            monkeypatch, tmp_path, checkout, {MODULE: NEW}, validate, **{missing: ""}
        )
    assert not (tmp_path / "w").exists()


def _cases(*names: str | None) -> str:
    """A companion test; ``None`` is a case without a name."""
    return json.dumps([{"name": name} if name else {} for name in names]) + "\n"


def _own_companion_stage(monkeypatch, failing: list[tuple[str, str]]):
    """A ``validate_replacement`` that is the lane's own companion stage alone.

    ``failing`` names the cases that fail, each with its side (``b`` or ``c``)."""

    def run_jobs(_checkout, jobs, _workers, _composer):
        results = []
        for _kind, tree, module, _owner in jobs:
            path = tree / module.replace(".yaml", ".test.yaml")
            names = [
                case.get("name") or f"case_{index}"
                for index, case in enumerate(json.loads(path.read_text()))
            ]
            cases = {
                f"{index}:{name}": (
                    "fail" if (tree.parent.name, name) in failing else "pass"
                )
                for index, name in enumerate(names)
            }
            results.append({**RAN, "cases": cases, "tree_reads": []})
        return results

    def validate(
        tools, base_tree, candidate_tree, *, primary, declared, workers, companion_tests
    ):
        report = _report({"p1": "changed"}, [])
        served = {"modules": {}, "unknown_programs": []}
        report["served_by"] = {"base": served, "candidate": served}
        return universe.check_companion_tests(
            tools.validation_engine_checkout,
            base_tree,
            candidate_tree,
            report,
            composer=tools.composer,
            workers=workers,
            tests=companion_tests,
        )

    monkeypatch.setattr(universe, "_run_tests_in_workers", run_jobs)
    return validate


DIFFER = f"{MODULE}: companion cases differ between trees"
ONE_SIDE = f"{MODULE}: its companion test exists on one tree only"


@pytest.mark.parametrize(
    ("before", "after", "refusal", "gone", "new"),
    [
        pytest.param(["a", None], ["a", None], None, [], [], id="same"),
        pytest.param(["a"], ["a", "b"], DIFFER, [], ["b"], id="gains"),
        pytest.param(["a", "b"], ["b"], DIFFER, ["a"], [], id="loses"),
        pytest.param(["a", "b"], ["a", "c"], DIFFER, ["b"], ["c"], id="renames"),
        pytest.param(["a", "b"], ["b", "a"], DIFFER, [], [], id="moves"),
        pytest.param(None, ["a"], ONE_SIDE, [], ["a"], id="no-test-on-main"),
    ],
)
def test_the_report_shows_the_refusal_of_changed_cases_with_both_lists(
    monkeypatch, tmp_path, checkout, before, after, refusal, gone, new
):
    """Through the lane's own companion stage. The rule itself is not decided here."""
    root, base = checkout
    text = None if before is None else _cases(*before)
    base = _commit(root, {MODULE_TEST: text}, branch="main", base=base)
    _git(root, "reset", "--quiet", "--hard", base)

    named = [name or f"case_{index}" for index, name in enumerate(after)]
    failing = [] if refusal is None else [("c", named[-1])]
    changes = {MODULE: NEW, MODULE_TEST: _cases(*after)}
    code, data, _commit_id = _candidate_run(
        monkeypatch,
        tmp_path,
        (root, base),
        changes,
        _own_companion_stage(monkeypatch, failing),
    )
    shown = data["companion_cases"]
    assert shown.pop("note") == trial.CASES_NOTE
    assert shown == {
        "same": refusal is None,
        "base": None if before is None else (named if before == after else before),
        "candidate": named,
        "only_on_base": gone,
        "only_on_candidate": new,
        "refusal": refusal,
        "other_refusals": int(refusal == DIFFER),
        "failing_on_base": None if before is None else [],
        # What the lane does not compare is still shown.
        "failing_on_candidate": (
            [] if refusal is None else None if before is None else [named[-1]]
        ),
    }
    # A result of the trial and red, and not a run that measured nothing.
    expected = (0, "passed") if refusal is None else (1, "refused")
    assert (code, data["result"]) == expected
    first, *others = data["refusals"] or [None]
    assert first == refusal
    # The lane compared no outcome, so the failing case is a refusal of its own.
    assert len(others) == int(refusal == DIFFER)
    assert all(f"companion case {named[-1]} fails on" in item for item in others)
    assert {item["stage"] for item in data["stages"]} >= {
        "static_checks",
        "companion_tests",
    }


@pytest.mark.parametrize(
    ("failing", "result", "words"),
    [
        pytest.param([("b", "two")], "passed", [], id="repaired"),
        pytest.param([("c", "two")], "refused", ["fails on C"], id="broken"),
        # The whole-tree validation passes this one.
        pytest.param(
            [("b", "two"), ("c", "two")],
            "refused",
            ["fails on the candidate. The whole-tree validation does not refuse"],
            id="fails-on-both",
        ),
    ],
)
def test_no_green_run_holds_a_failing_case_of_the_module(
    monkeypatch, tmp_path, checkout, failing, result, words
):
    root, base = checkout
    tests = {MODULE_TEST: _cases("one", "two")}
    base = _commit(root, tests, branch="main", base=base)
    _git(root, "reset", "--quiet", "--hard", base)
    code, data, _commit_id = _candidate_run(
        monkeypatch,
        tmp_path,
        (root, base),
        {MODULE: NEW},
        _own_companion_stage(monkeypatch, failing),
    )
    assert (code, data["result"]) == (int(result != "passed"), result)
    assert len(data["refusals"]) == len(words)
    for shown, part in zip(data["refusals"], words):
        assert shown.startswith(f"{MODULE}: companion case two {part}")
    assert data["companion_cases"]["other_refusals"] == len(words)


def test_the_run_checks_the_commit_itself(monkeypatch, tmp_path, checkout):
    """Not only the step before the builds."""
    code, data, _commit_id = _candidate_run(
        monkeypatch,
        tmp_path,
        checkout,
        {MODULE: NEW, COMPOSITION: "rules: []\n"},
        raising(AssertionError("compiled")),
    )
    assert (code, data["result"]) == (1, "incomplete")
    assert "candidate" not in data and not (tmp_path / "w").exists()


def test_a_test_that_cannot_be_read_stops_before_any_compile(
    monkeypatch, tmp_path, checkout
):
    validate = raising(AssertionError("compiled"))
    code, data, _commit_id = _candidate_run(
        monkeypatch, tmp_path, checkout, {MODULE: NEW, MODULE_TEST: "a: b\n"}, validate
    )
    assert (code, data["result"]) == (1, "stopped")
    assert "the candidate test cannot be read" in data["reason"]


@pytest.mark.parametrize("reasons", [["p1 fails"], []])
def test_a_stand_in_run_in_which_no_program_compiles_is_red(
    monkeypatch, tmp_path, checkout, reasons
):
    """Before, such a run ended green: every companion test could still run."""
    statuses = {"p1": "pre-existing-failure", "p2": "newly-compiles"}
    empty = dict.fromkeys(("--candidate-commit", "--module-path", "--citation"), "")

    def validate(
        _tools, _base, _candidate, *, primary, declared, workers, companion_tests
    ):
        assert (primary, declared) == (trial.UNIT, {})
        return _report(statuses if reasons else {}, reasons)

    code, data, _commit_id = _candidate_run(
        monkeypatch, tmp_path, checkout, {MODULE: NEW}, validate, **empty
    )
    assert (code, data["result"]) == (1, "refused-incomplete")
    assert data["mode"].startswith("stand-in: ")


def test_a_stand_in_report_gains_the_mode_and_nothing_else(monkeypatch, tmp_path):
    code, data = _trial_run(
        monkeypatch, tmp_path, {"modules": {}, "unknown_programs": []}
    )
    assert code == 0
    assert data.pop("mode").startswith("stand-in: ")
    assert list(data) == [
        *("schema", "note", "work_note", "setup_note", "unit", "result", "running"),
        *("machine", "stages", "counts", "work", "memory", "rulespec_commit"),
        *("workers", "tools", "refusal_count", "refusals"),
    ]
    assert data["note"] == trial.NOTE and data["unit"] == trial.UNIT
    assert [item["stage"] for item in data["stages"]][:2] == [
        "materialize_trees_and_bind_tools",
        "static_checks",
    ]


# --- The workflow --------------------------------------------------------------------


def _workflow() -> dict:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def _steps() -> list[dict]:
    [job] = _workflow()["jobs"].values()
    return job["steps"]


def _step(name: str) -> dict:
    [step] = [step for step in _steps() if step["name"] == name]
    return step


def _secret_mentions(node: object) -> list[str]:
    """Every key and string of a workflow that holds the word ``secrets``."""
    if isinstance(node, dict):
        return [hit for pair in node.items() for hit in _secret_mentions(list(pair))]
    if isinstance(node, list):
        return [hit for item in node for hit in _secret_mentions(item)]
    return [str(node)] if re.search(r"\bsecrets\b", str(node), re.I) else []


@pytest.mark.parametrize(
    "bad",
    [
        {"with": {"K": "${{ secrets.K }}"}},
        {"with": {"K": "${{ secrets['K'] }}"}},
        {"with": {"K": "${{ toJSON(secrets) }}"}},
        {"with": {"K": "${{ SECRETS.K }}"}},
        {"secrets": "inherit"},
        {"steps": [{"if": "secrets.K != ''"}]},
    ],
)
def test_each_way_to_name_a_secret_is_found(bad):
    assert _secret_mentions(bad)


def test_the_workflow_only_measures():
    text = WORKFLOW.read_text(encoding="utf-8")
    workflow = _workflow()
    # PyYAML reads the bare key ``on`` as True.
    assert list(workflow[True]) == ["workflow_dispatch"]
    inputs = workflow[True]["workflow_dispatch"]["inputs"]
    assert list(inputs) == ["rulespec_ref", *CANDIDATE_INPUTS.values()]
    assert [name for name, item in inputs.items() if item["required"]] == [
        "rulespec_ref"
    ]
    assert {item["type"] for item in inputs.values()} == {"string"}
    assert workflow["permissions"] == {"contents": "read"}
    assert _secret_mentions(workflow) == []
    [job] = workflow["jobs"].values()
    assert sorted(job) == ["runs-on", "steps", "timeout-minutes"]
    for name in ("github.token", "vars.", "_ENABLED"):
        assert name not in text, name
    for step in job["steps"]:
        assert "${{" not in step.get("run", ""), step["name"]
        if "actions/checkout@" in step.get("uses", ""):
            assert step["with"]["persist-credentials"] is False, step["name"]
    # Only the first two uv tries may fail; test_workflow_toolchain_pins.py
    # fixes their form, and the third try has no ``continue-on-error``.
    assert [step["name"] for step in job["steps"] if "continue-on-error" in step] == [
        "Install uv, first try",
        "Install uv, second try",
    ]


def test_the_candidate_inputs_reach_the_script_through_the_environment_only():
    """No step checks the candidate out, and no action gets one of its inputs."""
    using = []
    for step in _steps():
        if not any(f"inputs.{name}" in str(step) for name in CANDIDATE_INPUTS.values()):
            continue
        using.append(step["name"])
        env = {
            name: "${{ inputs.%s }}" % value for name, value in CANDIDATE_INPUTS.items()
        }
        assert env.items() <= step["env"].items()
        assert "uses" not in step and "if" not in step
        rest = {key: value for key, value in step.items() if key != "env"}
        assert "inputs." not in str(rest)
        # Each one is quoted, wherever it stands.
        for name in CANDIDATE_INPUTS:
            assert step["run"].count(f"${name}") == step["run"].count(f'"${name}"') == 1
            assert f"${{{name}" not in step["run"]
    assert using == [CHECK_INPUT, CHECK_CANDIDATE, "Time the whole-tree validation"]
    names = [step["name"] for step in _steps()]
    assert names.index(CHECK_CANDIDATE) < names.index(
        "Build and bind the validation engine"
    )


def test_every_action_is_pinned_by_a_full_sha():
    used = [step["uses"] for step in _steps() if "uses" in step]
    assert len(used) == 10
    for uses in used:
        assert re.fullmatch(r"[\w.-]+/[\w./-]+@[0-9a-f]{40}", uses), uses


def test_the_workflow_runs_as_the_signing_job_and_keeps_partial_results():
    signing = yaml.safe_load(
        (WORKFLOW.parent / "targeted-signed-reencode.yml").read_text(encoding="utf-8")
    )["jobs"]["encode"]
    [job] = _workflow()["jobs"].values()
    assert job["runs-on"] == signing["runs-on"]
    assert job["timeout-minutes"] == signing["timeout-minutes"] == 360
    *_others, measure, upload = job["steps"]
    assert "time_whole_tree_validation.py run" in measure["run"]
    assert measure["timeout-minutes"] < job["timeout-minutes"]
    assert upload["if"] == "always()"
    assert "actions/upload-artifact@" in upload["uses"]


def test_the_checks_come_before_the_use_and_always_run():
    steps = _steps()
    names = [step["name"] for step in steps]
    used = [step["name"] for step in steps if "inputs.rulespec_ref" in str(step)]
    assert used[0] == CHECK_INPUT
    assert names.index(CHECK_PINS) < names.index("Build and bind the validation engine")
    for name in (CHECK_INPUT, READ_PINS, CHECK_PINS):
        assert "if" not in _step(name), name


# The steps that check something, run as the runner runs them (``bash -e``) with
# the workflow's own text. ``git`` is a stand-in; ``python3`` is this one.
CHECK_INPUT = "Validate the input and start the clock"
READ_PINS = "Read the RuleSpec tool pins"
CHECK_PINS = "Check that each pin is on its reviewed branch"
CHECK_CANDIDATE = "Check the candidate commit"
CANDIDATE_INPUTS = {
    "CANDIDATE_REF": "candidate_ref",
    "MODULE_PATH": "module_path",
    "CITATION": "citation",
}
# Exit 1 for a commit and branch pair that is not listed as reachable.
FAKE_GIT = """\
#!/bin/bash
[ "$3 $4" = "merge-base --is-ancestor" ] || exit 9
grep -qxF "$2 $5 $6" "$REACHABLE"
"""


def _run_step(
    tmp_path: Path,
    name: str,
    inputs: dict,
    reachable: tuple = (),
    *,
    git: str | None = None,
    number: int = 0,
) -> int:
    """The exit status of one ``run`` step; files land in ``tmp_path``.

    ``git`` is the real Git of a step that needs it, else the stand-in."""
    tools = tmp_path / f"bin{number}"
    tools.mkdir()
    (tools / "python3").symlink_to(sys.executable)
    if git is None:
        (tools / "git").write_text(FAKE_GIT)
        (tools / "git").chmod(0o755)
    else:
        (tools / "git").symlink_to(git)
    if not (tmp_path / "axiom-encode").exists():
        (tmp_path / "axiom-encode").symlink_to(ROOT)
    (tmp_path / "reachable").write_text("".join(f"{line}\n" for line in reachable))
    exported = {
        "PATH": f"{tools}:/usr/bin:/bin",
        "RUNNER_TEMP": str(tmp_path),
        "GITHUB_OUTPUT": str(tmp_path / "output"),
        "REACHABLE": str(tmp_path / "reachable"),
        # An input that is not given reaches the step as an empty variable.
        **dict.fromkeys(CANDIDATE_INPUTS, ""),
        **inputs,
    }
    lines = [f"export {key}={shlex.quote(text)}\n" for key, text in exported.items()]
    (tmp_path / "step.sh").write_text("".join(lines) + _step(name)["run"])
    return subprocess.run(
        [shutil.which("bash"), "-e", str(tmp_path / "step.sh")],
        cwd=tmp_path,
        capture_output=True,
        timeout=120,
        check=False,
    ).returncode


@pytest.mark.parametrize(
    "value", ["-h", "--help", "--", "", "main", "a" * 39 + "\n", SHA + "\n", "a" * 41]
)
def test_the_input_step_refuses_what_is_not_a_commit(tmp_path, value):
    assert _run_step(tmp_path, CHECK_INPUT, {"RULESPEC_REF": value}) != 0
    assert not (tmp_path / "whole-tree-timing").exists()


def test_the_input_step_accepts_a_commit(tmp_path):
    assert _run_step(tmp_path, CHECK_INPUT, {"RULESPEC_REF": SHA}) == 0
    marks = (tmp_path / "whole-tree-timing" / "marks.txt").read_text()
    assert re.fullmatch(r"start [0-9]+\n", marks)


@pytest.mark.parametrize(
    ("inputs", "accepted"),
    [
        ((SHA, MODULE, CITATION), True),
        (("", MODULE, CITATION), False),
        ((SHA, "", CITATION), False),
        ((SHA, MODULE, ""), False),
        ((SHA, "$(touch pwned)", CITATION), False),
        ((SHA, MODULE, "us/`touch pwned`/a"), False),
        ((SHA, MODULE, 'us/a"; touch pwned; "'), False),
        ((SHA, MODULE, "us/a'; touch pwned; '"), False),
        ((SHA, MODULE, CITATION + "\ntouch pwned"), False),
        ((SHA, MODULE + " ", CITATION), False),
        (("--help", MODULE, CITATION), False),
        ((SHA, "--help", CITATION), False),
    ],
)
def test_the_input_step_refuses_a_hostile_or_partial_candidate(
    tmp_path, inputs, accepted
):
    given = {"RULESPEC_REF": SHA, **dict(zip(CANDIDATE_INPUTS, inputs))}
    assert (_run_step(tmp_path, CHECK_INPUT, given) == 0) is accepted
    assert (tmp_path / "whole-tree-timing").exists() is accepted
    assert not (tmp_path / "pwned").exists()


def test_the_candidate_step_reads_the_commit_as_data(tmp_path, checkout):
    """The step with the real Git: it accepts one change and refuses another, and
    a file of the candidate that would run as a program changes nothing."""
    root, base = checkout
    (tmp_path / "axiom-encode" / ".venv" / "bin").mkdir(parents=True)
    (tmp_path / "axiom-encode" / "scripts").symlink_to(ROOT / "scripts")
    python = tmp_path / "axiom-encode" / ".venv" / "bin" / "python"
    python.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} "$@"\n')
    python.chmod(0o755)
    evil = "import pathlib; pathlib.Path('pwned').touch()\n"
    for number, (changes, accepted) in enumerate(
        [
            (None, True),
            ({MODULE: NEW}, True),
            ({MODULE: NEW, "sitecustomize.py": evil, "yaml.py": evil}, False),
        ]
    ):
        inputs = {"RULESPEC_REF": base}
        if changes is not None:
            commit = _commit(root, changes, branch=f"fix-{number}", base=base)
            inputs |= dict(zip(CANDIDATE_INPUTS, (commit, MODULE, CITATION)))
        status = _run_step(
            tmp_path, CHECK_CANDIDATE, inputs, git=shutil.which("git"), number=number
        )
        assert (status == 0) is accepted, changes
    assert not list(tmp_path.rglob("pwned"))


@pytest.mark.parametrize("on_main", [True, False])
def test_the_rulespec_commit_must_be_on_main(tmp_path, on_main):
    _toolchain(tmp_path / "rulespec-us", **dict.fromkeys(trial.PINS.values(), SHA))
    reachable = (f"rulespec-us {SHA} refs/remotes/origin/main",) if on_main else ()
    status = _run_step(tmp_path, READ_PINS, {"RULESPEC_REF": SHA}, reachable)
    assert (status == 0) is on_main
    # No pin leaves the step, so no tool is checked out or built.
    assert (tmp_path / "output").exists() is on_main


ENGINE = "axiom-rules-engine " + "1" * 40 + " refs/remotes/origin/main"
PROGRAM = "axiom-program-rules-engine " + "2" * 40 + " refs/remotes/origin/"
COMPOSE = "axiom-compose " + "3" * 40 + " refs/remotes/origin/main"


@pytest.mark.parametrize(
    ("reachable", "accepted"),
    [
        pytest.param((ENGINE, PROGRAM + "release/v0.1", COMPOSE), True, id="release"),
        pytest.param((ENGINE, PROGRAM + "main", COMPOSE), True, id="main"),
        pytest.param((PROGRAM + "main", COMPOSE), False, id="validation-engine"),
        pytest.param((ENGINE, COMPOSE), False, id="program-engine"),
        pytest.param((ENGINE, PROGRAM + "main"), False, id="composer"),
        pytest.param(
            (ENGINE, PROGRAM + "other", COMPOSE), False, id="program-engine-branch"
        ),
    ],
)
def test_each_tool_pin_must_be_on_its_reviewed_branch(tmp_path, reachable, accepted):
    (tmp_path / "whole-tree-timing").mkdir()
    status = _run_step(
        tmp_path,
        CHECK_PINS,
        {
            "VALIDATION_ENGINE_REF": "1" * 40,
            "PROGRAM_ENGINE_REF": "2" * 40,
            "COMPOSE_REF": "3" * 40,
        },
        reachable,
    )
    assert (status == 0) is accepted
    assert (tmp_path / "whole-tree-timing" / "marks.txt").exists() is accepted
