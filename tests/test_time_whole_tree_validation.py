"""The whole-tree timing trial: inputs, the switch, stage records, the workflow.

No engine, no network: the stages of ``validate_replacement`` are fakes, called
through the real function.
"""

from __future__ import annotations

import json
import re
import threading
import types
from pathlib import Path

import pytest
import yaml

from axiom_encode import reviewed_replacement_universe as universe
from scripts import time_whole_tree_validation as trial

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "whole-tree-validation-timing.yml"
SHA = "a" * 40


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
    assert "not correctness" in report["note"]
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
        def call(*args, **kwargs):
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
        return {**report, "companion_test_selection": selection}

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
        "unit_statuses": {"identical": 1},
        "units_holding_the_primary": 1,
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
            "units": [{"status": "changed", "holds_primary": True}],
            "companion_test_selection": selection,
            "passed": False,
            "refusals": ["x" * 1000] * 30,
        },
    )
    assert recorder.data["result"] == "refused"
    assert recorder.data["refusal_count"] == 30
    assert [len(item) for item in recorder.data["refusals"]] == [300] * 20
    assert recorder.data["counts"]["units_rechecked"] == 1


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
    assert "UNIVERSE_VALIDATION_ENABLED: Final[bool] = False\n" in source
    assert not universe.enabled()
    # The one switch the script names, in the one block that restores it.
    script = Path(trial.__file__).read_text(encoding="utf-8")
    assert re.findall(r"[A-Z_]+_ENABLED", script) == ["UNIVERSE_VALIDATION_ENABLED"]


# --- The workflow --------------------------------------------------------------------


def test_the_workflow_only_measures():
    text = WORKFLOW.read_text(encoding="utf-8")
    workflow = yaml.safe_load(text)
    # PyYAML reads the bare key ``on`` as True.
    assert list(workflow[True]) == ["workflow_dispatch"]
    assert list(workflow[True]["workflow_dispatch"]["inputs"]) == ["rulespec_ref"]
    assert workflow["permissions"] == {"contents": "read"}
    [job] = workflow["jobs"].values()
    assert sorted(job) == ["runs-on", "steps", "timeout-minutes"]
    for name in ("secrets.", "secrets[", "github.token", "vars.", "_ENABLED"):
        assert name not in text, name
    for step in job["steps"]:
        assert "${{" not in step.get("run", ""), step["name"]
        if "actions/checkout@" in step.get("uses", ""):
            assert step["with"]["persist-credentials"] is False, step["name"]


def test_the_workflow_runs_as_the_signing_job_and_keeps_partial_results():
    signing = yaml.safe_load(
        (WORKFLOW.parent / "targeted-signed-reencode.yml").read_text(encoding="utf-8")
    )["jobs"]["encode"]
    [job] = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"].values()
    assert job["runs-on"] == signing["runs-on"]
    assert job["timeout-minutes"] == signing["timeout-minutes"] == 360
    *_others, measure, upload = job["steps"]
    assert "time_whole_tree_validation.py run" in measure["run"]
    assert measure["timeout-minutes"] < job["timeout-minutes"]
    assert upload["if"] == "always()"
    assert "actions/upload-artifact@" in upload["uses"]


def test_the_workflow_checks_the_commit_before_it_uses_it():
    [job] = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"].values()
    steps = job["steps"]
    check = next(i for i, s in enumerate(steps) if "check-commit" in s.get("run", ""))
    used = [i for i, s in enumerate(steps) if "inputs.rulespec_ref" in str(s)]
    assert check == used[0]
