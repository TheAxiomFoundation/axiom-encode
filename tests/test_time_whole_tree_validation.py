"""The whole-tree timing trial: inputs, the switch, stage records, the workflow.

No engine, no network: the stages of ``validate_replacement`` are fakes, called
through the real function.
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

from axiom_encode import reviewed_replacement_universe as universe
from scripts import time_whole_tree_validation as trial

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
        "unit_statuses": {"identical": 9},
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

    def validate(tools, base, candidate, *, workers, companion_tests, **_options):
        unit = {"kind": "module", "status": "identical", "holds_primary": False}
        report = {
            "units": [{**unit, "path": path} for path in (trial.UNIT, COMPOSITION)],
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
    assert "UNIVERSE_VALIDATION_ENABLED: Final[bool] = False\n" in source
    assert not universe.enabled()
    # The one switch the script names, in the one block that restores it.
    script = Path(trial.__file__).read_text(encoding="utf-8")
    assert re.findall(r"[A-Z_]+_ENABLED", script) == ["UNIVERSE_VALIDATION_ENABLED"]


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
    assert list(workflow[True]["workflow_dispatch"]["inputs"]) == ["rulespec_ref"]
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
# Exit 1 for a commit and branch pair that is not listed as reachable.
FAKE_GIT = """\
#!/bin/bash
[ "$3 $4" = "merge-base --is-ancestor" ] || exit 9
grep -qxF "$2 $5 $6" "$REACHABLE"
"""


def _run_step(tmp_path: Path, name: str, inputs: dict, reachable: tuple = ()) -> int:
    """The exit status of one ``run`` step; files land in ``tmp_path``."""
    tools = tmp_path / "bin"
    tools.mkdir()
    (tools / "python3").symlink_to(sys.executable)
    (tools / "git").write_text(FAKE_GIT)
    (tools / "git").chmod(0o755)
    (tmp_path / "axiom-encode").symlink_to(ROOT)
    (tmp_path / "reachable").write_text("".join(f"{line}\n" for line in reachable))
    exported = {
        "PATH": f"{tools}:/usr/bin:/bin",
        "RUNNER_TEMP": str(tmp_path),
        "GITHUB_OUTPUT": str(tmp_path / "output"),
        "REACHABLE": str(tmp_path / "reachable"),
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
