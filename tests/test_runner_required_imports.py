"""The local runner's list of required imports per unit."""

import csv
import importlib.util
import json
import os
import subprocess
import sys
import types
from hashlib import sha256
from pathlib import Path

import pytest

from axiom_encode import cli
from axiom_encode.constants import RULESPEC_ATOMIC_MODULE_ROOTS

FOLDER = Path(__file__).parents[1] / "scripts" / "local_encode_runner"
CITATION = "us-zz/manual/agency/chapter-1/block-2"
TARGET = "us-zz/policies/agency/chapter-1/block-2.yaml"
INCOME = "us-zz/policies/agency/chapter-1/block-1.yaml"
SPACED = "us-zz/regulations/Part 7/47:2.yaml"
FLAG = "--required-import-rulespec-path"


@pytest.fixture(scope="module")
def parallel():
    path = FOLDER / "runner_parallel.py"
    spec = importlib.util.spec_from_file_location("required_imports_parallel", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    yield module
    sys.modules.pop(spec.name)


@pytest.fixture(scope="module")
def runner(parallel):
    return parallel.R


@pytest.fixture
def policy(tmp_path):
    repo = tmp_path / "policy"
    for path in (INCOME, SPACED, "us-zz/policies/agency/run.yaml"):
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_text(f"format: rulespec/v1\nrules: []\n# {path}\n")
    (repo / "us-zz/policies/agency/run.yaml").chmod(0o755)
    git = ["/usr/bin/git", "-C", str(repo)]
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, *identity, "commit", "-q", "-m", "x"], check=True)
    (repo / "us-zz/policies/agency/new.yaml").write_text("format: rulespec/v1\n")
    return repo


def _row(imports=None, **extra):
    row = {"citation_path": CITATION, "target_path": TARGET, "status": "untried"}
    if imports is not None:
        row["required_imports"] = imports
    return {**row, **extra}


def _serial(runner, tmp_path, policy, rows, **cfg):
    """A serial runner over `rows` whose encoder is never a real program."""

    worklist = tmp_path / "worklist.csv"
    with worklist.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    config = json.loads(json.dumps(runner.DEFAULTS))
    config.update(
        run_name="r",
        worklist=str(worklist),
        runtime_prefix="/opt/axiom-verification-0.2.2440",
        corpus_path=str(tmp_path),
        engine_path=str(tmp_path),
        engine_ref="0" * 40,
        policy_repo_path=str(policy),
        output_root=str(tmp_path / "out"),
        lock_file=str(tmp_path / "out" / "lock"),
        tmp_root=str(tmp_path / "out" / "tmp"),
        gap_seconds=0,
        max_attempts=1,
        selection={"filters": {}, "status_column": "status", "require_status": ""},
        **cfg,
    )
    config["auth"] = {"codex_auth_file": "auth", "codex_auth_outbox": "outbox"}
    args = runner.parse_args(["--fake-encoder", "fake"])
    return runner.Runner(config, args)


@pytest.fixture
def started(runner, monkeypatch):
    """The encoder commands that a run started. Each one ends at once with exit 2."""

    commands, real = [], subprocess.Popen

    def popen(argv, *args, **kwargs):
        if argv[0] == "/usr/bin/git":
            return real(argv, *args, **kwargs)
        commands.append(argv)
        return types.SimpleNamespace(wait=lambda timeout=None: 2, returncode=2)

    for name in runner.forbidden_env_names(os.environ):
        monkeypatch.delenv(name)
    monkeypatch.setattr(subprocess, "Popen", popen)
    monkeypatch.setattr(runner.signal, "signal", lambda *_args: None)
    monkeypatch.setattr(
        runner.Runner, "auth_check", lambda *_args: {"ok": True, "problems": []}
    )
    return commands


def _passed(argv):
    return [argv[i + 1] for i, value in enumerate(argv) if value == FLAG]


def test_a_unit_without_a_list_gets_the_same_command(runner, tmp_path, policy):
    rows = [_row(), _row(""), _row("  ")]
    plans = [_serial(runner, tmp_path, policy, [row]).plan_attempt(row) for row in rows]
    assert plans[0]["cmd"] == plans[1]["cmd"] == plans[2]["cmd"]
    assert FLAG not in plans[0]["cmd"]
    with_list = _serial(runner, tmp_path, policy, [_row(INCOME)])
    command = with_list.plan_attempt(_row(INCOME))["cmd"]
    assert command == [*plans[0]["cmd"], FLAG, INCOME]


def test_the_list_reaches_the_encoder_and_the_record(runner, tmp_path, policy, started):
    run = _serial(runner, tmp_path, policy, [_row(f"{INCOME}; {SPACED}")])
    run.run()
    assert _passed(started[0]) == [INCOME, SPACED]
    expected = [
        {"path": path, "sha256": sha256((policy / path).read_bytes()).hexdigest()}
        for path in (INCOME, SPACED)
    ]
    rows = (tmp_path / "out" / "results.jsonl").read_text().splitlines()
    assert json.loads(rows[0])["required_imports_used"] == expected


def test_a_record_without_a_list_is_empty(runner, tmp_path, policy, started):
    _serial(runner, tmp_path, policy, [_row()]).run()
    rows = (tmp_path / "out" / "results.jsonl").read_text().splitlines()
    assert json.loads(rows[0])["required_imports_used"] == []
    assert _passed(started[0]) == []


WRONG_LISTS = {
    "us/regulations/7-cfr/273/9.yaml": "jurisdiction",
    "us-zz/policies/agency/chapter-1/block-1.test.yaml": "not a RuleSpec module",
    "us-zz/programs/agency/x.yaml": "not a RuleSpec module",
    "us-zz/policies/../policies/agency/chapter-1/block-1.yaml": "plain",
    "/us-zz/policies/agency/chapter-1/block-1.yaml": "plain",
    TARGET: "own target",
    f"{INCOME};{INCOME}": "more than once",
    f"{INCOME};": "is empty",
    "us-zz/policies/agency/new.yaml": "0644 file at HEAD",
    "us-zz/policies/agency/run.yaml": "0644 file at HEAD",
    "us-zz/policies/agency/*.yaml": "0644 file at HEAD",
    ";".join(f"us-zz/policies/a/{n}.yaml" for n in range(17)): "at most 16",
}


@pytest.mark.parametrize("cell", WRONG_LISTS)
def test_a_wrong_list_stops_the_run_before_the_encoder(
    runner, tmp_path, policy, started, cell
):
    run = _serial(runner, tmp_path, policy, [_row(cell)])
    with pytest.raises(runner.StartRefused, match=WRONG_LISTS[cell]):
        run.run()
    assert started == []


@pytest.mark.parametrize("cell", [INCOME, SPACED, *WRONG_LISTS])
def test_the_runner_and_the_encoder_accept_the_same_lists(
    runner, tmp_path, policy, cell
):
    run = _serial(runner, tmp_path, policy, [_row(cell)])
    try:
        cli._resolve_required_import_rulespec_paths(
            [Path(part) for part in cell.split(";")],
            policy_checkout_path=policy,
            policy_repo_path=policy / "us-zz",
            source_citation_path=CITATION,
            target_relative_output=Path(TARGET).relative_to("us-zz"),
        )
        accepted = True
    except ValueError:
        accepted = False
    assert (run.required_import_problems(_row(cell)) == []) is accepted


def test_the_module_roots_are_the_encoder_roots(runner):
    assert set(runner.ATOMIC_MODULE_ROOTS) == RULESPEC_ATOMIC_MODULE_ROOTS


FINDINGS = {
    # text of the findings file -> does the run start, for a unit that lists INCOME
    f"Use the income rule.\nRequired import: {INCOME}\n": True,
    f"The unit must not import {SPACED}.\n": True,
    f"Required imports per unit: see {SPACED}.\n": True,
    f"Required import: {SPACED}\n": False,
    f"Required import: {INCOME}\nRequired import: {SPACED}\n": False,
    f"Required import: {INCOME}\nRequired import: {INCOME}\n": False,
    f"- Required import: {INCOME}\n": False,
    f"required import: {INCOME}\n": False,
    f"**Required imports:** {INCOME}\n": False,
    "Required import:\n": False,
}


@pytest.mark.parametrize("text", FINDINGS)
def test_the_lines_of_a_findings_file_must_equal_the_list(
    runner, tmp_path, policy, started, text
):
    findings = policy / "findings.md"
    findings.write_text(text)
    rows = [_row(INCOME)]
    run = _serial(runner, tmp_path, policy, rows, review_findings=[str(findings)])
    if FINDINGS[text]:
        run.run()
        assert [_passed(argv) for argv in started][:1] == [[INCOME]]
    else:
        with pytest.raises(runner.StartRefused, match="findings file"):
            run.run()
        assert started == []


def test_a_line_without_a_list_stops_the_run(runner, tmp_path, policy, started):
    findings = policy / "findings.md"
    findings.write_text(f"Required import: {INCOME}\n")
    run = _serial(runner, tmp_path, policy, [_row()], review_findings=[str(findings)])
    with pytest.raises(runner.StartRefused, match="findings file"):
        run.run()
    assert started == []


def test_a_findings_file_that_changes_after_the_start_aborts(
    runner, tmp_path, policy, started, monkeypatch
):
    findings = policy / "findings.md"
    findings.write_text("Use the income rule.\n")
    run = _serial(runner, tmp_path, policy, [_row()], review_findings=[str(findings)])
    monkeypatch.setattr(
        run,
        "help_preflight",
        lambda: findings.write_text(f"Required import: {INCOME}\n"),
    )
    assert run.run() == runner.EXIT_ABORTED
    assert started == []
    assert "findings file" in (tmp_path / "out" / "ABORTED").read_text()
    assert not list((tmp_path / "out").glob("units/*/attempt-*"))


def test_the_automatic_feedback_file_is_not_compared(
    runner, tmp_path, policy, monkeypatch
):
    """The runner's own copy of validator messages states no list."""

    run = _serial(runner, tmp_path, policy, [_row(INCOME)])
    monkeypatch.setattr(
        run,
        "state_for",
        lambda _unit: {"model_attempts": 1, "feedback": {"content": "x"}},
    )
    plan = run.plan_attempt(_row(INCOME))
    assert len(plan["review_findings"]) == 1
    assert plan["authored_findings"] == []
    assert _passed(plan["cmd"]) == [INCOME]


@pytest.mark.parametrize("which", ["serial", "parallel"])
def test_a_runtime_without_the_flag_is_refused_only_for_a_list(
    runner, parallel, tmp_path, policy, monkeypatch, which
):
    run = _serial(runner, tmp_path, policy, [_row()])
    run.cfg["policy_repo_path"] = str(policy)
    command = runner.build_command(run.cfg, "x", tmp_path, "0" * 40, ["f"])
    older = "\n".join(f"  {arg} VALUE" for arg in command if arg.startswith("--"))
    run.root.mkdir()
    if which == "parallel":
        controller = parallel.ParallelRunner.__new__(parallel.ParallelRunner)
        controller.views = [run]
        controller.root = run.root
        controller.args = run.args
    else:
        controller = run
    controller.fake = None
    controller.args.skip_help_preflight = False
    controller.pins = {"engine_ref": "0" * 40}
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_args, **_kwargs: types.SimpleNamespace(
            returncode=0, stdout=older, stderr=""
        ),
    )
    controller.units = [_row()]
    controller.help_preflight()
    controller.units = [_row(), _row(INCOME)]
    with pytest.raises(runner.StartRefused, match=FLAG):
        controller.help_preflight()


def test_a_parallel_worker_passes_and_records_the_list(
    runner, parallel, tmp_path, policy, started
):
    """A worker runs the serial attempt on its own worktree of the policy repo."""

    base = _serial(runner, tmp_path, policy, [_row(INCOME)])
    base.unit_info = {CITATION: runner.main_module_info(_row(INCOME), str(policy))}
    base.pins = {"engine_ref": "0" * 40}
    base.augment_row = lambda _view, _row: None
    view = parallel.WorkerView(base, 1, base.cfg)
    view.root.mkdir()
    result = parallel.R.Runner.run_attempt(view, _row(INCOME))
    assert _passed(started[0]) == [INCOME]
    assert [used["path"] for used in result["required_imports_used"]] == [INCOME]
    (policy / "findings.md").write_text(f"Required import: {SPACED}\n")
    base.cfg["review_findings"] = [str(policy / "findings.md")]
    with pytest.raises(runner.RequiredImportsError, match="findings file"):
        parallel.R.Runner.run_attempt(view, _row(INCOME))
    assert len(started) == 1
