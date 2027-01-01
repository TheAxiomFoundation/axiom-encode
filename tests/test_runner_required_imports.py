"""The local runner's list of required imports per unit."""

import csv
import importlib.util
import inspect
import json
import os
import re
import subprocess
import sys
import types
from hashlib import sha256
from pathlib import Path

import pytest

from axiom_encode import cli
from axiom_encode.constants import RULESPEC_ATOMIC_MODULE_ROOTS
from axiom_encode.harness import evals
from tests.environment_assertions import Names, hides_environment, unset_variable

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

    class Commands(list):
        console = b""

        def before_start(self, argv):
            """What another program does when the encoder starts."""

        def wait(self, timeout=None):
            return 2

    commands, real = Commands(), subprocess.Popen

    @hides_environment
    def popen(argv, *args, **kwargs):
        if argv[0].startswith("/usr/bin/"):
            return real(argv, *args, **kwargs)
        commands.append(argv)
        commands.before_start(argv)
        kwargs["stdout"].write(commands.console)
        kwargs["stdout"].flush()
        return types.SimpleNamespace(wait=commands.wait, returncode=2)

    for name in runner.forbidden_env_names(Names(os.environ)):
        unset_variable(monkeypatch, name)
    monkeypatch.setattr(subprocess, "Popen", popen)
    monkeypatch.setattr(runner.signal, "signal", lambda *_args: None)
    monkeypatch.setattr(
        runner.Runner, "auth_check", lambda *_args: {"ok": True, "problems": []}
    )
    return commands


def _records(tmp_path):
    lines = (tmp_path / "out" / "results.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines]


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
    assert _records(tmp_path)[0]["required_imports_used"] == expected


def test_a_record_without_a_list_is_empty(runner, tmp_path, policy, started):
    _serial(runner, tmp_path, policy, [_row()]).run()
    assert _records(tmp_path)[0]["required_imports_used"] == []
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
    f"The imports that it requires are in {SPACED}.\n": True,
    "The required important limits are in paragraph 2.\n": True,
    f"Required import: {SPACED}\n": False,
    f"Required import: {INCOME}\nRequired import: {SPACED}\n": False,
    f"Required import: {INCOME}\nRequired import: {INCOME}\n": False,
    f"- Required import: {INCOME}\n": False,
    f"required import: {INCOME}\n": False,
    f"**Required imports:** {INCOME}\n": False,
    "Required import:\n": False,
    f"Required import(s): {SPACED}\n": False,
    f"Required imports for this unit: {SPACED}\n": False,
    f"**Required** import: {SPACED}\n": False,
    f"Required `import`: {SPACED}\n": False,
    f"_Required_ import {SPACED}\n": False,
    f"Note: Required import: {SPACED}\n": False,
    f"| Required import | {SPACED} |\n": False,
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
    controller.state_for = lambda _unit: {"terminal": False}
    controller.args.skip_help_preflight = False
    controller.pins = {"engine_ref": "0" * 40}
    monkeypatch.setattr(
        subprocess,
        "run",
        hides_environment(
            lambda *_args, **_kwargs: types.SimpleNamespace(
                returncode=0, stdout=older, stderr=""
            )
        ),
    )
    controller.units = [_row()]
    controller.help_preflight()
    controller.units = [_row(), _row(INCOME)]
    with pytest.raises(runner.StartRefused, match=FLAG):
        controller.help_preflight()


def test_a_findings_file_of_the_feedback_folder_is_checked(
    runner, tmp_path, policy, started
):
    folder = policy / "feedback"
    folder.mkdir()
    (folder / f"{runner.slugify(CITATION)}.md").write_text(
        f"Required import: {SPACED}\n"
    )
    run = _serial(runner, tmp_path, policy, [_row(INCOME)], feedback_dir=str(folder))
    with pytest.raises(runner.StartRefused, match="findings file"):
        run.run()
    assert started == []


def test_a_finished_unit_does_not_need_its_list(runner, tmp_path, policy, monkeypatch):
    """Its module can be gone, and the runtime can lack the flag."""

    rows = [_row("us-zz/policies/agency/gone.yaml")]
    run = _serial(runner, tmp_path, policy, rows)
    run.units = rows
    monkeypatch.setattr(run, "log", lambda _line: None)
    assert run.any_required_imports() is True
    with pytest.raises(runner.StartRefused, match="0644 file at HEAD"):
        run.preflight(report_only=False)
    run.rows = [{"citation": CITATION, "attempt": 1, "outcome": runner.CLEAN}]
    assert run.any_required_imports() is False
    run.preflight(report_only=False)


def test_the_hash_is_that_of_the_file_before_the_start(
    runner, tmp_path, policy, started
):
    before = sha256((policy / INCOME).read_bytes()).hexdigest()
    started.before_start = lambda _argv: (policy / INCOME).write_text("changed\n")
    _serial(runner, tmp_path, policy, [_row(INCOME)]).run()
    record = _records(tmp_path)[0]
    assert record["required_imports_used"] == [{"path": INCOME, "sha256": before}]


def test_a_reviewer_message_sets_no_list(
    runner, tmp_path, policy, started, monkeypatch
):
    """An attempt with the runner's own feedback file starts with the unit's list."""

    run = _serial(runner, tmp_path, policy, [_row(INCOME)])
    run.pins = {"engine_ref": "0" * 40}
    run.unit_info = {CITATION: runner.main_module_info(_row(INCOME), str(policy))}
    run.root.mkdir()
    content = f"Required import: {SPACED}\n"
    feedback = {
        "content": content,
        "sha256": sha256(content.encode()).hexdigest(),
        "source_attempt": 1,
        "finding_ids": [],
    }
    monkeypatch.setattr(
        run, "state_for", lambda _unit: {"model_attempts": 1, "feedback": feedback}
    )
    run.run_attempt(_row(INCOME))
    assert _passed(started[0]) == [INCOME]


def test_a_near_column_name_is_refused(runner, tmp_path, policy, started):
    row = {**_row(), "required import": INCOME}
    with pytest.raises(runner.StartRefused, match="must be named"):
        _serial(runner, tmp_path, policy, [row]).run()
    assert started == []


REFUSALS = [
    f"ValueError: Unavailable required import: {INCOME}: contains the source",
    "ValueError: Unavailable required import: us-zz/statutes/401.yaml: x",
    "ValueError: Cannot fit required import us-zz/statutes/429.yaml (9 chars)",
    f"required import is not a tracked regular 0644 RuleSpec: {INCOME}",
]


@pytest.mark.parametrize("message", REFUSALS)
def test_a_refusal_by_the_encoder_aborts_with_its_message(
    runner, tmp_path, policy, started, message
):
    started.console = f"Traceback (most recent call last):\n{message}\n".encode()
    run = _serial(runner, tmp_path, policy, [_row(INCOME)])
    assert run.run() == runner.EXIT_ABORTED
    record = _records(tmp_path)[0]
    assert (record["outcome"], record["infra_kind"]) == (
        "infra_error",
        "required_import",
    )
    reason = (tmp_path / "out" / "ABORTED").read_text()
    assert message.removeprefix("ValueError: ") in reason and len(started) == 1


def test_a_login_error_stays_a_login_error(runner, tmp_path, policy, started):
    started.console = b"401 Unauthorized\n"
    _serial(runner, tmp_path, policy, [_row(INCOME)]).run()
    record = _records(tmp_path)[0]
    assert record["infra_kind"] == "auth"


def test_the_messages_are_those_of_the_encoder(runner):
    """Each message of the encoder about a listed module is read as a refusal."""

    found = []
    for module in (evals, cli):
        source = Path(module.__file__).read_text(encoding="utf-8")
        found += re.findall(
            r'raise ValueError\(\s*f?"([^"]*required import[^"]*)"', source
        )
    assert len(found) >= 8
    # The reader of a listed file puts this label into its own messages.
    label = "required import RuleSpec us-zz/statutes/401.yaml"
    assert 'label=f"required import RuleSpec {relative' in inspect.getsource(cli)
    reader = inspect.getsource(cli.read_bounded_regular_file)
    opened = re.findall(r'f"([^"]*\{label\}[^"]*)"', reader)
    assert len(opened) >= 7
    found += [message.replace("{label}", label) for message in opened]
    for message in found:
        # A placeholder stands for a path.
        line = re.sub(r"\{[^}]*\}", "us-zz/statutes/401.yaml", message)
        for name in (
            "ValueError",
            "axiom_encode.corpus_resolver.UnsafeCorpusPathError",
        ):
            assert runner.required_import_refusal(f"{name}: {line}x\n", 1), message


@pytest.mark.parametrize(
    "line",
    [
        "The module lacks a required import of the income rule.",
        "  error=Unavailable required import: a reviewer wrote this",
        "generalist: required import is not a tracked file",
        "ValueError: the reviewer names a required import that is not used",
    ],
)
def test_other_lines_with_the_words_are_no_refusal(runner, line):
    assert runner.required_import_refusal(f"{line}\nRuntimeError: x\n", 1) is None


def test_a_refusal_needs_a_failed_run_without_a_run_id(runner):
    assert runner.required_import_refusal(REFUSALS[0], 1)
    assert runner.required_import_refusal(REFUSALS[0], 0) is None
    assert runner.required_import_refusal(REFUSALS[0], None) is None
    assert runner.required_import_refusal(f"run_id=abc\n{REFUSALS[0]}", 1) is None


def test_a_unit_without_a_list_has_no_import_refusal(runner, tmp_path, policy, started):
    started.console = f"{REFUSALS[0]}\n".encode()
    _serial(runner, tmp_path, policy, [_row()]).run()
    assert _records(tmp_path)[0]["infra_kind"] == "setup"


def test_an_attempt_with_a_database_row_is_no_import_refusal(
    runner, tmp_path, policy, started, monkeypatch
):
    started.console = f"{REFUSALS[0]}\n".encode()
    run = _serial(runner, tmp_path, policy, [_row(INCOME)])
    monkeypatch.setattr(runner, "read_db_row", lambda *_args: {"outcome": {}})
    run.run()
    assert _records(tmp_path)[0]["infra_kind"] != "required_import"


@pytest.mark.parametrize("cause", ["timeout", "interrupt"])
def test_a_cut_off_attempt_is_no_import_refusal(
    runner, tmp_path, policy, started, monkeypatch, cause
):
    started.console = f"{REFUSALS[0]}\n".encode()
    run = _serial(runner, tmp_path, policy, [_row(INCOME)])

    def wait(timeout=None):
        if cause == "interrupt":
            run.interrupted = True
        else:
            clock.append(10**9)
        raise subprocess.TimeoutExpired("encoder", timeout)

    clock, real = [], runner.time.monotonic
    monkeypatch.setattr(started, "wait", wait)
    monkeypatch.setattr(runner.time, "monotonic", lambda: real() + sum(clock))
    monkeypatch.setattr(run, "kill_group", lambda _proc: None)
    run.run()
    record = _records(tmp_path)[0]
    expected = {"timeout": "timeout", "interrupt": "interrupted"}[cause]
    assert (record["outcome"], record["infra_kind"]) == (expected, None)


def test_a_usage_limit_stays_a_usage_limit(
    runner, tmp_path, policy, started, monkeypatch
):
    started.console = b"You've hit your usage limit.\n"
    run = _serial(runner, tmp_path, policy, [_row(INCOME)])
    # The run would wait for the limit to end. It stops here instead.
    monkeypatch.setattr(run, "sleep", lambda *_args: setattr(run, "interrupted", True))
    run.run()
    assert _records(tmp_path)[0]["outcome"] == "rate_limited"


def test_a_listed_file_must_be_in_the_worktree(runner, tmp_path, policy, started):
    (policy / INCOME).rename(policy / "moved.yaml")
    with pytest.raises(runner.StartRefused, match="missing in the policy repo"):
        _serial(runner, tmp_path, policy, [_row(INCOME)]).run()
    assert started == []


def _worklist(tmp_path, text):
    path = tmp_path / "list.csv"
    path.write_text(text)
    return str(path)


def test_a_row_with_too_many_cells_is_refused(runner, tmp_path):
    header = "citation_path,required_imports\n"
    text = f"{header}{CITATION},{INCOME}\n{CITATION}x,{INCOME},{SPACED}\n"
    with pytest.raises(runner.StartRefused, match="line 3 has 3 cells for 2 columns"):
        runner.load_worklist(_worklist(tmp_path, text))
    quoted = f'{header}{CITATION},"{INCOME},{SPACED}"\n'
    rows = runner.load_worklist(_worklist(tmp_path, quoted))
    assert rows[0]["required_imports"] == f"{INCOME},{SPACED}"
    assert runner.load_worklist(_worklist(tmp_path, f"{header}{CITATION},{INCOME},\n"))


def test_a_worklist_without_the_citation_column_is_refused(runner, tmp_path):
    for text in ("", "\nx,y\n", "a,b\nx,y,z\n"):
        with pytest.raises(runner.StartRefused, match="no 'citation_path' column"):
            runner.load_worklist(_worklist(tmp_path, text))


def test_a_column_twice_in_the_header_is_refused(runner, tmp_path):
    text = f"citation_path,required_imports,required_imports\n{CITATION},{INCOME},\n"
    with pytest.raises(runner.StartRefused, match="more than once.*required_imports"):
        runner.load_worklist(_worklist(tmp_path, text))


@pytest.fixture
def parallel_run(runner, parallel, tmp_path, policy, started, monkeypatch):
    """Start a parallel run in this process. It looks at no other process."""

    monkeypatch.setattr(parallel, "user_tmp_base", lambda: str(tmp_path / "user-tmp"))
    monkeypatch.setattr(parallel, "process_table", dict)
    monkeypatch.setattr(parallel.ParallelRunner, "layout_problems", lambda _self: [])

    @hides_environment
    def start(rows, workers=1, **cfg):
        config = _serial(runner, tmp_path, policy, rows, **cfg).cfg
        args = parallel.parse_args(
            ["--fake-encoder", "fake", "--gap-seconds", "0", "--workers", str(workers)]
        )
        return parallel.ParallelRunner(config, args)

    return start


def _commit(policy, path, text):
    (policy / path).parent.mkdir(parents=True, exist_ok=True)
    (policy / path).write_text(text)
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    git = ["/usr/bin/git", "-C", str(policy)]
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, *identity, "commit", "-q", "-m", "y"], check=True)


def test_a_parallel_worker_uses_its_own_worktree(
    tmp_path, policy, started, parallel_run
):
    """The file in the main checkout changes after the start; the worker's does not."""

    _commit(policy, INCOME, "format: rulespec/v1\nrules: []\n")
    digest = sha256((policy / INCOME).read_bytes()).hexdigest()
    run = parallel_run([_row(INCOME)])
    run.help_preflight = lambda: (policy / INCOME).write_text("changed\n")
    run.run()
    assert _passed(started[0]) == [INCOME]
    record = _records(tmp_path)[0]
    assert record["required_imports_used"] == [{"path": INCOME, "sha256": digest}]


def test_a_parallel_run_aborts_on_a_refusal_by_the_encoder(
    runner, tmp_path, policy, started, parallel_run
):
    _commit(policy, INCOME, "format: rulespec/v1\nrules: []\n")
    started.console = f"{REFUSALS[1]}\n".encode()
    assert parallel_run([_row(INCOME)]).run() == runner.EXIT_ABORTED
    reason = (tmp_path / "out" / "ABORTED").read_text()
    assert "refused a required import" in reason and len(started) == 1


def test_a_parallel_run_aborts_when_a_findings_file_changes(
    runner, tmp_path, policy, started, parallel_run
):
    _commit(policy, "findings.md", "Use the income rule.\n")
    other = CITATION.replace("block-2", "block-3")
    rows = [
        _row(INCOME),
        _row(INCOME, citation_path=other, target_path=TARGET.replace("-2", "-3")),
    ]
    run = parallel_run(rows, review_findings=[str(policy / "findings.md")])
    run.help_preflight = lambda: (policy / "findings.md").write_text(
        f"Required import: {SPACED}\n"
    )
    assert run.run() == runner.EXIT_ABORTED
    assert started == []
    assert "findings file" in (tmp_path / "out" / "ABORTED").read_text()
    assert run.cleanup_report["sibling_overlay_files_left"] == []
    assert all(item["removed"] for item in run.cleanup_report["worktrees"])
