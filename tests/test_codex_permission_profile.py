"""The model's commands read only the work folder (Codex permission profile).

The sandbox modes alone (`read-only`, `workspace-write`) let a command the
model runs read any file on the disk: the policy checkouts, the corpus, the
module a route-N re-encode replaces, and the login file. The profile denies
the home folder and the login file and gives the work folder back by path.
"""

import json
import os
import pwd
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from axiom_encode import codex_cli
from axiom_encode.harness import backends, evals

from .test_codex_prompt_stdin import _eval_workspace, _install_fake_codex


def _table(args: list[str]) -> dict[str, str]:
    assert args[0] == "-c" and args[2] == "-c"
    assert args[1] == f'default_permissions="{codex_cli.CODEX_PERMISSION_PROFILE}"'
    key, value = args[3].split("=", 1)
    assert key == f"permissions.{codex_cli.CODEX_PERMISSION_PROFILE}.filesystem"
    return tomllib.loads(f"t = {value}")["t"]


def test_profile_denies_home_and_named_paths_and_keeps_the_work_folder(
    tmp_path, monkeypatch
):
    home = tmp_path / "home"
    work = home / "runs" / "workspace"
    codex_home = tmp_path / "codex-home"
    for folder in (work, codex_home):
        folder.mkdir(parents=True)
    monkeypatch.setattr(codex_cli, "account_home", lambda: home)

    table = _table(
        codex_cli.codex_permission_profile_args(
            work,
            writable=False,
            deny=(codex_home / "auth.json",),
            keep_readable=(codex_home,),
        )
    )

    real = os.path.realpath
    assert table[":root"] == "read"
    assert table[real(home)] == "none"
    assert table[real(codex_home / "auth.json")] == "none"
    assert table[real(codex_home)] == "read"
    assert table[real(work)] == "read"
    assert "write" not in table.values()


def test_profile_gives_write_only_to_the_work_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(codex_cli, "account_home", lambda: tmp_path)
    work = tmp_path / "out"
    work.mkdir()
    table = _table(codex_cli.codex_permission_profile_args(work, writable=True))
    writable = {k for k, v in table.items() if v == "write"}
    assert writable == {os.path.realpath(work), ":tmpdir", ":slash_tmp"}


def test_profile_never_denies_the_root_or_the_work_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(codex_cli, "account_home", lambda: Path("/"))
    work = tmp_path / "w"
    work.mkdir()
    table = _table(
        codex_cli.codex_permission_profile_args(
            work, writable=False, deny=(work, Path("/"))
        )
    )
    expected = {p: "read" for p in {str(work), os.path.realpath(work)}}
    assert table == {":root": "read", **expected}


def test_profile_paths_survive_quotes_and_non_ascii(tmp_path, monkeypatch):
    monkeypatch.setattr(codex_cli, "account_home", lambda: tmp_path / "h")
    work = tmp_path / 'wörk "q" \\ x'
    work.mkdir()
    table = _table(codex_cli.codex_permission_profile_args(work, writable=False))
    assert table[os.path.realpath(work)] == "read"


def test_account_home_comes_from_the_user_database_not_home(monkeypatch, tmp_path):
    """The supervisor sets HOME to the trusted Python runtime; that stays readable."""
    runtime = tmp_path / "trusted-python"
    runtime.mkdir()
    monkeypatch.setenv("HOME", str(runtime))
    assert codex_cli.account_home() == Path(pwd.getpwuid(os.getuid()).pw_dir)
    work = tmp_path / "w"
    work.mkdir()
    table = _table(codex_cli.codex_permission_profile_args(work, writable=False))
    assert table[str(codex_cli.account_home())] == "none"
    assert str(runtime) not in table and os.path.realpath(runtime) not in table


def _argv(record_path: Path) -> list[str]:
    return json.loads(record_path.read_text())["argv"]


def test_eval_codex_command_carries_the_profile(tmp_path, monkeypatch):
    fake, record_path = _install_fake_codex(tmp_path)
    workspace = _eval_workspace(tmp_path)
    source_home = tmp_path / "supervisor-codex-home"
    source_home.mkdir()
    monkeypatch.setenv("CODEX_HOME", str(source_home))
    monkeypatch.setattr(evals, "resolve_codex_cli", lambda: str(fake))
    monkeypatch.setattr(evals, "_codex_prompt_timeouts", lambda _: (60, 30))

    response = evals._run_codex_prompt_eval(
        evals.parse_runner_spec("codex:test-model"), workspace, "Encode."
    )

    assert response.error is None
    argv = _argv(record_path)
    assert argv[argv.index("-s") + 1] == "read-only"
    assert argv[-1] == "-"
    start = (
        argv.index(f'default_permissions="{codex_cli.CODEX_PERMISSION_PROFILE}"') - 1
    )
    table = _table(argv[start : start + 4])
    assert table[os.path.realpath(workspace.root)] == "read"
    assert table[os.path.realpath(source_home)] == "none"
    assert table[os.path.realpath(codex_cli.account_home())] == "none"
    denied_logins = [
        k for k, v in table.items() if k.endswith("/auth.json") and v == "none"
    ]
    assert denied_logins, table


def test_backend_codex_command_carries_the_profile(tmp_path, monkeypatch):
    fake, record_path = _install_fake_codex(tmp_path)
    monkeypatch.setattr(backends, "resolve_codex_cli", lambda: str(fake))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex-home"))
    work = tmp_path / "work"
    work.mkdir()

    output, returncode = backends.CodexCLIBackend()._run_codex_exec(
        "Encode.", "gpt-test", 60, work
    )

    assert returncode == 0, output[:500]
    argv = _argv(record_path)
    start = (
        argv.index(f'default_permissions="{codex_cli.CODEX_PERMISSION_PROFILE}"') - 1
    )
    table = _table(argv[start : start + 4])
    assert table[os.path.realpath(work)] == "write"
    assert table[os.path.realpath(tmp_path / "codex-home" / "auth.json")] == "none"


_REAL_CODEX = os.environ.get("AXIOM_ENCODE_TEST_CODEX_BIN")


@pytest.mark.skipif(
    not _REAL_CODEX or sys.platform != "darwin",
    reason="needs a real Codex 0.159+ binary (AXIOM_ENCODE_TEST_CODEX_BIN) on macOS",
)
def test_real_codex_sandbox_refuses_a_read_outside_the_work_folder(
    tmp_path, monkeypatch
):
    """Known bad: with the profile, `cat` of a file beside the work folder fails."""
    home = tmp_path / "home"
    work = home / "runs" / "workspace"
    codex_home = tmp_path / "codex-home"
    for folder in (work, codex_home, home / "checkout", tmp_path / "sandbox-home"):
        folder.mkdir(parents=True)
    (work / "context.yaml").write_text("inside\n")
    (home / "checkout" / "replaced.yaml").write_text("outside\n")
    (codex_home / "auth.json").write_text('{"token": "not-a-real-credential"}\n')
    (codex_home / "helper.txt").write_text("helper\n")
    monkeypatch.setattr(codex_cli, "account_home", lambda: home)
    profile = codex_cli.codex_permission_profile_args(
        work,
        writable=False,
        deny=(codex_home / "auth.json",),
        keep_readable=(codex_home,),
    )

    def cat(path: Path, *extra: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                _REAL_CODEX,
                "sandbox",
                "-c",
                'sandbox_mode="read-only"',
                *extra,
                "--",
                "/bin/cat",
                str(path),
            ],
            cwd=work,
            env={**os.environ, "CODEX_HOME": str(tmp_path / "sandbox-home")},
            capture_output=True,
            text=True,
            timeout=60,
        )

    assert cat(home / "checkout" / "replaced.yaml").stdout == "outside\n"  # today
    refused = cat(home / "checkout" / "replaced.yaml", *profile)
    assert refused.returncode != 0 and "outside" not in refused.stdout
    assert cat(work / "context.yaml", *profile).stdout == "inside\n"
    assert cat(codex_home / "helper.txt", *profile).stdout == "helper\n"
    login = cat(codex_home / "auth.json", *profile)
    assert login.returncode != 0 and "not-a-real-credential" not in login.stdout


@pytest.mark.skipif(
    not _REAL_CODEX or sys.platform != "darwin",
    reason="needs a real Codex 0.159+ binary (AXIOM_ENCODE_TEST_CODEX_BIN) on macOS",
)
def test_real_codex_workspace_write_keeps_work_and_temp_writes(tmp_path, monkeypatch):
    """The backend's writable profile: the work folder and a here-document work,
    a write beside the work folder and a read of the login file do not."""
    home = tmp_path / "home"
    work = home / "out"
    codex_home = tmp_path / "codex-home"
    for folder in (work, codex_home, tmp_path / "sandbox-home"):
        folder.mkdir(parents=True)
    (codex_home / "auth.json").write_text('{"token": "not-a-real-credential"}\n')
    monkeypatch.setattr(codex_cli, "account_home", lambda: home)
    profile = codex_cli.codex_permission_profile_args(
        work, writable=True, deny=(codex_home / "auth.json",)
    )
    script = (
        "echo rule > rule.yaml; echo work=$?; "
        "cat <<EOF\nheredoc\nEOF\n"
        f"echo x > {home / 'beside.txt'}; echo beside=$?; "
        f"cat {codex_home / 'auth.json'}; echo login=$?"
    )
    done = subprocess.run(
        [_REAL_CODEX, "sandbox", "-c", 'sandbox_mode="workspace-write"', *profile]
        + ["--", "/bin/zsh", "-c", script],
        cwd=work,
        env={**os.environ, "CODEX_HOME": str(tmp_path / "sandbox-home")},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert "work=0" in done.stdout and (work / "rule.yaml").read_text() == "rule\n"
    assert "heredoc" in done.stdout
    assert "beside=1" in done.stdout and not (home / "beside.txt").exists()
    assert "login=1" in done.stdout and "not-a-real-credential" not in done.stdout
