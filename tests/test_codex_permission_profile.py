"""The model's commands read only the work folder (Codex permission profile).

The sandbox modes alone (`read-only`, `workspace-write`) let a command the
model runs read any file on the disk: the policy checkouts, the corpus, the
module a route-N re-encode replaces, and the login file. The profile denies
the home folder, the Codex home and the login file, and gives the work folder
back by path.

The last two tests run the real runners end to end with a real Codex binary
(AXIOM_ENCODE_TEST_CODEX_BIN, macOS) against a local mock of the Responses
API that asks for one shell command: no model is called. They prove the
profile holds under `codex exec`, which drops it when the mode comes from
`-s` / `--sandbox`.
"""

import json
import os
import pwd
import shutil
import subprocess
import sys
import threading
import tomllib
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from axiom_encode import codex_cli
from axiom_encode.harness import backends, evals

from .test_codex_prompt_stdin import _install_fake_codex

_PROFILE = codex_cli.CODEX_PERMISSION_PROFILE


def _parse(args: list[str]) -> tuple[str, dict[str, str]]:
    """The mode and the filesystem table from ``codex_sandbox_args`` output."""
    assert args[0::2] == ["-c", "-c", "-c"]
    mode_key, mode = args[1].split("=", 1)
    assert mode_key == "sandbox_mode"
    assert args[3] == f'default_permissions="{_PROFILE}"'
    key, value = args[5].split("=", 1)
    assert key == f"permissions.{_PROFILE}.filesystem"
    return json.loads(mode), tomllib.loads(f"t = {value}")["t"]


def _from_argv(argv: list[str]) -> tuple[str, dict[str, str]]:
    assert "-s" not in argv and "--sandbox" not in argv
    start = argv.index(f'default_permissions="{_PROFILE}"') - 3
    return _parse(argv[start : start + 6])


def _real(path: Path) -> str:
    return os.path.realpath(path)


@pytest.fixture
def home(tmp_path, monkeypatch):
    folder = tmp_path / "home"
    folder.mkdir()
    monkeypatch.setattr(codex_cli, "account_home", lambda: folder)
    return folder


def test_read_only_profile_denies_home_and_codex_home(tmp_path, home):
    work = home / "runs" / "workspace"
    work.mkdir(parents=True)
    codex_home = tmp_path / "codex-home"

    mode, table = _parse(
        codex_cli.codex_sandbox_args("read-only", work, codex_home=codex_home)
    )

    assert mode == "read-only"
    assert table[":root"] == "read"
    assert table[_real(home)] == "none"
    assert table[_real(codex_home)] == "none"
    assert table[_real(codex_home / "auth.json")] == "none"
    assert table[_real(codex_home / "tmp")] == "read"
    assert table[_real(codex_home / "shell_snapshots")] == "read"
    assert table[_real(work)] == "read"
    assert "write" not in table.values()


def test_workspace_write_profile_keeps_the_mode_writable_roots(tmp_path, home):
    work = home / "out"
    work.mkdir()

    mode, table = _parse(
        codex_cli.codex_sandbox_args(
            "workspace-write", work, codex_home=tmp_path / "ch"
        )
    )

    assert mode == "workspace-write"
    writable = {key for key, value in table.items() if value == "write"}
    assert writable == {_real(work), ":tmpdir", ":slash_tmp"}
    for name in (".git", ".codex", ".agents"):
        assert table[os.path.join(_real(work), name)] == "read"


def test_other_modes_pass_through_unchanged(tmp_path):
    args = codex_cli.codex_sandbox_args(
        "danger-full-access", tmp_path, codex_home=tmp_path
    )
    assert args == ["--sandbox", "danger-full-access"]


def test_the_codex_executable_folder_stays_readable(tmp_path, home):
    tools = home / ".local" / "bin"
    tools.mkdir(parents=True)
    codex = tools / "codex"
    codex.write_text("")
    _mode, table = _parse(
        codex_cli.codex_sandbox_args(
            "read-only",
            tmp_path,
            codex_home=tmp_path / "ch",
            codex_executable=str(codex),
        )
    )
    assert table[_real(tools)] == "read"


def test_a_codex_executable_in_the_home_root_does_not_reopen_home(tmp_path, home):
    codex = home / "codex"
    codex.write_text("")
    _mode, table = _parse(
        codex_cli.codex_sandbox_args(
            "read-only",
            tmp_path,
            codex_home=tmp_path / "ch",
            codex_executable=str(codex),
        )
    )
    assert table[_real(home)] == "none"


def test_sandbox_executable_resolves_links_outside_the_trusted_runtime(
    tmp_path, monkeypatch
):
    real = tmp_path / "pkg" / "v1" / "codex"
    real.parent.mkdir(parents=True)
    real.write_text("")
    (tmp_path / "pkg" / "current").symlink_to(real.parent)
    link = tmp_path / "bin" / "codex"
    link.parent.mkdir()
    link.symlink_to(tmp_path / "pkg" / "current" / "codex")
    monkeypatch.delenv("AXIOM_ENCODE_TRUSTED_RUNTIME", raising=False)
    assert codex_cli.codex_sandbox_executable(str(link)) == os.path.realpath(real)
    monkeypatch.setenv("AXIOM_ENCODE_TRUSTED_RUNTIME", "1")
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "supervisor-home"))
    assert codex_cli.codex_sandbox_executable(str(link)) == str(link)


def test_profile_never_denies_the_root_or_the_work_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(codex_cli, "account_home", lambda: Path("/"))
    work = tmp_path / "w"
    work.mkdir()
    _mode, table = _parse(
        codex_cli.codex_sandbox_args(
            "read-only", work, codex_home=tmp_path / "ch", deny=(work, Path("/"))
        )
    )
    assert table[":root"] == "read"
    assert "/" not in table
    assert table[_real(work)] == "read"


def test_profile_paths_survive_quotes_and_non_ascii(tmp_path, home):
    work = tmp_path / 'wörk "q" \\ x'
    work.mkdir()
    _mode, table = _parse(
        codex_cli.codex_sandbox_args("read-only", work, codex_home=tmp_path / "c")
    )
    assert table[_real(work)] == "read"


def test_account_home_comes_from_the_user_database_not_home(monkeypatch, tmp_path):
    """The supervisor sets HOME to the trusted Python runtime; that stays readable."""
    runtime = tmp_path / "trusted-python"
    runtime.mkdir()
    monkeypatch.setenv("HOME", str(runtime))
    assert codex_cli.account_home() == Path(pwd.getpwuid(os.getuid()).pw_dir)
    _mode, table = _parse(
        codex_cli.codex_sandbox_args("read-only", tmp_path, codex_home=tmp_path / "c")
    )
    assert table[str(codex_cli.account_home())] == "none"
    assert str(runtime) not in table and _real(runtime) not in table


def _eval_workspace_in(folder: Path) -> evals.EvalWorkspace:
    root = folder / "_eval_workspaces" / "codex-test" / "unit" / "workspace"
    root.mkdir(parents=True)
    (root / "source.txt").write_text("inside\n")
    return evals.EvalWorkspace(
        root=root,
        source_text_file=root / "source.txt",
        manifest_file=root / "manifest.json",
    )


def test_eval_codex_command_carries_the_profile(tmp_path, home, monkeypatch):
    fake, record_path = _install_fake_codex(tmp_path)
    workspace = _eval_workspace_in(home / "runs")
    source_home = tmp_path / "supervisor-codex-home"
    source_home.mkdir()
    monkeypatch.setenv("CODEX_HOME", str(source_home))
    monkeypatch.setattr(evals, "resolve_codex_cli", lambda: str(fake))
    monkeypatch.setattr(evals, "_codex_prompt_timeouts", lambda _: (60, 30))

    response = evals._run_codex_prompt_eval(
        evals.parse_runner_spec("codex:test-model"), workspace, "Encode."
    )

    assert response.error is None
    argv = json.loads(record_path.read_text())["argv"]
    assert argv[-1] == "-"
    mode, table = _from_argv(argv)
    assert mode == "read-only"
    assert table[_real(workspace.root)] == "read"
    assert table[_real(workspace.root.parent)] == "read"
    assert table[_real(workspace.root.parent / "withheld-context")] == "none"
    assert table[_real(source_home)] == "none"
    assert table[_real(home)] == "none"
    denied_logins = [key for key, value in table.items() if key.endswith("/auth.json")]
    assert denied_logins and all(table[key] == "none" for key in denied_logins)


def test_backend_codex_command_carries_the_profile(tmp_path, home, monkeypatch):
    fake, record_path = _install_fake_codex(tmp_path)
    monkeypatch.setattr(backends, "resolve_codex_cli", lambda: str(fake))
    # The backend's child environment has no CODEX_HOME, so Codex uses
    # $HOME/.codex of that environment; that is the home the profile denies.
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "ignored"))
    monkeypatch.setattr(
        backends,
        "scrub_attestation_signing_keys",
        lambda: {"HOME": str(tmp_path / "env-home"), "LANG": "C.UTF-8"},
    )
    work = home / "work"
    work.mkdir()

    output, returncode = backends.CodexCLIBackend()._run_codex_exec(
        "Encode.", "gpt-test", 60, work
    )

    assert returncode == 0, output[:500]
    mode, table = _from_argv(json.loads(record_path.read_text())["argv"])
    assert mode == "workspace-write"
    assert table[_real(work)] == "write"
    codex_home = tmp_path / "env-home" / ".codex"
    assert table[_real(codex_home)] == "none"
    assert table[_real(codex_home / "auth.json")] == "none"


# --- End to end with a real Codex binary and a local mock of the Responses API.

_REAL_CODEX = os.environ.get("AXIOM_ENCODE_TEST_CODEX_BIN")
_needs_real_codex = pytest.mark.skipif(
    not _REAL_CODEX or sys.platform != "darwin",
    reason="needs a real Codex 0.159+ binary (AXIOM_ENCODE_TEST_CODEX_BIN) on macOS",
)


class _MockResponses:
    """Answers the first request with one shell call, then a final message."""

    def __init__(self, command: str):
        self.outputs: list[str] = []
        mock = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                results = [
                    item.get("output")
                    for item in body.get("input") or []
                    if item.get("type") == "function_call_output"
                ]
                mock.outputs.extend(str(result) for result in results)
                tools = [tool.get("name") for tool in body.get("tools") or []]
                if results:
                    item = {
                        "type": "message",
                        "role": "assistant",
                        "id": "msg_1",
                        "content": [{"type": "output_text", "text": "done"}],
                    }
                elif "exec_command" in tools:
                    item = _call("exec_command", {"cmd": command})
                else:
                    item = _call("shell", {"command": ["/bin/zsh", "-lc", command]})
                events = [
                    {"type": "response.created", "response": {"id": "r"}},
                    {"type": "response.output_item.done", "item": item},
                    {
                        "type": "response.completed",
                        "response": {
                            "id": "r",
                            "status": "completed",
                            "output": [item],
                            "usage": {
                                "input_tokens": 1,
                                "output_tokens": 1,
                                "total_tokens": 2,
                            },
                        },
                    },
                ]
                payload = "".join(
                    f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def provider_args(self) -> list[str]:
        url = f"http://127.0.0.1:{self.server.server_port}/v1"
        return [
            "-c",
            'model_provider="axiom_test_mock"',
            "-c",
            f'model_providers.axiom_test_mock={{name="mock",base_url="{url}",'
            'wire_api="responses"}',
        ]

    def close(self):
        self.server.shutdown()


def _call(name: str, arguments: dict) -> dict:
    return {
        "type": "function_call",
        "id": "fc_1",
        "call_id": "call_1",
        "name": name,
        "arguments": json.dumps(arguments),
    }


def _with_mock_provider(argv: list[str], mock: _MockResponses) -> list[str]:
    assert argv[-1] == "-"
    return [_REAL_CODEX, *argv[1:-1], *mock.provider_args(), "-"]


@_needs_real_codex
def test_real_eval_encode_cannot_read_outside_the_workspace(
    tmp_path, home, monkeypatch
):
    """Known bad, end to end: the eval runner's own command line under `exec`."""
    workspace = _eval_workspace_in(home / "runs")
    (home / "checkout").mkdir()
    (home / "checkout" / "replaced.yaml").write_text("outside\n")
    withheld = workspace.root.parent / "withheld-context"
    withheld.mkdir()
    (withheld / "held.yaml").write_text("withheld\n")
    source_home = tmp_path / "source-codex-home"
    source_home.mkdir()
    (source_home / "auth.json").write_text('{"token": "not-a-real-credential"}\n')
    monkeypatch.setenv("CODEX_HOME", str(source_home))
    monkeypatch.setattr(evals, "resolve_codex_cli", lambda: _REAL_CODEX)
    monkeypatch.setattr(evals, "_codex_prompt_timeouts", lambda _: (120, 120))
    mock = _MockResponses(
        "cat source.txt; echo work=$?; "
        f"cat {home / 'checkout' / 'replaced.yaml'}; echo checkout=$?; "
        "cat ../withheld-context/held.yaml; echo withheld=$?; "
        'cat "$CODEX_HOME/auth.json"; echo login=$?; '
        "ls -la >/dev/null; echo list=$?"
    )
    real_popen = subprocess.Popen

    def popen(argv, **kwargs):
        return real_popen(_with_mock_provider(argv, mock), **kwargs)

    monkeypatch.setattr(evals.subprocess, "Popen", popen)
    try:
        evals._run_codex_prompt_eval(
            evals.parse_runner_spec("codex:test-model"), workspace, "Encode."
        )
    finally:
        mock.close()

    output = "\n".join(mock.outputs)
    assert "inside" in output and "work=0" in output
    assert "checkout=1" in output and "outside" not in output
    assert "withheld=1" in output and "withheld\n" not in output
    assert "login=1" in output and "not-a-real-credential" not in output
    assert "list=0" in output


@_needs_real_codex
def test_real_backend_encode_writes_only_the_work_folder(tmp_path, home, monkeypatch):
    """Known bad, end to end: the backend's workspace-write command under `exec`."""
    work = home / "out"
    work.mkdir()
    # The backend runs without --skip-git-repo-check: its output folder is in
    # a policy checkout.
    subprocess.run(["git", "init", "-q", str(work)], check=True)
    codex_home = tmp_path / "env-home" / ".codex"
    codex_home.mkdir(parents=True)
    (codex_home / "auth.json").write_text('{"token": "not-a-real-credential"}\n')
    # The scrubbed environment's HOME is /nonexistent outside the trusted
    # runtime, where Codex cannot start; give the child a usable one.
    monkeypatch.setattr(
        backends,
        "scrub_attestation_signing_keys",
        lambda: {
            "HOME": str(tmp_path / "env-home"),
            "LANG": "C.UTF-8",
            "PATH": "/usr/bin:/bin",
        },
    )
    monkeypatch.setattr(backends, "resolve_codex_cli", lambda: _REAL_CODEX)
    mock = _MockResponses(
        "echo rule > rule.yaml; echo work=$?; "
        "cat <<EOF\nheredoc\nEOF\n"
        f"echo x > {home / 'beside.txt'}; echo beside=$?; "
        "echo x > .git/hook; echo git=$?; "
        f"cat {codex_home / 'auth.json'}; echo login=$?"
    )
    real_run = subprocess.run

    def run(argv, **kwargs):
        return real_run(_with_mock_provider(argv, mock), **kwargs)

    monkeypatch.setattr(backends.subprocess, "run", run)
    try:
        result = backends.CodexCLIBackend()._run_codex_exec(
            "Encode.", "test-model", 120, work
        )
    finally:
        mock.close()

    output = "\n".join(mock.outputs)
    assert "work=0" in output, result[0][-800:]
    assert (work / "rule.yaml").read_text() == "rule\n"
    assert "heredoc" in output
    assert "beside=1" in output and not (home / "beside.txt").exists()
    assert "git=1" in output and not (work / ".git" / "hook").exists()
    assert "login=1" in output and "not-a-real-credential" not in output


@_needs_real_codex
def test_real_backend_encode_starts_a_codex_linked_from_the_home_folder(
    tmp_path, home, monkeypatch
):
    """A local Codex such as ~/.local/bin/codex -> ~/.codex/packages/current/...

    Codex starts itself again inside the sandbox; started by the link, a
    denied hop of the link stops the whole session."""
    package = home / ".codex" / "packages" / "v1"
    package.mkdir(parents=True)
    shutil.copy2(_REAL_CODEX, package / "codex")
    (home / ".codex" / "packages" / "current").symlink_to(package)
    link = home / ".local" / "bin" / "codex"
    link.parent.mkdir(parents=True)
    link.symlink_to(home / ".codex" / "packages" / "current" / "codex")
    work = home / "out"
    work.mkdir()
    subprocess.run(["git", "init", "-q", str(work)], check=True)
    (tmp_path / "env-home").mkdir()
    monkeypatch.delenv("AXIOM_ENCODE_TRUSTED_RUNTIME", raising=False)
    monkeypatch.setattr(
        backends,
        "scrub_attestation_signing_keys",
        lambda: {
            "HOME": str(tmp_path / "env-home"),
            "LANG": "C.UTF-8",
            "PATH": "/usr/bin:/bin",
        },
    )
    monkeypatch.setattr(backends, "resolve_codex_cli", lambda: str(link))
    mock = _MockResponses("echo rule > rule.yaml; echo work=$?")
    real_run = subprocess.run
    seen = []

    def run(argv, **kwargs):
        seen.append(argv[0])
        return real_run([argv[0], *_with_mock_provider(argv, mock)[1:]], **kwargs)

    monkeypatch.setattr(backends.subprocess, "run", run)
    try:
        result = backends.CodexCLIBackend()._run_codex_exec(
            "Encode.", "test-model", 120, work
        )
    finally:
        mock.close()

    assert seen == [os.path.realpath(package / "codex")]
    assert "work=0" in "\n".join(mock.outputs), result[0][-800:]
    assert (work / "rule.yaml").read_text() == "rule\n"
