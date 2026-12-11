"""Reviewer CLI environment for verification-only local runs versus protected runs."""

from __future__ import annotations

import json
import os
import pwd
import signal
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from axiom_encode import codex_cli, signing_broker
from axiom_encode.cli import (
    _print_eval_metrics,
    _review_results_from_eval_metrics,
)
from axiom_encode.cli import main as cli_main
from axiom_encode.codex_cli import CODEX_AUTH_REDACTION
from axiom_encode.harness import validator_pipeline
from axiom_encode.harness.eval_evidence import scrub_attestation_signing_keys
from axiom_encode.toolchain import (
    RuleSpecToolchainError,
    local_corpus_release_verification,
    local_verification_active,
)
from tests.environment_assertions import Names, hides_environment
from tests.release_object_fixtures import TEST_RELEASE_PUBLIC_KEY
from tests.test_cli import _bind_test_corpus_release

# Credential sentinels: none of these names or values may reach a local
# reviewer child.
_AMBIENT_SECRETS = {
    "OPENAI_API_KEY": "sk-ambient-openai",
    "CODEX_API_KEY": "sk-ambient-codex",
    "ANTHROPIC_API_KEY": "sk-ambient-anthropic",
    "GITHUB_TOKEN": "ghp-ambient",
    "AXIOM_ENCODE_EVAL_SIGNING_PRIVATE_KEY": "private-eval",
    "AXIOM_ENCODE_APPLY_SIGNING_PRIVATE_KEY": "private-apply",
    "SUPABASE_SERVICE_ROLE_KEY": "service-role",
    "AXIOM_ENCODE_SUPABASE_SECRET_KEY": "supabase-secret",
    "AXIOM_ENCODE_SUPABASE_URL": "https://supabase.invalid",
    "R2_ACCESS_KEY_ID": "r2-access-id",
    "R2_SECRET_ACCESS_KEY": "r2-secret",
    "R2_ENDPOINT": "https://r2.invalid",
}
_PROTECTED_SIGNALS = (
    "broker_base",
    "active_broker",
    "trusted_runtime",
    "github_actions",
    "ci",
)


@pytest.fixture
def plain_process(monkeypatch):
    """No broker, no trusted runtime, no CI, and credential sentinels set."""
    monkeypatch.setattr(signing_broker, "_trusted_subprocess_base_environment", None)
    monkeypatch.setattr(signing_broker, "_active_broker", None)
    for name in ("AXIOM_ENCODE_TRUSTED_RUNTIME", "GITHUB_ACTIONS", "CI"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("AXIOM_ENCODE_REVIEWER_CLI", raising=False)
    monkeypatch.delenv("AXIOM_ENCODE_CODEX_BIN", raising=False)
    for name, value in _AMBIENT_SECRETS.items():
        monkeypatch.setenv(name, value)


@pytest.fixture
def local_context(plain_process):
    """A verification-only local run: the context encode and ci enter."""
    with local_corpus_release_verification(TEST_RELEASE_PUBLIC_KEY):
        yield


def _fake_bin(tmp_path, name, body="#!/bin/sh\n"):
    directory = tmp_path / f"{name}-bin"
    directory.mkdir()
    executable = directory / name
    executable.write_text(body)
    executable.chmod(0o755)
    return executable


_ENV_SHEBANGS = (
    "#!/usr/bin/env fake-node",
    "#!/usr/bin/env -S -u NODE_OPTIONS fake-node --no-warnings",
)


def _env_shebang_reviewer(tmp_path, shebang=_ENV_SHEBANGS[0]):
    """Return a ``claude`` launcher whose ``env`` shebang names an interpreter.

    The interpreter lives in another directory, as with an npm-installed CLI
    whose Node runtime is elsewhere. It prints the environment it received.
    """
    interpreter = _fake_bin(tmp_path, "fake-node", "#!/bin/sh\nexec /usr/bin/env\n")
    launcher = _fake_bin(tmp_path, "claude", f"{shebang}\nconsole.log('cli')\n")
    return launcher, interpreter


def _child_environment(output: str) -> dict[str, str]:
    environment = {}
    for line in output.splitlines():
        name, separator, value = line.partition("=")
        if separator:
            environment[name] = value
    return environment


def _without_values(output: str) -> str:
    """What a child printed, with the environment it printed cut to names.

    From the first ``NAME=value`` line on, each such line keeps its name and
    each other line, which may continue a value, its length alone.
    """
    kept = []
    printing = False
    for line in output.splitlines():
        name, separator, _ = line.partition("=")
        if separator and name.isidentifier():
            printing = True
            kept.append(name)
        else:
            kept.append(f"<{len(line)} characters>" if printing else line)
    return "\n".join(kept)


def _capture_runs(monkeypatch):
    calls = []

    @hides_environment
    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return validator_pipeline._SubprocessRunResult(
            output='{"passed": true}', returncode=0
        )

    monkeypatch.setattr(
        validator_pipeline, "_run_subprocess_with_idle_timeout", fake_run
    )
    return calls


def _set_protected_signal(monkeypatch, protect):
    if protect == "broker_base":
        monkeypatch.setattr(
            signing_broker,
            "_trusted_subprocess_base_environment",
            {"HOME": "/trusted-home", "PATH": "/trusted/bin"},
        )
    elif protect == "active_broker":
        monkeypatch.setattr(signing_broker, "_active_broker", object())
    elif protect == "trusted_runtime":
        monkeypatch.setenv("AXIOM_ENCODE_TRUSTED_RUNTIME", "1")
    elif protect == "github_actions":
        monkeypatch.setenv("GITHUB_ACTIONS", "true")
    else:
        monkeypatch.setenv("CI", "true")


@hides_environment
def _assert_local_environment_allowlist(env):
    account = pwd.getpwuid(os.getuid())
    assert env["HOME"] == account.pw_dir
    assert env["USER"] == account.pw_name
    for name in _AMBIENT_SECRETS:
        assert name not in env
    assert all(value not in env.values() for value in _AMBIENT_SECRETS.values())
    assert env["GIT_CONFIG_GLOBAL"] == os.devnull
    assert env["GIT_CONFIG_NOSYSTEM"] == "1"
    assert env["GIT_TERMINAL_PROMPT"] == "0"
    assert "XDG_CONFIG_HOME" not in env


def test_local_claude_reviewer_gets_allowlisted_environment(
    tmp_path, monkeypatch, local_context
):
    claude = _fake_bin(tmp_path, "claude")
    monkeypatch.setenv("PATH", f"{claude.parent}{os.pathsep}/usr/bin")
    calls = _capture_runs(monkeypatch)

    output, returncode = validator_pipeline.run_claude_code("review", cwd=tmp_path)

    assert (output, returncode) == ('{"passed": true}', 0)
    cmd, kwargs = calls[0]
    assert cmd[0] == str(claude)
    assert kwargs["env_is_final"] is True
    env = kwargs["env"]
    _assert_local_environment_allowlist(env)
    child_path = env["PATH"].split(os.pathsep)
    # The caller's PATH, in order, then the system directories.
    assert child_path[:2] == [str(claude.parent), "/usr/bin"]
    assert set(child_path) <= {
        str(claude.parent),
        *validator_pipeline._LOCAL_REVIEWER_SYSTEM_PATH,
    }
    allowed = set(scrub_attestation_signing_keys()) | {
        "USER",
        "LOGNAME",
        "TMPDIR",
        "CODEX_HOME",
        "CLAUDE_CONFIG_DIR",
    }
    assert set(env) <= allowed


def test_local_codex_fallback_gets_absolute_binary_and_environment(
    tmp_path, monkeypatch, local_context
):
    codex = _fake_bin(tmp_path, "codex")
    monkeypatch.setenv("PATH", str(codex.parent))
    monkeypatch.setattr(validator_pipeline, "resolve_codex_cli", lambda: "codex")
    calls = _capture_runs(monkeypatch)

    validator_pipeline.run_claude_code("review", cwd=tmp_path)

    cmd, kwargs = calls[0]
    assert cmd[0] == str(codex)
    assert cmd[1] == "exec"
    assert kwargs["env_is_final"] is True
    assert kwargs["env"]["HOME"] == pwd.getpwuid(os.getuid()).pw_dir
    assert "OPENAI_API_KEY" not in kwargs["env"]


def test_local_missing_reviewer_clis_is_an_explicit_error(
    tmp_path, monkeypatch, local_context
):
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    monkeypatch.setattr(validator_pipeline, "resolve_codex_cli", lambda: "codex")
    calls = _capture_runs(monkeypatch)

    output, returncode = validator_pipeline.run_claude_code("review", cwd=tmp_path)

    assert calls == []
    assert returncode == 1
    assert output.startswith("reviewer_unavailable:")


def test_missing_reviewer_is_a_failed_unscored_review(
    tmp_path, monkeypatch, local_context
):
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    monkeypatch.setattr(validator_pipeline, "resolve_codex_cli", lambda: "codex")
    rulespec = tmp_path / "rule.yaml"
    rulespec.write_text("format: rulespec/v1\n")
    pipeline = object.__new__(validator_pipeline.ValidatorPipeline)
    pipeline.policy_repo_path = tmp_path

    result = pipeline._run_reviewer("generalist-reviewer", rulespec)

    assert result.passed is False
    assert result.score is None
    assert "reviewer_unavailable" in (result.error or "")


@pytest.mark.parametrize("shebang", _ENV_SHEBANGS)
def test_local_reviewer_child_process_keeps_only_the_allowlist(
    tmp_path, monkeypatch, local_context, shebang
):
    """A real child (no mocked subprocess helper) sees only the allowlist."""
    launcher, interpreter = _env_shebang_reviewer(tmp_path, shebang)
    monkeypatch.setenv(
        "PATH",
        os.pathsep.join([str(launcher.parent), str(interpreter.parent), "/usr/bin"]),
    )

    output, returncode = validator_pipeline.run_claude_code("review", cwd=tmp_path)

    assert returncode == 0, _without_values(output)
    child = _child_environment(output)
    _assert_local_environment_allowlist(child)
    child_path = child["PATH"].split(os.pathsep)
    assert str(interpreter.parent) in child_path
    assert str(launcher.parent) in child_path
    leaked = [value for value in _AMBIENT_SECRETS.values() if value in output]
    assert leaked == []


def _marked_interpreters(tmp_path):
    first = tmp_path / "first-bin"
    second = tmp_path / "second-bin"
    for directory, marker in ((first, "first"), (second, "second")):
        directory.mkdir()
        interpreter = directory / "fake-node"
        interpreter.write_text(f"#!/bin/sh\necho MARKER={marker}\nexec /usr/bin/env\n")
        interpreter.chmod(0o755)
    decoy = second / "decoy"
    decoy.write_text("#!/bin/sh\n")
    decoy.chmod(0o755)
    return first, second


def _markers(output: str) -> list[str]:
    """The ``MARKER=`` lines in what a marked interpreter printed."""
    return [line for line in output.splitlines() if line.startswith("MARKER=")]


def test_relative_caller_path_entry_keeps_its_place(
    tmp_path, monkeypatch, local_context
):
    """A relative PATH entry resolves against the current directory, in place."""
    first, second = _marked_interpreters(tmp_path)
    launcher = _fake_bin(tmp_path, "claude", "#!/usr/bin/env fake-node\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(
        "PATH",
        os.pathsep.join([str(launcher.parent), first.name, str(second), "/usr/bin"]),
    )

    output, returncode = validator_pipeline.run_claude_code("review", cwd=tmp_path)

    assert returncode == 0, _without_values(output)
    markers = _markers(output)
    assert "MARKER=first" in markers
    child_path = _child_environment(output)["PATH"].split(os.pathsep)
    assert all(os.path.isabs(entry) for entry in child_path)
    assert child_path.index(os.path.join(os.getcwd(), first.name)) < (
        child_path.index(str(second))
    )


def test_dot_dot_after_symlink_keeps_its_filesystem_meaning(
    tmp_path, monkeypatch, local_context
):
    """``..`` after a symlink is not collapsed lexically in the child PATH."""
    first, second = _marked_interpreters(tmp_path)
    package = tmp_path / "cellar" / "pkg" / "1.0"
    package.mkdir(parents=True)
    first.rename(package / "bin")
    (tmp_path / "opt").mkdir()
    (tmp_path / "opt" / "pkg").symlink_to(package)
    # opt/pkg/.. is cellar/pkg on disk, but opt/ when collapsed lexically.
    entry = str(tmp_path / "opt" / "pkg" / ".." / "1.0" / "bin")
    launcher = _fake_bin(tmp_path, "claude", "#!/usr/bin/env fake-node\n")
    monkeypatch.setenv(
        "PATH",
        os.pathsep.join([str(launcher.parent), entry, str(second), "/usr/bin"]),
    )

    output, returncode = validator_pipeline.run_claude_code("review", cwd=tmp_path)

    assert returncode == 0, _without_values(output)
    markers = _markers(output)
    assert "MARKER=first" in markers
    assert entry in _child_environment(output)["PATH"].split(os.pathsep)


def test_shebang_option_operand_keeps_the_caller_interpreter(
    tmp_path, monkeypatch, local_context
):
    """An env option operand cannot change which interpreter the child runs."""
    first, second = _marked_interpreters(tmp_path)
    launcher = _fake_bin(
        tmp_path, "claude", "#!/usr/bin/env -S -u decoy fake-node\nconsole.log(1)\n"
    )
    monkeypatch.setenv(
        "PATH",
        os.pathsep.join([str(launcher.parent), str(first), str(second), "/usr/bin"]),
    )

    output, returncode = validator_pipeline.run_claude_code("review", cwd=tmp_path)

    assert returncode == 0, _without_values(output)
    markers = _markers(output)
    assert "MARKER=first" in markers


@pytest.mark.parametrize(
    ("entry", "expected"),
    [
        ("/abs/../kept", "/abs/../kept"),
        ("relative/bin", "CWD/relative/bin"),
        ("../up/bin", "CWD/../up/bin"),
        ("", "CWD"),
    ],
)
def test_absolute_path_entry_does_not_normalize(tmp_path, monkeypatch, entry, expected):
    monkeypatch.chdir(tmp_path)
    cwd = os.getcwd()
    assert validator_pipeline._absolute_path_entry(entry) == expected.replace(
        "CWD", cwd
    )


def test_no_verification_context_keeps_the_protected_environment(
    tmp_path, monkeypatch, plain_process
):
    """Fail closed: without the verification-only context nothing changes."""
    claude = _fake_bin(tmp_path, "claude")
    monkeypatch.setenv("PATH", str(claude.parent))
    expected_env = Names(scrub_attestation_signing_keys())
    calls = _capture_runs(monkeypatch)

    validator_pipeline.run_claude_code("review", cwd=tmp_path)

    cmd, kwargs = calls[0]
    assert cmd[0] == "claude"
    assert "env_is_final" not in kwargs
    assert kwargs["env"] == expected_env


@pytest.mark.parametrize("protect", _PROTECTED_SIGNALS)
def test_protected_reviewer_environment_is_unchanged(
    tmp_path, monkeypatch, local_context, protect
):
    claude = _fake_bin(tmp_path, "claude")
    monkeypatch.setenv("PATH", str(claude.parent))
    _set_protected_signal(monkeypatch, protect)
    expected_env = Names(scrub_attestation_signing_keys())
    calls = _capture_runs(monkeypatch)

    validator_pipeline.run_claude_code("review", cwd=tmp_path)

    cmd, kwargs = calls[0]
    assert cmd[0] == "claude"
    assert "env_is_final" not in kwargs
    assert kwargs["env"] == expected_env


def test_protected_codex_reviewer_call_is_unchanged(
    tmp_path, monkeypatch, local_context
):
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setattr(validator_pipeline, "resolve_codex_cli", lambda: "codex")
    calls = _capture_runs(monkeypatch)

    validator_pipeline._run_codex_reviewer_cli("review", cwd=tmp_path)

    cmd, kwargs = calls[0]
    assert cmd[0] == "codex"
    assert set(kwargs) == {
        "timeout",
        "idle_timeout",
        "cwd",
        "include_supervisor_codex_home",
        "is_codex",
    }
    assert kwargs["include_supervisor_codex_home"] is True
    assert kwargs["is_codex"] is True


@pytest.mark.parametrize("idle", [False, True], ids=["wall", "idle"])
@pytest.mark.parametrize("ignore_interrupt", [False, True], ids=["exits", "ignores"])
def test_codex_reviewer_timeout_interrupts_before_kill(
    tmp_path, monkeypatch, idle, ignore_interrupt
):
    interrupted = tmp_path / "interrupted"
    wait_for_stop = (
        "    signal.pause()\n"
        if idle
        else '    print("working", flush=True)\n    time.sleep(0.1)\n'
    )
    codex = _fake_bin(
        tmp_path,
        "codex",
        f"#!{sys.executable}\n"
        "import signal\n"
        "import time\n"
        "from pathlib import Path\n"
        "\n"
        "def interrupt(signum, frame):\n"
        f"    Path({str(interrupted)!r}).touch()\n"
        f"    if not {ignore_interrupt!r}:\n"
        "        raise SystemExit(0)\n"
        "\n"
        "signal.signal(signal.SIGINT, interrupt)\n"
        "signal.alarm(15)\n"
        "while True:\n"
        f"{wait_for_stop}",
    )
    wall_timeout = 3
    idle_timeout = 1 if idle else wall_timeout
    grace = 0.5
    monkeypatch.setenv("AXIOM_ENCODE_REVIEWER_CLI", "codex")
    monkeypatch.setenv("AXIOM_ENCODE_REVIEWER_TIMEOUT_SECONDS", str(wall_timeout))
    monkeypatch.setenv(
        "AXIOM_ENCODE_REVIEWER_CODEX_IDLE_TIMEOUT_SECONDS", str(idle_timeout)
    )
    monkeypatch.setattr(validator_pipeline, "resolve_codex_cli", lambda: str(codex))
    monkeypatch.setattr(validator_pipeline, "supervisor_codex_home", lambda: None)
    monkeypatch.setattr(codex_cli, "CODEX_SHUTDOWN_GRACE_SECONDS", grace)
    pipeline = validator_pipeline.ValidatorPipeline(
        policy_repo_path=tmp_path,
        axiom_rules_path=tmp_path / "unused-engine",
        local_corpus_release=None,
        enable_oracles=False,
    )

    sent_signals = []
    send_signal = subprocess.Popen.send_signal

    def record_signal(process, signum):
        sent_signals.append((process, signum, time.monotonic()))
        return send_signal(process, signum)

    observed_timeouts = []
    run = validator_pipeline._run_subprocess_with_idle_timeout

    @hides_environment
    def record_timeout(cmd, **kwargs):
        try:
            return run(cmd, **kwargs)
        except subprocess.TimeoutExpired as exc:
            observed_timeouts.append((exc.timeout, exc.codex_fallback_kill))
            raise

    monkeypatch.setattr(subprocess.Popen, "send_signal", record_signal)
    monkeypatch.setattr(
        validator_pipeline, "_run_subprocess_with_idle_timeout", record_timeout
    )

    result = pipeline._reviewer_call_result(
        "generalist-reviewer",
        "review",
        prompt_sha256=None,
        review_evidence={},
        start=time.time(),
    )

    expected_signals = [signal.SIGINT]
    if ignore_interrupt:
        expected_signals.append(signal.SIGKILL)
    assert [signum for _, signum, _ in sent_signals] == expected_signals
    assert interrupted.exists()
    process, _, interrupt_at = sent_signals[0]
    if ignore_interrupt:
        _, _, kill_at = sent_signals[1]
        assert kill_at - interrupt_at >= grace
        assert process.returncode == -signal.SIGKILL
    else:
        assert process.returncode == 0
    assert observed_timeouts == [(idle_timeout, ignore_interrupt)]
    assert result.error == f"Reviewer CLI exited 1: Timeout after {wall_timeout}s"
    assert result.codex_fallback_kill is ignore_interrupt


def test_local_codex_reviewer_redacts_its_own_codex_home_tokens(
    tmp_path, monkeypatch, local_context
):
    """The local reviewer reads the caller's Codex home, so its auth tokens
    are redacted from the reviewer text just as the supervisor's are."""
    token = "eyJhbGciOiJSUzI1NiJ9.invented-local-access-token.signature"
    home = tmp_path / "local-codex-home"
    home.mkdir()
    (home / "auth.json").write_text(
        json.dumps({"auth_mode": "chatgpt", "tokens": {"access_token": token}})
    )
    monkeypatch.setenv("CODEX_HOME", str(home))
    codex = _fake_bin(tmp_path, "codex")
    monkeypatch.setattr(validator_pipeline, "resolve_codex_cli", lambda: str(codex))
    event = json.dumps(
        {
            "type": "item.completed",
            "item": {"type": "agent_message", "text": f"leaked {token}"},
        }
    )
    calls = []

    @hides_environment
    def fake_run(cmd, **kwargs):
        calls.append(kwargs)
        return validator_pipeline._SubprocessRunResult(output=event, returncode=0)

    monkeypatch.setattr(
        validator_pipeline, "_run_subprocess_with_idle_timeout", fake_run
    )

    text, returncode = validator_pipeline._run_codex_reviewer_cli(
        "review", cwd=tmp_path
    )

    assert returncode == 0
    assert calls[0]["env_is_final"] is True
    assert calls[0]["env"]["CODEX_HOME"] == str(home)
    assert "include_supervisor_codex_home" not in calls[0]
    assert token not in text
    assert text == f"leaked {CODEX_AUTH_REDACTION}"


def test_local_codex_reviewer_redacts_tokens_from_the_account_codex_home(
    tmp_path, monkeypatch, local_context
):
    """Without CODEX_HOME, the child's Codex reads ``.codex`` under the
    account's home, so the redaction reads that ``auth.json`` too, even when
    the caller's HOME points elsewhere."""
    token = "eyJhbGciOiJSUzI1NiJ9.invented-account-home-token.signature"
    account_home = tmp_path / "account-home"
    (account_home / ".codex").mkdir(parents=True)
    (account_home / ".codex" / "auth.json").write_text(
        json.dumps({"auth_mode": "chatgpt", "tokens": {"access_token": token}})
    )
    account = SimpleNamespace(
        pw_dir=str(account_home), pw_name=pwd.getpwuid(os.getuid()).pw_name
    )
    monkeypatch.setattr(pwd, "getpwuid", lambda uid: account)
    monkeypatch.delenv("CODEX_HOME", raising=False)
    caller_home = tmp_path / "caller-home"
    (caller_home / ".codex").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(caller_home))
    codex = _fake_bin(tmp_path, "codex")
    monkeypatch.setattr(validator_pipeline, "resolve_codex_cli", lambda: str(codex))
    event = json.dumps(
        {
            "type": "item.completed",
            "item": {"type": "agent_message", "text": f"leaked {token}"},
        }
    )
    calls = []

    @hides_environment
    def fake_run(cmd, **kwargs):
        calls.append(kwargs)
        return validator_pipeline._SubprocessRunResult(output=event, returncode=0)

    monkeypatch.setattr(
        validator_pipeline, "_run_subprocess_with_idle_timeout", fake_run
    )

    text, returncode = validator_pipeline._run_codex_reviewer_cli(
        "review", cwd=tmp_path
    )

    assert returncode == 0
    assert calls[0]["env_is_final"] is True
    assert calls[0]["env"]["HOME"] == str(account_home)
    assert "CODEX_HOME" not in calls[0]["env"]
    assert token not in text
    assert text == f"leaked {CODEX_AUTH_REDACTION}"


def test_unscrubbed_environment_requires_explicit_env():
    with pytest.raises(ValueError):
        validator_pipeline._run_subprocess_with_idle_timeout(
            ["true"], timeout=1, idle_timeout=1, env_is_final=True
        )


# ---------------------------------------------------------------------------
# The documented local entry point: encode --corpus-release-public-key
# ---------------------------------------------------------------------------

_CITATION = "us/statute/26/1"


class _ReachedModelEval(Exception):
    """Raised by the stubbed model eval once the reviewer probe has run."""


def _encode_argv(tmp_path, *extra):
    policy_repo = tmp_path / "rulespec-us"
    (policy_repo / "us").mkdir(parents=True, exist_ok=True)
    corpus = tmp_path / "axiom-corpus"
    corpus.mkdir(exist_ok=True)
    engine = tmp_path / "axiom-rules-engine"
    engine.mkdir(exist_ok=True)
    _bind_test_corpus_release(policy_repo, corpus, citation_path=_CITATION)
    return [
        "axiom-encode",
        "encode",
        _CITATION,
        "--corpus-path",
        str(corpus),
        "--axiom-rules-engine-path",
        str(engine),
        "--policy-repo-path",
        str(policy_repo),
        "--output",
        str(tmp_path / "out"),
        "--db",
        str(tmp_path / "encodings.db"),
        "--no-sync",
        *extra,
    ]


def _run_encode_to_reviewer_probe(monkeypatch, argv, cwd):
    """Run the real encode entry point; probe the reviewer at model eval."""
    seen = {}

    def probe_reviewer(**kwargs):
        seen["corpus_release"] = kwargs["corpus_release"]
        seen["local_verification_active"] = local_verification_active()
        seen["reviewer"] = validator_pipeline.run_claude_code("review", cwd=cwd)
        raise _ReachedModelEval

    monkeypatch.setattr(sys, "argv", argv)
    with (
        patch("axiom_encode.cli.codex_auth_error", return_value=None),
        patch("axiom_encode.cli.run_model_eval", side_effect=probe_reviewer),
        pytest.raises(_ReachedModelEval),
    ):
        cli_main()
    return seen


def test_local_encode_entry_reaches_local_reviewer_environment(
    tmp_path, monkeypatch, plain_process
):
    """encode --corpus-release-public-key loads the corpus, then reviews locally."""
    launcher, interpreter = _env_shebang_reviewer(tmp_path)
    monkeypatch.setenv(
        "PATH",
        os.pathsep.join(
            [str(launcher.parent), str(interpreter.parent), "/usr/bin", "/bin"]
        ),
    )
    argv = _encode_argv(
        tmp_path, "--corpus-release-public-key", TEST_RELEASE_PUBLIC_KEY
    )

    seen = _run_encode_to_reviewer_probe(monkeypatch, argv, tmp_path)

    assert seen["local_verification_active"] is True
    assert tuple(seen["corpus_release"].public_key) == (TEST_RELEASE_PUBLIC_KEY,)
    output, returncode = seen["reviewer"]
    assert returncode == 0, _without_values(output)
    _assert_local_environment_allowlist(_child_environment(output))
    # The context ends with the command.
    assert local_verification_active() is False


def test_plain_encode_without_broker_stops_before_model_eval(
    tmp_path, monkeypatch, plain_process
):
    """Without the flag or a broker, corpus loading fails closed as before."""
    argv = _encode_argv(tmp_path)
    monkeypatch.setattr(sys, "argv", argv)
    with (
        patch("axiom_encode.cli.codex_auth_error", return_value=None),
        patch("axiom_encode.cli.run_model_eval") as model_eval,
        pytest.raises(RuleSpecToolchainError, match="protected signing broker"),
    ):
        cli_main()
    model_eval.assert_not_called()


def test_encode_under_broker_keeps_the_protected_reviewer_environment(
    tmp_path, monkeypatch
):
    """With the verification broker the conftest attaches, nothing changes."""
    for name in ("AXIOM_ENCODE_TRUSTED_RUNTIME", "GITHUB_ACTIONS", "CI"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("AXIOM_ENCODE_REVIEWER_CLI", raising=False)
    claude = _fake_bin(tmp_path, "claude")
    monkeypatch.setenv("PATH", os.pathsep.join([str(claude.parent), "/usr/bin"]))
    calls = _capture_runs(monkeypatch)
    expected_env = Names(scrub_attestation_signing_keys())

    seen = _run_encode_to_reviewer_probe(monkeypatch, _encode_argv(tmp_path), tmp_path)

    assert seen["local_verification_active"] is False
    cmd, kwargs = calls[0]
    assert cmd[0] == "claude"
    assert "env_is_final" not in kwargs
    assert kwargs["env"] == expected_env


def test_local_encode_entry_refuses_apply(tmp_path, monkeypatch, plain_process):
    argv = _encode_argv(
        tmp_path,
        "--corpus-release-public-key",
        TEST_RELEASE_PUBLIC_KEY,
        "--apply",
    )
    monkeypatch.setattr(sys, "argv", argv)
    with (
        patch("axiom_encode.cli.run_model_eval") as model_eval,
        pytest.raises(ValueError, match="cannot --apply"),
    ):
        cli_main()
    model_eval.assert_not_called()


@pytest.mark.parametrize("protect", _PROTECTED_SIGNALS)
def test_local_encode_entry_refuses_a_protected_process(
    tmp_path, monkeypatch, plain_process, protect
):
    _set_protected_signal(monkeypatch, protect)
    argv = _encode_argv(
        tmp_path, "--corpus-release-public-key", TEST_RELEASE_PUBLIC_KEY
    )
    monkeypatch.setattr(sys, "argv", argv)
    with (
        patch("axiom_encode.cli.run_model_eval") as model_eval,
        pytest.raises(ValueError, match="verification-only local run"),
    ):
        cli_main()
    model_eval.assert_not_called()
    assert local_verification_active() is False


def test_local_roots_require_the_corpus_release_key(
    tmp_path, monkeypatch, plain_process
):
    argv = _encode_argv(tmp_path, "--apply-public-key", TEST_RELEASE_PUBLIC_KEY)
    monkeypatch.setattr(sys, "argv", argv)
    with (
        patch("axiom_encode.cli.run_model_eval") as model_eval,
        pytest.raises(ValueError, match="require --corpus-release-public-key"),
    ):
        cli_main()
    model_eval.assert_not_called()


def _metrics(**overrides):
    values = dict(
        compile_pass=True,
        compile_issues=[],
        ci_pass=True,
        ci_issues=[],
        ungrounded_numeric_count=0,
        grounded_numeric_count=1,
        embedded_source_present=True,
        grounding=[],
        generalist_review_pass=False,
        generalist_review_score=None,
        generalist_review_issues=["Reviewer error: reviewer_unavailable: missing"],
        policyengine_score=None,
        policyengine_pass=None,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def test_reviewer_error_is_recorded_and_printed(capsys):
    metrics = _metrics()

    review_results = _review_results_from_eval_metrics(metrics)
    _print_eval_metrics(SimpleNamespace(metrics=metrics))

    integration = [
        review
        for review in review_results.reviews
        if review.reviewer == "integration_reviewer"
    ]
    assert len(integration) == 1
    assert integration[0].passed is False
    assert integration[0].critical_issues == metrics.generalist_review_issues
    captured = capsys.readouterr()
    assert "generalist_review=error Reviewer error: reviewer_unavailable" in (
        captured.out
    )
    assert "was not reviewed" in captured.err


def test_skipped_reviewer_is_not_reported_as_error(capsys):
    metrics = _metrics(generalist_review_pass=True, generalist_review_issues=[])

    review_results = _review_results_from_eval_metrics(metrics)
    _print_eval_metrics(SimpleNamespace(metrics=metrics))

    assert all(
        review.reviewer != "integration_reviewer" for review in review_results.reviews
    )
    captured = capsys.readouterr()
    assert "generalist_review" not in captured.out
    assert captured.err == ""
