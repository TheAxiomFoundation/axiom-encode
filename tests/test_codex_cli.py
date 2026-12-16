"""Codex CLI helper behavior."""

import json
import signal
import subprocess
from types import SimpleNamespace

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from axiom_encode.codex_cli import (
    CODEX_SHUTDOWN_GRACE_SECONDS,
    stop_codex_process,
    with_codex_model_availability_hint,
)
from axiom_encode.harness import validator_pipeline
from axiom_encode.harness.validator_pipeline import _extract_codex_text_output
from tests.environment_assertions import hides_environment

# Verbatim shape of the 400 ChatGPT-account Codex returned for gpt-6-luna on
# 2026-09-24 (codex-cli 0.153.3).
CHATGPT_REJECTION = (
    '{"type":"error","status":400,"error":{"type":"invalid_request_error",'
    '"message":"The \'gpt-6-luna\' model is not supported when using Codex '
    'with a ChatGPT account."}}'
)


@settings(database=None)
@given(returncode=st.integers(min_value=-31, max_value=255))
@example(returncode=0)
@example(returncode=-signal.SIGKILL)
def test_stop_codex_process_reports_sigkill_from_reaped_status(returncode):
    calls = []

    class FakeProcess:
        def __init__(self):
            self.returncode = None

        def poll(self):
            return self.returncode

        def send_signal(self, signum):
            calls.append(("signal", signum))

        def wait(self, timeout=None):
            calls.append(("wait", timeout))
            if timeout is not None:
                raise subprocess.TimeoutExpired(["codex"], timeout)
            return self.returncode

        def kill(self):
            calls.append(("kill", None))
            # In the exit race, kill() observes the natural exit status.
            self.returncode = returncode

    fallback_kill = stop_codex_process(FakeProcess())

    assert fallback_kill is (returncode == -signal.SIGKILL)
    assert calls == [
        ("signal", signal.SIGINT),
        ("wait", CODEX_SHUTDOWN_GRACE_SECONDS),
        ("kill", None),
        ("wait", None),
    ]


def test_hint_leaves_absent_and_unrelated_errors_alone():
    assert with_codex_model_availability_hint(None) is None
    assert with_codex_model_availability_hint("") == ""
    assert with_codex_model_availability_hint("Codex eval timed out") == (
        "Codex eval timed out"
    )


@pytest.mark.parametrize("model", ["gpt-6-luna", "gpt-6-sol", "gpt-6.1-sol"])
def test_hint_leaves_successful_gpt6_output_alone(model):
    output = f"Generation completed with {model}"
    assert with_codex_model_availability_hint(output) == output


def test_hint_names_the_explicit_model_workaround():
    hinted = with_codex_model_availability_hint(CHATGPT_REJECTION)
    assert hinted.startswith(CHATGPT_REJECTION)
    assert "Update the Codex CLI" in hinted
    assert "--model MODEL --escalation-model MODEL" in hinted
    assert "--runner claude:opus --runner codex:MODEL" in hinted
    assert "AXIOM_ENCODE_REVIEWER_CODEX_MODEL=MODEL" in hinted
    assert "gpt-5.6" not in hinted


def test_codex_reviewer_output_carries_the_hint():
    stream = json.dumps({"type": "error", "message": CHATGPT_REJECTION})
    text = _extract_codex_text_output(stream + "\n")
    assert CHATGPT_REJECTION in text
    assert "--model MODEL" in text


def test_codex_reviewer_defaults_to_the_encoder_model(monkeypatch):
    monkeypatch.delenv("AXIOM_ENCODE_REVIEWER_CODEX_MODEL", raising=False)
    monkeypatch.setattr(validator_pipeline, "resolve_codex_cli", lambda: "codex")
    seen = {}

    @hides_environment
    def fake_run(cmd, **kwargs):
        seen["cmd"] = cmd
        return SimpleNamespace(output="", returncode=0)

    monkeypatch.setattr(
        validator_pipeline, "_run_subprocess_with_idle_timeout", fake_run
    )
    validator_pipeline._run_codex_reviewer_cli("review this")
    cmd = seen["cmd"]
    assert cmd[cmd.index("--model") + 1] == "gpt-6-luna"


def test_only_the_codex_reviewer_receives_the_supervisor_codex_home(monkeypatch):
    """Codex needs a home to start; the Claude reviewer never gets one."""
    monkeypatch.setattr(validator_pipeline, "resolve_codex_cli", lambda: "codex")
    calls = []

    @hides_environment
    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return SimpleNamespace(output="", returncode=0)

    monkeypatch.setattr(
        validator_pipeline, "_run_subprocess_with_idle_timeout", fake_run
    )
    validator_pipeline._run_codex_reviewer_cli("review this")
    monkeypatch.delenv("AXIOM_ENCODE_REVIEWER_CLI", raising=False)
    validator_pipeline.run_claude_code("review this", model="m")

    (codex_cmd, codex_options), (claude_cmd, claude_options) = calls
    assert codex_cmd[0] == "codex"
    assert codex_cmd[codex_cmd.index("--sandbox") + 1] == "read-only"
    assert codex_options["include_supervisor_codex_home"] is True
    assert claude_cmd[0] == "claude"
    assert "include_supervisor_codex_home" not in claude_options
    assert "CODEX_HOME" not in claude_options["env"]


def test_reviewer_subprocess_sees_only_the_captured_codex_home(monkeypatch, tmp_path):
    """A real child gets the supervisor's home, never the ambient one."""
    import sys

    from axiom_encode import signing_broker

    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "ambient"))
    monkeypatch.setattr(
        signing_broker, "_trusted_codex_home", str(tmp_path / "supervisor")
    )
    script = "import json,os; print(json.dumps(os.environ.get('CODEX_HOME')))"

    opted_in = validator_pipeline._run_subprocess_with_idle_timeout(
        [sys.executable, "-c", script],
        timeout=10,
        idle_timeout=10,
        include_supervisor_codex_home=True,
    )
    default = validator_pipeline._run_subprocess_with_idle_timeout(
        [sys.executable, "-c", script],
        timeout=10,
        idle_timeout=10,
        env={"CODEX_HOME": str(tmp_path / "caller")},
    )

    assert opted_in.returncode == 0
    assert json.loads(opted_in.output) == str(tmp_path / "supervisor")
    assert default.returncode == 0
    assert json.loads(default.output) is None
