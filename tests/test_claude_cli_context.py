"""The Claude CLI encoder gets every context file whole, on stdin.

The CLI is started with `--tools ""`, so the model can't open the workspace
files that a prompt only names. The prompt holds the files instead, and travels
on stdin: as one argument it can exceed the kernel's limits (131,072 bytes for
one argument on Linux, 1,048,576 for all of them on macOS). A stand-in for the
CLI runs as a real child process here, in the context of a local encode; no
test starts a model.
"""

import hashlib
import json
import os
import shlex
import stat
import subprocess
import sys

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from axiom_encode import signing_broker
from axiom_encode.harness import evals
from axiom_encode.signing_broker import (
    APPLY_MANIFEST_SIGNING_PRIVATE_KEY_ENV,
    EVAL_EVIDENCE_PRIVATE_KEY_ENV,
)
from axiom_encode.toolchain import local_corpus_release_verification
from tests.environment_assertions import hides_environment
from tests.release_object_fixtures import TEST_RELEASE_PUBLIC_KEY
from tests.test_claude_api_context import _prompt, _prompt_workspace

_SECRET_NAMES = (
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "GITHUB_TOKEN",
    APPLY_MANIFEST_SIGNING_PRIVATE_KEY_ENV,
    EVAL_EVIDENCE_PRIVATE_KEY_ENV,
)

# Longer than Linux MAX_ARG_STRLEN (131,072) and macOS ARG_MAX (1,048,576).
_LONG_CONTEXT = " \r\n\t" + "context line £\n" * 90_000 + "\r\n "

_FAKE_CLAUDE = """import hashlib, json, os, sys, time

if {sleep!r}:
    time.sleep({sleep!r})
prompt = sys.stdin.buffer.read()
with open({record!r}, "w") as handle:
    json.dump(
        {{
            "argv": sys.argv[1:],
            "stdin_bytes": len(prompt),
            "stdin_sha256": hashlib.sha256(prompt).hexdigest(),
            "secrets_seen": [name for name in {names!r} if name in os.environ],
        }},
        handle,
    )
sys.stderr.write({warning!r})
print(json.dumps({result!r}))
"""

_RESULT = {
    "type": "result",
    "is_error": False,
    "result": "generated output",
    "usage": {
        "input_tokens": 3,
        "output_tokens": 50,
        "cache_read_input_tokens": 200,
        "cache_creation_input_tokens": 4000,
    },
}


@pytest.fixture
def local_encode(monkeypatch):
    """A verification-only local run: no signing broker and no CI."""
    monkeypatch.setattr(signing_broker, "_trusted_subprocess_base_environment", None)
    monkeypatch.setattr(signing_broker, "_active_broker", None)
    for name in ("AXIOM_ENCODE_TRUSTED_RUNTIME", "GITHUB_ACTIONS", "CI"):
        monkeypatch.delenv(name, raising=False)
    with local_corpus_release_verification(TEST_RELEASE_PUBLIC_KEY):
        yield


def _install_fake_claude(tmp_path, monkeypatch, *, sleep=0, warning=""):
    """Put a stand-in `claude` first on PATH; return its record of the call."""
    folder = tmp_path / "bin"
    folder.mkdir()
    record = tmp_path / "claude-invocation.json"
    script = tmp_path / "fake_claude.py"
    script.write_text(
        _FAKE_CLAUDE.format(
            record=str(record),
            names=list(_SECRET_NAMES),
            sleep=sleep,
            warning=warning,
            result=_RESULT,
        )
    )
    # A shell wrapper, not a Python shebang: a shebang line breaks on an
    # interpreter path that is long or contains a space.
    fake = folder / "claude"
    fake.write_text(
        f"#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(script))} "
        '"$@"\n'
    )
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", str(folder), prepend=os.pathsep)
    return record


def _workspace(tmp_path, contents=()):
    return _prompt_workspace(tmp_path / "workspace", list(contents))


def _run(workspace, prompt):
    return evals._run_prompt_eval(
        evals.parse_runner_spec("claude:claude-opus-5-5"), workspace, prompt
    )


@settings(
    max_examples=30,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(
    st.lists(
        st.text(alphabet=st.characters(blacklist_categories=("Cs",)), max_size=8000),
        min_size=1,
        max_size=4,
    )
)
def test_claude_cli_prompt_holds_every_context_byte(tmp_path, contents):
    workspace, items = _prompt_workspace(tmp_path, contents)
    prompt = _prompt(workspace, items, "claude")
    assert "You do not have filesystem tool access" in prompt
    for item, content in zip(items, contents):
        copy = f"=== FILE: {item.workspace_path} ===\n{content}"
        assert copy.encode() in prompt.encode()


def test_claude_cli_prompt_equals_the_messages_api_prompt(tmp_path):
    contents = [" \r\n" + "a" * 12001 + "\r\n\t ", " \n\t"]
    workspace, items = _prompt_workspace(tmp_path, contents)
    items[1].kind = "corpus_amendment_act"
    assert _prompt(workspace, items, "claude") == _prompt(
        workspace, items, "claude-api"
    )


def test_claude_cli_prompt_refuses_a_missing_context_copy(tmp_path):
    workspace, items = _prompt_workspace(tmp_path, ["context\n"])
    (tmp_path / items[0].workspace_path).unlink()
    with pytest.raises(FileNotFoundError):
        _prompt(workspace, items, "claude")


def test_long_prompt_with_whole_context_reaches_the_claude_cli(
    tmp_path, monkeypatch, local_encode
):
    record_path = _install_fake_claude(tmp_path, monkeypatch)
    workspace, items = _workspace(tmp_path, [_LONG_CONTEXT])
    prompt = _prompt(workspace, items, "claude")
    expected = prompt.encode()
    assert _LONG_CONTEXT.encode() in expected
    assert len(expected) > 1_048_576

    response = _run(workspace, prompt)

    assert response.error is None
    assert response.text == "generated output"
    record = json.loads(record_path.read_text())
    assert record["stdin_bytes"] == len(expected)
    assert record["stdin_sha256"] == hashlib.sha256(expected).hexdigest()
    assert "--print" in record["argv"]
    assert record["argv"][record["argv"].index("--tools") + 1] == ""
    assert max(len(argument) for argument in record["argv"]) < 4096


def test_claude_cli_prompt_keeps_undecodable_bytes(tmp_path, monkeypatch, local_encode):
    record_path = _install_fake_claude(tmp_path, monkeypatch)
    workspace, _items = _workspace(tmp_path)
    # A lone surrogate stands for the raw byte 0xFF.
    prompt = "26 U.S.C. § 32(b): crédito, £1,000\r\n \udcff"

    assert _run(workspace, prompt).error is None

    expected = prompt.encode("utf-8", "surrogateescape")
    record = json.loads(record_path.read_text())
    assert record["stdin_sha256"] == hashlib.sha256(expected).hexdigest()


def test_no_key_reaches_the_claude_cli(tmp_path, monkeypatch, local_encode):
    record_path = _install_fake_claude(tmp_path, monkeypatch)
    for name in _SECRET_NAMES:
        monkeypatch.setenv(name, "synthetic")
    workspace, _items = _workspace(tmp_path)

    assert _run(workspace, "synthetic prompt").error is None

    assert json.loads(record_path.read_text())["secrets_seen"] == []


def test_time_limit_holds_while_the_claude_cli_leaves_a_long_prompt_unread(
    tmp_path, monkeypatch, local_encode
):
    record_path = _install_fake_claude(tmp_path, monkeypatch, sleep=30)
    monkeypatch.setenv("AXIOM_ENCODE_ENCODER_TIMEOUT_SECONDS", "1")
    workspace, _items = _workspace(tmp_path)

    response = _run(workspace, _LONG_CONTEXT)

    assert response.timed_out is True
    assert response.error == "Claude eval timed out"
    assert response.trace["timeout_seconds"] == 1
    assert response.duration_ms < 15_000
    assert not record_path.exists()


def test_claude_cli_usage_counts_cached_input_in_the_total(
    tmp_path, monkeypatch, local_encode
):
    _install_fake_claude(tmp_path, monkeypatch)
    workspace, _items = _workspace(tmp_path)

    response = _run(workspace, "synthetic prompt")

    assert response.trace["json_result"] == _RESULT
    assert response.tokens.input_tokens == 4203
    assert response.tokens.cache_read_tokens == 200
    assert response.tokens.cache_creation_tokens == 4000
    assert response.tokens.output_tokens == 50


def test_a_warning_on_stderr_does_not_replace_the_claude_cli_answer(
    tmp_path, monkeypatch, local_encode
):
    _install_fake_claude(tmp_path, monkeypatch, warning="Warning: synthetic\n")
    workspace, _items = _workspace(tmp_path)

    response = _run(workspace, "synthetic prompt")

    assert response.error is None
    assert response.text == "generated output"
    assert response.tokens.output_tokens == 50


def test_a_protected_run_keeps_the_scrubbed_environment(
    tmp_path, monkeypatch, local_encode
):
    _install_fake_claude(tmp_path, monkeypatch)
    monkeypatch.setenv("CI", "true")
    workspace, _items = _workspace(tmp_path)
    calls = []

    @hides_environment
    def fake_run(command, **kwargs):
        calls.append((command[0], kwargs["env"]["PATH"], kwargs["env"]["HOME"]))
        return subprocess.CompletedProcess(command, 0, json.dumps(_RESULT), "")

    monkeypatch.setattr(evals.subprocess, "run", fake_run)

    assert _run(workspace, "synthetic prompt").error is None

    assert calls == [("claude", "", "/nonexistent")]
