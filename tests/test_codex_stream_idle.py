"""A run can set how long Codex waits for a silent stream (#3467).

The tests run the real Codex runner on a stand-in executable. It notes the arguments
of each start and the names of its environment, never a value.
"""

from __future__ import annotations

import copy
import json
import os
import shlex
import sys
import tomllib
from pathlib import Path

import pytest

from axiom_encode import codex_cli
from axiom_encode.harness import eval_board, evals
from tests.environment_assertions import unset_variable
from tests.test_eval_board import _execution_identity

SWITCH = "AXIOM_ENCODE_CODEX_STREAM_IDLE_SECONDS"
KEYS = ("OPENAI_API_KEY", "CODEX_API_KEY", "CODEX_ACCESS_TOKEN")
TOKENS = {
    "id_token": "head.body.sign",
    "access_token": "invented-access",
    "refresh_token": "invented-refresh",
}
SUBSCRIPTION = {"auth_mode": "chatgpt", "OPENAI_API_KEY": None, "tokens": TOKENS}
NO_SUBSCRIPTION = (
    "Codex was not started: auth.json holds no subscription login, and "
    "AXIOM_ENCODE_CODEX_STREAM_IDLE_SECONDS is only for one. Run `codex login`, or "
    "unset it."
)
NO_VERSION = (
    "Codex was not started for this call: `codex --version` gave no version number, "
    "and AXIOM_ENCODE_CODEX_STREAM_IDLE_SECONDS needs one. Check the Codex CLI, or "
    "unset it."
)

_STAND_IN = """import json, os, sys, time
from pathlib import Path

plan = json.loads(Path(__file__).with_name("plan.json").read_text())
with Path(__file__).with_name("starts.jsonl").open("a") as starts:
    starts.write(json.dumps({"argv": sys.argv[1:], "names": sorted(os.environ)}) + "\\n")
if sys.argv[1:] == ["--version"]:
    time.sleep(plan["version_seconds"])
    print(plan["version"])
    sys.exit(plan["version_code"])
sys.stdin.read()
sys.stdout.write(plan["stdout"])
sys.stderr.write(plan["stderr"])
sys.exit(plan["code"])
"""


def error(message: object) -> dict:
    return {"type": "error", "message": message}


def failed(message: object) -> dict:
    return {"type": "turn.failed", "error": {"message": message}}


def item(kind: str, **fields: object) -> dict:
    return {"type": "item.completed", "item": {"type": kind, **fields}}


def stream(*events: dict) -> str:
    started = ({"type": "thread.started"}, {"type": "turn.started"})
    return "".join(json.dumps(event) + "\n" for event in (*started, *events))


SAID = item("agent_message", text="answer")
COMPLETED = {"type": "turn.completed", "usage": {"input_tokens": 1, "output_tokens": 1}}
WEBSOCKET = "stream disconnected before completion: idle timeout waiting for websocket"
SSE = "stream disconnected before completion: idle timeout waiting for SSE"


def reconnecting(reason: str, number: int = 2) -> dict:
    return error(f"Reconnecting... {number}/5 ({reason})")


def fallback(reason: str) -> dict:
    return item(
        "error", message=f"Falling back from WebSockets to HTTPS transport. {reason}"
    )


class Runner:
    """The real runner beside the stand-in, with a login file of the test's own."""

    def __init__(self, root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.monkeypatch = monkeypatch
        self.folder = root / "bin"
        self.folder.mkdir()
        script = self.folder / "stand_in.py"
        script.write_text(_STAND_IN)
        # A shell wrapper, not a Python shebang: a shebang line breaks on an
        # interpreter path that is long or contains a space.
        executable = self.folder / "fake-codex"
        python, path = shlex.quote(sys.executable), shlex.quote(str(script))
        executable.write_text(f'#!/bin/sh\nexec {python} {path} "$@"\n')
        executable.chmod(0o755)
        self.home = root / "home"
        self.home.mkdir()
        self.work = root / "workspace"
        self.work.mkdir()
        monkeypatch.setenv("CODEX_HOME", str(self.home))
        monkeypatch.setattr(evals, "resolve_codex_cli", lambda: str(executable))

    def switch(self, value: str | None) -> None:
        if value is not None:
            self.monkeypatch.setenv(SWITCH, value)
        elif SWITCH in os.environ:
            unset_variable(self.monkeypatch, SWITCH)

    def run(self, switch: str | None = None, login: object = SUBSCRIPTION, **plan):
        """The response, or the error that stopped the call, and Codex's starts."""

        self.switch(switch)
        plan = {
            "version": "codex-cli 0.177.3",
            "version_code": 0,
            "version_seconds": 0,
            "stdout": stream(SAID, COMPLETED),
            "stderr": "",
            "code": 0,
        } | plan
        (self.folder / "plan.json").write_text(json.dumps(plan))
        starts = self.folder / "starts.jsonl"
        starts.write_text("")
        file = self.home / "auth.json"
        file.unlink(missing_ok=True)
        if login is not None:
            file.write_text(login if isinstance(login, str) else json.dumps(login))
        workspace = evals.EvalWorkspace(
            root=self.work,
            source_text_file=self.work / "source.txt",
            manifest_file=self.work / "manifest.json",
        )
        try:
            response = evals._run_codex_prompt_eval(
                evals.parse_runner_spec("codex:test-model"), workspace, "Encode this."
            )
        except evals.CodexLoginLinkError as stopped:
            response = stopped
        return response, [json.loads(line) for line in starts.read_text().splitlines()]

    def plain_arguments(self) -> list[str]:
        """The arguments of a call without the switch."""

        return [
            "exec",
            "--json",
            "--skip-git-repo-check",
            "--ignore-user-config",
            "-o",
            str(self.work / ".codex-last-message.txt"),
            "-m",
            "test-model",
            "-c",
            'model_reasoning_effort="low"',
            "-C",
            str(self.work),
            "-s",
            "read-only",
            "-",
        ]


@pytest.fixture
def runner(tmp_path, monkeypatch) -> Runner:
    return Runner(tmp_path, monkeypatch)


def provider(arguments: list[str]) -> dict:
    """The provider entry in a call's arguments, read as Codex reads it."""

    name, _, value = arguments[-2].partition("=")
    assert name == "model_providers.axiom-openai"
    return tomllib.loads(f"entry = {value}")["entry"]


# -- the command ---------------------------------------------------------------


@pytest.mark.parametrize("value", [None, "", "0", "-5", "soon", "1.5"])
def test_without_the_switch_the_command_has_no_provider_entry(runner, value):
    response, starts = runner.run(value)
    assert [start["argv"] for start in starts] == [runner.plain_arguments()]
    assert response.text == "answer"
    assert set(evals._codex_timeout_policy()) == {
        "short_source",
        "long_source",
        "long_source_char_threshold",
    }
    assert list(response.trace) == [
        "provider",
        "backend",
        "model",
        "reasoning_effort",
        "timed_out",
        "timeout_stage",
        "timeout_reason",
        "stream_failure",
        "timeout_seconds",
        "wall_timeout_seconds",
        "idle_timeout_seconds",
        "codex_fallback_kill",
        "events",
    ]


def test_the_switch_adds_a_provider_entry_with_the_limit(runner):
    response, starts = runner.run("500")
    assert [start["argv"][0] for start in starts] == ["--version", "exec"]
    assert starts[0]["argv"] == ["--version"]
    arguments = starts[1]["argv"]
    assert arguments[:-5] + arguments[-1:] == runner.plain_arguments()
    assert [arguments[-5], arguments[-3]] == ["-c", "-c"]
    assert tomllib.loads(arguments[-4]) == {"model_provider": "axiom-openai"}
    assert provider(arguments) == {
        "name": "OpenAI",
        "wire_api": "responses",
        "requires_openai_auth": True,
        "supports_websockets": True,
        "supports_standalone_web_search": True,
        "http_headers": {"version": "0.177.3"},
        "stream_idle_timeout_ms": 500_000,
    }
    assert response.text == "answer"
    assert response.trace["stream_idle_timeout_seconds"] == 500


def test_the_limit_is_never_longer_than_the_wall_limit(runner):
    response, starts = runner.run("99999")
    wall = response.trace["wall_timeout_seconds"]
    assert provider(starts[1]["argv"])["stream_idle_timeout_ms"] == wall * 1000
    assert response.trace["stream_idle_timeout_seconds"] == wall
    # A suite's identity has the switch's own number.
    assert evals._codex_timeout_policy()["stream_idle_seconds"] == 99_999


def test_the_limit_is_never_longer_than_the_case_budget(runner):
    with evals._active_eval_case_budget(40):
        _, starts = runner.run("500")
    milliseconds = provider(starts[1]["argv"])["stream_idle_timeout_ms"]
    assert 0 < milliseconds <= 40_000


# -- the login -----------------------------------------------------------------


def without(name: str) -> dict:
    return {key: value for key, value in TOKENS.items() if key != name}


OTHER_LOGINS = {
    "no file": None,
    "an empty file": "",
    "no JSON": "not json",
    "a list": "[]",
    "null": "null",
    "a key alone": {"OPENAI_API_KEY": "invented-key"},
    "mode apikey": {"auth_mode": "apikey", "OPENAI_API_KEY": "invented-key"},
    "no mode, a key": {"OPENAI_API_KEY": "invented-key", "tokens": TOKENS},
    "no mode, an empty key": {"OPENAI_API_KEY": "", "tokens": TOKENS},
    "no tokens": {"auth_mode": "chatgpt"},
    "a list of tokens": {"auth_mode": "chatgpt", "tokens": ["invented-access"]},
    "a text for tokens": {"auth_mode": "chatgpt", "tokens": "invented-access"},
    "a blank access token": {
        "auth_mode": "chatgpt",
        "tokens": TOKENS | {"access_token": " "},
    },
    "no id token": {"auth_mode": "chatgpt", "tokens": without("id_token")},
    "no refresh token": {"auth_mode": "chatgpt", "tokens": without("refresh_token")},
    "an id token of one word": {
        "auth_mode": "chatgpt",
        "tokens": TOKENS | {"id_token": "word"},
    },
    "an id token of two parts": {
        "auth_mode": "chatgpt",
        "tokens": TOKENS | {"id_token": "head.body"},
    },
    "an id token with an empty part": {
        "auth_mode": "chatgpt",
        "tokens": TOKENS | {"id_token": "head..sign"},
    },
    "a personal access token": {
        "personal_access_token": "invented-personal",
        "tokens": TOKENS,
    },
    "a Bedrock key": {"bedrock_api_key": {"key": "invented"}, "tokens": TOKENS},
    "Bedrock access keys": {"bedrock_access_keys": {"id": "x"}, "tokens": TOKENS},
    "mode personalAccessToken": {"auth_mode": "personalAccessToken", "tokens": TOKENS},
    "a list for the mode": {"auth_mode": ["chatgpt"], "tokens": TOKENS},
}


@pytest.mark.parametrize("login", OTHER_LOGINS.values(), ids=OTHER_LOGINS)
def test_the_switch_needs_a_subscription_login(runner, monkeypatch, login):
    for name in KEYS:
        monkeypatch.setenv(name, "invented-environment-key")
    stopped, starts = runner.run("500", login)
    assert isinstance(stopped, evals.CodexLoginLinkError)
    assert str(stopped) == NO_SUBSCRIPTION
    assert starts == []
    # Without the switch the login isn't read here.
    response, starts = runner.run(None, login)
    assert response.text == "answer"
    assert [start["argv"] for start in starts] == [runner.plain_arguments()]


@pytest.mark.parametrize(
    "login",
    [
        SUBSCRIPTION,
        {"tokens": TOKENS},
        SUBSCRIPTION | {"OPENAI_API_KEY": "invented-key"},
    ],
    ids=["mode chatgpt", "no mode", "a saved key beside it"],
)
def test_a_subscription_starts_and_no_key_reaches_codex(runner, monkeypatch, login):
    for name in KEYS:
        monkeypatch.setenv(name, "invented-environment-key")
    response, starts = runner.run("500", login)
    assert response.text == "answer"
    assert len(starts) == 2
    for start in starts:
        assert not set(KEYS) & set(start["names"])


# -- the version ---------------------------------------------------------------


@pytest.mark.parametrize(
    "answer",
    [
        {"version": ""},
        {"version": "0.177.3"},
        {"version": "codex-cli dev"},
        {"version": 'codex-cli 0.177.3"'},
        {"version_code": 1},
        {"version_seconds": 20},
    ],
    ids=["nothing", "no name", "no number", "a quotation mark", "code 1", "too late"],
)
def test_the_switch_needs_a_version_number(runner, monkeypatch, answer):
    if "version_seconds" in answer:
        monkeypatch.setattr(evals, "_CODEX_VERSION_TIMEOUT_SECONDS", 1)
    stopped, starts = runner.run("500", **answer)
    assert isinstance(stopped, evals.CodexLoginLinkError)
    assert str(stopped) == NO_VERSION
    assert "exec" not in [argument for start in starts for argument in start["argv"]]


def test_a_version_may_have_a_suffix(runner):
    _, starts = runner.run("500", version="codex-cli 0.178.0-alpha.4")
    entry = provider(starts[1]["argv"])
    assert entry["http_headers"] == {"version": "0.178.0-alpha.4"}


# -- the record ----------------------------------------------------------------


def test_a_suite_has_another_identity_with_the_switch(runner, monkeypatch):
    monkeypatch.setattr(
        evals, "_git_checkout_execution_identity", lambda *_, **__: {"commit": "0" * 40}
    )
    digests = set()
    for value in (None, "500", "600"):
        runner.switch(value)
        identity = evals._build_eval_suite_execution_identity(Path("engine"), ())
        digests.add(evals._eval_suite_execution_identity_sha256(identity))
    assert len(digests) == 3


def board_reads(policy: dict) -> dict:
    identity = copy.deepcopy(_execution_identity())
    identity["runner_timeouts"]["codex"] = policy
    evidence = {
        "execution_identity": identity,
        "execution_identity_sha256": evals._eval_suite_execution_identity_sha256(
            identity
        ),
    }
    read, _ = eval_board._payload_execution_identity({"evidence": evidence}, "a suite")
    return read["runner_timeouts"]["codex"]


@pytest.mark.parametrize("value", [None, "500"])
def test_the_board_reads_the_policy_of_a_run(runner, value):
    runner.switch(value)
    policy = evals._codex_timeout_policy()
    assert board_reads(policy) == policy
    assert policy.get("stream_idle_seconds") == (500 if value else None)


@pytest.mark.parametrize(
    "more",
    [
        {"stream_idle_seconds": 0},
        {"stream_idle_seconds": True},
        {"stream_idle_seconds": "500"},
        {"stream_idle_seconds": None},
        {"stream_idle": 500},
    ],
)
def test_the_board_takes_only_a_whole_number_above_zero(runner, more):
    runner.switch(None)
    policy = evals._codex_timeout_policy() | more
    with pytest.raises(eval_board.EvalBoardError, match="runner timeout policy"):
        board_reads(policy)


# -- a stream that stayed silent -----------------------------------------------

SILENT = {
    "websocket": [error(WEBSOCKET)],
    "SSE": [error(SSE)],
    "reconnecting": [reconnecting(WEBSOCKET)],
    "reconnecting over HTTPS": [reconnecting(SSE)],
    "twice": [reconnecting(WEBSOCKET, 2), reconnecting(WEBSOCKET, 3)],
    "a failed turn of the same text": [error(WEBSOCKET), failed(WEBSOCKET)],
    "a failed turn alone": [failed(SSE)],
    "a failed turn without a message": [error(WEBSOCKET), failed(None)],
    "the warning": [fallback(WEBSOCKET)],
    "the warning and a new try": [fallback(WEBSOCKET), reconnecting(SSE, 1)],
}


@pytest.mark.parametrize("events", SILENT.values(), ids=SILENT)
def test_a_silent_stream_has_a_name_in_the_trace(runner, events):
    response, _ = runner.run(stdout=stream(*events), code=1)
    assert response.text == ""
    assert response.trace["stream_failure"] == "idle"


def test_the_name_changes_no_other_part_of_the_response(runner):
    response, _ = runner.run(stdout=stream(error(WEBSOCKET)), code=1)
    assert response.error == WEBSOCKET
    assert response.timeout_reason is None
    assert response.trace["timeout_reason"] is None
    assert response.timed_out is False
    assert response.codex_login_refused is False


COMMAND = item("command_execution", command="ls", aggregated_output="")
OTHER_ENDS = {
    "a command after the break": [reconnecting(WEBSOCKET), COMMAND],
    "a usage limit after the break": [
        reconnecting(WEBSOCKET),
        error("You've hit your usage limit. Try again later."),
    ],
    "another failed turn after the break": [reconnecting(WEBSOCKET), failed("boom")],
    "a break without a reason": [error("stream disconnected before completion")],
    "a letter more": [error(f"{WEBSOCKET}s")],
    "a letter more in brackets": [reconnecting(f"{SSE}s")],
    "a command's output": [
        item("command_execution", command="cat x", aggregated_output=WEBSOCKET)
    ],
    "a reasoning item": [item("reasoning", text=WEBSOCKET)],
    "another warning": [item("error", message=WEBSOCKET)],
    "a warning that isn't complete": [fallback(WEBSOCKET) | {"type": "item.started"}],
    "no message": [error(None)],
    "no event": [],
}


@pytest.mark.parametrize("events", OTHER_ENDS.values(), ids=OTHER_ENDS)
def test_another_last_word_has_no_name(runner, events):
    response, _ = runner.run(stdout=stream(*events), code=1)
    assert response.text == ""
    assert response.trace["stream_failure"] is None


@pytest.mark.parametrize(
    "events",
    [
        [reconnecting(WEBSOCKET), SAID, COMPLETED],
        [SAID, reconnecting(WEBSOCKET)],
        [item("agent_message", text=WEBSOCKET)],
    ],
    ids=["after the break", "before the break", "with the same words"],
)
def test_a_run_with_an_answer_has_no_name(runner, events):
    response, _ = runner.run(stdout=stream(*events))
    assert response.text
    assert response.trace["stream_failure"] is None


def test_the_log_and_broken_lines_do_not_count(runner):
    said = json.dumps(error(WEBSOCKET)) + "\n"
    response, _ = runner.run(stdout=stream(), stderr=said, code=1)
    assert response.trace["stream_failure"] is None
    for text in ("", "not json", WEBSOCKET, json.dumps(WEBSOCKET), "401\nnull\n[]\n"):
        assert codex_cli.codex_reports_idle_stream(text) is False
    for event in ({"type": ["error"], "message": WEBSOCKET}, {"type": "turn.failed"}):
        assert codex_cli.codex_reports_idle_stream(json.dumps(event)) is False
