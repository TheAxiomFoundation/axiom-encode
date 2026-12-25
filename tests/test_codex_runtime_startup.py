"""A degraded Codex tool runtime must not yield an accepted encoding answer."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from axiom_encode.harness import evals
from axiom_encode.harness.evals import (
    _CodexWaitResult,
    _run_codex_prompt_eval,
    parse_runner_spec,
    prepare_eval_workspace,
)
from tests.environment_assertions import hides_environment

ANSWER = {
    "type": "item.completed",
    "item": {"type": "agent_message", "text": "candidate"},
}
COMPLETED = {
    "type": "turn.completed",
    "usage": {"input_tokens": 10, "output_tokens": 4},
}
DROPPED = {
    "type": "error",
    "message": "Reconnecting... 2/5 (stream disconnected before completion)",
}
FAILED = {"type": "turn.failed", "error": {"message": DROPPED["message"]}}


def _response(tmp_path, events, *, final_file=None, exit_code=0, stderr_text=""):
    runner = parse_runner_spec("codex:gpt-6.1-sol")
    policy_root = tmp_path / "rulespec-us" / "us-az"
    policy_root.mkdir(parents=True)
    workspace = prepare_eval_workspace(
        citation="us-az/manual/example/block-1",
        runner=runner,
        output_root=tmp_path / "out",
        source_text="Example source.",
        axiom_rules_path=policy_root,
        mode="cold",
        extra_context_paths=[],
    )

    class FakeProcess:
        @hides_environment
        def __init__(self, cmd, stdout, stderr, text, cwd, stdin=None, env=None):
            self.returncode = exit_code
            stdout.write("".join(json.dumps(event) + "\n" for event in events))
            stdout.flush()
            stderr.write(stderr_text)
            stderr.flush()
            if final_file:
                Path(cwd, ".codex-last-message.txt").write_text(final_file)

    with (
        patch("axiom_encode.harness.evals.subprocess.Popen", FakeProcess),
        patch(
            "axiom_encode.harness.evals._wait_for_codex_process",
            return_value=_CodexWaitResult(),
        ),
    ):
        return _run_codex_prompt_eval(runner, workspace, "prompt")


@pytest.mark.parametrize(
    "item_type,message,fatal",
    [
        (
            "error",
            "Code Mode is unavailable because failed to spawn code-mode host "
            "/opt/trusted/bin/codex-code-mode-host: host executable was not found. "
            "Code mode will fail closed; enable `features.code_mode_host` and "
            "install `codex-code-mode-host`.",
            True,
        ),
        ("error", "Code Mode is unavailable because host initialization failed.", True),
        (
            "error",
            "Command failed: file does not exist; retry with correct path.",
            False,
        ),
        (
            "agent_message",
            "Code Mode is unavailable because quoted source says so.",
            False,
        ),
    ],
)
@pytest.mark.parametrize("last_message_file", [False, True])
def test_runtime_error_cannot_be_hidden_by_completed_turn_or_final_file(
    tmp_path, item_type, message, fatal, last_message_file
):
    events = [
        {"type": "thread.started"},
        {
            "type": "item.completed",
            "item": {
                "type": item_type,
                "text" if item_type == "agent_message" else "message": message,
            },
        },
        {"type": "turn.started"},
        ANSWER,
        COMPLETED,
    ]

    response = _response(
        tmp_path,
        events,
        final_file="candidate from file" if last_message_file else None,
    )

    assert response.trace["events"] == events
    assert response.tokens.input_tokens == 10
    if fatal:
        assert response.text == ""
        assert response.error == "Codex runtime initialization failed: " + message
    else:
        assert response.error is None
        assert response.text == (
            "candidate from file"
            if last_message_file
            else (
                message + "\ncandidate" if item_type == "agent_message" else "candidate"
            )
        )


@pytest.mark.parametrize(
    "events,exit_code,error",
    [
        # The connection came back and the turn completed.
        ([DROPPED, ANSWER, COMPLETED], 0, None),
        ([ANSWER, DROPPED, DROPPED, COMPLETED], 0, None),
        # Codex gave up, or the stream ends with the error.
        ([DROPPED], 1, DROPPED["message"]),
        ([ANSWER, DROPPED], 0, DROPPED["message"]),
        ([DROPPED, FAILED], 1, DROPPED["message"]),
        ([ANSWER, COMPLETED, DROPPED], 0, DROPPED["message"]),
    ],
)
def test_a_dropped_connection_fails_the_eval_only_if_the_turn_did_not_complete(
    tmp_path, events, exit_code, error
):
    assert _response(tmp_path, events, exit_code=exit_code).error == error


def test_a_completed_turn_does_not_excuse_a_failed_process(tmp_path):
    response = _response(tmp_path, [DROPPED, ANSWER, COMPLETED], exit_code=1)

    # Not the whole stream, which holds the model's answer.
    assert response.error == DROPPED["message"]


def test_a_failed_process_keeps_stderr_beside_a_recovered_stream_error(tmp_path):
    response = _response(
        tmp_path,
        [DROPPED, ANSWER, COMPLETED],
        exit_code=1,
        stderr_text="You've hit your usage limit.\n",
    )

    assert response.error == DROPPED["message"] + "\nYou've hit your usage limit."


SKILLS_COMMAND = {
    "type": "item.completed",
    "item": {
        "type": "command_execution",
        "command": "cat policyengine-skills/snap/SKILL.md",
    },
}


def test_a_completed_turn_does_not_excuse_a_disallowed_command(tmp_path):
    response = _response(tmp_path, [SKILLS_COMMAND, DROPPED, ANSWER, COMPLETED])

    assert "PolicyEngine skills" in response.error
    assert DROPPED["message"] not in response.error


@pytest.mark.parametrize("command_first", [True, False])
def test_a_usage_limit_stays_readable_beside_a_disallowed_command(
    tmp_path, command_first
):
    limit = {"type": "error", "message": "You've hit your usage limit."}
    events = [SKILLS_COMMAND, limit] if command_first else [limit, SKILLS_COMMAND]

    response = _response(tmp_path, [*events, FAILED], exit_code=1)

    assert "PolicyEngine skills" in response.error
    assert limit["message"] in response.error


def test_a_stream_error_that_is_not_text_is_stored_as_text(tmp_path):
    error = {"type": "error", "message": {"code": "server_overloaded"}}

    response = _response(tmp_path, [SKILLS_COMMAND, error, FAILED], exit_code=1)

    assert "PolicyEngine skills" in response.error
    assert "server_overloaded" in response.error


@pytest.mark.parametrize("disallowed", [True, False])
def test_a_second_try_never_clears_a_disallowed_command(tmp_path, disallowed):
    timed_out = {
        "type": "error",
        "message": "Reconnecting... 5/5 (error sending request: operation timed out)",
    }
    events = [timed_out, FAILED]
    first = _response(
        tmp_path / "first",
        [SKILLS_COMMAND, *events] if disallowed else events,
        exit_code=1,
    )
    second = _response(tmp_path / "second", [ANSWER, COMPLETED])
    workspace = prepare_eval_workspace(
        citation="us-az/manual/example/block-1",
        runner=parse_runner_spec("codex:gpt-6.1-sol"),
        output_root=tmp_path / "out",
        source_text="Example source.",
        axiom_rules_path=tmp_path / "first" / "rulespec-us" / "us-az",
        mode="cold",
        extra_context_paths=[],
    )

    with (
        patch.object(evals, "_run_prompt_eval", side_effect=[first, second]) as calls,
        patch.object(evals, "_materialize_eval_artifact", return_value=False),
    ):
        response, *_ = evals._run_prompt_eval_with_empty_artifact_retry(
            parse_runner_spec("codex:gpt-6.1-sol"),
            workspace,
            "prompt",
            tmp_path / "out" / "block-1.yaml",
            "Example source.",
            "block-1.yaml",
            True,
        )

    # The stream error alone still gets its second try.
    assert calls.call_count == (1 if disallowed else 2)
    if disallowed:
        assert "PolicyEngine skills" in response.error
        assert timed_out["message"] in response.error
    else:
        assert response.error is None
