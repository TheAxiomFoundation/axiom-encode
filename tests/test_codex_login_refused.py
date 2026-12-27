"""`encode` exits 77 when the provider refuses the Codex login, and only then (#2776).

The command tests run the real `encode` command and the real Codex runner on a
stand-in executable that replays a JSONL event stream and counts its starts.
"""

from __future__ import annotations

import json
import os
import shlex
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from axiom_encode import cli, codex_cli
from axiom_encode.cli import cmd_encode
from axiom_encode.harness import evals, validator_pipeline
from axiom_encode.harness.encoding_db import EncodingDB
from tests.eval_evidence_fixtures import (
    TEST_APPLY_PRIVATE_KEY_B64,
    TEST_APPLY_PUBLIC_KEY_B64,
    install_test_eval_evidence_keys,
)

REFUSED = 77
SECRET = "rt_invented-refresh-token-value"
ACCOUNT = "acct-invented-0123456789abcdef"

# REFRESH_TOKEN_*_MESSAGE in codex-rs/login/src/auth/manager.rs, Codex 0.177.3.
EXPIRED = (
    "Your access token could not be refreshed because your refresh token has "
    "expired. Please log out and sign in again."
)
REUSED = (
    "Your access token could not be refreshed because your refresh token was "
    "already used. Please log out and sign in again."
)
REVOKED = (
    "Your access token could not be refreshed because your refresh token was "
    "revoked. Please log out and sign in again."
)
UNKNOWN = "Your access token could not be refreshed. Please log out and sign in again."
ACCOUNT_MISMATCH = (
    "Your access token could not be refreshed because you have since logged "
    "out or signed in to another account. Please sign in again."
)
REFRESH_REFUSALS = [EXPIRED, REUSED, REVOKED, UNKNOWN, ACCOUNT_MISMATCH]

STATUS_401 = "unexpected status 401 Unauthorized"
URL = ", url: https://chatgpt.com/backend-api/codex/responses, cf-ray: 0-IAD"
CREDENTIAL_401S = [
    STATUS_401,
    STATUS_401 + URL,
    f"{STATUS_401}: Unknown error{URL}",
    f'{STATUS_401}: {{"detail":"Unauthorized"}}{URL}',
    f"{STATUS_401}: Missing bearer or basic authentication in header{URL}",
    f"{STATUS_401}: Your authentication token has been invalidated. "
    f"Please try signing in again.{URL}",
    f"{STATUS_401}: Incorrect API key provided.{URL}",
    f"{STATUS_401}: Unauthorized{URL}",
    f'{STATUS_401}: {{"detail":{{"code":"token_expired"}}}}{URL}',
    f"{STATUS_401}: Unknown error{URL}, auth error code: token_expired",
]

MODEL_400 = (
    '{"type":"error","status":400,"error":{"type":"invalid_request_error",'
    '"message":"The \'gpt-6-luna\' model is not supported when using Codex '
    'with a ChatGPT account."}}'
)
USAGE_LIMIT = "You've hit your usage limit. Try again later."
# For a ChatGPT login, Codex looks up workspace routing before a model request.
# This is DiscoveryUnauthorized in codex-rs/app-server/src/request_processors/
# account_processor/workspace_routing.rs, Codex 0.177.3. It covers a login still
# refused after a good token refresh, and a refresh that failed for a passing
# reason, so it doesn't prove a refusal.
ROUTING_401 = "workspace routing discovery unauthorized (401)"
# Not the login, or not clear that it is.
OTHER_ERRORS = [
    MODEL_400,
    USAGE_LIMIT,
    ROUTING_401,
    f"{STATUS_401}: The 'gpt-6-luna' model is not supported when using Codex "
    f"with a ChatGPT account.{URL}",
    f"{STATUS_401}: Your token has no access to this model.{URL}",
    f"{STATUS_401}: You've hit your usage limit. Sign in to upgrade.{URL}",
    f"{STATUS_401}: You have insufficient permissions for this operation. "
    f"Missing scopes: api.responses.write.{URL}",
    f'{STATUS_401}: {{"detail":"Invalid token","code":"model_not_found"}}{URL}',
    f'{STATUS_401}: {{"detail":"Invalid token","code":"insufficient_quota"}}{URL}',
    f"{STATUS_401}: Your plan does not include Codex. Sign in to change it.{URL}",
    f"{STATUS_401}: Unauthorized region.{URL}",
    f"{STATUS_401}: Your request was blocked.{URL}",
    f"unexpected status 403 Forbidden: Invalid token{URL}",
    f"unexpected status 400 Bad Request: {REVOKED}{URL}",
    f"Reconnecting... 2/5 ({STATUS_401}{URL})",
    f"Reconnecting... 2/5 ({REVOKED})",
    "Failed to refresh token: 503 Service Unavailable",
    "stream disconnected before completion",
]


def error(message: object) -> dict:
    return {"type": "error", "message": message}


def failed(message: object) -> dict:
    return {"type": "turn.failed", "error": {"message": message}}


def item(kind: str, **fields: object) -> dict:
    return {"type": "item.completed", "item": {"type": kind, **fields}}


def said(text: str) -> dict:
    return item("agent_message", text=text)


COMPLETED = {"type": "turn.completed", "usage": {"input_tokens": 1, "output_tokens": 1}}
STARTED = [{"type": "thread.started", "thread_id": "t"}, {"type": "turn.started"}]


def stream(*events: dict) -> str:
    return "".join(json.dumps(event) + "\n" for event in (*STARTED, *events))


# -- reading Codex's events ----------------------------------------------------


@pytest.mark.parametrize("message", REFRESH_REFUSALS + CREDENTIAL_401S)
@pytest.mark.parametrize("ending", ["error", "turn.failed", "both"])
def test_a_refused_login_is_read_from_codex_events(message, ending):
    events = {
        "error": [error(message)],
        "turn.failed": [failed(message)],
        "both": [error(message), failed(message)],
    }[ending]
    assert codex_cli.codex_reports_refused_login(stream(*events)) is True


@pytest.mark.parametrize("message", OTHER_ERRORS)
def test_other_errors_are_not_a_refused_login(message):
    events = stream(error(message), failed(message))
    assert codex_cli.codex_reports_refused_login(events) is False


@pytest.mark.parametrize("message", [REVOKED, STATUS_401 + URL])
@pytest.mark.parametrize(
    "event",
    [
        said,
        lambda text: said(stream(error(text), failed(text))),
        lambda text: item("reasoning", text=text),
        lambda text: item("error", message=text),
        lambda text: item("command_execution", command="cat x", aggregated_output=text),
        lambda text: {"type": "warning", "message": text},
    ],
)
def test_quoted_words_are_not_a_refused_login(message, event):
    quoted = event(message)
    assert codex_cli.codex_reports_refused_login(stream(quoted, COMPLETED)) is False
    assert codex_cli.codex_reports_refused_login(stream(quoted)) is False
    ended = stream(quoted, error("boom"), failed("boom"))
    assert codex_cli.codex_reports_refused_login(ended) is False


def test_a_line_separator_in_an_event_does_not_split_it():
    # U+2028 is legal unescaped inside a JSON string. An answer that holds one
    # still shows that the turn went on.
    text = f"one{chr(0x2028)}two"
    answer = json.dumps(said(text), ensure_ascii=False) + "\n"
    assert (
        codex_cli.codex_reports_refused_login(stream(error(REVOKED)) + answer) is False
    )


@pytest.mark.parametrize("message", [REVOKED, STATUS_401 + URL])
def test_codex_last_word_on_the_turn_decides(message):
    read = codex_cli.codex_reports_refused_login
    # The turn went on, or ended for another reason.
    assert read(stream(error(message), said("module"), COMPLETED)) is False
    assert read(stream(error(message), COMPLETED)) is False
    assert read(stream(error(message), said("still working"))) is False
    assert read(stream(error(message), error("boom"), failed("boom"))) is False
    # It reconnected first and was refused in the end.
    reconnect = error("Reconnecting... 1/5 (stream disconnected)")
    assert read(stream(reconnect, error(message), failed(message))) is True
    # A failed turn without a message adds nothing to the error before it.
    assert read(stream(error(message), failed(None))) is True
    # Codex closes an open to-do list between the error and the failed turn.
    todo = item("todo_list", items=[])
    assert read(stream(error(message), todo, failed(message))) is True


@pytest.mark.parametrize(
    "text",
    [
        "",
        "not json",
        REVOKED,
        json.dumps(REVOKED),
        "401\nnull\n[]\n",
        json.dumps([error(REVOKED)]),
        json.dumps({"type": "error"}),
        json.dumps({"type": ["error"], "message": REVOKED}),
        json.dumps(error({"message": REVOKED})),
        json.dumps({"type": "turn.failed", "error": REVOKED}),
        json.dumps({"type": "turn.failed"}),
    ],
)
def test_anything_but_a_codex_failure_event_is_ignored(text):
    assert codex_cli.codex_reports_refused_login(text) is False


# -- the command ---------------------------------------------------------------

BUNDLE = (
    "=== FILE: 2.yaml ===\n"
    "format: rulespec/v1\nmodule:\n  summary: test\nrules:\n- name: probe_value\n"
    "=== FILE: 2.test.yaml ===\n[]\n"
)

_REPLAY = """import json, sys
from pathlib import Path

sys.stdin.read()
root = Path(__file__).parent
starts = root / "starts"
count = len(starts.read_text()) if starts.exists() else 0
starts.write_text("x" * (count + 1))
runs = json.loads((root / "runs.json").read_text())
run = runs[min(count, len(runs) - 1)]
sys.stdout.write(run["stdout"])
sys.stderr.write(run.get("stderr", ""))
sys.exit(run.get("code", 0))
"""


class StandIn:
    """An executable that replays one recorded run per start."""

    def __init__(self, root: Path, *runs: dict):
        root.mkdir()
        self.root = root
        (root / "runs.json").write_text(json.dumps(runs))
        (root / "replay.py").write_text(_REPLAY)
        self.path = root / "codex"
        self.path.write_text(
            f"#!/bin/sh\nexec {shlex.quote(sys.executable)} "
            f'{shlex.quote(str(root / "replay.py"))} "$@"\n'
        )
        self.path.chmod(0o755)

    @property
    def starts(self) -> int:
        starts = self.root / "starts"
        return len(starts.read_text()) if starts.exists() else 0


def refused_run(message: str) -> dict:
    return {"stdout": stream(error(message), failed(message)), "code": 1}


def answer_run(text: str = BUNDLE) -> dict:
    return {"stdout": stream(said(text), COMPLETED)}


def _metrics(issue: str | None = None) -> evals.EvalArtifactMetrics:
    issues = [issue] if issue else []
    return evals.EvalArtifactMetrics(
        compile_pass=True,
        compile_issues=[],
        ci_pass=not issues,
        ci_issues=issues,
        embedded_source_present=True,
        grounded_numeric_count=0,
        ungrounded_numeric_count=0,
        grounding=[],
    )


@pytest.fixture
def encode(tmp_path, monkeypatch, capsys):
    """Run `encode --backend codex`; return its exit code, stand-in and output."""
    home = tmp_path / "codex-home"
    home.mkdir()
    (home / "auth.json").write_text(
        json.dumps({"tokens": {"refresh_token": SECRET, "account_id": ACCOUNT}})
    )
    monkeypatch.setenv("CODEX_HOME", str(home))

    def run(*runs: dict, issue: str | None = None, validate=None, **overrides):
        from tests import test_cli

        install_test_eval_evidence_keys(
            monkeypatch,
            apply_private_key=TEST_APPLY_PRIVATE_KEY_B64,
            apply_public_key=TEST_APPLY_PUBLIC_KEY_B64,
        )
        codex = StandIn(tmp_path / "generator", *runs)
        monkeypatch.setattr(evals, "resolve_codex_cli", lambda: str(codex.path))
        overrides = {"sync": False, "escalation_enabled": True, **overrides}
        args = test_cli.TestCmdEncode()._make_args(tmp_path, **overrides)
        run.args = args
        validate = validate or (lambda **_kwargs: _metrics(issue))
        with (
            patch.object(evals, "evaluate_artifact", side_effect=validate),
            # The `--apply` check of the module, which needs a real engine.
            patch.object(
                cli,
                "_validate_generated_encoding_in_policy_overlay",
                return_value=(issue is None, [issue] if issue else [], {}),
            ),
            patch.dict(os.environ, test_cli.TEST_APPLY_SIGNING_ENV),
            pytest.raises(SystemExit) as stopped,
        ):
            cmd_encode(args)
        return stopped.value.code, codex, capsys.readouterr()

    return run


@pytest.mark.parametrize("apply", [False, True])
@pytest.mark.parametrize("message", [*REFRESH_REFUSALS, STATUS_401 + URL])
def test_encode_exits_77_after_one_codex_start(encode, message, apply):
    code, codex, output = encode(refused_run(message), apply=apply)

    assert code == REFUSED
    assert codex.starts == 1
    lines = [line for line in output.out.splitlines() if "login refused" in line]
    assert len(lines) == 1
    # The run is still recorded, as a failure.
    [row] = EncodingDB(encode.args.db).get_recent_runs(limit=2)
    assert [iteration.success for iteration in row.iterations] == [False]


def test_encode_exits_77_without_escalation(encode):
    """`--no-escalation` records the run before the apply step."""
    code, codex, output = encode(refused_run(REVOKED), escalation_enabled=False)
    assert (code, codex.starts) == (REFUSED, 1)
    assert output.out.count("login refused") == 1


@pytest.mark.parametrize("apply", [False, True])
@pytest.mark.parametrize("code", [0, 1])
def test_a_refusal_after_a_complete_module_is_not_tried_again(encode, apply, code):
    """Codex can print a whole module and lose its login later in the turn."""
    run = {"stdout": stream(said(BUNDLE), failed(REVOKED)), "code": code}
    status, codex, _output = encode(run, issue="rejected", apply=apply)
    assert (status, codex.starts) == (REFUSED, 1)


@pytest.mark.parametrize(
    "run",
    [
        refused_run(f"{STATUS_401}: Your token timed out. Sign in again.{URL}"),
        {"stdout": stream(failed(REVOKED)), "code": 0},
    ],
    ids=["reads-like-a-timeout", "only-turn-failed"],
)
def test_a_refusal_never_starts_the_missing_module_retry(encode, run):
    code, codex, _output = encode(run)
    assert (code, codex.starts) == (REFUSED, 1)


@pytest.mark.parametrize("issue", [None, "rejected"])
def test_a_module_in_a_turn_that_only_failed_keeps_its_result(
    encode, monkeypatch, issue
):
    """Without an `error` event the runner reports no error, as before.

    So the module is judged on its own, here and in a suite. An accepted one
    exits 0. A rejected one exits 77, because a retry needs the refused login.
    """
    results = []
    build = evals._run_single_eval

    def keep(*args, **kwargs):
        results.append(build(*args, **kwargs))
        return results[-1]

    monkeypatch.setattr(evals, "_run_single_eval", keep)
    run = {"stdout": stream(said(BUNDLE), failed(REVOKED)), "code": 0}
    code, codex, _output = encode(run, issue=issue)

    [result] = results
    assert (code, codex.starts) == (REFUSED if issue else 0, 1)
    assert result.error == (
        "Generated RuleSpec failed CI validation" if issue else None
    )


def test_a_login_refused_on_a_later_start_gives_77(encode):
    # The first answer holds no module, so the encoder asks once more.
    code, codex, _output = encode(answer_run("I will start."), refused_run(REVOKED))
    assert (code, codex.starts) == (REFUSED, 2)


def test_a_login_refused_on_an_escalated_try_gives_77(encode):
    code, codex, _output = encode(answer_run(), refused_run(REVOKED), issue="rejected")
    assert (code, codex.starts) == (REFUSED, 2)
    [row] = EncodingDB(encode.args.db).get_recent_runs(limit=2)
    assert len(row.iterations) == 2


def test_no_token_or_account_is_printed(encode):
    message = f"{STATUS_401}: Invalid token {SECRET} for {ACCOUNT}{URL}"
    run = {**refused_run(message), "stderr": f"auth {SECRET} {ACCOUNT}\n"}
    code, _codex, output = encode(run)
    assert code == REFUSED
    for text in (output.out, output.err):
        assert SECRET not in text
        assert ACCOUNT not in text


@pytest.mark.parametrize("message", [MODEL_400, USAGE_LIMIT])
def test_an_unavailable_model_and_a_usage_limit_exit_1(encode, message):
    code, codex, output = encode(refused_run(message))
    assert (code, codex.starts) == (1, 1)
    assert "login refused" not in output.out


def test_a_401_from_the_workspace_routing_lookup_exits_1(encode):
    """A known limit: this can be a refused login, but its text can't prove it."""
    code, codex, output = encode(refused_run(ROUTING_401))
    assert (code, codex.starts) == (1, 1)
    assert "login refused" not in output.out


def test_a_reconnect_before_a_completed_turn_does_not_exit_77(encode):
    events = stream(error(STATUS_401 + URL), said(BUNDLE), COMPLETED)
    code, codex, output = encode({"stdout": events})
    # Codex reconnected and completed the turn, so its answer counts.
    assert (code, codex.starts) == (0, 1)
    assert "login refused" not in output.out


def test_the_words_in_an_answer_a_command_or_a_log_do_not_exit_77(encode):
    quote = stream(error(REVOKED), failed(REVOKED))
    events = stream(
        item("command_execution", command="cat log", aggregated_output=quote),
        said(quote + BUNDLE),
        COMPLETED,
    )
    code, _codex, output = encode({"stdout": events, "stderr": quote})
    assert code != REFUSED
    assert "login refused" not in output.out


def test_the_words_in_a_log_of_a_failed_run_do_not_exit_77(encode):
    quote = stream(error(REVOKED), failed(REVOKED))
    # Without a final newline the log starts on the last event's line.
    events = stream(error("boom"), failed("boom")).rstrip("\n")
    code, _codex, output = encode({"stdout": events, "stderr": quote, "code": 1})
    assert code == 1
    assert "login refused" not in output.out


@pytest.mark.parametrize("issue", ["rejected", REVOKED, STATUS_401 + URL])
def test_a_rejected_module_exits_1(encode, issue):
    code, codex, output = encode(answer_run(), issue=issue)
    assert code == 1
    assert codex.starts > 1  # Tried again and escalated, as before.
    assert "login refused" not in output.out


@pytest.mark.parametrize("flagged", [False, True])
def test_an_accepted_module_exits_0(encode, monkeypatch, flagged):
    build = evals._run_single_eval

    def accepted(*args, **kwargs):
        result = build(*args, **kwargs)
        result.codex_login_refused = flagged
        return result

    monkeypatch.setattr(evals, "_run_single_eval", accepted)
    code, codex, output = encode(answer_run())
    assert (code, codex.starts) == (0, 1)
    assert "login refused" not in output.out


def test_a_missing_login_still_exits_1(encode, tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "no-login"))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    code, codex, _output = encode(answer_run())
    assert (code, codex.starts) == (1, 0)


def test_a_refused_reviewer_login_is_reported_and_does_not_exit_77(
    encode, tmp_path, monkeypatch
):
    """The reviewer's Codex is a separate login; the module was accepted."""
    reviewer = StandIn(tmp_path / "reviewer", refused_run(REVOKED))
    monkeypatch.setattr(
        validator_pipeline, "resolve_codex_cli", lambda: str(reviewer.path)
    )
    monkeypatch.setenv("AXIOM_ENCODE_REVIEWER_CLI", "codex")

    def validate(*, rulespec_file, **_kwargs):
        pipeline = validator_pipeline.ValidatorPipeline(
            policy_repo_path=rulespec_file.parent,
            axiom_rules_path=tmp_path / "missing-engine",
            local_corpus_release=None,
            enable_oracles=False,
        )
        review = pipeline._run_reviewer("generalist-reviewer", rulespec_file)
        metrics = _metrics()
        metrics.generalist_review_pass = review.passed
        metrics.generalist_review_score = review.score
        metrics.generalist_review_issues = review.issues
        return metrics

    code, codex, output = encode(answer_run(), validate=validate)
    assert (code, codex.starts, reviewer.starts) == (0, 1, 1)
    assert "generalist_review=error" in output.out
    assert "refresh token was revoked" in output.out
    assert "did not produce a review" in output.err
    assert "login refused" not in output.out


# -- suites --------------------------------------------------------------------


def test_a_refused_login_stays_a_scored_suite_failure(encode, monkeypatch):
    """Nothing about the refusal enters a persisted row or its class."""
    results = []
    build = evals._run_single_eval

    def keep(*args, **kwargs):
        results.append(build(*args, **kwargs))
        return results[-1]

    monkeypatch.setattr(evals, "_run_single_eval", keep)
    code, _codex, _output = encode(refused_run(REVOKED))

    assert code == REFUSED
    [result] = results
    assert (result.success, result.failure_kind) == (False, "error")
    assert evals._eval_result_generation_infrastructure_failure(result) is None
    assert result.codex_login_refused is True
    payload = result.to_dict()
    assert "codex_login_refused" not in payload
    assert payload["error"] == REVOKED
    result.codex_login_refused = False
    assert result.to_dict() == payload
