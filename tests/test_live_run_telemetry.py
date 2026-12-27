"""Tests for live encode-run presence telemetry."""

import hashlib
import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from axiom_encode import live_run_telemetry
from axiom_encode.live_run_telemetry import (
    ENCODE_PHASES,
    PHASE_APPLY,
    PHASE_GENERATE,
    PHASE_RESOLVE,
    PHASE_REVIEW,
    PHASE_VALIDATE,
    PROMOTION_STAGE_PHASES,
    LiveRunTelemetry,
    PromotionLiveRun,
    abnormal_exit_outcome,
    first_typed_check_id,
    github_run_identity,
    report_phase,
    report_promotion_stage,
    runner_identity,
    telemetry_mode,
)
from tests.environment_assertions import (
    hides_environment,
    raising,
    unset_variable,
)

_GITHUB_ENV_VARS = (
    "GITHUB_ACTIONS",
    "GITHUB_RUN_ID",
    "GITHUB_RUN_ATTEMPT",
    "GITHUB_SERVER_URL",
    "GITHUB_REPOSITORY",
    "GITHUB_WORKFLOW",
)


def _clear_github_env(monkeypatch):
    # The suite itself runs in GitHub Actions; identity tests must not see
    # the real run.
    for name in _GITHUB_ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def _github_env(monkeypatch, **overrides):
    _clear_github_env(monkeypatch)
    values = {
        "GITHUB_ACTIONS": "true",
        "GITHUB_RUN_ID": "12345678901",
        "GITHUB_RUN_ATTEMPT": "2",
        "GITHUB_SERVER_URL": "https://github.com",
        "GITHUB_REPOSITORY": "TheAxiomFoundation/axiom-encode",
        "GITHUB_WORKFLOW": "Targeted signed re-encode",
    }
    values.update(overrides)
    for name, value in values.items():
        if value is not None:
            monkeypatch.setenv(name, value)


def _mock_client():
    client = MagicMock()
    table = client.schema.return_value.table.return_value
    table.insert.return_value.execute.return_value = MagicMock()
    query = table.update.return_value
    query.eq.return_value = query
    query.execute.return_value = MagicMock()
    return client, table


def _configured_env(monkeypatch):
    monkeypatch.setenv("AXIOM_ENCODE_SUPABASE_URL", "https://example.supabase.co")
    monkeypatch.setenv("AXIOM_ENCODE_SUPABASE_SECRET_KEY", "secret")
    # These tests exercise the enabled path with mocked transports; the
    # explicit "on" override is the only way past the in-test detection.
    monkeypatch.setenv("AXIOM_ENCODE_TELEMETRY", "on")


def _ingest_env(monkeypatch):
    monkeypatch.delenv("AXIOM_ENCODE_SUPABASE_URL", raising=False)
    monkeypatch.delenv("AXIOM_ENCODE_SUPABASE_SECRET_KEY", raising=False)
    monkeypatch.setenv("AXIOM_ENCODE_TELEMETRY", "on")


def _mock_urlopen(status=204):
    response = MagicMock()
    response.status = status
    response.__enter__ = lambda self: self
    response.__exit__ = lambda self, *args: None
    return patch(
        "axiom_encode.live_run_telemetry.urllib.request.urlopen",
        return_value=response,
    )


def _ingest_payloads(urlopen_mock):
    return [
        json.loads(call.args[0].data.decode("utf-8"))
        for call in urlopen_mock.call_args_list
    ]


def _phase_updates(table):
    """The phase carried by each live-row update, in order (None if absent)."""
    return [call.args[0].get("phase") for call in table.update.call_args_list]


def _wait_for_calls(mock, count, timeout=5.0, *, exact=True):
    """Wait for the heartbeat thread to have sent ``count`` requests."""
    deadline = time.monotonic() + timeout
    while mock.call_count < count and time.monotonic() < deadline:
        time.sleep(0.002)
    if exact:
        assert mock.call_count == count, (mock.call_count, count)
    else:
        assert mock.call_count >= count, (mock.call_count, count)


class TestRunnerIdentity:
    def test_contains_machine_fields(self, monkeypatch):
        _clear_github_env(monkeypatch)
        identity = runner_identity()
        assert set(identity) == {"hostname", "username", "platform", "pid", "is_ci"}
        assert isinstance(identity["pid"], int)
        assert isinstance(identity["is_ci"], bool)

    def test_carries_github_run_identity_inside_actions(self, monkeypatch):
        _github_env(monkeypatch)
        identity = runner_identity()
        assert identity["is_ci"] is True
        assert identity["github_run_id"] == "12345678901"
        assert identity["github_run_attempt"] == 2
        assert identity["github_run_url"] == (
            "https://github.com/TheAxiomFoundation/axiom-encode"
            "/actions/runs/12345678901"
        )
        assert identity["github_workflow"] == "Targeted signed re-encode"


class TestGithubRunIdentity:
    def test_full_actions_environment(self, monkeypatch):
        _github_env(monkeypatch)
        assert github_run_identity() == {
            "github_run_id": "12345678901",
            "github_run_attempt": 2,
            "github_run_url": (
                "https://github.com/TheAxiomFoundation/axiom-encode"
                "/actions/runs/12345678901"
            ),
            "github_workflow": "Targeted signed re-encode",
        }

    def test_absent_outside_actions(self, monkeypatch):
        _clear_github_env(monkeypatch)
        assert github_run_identity() == {}

    def test_run_vars_without_github_actions_flag_are_ignored(self, monkeypatch):
        _github_env(monkeypatch, GITHUB_ACTIONS=None)
        assert github_run_identity() == {}
        _github_env(monkeypatch, GITHUB_ACTIONS="false")
        assert github_run_identity() == {}

    def test_missing_or_malformed_run_id_reports_nothing(self, monkeypatch):
        _github_env(monkeypatch, GITHUB_RUN_ID=None)
        assert github_run_identity() == {}
        for bad in ("", "abc", "12 34", "-1", "1" * 21):
            _github_env(monkeypatch, GITHUB_RUN_ID=bad)
            assert github_run_identity() == {}, bad

    def test_partial_environment_reports_only_what_is_well_formed(self, monkeypatch):
        _github_env(
            monkeypatch,
            GITHUB_RUN_ATTEMPT=None,
            GITHUB_SERVER_URL=None,
            GITHUB_WORKFLOW=None,
        )
        assert github_run_identity() == {"github_run_id": "12345678901"}

        _github_env(monkeypatch, GITHUB_REPOSITORY=None)
        identity = github_run_identity()
        assert "github_run_url" not in identity
        assert identity["github_run_attempt"] == 2

        for bad_attempt in ("0", "x", "", "-2"):
            _github_env(monkeypatch, GITHUB_RUN_ATTEMPT=bad_attempt)
            assert "github_run_attempt" not in github_run_identity(), bad_attempt

        _github_env(monkeypatch, GITHUB_SERVER_URL="not a url")
        assert "github_run_url" not in github_run_identity()
        _github_env(monkeypatch, GITHUB_REPOSITORY="no-slash")
        assert "github_run_url" not in github_run_identity()

    def test_enterprise_server_url_and_trailing_slash(self, monkeypatch):
        _github_env(
            monkeypatch,
            GITHUB_SERVER_URL="https://ghe.example.com:8443/",
            GITHUB_RUN_ATTEMPT="1",
        )
        identity = github_run_identity()
        assert identity["github_run_url"] == (
            "https://ghe.example.com:8443/TheAxiomFoundation/axiom-encode"
            "/actions/runs/12345678901"
        )
        assert identity["github_run_attempt"] == 1

    def test_workflow_name_is_bounded(self, monkeypatch):
        _github_env(monkeypatch, GITHUB_WORKFLOW="w" * 500)
        assert github_run_identity()["github_workflow"] == "w" * 120


class TestTelemetryMode:
    def test_defaults_to_ingest_without_credentials(self, monkeypatch):
        _ingest_env(monkeypatch)
        assert telemetry_mode() == "ingest"

    def test_direct_with_credentials(self, monkeypatch):
        _configured_env(monkeypatch)
        assert telemetry_mode() == "direct"

    def test_off_under_pytest_or_explicit_optout(self, monkeypatch):
        _ingest_env(monkeypatch)
        monkeypatch.setenv("AXIOM_ENCODE_TELEMETRY", "off")
        assert telemetry_mode() == "off"
        monkeypatch.setenv("AXIOM_ENCODE_TELEMETRY", "false")
        assert telemetry_mode() == "off"
        # Without the explicit "on" override, in-process test detection wins
        # even when hermetic tests have scrubbed every env marker: the
        # pytest module itself is the signal.
        unset_variable(monkeypatch, "AXIOM_ENCODE_TELEMETRY")
        monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
        assert telemetry_mode() == "off"

    def test_explicit_off_beats_explicit_on_semantics(self, monkeypatch):
        _ingest_env(monkeypatch)
        assert telemetry_mode() == "ingest"
        monkeypatch.setenv("AXIOM_ENCODE_TELEMETRY", "disabled")
        assert telemetry_mode() == "off"


class TestLiveRunTelemetry:
    def test_ingest_mode_reports_lifecycle_without_credentials(self, monkeypatch):
        _ingest_env(monkeypatch)
        with _mock_urlopen() as urlopen_mock:
            with LiveRunTelemetry(
                citation="us/statute/26/32",
                backend="codex",
                model="gpt-5.5",
                encoder_version="0.2.1677",
            ) as live:
                live.set_attempt(2, "gpt-5.5-max")
                live.finish("completed", run_id="abc12345")

        payloads = _ingest_payloads(urlopen_mock)
        assert payloads[0]["op"] == "start"
        assert payloads[0]["citation"] == "us/statute/26/32"
        assert payloads[0]["runner"]["hostname"] == runner_identity()["hostname"]
        # Finish repeats current state even if the heartbeat took the change
        # but has not delivered it yet.
        carriers = [payload for payload in payloads[1:] if "attempt" in payload]
        assert carriers
        assert all(payload["attempt"] == 2 for payload in carriers)
        assert all(payload["model"] == "gpt-5.5-max" for payload in carriers)
        assert payloads[-1]["op"] == "finish"
        assert payloads[-1]["status"] == "completed"
        assert payloads[-1]["run_id"] == "abc12345"
        request = urlopen_mock.call_args_list[0].args[0]
        assert request.full_url.startswith("https://axiom.org/")

    @pytest.mark.parametrize("transport", ["ingest", "direct"])
    def test_what_the_user_typed_is_sent_without_private_text(
        self, monkeypatch, transport
    ):
        citation = "/home/quillfeather/laws/act.txt"
        model = "Bearer " + "a1" * 12
        client, table = _mock_client()
        configure = _ingest_env if transport == "ingest" else _configured_env
        configure(monkeypatch)
        with (
            _mock_urlopen() as urlopen_mock,
            patch(
                "axiom_encode.supabase_sync.get_supabase_client", return_value=client
            ),
        ):
            with LiveRunTelemetry(
                citation=citation,
                backend="codex",
                model=model,
                encoder_version="0.0.0",
            ) as live:
                live.finish("failed")

        sent = (
            _ingest_payloads(urlopen_mock)
            if transport == "ingest"
            else [
                table.insert.call_args.args[0],
                *(call.args[0] for call in table.update.call_args_list),
            ]
        )
        assert sent[0]["citation"] == "<local-path>"
        assert sent[0]["runner"]["hostname"] == runner_identity()["hostname"]
        assert sent[-1]["status"] == "failed"
        # The model is repeated by later updates.
        assert {fields["model"] for fields in (sent[0], sent[-1])} == {
            "<withheld: auth_material:bearer>"
        }

    def test_ingest_url_override(self, monkeypatch):
        _ingest_env(monkeypatch)
        monkeypatch.setenv(
            "AXIOM_ENCODE_TELEMETRY_INGEST_URL", "https://staging.example/ingest"
        )
        with _mock_urlopen() as urlopen_mock:
            with LiveRunTelemetry(
                citation="us/statute/26/32",
                backend="codex",
                model="gpt-5.5",
                encoder_version="0.0.0",
            ):
                pass
        assert urlopen_mock.call_args_list[0].args[0].full_url == (
            "https://staging.example/ingest"
        )

    def test_ingest_start_failure_disables_telemetry(self, monkeypatch):
        _ingest_env(monkeypatch)
        with patch(
            "axiom_encode.live_run_telemetry.urllib.request.urlopen",
            side_effect=OSError("unreachable"),
        ) as urlopen_mock:
            with LiveRunTelemetry(
                citation="us/statute/26/32",
                backend="codex",
                model="gpt-5.5",
                encoder_version="0.0.0",
            ) as live:
                live.finish("completed")
        # Only the failed start attempt — no heartbeat or finish posts after.
        assert urlopen_mock.call_count == 1

    def test_noop_under_pytest_even_with_credentials(self, monkeypatch):
        monkeypatch.setenv("AXIOM_ENCODE_SUPABASE_URL", "https://example.supabase.co")
        monkeypatch.setenv("AXIOM_ENCODE_SUPABASE_SECRET_KEY", "secret")
        monkeypatch.setenv("PYTEST_CURRENT_TEST", "tests/test_x.py::test_y")
        with patch("axiom_encode.supabase_sync.get_supabase_client") as mock_get:
            with LiveRunTelemetry(
                citation="us/statute/26/32",
                backend="codex",
                model="gpt-5.5",
                encoder_version="0.0.0",
            ) as live:
                assert live._client is None
        mock_get.assert_not_called()

    def test_noop_when_disabled(self, monkeypatch):
        _configured_env(monkeypatch)
        with patch("axiom_encode.supabase_sync.get_supabase_client") as mock_get:
            with LiveRunTelemetry(
                citation="us/statute/26/32",
                backend="codex",
                model="gpt-5.5",
                encoder_version="0.0.0",
                enabled=False,
            ) as live:
                assert live._client is None
        mock_get.assert_not_called()

    def test_inserts_running_row_and_finishes_completed(self, monkeypatch):
        _configured_env(monkeypatch)
        client, table = _mock_client()
        with patch(
            "axiom_encode.supabase_sync.get_supabase_client", return_value=client
        ):
            with LiveRunTelemetry(
                citation="us/statute/26/32",
                backend="codex",
                model="gpt-5.5",
                encoder_version="0.1.0",
            ) as live:
                live.finish("completed", run_id="abc12345")

        inserted = table.insert.call_args[0][0]
        assert inserted["citation"] == "us/statute/26/32"
        assert inserted["status"] == "running"
        assert inserted["backend"] == "codex"
        assert inserted["model"] == "gpt-5.5"
        assert inserted["runner"]["hostname"] == runner_identity()["hostname"]
        assert inserted["id"].startswith("live-")

        finished = table.update.call_args[0][0]
        assert finished["status"] == "completed"
        assert finished["run_id"] == "abc12345"
        assert finished["finished_at"]

    def test_exit_without_finish_marks_failed(self, monkeypatch):
        _configured_env(monkeypatch)
        client, table = _mock_client()
        with patch(
            "axiom_encode.supabase_sync.get_supabase_client", return_value=client
        ):
            try:
                with LiveRunTelemetry(
                    citation="us/statute/26/32",
                    backend="codex",
                    model="gpt-5.5",
                    encoder_version="0.1.0",
                ):
                    raise KeyboardInterrupt
            except KeyboardInterrupt:
                pass

        finished = table.update.call_args[0][0]
        assert finished["status"] == "failed"
        assert "run_id" not in finished

    def test_finish_is_idempotent(self, monkeypatch):
        _configured_env(monkeypatch)
        client, table = _mock_client()
        with patch(
            "axiom_encode.supabase_sync.get_supabase_client", return_value=client
        ):
            with LiveRunTelemetry(
                citation="us/statute/26/32",
                backend="codex",
                model="gpt-5.5",
                encoder_version="0.1.0",
            ) as live:
                live.finish("failed")
        # __exit__ must not overwrite the explicit finish.
        assert table.update.call_count == 1
        assert table.update.call_args[0][0]["status"] == "failed"

    def test_set_attempt_updates_row(self, monkeypatch):
        _configured_env(monkeypatch)
        client, table = _mock_client()
        with patch(
            "axiom_encode.supabase_sync.get_supabase_client", return_value=client
        ):
            with LiveRunTelemetry(
                citation="us/statute/26/32",
                backend="codex",
                model="gpt-5.5",
                encoder_version="0.1.0",
            ) as live:
                live.set_attempt(2, "gpt-5.5-max")
                live.finish("completed")
        attempt_update = table.update.call_args_list[0][0][0]
        assert attempt_update["attempt"] == 2
        assert attempt_update["model"] == "gpt-5.5-max"
        assert attempt_update["last_heartbeat_at"]

    def test_insert_failure_disables_telemetry(self, monkeypatch):
        _configured_env(monkeypatch)
        client, table = _mock_client()
        table.insert.return_value.execute.side_effect = RuntimeError("supabase down")
        with patch(
            "axiom_encode.supabase_sync.get_supabase_client", return_value=client
        ):
            with LiveRunTelemetry(
                citation="us/statute/26/32",
                backend="codex",
                model="gpt-5.5",
                encoder_version="0.1.0",
            ) as live:
                assert live._client is None
                live.finish("completed")
        table.update.assert_not_called()

    def test_direct_start_row_carries_github_run_identity(self, monkeypatch):
        _configured_env(monkeypatch)
        _github_env(monkeypatch)
        client, table = _mock_client()
        with patch(
            "axiom_encode.supabase_sync.get_supabase_client", return_value=client
        ):
            with LiveRunTelemetry(
                citation="us/statute/26/32",
                backend="openai",
                model="gpt-5.5",
                encoder_version="0.1.0",
            ):
                pass
        runner = table.insert.call_args[0][0]["runner"]
        assert runner["github_run_id"] == "12345678901"
        assert runner["github_run_attempt"] == 2
        assert runner["github_run_url"].endswith("/actions/runs/12345678901")

    def test_ingest_start_carries_github_run_identity(self, monkeypatch):
        _ingest_env(monkeypatch)
        _github_env(monkeypatch)
        with _mock_urlopen() as urlopen_mock:
            with LiveRunTelemetry(
                citation="us/statute/26/32",
                backend="openai",
                model="gpt-5.5",
                encoder_version="0.1.0",
            ):
                pass
        start = _ingest_payloads(urlopen_mock)[0]
        assert start["runner"]["github_run_id"] == "12345678901"
        assert start["runner"]["github_run_attempt"] == 2


class TestLiveRunPhases:
    def test_phase_names_are_short_stable_lowercase(self):
        assert ENCODE_PHASES == ("resolve", "generate", "validate", "review", "apply")
        for phase in ENCODE_PHASES:
            assert phase == phase.lower()
            assert phase.isalpha()

    def test_start_row_carries_initial_phase(self, monkeypatch):
        _configured_env(monkeypatch)
        client, table = _mock_client()
        with patch(
            "axiom_encode.supabase_sync.get_supabase_client", return_value=client
        ):
            with LiveRunTelemetry(
                citation="us/statute/26/32",
                backend="openai",
                model="gpt-5.5",
                encoder_version="0.1.0",
                phase=PHASE_RESOLVE,
            ):
                pass
        assert table.insert.call_args[0][0]["phase"] == "resolve"

    def test_transitions_send_one_update_each_and_repeats_are_free(self, monkeypatch):
        _configured_env(monkeypatch)
        client, table = _mock_client()
        with patch(
            "axiom_encode.supabase_sync.get_supabase_client", return_value=client
        ):
            with LiveRunTelemetry(
                citation="us/statute/26/32",
                backend="openai",
                model="gpt-5.5",
                encoder_version="0.1.0",
                phase=PHASE_RESOLVE,
            ) as live:
                sent = 0
                steps = (
                    (PHASE_RESOLVE, False),  # already there: no update
                    (PHASE_GENERATE, True),
                    (PHASE_VALIDATE, True),
                    (PHASE_VALIDATE, False),  # a repair round: no update
                    (PHASE_REVIEW, True),
                    # A validator retry restarts from resolve in the same
                    # update that records the new attempt.
                    ("retry", True),
                    (PHASE_GENERATE, True),
                    (PHASE_VALIDATE, True),
                    (PHASE_APPLY, True),
                )
                for step, transition in steps:
                    if step == "retry":
                        live.set_attempt(2, "gpt-5.5-max", phase=PHASE_RESOLVE)
                    else:
                        report_phase(step)
                    sent += transition
                    _wait_for_calls(table.update, sent)
                live.finish("completed", run_id="abc12345")

        assert _phase_updates(table) == [
            "generate",
            "validate",
            "review",
            "resolve",
            "generate",
            "validate",
            "apply",
            "apply",  # the finish records the final phase
        ]
        retry_update = table.update.call_args_list[3].args[0]
        assert retry_update["attempt"] == 2
        assert retry_update["model"] == "gpt-5.5-max"
        for call in table.update.call_args_list[:-1]:
            assert set(call.args[0]) <= {
                "phase",
                "attempt",
                "model",
                "last_heartbeat_at",
            }

    def test_ingest_phase_transition_is_one_heartbeat(self, monkeypatch):
        _ingest_env(monkeypatch)
        with _mock_urlopen() as urlopen_mock:
            with LiveRunTelemetry(
                citation="us/statute/26/32",
                backend="openai",
                model="gpt-5.5",
                encoder_version="0.1.0",
                phase=PHASE_RESOLVE,
            ) as live:
                report_phase(PHASE_GENERATE)
                _wait_for_calls(urlopen_mock, 2)
                report_phase(PHASE_GENERATE)
                live.finish("completed")
        payloads = _ingest_payloads(urlopen_mock)
        assert [payload["op"] for payload in payloads] == [
            "start",
            "heartbeat",
            "finish",
        ]
        assert payloads[0]["phase"] == "resolve"
        assert payloads[1] == {"op": "heartbeat", "id": live.id, "phase": "generate"}

    def test_heartbeat_repeats_current_phase(self, monkeypatch):
        _configured_env(monkeypatch)
        monkeypatch.setattr(live_run_telemetry, "HEARTBEAT_INTERVAL_SECONDS", 0.01)
        client, table = _mock_client()
        with patch(
            "axiom_encode.supabase_sync.get_supabase_client", return_value=client
        ):
            with LiveRunTelemetry(
                citation="us/statute/26/32",
                backend="openai",
                model="gpt-5.5",
                encoder_version="0.1.0",
                phase=PHASE_VALIDATE,
            ):
                _wait_for_calls(table.update, 2, exact=False)
        heartbeat = table.update.call_args_list[0].args[0]
        assert heartbeat["phase"] == "validate"
        assert heartbeat["last_heartbeat_at"]
        assert "attempt" not in heartbeat

    def test_heartbeat_without_phase_sends_only_liveness(self, monkeypatch):
        _configured_env(monkeypatch)
        monkeypatch.setattr(live_run_telemetry, "HEARTBEAT_INTERVAL_SECONDS", 0.01)
        client, table = _mock_client()
        with patch(
            "axiom_encode.supabase_sync.get_supabase_client", return_value=client
        ):
            with LiveRunTelemetry(
                citation="us/statute/26/32",
                backend="openai",
                model="gpt-5.5",
                encoder_version="0.1.0",
            ):
                _wait_for_calls(table.update, 1, exact=False)
        assert set(table.update.call_args_list[0].args[0]) == {"last_heartbeat_at"}

    def test_phase_changes_never_wait_on_the_network(self, monkeypatch):
        _configured_env(monkeypatch)
        client, table = _mock_client()
        release = threading.Event()
        in_flight = threading.Event()

        def slow_update():
            in_flight.set()
            release.wait(10)
            return MagicMock()

        table.update.return_value.eq.return_value.execute.side_effect = slow_update
        with patch(
            "axiom_encode.supabase_sync.get_supabase_client", return_value=client
        ):
            with LiveRunTelemetry(
                citation="us/statute/26/32",
                backend="openai",
                model="gpt-5.5",
                encoder_version="0.1.0",
                phase=PHASE_RESOLVE,
            ):
                report_phase(PHASE_GENERATE)
                assert in_flight.wait(5)
                # The heartbeat thread is stuck on a slow Supabase; the encode
                # thread's transitions still return immediately.
                started = time.monotonic()
                report_phase(PHASE_VALIDATE)
                report_phase(PHASE_REVIEW)
                assert time.monotonic() - started < 0.5
                release.set()
                # The stalled transitions coalesce into one update, in order.
                _wait_for_calls(table.update, 2)
        assert _phase_updates(table)[:2] == ["generate", "review"]

    def test_delayed_heartbeat_cannot_overwrite_finished_row(self, monkeypatch):
        _configured_env(monkeypatch)
        client, table = _mock_client()
        row = {}
        row_lock = threading.Lock()
        in_flight = threading.Event()
        release = threading.Event()

        class Query:
            def __init__(self, data, *, insert=False):
                self.data = dict(data)
                self.insert = insert
                self.filters = []

            def eq(self, key, value):
                self.filters.append((key, value))
                return self

            def execute(self):
                if not self.insert and "status" not in self.data:
                    in_flight.set()
                    if not release.wait(10):
                        raise TimeoutError("test heartbeat was not released")
                # PostgREST evaluates predicates when the write executes, not
                # when the client constructs a request before the network wait.
                with row_lock:
                    if self.insert or all(
                        row.get(key) == value for key, value in self.filters
                    ):
                        row.update(self.data)
                return MagicMock()

        table.insert.side_effect = lambda data: Query(data, insert=True)
        table.update.side_effect = Query
        live = LiveRunTelemetry(
            citation="us/statute/26/32",
            backend="codex",
            model="initial-model",
            encoder_version="0.1.0",
            phase=PHASE_RESOLVE,
        )
        try:
            with patch(
                "axiom_encode.supabase_sync.get_supabase_client", return_value=client
            ):
                live.__enter__()
                live.set_attempt(2, "escalated-model", phase=PHASE_GENERATE)
                assert in_flight.wait(5)
                live.set_phase(PHASE_APPLY)
                started = time.monotonic()
                live.finish("completed", run_id="final-run")
                assert time.monotonic() - started < 4
                assert live._thread.is_alive()
                terminal = dict(row)
                assert terminal["status"] == "completed"
                assert terminal["phase"] == PHASE_APPLY
                assert terminal["attempt"] == 2
                assert terminal["model"] == "escalated-model"
                assert terminal["run_id"] == "final-run"
                assert terminal["started_at"]
                assert terminal["finished_at"]
                assert terminal["last_heartbeat_at"]
                release.set()
                live._thread.join(timeout=5)
                assert not live._thread.is_alive()
                assert row == terminal
        finally:
            release.set()
            live.finish("failed")
            if live._thread is not None:
                live._thread.join(timeout=5)

    def test_report_phase_is_a_noop_without_an_active_run(self, monkeypatch):
        _configured_env(monkeypatch)
        client, table = _mock_client()
        with patch(
            "axiom_encode.supabase_sync.get_supabase_client", return_value=client
        ):
            with LiveRunTelemetry(
                citation="us/statute/26/32",
                backend="openai",
                model="gpt-5.5",
                encoder_version="0.1.0",
            ) as live:
                assert live_run_telemetry._active_run is live
            # Finished runs deregister; later reports go nowhere.
            assert live_run_telemetry._active_run is None
            update_count = table.update.call_count
            report_phase(PHASE_GENERATE)
        assert table.update.call_count == update_count

    def test_report_phase_is_a_noop_when_telemetry_is_off(self, monkeypatch):
        # No explicit "on": in-test detection turns telemetry off, so the run
        # never registers and phase reports never reach a transport.
        monkeypatch.delenv("AXIOM_ENCODE_TELEMETRY", raising=False)
        with patch("axiom_encode.supabase_sync.get_supabase_client") as mock_get:
            with LiveRunTelemetry(
                citation="us/statute/26/32",
                backend="openai",
                model="gpt-5.5",
                encoder_version="0.1.0",
                phase=PHASE_RESOLVE,
            ):
                assert live_run_telemetry._active_run is None
                report_phase(PHASE_GENERATE)
        mock_get.assert_not_called()

    def test_failed_start_does_not_register(self, monkeypatch):
        _configured_env(monkeypatch)
        client, table = _mock_client()
        table.insert.return_value.execute.side_effect = RuntimeError("down")
        with patch(
            "axiom_encode.supabase_sync.get_supabase_client", return_value=client
        ):
            with LiveRunTelemetry(
                citation="us/statute/26/32",
                backend="openai",
                model="gpt-5.5",
                encoder_version="0.1.0",
            ):
                assert live_run_telemetry._active_run is None
                report_phase(PHASE_GENERATE)
        table.update.assert_not_called()


class _MissingColumnError(Exception):
    """PostgREST's unknown-column error, as supabase-py raises it."""

    code = "PGRST204"


def _live_run():
    return LiveRunTelemetry(
        citation="us/statute/26/32",
        backend="codex",
        model="gpt-5.5",
        encoder_version="0.1.0",
    )


def _finish_via(monkeypatch, transport, body):
    """Run ``body(live)`` inside a live run; return the finish update sent."""
    if transport == "direct":
        _configured_env(monkeypatch)
        client, table = _mock_client()
        with patch(
            "axiom_encode.supabase_sync.get_supabase_client", return_value=client
        ):
            try:
                with _live_run() as live:
                    body(live)
            except BaseException:
                pass
        finishes = [
            call.args[0]
            for call in table.update.call_args_list
            if "finished_at" in call.args[0]
        ]
    else:
        _ingest_env(monkeypatch)
        with _mock_urlopen() as urlopen_mock:
            try:
                with _live_run() as live:
                    body(live)
            except BaseException:
                pass
        finishes = [
            payload
            for payload in _ingest_payloads(urlopen_mock)
            if payload["op"] == "finish"
        ]
    assert len(finishes) == 1, finishes
    return finishes[0]


def _raise(error):
    def body(_live):
        raise error

    return body


@pytest.mark.parametrize("transport", ["direct", "ingest"])
class TestTerminalOutcome:
    def test_normal_finish_carries_outcome_fields(self, monkeypatch, transport):
        finished = _finish_via(
            monkeypatch,
            transport,
            lambda live: live.finish(
                "failed",
                run_id="abc12345",
                outcome_status="apply_blocked_validation",
                error_rule="complete-source-unit:tests/output-unasserted",
            ),
        )
        assert finished["status"] == "failed"
        assert finished["run_id"] == "abc12345"
        assert finished["outcome_status"] == "apply_blocked_validation"
        assert finished["error_rule"] == "complete-source-unit:tests/output-unasserted"

    def test_successful_finish_sends_no_error_rule(self, monkeypatch, transport):
        finished = _finish_via(
            monkeypatch,
            transport,
            lambda live: live.finish(
                "completed", run_id="abc12345", outcome_status="apply_applied"
            ),
        )
        assert finished["outcome_status"] == "apply_applied"
        assert "error_rule" not in finished

    def test_finish_without_outcome_sends_neither_field(self, monkeypatch, transport):
        finished = _finish_via(
            monkeypatch, transport, lambda live: live.finish("completed")
        )
        assert "outcome_status" not in finished
        assert "error_rule" not in finished

    def test_escaped_exception_is_aborted_with_its_class(self, monkeypatch, transport):
        secret = "/Users/someone/secret/path could not be read"
        finished = _finish_via(monkeypatch, transport, _raise(RuntimeError(secret)))
        assert finished["status"] == "failed"
        assert finished["outcome_status"] == "aborted"
        assert finished["error_rule"] == "exception:RuntimeError"
        assert "run_id" not in finished
        assert secret not in json.dumps(finished)

    def test_system_exit_code_is_exited(self, monkeypatch, transport):
        finished = _finish_via(monkeypatch, transport, _raise(SystemExit(1)))
        assert finished["status"] == "failed"
        assert finished["outcome_status"] == "exited"
        assert finished["error_rule"] == "exit:1"

    def test_system_exit_without_code_is_exit_zero(self, monkeypatch, transport):
        finished = _finish_via(monkeypatch, transport, _raise(SystemExit()))
        assert finished["outcome_status"] == "exited"
        assert finished["error_rule"] == "exit:0"

    def test_exit_zero_without_explicit_finish_still_closes_failed(
        self, monkeypatch, transport
    ):
        # Known limit, kept on purpose: leaving the context through any
        # SystemExit without an explicit finish is 'failed', as before these
        # fields existed. The encode loop always finishes before it exits.
        def body(_live):
            sys.exit(0)

        finished = _finish_via(monkeypatch, transport, body)
        assert finished["status"] == "failed"
        assert finished["outcome_status"] == "exited"
        assert finished["error_rule"] == "exit:0"
        assert "run_id" not in finished

    def test_system_exit_message_is_never_sent(self, monkeypatch, transport):
        message = "Policy checkout /private/repo is dirty"
        finished = _finish_via(monkeypatch, transport, _raise(SystemExit(message)))
        assert finished["outcome_status"] == "exited"
        assert finished["error_rule"] == "exit:message"
        assert message not in json.dumps(finished)
        assert "/private/repo" not in json.dumps(finished)

    def test_keyboard_interrupt_is_interrupted(self, monkeypatch, transport):
        finished = _finish_via(monkeypatch, transport, _raise(KeyboardInterrupt()))
        assert finished["status"] == "failed"
        assert finished["outcome_status"] == "interrupted"
        assert finished["error_rule"] == "exception:KeyboardInterrupt"

    @pytest.mark.parametrize(
        "outcome_status, error_rule",
        [
            ("x" * 65, "e" * 161),
            ("has space", "Could not read /tmp/file: denied"),
            ("", ""),
            (7, {"check": "a"}),
            ("ünïcode", "exception:Ünï"),
            ("line\nbreak", "a;b"),
        ],
    )
    def test_oversize_or_unsafe_values_are_dropped(
        self, monkeypatch, transport, outcome_status, error_rule
    ):
        finished = _finish_via(
            monkeypatch,
            transport,
            lambda live: live.finish(
                "failed", outcome_status=outcome_status, error_rule=error_rule
            ),
        )
        assert finished["status"] == "failed"
        assert "outcome_status" not in finished
        assert "error_rule" not in finished

    def test_values_at_the_bounds_are_kept(self, monkeypatch, transport):
        finished = _finish_via(
            monkeypatch,
            transport,
            lambda live: live.finish(
                "failed", outcome_status="s" * 64, error_rule="A-z0_9.:/" + "r" * 151
            ),
        )
        assert finished["outcome_status"] == "s" * 64
        assert len(finished["error_rule"]) == 160

    def test_one_unsafe_value_does_not_drop_the_other(self, monkeypatch, transport):
        finished = _finish_via(
            monkeypatch,
            transport,
            lambda live: live.finish(
                "failed", outcome_status="standalone_failed", error_rule="not safe"
            ),
        )
        assert finished["outcome_status"] == "standalone_failed"
        assert "error_rule" not in finished

    def test_first_finish_wins_over_the_exit_outcome(self, monkeypatch, transport):
        def body(live):
            live.finish(
                "failed", run_id="abc12345", outcome_status="apply_blocked_generation"
            )
            # The encode loop exits right after its explicit finish.
            raise SystemExit(1)

        finished = _finish_via(monkeypatch, transport, body)
        assert finished["outcome_status"] == "apply_blocked_generation"
        assert finished["run_id"] == "abc12345"
        assert "error_rule" not in finished

    def test_heartbeats_never_carry_outcome_fields(self, monkeypatch, transport):
        if transport == "direct":
            _configured_env(monkeypatch)
            client, table = _mock_client()
            with patch(
                "axiom_encode.supabase_sync.get_supabase_client", return_value=client
            ):
                with _live_run() as live:
                    live.set_phase(PHASE_GENERATE)
                    _wait_for_calls(table.update, 1)
                    live.finish("completed", outcome_status="standalone_validated")
            sent = [call.args[0] for call in table.update.call_args_list]
            heartbeats = [data for data in sent if "finished_at" not in data]
        else:
            _ingest_env(monkeypatch)
            with _mock_urlopen() as urlopen_mock:
                with _live_run() as live:
                    live.set_phase(PHASE_GENERATE)
                    _wait_for_calls(urlopen_mock, 2)
                    live.finish("completed", outcome_status="standalone_validated")
            heartbeats = [
                payload
                for payload in _ingest_payloads(urlopen_mock)
                if payload["op"] != "finish"
            ]
        assert heartbeats
        for data in heartbeats:
            assert "outcome_status" not in data
            assert "error_rule" not in data


class TestTerminalOutcomeDirectFallback:
    def _run(self, monkeypatch, side_effect, **finish_kwargs):
        _configured_env(monkeypatch)
        client, table = _mock_client()
        table.update.return_value.execute.side_effect = side_effect
        with patch(
            "axiom_encode.supabase_sync.get_supabase_client", return_value=client
        ):
            with _live_run() as live:
                live.finish("failed", run_id="abc12345", **finish_kwargs)
        return [call.args[0] for call in table.update.call_args_list]

    def test_unknown_column_retries_once_without_outcome_fields(self, monkeypatch):
        sent = self._run(
            monkeypatch,
            [
                _MissingColumnError("Could not find the 'error_rule' column"),
                MagicMock(),
            ],
            outcome_status="aborted",
            error_rule="exception:RuntimeError",
        )
        assert len(sent) == 2
        assert sent[0]["outcome_status"] == "aborted"
        assert sent[0]["error_rule"] == "exception:RuntimeError"
        retry = sent[1]
        assert "outcome_status" not in retry
        assert "error_rule" not in retry
        # Everything else survives, so the row still closes.
        assert retry["status"] == "failed"
        assert retry["run_id"] == "abc12345"
        assert retry["finished_at"]
        assert {key: value for key, value in sent[0].items() if key in retry} == retry

    def test_code_less_unknown_column_message_also_retries(self, monkeypatch):
        sent = self._run(
            monkeypatch,
            [
                Exception('column "outcome_status" of relation x does not exist'),
                MagicMock(),
            ],
            outcome_status="aborted",
        )
        assert len(sent) == 2
        assert "outcome_status" not in sent[1]

    def test_retry_failure_is_swallowed_and_not_repeated(self, monkeypatch):
        sent = self._run(
            monkeypatch,
            _MissingColumnError("Could not find the 'error_rule' column"),
            outcome_status="aborted",
            error_rule="exception:RuntimeError",
        )
        assert len(sent) == 2

    def test_other_errors_do_not_retry(self, monkeypatch):
        sent = self._run(
            monkeypatch,
            RuntimeError("connection reset"),
            outcome_status="aborted",
        )
        assert len(sent) == 1

    def test_unknown_column_without_outcome_fields_does_not_retry(self, monkeypatch):
        sent = self._run(
            monkeypatch,
            _MissingColumnError("Could not find the 'phase' column"),
        )
        assert len(sent) == 1

    def test_missing_table_does_not_retry(self, monkeypatch):
        error = _MissingColumnError("Could not find the table")
        error.code = "PGRST205"
        sent = self._run(monkeypatch, error, outcome_status="aborted")
        assert len(sent) == 1


class TestAbnormalExitOutcome:
    def test_bool_exit_code_reads_as_its_integer(self):
        assert abnormal_exit_outcome(SystemExit, SystemExit(True)) == (
            "exited",
            "exit:1",
        )

    def test_subclass_reports_its_own_class_name(self):
        class CorpusUnavailable(RuntimeError):
            pass

        assert abnormal_exit_outcome(CorpusUnavailable, CorpusUnavailable("x")) == (
            "aborted",
            "exception:CorpusUnavailable",
        )

    def test_telemetry_never_raises_on_exit(self, monkeypatch):
        _ingest_env(monkeypatch)
        with (
            _mock_urlopen() as urlopen_mock,
            patch.object(
                live_run_telemetry,
                "abnormal_exit_outcome",
                side_effect=RuntimeError("boom"),
            ),
        ):
            with pytest.raises(ValueError):
                with _live_run():
                    raise ValueError("original")
        finished = _ingest_payloads(urlopen_mock)[-1]
        assert finished["op"] == "finish"
        assert finished["status"] == "failed"
        assert "outcome_status" not in finished


class TestFirstTypedCheckId:
    @staticmethod
    def _run(*documents):
        from axiom_encode.harness.encoding_db import Iteration, IterationError

        earlier = Iteration(
            attempt=1,
            duration_ms=1,
            errors=[
                IterationError(
                    error_type="validation",
                    message="earlier",
                    issue_document={"issues": [{"check": "earlier:check"}]},
                )
            ],
        )
        final = Iteration(
            attempt=2,
            duration_ms=1,
            errors=[
                IterationError(
                    error_type="validation", message="m", issue_document=document
                )
                for document in documents
            ],
        )
        return MagicMock(iterations=[earlier, final])

    def test_reads_first_typed_issue_of_the_final_attempt(self):
        run = self._run(
            {
                "issues": [
                    {"check": None, "message": "untyped"},
                    {"check": "complete-source-unit:tests/output-unasserted"},
                    {"check": "later:check"},
                ]
            }
        )
        assert (
            first_typed_check_id(run) == "complete-source-unit:tests/output-unasserted"
        )

    def test_real_typed_issue_document_round_trips(self):
        from axiom_encode import checks

        check_id = "complete-source-unit:tests/output-unasserted"
        issue = checks.ValidationIssue("Output never asserted", check=check_id)
        run = self._run(checks.typed_issue_document([("ci", [issue])]))
        assert first_typed_check_id(run) == check_id

    def test_none_without_a_typed_issue(self):
        assert first_typed_check_id(self._run(None)) is None
        assert first_typed_check_id(self._run({"issues": [{"check": None}]})) is None
        assert first_typed_check_id(self._run()) is None
        assert first_typed_check_id(MagicMock(iterations=[])) is None
        assert first_typed_check_id(None) is None

    def test_never_raises_on_malformed_runs(self):
        assert first_typed_check_id(self._run({"issues": 5})) is None
        assert first_typed_check_id(self._run({"issues": ["text"]})) is None
        assert first_typed_check_id(MagicMock(iterations=7)) is None


# -- reviewed candidate promotion ---------------------------------------------


def _finish_payload(urlopen_mock):
    finishes = [p for p in _ingest_payloads(urlopen_mock) if p["op"] == "finish"]
    assert len(finishes) == 1
    return finishes[0]


_SENDER_THREAD_NAMES = ("live-run-heartbeat", "promotion-live-run-start")


def _live_senders():
    return [
        thread
        for thread in threading.enumerate()
        if thread.name in _SENDER_THREAD_NAMES and thread.is_alive()
    ]


def _assert_no_live_senders(timeout=3.0):
    """No telemetry thread and no registration outlives the command."""
    deadline = time.monotonic() + timeout
    while _live_senders() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert _live_senders() == []
    assert live_run_telemetry._active_run is None
    assert live_run_telemetry._active_promotion is None


@pytest.fixture(autouse=True)
def _no_sender_outlives_the_test():
    """Every test, not only the failure tests: no sender may outlive it.

    A heartbeat left running would post to the default ingest URL after the
    test's transport mock has exited. Senders that were alive before the
    test (left by another test file of the same process) are not this
    test's; they are excluded.
    """
    before = set(_live_senders())
    yield
    deadline = time.monotonic() + 3.0
    while set(_live_senders()) - before and time.monotonic() < deadline:
        time.sleep(0.01)
    assert set(_live_senders()) - before == set()
    assert live_run_telemetry._active_run is None
    assert live_run_telemetry._active_promotion is None


# Inputs the canonical citation parser refuses: none may reach the row.
_REJECTED_CITATIONS = [
    "../../home/someone/private/notes.yaml",
    "/Users/someone/rulespec-us/us/statutes/7/2015/f.yaml",
    "us/statute/../../secret",
    "us/statute/7/2015/f ",
    "US/statute/7/2015/f",
    "26 USC 21",
    "us/policies/secret token=abc",
    # Only the canonical parser refuses these; the token rule accepts them.
    "us/Users/someone/secret.txt",
    "us/home/someone/notes",
    "us/statute/" + "a" * 5000,
    "us/statute/ghp_AAAA",
    "us/statute/7/-rf",
    "us/statute/7/.hidden",
    "us/statute/7/key=value",
    "us/statute/7/someone@example.invalid",
    "",
]

# The canonical parser accepts these; only the token rule keeps them out.
_NOT_PLAIN_CITATIONS = [
    "us/statute/7/2015/f --corpus-path /Users/someone/corpus",
    "us/statute/7/2015/secret token",
    "us/statute/7/password hunter2",
    "us/statute/42/1437c\u20131",
]


class TestPromotionLiveRun:
    def _run(self):
        return PromotionLiveRun(citation="us/statute/7/2015/f", encoder_version="1.2.3")

    def test_opens_a_row_that_says_no_model_generated_the_rulespec(self, monkeypatch):
        _ingest_env(monkeypatch)
        _clear_github_env(monkeypatch)
        with _mock_urlopen() as urlopen_mock:
            with self._run():
                pass
        start = _ingest_payloads(urlopen_mock)[0]
        assert start["op"] == "start"
        assert start["citation"] == "us/statute/7/2015/f"
        assert start["backend"] == "reviewed-candidate"
        assert start["model"] == "reviewed-candidate-promotion-v1"
        assert start["phase"] == PHASE_RESOLVE
        assert start["encoder_version"] == "1.2.3"
        finish = _finish_payload(urlopen_mock)
        assert finish["status"] == "completed"
        assert finish["outcome_status"] == "promotion_signed"
        assert "error_rule" not in finish

    def test_stages_use_existing_phases(self):
        assert set(PROMOTION_STAGE_PHASES.values()) <= set(ENCODE_PHASES)
        assert PROMOTION_STAGE_PHASES == {
            "admission": PHASE_RESOLVE,
            "validation": PHASE_VALIDATE,
            "signing": PHASE_APPLY,
            "post_install": PHASE_APPLY,
        }

    @pytest.mark.parametrize(
        ("stages", "phase", "outcome"),
        [
            ((), PHASE_RESOLVE, "promotion_failed_admission"),
            (("validation",), PHASE_VALIDATE, "promotion_failed_validation"),
            (("validation", "signing"), PHASE_APPLY, "promotion_failed_signing"),
            (
                ("validation", "signing", "post_install"),
                PHASE_APPLY,
                "promotion_failed_post_install",
            ),
            (("validation", "unknown"), PHASE_VALIDATE, "promotion_failed_validation"),
            # The next unit of a batch: back to admission for its source.
            (
                ("admission", "validation", "admission"),
                PHASE_RESOLVE,
                "promotion_failed_admission",
            ),
        ],
    )
    def test_failure_names_its_stage_and_exception_class(
        self, monkeypatch, stages, phase, outcome
    ):
        _ingest_env(monkeypatch)
        with _mock_urlopen() as urlopen_mock:
            with pytest.raises(RuntimeError, match="secret/path detail"):
                with self._run():
                    for stage in stages:
                        report_promotion_stage(stage)
                    raise RuntimeError("secret/path detail")
        finish = _finish_payload(urlopen_mock)
        assert finish["status"] == "failed"
        assert finish["phase"] == phase
        assert finish["outcome_status"] == outcome
        assert finish["error_rule"] == "exception:RuntimeError"
        assert "secret" not in json.dumps(_ingest_payloads(urlopen_mock))

    @pytest.mark.parametrize(
        ("raised", "outcome", "rule"),
        [
            (SystemExit(3), "exited", "exit:3"),
            # Pins today's behaviour; the promotion body has no sys.exit.
            (SystemExit(0), "exited", "exit:0"),
            (KeyboardInterrupt(), "interrupted", "exception:KeyboardInterrupt"),
        ],
    )
    def test_abnormal_exit_keeps_the_encode_tokens(
        self, monkeypatch, raised, outcome, rule
    ):
        _ingest_env(monkeypatch)
        with _mock_urlopen() as urlopen_mock:
            with pytest.raises(type(raised)):
                with self._run():
                    raise raised
        finish = _finish_payload(urlopen_mock)
        assert finish["status"] == "failed"
        assert finish["outcome_status"] == outcome
        assert finish["error_rule"] == rule

    def test_direct_transport_writes_the_promotion_row(self, monkeypatch):
        _configured_env(monkeypatch)
        _github_env(monkeypatch)
        client, table = _mock_client()
        with patch(
            "axiom_encode.supabase_sync.get_supabase_client", return_value=client
        ):
            with pytest.raises(ValueError):
                with self._run():
                    report_promotion_stage("validation")
                    raise ValueError("refused")
        inserted = table.insert.call_args[0][0]
        assert inserted["status"] == "running"
        assert inserted["backend"] == "reviewed-candidate"
        assert inserted["model"] == "reviewed-candidate-promotion-v1"
        assert inserted["runner"]["github_run_id"] == "12345678901"
        final = table.update.call_args_list[-1][0][0]
        assert final["status"] == "failed"
        assert final["phase"] == PHASE_VALIDATE
        assert final["outcome_status"] == "promotion_failed_validation"
        assert final["error_rule"] == "exception:ValueError"

    def test_failed_direct_start_leaves_no_row_and_no_ingest_fallback(
        self, monkeypatch
    ):
        _configured_env(monkeypatch)
        with (
            _mock_urlopen() as urlopen_mock,
            patch(
                "axiom_encode.supabase_sync.get_supabase_client",
                side_effect=OSError("supabase down"),
            ),
        ):
            with self._run():
                report_promotion_stage("validation")
        urlopen_mock.assert_not_called()

    def test_long_citation_is_cut_with_a_marker(self, monkeypatch):
        _ingest_env(monkeypatch)
        limit = live_run_telemetry.PROMOTION_CITATION_MAX_LENGTH
        long_citation = "us/statute/26/" + "1" * 400
        exact_citation = "us/statute/" + "a" * (limit - len("us/statute/"))
        assert len(exact_citation) == limit
        with _mock_urlopen() as urlopen_mock:
            with PromotionLiveRun(citation=long_citation, encoder_version="1.2.3"):
                pass
            with PromotionLiveRun(citation=exact_citation, encoder_version="1.2.3"):
                pass
        long_start, exact_start = (
            p for p in _ingest_payloads(urlopen_mock) if p["op"] == "start"
        )
        assert len(long_start["citation"]) == limit
        assert long_start["citation"].startswith("us/statute/26/1")
        assert long_start["citation"].endswith("...[truncated]")
        assert exact_start["citation"] == exact_citation

    @pytest.mark.parametrize("citation", _REJECTED_CITATIONS)
    def test_unparsed_citation_never_reaches_the_ingest_row(
        self, monkeypatch, citation
    ):
        _ingest_env(monkeypatch)
        with _mock_urlopen() as urlopen_mock:
            with pytest.raises(ValueError):
                with PromotionLiveRun(citation=citation, encoder_version="1.2.3"):
                    raise ValueError("the command refuses it later")
        payloads = _ingest_payloads(urlopen_mock)
        assert payloads[0]["op"] == "start"
        assert payloads[0]["citation"] == "invalid-citation"
        sent = json.dumps(payloads)
        for fragment in ("someone", "secret", "USC", "Users", "..", "ghp_", "aaaa"):
            assert fragment not in sent

    @pytest.mark.parametrize("transport", ["ingest", "direct"])
    @pytest.mark.parametrize("citation", _NOT_PLAIN_CITATIONS)
    def test_citation_with_free_text_segments_never_reaches_the_row(
        self, monkeypatch, transport, citation
    ):
        from axiom_encode.corpus_resolver import require_canonical_corpus_citation_path

        # The premise: the parser alone would let it through.
        assert require_canonical_corpus_citation_path(citation) == citation
        _clear_github_env(monkeypatch)
        client, table = _mock_client()
        if transport == "ingest":
            _ingest_env(monkeypatch)
        else:
            _configured_env(monkeypatch)
        with (
            _mock_urlopen() as urlopen_mock,
            patch(
                "axiom_encode.supabase_sync.get_supabase_client", return_value=client
            ),
        ):
            with PromotionLiveRun(citation=citation, encoder_version="1.2.3"):
                pass
        if transport == "ingest":
            sent = _ingest_payloads(urlopen_mock)
            assert sent[0]["citation"] == "citation-not-plain-tokens"
        else:
            sent = [table.insert.call_args[0][0]]
            assert sent[0]["citation"] == "citation-not-plain-tokens"
        text = json.dumps(sent, default=str)
        for fragment in ("someone", "secret", "corpus-path", "hunter2", "1437c"):
            assert fragment not in text

    def test_only_the_parser_refuses_some_rejected_citations(self):
        # Without these inputs a test of the parser step could pass on the
        # token rule alone.
        pattern = live_run_telemetry._PROMOTION_CITATION_RE
        accepted_by_tokens = [c for c in _REJECTED_CITATIONS if pattern.fullmatch(c)]
        assert len(accepted_by_tokens) >= 4
        for citation in accepted_by_tokens:
            assert (
                live_run_telemetry.promotion_telemetry_citation(citation)
                == "invalid-citation"
            )

    @pytest.mark.parametrize("citation", _REJECTED_CITATIONS)
    def test_unparsed_citation_never_reaches_the_direct_row(
        self, monkeypatch, citation
    ):
        _configured_env(monkeypatch)
        _clear_github_env(monkeypatch)
        client, table = _mock_client()
        with patch(
            "axiom_encode.supabase_sync.get_supabase_client", return_value=client
        ):
            with PromotionLiveRun(citation=citation, encoder_version="1.2.3"):
                pass
        inserted = table.insert.call_args[0][0]
        assert inserted["citation"] == "invalid-citation"
        for call in table.update.call_args_list:
            assert "citation" not in call.args[0]

    @pytest.mark.parametrize("citation", [None, 7, b"us/statute/7/2015/f", ["x"]])
    def test_citation_that_is_not_text_becomes_the_marker(self, citation):
        assert (
            live_run_telemetry.promotion_telemetry_citation(citation)
            == "invalid-citation"
        )

    def test_canonical_citation_is_sent_unchanged(self):
        for citation in (
            "us/statute/7/2015/f",
            "us-ks/statute/79-32-296",
            "us/regulation/7/273/4",
            "us-me/regulation/dhhs/ofi/chapter-301/block-106",
            "us-la/statute/47:297.14",
            "us/guidance/irs/rev-proc/2025-32/page-15",
        ):
            assert live_run_telemetry.promotion_telemetry_citation(citation) == citation

    def test_real_citation_with_a_space_shows_as_the_marker(self):
        # The stated cost of the token rule.
        from axiom_encode.corpus_resolver import require_canonical_corpus_citation_path

        citation = "us-ak/regulation/aac/title-7/chapter-45/7 AAC 45.280"
        assert require_canonical_corpus_citation_path(citation) == citation
        assert (
            live_run_telemetry.promotion_telemetry_citation(citation)
            == "citation-not-plain-tokens"
        )

    def test_citation_parser_failure_becomes_the_marker(self):
        with patch(
            "axiom_encode.corpus_resolver.require_canonical_corpus_citation_path",
            side_effect=RuntimeError("parser broke: /private/path"),
        ):
            assert (
                live_run_telemetry.promotion_telemetry_citation("us/statute/7/2015/f")
                == "invalid-citation"
            )

    def test_slow_start_does_not_hold_the_command(self, monkeypatch):
        _ingest_env(monkeypatch)
        monkeypatch.setattr(live_run_telemetry, "PROMOTION_START_TIMEOUT_SECONDS", 0.05)
        release = threading.Event()
        payloads = []
        closed = threading.Event()

        def slow_post(_self, payload):
            if payload["op"] == "start":
                release.wait(10)
            payloads.append(payload)
            if payload["op"] == "finish":
                closed.set()
            return True

        with patch.object(LiveRunTelemetry, "_post_ingest", slow_post):
            began = time.monotonic()
            with pytest.raises(RuntimeError):
                with self._run():
                    report_promotion_stage("validation")
                    raise RuntimeError("invalid")
            # The command ended while the start was still in flight.
            assert time.monotonic() - began < 2.0
            assert payloads == []
            release.set()
            assert closed.wait(10)
        # A heartbeat may publish the pending stage between the two.
        ops = [p["op"] for p in payloads]
        assert ops[0] == "start" and ops.count("start") == 1
        assert ops.count("finish") == 1
        finish = next(p for p in payloads if p["op"] == "finish")
        assert finish["phase"] == PHASE_VALIDATE
        assert finish["status"] == "failed"
        assert finish["outcome_status"] == "promotion_failed_validation"
        assert finish["error_rule"] == "exception:RuntimeError"

    def test_inner_promotion_gives_report_phase_back_to_the_outer_run(
        self, monkeypatch
    ):
        _ingest_env(monkeypatch)
        with _mock_urlopen():
            with LiveRunTelemetry(
                citation="us/statute/26/32",
                backend="codex",
                model="gpt-5.5",
                encoder_version="0.1.0",
            ) as outer:
                with self._run() as outer_promotion:
                    with self._run() as inner_promotion:
                        assert live_run_telemetry._active_promotion is inner_promotion
                    assert live_run_telemetry._active_promotion is outer_promotion
                    assert live_run_telemetry._active_run is outer_promotion._live
                assert live_run_telemetry._active_promotion is None
                assert live_run_telemetry._active_run is outer
                report_phase(PHASE_GENERATE)
                assert outer.phase == PHASE_GENERATE
        assert live_run_telemetry._active_run is None

    def test_stage_report_outside_a_promotion_is_a_no_op(self):
        report_promotion_stage("validation")
        assert live_run_telemetry._active_promotion is None

    def test_context_unregisters_itself(self, monkeypatch):
        monkeypatch.delenv("AXIOM_ENCODE_TELEMETRY", raising=False)
        with self._run() as promotion:
            assert live_run_telemetry._active_promotion is promotion
        assert live_run_telemetry._active_promotion is None

    @pytest.mark.parametrize("broken", ["__init__", "__enter__", "set_phase", "finish"])
    @pytest.mark.parametrize("fails", [False, True])
    def test_telemetry_errors_never_reach_the_command(self, monkeypatch, broken, fails):
        _ingest_env(monkeypatch)

        boom = raising(OSError("telemetry broke"))

        with _mock_urlopen(), patch.object(LiveRunTelemetry, broken, boom):
            if fails:
                with pytest.raises(ValueError, match="refused"):
                    with self._run():
                        report_promotion_stage("validation")
                        raise ValueError("refused")
            else:
                with self._run():
                    report_promotion_stage("validation")
            # Inside the mock: a sender that survived would post after it.
            _assert_no_live_senders()

    def test_shutdown_from_the_heartbeat_thread_does_not_join_itself(self):
        run = LiveRunTelemetry(
            citation="us/statute/26/32",
            backend="codex",
            model="gpt-5.5",
            encoder_version="0.1.0",
            enabled=False,
        )
        # As if the heartbeat thread itself ran the shutdown: joining the
        # current thread raises RuntimeError.
        run._thread = threading.current_thread()
        run._shutdown()
        assert run._finished is True
        assert run._stop.is_set()

    def test_failed_finish_stops_the_heartbeat_and_sends_nothing_later(
        self, monkeypatch
    ):
        _ingest_env(monkeypatch)
        monkeypatch.setattr(live_run_telemetry, "HEARTBEAT_INTERVAL_SECONDS", 0.05)

        boom = raising(OSError("telemetry broke"))

        with _mock_urlopen() as urlopen_mock:
            with patch.object(LiveRunTelemetry, "finish", boom):
                with self._run() as promotion:
                    report_promotion_stage("validation")
                    assert promotion._live._thread.is_alive()
            _assert_no_live_senders()
            sent = urlopen_mock.call_count
            # Several heartbeat intervals: a surviving sender would post.
            time.sleep(0.3)
            assert urlopen_mock.call_count == sent
        assert promotion._live._finished is True
        assert promotion._live._stop.is_set()

    @pytest.mark.parametrize(
        ("raised", "outcome", "rule"),
        [
            (KeyboardInterrupt(), "interrupted", "exception:KeyboardInterrupt"),
            (SystemExit(4), "exited", "exit:4"),
        ],
    )
    @pytest.mark.parametrize("start_is_slow", [False, True])
    def test_interrupt_during_the_startup_wait_closes_the_row(
        self, monkeypatch, raised, outcome, rule, start_is_slow
    ):
        _ingest_env(monkeypatch)
        marker_timeout = 0.123456
        monkeypatch.setattr(
            live_run_telemetry, "PROMOTION_START_TIMEOUT_SECONDS", marker_timeout
        )
        release = threading.Event()
        payloads = []
        closed = threading.Event()
        real_wait = threading.Event.wait

        def post(_self, payload):
            if payload["op"] == "start" and start_is_slow:
                real_wait(release, 10)
            payloads.append(payload)
            if payload["op"] == "finish":
                closed.set()
            return True

        def interrupted_wait(event, timeout=None):
            if timeout == marker_timeout:
                if not start_is_slow:
                    # The row opens first; the interrupt comes after it.
                    assert real_wait(event, 5)
                raise raised
            return real_wait(event, timeout)

        body_ran = []
        with (
            patch.object(LiveRunTelemetry, "_post_ingest", post),
            patch.object(threading.Event, "wait", interrupted_wait),
        ):
            outer = LiveRunTelemetry(
                citation="us/statute/26/32",
                backend="codex",
                model="gpt-5.5",
                encoder_version="0.1.0",
                enabled=False,
            )
            live_run_telemetry._active_run = outer
            try:
                with pytest.raises(type(raised)) as caught:
                    with self._run():
                        body_ran.append(True)
                assert caught.value is raised
                assert body_ran == []
                # The registration is given back at once, also before the
                # row has opened.
                assert live_run_telemetry._active_promotion is None
                if start_is_slow:
                    assert payloads == []
                    release.set()
                assert real_wait(closed, 10)
                deadline = time.monotonic() + 3
                while (
                    live_run_telemetry._active_run is not outer
                    and time.monotonic() < deadline
                ):
                    time.sleep(0.01)
                assert live_run_telemetry._active_run is outer
            finally:
                live_run_telemetry._active_run = None
            _assert_no_live_senders()
        ops = [p["op"] for p in payloads]
        assert ops[0] == "start" and ops.count("start") == 1
        assert ops.count("finish") == 1
        finish = next(p for p in payloads if p["op"] == "finish")
        assert finish["status"] == "failed"
        assert finish["outcome_status"] == outcome
        assert finish["error_rule"] == rule

    def test_interrupt_in_the_body_closes_the_row_and_stops_the_heartbeat(
        self, monkeypatch
    ):
        _ingest_env(monkeypatch)
        with _mock_urlopen() as urlopen_mock:
            with pytest.raises(KeyboardInterrupt):
                with self._run():
                    report_promotion_stage("validation")
                    raise KeyboardInterrupt
            _assert_no_live_senders()
        finish = _finish_payload(urlopen_mock)
        assert finish["outcome_status"] == "interrupted"
        assert finish["error_rule"] == "exception:KeyboardInterrupt"
        assert finish["phase"] == PHASE_VALIDATE

    @pytest.mark.parametrize("later", ["encode", "promotion"])
    def test_late_start_does_not_take_the_registration_of_a_later_run(
        self, monkeypatch, later
    ):
        _ingest_env(monkeypatch)
        monkeypatch.setattr(live_run_telemetry, "PROMOTION_START_TIMEOUT_SECONDS", 0.05)
        release = threading.Event()
        payloads = []
        first_closed = threading.Event()
        first_start = []

        def post(_self, payload):
            if payload["op"] == "start" and not first_start:
                first_start.append(payload["id"])
                release.wait(10)
            payloads.append(payload)
            if payload["op"] == "finish" and payload["id"] == first_start[0]:
                first_closed.set()
            return True

        with patch.object(LiveRunTelemetry, "_post_ingest", post):
            with pytest.raises(RuntimeError):
                with self._run():
                    raise RuntimeError("first promotion fails")
            # The first promotion has ended; its start is still in flight.
            assert payloads == []
            if later == "encode":
                second = LiveRunTelemetry(
                    citation="us/statute/26/32",
                    backend="codex",
                    model="gpt-5.5",
                    encoder_version="0.1.0",
                )
                second_row = second
            else:
                second = self._run()
            with second:
                if later == "promotion":
                    second_row = second._live
                assert live_run_telemetry._active_run is second_row
                release.set()
                assert first_closed.wait(10)
                # The late start opened and closed its own row only.
                assert live_run_telemetry._active_run is second_row
                report_phase(PHASE_GENERATE)
                assert second_row.phase == PHASE_GENERATE
            _assert_no_live_senders()
        first_ops = [p["op"] for p in payloads if p["id"] == first_start[0]]
        assert first_ops[0] == "start" and first_ops[-1] == "finish"
        second_finish = [
            p for p in payloads if p["id"] == second_row.id and p["op"] == "finish"
        ]
        assert len(second_finish) == 1
        assert second_finish[0]["phase"] == PHASE_GENERATE

    def test_heartbeat_that_cannot_start_leaves_no_registration(self, monkeypatch):
        _ingest_env(monkeypatch)
        real_start = threading.Thread.start

        def start(thread):
            if thread.name == "live-run-heartbeat":
                raise RuntimeError("can't start new thread")
            return real_start(thread)

        with (
            _mock_urlopen() as urlopen_mock,
            patch.object(threading.Thread, "start", start),
        ):
            run = LiveRunTelemetry(
                citation="us/statute/26/32",
                backend="codex",
                model="gpt-5.5",
                encoder_version="0.1.0",
            )
            with pytest.raises(RuntimeError, match="can't start new thread"):
                run.__enter__()
            assert live_run_telemetry._active_run is None
            assert run._thread is None
            # The promotion goes on and still reports its terminal outcome.
            with pytest.raises(ValueError, match="refused"):
                with self._run():
                    report_promotion_stage("validation")
                    assert live_run_telemetry._active_run is None
                    raise ValueError("refused")
            _assert_no_live_senders()
        promotion_payloads = [
            p for p in _ingest_payloads(urlopen_mock) if p["id"] != run.id
        ]
        assert [p["op"] for p in promotion_payloads] == ["start", "finish"]
        assert promotion_payloads[1]["outcome_status"] == "promotion_failed_validation"
        assert promotion_payloads[1]["phase"] == PHASE_VALIDATE

    @pytest.mark.parametrize("fails_at", ["client", "insert"])
    def test_failed_direct_start_prints_the_class_only(
        self, monkeypatch, capsys, fails_at
    ):
        _configured_env(monkeypatch)
        _clear_github_env(monkeypatch)
        secret = "https://example.supabase.co/rest/v1?apikey=very-secret-value"
        client, table = _mock_client()
        if fails_at == "client":
            patched = patch(
                "axiom_encode.supabase_sync.get_supabase_client",
                side_effect=OSError(secret),
            )
        else:
            # The insert was sent; only its response could not be read.
            table.insert.return_value.execute.side_effect = ValueError(secret)
            patched = patch(
                "axiom_encode.supabase_sync.get_supabase_client", return_value=client
            )
        with _mock_urlopen() as urlopen_mock, patched:
            with self._run():
                report_promotion_stage("validation")
            _assert_no_live_senders()
        urlopen_mock.assert_not_called()
        table.update.assert_not_called()
        error = capsys.readouterr().err
        assert "very-secret-value" not in error
        assert "example.supabase.co" not in error
        expected = "OSError" if fails_at == "client" else "ValueError"
        assert f"direct start failed ({expected})" in error
        assert "a row may still have been written" in error


def _promotion_checkout(tmp_path):
    repo = tmp_path / "rulespec-us"
    rule = repo / "us/statutes/7/2015/f.yaml"
    rule.parent.mkdir(parents=True)
    # One rule: a module that encodes nothing is a non_computational unit,
    # which promotion refuses at admission.
    rule.write_text("format: rulespec/v1\nrules:\n  - name: probe_value\n")
    companion = rule.with_name("f.test.yaml")
    companion.write_text("[]\n")
    for command in (
        ["init", "-q"],
        ["config", "user.email", "test@example.com"],
        ["config", "user.name", "Test User"],
        ["add", "."],
        ["commit", "-q", "-m", "reviewed candidate"],
    ):
        subprocess.run(["git", "-C", str(repo), *command], check=True)
    head = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    binding = {
        "citation": "us/statute/7/2015/f",
        "rulespec_path": "us/statutes/7/2015/f.yaml",
        "rulespec_sha256": hashlib.sha256(rule.read_bytes()).hexdigest(),
        "companion_sha256": hashlib.sha256(companion.read_bytes()).hexdigest(),
    }
    return repo, head, binding


def _run_promotion_command(tmp_path, *, case, events=None, citation=None, review=None):
    """Run the real command body.

    ``case`` is signed, refused, unresolved (the corpus resolver refuses the
    unit's source), invalid, or stray (a path other than the manifest appears
    with the install). With ``events``, the run uses a live reviewed-PR
    admission and records its revalidations and the signature. ``citation``
    replaces the ``--citation`` argument only. ``review`` runs the command
    with ``--require-review`` and a stand-in for the generalist model reviewer
    that passes, refuses (``failed``), or cannot run (``unavailable``).
    """
    from axiom_encode import cli

    repo, head, binding = _promotion_checkout(tmp_path)
    record_root = tmp_path / "reviewed-rulespec-refs"
    admitted_ref = "f" * 40 if case == "refused" else head
    record = record_root / "us" / f"{admitted_ref}.json"
    record.parent.mkdir(parents=True)
    record.write_text(
        json.dumps(
            {
                "schema": "axiom-encode/reviewed-rulespec-admission/v1",
                "country": "us",
                "rulespec_ref": admitted_ref,
                "pr_base_branch": None,
                "base_sha": None,
                "rulespec_pr": None,
                "purpose": "Test admission.",
                "binding": binding,
                "declared": None,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    record.chmod(0o644)
    for name in ("axiom-rules-engine", "axiom-corpus"):
        (tmp_path / name).mkdir()
    args = SimpleNamespace(
        repo=repo,
        axiom_rules_path=tmp_path / "axiom-rules-engine",
        corpus_path=tmp_path / "axiom-corpus",
        rulespec_dependency_root=[],
        rulespec_path="us/statutes/7/2015/f.yaml",
        citation="us/statute/7/2015/f" if citation is None else citation,
        reviewed_rulespec_ref=head,
        run_id="promotion-telemetry-test",
    )
    if review is not None:
        args.require_review = True
    manifest = repo / cli._applied_encoding_manifest_path(Path(args.rulespec_path))

    def validate(result, **_kwargs):
        setattr(
            result,
            cli._APPLY_VALIDATION_SNAPSHOT_ATTR,
            {"manifest_validation_execution": {"schema": "test"}},
        )
        return (case != "invalid", ["candidate is invalid"], {})

    def install(files, **_kwargs):
        for path, content in files:
            path.parent.mkdir(parents=True)
            path.write_bytes(content)
        if case == "stray":
            (repo / "stray.txt").write_text("unexpected\n")

    runtime = {"path": str(tmp_path / "runtime-attestation.json"), "commit": "e" * 40}
    environment = {}
    if events is not None:
        args.run_id = "12345"
        environment[cli._TRUSTED_RUNTIME_ENV] = "1"
        Path(runtime["path"]).write_text(
            json.dumps(
                {
                    "reviewed_pr_admission": {
                        "workflow_commit": runtime["commit"],
                        "selector": {
                            "country": "us",
                            "pr": 42,
                            "head": head,
                            "citation": args.citation,
                            "rulespec_path": args.rulespec_path,
                            "branch": "codex/candidate",
                            "actor": "PavelMakarchuk",
                            "run_id": args.run_id,
                        },
                        "record": json.loads(record.read_text()),
                    }
                }
            )
        )

    def note(name):
        @hides_environment
        def record_event(*_args, **_kwargs):
            if events is not None:
                events.append(name)

        return record_event

    source_unit = SimpleNamespace(
        body="Source text.", source_attestation={}, amendment_documents=()
    )

    def resolve(*_args, **_kwargs):
        if events is not None:
            events.append("resolve")
        if case == "unresolved":
            raise ValueError("corpus source does not resolve: private/detail")
        return source_unit

    def review_record(**_kwargs):
        if events is not None:
            events.append("review")
        if review == "passed":
            return {"status": "passed"}
        if review == "failed":
            return {"status": "failed", "reason": "private/review-detail"}
        return {"status": "unavailable", "reason": "private/review-detail"}

    with (
        patch.object(
            cli, "_promotion_reviewed_rulespec_record_root", return_value=record_root
        ),
        patch.object(cli, "_recover_apply_transaction"),
        patch.object(cli, "_isolated_apply_manifest_signer"),
        patch.object(cli, "load_rulespec_local_corpus_release", return_value=object()),
        patch.object(
            cli,
            "_manifest_primary_source_verifications",
            return_value=([], "rulespec-us/us"),
        ),
        patch.object(cli, "resolve_corpus_source_unit", side_effect=resolve),
        patch.object(
            cli, "_promotion_generalist_review_record", side_effect=review_record
        ) as reviewer,
        patch.object(
            cli, "_run_generated_encoding_overlay_validation", side_effect=validate
        ),
        patch.object(
            cli, "_require_clean_axiom_encode_git_provenance", return_value={}
        ),
        patch.object(cli, "_target_uses_per_file_waiver_bindings", return_value=False),
        patch.object(
            cli, "verify_rulespec_validation_waiver_set", return_value="c" * 64
        ),
        patch.object(
            cli, "_sign_applied_encoding_manifest", side_effect=note("sign")
        ) as sign,
        patch.object(cli, "_install_apply_transaction", side_effect=install),
        patch.object(cli, "_load_trusted_runtime_attestation", return_value=runtime),
        # The promotion reads the runtime and its attestation in one read.
        patch.object(
            cli,
            "_load_trusted_runtime_attestation_document",
            side_effect=lambda: (
                runtime,
                json.loads(Path(runtime["path"]).read_text()),
            ),
        ),
        patch(
            "axiom_encode.reviewed_pr_admission.revalidate_admission",
            side_effect=note("revalidate"),
        ),
        patch.dict("os.environ", environment),
    ):
        try:
            result = cli.cmd_promote_reviewed_candidate(args)
        except BaseException as error:  # noqa: BLE001 - the test compares it
            result = error
        # The model reviewer is called only with ``--require-review``.
        assert reviewer.call_count == (0 if review is None or case != "signed" else 1)
    return result, sign.call_count, manifest.exists()


_PROMOTION_RESULTS = {
    "signed": (type(None), 1, True),
    "refused": (ValueError, 0, False),
    "unresolved": (ValueError, 0, False),
    "invalid": (RuntimeError, 0, False),
    # Signed and installed; only the final check failed.
    "stray": (RuntimeError, 1, True),
}


def _assert_promotion_result(case, observed):
    result, signatures, manifest_written = observed
    expected_type, expected_signatures, expected_manifest = _PROMOTION_RESULTS[case]
    assert type(result) is expected_type
    assert (signatures, manifest_written) == (expected_signatures, expected_manifest)
    return str(result)


class TestPromoteReviewedCandidateCommand:
    @pytest.mark.parametrize(
        ("case", "status", "phase", "outcome", "rule"),
        [
            ("signed", "completed", PHASE_APPLY, "promotion_signed", None),
            (
                "refused",
                "failed",
                PHASE_RESOLVE,
                "promotion_failed_admission",
                "exception:ValueError",
            ),
            (
                # The resolver refuses the source inside the unit's
                # validation call: still an admission failure.
                "unresolved",
                "failed",
                PHASE_RESOLVE,
                "promotion_failed_admission",
                "exception:ValueError",
            ),
            (
                "invalid",
                "failed",
                PHASE_VALIDATE,
                "promotion_failed_validation",
                "exception:RuntimeError",
            ),
            (
                "stray",
                "failed",
                PHASE_APPLY,
                "promotion_failed_post_install",
                "exception:RuntimeError",
            ),
        ],
    )
    def test_command_opens_and_closes_its_live_row(
        self, tmp_path, monkeypatch, case, status, phase, outcome, rule
    ):
        _ingest_env(monkeypatch)
        _clear_github_env(monkeypatch)
        with _mock_urlopen() as urlopen_mock:
            message = _assert_promotion_result(
                case, _run_promotion_command(tmp_path, case=case)
            )
        payloads = _ingest_payloads(urlopen_mock)
        assert payloads[0]["op"] == "start"
        assert payloads[0]["citation"] == "us/statute/7/2015/f"
        assert payloads[0]["backend"] == "reviewed-candidate"
        assert payloads[0]["model"] == "reviewed-candidate-promotion-v1"
        finish = _finish_payload(urlopen_mock)
        assert finish["id"] == payloads[0]["id"]
        assert finish["status"] == status
        assert finish["phase"] == phase
        assert finish["outcome_status"] == outcome
        assert finish.get("error_rule") == rule
        if case != "signed":
            # The exception message never leaves the process.
            assert message and message not in json.dumps(payloads)

    def test_no_telemetry_call_between_last_revalidation_and_signature(
        self, tmp_path, monkeypatch
    ):
        _ingest_env(monkeypatch)
        events = []
        main_thread = threading.current_thread()

        def recorded(name, original):
            @hides_environment
            def wrapper(self, *args, **kwargs):
                if threading.current_thread() is main_thread:
                    events.append(name)
                return original(self, *args, **kwargs)

            return wrapper

        with (
            _mock_urlopen(),
            patch.object(
                LiveRunTelemetry,
                "set_phase",
                recorded("set_phase", LiveRunTelemetry.set_phase),
            ),
            patch.object(
                LiveRunTelemetry, "_send", recorded("send", LiveRunTelemetry._send)
            ),
        ):
            _assert_promotion_result(
                "signed", _run_promotion_command(tmp_path, case="signed", events=events)
            )
        # Admission revalidates and the unit's source resolves, then the
        # stage moves to validation and to signing; the second revalidation
        # is followed at once by the signature, and the main thread touches
        # telemetry again only after it.
        assert events == [
            "revalidate",
            "set_phase",
            "resolve",
            "set_phase",
            "set_phase",
            "revalidate",
            "sign",
            "set_phase",
            "send",
        ]

    @pytest.mark.parametrize(
        "case", ["signed", "refused", "unresolved", "invalid", "stray"]
    )
    def test_nothing_is_sent_in_the_default_test_environment(
        self, tmp_path, monkeypatch, case
    ):
        monkeypatch.delenv("AXIOM_ENCODE_TELEMETRY", raising=False)
        with (
            _mock_urlopen() as urlopen_mock,
            patch.object(LiveRunTelemetry, "_start_direct") as start_direct,
        ):
            _assert_promotion_result(case, _run_promotion_command(tmp_path, case=case))
        urlopen_mock.assert_not_called()
        start_direct.assert_not_called()

    @pytest.mark.parametrize(
        "case", ["signed", "refused", "unresolved", "invalid", "stray"]
    )
    @pytest.mark.parametrize(
        "broken", ["__init__", "__enter__", "set_phase", "finish", "urlopen"]
    )
    def test_telemetry_failure_never_changes_the_command(
        self, tmp_path, monkeypatch, case, broken
    ):
        _ingest_env(monkeypatch)

        # This fake stands in for the URL opener and the telemetry methods; it raises
        # through ``raising`` so that a failure prints none of its call's arguments.
        boom = raising(OSError("telemetry broke"))

        if broken == "urlopen":
            breakage = patch(
                "axiom_encode.live_run_telemetry.urllib.request.urlopen", boom
            )
        else:
            breakage = patch.object(LiveRunTelemetry, broken, boom)
        with _mock_urlopen(), breakage:
            message = _assert_promotion_result(
                case, _run_promotion_command(tmp_path, case=case)
            )
            # Inside the mock: a sender that survived would post after it.
            _assert_no_live_senders()
        assert "telemetry broke" not in message

    @pytest.mark.parametrize("transport", ["ingest", "direct"])
    @pytest.mark.parametrize(
        "citation",
        [
            "../../home/someone/private/notes.yaml",
            "/Users/someone/rulespec-us/us/statutes/7/2015/f.yaml",
            "us/Users/someone/secret.txt",
        ],
    )
    def test_command_never_sends_a_citation_it_would_refuse(
        self, tmp_path, monkeypatch, transport, citation
    ):
        _clear_github_env(monkeypatch)
        client, table = _mock_client()
        if transport == "ingest":
            _ingest_env(monkeypatch)
        else:
            _configured_env(monkeypatch)
        with (
            _mock_urlopen() as urlopen_mock,
            patch(
                "axiom_encode.supabase_sync.get_supabase_client", return_value=client
            ),
        ):
            result, signatures, manifest_written = _run_promotion_command(
                tmp_path, case="signed", citation=citation
            )
            _assert_no_live_senders()
        # The command's own check refuses the citation, as without telemetry.
        assert type(result) is ValueError
        assert (signatures, manifest_written) == (0, False)
        if transport == "ingest":
            payloads = _ingest_payloads(urlopen_mock)
            assert payloads[0]["citation"] == "invalid-citation"
            sent = json.dumps(payloads)
        else:
            urlopen_mock.assert_not_called()
            assert table.insert.call_args[0][0]["citation"] == "invalid-citation"
            sent = json.dumps(
                [table.insert.call_args[0][0]]
                + [call.args[0] for call in table.update.call_args_list],
                default=str,
            )
        assert "someone" not in sent and "/Users" not in sent

    @pytest.mark.parametrize(
        ("review", "status", "phase", "outcome", "rule", "signatures"),
        [
            ("passed", "completed", PHASE_APPLY, "promotion_signed", None, 1),
            (
                "failed",
                "failed",
                PHASE_VALIDATE,
                "promotion_failed_validation",
                "exception:RuntimeError",
                0,
            ),
            (
                "unavailable",
                "failed",
                PHASE_VALIDATE,
                "promotion_failed_validation",
                "exception:RuntimeError",
                0,
            ),
        ],
    )
    def test_required_model_review_runs_in_the_validation_stage(
        self, tmp_path, monkeypatch, review, status, phase, outcome, rule, signatures
    ):
        _ingest_env(monkeypatch)
        _clear_github_env(monkeypatch)
        events = []
        with _mock_urlopen() as urlopen_mock:
            result, signed, manifest_written = _run_promotion_command(
                tmp_path, case="signed", events=events, review=review
            )
            _assert_no_live_senders()
        # The reviewer is a model call: it runs after validation and before
        # the last revalidation and the signature.
        assert events.index("resolve") < events.index("review")
        assert "sign" not in events[: events.index("review")]
        assert (signed, manifest_written) == (signatures, signatures == 1)
        payloads = _ingest_payloads(urlopen_mock)
        # The markers say that no model generated the RuleSpec, with or
        # without the reviewer.
        assert payloads[0]["backend"] == "reviewed-candidate"
        assert payloads[0]["model"] == "reviewed-candidate-promotion-v1"
        finish = _finish_payload(urlopen_mock)
        assert finish["status"] == status
        assert finish["phase"] == phase
        assert finish["outcome_status"] == outcome
        assert finish.get("error_rule") == rule
        # The row never uses the ``review`` phase, and no review text leaves.
        sent = json.dumps(payloads)
        assert PHASE_REVIEW not in [p.get("phase") for p in payloads]
        assert "review-detail" not in sent
        if review == "passed":
            assert result is None
        else:
            assert type(result) is RuntimeError
            assert "--require-review" in str(result)

    @pytest.mark.parametrize("case", ["signed", "invalid"])
    def test_raising_stage_callback_never_changes_validation(
        self, tmp_path, monkeypatch, case
    ):
        from axiom_encode import cli

        monkeypatch.delenv("AXIOM_ENCODE_TELEMETRY", raising=False)
        plain_events = []
        plain = _run_promotion_command(
            tmp_path / "plain", case=case, events=plain_events
        )
        called = []

        def boom():
            called.append(True)
            raise OSError("telemetry callback broke")

        broken_events = []
        with patch.object(cli, "_report_promotion_validation_stage", boom):
            broken = _run_promotion_command(
                tmp_path / "broken", case=case, events=broken_events
            )
        assert called == [True]
        _assert_promotion_result(case, broken)
        assert type(broken[0]) is type(plain[0])
        assert str(broken[0]) == str(plain[0])
        assert broken[1:] == plain[1:]
        assert broken_events == plain_events
        assert "resolve" in broken_events

    def test_command_without_telemetry_refuses_the_same_citation_the_same_way(
        self, tmp_path, monkeypatch
    ):
        citation = "../../home/someone/private/notes.yaml"
        monkeypatch.delenv("AXIOM_ENCODE_TELEMETRY", raising=False)
        off = _run_promotion_command(tmp_path / "off", case="signed", citation=citation)
        _ingest_env(monkeypatch)
        with _mock_urlopen():
            on = _run_promotion_command(
                tmp_path / "on", case="signed", citation=citation
            )
        assert type(off[0]) is type(on[0]) is ValueError
        assert str(off[0]) == str(on[0])
        assert off[1:] == on[1:] == (0, False)
