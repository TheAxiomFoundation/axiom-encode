"""
Tests for supabase_sync module.

All external dependencies (supabase, sqlite DBs, env vars) are mocked.
"""

import hashlib
import json
import os
import re
import sqlite3
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from axiom_encode import EncodingDB, __version__
from axiom_encode.supabase_sync import (
    ENCODINGS_SCHEMA,
    TELEMETRY_SCHEMA,
    fetch_runs_from_supabase,
    get_local_transcript_stats,
    get_supabase_client,
    sync_agent_sessions_to_supabase,
    sync_all_runs,
    sync_run_to_supabase,
)
from tests.eval_evidence_fixtures import (
    TEST_APPLY_PRIVATE_KEY_B64,
    TEST_APPLY_PUBLIC_KEY_B64,
)
from tests.signing_broker_fixtures import SigningBrokerFixture

TEST_APPLY_SIGNING_BROKER = SigningBrokerFixture(
    apply_private_key=TEST_APPLY_PRIVATE_KEY_B64,
    apply_public_key=TEST_APPLY_PUBLIC_KEY_B64,
)


@pytest.fixture(autouse=True)
def _apply_manifest_signing_key(monkeypatch):
    monkeypatch.setenv(
        "AXIOM_ENCODE_APPLY_SIGNING_PUBLIC_KEY",
        TEST_APPLY_PUBLIC_KEY_B64,
    )
    monkeypatch.setattr(
        "axiom_encode.signing_broker._active_broker",
        TEST_APPLY_SIGNING_BROKER,
    )
    monkeypatch.setattr("axiom_encode.signing_broker._active_broker_pid", None)


# =========================================================================
# get_supabase_client
# =========================================================================


class TestGetSupabaseClient:
    def test_missing_url(self):
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(ValueError, match="Missing Supabase write credentials"):
                get_supabase_client()

    def test_missing_key(self):
        with patch.dict(
            os.environ,
            {"AXIOM_ENCODE_SUPABASE_URL": "https://example.supabase.co"},
            clear=True,
        ):
            with pytest.raises(ValueError, match="Missing Supabase write credentials"):
                get_supabase_client()

    def test_with_secret_key(self):
        with patch.dict(
            os.environ,
            {
                "AXIOM_ENCODE_SUPABASE_URL": "https://example.supabase.co",
                "AXIOM_ENCODE_SUPABASE_SECRET_KEY": "secret-key",
            },
            clear=True,
        ):
            with patch("axiom_encode.supabase_sync.create_client") as mock_create:
                mock_create.return_value = MagicMock()
                get_supabase_client()
                mock_create.assert_called_once_with(
                    "https://example.supabase.co", "secret-key"
                )

    def test_with_anon_key_fallback_for_reads(self):
        with patch.dict(
            os.environ,
            {
                "AXIOM_ENCODE_SUPABASE_URL": "https://example.supabase.co",
                "AXIOM_ENCODE_SUPABASE_ANON_KEY": "anon-key",
            },
            clear=True,
        ):
            with patch("axiom_encode.supabase_sync.create_client") as mock_create:
                mock_create.return_value = MagicMock()
                get_supabase_client(require_write=False)
                mock_create.assert_called_once_with(
                    "https://example.supabase.co", "anon-key"
                )

    def test_write_client_requires_secret_key(self):
        with patch.dict(
            os.environ,
            {
                "AXIOM_ENCODE_SUPABASE_URL": "https://example.supabase.co",
                "AXIOM_ENCODE_SUPABASE_ANON_KEY": "anon-key",
            },
            clear=True,
        ):
            with pytest.raises(ValueError, match="Missing Supabase write credentials"):
                get_supabase_client()


# =========================================================================
# sync_run_to_supabase
# =========================================================================


class TestSyncRunToSupabase:
    def test_invalid_data_source(self):
        mock_run = MagicMock()
        with pytest.raises(ValueError, match="data_source must be one of"):
            sync_run_to_supabase(mock_run, "invalid_source")

    def test_valid_data_sources(self):
        for source in [
            "reviewer_agent",
            "ci_only",
            "mock",
            "manual_estimate",
            "apply_manifest",
        ]:
            mock_run = MagicMock()
            mock_run.id = "test-123"
            mock_run.timestamp = datetime.now()
            mock_run.citation = "26 USC 1"
            mock_run.file_path = "test.yaml"
            mock_run.source_text = "source text"
            mock_run.rulespec_content = ""
            mock_run.review_results = None

            mock_client = MagicMock()
            mock_client.schema.return_value.table.return_value.upsert.return_value.execute.return_value = MagicMock(
                data=[{"id": "test-123"}]
            )

            result = sync_run_to_supabase(mock_run, source, client=mock_client)
            assert result is True

    def test_with_review_results(self):
        mock_run = MagicMock()
        mock_run.id = "test-123"
        mock_run.timestamp = datetime.now()
        mock_run.citation = "26 USC 1"
        mock_run.file_path = "test.yaml"
        mock_run.source_text = "source text"
        mock_run.rulespec_content = "format: rulespec/v1"
        mock_run.review_results = MagicMock(
            reviews=[
                MagicMock(
                    reviewer="rulespec_reviewer",
                    items_checked=10,
                    items_passed=8,
                    passed=True,
                ),
                MagicMock(
                    reviewer="formula_reviewer",
                    items_checked=10,
                    items_passed=7,
                    passed=True,
                ),
            ],
            policyengine_match=0.95,
        )

        mock_client = MagicMock()
        mock_client.schema.return_value.table.return_value.upsert.return_value.execute.return_value = MagicMock(
            data=[{"id": "test-123"}]
        )

        result = sync_run_to_supabase(mock_run, "reviewer_agent", client=mock_client)
        assert result is True
        mock_client.schema.assert_called_once_with(ENCODINGS_SCHEMA)
        mock_client.schema.return_value.table.assert_called_once_with("encoding_runs")
        upsert_payload = (
            mock_client.schema.return_value.table.return_value.upsert.call_args.args[0]
        )
        assert upsert_payload["rulespec_content"] == "format: rulespec/v1"
        assert upsert_payload["encoder_version"] is None
        assert upsert_payload["has_issues"] is False
        assert upsert_payload["note"] is None
        assert upsert_payload["scores"]["rulespec"] == 8.0
        assert upsert_payload["scores"]["formula"] == 7.0
        assert set(upsert_payload["scores"]) == {
            "policyengine_match",
            "rulespec",
            "formula",
        }

    def test_final_apply_outcome_overrides_raw_iteration_issue(self):
        mock_run = MagicMock()
        mock_run.id = "test-123"
        mock_run.timestamp = datetime.now()
        mock_run.citation = "NY SNAP telephone standard"
        mock_run.file_path = "policies/example.yaml"
        mock_run.source_text = "source text"
        mock_run.rulespec_content = "format: rulespec/v1"
        mock_run.review_results = None
        mock_run.outcome = {
            "standalone_validation_success": False,
            "apply_requested": True,
            "overlay_validation_success": True,
            "apply_success": True,
            "final_success": True,
            "status": "apply_applied",
        }
        error = MagicMock()
        error.error_type = "validation"
        error.message = "Generated RuleSpec failed compile validation."
        error.variable = None
        error.fix_applied = None
        iteration = MagicMock()
        iteration.attempt = 1
        iteration.duration_ms = 1000
        iteration.success = False
        iteration.errors = [error]
        mock_run.iterations = [iteration]

        mock_client = MagicMock()
        mock_client.schema.return_value.table.return_value.upsert.return_value.execute.return_value = MagicMock(
            data=[{"id": "test-123"}]
        )

        result = sync_run_to_supabase(mock_run, "reviewer_agent", client=mock_client)

        assert result is True
        upsert_payload = (
            mock_client.schema.return_value.table.return_value.upsert.call_args.args[0]
        )
        assert upsert_payload["outcome"]["final_success"] is True
        assert upsert_payload["has_issues"] is False
        assert (
            upsert_payload["note"]
            == "Standalone validation failed; overlay apply succeeded."
        )

    def test_final_apply_with_only_non_blocking_review_notes_has_no_issues(self):
        mock_run = MagicMock()
        mock_run.id = "test-123"
        mock_run.timestamp = datetime.now()
        mock_run.citation = "NY SNAP telephone standard"
        mock_run.file_path = "policies/example.yaml"
        mock_run.source_text = "source text"
        mock_run.rulespec_content = "format: rulespec/v1"
        mock_run.outcome = {
            "standalone_validation_success": True,
            "apply_requested": True,
            "overlay_validation_success": True,
            "apply_success": True,
            "final_success": True,
            "status": "apply_applied",
        }
        review = MagicMock()
        review.critical_issues = []
        review.important_issues = ["[non-blocking] add one more edge case"]
        review.passed = True
        mock_run.review_results = MagicMock(
            reviews=[review],
            policyengine_match=None,
        )
        mock_run.iterations = []

        mock_client = MagicMock()
        mock_client.schema.return_value.table.return_value.upsert.return_value.execute.return_value = MagicMock(
            data=[{"id": "test-123"}]
        )

        result = sync_run_to_supabase(mock_run, "reviewer_agent", client=mock_client)

        assert result is True
        upsert_payload = (
            mock_client.schema.return_value.table.return_value.upsert.call_args.args[0]
        )
        assert upsert_payload["has_issues"] is False
        assert "[non-blocking] add one more edge case" in upsert_payload["note"]

    def test_retries_without_outcome_when_remote_schema_rejects_it(self):
        mock_run = MagicMock()
        mock_run.id = "test-123"
        mock_run.timestamp = datetime.now()
        mock_run.citation = "26 USC 1"
        mock_run.file_path = "test.yaml"
        mock_run.source_text = "source text"
        mock_run.rulespec_content = ""
        mock_run.review_results = None
        mock_run.outcome = {"final_success": True, "status": "apply_applied"}

        mock_client = MagicMock()
        execute = mock_client.schema.return_value.table.return_value.upsert.return_value.execute
        execute.side_effect = [
            Exception("Could not find the 'outcome' column"),
            MagicMock(data=[{"id": "test-123"}]),
        ]

        result = sync_run_to_supabase(mock_run, "ci_only", client=mock_client)

        assert result is True
        upsert_calls = (
            mock_client.schema.return_value.table.return_value.upsert.call_args_list
        )
        assert "outcome" in upsert_calls[0].args[0]
        assert "outcome" not in upsert_calls[1].args[0]

    def test_upsert_failure(self, capsys):
        mock_run = MagicMock()
        mock_run.id = "test-123"
        mock_run.timestamp = datetime.now()
        mock_run.citation = "26 USC 1"
        mock_run.file_path = "test.yaml"
        mock_run.source_text = "source text"
        mock_run.rulespec_content = ""
        mock_run.review_results = None

        mock_client = MagicMock()
        mock_client.schema.return_value.table.return_value.upsert.return_value.execute.side_effect = Exception(
            "Connection error"
        )

        result = sync_run_to_supabase(mock_run, "ci_only", client=mock_client)
        assert result is False

    def test_upsert_empty_result(self, capsys):
        mock_run = MagicMock()
        mock_run.id = "test-123"
        mock_run.timestamp = datetime.now()
        mock_run.citation = "26 USC 1"
        mock_run.file_path = "test.yaml"
        mock_run.source_text = "source text"
        mock_run.rulespec_content = ""
        mock_run.review_results = None

        mock_client = MagicMock()
        mock_client.schema.return_value.table.return_value.upsert.return_value.execute.return_value = MagicMock(
            data=[]
        )

        result = sync_run_to_supabase(mock_run, "ci_only", client=mock_client)
        assert result is False

    def test_creates_client_if_not_provided(self):
        mock_run = MagicMock()
        mock_run.id = "test-123"
        mock_run.timestamp = datetime.now()
        mock_run.citation = "26 USC 1"
        mock_run.file_path = "test.yaml"
        mock_run.source_text = "source text"
        mock_run.rulespec_content = ""
        mock_run.review_results = None

        mock_client = MagicMock()
        mock_client.schema.return_value.table.return_value.upsert.return_value.execute.return_value = MagicMock(
            data=[{"id": "test-123"}]
        )

        with patch(
            "axiom_encode.supabase_sync.get_supabase_client", return_value=mock_client
        ) as mock_get_client:
            result = sync_run_to_supabase(mock_run, "ci_only")
            assert result is True
            mock_get_client.assert_called_once_with()


# =========================================================================
# sync_all_runs
# =========================================================================


class TestSyncAllRuns:
    def test_sync_all_runs(self, tmp_path):
        from axiom_encode.harness.encoding_db import (
            EncodingDB,
            EncodingRun,
            Iteration,
        )

        db_path = tmp_path / "test.db"
        db = EncodingDB(db_path)
        run = EncodingRun(
            citation="26 USC 1",
            file_path="test.yaml",
            iterations=[Iteration(attempt=1, duration_ms=1000, success=True)],
        )
        db.log_run(run)

        mock_client = MagicMock()
        mock_client.schema.return_value.table.return_value.upsert.return_value.execute.return_value = MagicMock(
            data=[{"id": run.id}]
        )

        stats = sync_all_runs(db_path, "ci_only", client=mock_client)
        assert stats["total"] >= 1
        assert stats["synced"] >= 1

    def test_sync_all_runs_with_failure(self, tmp_path):
        from axiom_encode.harness.encoding_db import (
            EncodingDB,
            EncodingRun,
            Iteration,
        )

        db_path = tmp_path / "test.db"
        db = EncodingDB(db_path)
        run = EncodingRun(
            citation="26 USC 1",
            file_path="test.yaml",
            iterations=[Iteration(attempt=1, duration_ms=1000, success=True)],
        )
        db.log_run(run)

        mock_client = MagicMock()
        mock_client.schema.return_value.table.return_value.upsert.return_value.execute.side_effect = Exception(
            "Error"
        )

        stats = sync_all_runs(db_path, "ci_only", client=mock_client)
        assert stats["failed"] >= 1

    def test_creates_client_if_not_provided(self, tmp_path):
        from axiom_encode.harness.encoding_db import EncodingDB

        db_path = tmp_path / "test.db"
        EncodingDB(db_path)

        mock_client = MagicMock()
        mock_client.schema.return_value.table.return_value.upsert.return_value.execute.return_value = MagicMock(
            data=[]
        )

        with patch(
            "axiom_encode.supabase_sync.get_supabase_client", return_value=mock_client
        ):
            stats = sync_all_runs(db_path, "ci_only")
            assert stats["total"] == 0


# =========================================================================
# fetch_runs_from_supabase
# =========================================================================


class TestFetchRunsFromSupabase:
    def test_fetch_without_citation(self):
        mock_client = MagicMock()
        mock_result = MagicMock(data=[{"id": "1"}, {"id": "2"}])
        mock_client.schema.return_value.table.return_value.select.return_value.order.return_value.limit.return_value.execute.return_value = mock_result

        results = fetch_runs_from_supabase(limit=20, client=mock_client)
        assert len(results) == 2
        mock_client.schema.assert_called_once_with(ENCODINGS_SCHEMA)
        mock_client.schema.return_value.table.assert_called_once_with("encoding_runs")

    def test_fetch_with_citation(self):
        mock_client = MagicMock()
        mock_result = MagicMock(data=[{"id": "1", "citation": "26 USC 1"}])
        mock_client.schema.return_value.table.return_value.select.return_value.eq.return_value.order.return_value.limit.return_value.execute.return_value = mock_result

        results = fetch_runs_from_supabase(citation="26 USC 1", client=mock_client)
        assert len(results) == 1

    def test_creates_client_if_not_provided(self):
        mock_client = MagicMock()
        mock_client.schema.return_value.table.return_value.select.return_value.order.return_value.limit.return_value.execute.return_value = MagicMock(
            data=[]
        )

        with patch(
            "axiom_encode.supabase_sync.get_supabase_client", return_value=mock_client
        ) as mock_get_client:
            results = fetch_runs_from_supabase()
            assert results == []
            mock_get_client.assert_called_once_with(require_write=False)


# =========================================================================
# sync_agent_sessions_to_supabase
# =========================================================================


@pytest.fixture
def session_db(tmp_path):
    return EncodingDB(tmp_path / "encodings.db")


@pytest.fixture
def session_client():
    client = MagicMock()
    client.schema.return_value.table.side_effect = {
        "sdk_sessions": MagicMock(),
        "sdk_session_events": MagicMock(),
    }.__getitem__
    return client


class TestSessionPrivacy:
    @pytest.mark.parametrize(
        "private_id",
        [
            "person@example.org",
            "encode\n/home/person/private",
            json.dumps({"password": "fixture"}),
        ],
    )
    def test_private_id_is_not_rewritten_or_printed(
        self, session_db, session_client, capsys, private_id
    ):
        session_db.start_session(session_id=private_id, run_id="one")
        result = sync_agent_sessions_to_supabase(
            client=session_client, db_path=session_db.db_path
        )
        assert result["failed"] == 1
        session_client.schema.assert_not_called()
        captured = capsys.readouterr()
        assert private_id not in captured.out + captured.err

    def test_auth_in_private_id_is_not_printed(
        self, session_db, session_client, capsys
    ):
        key = "sk" + "-" + "f" * 24
        session_db.start_session(session_id=f"encode\n{key}", run_id="one")
        result = sync_agent_sessions_to_supabase(
            client=session_client, db_path=session_db.db_path
        )
        assert result["failed"] == 1
        session_client.schema.assert_not_called()
        captured = capsys.readouterr()
        assert key not in captured.out + captured.err

    def test_auth_field_before_key_scrub(self, session_db, session_client, capsys):
        session = session_db.start_session(run_id="one")
        session_db.log_event(
            session.id, "encode_request", metadata={"/home/person/password": "fixture"}
        )
        result = sync_agent_sessions_to_supabase(
            client=session_client, db_path=session_db.db_path
        )
        assert result["failed"] == 1
        session_client.schema.assert_not_called()
        assert "auth_material:credential_field" in capsys.readouterr().err

    def test_blank_run_id(self, session_db, session_client):
        session_db.start_session(run_id=" \t\n")
        result = sync_agent_sessions_to_supabase(
            client=session_client, db_path=session_db.db_path
        )
        assert result == {"total": 0, "synced": 0, "failed": 0}
        session_client.schema.assert_not_called()

    def test_auth_in_original_cwd(self, session_db, session_client):
        key = "sk" + "-" + "f" * 24
        session_db.start_session(run_id="one", cwd=f"/home/person/{key}")
        result = sync_agent_sessions_to_supabase(
            client=session_client, db_path=session_db.db_path
        )
        assert result["failed"] == 1
        session_client.schema.assert_not_called()

    def test_machine_name_in_event(self, session_db, session_client, monkeypatch):
        monkeypatch.setenv("USER", "personalname")
        monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
        session = session_db.start_session(run_id="one")
        session_db.log_event(session.id, "encode_result", "written by PersonalName")
        result = sync_agent_sessions_to_supabase(
            client=session_client, db_path=session_db.db_path
        )
        assert result["failed"] == 1
        session_client.schema.assert_not_called()

    def test_auth_in_original_metadata(self, session_db, session_client):
        session = session_db.start_session(run_id="one")
        key = "sk" + "-" + "d" * 24
        session_db.log_event(
            session.id,
            "encode_request",
            metadata={"note": f"first line\n/Users/example/work {key}"},
        )
        result = sync_agent_sessions_to_supabase(
            client=session_client, db_path=session_db.db_path
        )
        assert result["failed"] == 1
        session_client.schema.assert_not_called()

    def test_auth_before_scrub(self, session_db, session_client, capsys):
        session = session_db.start_session(session_id="encode-one", run_id="one")
        key = "sk" + "-" + "a" * 24
        # The home-path pattern consumes the rest of this line, including the key.
        content = f"person@example.org /Users/someone/work {key}"
        session_db.log_event(session.id, "encode_issue", content)
        result = sync_agent_sessions_to_supabase(
            client=session_client, db_path=session_db.db_path
        )
        assert result == {"total": 1, "synced": 0, "failed": 1}
        session_client.schema.assert_not_called()
        captured = capsys.readouterr()
        message = captured.out + captured.err
        assert session.id in message and "auth_material:api_key" in message
        assert all(text not in message for text in ("person@", "someone", key))

    def test_scrubs_session_and_events(self, session_db, session_client):
        private = "person@example.org /home/someone/project"
        clean = "<email> <local-path>"
        session = session_db.start_session(
            model=private,
            cwd="/home/someone",
            run_id="one",
            axiom_encode_version=private,
        )
        event = session_db.log_event(
            session.id,
            "encode_request",
            private,
            tool_name=private,
            metadata={private: [private]},
        )
        session_db.update_session_tokens(
            session.id, input_tokens=11, output_tokens=9, cache_read_tokens=5
        )
        session_db.end_session(session.id)
        result = sync_agent_sessions_to_supabase(
            client=session_client, db_path=session_db.db_path
        )
        assert result == {"total": 1, "synced": 1, "failed": 0}
        table = session_client.schema(TELEMETRY_SCHEMA).table
        row = table("sdk_sessions").upsert.call_args.args[0]
        assert row["cwd"] is None
        assert row["model"] == row["encoder_version"] == clean
        assert (
            row["id"] == session.id
            and row["started_at"] == session.started_at.isoformat()
        )
        assert (
            row["ended_at"] == session_db.get_session(session.id).ended_at.isoformat()
        )
        assert (
            row["input_tokens"],
            row["output_tokens"],
            row["cache_read_tokens"],
        ) == (11, 9, 5)
        assert table("sdk_session_events").upsert.call_args.args[0] == [
            {
                "id": event.id,
                "session_id": session.id,
                "sequence": 1,
                "timestamp": event.timestamp.isoformat(),
                "event_type": "encode_request",
                "content": clean,
                "tool_name": clean,
                "metadata": {clean: [clean]},
            }
        ]

    def test_auth_across_content_limit(self, session_db, session_client):
        session = session_db.start_session(run_id="one")
        key = "sk" + "-" + "b" * 24
        session_db.log_event(session.id, "encode_result", " " * 9995 + key)
        result = sync_agent_sessions_to_supabase(
            client=session_client, db_path=session_db.db_path
        )
        assert result["failed"] == 1
        session_client.schema.assert_not_called()

    def test_cuts_only_after_scrub(self, session_db, session_client):
        session = session_db.start_session(run_id="one")
        session_db.log_event(
            session.id, "encode_result", "person@example.org " + "z" * 10000
        )
        sync_agent_sessions_to_supabase(
            client=session_client, db_path=session_db.db_path
        )
        upsert = (
            session_client.schema(TELEMETRY_SCHEMA).table("sdk_session_events").upsert
        )
        assert upsert.call_args.args[0][0]["content"] == "<email> " + "z" * 9992

    # An encode stores its outcome as JSON text, and an error inside it can hold
    # the JSON lines of a child process.
    @pytest.mark.parametrize("levels", [1, 2])
    def test_reads_stored_json_decoded(self, session_db, session_client, levels):
        path = "/Users/otherperson/Private plan/x.yaml"
        text = f'failed:\n{path}\nThe table is missing\n\t{path}\nsee "{path}" now'
        for _ in range(levels):
            text = json.dumps({"primary_error": text}, indent=2, sort_keys=True)
        session = session_db.start_session(run_id="one")
        session_db.log_event(session.id, "encode_outcome", text)
        result = sync_agent_sessions_to_supabase(
            client=session_client, db_path=session_db.db_path
        )
        assert result["synced"] == 1
        table = session_client.schema(TELEMETRY_SCHEMA).table
        sent = table("sdk_session_events").upsert.call_args.args[0][0]["content"]
        for _ in range(levels):
            sent = json.loads(sent)["primary_error"]
        clean = "<local-path>"
        assert sent == (
            f'failed:\n{clean}\nThe table is missing\n\t{clean}\nsee "{clean}" now'
        )

    @pytest.mark.parametrize("levels", [1, 2, 3])
    @pytest.mark.parametrize(
        "auth",
        [
            "Bea" + "rer " + "a1b2" * 6,
            "s" + "k-" + "a" * 24 + " used",
            json.dumps({"api" + "_key": "fixture"}),
            json.dumps({"pass" + "word": "fixture"}),
        ],
    )
    def test_auth_in_stored_json(self, session_db, session_client, auth, levels):
        text = f"request failed\n{auth}"
        for _ in range(levels):
            text = json.dumps({"primary_error": text}, indent=2)
        session = session_db.start_session(run_id="one")
        session_db.log_event(session.id, "encode_outcome", text)
        result = sync_agent_sessions_to_supabase(
            client=session_client, db_path=session_db.db_path
        )
        assert result["failed"] == 1
        session_client.schema.assert_not_called()

    @pytest.mark.parametrize("levels", [0, 1, 2])
    @pytest.mark.parametrize(
        "error",
        [
            "7 U.S.C. \u00a7\u00a7 2011-2036 and section \u00a7\u00a0273.9\u00a0applies",
            "the term \u201cincome\u201d is undefined",
            "bad file:\n\n---\nformat: rulespec/v1\n\nend",
            r"pattern \d\d and \alpha\beta",
            "Option A:\n\nthe first",
            "\n@fixture.name",
        ],
    )
    def test_keeps_ordinary_text(self, session_db, session_client, error, levels):
        text = error
        for _ in range(levels):
            text = json.dumps({"primary_error": text}, indent=2, sort_keys=True)
        session = session_db.start_session(run_id="one")
        session_db.log_event(session.id, "encode_outcome", text)
        result = sync_agent_sessions_to_supabase(
            client=session_client, db_path=session_db.db_path
        )
        assert result["synced"] == 1
        table = session_client.schema(TELEMETRY_SCHEMA).table
        sent = table("sdk_session_events").upsert.call_args.args[0][0]["content"]
        assert sent == text

    def test_path_behind_an_address(self, session_db, session_client):
        session = session_db.start_session(run_id="one")
        session_db.log_event(session.id, "encode_issue", "git@example.org/a/b/c failed")
        result = sync_agent_sessions_to_supabase(
            client=session_client, db_path=session_db.db_path
        )
        assert result["synced"] == 1
        table = session_client.schema(TELEMETRY_SCHEMA).table
        sent = table("sdk_session_events").upsert.call_args.args[0][0]["content"]
        assert sent == "<email><local-path> failed"

    @pytest.mark.parametrize("account,synced", [("runner", 1), ("individual", 0)])
    def test_hosted_home_is_the_python_folder(
        self, session_db, session_client, monkeypatch, account, synced
    ):
        monkeypatch.setenv("GITHUB_ACTIONS", "true")
        monkeypatch.setenv("GITHUB_RUN_ID", "12345")
        monkeypatch.setenv("USER", account)
        monkeypatch.setenv("HOME", "/opt/verification/python")
        session = session_db.start_session(run_id="one")
        session_db.log_event(
            session.id, "encode_issue", f"Python error for the account {account}"
        )
        result = sync_agent_sessions_to_supabase(
            client=session_client, db_path=session_db.db_path
        )
        assert result["synced"] == synced

    def test_last_event_blocks_all_batches(self, session_db, session_client):
        session = session_db.start_session(run_id="one")
        with sqlite3.connect(session_db.db_path) as conn:
            conn.executemany(
                "INSERT INTO session_events (id, session_id, sequence, event_type, content) "
                "VALUES (?, ?, ?, 'encode_result', 'ok')",
                [(str(i), session.id, i) for i in range(1, 101)],
            )
        key = "ghp" + "_" + "c" * 24
        session_db.log_event(session.id, "encode_issue", metadata={key: "private"})
        result = sync_agent_sessions_to_supabase(
            client=session_client, db_path=session_db.db_path
        )
        assert result["failed"] == 1
        session_client.schema.assert_not_called()

    @pytest.mark.parametrize("explicit", [False, True])
    @pytest.mark.parametrize(
        "match", ["cwd", "axiom_encode_version", "autorac_version", "no_column"]
    )
    def test_requires_run_id(self, session_db, session_client, explicit, match, capsys):
        session = session_db.start_session(
            cwd="/work/axiom-encode" if match in {"cwd", "no_column"} else "/work",
            axiom_encode_version="0.1" if match == "axiom_encode_version" else "",
            run_id="" if match == "cwd" else None,
        )
        with sqlite3.connect(session_db.db_path) as conn:
            if match == "autorac_version":
                conn.execute(
                    "ALTER TABLE sessions ADD COLUMN autorac_version TEXT DEFAULT '1.0'"
                )
            if match == "no_column":
                conn.execute("ALTER TABLE sessions RENAME COLUMN run_id TO legacy_id")
        result = sync_agent_sessions_to_supabase(
            session_id=session.id if explicit else None,
            client=session_client,
            db_path=session_db.db_path,
        )
        assert result == {"total": 0, "synced": 0, "failed": 0}
        session_client.schema.assert_not_called()
        if explicit:
            captured = capsys.readouterr()
            message = captured.out + captured.err
            assert session.id in message and "run_id" in message

    def test_hosted_runner(self, session_db, session_client, monkeypatch):
        monkeypatch.setenv("GITHUB_ACTIONS", "true")
        monkeypatch.setenv("GITHUB_RUN_ID", "12345")
        monkeypatch.setenv("USER", "runner")
        monkeypatch.setenv("HOME", "/home/runner")
        cwd = "/home/runner/work/axiom-encode/axiom-encode"
        session = session_db.start_session(run_id="one", cwd=cwd)
        kinds = ["encode_request", "encode_result", "encode_outcome", "encode_issue"]
        for kind in kinds:
            session_db.log_event(session.id, kind, f"runner opened {cwd}/output.yaml")
        result = sync_agent_sessions_to_supabase(
            client=session_client, db_path=session_db.db_path
        )
        assert result["synced"] == 1
        table = session_client.schema(TELEMETRY_SCHEMA).table
        events = table("sdk_session_events").upsert.call_args.args[0]
        assert [row["event_type"] for row in events] == kinds
        assert all(row["content"] == "runner opened <local-path>" for row in events)
        assert table("sdk_sessions").upsert.call_args.args[0]["cwd"] is None

    @pytest.mark.parametrize(
        "account,actions,run_id",
        [
            ("individual", "false", ""),
            ("runner", "false", "123"),
            ("runner", "true", "invalid"),
            ("individual", "true", "123"),
        ],
    )
    def test_machine_name_refuses_session(
        self, session_db, session_client, monkeypatch, capsys, account, actions, run_id
    ):
        monkeypatch.setenv("GITHUB_ACTIONS", actions)
        monkeypatch.setenv("GITHUB_RUN_ID", run_id)
        monkeypatch.setenv("USER", account)
        session = session_db.start_session(run_id="one", model=f"model for {account}")
        session_db.log_event(session.id, "encode_request", "ok")
        result = sync_agent_sessions_to_supabase(
            client=session_client, db_path=session_db.db_path
        )
        assert result["failed"] == 1
        session_client.schema.assert_not_called()
        captured = capsys.readouterr()
        message = captured.out + captured.err
        assert "machine_identity" in message and account not in message


def test_read_only_public_roles_migration():
    path = Path(__file__).parents[1] / "migrations" / "010_read_only_public_roles.sql"
    sql = " ".join(re.sub(r"--[^\n]*", "", path.read_text()).lower().split())
    tables = {
        "encodings.encoding_runs",
        "telemetry.agent_transcripts",
        "telemetry.sdk_sessions",
        "telemetry.sdk_session_events",
    }
    assert set(re.findall(r"\b\w+\.\w+\b", sql)) == tables
    assert set(re.findall(r"\bgrant [^;]+;", sql)) == {
        f"grant select on {table} to anon, authenticated;" for table in tables
    }
    for table in tables:
        assert f"if to_regclass('{table}') is not null then" in sql
        assert (
            f"revoke all privileges on {table} from anon, authenticated, public;" in sql
        )
    assert all(
        word not in sql for word in ("service_role", "policy", "row level security")
    )


class TestSyncAgentSessionsToSupabase:
    def test_no_experiments_db(self):
        with patch(
            "axiom_encode.supabase_sync.ENCODINGS_DB", Path("/nonexistent/path")
        ):
            result = sync_agent_sessions_to_supabase()
            assert result["total"] == 0

    def test_sync_session(self, tmp_path):
        db_path = tmp_path / "encodings.db"
        conn = sqlite3.connect(str(db_path))
        conn.execute("""
            CREATE TABLE sessions (
                id TEXT PRIMARY KEY,
                run_id TEXT,
                started_at TEXT,
                ended_at TEXT,
                model TEXT,
                cwd TEXT,
                event_count INTEGER DEFAULT 0,
                input_tokens INTEGER DEFAULT 0,
                output_tokens INTEGER DEFAULT 0,
                cache_read_tokens INTEGER DEFAULT 0,
                estimated_cost_usd REAL DEFAULT 0
            )
        """)
        conn.execute("""
            CREATE TABLE session_events (
                id TEXT PRIMARY KEY,
                session_id TEXT,
                sequence INTEGER,
                timestamp TEXT,
                event_type TEXT,
                tool_name TEXT,
                content TEXT,
                metadata_json TEXT
            )
        """)
        conn.execute(
            "INSERT INTO sessions VALUES ('agent-test-1', 'run-1', '2024-01-01', '2024-01-01', 'opus', '/tmp', 2, 100, 50, 10, 0.01)"
        )
        conn.execute(
            "INSERT INTO session_events VALUES ('ev-1', 'agent-test-1', 1, '2024-01-01', 'tool_call', 'Read', 'content', '{}')"
        )
        conn.execute(
            "INSERT INTO session_events VALUES ('ev-2', 'agent-test-1', 2, '2024-01-01', 'tool_result', NULL, 'result', NULL)"
        )
        conn.commit()
        conn.close()

        mock_client = MagicMock()
        mock_client.schema.return_value.table.return_value.upsert.return_value.execute.return_value = MagicMock(
            data=[{"id": "test"}]
        )

        with patch("axiom_encode.supabase_sync.ENCODINGS_DB", db_path):
            result = sync_agent_sessions_to_supabase(client=mock_client)
            assert result["synced"] == 1
            assert result["total"] == 1
            mock_client.schema.assert_any_call(TELEMETRY_SCHEMA)
            mock_client.schema.return_value.table.assert_any_call("sdk_sessions")
            mock_client.schema.return_value.table.assert_any_call("sdk_session_events")

    def test_sync_session_preserves_unknown_estimated_cost(self, tmp_path):
        db_path = tmp_path / "encodings.db"
        conn = sqlite3.connect(str(db_path))
        conn.execute("""
            CREATE TABLE sessions (
                id TEXT PRIMARY KEY,
                run_id TEXT,
                started_at TEXT,
                ended_at TEXT,
                model TEXT,
                cwd TEXT,
                event_count INTEGER DEFAULT 0,
                input_tokens INTEGER DEFAULT 0,
                output_tokens INTEGER DEFAULT 0,
                cache_read_tokens INTEGER DEFAULT 0,
                estimated_cost_usd REAL
            )
        """)
        conn.execute("""
            CREATE TABLE session_events (
                id TEXT PRIMARY KEY,
                session_id TEXT,
                sequence INTEGER,
                timestamp TEXT,
                event_type TEXT,
                tool_name TEXT,
                content TEXT,
                metadata_json TEXT
            )
        """)
        conn.execute(
            "INSERT INTO sessions VALUES "
            "('agent-test-unknown', 'run-1', '2024-01-01', '2024-01-01', "
            "'gpt-5.6-terra', '/tmp', 0, 272001, 1, 0, NULL)"
        )
        conn.commit()
        conn.close()

        mock_client = MagicMock()
        mock_client.schema.return_value.table.return_value.upsert.return_value.execute.return_value = MagicMock(
            data=[{"id": "test"}]
        )

        with patch("axiom_encode.supabase_sync.ENCODINGS_DB", db_path):
            result = sync_agent_sessions_to_supabase(client=mock_client)

        assert result["synced"] == 1
        session_payload = (
            mock_client.schema.return_value.table.return_value.upsert.call_args_list[
                0
            ].args[0]
        )
        assert session_payload["estimated_cost_usd"] is None

    def test_sync_with_session_filter(self, tmp_path):
        db_path = tmp_path / "encodings.db"
        conn = sqlite3.connect(str(db_path))
        conn.execute("""
            CREATE TABLE sessions (
                id TEXT PRIMARY KEY,
                run_id TEXT,
                started_at TEXT,
                ended_at TEXT,
                model TEXT,
                cwd TEXT,
                event_count INTEGER DEFAULT 0,
                input_tokens INTEGER DEFAULT 0,
                output_tokens INTEGER DEFAULT 0,
                cache_read_tokens INTEGER DEFAULT 0,
                estimated_cost_usd REAL DEFAULT 0
            )
        """)
        conn.execute("""
            CREATE TABLE session_events (
                id TEXT PRIMARY KEY,
                session_id TEXT,
                sequence INTEGER,
                timestamp TEXT,
                event_type TEXT,
                tool_name TEXT,
                content TEXT,
                metadata_json TEXT
            )
        """)
        conn.execute(
            "INSERT INTO sessions VALUES ('agent-test-1', 'run-1', '2024-01-01', '2024-01-01', 'opus', '/tmp', 0, 0, 0, 0, 0)"
        )
        conn.commit()
        conn.close()

        mock_client = MagicMock()
        mock_client.schema.return_value.table.return_value.upsert.return_value.execute.return_value = MagicMock(
            data=[{"id": "test"}]
        )

        with patch("axiom_encode.supabase_sync.ENCODINGS_DB", db_path):
            result = sync_agent_sessions_to_supabase(
                session_id="agent-test-1", client=mock_client
            )
            assert result["synced"] == 1

    def test_sync_failure(self, tmp_path):
        db_path = tmp_path / "encodings.db"
        conn = sqlite3.connect(str(db_path))
        conn.execute("""
            CREATE TABLE sessions (
                id TEXT PRIMARY KEY,
                run_id TEXT,
                started_at TEXT,
                ended_at TEXT,
                model TEXT,
                cwd TEXT,
                event_count INTEGER DEFAULT 0,
                input_tokens INTEGER DEFAULT 0,
                output_tokens INTEGER DEFAULT 0,
                cache_read_tokens INTEGER DEFAULT 0,
                estimated_cost_usd REAL DEFAULT 0
            )
        """)
        conn.execute("""
            CREATE TABLE session_events (
                id TEXT PRIMARY KEY,
                session_id TEXT,
                sequence INTEGER,
                timestamp TEXT,
                event_type TEXT,
                tool_name TEXT,
                content TEXT,
                metadata_json TEXT
            )
        """)
        conn.execute(
            "INSERT INTO sessions VALUES ('agent-test-1', 'run-1', '2024-01-01', '2024-01-01', 'opus', '/tmp', 0, 0, 0, 0, 0)"
        )
        conn.commit()
        conn.close()

        mock_client = MagicMock()
        mock_client.schema.return_value.table.return_value.upsert.return_value.execute.side_effect = Exception(
            "Error"
        )

        with patch("axiom_encode.supabase_sync.ENCODINGS_DB", db_path):
            result = sync_agent_sessions_to_supabase(client=mock_client)
            assert result["failed"] == 1

    def test_sync_default_filters_to_axiom_encode_sessions(self, tmp_path):
        db_path = tmp_path / "encodings.db"
        conn = sqlite3.connect(str(db_path))
        conn.execute("""
            CREATE TABLE sessions (
                id TEXT PRIMARY KEY,
                run_id TEXT,
                started_at TEXT,
                ended_at TEXT,
                model TEXT,
                cwd TEXT,
                event_count INTEGER DEFAULT 0,
                input_tokens INTEGER DEFAULT 0,
                output_tokens INTEGER DEFAULT 0,
                cache_read_tokens INTEGER DEFAULT 0,
                estimated_cost_usd REAL DEFAULT 0,
                axiom_encode_version TEXT DEFAULT ''
            )
        """)
        conn.execute("""
            CREATE TABLE session_events (
                id TEXT PRIMARY KEY,
                session_id TEXT,
                sequence INTEGER,
                timestamp TEXT,
                event_type TEXT,
                tool_name TEXT,
                content TEXT,
                metadata_json TEXT
            )
        """)
        conn.execute(
            "INSERT INTO sessions VALUES ('general-1', '', '2024-01-01', '2024-01-01', 'opus', '/Users/maxghenis', 0, 0, 0, 0, 0, '')"
        )
        conn.execute(
            "INSERT INTO sessions VALUES ('axiom-1', 'run-1', '2024-01-02', '2024-01-02', 'opus', '/Users/maxghenis/TheAxiomFoundation/axiom-encode', 0, 0, 0, 0, 0, '0.4.2')"
        )
        conn.commit()
        conn.close()

        mock_client = MagicMock()
        mock_client.schema.return_value.table.return_value.upsert.return_value.execute.return_value = MagicMock(
            data=[{"id": "test"}]
        )

        with patch("axiom_encode.supabase_sync.ENCODINGS_DB", db_path):
            result = sync_agent_sessions_to_supabase(client=mock_client)

        assert result["total"] == 1
        session_payload = (
            mock_client.schema.return_value.table.return_value.upsert.call_args_list[
                0
            ].args[0]
        )
        assert session_payload["id"] == "axiom-1"
        assert session_payload["encoder_version"] == "0.4.2"

    def test_creates_client_if_not_provided(self, session_db, session_client):
        with patch(
            "axiom_encode.supabase_sync.get_supabase_client",
            return_value=session_client,
        ) as factory:
            result = sync_agent_sessions_to_supabase(db_path=session_db.db_path)
            assert result["total"] == 0
            factory.assert_not_called()
            session_db.start_session(run_id="one")
            result = sync_agent_sessions_to_supabase(db_path=session_db.db_path)
        factory.assert_called_once_with()
        assert result["synced"] == 1


# =========================================================================
# get_local_transcript_stats
# =========================================================================


class TestGetLocalTranscriptStats:
    def test_no_db(self):
        with patch(
            "axiom_encode.supabase_sync.TRANSCRIPT_DB", Path("/nonexistent/path")
        ):
            result = get_local_transcript_stats()
            assert result["exists"] is False

    def test_with_data(self, tmp_path):
        db_path = tmp_path / "transcripts.db"
        conn = sqlite3.connect(str(db_path))
        conn.execute("""
            CREATE TABLE agent_transcripts (
                id INTEGER PRIMARY KEY,
                session_id TEXT,
                tool_use_id TEXT,
                subagent_type TEXT,
                prompt TEXT,
                description TEXT,
                response_summary TEXT,
                transcript TEXT,
                message_count INTEGER,
                created_at TEXT,
                uploaded_at TEXT
            )
        """)
        conn.execute(
            "INSERT INTO agent_transcripts VALUES (1, 'sess-1', 'tu-1', 'encoder', 'p', 'd', 's', '[]', 5, '2024-01-01', NULL)"
        )
        conn.execute(
            "INSERT INTO agent_transcripts VALUES (2, 'sess-1', 'tu-2', 'reviewer', 'p', 'd', 's', '[]', 3, '2024-01-01', '2024-01-02')"
        )
        conn.commit()
        conn.close()

        with patch("axiom_encode.supabase_sync.TRANSCRIPT_DB", db_path):
            result = get_local_transcript_stats()
            assert result["exists"] is True
            assert result["total"] == 2
            assert result["unsynced"] == 1
            assert result["synced"] == 1
            assert "encoder" in result["by_type"]
            assert "reviewer" in result["by_type"]


# =========================================================================
# apply-manifest backfill
# =========================================================================


def _apply_manifest_payload(**overrides) -> dict:
    payload = {
        "schema_version": "axiom-encode/applied-rulespec/v5",
        "generated_at": "2026-05-26T23:53:33.747249+00:00",
        "tool": "axiom-encode encode --apply",
        "axiom_encode_version": "0.2.301",
        "axiom_encode_git": {
            "root": "/repo/axiom-encode",
            "commit": "a" * 40,
            "dirty_tracked": False,
            "version": "0.2.301",
            "version_commit": "b" * 40,
            "identity_source": "git",
        },
        "generation_prompt_sha256": None,
        "run_id": "5c8705fb",
        "citation": "26 USC 3127",
        "runner": "openai",
        "backend": "openai",
        "model": "gpt-5.5",
        "validation_waiver_set_sha256": "a" * 64,
        "generated_output_root": "/tmp/axiom-generated",
        "generated_output_file": None,
        "generated_output_sha256": None,
        "trace_file": None,
        "trace_sha256": None,
        "context_manifest_file": None,
        "context_manifest_sha256": None,
        "applied_files": [
            {"path": "statutes/26/3127.yaml", "sha256": "abc"},
            {"path": "statutes/26/3127.test.yaml", "sha256": "def"},
        ],
        "source_attestation": {},
        "validation_execution": {},
        "signature": {},
    }
    payload.update(overrides)
    return payload


class TestRunFromApplyManifest:
    def test_rejects_pre_v3_manifest(self):
        from axiom_encode.supabase_sync import run_from_apply_manifest

        with pytest.raises(ValueError, match="not canonical v3"):
            run_from_apply_manifest(
                Path("a.json"),
                _apply_manifest_payload(
                    schema_version="axiom-encode/applied-rulespec/v2"
                ),
            )

    def test_reconstructs_run_from_manifest(self):
        from axiom_encode.supabase_sync import run_from_apply_manifest

        run = run_from_apply_manifest(
            Path("repo/.axiom/encoding-manifests/statutes/26/3127.json"),
            _apply_manifest_payload(),
        )

        assert run.id == "5c8705fb"
        assert run.citation == "26 USC 3127"
        assert run.timestamp == datetime.fromisoformat(
            "2026-05-26T23:53:33.747249+00:00"
        )
        assert run.file_path == "statutes/26/3127.yaml"
        assert run.agent_type == "openai:encoder"
        assert run.agent_model == "gpt-5.5"
        assert run.axiom_encode_version == "0.2.301"
        assert run.session_id is None
        assert run.success is True

    def test_derives_deterministic_id_when_run_id_missing(self):
        from axiom_encode.supabase_sync import run_from_apply_manifest

        payload = _apply_manifest_payload(run_id=None)
        run_a = run_from_apply_manifest(Path("a.json"), dict(payload))
        run_b = run_from_apply_manifest(Path("a.json"), dict(payload))
        assert run_a.id == run_b.id
        assert len(run_a.id) == 8

    def test_rejects_manifest_without_citation(self):
        from axiom_encode.supabase_sync import run_from_apply_manifest

        with pytest.raises(ValueError, match="no citation"):
            run_from_apply_manifest(
                Path("a.json"), _apply_manifest_payload(citation="")
            )

    def test_rejects_manifest_without_generated_at(self):
        from axiom_encode.supabase_sync import run_from_apply_manifest

        with pytest.raises(ValueError, match="no generated_at"):
            run_from_apply_manifest(
                Path("a.json"), _apply_manifest_payload(generated_at=None)
            )


class TestSyncAppliedManifestRuns:
    def _write_repo(self, tmp_path: Path) -> Path:
        repo = tmp_path / "rulespec-us"
        waiver = repo / "known-validation-gaps.yaml"
        waiver.parent.mkdir(parents=True)
        waiver.write_text("validate_failures: {}\n")
        waiver_sha256 = hashlib.sha256(waiver.read_bytes()).hexdigest()
        toolchain = repo / ".axiom/toolchain.toml"
        toolchain.parent.mkdir(parents=True)
        toolchain.write_text(
            "[toolchain]\n"
            'axiom_corpus_release = "supabase-sync-test"\n'
            f'axiom_corpus_release_content_sha256 = "{"e" * 64}"\n'
            f'validation_waiver_set_sha256 = "{waiver_sha256}"\n'
        )
        manifest_dir = repo / ".axiom" / "encoding-manifests" / "us" / "statutes" / "26"
        manifest_dir.mkdir(parents=True)

        def write_manifest(
            section: str,
            *,
            run_id: str,
            citation: str,
            generated_at: str,
        ) -> None:
            corpus_path = f"us/statute/26/{section}"
            rule_rel = f"us/statutes/26/{section}.yaml"
            rule = repo / rule_rel
            rule.parent.mkdir(parents=True, exist_ok=True)
            source_sha256 = "a" * 64
            rule.write_text(
                "format: rulespec/v1\n"
                "module:\n"
                "  source_verification:\n"
                f"    corpus_citation_path: {corpus_path}\n"
                f"    source_sha256: {source_sha256}\n"
                "rules: []\n"
            )
            provision_file = "data/corpus/provisions/us/statute/test.jsonl"
            source_attestation = {
                "requested_corpus_citation_path": corpus_path,
                "resolved_corpus_citation_path": corpus_path,
                "corpus_source": "local",
                "corpus_release": "supabase-sync-test",
                "corpus_release_content_sha256": "e" * 64,
                "corpus_release_selector_sha256": "b" * 64,
                "provision_file": provision_file,
                "provision_file_sha256": "c" * 64,
                "row": {
                    "provision_file": provision_file,
                    "provision_file_sha256": "c" * 64,
                    "line_number": 1,
                    "record_id": f"test:{section}",
                    "citation_path": corpus_path,
                    "jurisdiction": "us",
                    "document_class": "statute",
                    "version": "test",
                    "source_path": f"sources/us/statute/{section}",
                    "source_as_of": "2026-01-01",
                    "expression_date": "2026-01-01",
                    "body_sha256": source_sha256,
                },
                "component_rows": [],
                "source_sha256": source_sha256,
                "resolved_text_sha256": source_sha256,
                "generation_input_sha256": "d" * 64,
                "rulespec_root": "rulespec-us/us",
                "source_as_of": "2026-01-01",
                "expression_date": "2026-01-01",
            }
            payload = _apply_manifest_payload(
                run_id=run_id,
                citation=citation,
                generated_at=generated_at,
                axiom_encode_version=__version__,
                axiom_encode_git={
                    "root": "/repo/axiom-encode",
                    "commit": "a" * 40,
                    "dirty_tracked": False,
                    "version": __version__,
                    "version_commit": "b" * 40,
                    "identity_source": "git",
                },
                validation_waiver_set_sha256=waiver_sha256,
                source_attestation=source_attestation,
                validation_execution={
                    "schema": "axiom-encode/apply-validation-execution/v1",
                    "axiom_encode": {
                        "repository": ("github.com/TheAxiomFoundation/axiom-encode"),
                        "commit": "a" * 40,
                        "version": __version__,
                        "identity_source": "git",
                    },
                    "axiom_rules_engine": {
                        "repository": (
                            "github.com/TheAxiomFoundation/axiom-rules-engine"
                        ),
                        "commit": "e" * 40,
                    },
                    "policy_pre_apply": {
                        "rulespec_root": "rulespec-us/us",
                        "pre_apply_content_sha256": "f" * 64,
                        "pre_apply_file_count": 1,
                        "toolchain_contract_sha256": "d" * 64,
                        "validation_waiver_set_sha256": waiver_sha256,
                    },
                    "rulespec_dependencies": [],
                },
                applied_files=[
                    {
                        "path": rule_rel,
                        "sha256": hashlib.sha256(rule.read_bytes()).hexdigest(),
                    }
                ],
            )
            from axiom_encode.cli import _sign_applied_encoding_manifest

            _sign_applied_encoding_manifest(payload, TEST_APPLY_SIGNING_BROKER)
            (manifest_dir / f"{section}.json").write_text(json.dumps(payload))

        write_manifest(
            "3127",
            run_id="5c8705fb",
            citation="26 USC 3127",
            generated_at="2026-05-26T23:53:33.747249+00:00",
        )
        write_manifest(
            "3111",
            run_id="aa11bb22",
            citation="26 USC 3111",
            generated_at="2026-06-01T10:00:00+00:00",
        )
        return repo

    def test_dry_run_counts_without_client(self, tmp_path, capsys):
        from axiom_encode.supabase_sync import sync_applied_manifest_runs

        repo = self._write_repo(tmp_path)
        stats = sync_applied_manifest_runs([repo], dry_run=True)

        assert stats == {
            "total": 2,
            "synced": 0,
            "failed": 0,
            "skipped": 0,
            "preserved": 0,
        }
        output = capsys.readouterr().out
        assert "5c8705fb" in output
        assert "aa11bb22" in output

    def test_scan_reuses_one_receipt_proof_cache(self, tmp_path, monkeypatch):
        import axiom_encode.cli as cli_module
        from axiom_encode.supabase_sync import sync_applied_manifest_runs

        repo = self._write_repo(tmp_path)
        original = cli_module._load_verified_applied_encoding_manifest_payload
        proof_calls = 0

        def counted_loader(*args, **kwargs):
            nonlocal proof_calls
            cache = kwargs["path_migration_receipt_proof_cache"]
            proof_key = (str(repo.resolve()), "shared-receipt")
            if proof_key not in cache:
                proof_calls += 1
                cache[proof_key] = ()
            return original(*args, **kwargs)

        monkeypatch.setattr(
            cli_module,
            "_load_verified_applied_encoding_manifest_payload",
            counted_loader,
        )

        stats = sync_applied_manifest_runs([repo], dry_run=True)

        assert stats["total"] == 2
        assert stats["failed"] == 0
        assert proof_calls == 1

    def test_syncs_manifest_runs_with_apply_manifest_source(self, tmp_path):
        from axiom_encode.supabase_sync import sync_applied_manifest_runs

        repo = self._write_repo(tmp_path)
        mock_client = MagicMock()
        table = mock_client.schema.return_value.table.return_value
        table.upsert.return_value.execute.return_value = MagicMock(data=[{"id": "x"}])
        table.select.return_value.neq.return_value.range.return_value.execute.return_value = MagicMock(
            data=[]
        )

        stats = sync_applied_manifest_runs([repo], client=mock_client)

        assert stats == {
            "total": 2,
            "synced": 2,
            "failed": 0,
            "skipped": 0,
            "preserved": 0,
        }
        upsert_calls = (
            mock_client.schema.return_value.table.return_value.upsert.call_args_list
        )
        payloads = [call.args[0] for call in upsert_calls]
        assert {payload["id"] for payload in payloads} == {"5c8705fb", "aa11bb22"}
        assert all(payload["data_source"] == "apply_manifest" for payload in payloads)
        assert all(payload["has_issues"] is False for payload in payloads)

    def test_fails_unreadable_manifest(self, tmp_path, capsys):
        from axiom_encode.supabase_sync import sync_applied_manifest_runs

        repo = self._write_repo(tmp_path)
        bad = repo / ".axiom" / "encoding-manifests" / "bad.json"
        bad.write_text("{not json")

        stats = sync_applied_manifest_runs([repo], dry_run=True)

        assert stats["total"] == 3
        assert stats["failed"] == 1
        assert stats["skipped"] == 0
        assert "Invalid apply manifest" in capsys.readouterr().out

    def test_preserves_rows_with_richer_data_sources(self, tmp_path):
        from axiom_encode.supabase_sync import sync_applied_manifest_runs

        repo = self._write_repo(tmp_path)
        mock_client = MagicMock()
        table = mock_client.schema.return_value.table.return_value
        table.upsert.return_value.execute.return_value = MagicMock(data=[{"id": "x"}])
        # 5c8705fb already exists as a reviewer_agent run - must not be touched.
        table.select.return_value.neq.return_value.range.return_value.execute.return_value = MagicMock(
            data=[{"id": "5c8705fb"}]
        )

        stats = sync_applied_manifest_runs([repo], client=mock_client)

        assert stats == {
            "total": 2,
            "synced": 1,
            "failed": 0,
            "skipped": 0,
            "preserved": 1,
        }
        upsert_ids = {call.args[0]["id"] for call in table.upsert.call_args_list}
        assert upsert_ids == {"aa11bb22"}

    def test_missing_manifest_dir_is_empty(self, tmp_path):
        from axiom_encode.supabase_sync import find_apply_manifests

        assert find_apply_manifests(tmp_path) == []

    def test_noncanonical_run_ids_get_unique_derived_ids(self):
        from axiom_encode.supabase_sync import run_from_apply_manifest

        run_a = run_from_apply_manifest(
            Path("repo/.axiom/encoding-manifests/regulations/14/a/1.json"),
            _apply_manifest_payload(run_id="shared-run"),
        )
        run_b = run_from_apply_manifest(
            Path("repo/.axiom/encoding-manifests/regulations/14/a/5.json"),
            _apply_manifest_payload(run_id="shared-run"),
        )

        assert run_a.id != "shared-run"
        assert run_a.id != run_b.id
        assert len(run_a.id) == 8
        # Same manifest re-synced later keeps the same id.
        run_a_again = run_from_apply_manifest(
            Path(
                "/other/host/checkout/.axiom/encoding-manifests/regulations/14/a/1.json"
            ),
            _apply_manifest_payload(run_id="shared-run"),
        )
        assert run_a_again.id == run_a.id


class TestSyncRunCostLedger:
    """Per-run token/cost fields in the encodings.encoding_runs payload."""

    def _make_run_with_ledger(self):
        from axiom_encode.harness.encoding_db import TokenUsage

        mock_run = MagicMock()
        mock_run.id = "cost-123"
        mock_run.timestamp = datetime.now()
        mock_run.citation = "26 USC 1"
        mock_run.file_path = "test.yaml"
        mock_run.source_text = "source text"
        mock_run.rulespec_content = ""
        mock_run.review_results = None
        mock_run.iterations = []
        mock_run.tokens = TokenUsage(
            input_tokens=76_000,
            output_tokens=3_700,
            cache_read_tokens=1_200,
            cache_creation_tokens=800,
            reasoning_output_tokens=400,
        )
        mock_run.estimated_cost_usd = 0.3322
        mock_run.actual_cost_usd = None
        mock_run.generation_attempt_count = 2
        return mock_run

    def test_payload_includes_token_ledger(self):
        mock_run = self._make_run_with_ledger()

        mock_client = MagicMock()
        mock_client.schema.return_value.table.return_value.upsert.return_value.execute.return_value = MagicMock(
            data=[{"id": "cost-123"}]
        )

        assert sync_run_to_supabase(mock_run, "ci_only", client=mock_client) is True
        payload = (
            mock_client.schema.return_value.table.return_value.upsert.call_args.args[0]
        )
        assert payload["input_tokens"] == 76_000
        assert payload["output_tokens"] == 3_700
        assert payload["cache_read_tokens"] == 1_200
        assert payload["cache_creation_tokens"] == 800
        assert payload["reasoning_output_tokens"] == 400
        assert payload["estimated_cost_usd"] == 0.3322
        # Unknown costs are omitted so they stay NULL remotely.
        assert "actual_cost_usd" not in payload
        assert payload["generation_attempt_count"] == 2

    def test_payload_carries_per_attempt_usage(self):
        """Each attempt ships the model and tokens it recorded, so an escalated
        run can be re-priced from the remote row alone."""
        from axiom_encode.harness.encoding_db import Iteration

        mock_run = self._make_run_with_ledger()
        mock_run.iterations = [
            Iteration(
                attempt=1,
                duration_ms=1000,
                success=False,
                model="terra",
                input_tokens=50_000,
                output_tokens=2_000,
                cache_read_tokens=1_200,
                cache_creation_tokens=800,
                reasoning_output_tokens=300,
                estimated_cost_usd=0.1234,
            ),
            Iteration(
                attempt=2,
                duration_ms=2000,
                success=True,
                model="sol",
                input_tokens=26_000,
                output_tokens=1_700,
                reasoning_output_tokens=100,
                estimated_cost_usd=0.2088,
            ),
            # An attempt that reported no usage must not publish zeros.
            Iteration(attempt=3, duration_ms=10, success=True),
        ]

        mock_client = MagicMock()
        mock_client.schema.return_value.table.return_value.upsert.return_value.execute.return_value = MagicMock(
            data=[{"id": "cost-123"}]
        )

        assert sync_run_to_supabase(mock_run, "ci_only", client=mock_client) is True
        payload = (
            mock_client.schema.return_value.table.return_value.upsert.call_args.args[0]
        )
        first, second, third = payload["iterations"]
        assert first["model"] == "terra"
        assert first["input_tokens"] == 50_000
        assert first["output_tokens"] == 2_000
        assert first["cache_read_tokens"] == 1_200
        assert first["cache_creation_tokens"] == 800
        assert first["reasoning_output_tokens"] == 300
        assert first["estimated_cost_usd"] == 0.1234
        assert second["model"] == "sol"
        assert second["input_tokens"] == 26_000
        assert "cache_read_tokens" not in second
        assert second["estimated_cost_usd"] == 0.2088
        assert third == {
            "attempt": 3,
            "duration_ms": 10,
            "success": True,
            "errors": [],
        }

    def test_payload_carries_each_try_wall_time_and_phases(self):
        """encodings.encoding_runs.iterations gets the try's timing verbatim;
        an untimed attempt keeps exactly the old keys."""
        from axiom_encode.harness.encoding_db import Iteration

        phases = [
            {
                "name": "model_call",
                "started_at": "2026-10-07T16:00:00.000Z",
                "finished_at": "2026-10-07T16:00:40.000Z",
                "duration_ms": 40_000,
            },
            {
                "name": "candidate_validation",
                "started_at": "2026-10-07T16:00:40.000Z",
                "finished_at": "2026-10-07T16:01:00.000Z",
                "duration_ms": 20_000,
                "breakdown_ms": {"ci_test_cases": 15_000, "other": 5_000},
            },
        ]
        mock_run = self._make_run_with_ledger()
        mock_run.iterations = [
            Iteration(
                attempt=1,
                duration_ms=40_000,
                success=True,
                model="terra",
                input_tokens=10,
                started_at="2026-10-07T16:00:00.000Z",
                finished_at="2026-10-07T16:01:00.000Z",
                wall_duration_ms=60_000,
                phases=phases,
            ),
            Iteration(attempt=2, duration_ms=10, success=True),
        ]

        mock_client = MagicMock()
        mock_client.schema.return_value.table.return_value.upsert.return_value.execute.return_value = MagicMock(
            data=[{"id": "cost-123"}]
        )

        assert sync_run_to_supabase(mock_run, "ci_only", client=mock_client) is True
        payload = (
            mock_client.schema.return_value.table.return_value.upsert.call_args.args[0]
        )
        timed, untimed = payload["iterations"]
        assert timed["duration_ms"] == 40_000
        assert timed["started_at"] == "2026-10-07T16:00:00.000Z"
        assert timed["finished_at"] == "2026-10-07T16:01:00.000Z"
        assert timed["wall_duration_ms"] == 60_000
        assert timed["phases"] == phases
        assert untimed == {
            "attempt": 2,
            "duration_ms": 10,
            "success": True,
            "errors": [],
        }

    def test_non_finite_attempt_cost_stays_absent(self):
        from axiom_encode.harness.encoding_db import Iteration

        mock_run = self._make_run_with_ledger()
        mock_run.iterations = [
            Iteration(
                attempt=1,
                duration_ms=1000,
                success=True,
                model="terra",
                input_tokens=10,
                estimated_cost_usd=float("nan"),
            )
        ]

        mock_client = MagicMock()
        mock_client.schema.return_value.table.return_value.upsert.return_value.execute.return_value = MagicMock(
            data=[{"id": "cost-123"}]
        )

        assert sync_run_to_supabase(mock_run, "ci_only", client=mock_client) is True
        payload = (
            mock_client.schema.return_value.table.return_value.upsert.call_args.args[0]
        )
        (only,) = payload["iterations"]
        assert only["model"] == "terra"
        assert only["input_tokens"] == 10
        assert "estimated_cost_usd" not in only

    def test_unmeasured_ledger_fields_stay_absent(self):
        """A manifest-style run with no telemetry must not publish zeros."""
        mock_run = self._make_run_with_ledger()
        from axiom_encode.harness.encoding_db import TokenUsage

        mock_run.tokens = TokenUsage()
        # A cost with no recorded usage was never measured, so it must not
        # publish as a real $0 either.
        mock_run.estimated_cost_usd = 0.0
        mock_run.actual_cost_usd = None
        mock_run.generation_attempt_count = 0

        mock_client = MagicMock()
        mock_client.schema.return_value.table.return_value.upsert.return_value.execute.return_value = MagicMock(
            data=[{"id": "cost-123"}]
        )

        assert sync_run_to_supabase(mock_run, "ci_only", client=mock_client) is True
        payload = (
            mock_client.schema.return_value.table.return_value.upsert.call_args.args[0]
        )
        assert "input_tokens" not in payload
        assert "estimated_cost_usd" not in payload
        assert "generation_attempt_count" not in payload

    def test_pre_encode_blocked_run_publishes_zero_attempts(self):
        """A gate-blocked run made no model call; its zero is measured."""
        mock_run = self._make_run_with_ledger()
        from axiom_encode.harness.encoding_db import TokenUsage

        mock_run.tokens = TokenUsage()
        mock_run.generation_attempt_count = 0
        mock_run.outcome = {"status": "pre_encode_blocked", "final_success": False}

        mock_client = MagicMock()
        mock_client.schema.return_value.table.return_value.upsert.return_value.execute.return_value = MagicMock(
            data=[{"id": "cost-123"}]
        )

        assert sync_run_to_supabase(mock_run, "ci_only", client=mock_client) is True
        payload = (
            mock_client.schema.return_value.table.return_value.upsert.call_args.args[0]
        )
        assert payload["generation_attempt_count"] == 0
        assert payload["outcome"]["status"] == "pre_encode_blocked"

    def test_non_finite_cost_stays_absent(self):
        """NaN/Infinity cannot be sent as JSON, so they stay NULL remotely."""
        mock_run = self._make_run_with_ledger()
        mock_run.actual_cost_usd = float("nan")
        mock_run.estimated_cost_usd = float("inf")

        mock_client = MagicMock()
        mock_client.schema.return_value.table.return_value.upsert.return_value.execute.return_value = MagicMock(
            data=[{"id": "cost-123"}]
        )

        assert sync_run_to_supabase(mock_run, "ci_only", client=mock_client) is True
        payload = (
            mock_client.schema.return_value.table.return_value.upsert.call_args.args[0]
        )
        assert payload["input_tokens"] == 76_000
        assert "actual_cost_usd" not in payload
        assert "estimated_cost_usd" not in payload

    def test_transient_error_does_not_strip_ledger(self):
        """Non-schema errors fail the sync instead of degrading the payload."""
        mock_run = self._make_run_with_ledger()

        mock_client = MagicMock()
        execute = mock_client.schema.return_value.table.return_value.upsert.return_value.execute
        execute.side_effect = Exception("Connection reset by peer")

        assert sync_run_to_supabase(mock_run, "ci_only", client=mock_client) is False
        upsert_calls = (
            mock_client.schema.return_value.table.return_value.upsert.call_args_list
        )
        assert len(upsert_calls) == 1

    def test_retries_without_cost_columns_when_remote_schema_rejects_them(self):
        mock_run = self._make_run_with_ledger()
        mock_run.outcome = {"final_success": True, "status": "apply_applied"}

        mock_client = MagicMock()
        execute = mock_client.schema.return_value.table.return_value.upsert.return_value.execute
        execute.side_effect = [
            Exception("Could not find the 'input_tokens' column"),
            MagicMock(data=[{"id": "cost-123"}]),
        ]

        assert sync_run_to_supabase(mock_run, "ci_only", client=mock_client) is True
        upsert_calls = (
            mock_client.schema.return_value.table.return_value.upsert.call_args_list
        )
        assert "input_tokens" in upsert_calls[0].args[0]
        assert "input_tokens" not in upsert_calls[1].args[0]
        assert "estimated_cost_usd" not in upsert_calls[1].args[0]
        # The outcome column is only stripped by the next fallback tier.
        assert "outcome" in upsert_calls[1].args[0]

    def test_retries_without_cost_columns_then_outcome(self):
        mock_run = self._make_run_with_ledger()
        mock_run.outcome = {"final_success": True, "status": "apply_applied"}

        mock_client = MagicMock()
        execute = mock_client.schema.return_value.table.return_value.upsert.return_value.execute
        execute.side_effect = [
            Exception("Could not find the 'input_tokens' column"),
            Exception("Could not find the 'outcome' column"),
            MagicMock(data=[{"id": "cost-123"}]),
        ]

        assert sync_run_to_supabase(mock_run, "ci_only", client=mock_client) is True
        upsert_calls = (
            mock_client.schema.return_value.table.return_value.upsert.call_args_list
        )
        # Drops accumulate: columns Supabase already rejected are never re-sent.
        assert len(upsert_calls) == 3
        assert "input_tokens" not in upsert_calls[1].args[0]
        assert "outcome" in upsert_calls[1].args[0]
        assert "input_tokens" not in upsert_calls[2].args[0]
        assert "outcome" not in upsert_calls[2].args[0]

    def test_missing_table_error_does_not_trigger_column_fallback(self):
        """PGRST205 (missing table) must fail once, not walk the ladder."""
        mock_run = self._make_run_with_ledger()

        class _ApiError(Exception):
            def __init__(self, message, code):
                super().__init__({"message": message, "code": code})
                self.message = message
                self.code = code

        mock_client = MagicMock()
        execute = mock_client.schema.return_value.table.return_value.upsert.return_value.execute
        execute.side_effect = _ApiError(
            "Could not find the table 'encodings.encoding_runs' in the schema cache",
            "PGRST205",
        )

        assert sync_run_to_supabase(mock_run, "ci_only", client=mock_client) is False
        upsert_calls = (
            mock_client.schema.return_value.table.return_value.upsert.call_args_list
        )
        assert len(upsert_calls) == 1

        from axiom_encode.supabase_sync import _is_missing_column_error

        assert _is_missing_column_error(_ApiError("x", "PGRST204")) is True
        assert _is_missing_column_error(_ApiError("x", "42703")) is True
        assert _is_missing_column_error(_ApiError("x", "42P01")) is False
        assert (
            _is_missing_column_error(
                Exception('relation "encodings.encoding_runs" does not exist')
            )
            is False
        )
        assert (
            _is_missing_column_error(
                Exception('column "input_tokens" of relation "x" does not exist')
            )
            is True
        )


class TestSyncRunGitHubIdentity:
    """Migration 008 GitHub Actions run columns in the encoding_runs payload."""

    GITHUB_RUN = {
        "github_run_id": "12345678901",
        "github_run_attempt": 2,
        "github_run_url": (
            "https://github.com/TheAxiomFoundation/axiom-encode"
            "/actions/runs/12345678901"
        ),
        # Live-run only; encoding_runs has no column for it.
        "github_workflow": "Targeted signed re-encode",
    }

    def _run(self):
        run = TestSyncRunCostLedger()._make_run_with_ledger()
        run.outcome = {"final_success": True, "status": "apply_applied"}
        return run

    def _client(self, *side_effect):
        client = MagicMock()
        execute = (
            client.schema.return_value.table.return_value.upsert.return_value.execute
        )
        if side_effect:
            execute.side_effect = list(side_effect)
        else:
            execute.return_value = MagicMock(data=[{"id": "cost-123"}])
        return client

    def _payloads(self, client):
        upsert = client.schema.return_value.table.return_value.upsert
        return [call.args[0] for call in upsert.call_args_list]

    def test_payload_includes_github_run_columns(self):
        client = self._client()
        assert (
            sync_run_to_supabase(
                self._run(), "ci_only", client=client, github_run=self.GITHUB_RUN
            )
            is True
        )
        (payload,) = self._payloads(client)
        assert payload["github_run_id"] == "12345678901"
        assert payload["github_run_attempt"] == 2
        assert payload["github_run_url"].endswith("/actions/runs/12345678901")
        assert "github_workflow" not in payload

    @pytest.mark.parametrize("github_run", [None, {}])
    def test_columns_stay_absent_outside_actions(self, github_run):
        client = self._client()
        assert (
            sync_run_to_supabase(
                self._run(), "ci_only", client=client, github_run=github_run
            )
            is True
        )
        (payload,) = self._payloads(client)
        assert not {"github_run_id", "github_run_attempt", "github_run_url"} & set(
            payload
        )

    def test_partial_identity_ships_only_known_fields(self):
        client = self._client()
        sync_run_to_supabase(
            self._run(),
            "ci_only",
            client=client,
            github_run={"github_run_id": "42"},
        )
        (payload,) = self._payloads(client)
        assert payload["github_run_id"] == "42"
        assert "github_run_attempt" not in payload
        assert "github_run_url" not in payload

    def test_retries_without_github_columns_before_migration_008(self):
        client = self._client(
            Exception("Could not find the 'github_run_id' column"),
            MagicMock(data=[{"id": "cost-123"}]),
        )
        assert (
            sync_run_to_supabase(
                self._run(), "ci_only", client=client, github_run=self.GITHUB_RUN
            )
            is True
        )
        first, second = self._payloads(client)
        assert first["github_run_id"] == "12345678901"
        assert "github_run_id" not in second
        assert "github_run_attempt" not in second
        assert "github_run_url" not in second
        # Earlier migrations' columns survive the first fallback tier.
        assert second["input_tokens"] == 76_000
        assert second["outcome"]["status"] == "apply_applied"

    def test_structured_missing_column_code_triggers_fallback(self):
        class _ApiError(Exception):
            def __init__(self, message, code):
                super().__init__({"message": message, "code": code})
                self.message = message
                self.code = code

        client = self._client(
            _ApiError("column github_run_url does not exist", "42703"),
            MagicMock(data=[{"id": "cost-123"}]),
        )
        assert (
            sync_run_to_supabase(
                self._run(), "ci_only", client=client, github_run=self.GITHUB_RUN
            )
            is True
        )
        assert "github_run_url" not in self._payloads(client)[1]

    def test_ladder_drops_accumulate_down_to_outcome(self):
        client = self._client(
            Exception("Could not find the 'github_run_id' column"),
            Exception("Could not find the 'input_tokens' column"),
            Exception("Could not find the 'outcome' column"),
            MagicMock(data=[{"id": "cost-123"}]),
        )
        assert (
            sync_run_to_supabase(
                self._run(), "ci_only", client=client, github_run=self.GITHUB_RUN
            )
            is True
        )
        payloads = self._payloads(client)
        assert len(payloads) == 4
        assert "github_run_id" not in payloads[1]
        assert "input_tokens" in payloads[1]
        assert "github_run_id" not in payloads[2]
        assert "input_tokens" not in payloads[2]
        assert "outcome" in payloads[2]
        assert "outcome" not in payloads[3]

    def test_without_github_fields_the_ladder_is_unchanged(self):
        client = self._client(
            Exception("Could not find the 'input_tokens' column"),
            MagicMock(data=[{"id": "cost-123"}]),
        )
        assert sync_run_to_supabase(self._run(), "ci_only", client=client) is True
        # The GitHub tier would resend an identical payload, so it is skipped.
        first, second = self._payloads(client)
        assert "input_tokens" in first
        assert "input_tokens" not in second
        assert "outcome" in second

    def test_transient_error_does_not_strip_github_columns(self):
        client = self._client(Exception("Connection reset by peer"))
        assert (
            sync_run_to_supabase(
                self._run(), "ci_only", client=client, github_run=self.GITHUB_RUN
            )
            is False
        )
        assert len(self._payloads(client)) == 1

    def test_sync_all_runs_never_stamps_the_syncing_job(self, monkeypatch, tmp_path):
        # A backfill running in Actions must not attribute older runs to its
        # own workflow run: only the encode invocation passes github_run.
        monkeypatch.setenv("GITHUB_ACTIONS", "true")
        monkeypatch.setenv("GITHUB_RUN_ID", "999")
        run = self._run()
        client = self._client()
        with patch("axiom_encode.harness.encoding_db.EncodingDB") as mock_db:
            mock_db.return_value.get_recent_runs.return_value = [run]
            stats = sync_all_runs(tmp_path / "encodings.db", "ci_only", client=client)
        assert stats["synced"] == 1
        (payload,) = self._payloads(client)
        assert "github_run_id" not in payload


class TestSyncSessionTokenColumns:
    """cache_creation/reasoning token columns in the sdk_sessions payload."""

    def _make_session_db(self, tmp_path):
        db_path = tmp_path / "encodings.db"
        conn = sqlite3.connect(str(db_path))
        conn.execute("""
            CREATE TABLE sessions (
                id TEXT PRIMARY KEY,
                run_id TEXT,
                started_at TEXT,
                ended_at TEXT,
                model TEXT,
                cwd TEXT,
                event_count INTEGER DEFAULT 0,
                input_tokens INTEGER DEFAULT 0,
                output_tokens INTEGER DEFAULT 0,
                cache_read_tokens INTEGER DEFAULT 0,
                cache_creation_tokens INTEGER DEFAULT 0,
                reasoning_output_tokens INTEGER DEFAULT 0,
                estimated_cost_usd REAL DEFAULT 0
            )
        """)
        conn.execute("""
            CREATE TABLE session_events (
                id TEXT PRIMARY KEY,
                session_id TEXT,
                sequence INTEGER,
                timestamp TEXT,
                event_type TEXT,
                tool_name TEXT,
                content TEXT,
                metadata_json TEXT
            )
        """)
        conn.execute(
            "INSERT INTO sessions VALUES "
            "('agent-test-1', 'run-1', '2024-01-01', '2024-01-01', 'opus', '/tmp', 0, "
            "100, 50, 10, 20, 5, 0.01)"
        )
        conn.commit()
        conn.close()
        return db_path

    def test_payload_includes_new_token_columns(self, tmp_path):
        db_path = self._make_session_db(tmp_path)

        mock_client = MagicMock()
        mock_client.schema.return_value.table.return_value.upsert.return_value.execute.return_value = MagicMock(
            data=[{"id": "agent-test-1"}]
        )

        with patch("axiom_encode.supabase_sync.ENCODINGS_DB", db_path):
            result = sync_agent_sessions_to_supabase(client=mock_client)
        assert result["synced"] == 1
        payload = (
            mock_client.schema.return_value.table.return_value.upsert.call_args.args[0]
        )
        assert payload["cache_creation_tokens"] == 20
        assert payload["reasoning_output_tokens"] == 5

    def test_retries_without_new_token_columns(self, tmp_path):
        db_path = self._make_session_db(tmp_path)

        mock_client = MagicMock()
        execute = mock_client.schema.return_value.table.return_value.upsert.return_value.execute
        execute.side_effect = [
            Exception("Could not find the 'cache_creation_tokens' column"),
            MagicMock(data=[{"id": "agent-test-1"}]),
        ]

        with patch("axiom_encode.supabase_sync.ENCODINGS_DB", db_path):
            result = sync_agent_sessions_to_supabase(client=mock_client)
        assert result["synced"] == 1
        assert result["failed"] == 0
        upsert_calls = (
            mock_client.schema.return_value.table.return_value.upsert.call_args_list
        )
        assert all(call.args[0]["cwd"] is None for call in upsert_calls)
        assert "cache_creation_tokens" in upsert_calls[0].args[0]
        assert "cache_creation_tokens" not in upsert_calls[1].args[0]
        assert "reasoning_output_tokens" not in upsert_calls[1].args[0]

    def test_transient_session_error_counts_as_failed(self, tmp_path):
        """Non-schema errors must not silently degrade the session payload."""
        db_path = self._make_session_db(tmp_path)

        mock_client = MagicMock()
        execute = mock_client.schema.return_value.table.return_value.upsert.return_value.execute
        execute.side_effect = Exception("Connection reset by peer")

        with patch("axiom_encode.supabase_sync.ENCODINGS_DB", db_path):
            result = sync_agent_sessions_to_supabase(client=mock_client)
        assert result["synced"] == 0
        assert result["failed"] == 1
        upsert_calls = (
            mock_client.schema.return_value.table.return_value.upsert.call_args_list
        )
        assert len(upsert_calls) == 1

    def test_legacy_session_without_usage_stays_unmeasured(self, tmp_path):
        """A pre-ledger row (cost defaulted to 0, no tokens) must sync as NULL."""
        db_path = self._make_session_db(tmp_path)
        conn = sqlite3.connect(str(db_path))
        conn.execute(
            "INSERT INTO sessions VALUES "
            "('agent-legacy', 'run-1', '2024-01-01', '2024-01-01', 'opus', '/tmp', 0, "
            "0, 0, 0, 0, 0, 0)"
        )
        conn.commit()
        conn.close()

        mock_client = MagicMock()
        mock_client.schema.return_value.table.return_value.upsert.return_value.execute.return_value = MagicMock(
            data=[{"id": "agent-legacy"}]
        )

        with patch("axiom_encode.supabase_sync.ENCODINGS_DB", db_path):
            result = sync_agent_sessions_to_supabase(
                client=mock_client, session_id="agent-legacy"
            )
        assert result["synced"] == 1
        payload = (
            mock_client.schema.return_value.table.return_value.upsert.call_args.args[0]
        )
        assert payload["estimated_cost_usd"] is None
        assert "cache_creation_tokens" not in payload
        assert "reasoning_output_tokens" not in payload

    def test_rejected_token_columns_are_stripped_for_later_sessions(self, tmp_path):
        db_path = self._make_session_db(tmp_path)
        conn = sqlite3.connect(str(db_path))
        conn.execute(
            "INSERT INTO sessions VALUES "
            "('agent-test-2', 'run-1', '2024-01-02', '2024-01-02', 'opus', '/tmp', 0, "
            "10, 5, 1, 2, 0, 0.001)"
        )
        conn.commit()
        conn.close()

        mock_client = MagicMock()
        execute = mock_client.schema.return_value.table.return_value.upsert.return_value.execute
        execute.side_effect = [
            Exception("Could not find the 'cache_creation_tokens' column"),
            MagicMock(data=[{"id": "agent-test-1"}]),
            MagicMock(data=[{"id": "agent-test-2"}]),
        ]

        with patch("axiom_encode.supabase_sync.ENCODINGS_DB", db_path):
            result = sync_agent_sessions_to_supabase(client=mock_client)
        assert result["synced"] == 2
        assert result["failed"] == 0
        upsert_calls = (
            mock_client.schema.return_value.table.return_value.upsert.call_args_list
        )
        # One probe for the whole sync, then the columns are pre-stripped.
        assert len(upsert_calls) == 3
        assert "cache_creation_tokens" not in upsert_calls[2].args[0]
        assert upsert_calls[2].args[0]["input_tokens"] == 10
