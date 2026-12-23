"""Tests for the local batch run telemetry sync.

Every run folder is built in ``tmp_path`` and the Supabase client is a fake:
no test opens a network connection.
"""

import hashlib
import json
import re
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

from axiom_encode import local_run_sync
from axiom_encode.harness.encoding_db import (
    EncodingDB,
    EncodingRun,
    Iteration,
    IterationError,
    TokenUsage,
)
from axiom_encode.harness.evals import summarize_validation_failures
from axiom_encode.local_run_sync import (
    EMAIL_PLACEHOLDER,
    PATH_PLACEHOLDER,
    RunFolderError,
    local_row_id,
    main,
    plan_sync,
    privacy_violations,
    scrub,
    write_rows,
)
from axiom_encode.supabase_sync import VALID_DATA_SOURCES

SYNCED_AT = datetime(2026, 11, 30, 12, 0, 0, tzinfo=timezone.utc)
CITATION = "us-il/manual/dhs/csmm/16981/block-2"
TARGET_PATH = "us-il/policies/dhs/csmm/16981/block-2.yaml"
RUN_NAME = "q31-il-b06-r2402"
SHA = "89571cc2a938707fd60a5489b951135345697296"


def encoder_run(
    run_id: str = "745d8f2a",
    *,
    citation: str = CITATION,
    message: str = "Generated RuleSpec failed CI validation",
    file_path: str = "/Users/somebody/batch/generated/codex-gpt/policies/block-2.yaml",
    loop_finished_at: str | None = "2026-11-30T01:48:35.591Z",
) -> EncodingRun:
    outcome = {"final_success": False, "status": "standalone_failed"}
    if loop_finished_at:
        outcome["encode_loop_timing"] = {"finished_at": loop_finished_at}
    return EncodingRun(
        id=run_id,
        # Wall-clock time without a zone, as the encoder database stores it.
        timestamp=datetime(2026, 11, 29, 20, 48, 35),
        citation=citation,
        file_path=file_path,
        source_text="Deny a case, unless spenddown is met.",
        iterations=[
            Iteration(
                attempt=1,
                duration_ms=33012,
                success=False,
                model="gpt-6.1-sol",
                input_tokens=47332,
                output_tokens=1426,
                errors=[
                    IterationError(
                        error_type="validation",
                        message=message,
                        issue_document={
                            "schema": "axiom-encode/validation-issue/v2",
                            "issues": [
                                {
                                    "gate": "ci",
                                    "check": "complete-source-unit:tests/boundary-unexercised",
                                    "message": message,
                                }
                            ],
                        },
                    )
                ],
            )
        ],
        total_duration_ms=33012,
        rulespec_content="format: rulespec/v1\nrules: []\n",
        agent_type="codex:encoder",
        agent_model="gpt-6.1-sol",
        axiom_encode_version="0.2.2402",
        outcome=outcome,
        tokens=TokenUsage(input_tokens=47332, output_tokens=1426),
        generation_attempt_count=1,
        session_id=f"encode-{run_id}",
    )


def attempt_row(run_id: str | None = "745d8f2a", **overrides) -> dict:
    row = {
        "schema": "axiom-encode-bulk/attempt/v1",
        "citation": CITATION,
        "run_id": run_id,
        "attempt": 1,
        "worker": 1,
        "outcome": "refused",
        "status": "standalone_failed",
        "ended_utc": "2026-11-30T01:48:40+00:00",
        "target_path": TARGET_PATH,
        "engine_ref": SHA,
        "run_name": RUN_NAME,
        # Absolute paths the runner records; the sync must not use or send them.
        "worker_db": "/Users/somebody/batch/workers/w1/encodings.db",
        "attempt_dir": "/Users/somebody/batch/workers/w1/units/u/attempt-1",
    }
    row.update(overrides)
    return row


def make_run_folder(
    root: Path,
    attempts: list[dict],
    runs: list[EncodingRun],
    *,
    name: str = RUN_NAME,
    status: str | None = "complete",
    serial: bool = False,
) -> Path:
    run_dir = root / name
    db_dir = run_dir if serial else run_dir / "workers" / "w1"
    db_dir.mkdir(parents=True)
    database = EncodingDB(db_dir / "encodings.db")
    for run in runs:
        database.log_run(run)
    (run_dir / "results.jsonl").write_text(
        "".join(json.dumps(attempt) + "\n" for attempt in attempts)
    )
    if status is not None:
        (run_dir / "summary.json").write_text(
            json.dumps({"run_state": {"status": status, "reason": None}})
        )
    return run_dir


def folder_digest(run_dir: Path) -> dict[str, str]:
    return {
        path.relative_to(run_dir).as_posix(): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in sorted(run_dir.rglob("*"))
        if path.is_file()
    }


def plan(run_dir: Path, **kwargs):
    kwargs.setdefault("sensitive_tokens", ())
    return plan_sync([run_dir], synced_at=SYNCED_AT, **kwargs)


class FakeClient:
    """Records every upsert; shaped like the Supabase client chain."""

    def __init__(self, fail_ids: frozenset[str] = frozenset()):
        self.upserts: list[tuple[str, str, dict]] = []
        self._fail_ids = fail_ids

    def schema(self, schema):
        client = self

        class Table:
            def table(self, table):
                class Upsert:
                    def upsert(self, data):
                        class Execute:
                            def execute(self):
                                if data["id"] in client._fail_ids:
                                    raise RuntimeError("permission denied")
                                client.upserts.append((schema, table, data))

                                class Result:
                                    pass

                                result = Result()
                                result.data = [data]
                                return result

                        return Execute()

                return Upsert()

        return Table()


class TestRowShape:
    def test_one_row_per_attempt_with_local_label(self, tmp_path):
        run_dir = make_run_folder(tmp_path, [attempt_row()], [encoder_run()])

        result = plan(run_dir)

        assert result.skipped == {}
        assert len(result.rows) == 1
        row = result.rows[0]
        assert row["data_source"] == "local_batch"
        assert "local_batch" in VALID_DATA_SOURCES
        assert row["citation"] == CITATION
        assert row["agent_type"] == "codex:encoder"
        assert row["encoder_version"] == "0.2.2402"
        assert row["has_issues"] is True
        assert row["iterations"][0]["errors"][0]["issue_document"]["issues"][0][
            "check"
        ] == ("complete-source-unit:tests/boundary-unexercised")
        assert row["input_tokens"] == 47332

    def test_row_id_is_stable_and_outside_the_hosted_id_space(self, tmp_path):
        run_dir = make_run_folder(tmp_path, [attempt_row()], [encoder_run()])

        row_id = plan(run_dir).rows[0]["id"]

        assert row_id == local_row_id(RUN_NAME, CITATION, "745d8f2a")
        assert row_id.startswith("local-745d8f2a-")
        assert not re.fullmatch(r"[0-9a-f]{8}", row_id)
        # The same encoder id in another batch is another row.
        assert row_id != local_row_id("q32-il-b07-r2402", CITATION, "745d8f2a")

    def test_timestamp_is_the_loop_end_in_utc_not_the_naive_local_time(self, tmp_path):
        run_dir = make_run_folder(tmp_path, [attempt_row()], [encoder_run()])

        assert plan(run_dir).rows[0]["timestamp"] == "2026-11-30T01:48:35.591000+00:00"

    def test_timestamp_falls_back_to_the_runner_end_time(self, tmp_path):
        run_dir = make_run_folder(
            tmp_path, [attempt_row()], [encoder_run(loop_finished_at=None)]
        )

        assert plan(run_dir).rows[0]["timestamp"] == "2026-11-30T01:48:40+00:00"

    def test_attempt_without_a_zoned_time_is_skipped(self, tmp_path):
        run_dir = make_run_folder(
            tmp_path,
            [attempt_row(ended_utc="2026-11-29 20:48:40")],
            [encoder_run(loop_finished_at=None)],
        )

        result = plan(run_dir)

        assert result.rows == []
        assert result.skipped == {"attempt_without_utc_time": 1}

    def test_candidate_session_and_source_text_stay_local(self, tmp_path):
        run_dir = make_run_folder(tmp_path, [attempt_row()], [encoder_run()])

        row = plan(run_dir).rows[0]

        assert "rulespec_content" not in row
        assert "session_id" not in row
        assert "source_text" not in row
        assert "Deny a case" not in json.dumps(row)

    def test_file_path_is_portable_and_never_a_repository_path(self, tmp_path):
        run_dir = make_run_folder(tmp_path, [attempt_row()], [encoder_run()])

        file_path = plan(run_dir).rows[0]["file_path"]

        assert file_path == f"local-batch/generated/target/gpt-6.1-sol/{TARGET_PATH}"
        assert file_path != TARGET_PATH
        # The ops collector reads the module path after /generated/<lane>/<model>/.
        assert re.search(r"/generated/[^/]+/[^/]+/(.+\.ya?ml)$", file_path).group(
            1
        ) == (TARGET_PATH)

    @pytest.mark.parametrize(
        "target_path",
        [
            None,
            "/Users/somebody/x.yaml",
            "../x.yaml",
            "us/../b.yaml",
            "us/a b.yaml",
            "us/a.txt",
            "Users/somebody/x.yaml",
            "home/somebody/x.yaml",
            "x.yaml",
        ],
    )
    def test_unusable_target_path_gives_no_file_path(self, tmp_path, target_path):
        run_dir = make_run_folder(
            tmp_path, [attempt_row(target_path=target_path)], [encoder_run()]
        )

        assert plan(run_dir).rows[0]["file_path"] is None

    def test_origin_record_names_the_batch_and_attempt(self, tmp_path):
        run_dir = make_run_folder(
            tmp_path,
            [attempt_row(attempt=2, worker=1, engine_ref=SHA, corpus_ref="not a sha")],
            [encoder_run()],
        )

        origin = plan(run_dir).rows[0]["outcome"]["local_batch"]

        assert origin == {
            "schema": "axiom-encode/local-batch-origin/v1",
            "run_name": RUN_NAME,
            "encoder_run_id": "745d8f2a",
            "attempt": 2,
            "worker": 1,
            "runner_outcome": "refused",
            "engine_ref": SHA,
        }

    def test_encoder_outcome_is_kept_next_to_the_origin(self, tmp_path):
        run_dir = make_run_folder(tmp_path, [attempt_row()], [encoder_run()])

        outcome = plan(run_dir).rows[0]["outcome"]

        assert outcome["status"] == "standalone_failed"
        assert outcome["final_success"] is False

    def test_serial_layout_reads_the_database_in_the_run_folder(self, tmp_path):
        run_dir = make_run_folder(
            tmp_path, [attempt_row(worker=None)], [encoder_run()], serial=True
        )

        assert len(plan(run_dir).rows) == 1

    def test_folder_name_that_is_not_a_plain_token_is_hashed(self, tmp_path):
        run_dir = make_run_folder(
            tmp_path, [attempt_row()], [encoder_run()], name="my run (copy)"
        )

        origin = plan(run_dir).rows[0]["outcome"]["local_batch"]

        assert re.fullmatch(r"run-[0-9a-f]{8}", origin["run_name"])


class TestReadOnlyAndIdempotent:
    def test_planning_changes_nothing_in_the_run_folder(self, tmp_path):
        run_dir = make_run_folder(tmp_path, [attempt_row()], [encoder_run()])
        before = folder_digest(run_dir)

        plan(run_dir)
        plan(run_dir)

        assert folder_digest(run_dir) == before

    def test_a_missing_database_is_not_created(self, tmp_path):
        run_dir = make_run_folder(tmp_path, [attempt_row(worker=2)], [encoder_run()])

        result = plan(run_dir)

        assert result.skipped == {"encoder_record_not_found": 1}
        assert not (run_dir / "workers" / "w2").exists()

    def test_second_plan_builds_the_same_rows(self, tmp_path):
        run_dir = make_run_folder(tmp_path, [attempt_row()], [encoder_run()])

        assert plan(run_dir).rows == plan(run_dir).rows

    def test_second_write_upserts_the_same_ids(self, tmp_path):
        run_dir = make_run_folder(
            tmp_path,
            [attempt_row(), attempt_row("0badc0de", attempt=2)],
            [encoder_run(), encoder_run("0badc0de")],
        )
        client = FakeClient()

        first = write_rows(plan(run_dir), client)
        second = write_rows(plan(run_dir), client)

        assert first == second == {"written": 2, "failed": 0}
        ids = [data["id"] for _, _, data in client.upserts]
        assert ids[:2] == ids[2:]
        assert len(set(ids)) == 2
        assert {(schema, table) for schema, table, _ in client.upserts} == {
            ("encodings", "encoding_runs")
        }

    def test_row_ids_do_not_depend_on_how_the_folder_is_spelled(
        self, tmp_path, monkeypatch
    ):
        run_dir = make_run_folder(tmp_path, [attempt_row()], [encoder_run()])
        absolute = plan(run_dir).rows[0]["id"]

        monkeypatch.chdir(run_dir)
        dotted = plan(Path(".")).rows[0]
        monkeypatch.chdir(tmp_path)
        relative = plan(Path(RUN_NAME) / "workers" / "..").rows[0]

        assert dotted["id"] == relative["id"] == absolute
        assert dotted["outcome"]["local_batch"]["run_name"] == RUN_NAME

    def test_two_folders_with_one_name_are_refused(self, tmp_path):
        first = make_run_folder(tmp_path / "a", [attempt_row()], [encoder_run()])
        second = make_run_folder(tmp_path / "b", [attempt_row()], [encoder_run()])

        with pytest.raises(RunFolderError, match="share the name"):
            plan_sync([first, second], synced_at=SYNCED_AT, sensitive_tokens=())

    def test_same_folder_given_twice_is_read_once(self, tmp_path):
        run_dir = make_run_folder(tmp_path, [attempt_row()], [encoder_run()])

        result = plan_sync([run_dir, run_dir], synced_at=SYNCED_AT, sensitive_tokens=())

        assert len(result.rows) == 1
        assert result.skipped == {"duplicate_run_folder": 1}

    def test_repeated_attempt_line_gives_one_row(self, tmp_path):
        run_dir = make_run_folder(
            tmp_path, [attempt_row(), attempt_row()], [encoder_run()]
        )

        result = plan(run_dir)

        assert len(result.rows) == 1
        assert result.skipped == {"duplicate_attempt": 1}


class TestSkips:
    def test_running_folder_is_skipped_whole(self, tmp_path):
        run_dir = make_run_folder(
            tmp_path, [attempt_row()], [encoder_run()], status="running"
        )

        result = plan(run_dir)

        assert result.rows == []
        assert result.skipped == {"run_not_finished": 1}

    def test_folder_without_summary_is_skipped_whole(self, tmp_path):
        run_dir = make_run_folder(
            tmp_path, [attempt_row()], [encoder_run()], status=None
        )

        result = plan(run_dir)

        assert result.rows == []
        assert result.skipped == {"run_without_summary": 1}

    def test_stopped_folder_is_synced(self, tmp_path):
        run_dir = make_run_folder(
            tmp_path, [attempt_row()], [encoder_run()], status="stopped"
        )

        assert len(plan(run_dir).rows) == 1

    def test_attempt_that_never_reached_the_encoder_has_no_row(self, tmp_path):
        run_dir = make_run_folder(
            tmp_path,
            [attempt_row(), attempt_row(None, outcome="infra_error")],
            [encoder_run()],
        )

        result = plan(run_dir)

        assert len(result.rows) == 1
        assert result.skipped == {"attempt_without_encoder_record": 1}
        assert result.summary()["attempts_by_run"] == {RUN_NAME: 2}
        assert result.summary()["rows_by_run"] == {RUN_NAME: 1}

    @pytest.mark.parametrize("run_id", ["745D8F2A", "745d8f2", "x' OR 1=1 --", 7])
    def test_malformed_run_id_is_skipped(self, tmp_path, run_id):
        run_dir = make_run_folder(tmp_path, [attempt_row(run_id)], [encoder_run()])

        assert plan(run_dir).skipped == {"attempt_with_malformed_run_id": 1}

    def test_record_of_another_citation_is_skipped(self, tmp_path):
        run_dir = make_run_folder(
            tmp_path, [attempt_row(citation="us-il/manual/other")], [encoder_run()]
        )

        assert plan(run_dir).skipped == {"citation_mismatch": 1}

    @pytest.mark.parametrize("status", ["in_progress", "Running", "starting"])
    def test_other_in_flight_states_are_skipped(self, tmp_path, status):
        run_dir = make_run_folder(
            tmp_path, [attempt_row()], [encoder_run()], status=status
        )

        assert plan(run_dir).skipped == {"run_not_finished": 1}

    @pytest.mark.parametrize(
        ("column", "value"),
        [
            ("iterations_json", "{bad"),
            ("iterations_json", '{"a": 1}'),
            ("timestamp", "garbage"),
            ("timestamp", None),
            ("complexity_json", "null"),
            ("input_tokens", "abc"),
        ],
    )
    def test_unreadable_encoder_record_is_skipped_and_the_rest_is_kept(
        self, tmp_path, column, value
    ):
        run_dir = make_run_folder(
            tmp_path,
            [attempt_row(), attempt_row("0badc0de", attempt=2)],
            [encoder_run(), encoder_run("0badc0de")],
        )
        database = run_dir / "workers" / "w1" / "encodings.db"
        connection = sqlite3.connect(database)
        connection.execute(
            f"UPDATE encoding_runs SET {column} = ? WHERE id = ?", (value, "745d8f2a")
        )
        connection.commit()
        connection.close()

        result = plan(run_dir)

        assert [
            row["outcome"]["local_batch"]["encoder_run_id"] for row in result.rows
        ] == ["0badc0de"]
        assert result.skipped == {"encoder_record_unreadable": 1}

    @pytest.mark.parametrize("suffix", ["-wal", "-journal"])
    def test_database_with_a_pending_journal_is_not_read(self, tmp_path, suffix):
        run_dir = make_run_folder(tmp_path, [attempt_row()], [encoder_run()])
        (run_dir / "workers" / "w1" / f"encodings.db{suffix}").write_bytes(b"pending")

        result = plan(run_dir)

        assert result.rows == []
        assert result.skipped == {"encoder_db_has_journal": 1}

    def test_missing_folder_is_an_error_without_the_path(self, tmp_path):
        with pytest.raises(RunFolderError) as error:
            plan(tmp_path / "absent")

        assert str(tmp_path) not in str(error.value)

    def test_results_file_that_is_not_text_is_an_error(self, tmp_path):
        run_dir = make_run_folder(tmp_path, [attempt_row()], [encoder_run()])
        (run_dir / "results.jsonl").write_bytes(b"\xff\xfe{}\n")

        with pytest.raises(RunFolderError, match="not UTF-8"):
            plan(run_dir)

    def test_malformed_results_line_is_an_error(self, tmp_path):
        run_dir = make_run_folder(tmp_path, [attempt_row()], [encoder_run()])
        (run_dir / "results.jsonl").write_text("{not json\n")

        with pytest.raises(RunFolderError, match="line 1 is not JSON"):
            plan(run_dir)

    def test_missing_results_file_is_an_error_without_the_path(self, tmp_path):
        run_dir = make_run_folder(tmp_path, [attempt_row()], [encoder_run()])
        (run_dir / "results.jsonl").unlink()

        with pytest.raises(RunFolderError) as error:
            plan(run_dir)

        assert str(tmp_path) not in str(error.value)


class TestPrivacy:
    def test_local_paths_and_emails_in_messages_are_replaced(self, tmp_path):
        message = (
            "wrote /Users/somebody/batch/out.yaml and /private/var/folders/t5/x/T/a.json;"
            " ask someone@example.org"
        )
        run_dir = make_run_folder(
            tmp_path, [attempt_row()], [encoder_run(message=message)]
        )

        result = plan(run_dir)

        text = json.dumps(result.rows[0])
        assert "somebody" not in text
        assert "/private/var" not in text
        assert "example.org" not in text
        assert PATH_PLACEHOLDER in text and EMAIL_PLACEHOLDER in text
        assert result.scrubbed["local_path"] >= 1
        assert result.scrubbed["email"] >= 1
        assert result.withheld == []

    def test_encoder_file_path_is_never_sent(self, tmp_path):
        run_dir = make_run_folder(tmp_path, [attempt_row()], [encoder_run()])

        text = json.dumps(plan(run_dir).rows)

        assert "/Users/" not in text
        assert "somebody" not in text
        assert str(tmp_path) not in text

    @pytest.mark.parametrize(
        "text",
        [
            "/Users/a/b",
            "~/axiom/runs/x",
            "see /opt/tool/bin/x",
            "(/home/runner/work/a)",
            "/private/tmp/x",
            "C:\\Users\\a\\b",
            "path=/var/folders/t5/abc/T/x",
            "file:///Users/a/b",
            "C:/Users/a/b",
            "\\Users\\a\\b",
            "\\\\server\\share\\a",
            "/USERS/a/b",
            "$HOME/work/a",
            "${HOME}/a",
            "~other/work/a",
            "/nix/store/abc",
            "/workspace/a/b",
            "/somewhere/else/entirely.txt",
        ],
    )
    def test_scrub_replaces_machine_paths(self, text):
        assert PATH_PLACEHOLDER in scrub(text, local_run_sync.Counter())

    @pytest.mark.parametrize(
        "text",
        [
            "us-il/manual/dhs/csmm/16981/block-2",
            "ci:complete-source-unit:tests/boundary-unexercised",
            "income and/or resources; 7 CFR 273.9(a)/(b)",
            "local-batch/generated/target/gpt-6.1-sol/us-il/policies/a.yaml",
            "offsets 93:95 in source.txt",
        ],
    )
    def test_scrub_keeps_citations_and_check_ids(self, text):
        assert scrub(text, local_run_sync.Counter()) == text

    def test_scrub_takes_a_home_path_with_spaces_whole(self):
        cleaned = scrub(
            "cwd=/Users/Some Body/My Files/x.yaml", local_run_sync.Counter()
        )

        assert cleaned == f"cwd={PATH_PLACEHOLDER}"

    @pytest.mark.parametrize(
        "text", ["a.b@example.org", "user%40example.com", "x@localhost"]
    )
    def test_scrub_replaces_addresses(self, text):
        assert scrub(text, local_run_sync.Counter()) == EMAIL_PLACEHOLDER

    @pytest.mark.parametrize(
        "text",
        [
            "https://example.gov/a/b/c/d.pdf",
            "26 USC 21@2024.01",
            "pkg@1.2.3",
            "rate ~/month",
            "w/o and 24/7",
            "`us/statute/7/2014/e/6` and (us/regulation/7/273/9)",
        ],
    )
    def test_scrub_keeps_urls_versions_and_fractions(self, text):
        assert scrub(text, local_run_sync.Counter()) == text

    def test_final_check_refuses_a_home_root_the_scrub_did_not_match(self):
        assert privacy_violations({"note": "x=\\home\\z"}, ()) == ["local_path"]

    @pytest.mark.parametrize(
        "text",
        [
            "us-ca/manual/cdss/home/care",
            "local-batch/generated/target/m/us-ca/policies/home/care.yaml",
            "https://example.com/home/page and more text",
            "the $homestead exemption",
            "Option A:/B then more",
            "profile:/x",
        ],
    )
    def test_home_segment_inside_a_relative_path_is_kept(self, text):
        assert scrub(text, local_run_sync.Counter()) == text
        assert privacy_violations({"note": text}, ()) == []

    @pytest.mark.parametrize(
        "text",
        [
            "Basic Responsibilities of the agency",
            "basic nondiscrimination requirements",
            "api_key_present: true",
            'regex \\d+ and a quoted "word"',
        ],
    )
    def test_prose_is_not_auth_material(self, text):
        assert privacy_violations({"note": text}, ()) == []

    @pytest.mark.parametrize(
        "text", ["a" * 50000, "a.b%" * 12500, "password" * 6000, "/a" * 20000]
    )
    def test_patterns_stay_fast_on_long_tokens(self, text):
        started = time.monotonic()
        scrub(text, local_run_sync.Counter())
        privacy_violations({"note": text}, ())

        assert time.monotonic() - started < 2.0

    def test_scrub_walks_keys_and_nested_values(self):
        counts = local_run_sync.Counter()

        cleaned = scrub({"/Users/a/b": [{"k": "x /tmp/y"}]}, counts)

        assert cleaned == {PATH_PLACEHOLDER: [{"k": f"x {PATH_PLACEHOLDER}"}]}
        assert counts["local_path"] == 2

    def test_text_naming_the_machine_user_is_held_back(self, tmp_path):
        run_dir = make_run_folder(
            tmp_path,
            [attempt_row()],
            [encoder_run(message="candidate written by Somebody-Local")],
        )

        result = plan(run_dir, sensitive_tokens=("somebody-local",))

        assert len(result.rows) == 1
        assert result.skipped == {}
        assert result.withheld == [
            {
                "id": local_row_id(RUN_NAME, CITATION, "745d8f2a"),
                "fields": [
                    {"field": field, "kinds": ["machine_identity"]}
                    for field in (
                        "iterations[0].errors[0].message",
                        "iterations[0].errors[0].issue_document.issues[0].message",
                        "note",
                    )
                ],
            }
        ]
        # The row says the same, and neither holds the matched text.
        notice = result.rows[0]["outcome"]["withheld_text"]
        assert notice["fields"] == result.withheld[0]["fields"]
        assert "omebody" not in json.dumps([result.summary(), result.rows])

    def test_class_made_from_a_private_message_is_not_sent(self, tmp_path):
        message = "login failed, pass" + "word: hunterwombat"
        run = encoder_run(message=message)
        run.outcome.update(summarize_validation_failures([("ci", [message])]))
        run_dir = make_run_folder(tmp_path, [attempt_row()], [run])

        [row] = plan(run_dir).rows

        assert "hunterwombat" not in json.dumps(row)
        assert row["outcome"]["validation_failure_counts"] == {"ci:unclassified": 1}

    @pytest.mark.parametrize(
        ("message", "kind"),
        [
            ("token eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.abc", "jwt"),
            ("key sk-abcdefghijklmnopqrstuvwxyz0123", "api_key"),
            ("Authorization: Bearer abcdefghijklmnop0123456789", "bearer"),
            ('{"refresh_token": "x"}', "token_field"),
            ("-----BEGIN OPENSSH PRIVATE KEY-----", "private_key"),
            ("github_pat_" + "A" * 30, "api_key"),
            ("AKIA" + "A" * 16, "api_key"),
            ("xoxb-1234567890-abcdef", "api_key"),
            ("Authorization: Basic dXNlcjpwYXNzd29yZA==", "bearer"),
            ("password=hunter2hunter2", "credential_field"),
            ("OPENAI_API_KEY=abc", "credential_field"),
            ("postgresql://postgres:secretpw@localhost:5432/db", "url_credential"),
        ],
    )
    def test_auth_material_is_held_back(self, tmp_path, message, kind):
        run_dir = make_run_folder(
            tmp_path, [attempt_row()], [encoder_run(message=message)]
        )

        result = plan(run_dir)

        [row] = result.rows
        error = row["iterations"][0]["errors"][0]
        assert error["message"].startswith("<withheld: ")
        assert f"auth_material:{kind}" in result.withheld[0]["fields"][0]["kinds"]
        assert message not in json.dumps(row)
        assert privacy_violations(row, ()) == []
        # The label of a local row is still there beside the notice.
        assert row["outcome"]["local_batch"]["run_name"] == RUN_NAME

    def test_row_naming_a_senate_bill_is_kept(self, tmp_path):
        message = "encoded us-ca/statute/sb-1383-short-lived-climate-pollutants"
        run_dir = make_run_folder(
            tmp_path, [attempt_row()], [encoder_run(message=message)]
        )

        result = plan(run_dir)

        assert result.withheld == []
        assert len(result.rows) == 1

    def test_short_machine_names_are_not_used_as_tokens(self):
        row = {"note": "the max benefit"}

        assert privacy_violations(row, ("max",)) == []

    def test_machine_tokens_come_from_the_environment(self, monkeypatch):
        monkeypatch.setenv("USER", "local-user-name")

        assert "local-user-name" in local_run_sync.machine_sensitive_tokens()


class TestCommand:
    def test_dry_run_prints_rows_and_summary_without_a_client(
        self, tmp_path, monkeypatch, capsys
    ):
        run_dir = make_run_folder(tmp_path, [attempt_row()], [encoder_run()])
        monkeypatch.setattr(
            local_run_sync,
            "get_supabase_client",
            lambda: pytest.fail("a dry run must not build a client"),
        )
        monkeypatch.setattr(local_run_sync, "machine_sensitive_tokens", frozenset)

        code = main(["--dry-run", str(run_dir)])

        lines = capsys.readouterr().out.splitlines()
        assert code == 0
        assert len(lines) == 2
        assert json.loads(lines[0])["id"].startswith("local-745d8f2a-")
        summary = json.loads(lines[1])["summary"]
        assert summary["mode"] == "dry-run"
        assert summary["tables"] == {"encodings.encoding_runs": 1}
        assert str(tmp_path) not in "\n".join(lines)

    def test_summary_only_prints_one_line(self, tmp_path, monkeypatch, capsys):
        run_dir = make_run_folder(tmp_path, [attempt_row()], [encoder_run()])
        monkeypatch.setattr(local_run_sync, "machine_sensitive_tokens", frozenset)

        assert main(["--dry-run", "--summary-only", str(run_dir)]) == 0

        assert len(capsys.readouterr().out.splitlines()) == 1

    def test_write_upserts_through_the_configured_client(
        self, tmp_path, monkeypatch, capsys
    ):
        run_dir = make_run_folder(tmp_path, [attempt_row()], [encoder_run()])
        client = FakeClient()
        monkeypatch.setattr(local_run_sync, "get_supabase_client", lambda: client)
        monkeypatch.setattr(local_run_sync, "machine_sensitive_tokens", frozenset)

        code = main(["--write", str(run_dir)])

        summary = json.loads(capsys.readouterr().out.splitlines()[-1])["summary"]
        assert code == 0
        assert summary["mode"] == "write"
        assert summary["written"] == 1 and summary["failed"] == 0
        assert [data["data_source"] for _, _, data in client.upserts] == ["local_batch"]

    def test_write_without_credentials_exits_2_with_one_line(
        self, tmp_path, monkeypatch, capsys
    ):
        run_dir = make_run_folder(tmp_path, [attempt_row()], [encoder_run()])
        monkeypatch.delenv("AXIOM_ENCODE_SUPABASE_URL", raising=False)
        monkeypatch.delenv("AXIOM_ENCODE_SUPABASE_SECRET_KEY", raising=False)

        assert main(["--write", str(run_dir)]) == 2

        captured = capsys.readouterr()
        assert captured.out == ""
        assert captured.err.count("\n") == 1
        assert "AXIOM_ENCODE_SUPABASE_SECRET_KEY" in captured.err

    def test_failed_upsert_gives_a_nonzero_exit(self, tmp_path, monkeypatch, capsys):
        run_dir = make_run_folder(tmp_path, [attempt_row()], [encoder_run()])
        client = FakeClient(
            fail_ids=frozenset({local_row_id(RUN_NAME, CITATION, "745d8f2a")})
        )
        monkeypatch.setattr(local_run_sync, "get_supabase_client", lambda: client)
        monkeypatch.setattr(local_run_sync, "machine_sensitive_tokens", frozenset)

        code = main(["--write", str(run_dir)])

        assert code == 1
        assert client.upserts == []
        captured = capsys.readouterr()
        assert captured.out.count("\n") == 1
        assert "Error syncing run" in captured.err
        assert json.loads(captured.out)["summary"]["failed"] == 1

    def test_row_with_withheld_text_is_written_and_listed(
        self, tmp_path, monkeypatch, capsys
    ):
        private = "Bearer " + "a1" * 15
        run_dir = make_run_folder(
            tmp_path, [attempt_row()], [encoder_run(message=private)]
        )
        client = FakeClient()
        monkeypatch.setattr(local_run_sync, "get_supabase_client", lambda: client)
        monkeypatch.setattr(local_run_sync, "machine_sensitive_tokens", frozenset)

        assert main(["--write", str(run_dir)]) == 0

        captured = capsys.readouterr()
        summary = json.loads(captured.out.splitlines()[-1])["summary"]
        assert summary["written"] == 1
        [entry] = summary["withheld_text"]
        assert entry["id"] == client.upserts[0][2]["id"]
        assert {"field": "note", "kinds": ["auth_material:bearer"]} in entry["fields"]
        sent = json.dumps(client.upserts[0][2])
        assert private not in captured.out + captured.err + sent

    def test_dry_run_with_withheld_text_exits_0(self, tmp_path, monkeypatch, capsys):
        private = "Bearer " + "a1" * 15
        run_dir = make_run_folder(
            tmp_path, [attempt_row()], [encoder_run(message=private)]
        )
        monkeypatch.setattr(local_run_sync, "machine_sensitive_tokens", frozenset)

        assert main(["--dry-run", str(run_dir)]) == 0

        captured = capsys.readouterr()
        summary = json.loads(captured.out.splitlines()[-1])["summary"]
        assert len(summary["withheld_text"]) == 1
        assert private not in captured.out + captured.err

    def test_a_mode_is_required(self, tmp_path):
        with pytest.raises(SystemExit):
            main([str(tmp_path)])

    def test_unreadable_folder_exits_2_without_the_path(
        self, tmp_path, monkeypatch, capsys
    ):
        run_dir = make_run_folder(tmp_path, [attempt_row()], [encoder_run()])
        (run_dir / "results.jsonl").unlink()
        monkeypatch.setattr(local_run_sync, "machine_sensitive_tokens", frozenset)

        assert main(["--dry-run", str(run_dir)]) == 2

        captured = capsys.readouterr()
        assert captured.out == ""
        assert str(tmp_path) not in captured.err
