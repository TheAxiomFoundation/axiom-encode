"""The row of an encode run holds no private text when it leaves the machine.

Every name, path and key here is made up. The names of the machine that runs the
tests are replaced by one made-up account, so no result depends on them.
"""

import copy
import json
import re
import tracemalloc
from collections import Counter
from datetime import datetime
from unittest.mock import MagicMock

import pytest

from axiom_encode import supabase_sync
from axiom_encode.harness.encoding_db import (
    ComplexityFactors,
    EncodingRun,
    Iteration,
    IterationError,
    TokenUsage,
)
from axiom_encode.supabase_sync import encoding_run_payload, sync_run_to_supabase
from axiom_encode.telemetry_privacy import privacy_violations, scrub

ACCOUNT = "quillfeather"
PATH = f"/home/{ACCOUNT}/batch/out.yaml"
ADDRESS = "someone@example.org"
BEARER = "Bearer " + "a1" * 12
API_KEY = "sk" + "-" + "b" * 24
CHECK = "ci:complete-source-unit"


@pytest.fixture(autouse=True)
def _made_up_machine(monkeypatch):
    monkeypatch.setattr(
        supabase_sync,
        "machine_sensitive_tokens",
        lambda *, include_home=True: frozenset({ACCOUNT}),
    )


def failed_run(text: str = "rule `amount` lacks a boundary test", **fields):
    """A failed run that repeats ``text`` wherever a run row holds free text."""
    run = EncodingRun(
        id="745d8f2a",
        timestamp=datetime(2026, 11, 29, 20, 48, 35),
        citation="us/statute/7/2014/e/6",
        file_path="us/statutes/7/2014/e/6.yaml",
        complexity=ComplexityFactors(cross_references=["7 USC 2012(j)"]),
        iterations=[
            Iteration(
                attempt=1,
                duration_ms=33012,
                model="gpt-6.1-sol",
                input_tokens=47332,
                output_tokens=1426,
                errors=[
                    IterationError(
                        error_type="validation",
                        message=f"[{CHECK}] {text}",
                        issue_document={
                            "schema": "axiom-encode/validation-issue/v2",
                            "total": 1,
                            "typed": 1,
                            "issues": [
                                {
                                    "gate": "ci",
                                    "kind": CHECK,
                                    "check": CHECK,
                                    "message": text,
                                    "line": 12,
                                    "fingerprint": "0f" * 32,
                                    "subject": {"citation": "us/statute/7/2014/e/6"},
                                }
                            ],
                        },
                    )
                ],
            )
        ],
        total_duration_ms=33012,
        rulespec_content=f"# {text}\nformat: rulespec/v1\nrules: []\n",
        agent_type="codex:encoder",
        agent_model="gpt-6.1-sol",
        axiom_encode_version="0.2.2402",
        outcome={
            "final_success": False,
            "status": "apply_blocked_validation",
            "primary_error": text,
            "validation_failure_counts": {f"ci:{text}": 4, "ci:compile": 1},
            "encode_loop_timing": {"wall_duration_ms": 41000},
        },
        tokens=TokenUsage(input_tokens=47332, output_tokens=1426),
        generation_attempt_count=1,
        session_id="encode-745d8f2a",
    )
    for name, value in fields.items():
        setattr(run, name, value)
    return run


def sent_row(run: EncodingRun) -> dict:
    """The one row that a sync of ``run`` sends."""
    client = MagicMock()
    upsert = client.schema.return_value.table.return_value.upsert
    upsert.return_value.execute.return_value.data = [{}]
    assert sync_run_to_supabase(run, "ci_only", client=client) is True
    upsert.assert_called_once()
    return upsert.call_args.args[0]


def held_back(row: dict) -> dict[str, list[str]]:
    """The fields a row says were held back, with the kinds of the findings."""
    notice = (row.get("outcome") or {}).get("withheld_text", {"fields": []})
    return {entry["field"]: entry["kinds"] for entry in notice["fields"]}


class TestRunRow:
    def test_row_without_private_text_is_sent_as_built(self, capsys):
        run = failed_run()
        built = encoding_run_payload(run, "ci_only")

        row = sent_row(run)

        assert {**row, "synced_at": None} == {**built, "synced_at": None}
        assert capsys.readouterr().err == ""

    def test_paths_and_addresses_are_replaced(self):
        row = sent_row(failed_run(f"ask {ADDRESS} about {PATH}"))

        text = json.dumps(row)
        assert ACCOUNT not in text and ADDRESS not in text
        cleaned = "ask <email> about <local-path>"
        assert row["outcome"]["primary_error"] == cleaned
        assert row["iterations"][0]["errors"][0]["message"] == f"[{CHECK}] {cleaned}"
        assert cleaned in row["note"]
        assert row["rulespec_content"].endswith("\nformat: rulespec/v1\nrules: []\n")
        assert held_back(row) == {}

    @pytest.mark.parametrize(
        ("private", "kind"),
        [
            (f"refused: {BEARER}", "auth_material:bearer"),
            (f"refused: {API_KEY}", "auth_material:api_key"),
            ("written by QuillFeather", "machine_identity"),
        ],
    )
    def test_text_that_fails_the_check_is_held_back(self, capsys, private, kind):
        run = failed_run(private)
        built = encoding_run_payload(run, "ci_only")

        row = sent_row(run)

        error = row["iterations"][0]["errors"][0]
        issue = error["issue_document"]["issues"][0]
        placeholder = f"<withheld: {kind}>"
        assert error["message"] == issue["message"] == placeholder
        assert row["note"] == row["outcome"]["primary_error"] == placeholder
        # An empty module: the site shows any other text as the provision's rules.
        assert row["rulespec_content"] == ""
        # Counts stay, under the cleaned name.
        assert row["outcome"]["validation_failure_counts"] == {
            placeholder: 4,
            "ci:compile": 1,
        }
        assert held_back(row) == {
            "iterations[0].errors[0].message": [kind],
            "iterations[0].errors[0].issue_document.issues[0].message": [kind],
            "rulespec_content": [kind],
            "note": [kind],
            "outcome.primary_error": [kind],
            f"outcome.validation_failure_counts.{placeholder}": [kind],
        }
        assert row["outcome"]["withheld_text"]["schema"] == (
            "axiom-encode/withheld-text/v1"
        )

        # Everything a reader joins, counts or groups on is as it was.
        for column in set(built) - {
            "iterations",
            "note",
            "outcome",
            "rulespec_content",
            "synced_at",
        }:
            assert row[column] == built[column]
        assert row["outcome"]["status"] == "apply_blocked_validation"
        assert row["outcome"]["encode_loop_timing"] == {"wall_duration_ms": 41000}
        built_issue = built["iterations"][0]["errors"][0]["issue_document"]["issues"][0]
        assert {**issue, "message": None} == {**built_issue, "message": None}
        assert row["iterations"][0]["duration_ms"] == 33012

        # The row passes the check of a session, and the log names kinds only.
        assert privacy_violations(row, {ACCOUNT}) == []
        captured = capsys.readouterr()
        assert captured.err.startswith("run_text_withheld=745d8f2a: ")
        assert f"note ({kind})" in captured.err
        secret = private.split(": ")[-1].removeprefix("written by ")
        assert secret not in captured.out + captured.err + json.dumps(row)

    def test_note_is_checked_before_it_is_cut(self):
        # The cut at 2,000 characters falls inside the key.
        start = "status=x; "
        message = "a" * (2000 - len(start) - 12) + " " + BEARER
        run = failed_run(outcome={"final_success": False, "status": "x"})
        run.iterations[0].errors = [IterationError("other", message)]

        row = sent_row(run)

        assert row["note"] == "<withheld: auth_material:bearer>"

    def test_long_note_is_still_cut(self):
        assert len(sent_row(failed_run("word " * 1000))["note"]) == 2000

    def test_module_path_is_kept_without_the_folders_above_it(self):
        module = "generated/target/gpt-6.1-sol/us/statutes/7/2014/e/6.yaml"

        row = sent_row(failed_run(file_path=f"/home/{ACCOUNT}/work/_temp/{module}"))

        assert row["file_path"] == f"local-path/{module}"
        # The site reads the repository path behind the lane and the model.
        found = re.search(r"/generated/[^/]+/[^/]+/(.+\.ya?ml)$", row["file_path"])
        assert found and found[1] == "us/statutes/7/2014/e/6.yaml"

    def test_other_local_file_path_is_replaced(self):
        assert sent_row(failed_run(file_path=PATH))["file_path"] == "<local-path>"

    def test_value_beside_the_name_of_a_credential_is_held_back(self):
        outcome = {
            "status": "standalone_failed",
            "access_token": "plain words",
            "refresh_token": {"value": "more words"},
        }

        row = sent_row(failed_run(outcome=outcome, iterations=[]))

        kind = "auth_material:token_field"
        assert held_back(row) == {
            f"outcome.<withheld: {kind}>": [kind],
            f"outcome.<withheld: {kind}> 2": [kind],
        }
        assert row["outcome"][f"<withheld: {kind}>"] == f"<withheld: {kind}>"
        assert row["outcome"][f"<withheld: {kind}> 2"] == {}
        assert privacy_violations(row, ()) == []

    def test_field_named_after_the_account_is_renamed(self):
        outcome = {"status": "standalone_failed", "by_user": {ACCOUNT: 3, "other": 1}}

        row = sent_row(failed_run(outcome=outcome, iterations=[]))

        assert row["outcome"]["by_user"] == {
            "<withheld: machine_identity>": 3,
            "other": 1,
        }

    def test_private_ids_do_not_share_a_row(self):
        rows = [
            sent_row(failed_run(id=f"{name}@example.org")) for name in ("one", "two")
        ]

        assert rows[0]["id"] != rows[1]["id"]
        assert "example.org" not in json.dumps(rows)

    def test_the_run_itself_is_not_changed(self):
        run = failed_run(f"refused: {BEARER} at {PATH}")
        before = copy.deepcopy(run)

        sent_row(run)

        assert run == before

    def test_words_of_the_encoder_are_not_taken_for_an_account(self, monkeypatch):
        words = frozenset({"agent", "codex", "validation", "complete", "2402"})
        monkeypatch.setattr(
            supabase_sync,
            "machine_sensitive_tokens",
            lambda *, include_home=True: words,
        )

        row = sent_row(failed_run("boundary test"))

        assert row["agent_type"] == "codex:encoder"
        assert row["encoder_version"] == "0.2.2402"
        assert row["outcome"]["status"] == "apply_blocked_validation"
        issues = row["iterations"][0]["errors"][0]["issue_document"]["issues"]
        assert issues[0]["check"] == CHECK

    def test_provision_that_looks_like_a_key_is_kept(self):
        citation = "us-ak/statute/" + "sess" + "-2023-chapter-12-section-4"

        row = sent_row(failed_run(citation=citation))

        assert row["citation"] == citation
        assert held_back(row) == {}

    @pytest.mark.parametrize(("hosted", "kept"), [(True, True), (False, False)])
    def test_shared_actions_account_is_an_ordinary_word(
        self, monkeypatch, hosted, kept
    ):
        monkeypatch.setattr(
            supabase_sync,
            "machine_sensitive_tokens",
            lambda *, include_home=True: frozenset({"runner"}),
        )
        monkeypatch.setattr(
            supabase_sync,
            "github_run_identity",
            lambda: {"github_run_id": "12345"} if hosted else {},
        )

        row = sent_row(failed_run("the test runner stopped"))

        assert ("runner" in row["outcome"]["primary_error"]) is kept


class TestPatterns:
    @pytest.mark.parametrize(
        "escape", [r"\u201c", r"\u00a0", r"\u003c", r"\f", r"\b", r"\n"]
    )
    @pytest.mark.parametrize(
        "template",
        [
            '{{"type": "error"}}\n{{"message": "failed: {}"}}',
            'worker said: {{"message": "failed: {}"}}',
            '"failed: {}',
        ],
    )
    def test_escape_does_not_hide_what_follows_it(self, template, escape):
        path = scrub(template.format(escape + PATH), Counter())
        assert ACCOUNT not in path
        assert f"{escape}<local-path>" in path

        found = privacy_violations({"note": template.format(escape + BEARER)}, ())
        assert found == ["auth_material:bearer"]

    @pytest.mark.parametrize(
        "text",
        [
            "Efter § 3, stk. 1, og §§ 4-7 ydes børnetilskud; formue/bolig/børn",
            "Stk.\u00a02.\u00a0§\u00a04\u00a0a, jf. “indkomst” / formue",
            "7 U.S.C. §§ 2011-2036; §/a/b/c; 7 CFR 273.9(d)(6)(iii)",
        ],
    )
    def test_law_text_in_json_lines_is_kept(self, text):
        lines = '{"type": "error"}\n' + json.dumps({"message": text})

        assert scrub(lines, Counter()) == lines
        assert privacy_violations({"note": lines}, ()) == []

    @pytest.mark.parametrize(
        "text",
        [
            json.dumps({"message": "the amount applies here. " * 8000}),
            "see /home/person/" + "word " * 40000,
        ],
    )
    def test_long_text_needs_little_memory(self, text):
        tracemalloc.start()
        try:
            scrub(text, Counter())
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

        assert peak < 20 * len(text)
