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
from axiom_encode.harness.evals import (
    _VALIDATION_ISSUE_CLASSIFIERS,
    classify_validation_issue,
    summarize_validation_failures,
)
from axiom_encode.supabase_sync import encoding_run_payload, sync_run_to_supabase
from axiom_encode.telemetry_privacy import (
    _AUTH_MATERIAL_RES,
    _NAMED_MESSAGE_CLASSES,
    privacy_violations,
    scrub,
)

ACCOUNT = "quillfeather"
# Another person than the account of this machine: only a rule for paths or
# addresses can find the name.
PERSON = "marlowquist"
PASSWORD = "pass" + "word"
SECRET = "hunterwombat"
PATH = f"/home/{ACCOUNT}/batch/out.yaml"
ADDRESS = "someone@example.org"
BEARER = "Bearer " + "a1" * 12
API_KEY = "sk" + "-" + "b" * 24
CHECK = "ci:complete-source-unit"
SESSION_LAW = "us-ak/statute/" + "sess" + "-2023-chapter-12-section-4"
# A formula of a module in quoted YAML: a line that ends in "_b:", then an escaped
# line break and the backslash that folds the string.
FORMULA = r"""    formula: "if reduction_exceeds_amount_b:\n\
      \  max(0, reduction - amount_b)"
"""
# After these, lower-case words and numbers are a name.
NAME_PREFIXES = [
    prefix + mark
    for prefix, mark in (
        ("sk", "-"),
        ("sk", "-proj-"),
        ("sk", "-ant-"),
        ("sk", "_org_"),
        ("sess", "-"),
        ("ghp", "_"),
        ("ghs", "_"),
        ("sbp", "_"),
        ("github", "_pat_"),
        ("glpat", "-"),
    )
]
# After these, any 20 characters are a key.
KEY_PREFIXES = [*NAME_PREFIXES, "sk" + "_live_", "sk" + "_test_"]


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
        # A module with a word replaced reads as other rules, so none is sent.
        assert row["rulespec_content"] == ""
        assert held_back(row) == {"rulespec_content": ["email", "local_path"]}

    def test_module_and_paths_that_only_look_private_are_kept(self):
        rule = "sk" + "_labour_sponsored_vcc_registered_saskatchewan_line_75"
        module = f"rules:\n- name: {rule}\n  versions:\n{FORMULA}"
        run = failed_run(
            f"rule `{rule}` lacks a boundary test",
            citation=SESSION_LAW,
            file_path=f"{SESSION_LAW}.yaml",
            rulespec_content=module,
        )
        built = encoding_run_payload(run, "ci_only")

        row = sent_row(run)

        assert row["rulespec_content"] == module
        assert {**row, "synced_at": None} == {**built, "synced_at": None}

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

    def test_plain_value_beside_the_name_of_a_credential_is_held_back(self):
        outcome = {
            "status": "standalone_failed",
            PASSWORD: "plain words",
            "api_key": ["more words"],
            "unit_token": "person",
            "max_token": 64000,
        }

        row = sent_row(failed_run(outcome=outcome, iterations=[]))

        text = json.dumps(row["outcome"])
        assert "words" not in text and "person" not in text
        assert row["outcome"]["max_token"] == 64000
        assert sorted(held_back(row).values()) == [
            ["auth_material:credential_field"],
            ["auth_material:credential_field"],
            ["auth_material:token_field"],
        ]

    def test_equal_labels_are_numbered(self):
        by_user = {f"{ACCOUNT} {number}": number for number in range(1, 5)}
        outcome = {"status": "standalone_failed", "by_user": by_user}

        row = sent_row(failed_run(outcome=outcome, iterations=[]))

        label = "<withheld: machine_identity>"
        assert row["outcome"]["by_user"] == {
            label: 1,
            f"{label} 2": 2,
            f"{label} 3": 3,
            f"{label} 4": 4,
        }

    def test_log_line_names_ten_fields_at_most(self, capsys):
        outcome = {"status": "x", "texts": [f"by {ACCOUNT}"] * 12}

        sent_row(failed_run(outcome=outcome, iterations=[]))

        line = capsys.readouterr().err
        assert line.count("machine_identity") == 10
        assert line.endswith("; and 2 more\n")

    def test_field_named_after_the_account_is_renamed(self):
        outcome = {"status": "standalone_failed", "by_user": {ACCOUNT: 3, "other": 1}}

        row = sent_row(failed_run(outcome=outcome, iterations=[]))

        assert row["outcome"]["by_user"] == {
            "<withheld: machine_identity>": 3,
            "other": 1,
        }

    def test_field_name_is_compared_word_by_word(self, monkeypatch):
        monkeypatch.setattr(
            supabase_sync,
            "machine_sensitive_tokens",
            lambda *, include_home=True: frozenset({ACCOUNT, "count"}),
        )
        counts = {f"made_by_{ACCOUNT}": 3, "accounts": 2, "count_total": 1}
        outcome = {"status": "standalone_failed", "by_user": counts}

        row = sent_row(failed_run(outcome=outcome, iterations=[]))

        assert row["outcome"]["by_user"] == {
            "<withheld: machine_identity>": 3,
            "accounts": 2,
            "<withheld: machine_identity> 2": 1,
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

    def test_what_a_person_can_type_is_compared_with_the_account(self):
        run = failed_run(
            agent_model=f"ft:gpt-5:{ACCOUNT}::ab12", session_id=f"{ACCOUNT}-1"
        )
        run.iterations[0].model = f"{ACCOUNT}-large"
        issues = run.iterations[0].errors[0].issue_document["issues"]
        issues[0].update(check=None, kind="schema", category=ACCOUNT)

        row = sent_row(run)

        assert ACCOUNT not in json.dumps(row)
        kind = ["machine_identity"]
        assert held_back(row) == {
            "agent_model": kind,
            "session_id": kind,
            "iterations[0].model": kind,
            "iterations[0].errors[0].issue_document.issues[0].category": kind,
        }

    @pytest.mark.parametrize("account", ["claude", "opus", "complete"])
    def test_public_model_and_declared_category_are_kept(self, monkeypatch, account):
        monkeypatch.setattr(
            supabase_sync,
            "machine_sensitive_tokens",
            lambda *, include_home=True: frozenset({account}),
        )
        run = failed_run("a boundary test", agent_model="claude-opus-5-6")
        run.iterations[0].model = "claude-opus-5-6-20261101"
        issue = run.iterations[0].errors[0].issue_document["issues"][0]
        issue.update(check=f"{CHECK}/tests", kind=f"{CHECK}/tests", category=CHECK)

        row = sent_row(run)

        assert row["agent_model"] == "claude-opus-5-6"
        assert row["iterations"][0]["model"] == "claude-opus-5-6-20261101"
        issues = row["iterations"][0]["errors"][0]["issue_document"]["issues"]
        assert issues[0]["category"] == CHECK

    @pytest.mark.parametrize(
        ("citation", "kind"),
        [
            (f"my/clients/{ACCOUNT}/act.txt", "machine_identity"),
            (f"us/{API_KEY}", "auth_material:api_key"),
        ],
    )
    def test_citation_gets_the_same_check(self, citation, kind):
        row = sent_row(failed_run(citation=citation))

        assert row["citation"] == f"<withheld: {kind}>"
        assert held_back(row) == {"citation": [kind]}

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


PRIVATE_MESSAGES = [
    (f"login failed, {PASSWORD}: {SECRET}", [SECRET]),
    (f"login failed: --{PASSWORD} {SECRET}", [SECRET]),
    (f"mail {PERSON}@acmecorp.example refused", [PERSON, "acmecorp"]),
    (f"no file in /Users/Ann {PERSON} now", [PERSON]),
    (f"written by {ACCOUNT}", [ACCOUNT]),
    ("bad key sk" + "-proj-" + SECRET * 2, [SECRET]),
]


def failures_run(*messages: str, gate: str = "ci") -> EncodingRun:
    """A failed run whose outcome and tries the encoder made from ``messages``."""
    issues = [
        {
            "gate": gate,
            "kind": classify_validation_issue(message),
            "message": message,
            "category": "toolchain" if message.startswith("[toolchain]") else None,
            "check": None,
        }
        for message in messages
    ]
    error = IterationError("validation", messages[0], issue_document={"issues": issues})
    outcome = summarize_validation_failures([(gate, list(messages))])
    return failed_run(
        outcome={"final_success": False, **outcome},
        iterations=[Iteration(attempt=1, duration_ms=1, errors=[error])],
        rulespec_content="rules: []\n",
    )


class TestClassesMadeFromMessages:
    def test_named_classes_are_those_of_the_encoder(self):
        named = {name for _, name in _VALIDATION_ISSUE_CLASSIFIERS}

        assert named | {"unclassified"} == _NAMED_MESSAGE_CLASSES

    @pytest.mark.parametrize(("message", "words"), PRIVATE_MESSAGES)
    def test_no_word_of_a_private_message_is_sent(self, message, words):
        run = failures_run(message, "amount lacks a boundary test")
        built = json.dumps(encoding_run_payload(run, "ci_only")).lower()

        row = sent_row(run)

        sent = json.dumps(row).lower()
        for word in words:
            assert word in built and word not in sent
        outcome = row["outcome"]
        clean = "amount_lacks_a_boundary_test"
        classes = [entry["message_class"] for entry in outcome["validation_failures"]]
        assert classes == ["unclassified", clean]
        assert outcome["validation_failure_counts"] == {
            "ci:unclassified": 1,
            f"ci:{clean}": 1,
        }
        issues = row["iterations"][0]["errors"][0]["issue_document"]["issues"]
        assert [issue["kind"] for issue in issues] == ["unclassified", clean]

    def test_counts_of_private_messages_are_added(self):
        messages = [message for message, _ in PRIVATE_MESSAGES]
        run = failures_run(*messages, "proof atom missing", "amount lacks a test")

        counts = sent_row(run)["outcome"]["validation_failure_counts"]

        assert counts == {
            "ci:unclassified": len(messages),
            "ci:proof_atoms": 1,
            "ci:amount_lacks_a_test": 1,
        }

    def test_class_the_encoder_knows_by_name_is_kept(self):
        row = sent_row(failures_run(f"[toolchain] compile failed in {PATH}"))

        failure = row["outcome"]["validation_failures"][0]
        assert failure["message_class"] == "compile"
        assert failure["detail"] == "[toolchain] compile failed in <local-path>"
        assert row["outcome"]["validation_failure_counts"] == {"ci:compile": 1}
        issues = row["iterations"][0]["errors"][0]["issue_document"]["issues"]
        assert (issues[0]["kind"], issues[0]["category"]) == ("compile", "toolchain")

    def test_word_behind_the_cut_of_a_message_is_not_sent(self):
        # The recorded detail ends after 240 characters, before the secret.
        quoted = "`" + "a" * 240 + "`"
        run = failures_run(f"{quoted} refused, {PASSWORD}: {SECRET}")
        run.iterations = []
        failure = run.outcome["validation_failures"][0]
        assert SECRET in failure["message_class"] and SECRET not in failure["detail"]

        row = sent_row(run)

        assert SECRET not in json.dumps(row)
        assert row["outcome"]["validation_failure_counts"] == {"ci:unclassified": 1}

    def test_class_of_a_message_that_was_left_out_is_not_sent(self):
        # The outcome lists 40 failures and counts all of them.
        letters = "abcdefghijklmnopqrstuvwxyz"
        clean = [f"rule {a}{b} is unused" for a in "ab" for b in letters[:20]]
        run = failures_run(*clean, f"login failed, {PASSWORD}: {SECRET}")
        run.iterations = []
        counts = run.outcome["validation_failure_counts"]
        assert any(SECRET in key for key in counts)

        row = sent_row(run)

        assert SECRET not in json.dumps(row)
        sent = row["outcome"]["validation_failure_counts"]
        assert len(sent) == 41 and sent["ci:unclassified"] == 1
        assert sum(sent.values()) == sum(counts.values())

    def test_clean_classes_are_sent_as_built(self):
        run = failures_run("amount lacks a boundary test", "proof atom missing")
        built = encoding_run_payload(run, "ci_only")

        assert {**sent_row(run), "synced_at": None} == {**built, "synced_at": None}

    @pytest.mark.parametrize(("message", "words"), PRIVATE_MESSAGES[2:4])
    def test_outcome_in_a_session_event_holds_no_such_class(self, message, words):
        run = failures_run(message, "amount lacks a boundary test")
        stored = json.dumps(run.outcome, indent=2, sort_keys=True)
        found: set[str] = set()

        event = supabase_sync._check_session_row(
            {"id": "1", "content": stored}, frozenset(), found
        )

        assert found == set()
        assert not any(word in event["content"].lower() for word in words)
        assert "amount_lacks_a_boundary_test" in event["content"]
        counts = json.loads(event["content"])["validation_failure_counts"]
        assert counts["ci:unclassified"] == 1

    def test_session_event_without_private_text_is_not_rewritten(self):
        run = failures_run("amount lacks a boundary test")
        for content in (
            json.dumps(run.outcome),
            'cut {"message_class": "x',
            '{"message_class": "x',
            "plain",
            None,
        ):
            event = supabase_sync._check_session_row(
                {"id": "1", "content": content}, frozenset(), set()
            )
            assert event["content"] == content


class TestPatterns:
    @pytest.mark.parametrize(
        "escape",
        [
            r"\u201c",
            r"\u00a0",
            r"\u003c",
            r"\f",
            r"\b",
            r"\n",
            r"\v",
            r"\a",
            r"\0",
            r"\e",
            r"\_",
            r"\N",
            r"\L",
            r"\P",
            r"\x00",
            r"\xa0",
            r"\xe2\x80\x9c",
            r"\302\240",
            r"\342\200\234",
            r"\033",
            r"\U0001f512",
            "%20",
            "%22",
            "%2F",
        ],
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
        "color",
        [
            "\x1b[31m",
            "\x1b[1;31m\x1b[K",
            "\x1b[?25h",
            "\x1b(B",
            "\x1b(B\x1b[m",
            r"\u001b[31m",
            r"\x1b[31m",
            r"\033[31m",
            r"\x1b[?25l",
            r"\x1b(B",
        ],
    )
    def test_color_code_does_not_hide_what_follows_it(self, color):
        windows = rf"C:\work\{ACCOUNT}\out.yaml"
        for path in (PATH, windows, f"~/{ACCOUNT}/out.yaml", f"/some/tree/{ACCOUNT}"):
            cleaned = scrub(f"failed: {color}{path}", Counter())
            assert ACCOUNT not in cleaned and cleaned.endswith("<local-path>")
        assert scrub(f"ask{color}{ADDRESS} now", Counter()).endswith("<email> now")

        for secret, kind in ((BEARER, "bearer"), (API_KEY, "api_key")):
            found = privacy_violations({"note": f"failed: {color}{secret}"}, ())
            assert found == [f"auth_material:{kind}"]
        plain = f"failed: {color}us/statute/7/2014/e/6"
        assert scrub(plain, Counter()) == plain

    @pytest.mark.parametrize("space", [r"\u0020", r"\\u0020", r"\x20", r"\t", "%20"])
    def test_bearer_token_after_an_escaped_space(self, space):
        found = privacy_violations({"note": BEARER.replace(" ", space)}, ())
        assert found == ["auth_material:bearer"]

        prose = f"the bearer{space}responsibilities of an agency"
        assert privacy_violations({"note": prose}, ()) == []

    @pytest.mark.parametrize(
        "text",
        [
            r"if amount_b:\n\ then",
            r"if amount_2b:\n\ then",
            r"Option A:\n\nthe first",
            r"Option A:\u201c\n",
        ],
    )
    def test_escape_after_a_colon_is_not_a_drive(self, text):
        assert scrub(text, Counter()) == text

    @pytest.mark.parametrize("folder", ["new", "temp", "u201", "n-1"])
    def test_drive_path_that_starts_like_an_escape_is_replaced(self, folder):
        path = rf"C:\{folder}\{ACCOUNT}\x"
        assert scrub(f"see {path}", Counter()) == "see <local-path>"

    @pytest.mark.parametrize(
        "escape",
        [
            r"\n",
            r"\b",
            r"\f",
            r"\v",
            r"\0",
            r"\L",
            r"\xa0",
            r"\u2192",
            r"\ufeff",
            r"\ud83d\ude00",
            r"\302\240",
            r"\U0001f512",
            "%22",
        ],
    )
    def test_escape_does_not_hide_other_paths_or_a_key(self, escape):
        for path in (f"/scratch/{PERSON}/a", rf"C:\work\{PERSON}\a", f"~/{PERSON}/a/b"):
            cleaned = scrub(f"failed: {escape}{path} now", Counter())
            assert PERSON not in cleaned
        found = privacy_violations({"note": f"failed: {escape}{API_KEY}"}, ())
        assert found == ["auth_material:api_key"]

    @pytest.mark.parametrize(
        "text",
        [
            r"7 U.S.C. \xa7\xa7 2011; \xa7/a/b/c",
            r"fami\xc3\xa6/bolig/x/y",
            r"b\303\270/bolig/x/y",
            "https://law.example.org/title%29/b/c/d",
            "https://law.example.org/a%20b/c/d/e",
        ],
    )
    def test_escaped_letter_belongs_to_its_word(self, text):
        assert scrub(text, Counter()) == text

    @pytest.mark.parametrize(
        "text",
        [
            f"cc -I/home/{PERSON}/proj/include x.c",
            f"['ld', '-L/Users/{PERSON}/lib']",
            f"open /mnt/c/Users/Ann {PERSON}/My Files/a.txt failed",
            f"open /System/Volumes/Data/Users/Ann {PERSON}/a.txt failed",
            f"open /scratch/home/Ann {PERSON}/a.txt failed",
            rf"wrote log_C:\work\{PERSON}\x.txt",
            f"wrote log_C:/work/{PERSON}/x.txt",
        ],
    )
    def test_path_with_the_name_of_another_person_is_replaced(self, text):
        assert PERSON not in scrub(text, Counter())

    @pytest.mark.parametrize(
        "text",
        ["vitamin-A/home/care", "nursing/home/care", "rate_a:/b", "us:/a"],
    )
    def test_text_that_only_looks_like_a_path_is_kept(self, text):
        assert scrub(text, Counter()) == text

    @pytest.mark.parametrize(
        "text",
        [
            r"Schedule A:\nIncome\nExpenses",
            r"Class B:\r\nSpouse\r\nChild",
            r"Option a:\nincome\nexpenses\nall other amounts.",
            r"if amount_b:\nincome\nexpenses",
            r"Class A:\nincome (7 CFR 273.9)\nassets under 7 U.S.C. 2014, i.e. cash",
        ],
    )
    def test_heading_before_an_escaped_line_break_is_not_a_drive(self, text):
        assert scrub(f'summary: "{text}"', Counter()) == f'summary: "{text}"'

        module = f'summary: "{text}"\nother: "Part c:\\nnew\\ttable"\n'
        row = sent_row(failed_run(rulespec_content=module))
        assert row["rulespec_content"] == module

    @pytest.mark.parametrize(
        "path",
        [
            rf"C:\new\{PERSON}\x",
            rf"C:\nina\notes\{PERSON}.txt",
            rf"C:\nina\n{PERSON}.txt",
            rf"C:\b\{PERSON}\x",
            rf"A:\nC:\work\{PERSON}\x",
        ],
    )
    def test_drive_path_beside_such_an_escape_is_replaced(self, path):
        assert PERSON not in scrub(f'see "{path}"', Counter())

    def test_drive_path_after_an_escape_empties_a_module(self):
        module = rf'summary: "Schedule A:\nC:\work\{PERSON}\x"'

        row = sent_row(failed_run(rulespec_content=module))

        assert row["rulespec_content"] == ""
        assert held_back(row) == {"rulespec_content": ["local_path"]}

    def test_chain_of_addresses_ends_after_a_few_looks(self):
        # Each replacement makes only the next address readable.
        chain = ("1" + "x" * 62 + "@b.co") * 200

        counts: Counter = Counter()
        cleaned = scrub(chain, counts)

        assert counts["email"] < 10
        assert "email" in privacy_violations({"note": cleaned}, ())
        row = sent_row(failed_run(chain))
        assert row["note"] == "<withheld: email>"
        # A text that settles is sent.
        text = f"{'1' + 'x' * 62}@b.co7{ADDRESS} at {PATH}"
        assert scrub(text, Counter()).endswith("<email> at <local-path>")

    @pytest.mark.parametrize("prefix", KEY_PREFIXES)
    @pytest.mark.parametrize(
        "body",
        [
            "Ab3" * 12,
            "a1b2c3d4" * 5,
            "qzxkvjwhpltnbrdgmcfs" * 2,
            "0123456789" * 3,
            "a1b2c3d4-e5f6a7b8-c9d0e1f2",
        ],
    )
    def test_key_is_held_back(self, prefix, body):
        text = f"refused: {prefix}{body}"
        assert privacy_violations({"note": text}, ()) == ["auth_material:api_key"]

    @pytest.mark.parametrize("prefix", NAME_PREFIXES)
    @pytest.mark.parametrize(
        "words",
        ["telecommunications-service-credit-2025", "chapter_12_section_4_20250101"],
    )
    def test_name_that_starts_like_a_key_is_kept(self, prefix, words):
        text = f"rule {prefix}{words}.yaml"
        assert privacy_violations({"note": text}, ()) == []

    @pytest.mark.parametrize("prefix", ["sk" + "_prod_", "sk" + "_dev_"])
    def test_key_after_one_short_word_is_held_back(self, prefix):
        found = privacy_violations({"note": f"refused: {prefix}{'Ab3xY9' * 4}"}, ())
        assert found == ["auth_material:api_key"]

    @pytest.mark.parametrize("prefix", ["sk" + "_live_", "sk" + "_test_"])
    def test_words_after_a_stripe_prefix_are_a_key(self, prefix):
        found = privacy_violations({"note": f"{prefix}our-company-proxy-master"}, ())
        assert found == ["auth_material:api_key"]

    @pytest.mark.parametrize(
        "text",
        [
            f"db-tool --{PASSWORD} {SECRET} --host h",
            f"db-tool --{PASSWORD}={SECRET}",
            f"tool --api-key {SECRET} go",
            f"tool --token {SECRET}",
            f"tool --github-token '{SECRET}'",
            f"tool --secret {SECRET}",
            f"tool --token the-{SECRET}",
            f"Command '['tool', '--{PASSWORD}', '{SECRET}']' returned 1",
            f'["tool", "--token", "{SECRET}"]',
            rf"{{\"args\": [\"--api-key\", \"{SECRET}\"]}}",
        ],
    )
    def test_value_of_a_flag_is_held_back(self, text):
        found = privacy_violations({"note": text}, ())
        assert found == ["auth_material:credential_field"]

    @pytest.mark.parametrize(
        "text",
        [
            "--token is required",
            "argument --token: expected one argument",
            f"usage: tool [--{PASSWORD} PASSWORD] [--api-key API_KEY] [--token TOKEN]",
            "use --secret or --token to set it",
            "--max-tokens 64000",
            "tool --token $GH_TOKEN",
            "tool --token --verbose",
            "['--token', '--verbose']",
        ],
    )
    def test_flag_without_a_value_is_kept(self, text):
        assert privacy_violations({"note": text}, ()) == []

    @pytest.mark.parametrize(
        ("text", "kind"),
        [
            ("sk" + "_" + "3f9a1c7e5b2d8046" * 3, "api_key"),
            ("AS" + "IA" + "A2" * 8, "api_key"),
            ("xa" + "pp-1-A0123456789-" + "3f9a" * 8, "api_key"),
            ("AWS_SESSION" + "_TOKEN=" + "Fw0" * 8, "credential_field"),
            ('"Session' + 'Token": "' + "Fw0" * 8 + '"', "credential_field"),
            ("R2_ACCESS" + "_KEY_ID=" + "3f9a" * 8, "credential_field"),
            (
                "https://files.example.org/x?X-Amz-" + "Signature=" + "3f9a" * 16,
                "credential_field",
            ),
            (
                "https://files.example.org/x?X-Amz-" + "Credential=ab%2F2025",
                "credential_field",
            ),
            (
                "https://hooks.slack" + ".com/services/T0123/B0123/" + "a1" * 12,
                "url_credential",
            ),
            ("tok" + "en: " + "a1b2" * 5, "token_field"),
            ("GITHUB_TOK" + "EN=" + "a1b2" * 5, "token_field"),
            (
                "https://files.example.org/x?X-Goog-" + "Signature=" + "3f9a" * 16,
                "credential_field",
            ),
            (
                "https://files.example.org/x?X-Amz-" + "Security-Token=ab%2Fcd",
                "credential_field",
            ),
            ("signing" + "_key: " + "a1b2" * 5, "credential_field"),
            ("SIGNING" + "_KEY_B64=" + "a1b2" * 5, "credential_field"),
            ("private" + '_key = "' + "a1b2" * 5 + '"', "credential_field"),
            ("GH_access" + "_token " + "a1b2" * 5, "token_field"),
            ("tok" + "en: v1:" + "a1b2" * 5, "token_field"),
            ("tok" + "en=2025-01-" + "a1b2" * 5, "token_field"),
            ("redis://:" + SECRET + "@cache.example.org:6379", "url_credential"),
            ("-----BEGIN PGP " + "PRIVATE KEY BLOCK-----", "private_key"),
            ("-----BEGIN OPENSSH " + "PRIVATE KEY-----", "private_key"),
        ],
    )
    def test_credential_shape_is_held_back(self, text, kind):
        assert f"auth_material:{kind}" in privacy_violations({"note": text}, ())

    @pytest.mark.parametrize(
        "text",
        [
            "rule sk_graduate_tuition_tax_credit_rc360_line_43 is unused",
            "the ASIA PACIFIC region",
            "input_tokens=47332 session_tokens: 47332",
            "access_key_id: null",
            "https://files.example.org/x?X-Amz-Date=20250101",
            "https://hooks.slack.com/docs",
            "unexpected token: amount_2025_threshold_joint",
            "public_key: a1b2c3d4e5f6a7b8c9d0",
            "signing_key_id: release-2025 private_key_name: release",
            "https://files.example.org/x?X-Goog-Date=20250101",
            "https://files.example.org:8443/x and me@work",
            "unexpected token: us-il:policies/dhs/csmm/16981#limit_2025",
            "unexpected token: 2025-01-01T10:00:00Z in line 4",
            "-----BEGIN PUBLIC KEY-----",
        ],
    )
    def test_text_beside_a_credential_shape_is_kept(self, text):
        assert privacy_violations({"note": text}, ()) == []

    def test_jwt_search_reads_a_run_once(self):
        # A search that starts at each "eyJ" reads the rest of the run each time.
        jwt = dict(_AUTH_MATERIAL_RES)["jwt"]
        text = ("ey" + "Jabcdefghijk") * 20 + "." + "a" * 12

        assert [at for at in range(len(text)) if jwt.match(text, at)] == [0]
        assert jwt.search(f"id%3D{text}")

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
