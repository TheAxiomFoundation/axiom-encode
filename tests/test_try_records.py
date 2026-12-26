"""What a failed encode try said and wrote is kept, and stays on this machine.

Every source text, message and module here is invented. No test calls a model
or opens a network connection: generation and validation are scripted.
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple
from unittest.mock import patch

import pytest
import yaml

from axiom_encode import cli, try_records
from axiom_encode.checks import (
    MAX_RECORDED_ISSUES,
    MAX_RECORDED_ISSUES_JSON_BYTES,
    MAX_RECORDED_MESSAGE_CHARS,
    IssueSubject,
    ValidationIssue,
    issue_record,
    message_digest,
)
from axiom_encode.harness import evals
from axiom_encode.harness.encoding_db import (
    EncodingDB,
    EncodingRun,
    Iteration,
    IterationError,
    iteration_payload,
)
from axiom_encode.harness.evals import EvalArtifactMetrics
from axiom_encode.local_run_sync import plan_sync
from axiom_encode.repair_candidate_contract import (
    VALIDATION_RETRY_CANDIDATE_MAX_FILE_BYTES,
)
from axiom_encode.run_log_export import emit_live_encode_events, export_backfill
from axiom_encode.supabase_sync import encoding_run_payload
from axiom_encode.try_records import (
    REJECTED_FILE_SUFFIX,
    REJECTED_TRIES_DIRECTORY,
    RejectedTryKeeper,
    untyped_messages_document,
)
from tests import test_cli
from tests.environment_assertions import environment_variable, hides_environment
from tests.test_encode_review_finding_apply import (
    BASE_CASES,
    BASE_RULESPEC,
    run_encode_apply,  # noqa: F401 - a fixture
)
from tests.test_local_run_sync import attempt_row, encoder_run, make_run_folder

ROOT = Path(__file__).resolve().parents[1]
LOCAL_RUNNER = ROOT / "scripts" / "local_encode_runner"
REFERENCE_RUNNER = ROOT / "scripts" / "encodebench_reference" / "run_reference.py"
RELATIVE = Path("statutes/26/1/j/2.yaml")
#: Invented words that no fixture, check or path contains.
MARKER = "the quibbling heron owes nine larkspur tokens"


def typed_issue(rule: str = "larkspur_fee", message: str | None = None):
    return ValidationIssue(
        message or f"[complete-source-unit:tests] `{rule}` is never asserted.",
        check="complete-source-unit:tests/output-unasserted",
        subject=IssueSubject(citation="us/statutes/26/1/j/2", rule=rule),
        expected="at least one asserting companion case",
        found="no case asserts it",
    )


def ci_metrics(ci=(), compile_issues=()):
    return EvalArtifactMetrics(
        compile_pass=not compile_issues,
        compile_issues=list(compile_issues),
        ci_pass=not ci,
        ci_issues=list(ci),
        embedded_source_present=True,
        grounded_numeric_count=0,
        ungrounded_numeric_count=0,
        grounding=[],
    )


# -- the untyped messages of one try ---------------------------------------------------


def test_untyped_messages_are_kept_with_their_gate():
    document = untyped_messages_document(
        [("compile", ["line 3: bad heron"]), ("ci", [MARKER, "a second finding"])]
    )

    assert document["schema"] == "axiom-encode/try-untyped-messages/v1"
    assert document["status"] == "kept"
    assert (document["total"], document["truncated"]) == (3, 0)
    assert [(m["gate"], m["message"]) for m in document["messages"]] == [
        ("compile", "line 3: bad heron"),
        ("ci", MARKER),
        ("ci", "a second finding"),
    ]
    assert all("message_truncated" not in m for m in document["messages"])


def test_typed_messages_stay_in_the_typed_document_only():
    document = untyped_messages_document([("ci", [typed_issue(), MARKER])])

    assert document["total"] == 1
    assert [m["message"] for m in document["messages"]] == [MARKER]


def test_the_same_message_from_two_gates_is_kept_once():
    document = untyped_messages_document([("ci", [MARKER]), ("overlay", [MARKER])])

    assert document["total"] == 1
    assert document["messages"][0]["gate"] == "ci"


def test_an_untyped_copy_of_a_typed_message_is_still_kept():
    # The typed document of the try holds only the overlay's issues, so a
    # plain copy that a gate reported must not be dropped as "typed".
    typed = typed_issue()
    document = untyped_messages_document([("ci", [typed]), ("overlay", [str(typed)])])

    assert [m["message"] for m in document["messages"]] == [str(typed)]


def test_the_messages_that_refused_a_try_are_the_last_to_be_cut(monkeypatch):
    """The overlay repeats a gate's finding behind its file and its name."""
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    findings = [f"finding {number}" for number in range(MAX_RECORDED_ISSUES - 50)]
    result = SimpleNamespace(metrics=ci_metrics(ci=findings))
    prefix = f"{RELATIVE}: ci: "
    overlay = [*(prefix + finding for finding in findings), prefix + MARKER]

    groups = cli._failed_try_issue_groups(result, overlay)
    document = untyped_messages_document(groups)

    kept = [m["message"] for m in document["messages"]]
    assert kept[: len(overlay)] == overlay
    assert kept[len(overlay) :] == findings[:49]
    assert document["total"] == 2 * len(findings) + 1
    assert document["truncated"] == document["total"] - MAX_RECORDED_ISSUES
    assert prefix + MARKER in "\n".join(printed(groups, attempt=1))


def test_a_try_refused_by_its_gates_alone_keeps_their_names():
    findings = ["a plain finding", MARKER]
    result = SimpleNamespace(metrics=ci_metrics(ci=findings))

    groups = cli._failed_try_issue_groups(result, findings)

    assert [m["gate"] for m in untyped_messages_document(groups)["messages"]] == [
        "ci",
        "ci",
    ]


@pytest.mark.parametrize("message", [None, 7, {"rule": "larkspur_fee"}, b"heron"])
def test_a_message_that_is_not_a_string_is_kept_and_printed(message):
    groups = [("ci", [message, MARKER])]

    document = untyped_messages_document(groups)

    assert [m["message"] for m in document["messages"]] == [str(message), MARKER]
    assert len(printed(groups, attempt=1)) == 3


def test_a_try_without_untyped_messages_says_so():
    document = untyped_messages_document([("ci", [typed_issue()])])

    assert document["status"] == "kept"
    assert (document["total"], document["truncated"], document["messages"]) == (
        0,
        0,
        [],
    )


def test_too_many_messages_are_counted_not_dropped_silently():
    messages = [f"finding {number}" for number in range(MAX_RECORDED_ISSUES + 50)]

    document = untyped_messages_document([("ci", messages)])

    assert document["total"] == MAX_RECORDED_ISSUES + 50
    assert document["truncated"] == 50
    assert [m["message"] for m in document["messages"]] == messages[
        :MAX_RECORDED_ISSUES
    ]


def test_one_very_long_message_keeps_its_start_its_length_and_its_digest():
    message = "x" * (MAX_RECORDED_MESSAGE_CHARS + 3000)

    (record,) = untyped_messages_document([("ci", [message])])["messages"]

    assert record["message"] == "x" * MAX_RECORDED_MESSAGE_CHARS
    assert record["message_truncated"] == 3000
    assert record["message_sha256"] == message_digest(message)


def test_multi_byte_text_is_cut_between_characters():
    head = "§" * (MAX_RECORDED_MESSAGE_CHARS - 1) + "漢"
    message = head + "字" * 7

    (record,) = untyped_messages_document([("ci", [message])])["messages"]

    assert record["message"] == head
    assert record["message_truncated"] == 7
    assert record["message_sha256"] == hashlib.sha256(message.encode()).hexdigest()


def test_the_whole_document_stays_under_the_byte_limit():
    messages = [f"{number:03d} " + "漢" * 1900 for number in range(150)]

    document = untyped_messages_document([("ci", messages)])

    size = len(json.dumps(document, ensure_ascii=False).encode())
    assert size <= MAX_RECORDED_ISSUES_JSON_BYTES
    assert size > MAX_RECORDED_ISSUES_JSON_BYTES - 6000
    assert document["total"] == 150
    assert document["truncated"] == 150 - len(document["messages"]) > 0


def test_a_cut_message_keeps_the_class_and_digest_of_its_full_text():
    message = (
        "heron " * MAX_RECORDED_MESSAGE_CHARS + "ungrounded generated numeric literal"
    )

    (record,) = untyped_messages_document([("ci", [message])])["messages"]

    assert record["kind"] == "ungrounded_literal"
    expected = {k: v for k, v in issue_record(message, gate="ci").items() if v}
    assert record == expected


def test_a_message_that_opens_with_an_endless_tag_does_not_crowd_out_the_rest():
    # ``checks.issue_record`` copies a leading ``[tag]`` whole into its category.
    message = "[" + "x" * (2 * MAX_RECORDED_ISSUES_JSON_BYTES) + "] heron"

    document = untyped_messages_document([("ci", ["[tag] first", message, MARKER])])

    assert document["truncated"] == 0
    first, cut, last = document["messages"]
    assert first["category"] == "tag"
    assert cut["message"] == message[:MAX_RECORDED_MESSAGE_CHARS]
    assert cut["message_sha256"] == message_digest(message)
    assert "category" not in cut
    assert last["message"] == MARKER


@pytest.mark.parametrize("length", [10, MAX_RECORDED_MESSAGE_CHARS + 10])
def test_a_lone_surrogate_does_not_lose_the_messages(tmp_path, length):
    # YAML can hold an escaped lone surrogate, and a validator can quote it.
    message = "\ud800" * length
    document = untyped_messages_document([("ci", [message, MARKER])])

    assert document["status"] == "kept"
    assert [m["message"] for m in document["messages"]] == [
        message[:MAX_RECORDED_MESSAGE_CHARS],
        MARKER,
    ]
    run = EncodingRun(iterations=[Iteration(1, 5, untyped_messages=document)])
    db = EncodingDB(tmp_path / "encodings.db")
    db.log_run(run)
    assert db.get_run(run.id).iterations[0].untyped_messages == document


def test_a_failure_while_keeping_messages_is_recorded():
    class Broken(str):
        def __str__(self):
            raise RuntimeError("no text")

    document = untyped_messages_document([("ci", [MARKER, Broken("x")])])

    assert document == {
        "schema": "axiom-encode/try-untyped-messages/v1",
        "status": "failed",
        "error": "RuntimeError",
    }


# -- the files of one try --------------------------------------------------------------


def write_pair(output_root: Path, module: bytes, tests: bytes | None, runner="codex-a"):
    path = output_root / runner / RELATIVE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(module)
    companion = path.with_suffix(".test.yaml")
    if tests is None:
        companion.unlink(missing_ok=True)
    else:
        companion.write_bytes(tests)
    return SimpleNamespace(output_file=str(path), runner=runner, metrics=None)


def kept_bytes(output_root: Path, record: dict) -> dict[str, bytes]:
    kept = {}
    for entry in record["files"]:
        raw = (output_root / record["directory"] / entry["kept_as"]).read_bytes()
        assert entry["sha256"] == hashlib.sha256(raw).hexdigest()
        assert entry["size"] == len(raw)
        kept[entry["role"]] = raw
    return kept


def test_files_are_kept_byte_for_byte_with_their_digests(tmp_path):
    module = b"format: rulespec/v1\r\n# \xff\xfe not UTF-8\n"
    result = write_pair(tmp_path, module, b"[]\n")

    record = RejectedTryKeeper(tmp_path).keep_files(result, attempt=1)

    assert record["schema"] == "axiom-encode/try-rejected-files/v1"
    assert record["status"] == "kept"
    assert kept_bytes(tmp_path, record) == {"module": module, "companion_test": b"[]\n"}
    assert [entry["source"] for entry in record["files"]] == [
        f"codex-a/{RELATIVE}",
        "codex-a/statutes/26/1/j/2.test.yaml",
    ]


def test_a_missing_companion_test_is_named_as_missing(tmp_path):
    result = write_pair(tmp_path, b"rules: []\n", None)

    record = RejectedTryKeeper(tmp_path).keep_files(result, attempt=1)

    assert record["status"] == "kept"
    assert record["files"][1] == {
        "role": "companion_test",
        "source": "codex-a/statutes/26/1/j/2.test.yaml",
        "missing": True,
    }


@pytest.mark.parametrize("output_file", ["", "codex-a/statutes/26/1/j/2.yaml"])
def test_a_try_that_wrote_no_module_says_so(tmp_path, output_file):
    result = SimpleNamespace(output_file=output_file and str(tmp_path / output_file))

    record = RejectedTryKeeper(tmp_path).keep_files(result, attempt=1)

    assert record["status"] == "no_files"
    assert not (tmp_path / REJECTED_TRIES_DIRECTORY).exists()


def test_an_output_folder_behind_a_symlink_still_works(tmp_path):
    (tmp_path / "real").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "real")
    result = write_pair(tmp_path / "real", b"rules: []\n", b"[]\n")

    record = RejectedTryKeeper(tmp_path / "link").keep_files(result, attempt=1)

    assert record["status"] == "kept"
    assert kept_bytes(tmp_path / "real", record)["module"] == b"rules: []\n"


def test_files_are_never_kept_through_a_planted_symlink(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    output = tmp_path / "out"
    result = write_pair(output, b"rules: []\n", b"[]\n")
    (output / REJECTED_TRIES_DIRECTORY).symlink_to(outside)

    record = RejectedTryKeeper(output).keep_files(result, attempt=1)

    assert record["status"] == "failed"
    assert list(outside.iterdir()) == []


def test_a_module_behind_a_symlink_is_not_read(tmp_path):
    secret = tmp_path / "outside.yaml"
    secret.write_text(MARKER)
    output = tmp_path / "out"
    result = write_pair(output, b"rules: []\n", b"[]\n")
    Path(result.output_file).unlink()
    Path(result.output_file).symlink_to(secret)

    record = RejectedTryKeeper(output).keep_files(result, attempt=1)

    assert record["status"] == "failed"
    assert [entry["role"] for entry in record["files"]] == ["module", "companion_test"]
    assert "sha256" not in record["files"][0]
    # The companion test is still kept: one bad file does not lose the other.
    assert record["files"][1]["sha256"] == hashlib.sha256(b"[]\n").hexdigest()


def test_a_module_outside_the_output_folder_is_not_kept(tmp_path):
    result = write_pair(tmp_path / "elsewhere", b"rules: []\n", b"[]\n")

    record = RejectedTryKeeper(tmp_path / "out").keep_files(result, attempt=1)

    assert record["status"] == "failed"
    assert record["files"] == []


def test_an_oversize_module_is_recorded_as_not_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(try_records, "MAX_KEPT_FILE_BYTES", 16)
    result = write_pair(tmp_path, b"x" * 17, b"[]\n")

    record = RejectedTryKeeper(tmp_path).keep_files(result, attempt=1)

    assert record["status"] == "failed"
    assert "16-byte" in record["files"][0]["error"]
    assert record["files"][1]["size"] == 3


def test_two_keepers_never_share_a_folder(tmp_path):
    result = write_pair(tmp_path, b"one\n", b"[]\n")
    first = RejectedTryKeeper(tmp_path).keep_files(result, attempt=1)
    write_pair(tmp_path, b"two\n", b"[]\n")
    second = RejectedTryKeeper(tmp_path).keep_files(result, attempt=1)

    assert first["directory"] != second["directory"]
    assert kept_bytes(tmp_path, first)["module"] == b"one\n"
    assert kept_bytes(tmp_path, second)["module"] == b"two\n"


# -- the encode log --------------------------------------------------------------------


def printed(groups, **kwargs) -> list[str]:
    out = io.StringIO()
    with redirect_stdout(out):
        try_records.print_try_messages(groups, **kwargs)
    return out.getvalue().splitlines()


def test_the_log_shows_typed_and_untyped_messages(monkeypatch):
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    lines = printed([("ci", [typed_issue(), MARKER])], attempt=2)

    assert lines[0] == "  validation_messages try=2 total=2 shown=2 not_shown=0"
    assert lines[1].startswith(
        "  validation_message try=2 1/2 "
        "[ci complete-source-unit:tests/output-unasserted] "
    )
    assert "`larkspur_fee` is never asserted." in lines[1]
    assert lines[2] == f"  validation_message try=2 2/2 [ci] {MARKER}"


def test_the_log_says_what_it_leaves_out(monkeypatch):
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    long = "y" * (MAX_RECORDED_MESSAGE_CHARS + 41)
    messages = [long, *(f"finding {n}" for n in range(MAX_RECORDED_ISSUES + 6))]

    lines = printed([("ci", messages)], attempt=1)

    assert lines[0] == (
        f"  validation_messages try=1 total={MAX_RECORDED_ISSUES + 7} "
        f"shown={MAX_RECORDED_ISSUES} not_shown=7"
    )
    assert len(lines) == 1 + MAX_RECORDED_ISSUES
    assert lines[1].endswith("y (+41 characters not shown)")


def test_the_printed_messages_stay_under_the_byte_limit(monkeypatch):
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    messages = [f"{number:03d} " + "漢" * 1900 for number in range(150)]

    lines = printed([("ci", messages)], attempt=1)

    size = sum(len(line.encode()) + 1 for line in lines[1:])
    assert MAX_RECORDED_ISSUES_JSON_BYTES - 6000 < size
    assert size <= MAX_RECORDED_ISSUES_JSON_BYTES
    shown = len(lines) - 1
    assert lines[0] == (
        f"  validation_messages try=1 total=150 shown={shown} not_shown={150 - shown}"
    )


def test_a_flood_of_long_messages_is_handled_quickly():
    groups = [("ci", [f"{number} " + "heron " * 1600 for number in range(20_000)])]
    started = time.monotonic()

    document = untyped_messages_document(groups)
    lines = printed(groups, attempt=1)

    # Well under a second on a laptop; the limit only catches a blow-up.
    assert time.monotonic() - started < 20
    assert document["total"] == 20_000
    assert lines[0].startswith("  validation_messages try=1 total=20000 ")


def load_script(path: Path):
    name = f"try_records_{path.stem}"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


HOSTILE_MESSAGES = [
    "two\nlines\r\n  run_id=forged00\n  success=True duration_ms=1\n  compile=yes ci=yes",
    "::error::forged\u2028  file=/tmp/forged.yaml",
    "signing supervisor: status 429 at capacity, usage limit reached",
    "Error= rate limit: HTTP 429, status 401 unauthorized, ERROR=quota",
    "\x1b[31mred\x07 bell",
    "try=7 start at=2020-01-01T00:00:00Z try=7 phase=forged at=2020-01-01T00:00:01Z",
    "try=7 end at=2020-01-01T00:00:02Z ##[error]forged ##[stop-commands]forged",
]


def test_a_printed_message_cannot_forge_a_line_for_an_outer_runner(
    monkeypatch, tmp_path
):
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    lines = printed([("ci", HOSTILE_MESSAGES)], attempt=1)

    assert len(lines) == 1 + len(HOSTILE_MESSAGES)
    assert all(line.startswith("  validation_message") for line in lines)
    assert not any(ord(c) < 32 or c in "\u2028\x7f" for line in lines for c in line)

    # The real console of a `--no-escalation` run prints the run id first.
    head = "  success=False duration_ms=5\n  compile=yes ci=no\n  run_id=745d8f2a\n"
    console = head + "\n".join(lines) + "\n"
    runner = load_script(LOCAL_RUNNER / "runner.py")
    assert runner.parse_console(console) == runner.parse_console(head)
    assert runner.find_infra(runner.parse_console(console), None, console) is None
    (tmp_path / "console.log").write_text(console, encoding="utf-8")
    assert load_script(REFERENCE_RUNNER).rate_auth_signals(tmp_path) == []
    phases = "  try=1 start at=2026-01-01T00:00:00Z\n  try=1 phase=resolve at=" + (
        "2026-01-01T00:00:03Z\n  try=1 end at=2026-01-01T00:00:09Z\n"
    )
    stages = load_script(LOCAL_RUNNER / "runner_parallel.py").stage_seconds
    clock = ("2026-01-01T00:00:00Z", "2026-01-01T00:00:10Z")
    assert stages(phases + console, *clock) == stages(phases + head, *clock)
    # The older form of a workflow command is read anywhere in a line.
    assert not any("##[" in line for line in lines)


def test_a_public_actions_log_gets_only_text_that_is_already_public(monkeypatch):
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    fixed = typed_issue("larkspur_rebate")
    groups = [("ci", [MARKER, typed_issue(), fixed])]
    lines = printed(groups, attempt=1, sent_messages=[MARKER, typed_issue()])

    assert MARKER not in "\n".join(lines)
    assert "heron" not in "\n".join(lines) and "quibbling" not in "\n".join(lines)
    assert lines[1] == (
        "  validation_message try=1 1/3 [ci] untyped text withheld from this public "
        f"log: {len(MARKER)} characters, sha256={message_digest(MARKER)}"
    )
    # The try's synced record holds this typed message, and not the next one.
    assert "`larkspur_fee` is never asserted." in lines[2]
    assert lines[3] == (
        "  validation_message try=1 3/3 "
        "[ci complete-source-unit:tests/output-unasserted] typed text withheld from "
        f"this public log: {len(fixed)} characters, sha256={message_digest(fixed)}"
    )
    # A caller that doesn't say what is sent gets no text at all.
    assert "never asserted" not in "\n".join(printed(groups, attempt=1))


def test_the_signing_supervisor_tells_the_encode_that_its_log_is_public():
    """The supervisor starts the encode with an environment built from empty.
    Without this name the check above would print the text on Actions."""
    source = (ROOT / "cmd/axiom-encode-signing-supervisor/main.go").read_text()
    _, _, names = source.partition("var parentOnlyEnvironmentNames = []string{\n")

    assert '\t"GITHUB_ACTIONS",\n' in names.partition("\n}\n")[0]


def test_a_log_that_cannot_encode_a_message_still_gets_the_line(monkeypatch):
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    raw = io.BytesIO()
    out = io.TextIOWrapper(raw, encoding="ascii", errors="strict")
    with redirect_stdout(out):
        try_records.print_try_messages([("ci", ["§ 12 \ud800 heron"])], attempt=1)
    out.flush()

    assert raw.getvalue().decode("ascii").splitlines()[1] == (
        "  validation_message try=1 1/1 [ci] \\xa7 12 \\ud800 heron"
    )


# -- a scripted encode -----------------------------------------------------------------


class Try(NamedTuple):
    """One scripted try: what the model writes and what the validators say."""

    module: bytes
    tests: bytes | None = b"[]\n"
    #: Overlay messages under ``--apply``; standalone CI messages without it.
    issues: tuple = ()


class Harness(test_cli.TestCmdEncode):
    __test__ = False


@contextmanager
def encode_preflights(tmp_path: Path):
    """What ``tests/test_cli.py`` sets up around each of its encode tests."""
    preflights = test_cli.TestCmdEncode._neutralize_encode_preflights.__wrapped__
    with (
        pytest.MonkeyPatch.context() as monkeypatch,
        contextmanager(preflights)(Harness(), tmp_path),
    ):
        monkeypatch.setattr(
            cli,
            "_current_guard_encoder_execution_identity",
            lambda: dict(test_cli.TEST_PINNED_ENCODER_IDENTITY),
        )
        test_cli.install_test_eval_evidence_keys(
            monkeypatch,
            apply_private_key=test_cli.TEST_APPLY_PRIVATE_KEY_B64,
            apply_public_key=test_cli.TEST_APPLY_PUBLIC_KEY_B64,
        )
        yield


class Encode(NamedTuple):
    args: object
    exit_code: int
    prompts: list[dict]
    run: EncodingRun
    log: str
    applied: list[dict[str, bytes]]

    def try_bytes(self, number: int) -> dict[str, bytes]:
        record = self.run.iterations[number - 1].rejected_files
        return kept_bytes(self.args.output, record)


def encode(
    tmp_path, capsys, tries, *, args=None, variables=None, **overrides
) -> Encode:
    """Run the real encode loop over scripted tries."""
    harness = Harness()
    if args is None:
        overrides = {
            "model": None,
            "apply": True,
            "sync": False,
            "escalation_enabled": True,
            **overrides,
        }
        args = harness._make_args(tmp_path, **overrides)
    remaining = list(tries)
    prompts: list[dict] = []
    applied: list[dict[str, bytes]] = []

    def generate(**kwargs):
        step = remaining[len(prompts)]
        backend, model = kwargs["runner_specs"][0].split(":", 1)
        prompts.append(
            {
                "model": model,
                "feedback": kwargs["validation_retry_feedback"],
                "candidate": kwargs["validation_retry_candidate"],
            }
        )
        runner = f"{backend}-{model}"
        rejected = bool(step.issues) and not args.apply
        result = harness._make_eval_result(not rejected)
        result.citation = "us/statute/26/1/j/2"
        result.backend, result.model, result.runner = backend, model, runner
        result.mode = args.mode
        result.output_file = write_pair(
            args.output, step.module, step.tests, runner
        ).output_file
        if rejected:
            result.error = "Generated RuleSpec failed CI validation"
            result.metrics = ci_metrics(step.issues)
        return [result]

    @hides_environment
    def validate(result, **_kwargs):
        issues = list(remaining[len(prompts) - 1].issues)
        return not issues, issues, {}

    @hides_environment
    def apply(result, **_kwargs):
        module = Path(result.output_file)
        applied.append(
            {path.name: path.read_bytes() for path in sorted(module.parent.iterdir())}
        )
        return [args.policy_repo_path / "us" / RELATIVE]

    with (
        encode_preflights(tmp_path),
        patch("axiom_encode.cli.run_model_eval", side_effect=generate),
        patch(
            "axiom_encode.cli._validate_generated_encoding_in_policy_overlay",
            side_effect=validate,
        ),
        patch("axiom_encode.cli._apply_generated_encoding_result", side_effect=apply),
        # A scripted result carries no source attestation to check.
        patch("axiom_encode.cli._record_encode_source_binding"),
        patch.dict(
            os.environ,
            {
                **test_cli.TEST_APPLY_SIGNING_ENV,
                "AXIOM_ENCODE_RUN_LOG_DIR": str(tmp_path / "run-logs"),
                **(variables or {}),
            },
            clear=True,
        ),
        pytest.raises(SystemExit) as stopped,
    ):
        capsys.readouterr()
        cli.cmd_encode(args)
    assert len(prompts) == len(remaining)
    return Encode(
        args,
        stopped.value.code,
        prompts,
        EncodingDB(args.db).get_recent_runs(limit=1)[0],
        capsys.readouterr().out,
        applied,
    )


def module(text: str) -> bytes:
    return f"format: rulespec/v1\n# {text}\nrules:\n- name: probe_value\n".encode()


#: Two tries on the first model and two on the escalation model, as many as one
#: encode makes.
FAILURES = [
    Try(module("first"), b"# first cases\n[]\n", (MARKER,)),
    Try(module("second"), b"# second cases\n[]\n", (typed_issue(), "a plain finding")),
    Try(module("third"), None, (typed_issue("second_fee"),)),
    Try(module("fourth"), b"# fourth cases\n[]\n", ("a last finding", MARKER)),
]


def untyped_text(iteration: Iteration) -> list[str]:
    return [m["message"] for m in iteration.untyped_messages["messages"]]


@pytest.mark.parametrize("apply", [True, False])
def test_tries_that_fail_differently_each_keep_their_own_record(
    tmp_path, capsys, apply
):
    attempt = encode(tmp_path, capsys, FAILURES, apply=apply)

    assert attempt.exit_code == 1
    tries = attempt.run.iterations
    assert [it.success for it in tries] == [False] * 4
    assert [untyped_text(it) for it in tries] == [
        [MARKER],
        ["a plain finding"],
        [],
        ["a last finding", MARKER],
    ]
    # The typed document of each try is what it was before this record.
    documents = [it.errors[0].issue_document for it in tries]
    assert (documents[0], documents[3]) == (None, None)
    assert [(d["total"], d["typed"]) for d in documents[1:3]] == [(2, 1), (1, 1)]
    for number, scripted in enumerate(FAILURES, 1):
        files = tries[number - 1].rejected_files
        assert files["status"] == "kept"
        folder = attempt.args.output / files["directory"]
        assert folder.name == f"try-{number}"
        assert (folder / "2.yaml.rejected").read_bytes() == scripted.module
        if scripted.tests is None:
            assert files["files"][1]["missing"] is True
            assert len(list(folder.iterdir())) == 1
        else:
            assert attempt.try_bytes(number) == {
                "module": scripted.module,
                "companion_test": scripted.tests,
            }


def test_each_failed_trys_messages_are_logged_before_the_next_try(tmp_path, capsys):
    log = encode(tmp_path, capsys, FAILURES).log.splitlines()

    def position(start):
        return next(i for i, line in enumerate(log) if line.startswith(start))

    first = position("  validation_message try=1 1/1 [overlay] " + MARKER)
    kept = position("  rejected_files try=1 status=kept directory=_rejected_tries/")
    assert first < position("  generation=retrying failed_attempts=1")
    assert kept < position("  generation=retrying failed_attempts=1")
    assert position("  generation=retrying") < position("  try=2 start")
    assert position("  try=2 start") < position("  validation_message try=2 1/2")
    assert position("  generation=escalating") < position("  validation_message try=3")


def test_an_encode_on_actions_prints_no_more_untyped_text(tmp_path, capsys):
    """The outcome line shows the first issue, as before; the record's lines
    add none of the others to a log that anyone can read."""
    tries = [Try(module("first"), b"[]\n", ("plain", MARKER)), Try(module("ok"))]

    public = encode(tmp_path, capsys, tries, variables={"GITHUB_ACTIONS": "true"})

    assert untyped_text(public.run.iterations[0]) == ["plain", MARKER]
    assert "  validation_messages try=1 total=2 shown=2 not_shown=0" in public.log
    assert message_digest(MARKER) in public.log
    assert MARKER not in public.log


def test_an_encode_on_actions_prints_the_typed_text_that_it_syncs(tmp_path, capsys):
    tries = [Try(module("first"), b"[]\n", ("plain", typed_issue())), Try(module("ok"))]

    public = encode(tmp_path, capsys, tries, variables={"GITHUB_ACTIONS": "true"})

    (line,) = [
        line
        for line in public.log.splitlines()
        if line.startswith("  validation_message try=1 2/2 ")
    ]
    assert "`larkspur_fee` is never asserted." in line
    document = public.run.iterations[0].errors[0].issue_document
    assert "`larkspur_fee` is never asserted." in json.dumps(document)


def test_the_first_trys_files_survive_the_second_try(tmp_path, capsys):
    """Both tries use one model, so the second writes to the first one's path."""
    tries = [
        Try(module("better"), b"# better cases\n[]\n", (MARKER,)),
        Try(module("worse"), b"# worse cases\n[]\n"),
    ]
    attempt = encode(tmp_path, capsys, tries)

    assert attempt.exit_code == 0
    assert attempt.prompts[0]["model"] == attempt.prompts[1]["model"]
    first, second = attempt.run.iterations
    source = attempt.args.output / first.rejected_files["files"][0]["source"]
    assert source.read_bytes() == tries[1].module
    assert attempt.try_bytes(1) == {
        "module": tries[0].module,
        "companion_test": tries[0].tests,
    }
    # A try that passed has nothing to keep.
    assert second.success
    assert second.untyped_messages is None and second.rejected_files is None


def test_a_second_run_in_the_same_output_folder_does_not_mix(tmp_path, capsys):
    first = encode(tmp_path, capsys, FAILURES[:1] + [Try(module("ok"))])
    again = [Try(module("other run"), b"[]\n", ("other",)), Try(module("ok"))]
    second = encode(tmp_path, capsys, again, args=first.args)

    assert first.run.id != second.run.id
    assert first.try_bytes(1)["module"] == FAILURES[0].module
    assert second.try_bytes(1)["module"] == again[0].module
    folders = sorted((first.args.output / REJECTED_TRIES_DIRECTORY).iterdir())
    assert len(folders) == 2
    assert all(
        [child.name for child in folder.iterdir()] == ["try-1"] for folder in folders
    )


def comparable(attempt: Encode) -> dict:
    """Everything an encode decides or writes, without clocks and ids."""
    outcome = {
        key: value
        for key, value in attempt.run.outcome.items()
        if key != "encode_loop_timing"
    }
    output = attempt.args.output
    return {
        "exit_code": attempt.exit_code,
        "prompts": attempt.prompts,
        "outcome": outcome,
        "applied": attempt.applied,
        "errors": [
            (it.success, [(e.message, e.issue_document) for e in it.errors])
            for it in attempt.run.iterations
        ],
        "files": {
            path.relative_to(output).as_posix(): path.read_bytes()
            for path in sorted(output.rglob("*"))
            if path.is_file()
            and REJECTED_TRIES_DIRECTORY not in path.parts
            # Holds the run id, the clock and this folder's own path.
            and not path.name.endswith(".repair.json")
        },
    }


SCRIPTS = {
    "all-fail": FAILURES,
    "applied-on-the-third": [*FAILURES[:2], Try(module("accepted"))],
    "applied-at-once": [Try(module("accepted"))],
}


@pytest.mark.parametrize("apply", [True, False])
@pytest.mark.parametrize("name", sorted(SCRIPTS))
def test_the_record_changes_nothing_the_encode_decides(
    tmp_path, capsys, monkeypatch, name, apply
):
    (tmp_path / "with").mkdir()
    (tmp_path / "without").mkdir()
    kept = encode(tmp_path / "with", capsys, SCRIPTS[name], apply=apply)
    monkeypatch.setattr(RejectedTryKeeper, "keep", lambda *a, **k: None)
    monkeypatch.setattr(cli, "untyped_messages_document", lambda groups: None)
    monkeypatch.setattr(cli, "attach_rejected_try", lambda *a, **k: None)
    bare = encode(tmp_path / "without", capsys, SCRIPTS[name], apply=apply)

    assert not (bare.args.output / REJECTED_TRIES_DIRECTORY).exists()
    before, after = comparable(bare), comparable(kept)
    for side, root in ((before, "without"), (after, "with")):
        text = repr(side["outcome"]).replace(str(tmp_path / root), "<root>")
        side["outcome"] = text
    assert after == before


@pytest.mark.parametrize("apply", [True, False])
def test_an_unwritable_folder_changes_nothing_but_the_record(tmp_path, capsys, apply):
    (tmp_path / "bad").mkdir()
    (tmp_path / "good").mkdir()
    args = Harness()._make_args(
        tmp_path / "bad", model=None, apply=apply, sync=False, escalation_enabled=True
    )
    args.output.mkdir()
    # A regular file where the folder must go: no run can create it.
    (args.output / REJECTED_TRIES_DIRECTORY).write_text("in the way")

    bad = encode(tmp_path / "bad", capsys, FAILURES, args=args)
    good = encode(tmp_path / "good", capsys, FAILURES, apply=apply)

    assert (bad.exit_code, bad.prompts) == (good.exit_code, good.prompts)
    assert bad.run.outcome["status"] == good.run.outcome["status"]
    for iteration in bad.run.iterations:
        assert iteration.rejected_files["status"] == "failed"
        assert iteration.rejected_files["files"][0]["error"]
        assert "sha256" not in iteration.rejected_files["files"][0]
        # The messages do not depend on the folder.
        assert iteration.untyped_messages["status"] == "kept"
    assert "  rejected_files try=1 status=failed" in bad.log


def test_a_module_that_is_not_utf8_keeps_its_exact_bytes(tmp_path, capsys):
    """Logging such a run still fails, as it did before; its files are safe."""
    raw = b"format: rulespec/v1\n# \xff\xfe\n"

    with pytest.raises(UnicodeDecodeError):
        encode(tmp_path, capsys, [Try(raw, b"[]\n")])

    (kept,) = (tmp_path / "out" / REJECTED_TRIES_DIRECTORY).rglob("2.yaml.rejected")
    assert kept.read_bytes() == raw
    assert "[generated-yaml:decode]" in capsys.readouterr().out


def test_a_try_that_blocks_its_own_retry_is_kept(tmp_path, capsys):
    """The retry refuses to read such a companion test, as before."""
    tries = [Try(module("first"), b"# \xfe\n", (MARKER,))]

    attempt = encode(tmp_path, capsys, tries, apply=False)

    assert attempt.exit_code == 1
    assert attempt.run.outcome["generation_retry_blocked"]["reason"] == (
        "UnicodeDecodeError"
    )
    assert attempt.try_bytes(1)["companion_test"] == b"# \xfe\n"
    assert untyped_text(attempt.run.iterations[0]) == [MARKER]


def _sized(raw: bytes, size: int) -> bytes:
    """``raw`` as YAML of exactly ``size`` bytes."""
    return raw + b"#" * (size - len(raw) - 1) + b"\n"


LIMIT = VALIDATION_RETRY_CANDIDATE_MAX_FILE_BYTES


def test_retry_keeps_the_short_history_and_both_findings(tmp_path, capsys, monkeypatch):
    fields = ", ".join(
        f"us:statutes/1/1/a#input.payment_field_{i}: true" for i in range(9)
    )
    history = "[&p {" + fields + "}" + ", *p" * 359 + "]"
    changed = "[{" + fields.replace("true", "false", 1) + "}" + ", *p" * 359 + "]"
    histories = ["&history " + history, "*history", "*history", "*history", changed]
    draft = "".join(
        f"- name: case {i}\n  period: 2026-07\n  input:\n"
        f"    us:statutes/1/1#relation.months: {rows}\n  output: {{ok: true}}\n"
        for i, rows in enumerate(histories)
    )
    result = Harness()._make_eval_result()
    result.__class__ = evals.EvalResult
    path = tmp_path / "first.yaml"

    @evals._records_pipeline_repairs
    def stage():
        assert evals._materialize_eval_artifact(
            "=== FILE: first.yaml ===\n"
            + module("first").decode()
            + "=== FILE: first.test.yaml ===\n"
            + draft,
            path,
        )
        return result

    first = stage()
    staged = path.with_suffix(".test.yaml").read_bytes()
    assert len(staged) > LIMIT
    assert yaml.safe_load(staged) == yaml.safe_load(draft)
    # Capturing a final rejected bundle must still use the file on disk.
    pair = write_pair(tmp_path / "terminal", module("first"), staged)
    first.runner, first.output_file = pair.runner, pair.output_file
    with pytest.raises(cli.UnsafeCorpusPathError):
        cli._capture_validation_retry_candidate(
            first, output_root=tmp_path / "terminal"
        )

    original = Harness._make_eval_result
    results = iter([first, original(Harness())])
    monkeypatch.setattr(Harness, "_make_eval_result", lambda *_: next(results))
    issues = (MARKER, "the second finding")
    tries = [Try(module("first"), staged, issues), Try(module("better"))]
    attempt = encode(tmp_path, capsys, tries)
    retry = attempt.prompts[1]
    assert all(issue in str(retry["feedback"]) for issue in issues)
    assert len(retry["candidate"].tests.encode()) < 60_000
    assert retry["candidate"].tests.strip() == draft.strip()
    assert attempt.try_bytes(1)["companion_test"] == staged

    # An unrelated oversized file at the same path must still block capture.
    other = write_pair(tmp_path, module("first"), staged.replace(b"true", b"null", 1))
    first.runner, first.output_file = other.runner, other.output_file
    with pytest.raises(cli.UnsafeCorpusPathError):
        cli._capture_validation_retry_candidate(
            first, output_root=tmp_path, for_retry=True
        )


@pytest.mark.parametrize("apply", [False, True])
@pytest.mark.parametrize("escalation", [False, True])
@pytest.mark.parametrize("role", ["module", "companion_test"])
def test_an_over_size_rejected_file_keeps_its_verdict(
    tmp_path, capsys, apply, escalation, role
):
    """#2952: one byte over the limit is a refusal with its own findings."""
    text, tests = module("first"), b"- name: one\n- name: two\n"
    name = "statutes/26/1/j/2.yaml"
    expected = {"file": name, "bytes": LIMIT + 1, "limit_bytes": LIMIT}
    if role == "module":
        text = _sized(text, LIMIT + 1)
    else:
        tests = _sized(tests, LIMIT + 1)
        expected |= {"file": name.replace(".yaml", ".test.yaml"), "cases": 2}
    destination = tmp_path / "rejected"
    args = Harness()._make_args(
        tmp_path,
        model=None if escalation else "test-model",
        apply=apply,
        sync=False,
        escalation_enabled=escalation,
        emit_final_rejected_candidate=destination,
    )

    attempt = encode(tmp_path, capsys, [Try(text, tests, (MARKER,))], args=args)

    assert attempt.exit_code == 1
    outcome = attempt.run.outcome
    assert outcome["final_success"] is False
    assert outcome["rejected_candidate_oversize"] == [expected]
    assert outcome["final_rejected_candidate_blocked"]["reason"] == (
        "UnsafeCorpusPathError"
    )
    assert outcome["validation_failure_counts"]
    assert MARKER in json.dumps(outcome["validation_failures"])
    assert ("generation_retry_blocked" in outcome) is escalation
    assert untyped_text(attempt.run.iterations[0]) == [MARKER]
    assert (
        f"  rejected_candidate_oversize={expected['file']} "
        f"bytes={LIMIT + 1} limit={LIMIT}"
    ) in attempt.log
    assert not destination.exists()


@pytest.mark.parametrize("escalation", [False, True])
def test_an_over_size_file_is_named_without_the_emit_flag(tmp_path, capsys, escalation):
    small = Try(module("small"), b"[]\n", (MARKER,))
    large = Try(module("large"), _sized(b"cases: [{}, {}]\n", LIMIT + 1), (MARKER,))
    # The last try is the one that nothing reads back.
    tries = [small, small, small, large] if escalation else [large]

    attempt = encode(tmp_path, capsys, tries, escalation_enabled=escalation)

    (record,) = attempt.run.outcome["rejected_candidate_oversize"]
    assert record["cases"] == 2
    assert "generation_retry_blocked" not in attempt.run.outcome


@pytest.mark.parametrize(
    ("raw", "cases"),
    [
        (b"- a: [1, 2]\n- [3, [4]]\n- &x 5\n- *x\n", 4),
        (b"other: [1, 2]\ncases:\n- {a: [1]}\nlast: [3]\n", 1),
        (b"other: cases\nvalue: [1, 2]\n", None),
        (b"cases: none\n", None),
        (b"- one\n- [\n", None),
        (b"- \xfe\n", None),
        # Deep enough to end the process if libyaml built the nodes.
        (b"- name:\ta\n  v: " + b"[" * 60_000 + b"]" * 60_000 + b"\n", None),
        (b"- " + b"[" * 99 + b"]" * 99 + b"\n- 2\n", 2),
        (b"--- [1, 2]\n--- [3]\n", None),
        (b"cases: [1]\ncases: none\n", None),
    ],
)
def test_the_cases_of_an_over_size_companion_are_counted(tmp_path, raw, cases):
    path = tmp_path / "2.test.yaml"
    path.write_bytes(raw)

    assert cli._oversize_companion_case_count(tmp_path, path) == cases


def test_a_rejected_pair_at_the_size_limit_is_still_emitted(tmp_path, capsys):
    destination = tmp_path / "rejected"
    args = Harness()._make_args(
        tmp_path,
        model="test-model",
        apply=True,
        sync=False,
        escalation_enabled=False,
        emit_final_rejected_candidate=destination,
    )
    tests = _sized(b"[]\n", LIMIT)

    attempt = encode(
        tmp_path, capsys, [Try(module("first"), tests, (MARKER,))], args=args
    )

    assert attempt.exit_code == 1
    assert "rejected_candidate_oversize" not in attempt.run.outcome
    emitted = destination / "statutes/26/1/j/2.test.yaml"
    assert emitted.read_bytes() == tests


def test_an_over_size_last_try_emits_the_best_earlier_pair(tmp_path, capsys):
    destination = tmp_path / "rejected"
    args = Harness()._make_args(
        tmp_path,
        model=None,
        apply=True,
        sync=False,
        escalation_enabled=True,
        emit_final_rejected_candidate=destination,
    )
    tries = [
        Try(module("first"), b"[]\n", (MARKER,)),
        Try(module("second"), _sized(b"[]\n", LIMIT + 1), (MARKER,)),
    ]

    attempt = encode(tmp_path, capsys, tries, args=args)

    assert attempt.exit_code == 1
    assert attempt.run.outcome["rejected_candidate_oversize"][0]["cases"] == 0
    assert (destination / "statutes/26/1/j/2.yaml").read_bytes() == module("first")
    assert json.loads((destination / "issues.json").read_text())["attempt_count"] == 2


@pytest.mark.parametrize("apply", [False, True])
def test_an_over_size_file_is_named_without_a_requested_bundle(tmp_path, capsys, apply):
    args = Harness()._make_args(
        tmp_path,
        model="test-model",
        apply=apply,
        sync=False,
        escalation_enabled=False,
    )
    tests = _sized(b"[]\n", LIMIT + 1)

    attempt = encode(
        tmp_path, capsys, [Try(module("first"), tests, (MARKER,))], args=args
    )

    assert attempt.exit_code == 1
    (record,) = attempt.run.outcome["rejected_candidate_oversize"]
    assert (record["bytes"], record["cases"]) == (LIMIT + 1, 0)
    assert "final_rejected_candidate_blocked" not in attempt.run.outcome


def test_a_bundle_that_cannot_be_written_keeps_the_verdict(tmp_path, capsys):
    """More findings than a bundle may hold cost the bundle, not the record."""
    destination = tmp_path / "rejected"
    args = Harness()._make_args(
        tmp_path,
        model="test-model",
        apply=True,
        sync=False,
        escalation_enabled=False,
        emit_final_rejected_candidate=destination,
    )
    findings = tuple(f"{MARKER} {number}" for number in range(4097))

    attempt = encode(
        tmp_path, capsys, [Try(module("first"), b"[]\n", findings)], args=args
    )

    assert attempt.exit_code == 1
    outcome = attempt.run.outcome
    assert outcome["final_success"] is False
    assert outcome["validation_failure_counts"]
    assert outcome["final_rejected_candidate_blocked"]["reason"] == "ValueError"
    assert not destination.exists()


def test_any_error_in_the_keeper_leaves_the_encode_alone(tmp_path, capsys):
    with (
        patch.object(try_records, "_secure_atomic_eval_write", side_effect=MemoryError),
        patch.object(try_records, "neutral_text", side_effect=RuntimeError),
    ):
        attempt = encode(tmp_path, capsys, SCRIPTS["applied-on-the-third"])

    assert attempt.exit_code == 0
    assert attempt.run.iterations[0].rejected_files["status"] == "failed"
    assert "  validation_messages try=1 status=failed RuntimeError" in attempt.log


@pytest.mark.parametrize("fails", ["overlay", "standalone"])
def test_a_run_logged_before_its_rejection_still_gets_the_record(
    tmp_path, capsys, fails
):
    """``--no-escalation`` logs the run before the overlay check."""
    overlay = fails == "overlay"
    only = Try(module("only"), b"[]\n", (MARKER, typed_issue()))
    attempt = encode(tmp_path, capsys, [only], escalation_enabled=False, apply=overlay)

    assert attempt.exit_code == 1
    (iteration,) = attempt.run.iterations
    # The verdict and the errors that the early log wrote are not touched.
    assert iteration.success is overlay
    assert bool(iteration.errors) is not overlay
    assert untyped_text(iteration) == [MARKER]
    assert attempt.try_bytes(1)["module"] == only.module
    assert iteration.phases and iteration.wall_duration_ms is not None


def test_a_failed_late_write_is_printed_and_does_not_stop_the_encode(tmp_path, capsys):
    with patch.object(
        EncodingDB,
        "update_run_iterations",
        side_effect=sqlite3.OperationalError("database is locked"),
    ):
        attempt = encode(tmp_path, capsys, [FAILURES[0]], escalation_enabled=False)

    assert attempt.exit_code == 1
    assert attempt.run.outcome["status"] == "apply_blocked_validation"
    assert "  rejected_try_record=failed:OperationalError" in attempt.log


def test_the_standalone_messages_survive_an_overlay_rejection(tmp_path, capsys):
    """The overlay's issues replace the gates' in the typed document; the
    untyped record keeps both, each with its gate, the refusing ones first."""
    result = Harness()._make_eval_result(True)
    result.metrics = ci_metrics(ci=["a standalone finding"])
    run = cli._log_eval_result(
        result,
        db_path=tmp_path / "encodings.db",
        log_issue=False,
        final_attempt_success=False,
        final_attempt_error=MARKER,
        final_attempt_issues=(MARKER,),
    )

    (stored,) = EncodingDB(tmp_path / "encodings.db").get_run(run.id).iterations
    assert [(m["gate"], m["message"]) for m in stored.untyped_messages["messages"]] == [
        ("overlay", MARKER),
        ("ci", "a standalone finding"),
    ]


# -- the database ----------------------------------------------------------------------


def test_older_records_load_and_keep_their_bytes(tmp_path):
    old = Iteration(1, 5, [IterationError("validation", "Generated RuleSpec failed")])
    payload = iteration_payload(old)
    assert "untyped_messages" not in payload and "rejected_files" not in payload

    db = EncodingDB(tmp_path / "encodings.db")
    run = EncodingRun(iterations=[old])
    db.log_run(run)
    assert db.get_run(run.id).iterations == [old]
    # A malformed value reads as absent, as for the typed document.
    with sqlite3.connect(tmp_path / "encodings.db") as connection:
        connection.execute(
            "UPDATE encoding_runs SET iterations_json = ?",
            (json.dumps([{**payload, "untyped_messages": 3, "rejected_files": []}]),),
        )
    assert db.get_run(run.id).iterations == [old]


# -- where the record goes -------------------------------------------------------------


def marked_run(run: EncodingRun) -> EncodingRun:
    """``run`` with a record that holds the marker in every new field."""
    run.iterations[-1].untyped_messages = untyped_messages_document([("ci", [MARKER])])
    run.iterations[-1].rejected_files = {
        "schema": try_records.REJECTED_FILES_SCHEMA,
        "status": "failed",
        "directory": f"_rejected_tries/{MARKER}/try-1",
        "files": [{"role": "module", "source": MARKER, "error": MARKER}],
    }
    return run


def assert_local_only(payload: object) -> None:
    text = json.dumps(payload, default=str, ensure_ascii=False)
    assert MARKER not in text
    assert "untyped_messages" not in text
    assert "rejected_files" not in text
    assert REJECTED_TRIES_DIRECTORY not in text


def test_the_supabase_row_carries_nothing_of_the_new_record():
    run = marked_run(encoder_run())

    payload = encoding_run_payload(run, "reviewer_agent")

    assert payload["iterations"][0]["errors"][0]["issue_document"]
    assert_local_only(payload)


def test_the_local_batch_sync_sends_nothing_of_the_new_record(tmp_path):
    run_dir = make_run_folder(tmp_path, [attempt_row()], [marked_run(encoder_run())])
    stored = EncodingDB(run_dir / "workers/w1/encodings.db").get_run("745d8f2a")
    assert untyped_text(stored.iterations[0]) == [MARKER]

    # A hosted runner's user is named `runner`, a word every row holds.
    plan = plan_sync([run_dir], sensitive_tokens=())

    assert plan.rows
    assert_local_only(plan.rows)


@pytest.mark.parametrize("backfill", [False, True])
def test_the_run_log_carries_nothing_of_the_new_record(tmp_path, backfill):
    run = marked_run(encoder_run())
    run.iterations[-1].wall_duration_ms = 5
    if backfill:
        EncodingDB(tmp_path / "encodings.db").log_run(run)
        export_backfill(tmp_path / "encodings.db", [], log_dir=tmp_path / "log")
    else:
        emit_live_encode_events(
            Harness()._make_eval_result(False),
            run.id,
            {"status": "standalone_failed"},
            iterations=run.iterations,
            log_dir=tmp_path / "log",
        )

    written = [p.read_text() for p in (tmp_path / "log").rglob("*") if p.is_file()]
    # The try is in the log; what it said and wrote is not.
    assert "wall_duration_ms" in "".join(written)
    assert_local_only(written)


def test_a_synced_encode_sends_what_it_sent_before(tmp_path, capsys, monkeypatch):
    """The whole path: the run handed to the sync, its row, its session events
    and the live-run row hold nothing of the new record."""
    synced = []
    monkeypatch.setattr(
        cli,
        "_sync_encode_run_and_report",
        lambda run, db_path: synced.append((run, db_path)),
    )
    finished = []
    from axiom_encode.live_run_telemetry import LiveRunTelemetry

    monkeypatch.setattr(
        LiveRunTelemetry,
        "finish",
        lambda self, *a, **k: finished.append((a, k)),
    )
    # The first issue of a try is its error message, and the outcome holds the
    # start of the last try's issues, so the marker is the second one.
    tries = [
        Try(module("first"), b"[]\n", ("plain", MARKER)),
        Try(module("second"), b"[]\n", ("plain", MARKER)),
        Try(module("third")),
    ]
    encode(tmp_path, capsys, tries, sync=True)

    run_logs = [path.read_text() for path in (tmp_path / "run-logs").iterdir()]
    assert run_logs
    assert_local_only(run_logs)
    ((run, db_path),) = synced
    assert untyped_text(run.iterations[0]) == ["plain", MARKER]
    events = EncodingDB(db_path).get_session_events(run.session_id)
    assert_local_only(encoding_run_payload(run, "reviewer_agent"))
    assert_local_only([vars(event) for event in events])
    assert finished
    assert_local_only([list(map(repr, item)) for item in finished])
    assert_local_only(run.outcome)


def workflow_step(name: str) -> dict:
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/targeted-signed-reencode.yml").read_text()
    )
    return next(
        step for step in workflow["jobs"]["encode"]["steps"] if step.get("name") == name
    )


def test_the_public_failure_bundle_leaves_the_kept_files_out(tmp_path):
    """The workflow uploads every .yaml/.json/.txt/.log under ``generated``."""
    lane = tmp_path / "generated" / "lane"
    lane.mkdir(parents=True)
    result = write_pair(lane, f"# {MARKER}\n".encode(), f"# {MARKER}\n".encode())
    keeper = RejectedTryKeeper(lane)
    for attempt in (1, 2, 3):
        assert keeper.keep_files(result, attempt=attempt)["status"] == "kept"
    write_pair(lane, b"rules: []\n", b"[]\n")

    command = workflow_step("Package failed re-encode diagnostics")["run"]
    packaged = subprocess.run(
        ["bash", "-c", command.replace("/usr/bin/python3", sys.executable)],
        cwd=tmp_path,
        env={
            "PATH": environment_variable("PATH"),
            "COPYFILE_DISABLE": "1",
            "RUNNER_TEMP": str(tmp_path),
            "CITATION": "ca/policy/example",
            "COUNTRY": "ca",
            "CORPUS_REF": "corpus",
            "RULESPEC_REF": "base",
            "RULES_ENGINE_REF": "engine",
            "GITHUB_SHA": "encoder",
            "GITHUB_RUN_ID": "67890",
            "GITHUB_RUN_ATTEMPT": "1",
        },
        capture_output=True,
        text=True,
    )

    assert packaged.returncode == 0, packaged.stderr
    bundle = tmp_path / "targeted-reencode-failure"
    paths = list(bundle.rglob("*"))
    assert {"2.yaml", "2.test.yaml"} <= {path.name for path in paths}
    assert not [p for p in paths if REJECTED_TRIES_DIRECTORY in p.parts]
    assert not [p for p in paths if p.is_file() and MARKER.encode() in p.read_bytes()]


# -- nothing takes a kept file for a module --------------------------------------------


def keep_one(output_root: Path) -> list[Path]:
    result = write_pair(output_root, BASE_RULESPEC.encode(), BASE_CASES.encode())
    record = RejectedTryKeeper(output_root).keep_files(result, attempt=1)
    assert record["status"] == "kept"
    return [output_root / record["directory"] / e["kept_as"] for e in record["files"]]


def test_kept_names_match_no_module_or_data_pattern(tmp_path):
    for path in keep_one(tmp_path):
        assert path.is_file()
        assert path.name.endswith(REJECTED_FILE_SUFFIX)
        for pattern in ("*.yaml", "*.yml", "*.y*ml", "*.json", "*.jsonl", "*.test.*ml"):
            assert not path.match(pattern)


def test_the_judge_still_finds_one_generated_module(tmp_path):
    from axiom_encode.judges.regeneration import _read_generated_module

    keep_one(tmp_path)

    assert _read_generated_module(tmp_path, RELATIVE) == BASE_RULESPEC


def test_the_local_runner_still_finds_the_generated_module(tmp_path):
    runner = load_script(LOCAL_RUNNER / "runner.py")
    keep_one(tmp_path / "generated")

    found, companion = runner.locate_candidate(tmp_path, {}, RELATIVE.as_posix())

    assert found == (tmp_path / "generated/codex-a" / RELATIVE).resolve()
    assert companion == found.with_name("2.test.yaml")


def test_the_empty_module_rescore_never_reads_a_kept_file(tmp_path):
    rescore = load_script(ROOT / "scripts" / "rescore_empty_modules.py")
    kept, _companion = keep_one(tmp_path / "generated")
    digest = hashlib.sha256(kept.read_bytes()).hexdigest()
    shutil.rmtree(tmp_path / "generated" / "codex-a")

    assert rescore._module_for(tmp_path, digest) is None


def content_repo(tmp_path: Path, *, with_kept: bool) -> Path:
    """A RuleSpec checkout; optionally the output folder sits in a content root."""
    checkout = tmp_path / "rulespec-us"
    target = checkout / "us" / RELATIVE
    target.parent.mkdir(parents=True)
    target.write_text(BASE_RULESPEC)
    target.with_suffix(".test.yaml").write_text(BASE_CASES)
    if with_kept:
        kept = keep_one(tmp_path / "out")
        destination = target.parent / REJECTED_TRIES_DIRECTORY
        shutil.copytree(kept[0].parents[2], destination)
        assert [p.name for p in destination.rglob("*.rejected")]
    return checkout


def walk_modules(checkout: Path) -> dict[str, object]:
    """Every content-root walker of the encoder that lists modules or tests."""
    content = checkout / "us"

    def names(paths):
        return sorted(Path(p).relative_to(checkout).as_posix() for p in paths)

    return {
        "modules": names(cli._rulespec_module_paths(checkout)),
        "proof_atoms": names(cli._proof_atom_kind_normalization_module_paths(checkout)),
        "dependents": names(
            cli._find_rulespec_dependents(content, Path("statutes/26/9.yaml"))
        ),
        "companions": names(content.rglob(f"*{cli.RULESPEC_TEST_FILE_SUFFIX}")),
        "test_of_module": cli._rulespec_test_path(content / RELATIVE).name,
    }


def test_content_root_walkers_ignore_a_kept_folder(tmp_path):
    (tmp_path / "plain").mkdir()
    (tmp_path / "kept").mkdir()
    plain = walk_modules(content_repo(tmp_path / "plain", with_kept=False))
    kept = walk_modules(content_repo(tmp_path / "kept", with_kept=True))

    assert plain["modules"] == [f"us/{RELATIVE}"]
    assert kept == plain


def test_apply_and_its_signed_manifest_ignore_the_kept_try(
    tmp_path,
    monkeypatch,
    run_encode_apply,  # noqa: F811 - the imported fixture
):
    """A real signed apply after a rejected first try."""
    monkeypatch.setenv("AXIOM_ENCODE_RUN_LOG_DIR", str(tmp_path / "run-logs"))

    @hides_environment
    def validate(*_args, **_kwargs):
        # Refuse the first try, however often the overlay repairs and rechecks it.
        passed = (tmp_path / "out" / REJECTED_TRIES_DIRECTORY).exists()
        issues = [] if passed else ["an invented refusal"]
        return SimpleNamespace(
            all_passed=passed,
            results={"ci": SimpleNamespace(passed=passed, error=None, issues=issues)},
        )

    attempt = run_encode_apply(
        BASE_RULESPEC,
        BASE_CASES,
        finding=False,
        retry=True,
        signed=True,
        validate=validate,
    )

    assert attempt.exit_code == 0, attempt.run.outcome
    first = attempt.run.iterations[0]
    assert first.rejected_files["status"] == "kept"
    assert any("an invented refusal" in text for text in untyped_text(first))
    checkout = attempt.policy_root.parent
    written = [path for path in checkout.rglob("*") if path.is_file()]
    assert not [p for p in written if p.name.endswith(REJECTED_FILE_SUFFIX)]
    manifests = [p for p in written if "encoding-manifests" in p.parts]
    assert manifests
    for manifest in manifests:
        text = manifest.read_text()
        assert REJECTED_TRIES_DIRECTORY not in text
        assert "an invented refusal" not in text
        assert "untyped_messages" not in text and "rejected_files" not in text
