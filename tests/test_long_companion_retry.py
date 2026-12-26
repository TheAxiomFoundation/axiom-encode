"""A companion test with long histories gets its next try.

A law that asks for 360 monthly payments needs cases with 360 rows. The model
writes one row with a YAML anchor and the others as aliases. Staging writes every
row out, so the file on disk is larger than a prompt may be. The next prompt shows
a short form of that file; everything else reads the file itself.

Every law, name and module here is invented, and no test calls a model: answers
and findings are scripted. The retry loop, staging and the overlay are the real
ones, and so is the check that refuses an alias in a companion test.
"""

from __future__ import annotations

import os
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from typing import NamedTuple
from unittest.mock import patch

import pytest
import yaml

from axiom_encode import cli
from axiom_encode.corpus_resolver import UnsafeCorpusPathError
from axiom_encode.generalist_review_record import (
    review_content_issues,
    review_content_sha256,
)
from axiom_encode.harness import evals
from axiom_encode.harness.encoding_db import EncodingDB
from axiom_encode.repair_candidate_contract import (
    VALIDATION_RETRY_CANDIDATE_MAX_FILE_BYTES as LIMIT,
)
from axiom_encode.yaml_anchor_expansion import write_repeats_as_aliases
from tests import test_cli
from tests.test_try_records import Harness, ci_metrics, encode_preflights, write_pair

REF = "us:statutes/26/1/j/2#"
FINDINGS = ("the first finding", "the second finding")
NOTE = "are a short form of the file that was checked"
FIELDS = ("made", "on_time", "in_full", "open", "public", "full_time", "a", "b", "c")


def row(made: str = "true") -> str:
    values = (made, *("true",) * (len(FIELDS) - 1))
    return (
        "{"
        + ", ".join(f"{REF}input.{k}: {v}" for k, v in zip(FIELDS, values, strict=True))
        + "}"
    )


def history(rows: int, anchor: str) -> str:
    return f"[&{anchor} {row()}" + f", *{anchor}" * (rows - 1) + "]"


def case(name: str, months: str, paid: str = "true", more: str = "") -> str:
    return (
        f"- name: {name}\n  period: 2026-07\n  input:\n{more}"
        f"    {REF}relation.months: {months}\n  output:\n    {REF}cancelled: {paid}\n"
    )


def five_cases(rows: int = 360, more: str = "") -> str:
    """Four histories of ``rows`` months and one a month short, as a model writes."""

    return "".join(
        [
            case("all months", "&h " + history(rows, "p"), more=more),
            case("the same months", "*h"),
            case("the same months § 1", "*h"),
            case("a month short", history(rows - 1, "q"), "false"),
            case(
                "first month unpaid",
                f"[{row('false')}, &r {row()}" + ", *r" * (rows - 2) + "]",
                "false",
            ),
        ]
    )


def corrected_case(rows: int = 360) -> str:
    note = f"    {REF}input.note: 1\n"
    return case("a month short", history(rows - 1, "q"), "false", more=note)


def module(note: str, more: str = "") -> str:
    return (
        f"format: rulespec/v1\nmodule:\n  summary: {note}\nrules:\n"
        "- name: cancelled\n  kind: derived\n  entity: Person\n  dtype: Judgment\n"
        "  period: Month\n  versions:\n  - effective_from: '2026-07-01'\n"
        f"    formula: months_paid >= 360\n{more}"
    )


def answer(note: str, tests: str, more: str = "") -> str:
    return (
        f"=== FILE: 2.yaml ===\n{module(note, more)}=== FILE: 2.test.yaml ===\n{tests}"
    )


class Run(NamedTuple):
    exit_code: int
    prompts: list[str]
    #: The companion test on disk at each check, and the texts of its findings.
    checked: list[bytes]
    findings: list[list[str]]
    outcome: dict
    log: str

    def cases(self, number: int) -> dict[str, dict]:
        """The cases of check ``number`` by name; no value is an alias."""
        raw = self.checked[number - 1]
        assert b"*id0" not in raw
        return {item["name"]: item for item in yaml.safe_load(raw)}

    def shown(self, number: int) -> str:
        """The companion test that prompt ``number`` shows."""
        lines = self.prompts[number - 1].splitlines()
        start, end = (
            next(
                i
                for i, line in enumerate(lines)
                if line.startswith(f"=== {word} UNTRUSTED REJECTED CANDIDATE TESTS ")
            )
            for word in ("BEGIN", "END")
        )
        return "\n".join(lines[start + 1 : end]) + "\n"


@pytest.fixture
def encode(tmp_path, capsys):
    """Run ``encode`` with scripted answers and, for each try, scripted findings."""

    def run(answers, findings, *, after_try=None, **arguments) -> Run:
        prompts: list[str] = []
        checked: list[bytes] = []
        found: list[list[str]] = []
        args = Harness()._make_args(
            tmp_path,
            **{
                "model": None,
                "apply": False,
                "sync": False,
                "escalation_enabled": True,
                "skip_reviewers": True,
                **arguments,
            },
        )
        real_eval = evals.run_model_eval

        def model(_runner, _workspace, prompt, **_kwargs):
            prompts.append(str(prompt))
            return evals.EvalPromptResponse(
                text=answers[len(prompts) - 1], duration_ms=1
            )

        def check(*, rulespec_file, **_kwargs):
            raw = rulespec_file.with_suffix(".test.yaml").read_bytes()
            checked.append(raw)
            digest = review_content_issues(
                PurePosixPath("us/statutes/26/1/j/2.yaml"),
                rulespec_file.read_bytes(),
                raw,
                parsed_only=True,
            )
            found.append([*map(str, digest), *findings[len(prompts) - 1]])
            return ci_metrics(found[-1])

        def evaluate(**kwargs):
            results = real_eval(**kwargs)
            if after_try is not None:
                after_try(len(prompts), Path(results[0].output_file))
            return results

        with (
            encode_preflights(tmp_path),
            patch.object(evals, "_run_prompt_eval", side_effect=model),
            patch.object(evals, "evaluate_artifact", side_effect=check),
            patch("axiom_encode.cli.run_model_eval", side_effect=evaluate),
            patch("axiom_encode.cli._record_encode_source_binding"),
            patch.dict(
                os.environ,
                {
                    **test_cli.TEST_APPLY_SIGNING_ENV,
                    "AXIOM_ENCODE_RUN_LOG_DIR": str(tmp_path / "run-logs"),
                },
                clear=True,
            ),
            pytest.raises(SystemExit) as stopped,
        ):
            capsys.readouterr()
            cli.cmd_encode(args)
        record = EncodingDB(args.db).get_recent_runs(limit=1)[0]
        log = capsys.readouterr().out
        return Run(stopped.value.code, prompts, checked, found, record.outcome, log)

    return run


# -- the next try ----------------------------------------------------------------------


def test_the_next_try_gets_the_findings_and_a_short_form_of_the_checked_file(encode):
    draft = five_cases()

    run = encode([answer("first", draft), answer("second", draft)], [FINDINGS, ()])

    assert run.exit_code == 0
    assert "generation_retry_blocked" not in run.outcome
    assert len(run.checked[0]) > LIMIT
    assert all(finding in run.prompts[1] for finding in FINDINGS)
    assert NOTE in run.prompts[1] and NOTE not in run.prompts[0]
    shown = run.shown(2)
    assert len(shown.encode()) < 60_000
    assert yaml.safe_load(shown) == yaml.safe_load(run.checked[0])
    assert [*run.cases(1).values()] == yaml.safe_load(draft)
    assert run.checked[1].count(b"\n") == run.checked[0].count(b"\n")
    assert run.cases(2) == run.cases(1)
    assert run.findings[1] == []


@pytest.mark.parametrize("top_key", ["", "tests:\n"])
def test_cases_that_an_answer_leaves_out_come_back_as_they_were_checked(
    encode, top_key
):
    # Staging makes 1234 and 17500 of these, and a list of what `tests:` holds.
    draft = top_key + five_cases(
        more=f"    {REF}input.balance: 1,234\n    {REF}input.half: 35000/2\n"
    )

    run = encode(
        [answer("first", draft), answer("second", top_key + corrected_case())],
        [FINDINGS, ()],
    )

    assert run.exit_code == 0
    assert run.findings[1] == []
    before, after = run.cases(1), run.cases(2)
    assert before["all months"]["input"][f"{REF}input.balance"] == 1234
    assert before["all months"]["input"][f"{REF}input.half"] == 17500
    corrected = after.pop("a month short")
    assert corrected["input"][f"{REF}input.note"] == 1
    assert len(corrected["input"][f"{REF}relation.months"]) == 359
    del before["a month short"]
    assert after == before


@pytest.mark.parametrize("tests", ["=== FILE: 2.test.yaml ===\n[]\n", ""])
def test_an_answer_without_tests_keeps_every_case(encode, tests):
    second = f"=== FILE: 2.yaml ===\n{module('second')}{tests}"
    answers = [answer("first", five_cases()), second]

    run = encode(answers, [FINDINGS, ()])

    assert run.exit_code == 0
    assert run.findings[1] == []
    assert run.cases(2) == run.cases(1)


def test_a_file_that_the_overlay_wrote_gets_a_further_try(encode):
    # Staging escapes the section sign and the overlay does not.
    answers = [answer(note, five_cases()) for note in ("first", "second", "third")]

    run = encode(answers, [FINDINGS, ("a third finding",), ()])

    assert run.exit_code == 0
    assert run.checked[0] != run.checked[1]
    assert "a third finding" in run.prompts[2]
    assert yaml.safe_load(run.shown(3)) == yaml.safe_load(run.checked[1])


def test_the_next_try_sees_what_a_step_wrote_after_staging(encode):
    def write(number: int, output_file: Path) -> None:
        if number == 1:
            tests = output_file.with_suffix(".test.yaml")
            text = tests.read_text().replace("cancelled: true", "cancelled: false", 1)
            tests.write_text(text)

    run = encode(
        [answer("first", five_cases()), answer("second", corrected_case())],
        [FINDINGS, ()],
        after_try=write,
    )

    assert run.exit_code == 0
    assert run.cases(1)["all months"]["output"] == {f"{REF}cancelled": True}
    shown = {item["name"]: item for item in yaml.safe_load(run.shown(2))}
    assert shown["all months"]["output"] == {f"{REF}cancelled": False}
    assert run.cases(2)["all months"] == shown["all months"]


def test_an_answer_that_cannot_be_laid_over_leaves_the_checked_file(encode):
    unknown = "- name: no_such_rule\n  repair_remove: true\n"
    answers = [
        answer("first", five_cases()),
        answer("second", five_cases(), more=unknown),
        answer("third", five_cases()),
    ]

    run = encode(answers, [FINDINGS, (), ()])

    assert run.exit_code == 0
    assert run.checked[1] == run.checked[0]
    assert run.findings[1] == []


def test_a_short_companion_is_shown_as_it_is(encode):
    draft = five_cases(rows=20)

    run = encode([answer("first", draft), answer("second", draft)], [FINDINGS, ()])

    assert run.exit_code == 0
    assert NOTE not in run.prompts[1]
    assert run.shown(2).encode() == run.checked[0]


# -- the refused bundle on disk --------------------------------------------------------


def test_a_refused_bundle_never_holds_a_long_companion(encode, tmp_path):
    destination = tmp_path / "rejected"
    worse = (*FINDINGS, "a third finding")
    answers = [answer(note, five_cases()) for note in "abcd"]

    run = encode(
        answers,
        [FINDINGS, worse, worse, worse],
        emit_final_rejected_candidate=destination,
    )

    assert run.exit_code == 1
    assert len(run.prompts) == 4
    (oversize,) = run.outcome["rejected_candidate_oversize"]
    assert oversize["bytes"] == len(run.checked[3])
    blocked = run.outcome["final_rejected_candidate_blocked"]
    assert blocked["reason"] == "UnsafeCorpusPathError"
    assert not destination.exists()


def test_a_refused_bundle_holds_a_pair_that_was_checked(encode, tmp_path):
    destination = tmp_path / "rejected"
    worse = (*FINDINGS, "a third finding")
    remove = "".join(
        f"- name: {name}\n  repair_remove: true\n"
        for name in ("the same months", "the same months § 1", "first month unpaid")
    )
    answers = [answer("a", five_cases()), *(answer(n, remove) for n in "bcd")]

    run = encode(
        answers,
        [FINDINGS, worse, worse, worse],
        emit_final_rejected_candidate=destination,
    )

    assert run.exit_code == 1
    (tests,) = destination.rglob("*.test.yaml")
    assert tests.read_bytes() in run.checked[1:]
    assert len(tests.read_bytes()) <= LIMIT


# -- the capture -----------------------------------------------------------------------


def long_pair(root: Path, tests: str) -> SimpleNamespace:
    return write_pair(root, module("long").encode(), tests.encode())


def plain(rows: int, field: str = "{}") -> str:
    """Two cases with every row written out, as staging leaves them."""
    row_lines = "".join(
        f"  - {REF}input.{field.format(i % 2)}: {'x' * 1000}\n" for i in range(rows)
    )
    return f"- name: one\n  input:\n{row_lines}- name: two\n  input:\n{row_lines}"


def capture(result, root: Path, **options) -> evals.ValidationRetryCandidate:
    return cli._capture_validation_retry_candidate(result, output_root=root, **options)


def test_a_captured_candidate_holds_the_file_and_its_short_form(tmp_path):
    tests = plain(300)
    result = long_pair(tmp_path, tests)

    candidate = capture(result, tmp_path, for_retry=True)

    assert candidate.tests == tests
    assert len(candidate.prompt_tests) < 20_000
    with pytest.raises(UnsafeCorpusPathError):
        capture(result, tmp_path)


def test_a_candidate_at_the_limit_has_no_short_form(tmp_path):
    tests = plain(200)
    tests += "#" * (LIMIT - len(tests) - 1) + "\n"

    candidate = capture(long_pair(tmp_path, tests), tmp_path, for_retry=True)

    assert (candidate.tests, candidate.prompt_tests) == (tests, None)


@pytest.mark.parametrize(
    "tests",
    [
        # Every row differs, so the short form is as long as the file.
        "- name: one\n  input:\n"
        + "".join(f"  - {i}{'x' * 1000}\n" for i in range(600))
        + "  output: [{a: 1}, {a: 1}]\n",
        "# " + "x" * LIMIT + "\n- name: one\n",
        "cases: [\n" + "x, " * LIMIT,
    ],
    ids=["no equal rows", "nothing repeats", "no YAML"],
)
def test_a_long_file_without_a_short_form_blocks_the_next_try(tmp_path, tests):
    with pytest.raises(UnsafeCorpusPathError):
        capture(long_pair(tmp_path, tests), tmp_path, for_retry=True)


def test_a_file_larger_than_a_draft_may_stand_for_is_not_read(tmp_path, monkeypatch):
    tests = plain(300)
    monkeypatch.setattr(cli, "MAX_WRITTEN_OUT_BYTES", len(tests) - 1)

    with pytest.raises(UnsafeCorpusPathError):
        capture(long_pair(tmp_path, tests), tmp_path, for_retry=True)


def test_a_repair_run_hands_the_short_form_on(tmp_path):
    candidate = capture(long_pair(tmp_path, plain(300)), tmp_path, for_retry=True)
    failed = cli._FailedEncodeAttempt(
        result=SimpleNamespace(metrics=None),
        error="refused",
        candidate=candidate,
        validation_issues=FINDINGS,
        validation_issue_count=2,
    )

    _feedback, handed_on = cli._encode_validation_retry_context(
        (failed,),
        initial_retry_candidate=evals.ValidationRetryCandidate(module("old"), "[]\n"),
    )

    assert handed_on.prompt_tests == candidate.prompt_tests
    assert handed_on.tests == candidate.tests


def test_the_size_limits_count_what_the_prompt_shows():
    text = plain(300)
    short = write_repeats_as_aliases(text)

    assert evals.ValidationRetryCandidate("a", text, prompt_tests=short).tests == text
    with pytest.raises(ValueError, match="tests exceed size limit"):
        evals.ValidationRetryCandidate("a", text)
    with pytest.raises(ValueError, match="tests exceed size limit"):
        evals.ValidationRetryCandidate("a", "[]", prompt_tests="x" * (3 * LIMIT))


def test_a_candidate_holds_no_short_form_of_another_file(monkeypatch):
    text = plain(300)
    short = write_repeats_as_aliases(text)
    other = short.replace("- name: two", "- name: three")
    assert other != short

    for tests, shown in ((text, other), (text, "[]\n"), (None, short)):
        with pytest.raises(ValueError, match="not the one of its tests"):
            evals.ValidationRetryCandidate("a", tests, prompt_tests=shown)
    monkeypatch.setattr(evals, "MAX_WRITTEN_OUT_BYTES", len(text) - 1)
    with pytest.raises(ValueError, match="not the one of its tests"):
        evals.ValidationRetryCandidate("a", text, prompt_tests=short)


@pytest.mark.parametrize("rows", [2, 300], ids=["short file", "long file"])
def test_the_prompt_keeps_a_no_break_space_at_the_end(rows):
    tests = plain(rows) + "  output:\n    status: Head\u00a0\n"
    candidate = evals.ValidationRetryCandidate(
        module("first"),
        tests,
        prompt_tests=write_repeats_as_aliases(tests) if rows > 2 else None,
    )

    prompt = evals._format_validation_retry_candidate(
        candidate, target_file_name="2.yaml"
    )

    assert "    status: Head\u00a0\n=== END UNTRUSTED" in prompt


# -- the short form --------------------------------------------------------------------


def test_equal_rows_become_aliases_of_their_own_case():
    text = plain(6)

    short = write_repeats_as_aliases(text)

    assert short.count("&id") == 4
    assert short.count("*id") == 8
    assert yaml.safe_load(short) == yaml.safe_load(text)
    for item in short.split("- name: ")[1:]:
        assert yaml.safe_load("- name: " + item)


LONG_FORMS = {
    "a date in each row": five_cases().replace(
        f"{REF}input.c: true", f"{REF}input.c: 2026-07-01"
    ),
    "a date in two cases": case(
        "a", "&h " + history(360, "p"), more="    d: &d 2007-10-01\n"
    )
    + case("b", "*h", more="    d: *d\n")
    + case("c", "*h")
    + case("d", "*h"),
    "rows of a table": five_cases()
    + f"  tables:\n    Payment: [&t {{{REF}input.gross: 100}}, *t, *t]\n",
    "a period": five_cases()
    .replace("2026-07\n", "&m {start: 2026-07-01, end: 2026-07-31}\n", 1)
    .replace("period: 2026-07\n", "period: *m\n"),
}


@pytest.mark.parametrize("draft", LONG_FORMS.values(), ids=LONG_FORMS)
def test_each_case_of_the_short_form_can_be_sent_back_alone(tmp_path, draft):
    def staged(tests: str) -> str:
        path = tmp_path / "2.yaml"
        assert evals._materialize_eval_artifact(answer("draft", tests), path)
        return path.with_name("2.test.yaml").read_text()

    checked = staged(draft)
    assert len(checked) > LIMIT
    assert review_content_sha256(checked.encode(), rulespec=False)

    short = write_repeats_as_aliases(checked)

    parts = ["- name: " + part for part in short.split("- name: ")[1:]]
    assert [yaml.safe_load(part)[0] for part in parts] == yaml.safe_load(checked)
    # An answer may copy all of it: staging writes the aliases out again.
    assert staged(short) == checked


def test_values_that_are_equal_only_in_python_stay_apart():
    rows = ["{a: 1}", "{a: 1.0}", "{a: true}", "{a: '1'}", "{a: 1, b: 2}"]
    rows += ["{b: 2, a: 1}", "{a: 0.0}", "{a: -0.0}", "{a: []}", "{a: '[]'}", "{}"]
    rows += ["[a, 1]"]
    text = "- [" + ", ".join(rows + rows) + "]\n"

    short = write_repeats_as_aliases(text)

    assert short.count("&id") == short.count("*id") == len(rows) - 1
    assert repr(yaml.safe_load(short)) == repr(yaml.safe_load(text))


def test_a_date_has_no_alias():
    text = "- {d: &d 2007-10-01, r: [&r {a: *d}, *r]}\n- {d: *d, r: [&s {a: *d}, *s]}\n"

    short = write_repeats_as_aliases(text)

    assert short.count("2007-10-01") == 4
    assert short.count("*id") == 2
    assert yaml.safe_load(short) == yaml.safe_load(text)


@pytest.mark.parametrize(
    "value",
    ["{b: 1, b: 2}", "{<<: {b: 1}, c: 2}", "010", "1e5", "0x10", "1_000", "yes"],
)
def test_a_file_that_the_short_form_would_show_otherwise_has_none(value):
    assert write_repeats_as_aliases("- [{a: 1}, {a: 1}]\n- 1\n")
    assert write_repeats_as_aliases(f"- [{{a: 1}}, {{a: 1}}]\n- {value}\n") is None


def test_quotes_may_differ_in_the_short_form():
    text = (
        "- [{a: 'x', b: \"y \\xA7 1\"}, {a: x, b: 'y § 1'}, '1e5', '010', 'null', '']\n"
    )

    short = write_repeats_as_aliases(text)

    assert short.count("*id") == 1
    assert yaml.safe_load(short) == yaml.safe_load(text)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "- name: one\n- name: one\n",
        "- {a: [], b: []}\n",
        "cases:\n- [{a: 1}, {a: 1}]\n",
        "- [{a: 1}, {a: 1}\n",
        "- [{a: 2026-02-30}, {a: 1}, {a: 1}]\n",
        "- &a [*a, {b: 1}, {b: 1}]\n",
    ],
    ids=["empty", "only cases", "empty lists", "no list", "no YAML", "no date", "loop"],
)
def test_a_text_without_a_short_form(text):
    assert write_repeats_as_aliases(text) is None


def test_a_short_form_that_loads_as_other_data_is_not_used(monkeypatch):
    from axiom_encode import yaml_anchor_expansion

    text = "- [{a: 1}, {a: 1}]\n"
    make = write_repeats_as_aliases.__wrapped__
    assert make(text)
    monkeypatch.setattr(
        yaml_anchor_expansion.yaml, "dump", lambda *_, **__: "- [{a: 1}]\n"
    )
    assert make(text) is None
