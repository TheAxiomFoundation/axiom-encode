"""The second read of a refusal: what would release one, and what never does.

The rule is tested with written replies. No test calls a model. All source
texts and modules are synthetic.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from axiom_encode import cli
from axiom_encode import review_second_read as second
from axiom_encode.generalist_review_chunks import ReviewSource
from axiom_encode.generalist_review_record import (
    EVIDENCE_EXPLICIT_PASSED,
    review_evidence_digests,
    review_requirement_refusal,
    review_saw_every_text,
)
from axiom_encode.harness import evals, validator_pipeline
from axiom_encode.harness.evals import GENERALIST_REVIEW_EVIDENCE_ATTR
from axiom_encode.harness.policyengine_runtime import PolicyEngineRuntime
from axiom_encode.harness.validator_pipeline import ValidationResult, ValidatorPipeline
from axiom_encode.run_log_export import _gate_events_from_metrics
from tests.environment_assertions import raising
from tests.generalist_review_fixtures import whole_review_coverage
from tests.test_evals import _test_policyengine_runtime
from tests.test_generalist_review_record import (
    APPLIED,
    PROMPT_SHA,
    build_generalist_review_record,
)
from tests.test_generalist_review_record import _evidence as _record_evidence
from tests.test_generalist_review_record import _pipeline as _review_pipeline
from tests.test_review_value_evidence import _evaluate

SOURCE = """1. Deduction. A blind person deducts $50 from
earned income. No other person takes this deduction.

RECORDS

The worker must record the deduction in the case file. If the worker does
not send the notice, the household keeps its benefit.
"""
DUTY = "The worker must record the deduction in the case file."
QUOTE = "A blind person deducts $50 from earned income."
MODULE = f"""format: rulespec/v1
module:
  summary: |-
    A blind person deducts $50 from earned income.
rules:
- name: blind_deduction
  kind: derived
  metadata:
    proof:
      atoms:
      - path: versions[0].formula
        source:
          excerpt: {DUTY}
  versions:
  - effective_from: '2026-01-01'
    formula: |-
      if blind: 50 else: 0
"""
REASONS = [
    "blind_deduction is given to a person who is not blind.",
    "The record in the case file is not encoded.",
]


def _entry(issue, verdict=second.WRONG, **changes):
    entry = {
        "issue": issue,
        "verdict": verdict,
        "source_quotes": [QUOTE],
        "duty_quote": DUTY if verdict == second.STAFF_DUTY else None,
        "why": "Because the source says so.",
    }
    return {**entry, **changes}


def _good_read():
    return [_entry(1), _entry(2, second.STAFF_DUTY)]


def _no_case(count=2):
    return (
        [{"issue": n, "result": "none", "case": None} for n in range(1, count + 1)],
        {"result": "none", "case": None},
    )


def _judge(first=None, other=None, adversary=None, **changes):
    options = {
        "reasons": REASONS,
        "source": SOURCE,
        "module": MODULE,
        **changes,
    }
    reads = {
        second.READ_REASONS: first or _good_read(),
        second.READ_SOURCE: other or _good_read(),
    }
    return second.judge(reads, adversary or _no_case(), **options)


def test_the_switch_is_off():
    assert second.REVIEW_SECOND_READ == second.MODE_OFF == "off"


def test_a_refusal_would_be_released_when_every_condition_holds():
    result = _judge()
    assert result["would_release"] is True
    assert result["stays"] == []
    assert result["reasons"] == [
        {
            "issue": 1,
            "issue_sha256": hashlib.sha256(REASONS[0].encode()).hexdigest(),
            "read_reasons": "wrong",
            "read_source": "wrong",
            "adversary": "none",
            "stays": [],
        },
        {
            "issue": 2,
            "issue_sha256": hashlib.sha256(REASONS[1].encode()).hexdigest(),
            "read_reasons": "staff_duty",
            "read_source": "staff_duty",
            "adversary": "none",
            "stays": [],
        },
    ]


def test_one_read_may_say_wrong_where_the_other_says_duty():
    assert _judge(other=[_entry(1), _entry(2)])["would_release"] is True


@pytest.mark.parametrize("read", ["first", "other"])
@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("verdict", ["right", "two_readings", "unclear"])
def test_any_other_verdict_of_either_read_keeps_the_refusal(read, index, verdict):
    entries = _good_read()
    entries[index] = _entry(index + 1, verdict)
    result = _judge(**{read: entries})
    assert result["would_release"] is False
    assert result["reasons"][index]["stays"] == [f"read_says_{verdict}"]
    assert result["reasons"][1 - index]["stays"] == []


@pytest.mark.parametrize("read", ["first", "other"])
@pytest.mark.parametrize(
    ("quotes", "code"),
    [
        ([], "no_quote"),
        (["A blind person deducts $60 from earned income."], "quote_not_in_source"),
        ([QUOTE, "No person takes this deduction."], "quote_not_in_source"),
        (["A blind person deducts ... earned income."], "quote_not_in_source"),
        (["a blind person deducts $50"], "quote_not_in_source"),
        # Too short to point at one passage, and a cut word.
        (["earned income. No"], "quote_not_in_source"),
        ([". . . ."], "quote_not_in_source"),
        (["lind person deducts $50 from"], "quote_not_in_source"),
        (["person deducts $50 from earned incom"], "quote_not_in_source"),
        ([""], "quote_not_in_source"),
    ],
)
def test_a_verdict_without_its_exact_quote_keeps_the_refusal(read, quotes, code):
    entries = _good_read()
    entries[0] = _entry(1, source_quotes=quotes)
    result = _judge(**{read: entries})
    assert result["would_release"] is False
    assert result["reasons"][0]["stays"] == [code]


def test_a_quote_is_found_across_a_line_break_of_the_source():
    entries = [
        _entry(1, source_quotes=["deducts $50 from\n  earned income"]),
        _entry(2, second.STAFF_DUTY),
    ]
    assert _judge(first=entries)["would_release"] is True


@pytest.mark.parametrize(
    ("duty", "code"),
    [
        (None, "duty_not_in_source"),
        ("", "duty_not_in_source"),
        ("The worker must record the income in the case file.", "duty_not_in_source"),
        # A piece of the sentence says nothing about the rest of it.
        ("The worker must record the deduction", "duty_not_a_whole_sentence"),
        ("must record the deduction in the case file.", "duty_not_a_whole_sentence"),
        # A sentence of the source that the module does not keep.
        ("No other person takes this deduction.", "duty_not_in_module"),
    ],
)
def test_a_duty_must_be_in_the_source_and_in_the_module(duty, code):
    entries = [_entry(1), _entry(2, second.STAFF_DUTY, duty_quote=duty)]
    result = _judge(other=entries)
    assert result["would_release"] is False
    assert result["reasons"][1]["stays"] == [code]


@pytest.mark.parametrize(
    ("source", "duty"),
    [
        (
            "The household loses its benefit unless the Department sends the notice.",
            "Department sends the notice.",
        ),
        (
            "The worker must send the notice; otherwise the household loses it.",
            "The worker must send the notice;",
        ),
        (
            "The worker must notify the U.S. Office or the household is ineligible.",
            "The worker must notify the U.S.",
        ),
        (
            "The worker sends a pre-hearing notice to the household.",
            "hearing notice to the household.",
        ),
        (
            "The worker must send the notice\n\nor the household loses its benefit.",
            "The worker must send the notice",
        ),
        (
            "The worker must send to the household:\n\nA notice.",
            "The worker must send to the household:",
        ),
        ("See Part A. Office staff send the notice.", "Office staff send the notice."),
        # What an item of a list means can stand in the words before it.
        (
            "The household is ineligible unless:\n\n(a) the worker sends the notice.",
            "the worker sends the notice.",
        ),
        (
            "The household is ineligible unless: 1. The worker sends the notice.",
            "The worker sends the notice.",
        ),
        (
            "The household is ineligible unless:\n\nThe worker sends the notice.",
            "The worker sends the notice.",
        ),
        (
            "The household is ineligible unless\n\nThe worker sends the notice.",
            "The worker sends the notice.",
        ),
        ("Send the notice today;\n\n(b) Wait for it.", "Send the notice today;"),
        (
            "The worker must send the notice within\n\n10 days or the case closes.",
            "The worker must send the notice within",
        ),
        (
            "The worker must verify income under Sec. 273.2 or the case is closed.",
            "The worker must verify income under Sec.",
        ),
        (
            "The worker must send Form No. 12 or the household loses its benefit.",
            "The worker must send Form No.",
        ),
        (
            "The worker must act under Section 273.2 or the household is ineligible.",
            "The worker must act under Section 273",
        ),
        (
            "The worker must send the notice by Dec. 31 or the case closes.",
            "The worker must send the notice by Dec.",
        ),
        (
            "The worker must send the notice under Transm. 35 or the case closes.",
            "The worker must send the notice under Transm.",
        ),
        (
            "Ineligible unless:\n\ni. The household signs.\n\nii. The worker sends it.",
            "The worker sends it.",
        ),
        (
            "Ineligible unless: a). The worker sends the notice.",
            "The worker sends the notice.",
        ),
        (
            "The worker must send the notice in Form Pkg. #35 or the case closes.",
            "The worker must send the notice in Form Pkg.",
        ),
        (
            "Ineligible unless:\n\n(1). The worker sends the notice.",
            "The worker sends the notice.",
        ),
        (
            "The case closes unless all are met (see Section 5)\n\nThe worker sends it.",
            "The worker sends it.",
        ),
        ("Notices of action\n\nThe worker sends it.", "The worker sends it."),
        ("By Form EBT The worker sends it today.", "The worker sends it today."),
        ("Ineligible in Case 35.\n\nThe worker sends it.", "The worker sends it."),
        ("Go by part b. The worker sends it today.", "The worker sends it today."),
        ("It is so. the worker sends it today.", "the worker sends it today."),
        (
            "The worker must send the notice today.\n\nor the case closes.",
            "The worker must send the notice today.",
        ),
        (
            "Loss of Benefits Unless\n\nThe worker sends the notice.",
            "The worker sends the notice.",
        ),
        (
            "The Household Loses One Month of Benefits in Each Case Listed in Section 5"
            "\n\nThe worker sends the notice.",
            "The worker sends the notice.",
        ),
        (
            "The case closes unless Ms. Smith the worker sends the notice.",
            "Smith the worker sends the notice.",
        ),
        (
            "The case closes unless\n\nthe worker sends the notice today.",
            "the worker sends the notice today.",
        ),
    ],
)
def test_a_piece_of_a_sentence_is_no_duty(source, duty):
    assert second._states_a_sentence(source, duty) is False


@pytest.mark.parametrize(
    ("source", "duty"),
    [
        (
            "NOTICES\n\nThe worker must send\nit today.",
            "The worker must send it today.",
        ),
        ("It is so. The worker must send it. Then", "The worker must send it."),
        ("It is so. The worker must send it. Then", "The worker must send it"),
        (
            "2. Notices (7 CFR 273.13)\n\nThe worker must send it in EBT.\n\nThen",
            "The worker must send it in EBT.",
        ),
        (
            "It is so.\n\nThe worker must send it.\n\n3. Then",
            "The worker must send it.",
        ),
        ("It began in 2024.\n\nThe worker must send it.", "The worker must send it."),
        (
            "He said \u201cno.\u201d The worker must send it.",
            "The worker must send it.",
        ),
    ],
)
def test_a_whole_sentence_is_a_duty(source, duty):
    assert second._states_a_sentence(source, duty) is True


def test_an_item_that_lost_its_mark_looks_like_a_sentence():
    """The limit of the marks: the reads and the third read must see the list."""

    source = "Ineligible unless:\n\nThe household signs.\n\nThe worker sends it."
    assert second._states_a_sentence(source, "The worker sends it.") is True


def test_a_dotted_leader_is_no_passage():
    assert second._spans("Total . . . . 50", ". . . .") == []
    assert second._spans("Total of the four 50", "Total of the four") == [(0, 17)]


def test_a_duty_without_its_last_mark_is_a_whole_sentence():
    entries = [_entry(1), _entry(2, second.STAFF_DUTY, duty_quote=DUTY[:-1])]
    assert _judge(first=entries)["would_release"] is True


def test_a_duty_that_the_module_keeps_nowhere_keeps_the_refusal():
    result = _judge(module=MODULE.replace(DUTY, "Something else is quoted here."))
    assert result["would_release"] is False
    assert result["reasons"][1]["stays"] == ["duty_not_in_module"]


def test_a_duty_named_only_in_a_formula_or_a_comment_is_not_kept():
    module = MODULE.replace(DUTY, "Something else is quoted here.")
    module += f"# {DUTY}\n  # note: {DUTY}\n"
    assert second.duty_texts(module) == [
        "A blind person deducts $50 from earned income.",
        "Something else is quoted here.",
    ]


def test_a_duty_is_kept_by_the_summary():
    module = f"module:\n  summary: >-\n    First words.\n    {DUTY}\nrules: []\n"
    assert second.duty_texts(module) == [f"First words. {DUTY}"]
    assert _judge(module=module)["would_release"] is True


@pytest.mark.parametrize(
    "module",
    ["", "- a list", "module: text\nrules: text", "module:\nrules:\n- text\n- {}"],
)
def test_a_module_of_another_shape_keeps_no_duty(module):
    assert second.duty_texts(module) == []


@pytest.mark.parametrize("result", ["case", "two_readings"])
def test_a_case_of_the_third_read_keeps_the_refusal(result):
    cases, other = _no_case()
    cases[1] = {"issue": 2, "result": result, "case": "A household gets 0, not 50."}
    judged = _judge(adversary=(cases, other))
    assert judged["would_release"] is False
    assert judged["stays"] == []
    assert judged["reasons"][1]["stays"] == [f"adversary_{result}"]


@pytest.mark.parametrize("result", ["case", "two_readings"])
def test_a_fault_that_no_reason_names_keeps_the_refusal(result):
    cases, _other = _no_case()
    judged = _judge(adversary=(cases, {"result": result, "case": "Another fault."}))
    assert judged["would_release"] is False
    assert judged["stays"] == [f"adversary_other_{result}"]
    assert judged["adversary_other"] == result


def test_a_review_that_stopped_early_keeps_the_refusal():
    result = _judge(review_stays=["review_not_complete"])
    assert result["would_release"] is False
    assert result["stays"] == ["review_not_complete"]


def test_no_reason_is_no_release():
    reads = {second.READ_REASONS: [], second.READ_SOURCE: []}
    result = second.judge(
        reads,
        _no_case(0),
        reasons=[],
        source=SOURCE,
        module=MODULE,
    )
    assert result["would_release"] is False


# The replies.


def _reply(entries):
    return json.dumps({"reasons": entries})


def _adversary_reply(cases, other):
    return json.dumps({"reasons": cases, "other": other})


def test_the_entries_are_read_in_the_order_of_the_reasons():
    entries = _good_read()
    assert second.read_verdicts(_reply(entries[::-1]), 2) == entries
    assert second.read_verdicts(f"```json\n{_reply(entries)}\n```", 2) == entries
    assert second.read_adversary(_adversary_reply(*_no_case()), 2) == _no_case()


@pytest.mark.parametrize(
    "reply",
    [
        "",
        "I would release it. " + _reply(_good_read()),
        json.dumps(_good_read()),
        json.dumps({"reasons": _good_read(), "passed": True}),
        json.dumps({"reasons": {}}),
        _reply(_good_read()[:1]),
        _reply([_entry(1), _entry(1)]),
        _reply([_entry(1), _entry(2, second.RIGHT), _entry(2)]),
        _reply([_entry(1), _entry(3)]),
        _reply([_entry(0), _entry(2)]),
        _reply([_entry(True), _entry(2)]),
        _reply([_entry(1), "text"]),
        _reply([_entry(1), _entry(2, "false")]),
        _reply([_entry(1), _entry(2, ["wrong"])]),
        _reply([_entry(1), _entry(2, source_quotes=QUOTE)]),
        _reply([_entry(1), _entry(2, source_quotes=[1])]),
        _reply([_entry(1), _entry(2, duty_quote=1)]),
        _reply([_entry(1), _entry(2, note="x")]),
        _reply([_entry(1), {"issue": 2, "verdict": "wrong"}]),
    ],
)
def test_a_reply_of_another_form_is_not_read(reply):
    with pytest.raises(ValueError):
        second.read_verdicts(reply, 2)


def _case(issue, result, case):
    return {"issue": issue, "result": result, "case": case}


@pytest.mark.parametrize(
    ("cases", "other"),
    [
        (_no_case()[0][:1], _no_case()[1]),
        ([_case(1, "none", None), _case(2, "no", None)], _no_case()[1]),
        # "none" beside a case, and a case without its text.
        ([_case(1, "none", None), _case(2, "none", "A case.")], _no_case()[1]),
        ([_case(1, "none", None), _case(2, "case", None)], _no_case()[1]),
        ([_case(1, "none", None), _case(2, "case", {})], _no_case()[1]),
        ([_case(1, "none", None), _case(2, ["none"], None)], _no_case()[1]),
        (_no_case()[0], None),
        (_no_case()[0], {"result": "none"}),
        (_no_case()[0], {"result": "none", "case": "A case."}),
    ],
)
def test_a_reply_of_the_third_read_of_another_form_is_not_read(cases, other):
    with pytest.raises(ValueError):
        second.read_adversary(_adversary_reply(cases, other), 2)


# The prompts.


def test_each_read_has_its_own_prompt_and_sees_every_text_whole():
    test = "- name: a_case\n"
    source, module = SOURCE + "x" * 9000 + " end", MODULE + "# " + "y" * 9000
    prompts = second.build_prompts(
        module=module, test=test, source=source, reasons=["one\n2. two", "three"]
    )
    assert list(prompts) == ["read_reasons", "read_source", "adversary"]
    assert len(set(prompts.values())) == 3
    for prompt in prompts.values():
        for text in (source, module, test.rstrip()):
            assert text in prompt
        # A list inside a reason must not add a number.
        assert "1. one 2. two\n2. three\n" in prompt
    assert "## Notes of the reviewer" not in "".join(prompts.values())
    noted = second.build_prompts(
        module="m", test=None, source="s", reasons=["r"], notes=["one\n- two"]
    )
    assert noted["adversary"].endswith("## Notes of the reviewer\n\n- one - two\n")
    assert "Notes" not in noted["read_reasons"] + noted["read_source"]
    openings = {prompt.split("---")[0] for prompt in prompts.values()}
    assert len(openings) == 3
    without = second.build_prompts(module="m", test=None, source="s", reasons=["r"])
    assert all("## Companion tests" not in prompt for prompt in without.values())


def test_no_prompt_tells_of_another_read_or_of_a_release():
    for prompt in (
        second.READ_REASONS_PROMPT,
        second.READ_SOURCE_PROMPT,
        second.ADVERSARY_PROMPT,
    ):
        lowered = prompt.lower()
        for word in ("release", "other reader", "second read", "two reads", "judges"):
            assert word not in lowered


# The collection.


def _shown(module=MODULE, test="- name: a_case\n", source=SOURCE, **changes):
    """The evidence of a review that showed the three texts whole."""

    texts = [None if text is None else text.encode() for text in (module, test, source)]
    evidence = {
        **review_evidence_digests(*texts[:2]),
        "reviewed_source_sha256": (
            None if source is None else hashlib.sha256(texts[2]).hexdigest()
        ),
        "coverage": whole_review_coverage(*texts, calls=1),
        # A refused chunked review says False here although it showed all.
        "rulespec_complete": False,
        "test_complete": False,
        "source_complete": False,
    }
    return {**evidence, **changes}


def _refusal(**changes):
    fields = {
        "passed": False,
        "score": 4.0,
        "issues": [*REASONS, "[non-blocking] A name is long."],
        "details": {"review_evidence": _shown()},
    }
    return ValidationResult("generalist-reviewer", **{**fields, **changes})


def _coverage_with(**changes):
    return {"coverage": {**_shown()["coverage"], **changes}}


@pytest.mark.parametrize(
    ("evidence", "complete"),
    [
        (_shown(), True),
        (_shown(test=None), True),
        (_shown(source=None), False),
        (_shown(coverage=None), False),
        (_shown(reviewed_rulespec_sha256="0" * 64), False),
        (_shown(reviewed_test_sha256="0" * 64), False),
        (_shown(reviewed_test_sha256=None), False),
        (_shown(reviewed_source_sha256="0" * 64), False),
        (_shown(**_coverage_with(calls_made=0)), False),
        (_shown(**_coverage_with(calls_planned=2)), False),
        (_shown(**_coverage_with(calls_planned=2, calls_made=2)), False),
        (None, False),
    ],
)
def test_the_review_must_have_shown_every_text_whole(evidence, complete):
    assert review_saw_every_text(evidence) is complete


def _review(tmp_path, monkeypatch, rules, *, refused_call, blocking=REASONS):
    """The real review of a module of ``rules`` rules, and its number of calls."""

    rule = tmp_path / "rule.yaml"
    rule.write_text(
        MODULE
        + "".join(
            f"- name: rule_{number}\n  kind: derived\n  note: {'x' * 200}\n"
            for number in range(rules)
        )
    )
    (tmp_path / "rule.test.yaml").write_text("- name: a_case\n")
    made = []

    def call(*_args, **_options):
        made.append(1)
        refused = len(made) == refused_call
        reply = {
            "score": 4.0 if refused else 9.0,
            "passed": not refused,
            "blocking_issues": blocking if refused else [],
            "non_blocking_issues": [],
            "reasoning": "Read.",
        }
        return json.dumps(reply), 0

    monkeypatch.setattr(validator_pipeline, "run_claude_code", call)
    source = ReviewSource(text=SOURCE.strip())
    review = _review_pipeline(tmp_path)._run_reviewer(
        "generalist-reviewer",
        rule,
        None,
        review_context=source.single_call_context(),
        review_source=source,
    )
    return review, len(made)


# One call, one call of the chunked path for a longer module, several calls.
@pytest.mark.parametrize(("rules", "several"), [(1, False), (30, False), (150, True)])
def test_the_real_review_says_whether_it_showed_the_whole_candidate(
    tmp_path, monkeypatch, rules, several
):
    _passed, calls = _review(tmp_path, monkeypatch, rules, refused_call=None)
    assert (calls > 1) is several
    for refused_call in {1, calls}:
        review, made = _review(tmp_path, monkeypatch, rules, refused_call=refused_call)
        assert review.passed is False
        assert made == refused_call
        shown = review_saw_every_text(review.details["review_evidence"])
        assert shown is (refused_call == calls)


@pytest.fixture
def module_file(tmp_path):
    path = tmp_path / "policies/example/deduction.yaml"
    path.parent.mkdir(parents=True)
    path.write_text(MODULE)
    path.with_name("deduction.test.yaml").write_text("- name: a_case\n")
    return path


def _collect(
    module_file, replies, review=None, returncodes=(0, 0, 0), other_evidence=False
):
    """Run the collection with one written reply for each call, in order."""

    calls = []

    def call(prompt, **options):
        index = len(calls)
        calls.append((prompt, options))
        return replies[index], returncodes[index]

    pipeline = ValidatorPipeline(
        policy_repo_path=module_file.parents[2],
        axiom_rules_path=Path("/nonexistent/axiom-rules-engine"),
        enable_oracles=False,
        local_corpus_release=None,
    )
    with patch.object(validator_pipeline, "run_claude_code", call):
        report = second.collect_review_second_read(
            pipeline,
            module_file,
            review or _refusal(),
            source_text=SOURCE,
            other_evidence=other_evidence,
        )
    return report, calls


GOOD = [_reply(_good_read()), _reply(_good_read()), _adversary_reply(*_no_case())]


@pytest.mark.parametrize("hidden", [True, False])
def test_a_blocking_reason_that_calls_itself_a_note_keeps_the_refusal(
    tmp_path, monkeypatch, module_file, hidden
):
    """It would reach neither read as a reason."""

    extra = ["[non-blocking] The $50 rule is missing."] if hidden else []
    review, _calls = _review(
        tmp_path, monkeypatch, 1, refused_call=1, blocking=[*extra, *REASONS]
    )
    report, _calls = _collect(module_file, GOOD, review)
    assert report["blocking_issue_count"] == 2
    assert report["stays"] == (["reason_not_read"] if hidden else [])
    assert report["would_release"] is not hidden


def test_three_separate_calls_go_to_claude_only(module_file):
    review = _refusal()
    before = copy.deepcopy(review)
    report, calls = _collect(module_file, GOOD, review)
    assert review == before
    assert len(calls) == 3
    assert len({prompt for prompt, _options in calls}) == 3
    for prompt, options in calls:
        assert options["claude_only"] is True
        assert options["model"] == "opus"
        assert options["effort"] == "high"
        # No reply of one read is in the prompt of another.
        assert "Because the source says so." not in prompt
        # A note is no reason: only the read that looks for faults gets it.
        assert ("A name is long." in prompt) is (prompt == calls[2][0])
    assert calls[2][0].endswith("## Notes of the reviewer\n\n- A name is long.\n")
    assert report["status"] == "collected"
    assert report["would_release"] is True
    assert report["blocking_issue_count"] == 2
    assert (report["model"], report["effort"]) == ("opus", "high")
    assert report["prompts_sha256"] == second.PROMPTS_SHA256
    logged = second.run_log_attrs(report)["second_read"]
    for name in ("model", "effort", "prompts_sha256"):
        assert logged[name] == report[name]
    assert report["prompt_sha256"] == {
        name: hashlib.sha256(prompt.encode()).hexdigest()
        for name, (prompt, _options) in zip(
            ("read_reasons", "read_source", "adversary"), calls, strict=True
        )
    }
    assert report["replies"]["read_source"] == _good_read()
    assert report["replies"]["adversary"]["other"] == {"result": "none", "case": None}


@pytest.mark.parametrize("failed", [0, 1, 2])
def test_a_call_that_fails_keeps_the_refusal(module_file, failed):
    codes = [0, 0, 0]
    codes[failed] = 1
    report, calls = _collect(module_file, GOOD, returncodes=codes)
    assert len(calls) == failed + 1
    assert report["status"] == "not_collected"
    assert report["reason"] == "read_failed"
    names = ("read_reasons", "read_source", "adversary")
    assert report["read"] == names[failed]
    # What the earlier reads said is kept, also in the run log.
    verdicts = {name: ["wrong", "staff_duty"] for name in names[:failed]}
    assert report["verdicts"] == verdicts
    assert second.run_log_attrs(report)["second_read"]["verdicts"] == verdicts
    assert report["would_release"] is False


@pytest.mark.parametrize("unreadable", [0, 1, 2])
def test_a_reply_that_cannot_be_read_keeps_the_refusal(module_file, unreadable):
    replies = list(GOOD)
    replies[unreadable] = '{"passed": true, "score": 9}'
    report, _calls = _collect(module_file, replies)
    assert report["reason"] == "reply_not_readable"
    assert report["would_release"] is False


@pytest.mark.parametrize(
    ("changes", "other_evidence", "code"),
    [
        ({"details": {}}, False, "review_not_complete"),
        ({}, True, "reviewer_had_other_evidence"),
        (
            {
                "issues": [
                    *REASONS,
                    "reviewer_score_below_pass_threshold: a real fault",
                ]
            },
            False,
            "reason_not_read",
        ),
    ],
)
def test_the_review_itself_can_keep_the_refusal(
    module_file, changes, other_evidence, code
):
    report, _calls = _collect(
        module_file, GOOD, _refusal(**changes), other_evidence=other_evidence
    )
    assert report["status"] == "collected"
    assert report["stays"] == [code]
    assert report["would_release"] is False


@pytest.mark.parametrize(
    "changes",
    [
        {"passed": True, "score": 9.0},
        {"score": None},
        {"issues": []},
        {"issues": ["[non-blocking] A name is long."]},
        {
            "issues": [
                "reviewer_score_below_pass_threshold: score 6.0/10 is below 7.0",
            ]
        },
    ],
)
def test_without_a_readable_refusal_no_call_is_made(module_file, changes):
    report, calls = _collect(module_file, GOOD, _refusal(**changes))
    assert report is None
    assert calls == []


def test_an_error_of_the_collection_is_only_a_record(module_file):
    # Two replies for three calls: the third call raises.
    report, _calls = _collect(module_file, GOOD[:2])
    assert report["reason"] == "collector_error"
    assert report["detail"] == "IndexError"
    assert report["would_release"] is False


def test_a_prompt_that_no_call_can_carry_is_not_sent(module_file):
    with patch.object(second, "MAX_PROMPT_BYTES", 100):
        report, calls = _collect(module_file, GOOD)
    assert calls == []
    assert report["reason"] == "prompt_too_large"
    assert report["would_release"] is False


def test_a_reply_that_no_record_can_hold_is_not_kept(module_file):
    replies = [GOOD[0].replace("Because", "\\ud800"), *GOOD[1:]]
    report, _calls = _collect(module_file, replies)
    assert report["reason"] == "collector_error"
    assert report["would_release"] is False


# The Claude-only call.


@pytest.mark.parametrize("missing", ["error", "local"])
def test_a_claude_only_call_never_falls_back_to_codex(tmp_path, monkeypatch, missing):
    monkeypatch.setenv("AXIOM_ENCODE_REVIEWER_CLI", "codex")
    if missing == "local":
        monkeypatch.setattr(
            validator_pipeline, "_local_reviewer_context_active", lambda: True
        )
        monkeypatch.setattr(
            validator_pipeline, "_resolve_local_reviewer_executable", lambda _name: None
        )

    # As a program that is not there; a plain fake would show the environment.
    monkeypatch.setattr(
        validator_pipeline,
        "_run_subprocess_with_idle_timeout",
        MagicMock(side_effect=raising(FileNotFoundError("claude"))),
    )
    with patch.object(validator_pipeline, "_run_codex_reviewer_cli") as codex:
        output, returncode = validator_pipeline.run_claude_code(
            "read this", cwd=tmp_path, claude_only=True
        )
        codex.assert_not_called()
        assert returncode == 1
        assert output.startswith("reviewer_unavailable")
        validator_pipeline.run_claude_code("review this", cwd=tmp_path)
        codex.assert_called_once()


def test_the_effort_is_passed_only_when_it_is_given(tmp_path, monkeypatch):
    monkeypatch.setenv("AXIOM_ENCODE_REVIEWER_CLI", "codex")
    done = validator_pipeline._SubprocessRunResult(output="{}", returncode=0)
    with patch.object(
        validator_pipeline, "_run_subprocess_with_idle_timeout", return_value=done
    ) as run:
        validator_pipeline.run_claude_code(
            "read", cwd=tmp_path, claude_only=True, effort="high"
        )
        command = run.call_args.args[0]
        assert command[0] == "claude"
        assert command[command.index("--effort") + 1] == "high"
        validator_pipeline.run_claude_code("read", cwd=tmp_path, claude_only=True)
        assert "--effort" not in run.call_args.args[0]


# The eval path.


REPORT = {
    "schema": second.SCHEMA,
    "status": "collected",
    "blocking_issue_count": 2,
    "prompt_sha256": {"read_reasons": "a" * 64},
    "would_release": True,
    "stays": [],
    "adversary_other": "none",
    "reasons": [{"issue": 1, "issue_sha256": "b" * 64, "stays": []}],
    "replies": {"read_reasons": [{"why": "words of a reply"}]},
}


def _review_event(metrics):
    (event,) = [
        event
        for event in _gate_events_from_metrics(metrics)
        if event["stage"] == "gate.review"
    ]
    return event


def test_the_eval_path_makes_no_call_while_the_switch_is_off(tmp_path):
    with patch.object(second, "collect_review_second_read") as collect:
        metrics = _evaluate(tmp_path, _refusal())
    collect.assert_not_called()
    assert not hasattr(metrics, second.METRICS_ATTR)
    assert "second_read" not in _review_event(metrics)["attrs"]


@pytest.mark.parametrize("would_release", [True, False])
def test_a_report_changes_no_verdict_and_no_persisted_shape(
    tmp_path, monkeypatch, would_release
):
    base = asdict(_evaluate(tmp_path / "off", _refusal()))
    monkeypatch.setattr(second, "REVIEW_SECOND_READ", second.MODE_REPORT)
    report = {**REPORT, "would_release": would_release}
    seen = []

    def collect(pipeline, rules_file, review, *, source_text, other_evidence):
        # The staged module that the engine can resolve, not the candidate.
        assert rules_file.is_relative_to(pipeline.policy_repo_path)
        assert other_evidence is False
        seen.append((review.score, source_text))
        return report

    monkeypatch.setattr(second, "collect_review_second_read", collect)
    metrics = _evaluate(tmp_path / "on", _refusal())
    assert seen == [(4.0, "The amount is $1,000.")]
    assert asdict(metrics) == base
    assert metrics.generalist_review_pass is False
    assert getattr(metrics, second.METRICS_ATTR) == report

    event = _review_event(metrics)
    assert event["status"] == "failed"
    assert event["attrs"]["second_read"] == {
        "mode": "report",
        "released": False,
        "status": "collected",
        "would_release": would_release,
        "stays": [],
        "adversary_other": "none",
        "prompt_sha256": REPORT["prompt_sha256"],
        "reasons": REPORT["reasons"],
    }
    assert "words of a reply" not in str(event)


@pytest.mark.parametrize("replies", [GOOD, ["no JSON"] * 3, []])
def test_the_collection_itself_changes_nothing_in_the_eval(
    tmp_path, monkeypatch, replies
):
    """The real collection behind the eval path, with written replies only."""

    base = asdict(_evaluate(tmp_path / "off", _refusal()))
    monkeypatch.setattr(second, "REVIEW_SECOND_READ", second.MODE_REPORT)
    left = list(replies)
    monkeypatch.setattr(
        validator_pipeline, "run_claude_code", lambda *_a, **_k: (left.pop(0), 0)
    )
    metrics = _evaluate(tmp_path / "on", _refusal())
    assert asdict(metrics) == base
    report = getattr(metrics, second.METRICS_ATTR)
    assert report["status"] == ("collected" if replies is GOOD else "not_collected")
    event = _review_event(metrics)
    assert event["status"] == "failed"
    assert event["attrs"]["second_read"]["released"] is False
    assert "Because the source says so." not in str(event)


@pytest.mark.parametrize("evidence", ["advisory", "oracle"])
def test_the_collection_is_told_of_evidence_beside_the_texts(
    tmp_path, monkeypatch, evidence
):
    monkeypatch.setattr(second, "REVIEW_SECOND_READ", second.MODE_REPORT)
    seen = []

    def collect(*_args, other_evidence, **_options):
        seen.append(other_evidence)

    monkeypatch.setattr(second, "collect_review_second_read", collect)
    if evidence == "advisory":
        monkeypatch.setattr(evals, "advisory_review_context", lambda *_a, **_k: "Text.")
        _evaluate(tmp_path, _refusal())
    else:
        oracle = ValidationResult("policyengine", passed=False, score=0.2)
        with (
            patch.object(ValidatorPipeline, "_run_policyengine", return_value=oracle),
            patch.object(PolicyEngineRuntime, "assert_matches_rulespec_root"),
        ):
            _evaluate(
                tmp_path,
                _refusal(),
                oracle="policyengine",
                policyengine_runtime=_test_policyengine_runtime(),
            )
    assert seen == [True]


@pytest.mark.parametrize(
    ("report", "released"),
    [
        (REPORT, True),
        ({**REPORT, "would_release": False}, False),
        ({**REPORT, "would_release": "yes"}, False),
        ({**REPORT, "status": "not_collected"}, False),
        (None, False),
    ],
)
def test_only_the_release_position_turns_a_refusal_into_a_pass(
    tmp_path, monkeypatch, report, released
):
    monkeypatch.setattr(second, "REVIEW_SECOND_READ", second.MODE_RELEASE)
    monkeypatch.setattr(
        second, "collect_review_second_read", lambda *_args, **_options: report
    )
    review = _refusal()
    metrics = _evaluate(tmp_path, review)
    assert metrics.generalist_review_pass is released
    # The reviewer's own words and score stay as they were.
    assert metrics.generalist_review_score == 4.0
    assert metrics.generalist_review_issues == review.issues
    assert review.passed is False


@pytest.mark.parametrize("mode", ["off", "report", "RELEASE", "on", "", None, True])
def test_no_other_position_releases(monkeypatch, mode):
    monkeypatch.setattr(second, "REVIEW_SECOND_READ", mode)
    assert second.releases_refusal(REPORT) is False


def test_the_run_log_keeps_nothing_of_a_report_that_is_none():
    assert second.run_log_attrs(None) == {}


@pytest.mark.parametrize("explicit", [True, False])
@pytest.mark.parametrize("score", [4.0, 8.5])
def test_the_signed_review_record_keeps_a_released_refusal(
    monkeypatch, explicit, score
):
    """Also when the reviewer wrote ``passed: true`` beside blocking issues."""

    metrics = SimpleNamespace(
        generalist_review_pass=True,
        generalist_review_score=score,
        generalist_review_issues=REASONS,
        generalist_review_prompt_sha256=PROMPT_SHA,
    )
    evidence = _record_evidence(**{EVIDENCE_EXPLICIT_PASSED: explicit})
    setattr(metrics, GENERALIST_REVIEW_EVIDENCE_ATTR, evidence)
    setattr(metrics, second.METRICS_ATTR, REPORT)

    def status():
        record = build_generalist_review_record(
            cli._encode_generalist_review_state(
                SimpleNamespace(metrics=metrics), skipped_by_flag=False, required=True
            ),
            APPLIED,
        )
        return record["status"], review_requirement_refusal(record) is None

    monkeypatch.setattr(second, "REVIEW_SECOND_READ", second.MODE_RELEASE)
    assert status() == ("failed", False)
    # In the other positions the record reads the metric, as before.
    monkeypatch.setattr(second, "REVIEW_SECOND_READ", second.MODE_REPORT)
    passes = explicit and score > 7
    assert status() == (("passed", True) if passes else ("unavailable", False))
