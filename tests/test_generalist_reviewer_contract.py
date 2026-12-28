"""The contract of a blocking issue in the generalist reviewer prompt.

These tests hold the prompt and the verdict reader to the contract. They say
nothing about what a model does with it: that needs a replay.
"""

import json
import re
from pathlib import Path

import pytest

from axiom_encode.harness import validator_pipeline
from axiom_encode.harness.evals import generalist_review_source
from axiom_encode.harness.validator_pipeline import (
    GENERALIST_COUNTEREXAMPLE_LABELS,
    GENERALIST_REVIEWER_PROMPT,
    run_generalist_review,
)

SOURCE = "A household with four members gets a deduction of $20."
MODULE = """format: rulespec/v1
module:
  summary: A household with four members gets a deduction of $20.
rules:
  - name: deduction
    kind: derived
    entity: Household
    dtype: Money
    period: Month
    versions:
      - effective_from: '2020-01-01'
        formula: |-
          if household_size >= 4: 20 else: 0
"""


def _review(tmp_path, monkeypatch, reply: dict):
    module = tmp_path / "1.yaml"
    module.write_text(MODULE)
    prompts = []

    def reviewer(prompt, **_kwargs):
        prompts.append(prompt)
        return json.dumps(reply), 0

    monkeypatch.setattr(validator_pipeline, "run_claude_code", reviewer)
    result = run_generalist_review(
        module, review_source=generalist_review_source(SOURCE), cwd=tmp_path
    )
    assert len(prompts) == 1
    return result, prompts[0]


def test_both_forms_in_the_prompt_have_the_labels_in_order():
    form = "".join(
        rf"[^\n]*?\| {label}: <" for label in GENERALIST_COUNTEREXAMPLE_LABELS
    )
    # The form of rule A and the example value of `blocking_issues`.
    assert len(re.findall(form, GENERALIST_REVIEWER_PROMPT)) == 2


def test_the_reply_example_is_still_the_schema_of_the_reader():
    example = GENERALIST_REVIEWER_PROMPT.split("Output your review as JSON:\n")[1]
    example = example.split("\n}\n")[0] + "\n}"
    example = example.replace("<float 1-10>", "3").replace("<boolean>", "false")
    data = validator_pipeline._read_reviewer_verdict(example, "generalist-reviewer")
    assert set(data) == set(validator_pipeline._GENERALIST_REVIEW_SCHEMA)
    assert len(data["blocking_issues"]) == 1


def test_the_contract_reaches_the_reviewer(tmp_path, monkeypatch):
    result, prompt = _review(
        tmp_path, monkeypatch, {"score": 9, "passed": True, "blocking_issues": []}
    )
    assert result.passed
    for heading in ("Counterexample", "Inputs state facts", "Staff duties"):
        assert prompt.count(f"**{heading}**") == 1


@pytest.mark.parametrize(
    "strict",
    [
        # An unused condition, a copied result, a part out of sight, a duty with
        # an unsupported result, a condition written as a duty, an agency
        # mandate made into a rule: each stays blocking.
        "but that the result does not use, is missing from that result",
        "only by passing on an input that already is that result, the module does",
        "name it, take it to give what its name says, and keep the issue blocking",
        "with a result that the source contradicts or does not give",
        "is a condition on the household, also when the text writes it as a duty",
        "A module that turns it into a rule, an amount, a limit or a condition has a blocking defect",
    ],
)
def test_the_strict_sides_of_the_contract_stay_in_the_prompt(strict):
    assert GENERALIST_REVIEWER_PROMPT.count(strict) == 1


@pytest.mark.parametrize(
    "lenient",
    [
        "A module that leaves it out, or lists it as deferred, is correct in this respect",
        "A rule that only says when a worker must act in a case is not this defect",
        "An amount or a condition that the text itself sets for a person or household is a rule",
        "one that the text only tells an agency to set is not",
    ],
)
def test_the_limits_of_the_agency_mandate_rule_stay_in_the_prompt(lenient):
    assert GENERALIST_REVIEWER_PROMPT.count(lenient) == 1


CASE = (
    "deduction gives 20 to a larger household | CASE: household_size = 5 | "
    "MODULE: 20 | SOURCE REQUIRES: 0 | QUOTE: A household with four members"
)


@pytest.mark.parametrize("issue", [CASE, "the size test is wrong"])
@pytest.mark.parametrize("passed, score", [(False, 5), (True, 9)])
def test_a_blocking_issue_refuses_with_or_without_a_counterexample(
    tmp_path, monkeypatch, issue, passed, score
):
    """Fail closed: an entry that misses the form does not release the module."""
    result, _prompt = _review(
        tmp_path,
        monkeypatch,
        {"score": score, "passed": passed, "blocking_issues": [issue]},
    )
    assert not result.passed
    assert result.issues == [issue]


def test_the_parts_with_their_own_blocking_rule_say_how_they_meet_the_contract():
    """Each part below decides itself what blocks; without its sentence, rule A
    ("two readings", "an issue without a case") would decide against it."""
    from axiom_encode import reviewed_replacement_review
    from axiom_encode.harness import reviewed_readings, surrounding_context

    def words(module):
        text = Path(module.__file__).read_text(encoding="utf-8")
        return " ".join(re.sub(r'"\n\s*"', "", text).split())

    assert (
        "the points below decide what is blocking, over rules A to C; the form of "
        "a blocking issue stays that of rule A."
    ) in words(surrounding_context)
    assert "rules A to C hold for it." in words(reviewed_readings)
    assert (
        "These two findings block also when you cannot give a case (rule A)"
    ) in words(reviewed_replacement_review)
