"""The condition of a clause that opens "In the case of a member who ...".

The law, the module and the cases are made up.
"""

from __future__ import annotations

import functools

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp

CITATION = "us/statute/99/9997"
LOCAL = "us:statutes/99/9997"
OPENING = (
    "In the case of a member who is required by the Board to report the harvest of "
    "the member, and who does not report such harvest"
)
SOURCE = (
    f"(c) Special rule {OPENING}, the yearly dues of the member shall be the late "
    "dues, based on the acreage of the farm when such farm entered the register."
)
REQUIRED = "member_is_required_to_report_harvest"
REPORTED = "member_reported_harvest"
ENTERED = "farm_entered_register"
RULE = f"if {REQUIRED} and not {REPORTED}: late_dues\nelse: ordinary_dues"
MONEY = {"entity": "Person", "dtype": "Money", "unit": "USD", "period": "Year"}
FACT = {"entity": "Person", "dtype": "Boolean", "period": "Year"}


def findings(formula, dues, source=SOURCE):
    """The exception-pair findings; ``dues`` works out what the module gives."""

    module = {
        "format": "rulespec/v1",
        "module": {"source_verification": {"corpus_citation_path": CITATION}},
        "inputs": [
            *({"name": name, **FACT} for name in (REQUIRED, REPORTED, ENTERED)),
            *({"name": name, **MONEY} for name in ("late_dues", "ordinary_dues")),
        ],
        "rules": [
            {
                "name": "yearly_dues",
                "kind": "derived",
                **MONEY,
                "source": f"{CITATION}/c",
                "versions": [{"effective_from": "2020-01-01", "formula": formula}],
            }
        ],
    }
    cases = []
    for number in range(8):
        facts = dict(
            zip(
                (REQUIRED, REPORTED, ENTERED),
                map(bool, (number & 4, number & 2, number & 1)),
            )
        )
        given = {**facts, "late_dues": 90, "ordinary_dues": 40}
        cases.append(
            {
                "name": f"case {number}",
                "period": "2026",
                "input": {f"{LOCAL}#input.{k}": v for k, v in given.items()},
                "output": {f"{LOCAL}#yearly_dues": 90 if dues(**facts) else 40},
            }
        )
    profile = vp._numeric_profile_for_citation_path(CITATION)
    analysis = sc.analyze_complete_source_unit(
        yaml.safe_dump(module, sort_keys=False),
        source,
        corpus_citation_path=CITATION,
        test_cases=cases,
        extract_numeric_occurrences=functools.partial(
            vp.extract_typed_numeric_inventory_occurrences_from_text, profile=profile
        ),
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    )
    return [
        issue
        for issue in analysis.issues
        if issue.check == sc.CHECK_TESTS_EXCEPTION_PAIR_MISSING.id
    ]


def late(facts):
    return facts[REQUIRED] and not facts[REPORTED]


RULES = {
    "right": (RULE, lambda **f: late(f)),
    "ignores the opening": ("late_dues", lambda **f: True),
    "keyed on the later when": (
        f"if {ENTERED}: late_dues\nelse: ordinary_dues",
        lambda **f: f[ENTERED],
    ),
    "turned round": (
        f"if {REQUIRED} and not {REPORTED}: ordinary_dues\nelse: late_dues",
        lambda **f: not late(f),
    ),
    "half of the opening": (
        f"if {REQUIRED}: late_dues\nelse: ordinary_dues",
        lambda **f: f[REQUIRED],
    ),
}


def test_a_right_rule_passes():
    assert not findings(*RULES["right"])


@pytest.mark.parametrize("rule", ["ignores the opening", "keyed on the later when"])
def test_a_rule_without_the_opening_is_refused(rule):
    assert findings(*RULES[rule])


@pytest.mark.parametrize("rule", RULES)
def test_the_opening_is_judged_like_the_same_words_after_if(rule):
    # The check asks for a pair of cases that the fact changes, not for which way.
    plain = (
        "(c) Special rule If a member is required by the Board to report the harvest "
        "of the member, and does not report such harvest, the yearly dues of the "
        "member shall be the late dues."
    )
    formula, dues = RULES[rule]
    assert bool(findings(formula, dues)) == bool(findings(formula, dues, plain))


@pytest.mark.parametrize(
    ("clause", "condition"),
    [
        (SOURCE, OPENING),
        (
            "In the case of any plan which on May 5, 1986, allowed withdrawals, this "
            "section shall apply to the amounts (when increased by interest).",
            "In the case of any plan which on May 5, 1986, allowed withdrawals",
        ),
        (
            "In the case of a farm that holds a pension, an annuity, or a grant, the "
            "dues shall be the rate in force when the farm joined.",
            "In the case of a farm that holds a pension, an annuity, or a grant",
        ),
        (
            "In the case of a member who left, the dues shall be— (1) $5; and (2) the "
            "rate in force when the farm was sold.",
            "In the case of a member who left",
        ),
    ],
)
def test_the_opening_is_the_condition(clause, condition):
    assert sc._source_exception_condition_text(clause) == condition


@pytest.mark.parametrize(
    ("clause", "cue"),
    [
        # A later "if" is often the condition itself.
        (
            "In the case of a member who is married, this section shall apply only if "
            "a joint return is filed.",
            "if a joint",
        ),
        # Only a topic.
        (
            "In the case of a joint return, the amount shall be the sum in force when "
            "the return is filed.",
            "when the return",
        ),
        # The "when" stands in the opening, or before the result has a verb.
        (
            "In the case of a member who joined when the farm was sold, the dues shall "
            "be $5.",
            "when the farm",
        ),
        (
            "In the case of a member who left, when the farm is sold, the dues shall be "
            "$5.",
            "when the farm",
        ),
        # The opening ends at another mark than the comma before a result.
        (
            "In the case of a farm that is sold; and in any other year, the dues shall "
            "be the rate in force when the year began.",
            "when the year",
        ),
        # The part after the comma is no result of its own.
        (
            "In the case of a member who left, a former member, the rate in force when "
            "the member left.",
            "when the member",
        ),
        # A later sentence.
        (
            "The dues are $5. In the case of a member who left, the dues shall be the "
            "rate in force when the farm is sold.",
            "when the farm",
        ),
    ],
)
def test_every_other_clause_keeps_its_condition(clause, cue):
    assert sc._source_exception_condition_text(clause).startswith(cue)
