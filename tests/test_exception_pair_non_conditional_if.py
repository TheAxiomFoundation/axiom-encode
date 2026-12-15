"""An English "if" that states no condition never becomes a pair's condition.

Two closed grammatical forms of "if" state no condition on the case:

- an elliptical alternative: "until he is released or, if earlier, the date he
  reaches age 22" picks the earlier of two dates;
- a counterfactual inside a relative clause: "the amount that would apply to
  them if they were not subject to the limit" describes a hypothetical value.

The exception-pair check reads the condition region from the next real cue,
or from the whole clause when there is none. It never drops the pair
obligation itself. The sentences are constructed.
"""

from __future__ import annotations

import pytest
import yaml

from axiom_encode.checks import ValidationIssue
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp

CITATION = "us/regulation/99/9999/6"
MODULE = "us:regulations/99/9999/6"

ELLIPTICAL = (
    "A person who receives inpatient services is a patient until the person "
    "is released or, if earlier, the date the person reaches age 22."
)
COUNTERFACTUAL = (
    "A child whose limit is due to private insurance payments receives the "
    "amount that would apply if the child were not subject to the limit."
)


@pytest.mark.parametrize(
    ("text", "covered"),
    [
        pytest.param(ELLIPTICAL, "if earlier", id="elliptical-earlier"),
        pytest.param(
            "The benefit ends at release or, if later, the date of the hearing.",
            "if later",
            id="elliptical-later",
        ),
        pytest.param(
            "The amount is the State amount (or, if greater, the Federal amount).",
            "if greater",
            id="elliptical-parenthetical",
        ),
        pytest.param(
            COUNTERFACTUAL,
            "if the child were not subject to the limit",
            id="counterfactual-were",
        ),
        pytest.param(
            "The amount which would be payable if he had been a resident is paid.",
            "if he had been a resident",
            id="counterfactual-had-been",
        ),
    ],
)
def test_non_conditional_if_spans_cover_the_cue(text, covered):
    (span,) = sc._non_conditional_if_spans(text)
    assert text[span[0] : span[1]] == covered


@pytest.mark.parametrize(
    "text",
    [
        # A real condition: a preposed "if" whose word after it is not a
        # comparative followed by a comma.
        "If earlier income was reported, the agency recomputes the benefit.",
        # "if later than" compares; it is not the elliptical alternative.
        "The benefit ends on the deadline or, if later than the deadline, at release.",
        # Without "or" before it, "if earlier," is not an alternative.
        "The agency acts, if earlier, on the report.",
        # "would" without a relative clause: manual prose states a real
        # condition this way.
        "A household would be ineligible if it were over the limit.",
        # "had" as the main verb (possession) is a real condition.
        "The amount that would apply if the household had income of $100 is paid.",
        "The amount that would apply if the household had earned income is paid.",
        # "were" without "that/which ... would" before it.
        "The household is eligible if they were residents on the first day.",
        # A sentence end before the "if" closes the relative clause.
        "The amount is one that would apply. A household is eligible if they "
        "were residents.",
        # "would" in an earlier coordinate clause does not govern the "if".
        "The State pays benefits that would otherwise be paid, and a household "
        "is eligible if its members were residents on January 1.",
        # "if any" keeps its existence obligation.
        "The amount is the State amount, if any, paid to the household.",
    ],
)
def test_real_conditions_keep_their_if_cue(text):
    assert sc._non_conditional_if_spans(text) == ()


def test_condition_region_skips_elliptical_if_and_keeps_whole_clause():
    assert sc._source_exception_condition_text(ELLIPTICAL) == ELLIPTICAL


def test_condition_region_skips_cues_inside_a_counterfactual():
    # Both cues ("if" and "subject to") lie in the hypothetical.
    assert sc._source_exception_condition_text(COUNTERFACTUAL) == COUNTERFACTUAL


def test_condition_region_reads_the_next_real_cue():
    text = (
        "Children who are subject to the payment limit because of private "
        "insurance payments receive the amount that would apply to them if "
        "they were not subject to the payment limit."
    )
    assert sc._source_exception_condition_text(text).startswith(
        "subject to the payment limit because of private insurance payments"
    )
    later_real = (
        "The benefit ends at release or, if earlier, the date of the hearing, "
        "if the household requests a hearing."
    )
    assert (
        sc._source_exception_condition_text(later_real)
        == "if the household requests a hearing."
    )


@pytest.mark.parametrize(
    ("text", "region"),
    [
        (
            "The amount that would apply if they were residents is paid if the "
            "household applies.",
            "if the household applies.",
        ),
        (
            "The amount that would apply if they were residents is paid, unless "
            "the household is subject to a sanction.",
            "unless the household is subject to a sanction.",
        ),
        (
            "The amount that would apply if it were exempt, if the household "
            "applies, is paid.",
            "if the household applies, is paid.",
        ),
    ],
)
def test_counterfactual_span_ends_at_its_own_clause(text, region):
    assert sc._source_exception_condition_text(text) == region


@pytest.mark.parametrize(
    ("text", "region"),
    [
        (
            "The amount that would apply if they were residents is paid to a "
            "household subject to a sanction.",
            "subject to a sanction.",
        ),
        (
            "The amount that would apply if they were residents is paid except "
            "to a household under a sanction.",
            "except to a household under a sanction.",
        ),
    ],
)
def test_counterfactual_span_ends_at_the_main_verb(text, region):
    assert sc._source_exception_condition_text(text) == region


def _module(formula: str, inputs: dict[str, str]) -> str:
    return yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "inputs": [
                {"name": name, "entity": "Person", "dtype": dtype, "period": "Month"}
                for name, dtype in inputs.items()
            ],
            "rules": [
                {
                    "name": "considered_patient",
                    "kind": "derived",
                    "entity": "Person",
                    "dtype": "Boolean",
                    "period": "Month",
                    "source": CITATION,
                    "versions": [{"effective_from": "2025-01-01", "formula": formula}],
                }
            ],
        },
        sort_keys=False,
    )


def _case(name: str, inputs: dict[str, object], output: bool) -> dict[str, object]:
    return {
        "name": name,
        "period": "2025-01",
        "input": {f"{MODULE}#input.{key}": value for key, value in inputs.items()},
        "output": {f"{MODULE}#considered_patient": output},
    }


def _pair_findings(source: str, content: str, cases: list) -> tuple:
    analysis = sc.analyze_complete_source_unit(
        content,
        source,
        corpus_citation_path=CITATION,
        test_cases=cases,
        extract_numeric_occurrences=vp.extract_typed_numeric_inventory_occurrences_from_text,
        extract_numeric_grounding_occurrences=vp.extract_typed_numeric_occurrences_from_text,
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    )
    return tuple(
        issue
        for issue in analysis.issues
        if isinstance(issue, ValidationIssue)
        and issue.check == sc.CHECK_TESTS_EXCEPTION_PAIR_MISSING.id
    )


ELLIPTICAL_INPUTS = {"receives_inpatient_services": "Boolean"}
ELLIPTICAL_FORMULA = "receives_inpatient_services"


def test_elliptical_alternative_pair_on_the_clause_is_accepted():
    cases = [
        _case("receives", {"receives_inpatient_services": True}, True),
        _case("does_not_receive", {"receives_inpatient_services": False}, False),
    ]
    assert (
        _pair_findings(
            ELLIPTICAL, _module(ELLIPTICAL_FORMULA, ELLIPTICAL_INPUTS), cases
        )
        == ()
    )


def test_elliptical_alternative_still_needs_a_pair():
    cases = [_case("receives", {"receives_inpatient_services": True}, True)]
    (finding,) = _pair_findings(
        ELLIPTICAL, _module(ELLIPTICAL_FORMULA, ELLIPTICAL_INPUTS), cases
    )
    assert finding.found == "1 condition(s) unpaired"


def test_real_had_income_condition_still_needs_its_own_pair():
    source = (
        "A person who receives inpatient services is a patient if the person "
        "had income below the limit."
    )
    # The pair toggles only the services input, not the income condition.
    cases = [
        _case("receives", {"receives_inpatient_services": True}, True),
        _case("does_not_receive", {"receives_inpatient_services": False}, False),
    ]
    (finding,) = _pair_findings(
        source, _module(ELLIPTICAL_FORMULA, ELLIPTICAL_INPUTS), cases
    )
    assert finding.found == "1 condition(s) unpaired"


COUNTERFACTUAL_INPUTS = {"limit_due_to_private_insurance_payments": "Boolean"}
COUNTERFACTUAL_FORMULA = "limit_due_to_private_insurance_payments"


def test_counterfactual_pair_on_the_relative_clause_is_accepted():
    cases = [
        _case("due", {"limit_due_to_private_insurance_payments": True}, True),
        _case("not_due", {"limit_due_to_private_insurance_payments": False}, False),
    ]
    assert (
        _pair_findings(
            COUNTERFACTUAL,
            _module(COUNTERFACTUAL_FORMULA, COUNTERFACTUAL_INPUTS),
            cases,
        )
        == ()
    )


def test_counterfactual_still_needs_a_pair():
    cases = [_case("due", {"limit_due_to_private_insurance_payments": True}, True)]
    (finding,) = _pair_findings(
        COUNTERFACTUAL, _module(COUNTERFACTUAL_FORMULA, COUNTERFACTUAL_INPUTS), cases
    )
    assert finding.found == "1 condition(s) unpaired"


def test_counterfactual_pair_does_not_cover_a_real_trailing_condition():
    source = (
        "A child receives the amount that would apply if the child were not "
        "subject to the limit, if the child is enrolled in school."
    )
    cases = [
        _case("due", {"limit_due_to_private_insurance_payments": True}, True),
        _case("not_due", {"limit_due_to_private_insurance_payments": False}, False),
    ]
    (finding,) = _pair_findings(
        source, _module(COUNTERFACTUAL_FORMULA, COUNTERFACTUAL_INPUTS), cases
    )
    assert finding.found == "1 condition(s) unpaired"
