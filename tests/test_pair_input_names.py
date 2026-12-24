"""True names of the switched fact that the exception-pair check missed.

Made-up law and rules (#2968, #2944), each right rule next to wrong ones.
"""

from __future__ import annotations

import pytest

from axiom_encode.harness import pair_input_names as names
from axiom_encode.harness import source_completeness as sc
from tests.pair_cases import pair_finding


def _finding(law, output, formula, name, **where):
    cases = [
        ("2021", {"applied": True, name: v}, {output: v != formula.startswith("not ")})
        for v in (False, True)
    ]
    return pair_finding(law, {output: f"applied and {formula}"}, cases, **where)


@pytest.mark.parametrize(
    ("condition", "formula", "right"),
    [
        ("a beneficiary", "not is_beneficiary_under_regulation_57", True),
        # Reversed, another fact, one shared word, or no defining place.
        ("a beneficiary", "is_beneficiary_under_regulation_57", False),
        ("a beneficiary", "not is_insured_under_regulation_57", False),
        ("a covered worker", "not is_foreign_worker_under_regulation_57", False),
    ],
)
def test_a_name_may_end_in_the_place_that_defines_its_term(condition, formula, right):
    law = f"A person is entitled to a supplement unless the person is {condition}."
    name = formula.removeprefix("not ")
    assert (_finding(law, "entitled", formula, name) is None) is right


def test_a_place_that_the_sentence_contradicts_stays_in_the_name():
    name = "is_beneficiary_under_regulation_57"
    short = names._name_without_defining_place
    for place in ("regulation 58", "section 12", "reg 58", "s 57", "Part 4", "the Act"):
        assert short(name, f"unless the person is a beneficiary under {place}") is None


JOINED = "two_or_more_entitlement_periods_form_one_continuous_period"
IF_JOINED = (
    "If 2 or more entitlement periods form 1 continuous period, the days are 90."
)
VETERAN = "person_is_veteran"


@pytest.mark.parametrize(
    ("first", "second", "formula", "right"),
    [
        (IF_JOINED, "allowed", f"not {JOINED}", True),
        (IF_JOINED, "allowed", JOINED, False),
        (IF_JOINED, "allowed", f"not {VETERAN}", False),
        # The exception of (1) isn't its condition, and "refused" shows no direction.
        ("The days are 90 unless the person is a veteran.", "allowed", f"not {VETERAN}", False),
        ("If the person is a worker, except a veteran, it is 90.", "allowed", f"not {VETERAN}", False),
        ("If the person is a veteran, the days are 90.", "refused", VETERAN, False),
    ],
)  # fmt: skip
def test_a_name_may_state_the_condition_of_the_cited_paragraph(
    first, second, formula, right
):
    law = (
        f"The days are counted as follows:\n(1) {first}\n(2) For a period to which "
        f"paragraph (1) does not apply, the claim is {second}.\n"
        "(3) If the person is a veteran, the insurer is notified."
    )
    name = formula.removeprefix("not ")
    finding = _finding(law, "result", formula, name, where="7 U.S.C. 9999(a)(2)")
    assert ("`(2)" not in finding) is right


DISPUTE = (
    "Benefits shall not be paid for unemployment caused by a labor dispute. This "
    "section shall not apply if "
)
NEITHER = "individual_neither_participates_finances_nor_is_directly_interested"
PLAIN = "individual_participates_finances_or_is_directly_interested"


@pytest.mark.parametrize(
    ("formula", "right"),
    [(f"not {NEITHER}", True), (NEITHER, False), (PLAIN, True), (f"not {PLAIN}", False)],
)  # fmt: skip
def test_neither_nor_in_a_name_is_a_negation(formula, right):
    law = (
        f"{DISPUTE}the individual is not participating in, financing or directly "
        "interested in the dispute."
    )
    name = formula.removeprefix("not ")
    assert (_finding(law, "bar_applies", formula, name) is None) is right


def test_one_not_is_no_neither_for_a_second_clause():
    active = sc._source_exception_selector_active_value
    name = "neither_registered_nor_resident"
    assert active("if the person is not registered or resident", name)
    assert active("if the person is neither registered nor resident", name)
    assert not active("if the person is not registered or is a resident", name)


REFUSED = "employer_refused_to_conform_to_agreement"
HELPER = "nonconformity_precludes_labor_dispute_disqualification"


@pytest.mark.parametrize(
    ("fact", "bar", "right"),
    [(REFUSED, f"not {HELPER}", True), (REFUSED, HELPER, False), ("employer_is_insured", f"not {HELPER}", False)],
)  # fmt: skip
def test_a_helper_rule_carries_the_exception_of_its_input(fact, bar, right):
    law = f"{DISPUTE}the employer refused to conform to the agreement."
    rules = {HELPER: fact, "bar_applies": f"dispute and {bar}"}
    cases = [
        ("2021", {"dispute": True, fact: v}, {HELPER: v, "bar_applies": v == (bar == HELPER)})
        for v in (False, True)
    ]  # fmt: skip
    assert (pair_finding(law, rules, cases) is None) is right
