"""One shared word doesn't credit a fact beside the one that the condition names.

Made-up law and rules (#2862). Each sentence has a right rule and wrong ones.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from axiom_encode.harness import pair_named_fact as named
from tests.pair_cases import pair_finding

TRUST = (
    "The credit of a trust is 5 percent of the income of the trust. No credit shall "
    "be allowed if the trust is a covered trust."
)
LET = "A person is entitled to the allowance unless the dwelling is let to a tenant."


def _credit(formula, switched, *others):
    """Two cases on 1,000 of income that differ in ``switched``."""

    facts = {"trust_income": 1000, **dict.fromkeys(others, False)}
    cases = [
        ("2021", {**facts, switched: value}, {"credit": 0 if value else 50})
        for value in (False, True)
    ]
    return pair_finding(TRUST, {"credit": formula}, cases)


BOTH = "if {0} or covered_trust: 0 else: 0.05 * trust_income"


@pytest.mark.parametrize("other", ["trust_is_revocable", "revocable_trust"])
def test_a_pair_on_another_trust_fact_is_refused(other):
    finding = _credit(BOTH.format(other), other, "covered_trust")
    assert f"A pair switches `{other}`, but this condition's words name" in finding
    assert "`covered_trust`, which `credit` reads" in finding


def test_a_pair_on_the_named_fact_passes():
    formula = "if covered_trust: 0 else: 0.05 * trust_income"
    assert _credit(formula, "covered_trust") is None
    formula = BOTH.format("trust_is_revocable")
    assert _credit(formula, "covered_trust", "trust_is_revocable") is None


def test_the_named_fact_counts_beside_a_pair_on_the_other():
    facts = {"trust_income": 1000, "covered_trust": False, "trust_is_revocable": False}
    cases = [
        ("2021", facts, {"credit": 50}),
        ("2021", {**facts, "trust_is_revocable": True}, {"credit": 0}),
        ("2021", {**facts, "covered_trust": True}, {"credit": 0}),
    ]
    rules = {"credit": BOTH.format("trust_is_revocable")}
    assert pair_finding(TRUST, rules, cases) is None
    assert pair_finding(TRUST, rules, cases[:2])


def _allowance(formula, switched, law=LET, **others):
    cases = [
        ("2021", {**others, switched: value}, {"entitled": not value})
        for value in (False, True)
    ]
    return pair_finding(law, {"entitled": formula}, cases)


@pytest.mark.parametrize(
    ("formula", "others", "right"),
    [
        # A true name in other words, alone or beside facts that aren't named.
        ("not dwelling_is_rented", {}, True),
        ("applied and not dwelling_is_rented", {"applied": True}, True),
        ("dwelling_is_occupied and not dwelling_is_rented", {"dwelling_is_occupied": True}, True),
        # The named fact is read, and no case switches it.
        ("not (dwelling_is_rented or dwelling_let_to_tenant)", {"dwelling_let_to_tenant": False}, False),
        ("not dwelling_let_to_tenant and not dwelling_is_rented", {"dwelling_let_to_tenant": False}, False),
        ("not dwelling_is_rented and not tenant_in_dwelling", {"tenant_in_dwelling": False}, False),
    ],
)  # fmt: skip
def test_a_true_name_in_other_words_still_passes(formula, others, right):
    assert (_allowance(formula, "dwelling_is_rented", **others) is None) is right


SPOUSE = (
    "The allowance is payable to a surviving spouse, unless the surviving spouse "
    "remarries."
)
GARAGE = (
    "A person is entitled to the allowance unless the dwelling is let to a tenant and "
    "the dwelling has no garage."
)


@pytest.mark.parametrize(
    ("law", "formula", "switched", "others"),
    [
        (SPOUSE, "surviving_spouse and not {0}", "spouse_has_new_marriage", {"surviving_spouse": True}),
        (GARAGE, "not ({0} and not dwelling_has_garage)", "dwelling_is_rented", {"dwelling_has_garage": False}),
        # No pair could switch the result through the named fact.
        (LET, "not {0} and (tenant_in_dwelling or not tenant_in_dwelling)", "dwelling_is_rented", {"tenant_in_dwelling": False}),
    ],
)  # fmt: skip
def test_a_fact_that_the_exception_only_mentions_asks_for_no_pair(
    law, formula, switched, others
):
    assert _allowance(formula.format(switched), switched, law=law, **others) is None


def test_the_named_fact_may_be_a_rule_of_its_own():
    rules = {"covered_trust": "listed", "credit": BOTH.format("trust_is_revocable")}
    facts = {"trust_income": 1000, "listed": False}
    cases = [
        ("2021", {**facts, "trust_is_revocable": value}, {"covered_trust": False, "credit": 0 if value else 50})
        for value in (False, True)
    ]  # fmt: skip
    assert pair_finding(TRUST, rules, cases)


@pytest.mark.parametrize(
    "second",
    ["a trust other than a covered trust", "a trust managed by a covered trust"],
)
def test_a_later_exception_may_mention_the_fact_of_an_earlier_one(second):
    law = f"{TRUST} No credit shall be allowed if {second} is bankrupt."
    rules = {"credit": BOTH.format("trust_is_insolvent")}
    cases = [
        ("2021", {"trust_income": 1000, "covered_trust": c, "trust_is_insolvent": i}, {"credit": 0 if c or i else 50})
        for c, i in ((False, False), (True, False), (False, True))
    ]  # fmt: skip
    assert pair_finding(law, rules, cases) is None
    if "other than" not in second:
        assert pair_finding(law, rules, cases[::2])


FOREIGN = (
    "The credit of a trust, other than a foreign trust, is 5 percent of its income. No "
    "credit shall be allowed if a trust, other than a foreign trust, is bankrupt."
)


def test_what_the_condition_leaves_out_asks_for_no_pair():
    cases = [
        ("2021", {"trust_income": 1000, "foreign_trust": False, "trust_is_insolvent": v}, {"credit": 0 if v else 50})
        for v in (False, True)
    ]  # fmt: skip
    formula = "if foreign_trust or trust_is_insolvent: 0 else: 0.05 * trust_income"
    assert pair_finding(FOREIGN, {"credit": formula}, cases) is None


def test_a_helper_does_not_hide_the_named_fact():
    """The pair switches a fact behind the helper that the result reads."""

    rules = {
        "trust_excluded": "covered_trust or trust_is_revocable",
        "credit": "if trust_excluded: 0 else: 0.05 * trust_income",
    }
    cases = [
        ("2021", {"trust_income": 1000, "covered_trust": False, "trust_is_revocable": v}, {"trust_excluded": v, "credit": 0 if v else 50})
        for v in (False, True)
    ]  # fmt: skip
    assert pair_finding(TRUST, rules, cases)
    # A pair on the named fact, through the same helper.
    facts = {"trust_income": 1000, "covered_trust": True, "trust_is_revocable": False}
    cases.append(("2021", facts, {"trust_excluded": True, "credit": 0}))
    assert pair_finding(TRUST, rules, cases) is None


def _better(condition, switched, *others, on=(), active=True, reverse=False, **skip):
    """The better named fact for "if [switched] or [others]: 0 else: 50"."""

    facts = {name: name in on for name in others}
    cases = [
        {
            "input": {**facts, switched: value},
            "output": {"credit": 0 if value is active else 50},
        }
        for value in (active, not active)
    ]
    cases = cases[::-1] if reverse else cases
    witness = SimpleNamespace(
        rule_name="credit",
        selector_name=switched,
        active_value=active,
        case_pair_identity=tuple(id(case) for case in cases),
        **{"numeric_transition": None, "calendar_attainment_age": None, **skip},
    )
    others = (f"not {name}" if name in on else name for name in others)
    tests = " or ".join((switched if active else f"not {switched}", *others))
    rule = {"name": "credit", "versions": [{"formula": f"if {tests}: 0 else: 50"}]}
    return named.better_named_fact(
        witness,
        condition,
        switched=set(),
        principal_rules={"credit": rule},
        asserted_cases=cases,
        formula_environment={},
    )


def test_each_guard_decides_on_its_own():
    covered = "if the trust is a covered trust"
    revocable = "trust_is_revocable"
    assert _better(covered, revocable, "covered_trust") == "covered_trust"
    # In either order of the cases, and for a switched fact that is off.
    assert _better(covered, revocable, "covered_trust", reverse=True)
    assert _better(covered, revocable, "covered_trust", active=False)
    # The switched fact's own words in full, beside a longer name.
    assert _better("if the person is a covered worker", "is_worker", "covered_worker")
    # Not more words, not in full, and more words without the switched one's.
    assert _better(covered, revocable, "trust") is None
    assert _better(covered, revocable, "covered_domestic_trust") is None
    fund = "if the trust holds a covered fund"
    assert _better(fund, revocable, "fund_is_covered") is None
    # A longer switched name, a number and a birthday have checks of their own.
    assert _better(covered, "revocable_grantor_trust", "covered_trust") is None
    assert (
        _better(covered, revocable, "covered_trust", numeric_transition=(1, 2)) is None
    )
    assert (
        _better(covered, revocable, "covered_trust", calendar_attainment_age=65) is None
    )
    assert _better("except for a covered trust", revocable, "covered_trust")
    # The condition turns on the absence of the fact, which the formula reads so.
    absent = "if it is not a covered trust"
    assert _better(absent, revocable, "covered_trust", on=("covered_trust",))
    assert _better(absent, revocable, "covered_trust") is None
    # The formula reads the fact the wrong way round.
    assert _better(covered, revocable, "covered_trust", on=("covered_trust",)) is None
    # The result after the condition names no fact.
    assert (
        _better("if it is revoked, the covered trust ends.", revocable, "covered_trust")
        is None
    )


def test_rows_of_a_table_switch_the_named_fact_too():
    """Three rows: neither fact, the named one, then a true name in other words."""

    law = f"{TRUST} No credit shall be allowed if a trust managed by a covered trust is bankrupt."
    rows = [(False, False, 50), (True, False, 0), (False, True, 0)]
    flat = [
        ("2021", {"trust_income": 1000, "covered_trust": c, "trust_is_insolvent": i}, {"credit": amount})
        for c, i, amount in rows
    ]  # fmt: skip
    rules = {"credit": BOTH.format("trust_is_insolvent")}
    assert pair_finding(law, rules, flat, table=True) is None
    assert pair_finding(law, rules, flat[::2], table=True)
