"""A printed percentage that a formula uses as an amount of money (#2861).

The sentences and the modules are made up, and the amounts are worked out by hand.
"""

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.rate_as_amount import _terms, rate_as_amount_issues

ROW = "us/statute/99/9999"
MODULE = "us:statutes/99/9999"
# Five percent of an income of 1,000 is 50.
TEXT = "The credit of a member is 5 percent of the income of the member."
TYPES = {"income": "Money", "wages": "Money", "is_member": "Judgment", "size": "Count"}
PARAMETERS = {"credit_rate": 0.05, "other_rate": 0.02, "zero_rate": 0}
PARAMETERS |= {"third_rate": 0.33333333333, "sized_rate": {1: 0.05, 2: 0.03}}
PARAMETERS |= {"weekly_rate": 450}


def _module(rules):
    """A module with the rules "name: formula", whose types follow from the names."""

    def rule(name, formula, kind="derived"):
        about = {"entity": "TaxUnit", "period": "Year"} if kind == "derived" else {}
        dtype = "Rate" if name.endswith("rate") else "Money"
        source = {"corpus_citation_path": ROW, "excerpt": TEXT}
        atom = {"path": "versions[0].formula", "kind": "formula", "source": source}
        holds = "values" if isinstance(formula, dict) else "formula"
        return {
            **{"name": name, "kind": kind, **about, "source": ROW},
            "dtype": "Judgment" if name.startswith("is_") else dtype,
            "metadata": {"proof": {"atoms": [atom]}},
            "versions": [{"effective_from": "2020-01-01", holds: formula}],
        }

    pairs = [text.split(": ", 1) for text in rules.split("; ")]
    return {
        "format": "rulespec/v1",
        "inputs": [{"name": name, "dtype": dtype} for name, dtype in TYPES.items()],
        "rules": [
            *(rule(n, v, "parameter") for n, v in PARAMETERS.items() if n in rules),
            *(rule(name, formula) for name, formula in pairs),
        ],
    }


def _asked(rules, text=TEXT, **types):
    module = _module(rules) if isinstance(rules, str) else rules
    for entry in (*module.get("inputs", ()), *module.get("rules", ())) if types else ():
        entry["dtype"] = types.get(entry["name"], entry["dtype"])
    return rate_as_amount_issues(
        module,
        text,
        corpus_citation_path=ROW,
        numbers=vp.extract_typed_numeric_occurrences_from_text,
    )


@pytest.mark.parametrize(
    ("formula", "result", "refused"),
    [
        ("income * credit_rate", 50, False),
        ("income + credit_rate", 1000.05, True),
        ("income - credit_rate", 999.95, True),
        ("max(income, credit_rate)", 1000, True),
        ("credit_rate", 0.05, True),
    ],
)
def test_the_whole_check_refuses_a_percentage_as_an_amount(formula, result, refused):
    given = {"income": 1000, "wages": 0, "is_member": "holds", "size": 1}
    case = {
        "period": "2025",
        "input": {f"{MODULE}#input.{name}": value for name, value in given.items()},
        "output": {f"{MODULE}#paid": result},
    }
    issues = sc.analyze_complete_source_unit(
        yaml.safe_dump(_module(f"paid: {formula}")),
        TEXT,
        corpus_citation_path=ROW,
        test_cases=[case],
        extract_numeric_occurrences=vp.extract_typed_numeric_inventory_occurrences_from_text,
        extract_numeric_grounding_occurrences=vp.extract_typed_numeric_occurrences_from_text,
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    ).issues
    # Without this check no finding is left, whatever the formula.
    checks = [issue.check for issue in issues]
    assert checks == ["complete-source-unit:formula/rate-as-amount"] * refused


@pytest.mark.parametrize(
    ("verdict", "rules"),
    [
        line.split(None, 1)
        for line in """
        passes   paid: income * credit_rate + wages * other_rate
        passes   paid: income * (1 - credit_rate)
        passes   paid: if income > wages: income * credit_rate else: 0
        passes   paid: wages + income * (if is_member: credit_rate else: other_rate)
        passes   paid: income  # + credit_rate
        passes   is_poor: wages <= income * credit_rate
        passes   is_poor: wages / income <= credit_rate
        passes   is_poor: wages > 0 and credit_rate > 0
        passes   is_poor: (wages > 0) == (credit_rate > 0)
        refused  paid: income + credit_rate + wages * other_rate
        refused  paid: credit_rate + wages * other_rate
        refused  paid: ceil(credit_rate)
        refused  paid: floor(credit_rate)
        refused  paid: round(credit_rate)
        refused  paid: -credit_rate
        refused  paid: undeclared + credit_rate
        refused  paid: min(wages, income + credit_rate)
        refused  paid: abs(income + credit_rate) + wages * other_rate
        refused  paid: if is_member: credit_rate else: 0
        refused  paid: wages + (if is_member: credit_rate else: 0)
        refused  paid: (if is_member: credit_rate else: 0) + (if is_member: income else: 0)
        refused  paid: if wages > income + credit_rate: wages else: 0
        refused  paid: if wages > (if is_member: credit_rate else: 0): wages else: 0
        refused  is_poor: wages <= income + credit_rate
        refused  is_poor: not (is_member and wages <= credit_rate)
        # A cell of a table, and the rate that applies.
        passes   paid: income * sized_rate[size]
        refused  paid: income + sized_rate[size]
        refused  paid: sized_rate[min(size, 2)]
        passes   is_poor: sized_rate[wages] > 0
        passes   now_rate: sized_rate[size]; paid: income * now_rate
        refused  now_rate: sized_rate[size]; paid: income + now_rate
        refused  now_rate: credit_rate; low_rate: min(now_rate, 1); paid: income + low_rate
        passes   low_rate: max(0, credit_rate - other_rate * size); paid: income * low_rate
        # This one is a sum of money, whatever its type says.
        passes   hourly_rate: wages * credit_rate; is_poor: income < hourly_rate
        # A factor can change the unit: "$0.05 for each dollar, and 2 percent".
        passes   paid: income * (wages + credit_rate)
        passes   paid: income / (1 + wages + credit_rate)
        passes   paid: income * (if is_member: wages + credit_rate else: 1)
        refused  paid: income * (if wages > credit_rate: 1 else: 2)
        refused  paid: income * (if is_member: (if wages > credit_rate: 1 else: 2) else: 3)
        # A wrong quotient, a percentage that isn't printed, and a name without a type.
        passes   paid: income / credit_rate
        passes   paid: income + other_rate
        passes   low_rate: if credit_rate > 0: other_rate else: 1; paid: income + low_rate
        passes   is_poor: undeclared <= credit_rate
        """.splitlines()
        if line.strip() and line.strip()[0] != "#"
    ],
)
def test_where_a_percentage_can_stand(verdict, rules):
    assert len(_asked(rules)) == (verdict == "refused")


def test_the_finding_names_the_rate_and_the_amount():
    (issue,) = _asked("paid: income\n+ credit_rate")
    said = "uses the rate `credit_rate` as an amount of money"
    assert f"`paid` {said}, together with `income`: `income + credit_rate`." in issue
    assert (issue.subject.rule, issue.subject.citation) == ("paid", ROW)
    (issue,) = _asked("paid: credit_rate")
    assert f"`paid` {said}: `credit_rate`." in issue


@pytest.mark.parametrize(
    "words",
    ["5%", "five per cent", "5 percent", "five percent (5%)", "a 5-percent part"],
)
def test_the_percentage_may_be_written_in_any_way(words):
    text = f"The credit is {words} of the income. It falls by 5 percentage points."
    assert _asked("paid: income + credit_rate", text)
    third = text.replace(words, "33 1/3 percent")
    assert _asked("paid: income + third_rate", third)


def test_a_number_that_is_also_an_amount_says_nothing():
    also = f"{TEXT} The fee is computed at a rate of $0.05."
    assert not _asked("paid: income + credit_rate", also)
    others = "The credit is 2 percent of the income of 5 members."
    assert not _asked("paid: income + credit_rate", others)
    # Zero percent of any amount is zero.
    assert not _asked("paid: zero_rate", "The credit is 0 percent of the income.")


def test_a_dollar_rate_in_a_column_with_a_percentage_is_an_amount():
    rows = "| Item | Rate |\n| --- | --- |\n| Credit | 5 percent |\n| At most | $450 |"
    right = "paid: min(weekly_rate, wages * credit_rate)"
    assert not _asked(right, rows)
    assert _asked("paid: min(weekly_rate, wages + credit_rate)", rows)


def test_only_a_rate_and_money_are_asked_about():
    # `floor(income + 0.5)` rounds, also where the source prints "50 percent".
    assert not _asked("paid: income + credit_rate", credit_rate="Decimal")
    assert not _asked("is_poor: income < credit_rate", income="Decimal")
    assert not _asked("paid: credit_rate", paid="Decimal")
    either = "paid: if is_member: credit_rate else: income"
    assert _asked(either) and not _asked(either, paid="Decimal")


def test_every_version_counts():
    module = _module("paid: income * credit_rate")
    module["rules"][-1]["versions"].append({"formula": "income + credit_rate"})
    assert len(_asked(module)) == 1


def test_a_sum_in_an_inner_branch_is_read():
    inner = "if a:\n  if b:\n    income + credit_rate\n  else:\n    0\nelse:\n  wages"
    pair = {"income", "credit_rate"}
    assert _terms(inner) == ({*pair, "wages"}, (pair,))


@pytest.mark.parametrize("formula", ["a +", "", "a" + " + a" * 5000, "(" * 90 + "a"])
def test_a_formula_that_cannot_be_read_says_nothing(formula):
    assert _terms(formula) == (frozenset(), ())


@pytest.mark.parametrize(
    "rules", [None, [], [5, {}], [{"name": "a_rate", "dtype": "Rate"}]]
)
def test_a_module_without_a_percentage_says_nothing(rules):
    assert not _asked({"inputs": None, "rules": rules})
