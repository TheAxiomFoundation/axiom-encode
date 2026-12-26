"""A printed percentage that a formula uses as an amount of money (#2861).

The sentences and the modules are made up, and the amounts are worked out by hand.
"""

from datetime import date

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.proof_validator import MONEY_UNITS
from axiom_encode.harness.rate_as_amount import (
    _holds_a_period,
    _leaves,
    _money_marker,
    _money_values,
    _terms,
    rate_as_amount_issues,
)

ROW = "us/statute/99/9999"
MODULE = "us:statutes/99/9999"
# Five percent of an income of 1,000 is 50.
TEXT = "The credit of a member is 5 percent of the income of the member."
TYPES = {"income": "Money", "wages": "Money", "is_member": "Judgment", "size": "Count"}
PARAMETERS = {"credit_rate": 0.05, "other_rate": 0.02, "zero_rate": 0}
PARAMETERS |= {"third_rate": 0.33333333333, "sized_rate": {1: 0.05, 2: 0.03}}
PARAMETERS |= {"weekly_rate": 450, "fee_rate": {1: 0.05, 2: 5}}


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


def _names(uses):
    return {use.name for use in _leaves(uses) if use.name}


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
        # Two results of one choice don't stand together, nor do those of two choices.
        passes   is_poor: undeclared > (if is_member: income else: credit_rate)
        passes   is_poor: (if is_member: wages else: size) > (if is_member: income else: credit_rate)
        refused  is_poor: (if is_member: wages else: size) > (if is_member: sized_rate[2] else: credit_rate)
        refused  is_poor: (if is_member: wages else: income) > (if is_member: size else: credit_rate)
        refused  is_poor: wages > (if is_member: income else: credit_rate)
        # Where both ask the same question, only the results of the same answer meet.
        passes   is_poor: (if is_member: wages else: size) > (if is_member: income else: sized_rate[2])
        passes   is_poor: (if is_member: size else: wages) > (if is_member: credit_rate else: income)
        # A zero fits an amount too: here `wages > 0`, there a share of the income.
        passes   is_poor: (if is_member: wages else: wages / income) > (if is_member: 0 else: credit_rate)
        passes   is_poor: (if is_member: wages else: wages / income) - (if is_member: 0 else: credit_rate) > 0
        passes   is_poor: (if is_member: wages else: size) > (if size > 1: 0 else: credit_rate)
        passes   least_rate: if is_member: 0 else: credit_rate; is_poor: (if is_member: wages else: wages / income) > least_rate
        passes   least_rate: if is_member: 0 else: credit_rate; is_poor: (if is_member: credit_rate else: wages) > (if size > 1: 0 else: paid); paid: income
        passes   paid: if is_member: 0 else: income; is_poor: (if is_member: credit_rate else: wages) > paid
        passes   least_rate: if is_member: 0 else: credit_rate; paid: if is_member: income + least_rate else: income
        passes   is_poor: (if is_member: wages else: size) > (if size > 1: credit_rate else: size)
        passes   now_rate: if credit_rate > 0: 0 else: 1; paid: income + now_rate
        refused  is_poor: (if is_member: credit_rate else: 0) + (if is_member: income else: 0) > 5
        refused  is_poor: (if is_member: wages else: size) > (if size > 1: size + credit_rate else: credit_rate)
        refused  least_rate: max(0, credit_rate); is_poor: (if is_member: wages else: size) > least_rate
        refused  least_rate: if size > 1: max(0, credit_rate) else: credit_rate; is_poor: (if is_member: wages else: size) > least_rate
        refused  paid: paid; is_poor: (if is_member: credit_rate else: size) > paid
        passes   least_rate: (if is_member: 0 else: credit_rate) - 0; paid: if is_member: income + least_rate else: income
        passes   least_rate: max(0, if is_member: 0 else: credit_rate); paid: if is_member: income + least_rate else: income
        passes   least_rate: (if is_member: 0 else: credit_rate) + size * (if is_member: 0 else: size); is_poor: (if is_member: wages else: size) > least_rate
        refused  low_rate: income * (1 - credit_rate); paid: low_rate; is_poor: (if is_member: credit_rate else: size) > paid
        refused  is_poor: wages > (if is_member: 0 else: credit_rate)
        refused  is_poor: (if is_member: wages else: size) > (if size > 1: other_rate else: 0) + credit_rate
        refused  least_rate: if is_member: 0 else: credit_rate; is_poor: wages > least_rate
        refused  paid: if is_member: 0 else: income; is_poor: credit_rate > paid
        refused  is_poor: not (is_member and wages <= credit_rate)
        # A cell of a table, and the rate that applies.
        passes   paid: income * sized_rate[size]
        refused  paid: income + sized_rate[size]
        refused  paid: sized_rate[min(size, 2)]
        passes   is_poor: sized_rate[wages] > 0
        passes   now_rate: sized_rate[size]; paid: income * now_rate
        refused  now_rate: sized_rate[size]; paid: income + now_rate
        passes   now_rate: if is_member: 0 else: 1; paid: income + now_rate + 0 * credit_rate
        passes   now_rate: if is_member: credit_rate else: wages * size + 1; paid: now_rate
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
    text = f"{TEXT} With two members it is 3 percent."
    assert len(_asked(rules, text)) == (verdict == "refused")


def test_a_table_with_a_cell_that_is_not_printed_as_a_percentage():
    assert not _asked("paid: income + sized_rate[size]")
    assert _asked("paid: income + sized_rate[1]")
    assert not _asked("paid: income + sized_rate[2]")


def test_the_finding_names_the_rate_and_the_amount():
    (issue,) = _asked("paid: income\n+ credit_rate")
    said = "uses the rate `credit_rate` as an amount of money"
    assert f"`paid` {said}, together with `income`: `income + credit_rate`." in issue
    assert (issue.subject.rule, issue.subject.citation) == ("paid", ROW)
    (issue,) = _asked("paid: if is_member: wages + credit_rate + income else: 0")
    assert f"`paid` {said}, together with `income`: " in issue
    (issue,) = _asked("paid: wages + credit_rate")
    assert f"`paid` {said}, together with `wages`: " in issue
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
    later = {"effective_from": "2026-01-01", "formula": "income + credit_rate"}
    module["rules"][-1]["versions"].append(later)
    assert len(_asked(module)) == 1


# The dollar cell of this table is declared as a `Rate` too.
MIXED = """
| Item | Rate |
| --- | --- |
| 1. Fee on unpaid tax | 5 percent |
| 2. Minimum fee | $5 |
"""


@pytest.mark.parametrize(
    ("verdict", "rules"),
    [
        # $5 on an income of $40, and $10 on $200.
        ("passes", "paid: max(income * fee_rate[1], fee_rate[2])"),
        ("refused", "paid: max(income + fee_rate[1], fee_rate[2])"),
        ("refused", "paid: max(income * fee_rate[2], fee_rate[1])"),
        # Nothing tells which cell these pick.
        ("passes", "paid: income + fee_rate[size]"),
        ("passes", "paid: income + fee_rate[3]"),
        ("passes", "now_rate: fee_rate[size]; paid: income + now_rate"),
        # The rate of another rule takes the unit of the cell that it passes on.
        ("passes", "least_rate: fee_rate[2]; paid: max(income, least_rate)"),
        ("refused", "now_rate: fee_rate[1]; paid: max(income, now_rate)"),
        # The unit of a choice is known only where all its results have it.
        (
            "passes",
            "now_rate: if is_member: fee_rate[1] else: fee_rate[2]; "
            "paid: if is_member: income * now_rate else: now_rate",
        ),
        ("refused", "now_rate: if is_member: fee_rate[1] else: 0; paid: now_rate"),
        ("passes", "now_rate: if is_member: fee_rate[1] else: 5; paid: now_rate"),
        (
            "passes",
            "now_rate: if is_member: fee_rate[1] else: size * fee_rate[2]; "
            "paid: now_rate",
        ),
    ],
)
def test_the_unit_belongs_to_the_cell(verdict, rules):
    assert len(_asked(rules, MIXED)) == (verdict == "refused")


@pytest.mark.parametrize("via", ["", "now_rate: fee_rate[1]; "])
def test_finding_traces_the_selected_cell(via):
    rate = "now_rate" if via else "fee_rate[1]"
    (issue,) = _asked(f"{via}paid: income + {rate}", MIXED)
    assert "Rate `fee_rate[1]` (version from 2020-01-01)" in issue
    assert "`5 percent` on source line 4" in issue
    assert "Return 0 explicitly" in issue


def test_absent_key_checks_the_whole_percentage_table():
    (issue,) = _asked("paid: income + sized_rate[3]", "3 percent and 5 percent")
    assert "all cells checked, e.g. `sized_rate[2]`" in issue
    assert "`3 percent`" in issue


def test_without_a_rate_the_numeric_reader_is_unused():
    def unexpected(_):
        pytest.fail("read numbers without a Rate")

    assert not rate_as_amount_issues(
        _module("paid: income"), TEXT, corpus_citation_path=ROW, numbers=unexpected
    )


@pytest.mark.parametrize("amount", ["5¢", "5 cents", "$0.05", "5¢ per page"])
@pytest.mark.parametrize(
    ("formula", "refused"),
    [
        ("max(income * fee_rate[1], fee_rate[2])", False),
        ("max(income + fee_rate[1], fee_rate[2])", True),
        ("income + fee_rate[size]", False),
    ],
)
def test_minimum_fee_in_a_rate_column(amount, formula, refused):
    text = MIXED.replace("5 percent", "3 percent").replace("$5", amount)
    module = _dated(f"paid: {formula}", "fee_rate", ("2020-01-01", {1: 0.03, 2: 0.05}))
    assert bool(_asked(module, text)) is refused


# The unit follows a hyphen, a bracket, the number again, the rest of a list or the name
# of a country. The small units of other currencies are a hundredth too.
SMALL = """
5-cent stamp | a 5-cent fee | five cents | five-cent stamp | (5) cents
five (5) cents | 5 (five) cents | five cents (5) | five cents (5¢) | 5 [cents]
5 (cents) | **5** cents | 5* cents | 5&nbsp;cents | 5 to 10 cents | 5-10 cents
5–10 cents | five to ten cents | 5 (five) to 10 (ten) cents | 5 or 10-cent stamps
5, 7 or 9 cents | 5 U.S. cents | 5 US cents | 5 United States cents
5 Canadian cents | 5 euro cents | 5 eurocents | 5 new pence | 5p per litre | 5 p
5c | 5 cts | cents 5 | ¢ 5 | 5 pesewas | five (5) pesewas | 5-pesewa stamp
5 Ghana pesewas | GHp 5 | 5 kobo | 5 ngwee | 5 santim | 5 senti | 5 agorot
5 אגורות | 5 luma | 5 øre | 5 öre | 5 Rappen | 5 centavos | 5 céntimos | 5 centimes
5 piastres | 5 bis 10 Rappen | 5 a 10 centavos | 5 ou 10 centimes | 5 paise
5 groszy | 5 to 10¢ | 5, 7 or 9¢ | (5)¢ | five (5)¢ | 5 [¢] | (¢) 5
"""


@pytest.mark.parametrize(
    "amount",
    [cell.strip() for line in SMALL.split("\n") for cell in line.split("|") if cell],
)
def test_a_small_unit_beside_a_number_is_money(amount):
    text = MIXED.replace("5 percent", "3 percent").replace("$5", amount)
    for formula, refused in (("income * ", False), ("income + ", True)):
        module = _dated(
            f"paid: max({formula}fee_rate[1], fee_rate[2])",
            "fee_rate",
            ("2020-01-01", {1: 0.03, 2: 0.05}),
        )
        assert bool(_asked(module, text)) is refused
    # The source can print the same value as a percentage too.
    also = f"The fee is 5 percent, and at least\n{amount}\neach."
    module = _dated("paid: credit_rate", "credit_rate", ("2020-01-01", 0.05))
    assert not _asked(module, also)


def test_the_excise_duty_of_a_cigarette():
    # Ghana, Excise Duty (Amendment) (No. 2) Act, 2023 (Act 1108), first schedule.
    price = "50 per centum of the ex-factory price and a specific duty of"
    text = (
        f"| Goods | Duty |\n| --- | --- |\n| Cigarette | {price} 28 pesewas per stick |"
    )
    versions = "sized_rate", ("2020-01-01", {1: 0.5, 2: 0.28})
    # On a price of 1.00 the duty is 0.50 + 0.28 = 0.78.
    right = _dated("paid: income * sized_rate[1] + sized_rate[2]", *versions)
    assert not _asked(right, text)
    wrong = _dated("paid: income + sized_rate[1] + sized_rate[2]", *versions)
    assert _asked(wrong, text)


def test_a_small_unit_elsewhere_in_the_cell():
    text = MIXED.replace("5 percent", "3 percent")
    versions = "fee_rate", ("2020-01-01", {1: 0.03, 2: 0.05})
    right = _dated("paid: max(income * fee_rate[1], fee_rate[2])", *versions)
    wrong = _dated("paid: max(income + fee_rate[1], fee_rate[2])", *versions)
    for amount in ("5 each, in cents", "in cents each: 5", "5 each (in ¢)"):
        assert not _asked(right, text.replace("$5", amount))
        assert _asked(wrong, text.replace("$5", amount))
    # Without a unit in its cell the 5 is one more percentage of the column.
    for amount in ("5 each", "5 each | in cents", "3, 4, 5 or 7 percent, not cents"):
        assert _asked(right, text.replace("$5", amount))


def test_a_scan_that_ran_two_columns_together():
    # The stored text of the same schedule: the heading of the goods, "Harmonised System
    # and Custom Tariff Schedules, 2022", cuts the duty in two.
    price = "50 per centum of the ex-factory price and a specific duty of"
    text = (
        f"| Goods | Duty |\n| --- | --- |\n| Cigarette | {price} 28 pesewas per stick |"
        f"\n| Liquids | {price} 50 Tariff Schedules, 2022 pesewas per millilitre |"
    )
    versions = "sized_rate", ("2020-01-01", {1: 0.28, 2: 0.5})
    # On a price of 1.00 the duty of a millilitre is 0.50 + 0.50 = 1.00.
    right = _dated("paid: income * credit_rate + sized_rate[2]", *versions)
    wrong = _dated("paid: income + credit_rate + sized_rate[2]", *versions)
    for module, refused in ((right, False), (wrong, True)):
        module["rules"][0]["versions"][0]["formula"] = 0.5
        assert [issue.subject.rule for issue in _asked(module, text)] == (
            ["paid"] * refused
        )


@pytest.mark.parametrize(
    "text",
    [
        "Not over $1,000: 5 percent\n$1,000 or more: 7 percent",
        "| Rate | Base |\n| 5 percent | $1,000 |",
        "Rate Base\n5 percent $1,000",
        "Rate Base\n5% $1,000",
        "Satz Betrag\n5 Prozent €1.000",
        "Rate Base\n5 p.c. £1,000",
        "3 per cent 5 per cent 7 per cent",
        "3 per cent\n5 per cent\n7 per cent",
        "| Fee | Percent |\n| 3 cents | 5 |\n| 3 cents | 7 |",
        "| Percent | Base |\n| --- | --- |\n| 5 | $1,000 |",
        "(4) 10 cents (5) 5 percent",
        "5 percent or 3 cents",
        "a charge of 3 cents and 5 percent",
        "Fee Rate\n3 cents 5 percent",
        "On the first GH¢5 nil, on the next GH¢20 5 per cent",
        "| Band | Per cent |\n| --- | --- |\n| Next | 5, above GH¢1,320 |",
        "5 percent, at most 10 cents, from 11 p.m. under section 5(c)",
        "5 percent under section 5 (c) or article 5 C",
    ],
)
def test_an_amount_beside_a_percentage_is_not_its_unit(text):
    assert _asked("paid: income + credit_rate", text)


def test_the_groups_of_a_large_amount_are_one_number():
    assert _money_values("$1,000 and 1,000,000.50 dollars") == {1000, 1000000.5}
    module = _dated("paid: income + credit_rate", "credit_rate", ("2020-01-01", 1.0))
    assert _asked(module, "The credit is 100 percent of the income over $1,000.")


def test_a_name_on_the_next_line_is_read_in_running_text():
    for text, name in (
        ("a duty of 28\npesewas per stick", "pesewas"),
        ("a duty of 28\n  cents per stick", "cents"),
        ("Rate\n28\nCents per gallon", ""),
        ("Rate\n28\n\ncents", ""),
        ("Cents\n28", ""),
        ("28\n$1,000", ""),
    ):
        start = text.index("28")
        assert _money_marker(text, start, start + 2) == name


@pytest.mark.parametrize("code", sorted(MONEY_UNITS))
def test_the_list_has_the_currencies_that_a_proof_can_name(code):
    assert _money_marker(f"5 {code}", 0, 1) == code


@pytest.mark.parametrize(
    "amount", ["5¢", "5 cents", "0.05 dollars", "0.05 euros", "₩0.05"]
)
def test_money_can_give_the_same_value_as_a_printed_percentage(amount):
    text = MIXED.replace("$5", amount)
    assert not _asked("paid: income + fee_rate[1]", text)


@pytest.mark.parametrize(
    ("condition", "refused"),
    [
        ("sized_rate[size] == 0", False),
        ("size == 1", False),
        ("sized_rate[1] == 0", False),
        ("is_member", True),
    ],
)
def test_guard_on_a_rate_with_zero_or_its_index(condition, refused):
    text = "The contribution rate is 0 percent for one member and 5 percent for two."
    rules = f"paid: if {condition}: sized_rate[size] else: income * sized_rate[size]"
    module = _dated(rules, "sized_rate", ("2020-01-01", {1: 0, 2: 0.05}))
    assert bool(_asked(module, text)) is refused


@pytest.mark.parametrize("on", ["now_rate", "kept_rate"])
@pytest.mark.parametrize(
    ("condition", "zero", "refused"),
    [
        ("now_rate == 0", 0, False),
        ("sized_rate[size] == 0", 0, False),
        ("size == 1", 0, False),
        ("is_member", 0, True),
        ("income > 0", 0, True),
        ("is_member and income > 0", 0, True),
        # Without a zero in the table no guard matters.
        ("now_rate == 0", 0.03, True),
        ("size == 1", 0.03, True),
    ],
)
def test_guard_on_a_rate_that_another_rule_passes_on(on, condition, zero, refused):
    text = f"The rate is {100 * zero:g} percent for one member and 5 percent for two."
    # With an income of 1,000: 0 for one member, 50 for two.
    choice = f"if {condition}: {on} else: income * {on}"
    # The guard doesn't cover a use outside it.
    for formula, expected in ((choice, refused), (f"({choice}) + {on}", True)):
        rules = f"now_rate: sized_rate[size]; kept_rate: now_rate; paid: {formula}"
        module = _dated(rules, "sized_rate", ("2020-01-01", {1: zero, 2: 0.05}))
        assert bool(_asked(module, text)) is expected


def test_a_guard_does_not_cover_another_use_of_the_rate():
    text = "The contribution rate is 0 percent for one member and 5 percent for two."
    rules = "paid: (if size == 1: sized_rate[size] else: 0) + sized_rate[size] + income"
    module = _dated(rules, "sized_rate", ("2020-01-01", {1: 0, 2: 0.05}))
    assert _asked(module, text)


def test_a_cell_of_a_table_with_zero_percent():
    text = "The part is 0 percent for one member and 5 percent for two."
    module = _module("paid: income + sized_rate[size]")
    table = next(rule for rule in module["rules"] if rule["name"] == "sized_rate")
    table["versions"][0]["values"] = {1: 0, 2: 0.05}
    assert _asked(module, text)
    # Here no percentage of zero is printed, so the first cell can be an amount.
    assert not _asked(module, text.replace("0 percent", "nothing", 1))


def _dated(rules, name, *versions):
    """The module, with these versions of the rule in place of its own."""
    module = _module(rules)
    (rule,) = (rule for rule in module["rules"] if rule["name"] == name)
    kept = rule["versions"][0]
    holds = "values" if "values" in kept else "formula"
    rule["versions"] = [
        {**kept, "effective_from": start, holds: value, **dict(end)}
        for start, value, *end in versions
    ]
    return module


CHANGED = (
    "Through 2025 the premium is 5 percent of income. "
    "Beginning in 2026 the premium is $25."
)


@pytest.mark.parametrize(
    ("verdict", "earlier", "later"),
    [
        ("passes", "income * credit_rate", "credit_rate"),
        ("refused", "credit_rate", "credit_rate"),
        ("refused", "income + credit_rate", "credit_rate"),
    ],
)
def test_the_unit_belongs_to_the_version(verdict, earlier, later):
    versions = ("2020-01-01", 0.05), ("2026-01-01", 25)
    module = _dated("paid: credit_rate", "credit_rate", *versions)
    paid = module["rules"][-1]["versions"]
    paid[0]["formula"] = earlier
    paid.append({"effective_from": "2026-01-01", "formula": later})
    issues = _asked(module, CHANGED)
    assert [issue.evidence for issue in issues] == [earlier] * (verdict == "refused")


def test_a_formula_is_read_in_each_version_of_its_rate():
    # Right until 2025, wrong from then on, and one finding for both later versions.
    text = "The premium is $25. Later it is 5 percent of income, then 6 percent."
    versions = ("2020-01-01", 25), ("2025-01-01", 0.05), ("2026-01-01", 0.06)
    assert len(_asked(_dated("paid: credit_rate", "credit_rate", *versions), text)) == 1
    # The rate that applies has the unit of the day too.
    passed = "now_rate: credit_rate; paid: now_rate"
    assert len(_asked(_dated(passed, "credit_rate", *versions), text)) == 1
    assert not _asked(_dated(passed, "credit_rate", versions[0]), text)


def test_a_formula_that_asks_for_the_date_itself():
    # Which version the arm sees isn't known here, so it says nothing.
    versions = ("2020-01-01", 0.05), ("2026-01-01", 25)
    right = "if size > 2025: credit_rate else: income * credit_rate"
    assert not _asked(_dated(f"paid: {right}", "credit_rate", *versions), CHANGED)
    # A percentage in every version is one in every arm, also before it begins or when
    # it is zero.
    for start, value in (("2021-01-01", 0.05), ("2020-01-01", 0)):
        versions = (start, value), ("2026-01-01", 0.05)
        wrong = "if size > 2025: credit_rate else: income"
        assert _asked(_dated(f"paid: {wrong}", "credit_rate", *versions), CHANGED)


TURN = ("2020-01-01", 25), ("2026-01-01", 0.05)


@pytest.mark.parametrize("fee", [[("2026-01-01", 10)], [("2020-01-01", 0), TURN[1]]])
def test_only_the_rate_of_the_pair_is_asked_for_its_versions(fee):
    # The fee begins later, or is zero before. That says nothing about the premium.
    right = "if size > 2025: income * credit_rate + weekly_rate else: credit_rate"
    module = _dated(f"paid: {right}", "credit_rate", *TURN)
    late = _dated("paid: weekly_rate", "weekly_rate", *fee)["rules"][0]
    module["rules"][-2] = {**late, "dtype": "Money"}
    assert not _asked(module, CHANGED)


def test_a_choice_by_date_in_a_rate_of_its_own():
    flat = "flat_rate: if size > 2025: 0 else: credit_rate"
    share = "share_rate: if size > 2025: credit_rate else: 0"
    right = f"{flat}; {share}; paid: flat_rate + income * share_rate"
    assert not _asked(_dated(right, "credit_rate", *TURN), CHANGED)
    # Another percentage in the formula, whose unit doesn't change, tells nothing.
    mixed = right.replace("2025: 0", "2025 and sized_rate[1] > 0: 0")
    assert not _asked(_dated(mixed, "credit_rate", *TURN), CHANGED)
    asks = (
        "if size > 2025 and sized_rate[1] > 0: income * credit_rate else: credit_rate"
    )
    assert not _asked(_dated(f"paid: {asks}", "credit_rate", *TURN), CHANGED)
    # Without the change of unit the same sum is wrong.
    assert _asked(_dated(right, "credit_rate", ("2020-01-01", 0.05)), CHANGED)
    # A rate that was zero before can be zero where it stands beside an amount.
    ended = ("2020-01-01", 0), ("2026-01-01", 0.05)
    either = "is_poor: (if size < 2026: wages else: size) > credit_rate"
    assert not _asked(_dated(either, "credit_rate", *ended), CHANGED)
    arms = "is_poor: if size < 2026: wages > credit_rate else: size > credit_rate"
    assert not _asked(_dated(arms, "credit_rate", *ended), CHANGED)
    # Used once, it is used where it isn't zero.
    once = arms.replace("size > credit_rate", "size > 1")
    assert _asked(_dated(once, "credit_rate", *ended), CHANGED)
    either = "now_rate: credit_rate; " + either.replace("credit_rate", "now_rate")
    assert not _asked(_dated(either, "credit_rate", *ended), CHANGED)


@pytest.mark.parametrize(
    ("period", "turn", "refused"),
    [
        # The engine reads the versions at the start of a period.
        ("Year", "2025-12-16", False),
        ("Year", "2025-01-02", False),
        ("Year", "2025-01-01", True),
        ("Year", "2024-02-29", True),
        ("Month", "2025-12-16", False),
        ("Month", "2025-12-01", True),
        ("Week", "2025-12-16", True),
        ("Week", "2025-12-26", False),
        ("Day", "2025-12-31", True),
        (None, "2025-12-16", False),
    ],
)
def test_versions_that_overlap_for_less_than_a_period(period, turn, refused):
    versions = ("2020-01-01", 25), (turn, 0.05)
    module = _dated("paid: credit_rate", "credit_rate", *versions)
    paid = module["rules"][-1]
    paid["period"] = period
    later = {"effective_from": "2026-01-01", "formula": "income * credit_rate"}
    paid["versions"].append(later)
    assert bool(_asked(module, CHANGED)) is refused


def test_two_short_versions_with_the_same_fault_make_a_period():
    versions = ("2020-01-01", 25), ("2025-01-01", 0.05), ("2025-07-01", 0.06)
    module = _dated("paid: credit_rate", "credit_rate", *versions)
    later = {"effective_from": "2026-01-01", "formula": "income * credit_rate"}
    module["rules"][-1]["versions"].append(later)
    text = "The premium is $25. Later it is 5 percent of income, then 6 percent."
    assert _asked(module, text)
    # So does the formula of a short version between them.
    short = _dated(
        "paid: credit_rate", "credit_rate", ("2020-01-01", 25), ("2024-06-01", 0.05)
    )
    first, wrong = short["rules"][-1]["versions"][0], short["rules"][-1]["versions"]
    wrong.append({**first, "effective_from": "2025-10-01", "formula": "income"})
    assert _asked(short, CHANGED)
    between = {"effective_from": "2025-03-01", "effective_to": "2025-05-31"}
    wrong.append({**first, **between, "formula": "income"})
    assert not _asked(short, CHANGED)
    # An amount between them parts them.
    middle = versions[:2] + (("2025-06-01", 25), versions[2])
    module["rules"][0] = _dated("paid: credit_rate", "credit_rate", *middle)["rules"][0]
    assert not _asked(module, text)


def test_a_period_at_the_end_of_the_calendar():
    assert not _holds_a_period(date(9999, 1, 2), date(9999, 12, 31), "year")
    assert _holds_a_period(date(9999, 1, 2), None, "year")


def test_a_version_ends_where_it_says_so():
    # The open version applies again after the one that ends.
    end = ("effective_to", "2024-12-31")
    versions = ("2020-01-01", 0.05), ("2024-01-01", 25, end)
    module = _dated("paid: income", "paid", ("2020-01-01", "income"))
    module["rules"].insert(
        0, _dated("paid: credit_rate", "credit_rate", *versions)["rules"][0]
    )
    paid = module["rules"][-1]["versions"]
    paid.append(
        {"effective_from": "2024-01-01", "formula": "credit_rate", **dict([end])}
    )
    assert not _asked(module, CHANGED)
    del paid[-1]["effective_to"]
    assert _asked(module, CHANGED)


@pytest.mark.parametrize("start", [None, "soon", "2026-01-01T00:00:00"])
def test_a_version_without_a_plain_date_does_not_stop_the_check(start):
    twice = (start, "income"), (start, "wages")
    assert not _asked(_dated("paid: income + credit_rate", "paid", *twice))


def test_a_number_without_a_source_value_is_read_as_it_stands():
    number = vp.NumericOccurrence(0.05, 0, 1, "5", True, requires_rate_context=True)
    assert number.source_value is None
    module = _module("paid: income + credit_rate")
    assert rate_as_amount_issues(
        module, "", corpus_citation_path=ROW, numbers=lambda _: [number]
    )


@pytest.mark.parametrize(
    ("verdict", "first"),
    [("passes", "wages * credit_rate"), ("refused", "credit_rate")],
)
def test_the_arms_of_a_match_are_read(verdict, first):
    formula = f"match size:\n  1 => {first}\n  2 => wages"
    module = _dated("paid: credit_rate", "paid", ("2020-01-01", formula))
    assert len(_asked(module)) == (verdict == "refused")


@pytest.mark.parametrize(
    ("verdict", "arms"),
    [
        # Limits: 5 percent of the income for size 1, an amount of wages for size 2.
        ("passes", ("1 => credit_rate", "2 => income")),
        ("refused", ("1 => income", "2 => credit_rate")),
        ("passes", ("2 => income", "1 => credit_rate")),
    ],
)
def test_two_matches_are_paired_by_their_patterns(verdict, arms):
    first = "(match size:\n  1 => wages / income\n  2 => wages)"
    second = "(match size:\n  " + "\n  ".join(arms) + ")"
    for formula in (f"{first} > {second}", f"0 < {first} - {second}"):
        module = _dated("is_over: credit_rate", "is_over", ("2020-01-01", formula))
        assert bool(_asked(module)) is (verdict == "refused")


def test_a_match_that_picks_a_rate():
    text = MIXED
    arms = "match size:\n  1 => fee_rate[1]\n  2 => {}"
    for second, refused in (("fee_rate[1]", True), ("fee_rate[2]", False)):
        module = _dated(
            "now_rate: fee_rate[1]; paid: income + now_rate",
            "now_rate",
            ("2020-01-01", arms.format(second)),
        )
        assert bool(_asked(module, text)) is refused


@pytest.mark.parametrize("holds", ["formula", "value", "values"])
def test_the_field_that_holds_the_percentage(holds):
    module = _module("paid: income + credit_rate")
    version = module["rules"][0]["versions"][0]
    version[holds] = version.pop("formula")
    if holds == "values":
        version[holds] = {1: version[holds]}
    assert len(_asked(module)) == 1


# The engine at the pinned commit knows these. It knows no `round` and no `abs`.
@pytest.mark.parametrize(
    ("right", "wrong"),
    [
        ("wages + abs(income * credit_rate)", "wages + abs(credit_rate)"),
        ("wages + round(income * credit_rate)", "wages + round(credit_rate)"),
        ("wages + floor(income * credit_rate)", "wages + floor(credit_rate)"),
        ("wages + ceil(income * credit_rate)", "wages + ceil(credit_rate)"),
        ("wages + min(income * credit_rate, 9)", "wages + min(credit_rate, 9)"),
        ("wages + max(income * credit_rate, 9)", "wages + max(credit_rate, 9)"),
        ("sum(members.wages) * credit_rate", "sum(members.wages) + credit_rate"),
        ("wages * sum(members.credit_rate)", "wages + sum(members.credit_rate)"),
        ("wages * max(members.credit_rate)", "wages + max(members.credit_rate)"),
        ("min(members.wages) * credit_rate", "min(members.wages) + credit_rate"),
    ],
)
def test_a_function_that_keeps_the_unit(right, wrong):
    assert not _asked(f"paid: {right}")
    assert len(_asked(f"paid: {wrong}")) == 1


def test_a_percentage_under_a_heading_that_says_percent():
    rows = "| Coverage | Percent of wages |\n| --- | --- |\n| Employee | 1 |"
    module = _dated("paid: wages + credit_rate", "credit_rate", ("2020-01-01", 0.01))
    assert len(_asked(module, rows)) == 1
    module["rules"][-1]["versions"][0]["formula"] = "wages * credit_rate"
    assert not _asked(module, rows)
    module["rules"][-1]["versions"][0]["formula"] = "wages + credit_rate"
    # Without the word the 1 is a number like any other.
    assert not _asked(module, rows.replace("Percent of wages", "Part of wages"))


def test_a_sum_in_an_inner_branch_is_read():
    inner = "if a:\n  if b:\n    income + credit_rate\n  else:\n    0\nelse:\n  wages"
    result, (pair,) = _terms(inner)
    assert _names(pair) == {"income", "credit_rate"}
    assert _names(result) == {"income", "credit_rate", "wages"}


@pytest.mark.parametrize("formula", ["a +", "", "a" + " + a" * 5000, "(" * 90 + "a"])
def test_a_formula_that_cannot_be_read_says_nothing(formula):
    result, together = _terms(formula)
    assert not _names(result) and not together


@pytest.mark.parametrize(
    "rules", [None, [], [5, {}], [{"name": "a_rate", "dtype": "Rate"}]]
)
def test_a_module_without_a_percentage_says_nothing(rules):
    assert not _asked({"inputs": None, "rules": rules})
