"""#2971: the condition of a result names a yes-or-no rule that holds the constants.

The sentences and modules are made up. They are not law and not encoder outputs.
"""

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp

ROW = "us/statute/99/9999"
MODULE = "us:statutes/99/9999"
TEXT = (
    "If the person has a 70-day period that crosses 2 tax years, the credit is the "
    "base amount multiplied by 0.20."
)
WORDS = "a 70-day period that crosses 2 tax years"
CROSSES = "period_days == 70 and tax_years_crossed == 2"
CREDIT = "if period_crosses_years: 0.20 * base_amount else: 0"
FACTS = {"base_amount": 1000, "period_days": 70, "tax_years_crossed": 2}
BOTH = {"period_crosses_years": "holds", "credit": 200}


def _rule(name, dtype, formula, excerpt=None, source=ROW):
    rule = {
        "name": name,
        "kind": "derived",
        "entity": "TaxUnit",
        "period": "Year",
        "dtype": dtype,
        "source": source,
        "versions": [{"effective_from": "2020-01-01", "formula": formula}],
    }
    if excerpt:
        proof = {"corpus_citation_path": ROW, "excerpt": excerpt}
        atom = {"path": "versions[0].formula", "kind": "formula", "source": proof}
        rule["metadata"] = {"proof": {"atoms": [atom]}}
    return rule


def _issues(rules, outputs, *, text=TEXT, **facts):
    facts = {**FACTS, **facts}
    content = yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "inputs": [
                {"name": name, "dtype": "Money" if "amount" in name else "Integer"}
                for name in facts
            ],
            "rules": rules,
        }
    )
    case = {
        "name": "a person with the period",
        "period": "2025",
        "input": {f"{MODULE}#input.{name}": value for name, value in facts.items()},
        "output": {f"{MODULE}#{name}": value for name, value in outputs.items()},
    }
    return sc.analyze_complete_source_unit(
        content,
        text,
        corpus_citation_path=ROW,
        test_cases=[case],
        extract_numeric_occurrences=vp.extract_typed_numeric_inventory_occurrences_from_text,
        extract_numeric_grounding_occurrences=vp.extract_typed_numeric_occurrences_from_text,
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    ).issues


def _unwitnessed(rules, outputs, **facts):
    """Findings that no case runs a printed computation."""
    return [
        str(issue)
        for issue in _issues(rules, outputs, **facts)
        if getattr(issue, "check", None) == sc.CHECK_TESTS_FORMULA_BRANCH_UNWITNESSED.id
    ]


def _module(crosses=CROSSES, credit=CREDIT, quote=WORDS):
    return [
        _rule("period_crosses_years", "Judgment", crosses, quote),
        _rule("credit", "Money", credit, TEXT),
    ]


def test_the_constants_may_stand_in_the_condition_or_in_its_rule():
    assert not _unwitnessed(_module(credit=CREDIT.replace(*_INLINE)), BOTH)
    assert not _unwitnessed(_module(), BOTH)


_INLINE = ("period_crosses_years", f"({CROSSES})")


_TOO_SHORT = "if period_crosses_years: 0 else: 0.20 * base_amount"


def test_the_condition_may_reach_the_constants_through_two_rules():
    rules = [
        _rule("period_is_long", "Judgment", "period_days == 70", "a 70-day period"),
        *_module("period_is_long and tax_years_crossed == 2"),
    ]
    assert not _unwitnessed(rules, {**BOTH, "period_is_long": "holds"})
    # A rule that is false can decide too.
    short = _module("period_days < 70 or tax_years_crossed != 2", _TOO_SHORT)
    assert not _unwitnessed(short, {**BOTH, "period_crosses_years": "not_holds"})
    # The rule in the middle is asserted, the one that holds the 70 isn't.
    assert _unwitnessed(rules, BOTH)


@pytest.mark.parametrize(
    ("rules", "outputs", "facts"),
    [
        (_module(CROSSES.replace("70", "71")), BOTH, {"period_days": 71}),
        (_module(), {"credit": 200}, {}),
        (_module(quote=None), BOTH, {}),
        (_module(credit="0.20 * base_amount"), BOTH, {}),
        (
            _module(credit=CREDIT.replace(":", " or base_amount > 0:", 1)),
            {**BOTH, "period_crosses_years": "not_holds"},
            {"period_days": 69},
        ),
        (
            _module(
                credit=CREDIT.replace(
                    "period_crosses_years", "base_amount > 0 or period_crosses_years"
                )
            ),
            BOTH,
            {},
        ),
        (_module(), {**BOTH, "period_crosses_years": "not_holds"}, {}),
        (_module(credit=CREDIT.replace("0.20", "0.30")), {**BOTH, "credit": 300}, {}),
    ],
    ids=[
        "other number",
        "not asserted",
        "quotes nothing",
        "not named",
        "beside another true test",
        "never evaluated",
        "asserted wrongly",
        "other rate",
    ],
)
def test_a_wrong_or_unreached_rule_is_still_refused(rules, outputs, facts):
    assert _unwitnessed(rules, outputs, **facts)


def test_a_helper_with_its_own_if_gives_the_numbers_of_the_branch_it_took():
    crosses = "if period_days == 70: tax_years_crossed == 2 else: false"
    assert not _unwitnessed(_module(crosses), BOTH)


@pytest.mark.parametrize("quotes", [True, False])
@pytest.mark.parametrize(
    ("text", "helper", "credit", "facts", "paid"),
    [
        (
            "(a) If the person has a long period, the credit is 20 percent of the "
            "base amount, increased by 70 dollars.\n"
            "(b) A long period is a period of 70 days or more.",
            "period_days >= 70",
            "0.20 * base_amount",
            {},
            200,
        ),
        (
            "(a) An owner's credit is 20 percent of the base amount.\n"
            "(b) A person is an owner if the person holds at least 20 percent of the "
            "shares.\n(c) The bonus is 30 percent of the other amount.",
            "share_owned >= 0.20",
            "0.30 * base_amount",
            {"share_owned": 0.5},
            300,
        ),
    ],
    ids=["amount missing", "other rate"],
)
def test_a_number_of_another_clause_does_not_stand_in(
    text, helper, credit, facts, paid, quotes
):
    first, second = (line[4:] for line in text.split("\n")[:2])
    rules = [
        _rule("applies", "Judgment", helper, second if quotes else None),
        _rule("credit", "Money", f"if applies: {credit} else: 0", first),
    ]
    outputs = {"applies": "holds", "credit": paid}
    assert _unwitnessed(rules, outputs, text=text, **facts)


def _parameter(name, value, quote):
    rule = _rule(name, "Integer", str(value), quote)
    rule["kind"] = "parameter"
    rule["metadata"]["proof"]["atoms"][0]["kind"] = "parameter"
    return rule


SERVICE = (
    "If you meet the following requirements, the credit is the base amount "
    "multiplied by 0.20: you were a volunteer, and you performed 200 hours "
    "of eligible service."
)
HOURS = "200 hours of eligible service"


def test_a_word_only_condition_can_join_rules_that_quote_numbers():
    rules = [
        _rule("enough_hours", "Judgment", "eligible_hours == 200", HOURS),
        _rule(
            "meets",
            "Judgment",
            "volunteer_count > 0 and enough_hours",
            "you meet the following requirements",
        ),
        _rule("credit", "Money", "if meets: 0.20 * base_amount else: 0", SERVICE),
    ]
    outputs = {"enough_hours": "holds", "meets": "holds", "credit": 200}
    assert not _unwitnessed(
        rules, outputs, text=SERVICE, volunteer_count=1, eligible_hours=200
    )


@pytest.mark.parametrize("quote", ["you performed", "hours of eligible service"])
def test_a_word_only_condition_can_read_a_quoted_parameter(quote):
    rules = [
        _parameter("required_hours", 200, HOURS),
        _rule("enough_hours", "Judgment", "eligible_hours >= required_hours", quote),
        _rule(
            "credit", "Money", "if enough_hours: 0.20 * base_amount else: 0", SERVICE
        ),
    ]
    outputs = {"enough_hours": "holds", "credit": 200}
    assert not _unwitnessed(rules, outputs, text=SERVICE, eligible_hours=200)


@pytest.mark.parametrize("named", [False, True])
@pytest.mark.parametrize("quote", ["has a long period", "long period"])
def test_a_quote_without_a_number_cannot_supply_the_missing_amount(quote, named):
    first = (
        "If the person has a long period, the credit is 20 percent of the "
        "base amount, increased by 70 dollars."
    )
    second = "A long period is a period of 70 days or more."
    parameters = [_parameter("required_days", 70, second)] if named else []
    threshold = "required_days" if named else "70"
    helper = _rule("long_period", "Judgment", f"period_days >= {threshold}", quote)
    if quote == "has a long period":
        helper["metadata"]["proof"]["atoms"] += _rule("", "", "", second)["metadata"][
            "proof"
        ]["atoms"]
    credit = _rule(
        "credit", "Money", "if long_period: 0.20 * base_amount else: 0", first
    )
    outputs = {"long_period": "holds", "credit": 200}
    [finding] = _unwitnessed(
        [*parameters, helper, credit], outputs, text=f"(a) {first}\n(b) {second}"
    )
    assert "formula branch (a)" in finding


TWO = (
    "(a) If the person has a 70-day period that crosses 2 tax years, the credit is "
    "the base amount multiplied by 0.20.\n"
    "(b) If the person has a 70-day period that crosses 2 tax years, the bonus is "
    "the other amount multiplied by 0.20."
)


def test_a_condition_can_supply_numbers_to_both_clauses_it_quotes():
    first, second = (line[4:] for line in TWO.splitlines())
    rules = _module(quote=first)
    rules[0]["metadata"]["proof"]["atoms"] += _rule("", "", "", second)["metadata"][
        "proof"
    ]["atoms"]
    rules[1] = _rule("credit", "Money", CREDIT, first)
    rules.append(_rule("bonus", "Money", CREDIT.replace("base", "other"), second))
    assert not _unwitnessed(rules, {**BOTH, "bonus": 100}, text=TWO, other_amount=500)


def test_the_repair_hint_names_no_rule_of_another_subsection():
    condition = f"if {CROSSES}: "
    credit, bonus = (line[4:] for line in TWO.split("\n"))
    rules = [
        _rule("credit", "Money", condition + "0.30 * base_amount else: 0", credit),
        _rule("bonus", "Money", condition + "0.20 * other_amount else: 0", bonus),
    ]
    outputs = {"credit": 300, "bonus": 100}

    (finding,) = _unwitnessed(rules, outputs, text=TWO, other_amount=500)

    assert "base amount" in finding
    assert "`bonus`" not in finding
    assert "already proves another clause has the same numbers or" in finding
    assert "computes this clause too, quote this clause on it as well" in finding
    # A rule that quotes nothing is still offered: a quote is what it lacks.
    del rules[1]["metadata"]
    findings = _unwitnessed(rules, outputs, text=TWO, other_amount=500)
    assert any("`bonus`" in finding for finding in findings)


APART = TWO.replace(
    "(b) If the person has a 70-day period that crosses 2",
    "(b) If the person has a 90-day period that crosses 3",
).replace("other amount multiplied by 0.20", "other amount multiplied by 0.30")


def test_the_repair_hint_names_a_rule_whose_run_is_not_its_own_clause():
    """One rule computes both clauses, quotes only (a), and the case runs (b)."""
    formula = (
        f"if {CROSSES}: 0.20 * base_amount else: if period_days == 90 and "
        "tax_years_crossed == 3: 0.30 * other_amount else: 0"
    )
    quoted = [line[4:] for line in APART.split("\n")]
    total = _rule("total", "Money", formula, quoted[0])
    facts = {"other_amount": 500, "period_days": 90, "tax_years_crossed": 3}

    def demanded():
        issues = _issues([total], {"total": 150}, text=APART, **facts)
        return [str(i) for i in issues if "[complete-source-unit:formula-output]" in i]

    assert any("`total`" in finding for finding in demanded())
    # The advice works: quoting (b) too clears the demand.
    total["metadata"]["proof"]["atoms"] += _rule("", "", "", quoted[1])["metadata"][
        "proof"
    ]["atoms"]
    assert not demanded()
