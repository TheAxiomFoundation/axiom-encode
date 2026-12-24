"""Readings that a law's own words prove. The modules are made up for the tests."""

import json

import pytest

from axiom_encode.harness import proven_readings, reviewed_readings
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp

H3, H4 = "us/statute/26/1/h/3", "us/statute/26/1/h/4"
# 26 U.S.C. 1(h)(3) and (4), as the corpus stores them.
SUM = (
    "(A) net capital gain (determined without regard to paragraph (11)) reduced "
    "(but not below zero) by the sum of— (i) unrecaptured section 1250 gain, and "
    "(ii) 28-percent rate gain, plus"
)
ADJUSTED = (
    "For purposes of this subsection, the term “adjusted net capital gain” means "
    f"the sum of—\n\n{SUM}\n\n(B) qualified dividend income (as defined in "
    "paragraph (11))."
)
CLASS = (
    "For purposes of this subsection, the term “28-percent rate gain” means the "
    "excess (if any) of—\n\n(A) the sum of— (i) collectibles gain; and (ii) section "
    "1202 gain, over\n\n(B) the sum of— (i) collectibles loss; (ii) the net "
    "short-term capital loss; and (iii) the amount of long-term capital loss "
    "carried under section 1212(b)(1)(B) to the taxable year."
)
GAIN = "gain_taxed_at_28_percent_rate"


def rule(cite, name, formula, *quotes, places=("",), dtype="Money", kind="derived"):
    atoms = [
        dict(
            path="versions[0].formula",
            kind="formula",
            source=dict(corpus_citation_path=cite, excerpt=quote),
        )
        for quote in quotes
    ]
    number, *labels = cite.split("/")[3:]
    section = f"26 U.S.C. {number}" + "".join(f"({label})" for label in labels)
    return dict(
        name=name,
        kind=kind,
        entity="TaxUnit",
        dtype=dtype,
        period="Year",
        source=", ".join(section + place for place in places),
        metadata=dict(proof=dict(atoms=atoms)),
        versions=[dict(effective_from="2013-01-01", formula=formula)],
    )


def issues(cite, text, rules, cases):
    """The findings for these rules. Each case is (year, inputs, results)."""
    inputs = sorted({name for _year, given, _results in cases for name in given})
    payload = {
        "format": "rulespec/v1",
        "inputs": [
            dict(name=name, entity="TaxUnit", dtype="Money", period="Year")
            for name in inputs
        ],
        "rules": rules,
    }
    return sc.analyze_complete_source_unit(
        json.dumps(payload),
        text,
        corpus_citation_path=cite,
        test_cases=[
            dict(name=str(i), period=f"{year}-01-01", input=given, output=results)
            for i, (year, given, results) in enumerate(cases)
        ],
        extract_numeric_occurrences=vp.extract_typed_numeric_inventory_occurrences_from_text,
        extract_numeric_grounding_occurrences=vp.extract_typed_numeric_occurrences_from_text,
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    ).issues


def adjusted(change="", gain=GAIN):
    """A module for 1(h)(3), right or wrong in one way, and its cases."""
    special = f"unrecaptured_gain + {gain}"
    if change in ("omitted", "named rate", "yes or no", "unread helper"):
        special = "unrecaptured_gain"
    less = f"net_gain - ({special})"
    rules = [
        rule(H3, "net_gain_less_special_gains", less, SUM, places=["(a)", "(a)(i)"]),
        rule(
            H3,
            "net_gain_after_special_gains",
            "if net_gain_less_special_gains < 0: 0 else: net_gain_less_special_gains",
            SUM,
            places=["(a)"],
        ),
        rule(
            H3,
            "adjusted_net_capital_gain",
            "net_gain_after_special_gains + qualified_dividends",
            ADJUSTED,
            places=["", "(b)"],
        ),
    ]
    words = "(ii) 28-percent rate gain"
    if change == "yes or no":
        rules.append(rule(H3, "has_it", f"{gain} > 0", words, dtype="Judgment"))
    if change == "unread helper":
        rules.append(rule(H3, "helper", gain, words))
    if change == "named rate":
        rules.append(
            rule(H3, "class_rate", "0.28", words, dtype="Rate", kind="parameter")
        )
    cases = []
    # Two cases that differ in the class only, then the difference at zero.
    for net, unrecaptured, amount in ((100, 20, 30), (100, 20, 10), (50, 20, 30)):
        year = 2025 if change == "other year" and amount == 10 else 2024
        special = unrecaptured + (amount if gain in less else 0)
        if special == unrecaptured and net == 50:
            net = 20
        given = dict(
            net_gain=net, unrecaptured_gain=unrecaptured, qualified_dividends=5
        )
        results = dict(
            net_gain_less_special_gains=net - special,
            net_gain_after_special_gains=max(net - special, 0),
            adjusted_net_capital_gain=max(net - special, 0) + 5,
        )
        if change not in ("omitted", "named rate"):
            given[gain] = amount
        if change == "yes or no":
            results["has_it"] = "holds"
        if change == "unread helper":
            results["helper"] = amount
        cases.append((year, given, results))
    return rules, cases


@pytest.mark.parametrize(
    "gain",
    [
        GAIN,
        "section_911_28_percent_rate_gain",
        "capital_gains_28_percent_rate",
        "twenty_eight_percent_rate_gain",
    ],
)
def test_a_module_that_uses_the_class_needs_no_rate(gain):
    assert issues(H3, ADJUSTED, *adjusted(gain=gain)) == ()


@pytest.mark.parametrize(
    "change", ["omitted", "yes or no", "unread helper", "other year"]
)
def test_a_module_that_does_not_show_the_class_keeps_the_demand(change):
    (issue,) = issues(H3, ADJUSTED, *adjusted(change))
    assert issue.check == sc.CHECK_NUMERIC_RECALL_VALUE_UNNAMED.id
    assert "value 0.28 has no named scalar" in issue
    assert "For `28-percent rate gain`, show different results" in issue


def test_another_name_keeps_the_demand():
    (issue,) = issues(H3, ADJUSTED, *adjusted(gain="collectibles_gain"))
    assert "matching 28 percent gain or" in issue


def test_a_module_that_names_the_rate_passes_as_before():
    assert issues(H3, ADJUSTED, *adjusted("named rate")) == ()


def definition(name="twenty_eight_percent_rate_gain", amounts=(70, 90)):
    over = "collectibles_loss + short_term_loss + carried_loss"
    rules = [
        rule(
            H4,
            name,
            f"max(0, collectibles_gain + section_1202_gain - ({over}))",
            CLASS,
        )
    ]
    given = dict(section_1202_gain=5, collectibles_loss=3, short_term_loss=4)
    cases = [
        (2024, given | dict(collectibles_gain=g, carried_loss=8), {name: g - 10})
        for g in amounts
    ]
    return rules, cases


def test_the_definition_names_its_own_result():
    assert not [i for i in issues(H4, CLASS, *definition()) if "0.28" in i]


@pytest.mark.parametrize(
    "change", [dict(name="special_gain"), dict(amounts=(70,)), dict(amounts=(70, 70))]
)
def test_a_definition_without_its_name_or_a_changed_result(change):
    assert [i for i in issues(H4, CLASS, *definition(**change)) if "0.28" in i]


@pytest.mark.parametrize(
    "text",
    [
        "and 28-percent rate gain shall each be determined",
        "28\u2011percent  rate\ngain",
        "(28-Percent Rate Gain)",
    ],
)
def test_the_class_is_read(text):
    (row,) = proven_readings.rows("us/statute/26/911/f", text)
    start, end = reviewed_readings.span(row)
    assert text[start:end] == row["text"]
    assert not row["defines"]


@pytest.mark.parametrize(
    "text",
    [
        "28 percent of the amount of taxable income",
        "28 percent rate gain",
        "a 28-percent rate on gain",
        "25-percent rate gain",
        "128-percent rate gain",
        "28-percent rate gain-sharing",
        "28-percent rate gains",
    ],
)
def test_other_words_are_not_the_class(text):
    assert not [*proven_readings.rows("us/statute/26/1/h", text)]


def test_a_long_list_of_places_keeps_the_demand():
    text = "28-percent rate gain, "
    assert len(reviewed_readings.lookup(H3, text * 20)) == 20
    assert not reviewed_readings.lookup(H3, text * 21)


@pytest.mark.parametrize(
    "cite", [None, "", "us/statute/42/1/h", "us-ca/statute/26/1/h"]
)
def test_other_laws_have_no_such_class(cite):
    assert not reviewed_readings.lookup(cite, ADJUSTED)


def test_the_rate_itself_stays_demanded():
    text = f"{ADJUSTED}\n\nThe tax is 28 percent of the rest."
    found = issues(H3, text, *adjusted())
    assert any("value 0.28 has no named scalar" in issue for issue in found)


def test_a_finding_about_other_words_gets_no_hint():
    rules, cases = adjusted("named rate")
    found = issues(H3, ADJUSTED, rules, cases[:2])
    assert found and not any("28-percent rate gain`, show" in i for i in found)


def test_a_reviewed_entry_for_the_place_wins(monkeypatch):
    (row,) = proven_readings.rows(H3, ADJUSTED)
    entry = row | dict(
        source_text_sha256=reviewed_readings.text_sha256(ADJUSTED), reviewer="A"
    )
    monkeypatch.setattr(reviewed_readings, "load", lambda: (entry,))
    assert reviewed_readings.lookup(H3, ADJUSTED) == (entry,)
