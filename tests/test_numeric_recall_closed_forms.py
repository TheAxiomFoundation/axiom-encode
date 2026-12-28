"""Closed citation, form, address and list forms leave numeric recall.

All source text is synthetic. Every positive case is read by both numeric
gates. Every look-alike keeps its demand.
"""

from __future__ import annotations

import functools

import pytest
import yaml

from axiom_encode.harness import numeric_recall_closed_forms as forms
from axiom_encode.harness import numeric_recall_structural_labels as labels
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.validator_pipeline import (
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)

VA = "us-va/manual/dss/snap/full-manual/page-9"
REG = "us-zz/regulation/agency/chapter-9/block-4"
FR = "be/statute/2020/01/01/2020000001/art-1"
CHECK = "complete-source-unit:numeric-recall/value-unnamed"
INVENTORY = functools.partial(
    extract_typed_numeric_inventory_occurrences_from_text, profile="legacy"
)


def _module(*rules: dict) -> str:
    return yaml.safe_dump({"format": "rulespec/v1", "module": {}, "rules": list(rules)})


def _demanded(source: str, citation: str, content: str | None = None) -> set[float]:
    """The values that both numeric gates demand; they must agree."""

    counted = {
        occurrence.value
        for occurrence in sc.complete_source_numeric_recall_occurrences(
            source,
            corpus_citation_path=citation,
            extract_numeric_occurrences=INVENTORY,
        )
    }
    analysis = sc.analyze_complete_source_unit(
        content or _module(),
        source,
        corpus_citation_path=citation,
        test_cases=None,
        extract_numeric_occurrences=INVENTORY,
        extract_numeric_grounding_occurrences=functools.partial(
            extract_typed_numeric_occurrences_from_text, profile="legacy"
        ),
        extract_named_scalars=extract_named_scalar_occurrences,
        numeric_value_is_grounded=numeric_value_is_grounded,
    )
    typed = {
        float(issue.expected.removeprefix("named scalar for "))
        for issue in analysis.issues
        if getattr(issue, "check", None) == CHECK
    }
    if content is None:
        assert typed == counted
    return typed


def _rules(source: str, citation: str) -> set[str]:
    return {
        item.rule
        for item in labels.structural_label_discharges(
            source, corpus_citation_path=citation
        )
    } & set(forms.CLOSED_FORM_RULES)


def test_every_closed_form_rule_is_registered():
    assert set(forms.CLOSED_FORM_RULES) <= set(labels.STRUCTURAL_LABEL_RULES)


# -- a fraction as the whole formula of a parameter -----------------------------


def _parameter(formula: str, kind: str = "parameter") -> dict:
    return {
        "name": "half_share",
        "kind": kind,
        "versions": [{"effective_from": "2020-01-01", "formula": formula}],
    }


@pytest.mark.parametrize(
    ("formula", "value"),
    [("1 / 2", 0.5), ("1/2", 0.5), ("2 / 3", 2 / 3), ("3/4", 0.75)],
)
def test_a_proper_fraction_names_its_value(formula, value):
    found = extract_named_scalar_occurrences(_module(_parameter(formula)))
    assert [(item.name, item.value) for item in found] == [("half_share", value)]


@pytest.mark.parametrize(
    "rule",
    [
        _parameter("1 / 2", kind="derived"),
        _parameter("2 / 1"),
        _parameter("2 / 2"),
        _parameter("0 / 2"),
        _parameter("1 / 0"),
        _parameter("-1 / 2"),
        _parameter("1 / 2 / 3"),
        _parameter("1 / 2 * income"),
        _parameter("income / 2"),
        _parameter("0.5 / 2"),
    ],
)
def test_another_formula_with_a_slash_names_nothing(rule):
    assert extract_named_scalar_occurrences(_module(rule)) == []


def test_the_fraction_satisfies_recall_and_another_one_does_not():
    source = "The household is entitled to one-half of the allotment."
    assert _demanded(source, REG) == {0.5}
    assert _demanded(source, REG, _module(_parameter("1 / 2"))) == set()
    assert _demanded(source, REG, _module(_parameter("1 / 3"))) == {0.5}


def _dated(*versions: tuple[str, str]) -> dict:
    return {
        "name": "half_share",
        "kind": "parameter",
        "versions": [{"effective_from": d, "formula": f} for d, f in versions],
    }


def _dated_values(rule: dict) -> dict:
    """The named values that the companion-test checks read."""

    content = _module(rule)
    bindings = [(x.name, x.value) for x in extract_named_scalar_occurrences(content)]
    return sc._merge_unambiguous_numeric_bindings(
        sc._constant_rule_environment(yaml.safe_load(content)), bindings
    )


def test_a_fraction_holds_from_its_own_start_as_its_decimal_does():
    fraction = _dated_values(_dated(("2020-01-01", "1 / 2")))
    assert fraction == _dated_values(_dated(("2020-01-01", "0.5")))
    assert fraction["half_share"].versions == (("2020-01-01", "", 0.5),)
    for day, value in (("2019-12-31", None), ("2020-01-01", 0.5)):
        found = sc._formula_environment_for_case(fraction, {"period": day})
        assert found.get("half_share") == value


def test_two_dated_fractions_keep_both_values():
    fractions = _dated_values(_dated(("2020-01-01", "1 / 2"), ("2022-01-01", "3 / 4")))
    assert fractions == _dated_values(
        _dated(("2020-01-01", "0.5"), ("2022-01-01", "0.75"))
    )
    for day, value in (("2021-06-01", 0.5), ("2022-06-01", 0.75)):
        found = sc._formula_environment_for_case(fractions, {"period": day})
        assert found["half_share"] == value


def test_a_derived_fraction_is_no_dated_constant():
    rule = _dated(("2020-01-01", "1 / 2")) | {"kind": "derived"}
    assert "half_share" not in _dated_values(rule)


# -- the English article --------------------------------------------------------


@pytest.mark.parametrize(
    ("source", "kept"),
    [
        ("PAGE 8\n\nan indication from the application is enough.", set()),
        ("She earns $10 an hour.", {10.0}),
        ("The wage is $8.75 an hour.", {8.75}),
        ("The worker counts 3 An applicant files.", {3.0}),
    ],
)
def test_the_english_article_is_no_year(source, kept):
    assert _demanded(source, REG) == kept


def test_only_the_word_an_is_the_article():
    spans = list(forms.english_article_spans("3 ans, 4 jaar, 5 an"))
    assert spans == [(15, 19)]


def test_the_french_year_keeps_its_months_outside_the_us():
    values = {item.value for item in INVENTORY("Une période de 2 ans et de 1 an.")}
    assert {24.0, 12.0} <= values
    assert not labels.structural_label_discharges(
        "Une période de 1 an.", corpus_citation_path=FR
    )


@pytest.mark.parametrize(
    "source", ["The limit is 96 months.", "The limit is 96 months, 8 an hour."]
)
def test_a_printed_value_equal_to_the_dropped_reading_stays(source):
    assert 96.0 in _demanded(source, REG)


# -- paragraph lists ------------------------------------------------------------

LONG = "The office reads the file and keeps a copy of it. " * 14
CONTINUED = (
    "PAGE 10\n\n6) The registrant is ill.\n\n7) Travel is not possible.\n\n"
    "8) Working hours are not suitable."
)


@pytest.mark.parametrize(
    ("source", "citation"),
    [
        (f"Programs:\n\n1) {LONG}\n\n2) The other program.", REG),
        (f"Programs:\n\n1. {LONG}\n\n2. The other program.", REG),
        ("Examples 1) A woman lives here.\n\n2) Individuals share a house.", REG),
        (CONTINUED, VA),
    ],
)
def test_a_run_of_labels_that_open_paragraphs_is_a_list(source, citation):
    assert _demanded(source, citation) == set()
    assert forms.RULE_PARAGRAPH_RUN in _rules(source, citation)


@pytest.mark.parametrize(
    ("source", "citation", "kept"),
    [
        # One label, and a run of two that starts above 1.
        ("PAGE 4\n\n4) Employees who are not on strike.", VA, {4.0}),
        ("PAGE 4\n\n4) The first rule.\n\n5) The next rule.", VA, {4.0, 5.0}),
        # A continued run needs a page unit and the first label of its form.
        (CONTINUED, REG, {6.0, 7.0, 8.0}),
        (
            "PAGE 4\n\nThe size is 3) Bob.\n\n6) The rule.\n\n7) A rule.\n\n8) No rule.",
            VA,
            {3.0, 6.0, 7.0, 8.0},
        ),
        # A gap.
        ("PAGE 4\n\n6) The rule.\n\n7) A rule.\n\n8) No rule.\n\n10) Last.", VA, None),
        # The number counts or keys the item.
        ("PAGE 4\n\n6) Persons pay.\n\n7) Persons wait.\n\n8) Persons go.", VA, None),
        ("PAGE 4\n\n6) Days late.\n\n7) Months late.\n\n8) Years late.", VA, None),
        # Rows of one schedule, whose last row has one more clause.
        (
            "PAGE 4\n\n6) Income limit is $4,000.\n\n7) Income limit is $4,500.\n\n"
            "8) Income limit is $5,000 plus $500 for each additional member.",
            VA,
            None,
        ),
        (
            "PAGE 4\n\n6) Quarters of coverage.\n\n7) Semesters of school.\n\n"
            "8) Points deducted.",
            VA,
            None,
        ),
        ("PAGE 4\n\n6) The rule.\n\n7) A rule.\n\n8) Calendar quarters.", VA, None),
        ("Example 6) The rule.\n\n7) A rule.\n\n8) No rule.", VA, None),
        # Two labels that are too far apart.
        (f"Programs:\n\n1) {LONG * 3}\n\n2) The other program.", REG, {1.0, 2.0}),
        ("PAGE 4\n\n6) Adults pay.\n\n7) Children wait.\n\n8) Cases go.", VA, None),
        (
            "PAGE 4\n\n6) Business days pass.\n\n7) Calendar days pass.\n\n"
            "8) Working days pass.",
            VA,
            None,
        ),
        ("PAGE 4\n\n6) the rule.\n\n7) a rule.\n\n8) no rule.", VA, None),
        (
            "PAGE 4\n\n6) Rooms cost $500.\n\n7) Rooms cost $600.\n\n8) Rooms cost $700.",
            VA,
            None,
        ),
        # The labels open lines, not paragraphs.
        ("PAGE 4\n6) The rule.\n7) A rule.\n8) No rule.", VA, None),
        # Another word than `Examples` before label 1.
        (f"Size 1) {LONG}\n\n2) The other size.", REG, {1.0, 2.0}),
        (f"Examples 2) {LONG}\n\n3) The other case.", REG, {2.0, 3.0}),
    ],
)
def test_other_numbers_before_a_parenthesis_stay(source, citation, kept):
    demanded = _demanded(source, citation)
    assert forms.RULE_PARAGRAPH_RUN not in _rules(source, citation)
    assert demanded == kept if kept is not None else {6.0, 7.0, 8.0} <= demanded


def test_a_value_in_the_item_and_a_repeat_of_a_label_stay():
    source = CONTINUED + "\n\nThe worker allows 7 days and $8."
    assert _demanded(source, VA) == {7.0, 8.0}


# -- citations ------------------------------------------------------------------


@pytest.mark.parametrize(
    "source",
    [
        "As added by P.L.57-1993, SEC.9. Amended by P.L.178-2025, SEC.2.",
        "Benefits under the Act (P.L. 99-498 and 100-50).",
        "Benefits under the Act (P.L. 99-498, 100-50, and 101-239).",
        "Payments under Pub. L. No. 101-201 are excluded.",
    ],
)
def test_public_law_numbers_leave_recall(source):
    assert not _demanded(source, REG) & {99, 498, 100, 50, 101, 201, 239, 1993, 2025}
    assert forms.RULE_PUBLIC_LAW in _rules(source, REG)


@pytest.mark.parametrize(
    ("source", "kept"),
    [
        ("Under P.L. 99-498 and 100-50 the office pays.", {100.0, 50.0}),
        ("The Act (P.L. 99-498 and 100-50 dollars) applies.", {100.0, 50.0}),
        ("The Act (P.L. 99-498) pays 100-50.", {100.0, 50.0}),
        ("The Act (P.L. 99-498 and 100) applies.", {100.0}),
        ("The rule (P.L. 104-193, 18-49, and 50-59).", {18.0, 49.0, 50.0, 59.0}),
    ],
)
def test_numbers_after_a_public_law_stay(source, kept):
    assert kept <= _demanded(source, REG)


@pytest.mark.parametrize("unit", ["percent", "days", "dollars", "%"])
def test_a_public_law_shape_that_a_unit_follows_stays(unit):
    assert _demanded(f"The Act P.L.57-93 {unit} applies.", REG) & {
        57.0,
        93.0,
        0.93,
    }


@pytest.mark.parametrize(
    "source",
    [
        "A center under Section 300x-21 et. seq. of U.S. Code Title 42 is exempt.",
        "Funds under Section 300x- 21 et seq. of Title 42 are exempt.",
    ],
)
def test_a_hyphenated_us_code_section_leaves_recall(source):
    assert _demanded(source, REG) == set()


@pytest.mark.parametrize(
    "source",
    [
        "The amount is 300x-21 dollars.",
        "A sum under Section 300x-21 et seq. of Title 42 dollars is paid.",
        "A center under Section 300x-21 is exempt.",
        "A center under Section 300x-21 et seq. of the plan is exempt.",
        "Under Section 7C, 100x-21 et seq. of Title 42 is paid.",
    ],
)
def test_an_incomplete_us_code_section_stays(source):
    assert _demanded(source, REG) & {21.0, -21.0}


@pytest.mark.parametrize(
    ("source", "rule"),
    [
        (
            "Resources excluded by law. (Admin. Notice A-39-97).",
            forms.RULE_FEDERAL_GUIDANCE,
        ),
        (
            "See Administrative Notice (AN) No. 12-97; it applies.",
            forms.RULE_FEDERAL_GUIDANCE,
        ),
        (
            "See Administrative Notices 12-97, 13-97, and 14-98.",
            forms.RULE_FEDERAL_GUIDANCE,
        ),
        (
            "Verifications are obtained (FNS Policy Memo 82-4).",
            forms.RULE_FEDERAL_GUIDANCE,
        ),
        ("See Policy Memo # 97-11-12 for this.", forms.RULE_FEDERAL_GUIDANCE),
        ("See Policy Memo 82-4 dated May 3.", forms.RULE_FEDERAL_GUIDANCE),
        ("See Policy Memo 82-4, dated May 3.", forms.RULE_FEDERAL_GUIDANCE),
        ("See Policy Memo 82-4, issued in May.", forms.RULE_FEDERAL_GUIDANCE),
        ("Policy Memo 82-4, Indexed Policy Memos", forms.RULE_FEDERAL_GUIDANCE),
        ("Policy Memo 82-4 re: Verification", forms.RULE_FEDERAL_GUIDANCE),
        ("Administrative Notice 12-97 (Part A)", forms.RULE_FEDERAL_GUIDANCE),
        (
            "PAY (FNS Policy Memos 81-1, 81-5, and 81-13 and Admin Notice A-24-91)",
            forms.RULE_FEDERAL_GUIDANCE,
        ),
        (
            "The Relief and Emergency Assistance amendments of 1988.",
            forms.RULE_AMENDMENTS_YEAR,
        ),
        ("Accounts (Internal Revenue Codes 529 and 530).", forms.RULE_REVENUE_CODE),
        ("STANDARD (7 CFR 273.2(g)(1); 274.1)", forms.RULE_CFR_LIST),
        ("STANDARD (7 C.F.R. 273.2; 273.10(e)(2); 274.1)", forms.RULE_CFR_LIST),
    ],
)
def test_a_whole_federal_citation_leaves_recall(source, rule):
    assert _demanded(source, VA) == set()
    assert rule in _rules(source, VA)


def test_a_memo_before_a_bare_number_releases_only_itself():
    source = "See Policy Memo 82-4, No. 92-23."
    assert _demanded(source, VA) == {92.0, 23.0}


@pytest.mark.parametrize(
    ("source", "kept"),
    [
        ("After an Administrative Notice 10-20 days pass.", {10.0, 20.0}),
        ("The notice A-39-97 gives 39 and 97.", {39.0, 97.0}),
        ("See Administrative Notice A-39-97. The limit is 39.", {39.0}),
        ("Administrative Notices 12-97 and 40 persons.", {40.0}),
        ("See Administrative Notice 12-97 and 13-98 for this.", {13.0, 98.0}),
        ("Under the Policy Memo 18-49 percent is paid.", {18.0, 0.49}),
        ("Under the Policy Memo 18-49-10 percent is paid.", {18.0, 0.1}),
        # A unit that comes one word later, or a verb, keeps the whole list.
        ("Policy Memos 81-1 and 10-20 work hours a week.", {10.0, 20.0}),
        ("Policy Memos 81-1, 81-5 and 30-60 consecutive days.", {30.0, 60.0}),
        ("Policy Memos 18-49 and 50-64 are the ages.", {18.0, 49.0, 50.0, 64.0}),
        ("Administrative Notices 10-30 and 20-40 clients.", {10.0, 30.0, 20.0, 40.0}),
        ("Policy Memo 10-20 household members are covered.", {10.0, 20.0}),
        ("Administrative Notice 100-130 FPL", {100.0, 130.0}),
        # A unit after a comma or in parentheses.
        ("Administrative Notice 10-30 (days)", {10.0, 30.0}),
        ("Mail an Administrative Notice 10-13 (not more) days.", {10.0, 13.0}),
        ("Policy Memo 18-49 (years of age)", {18.0, 49.0}),
        ("Policy Memo 10-20 (Part-time hours)", {10.0, 20.0}),
        ("Policy Memos 81-1 and 10-20 (hours a week)", {10.0, 20.0}),
        ("Policy Memo 18-49, years of age.", {18.0, 49.0}),
        ("Policy Memos 81-1, 81-5 and 30-60, consecutive days.", {30.0, 60.0}),
        ("Policy Memo 18-49, 50-64 and 65-99 are the ages.", {18.0, 49.0, 50.0}),
        ("Internal Revenue Codes 529 and 2000 (dollars)", {2000.0}),
        ("Internal Revenue Codes 529 and 2000 ($)", {2000.0}),
        ("Internal Revenue Codes 529 and 2000, the resource limit.", {2000.0}),
        # A heading line does not take the number of the next line.
        ("Policy Memo\n16-59 is the age range for work.", {16.0, 59.0}),
        ("Policy Memos 81-1 and\n\n10-20 work hours a week.", {10.0, 20.0}),
        ("Under the policy memo 18-49 is the age.", {18.0, 49.0}),
        ("The amendments of 1988 persons apply.", {1988.0}),
        ("The amendments of 1988 apply.", {1988.0}),
        ("The State amendments of 2010 set the limit.", {2010.0}),
        ("Under State amendments of 2010 the limit applies.", {2010.0}),
        ("The State Act amendments of 2010 set the limit.", {2010.0}),
        ("The Emergency Assistance amendments of 2010 apply.", {2010.0}),
        ("State Plan Amendments of 2000 eligible households.", {2000.0}),
        ("All Lease Amendments of 2000 square feet.", {2000.0}),
        ("The amendments of 1988 dollars apply.", {1988.0}),
        ("The State Budget amendments of 2000 dollars apply.", {2000.0}),
        ("The State Budget amendments of 2500 apply.", {2500.0}),
        ("The Internal Revenue Codes 529 and 530 dollars apply.", {529.0, 530.0}),
        ("The Internal Revenue Code pays 529 and 530.", {529.0, 530.0}),
        ("Internal Revenue Codes 401, 403 and 60 consecutive days.", {60.0}),
        ("Internal Revenue Codes 401 and 65.", {65.0}),
        ("Internal Revenue Codes 529 and 21 full years", {21.0}),
        ("Internal Revenue Codes 529, 530, and 180 through 240.", {180.0}),
        ("Internal Revenue Codes 529, 530 and 2000 is the limit.", {2000.0}),
        ("Internal Revenue Codes 529 and\n\n600 household members", {600.0}),
        ("STANDARD (7 CFR 273.2; $274.1)", {274.1}),
        ("STANDARD (7 CFR 273.2; 274.1 percent)", {2.741}),
        ("STANDARD (7 CFR 273.2; 130.5)", {130.5}),
        ("STANDARD (29 CFR 4.6; 37.5)", {37.5}),
        ("STANDARD (7 CFR 273.9; 204.1) dollars", {204.1}),
        ("STANDARD $(7 CFR 273.9; 204.1)", {204.1}),
        ("STANDARD 7 CFR 273.2; 274.1 is the limit.", {274.1}),
    ],
)
def test_a_number_beside_a_federal_citation_stays(source, kept):
    demanded = _demanded(source, VA)
    assert {abs(value) for value in demanded} >= kept


AZ = "us-zz/statute/23/23-9791"


@pytest.mark.parametrize(
    "citation",
    [
        "5 U.S.C. chapter 85",
        "5 U. S. C. chapter 2",
        "54 U.S.C. part 7",
        "26 U.S.C. sections 3304 and 3306",
        "49 U.S.C., chapters 21 and 23",
        "26 United States Code section 3306(b)",
        "5 United States Code, chapter 85",
        "5 United\nStates Code\nchapter 85",
        "42 U.S. Code part 7",
        "10 U.S. Code section 2",
    ],
)
def test_the_title_of_a_whole_us_code_citation_leaves_recall(citation):
    source = f"Compensation pursuant to {citation}, payable to a claimant."
    assert _demanded(source, AZ) == set()
    assert forms.RULE_US_CODE_TITLE in _rules(source, AZ)


@pytest.mark.parametrize(
    "act",
    [
        "american recovery and reinvestment act of 2009",
        "automotive products\ntrade act of 1965",
        "employee retirement income security act of 1974",
        "fair labor standards act of 1938",
        "federal supplemental appropriations act of 2008",
        "food stamp act of 1977",
        "railroad retirement act of 1974",
        "trade act of 1974",
        "trade expansion act\nof 1962",
        "unemployment compensation extension act of 2008",
        "workforce investment act of\n1998",
    ],
)
def test_the_year_of_a_listed_lower_case_act_leaves_recall(act):
    source = f"Benefits under the {act}, or the like."
    assert _demanded(source, AZ) == set()
    assert forms.RULE_LOWER_CASE_ACT_YEAR in _rules(source, AZ)


@pytest.mark.parametrize(
    ("source", "kept"),
    [
        # The same number as an amount keeps its demand.
        ("Pursuant to 5 U.S.C. chapter 85. The fee is 5 dollars.", {5.0}),
        ("The trade act of 1974 applies. The limit is 1974 dollars.", {1974.0}),
        # No whole citation: no chapter or section, no title of the Code.
        ("The 5 U.S.C. forms are due.", {5.0}),
        ("The 5 U.S.C. forms 10 are due.", {5.0}),
        ("The 5 United States Code books are due.", {5.0}),
        ("The 5 state code chapter 85 forms are due.", {5.0}),
        ("Under 5 United States Code Chapter 85 it applies.", {5.0}),
        ("The 55 U.S.C. chapter 85 forms are due.", {55.0}),
        # A count of sections, not a title.
        ("Any of 3 United States Code sections 1001 and 1010 applies.", {3.0}),
        # A number in another table cell or paragraph.
        ("Weeks of benefits\n13\tUnited States Code section 3304.", {13.0}),
        ("Duration: 26  United States Code section 3304.", {26.0}),
        ("The limit is 26\n\nUnited States Code section 3304.", {26.0}),
        ("Row 5 U.S.C.\n\nchapter 85 applies.", {5.0}),
        ("Limit 26\nUnited States Code section 3304.", {26.0}),
        ("Under the food stamp\n\nact of 2000 it applies.", {2000.0}),
        ("The fair labor standards act of\n\n1980 for one person.", {1980.0}),
        ("Under the food stamp act of\n\n2000 calories a day.", {2000.0}),
        # A bound number before the citation.
        ("A fee of $5 U.S.C. chapter 85 applies.", {5.0}),
        ("From 10-20 U.S.C. chapter 85 applies.", {20.0}),
        # A unit word after the citation.
        ("Under 5 U.S.C. chapter 85 dollars are paid.", {5.0}),
        ("Under the trade act of 1974 dollars are paid.", {1974.0}),
        # No listed law, no year.
        ("A person who may act of 1974 applies.", {1974.0}),
        ("Under the local budget act of 1974 it applies.", {1974.0}),
        ("Under the free trade act of 1974 it applies.", {1974.0}),
        ("Under a trade act of 1974 it applies.", {1974.0}),
        ("Under the trade act of 1974-A it applies.", {1974.0}),
        ("Under the trade act of 1899 it applies.", {1899.0}),
        ("Under the trade act of 2100 it applies.", {2100.0}),
    ],
)
def test_a_number_that_is_no_state_code_citation_stays(source, kept):
    assert {abs(value) for value in _demanded(source, AZ)} >= kept


# -- the Virginia form code -----------------------------------------------------


@pytest.mark.parametrize(
    "code",
    [
        "032-22-1090-01-eng",
        "032-03-729B-04-spa",
        "B032-01-0921-03-ENG (1/12)",
    ],
)
def test_the_full_virginia_form_code_leaves_recall(code):
    source = f"What is your goal?\n\n{code}\n\nThe limit is $32 for 22 days."
    assert _demanded(source, VA) == {32.0, 22.0}


@pytest.mark.parametrize(
    ("source", "citation"),
    [
        ("Your goal?\n\n032-22-1090-01-eng", REG),
        ("Your goal?\n\n032-22-1090-01", VA),
        ("Your goal?\n\n032-22-1090-eng", VA),
        ("Your goal?\n\n045-22-1090-01-eng", VA),
        ("Your goal?\n\n032-22-1090-01-eng dollars", VA),
        ("Your goal?\n\n$032-22-1090-01-eng", VA),
    ],
)
def test_another_code_stays(source, citation):
    assert _demanded(source, citation) & {22.0, 32.0, 45.0}


# -- postal addresses -----------------------------------------------------------


@pytest.mark.parametrize(
    "source",
    [
        "Civil Rights 1400 Independence Avenue, SW Washington, D.C. 20250-9410; or",
        "Benefit Programs 5600 Cox Road Glen Allen, VA 23060\n\nDear applicant",
        "Office 2001 Mail Service Center Exampleton, NC 27699-2001 Phone",
        "Office 1607 W. Main St. Exampleton, ID 83702 Phone",
        "Office 410 North 8th Street, Suite 12 Exampleton, NY 14607 Phone",
        "The Office of the Register, Washington, D.C. 20401, sells copies.",
    ],
)
def test_a_whole_postal_address_leaves_recall(source):
    assert _demanded(source, VA) == set()


@pytest.mark.parametrize(
    ("source", "kept"),
    [
        ("The office pays $300 Main Street Exampleton, ID 83702.", 300.0),
        ("The office pays $\n300 Main Street Exampleton, ID 83702.", 300.0),
        ("Region 3 3561 Main Street Exampleton, IL 61265", 3561.0),
        ("Families receive 300 West Virginia Street Allowance.", 300.0),
        ("Families receive 300 Main Street in Exampleton.", 300.0),
        ("Allow 300 Percent Income Limit Road Exampleton, ID 83702", 3.0),
        ("The cap in Exampleton, D.C. 20250 dollars is firm.", 20250.0),
        ("The cap in Exampleton, D.C. 20250.50 is firm.", 20250.5),
        ("The cap in exampleton, D.C. 20250 is firm.", 20250.0),
        ("The cap in Exampleton, D.C. 2040 is firm.", 2040.0),
        ("The income in Washington, D.C. 98000 is high.", 98000.0),
        ("Pay 5 Main Street Exampleton, MA 02108 dollars.", 5.0),
        ("Persons over 60 Senior Center Exampleton, MA 02127 are served.", 60.0),
        ("Capacity is 40 Beds. Hope Street Exampleton, MA 02108", 40.0),
        ("Rent standard: 900 East St. Louis, IL 62201", 900.0),
        ("Limit 300 Two Person Road Exampleton, ID 83702", 300.0),
        ("Limit 300 TWO Person Road Exampleton, ID 83702", 300.0),
        ("Limit 300 Twenty Mile Road Exampleton, ID 83702", 300.0),
        ("Pay USD\n410 Main Street Exampleton, MA 02108", 410.0),
        ("Pay USD 410 Main Street, Exampleton, MA 02108", 410.0),
        ("410 Main Street\n\n\nExampleton, MA 02108", 410.0),
        ("Rent standard: 1000 Port St. Lucie, FL 34952", 1000.0),
    ],
)
def test_an_amount_beside_a_place_stays(source, kept):
    assert kept in _demanded(source, VA)


# -- amounts that an earlier attempt at masking lost (#1809) ----------------------


@pytest.mark.parametrize(
    ("source", "kept"),
    [
        ("Under section 7C, 35 per cent of earnings is disregarded.", {0.35}),
        ("Under section 7C, 100 pence is the maximum weekly payment.", {1.0}),
        ("Under section 7C, 100x-2 dollars shall be paid.", {2.0}),
        (
            "At least 236 of the National Housing Act applicants must qualify.",
            {236.0},
        ),
        ("The household gets 100(1.5) dollars.", {100.0, 1.5}),
    ],
)
def test_operative_amounts_near_a_citation_stay(source, kept, monkeypatch):
    now = _demanded(source, REG)
    real = labels.structural_label_discharges
    monkeypatch.setattr(
        sc,
        "structural_label_discharges",
        lambda *args, **kwargs: tuple(
            item
            for item in real(*args, **kwargs)
            if item.rule not in forms.CLOSED_FORM_RULES
        ),
    )
    assert now == _demanded(source, REG)
    assert now & kept


CFR_26 = "us/regulation/26/1/1"
CFR_7 = "us/regulation/7/273/11"


@pytest.mark.parametrize(
    "source",
    [
        "(42 U.S.C., 651 et seq.)",
        "(42 U.S.C.,\n651 et seq.)",
        "( 42 U.S.C., 651 et seq. )",
        "(42 U. S. C., 651 et seq.)",
    ],
)
def test_us_code_comma(source):
    assert _demanded(source, CFR_7) == set()


@pytest.mark.parametrize(
    "source",
    [
        "See § 1.661(c)-1.",
        "§§ 1.162-1 and 1.1402(a)-1",
        "§§ 1.1402(a)-1 through 1.1402(h)-1",
        "Section 1.263(a)-2 provides rules",
        "sections 31.3121(a)-3, 31.3306(b)-2, and 31.3401(a)-4",
        "§ 1.401(a)(9)-9",
    ],
)
def test_treasury_sections(source):
    assert _demanded(source, CFR_26) == set()


@pytest.mark.parametrize(
    "source",
    [
        "Example 1 in paragraph (e)(5) of this section",
        "Example 1 of paragraph (e)(5) of this section",
    ],
)
def test_example_in_paragraph(source):
    assert _demanded(source, CFR_26) == set()


@pytest.mark.parametrize(
    "source,citation,expected",
    [
        ("under 42 U.S.C., 42 persons", CFR_7, {42}),
        ("(42 U.S.C., 42 persons)", CFR_7, {42}),
        ("(42 U.S.C., 651)", CFR_7, {42, 651}),
        ("(42 U.S.C., 1986 ed.)", CFR_7, {42, 1986}),
        ("(55 U.S.C., 651 et seq.)", CFR_7, {55, 651}),
        ("(42 U.S.C., 651.50 et seq.)", CFR_7, {42, 651.5}),
        ("(42 U.S.C., 1,651 et seq.)", CFR_7, {42, 1651}),
        ("(42 CFR, 651 et seq.)", CFR_7, {42, 651}),
        ("$42 U.S.C., 651 et seq.", CFR_7, {42, 651}),
        ("(42\tU.S.C., 651 et seq.)", CFR_7, {42, 651}),
        ("(42\n\nU.S.C., 651 et seq.)", CFR_7, {651}),
        ("(42 U.S.C.,\n\n651 et seq.)", CFR_7, {42, 651}),
        ("(42 U.S.C., 651 et seq.)", FR, {42, 651}),
        ("42 U.S.C., 651 et seq.", CFR_7, {42, 651}),
        ("(42 U.S.C. 651 et seq.)", CFR_7, set()),
    ],
)
def test_us_code_lookalikes(source, citation, expected):
    assert _demanded(source, citation) == expected


@pytest.mark.parametrize(
    "source,citation,expected",
    [
        ("(42 U.S.C., 651 et seq.) pays 651 dollars to 42 persons", CFR_7, {42, 651}),
        ("(42 U.S.C., 651 et seq.) 50 dollars", CFR_7, {50}),
    ],
)
def test_us_code_nearby_amounts(source, citation, expected):
    assert _demanded(source, citation) == expected


@pytest.mark.parametrize(
    "source,citation,expected",
    [
        ("§ 1.661(c)-1.5 of income", CFR_26, {1.5, -1.5}),
        ("See § 1.661(c)-1.", CFR_7, {1, -1}),
        ("See § 1.661(c)-1.", REG, {1, -1}),
    ],
)
def test_treasury_inventory_only(source, citation, expected):
    assert {
        occurrence.value
        for occurrence in sc.complete_source_numeric_recall_occurrences(
            source, corpus_citation_path=citation, extract_numeric_occurrences=INVENTORY
        )
    } == expected


@pytest.mark.parametrize(
    "source,citation,expected",
    [
        ("under § 1.1402(a)-1 the limit is 5 percent", CFR_26, {0.05}),
        ("§ 1.401(a)(9)-6(q)(2)(ii) the limit is $210,000", CFR_26, {210000}),
        ("§ 1.661(c)-1, 2 and 3 persons", CFR_26, {2, 3}),
        ("§ 1.661(c)-1 of the 3 members", CFR_26, {3}),
        ("§ 1.661(c)-1 percent", CFR_26, {0.01}),
        ("§ 1.661(c)-1 dollar", CFR_26, {1, -1}),
        ("§ 1.661(c)-1 2,000", CFR_26, {2000}),
        ("the amount 1.661(c)-1 is paid", CFR_26, {-1}),
        ("§ 1.661(c) - 1 dollar", CFR_26, {1}),
        ("§ 1.410(b)-2T", CFR_26, set()),
        ("§ 1.61-1", CFR_26, set()),
    ],
)
def test_treasury_boundaries(source, citation, expected):
    assert _demanded(source, citation) == expected


@pytest.mark.parametrize(
    "source,citation,expected",
    [
        ("Example 3 in paragraph 5 persons", CFR_26, {3}),
        ("Examples 1 and 2 in paragraph (e)(5) of this section", CFR_26, {1, 2}),
        ("Example 1 in paragraph (e)(5)", CFR_26, {1}),
        (
            "Example 10 of paragraph (a)(4) of this section, except that the tax is $1,000",
            CFR_26,
            {1000},
        ),
        ("Example 1 in paragraph (e)(5) of this section", "us/statute/26/1", {1}),
    ],
)
def test_example_boundaries(source, citation, expected):
    assert _demanded(source, citation) == expected


def test_plain_section_does_not_use_treasury_rule():
    assert forms.RULE_TREASURY_SECTION not in _rules("§ 1.61-1", CFR_26)


def test_comma_rule_requires_comma():
    assert forms.RULE_US_CODE_COMMA not in _rules("(42 U.S.C. 651 et seq.)", CFR_7)


@pytest.mark.parametrize("suffix", ["1.5", "123", "1a", "1ABC"])
def test_treasury_section_end(suffix):
    source = f"§ 1.661(c)-{suffix}"
    assert forms.RULE_TREASURY_SECTION not in _rules(source, CFR_26)


def test_treasury_list_continues_across_plain_sections():
    source = "Sections 1.661(c)-1 or § 1.162-1 to § 1.1402(a)-1, or 1.1402(h)-1"
    assert _demanded(source, CFR_26) == set()


def test_bare_plain_section_keeps_its_demands_in_list():
    source = "Sections 1.661(c)-1 or 1.162-1 to § 1.1402(a)-1, or 1.1402(h)-1"
    assert _demanded(source, CFR_26) == {1.162, 1}
