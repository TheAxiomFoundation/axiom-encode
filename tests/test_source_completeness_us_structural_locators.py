"""Structural locator shapes in complete-source numeric recall (US sources).

`_us_structural_locator_spans` blanks the digits of a number only when a
positive structure shows that the number locates text: a page edge, a manual
running header and its headings, an Illinois manual code, a citation with a
reporter or code token, a form or release designator, an address, a
telephone line or a numbered list label with a sibling. `Example N:` labels
and `<t> CAR §` titles are left to main's own readings (kept cases below).

Each rule has one positive case (main demands the number; the rule releases
it in both readings: typed recall and the encode eval's positional
occurrence count) and one negative case (a look-alike, mostly a real amount,
that both readings still demand). The double-use cases state one number
once as a locator and once as an amount: the amount keeps its demand.

All source text in this file is synthetic.
"""

from __future__ import annotations

import functools
import re
from collections import Counter

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.validator_pipeline import (
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)

PREFIX = "[complete-source-unit:numeric-recall] Authoritative corpus numeric value "
MANUAL = "us-zz/manual/agency/food-manual/block-3"
IL = "us-il/manual/dhs/csmm/10001/block-1"
REG = "us-zz/regulation/agency/10-1/10-1-2"
POLICY_MANUAL = "us-zz/policy/agency/tea/manual/2024/page-5"


def _extractor():
    return functools.partial(
        extract_typed_numeric_inventory_occurrences_from_text, profile="legacy"
    )


def _occurrence_values(source: str, citation: str) -> set[float]:
    # Rounded as typed recall prints a value (`:g`), so both readings compare.
    return {
        float(f"{float(occurrence.value):g}")
        for occurrence in sc.complete_source_numeric_recall_occurrences(
            source,
            corpus_citation_path=citation,
            extract_numeric_occurrences=_extractor(),
        )
    }


def _source_view_values(source: str, citation: str) -> set[float]:
    """Typed recall's own source view: the occurrences it demands."""

    candidate = yaml.safe_dump({"format": "rulespec/v1", "module": {}, "rules": []})
    analysis = sc.analyze_complete_source_unit(
        candidate,
        source,
        corpus_citation_path=citation,
        test_cases=[],
        extract_numeric_occurrences=_extractor(),
        extract_numeric_grounding_occurrences=functools.partial(
            extract_typed_numeric_occurrences_from_text, profile="legacy"
        ),
        extract_named_scalars=extract_named_scalar_occurrences,
        numeric_value_is_grounded=numeric_value_is_grounded,
    )
    return {float(f"{value:g}") for value in analysis.source_numeric_occurrence_values}


def _typed_recall(source: str, citation: str) -> set[float]:
    candidate = yaml.safe_dump({"format": "rulespec/v1", "module": {}, "rules": []})
    issues = sc.analyze_complete_source_unit(
        candidate,
        source,
        corpus_citation_path=citation,
        test_cases=[],
        extract_numeric_occurrences=_extractor(),
        extract_numeric_grounding_occurrences=functools.partial(
            extract_typed_numeric_occurrences_from_text, profile="legacy"
        ),
        extract_named_scalars=extract_named_scalar_occurrences,
        numeric_value_is_grounded=numeric_value_is_grounded,
    ).issues
    return {
        float(issue[len(PREFIX) :].split(" ", 1)[0])
        for issue in issues
        if issue.startswith(PREFIX)
    }


def _readings(source: str, citation: str) -> tuple[set[float], set[float]]:
    return _typed_recall(source, citation), _occurrence_values(source, citation)


def _main_readings(monkeypatch, source: str, citation: str):
    with monkeypatch.context() as patch:
        patch.setattr(sc, "_us_structural_locator_spans", lambda text, **_: ())
        return _readings(source, citation)


# (rule, citation, source, released value)
RELEASED = [
    pytest.param(
        "page edge: N of M",
        "us-zz/manual/agency/manual/page-10",
        "ABC 100 10 of 18 INTRODUCTION BPB 2026-014 5-1-2026\n\nThe fee is $25.",
        18.0,
        id="page-of-total",
    ),
    pytest.param(
        "page edge: | Page",
        "us-zz/manual/agency/plan/page-42",
        "42 | P a g e State Plan\n\nThe fee is $25.",
        42.0,
        id="page-pipe-page",
    ),
    pytest.param(
        "page edge: Date label",
        "us-zz/policy/agency/plan/page-69",
        "The state assures it will report.\n\nEffective Date: 69 Approval Date:",
        69.0,
        id="page-effective-date-label",
    ),
    pytest.param(
        "page edge: chapter number",
        "us-zz/manual/agency/handbook/page-360",
        "8 Appendix 360 8.1.3 Deductions\n\nThe deduction is $209.",
        8.0,
        id="page-chapter-number",
    ),
    pytest.param(
        "page edge: bulletin",
        "us-zz/manual/agency/manual/page-10",
        "ABC 100 10 of 18 INTRODUCTION BPB 2026-014 5-1-2026\n\nThe fee is $25.",
        2026.0,
        id="page-bulletin-and-date",
    ),
    pytest.param(
        "running header",
        POLICY_MANUAL,
        "TEST ASSISTANCE POLICY MANUAL, SECTION 7000 5000 Termination of Aid "
        "5100 Extended Services (ES)\n\nA family must cooperate.",
        5100.0,
        id="running-header-entry",
    ),
    pytest.param(
        "repeated heading",
        POLICY_MANUAL,
        "TEST ASSISTANCE POLICY MANUAL, SECTION 4000 4100 Work Rules\n\n"
        "4154 Cooperation with Review\n\n4154 Cooperation with Review 07/01/99\n\n"
        "A family must cooperate.",
        4154.0,
        id="repeated-heading",
    ),
    pytest.param(
        "Illinois manual code",
        IL,
        "See PM 22-03-07-j for the rule. The fee is $25.",
        7.0,
        id="illinois-policy-memo-code",
    ),
    pytest.param(
        "N.J.R. citation",
        REG,
        "History. See: 29 N.J.R. 3729(a). The fee is $25.",
        29.0,
        id="register-citation",
    ),
    pytest.param(
        "CMR citation",
        REG,
        "A person who meets the provisions of 106 CMR 704.335 gets $25.",
        106.0,
        id="cmr-title",
    ),
    pytest.param(
        "section sign citation",
        REG,
        "Page 1 § 10:90-4.13 Sanctions apply. The fee is $25.",
        4.13,
        id="section-sign-path",
    ),
    pytest.param(
        "Public Act",
        REG,
        "Enrolled LRB104 20255 HLH 33706 b Public Act 104-0468",
        20255.0,
        id="bill-footer",
    ),
    pytest.param(
        "Public Act",
        REG,
        "The fee is $25. Public Act 104-0468",
        104.0,
        id="public-act-number",
    ),
    pytest.param(
        "Subpart",
        MANUAL,
        "Policy Manual Subpart 15. Arkansas Program pays $25.",
        15.0,
        id="subpart-heading",
    ),
    pytest.param(
        "passage",
        MANUAL,
        "Refer to passage 2640.0509 for proof. The fee is $25.",
        2640.05,
        id="passage-reference",
    ),
    pytest.param(
        "form item",
        MANUAL,
        "Use documentation of item 34 of the SSA-831-U3, the form. The fee is $25.",
        34.0,
        id="form-item",
    ),
    pytest.param(
        "form designator",
        MANUAL,
        'Copy of "filed" I-589 application for Asylum. The fee is $25.',
        589.0,
        id="form-designator",
    ),
    pytest.param(
        "release number",
        MANUAL,
        "The fee is $25.\n\nThis page last updated in Release Number: 25-01 "
        "Release Date: 04/09/2025",
        1.0,
        id="release-number",
    ),
    pytest.param(
        "address: suite",
        MANUAL,
        "Write to Washington Square Suite 150 Lansing. The fee is $25.",
        150.0,
        id="address-suite",
    ),
    pytest.param(
        "address: street",
        MANUAL,
        "Write to Office 210 N Washington Square. The fee is $25.",
        210.0,
        id="address-street",
    ),
    pytest.param(
        "telephone",
        IL,
        "Call the Help Line at 1-800-678-LINK (5465) or write. The fee is $25.",
        5465.0,
        id="telephone-keypad",
    ),
    pytest.param(
        "list label",
        "us-zz/policy/agency/plan/page-3",
        "10.1. Annual Reports. The state assures.\n\n10.2. The state assures.\n\n"
        "The fee is $25.",
        10.1,
        id="list-label-with-sibling",
    ),
]

# (rule, citation, source, value that must still be demanded)
KEPT = [
    pytest.param(
        "page edge",
        "us-zz/manual/agency/manual/page-218",
        "Benefit by Household Size 6691 - 6693\n\n217 6694\n\n218",
        218.0,
        id="table-cell-equal-to-page-index",
    ),
    pytest.param(
        "page edge",
        "us-zz/manual/agency/manual/page-10",
        "10 of 18 children qualify.\n\nThe fee is $25.",
        18.0,
        id="count-of-total-in-prose",
    ),
    pytest.param(
        "page edge",
        "us-zz/manual/agency/manual/page-10",
        "The limit is $10 | Page break\n\nThe fee is $25.",
        10.0,
        id="amount-before-pipe",
    ),
    pytest.param(
        "repeated heading",
        POLICY_MANUAL,
        "4154 Cooperation with Review\n\nA family must cooperate.",
        4154.0,
        id="heading-not-repeated",
    ),
    pytest.param(
        "repeated heading",
        POLICY_MANUAL,
        "1500 Dollars Maximum\n\n1500 Dollars Maximum\n\nThe household pays it.",
        1500.0,
        id="heading-with-quantity-word",
    ),
    pytest.param(
        "Illinois manual code",
        IL,
        "Use 10-01-08 for all cases that require it.",
        8.0,
        id="date-without-designator",
    ),
    pytest.param(
        "Illinois manual code",
        "us-zz/manual/agency/food-manual/block-1",
        "See PM 22-03-07-j for the rule.",
        7.0,
        id="designator-outside-illinois",
    ),
    pytest.param(
        "N.J.R. citation",
        REG,
        "The fee is $29 N.J.R. 3729(a).",
        29.0,
        id="register-shape-after-currency",
    ),
    pytest.param(
        "CMR citation",
        REG,
        "The grant is $106 CMR 704.335.",
        106.0,
        id="cmr-shape-after-currency",
    ),
    pytest.param(
        "section sign citation",
        REG,
        "The rate is 4.13 for each child.",
        4.13,
        id="dotted-amount-without-section-sign",
    ),
    pytest.param(
        "bill footer",
        REG,
        "The cap is 20255 HLH 33706 b.",
        20255.0,
        id="footer-shape-without-lrb",
    ),
    pytest.param(
        "Public Act",
        REG,
        "Act within 104 days of notice.",
        104.0,
        id="days-after-act",
    ),
    pytest.param(
        "Subpart",
        MANUAL,
        "Under Subpart 15 the limit is 15 days.",
        15.0,
        id="subpart-without-heading",
    ),
    pytest.param(
        "Act title year",
        MANUAL,
        "Under the Relief Act, 2023 dollars are counted.",
        2023.0,
        id="act-year-before-unit-word",
    ),
    pytest.param(
        "passage",
        MANUAL,
        "A passage of 2640.05 dollars is counted.",
        2640.05,
        id="passage-without-number",
    ),
    pytest.param(
        "form item",
        MANUAL,
        "Use item 34 of the list for $25.",
        34.0,
        id="item-of-a-list",
    ),
    pytest.param(
        "form designator",
        MANUAL,
        "The 589 application fee is charged.",
        589.0,
        id="number-before-application",
    ),
    pytest.param(
        "release number",
        MANUAL,
        "Number: 25-01 of the children.",
        1.0,
        id="number-without-release-label",
    ),
    pytest.param(
        "address: suite",
        MANUAL,
        "Each suite costs $150 a month.",
        150.0,
        id="amount-for-a-suite",
    ),
    pytest.param(
        "address: street",
        MANUAL,
        "Pay 210 North Carolina families first.",
        210.0,
        id="count-before-place-name",
    ),
    pytest.param(
        "telephone",
        IL,
        "Call 1-800-678-LINK (5466) or write.",
        5466.0,
        id="parenthesised-number-that-does-not-spell",
    ),
    pytest.param(
        "list label",
        "us-zz/policy/agency/plan/page-3",
        "10.1. Annual Reports. The state assures.\n\nThe fee is $25.",
        10.1,
        id="list-label-without-sibling",
    ),
]

KEPT += [
    pytest.param(
        "repeated heading",
        POLICY_MANUAL,
        "Benefit amounts, in dollars:\n\n1000 Monthly Allowance\n1000 Monthly Allowance",
        1000.0,
        id="repeated-table-row-without-running-header",
    ),
    pytest.param(
        "repeated heading",
        POLICY_MANUAL,
        "4154 Cooperation with Review\n\n4154 Cooperation with Review 07/01/99\n\n"
        "A family must cooperate.",
        4154.0,
        id="dated-repeated-line-without-running-header",
    ),
    pytest.param(
        "Arkansas Code of Rules title (left to main's own shape)",
        REG,
        "Arkansas Program 20 CAR § 503-1501. Arkansas Program pays $25.",
        20.0,
        id="car-title-mid-line",
    ),
    pytest.param(
        "example label (left to main's example reading)",
        MANUAL,
        "Example 7: Mr. A receives $25.",
        7.0,
        id="example-label",
    ),
]


def _page(number: int) -> str:
    return f"us-zz/manual/agency/manual/page-{number}"


# Review round 1: a real number equal to the page index, or a year, that a
# page-edge, chapter or Act-year shape read as a locator.
KEPT += [
    pytest.param(
        "page edge: Date label after prose",
        _page(60),
        "Individuals age 60 Effective Date: 10/01/2025\n\nThe fee is $25.",
        60.0,
        id="age-before-a-date-label",
    ),
    pytest.param(
        "page edge: Date label after prose",
        _page(3),
        "The fee is $25.\n\nHousehold of 3 Approval Date: 1/1/2026",
        3.0,
        id="household-size-before-a-date-label",
    ),
    pytest.param(
        "page edge: | Page after prose",
        _page(3),
        "The fee is $25.\n\nMaximum allotment for 3 | Page",
        3.0,
        id="household-size-before-page-mark",
    ),
    pytest.param(
        "page edge: N of M after prose",
        _page(4),
        "Household of 4 of 8 SNAP households\n\nThe fee is $25.",
        8.0,
        id="count-of-total-after-prose",
    ),
    pytest.param(
        "page edge: N of M after prose",
        _page(185),
        "Gross limit 185 of 200 FPL\n\nThe fee is $25.",
        185.0,
        id="percent-of-poverty-after-prose",
    ),
    pytest.param(
        "page edge: N of M after a sentence",
        _page(10),
        "Pay 10 hours. 10 of 18 INTRODUCTION",
        18.0,
        id="page-shape-after-a-sentence",
    ),
    pytest.param(
        "page edge: N of M with a unit word",
        _page(5),
        "5 of 7 ABAWD months\n\nThe fee is $25.",
        7.0,
        id="count-of-total-before-unit-word",
    ),
    pytest.param(
        "page edge: chapter",
        _page(20),
        "20 Percent Deduction 20 20.1 applies\n\nThe fee is $25.",
        20.0,
        id="chapter-title-with-quantity-word",
    ),
    pytest.param(
        "Act title year",
        MANUAL,
        "The Act, 2025 Benefit Year is effective.",
        2025.0,
        id="act-year-before-a-capital-word",
    ),
    pytest.param(
        "Act title year",
        MANUAL,
        "Effective under the Farm Bill Act, 2018 Households must report.",
        2018.0,
        id="act-year-before-households",
    ),
    pytest.param(
        "Act title year",
        MANUAL,
        "Income under the Act, 2023 (as amended) is counted.",
        2023.0,
        id="act-without-a-capitalized-name-word",
    ),
]

# Review round 2: amounts that look like page furniture or headings.
KEPT += [
    pytest.param(
        "page edge: N of M without a page label",
        _page(36),
        "36 of 36 ABAWD\n\nThe fee is $25.",
        36.0,
        id="count-of-months-equal-to-page-index",
    ),
    pytest.param(
        "heading: title names an amount",
        POLICY_MANUAL,
        "TEST ASSISTANCE POLICY MANUAL, SECTION 4000 4100 Work Rules\n\n"
        "1850 Gross Income Standard\n1850 Gross Income Standard 07/01/99\n",
        1850.0,
        id="dated-heading-with-amount-title",
    ),
    pytest.param(
        "heading: outside the section numbering",
        POLICY_MANUAL,
        "TEST ASSISTANCE POLICY MANUAL, SECTION 4000 4100 Work Rules\n\n"
        "1730 Cooperation with Review\n1730 Cooperation with Review 07/01/99\n",
        1730.0,
        id="dated-heading-outside-section-family",
    ),
    pytest.param(
        "running header: entry names an amount",
        POLICY_MANUAL,
        "TEST ASSISTANCE POLICY MANUAL, SECTION 7000 5000 Termination of Aid "
        "1500 Maximum Grant\n\nThe grant is paid monthly.",
        1500.0,
        id="header-entry-with-amount-title",
    ),
]

KEPT += [
    pytest.param(
        "N.J.R. citation before a unit word",
        REG,
        "The grant is 29 N.J.R. 3729(a) dollars.",
        29.0,
        id="register-shape-before-unit-word",
    ),
]

# Review round 3 (nits): each input keeps its demand in both readings.
KEPT += [
    pytest.param(
        "page edge: N of M before a unit word in capitals",
        _page(3),
        "BEM 100 3 of 12 MONTHS\n\nThe fee is $25.",
        12.0,
        id="labelled-of-total-before-months",
    ),
    pytest.param(
        "page edge: N of M before a lower-case noun",
        _page(3),
        "BEM 100 3 of 12 adults\n\nThe fee is $25.",
        12.0,
        id="labelled-of-total-before-adults",
    ),
    pytest.param(
        "page edge: bare N of M cut by a parenthesis",
        _page(3),
        "The fee is $25.\n\n3 of 12)",
        12.0,
        id="bare-of-total-before-parenthesis",
    ),
    pytest.param(
        "page edge: bare N of M before a pipe and prose",
        _page(2),
        "2 of 3 | adults must register\n\nThe fee is $25.",
        3.0,
        id="bare-of-total-before-pipe-and-prose",
    ),
    pytest.param(
        "page edge: | Page and the same number as a period",
        _page(7),
        "7 | Page 7 days to respond\n\nThe fee is $25.",
        7.0,
        id="page-mark-and-period-agree-in-both-readings",
    ),
    pytest.param(
        "heading: title names an amount",
        POLICY_MANUAL,
        "TEST ASSISTANCE POLICY MANUAL, SECTION 4000 4100 Work Rules\n\n"
        "4150 Earnings Ceiling 07/01/99\nThe ceiling is\n4150 Earnings Ceiling\n",
        4150.0,
        id="earnings-ceiling-heading",
    ),
    pytest.param(
        "heading: a copy that continues a sentence",
        POLICY_MANUAL,
        "TEST ASSISTANCE POLICY MANUAL, SECTION 4000 4100 Work Rules\n\n"
        "4150 Work Review 07/01/99\nThe review is\n4150 Work Review\n",
        4150.0,
        id="heading-copy-after-an-open-sentence",
    ),
    pytest.param(
        "list label before a quantity word",
        _page(3),
        "12.5. Percent For Gross\n12.6. Percent For Net\n",
        12.5,
        id="list-label-before-percent",
    ),
    pytest.param(
        "form designator in lower case",
        MANUAL,
        "The a-1500 form costs money.",
        1500.0,
        id="lower-case-series-before-form",
    ),
    pytest.param(
        "Act title year before `is`",
        MANUAL,
        "The Food Stamp Act, 2025 is the year benefits start.",
        2025.0,
        id="act-year-before-is",
    ),
]

KEPT += [
    pytest.param(
        "page edge: unit word later on the labelled N of M line",
        _page(3),
        "BEM 100 3 of 12 SNAP MONTHS\n\nThe fee is $25.",
        12.0,
        id="labelled-of-total-before-acronym-and-months",
    ),
    pytest.param(
        "heading: title names a wage",
        POLICY_MANUAL,
        "TEST ASSISTANCE POLICY MANUAL, SECTION 4000 4100 Work Rules\n\n"
        "4150 Wage Review 07/01/99\n\n4150 Wage Review\n",
        4150.0,
        id="wage-heading",
    ),
]

KEPT += [
    pytest.param(
        "address: suite number before a range",
        MANUAL,
        "Suite 150 \u2013 200 dollars are paid.",
        150.0,
        id="suite-number-before-range",
    ),
    pytest.param(
        "address: suite number before a fraction",
        MANUAL,
        "Suite 150 1/2 is counted.",
        150.0,
        id="suite-number-before-fraction",
    ),
    pytest.param(
        "page edge: labelled N of M whose label repeats M",
        _page(3),
        "TANF 60 3 of 60 ABAWD\n\nThe fee is $25.",
        60.0,
        id="label-number-equals-total",
    ),
    pytest.param(
        "page edge: Date variant outside the state-plan footer",
        _page(60),
        "Notice Date: 60 Review Date: next\n\nThe fee is $25.",
        60.0,
        id="date-shape-outside-state-plan-footer",
    ),
    pytest.param(
        "page edge: | Page line with a quantity word",
        _page(10),
        "The fee is $25.\n\n10 | Page minimum hours",
        10.0,
        id="page-mark-before-quantity-words",
    ),
    pytest.param(
        "page edge: | Page line with money",
        _page(3),
        "3 | Page $25\n\nThe fee applies.",
        3.0,
        id="page-mark-before-money",
    ),
    pytest.param(
        "page edge: a number cut by a line break",
        _page(2),
        "The limit is $1,\n2 | Page",
        2.0,
        id="page-mark-after-cut-number",
    ),
]

KEPT += [
    pytest.param(
        "page edge: the page number twice on its line",
        _page(3),
        "3 | Page Group 3 Households\n\nThe fee is $25.",
        3.0,
        id="page-number-twice-on-line",
    ),
    pytest.param(
        "page edge: Date footer other than the state-plan footer",
        _page(60),
        "Notice Date: 60 Approval Date:\n\nThe fee is $25.",
        60.0,
        id="date-footer-without-effective-date",
    ),
]

KEPT += [
    pytest.param(
        "list label before an amount word on its line",
        _page(3),
        "1.1. Income limit is $25\n1.2. Resource limit\n",
        1.1,
        id="list-label-before-income-limit",
    ),
    pytest.param(
        "address followed by an amount word",
        MANUAL,
        "Families receive 300 West Virginia Street Allowance.",
        300.0,
        id="street-shape-before-allowance",
    ),
]

RELEASED_ROUND3 = []
RELEASED += RELEASED_ROUND3

# The year in an Act's title is left to main: the same year can be stated as
# an operative date (review round 3), so it keeps its demand.
KEPT += [
    pytest.param(
        "Act title year (left to main)",
        MANUAL,
        "The Consolidated Appropriations Act, 2023 (the Omnibus) ended the $25 fee.",
        2023.0,
        id="act-title-year",
    ),
    pytest.param(
        "Act title year (left to main)",
        MANUAL,
        "On that day the American Relief Act, 2025 was signed into law. Pay $25.",
        2025.0,
        id="act-year-before-was-signed",
    ),
]

# Inventory review: shapes next to an existing recognizer. The reader never
# changes the recall text, so it can only remove demands.
MONOTONIC = [
    pytest.param(
        "us-ma/regulation/106-cmr/364/120",
        "A household that receives a Notice of Expiration, as discussed in "
        "Section 106 CMR 366.310, shall not be subject to proration.",
        id="cmr-citation-read-by-main",
    ),
    pytest.param(
        "us-ms/manual/mdhs/snap-policy-manual/part-14/1.12",
        "Complaints go to the Regional Office, Food and Nutrition Services, "
        "77 Forsyth Street SW, Suite 112, Atlanta, GA 30303-3427.",
        id="address-read-by-main",
    ),
]


def _occurrence_multiset(source: str, citation: str):
    return Counter(
        (occurrence.start, occurrence.end, float(occurrence.value))
        for occurrence in sc.complete_source_numeric_recall_occurrences(
            source,
            corpus_citation_path=citation,
            extract_numeric_occurrences=_extractor(),
        )
    )


def _all_cases():
    for group in (RELEASED, KEPT):
        for param in group:
            _rule, citation, source, _value = param.values
            yield citation, source
    for param in DOUBLE_USE + MONOTONIC:
        yield param.values[0], param.values[1]


@pytest.mark.parametrize(("citation", "source"), MONOTONIC)
def test_inventory_shape_gains_no_demand(monkeypatch, citation, source):
    with monkeypatch.context() as patch:
        patch.setattr(sc, "_us_structural_locator_spans", lambda text, **_: ())
        main_occurrences = _occurrence_multiset(source, citation)
        main_typed = _typed_recall(source, citation)
    assert not _occurrence_multiset(source, citation) - main_occurrences
    assert _typed_recall(source, citation) <= main_typed


def test_reader_only_removes_demands(monkeypatch):
    for citation, source in _all_cases():
        with monkeypatch.context() as patch:
            patch.setattr(sc, "_us_structural_locator_spans", lambda text, **_: ())
            main_occurrences = _occurrence_multiset(source, citation)
            main_typed = _typed_recall(source, citation)
        assert not _occurrence_multiset(source, citation) - main_occurrences, source
        assert _typed_recall(source, citation) <= main_typed, source


# One number, twice: once a locator, once an amount (same digits).
DOUBLE_USE = [
    pytest.param(
        "us-zz/manual/agency/plan/page-150",
        "150 | P a g e State Plan\n\nThe limit is $150.",
        150.0,
        id="page-number-and-amount",
    ),
    pytest.param(
        POLICY_MANUAL,
        "TEST ASSISTANCE POLICY MANUAL, SECTION 4000 4100 Work Rules\n\n"
        "4154 Cooperation with Review\n\n4154 Cooperation with Review 07/01/99\n\n"
        "The limit is $4154.",
        4154.0,
        id="heading-number-and-amount",
    ),
    pytest.param(
        MANUAL,
        "Write to Washington Square Suite 150 Lansing. The limit is $150.",
        150.0,
        id="suite-number-and-amount",
    ),
    pytest.param(
        IL,
        "See PM 22-03-07-j. Pay it within 7 days.",
        7.0,
        id="code-segment-and-period",
    ),
]


@pytest.mark.parametrize(("rule", "citation", "source", "value"), RELEASED)
def test_rule_releases_the_locator(monkeypatch, rule, citation, source, value):
    main_typed, main_occurrences = _main_readings(monkeypatch, source, citation)
    assert value in main_typed and value in main_occurrences, rule
    typed, occurrences = _readings(source, citation)
    assert value not in typed, rule
    assert value not in occurrences, rule
    # Typed recall's source view drops the same occurrence.
    assert value not in _source_view_values(source, citation), rule
    # The amount of the sentence keeps its demand.
    if "$25" in source:
        assert 25.0 in typed and 25.0 in occurrences


@pytest.mark.parametrize("ending", ["\n", "\r\n", "\n\n"])
@pytest.mark.parametrize(
    ("following", "read_across"),
    [
        ("The fee is", set()),
        ("Days of eligibility cost", set()),
        # The count reads `2026` and the next line's `Percent` as 20.26 too. That
        # reading stays as it was.
        ("Percent of income over", {20.26}),
    ],
)
def test_the_head_of_a_reference_table_names_its_bulletin(
    monkeypatch, ending, following, read_across
):
    citation = "us-mi/manual/agency/reference/250/page-3"
    head = "ABC 250 3 of 8 INCOME LIMITS RFB 2026-007 10-1-2026"
    source = f"{head}{ending}{following} $25."
    spans = sorted(
        span
        for span in sc._us_structural_locator_spans(
            source, corpus_citation_path=citation
        )
        if span[0] >= head.index("RFB")
    )
    # Each part of the number and of the day, at its own place.
    parts = ["2026", "007", "10", "1", "2026"]
    assert [source[start:end] for start, end in spans] == parts
    assert [start for start, _end in spans] == [
        match.start()
        for match in re.finditer("[0-9]+", head)
        if match.start() > head.index("RFB")
    ]
    # Of the head, only the page and the total are still asked for.
    typed, counted = _readings(source, citation)
    assert typed == {3.0, 8.0, 25.0}
    assert counted == {3.0, 8.0, 25.0} | read_across
    assert read_across <= _main_readings(monkeypatch, source, citation)[1]


@pytest.mark.parametrize(
    ("citation", "head"),
    [
        # Another State, another page, no page of a total, small letters, no last word.
        (
            "us-ca/manual/agency/reference/250/page-3",
            "ABC 250 3 of 8 INCOME LIMITS RFB",
        ),
        (
            "us-mi/manual/agency/reference/250/page-4",
            "ABC 250 3 of 8 INCOME LIMITS RFB",
        ),
        (
            "us-mi/manual/agency/reference/250/page-3",
            "ABC 250 3 of 2 INCOME LIMITS RFB",
        ),
        ("us-mi/manual/agency/reference/250/page-3", "ABC 250 INCOME LIMITS RFB"),
        ("us-mi/manual/agency/reference/250/page-3", "Bids due for RFB"),
        ("us-mi/manual/agency/reference/250/page-3", "ABC 250 3 of 8 Bids due RFB"),
    ],
)
def test_a_bulletin_outside_such_a_head_keeps_its_demand(citation, head):
    for rest in ("2026-007 10-15-2027", "2026-007 10-15-2027 or 30 days"):
        source = f"{head} {rest}\n\nThe fee is $25."
        spans = sc._us_structural_locator_spans(source, corpus_citation_path=citation)
        assert not [span for span in spans if span[0] >= source.index("RFB")]


def test_a_bulletin_with_more_on_its_line_keeps_its_demand(monkeypatch):
    citation = "us-mi/manual/agency/reference/250/page-3"
    head = "ABC 250 3 of 8 INCOME LIMITS RFB 2026-007 10-15-2027"
    # Main names the first 2026 already.
    bulletin = {7.0, 10.0, 15.0, 2027.0}
    for more in (" or 30 days", " 30 days", " and later"):
        source = f"{head}{more}\n\nThe fee is $25."
        main = _main_readings(monkeypatch, source, citation)
        assert bulletin <= main[1]
        for before, after in zip(main, _readings(source, citation), strict=True):
            assert bulletin & before <= after
        spans = sc._us_structural_locator_spans(source, corpus_citation_path=citation)
        assert not [span for span in spans if span[0] >= source.index("RFB")]


@pytest.mark.parametrize(("rule", "citation", "source", "value"), KEPT)
def test_look_alike_keeps_its_demand(monkeypatch, rule, citation, source, value):
    main_typed, main_occurrences = _main_readings(monkeypatch, source, citation)
    typed, occurrences = _readings(source, citation)
    assert value in main_typed and value in main_occurrences, rule
    assert value in typed and value in occurrences, rule


@pytest.mark.parametrize(("citation", "source", "value"), DOUBLE_USE)
def test_double_use_keeps_the_amount(citation, source, value):
    typed, occurrences = _readings(source, citation)
    assert value in typed
    assert value in occurrences


def test_rules_are_inert_outside_us_sources():
    source = "Write to Washington Square Suite 150 Lansing. Example 7: it."
    assert sc._us_structural_locator_spans(source, corpus_citation_path="uk/x/y") == ()


def test_only_digits_are_blanked():
    source = "See: 29 N.J.R. 3729(a), then Example 7: it."
    spans = sc._us_structural_locator_spans(source, corpus_citation_path=REG)
    assert spans
    assert all(source[start:end].isdigit() for start, end in spans)


def test_partly_covered_occurrence_is_not_a_locator():
    source = "Code 2026-014 applies."
    start = source.index("2026")
    positions = frozenset(range(start, start + 4))
    assert sc._structural_locator_occurrence(source, (start, start + 4), positions)
    assert not sc._structural_locator_occurrence(source, (start, start + 8), positions)


def test_both_readings_release_the_same_values(monkeypatch):
    for citation, source in _all_cases():
        with monkeypatch.context() as patch:
            patch.setattr(sc, "_us_structural_locator_spans", lambda text, **_: ())
            main_typed, main_occurrences = _readings(source, citation)
        typed, occurrences = _readings(source, citation)
        both = main_typed & main_occurrences
        assert (both - typed) == (both - occurrences), source
