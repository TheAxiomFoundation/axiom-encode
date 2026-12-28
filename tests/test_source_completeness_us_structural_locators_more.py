"""Second set of structural locator shapes in complete-source numeric recall.

`_us_structural_locator_spans_more` adds positive shapes to the structural
reader: mid-line list markers with a sibling marker, letter-spaced headings,
dotted contents leaders, manual headers (change notices, policy numbers,
section headings), cross-reference designators (chapter
references, figures, codes, directives, forms, register numbers), code
citations and their citation lists, and addresses.

Each rule has one positive case (main demands the number; the rule releases
it in both readings: typed recall and the encode eval's positional
occurrence count) and at least one look-alike that both readings still
demand. The double-use cases state one number once as a locator and once as
an amount: the amount keeps its demand. A property test composes random
fragments and checks that the reader only removes demands and that both
readings agree.

All source text in this file is synthetic.
"""

from __future__ import annotations

import functools
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from axiom_encode.harness import numeric_recall_structural_labels
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.validator_pipeline import (
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)

PREFIX = "[complete-source-unit:numeric-recall] Authoritative corpus numeric value "
MANUAL = "us-zz/manual/agency/food-manual/block-3"
IA = "us-ia/manual/agency/em/7-b/page-3"
SC = "us-sc/manual/agency/snap-manual/page-263"
GA = "us-ga/manual/agency/snap/3005/block-1"
NC = "us-nc/manual/agency/fns/fns-700-hearings/page-6"
FL = "us-fl/manual/agency/policy-manual/2600-calculation-of-benefits/page-75"
MA = "us-ma/regulation/agency/106-cmr/704/704.230"
NJ = "us-nj/regulation/njac-10-87/10-87-12.6"
NY = "us-ny/manual/agency/employment-policy-manual/385-10/p-7"
REG = "us-zz/regulation/agency/10-1/10-1-2"
NCREG = "us-nc/regulation/ncac/10a/71u/0402"


def _extractor():
    return functools.partial(
        extract_typed_numeric_inventory_occurrences_from_text, profile="legacy"
    )


def _occurrence_values(source: str, citation: str) -> set[float]:
    return {
        float(f"{float(occurrence.value):g}")
        for occurrence in sc.complete_source_numeric_recall_occurrences(
            source,
            corpus_citation_path=citation,
            extract_numeric_occurrences=_extractor(),
        )
    }


def _occurrence_multiset(source: str, citation: str):
    return Counter(
        (occurrence.start, occurrence.end, float(occurrence.value))
        for occurrence in sc.complete_source_numeric_recall_occurrences(
            source,
            corpus_citation_path=citation,
            extract_numeric_occurrences=_extractor(),
        )
    )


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


def _main(patch):
    patch.setattr(sc, "_us_structural_locator_spans_more", lambda text, **_: [])
    # The inline list rule proves some of the same labels by another route.
    patch.setattr(
        numeric_recall_structural_labels,
        "inline_list_ordinal_discharges",
        lambda text, **_: (),
    )
    # So do the rules of `numeric_recall_document_labels` for a list label and a CFR part.
    patch.setattr(sc, "document_label_discharges", lambda *_, **__: ())


def _main_readings(monkeypatch, source: str, citation: str):
    with monkeypatch.context() as patch:
        _main(patch)
        return _readings(source, citation)


# (rule, citation, source, value released). `$25` in a source must stay demanded.
RELEASED = [
    pytest.param(
        "list-marker",
        MANUAL,
        "Act on the change. 1. Evaluate it. 2. Deny the application. 3. Close it. "
        "The fee is $25.",
        2.0,
        id="list-marker-mid-line",
    ),
    pytest.param(
        "list-marker-paren",
        MANUAL,
        "the official shall act; 1) a recipient may apply. 2) A plan is due. 3) Close "
        "it. Pay $25.",
        2.0,
        id="list-marker-parenthesis",
    ),
    pytest.param(
        "spaced-header-page",
        SC,
        "S N A P M A N U A L\n\n263\n\nThe claim is adjusted. The fee is $25.",
        263.0,
        id="page-after-letter-spaced-header",
    ),
    pytest.param(
        "ga-header",
        GA,
        "Effective Date: July 2025 Chapter: 3000 Policy Number: 3005 Previous MT "
        "Number(s): MT-31 Updated or Reviewed in MT: MT-55\n\nThe fee is $25.",
        3005.0,
        id="georgia-policy-number",
    ),
    pytest.param(
        "change-notice",
        NC,
        "6 Section 700 Change #17-2021 SEPTEMBER 20, 2021 HEARINGS\n\nThe fee is $25.",
        2021.0,
        id="change-notice-number",
    ),
    pytest.param(
        "nc-heading",
        NC,
        "The worker acts.\n\n700.12\n\nREDUCTION OR TERMINATION PRIOR TO HEARING\n\n"
        "The fee is $25.",
        700.12,
        id="section-heading-of-the-path",
    ),
    pytest.param(
        "ia-chapter-ref",
        IA,
        "For income rules, see 7-E, Standard Deduction. The fee is $25.",
        7.0,
        id="iowa-chapter-reference",
    ),
    pytest.param(
        "figure",
        NY,
        "Enter the month (see Fig. 13), then press Enter. The fee is $25.",
        13.0,
        id="figure-number",
    ),
    pytest.param(
        "directive",
        NY,
        "See 09-INF-20 for job search. The fee is $25.",
        9.0,
        id="directive-number",
    ),
    pytest.param(
        "uscis-form",
        MANUAL,
        "Accept an I-551 with category code CU6. The fee is $25.",
        551.0,
        id="uscis-form-number",
    ),
    pytest.param(
        "sc-change-log",
        SC,
        "effective October 1, 2024. 11.1 (2) Net Income Eligibility Standards: "
        "This section has been updated. The fee is $25.",
        11.1,
        id="change-log-section-heading",
    ),
    pytest.param(
        "nj-register",
        NJ,
        "History. Amended by R. 1990 d.437 for the plan. The fee is $25.",
        1990.0,
        id="register-document-number",
    ),
    pytest.param(
        "nycrr",
        NY,
        "as described in 18 NYCRR 385.6 and 385.7. The fee is $25.",
        18.0,
        id="nycrr-title",
    ),
    pytest.param(
        "iac",
        IA,
        "Legal reference: 7 CFR 273.2(a)-(c), 441 IAC 65.2(234) Anyone can apply. "
        "The fee is $25.",
        441.0,
        id="iac-title",
    ),
    pytest.param(
        "ncac",
        NCREG,
        "SECTION .0300 - FORMS\n\n10A NCAC 71U .0301 FARM INCOME. The fee is $25.",
        0.0301,
        id="ncac-rule-number",
    ),
    pytest.param(
        "cfr-part",
        IA,
        "Legal reference: 7 CFR part 273 Definitions follow. The fee is $25.",
        7.0,
        id="cfr-part",
    ),
    pytest.param(
        "pa-code",
        MANUAL,
        "See Chapter 576.\n\n55 Pa. Code § 501.9(b) Reissued March 1. The fee is $25.",
        55.0,
        id="pennsylvania-code-section",
    ),
    pytest.param(
        "address-initial",
        MANUAL,
        "Write to 233 N. Michigan Avenue, Chicago. The fee is $25.",
        233.0,
        id="address-with-initial",
    ),
    pytest.param(
        "code-list",
        NCREG,
        "History Note: Authority G.S. 108A-25; 143B-153; 7 U.S.C. 2016. The fee is $25.",
        153.0,
        id="general-statutes-list",
    ),
    pytest.param(
        "code-list-same-chapter",
        NCREG,
        "History Note: Authority G.S. 108-25, 108-64 apply. The fee is $25.",
        64.0,
        id="same-chapter-citation-list",
    ),
    pytest.param(
        "fl-heading",
        FL,
        "Proof is needed.\n\n2640.0509 Proof That an Unpaid Bill is Owed\n\n"
        "The fee is $25.",
        2640.05,
        id="florida-passage-heading",
    ),
    pytest.param(
        "ma-footer",
        MA,
        "Financial Eligibility | Chapter | 704 .00 3/2018 | (1 of 3) | Page | 704.235 "
        "The fee is $25.",
        704.235,
        id="massachusetts-page-footer",
    ),
]

# (rule, citation, source, value kept): look-alikes that state an amount.
KEPT = [
    pytest.param(
        "list-marker",
        MANUAL,
        "Act on the change. 3. Evaluate it within the period.",
        3.0,
        id="list-marker-without-sibling",
    ),
    pytest.param(
        "list-marker",
        MANUAL,
        "Act on it. 3. Ask. 4. Evaluate it. 5. Days later the case closes.",
        5.0,
        id="list-marker-before-quantity-word",
    ),
    pytest.param(
        "list-marker",
        MANUAL,
        "Verify the cost; 1. Ask the unit; 2. Ask the provider.",
        2.0,
        id="two-markers-are-not-a-run",
    ),
    pytest.param(
        "list-marker",
        MANUAL,
        "See pp. 1. Ask the unit. 2. Ask the provider. 3. Close it.",
        1.0,
        id="number-after-an-abbreviation",
    ),
    pytest.param(
        "nc-heading",
        NC,
        "The worker acts.\n\nBenefit amounts, in dollars:\n700.12 REDUCTION OR TERMINATION",
        700.12,
        id="heading-under-a-caption",
    ),
    pytest.param(
        "change-notice",
        NC,
        "6 Section 999 Change #01-2022 January 11, 2022 Count $40.",
        2022.0,
        id="change-notice-of-another-section",
    ),
    pytest.param(
        "change-notice",
        NC,
        "17 Section 700 Change #01-2022 January 11, 2022 Count $40.",
        2022.0,
        id="change-notice-of-another-page",
    ),
    pytest.param(
        "cfr-part",
        IA,
        "At least 7 CFR Part 273 applies.",
        7.0,
        id="cfr-title-after-a-quantity",
    ),
    pytest.param(
        "spaced-heading",
        SC,
        "Multiply by 8 . 1 3 and round the result.",
        8.0,
        id="spaced-digits-without-spaced-heading",
    ),
    pytest.param(
        "spaced-header-page",
        SC,
        "S N A P M A N U A L\n\n264 adjustment of the claim.",
        264.0,
        id="line-number-not-the-page",
    ),
    pytest.param(
        "contents-leader",
        IA,
        "Shelter .......... 34 Utility Limits .......... 35 Rent .......... 38",
        35.0,
        id="leader-title-names-an-amount",
    ),
    pytest.param(
        "contents-leader",
        IA,
        "Table of Contents\nShelter .......... 194 Rent .......... 357 Food .......... 75",
        357.0,
        id="leader-numbers-decrease",
    ),
    pytest.param(
        "contents-leader",
        IA,
        "Table of Contents\nShelter .......... 34 Rent .......... 35",
        35.0,
        id="two-leaders-are-not-contents",
    ),
    pytest.param(
        "contents-leader",
        IA,
        "Table of Contents\nHousehold of one .......... 291\nHousehold of two .......... 535"
        "\nHousehold of three .......... 766",
        535.0,
        id="contents-title-names-a-household-size",
    ),
    pytest.param(
        "contents-leader",
        IA,
        "Reapplications .......... 34 Deactivating a Card .......... 35 Complaints ....... 38",
        35.0,
        id="leaders-without-a-contents-cue",
    ),
    pytest.param(
        "list-marker",
        MANUAL,
        "Rules. 1. Ask. 2. Verify. 3. Record."
        + " Staff keep the file." * 80
        + " The fee is due. 4. Then pay it.",
        4.0,
        id="run-outside-the-local-window",
    ),
    pytest.param(
        "spaced-heading",
        SC,
        "Rate:\n2 . 5 P E R C E N T of income.",
        2.0,
        id="spaced-heading-spells-a-unit",
    ),
    pytest.param(
        "spaced-header-page",
        "us-zz/manual/agency/food-manual/page-3",
        "S N A P M A N U A L\n3 adjustment of the claim.",
        3.0,
        id="page-number-opens-a-sentence-line",
    ),
    pytest.param(
        "code-list",
        "us-tn/manual/agency/snap/30/block-1",
        "T.C.A. § 71-5-1, 2-3 for the plan.",
        2.0,
        id="list-token-of-another-shape",
    ),
    pytest.param(
        "figure",
        NY,
        "The rate is Figure 13% of income.",
        0.13,
        id="figure-before-percent-sign",
    ),
    pytest.param(
        "contents-leader",
        IA,
        "Table of Contents\nShelter .......... 34 Rent .......... 35 per month "
        "Food .......... 38",
        35.0,
        id="leader-number-before-per-unit",
    ),
    pytest.param(
        "spaced-heading",
        SC,
        "The rate 8 . 1 3 A B A W D S apply.",
        8.0,
        id="spaced-heading-inside-a-sentence",
    ),
    pytest.param(
        "list-marker",
        MANUAL,
        "Steps. 1. Ask. 3. Verify. 5. Record.",
        3.0,
        id="markers-that-skip-numbers",
    ),
    pytest.param(
        "list-marker",
        MANUAL,
        "Certification period? 12. Households report. Interim? 13. Households "
        "report. Final? 14. Households close.",
        12.0,
        id="answers-after-questions",
    ),
    pytest.param(
        "list-marker",
        MANUAL,
        "How many? 1. Then what? 2. And next? 3. Done.",
        2.0,
        id="numbers-after-question-marks",
    ),
    pytest.param(
        "list-marker",
        MANUAL,
        "Steps. 1. Ask the office. 2. Verify it. 3. Calendar quarters end.",
        3.0,
        id="number-before-a-calendar-word",
    ),
    pytest.param(
        "list-marker",
        MANUAL,
        "Go. 19. Ask the office. 20. File the form. 21. Wait for it.",
        20.0,
        id="run-that-does-not-start-at-one",
    ),
    pytest.param(
        "list-marker",
        MANUAL,
        "Size. 1. Adult. 2. Adults. 3. Adults.",
        2.0,
        id="count-nouns-after-numbers",
    ),
    pytest.param(
        "ia-chapter-ref",
        IA,
        "Benefits last up to 7-E.",
        7.0,
        id="number-after-up-to",
    ),
    pytest.param(
        "uscis-form",
        MANUAL,
        "Tier I-50 residents qualify.",
        50.0,
        id="form-shape-before-a-population-noun",
    ),
    pytest.param(
        "nc-section-ref",
        NC,
        "The shelter cap is (see 198.00).",
        198.0,
        id="bare-amount-after-see",
    ),
    pytest.param(
        "list-marker",
        MANUAL,
        "Go. 1) Ask. 2. Verify. 3) Record. Size. 2. Ask. 4. Go.",
        3.0,
        id="mixed-marker-kinds-are-not-one-run",
    ),
    pytest.param(
        "code-list",
        NCREG,
        "G.S. 108A-25, 18-64 apply.",
        18.0,
        id="bare-range-after-a-citation",
    ),
    pytest.param(
        "spaced-header-page",
        "us-zz/manual/agency/food-manual/page-12",
        "S N A P M A N U A L\n30\n\nThe household applies.",
        30.0,
        id="header-number-is-not-the-page",
    ),
    pytest.param(
        "zip",
        MANUAL,
        "Benefits go to residents of Pennsylvania 15000 families.",
        15000.0,
        id="state-name-before-a-count",
    ),
    pytest.param(
        "code",
        MANUAL,
        "The reason 3 applies and status 2 households and charge 25 count.",
        25.0,
        id="code-label-nouns-without-code",
    ),
    pytest.param(
        "code-list",
        NCREG,
        "History Note: Authority G.S. 108A-25; 143B-153 households apply.",
        153.0,
        id="citation-token-before-a-count-noun",
    ),
    pytest.param(
        "spaced-heading",
        SC,
        "Rate.\n2 . 5 P E R C E N T\nof income.",
        2.0,
        id="whole-line-spaced-unit",
    ),
    pytest.param(
        "spaced-heading",
        SC,
        "The rate 8 . 1 3 A B A W D S\nThe household applies.",
        8.0,
        id="spaced-heading-after-words-on-its-line",
    ),
    pytest.param(
        "spaced-heading",
        SC,
        "Read it.\n8 . 1 3 A B A W D S apply to all.",
        8.0,
        id="spaced-heading-followed-by-prose",
    ),
    pytest.param(
        "contents-leader",
        IA,
        "Table of Contents\nShelter .......... 34 Rent .......... 35 days Food .......... 38",
        35.0,
        id="leader-number-before-unit-word",
    ),
    pytest.param(
        "ga-header",
        GA,
        "Policy Number: 3005 Previous MT Number(s): MT-31 dollars",
        3005.0,
        id="georgia-number-without-label",
    ),
    pytest.param(
        "change-notice",
        NC,
        "Each change # 17 - 2021 households must report.",
        17.0,
        id="change-without-date",
    ),
    pytest.param(
        "change-notice",
        NC,
        "Each change # 17 - 2021 SEPTEMBER households must report.",
        17.0,
        id="change-with-month-but-no-day",
    ),
    pytest.param(
        "change-notice",
        NC,
        "Each change # 17 - 2021 cost 20, 2021 households.",
        17.0,
        id="change-with-day-but-no-month",
    ),
    pytest.param(
        "nc-heading",
        NC,
        "The worker acts.\n\n700.12\n\nBENEFIT LEVELS FOR HEARINGS",
        700.12,
        id="heading-title-names-an-amount",
    ),
    pytest.param(
        "ia-chapter-ref",
        IA,
        "Allow 7-D hours of work per week.",
        7.0,
        id="number-dash-letter-before-a-word",
    ),
    pytest.param(
        "figure",
        NY,
        "The rate is Figure 13 percent of income.",
        0.13,
        id="figure-before-percent",
    ),
    pytest.param(
        "code",
        NY,
        "The charge code 60 days rule applies.",
        60.0,
        id="code-number-before-unit-word",
    ),
    pytest.param(
        "directive",
        NY,
        "Wait 09-20 days for the reply.",
        9.0,
        id="range-without-directive-token",
    ),
    pytest.param(
        "uscis-form",
        MANUAL,
        "Use W-551 for the household.",
        551.0,
        id="other-letter-designator",
    ),
    pytest.param(
        "nc-section-ref",
        NC,
        "If the member fails, refer to $255.01 for the fee.",
        255.01,
        id="money-after-refer-to",
    ),
    pytest.param(
        "sc-change-log",
        SC,
        "effective October 1, 2024. 11.1 Net Income Standards are raised.",
        11.1,
        id="number-without-this-section",
    ),
    pytest.param(
        "sc-change-log",
        SC,
        "effective October 1, 2024. 11.1 Income Standards: The limit rises.",
        11.1,
        id="heading-colon-without-this-section",
    ),
    pytest.param(
        "ia-chapter-ref",
        IA,
        "Class 7-B applicants qualify for the plan.",
        7.0,
        id="number-dash-letter-without-reference-end",
    ),
    pytest.param(
        "code",
        NY,
        "The size code 4 household pays more.",
        4.0,
        id="code-without-a-code-label",
    ),
    pytest.param(
        "nj-register",
        NJ,
        "The income in 1990 d.437 households counted.",
        1990.0,
        id="year-without-register-token",
    ),
    pytest.param(
        "nycrr",
        NY,
        "as described in 18 NYC 385.6 programs.",
        18.0,
        id="token-is-not-nycrr",
    ),
    pytest.param(
        "ncac",
        NCREG,
        "SECTION .0300 dollars - FORMS apply.",
        0.03,
        id="section-without-dot",
    ),
    pytest.param(
        "address-initial",
        MANUAL,
        "Write to 233 N. Michigan Avenue, Allowance office.",
        233.0,
        id="address-before-amount-word",
    ),
    pytest.param(
        "zip",
        MANUAL,
        "Households in Maryland 21290 dollars apply.",
        21290.0,
        id="state-name-before-amount",
    ),
    pytest.param(
        "zip",
        MANUAL,
        "The cap for large households 21290 applies.",
        21290.0,
        id="five-digits-after-a-common-word",
    ),
    pytest.param(
        "code-list",
        NCREG,
        "Authority G.S. 108A-25 days apply.",
        25.0,
        id="citation-before-unit-word",
    ),
    pytest.param(
        "fl-heading",
        FL,
        "Proof is needed.\n\n3100.01 Proof That an Unpaid Bill is Owed",
        3100.01,
        id="heading-outside-the-path-chapter",
    ),
    pytest.param(
        "fl-heading",
        FL,
        "Proof is needed.\n\nBenefit amounts, in dollars:\n2640.0509 Proof That an Unpaid Bill",
        2640.05,
        id="florida-heading-under-a-caption",
    ),
    pytest.param(
        "ma-footer",
        MA,
        "Financial Eligibility | Chapter | 705 .00 3/2018 | (1 of 3) | Page | 705.235",
        705.235,
        id="footer-of-another-part",
    ),
]

DOUBLE_USE = [
    pytest.param(
        SC,
        "S N A P M A N U A L\n\n263 adjustment of the claim. The limit is $263.",
        263.0,
        id="page-number-and-amount",
    ),
    pytest.param(
        NC,
        "The worker acts.\n\n700.12\n\nREDUCTION OR TERMINATION\n\nPay 700.12 dollars.",
        700.12,
        id="heading-number-and-amount",
    ),
    pytest.param(
        MANUAL,
        "Act on it. 1. Evaluate it. 2. Deny it. The limit is 2 months.",
        2.0,
        id="list-marker-and-period",
    ),
]


# Review inputs (PR 2486): each value is a count, an amount or an age that the
# first version of the reader released. All stay demanded in both readings.
REVIEW_KEPT = [
    pytest.param(
        "us-zz/manual/agency/food-manual/block-3",
        "Contents of the Standard Utility Allowance\nHeat ........ 118\nLimited ........ 212\nSingle ........ 288\n",
        (118.0, 212.0, 288.0),
        id="review2-c3-1-lead-cue",
    ),
    pytest.param(
        "us-zz/manual/agency/food-manual/block-3",
        "Index of Benefit Levels\nShelter ........ 105\nMedical ........ 135\nDependent care ........ 175\n",
        (105.0, 135.0, 175.0),
        id="review2-c3-2-lead-cue",
    ),
    pytest.param(
        "us-zz/manual/agency/food-manual/block-3",
        "Table of Contents\nIntroduction ........ 1\nEligibility ........ 4\nResources ........ 9\n\nShelter costs table\nRent ........ 105\nMortgage ........ 135\nDependent care ........ 175\n",
        (105.0, 135.0, 175.0),
        id="review2-c3-3-lead-cue",
    ),
    pytest.param(
        "us-zz/manual/agency/food-manual/block-3",
        "Contents\nLorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. Lorem ipsum dolor sit amet. \nShelter ........ 105\nMedical ........ 135\nDependent care ........ 175\n",
        (105.0, 135.0, 175.0),
        id="review2-c3-4-lead-cue",
    ),
    pytest.param(
        "us-zz/manual/agency/food-manual/block-3",
        "Contents of a vehicle are not counted. The table follows.\nRent ........ 105\nMortgage ........ 135\nChild support ........ 175\n",
        (105.0, 135.0, 175.0),
        id="review2-c3-5-lead-cue",
    ),
    pytest.param(
        "us-zz/manual/agency/food-manual/block-3",
        "INDEX\nCategorical eligibility ........ 105\nExcess shelter ........ 135\nHomeless shelter ........ 175\n",
        (105.0, 135.0, 175.0),
        id="review2-c3-6-lead-cue",
    ),
    pytest.param(
        "us-zz/manual/agency/food-manual/block-3",
        "Contents\nResources ........ 250\nVehicles ........ 475\nBurial plots ........ 500\n",
        (250.0, 475.0, 500.0),
        id="review2-c3-7-lead-cue",
    ),
    pytest.param(
        "us-zz/manual/agency/food-manual/block-3",
        "Contents\nElderly ........ 35\nDisabled ........ 35\nStudents ........ 40\n",
        (35.0, 40.0),
        id="review2-c3-8-lead-cue",
    ),
    pytest.param(
        "us-zz/manual/agency/food-manual/block-3",
        "Contents\nChildren ........ 100\nAdults ........ 150\nElderly ........ 200\n",
        (100.0, 150.0, 200.0),
        id="review2-c3-9-lead-cue",
    ),
    pytest.param(
        "us-zz/manual/agency/food-manual/block-3",
        "Contents\nMonthly ........ 100\nQuarterly ........ 300\nSemiannual ........ 600\n",
        (100.0, 300.0, 600.0),
        id="review2-c3-10-lead-cue",
    ),
    pytest.param(
        "us-zz/manual/agency/food-manual/block-3",
        "Contents\nResources ........ 250\nFPL ........ 300\nGross ........ 400\n",
        (250.0, 300.0, 400.0),
        id="review2-c3-12-lead-cue",
    ),
    pytest.param(
        "us-zz/manual/agency/food-manual/block-3",
        "Contents\nEarned income disregard ........ 20\nShelter deduction cap ........ 744\n Medical ........ 800\n",
        (800.0,),
        id="review2-c3-13-lead-cue",
    ),
    pytest.param(
        "us-zz/manual/agency/food-manual/block-3",
        "Contents\nMileage ........ 58\nCar ........ 65\nTruck ........ 70\n",
        (58.0, 65.0, 70.0),
        id="review2-c3-14-lead-cue",
    ),
    pytest.param(
        "us-zz/manual/agency/food-manual/block-3",
        "Contents\nPersons ........ 1\nMembers ........ 2\nChildren ........ 3\n",
        (3.0,),
        id="review2-c3-15-lead-cue",
    ),
    pytest.param(
        "us-zz/manual/agency/food-manual/block-3",
        "Contents\nFirst resources ........ 100\nSecond resources ........ 200\nThird resources ........ 300\n",
        (100.0, 200.0, 300.0),
        id="review2-c3-33-lead-word",
    ),
    pytest.param(
        "us-zz/manual/agency/food-manual/block-3",
        "Contents\nFirst children ........ 100\nSecond children ........ 200\nThird children ........ 300\n",
        (100.0, 200.0, 300.0),
        id="review2-c3-42-lead-word",
    ),
    pytest.param(
        "us-zz/manual/agency/food-manual/block-3",
        "Contents\nFirst adults ........ 100\nSecond adults ........ 200\nThird adults ........ 300\n",
        (100.0, 200.0, 300.0),
        id="review2-c3-43-lead-word",
    ),
    pytest.param(
        "us-zz/manual/agency/food-manual/block-3",
        "Contents\nResources ........ 2 750\nElderly resources ........ 4 250\nVehicle ........ 4 650\n",
        (2.0, 4.0),
        id="review2-c3-45-lead-sep",
    ),
    pytest.param(
        "us-zz/manual/agency/food-manual/block-3",
        "Minimum household size: 1. Larger households use the table. 2. Verify. 3. Record.",
        (1.0, 2.0, 3.0),
        id="review2-c3-56-list",
    ),
    pytest.param(
        "us-zz/manual/agency/food-manual/block-3",
        "The limit. 1 3 . 0 P O V E R T Y applies to households.",
        (1.0, 3.0),
        id="review2-c3-70-spaced",
    ),
    pytest.param(
        "us-zz/manual/agency/food-manual/block-3",
        "Rate. 2 . 5 R A T E S apply.",
        (2.0, 5.0),
        id="review2-c3-72-spaced",
    ),
    pytest.param(
        "us-zz/manual/agency/food-manual/block-3",
        "Limit. 1 . 3 0 L I M I T S apply.",
        (1.0, 3.0),
        id="review2-c3-73-spaced",
    ),
    pytest.param(
        "us-zz/manual/agency/food-manual/block-3",
        "Shelter. 7 . 4 4 S H E L T E R C A P applies.",
        (4.0, 7.0),
        id="review2-c3-74-spaced",
    ),
    pytest.param(
        "us-zz/manual/agency/food-manual/page-12",
        "R E S O U R C E G U I D E\n12\n",
        (12.0,),
        id="review2-c3-79-spaced-hdr",
    ),
    pytest.param(
        "us-nc/manual/agency/fns/fns-255-income/page-6",
        "G.S. 108A-25, 18-64 apply.",
        (18.0, 64.0),
        id="review2-c3-81-code",
    ),
    pytest.param(
        "us-nc/manual/agency/fns/fns-255-income/page-6",
        "G.S. 108A-25, 18-64.",
        (18.0, 64.0),
        id="review2-c3-83-code",
    ),
    pytest.param(
        "us-nc/manual/agency/fns/fns-255-income/page-6",
        "G.S. 108A-25, 60-65, and 130-200.",
        (60.0, 65.0, 130.0, 200.0),
        id="review2-c3-84-code",
    ),
    pytest.param(
        "us-zz/manual/agency/food-manual/block-3",
        "The standards rise with the Consumer Price Index each October.\nShelter ........ 105\nMedical ........ 135\nDependent care ........ 175\n",
        (105.0, 135.0, 175.0),
        id="review2-c4-0-lead-cue",
    ),
    pytest.param(
        "us-zz/manual/agency/food-manual/block-3",
        "See the Index at the end.\nExcess medical ........ 35\nHomeless shelter ........ 179\nChild support ........ 200\n",
        (35.0, 179.0, 200.0),
        id="review2-c4-2-lead-cue",
    ),
    pytest.param(
        "us-zz/manual/agency/food-manual/block-3",
        "Contents\nIntroduction ........ 1\nEligibility ........ 4\n\nHomeless shelter ........ 179\n",
        (1.0, 4.0, 179.0),
        id="review2-c4-3-lead-cue",
    ),
    pytest.param(
        "us-zz/manual/agency/food-manual/block-3",
        "Contents\nIntroduction ........ 1\nEligibility ........ 4\nResources ........ 9\nMileage reimbursement ........ 67\n",
        (67.0,),
        id="review2-c4-4-lead-cue",
    ),
    pytest.param(
        "us-zz/manual/agency/food-manual/block-3",
        "Index\nAlaska ........ 100\nHawaii ........ 200\nGuam ........ 300\n",
        (100.0, 200.0, 300.0),
        id="review2-c4-5-lead-cue",
    ),
    pytest.param(
        "us-zz/manual/agency/food-manual/block-3",
        "Maximum number of vehicles excluded: 1. Steps. 2. Ask. 3. Verify.",
        (1.0, 2.0, 3.0),
        id="review2-c4-6-list",
    ),
    pytest.param(
        "us-zz/manual/agency/food-manual/block-3",
        "The limit is 4, or 5. Elderly households differ. Steps. 6. Ask. 7. Verify.",
        (5.0,),
        id="review2-c5-0-or",
    ),
    pytest.param(
        "us-zz/manual/agency/food-manual/block-3",
        "Count 2; or 3. Elderly members count. Do. 4. Ask. 5. Verify.",
        (3.0,),
        id="review2-c5-2-or",
    ),
    pytest.param(
        "us-zz/manual/agency/food-manual/block-3",
        "Use the table for a household of 1, 2, or 3. Larger households use the other table. Items: 1. Ask. 2. Verify. 3. Record.",
        (3.0,),
        id="review-c1-2-list",
    ),
    pytest.param(
        "us-zz/manual/agency/food-manual/block-3",
        "Free care for ages 1, 2, and 3. Children older get none. Items: 1. Ask. 2. Verify. 3. Record.",
        (3.0,),
        id="review-c1-3-list",
    ),
    pytest.param(
        "us-zz/manual/agency/food-manual/block-3",
        "Household of one ........ 291\nHousehold of two ........ 535\nHousehold of three ........ 766\nHousehold of four ........ 975\n",
        (291.0, 535.0, 766.0, 975.0),
        id="review-c1-13-leader",
    ),
    pytest.param(
        "us-zz/manual/agency/food-manual/block-3",
        "Telephone ........ 38\nWater and sewer ........ 52\nHeating and cooling ........ 418\n",
        (38.0, 52.0, 418.0),
        id="review-c1-14-leader",
    ),
    pytest.param(
        "us-zz/manual/agency/food-manual/block-3",
        "One ........ 23\nTwo ........ 41\nThree ........ 59\nFour ........ 75\n",
        (23.0, 41.0, 59.0, 75.0),
        id="review-c1-16-leader",
    ),
    pytest.param(
        "us-zz/manual/agency/food-manual/block-3",
        "Elderly member ........ 35\nDisabled member ........ 35\nChild support ........ 150\n",
        (150.0,),
        id="review-c1-18-leader",
    ),
    pytest.param(
        "us-zz/manual/agency/food-manual/block-3",
        "Each additional person ........ 211 per month\nEach additional child ........ 300 per month\nEach additional adult ........ 400 per month\n",
        (300.0, 400.0),
        id="review-c1-19-leader",
    ),
    pytest.param(
        "us-zz/manual/agency/food-manual/block-3",
        "Under age six ........ 100\nAge six to twelve ........ 150\nOver twelve ........ 200\n",
        (200.0,),
        id="review-c1-20-leader",
    ),
    pytest.param(
        "us-zz/manual/agency/food-manual/block-3",
        "The rate is 2 . 5 P E R C E N T of income.",
        (2.0, 5.0),
        id="review-c1-23-spaced",
    ),
    pytest.param(
        "us-zz/manual/agency/food-manual/block-3",
        "Pay $ 1 . 5 0 E A C H M O N T H for the card.",
        (1.0, 5.0),
        id="review-c1-24-spaced",
    ),
    pytest.param(
        "us-zz/manual/agency/food-manual/block-3",
        "Interest 7 . 25 A N N U A L applies.",
        (7.0, 25.0),
        id="review-c1-25-spaced",
    ),
    pytest.param(
        "us-zz/manual/agency/food-manual/page-3",
        "S N A P M A N U A L\n3 1.5 is the factor.",
        (3.0,),
        id="review-c1-29-spaced-hdr",
    ),
    pytest.param(
        "us-zz/manual/agency/food-manual/page-60",
        "T A B L E\n60\n",
        (60.0,),
        id="review-c1-30-spaced-hdr",
    ),
    pytest.param(
        "us-zz/manual/agency/food-manual/page-18",
        "A G E L I M I T\n18 or older adults work.",
        (18.0,),
        id="review-c1-31-spaced-hdr",
    ),
    pytest.param(
        "us-ia/manual/agency/em/7-b/page-3",
        "Children aged 5-B. qualify.",
        (5.0,),
        id="review-c2-12-ia",
    ),
    pytest.param(
        "us-ia/manual/agency/em/7-b/page-3",
        "Allotment of 3-A for each.",
        (3.0,),
        id="review-c2-13-ia",
    ),
    pytest.param(
        "us-ia/manual/agency/em/7-b/page-3",
        "Count 2-C) as one.",
        (2.0,),
        id="review-c2-15-ia",
    ),
    pytest.param(
        "us-zz/manual/agency/food-manual/block-3",
        "See Fig. 12 households must apply.",
        (12.0,),
        id="review-c2-18-fig",
    ),
    pytest.param(
        "us-zz/manual/agency/food-manual/block-3",
        "Figure 2-1 limit, Figure 200 limit.",
        (1.0, 2.0, 200.0),
        id="review-c2-19-fig",
    ),
    pytest.param(
        "us-zz/manual/agency/food-manual/block-3",
        "The allotment is Figure 25 dollars. Fig. 75 per month.",
        (75.0,),
        id="review-c2-20-fig",
    ),
    pytest.param(
        "us-zz/manual/agency/food-manual/block-3",
        "The value of N-100 is the count.",
        (100.0,),
        id="review-c2-34-form",
    ),
    pytest.param(
        "us-nc/manual/agency/fns/fns-700-hearings/page-6",
        "See 150.00 per month.",
        (150.0,),
        id="review-c2-39-ncref",
    ),
    pytest.param(
        "us-nc/manual/agency/fns/fns-700-hearings/page-6",
        "Referenced in 500.25 for each.",
        (500.25,),
        id="review-c2-40-ncref",
    ),
    pytest.param(
        "us-sc/manual/agency/snap-manual/page-263",
        "Done) 10.5 Benefit: This section pays.",
        (10.5,),
        id="review-c2-45-sc",
    ),
    pytest.param(
        "us-nc/manual/agency/fns/fns-700-hearings/page-6",
        "G.S. 108A-25, 18-64 adults must work.",
        (18.0, 64.0),
        id="review-c2-69-cl",
    ),
    pytest.param(
        "us-zz/manual/agency/food-manual/block-3",
        "T.C.A. § 71-5-1, 2-3 children may enroll.",
        (2.0, 3.0),
        id="review-c2-70-cl",
    ),
    pytest.param(
        "us-zz/manual/agency/food-manual/block-3",
        "Tenn. Code Ann. § 71-5-1 and 100-200 households.",
        (100.0, 200.0),
        id="review-c2-72-cl",
    ),
    pytest.param(
        "us-nc/manual/agency/fns/fns-255-income/page-6",
        "Total 255.25 ELDERLY ADULTS",
        (255.25,),
        id="review-c2-78-nch",
    ),
]


@pytest.mark.parametrize(("citation", "source", "values"), REVIEW_KEPT)
def test_review_input_keeps_its_values(citation, source, values):
    typed, occurrences = _readings(source, citation)
    for value in values:
        assert value in typed and value in occurrences, value


STEPS = (
    "Steps:\n1. Ask the household.\n2. Verify the income.\n3. Record the result.\n"
    "4. Send notice.\n5. File it.\n6. Close.\n7. Review.\n8. Archive.\n"
)

# A number after a colon or a governing phrase is a value, even when a
# numbered list elsewhere in the unit holds the same digits.
POSITIONAL_KEPT = [
    pytest.param(
        STEPS + "The maximum number of countable months is: 3. After that.",
        "is: ",
        id="colon-is",
    ),
    pytest.param(
        STEPS + "Maximum household size in this table: 8. Larger households.",
        "table: ",
        id="colon-size",
    ),
    pytest.param(
        STEPS + "The penalty lasts 1 month; second: 3. Third is permanent.",
        "second: ",
        id="colon-second",
    ),
    pytest.param(
        STEPS + "Minimum age: 5. Younger children are exempt.", "age: ", id="colon-age"
    ),
    pytest.param(
        STEPS + "Required job contacts per week: 6. Contacts are logged.",
        "week: ",
        id="colon-week",
    ),
    pytest.param(
        STEPS + "Certification period: 6) Households with elderly members get 12.",
        "period: ",
        id="colon-paren",
    ),
    pytest.param(
        STEPS + "Children under age: 6. Older children attend school.",
        "age: ",
        id="colon-under-age",
    ),
    pytest.param(
        "Rules: 1. Report changes. 2. Keep records. 3. Send notices. The reporting "
        "period is 10 days; the late fee is 2. A second late fee is 3.",
        "fee is ",
        id="value-after-a-run",
    ),
    pytest.param(
        "Go. 1. Ask. 2. Verify. 2. Record. Done.",
        "Verify. ",
        id="duplicate-number-is-not-a-run-member",
    ),
    pytest.param(
        "Minimum household size: 1. Larger households use the table. Steps. 1. Ask. "
        "2. Verify. 3. Record.",
        "size: ",
        id="colon-value-before-a-run",
    ),
    pytest.param(
        "Waiting period in months: 1. Other rules. 1. Ask. 2. Verify. 3. Record.",
        "months: ",
        id="colon-value-before-a-restarted-run",
    ),
    pytest.param(
        "Late fee: 1. Steps follow. 1. Ask. 2. Verify. 3. Record.",
        "fee: ",
        id="colon-value-before-steps",
    ),
    pytest.param(
        "The limit is 4, or 5. Elderly households differ. Steps. 6. Ask. 7. Verify.",
        "or ",
        id="or-lead-value",
    ),
    pytest.param(
        "Use the table for a household of 1, 2, or 3. Larger households use the other "
        "table. Items: 1. Ask. 2. Verify. 3. Record.",
        "2, or ",
        id="series-before-a-run",
    ),
]


@pytest.mark.parametrize(("source", "needle"), POSITIONAL_KEPT)
def test_value_occurrence_keeps_its_position(source, needle):
    start = source.index(needle) + len(needle)
    positions = {
        occurrence.start
        for occurrence in sc.complete_source_numeric_recall_occurrences(
            source,
            corpus_citation_path=MANUAL,
            extract_numeric_occurrences=_extractor(),
        )
    }
    assert start in positions


@pytest.mark.parametrize(("rule", "citation", "source", "value"), RELEASED)
def test_rule_releases_the_locator(monkeypatch, rule, citation, source, value):
    main_typed, main_occurrences = _main_readings(monkeypatch, source, citation)
    assert value in main_typed and value in main_occurrences, rule
    typed, occurrences = _readings(source, citation)
    assert value not in typed, rule
    assert value not in occurrences, rule
    # Typed recall's source view drops the same occurrence.
    assert value not in _source_view_values(source, citation), rule
    assert 25.0 in typed and 25.0 in occurrences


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


def _all_cases():
    for group in (RELEASED, KEPT):
        for param in group:
            _rule, citation, source, _value = param.values
            yield citation, source
    for param in DOUBLE_USE:
        yield param.values[0], param.values[1]


def test_every_rule_has_a_look_alike():
    released = {param.values[0] for param in RELEASED}
    kept = {param.values[0] for param in KEPT}
    # The phone, CFR-part and Pa. Code shapes are pinned by their positive
    # case and the property test; every other rule has its own look-alike.
    assert released - kept <= {
        "list-marker-paren",
        "pa-code",
        "iac",
        "code-list-same-chapter",
    }


def test_reader_only_removes_demands(monkeypatch):
    for citation, source in _all_cases():
        with monkeypatch.context() as patch:
            _main(patch)
            main_occurrences = _occurrence_multiset(source, citation)
            main_typed = _typed_recall(source, citation)
        assert not _occurrence_multiset(source, citation) - main_occurrences, source
        assert _typed_recall(source, citation) <= main_typed, source


def test_both_readings_release_the_same_values(monkeypatch):
    for citation, source in _all_cases():
        with monkeypatch.context() as patch:
            _main(patch)
            main_typed, main_occurrences = _readings(source, citation)
        typed, occurrences = _readings(source, citation)
        both = main_typed & main_occurrences
        assert (both - typed) == (both - occurrences), source


def test_rules_are_inert_outside_us_sources():
    source = "Act on it. 1. Evaluate it. 2. Deny it. See Fig. 13 and DSS-8550."
    assert (
        sc._us_structural_locator_spans_more(source, corpus_citation_path="uk/x/y")
        == []
    )


def test_only_digits_are_released():
    source = "Act on it. 1. Evaluate. 2. Deny. See Fig. 13, 09-INF-20, R. 1990 d.437."
    spans = sc._us_structural_locator_spans_more(source, corpus_citation_path=MANUAL)
    assert spans
    assert all(source[start:end].isdigit() for start, end in spans)


_FRAGMENTS = (
    [
        param.values[2].replace(" The fee is $25.", " ").replace("The fee is $25.", "")
        for param in RELEASED
    ]
    + [param.values[2] for param in KEPT]
    + [
        "The limit is $35.",
        "Wait 2 months.",
        "Pay 13 dollars.",
        "Age 60 or older.",
        "\n\n",
        "Within 10 days. ",
        "8 . 1 3 ",
    ]
)


@settings(
    max_examples=60,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(
    parts=st.lists(st.sampled_from(_FRAGMENTS), min_size=1, max_size=5),
    citation=st.sampled_from([MANUAL, IA, SC, GA, NC, NY, FL, MA, NJ, NCREG]),
)
def test_property_only_removes_demands_and_readings_agree(monkeypatch, parts, citation):
    source = " ".join(parts)
    with monkeypatch.context() as patch:
        _main(patch)
        main_occurrences = _occurrence_multiset(source, citation)
        main_typed, main_values = _readings(source, citation)
    assert not _occurrence_multiset(source, citation) - main_occurrences
    typed, occurrences = _readings(source, citation)
    assert typed <= main_typed
    both = main_typed & main_values
    assert (both - typed) == (both - occurrences)


_REPLAY_FIXTURES = sorted(
    path
    for path in (Path(__file__).parent / "fixtures" / "us_replay_benchmark").iterdir()
    if (path / "fixture.json").exists() and (path / "source.txt").exists()
)


def _fixture_readings(fixture: Path) -> tuple[Counter, Counter]:
    citation = json.loads((fixture / "fixture.json").read_text())["citation"]
    source = (fixture / "source.txt").read_text()
    candidate = (fixture / "candidate.yaml").read_text()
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
    view = Counter(
        float(occurrence.value)
        for occurrence in sc.complete_source_numeric_recall_occurrences(
            source,
            corpus_citation_path=citation,
            extract_numeric_occurrences=_extractor(),
        )
    )
    return Counter(analysis.source_numeric_occurrence_values), view


@pytest.mark.parametrize("fixture", _REPLAY_FIXTURES, ids=lambda path: path.name)
def test_both_readings_release_the_same_occurrences_on_replay_fixtures(
    monkeypatch, fixture
):
    """Over every replay fixture, the second-set reader removes the same
    occurrences from typed recall's source view and from the occurrence view."""

    if not (fixture / "candidate.yaml").exists():
        pytest.skip("fixture has no candidate")
    with monkeypatch.context() as patch:
        _main(patch)
        main_typed, main_view = _fixture_readings(fixture)
    typed, view = _fixture_readings(fixture)
    assert main_typed - typed == main_view - view
    assert not typed - main_typed and not view - main_view


def test_source_view_maps_positions_with_its_own_map():
    """The structural decision reads the source position of an occurrence
    through the map of the text the occurrence came from. With a shifted map
    the same recall occurrence lands on other source digits."""

    source = "Steps. 1. Ask. 2. Verify. 3. Record. 7 apples."
    positions = frozenset(
        position
        for start, end in sc._us_structural_locator_spans(
            source, corpus_citation_path=MANUAL
        )
        for position in range(start, end)
    )
    marker = source.index("2. Verify")
    occurrence = SimpleNamespace(value=2.0, start=marker, end=marker + 1)
    identity = sc._NumericRecallSourceMap(list(range(len(source))))
    shift = source.index("7 apples") - marker
    shifted = sc._NumericRecallSourceMap([i + shift for i in range(len(source))])
    assert sc._structural_source_view((occurrence,), source, identity, positions) == ()
    assert sc._structural_source_view((occurrence,), source, shifted, positions) == (
        occurrence,
    )


def test_analysis_uses_the_source_text_map_for_its_source_view(monkeypatch):
    """`analyze_complete_source_unit` builds a second map for the
    unrepresented text when represented spans exist; the source view must use
    the first one, the map of the recall text its occurrences come from."""

    maps = []
    real_text = sc.authoritative_numeric_recall_text
    real_view = sc._structural_source_view
    used = []

    def recording_text(*args, **kwargs):
        maps.append(kwargs.get("_source_map"))
        return real_text(*args, **kwargs)

    def recording_view(occurrences, source_text, source_map, positions):
        used.append(source_map)
        return real_view(occurrences, source_text, source_map, positions)

    monkeypatch.setattr(sc, "authoritative_numeric_recall_text", recording_text)
    monkeypatch.setattr(sc, "_structural_source_view", recording_view)
    _source_view_values("Steps. 1. Ask. 2. Verify. 3. Record. The fee is $25.", MANUAL)
    first = next(item for item in maps if item is not None)
    assert used and all(item is first for item in used)
