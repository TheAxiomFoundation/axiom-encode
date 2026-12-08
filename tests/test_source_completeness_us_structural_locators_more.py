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
from collections import Counter

import pytest
import yaml
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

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
        "the official shall act; 3) a recipient may apply. 4) A plan is due. 5) Close "
        "it. Pay $25.",
        4.0,
        id="list-marker-parenthesis",
    ),
    pytest.param(
        "spaced-heading",
        SC,
        "verification is complete. 8 . 1 3 A B A W D R U L E S The fee is $25.",
        8.0,
        id="letter-spaced-section-number",
    ),
    pytest.param(
        "spaced-header-page",
        SC,
        "S N A P M A N U A L\n\n263 adjustment of the claim. The fee is $25.",
        263.0,
        id="page-after-letter-spaced-header",
    ),
    pytest.param(
        "contents-leader",
        IA,
        "Reapplications .......... 34 Deactivating a Card .......... 35 "
        "Handling Complaints ....... 38\n\nThe fee is $25.",
        35.0,
        id="dotted-contents-leader",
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
        "code",
        NY,
        "Safety Net families (State/Federal Charge Code 60, 63 or 64) apply. "
        "The fee is $25.",
        63.0,
        id="charge-code-list",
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
        "nc-section-ref",
        NC,
        "If the member fails, refer to 255.01 for time frames. The fee is $25.",
        255.01,
        id="north-carolina-section-reference",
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
        "zip",
        MANUAL,
        "Write to the office in Baltimore, Maryland 21290-3016 now. The fee is $25.",
        21290.0,
        id="zip-code",
    ),
    pytest.param(
        "code-list",
        NCREG,
        "History Note: Authority G.S. 108A-25; 143B-153; 7 U.S.C. 2016. The fee is $25.",
        153.0,
        id="general-statutes-list",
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
        "See pp. 4. Ask the unit. 5. Ask the provider. 6. Close it.",
        4.0,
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
        "Shelter .......... 194 Rent .......... 357 Food .......... 75",
        357.0,
        id="leader-numbers-decrease",
    ),
    pytest.param(
        "contents-leader",
        IA,
        "Shelter .......... 34 Rent .......... 35",
        35.0,
        id="two-leaders-are-not-contents",
    ),
    pytest.param(
        "contents-leader",
        IA,
        "Shelter .......... 34 Rent .......... 35 days Food .......... 38",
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


@pytest.mark.parametrize(("rule", "citation", "source", "value"), RELEASED)
def test_rule_releases_the_locator(monkeypatch, rule, citation, source, value):
    main_typed, main_occurrences = _main_readings(monkeypatch, source, citation)
    assert value in main_typed and value in main_occurrences, rule
    typed, occurrences = _readings(source, citation)
    assert value not in typed, rule
    assert value not in occurrences, rule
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
    assert released - kept <= {"list-marker-paren", "pa-code", "iac"}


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
