"""Both numeric gates against values recorded on `main`, for a fixed text list.

The other tests of the CFR title rule compare the gates with the rule on and
with the rule patched off in the same tree. This module compares them with
what `main` itself returned: the occurrence view and the typed recall issues
were recorded on `main` at commit 29ab0f3f6 (encoder 0.2.2404), legacy
numeric profile, for each text below. Against that record, no gate may gain a
value, except the amount after a citation that both gates ask for since #2386
(`ASKED_SINCE`), and a gate may lose only the title numbers of CFR section-sign
citations.

All source text here is synthetic.
"""

from __future__ import annotations

import functools
import re
from collections import Counter

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.numeric_recall_closed_forms import (
    RULE_AMENDMENTS_YEAR,
    RULE_PUBLIC_LAW,
    citation_and_address_spans,
)
from axiom_encode.harness.validator_pipeline import (
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)

MANUAL = "us-zz/manual/agency/snap/570-reporting-changes/block-1"
PREFIX = "[complete-source-unit:numeric-recall] Authoritative corpus numeric value "
EXTRACT = functools.partial(
    extract_typed_numeric_inventory_occurrences_from_text, profile="legacy"
)

# text, occurrence view on main, typed recall issues on main.
RECORDED_ON_MAIN = (
    (
        "7 CFR § 273.12(d)",
        [7],
        [7],
    ),
    (
        "7 CFR § 273.12",
        [7],
        [7],
    ),
    (
        "7 CFR §273.12(a)(1)(i)",
        [7],
        [7],
    ),
    (
        "7 CFR §§ 273.9(a), 273.10(c)",
        [7],
        [7],
    ),
    (
        "7 C.F.R. § 273.2(i)(3)(i)",
        [7],
        [7],
    ),
    (
        "7 C.F.R § 273.2(f)",
        [7],
        [7],
    ),
    (
        "45 CFR § 400.2(d)",
        [45],
        [45],
    ),
    (
        "50 CFR § 17.11",
        [50],
        [50],
    ),
    (
        "See: 7 CFR § 273.9(b)(1)",
        [7],
        [7],
    ),
    (
        "(Imp: 7 CFR § 273.10(e))",
        [7],
        [7],
    ),
    (
        "Reference: 7 CFR § 273.11(c)",
        [7],
        [7],
    ),
    (
        "The agency acts under 7 CFR § 273.12(d) in each case.",
        [7],
        [7],
    ),
    (
        "7 CFR § 273.9(a) & 7 CFR § 273.10(c)",
        [7, 7],
        [7],
    ),
    (
        "7\u00a0CFR\u00a0§\u00a0273.12(d)",
        [7],
        [7],
    ),
    (
        "See Appendix 7 CFR § 273.9(a)",
        [7],
        [7],
    ),
    (
        "Income tax 26 CFR § 1.32-2",
        [26],
        [26],
    ),
    (
        "The fee is $7 CFR § 273.12(d).",
        [7],
        [7],
    ),
    (
        "The fee is $ 7 CFR § 273.12(d).",
        [7],
        [7],
    ),
    (
        "The fee is $  7 CFR § 273.10(f).",
        [7],
        [7],
    ),
    (
        "The fee is $\u2009 7 CFR § 273.12(d).",
        [7],
        [7],
    ),
    (
        "The fee is $\u202f7 CFR § 273.12(d).",
        [7],
        [7],
    ),
    (
        "The fee is $                                                                        7 CFR § 273.9.",
        [7],
        [7],
    ),
    (
        "A household of 75 CFR § 273.1(a) members.",
        [75],
        [75],
    ),
    (
        "Pay 51 CFR § 273.9(a) dollars.",
        [51],
        [51],
    ),
    (
        "Count 0 CFR § 273.9(a) members.",
        [],
        [],
    ),
    (
        "At least 7 CFR § 273 applies.",
        [7],
        [7],
    ),
    (
        "At least 7 CFR § 273(a) applies.",
        [7],
        [7],
    ),
    (
        "The limit for a household is 7\nCFR § 273.1(a) defines a household.",
        [7],
        [7],
    ),
    (
        "Multiply by 1.7 CFR § 273.9(a) for the result.",
        [1, 1.7],
        [1.7],
    ),
    (
        "A total of 1,7 CFR § 273.9(a) for the result.",
        [1, 1.7],
        [1.7],
    ),
    (
        "Sections 273.2-7 CFR § 273.9(a) apply.",
        [],
        [],
    ),
    (
        "Multiply 3 x 7 CFR § 273.9(a) for the result.",
        [3, 7],
        [3, 7],
    ),
    (
        "Multiply 3 x\u20097 CFR § 273.9(a) for the result.",
        [3, 7],
        [3, 7],
    ),
    (
        "Multiply 3 x  7 CFR § 273.10(f) for the result.",
        [3, 7],
        [3, 7],
    ),
    (
        "Multiply 3 \u00d7 7 CFR § 273.9(a) for the result.",
        [3, 7],
        [3, 7],
    ),
    (
        "Multiply 3x 7 CFR § 273.9(a) for the result.",
        [7],
        [7],
    ),
    (
        "Multiply 3 * 7 CFR § 273.9(a) for the result.",
        [3, 7],
        [3, 7],
    ),
    (
        "Divide 1 / 7 CFR § 273.9(a) for the result.",
        [1, 7],
        [1, 7],
    ),
    (
        "Subtract 30 - 7 CFR § 273.9(a) for the result.",
        [7, 30],
        [7, 30],
    ),
    (
        "Subtract 30 -  7 CFR § 273.10(f) for the result.",
        [7, 30],
        [7, 30],
    ),
    (
        "Add 30 + 7 CFR § 273.9(a) for the result.",
        [7, 30],
        [7, 30],
    ),
    (
        "Add 30 +  7 CFR § 273.10(f) for the result.",
        [7, 30],
        [7, 30],
    ),
    (
        "The rows are 12 7 CFR § 273.9(a) in the table.",
        [7, 12],
        [7, 12],
    ),
    (
        "Gross income limit  130    7 CFR § 273.9    100 net",
        [100, 130],
        [130],
    ),
    (
        "Gross income limit\t130\t\t7 CFR § 273.9\t\t100",
        [100, 130],
        [130],
    ),
    (
        "Subtract 30 x\n7 CFR § 273.9 for the result.",
        [7, 30],
        [7, 30],
    ),
    (
        "The fee is $\n7 CFR § 273.9.",
        [7],
        [7],
    ),
    (
        "The limit - 7 CFR § 273.9 applies.",
        [7],
        [7],
    ),
    (
        "Reference - 7 CFR § 273.11(c)",
        [7],
        [7],
    ),
    (
        "From 5 to 7 CFR § 273.9 days.",
        [5, 7],
        [5, 7],
    ),
    (
        "between 5 and 7 CFR § 273.9(a)",
        [5, 7],
        [5, 7],
    ),
    (
        "ages 6 to 17 CFR § 273.7(b)",
        [6, 17],
        [6, 17],
    ),
    (
        "sizes 5, 6, 7 CFR § 273.9 apply",
        [5, 6, 7],
        [5, 6, 7],
    ),
    (
        "limits of 130, 7 CFR § 273.9",
        [7, 130],
        [7, 130],
    ),
    (
        "3 or 7 CFR § 273.9 members",
        [3, 7],
        [3, 7],
    ),
    (
        "1 through 7 CFR § 273.9 members",
        [1, 7],
        [1, 7],
    ),
    (
        "USD 24 CFR § 273.9",
        [24],
        [24],
    ),
    (
        "EUR 24 CFR § 273.9",
        [24],
        [24],
    ),
    (
        "At least 7 CFRs § 273.9(a) apply.",
        [7],
        [7],
    ),
    (
        "At least 7 CFR Part 273 applies.",
        [7],
        [7],
    ),
    (
        "At least 7 FR § 273.9(a) applies.",
        [7],
        [7],
    ),
    (
        "At least 7 cfr § 273.9(a) applies.",
        [7],
        [7],
    ),
    (
        "At least 7 U.S.C. § 2014(e) applies.",
        [7],
        [7],
    ),
    (
        "7 CFR § 273.10\n7 U.S.C. § 2014\n24 months",
        [24],
        [24],
    ),
    (
        "Authority:\n7 CFR § 273.9\n7 U.S.C. § 2014\n\n130 percent of the poverty level applies.",
        [1.3],
        [1.3],
    ),
    (
        "Legal basis: 7 CFR § 273.8 7 U.S.C. § 2014\n60 years or older",
        [60],
        [60],
    ),
    (
        "7 CFR § 273.2\n7 CFR § 273\n10 days",
        [10],
        [10],
    ),
    (
        "7 CFR § 273.10\n7 cfr § 273.2\n24 months",
        [24],
        [24],
    ),
    (
        "7 CFR § 273.9 7 CFR § 273.10\n10 days",
        [10],
        [10],
    ),
    (
        "Legal basis: 7 CFR § 273.2 45 CFR § 400.2\n30 days to process",
        [30],
        [30],
    ),
    (
        "7 CFR §§ 273.9, 273.10 7 CFR § 273.12\n10 days",
        [10],
        [10],
    ),
    (
        "The period may not exceed 12\n7 CFR § 273.10\n24 months applies.",
        [12, 24],
        [12],
    ),
    (
        "Limited to 3\n7 CFR § 273.24\n36 month period",
        [3, 36],
        [3],
    ),
    (
        "Household size 8\n7 CFR § 273.10\n1,751 dollars per month",
        [8, 1751],
        [8],
    ),
    (
        "Resource limit $2,000\n7 CFR § 273.8\n60 years or older: $3,000",
        [2000, 3000],
        [2000],
    ),
    (
        "Authority: 7 CFR § 273.9\n7 U.S.C. § 2014\n\n$2,000 is the limit.",
        [2000],
        [2000],
    ),
    (
        "7 U.S.C. § 2014\n7 CFR § 273.9\n\n$2,000 is the limit.",
        [2000],
        [2000],
    ),
    (
        "7 CFR § 273.10\n42 U.S.C. § 1382\n$2,000 for an individual",
        [2000],
        [2000],
    ),
    (
        "7 CFR § 273.9\n1 291\n2 535",
        [1, 2, 291, 535],
        [2, 291, 535],
    ),
    (
        "7 CFR § 273.10\n30 100",
        [30, 100],
        [100],
    ),
    (
        "7 CFR § 273.9 7 CFR § 273.10\n(1) 20 percent",
        [0.2],
        [0.2],
    ),
    (
        "Authority\t7 CFR § 273.9\t7 CFR § 273.10\n130\t100",
        [100, 130],
        [100, 130],
    ),
    (
        "Standard deduction: $198 7 CFR § 273.9\n7 CFR § 273.10(f)",
        [198],
        [198],
    ),
    (
        "Deduct $20 7 CFR § 273.9\n7 CFR § 273.2",
        [20],
        [20],
    ),
    (
        "26 CFR § 1.32-2\t7 CFR § 273.10\t30  30% of net income",
        [0.3, 30],
        [0.3],
    ),
    (
        "7 CFR § 273.9 7 CFR § 273.10 30 30% of net income",
        [0.3, 30],
        [0.3],
    ),
    (
        "7 CFR § 273.10\n24 months applies.",
        [24],
        [],
    ),
    (
        "Standard deduction $20\n7 CFR § 273.9\n6 or more members",
        [6, 20],
        [20],
    ),
    (
        "See: Chapter 535.3 . 7 CFR §273.24(c)(5) 04 Yes N/A Pregnant",
        [4, 7],
        [7],
    ),
    (
        "7 USC § 2014(e), 7 CFR § 273.10(d) 13.5 Calculation of Net Income",
        [7, 7],
        [7],
    ),
    (
        "Authority 7 C.F.R. § 272.12-.14; 7 C.F.R. § 273.2; Code §§ 4-5-202",
        [-0.14, 0.14, 7, 7],
        [-0.14, 7],
    ),
    (
        "Regulations 7 CFR § 273.9; Code Ann. §§ 4-5-202, 71-1-105",
        [1, 71, 105],
        [1, 71, 105],
    ),
    (
        "100\n7 CFR § 273.9\n130\n7 CFR § 273.9\n165\n7 CFR § 273.9\n200",
        [100, 130, 165, 200],
        [100],
    ),
    (
        "7 CFR § 273.24\n(a) 80 hours\n(b) 3 months",
        [3, 80],
        [3],
    ),
    (
        "7 CFR § 273.9(a); 7 CFR § 273.10(c)\n10 days",
        [7, 7, 10],
        [7, 10],
    ),
    (
        "Minimum benefit 23\n\n7 CFR § 273.10\n\n1 and 2 person households",
        [1, 2, 23],
        [23],
    ),
    (
        "Household size 8  7 C.F.R. § 273.1 30 days",
        [8, 30],
        [8],
    ),
    (
        "Age 60  7 CFR § 271.2  $3,000",
        [7, 60, 3000],
        [7, 60, 3000],
    ),
    (
        "The limit is 24 CFR § 273.10(f) months.",
        [24],
        [24],
    ),
    (
        "1 C.F.R. § 435.7 82 FR 54321 (Nov. 17, 1997); 82 FR 54321 (Jan. 7, 2019)",
        [82, 82],
        [82],
    ),
    (
        "$45: 2 C.F.R. §§ 273.9-1.7 82 FR 54321 (Nov. 17, 1997): Pub. L. 104-2",
        [2, 45, 82, 104],
        [2, 45, 104],
    ),
    (
        "the Social Security Amendments of 1972\nage 50 [7 C.F.R. § 273.10\n45 Fed. Reg. 45",
        [45, 50, 1972],
        [50, 1972],
    ),
    (
        "Pub. L. 104-193 applies. 7 CFR § 273.9(a) sets $20.",
        [7, 20],
        [7, 20],
    ),
    (
        "62 FR 61344, Nov. 17, 1997. See 7 CFR § 273.9(a) for the $20 amount.",
        [7, 20],
        [7, 20],
    ),
    (
        "See 7 CFR § 273.9(a) 7 persons.",
        [7, 7],
        [7],
    ),
    (
        "7 CFR § 273.9(a) 7 persons 7 CFR § 273.9(b) 7 days",
        [7, 7, 7, 7],
        [7],
    ),
    (
        "Report within 7 days.\n\n7 CFR § 273.12(d)",
        [7, 7],
        [7],
    ),
    (
        "The limit is 50 Page 1 CFR § 273.2(a).",
        [50],
        [50],
    ),
    (
        "0 U.S.C. § 2014(a)(1)\t50\tPage\t1 CFR § 273.2",
        [50],
        [50],
    ),
    (
        "A household of 8 Page 2 CFR § 200.1 applies",
        [8],
        [8],
    ),
    (
        "Certify for 12 months. 7 CFR § 273.10(f)",
        [7, 12],
        [7, 12],
    ),
    (
        "7 CFR § 273.10(f) Certify for 12 months.",
        [7, 12],
        [7, 12],
    ),
    (
        "7 CFR § 273.9(a)(1) sets the limit at $130.",
        [7, 130],
        [7, 130],
    ),
    (
        "Deduct $177 (7 CFR § 273.9(d)(1)) and $20.",
        [7, 20, 177],
        [7, 20, 177],
    ),
    (
        "Children under age 7 are exempt. 7 CFR § 273.7(b)",
        [7, 7],
        [7],
    ),
    (
        "7 CFR § 273.7(b) Children under age 7 are exempt.",
        [7, 7],
        [7],
    ),
    (
        "45 CFR § 400.2(d) allows 8 months of assistance.",
        [8, 45],
        [8, 45],
    ),
    (
        "5\nto 7 CFR § 273.9",
        [5, 7],
        [5, 7],
    ),
    (
        "5 to\n7 CFR § 273.9",
        [5, 7],
        [5, 7],
    ),
    (
        "5 units to 7 CFR § 273.9",
        [5, 7],
        [5, 7],
    ),
    (
        "5%, 7 CFR § 273.9",
        [0.05, 7],
        [0.05, 7],
    ),
    (
        "7 CFR § 273.9 and 7 CFR § 273.10",
        [7, 7],
        [7],
    ),
    (
        "7 CFR § 273.9 or 7 CFR § 273.10(c) apply. Pay $20.",
        [7, 7, 20],
        [7, 20],
    ),
    (
        "7 CFR § 273.9 and 7 CFR § 273.10\n10 days",
        [7, 10],
        [7],
    ),
    (
        "- 7 CFR § 273.9",
        [7],
        [7],
    ),
    (
        "Under 7 CFR § 273.2, 30 days after the application date the agency acts.",
        [7],
        [7],
    ),
    (
        "Under § 273.2, 30 days after the application date the agency acts.",
        [],
        [],
    ),
    (
        "See 7 CFR § 273.9, 7 persons.",
        [7],
        [7],
    ),
    (
        "See 7 CFR § 273.9-7 days.",
        [7],
        [7],
    ),
    (
        "7 CFR § 273.9 #7",
        [7],
        [7],
    ),
    (
        "7 CFR § 273.9\n7. Persons",
        [7],
        [7],
    ),
    (
        "42 days Authority: 42 CFR § 1.12",
        [42],
        [42],
    ),
    (
        "Members 5 and 7 CFR § 273.9 apply",
        [5, 7],
        [5, 7],
    ),
    (
        "5 percent, 7 CFR § 273.9",
        [0.05, 7],
        [0.05, 7],
    ),
)

# The amount that directly follows the citation: on main typed recall, or both
# gates, read it as part of the citation.
ASKED_SINCE = {
    "The period may not exceed 12\n7 CFR § 273.10\n24 months applies.": 24,
    "Limited to 3\n7 CFR § 273.24\n36 month period": 36,
    "Household size 8\n7 CFR § 273.10\n1,751 dollars per month": 1751,
    "7 CFR § 273.10\n24 months applies.": 24,
    "Standard deduction $20\n7 CFR § 273.9\n6 or more members": 6,
    "7 CFR § 273.24\n(a) 80 hours\n(b) 3 months": 80,
    "Household size 8  7 C.F.R. § 273.1 30 days": 30,
    "7 CFR § 273.9 and 7 CFR § 273.10\n10 days": 10,
    "Under 7 CFR § 273.2, 30 days after the application date the agency acts.": 30,
    "Under § 273.2, 30 days after the application date the agency acts.": 30,
    "See 7 CFR § 273.9, 7 persons.": 7,
    "See 7 CFR § 273.9-7 days.": 7,
    # On main typed recall lost the 3,000 with the 60 that it read as the section.
    "Resource limit $2,000\n7 CFR § 273.8\n60 years or older: $3,000": 3000,
}


def _with_the_amount(recorded: list[float], since: float) -> list[float]:
    """What `main` recorded, and the amount once if it did not see it."""

    return recorded if since in recorded else [*recorded, since]


def _occurrence_view(source: str) -> Counter:
    return Counter(
        occurrence.value
        for occurrence in sc.complete_source_numeric_recall_occurrences(
            source, corpus_citation_path=MANUAL, extract_numeric_occurrences=EXTRACT
        )
    )


def _typed_recall(source: str) -> set[float]:
    candidate = yaml.safe_dump({"format": "rulespec/v1", "module": {}, "rules": []})
    issues = sc.analyze_complete_source_unit(
        candidate,
        source,
        corpus_citation_path=MANUAL,
        test_cases=[],
        extract_numeric_occurrences=EXTRACT,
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


# Amounts that the occurrence view held on main and typed recall lost, because the
# masked citation changed the reading of their line (#2338).
TYPED_SINCE = {
    "The period may not exceed 12\n7 CFR § 273.10\n24 months applies.": {24},
    "Limited to 3\n7 CFR § 273.24\n36 month period": {36},
    "Household size 8\n7 CFR § 273.10\n1,751 dollars per month": {1751},
    "Resource limit $2,000\n7 CFR § 273.8\n60 years or older: $3,000": {3000},
    "7 CFR § 273.10\n24 months applies.": {24},
    "7 CFR § 273.24\n(a) 80 hours\n(b) 3 months": {80},
    "Minimum benefit 23\n\n7 CFR § 273.10\n\n1 and 2 person households": {1, 2},
    "Household size 8  7 C.F.R. § 273.1 30 days": {30},
    "7 CFR § 273.9 and 7 CFR § 273.10\n10 days": {10},
}


@pytest.mark.parametrize(("source", "main_occurrence", "main_typed"), RECORDED_ON_MAIN)
def test_gates_differ_from_main_by_title_numbers_only(
    source: str, main_occurrence: list[float], main_typed: list[float]
) -> None:
    titles = Counter(
        float(source[start:end])
        for start, end in sc._us_cfr_section_sign_title_spans(source)
    )
    # Later rules, `citation/public-law-number` and
    # `citation/amendments-act-year`, drop these on their own.
    laws = Counter(
        float(number)
        for rule, (start, end), _form in citation_and_address_spans(
            source, corpus_citation_path=MANUAL
        )
        if rule in {RULE_PUBLIC_LAW, RULE_AMENDMENTS_YEAR}
        for number in re.findall(r"[0-9]+", source[start:end])
    )
    titles += laws
    main_typed = [*main_typed, *TYPED_SINCE.get(source, ())]
    occurrence = _occurrence_view(source)
    typed = _typed_recall(source)

    if (since := ASKED_SINCE.get(source)) is not None:
        assert since in occurrence and since in typed
        main_occurrence = _with_the_amount(main_occurrence, since)
        assert occurrence[since] == main_occurrence.count(since)
        main_typed = [*main_typed, since]
    assert not occurrence - Counter(main_occurrence)
    assert typed <= set(main_typed)
    assert Counter(main_occurrence) - occurrence <= titles
    assert set(main_typed) - typed <= set(titles)
    # Typed recall never loses a value that the occurrence view still holds.
    assert all(occurrence[value] == 0 for value in set(main_typed) - typed)


def test_a_recorded_number_keeps_its_multiplicity() -> None:
    assert _with_the_amount([7, 7], 7) == [7, 7]
    assert _with_the_amount([1, 7, 7], 3) == [1, 7, 7, 3]


@pytest.mark.parametrize(
    "source", ["See 7 CFR § 273.9, 7 persons.", "See 7 CFR § 273.9-7 days."]
)
def test_the_amount_is_the_7_after_the_citation_and_not_its_title(source: str) -> None:
    places = [
        occurrence.start
        for occurrence in EXTRACT(source)
        if occurrence.value == 7 and occurrence.start != source.index("7 CFR")
    ]
    assert places == [source.rindex("7")]
    assert source.index("7 CFR") not in {o.start for o in EXTRACT(source)}


def test_the_recorded_list_reaches_the_rule() -> None:
    changed = sum(
        _occurrence_view(source) != Counter(main_occurrence)
        for source, main_occurrence, _typed in RECORDED_ON_MAIN
    )

    assert changed >= 30


def test_typed_recall_holds_what_the_occurrence_view_held() -> None:
    held = {source: set(values) for source, values, _typed in RECORDED_ON_MAIN}
    for source, since in TYPED_SINCE.items():
        assert since <= held[source] & _typed_recall(source), source
