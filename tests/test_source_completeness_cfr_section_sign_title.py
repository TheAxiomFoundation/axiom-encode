"""The title number of a `7 CFR § 273.9` citation is not a rule value.

The numeric tokenizer reads a Code of Federal Regulations citation whole,
with or without the section sign. The recall view deleted `§ 273.9` first and
left `7 CFR`, which is no longer a citation, so both numeric gates demanded a
named scalar for the title: typed numeric recall and the positional
occurrence view.

The rule is one positive shape on one line: a title from 1 to 50, the marker
`CFR` or `C.F.R.`, one or two section signs and a dotted `part.section`
number. Only the title is masked. Every number next to the citation, and
every title in a similar but incomplete shape, keeps the reading it has
without the rule.

All source text here is synthetic.
"""

from __future__ import annotations

import functools
import re

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.validator_pipeline import (
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)

MANUAL = "us-zz/manual/agency/snap/570-reporting-changes/block-1"
REGULATION = "us-zz/regulation/code/17/676/page-7"
STATUTE = "us-zz/statute/12/34"
NON_US = "uk/legislation/uksi/2013/376/regulation/22"
PROFILES = ("legacy", "en-US")
PREFIX = "[complete-source-unit:numeric-recall] Authoritative corpus numeric value "


def _extractor(profile: str):
    return functools.partial(
        extract_typed_numeric_inventory_occurrences_from_text, profile=profile
    )


def _occurrence_view(source: str, citation: str, profile: str) -> list[float]:
    """The numbers the encode eval's occurrence count demands."""

    return sorted(
        occurrence.value
        for occurrence in sc.complete_source_numeric_recall_occurrences(
            source,
            corpus_citation_path=citation,
            extract_numeric_occurrences=_extractor(profile),
        )
    )


def _typed_recall(source: str, citation: str, profile: str) -> list[float]:
    """The values typed numeric recall demands of a module without scalars."""

    candidate = yaml.safe_dump({"format": "rulespec/v1", "module": {}, "rules": []})
    issues = sc.analyze_complete_source_unit(
        candidate,
        source,
        corpus_citation_path=citation,
        test_cases=[],
        extract_numeric_occurrences=_extractor(profile),
        extract_numeric_grounding_occurrences=functools.partial(
            extract_typed_numeric_occurrences_from_text, profile=profile
        ),
        extract_named_scalars=extract_named_scalar_occurrences,
        numeric_value_is_grounded=numeric_value_is_grounded,
    ).issues
    return sorted(
        {
            float(issue[len(PREFIX) :].split(" ", 1)[0])
            for issue in issues
            if issue.startswith(PREFIX)
        }
    )


def _assert_both_gates(source: str, citation: str, profile: str, demanded) -> None:
    assert _occurrence_view(source, citation, profile) == sorted(demanded)
    assert _typed_recall(source, citation, profile) == sorted(set(demanded))


RULE = "Report a change within 10 days if income exceeds $500."

# Citation shapes whose title is masked. Each is placed after `RULE`, whose
# 10 and 500 must stay demanded.
MASKED_CITATIONS = (
    "7 CFR § 273.12(d)",
    "7 CFR § 273.12",
    "7 CFR §273.12(a)(1)(i)",
    "7 CFR §§ 273.9(a), 273.10(c)",
    "7 C.F.R. § 273.2(i)(3)(i)",
    "7 C.F.R § 273.2(f)",
    "45 CFR § 400.2(d)",
    "50 CFR § 17.11",
    "See: 7 CFR § 273.9(b)(1)",
    "(Imp: 7 CFR § 273.10(e))",
    "Reference - 7 CFR § 273.11(c)",
    "The agency acts under 7 CFR § 273.12(d) in each case.",
    "7 CFR § 273.9(a) & 7 CFR § 273.10(c)",
)


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("citation_text", MASKED_CITATIONS)
@pytest.mark.parametrize("path", (MANUAL, REGULATION, STATUTE))
def test_title_of_a_complete_cfr_section_sign_citation_is_not_demanded(
    citation_text: str, path: str, profile: str
) -> None:
    source = f"{RULE}\n\n{citation_text}\n\nReissued March 1, 2012"

    _assert_both_gates(source, path, profile, [10, 500])


@pytest.mark.parametrize("profile", PROFILES)
def test_section_sign_and_plain_spellings_read_alike(profile: str) -> None:
    with_sign = f"{RULE}\n\n7 CFR § 273.12(d)"
    without_sign = f"{RULE}\n\n7 CFR 273.12(d)"

    assert _occurrence_view(with_sign, MANUAL, profile) == _occurrence_view(
        without_sign, MANUAL, profile
    )
    assert _typed_recall(with_sign, MANUAL, profile) == _typed_recall(
        without_sign, MANUAL, profile
    )


@pytest.mark.parametrize("profile", PROFILES)
def test_only_the_title_digits_are_masked(profile: str) -> None:
    source = "Allow 20 days for the report. 7 CFR § 273.9(b)(1) Deduct $177."
    with sc._us_manual_prose_scope(MANUAL):
        recall = sc.authoritative_numeric_recall_text(
            source, corpus_citation_path=MANUAL
        )

    assert "20 days" in recall
    assert "$177" in recall
    assert " CFR " in recall
    _assert_both_gates(source, MANUAL, profile, [20, 177])


# A number before `CFR §` that the rule must not take: the shape is
# incomplete, or a sign or number binds the title. Each source reads exactly
# as it does with the rule switched off.
KEPT_SHAPES = (
    # A currency sign makes the number an amount.
    "The fee is $7 CFR § 273.12(d).",
    "The fee is $ 7 CFR § 273.12(d).",
    # A number above 50 is not a title of the Code.
    "A household of 75 CFR § 273.1(a) members.",
    "Pay 51 CFR § 273.9(a) dollars.",
    "Count 0 CFR § 273.9(a) members.",
    # A part without a dotted section is not this shape.
    "At least 7 CFR § 273 applies.",
    "At least 7 CFR § 273(a) applies.",
    # The title and the marker stand on separate lines.
    "The limit for a household is 7\nCFR § 273.1(a) defines a household.",
    # The number is part of a decimal, a grouped number or a range.
    "Multiply by 1.7 CFR § 273.9(a) for the result.",
    "A total of 1,7 CFR § 273.9(a) for the result.",
    "Sections 273.2-7 CFR § 273.9(a) apply.",
    # An operator or a number one space before binds the number.
    "Multiply 3 x 7 CFR § 273.9(a) for the result.",
    "Multiply 3 × 7 CFR § 273.9(a) for the result.",
    "Subtract 30 - 7 CFR § 273.9(a) for the result.",
    "Add 30 + 7 CFR § 273.9(a) for the result.",
    "The rows are 12 7 CFR § 273.9(a) in the table.",
    # No section sign, or another marker: the earlier masks decide.
    "At least 7 CFRs § 273.9(a) apply.",
    "At least 7 CFR Part 273 applies.",
    "At least 7 FR § 273.9(a) applies.",
    "At least 7 cfr § 273.9(a) applies.",
)


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("source", KEPT_SHAPES)
def test_similar_shapes_keep_the_reading_without_the_rule(
    source: str, profile: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert sc._US_CFR_SECTION_SIGN_TITLE_NUMERIC_RECALL.search(source) is None

    with_rule = (
        _occurrence_view(source, MANUAL, profile),
        _typed_recall(source, MANUAL, profile),
    )
    monkeypatch.setattr(
        sc, "_US_CFR_SECTION_SIGN_TITLE_NUMERIC_RECALL", _never_matches()
    )
    assert with_rule == (
        _occurrence_view(source, MANUAL, profile),
        _typed_recall(source, MANUAL, profile),
    )


def _never_matches() -> re.Pattern[str]:
    return re.compile(r"(?!)(?P<title>x)")


# Sources where the number before `CFR §` is a rule value: it must be
# demanded by both gates.
DEMANDED_VALUES = (
    ("The fee is $7 CFR § 273.12(d).", 7),
    ("The fee is $ 7 CFR § 273.12(d).", 7),
    ("A household of 75 CFR § 273.1(a) members.", 75),
    ("Subtract 30 - 7 CFR § 273.9(a) for the result.", 7),
)


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize(("source", "value"), DEMANDED_VALUES)
def test_bound_number_before_the_marker_stays_demanded(
    source: str, value: float, profile: str
) -> None:
    assert value in _occurrence_view(source, MANUAL, profile)
    assert value in _typed_recall(source, MANUAL, profile)


# Rule values next to a masked title keep their demand.
NEIGHBORS = (
    ("Certify for 12 months. 7 CFR § 273.10(f)", [12]),
    ("7 CFR § 273.10(f) Certify for 12 months.", [12]),
    ("7 CFR § 273.9(a)(1) sets the limit at $130.", [130]),
    ("Deduct $177 (7 CFR § 273.9(d)(1)) and $20.", [20, 177]),
    ("Children under age 7 are exempt. 7 CFR § 273.7(b)", [7]),
    ("7 CFR § 273.7(b) Children under age 7 are exempt.", [7]),
    ("45 CFR § 400.2(d) allows 8 months of assistance.", [8]),
)


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize(("source", "demanded"), NEIGHBORS)
def test_values_next_to_the_citation_stay_demanded(
    source: str, demanded: list[float], profile: str
) -> None:
    _assert_both_gates(source, MANUAL, profile, demanded)


@pytest.mark.parametrize("profile", PROFILES)
def test_non_us_paths_keep_their_reading(
    profile: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = f"{RULE}\n\n7 CFR § 273.12(d)"
    with_rule = (
        _occurrence_view(source, NON_US, profile),
        _typed_recall(source, NON_US, profile),
    )
    monkeypatch.setattr(
        sc, "_US_CFR_SECTION_SIGN_TITLE_NUMERIC_RECALL", _never_matches()
    )

    assert with_rule == (
        _occurrence_view(source, NON_US, profile),
        _typed_recall(source, NON_US, profile),
    )
