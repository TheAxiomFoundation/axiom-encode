"""The section page of a US manual (locator shape 8).

A manual page whose first line names its own section, `<CAPITALS> MANUAL –
SECTION <S>` or `... MANUAL – SECTIONS <A> TO <B>`, proves which section
numbers are the page's own. On such a page numeric recall and the encode
eval's positional occurrence count no longer demand a named scalar for:

* the entries of the first line when shape 2 does not read them (a title with
  a dash that stands alone, a parenthesised initialism, or one digit after
  `Step` or `Process`; a three-digit family; lost blanks around the dash);
* a heading with the manual's dated revision stamp on its own line, whose
  number is in the page's family, when the first line names the section one
  level above it (or names the heading itself, with the same title);
* a whole line that repeats an entry or a stamped heading;
* the end of a section range of the page's own family, `<PROG> <N> - <M>`.

Each released fixture removes exactly the named occurrences from main's
occurrence view; every other fixture leaves main's view unchanged, occurrence
for occurrence.

All source text in this file is synthetic.
"""

from __future__ import annotations

import functools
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
from tests.scaling import assert_linear_growth, lowest_work

M = "us-zz/manual/agency/food-manual/page-12"
REGULATION = "us-zz/regulation/7/273/2"
NON_US = "uk/manual/agency/food-manual/page-12"
PREFIX = "[complete-source-unit:numeric-recall] Authoritative corpus numeric value "

PAGE = "ABC CERTIFICATION MANUAL – SECTION 5000 5100 Counted Things 5110 Farm Loans\n\n"
# A first line that only shape 8 reads (a dash that stands alone in a title).
DASH_PAGE = (
    "ABC CERTIFICATION MANUAL – SECTION 5000 5100 Counted Things – Summary "
    "5110 Farm Loans\n\n"
)
HUNDREDS_PAGE = (
    "ABC CERTIFICATION MANUAL – SECTIONS 100 TO 900 100 General Rules – Summary "
    "110 County Offices\n\n"
)
OTHER_SECTION_PAGE = (
    "ABC CERTIFICATION MANUAL – SECTION 4000 4100 Counted Things 4110 Farm Loans\n\n"
)
BODY = "The household reports the loan to the county office.\n\n"
SHAPE_8 = (
    "section-page-header-entry",
    "section-page-stamped-heading",
    "section-page-heading-copy",
    "section-page-reference-range",
)


def _extractor():
    return functools.partial(
        extract_typed_numeric_inventory_occurrences_from_text, profile="legacy"
    )


def _occurrences(source: str, citation: str) -> Counter[tuple[int, int, float]]:
    """The occurrences the encode eval demands: source span and value."""

    return Counter(
        (occurrence.start, occurrence.end, occurrence.value)
        for occurrence in sc.complete_source_numeric_recall_occurrences(
            source,
            corpus_citation_path=citation,
            extract_numeric_occurrences=_extractor(),
        )
    )


def _typed_recall(source: str, citation: str) -> set[float]:
    """The values typed numeric recall demands of a module without scalars."""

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


def _without_shape_8(monkeypatch, source: str, citation: str):
    """Main's reading: the same reader with shape 8 switched off."""

    with monkeypatch.context() as patch:
        patch.setattr(sc, "_us_manual_section_page_spans", lambda text: {})
        return _occurrences(source, citation), _typed_recall(source, citation)


def _shape_8(source: str, citation: str) -> dict[str, list[str]]:
    return {
        name: [source[start:end] for start, end in spans]
        for name, spans in sc._us_numeric_locator_shape_spans(
            source, corpus_citation_path=citation
        ).items()
        if name in SHAPE_8
    }


# --- Released: one fixture per part ------------------------------------------

RELEASED = [
    pytest.param(
        "ABC CERTIFICATION MANUAL – SECTION 5000 5100 Counted Things – Summary "
        "5110 Farm Loans\n\n" + BODY,
        {"section-page-header-entry": ["5100", "5110"]},
        id="entry-title-with-a-dash-that-stands-alone",
    ),
    pytest.param(
        "ABC CERTIFICATION MANUAL – SECTION 5000 5100 Case Review (Q.A.) "
        "5110 Farm Loans\n\n" + BODY,
        {"section-page-header-entry": ["5100", "5110"]},
        id="entry-title-with-a-parenthesised-initialism",
    ),
    pytest.param(
        "ABC CERTIFICATION MANUAL – SECTION 5000 5100 Step 2 - Counted Things "
        "5110 Farm Loans\n\n" + BODY,
        {"section-page-header-entry": ["5100", "5110"]},
        id="entry-title-with-one-digit-after-step",
    ),
    pytest.param(
        "ABCCERTIFICATION MANUAL –SECTION 5000 5100 Counted Things 5110 Farm "
        "Loans\n\n" + BODY,
        {"section-page-header-entry": ["5100", "5110"]},
        id="lost-blanks-around-the-dash",
    ),
    pytest.param(
        "ABC CERTIFICATION MANUAL – SECTIONS 100 TO 900 300 County Office Work "
        "317 Client Services\n\n" + BODY,
        {"section-page-header-entry": ["300", "317"]},
        id="three-digit-family-of-a-section-range-page",
    ),
    pytest.param(
        PAGE + BODY + "5120 Crop Loans ABC Manual 03/01/05 A crop loan is a loan.",
        {"section-page-stamped-heading": ["5120"]},
        id="stamped-heading-under-an-entry-of-the-first-line",
    ),
    pytest.param(
        PAGE + BODY + "5110.1 Seed Loans ABC Manual 03/01/05 A seed loan is a loan.",
        {"section-page-stamped-heading": ["5110.1"]},
        id="stamped-heading-with-a-point-number-under-its-whole-number",
    ),
    pytest.param(
        PAGE + BODY + "5120 Crop Loans ABC MANUAL 03/01/2005 A crop loan.",
        {"section-page-stamped-heading": ["5120"]},
        id="stamp-in-capitals-with-a-four-digit-year",
    ),
    pytest.param(
        DASH_PAGE + BODY + "5110 Farm Loans ABC Manual 03/01/05 A farm loan.",
        {
            "section-page-header-entry": ["5100", "5110"],
            "section-page-stamped-heading": ["5110"],
        },
        id="stamped-heading-that-the-first-line-names",
    ),
    pytest.param(
        "ABC CERTIFICATION MANUAL – SECTION 5000 5100 Counted Things – Summary\n\n"
        "5100 Counted Things – Summary\n\nThe office counts the things.",
        {
            "section-page-header-entry": ["5100"],
            "section-page-heading-copy": ["5100"],
        },
        id="line-that-repeats-an-entry",
    ),
    pytest.param(
        PAGE + "5120 Crop Loans\n\n5120 Crop Loans ABC Manual 03/01/05 A crop loan.",
        {
            "section-page-stamped-heading": ["5120"],
            "section-page-heading-copy": ["5120"],
        },
        id="line-that-repeats-a-stamped-heading",
    ),
    pytest.param(
        PAGE + "The exclusions in ABC 5410-5580 apply to every member.",
        {"section-page-reference-range": ["5580"]},
        id="section-range-with-a-hyphen",
    ),
    pytest.param(
        PAGE + "See ABC 5810 – 5830.1 for the notice.",
        {"section-page-reference-range": ["5830.1"]},
        id="section-range-with-a-spaced-dash-and-a-point-number",
    ),
    pytest.param(
        "ABCCERTIFICATION MANUAL –SECTION 5000 5100 Counted Things\n\n"
        "5120 Crop Loans ABC Manual 03/01/05 The certification office keeps the "
        "record. See ABC 5410-5580.",
        {
            "section-page-header-entry": ["5100"],
            "section-page-stamped-heading": ["5120"],
            "section-page-reference-range": ["5580"],
        },
        id="program-of-a-glued-manual-name-that-the-page-completes",
    ),
    pytest.param(
        HUNDREDS_PAGE + "The office follows ABC 100 - 199 in every county.",
        {
            "section-page-header-entry": ["100", "110"],
            "section-page-reference-range": ["199"],
        },
        id="three-digit-range-in-the-family-of-a-section-range-page",
    ),
    # The first line is read; the number after it has no proof and is kept.
    pytest.param(
        "ABC CERTIFICATION MANUAL – SECTION 5000 5100 Counted Things – 5110 Farm "
        "Loans\n\n" + BODY,
        {"section-page-header-entry": ["5100"]},
        id="entry-number-after-a-dash-is-kept",
    ),
    pytest.param(
        "ABCCERTIFICATION MANUAL –SECTION 5000 5100 Counted Things\n\n"
        "5120 Crop Loans ABC Manual 03/01/05 See ABC 5410-5580.",
        {"section-page-header-entry": ["5100"]},
        id="glued-manual-name-that-the-page-does-not-complete",
    ),
    pytest.param(
        "ABCCERTIFICATION MANUAL –SECTION 5000 5100 Counted Things\n\n"
        "5120 Crop Loans AB Manual 03/01/05 The certification office keeps the "
        "record. See AB 5410-5580.",
        {"section-page-header-entry": ["5100"]},
        id="glued-manual-name-with-a-shorter-program",
    ),
    pytest.param(
        DASH_PAGE + "See the table. 5750 Elderly Households ABC Manual 10/01/24",
        {"section-page-header-entry": ["5100", "5110"]},
        id="heading-after-a-sentence-that-the-first-line-does-not-name",
    ),
    pytest.param(
        HUNDREDS_PAGE + "198 Standard Deduction ABC Manual 10/01/23",
        {"section-page-header-entry": ["100", "110"]},
        id="three-digit-heading-under-no-entry",
    ),
    pytest.param(
        HUNDREDS_PAGE + "The household gets ABC 5410-5580 each month.",
        {"section-page-header-entry": ["100", "110"]},
        id="range-outside-the-family-of-a-section-range-page",
    ),
    pytest.param(
        HUNDREDS_PAGE + "The exclusions in ABC 410-580 apply to every member.",
        {"section-page-header-entry": ["100", "110"]},
        id="three-digit-range-across-two-hundreds",
    ),
    pytest.param(
        HUNDREDS_PAGE + "The office pays ABC 150-1500 here.",
        {"section-page-header-entry": ["100", "110"]},
        id="range-to-a-number-outside-the-family",
    ),
]


@pytest.mark.parametrize(("source", "shapes"), RELEASED)
def test_part_releases_exactly_its_numbers(source, shapes, monkeypatch):
    assert _shape_8(source, M) == shapes
    released = sorted(
        float(number) for numbers in shapes.values() for number in numbers
    )
    before, before_typed = _without_shape_8(monkeypatch, source, M)
    after = _occurrences(source, M)
    removed = before - after
    assert not after - before
    assert sorted(value for (_start, _end, value) in removed.elements()) == released
    assert before_typed - _typed_recall(source, M) == set(released)


# --- Kept: no proof of a section role ----------------------------------------

KEPT = [
    pytest.param(
        PAGE + BODY + "The office pays $\n5120 Crop Loans ABC Manual 03/01/05",
        id="stamped-heading-on-the-line-after-a-currency-sign",
    ),
    pytest.param(
        PAGE + BODY + "5120 Crop Loans\n\nABC MANUAL 03/01/2005\n\nA crop loan.",
        id="stamp-on-a-later-line",
    ),
    pytest.param(
        PAGE + BODY + "5600 Households Of Five\nABC Manual 10/01/24",
        id="stamp-on-the-next-line",
    ),
    pytest.param(
        "ABC CERTIFICATION MANUAL – SECTION 5000\n\n5120 Crop Loans ABC Manual "
        "03/01/05 A crop loan is a loan.",
        id="stamped-heading-on-a-page-without-entries",
    ),
    pytest.param(
        PAGE + BODY + "5500 Resource Standard ABC Manual 10/01/24",
        id="stamped-heading-under-no-entry-of-the-first-line",
    ),
    pytest.param(
        PAGE + BODY + "5200 Resource Standard ABC Manual 10/01/24",
        id="stamped-heading-beside-an-entry-not-under-it",
    ),
    pytest.param(
        PAGE + "See the table. 5120 Crop Loans ABC Manual 10/01/24",
        id="stamped-heading-under-an-entry-after-a-sentence",
    ),
    pytest.param(
        PAGE + "See the table. 5750 Elderly Households ABC Manual 10/01/24",
        id="stamped-heading-under-no-entry-after-a-sentence",
    ),
    pytest.param(
        "ABC CERTIFICATION MANUAL – SECTION 2000 2000 Income 2100 Earned Income\n\n"
        + BODY
        + "2025 Income Standards ABC Manual 10/01/25",
        id="stamped-heading-two-levels-under-an-entry",
    ),
    pytest.param(
        PAGE + BODY + "5130 Crop Loans AB Manual 03/01/05",
        id="stamp-of-a-program-that-only-opens-the-manual-name",
    ),
    pytest.param(
        PAGE + "5130 Crop Loans AB Manual 03/01/05\n\n"
        "The exclusions in AB 5410-5580 apply to every member.",
        id="range-of-a-program-that-only-opens-the-manual-name",
    ),
    pytest.param(
        "ABCD CERTIFICATION MANUAL – SECTION 5000 5000 Income 5100 Counted Things"
        "\n\nThe CD office keeps the record.\n\n5600 Crop Loans AB Manual 03/01/05",
        id="stamp-of-a-program-that-a-spaced-manual-name-is-not-split-for",
    ),
    pytest.param(
        PAGE + "The office pays ABC 541-5800 here.",
        id="range-from-a-number-outside-the-family",
    ),
    pytest.param(
        OTHER_SECTION_PAGE + "The household gets ABC 5410-5580 each month.",
        id="range-of-another-section",
    ),
    pytest.param(
        PAGE + "The household gets ABC 100 - 199 monthly.",
        id="three-digit-range-on-a-four-digit-section-page",
    ),
    pytest.param(
        PAGE + BODY + "6120 Crop Loans ABC Manual 03/01/05 A crop loan is a loan.",
        id="stamped-heading-outside-the-family",
    ),
    pytest.param(
        PAGE + BODY + "51200 Crop Loans ABC Manual 03/01/05 A crop loan is a loan.",
        id="stamped-heading-with-another-number-of-digits",
    ),
    pytest.param(
        PAGE + BODY + "5110 Crop Loans ABC Manual 03/01/05 A crop loan is a loan.",
        id="stamped-heading-with-another-title-than-its-outline-entry",
    ),
    pytest.param(
        "ABC CERTIFICATION MANUAL – SECTION 5000 5100 Counted Things 41B5120 "
        "Seed Loans\n\n" + BODY + "5120 Crop Loans ABC Manual 03/01/05 A crop loan.",
        id="stamped-heading-with-another-title-than-its-bookmark",
    ),
    pytest.param(
        PAGE + BODY + "5120 Crop Loans XYZ Manual 03/01/05 A crop loan is a loan.",
        id="stamp-of-another-manual",
    ),
    pytest.param(
        PAGE + BODY + "5120 Dollars Per Household ABC Manual 03/01/05 It is paid.",
        id="stamped-title-that-names-a-quantity",
    ),
    pytest.param(
        PAGE + BODY + "The office pays $5120 Crop Loans ABC Manual 03/01/05 here.",
        id="stamped-number-after-a-currency-sign",
    ),
    pytest.param(
        PAGE + BODY + "The office pays 5120 Crop Loans ABC Manual 03/01/05 here.",
        id="stamped-number-inside-a-sentence",
    ),
    pytest.param(
        PAGE + BODY + "5120 Crop Loans ABC Manual 03/01/05/7 A crop loan is a loan.",
        id="stamp-date-that-continues",
    ),
    pytest.param(
        PAGE + BODY + "5120 Crop Loans ABC Manual A crop loan is a loan.",
        id="heading-without-a-revision-date",
    ),
    pytest.param(
        "ABC CERTIFICATION MANUAL – SECTION 5000 5100 Counted Things – Summary "
        "6110 Farm Loans\n\n" + BODY,
        id="entry-outside-the-family-voids-the-first-line",
    ),
    pytest.param(
        "ABC CERTIFICATION MANUAL – SECTION 5000 5100 Counted Things – 50% Rule "
        "5110 Farm Loans\n\n" + BODY,
        id="entry-title-with-a-percentage",
    ),
    pytest.param(
        "ABC CERTIFICATION MANUAL – SECTION 5000 5100 Counted Things – Summary "
        "5110 Dollars Per Household\n\n" + BODY,
        id="entry-title-that-names-a-quantity",
    ),
    pytest.param(
        "ABC CERTIFICATION MANUAL – SECTION 5000 5100 Counted Things – Summary "
        "5110 Farm 12 Loans\n\n" + BODY,
        id="entry-title-with-a-number",
    ),
    pytest.param(
        "ABC CERTIFICATION MANUAL – SECTION 5000 5100 Counted Things – Summary "
        "5110 the farm loans\n\n" + BODY,
        id="entry-title-that-opens-without-a-capital",
    ),
    pytest.param(
        "ABC CERTIFICATION MANUAL – SECTION 5000 5100 Counted Things – Summary "
        "5110 Farm Loans The household reports 5120 loans to the office.\n\n" + BODY,
        id="first-line-that-runs-into-the-body",
    ),
    pytest.param(
        "ABC CERTIFICATION MANUAL – SECTIONS 100 TO 900 300 County Office Work "
        "1017 Client Services\n\n" + BODY,
        id="entry-above-the-section-range",
    ),
    pytest.param(
        "ABC CERTIFICATION MANUAL – SECTIONS 150 TO 900 300 County Office Work\n\n"
        + BODY,
        id="section-range-that-is-not-whole-hundreds",
    ),
    pytest.param(
        PAGE + "The office counts ABC 5580-5410 as the difference.",
        id="range-that-descends",
    ),
    pytest.param(
        PAGE + "The exclusions in ABC 5410-6580 apply to every member.",
        id="range-across-two-blocks",
    ),
    pytest.param(
        PAGE + "The exclusions in ABC 410-580 apply to every member.",
        id="three-digit-range-across-two-hundreds-on-a-four-digit-section-page",
    ),
    pytest.param(
        PAGE + "The exclusions in ABC 5410-55800 apply to every member.",
        id="range-with-another-number-of-digits",
    ),
    pytest.param(
        PAGE + "The exclusions in XYZ 5410-5580 apply to every member.",
        id="range-of-another-program",
    ),
    pytest.param(
        PAGE + "The household gets ABC 5410-5580 dollars each month.",
        id="range-before-a-unit-word",
    ),
    pytest.param(
        PAGE + "The household gets ABC 5410-5580% of the standard.",
        id="range-before-a-percent-sign",
    ),
    pytest.param(
        PAGE + "The household gets ABC 5410-5580-12 each month.",
        id="range-that-continues",
    ),
    pytest.param(
        "The exclusions in ABC 5410-5580 apply to every member.\n\n"
        "5120 Crop Loans ABC Manual 03/01/05 A crop loan is a loan.",
        id="no-section-line-on-the-page",
    ),
    pytest.param(
        "The worker reads the header.\n" + PAGE + "See ABC 5410-5580.\n\n"
        "5120 Crop Loans ABC Manual 03/01/05 A crop loan is a loan.",
        id="section-line-that-is-not-the-first-line",
    ),
    pytest.param(
        "ABC CERTIFICATION MANUAL, SECTION 5000\n\nSee ABC 5410-5580.\n\n"
        "5120 Crop Loans ABC Manual 03/01/05 A crop loan is a loan.",
        id="first-line-without-the-dash",
    ),
    pytest.param(
        "Abc Certification Manual – SECTION 5000\n\nSee ABC 5410-5580.\n\n"
        "5120 Crop Loans ABC Manual 03/01/05 A crop loan is a loan.",
        id="manual-name-not-in-capitals",
    ),
]


@pytest.mark.parametrize("source", KEPT)
def test_number_without_proof_keeps_mains_reading(source, monkeypatch):
    before, before_typed = _without_shape_8(monkeypatch, source, M)
    assert _occurrences(source, M) == before
    assert _typed_recall(source, M) == before_typed


COPY_PAGE = "ABC CERTIFICATION MANUAL – SECTION 5000 5100 Counted Things – Summary\n\n"


@pytest.mark.parametrize(
    "rest",
    [
        pytest.param(
            "The ceiling for a household is\n5100 Counted Things – Summary\n",
            id="copy-that-continues-a-sentence",
        ),
        pytest.param(
            "The office counts the things.\n\n5100 Counted Loans\n",
            id="copy-with-another-title",
        ),
        pytest.param(
            "The office counts the things.\n\n5100 Counted Things – Summary of 12\n",
            id="copy-line-with-more-text",
        ),
        pytest.param(
            "The office counts the things.\n\n5100 Counted Things – Summary.\n",
            id="copy-line-that-is-a-sentence",
        ),
    ],
)
def test_line_that_is_no_copy_keeps_its_demand(rest, monkeypatch):
    """The entry of the first line is released; the later line is not."""

    source = COPY_PAGE + rest
    assert _shape_8(source, M) == {"section-page-header-entry": ["5100"]}
    before, _typed = _without_shape_8(monkeypatch, source, M)
    after = _occurrences(source, M)
    entry = COPY_PAGE.index("5100")
    assert before - after == Counter({(entry, entry + 4, 5100.0): 1})
    assert 5100.0 in _typed_recall(source, M)


def test_known_bad_values_are_still_demanded():
    """Each kept fixture above is compared with main; these state the demand
    itself, so a reader that released everything could not pass."""

    assert 6120.0 in _typed_recall(
        PAGE + BODY + "6120 Crop Loans ABC Manual 03/01/05 A crop loan is a loan.", M
    )
    assert 5580.0 in _typed_recall(
        PAGE + "The household gets ABC 5410-5580 dollars each month.", M
    )
    assert 5410.0 in _typed_recall(
        PAGE + "The office counts ABC 5580-5410 as the difference.", M
    )
    assert 5120.0 in _typed_recall(
        PAGE + BODY + "The office pays 5120 Crop Loans ABC Manual 03/01/05 here.", M
    )
    assert 5120.0 in _typed_recall(
        PAGE + BODY + "The office pays $\n5120 Crop Loans ABC Manual 03/01/05", M
    )
    assert 5500.0 in _typed_recall(
        PAGE + BODY + "5500 Resource Standard ABC Manual 10/01/24", M
    )
    assert 5130.0 in _typed_recall(
        PAGE + BODY + "5130 Crop Loans AB Manual 03/01/05", M
    )
    assert 5800.0 in _typed_recall(PAGE + "The office pays ABC 541-5800 here.", M)
    assert 1500.0 in _typed_recall(
        HUNDREDS_PAGE + "The office pays ABC 150-1500 here.", M
    )
    assert 5600.0 in _typed_recall(
        "ABCD CERTIFICATION MANUAL – SECTION 5000 5000 Income 5100 Counted Things"
        "\n\nThe CD office keeps the record.\n\n5600 Crop Loans AB Manual 03/01/05",
        M,
    )
    assert 5580.0 in _typed_recall(
        OTHER_SECTION_PAGE + "The household gets ABC 5410-5580 each month.", M
    )


def test_heading_that_the_first_line_names_is_kept_after_a_sentence(monkeypatch):
    """The entries of the first line are released; the same number in a
    heading after sentence text on its line is not."""

    source = (
        DASH_PAGE + "The office keeps the record. 5110 Farm Loans ABC Manual "
        "03/01/05 A farm loan is a loan."
    )
    assert _shape_8(source, M) == {"section-page-header-entry": ["5100", "5110"]}
    before, _typed = _without_shape_8(monkeypatch, source, M)
    removed = before - _occurrences(source, M)
    assert sorted(start for (start, _end, _value) in removed) == [
        DASH_PAGE.index("5100"),
        DASH_PAGE.index("5110"),
    ]
    assert 5110.0 in _typed_recall(source, M)


@pytest.mark.parametrize("citation", [REGULATION, NON_US])
@pytest.mark.parametrize("source", [case.values[0] for case in RELEASED])
def test_only_us_manual_pages_are_read(source, citation, monkeypatch):
    assert _shape_8(source, citation) == {}
    before, before_typed = _without_shape_8(monkeypatch, source, citation)
    assert _occurrences(source, citation) == before
    assert _typed_recall(source, citation) == before_typed


def test_same_value_as_a_quantity_keeps_its_demand():
    """A released locator never releases the same value stated as an amount."""

    source = (
        PAGE + BODY + "5120 Crop Loans ABC Manual 03/01/05 The household may keep "
        "5120 in the account. See ABC 5410-5580. The office pays 5580 a year."
    )
    assert _shape_8(source, M) == {
        "section-page-stamped-heading": ["5120"],
        "section-page-reference-range": ["5580"],
    }
    assert {5120.0, 5580.0} <= _typed_recall(source, M)
    demanded = Counter(value for (_s, _e, value) in _occurrences(source, M).elements())
    assert demanded[5120.0] == 1
    assert demanded[5580.0] == 1


def test_a_page_that_shape_2_reads_gets_no_second_entry_reading():
    """Where the running header rule already reads the first line, shape 8
    adds no entry span: the released set is main's."""

    source = PAGE + BODY
    shapes = {
        name: [source[start:end] for start, end in spans]
        for name, spans in sc._us_numeric_locator_shape_spans(
            source, corpus_citation_path=M
        ).items()
    }
    assert shapes == {"section-running-header": ["5100", "5110"]}


def test_section_one_level_above():
    assert sc._us_manual_page_is_under_entry("5411", {"5410"})
    assert sc._us_manual_page_is_under_entry("5410", {"5400"})
    assert sc._us_manual_page_is_under_entry("5400", {"5000"})
    assert sc._us_manual_page_is_under_entry("981.1", {"981"})
    assert sc._us_manual_page_is_under_entry("231", {"230"})
    assert not sc._us_manual_page_is_under_entry("5411", {"5400", "5000", "5412"})
    assert not sc._us_manual_page_is_under_entry("981.1", {"980"})
    assert not sc._us_manual_page_is_under_entry("5000", {"5000", "5100"})
    assert not sc._us_manual_page_is_under_entry("198", {"100", "110"})


def test_family_of_the_page():
    line = sc._US_MANUAL_PAGE_SECTION_LINE.match("ABC MANUAL – SECTION 12000")
    assert line is not None
    assert sc._us_manual_page_family(line, "12110")
    assert sc._us_manual_page_family(line, "12110.5")
    assert not sc._us_manual_page_family(line, "13110")
    assert not sc._us_manual_page_family(line, "1211")
    span = sc._US_MANUAL_PAGE_SECTION_LINE.match("ABC MANUAL – SECTIONS 100 TO 900")
    assert span is not None
    assert sc._us_manual_page_family(span, "100")
    assert sc._us_manual_page_family(span, "998.1")
    assert not sc._us_manual_page_family(span, "1000")
    assert not sc._us_manual_page_family(span, "99")


@pytest.mark.parametrize(
    ("build", "spans"),
    [
        pytest.param(
            lambda count: PAGE + "5120 Crop Loans ABC Manual 03/01/05 Text.\n" * count,
            lambda count: 4 * count + 8,
            id="stamped-headings",
        ),
        pytest.param(
            lambda count: PAGE + "5120 Crop Loans\n" * count,
            lambda count: 8,
            id="heading-lines-without-a-stamp",
        ),
        pytest.param(
            lambda count: PAGE + "See ABC 5410-5580. " * count,
            lambda count: 4 * count + 8,
            id="section-ranges",
        ),
        pytest.param(
            lambda count: (
                "ABC CERTIFICATION MANUAL – SECTION 5000"
                + " 5100 Counted Things – Summary" * count
            ),
            lambda count: 4 * count,
            id="entries-on-a-long-first-line",
        ),
        pytest.param(
            lambda count: PAGE + "5120 Crop" + " Loans" * count,
            lambda count: 8,
            id="long-run-of-title-words",
        ),
        pytest.param(
            lambda count: PAGE + "x" + " " * (8 * count) + "\n5100 Counted Things\n",
            lambda count: 8,
            id="white-space-before-a-copy",
        ),
    ],
)
def test_shape_8_scales_linearly(build, spans):
    # Work, not seconds: instructions or CPU time of this process, the lowest
    # of several calls, with the collector off. A wait for a core or a
    # collection of the whole test process does not count as locator work.
    def work(count: int):
        text = build(count)

        def check(found):
            assert len(found) == spans(count)

        return lowest_work(
            lambda: sc._us_numeric_locator_spans(text, corpus_citation_path=M),
            check,
        )

    assert_linear_growth(work(10_000), work(40_000), input_ratio=4)
