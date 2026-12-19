"""Locator shapes that the numeric tokenizer reads as values (US sources).

Typed numeric recall and the encode eval's positional occurrence count
demanded a named scalar for numbers that only locate text: a manual section
heading that the page also names in its own outline, the entries of a manual's
section running header, a form, memo or rule identifier, the edition year of
the Alabama code in an authority line, the title of an Arkansas Code of Rules
rule heading, a Tennessee rule number of the unit's own chapter and the item of
an own-section subdivision path.

A shape releases a number only with evidence of its reference role. Each
released fixture removes exactly one occurrence from main's occurrence view;
every other fixture leaves main's view unchanged, occurrence for occurrence.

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
R = "us/regulation/7/273/2"
NC = "us-nc/manual/dhhs/fns/fns-300-sources-of-income/page-40"
NC_SECTION = "us-nc/manual/dhhs/fns/fns-512-claims/page-7"
AL = "us-al/regulation/660-4/1/01/block-2"
AR = "us-ar/manual/agency/food-manual/page-12"
TN = "us-tn/regulation/1999-02/03/04/block-1"
TN_OTHER = "us-tn/regulation/1200-10/20/01/block-1"
NON_US = "uk/manual/agency/food-manual/page-12"
PREFIX = "[complete-source-unit:numeric-recall] Authoritative corpus numeric value "

HEADER = "ABC CERTIFICATION MANUAL – SECTION 2000 2B2700 Cars 41B2730 Rented Cars\n\n"


def _extractor():
    return functools.partial(
        extract_typed_numeric_inventory_occurrences_from_text, profile="legacy"
    )


def _occurrences(source: str, citation: str) -> Counter[tuple[int, int, float]]:
    """The occurrences the encode eval demands: source span and value.

    Positions count, not only values: a mask on the policy occurrence instead
    of the locator changes this view even when the value and count agree.
    """

    return Counter(
        (occurrence.start, occurrence.end, occurrence.value)
        for occurrence in sc.complete_source_numeric_recall_occurrences(
            source,
            corpus_citation_path=citation,
            extract_numeric_occurrences=_extractor(),
        )
    )


def _shape_spans(source: str, citation: str) -> list[tuple[int, int]]:
    """Every released span, in the positions the occurrence view uses."""

    text = source.strip()
    lead = len(source) - len(source.lstrip())
    assert text == source[lead : lead + len(text)]
    return [
        span
        for spans in sc._us_numeric_locator_shape_spans(
            text, corpus_citation_path=citation
        ).values()
        for span in spans
    ]


def _inside(occurrence: tuple[int, int, float], spans) -> bool:
    start, end, _value = occurrence
    return any(start < span_end and span_start < end for span_start, span_end in spans)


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


def _main_reading(monkeypatch, source: str, citation: str):
    with monkeypatch.context() as patch:
        patch.setattr(sc, "_us_numeric_locator_spans", lambda text, **_: ())
        return _occurrences(source, citation), _typed_recall(source, citation)


def _shapes(source: str, citation: str) -> dict[str, list[str]]:
    return {
        name: [source[start:end] for start, end in spans]
        for name, spans in sc._us_numeric_locator_shape_spans(
            source, corpus_citation_path=citation
        ).items()
    }


# --- One positive fixture per shape ------------------------------------------

RELEASED = [
    pytest.param(
        M,
        HEADER + "Households keep the car while they pay. 2730 Rented Cars ABC "
        "Manual 03/01/05 Generally, a rented car is not a resource.",
        2730.0,
        "manual-section-heading",
        id="heading-named-by-a-bookmark-entry",
    ),
    pytest.param(
        M,
        "ABC CERTIFICATION MANUAL – SECTION 16000 16401 Households in Work "
        "Programs\n\nThe worker prepares the claim.",
        16401.0,
        "section-running-header",
        id="running-header-entry",
    ),
    pytest.param(
        R,
        "This rule follows Directive Memo Q12-33, Program Changes.",
        33.0,
        "form-identifier",
        id="memo-identifier",
    ),
    pytest.param(
        R,
        "The standards set forth in Rule 12B-3.456 , Q.A.C., are used.",
        3.456,
        "form-identifier",
        id="rule-identifier",
    ),
    pytest.param(
        R,
        "Costs are reported (FNS-410/FNS-410A worksheet) as other expenses.",
        410.0,
        "form-identifier",
        id="form-series-identifier",
    ),
    pytest.param(
        AL,
        "Statutory Authority: 7 C.F.R. 273.2 ; Code of Ala. 1975 , § 12-3-4 .",
        1975.0,
        "alabama-code-edition",
        id="alabama-code-edition-in-an-authority-line",
    ),
    pytest.param(
        AR,
        "No benefits are paid.\n\n20 CAR § 101-202. Dropping individuals.",
        20.0,
        "arkansas-code-of-rules-title",
        id="arkansas-rule-heading",
    ),
    pytest.param(
        TN,
        "Income means all money, except the exclusions listed in 1999-02-03-.07.",
        -0.07,
        "tennessee-rule-number",
        id="tennessee-own-chapter-rule-number",
    ),
    pytest.param(
        NC_SECTION,
        "Apply the underissuance following policy in section 512.03, A, 4. Do "
        "not calculate an underissuance otherwise.",
        4.0,
        "own-section-path-item",
        id="own-section-path-item",
    ),
]


@pytest.mark.parametrize(("citation", "source", "value", "shape"), RELEASED)
def test_shape_releases_exactly_one_occurrence(
    citation, source, value, shape, monkeypatch
):
    before_occurrences, before_typed = _main_reading(monkeypatch, source, citation)
    after = _occurrences(source, citation)
    spans = _shape_spans(source, citation)
    removed = before_occurrences - after
    assert shape in _shapes(source, citation)
    assert value in before_typed
    # Exactly one occurrence goes, the one inside a released span.
    assert sum(removed.values()) == 1
    ((gone, _count),) = removed.items()
    assert gone[2] == value
    assert _inside(gone, spans)
    assert after - before_occurrences == Counter()
    assert value not in _typed_recall(source, citation)


# --- The same value as a quantity elsewhere keeps its demand -----------------

SAME_VALUE_ELSEWHERE = [
    pytest.param(
        M,
        HEADER + "The car limit is $2,730. 2730 Rented Cars ABC Manual 03/01/05 "
        "A rented car is not a resource.",
        2730.0,
        id="heading-number-equals-a-limit",
    ),
    pytest.param(
        M,
        "ABC CERTIFICATION MANUAL – SECTION 16000 16400 Preparing the Claim\n\n"
        "A claim of 16400 dollars or more goes to the state office.",
        16400.0,
        id="header-entry-equals-an-amount",
    ),
    pytest.param(
        R,
        "Complete the Report Q12-33. A household may keep 33 dollars.",
        33.0,
        id="identifier-equals-an-amount",
    ),
    pytest.param(
        AL,
        "Statutory Authority: Code of Ala. 1975 , § 12-3-4 .\n\nA person born "
        "before 1975 is exempt.",
        1975.0,
        id="edition-year-equals-a-cutoff-year",
    ),
    pytest.param(
        AR,
        "20 CAR § 101-202. Reporting. The household must report within 20 days.",
        20.0,
        id="code-title-equals-a-day-limit",
    ),
    pytest.param(
        TN,
        "The exclusions listed in 1999-02-03-.07 apply. The rate is -.07 of the "
        "excess.",
        -0.07,
        id="rule-number-equals-a-rate",
    ),
    pytest.param(
        NC_SECTION,
        "Follow policy in section 512.03, A, 4. A household may have 4 members.",
        4.0,
        id="path-item-equals-a-member-count",
    ),
]


@pytest.mark.parametrize(("citation", "source", "value"), SAME_VALUE_ELSEWHERE)
def test_same_value_as_a_quantity_keeps_its_demand(
    citation, source, value, monkeypatch
):
    before_occurrences, _ = _main_reading(monkeypatch, source, citation)
    after = _occurrences(source, citation)
    spans = _shape_spans(source, citation)
    assert spans
    assert value in _typed_recall(source, citation)
    # The locator occurrence goes; every occurrence of the value outside a
    # released span stays at its own position.
    removed = before_occurrences - after
    assert sum(removed.values()) == 1
    assert all(_inside(gone, spans) for gone in removed)
    policy = [
        occurrence
        for occurrence in before_occurrences
        if occurrence[2] == value and not _inside(occurrence, spans)
    ]
    assert policy
    assert all(
        after[occurrence] == before_occurrences[occurrence] for occurrence in policy
    )
    assert after - before_occurrences == Counter()


# --- Inputs that must keep main's reading -----------------------------------

KEPT = [
    # Review round 1, finding 1.
    pytest.param(
        M,
        "180 Days of benefits are guaranteed ABC Manual 03/01/05",
        180.0,
        id="r1-heading-with-an-operative-duration",
    ),
    pytest.param(
        M,
        "180 Days ABC Manual 03/01/05days",
        180.0,
        id="r1-heading-with-a-malformed-stamp",
    ),
    # Finding 2.
    pytest.param(
        M,
        "ABC CERTIFICATION MANUAL – SECTION 16000 16400 Dollars Per Household\n"
        "The dollar amount above is the annual payment limit.",
        16400.0,
        id="r1-running-header-amount",
    ),
    # Finding 3.
    pytest.param(
        R,
        "The monthly benefit is GMI- 50, where GMI is gross monthly income.",
        50.0,
        id="r1-subtraction-constant",
    ),
    pytest.param(
        R,
        "The monthly benefit is Q12-50, where Q12 is gross monthly income.",
        50.0,
        id="subtraction-constant-without-a-reference-word",
    ),
    pytest.param(
        R,
        "The monthly benefit is GMI−50, where GMI is gross monthly income.",
        50.0,
        id="subtraction-constant-with-a-unicode-minus",
    ),
    # Finding 4.
    pytest.param(
        R,
        "Applicants born before the edition year of Code of Ala. 1975, § 12-3-4 "
        "qualify.",
        1975.0,
        id="r1-alabama-year-as-a-cutoff",
    ),
    pytest.param(
        AL,
        "Applicants born before the edition year of Code of Ala. 1975, § 12-3-4 "
        "qualify.",
        1975.0,
        id="alabama-year-as-a-cutoff-under-alabama",
    ),
    # Finding 5.
    pytest.param(
        R,
        "The maximum benefit is $  200 CAR § 101-202.",
        200.0,
        id="r1-code-title-after-spaced-currency",
    ),
    pytest.param(
        AR,
        "The maximum benefit is $  200 CAR § 101-202. Heading.",
        200.0,
        id="code-title-after-spaced-currency-under-arkansas",
    ),
    pytest.param(
        R,
        "The maximum deduction is −200 CAR § 101-202.",
        200.0,
        id="r1-code-title-after-unicode-minus",
    ),
    pytest.param(
        AR,
        "The maximum deduction is\n−200 CAR § 101-202. Heading.",
        200.0,
        id="code-title-after-unicode-minus-on-a-new-line-under-arkansas",
    ),
    # Finding 6.
    pytest.param(
        R,
        "The monthly allowance in dollars is $1200-10-20-.50.",
        -0.5,
        id="r1-tennessee-shape-after-currency",
    ),
    pytest.param(
        R,
        "The allowance is 1200-10-20-.50–25.",
        -0.5,
        id="r1-tennessee-shape-before-a-unicode-dash",
    ),
    pytest.param(
        TN_OTHER,
        "The monthly allowance in dollars is $1200-10-20-.50.",
        -0.5,
        id="tennessee-shape-after-currency-under-own-chapter",
    ),
    pytest.param(
        TN_OTHER,
        "The allowance is 1200-10-20-.50–25.",
        -0.5,
        id="tennessee-shape-before-a-unicode-dash-under-own-chapter",
    ),
    pytest.param(
        TN,
        "The exclusions listed in 1999-02-04-.07 apply.",
        -0.07,
        id="tennessee-rule-of-another-chapter",
    ),
    # Finding 7.
    pytest.param(
        R,
        "Required hours (section, group, hours): section 100.1, A, 12; section "
        "100.1, B, 15.",
        12.0,
        id="r1-subdivision-record-first-count",
    ),
    pytest.param(
        R,
        "Required hours (section, group, hours): section 100.1, A, 12; section "
        "100.1, B, 15.",
        15.0,
        id="r1-subdivision-record-second-count",
    ),
    pytest.param(
        R,
        "Required hours (section, group, hours): section 100.1, A, 12;\n"
        "hours are counted weekly.",
        12.0,
        id="r1-subdivision-record-unit-on-next-line",
    ),
    pytest.param(
        NC_SECTION,
        "Follow policy in section 512.03, A, 4.\nhours are counted weekly.",
        4.0,
        id="own-path-item-before-a-unit-on-the-next-line",
    ),
    pytest.param(
        NC_SECTION,
        "Follow policy in section 513.03, A, 4. Do not calculate it.",
        4.0,
        id="path-item-of-another-section",
    ),
    # Finding 8.
    pytest.param(
        NC,
        "Income type Countable Earned Amount\nY U 250.00 Dollars per month\n"
        "Y U -- Exempt",
        250.0,
        id="r1-income-table-dollar-cell",
    ),
    # Mixed-family header and Unicode digits.
    pytest.param(
        M,
        "ABC CERTIFICATION MANUAL – SECTION 16000 16400 Preparing the Claim "
        "17100 Other Claims\n\nText.",
        16400.0,
        id="mixed-family-running-header",
    ),
    pytest.param(
        M,
        HEADER + "Text. 1٨0 Rented Cars ABC Manual 03/01/05 Text.",
        None,
        id="r1-heading-with-a-unicode-digit",
    ),
    pytest.param(
        NC,
        "Y U 2٥0.٠٠ Dollars per month\nY U --",
        None,
        id="r1-income-table-with-unicode-digits",
    ),
    # Headings and headers without role evidence.
    pytest.param(
        M,
        "Households keep the car. 2730 Rented Cars ABC Manual 03/01/05 Text.",
        2730.0,
        id="heading-without-an-outline-entry",
    ),
    pytest.param(
        M,
        HEADER + "Households keep the car. 2730 Leased Cars ABC Manual 03/01/05 Text.",
        2730.0,
        id="heading-with-another-title",
    ),
    pytest.param(
        M,
        HEADER + "The household pays 2730 Rented Cars ABC Manual 03/01/05.",
        2730.0,
        id="heading-number-does-not-open-a-sentence",
    ),
    pytest.param(
        R,
        HEADER + "Households keep the car. 2730 Rented Cars ABC Manual 03/01/05.",
        2730.0,
        id="heading-outside-a-manual",
    ),
    pytest.param(
        NON_US,
        HEADER + "Households keep the car. 2730 Rented Cars ABC Manual 03/01/05.",
        2730.0,
        id="heading-outside-the-us",
    ),
    pytest.param(
        M,
        "The worker reads the header.\nABC CERTIFICATION MANUAL – SECTION 16000 "
        "16400 Preparing the Claim\n\nText.",
        16400.0,
        id="header-not-at-the-text-start",
    ),
    # Identifiers without role evidence.
    pytest.param(
        R,
        "See the Report of Overpayment (XYZ- 4410), for instructions.",
        4410.0,
        id="identifier-with-a-space-after-the-hyphen",
    ),
    pytest.param(
        R,
        "The household may claim Form Q12-33 dollars a year.",
        None,
        id="identifier-before-a-unit-word",
    ),
    # State shapes outside their jurisdiction.
    pytest.param(
        R,
        "Statutory Authority: Code of Ala. 1975 , § 12-3-4 .",
        1975.0,
        id="alabama-shape-in-a-federal-regulation",
    ),
    pytest.param(
        R,
        "No benefits are paid.\n\n20 CAR § 101-202. Dropping individuals.",
        20.0,
        id="arkansas-shape-in-a-federal-regulation",
    ),
    pytest.param(
        R,
        "Except the exclusions listed in 1999-02-03-.07.",
        -0.07,
        id="tennessee-shape-in-a-federal-regulation",
    ),
    pytest.param(
        AR,
        "The household pays 20 CAR § 101-202. Dropping individuals.",
        20.0,
        id="arkansas-title-in-mid-line",
    ),
    pytest.param(
        AL,
        "The Code of Ala. 1975 , § 12-3-4 applies to the household.",
        1975.0,
        id="alabama-year-without-reference-evidence",
    ),
    # List markers are not changed.
    pytest.param(
        M,
        "A trustee holds the funds. 4. The trust makes no investments.",
        4.0,
        id="lone-inline-marker",
    ),
    pytest.param(
        M,
        "D. Rates of the program. 1. 5 percent of income is counted.",
        0.05,
        id="rate-after-a-marker",
    ),
]


@pytest.mark.parametrize(("citation", "source", "value"), KEPT)
def test_input_keeps_mains_reading(citation, source, value, monkeypatch):
    before_occurrences, before_typed = _main_reading(monkeypatch, source, citation)
    if value is not None:
        assert value in before_typed
    assert _occurrences(source, citation) == before_occurrences
    assert _typed_recall(source, citation) == before_typed


@pytest.mark.parametrize(
    ("unit", "spans_per_unit"),
    [
        pytest.param("2730 Rented Cars ABC Manual 03/01/05\n", 0, id="no-evidence"),
        pytest.param(
            "41B2730 Rented Cars\n2730 Rented Cars ABC Manual 03/01/05\n",
            4,
            id="with-bookmark-evidence",
        ),
    ],
)
def test_repeated_headings_scale_linearly(unit, spans_per_unit):
    """Review round 1, finding 9: bounded inspection, no prefix copies."""

    _scales_linearly(
        lambda count: unit * count,
        "us-nc/manual/foo",
        lambda count: spans_per_unit * count,
        counts=(20_000, 80_000),
    )


# --- Review round 2, findings 8 and 9 ---------------------------------------


@pytest.mark.parametrize(
    ("citation", "source", "value"),
    [
        pytest.param(
            R,
            "The household may claim Form Q12-33" + " " * 65 + "dollars a year.",
            33.0,
            id="r2-unit-word-beyond-the-window",
        ),
        pytest.param(
            TN_OTHER,
            "The allowance in dollars is $" + " " * 65 + "1200-10-20-.50.",
            -0.5,
            id="r2-currency-sign-beyond-the-window",
        ),
    ],
)
def test_guard_fails_closed_when_white_space_fills_the_window(
    citation, source, value, monkeypatch
):
    """White space that fills the inspection window keeps the number."""

    assert _shapes(source, citation) == {}
    before_occurrences, before_typed = _main_reading(monkeypatch, source, citation)
    assert _occurrences(source, citation) == before_occurrences
    assert _typed_recall(source, citation) == before_typed


def _scales_linearly(build, citation: str, spans, counts=(10_000, 40_000)) -> None:
    # Work, not seconds: instructions or CPU time of this process, the lowest
    # of several calls, with the collector off. A wait for a core or a
    # collection of the whole test process does not count as locator work.
    def work(count: int):
        text = build(count)

        def check(found):
            assert len(found) == spans(count)

        return lowest_work(
            lambda: sc._us_numeric_locator_spans(text, corpus_citation_path=citation),
            check,
        )

    small, large = counts
    assert_linear_growth(work(small), work(large), input_ratio=large / small)


@pytest.mark.parametrize(
    ("build", "citation", "spans"),
    [
        pytest.param(
            lambda count: "see Code of Ala. 1975 , § 12-3-4. " * count,
            AL,
            lambda count: 4 * count,
            id="r2-alabama-line-search",
        ),
        pytest.param(
            lambda count: "20 CAR § 101-202. Heading. " * count,
            AR,
            lambda count: 2,
            id="r2-arkansas-line-search",
        ),
        pytest.param(
            lambda count: "20 CAR § 101-202. Heading.\n" * count,
            AR,
            lambda count: 2 * count,
            id="arkansas-rule-headings-on-lines",
        ),
        pytest.param(
            lambda count: (
                "41B2730 Wrong Cars\n" * count
                + "2730 Rented Cars ABC Manual 03/01/05\n" * count
            ),
            "us-nc/manual/foo",
            lambda count: 0,
            id="r2-repeated-bookmark-entries",
        ),
        pytest.param(
            lambda count: "Code of Ala. 1975" + " " * (8 * count) + "x",
            AL,
            lambda count: 0,
            id="r2-white-space-after-the-edition-year",
        ),
    ],
)
def test_shapes_scale_linearly(build, citation, spans):
    """Review round 2, finding 9: no growing-prefix search or backtracking."""

    _scales_linearly(build, citation, spans)
