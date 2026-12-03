"""Locator shapes that the numeric tokenizer reads as values (US sources).

Typed numeric recall and the encode eval's positional occurrence count
demanded a named scalar for numbers that only locate text: the section number
of a stamped manual heading, the entries of a manual's section running
header, the number of an identifier token (`XYZ- 4410`, `Q12-33`,
`12B-3.456`), the edition year of the Alabama code, the title of an Arkansas
Code of Rules citation, a Tennessee rule number, the item of a subdivision
path and the reference column of an income-type table.

Every shape is positive: it names the text around the number. Each test pairs
a released shape with the same number in a shape that is not recognized, and
with the same value stated as a quantity elsewhere in the source, which keeps
its demand.

All source text in this file is synthetic.
"""

from __future__ import annotations

import functools

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.validator_pipeline import (
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)

MANUAL = "us-zz/manual/agency/food-manual/page-12"
NC_MANUAL = "us-nc/manual/dhhs/fns/fns-300-sources-of-income/page-40"
OTHER_MANUAL = "us-zz/manual/agency/fns/fns-300-sources-of-income/page-40"
REGULATION = "us-zz/regulation/agency/1-2/3/block-1"
NON_US = "uk/manual/agency/food-manual/page-12"
PREFIX = "[complete-source-unit:numeric-recall] Authoritative corpus numeric value "


def _extractor():
    return functools.partial(
        extract_typed_numeric_inventory_occurrences_from_text, profile="legacy"
    )


def _occurrence_view(source: str, citation: str) -> list[float]:
    """The numbers the encode eval's occurrence count demands."""

    return sorted(
        occurrence.value
        for occurrence in sc.complete_source_numeric_recall_occurrences(
            source,
            corpus_citation_path=citation,
            extract_numeric_occurrences=_extractor(),
        )
    )


def _typed_recall(source: str, citation: str) -> list[float]:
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
    return sorted(
        {
            float(issue[len(PREFIX) :].split(" ", 1)[0])
            for issue in issues
            if issue.startswith(PREFIX)
        }
    )


def _demands(source: str, citation: str, value: float) -> tuple[bool, bool]:
    """Whether typed recall and the occurrence view demand `value`."""

    return (
        value in _typed_recall(source, citation),
        value in _occurrence_view(source, citation),
    )


def _shapes(source: str, citation: str) -> dict[str, list[str]]:
    return {
        name: [source[start:end] for start, end in spans]
        for name, spans in sc._us_numeric_locator_shape_spans(
            source, corpus_citation_path=citation
        ).items()
    }


# --- Released shapes -------------------------------------------------------

RELEASED = [
    pytest.param(
        MANUAL,
        "Households keep the car while they make payments. 2730 Rented Cars "
        "ABC Manual 03/01/05 Generally, a rented car is not a resource.",
        2730.0,
        "stamped-manual-heading",
        id="stamped-heading-mid-line",
    ),
    pytest.param(
        MANUAL,
        "The worker records the decision.\n\n2790 Program Review and Audit\n\n"
        "ABC Manual 09/01/2006\n\nThe office reviews cases.",
        2790.0,
        "stamped-manual-heading",
        id="stamped-heading-title-and-stamp-on-separate-lines",
    ),
    pytest.param(
        MANUAL,
        "1402.1 Optional Exemptions ABC Manual 07/01/2026 For a household of "
        "two people, apply the rule.",
        1402.1,
        "stamped-manual-heading",
        id="stamped-heading-decimal-at-text-start",
    ),
    pytest.param(
        MANUAL,
        "ABC CERTIFICATION MANUAL – SECTION 16000 16400 Preparing the Claim "
        "16401 Households in Work Programs\n\nThe worker prepares the claim.",
        16401.0,
        "section-running-header",
        id="running-header-entry",
    ),
    pytest.param(
        MANUAL,
        "ABC CERTIFICATION MANUAL – SECTION 6000 3B6400 Cars 6420 Rented "
        "Cars\n\nThe worker records the car.",
        6420.0,
        "section-running-header",
        id="running-header-entry-after-a-bookmark-entry",
    ),
    pytest.param(
        MANUAL,
        "See the Report of Overpayment (XYZ- 4410), for instructions.",
        4410.0,
        "identifier-token",
        id="identifier-letters-hyphen-space",
    ),
    pytest.param(
        MANUAL,
        "This rule follows Directive Memo Q12-33, Program Changes.",
        33.0,
        "identifier-token",
        id="identifier-letters-and-digits",
    ),
    pytest.param(
        REGULATION,
        "The standards set forth in Rule 12B-3.456 , Q.A.C., are used.",
        3.456,
        "identifier-token",
        id="identifier-rule-number",
    ),
    pytest.param(
        REGULATION,
        "Statutory Authority: 7 C.F.R. 273.2 ; Code of Ala. 1975 , § 12-3-4 .",
        1975.0,
        "alabama-code-edition",
        id="alabama-code-edition",
    ),
    pytest.param(
        MANUAL,
        "No benefits are paid.\n\n20 CAR § 101-202. Dropping individuals.",
        20.0,
        "arkansas-code-of-rules-title",
        id="arkansas-code-of-rules-title",
    ),
    pytest.param(
        REGULATION,
        "Income means all money, except the exclusions listed in 1999-02-03-.07.",
        -0.07,
        "tennessee-rule-number",
        id="tennessee-rule-number",
    ),
    pytest.param(
        MANUAL,
        "Apply the underissuance following policy in section 512.03, A, 4. Do "
        "not calculate an underissuance otherwise.",
        4.0,
        "subdivision-path-item",
        id="subdivision-path-item",
    ),
    pytest.param(
        NC_MANUAL,
        "Bonus Pay Pay for long service. Y E 342.17 Prize Winnings Count if "
        "regular. Y U -- Energy Payments Help with heat. N -- --",
        342.17,
        "income-table-reference",
        id="income-table-reference",
    ),
]


@pytest.mark.parametrize(("citation", "source", "value", "shape"), RELEASED)
def test_shape_is_released_in_both_views(citation, source, value, shape):
    assert shape in _shapes(source, citation)
    assert _demands(source, citation, value) == (False, False)


@pytest.mark.parametrize(("citation", "source", "value", "shape"), RELEASED)
def test_shape_is_demanded_on_main_reading(citation, source, value, shape, monkeypatch):
    """Without the new shapes, each released number was demanded."""

    monkeypatch.setattr(sc, "_us_numeric_locator_spans", lambda text, **_: ())
    assert _demands(source, citation, value) == (True, True)


# --- The same value as a quantity elsewhere keeps its demand ----------------

SAME_VALUE_ELSEWHERE = [
    pytest.param(
        MANUAL,
        "The car limit is $2,730. 2730 Rented Cars ABC Manual 03/01/05 A rented "
        "car is not a resource.",
        2730.0,
        id="heading-number-equals-a-limit",
    ),
    pytest.param(
        MANUAL,
        "ABC CERTIFICATION MANUAL – SECTION 16000 16400 Preparing the Claim\n\n"
        "A claim of 16400 dollars or more goes to the state office.",
        16400.0,
        id="header-entry-equals-an-amount",
    ),
    pytest.param(
        MANUAL,
        "Complete the XYZ- 1682. Resources up to $1,682 are excluded.",
        1682.0,
        id="threshold-equals-a-form-number",
    ),
    pytest.param(
        REGULATION,
        "Code of Ala. 1975 , § 12-3-4 . A person born before 1975 is exempt.",
        1975.0,
        id="edition-year-equals-a-cutoff-year",
    ),
    pytest.param(
        MANUAL,
        "20 CAR § 101-202. The household must report within 20 days.",
        20.0,
        id="code-title-equals-a-day-limit",
    ),
    pytest.param(
        REGULATION,
        "The exclusions listed in 1999-02-03-.07 apply. The rate is -.07 of "
        "the excess.",
        -0.07,
        id="rule-number-equals-a-rate",
    ),
    pytest.param(
        MANUAL,
        "Follow section 512.03, A, 4. A household may have 4 members.",
        4.0,
        id="path-item-equals-a-member-count",
    ),
]


@pytest.mark.parametrize(("citation", "source", "value"), SAME_VALUE_ELSEWHERE)
def test_same_value_as_a_quantity_keeps_its_demand(citation, source, value):
    assert sc._us_numeric_locator_shape_spans(source, corpus_citation_path=citation)
    assert _demands(source, citation, value) == (True, True)


# --- Shapes that are not recognized keep their demand -----------------------

NOT_RECOGNIZED = [
    pytest.param(
        MANUAL,
        "The household pays 2730 Rented Cars ABC Manual 03/01/05 for each car.",
        2730.0,
        id="heading-number-does-not-open-a-sentence",
    ),
    pytest.param(
        MANUAL,
        "Households keep the car. 2730 Rented Cars are not resources.",
        2730.0,
        id="heading-without-a-revision-stamp",
    ),
    pytest.param(
        MANUAL,
        "Households keep the car. $2730 Rented Cars ABC Manual 03/01/05 text.",
        2730.0,
        id="heading-number-with-a-currency-sign",
    ),
    pytest.param(
        REGULATION,
        "Households keep the car. 2730 Rented Cars ABC Manual 03/01/05 text.",
        2730.0,
        id="stamped-heading-outside-a-manual",
    ),
    pytest.param(
        NON_US,
        "Households keep the car. 2730 Rented Cars ABC Manual 03/01/05 text.",
        2730.0,
        id="stamped-heading-outside-the-us",
    ),
    pytest.param(
        MANUAL,
        "ABC CERTIFICATION MANUAL – SECTION 16000 17400 Other Claims\n\nText.",
        17400.0,
        id="header-entry-outside-the-section-family",
    ),
    pytest.param(
        MANUAL,
        "ABC CERTIFICATION MANUAL – SECTION 16000 16400 Claims of $50 or More\n\nText.",
        16400.0,
        id="header-line-with-another-number",
    ),
    pytest.param(
        MANUAL,
        "The worker reads the header.\nABC CERTIFICATION MANUAL – SECTION 16000 "
        "16400 Preparing the Claim\n\nText.",
        16400.0,
        id="header-not-at-the-text-start",
    ),
    pytest.param(
        MANUAL,
        "The household may claim XYZ- 1682 dollars a year.",
        1682.0,
        id="identifier-shape-before-a-unit-word",
    ),
    pytest.param(
        MANUAL,
        "The rate is ABC- 5% of the income.",
        0.05,
        id="identifier-shape-before-a-percent-sign",
    ),
    pytest.param(
        MANUAL,
        "The limit is $XYZ- 1682 for each household.",
        1682.0,
        id="identifier-after-a-currency-sign",
    ),
    pytest.param(
        MANUAL,
        "The household of Abc- 27 people is large.",
        27.0,
        id="identifier-with-lower-case-letters",
    ),
    pytest.param(
        REGULATION,
        "The Code of Ala. 1975 applies to the household.",
        1975.0,
        id="code-edition-without-a-section-sign",
    ),
    pytest.param(
        MANUAL,
        "The household pays 20 CAR fees each month.",
        20.0,
        id="code-title-without-a-section-sign",
    ),
    pytest.param(
        MANUAL,
        "The limit is $ 20 CAR § 101-202 for each household.",
        20.0,
        id="code-title-after-a-currency-sign",
    ),
    pytest.param(
        MANUAL,
        "Follow section 512.03, A, 4 months after the change.",
        4.0,
        id="path-item-before-a-unit-word",
    ),
    pytest.param(
        MANUAL,
        "Follow section 512.03, AB, 4. Do not calculate it.",
        4.0,
        id="path-item-after-two-letters",
    ),
    pytest.param(
        NC_MANUAL,
        "Bonus Pay Pay for long service. Y E 342.17 Prize Winnings Count if regular.",
        342.17,
        id="income-table-reference-without-a-sibling-row",
    ),
    pytest.param(
        OTHER_MANUAL,
        "Bonus Pay Pay for long service. Y E 342.17 Prize Winnings Count if "
        "regular. Y U -- Energy Payments Help with heat. N -- --",
        342.17,
        id="income-table-reference-outside-north-carolina",
    ),
    pytest.param(
        NC_MANUAL,
        "Bonus Pay Pay for long service. Y E $342.17 Prize Winnings Count if "
        "regular. Y U -- Energy Payments Help with heat. N -- --",
        342.17,
        id="income-table-amount",
    ),
]


@pytest.mark.parametrize(("citation", "source", "value"), NOT_RECOGNIZED)
def test_unrecognized_shape_keeps_its_demand(citation, source, value):
    assert _demands(source, citation, value) == (True, True)


# --- List markers are not changed -----------------------------------------


@pytest.mark.parametrize(
    ("source", "value"),
    [
        pytest.param(
            "A trustee holds the funds. 4. The trust makes no investments.",
            4.0,
            id="lone-inline-marker",
        ),
        pytest.param(
            "D. Rates of the program. 1. 5 percent of income is counted.",
            0.05,
            id="rate-after-a-marker",
        ),
    ],
)
def test_list_markers_keep_mains_reading(source, value, monkeypatch):
    """A lone inline marker and a rate after a marker keep their demand."""

    assert "identifier-token" not in _shapes(source, MANUAL)
    assert _demands(source, MANUAL, value) == (True, True)
    monkeypatch.setattr(sc, "_us_numeric_locator_spans", lambda text, **_: ())
    assert _demands(source, MANUAL, value) == (True, True)


def test_masking_only_removes_demands():
    """On every fixture, the new reading demands a subset of main's reading."""

    for param in (*RELEASED, *SAME_VALUE_ELSEWHERE, *NOT_RECOGNIZED):
        citation, source = param.values[0], param.values[1]
        after = _typed_recall(source, citation)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(sc, "_us_numeric_locator_spans", lambda text, **_: ())
            before = _typed_recall(source, citation)
        assert set(after) <= set(before), param.id
