"""A year label that introduces its own initialism names a period.

`Fiscal Year 2026` and `FY 2026` are period labels already: the year after
them is no policy value. A document title often writes the label with its
initialism, `Fiscal Year (FY) 2026`; the parenthetical broke the label, and
numeric recall demanded a named scalar for the year. The year is released
only when the two capitals in the parentheses are the initials of the
qualifier and of `Year`, or three capitals also that of the word before them:
`Federal Fiscal Year (FFY) 2027`. Any other parenthetical, and any number that is not
a whole year directly after it, keeps its demand.

All source text here is synthetic.
"""

from __future__ import annotations

import functools
import re
from collections import Counter

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.validator_pipeline import (
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)
from tests.scaling import assert_linear_growth, lowest_work

GUIDANCE = "us/guidance/agency/office/income-standards/page-1"
PREFIX = "[complete-source-unit:numeric-recall] Authoritative corpus numeric value "
PROFILES = ("legacy", "en-US")


def _occurrences(source: str, profile: str) -> Counter[tuple[int, int, float]]:
    return Counter(
        (occurrence.start, occurrence.end, occurrence.value)
        for occurrence in sc.complete_source_numeric_recall_occurrences(
            source,
            corpus_citation_path=GUIDANCE,
            extract_numeric_occurrences=functools.partial(
                extract_typed_numeric_inventory_occurrences_from_text, profile=profile
            ),
        )
    )


def _typed_recall(source: str, profile: str) -> set[float]:
    candidate = yaml.safe_dump({"format": "rulespec/v1", "module": {}, "rules": []})
    issues = sc.analyze_complete_source_unit(
        candidate,
        source,
        corpus_citation_path=GUIDANCE,
        test_cases=[],
        extract_numeric_occurrences=functools.partial(
            extract_typed_numeric_inventory_occurrences_from_text, profile=profile
        ),
        extract_numeric_grounding_occurrences=functools.partial(
            extract_typed_numeric_occurrences_from_text, profile=profile
        ),
        extract_named_scalars=extract_named_scalar_occurrences,
        numeric_value_is_grounded=numeric_value_is_grounded,
    ).issues
    return {
        float(issue[len(PREFIX) :].split(" ", 1)[0])
        for issue in issues
        if issue.startswith(PREFIX)
    }


def _without_the_label(monkeypatch, source: str, profile: str):
    """Main's reading: the same reader with the new label switched off.

    The tokenizer caches by text, so the cache is emptied around the switch.
    """

    vp._tokenize_numeric_occurrences_from_text.cache_clear()
    try:
        with monkeypatch.context() as patch:
            patch.setattr(
                vp, "_TEMPORAL_YEAR_LABEL_INITIALISM_PATTERN", re.compile(r"(?!)")
            )
            return _occurrences(source, profile), _typed_recall(source, profile)
    finally:
        vp._tokenize_numeric_occurrences_from_text.cache_clear()


# (source, the year that is released)
RELEASED = [
    pytest.param(
        "Food Program Fiscal Year (FY) 2026 Income Standards\n\n"
        "The limit for a household of one person is $1,305.",
        2026.0,
        id="title-with-the-label-and-its-initialism",
    ),
    pytest.param(
        "Credit Tables for Tax Year (TY) 2025. The credit is $600.",
        2025.0,
        id="tax-year",
    ),
    pytest.param(
        "The tables for Calendar Year (CY) 2024 follow. The limit is $750.",
        2024.0,
        id="calendar-year",
    ),
    pytest.param(
        "The standards for fiscal year (FY) 2026 follow. The limit is $750.",
        2026.0,
        id="label-in-small-letters",
    ),
    pytest.param(
        "This notice releases the Federal Fiscal Year (FFY) 2027 Cost-of-Living "
        "Adjustments. The limit is $750.",
        2027.0,
        id="three-words-and-their-initials",
    ),
    pytest.param(
        "The Federal Fiscal Year (FY) 2026 standards follow. The limit is $750.",
        2026.0,
        id="initials-of-the-last-two-words",
    ),
    # The plural noun has the same initial, so `Fiscal Years (FY)` is the same
    # label: the year directly after it is released.
    pytest.param(
        "The standards for Fiscal Years (FY) 2026 follow. The limit is $750.",
        2026.0,
        id="plural-label",
    ),
]


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize(("source", "year"), RELEASED)
def test_year_after_the_label_is_released(source, year, profile, monkeypatch):
    before, before_typed = _without_the_label(monkeypatch, source, profile)
    after = _occurrences(source, profile)
    assert not after - before
    assert [value for (_start, _end, value) in (before - after).elements()] == [year]
    assert before_typed - _typed_recall(source, profile) == {year}


KEPT = [
    pytest.param(
        "Fiscal Year (XY) 2026 units are paid.", id="capitals-of-another-phrase"
    ),
    pytest.param("Fiscal Year (YF) 2026 units are paid.", id="initials-in-reverse"),
    pytest.param("Fiscal Year (fy) 2026 units are paid.", id="initialism-not-capital"),
    pytest.param("Fiscal Year (FYE) 2026 units are paid.", id="three-capitals"),
    pytest.param(
        "State Fiscal Year (FFY) 2026 units are paid.", id="initial-of-another-word"
    ),
    pytest.param(
        "non-Federal Fiscal Year (FFY) 2026 units are paid.",
        id="hyphen-before-three-words",
    ),
    pytest.param(
        "Federal\nFiscal Year (FFY) 2026 units are paid.",
        id="line-break-behind-the-first-word",
    ),
    pytest.param("Fiscal Year (a) 2026 units are paid.", id="outline-label"),
    pytest.param("Fiscal Year(FY) 2026 units are paid.", id="no-blank-after-label"),
    pytest.param("Fiscal Year (2) 2026 units are paid.", id="numbered-item"),
    pytest.param("Fiscal Year (FY) 2026.5 units are paid.", id="decimal"),
    pytest.param("Fiscal Year (FY) 2,026 units are paid.", id="digit-group"),
    pytest.param("Fiscal Year (FY) 20260 units are paid.", id="five-digits"),
    pytest.param("Fiscal Year (FY) 1700 units are paid.", id="not-a-year"),
    pytest.param("Fiscal Year (FY) $2026 is paid.", id="currency-sign"),
    pytest.param("Fiscal Year (FY) (2026) units are paid.", id="year-in-parentheses"),
    pytest.param("Fiscal Year (FY)\n2026 units are paid.", id="year-on-the-next-line"),
    pytest.param(
        "Fiscal Year (FY) of 2026 units is paid.", id="word-before-the-number"
    ),
    pytest.param("The amount each Month (FY) 2026 units.", id="not-a-year-label"),
    pytest.param("Fine Yield (FY) 2026 units are paid.", id="same-initials-no-year"),
    pytest.param(
        "The pre-Fiscal Year (FY) 2026 units are paid.", id="hyphen-before-the-label"
    ),
    pytest.param(
        "Fiscal\nYear (FY) 2026 units are paid.", id="line-break-inside-the-label"
    ),
    pytest.param(
        "Fiscal Year\n(FY) 2026 units are paid.", id="line-break-before-initialism"
    ),
]

# Inputs that only one numeric profile reads as a number; the other profile
# has no token there, so a comparison in it would assert nothing.
KEPT_IN_ONE_PROFILE = [
    pytest.param(
        "Fiscal Year (FY) 2026th payment is due.", "legacy", id="year-that-continues"
    ),
    pytest.param(
        "Fiscal Year (FY)2026 units are paid.", "en-US", id="no-blank-before-year"
    ),
]


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("source", KEPT)
def test_number_without_the_label_keeps_mains_reading(source, profile, monkeypatch):
    before, before_typed = _without_the_label(monkeypatch, source, profile)
    assert before, "a kept case must hold a number that main demands"
    assert _occurrences(source, profile) == before
    assert _typed_recall(source, profile) == before_typed


@pytest.mark.parametrize(("source", "profile"), KEPT_IN_ONE_PROFILE)
def test_number_read_by_one_profile_keeps_mains_reading(source, profile, monkeypatch):
    before, before_typed = _without_the_label(monkeypatch, source, profile)
    assert before, "a kept case must hold a number that main demands"
    assert _occurrences(source, profile) == before
    assert _typed_recall(source, profile) == before_typed


def test_known_bad_values_are_still_demanded():
    """The kept fixtures are compared with main; these state the demand."""

    assert 2026.0 in _typed_recall("Fiscal Year (XY) 2026 units are paid.", "legacy")
    assert 2026.0 in _typed_recall("Fiscal Year (a) 2026 units are paid.", "legacy")
    assert 2026.0 in _typed_recall("Fiscal Year (FY) $2026 is paid.", "legacy")
    assert 2026.0 in _typed_recall("Fiscal Year (FY)\n2026 units are paid.", "legacy")
    assert 1700.0 in _typed_recall("Fiscal Year (FY) 1700 units are paid.", "legacy")
    assert 2026.0 in _typed_recall("Fine Yield (FY) 2026 units are paid.", "legacy")
    assert 2026.0 in _typed_recall("Fiscal Year (FY) 2026th payment is due.", "legacy")
    assert 2026.0 in _typed_recall(
        "The pre-Fiscal Year (FY) 2026 units are paid.", "legacy"
    )
    assert 2026.0 in _typed_recall("Fiscal\nYear (FY) 2026 units are paid.", "legacy")
    assert 2026.0 in _typed_recall("Fiscal Year\n(FY) 2026 units are paid.", "legacy")


def test_same_year_as_an_amount_keeps_its_demand():
    """The label releases one position, never the value elsewhere."""

    source = (
        "Fiscal Year (FY) 2026 Income Standards\n\n"
        "The household may keep 2026 dollars in the account."
    )
    assert 2026.0 in _typed_recall(source, "legacy")
    demanded = Counter(v for (_s, _e, v) in _occurrences(source, "legacy").elements())
    assert demanded[2026.0] == 1


def test_other_values_of_the_page_stay_demanded():
    source = (
        "Fiscal Year (FY) 2026 Income Standards\n\n"
        "The limit for a household of one person is $1,305."
    )
    assert _typed_recall(source, "legacy") == {1305.0}


@pytest.mark.parametrize(
    ("build", "matches"),
    [
        pytest.param(
            lambda count: "Fiscal Year (FY) 2026. " * count,
            lambda count: count,
            id="labels",
        ),
        pytest.param(
            lambda count: "Fiscal Year (" * count,
            lambda count: 0,
            id="open-parentheses",
        ),
        pytest.param(
            lambda count: "Fiscal " * count + "Year (FY) 2026",
            lambda count: 1,
            id="words",
        ),
        pytest.param(
            # A run of blanks is cheap to scan: 50 per count keeps the small
            # scan several times above the CPU-seconds floor of the helper.
            lambda count: "Fiscal Year" + " " * (50 * count) + "(FY) 2026",
            lambda count: 1,
            id="blanks",
        ),
    ],
)
def test_label_pattern_scales_linearly(build, matches):
    # Work, not seconds: instructions or CPU time of this process, the lowest
    # of several scans, with the collector off. A wait for a core or a
    # collection of the whole test process does not count as pattern work.
    def work(count: int):
        text = build(count)

        def check(found):
            assert len(found) == matches(count)

        return lowest_work(
            lambda: list(vp._TEMPORAL_YEAR_LABEL_INITIALISM_PATTERN.finditer(text)),
            check,
        )

    assert_linear_growth(work(10_000), work(40_000), input_ratio=4)
