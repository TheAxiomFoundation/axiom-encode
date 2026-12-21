"""The report-only positive-obligation reading of numeric recall.

All source text here is synthetic. Each signal has a shape that makes the
number an obligation; the must-be-obligation cases cover the strict rules
(ambiguity is an obligation). The shadow never changes an issue.
"""

from __future__ import annotations

import functools
import re

import pytest
import yaml

from axiom_encode.harness import numeric_recall_obligation as ob
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.validator_pipeline import (
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)

REG = "us-zz/regulation/agency/chapter-9/block-4"
VALUE_UNNAMED = "complete-source-unit:numeric-recall/value-unnamed"


def _read(text: str, number: str, nth: int = 0) -> ob.ObligationReading:
    matches = [m for m in re.finditer(re.escape(number), text)]
    match = matches[nth]
    return ob.classify_numeric_occurrence(text, (match.start(), match.end()))


# -- one shape per positive signal ----------------------------------------------


@pytest.mark.parametrize(
    ("text", "number", "signal"),
    [
        ("The fee is $25 per visit.", "25", "unit:currency"),
        ("The allotment is 25 dollars.", "25", "unit:currency"),
        ("Reduce the benefit by 10% of income.", "10", "unit:rate"),
        ("The household may keep the item for 30 days.", "30", "unit:after"),
        ("Report the change within 10 days.", "10", "unit:after"),
        ("Benefits run from 1 to 3 months.", "1", "operand:continuation"),
        ("Income over 300 is excluded.", "300", "operand:before"),
        ("Use rows 1 through 3.", "3", "operand:range"),
        ("A group of between 4 and 9 members.", "4", "operand:coordinated"),
        ("Multiply the amount by 12 and round.", "12", "operand:before"),
        ("The result 5 + 7 is carried.", "5", "operand:sign"),
        ("The rule took effect January 1, 2024.", "2024", "date"),
        ("The rule took effect on 10/01/2024 statewide.", "2024", "date"),
    ],
)
def test_each_positive_signal(text, number, signal):
    reading = _read(text, number)
    assert reading.obligation
    assert reading.signal == signal


def test_quantity_header_table_cell_is_an_obligation():
    text = "Household size Maximum allotment\n1 291\n2 535\n3 766\n"
    reading = _read(text, "535")
    assert reading == ob.ObligationReading(True, "table:quantity-header")


def test_non_quantity_header_table_cell_has_no_signal():
    text = "Section Page\n1 14\n2 15\n3 16\n"
    assert _read(text, "15") == ob.ObligationReading(False, "table:non-quantity-header")


def test_table_without_a_header_is_an_obligation():
    text = "1 14\n2 15\n3 16\n"
    assert _read(text, "15") == ob.ObligationReading(
        True, "ambiguous:table-without-header"
    )


# -- must be an obligation (strict) --------------------------------------------


@pytest.mark.parametrize(
    ("text", "number", "nth"),
    [
        # A condition verb or person attribute before a bare number.
        ("If the person turns 21 (or 25 under the next rule), stop.", "21", 0),
        ("If the person turns 21 (or 25 under the next rule), stop.", "25", 0),
        ("A member who is 70 or older is exempt.", "70", 0),
        ("Any person aged 62 is exempt.", "62", 0),
        ("A child under age 19 is counted.", "19", 0),
        ("The payment is due on the 10th of each month.", "10", 0),
        # A noun or abbreviation the reader cannot type after the number.
        ("The worker must earn 4 XYs before the claim.", "4", 0),
        ("A worker with only 1 XY. The rest wait.", "1", 0),
        ("Each member receives 3 meals daily.", "3", 0),
        # A number joined by a hyphen to a word.
        ("The 12-XY rule applies.", "12", 0),
        # Former known-bad shapes: years of age, a hyphenated period, cents,
        # and a spelled-out month count.
        ("A person 18 years of age or older is an adult.", "18", 0),
        ("The rule lasts for a five-year period.", "five", 0),
        ("The household pays $20.01 or more.", "20.01", 0),
        ("Count income from month five onward.", "five", 0),
    ],
)
def test_must_be_obligation(text, number, nth):
    assert _read(text, number, nth).obligation, (text, number)


@pytest.mark.parametrize(
    ("text", "number", "signal"),
    [
        ("If the person turns 21, stop.", "21", "operand:after-predicate"),
        ("Rule 4 widgets each.", "4", "ambiguous:untyped-noun-after"),
        ("Rule 4 XYs each.", "4", "ambiguous:untyped-abbreviation-after"),
        ("Rule 12-XY applies.", "12", "ambiguous:hyphen-compound"),
    ],
)
def test_each_strict_rule(text, number, signal):
    assert _read(text, number) == ob.ObligationReading(True, signal)


def test_currency_sign_inside_the_span_is_an_obligation():
    text = "The fee is $25 per visit."
    start = text.index("$")
    reading = ob.classify_numeric_occurrence(text, (start, start + 3))
    assert reading == ob.ObligationReading(True, "unit:currency")


def test_unmapped_span_is_an_obligation():
    assert ob.classify_numeric_occurrence("abc", None).obligation
    assert ob.classify_numeric_occurrence("abc", (2, 9)).obligation


@pytest.mark.parametrize(
    ("text", "number"),
    [
        ("See Example 1 below.", "1"),
        ("Step 4 Determine the household size.", "4"),
        ("1. The household reports the change.", "1"),
        ("Level 2 Domiciliary Care is listed.", "2"),
    ],
)
def test_layout_numbers_have_no_signal(text, number):
    assert _read(text, number) == ob.ObligationReading(False, "none")


def test_coordinated_locators_inherit_no_signal():
    text = "See Charts 1 and 2 for the list."
    assert not _read(text, "1").obligation
    assert not _read(text, "2").obligation


# -- the shadow never changes a refusal ----------------------------------------


def _analysis(source: str, scalars: tuple[float, ...] = ()):
    candidate = yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "module": {},
            "rules": [
                {"name": f"supplied_{index}", "versions": [{"formula": value}]}
                for index, value in enumerate(scalars)
            ],
        }
    )
    return sc.analyze_complete_source_unit(
        candidate,
        source,
        corpus_citation_path=REG,
        test_cases=None,
        extract_numeric_occurrences=functools.partial(
            extract_typed_numeric_inventory_occurrences_from_text, profile="legacy"
        ),
        extract_numeric_grounding_occurrences=functools.partial(
            extract_typed_numeric_occurrences_from_text, profile="legacy"
        ),
        extract_named_scalars=extract_named_scalar_occurrences,
        numeric_value_is_grounded=numeric_value_is_grounded,
    )


SOURCES = (
    "The household pays $25 each month. See Chart 7 for the table.",
    "If the person turns 21 (or 25 under the next rule), benefits stop.",
    "Household size Maximum allotment\n1 291\n2 535\n3 766\n",
    "See Example 3 below. The fee is $40.",
)


@pytest.mark.parametrize("source", SOURCES)
def test_shadow_never_changes_an_issue(source, monkeypatch):
    with_shadow = _analysis(source)
    assert with_shadow.numeric_recall_obligation_shadow is not None

    def _raising(*args, **kwargs):
        raise AssertionError("shadow must not be needed")

    monkeypatch.setattr(sc, "numeric_recall_obligation_shadow", lambda *a, **k: None)
    without = _analysis(source)
    assert without.numeric_recall_obligation_shadow is None
    assert without.issues == with_shadow.issues
    assert (
        without.missing_source_numeric_occurrence_count,
        without.covered_source_numeric_occurrence_count,
        without.source_numeric_occurrence_count,
        without.numeric_recall_discharges,
    ) == (
        with_shadow.missing_source_numeric_occurrence_count,
        with_shadow.covered_source_numeric_occurrence_count,
        with_shadow.source_numeric_occurrence_count,
        with_shadow.numeric_recall_discharges,
    )
    # A classifier that fails is recorded as an obligation, never raised.
    monkeypatch.setattr(
        sc, "numeric_recall_obligation_shadow", ob.numeric_recall_obligation_shadow
    )
    monkeypatch.setattr(ob, "classify_numeric_occurrence", _raising)
    failing = _analysis(source)
    assert failing.issues == with_shadow.issues
    shadow = failing.numeric_recall_obligation_shadow
    assert shadow["non_obligation_count"] == 0
    assert not shadow["would_lift_values"]


def test_shadow_reports_signals_and_lifts():
    source = "The household pays $25 each month. See Chart 7 for the table."
    analysis = _analysis(source)
    refused = {
        float(issue.expected.removeprefix("named scalar for "))
        for issue in analysis.issues
        if getattr(issue, "check", None) == VALUE_UNNAMED
    }
    shadow = analysis.numeric_recall_obligation_shadow
    assert shadow["schema"] == ob.SHADOW_SCHEMA
    by_value = {item["value"]: item for item in shadow["demanded"]}
    assert by_value[25.0]["obligation"] and by_value[25.0]["signal"] == "unit:currency"
    assert set(shadow["refused_values"]) == refused
    assert 25.0 in refused and 25.0 not in shadow["would_lift_values"]
    # The label number has no positive signal: the shadow would lift it.
    assert 7.0 in refused and shadow["would_lift_values"] == [7.0]
    assert shadow["would_lift_refusal"] is False
    assert shadow["demanded_count"] == (
        shadow["obligation_count"] + shadow["non_obligation_count"]
    )


def test_shadow_would_lift_a_refusal_with_no_signal():
    shadow = ob.numeric_recall_obligation_shadow(
        "See Chart 7 for the table.",
        demanded=[(_Occ(7.0), (10, 11))],
        missing=[(_Occ(7.0), (10, 11))],
        corpus_citation_path=REG,
    )
    assert shadow["refused_values"] == [7.0]
    assert shadow["would_lift_values"] == [7.0]
    assert shadow["would_lift_refusal"] is True


def test_shadow_keeps_a_value_with_one_obligated_occurrence():
    text = "Pay 7 dollars. See Chart 7 for the table."
    spans = [(m.start(), m.end()) for m in re.finditer("7", text)]
    shadow = ob.numeric_recall_obligation_shadow(
        text,
        demanded=[(_Occ(7.0), span) for span in spans],
        missing=[(_Occ(7.0), span) for span in spans],
        corpus_citation_path=REG,
    )
    assert shadow["would_lift_values"] == []
    assert shadow["would_lift_refusal"] is False


class _Occ:
    def __init__(self, value: float):
        self.value = value


def test_ci_result_records_the_shadow():
    from axiom_encode.harness.validator_pipeline import ValidatorPipeline

    shadow = {"schema": ob.SHADOW_SCHEMA, "demanded_count": 0}

    class _Analysis:
        issues = ("kept",)
        source_numeric_occurrence_count = 1
        covered_source_numeric_occurrence_count = 1
        missing_source_numeric_occurrence_count = 0
        numeric_recall_discharges = ()
        numeric_recall_obligation_shadow = shadow

    pipeline = ValidatorPipeline.__new__(ValidatorPipeline)
    pipeline._complete_source_unit_analysis = lambda *a, **k: _Analysis()
    assert ValidatorPipeline._complete_source_unit_issues.__wrapped__(
        pipeline, "", validation_source_texts=None, test_cases=None
    ) == ["kept"]
    assert pipeline._complete_source_unit_obligation_shadow == shadow
