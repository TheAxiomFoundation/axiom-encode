"""The report-only positive-obligation reading of numeric recall.

All source text here is synthetic. A number is an obligation unless a layout
proof holds; each value signal names why a number is an obligation, each
layout proof has a shape, and the shadow never changes an analysis.
"""

from __future__ import annotations

import dataclasses
import functools
import re
import time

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
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _read(text: str, number: str, nth: int = 0) -> ob.ObligationReading:
    match = list(re.finditer(re.escape(number), text))[nth]
    return ob.classify_numeric_occurrence(text, (match.start(), match.end()))


def _every_number(text: str) -> list[tuple[str, ob.ObligationReading]]:
    return [
        (m.group(0), ob.classify_numeric_occurrence(text, (m.start(), m.end())))
        for m in NUMBER.finditer(text)
    ]


# -- value signals ---------------------------------------------------------------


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
        ("If the person turns 21, stop.", "21", "operand:after-predicate"),
        ("Rule 4 widgets each.", "4", "ambiguous:untyped-noun-after"),
        ("Rule 4 XYs each.", "4", "ambiguous:untyped-abbreviation-after"),
        ("Rule 12-XY applies.", "12", "ambiguous:hyphen-compound"),
        ("See Chart 7 for the table.", "7", "default:no-layout-proof"),
    ],
)
def test_each_value_signal(text, number, signal):
    assert _read(text, number) == ob.ObligationReading(True, signal)


def test_currency_sign_inside_the_span_is_an_obligation():
    text = "The fee is $25 per visit."
    start = text.index("$")
    reading = ob.classify_numeric_occurrence(text, (start, start + 3))
    assert reading == ob.ObligationReading(True, "unit:currency")


def test_table_cells():
    quantity = "Household size Maximum allotment\n1 291\n2 535\n3 766\n"
    assert _read(quantity, "535") == ob.ObligationReading(True, "table:quantity-header")
    headerless = "1 14\n2 15\n3 16\n"
    assert _read(headerless, "15") == ob.ObligationReading(
        True, "ambiguous:table-without-header"
    )
    unknown = "Item Value\nA 1,580 1,700\nB 2,137 2,300\n"
    assert _read(unknown, "2,137") == ob.ObligationReading(True, "table:value-header")


# -- the strict default: every one of these numbers is an obligation -------------

MUST_BE_OBLIGATIONS = (
    # Tables whose header is not all layout words.
    "Number of persons Income\n1 1,580\n2 2,137",
    "Family size Gross Net\n1 1580 1215\n2 2137 1644",
    "Persons Gross Net\n1 1580 1215\n2 2137 1644",
    "Item Value\nA 1,580 1,700\nB 2,137 2,300",
    "Category Amount\nElderly 535\nDisabled 600",
    "| Item | Value |\n| --- | --- |\n| A | 1,580 |\n| B | 2,137 |",
    # A colon or appositive label before the value.
    "Resources: 2,750 for most households; 4,250 for elderly households.",
    "The standard deduction: 175.",
    "The standard deduction, 175, is allowed.",
    "Utility allowance \u2014 350.",
    # Glued-dash range endpoints.
    "Persons 16-59 must register.",
    "Members aged 18\u201349 are covered.",
    "Children 0-5 are exempt.",
    # Arithmetic and complement verbs.
    "Deduct 50 from income.",
    "Subtract 20 from the total.",
    "Add 10 to the amount.",
    "The member gets 40.",
    "The worker is paid 200.",
    "The household pays 75.",
    "When income reaches 900, stop.",
    "A credit worth 30 applies.",
    # Comparison tails.
    "Persons 60 and higher qualify.",
    "Ages 18 and above.",
    "Income 500 and below.",
    "Members 65 and over.",
    "Earnings 100 and under.",
    "Units 3 and more.",
    "Units 3 and less.",
    # Dates without a year.
    "Effective October 1 the rule applies.",
    "On Oct. 1 the rule applies.",
    # A condition verb or person attribute before a bare number.
    "If the person turns 21 (or 25 under the next rule), stop.",
    "A member who is 70 or older is exempt.",
    "Any person aged 62 is exempt.",
    "A child under age 19 is counted.",
    "The payment is due on the 10th of each month.",
    # A noun or abbreviation the reader cannot type after the number.
    "The worker must earn 4 XYs before the claim.",
    "A worker with only 1 XY. The rest wait.",
    "Each member receives 3 meals daily.",
    "The 12-XY rule applies.",
    # Years of age and cents.
    "A person 18 years of age or older is an adult.",
    "The household pays $20.01 or more.",
    # Labels that no reader structure proves to be layout.
    "See Chart 7 for the table.",
    "See Example 3 below.",
    "Per Sections 100-5 or 100-8 of the code.",
)


@pytest.mark.parametrize("text", MUST_BE_OBLIGATIONS)
def test_must_be_obligation(text):
    readings = _every_number(text)
    assert readings
    assert all(reading.obligation for _, reading in readings), readings


@pytest.mark.parametrize(
    ("text", "number"),
    [
        ("The rule lasts for a five-year period.", "five"),
        ("Count income from month five onward.", "five"),
    ],
)
def test_spelled_numbers_must_be_obligations(text, number):
    assert _read(text, number).obligation


def test_unmapped_span_is_an_obligation():
    assert ob.classify_numeric_occurrence("abc", None).obligation
    assert ob.classify_numeric_occurrence("abc", (2, 9)).obligation


# -- layout proofs ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "number", "signal"),
    [
        ("Step 4 Determine the household size.", "4", "layout:reference"),
        ("See section 5 of the act.", "5", "layout:reference"),
        ("See sections 1 and 2 for the list.", "2", "layout:reference"),
        ("Complete line 12 of the form.", "12", "layout:reference"),
        ("Use Form XY-12 for that.", "12", "layout:reference"),
        ("Page 3 of 9", "3", "layout:reference"),
        ("Section Page\n1 14\n2 15\n3 16\n", "15", "layout:table-header"),
        ("Item No. Page\n1 14\n2 15\n3 16\n", "15", "layout:table-header"),
        ("See sections 1, 2 and 3.", "2", "layout:reference"),
        ("Built under Section 202 or 236 of the Act.", "236", "layout:reference"),
        ("See 42 U.S.C. 1382(a) for the rule.", "1382", "layout:reference"),
    ],
)
def test_each_layout_proof(text, number, signal):
    assert _read(text, number) == ob.ObligationReading(False, signal)


def _rows(label: str, count: int) -> str:
    return "".join(f"{label} {n} 1,{n:03d} 2,{n:03d}\n" for n in range(1, count))


LEAKS = (
    # Page furniture between table rows is never a header.
    ("Maximum allotments\n1 291\n2 535\n\nPage 14\n\n3 766\n4 975", "766"),
    ("Maximum allotments\n1 291\n2 535\n\nPage 14\n\n3 766\n4 975", "975"),
    (
        "Household size Gross Net\n1 1,580 1,215\n2 2,137 1,644\nPage 3\n"
        "Section 4\n3 2,694 2,072\n4 3,250 2,500",
        "2,694",
    ),
    # The row's own label is never the header, also past the window.
    ("Line Single Married\n" + _rows("Line", 40), "1,039"),
    ("Code Fee Maximum\n" + _rows("Code", 40), "2,039"),
    ("Line Page\n" + _rows("Line", 40), "1,039"),
    # A value after an introductory reference and a comma.
    ("Under paragraph (b), 175 is deducted from income.", "175"),
    ("Subject to subsection (c), 3,000 is the limit.", "3,000"),
    ("Notwithstanding section 5, 200 shall be excluded.", "200"),
    ("Under section 5, 2750 applies to most households.", "2750"),
    ("See sections 5, 6, 7.", "7"),
    # The caption directly above the table holds a digit, or is prose.
    (
        "See this section.\nMaximum Monthly Allotments, October 1, 2024 to "
        "September 30, 2025\n1 291\n2 535\n3 766",
        "535",
    ),
    (
        "See this section.\nHousehold size 48 States and DC Alaska\n1 291 368\n2 535 676",
        "676",
    ),
    ("Line\nMaximum allotment for fiscal year 2025\n1 291\n2 535\n3 766", "535"),
    ("Item Page, October 1, 2024\n1 14\n2 15\n3 16", "15"),
    ("of this\nsection.\n1 14\n2 15\n3 16", "15"),
    # An and/or element that the reference does not prove.
    (
        "The number of hours is the number under paragraph (1) or 20, whichever "
        "is greater.",
        "20",
    ),
    ("the period under paragraph (2) or 90, whichever is longer.", "90"),
    ("the lesser of the amount in section 5 or 2,500.", "2,500"),
    ("Use paragraph (b) or 40 for that.", "40"),
    ("See section 5 or 2,500 of them.", "2,500"),
    ("The greater of the amount in section 5 or 60 applies.", "60"),
    # A number after Act/Order that is not a named title's year, and an
    # amount inside the brackets of a reference.
    ("Under Order 2500 the fee applies.", "2500"),
    ("Under section 5(2,000) the fee applies.", "2,000"),
    # A comma list that a clause follows is not a closed reference list.
    ("Under sections 5, 200 and 300 are excluded.", "200"),
    # A header line cut at the window edge is not a header.
    ("Amount " + "Item " * 60 + "\n" + "1 1,580 1,700\n" * 10, "1,700"),
    # A number glued to `(N)` without a code marker.
    ("Shelter cap 597(1)", "597"),
    ("The cap 597(1) applies.", "597"),
    # One cell per paragraph, and a long single-line column.
    ("Maximum allotment\n\n291\n\n535\n\n766\n\n975", "975"),
    ("Household size | Gross | Net\n\n1\n\n1,580\n\n1,215", "1,215"),
    ("Maximum allotment " + " ".join(str(300 + 7 * n) for n in range(60)), "713"),
)


@pytest.mark.parametrize(("text", "number"), LEAKS)
def test_no_layout_proof_leaks_a_value(text, number):
    assert _read(text, number).obligation, _read(text, number)


def test_all_capitals_designator_is_not_a_layout_proof():
    assert _read("The SUA 350 applies.", "350").obligation


# -- cost --------------------------------------------------------------------------


def test_context_is_a_bounded_window():
    """A number reads the same in a long paragraph and in its own window."""

    filler = "word " * 4000
    text = filler + "The standard deduction: 175." + filler
    start = text.index("175")
    long_reading = ob.classify_numeric_occurrence(text, (start, start + 3))
    assert long_reading == ob.classify_numeric_occurrence(
        "The standard deduction: 175.", (24, 27)
    )


def test_coordination_partner_reads_the_clipped_window_edge():
    """The partner of `13 or 14` sits under a line cut at the window edge."""

    text = "Amount " + "Item " * 60 + "\n12 13\nor 14 shall apply."
    start = text.rindex("14")
    assert ob.classify_numeric_occurrence(text, (start, start + 2)) == (
        ob.ObligationReading(True, "operand:coordinated")
    )


def test_shadow_cost_stays_linear_in_the_numbers():
    sentence = "The household of 3 pays $25 each month and 12 more under rule 7. "
    text = sentence * 2000  # 8,000 numbers, about 130 KB, one paragraph
    spans = [(m.start(), m.end()) for m in NUMBER.finditer(text)]
    occurrences = [(_Occ(float(text[a:b])), (a, b)) for a, b in spans]
    started = time.perf_counter()
    shadow = ob.numeric_recall_obligation_shadow(
        text, demanded=occurrences, missing=occurrences, corpus_citation_path=REG
    )
    assert time.perf_counter() - started < ob.SHADOW_TIME_BUDGET_SECONDS
    assert shadow["demanded_count"] == len(spans) == 8000
    assert not any(item["signal"] == "ambiguous:budget" for item in shadow["demanded"])
    assert len(shadow["demanded"]) == ob.SHADOW_ITEM_LIMIT
    assert shadow["demanded_truncated"] is True


def test_shadow_over_budget_records_obligations(monkeypatch):
    monkeypatch.setattr(ob, "SHADOW_TIME_BUDGET_SECONDS", -1.0)
    shadow = ob.numeric_recall_obligation_shadow(
        "13",
        demanded=[(_Occ(13.0), (0, 2))],
        missing=[(_Occ(13.0), (0, 2))],
        corpus_citation_path=REG,
    )
    assert shadow["demanded"][0]["signal"] == "ambiguous:budget"
    assert shadow["would_lift_values"] == []


# -- the shadow never changes an analysis ---------------------------------------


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


LIFT_SOURCE = "The fee is $40. Housing built under Section 202 or 236 of the Act."
SOURCES = (
    LIFT_SOURCE,
    "The household pays $25 each month. See Chart 7 for the table.",
    "If the person turns 21 (or 25 under the next rule), benefits stop.",
    "Household size Maximum allotment\n1 291\n2 535\n3 766\n",
)


def _without_shadow(analysis):
    return dataclasses.replace(analysis, numeric_recall_obligation_shadow=None)


@pytest.mark.parametrize("source", SOURCES)
def test_shadow_never_changes_the_analysis(source, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(sc, "numeric_recall_obligation_shadow", lambda *a, **k: None)
        without = _analysis(source)
    assert without.numeric_recall_obligation_shadow is None
    with_shadow = _analysis(source)
    assert with_shadow.numeric_recall_obligation_shadow is not None
    assert _without_shadow(with_shadow) == without


@pytest.mark.parametrize("source", SOURCES)
def test_failing_shadow_never_changes_the_analysis(source, monkeypatch):
    baseline = _analysis(source)

    def _simulated_failure(*args, **kwargs):
        raise RuntimeError("simulated shadow failure")

    with monkeypatch.context() as patch:
        patch.setattr(ob, "classify_numeric_occurrence", _simulated_failure)
        failing = _analysis(source)
    assert _without_shadow(failing) == _without_shadow(baseline)
    shadow = failing.numeric_recall_obligation_shadow
    assert shadow["non_obligation_count"] == 0
    assert shadow["would_lift_values"] == []

    with monkeypatch.context() as patch:
        patch.setattr(sc, "numeric_recall_obligation_shadow", _simulated_failure)
        raised = _analysis(source)
    assert raised.numeric_recall_obligation_shadow is None
    assert _without_shadow(raised) == _without_shadow(baseline)


def test_shadow_reports_signals_and_lifts():
    analysis = _analysis(LIFT_SOURCE)
    refused = {
        float(issue.expected.removeprefix("named scalar for "))
        for issue in analysis.issues
        if getattr(issue, "check", None) == VALUE_UNNAMED
    }
    shadow = analysis.numeric_recall_obligation_shadow
    assert shadow["schema"] == ob.SHADOW_SCHEMA
    by_value = {item["value"]: item for item in shadow["demanded"]}
    assert by_value[40.0]["signal"] == "unit:currency"
    assert by_value[236.0]["obligation"] is False
    assert by_value[236.0]["signal"] == "layout:reference"
    assert set(shadow["refused_values"]) == refused == {40.0, 236.0}
    assert shadow["would_lift_values"] == [236.0]
    assert shadow["would_lift_count"] == 1
    assert shadow["refused_count"] == 2
    assert shadow["would_lift_refusal"] is False
    assert shadow["demanded_count"] == (
        shadow["obligation_count"] + shadow["non_obligation_count"]
    )


LAYOUT = "See section 7."
LAYOUT_SPAN = (12, 13)


def test_shadow_would_lift_a_refusal_with_a_layout_proof():
    shadow = ob.numeric_recall_obligation_shadow(
        LAYOUT,
        demanded=[(_Occ(7.0), LAYOUT_SPAN)],
        missing=[(_Occ(7.0), LAYOUT_SPAN)],
        corpus_citation_path=REG,
    )
    assert shadow["refused_values"] == [7.0]
    assert shadow["would_lift_values"] == [7.0]
    assert shadow["would_lift_refusal"] is True


def test_refused_occurrence_is_read_with_its_own_context_flags():
    shadow = ob.numeric_recall_obligation_shadow(
        LAYOUT,
        demanded=[(_Occ(7.0), LAYOUT_SPAN)],
        missing=[(_Occ(7.0, has_rate_context=True), LAYOUT_SPAN)],
        corpus_citation_path=REG,
    )
    assert shadow["demanded"][0]["obligation"] is False
    assert shadow["would_lift_values"] == []


def test_shadow_keeps_a_value_with_one_obligated_occurrence():
    text = "Pay 7 dollars. See section 7."
    spans = [(m.start(), m.end()) for m in re.finditer("7", text)]
    shadow = ob.numeric_recall_obligation_shadow(
        text,
        demanded=[(_Occ(7.0), span) for span in spans],
        missing=[(_Occ(7.0), span) for span in spans],
        corpus_citation_path=REG,
    )
    assert [item["obligation"] for item in shadow["demanded"]] == [True, False]
    assert shadow["would_lift_values"] == []
    assert shadow["would_lift_refusal"] is False


def test_shadow_caps_the_value_lists():
    text = "\n\n".join(f"See section {n}." for n in range(1, ob.SHADOW_ITEM_LIMIT + 11))
    occurrences = [
        (_Occ(float(m.group(0))), (m.start(), m.end())) for m in NUMBER.finditer(text)
    ]
    shadow = ob.numeric_recall_obligation_shadow(
        text, demanded=occurrences, missing=occurrences, corpus_citation_path=REG
    )
    assert shadow["refused_count"] == ob.SHADOW_ITEM_LIMIT + 10
    assert len(shadow["refused_values"]) == ob.SHADOW_ITEM_LIMIT
    assert len(shadow["would_lift_values"]) == ob.SHADOW_ITEM_LIMIT
    assert shadow["values_truncated"] is True


class _Occ:
    def __init__(self, value: float, *, has_rate_context: bool = False):
        self.value = value
        self.has_rate_context = has_rate_context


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


def test_validate_writes_the_shadow_to_ci_details_and_resets_it(tmp_path):
    from axiom_encode.harness.validator_pipeline import (
        ValidationResult,
        ValidatorPipeline,
    )
    from tests.test_rulespec_validation import _write_local_corpus_provision

    repo = tmp_path / "rulespec-us"
    rules_file = repo / "us" / "statutes" / "26" / "1.yaml"
    rules_file.parent.mkdir(parents=True)
    rules_file.write_text("format: rulespec/v1\nrules: []\n")
    pipeline = ValidatorPipeline(
        policy_repo_path=repo / "us",
        axiom_rules_path=tmp_path / "axiom-rules-engine",
        enable_oracles=False,
        local_corpus_release=_write_local_corpus_provision(tmp_path, "us/statute/26/1"),
    )
    shadow = {"schema": ob.SHADOW_SCHEMA, "demanded_count": 1}

    def ci_with_shadow(_path):
        pipeline._complete_source_unit_obligation_shadow = dict(shadow)
        return ValidationResult("ci", True)

    pipeline._run_compile_check = lambda _path: ValidationResult("compile", True)
    pipeline._run_ci = ci_with_shadow
    first = pipeline.validate(rules_file, skip_reviewers=True)
    assert first.results["ci"].details["numeric_recall_obligation_shadow"] == shadow

    # A later validation that records no shadow does not carry the old one.
    pipeline._run_ci = lambda _path: ValidationResult("ci", True)
    second = pipeline.validate(rules_file, skip_reviewers=True)
    assert "numeric_recall_obligation_shadow" not in second.results["ci"].details
