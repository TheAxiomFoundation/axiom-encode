"""Form codes, clock-time ranges and worksheet references in numeric recall.

Typed numeric recall demanded a named scalar for numbers that a structure
proves are not rule values: the code on a `FORM NUMBER` line, a form revision
stamp (`032-03-0388-05-eng (7/13)`), the two times of an office-hours range,
the line numbers of a worksheet row (`3. Difference (1 minus 2)`), the house
number of a street address whose city line follows on the next line, and the
item number after `and` in a manual part reference (`Part XII.A.5 and 9`).

Each shape releases a number only when its whole structure is present. A
known-bad fixture for each rule keeps its demand. All source text is
synthetic.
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

MANUAL = "us-zz/manual/agency/food/full-manual/page-12"
REGULATION = "us/regulation/7/273/2"
NON_US = "uk/manual/agency/food-manual/page-12"
PREFIX = "[complete-source-unit:numeric-recall] Authoritative corpus numeric value "


def _demanded(source: str, citation: str = MANUAL) -> set[float]:
    """The values typed numeric recall demands of a module without scalars."""

    candidate = yaml.safe_dump({"format": "rulespec/v1", "module": {}, "rules": []})
    issues = sc.analyze_complete_source_unit(
        candidate,
        source,
        corpus_citation_path=citation,
        test_cases=[],
        extract_numeric_occurrences=functools.partial(
            extract_typed_numeric_inventory_occurrences_from_text, profile="legacy"
        ),
        extract_numeric_grounding_occurrences=functools.partial(
            extract_typed_numeric_occurrences_from_text, profile="legacy"
        ),
        extract_named_scalars=extract_named_scalar_occurrences,
        numeric_value_is_grounded=numeric_value_is_grounded,
    ).issues
    demanded: set[float] = set()
    for issue in issues:
        if issue.startswith(PREFIX):
            demanded.add(float(issue[len(PREFIX) :].split(" ", 1)[0]))
        marker = "without a named scalar"
        if marker in issue:
            for value in issue.split("offsets in source.txt.")[-1].split(" at ")[:-1]:
                for item in value.split(";")[-1].split(","):
                    try:
                        demanded.add(float(item.strip().strip("`").split()[-1]))
                    except (ValueError, IndexError):
                        pass
    return demanded


def _recall_text(source: str, citation: str = MANUAL) -> str:
    return sc.authoritative_numeric_recall_text(source, corpus_citation_path=citation)


def _digits_left(source: str, needle: str, citation: str = MANUAL) -> str:
    """The characters of `needle`'s place in the recall text."""

    start = source.index(needle)
    return _recall_text(source, citation)[start : start + len(needle)]


RULE = "Households must report a change of more than $125 within 10 days."


# --- 9. Labeled form number -------------------------------------------------


@pytest.mark.parametrize(
    "line",
    [
        "FORM NUMBER - 032-03-0419",
        "FORM NUMBER – 032-03-729D",
        "FORM NUMBER: 032-03-051",
        "  FORM NUMBER - 032-03-0572  ",
        "FORM NUMBER - 032-03-0572\r",
    ],
)
def test_a_form_number_line_releases_its_code(line):
    source = f"Missed Interview Notice\n\n{line}\n\nPURPOSE OF FORM - Notice.\n{RULE}"
    code = line.split()[-1]
    assert not any(ch.isdigit() for ch in _digits_left(source, code))
    assert {125.0, 10.0} <= _demanded(source)


@pytest.mark.parametrize(
    "line",
    [
        # The code in a sentence, not on its own label line.
        "Send FORM NUMBER - 032-03-0419 to the household.",
        "Send this FORM NUMBER - 032-03-0419",
        # Text after the code on the line.
        "FORM NUMBER - 032-03-0419 and 125 copies",
        # No label.
        "032-03-0419",
        # Not the form-code grammar.
        "FORM NUMBER - 32-03-0419",
        "FORM NUMBER - 032-03-04199",
        "FORM NUMBER - 125",
    ],
)
def test_a_code_without_the_whole_form_number_line_keeps_its_demand(line):
    source = f"Notice\n\n{line}\n\n{RULE}"
    code = next(word for word in line.split() if word[0].isdigit())
    assert _digits_left(source, code) == code


# --- 10. Form revision stamp -------------------------------------------------


@pytest.mark.parametrize(
    "stamp",
    [
        "032-03-0388-05-eng (7/13)",
        "032-02-0089-08-eng (1/12)",
        "032-03-0174-09-eng (09.2024)",
        "032-03-0819-14-eng (12/2023)",
        "032-03-729D-01-eng (09/2024)",
        "032-03-0388-05-spa (7/13)",
    ],
)
def test_a_form_revision_stamp_releases_every_digit(stamp):
    source = f"{RULE}\nAn equal opportunity provider.\n\n{stamp}\n"
    assert not any(ch.isdigit() for ch in _digits_left(source, stamp))
    assert {125.0, 10.0} <= _demanded(source)


@pytest.mark.parametrize(
    "stamp",
    [
        # No language tag.
        "032-03-0388-05 (7/13)",
        # No dated parenthesis.
        "032-03-0388-05-eng",
        # A month that is not a month.
        "032-03-0388-05-eng (13/13)",
        # Another tag.
        "032-03-0388-05-xyz (7/13)",
        # Glued to a longer number.
        "1032-03-0388-05-eng (7/13)",
    ],
)
def test_a_code_without_the_whole_stamp_keeps_its_demand(stamp):
    source = f"{RULE}\n\n{stamp}\n"
    code = stamp.split(" ")[0]
    assert _digits_left(source, code) == code


def test_the_stamp_rule_is_us_only():
    stamp = "032-03-0388-05-eng (7/13)"
    source = f"{RULE}\n\n{stamp}\n"
    assert sc._us_form_revision_stamp_spans(source, corpus_citation_path=NON_US) == ()
    assert sc._us_form_revision_stamp_spans(source, corpus_citation_path=REGULATION)


# --- 11. Clock-time range ----------------------------------------------------


@pytest.mark.parametrize(
    "hours",
    [
        "from 8:15 a.m. to 5:00 p.m.",
        "from 8 a.m. until 4:30 p.m.",
        "9:00 AM - 5:00 PM",
        "from 8:30 a.m. through 12 p.m.",
    ],
)
def test_an_office_hours_range_releases_both_times(hours):
    source = f"The Hotline is open Monday through Friday {hours} The numbers are listed.\n{RULE}"
    assert not any(ch.isdigit() for ch in _digits_left(source, hours))
    assert {125.0, 10.0} <= _demanded(source)


@pytest.mark.parametrize(
    "text",
    [
        # One time alone: a deadline can be a rule term.
        "Applications received after 5:00 p.m. are dated the next day.",
        # Times without a.m. or p.m.
        "The office is open from 8:15 to 5:00 each day.",
        # An hour that is not a clock hour.
        "Work from 13:00 p.m. to 15:00 p.m. counts.",
        # Not joined as a range.
        "At 8 a.m. and at 5 p.m. the worker calls.",
        # The first hour runs on from a number range.
        "Rows 10–8 a.m. to 5 p.m. apply.",
        # A sign or currency binds the first time.
        "Add +8 a.m. to 5 p.m. apply.",
        "Cost $ 8 a.m. to 5 p.m. apply.",
        "Item #8 a.m. to 5 p.m. apply.",
    ],
)
def test_a_time_outside_a_clock_range_keeps_its_demand(text):
    source = f"{text}\n{RULE}"
    assert (
        sc._us_form_and_worksheet_shape_spans(source, MANUAL)["clock-time-range"] == []
    )


# --- 12. Worksheet line reference -------------------------------------------

WORKSHEET = (
    "DISASTER WORKSHEET\n\n"
    "1. Full Allotment $___________\n\n"
    "2. Ongoing Allotment (prorated) minus $___________\n\n"
    "3. Difference (1 minus 2)\n\n"
    "$___________\n\n"
    "4. Amount of Food Loss plus $___________\n\n"
    "5. DISASTER ALLOTMENT AMOUNT (3 plus 4) $___________\n"
)


def test_worksheet_line_references_are_released():
    spans = sc._us_form_and_worksheet_shape_spans(WORKSHEET, MANUAL)[
        "worksheet-line-reference"
    ]
    assert [WORKSHEET[start:end] for start, end in spans] == ["1", "2", "3", "4"]
    for reference in ("(1 minus 2)", "(3 plus 4)"):
        assert not any(ch.isdigit() for ch in _digits_left(WORKSHEET + RULE, reference))


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        # A reference to a later line.
        (WORKSHEET.replace("(1 minus 2)", "(1 minus 4)"), "later line"),
        # The same line twice.
        (WORKSHEET.replace("(1 minus 2)", "(1 minus 1)"), "same line"),
        # A gap in the line labels before the row.
        (WORKSHEET.replace("2. Ongoing", "7. Ongoing"), "gap"),
        # Rows that do not open lines (a flattened sentence).
        (
            "Add 1. the full amount and 2. the rest. 3. Difference (1 minus 2) is due.",
            "inline",
        ),
        # Not inside a numbered row.
        ("Subtract (1 minus 2) from the total.", "no row"),
        # A quantity binds the parenthesis: a list of rules, not a worksheet.
        (
            "1. A household of 1 gets $291.\n2. A household of 2 gets $535.\n"
            "3. A household of 3 gets (2 plus 1) months.\n",
            "bound",
        ),
        (
            "1. A household of 1 gets $291.\n2. A household of 2 gets $535.\n"
            "3. A household of 3 gets (2 plus 1)% more.\n",
            "bound",
        ),
        # Labels that do not open their lines.
        (
            "Line 1. Full\nLine 2. Ongoing\nLine 3. Difference (1 minus 2)\n",
            "not at line start",
        ),
    ],
)
def test_a_reference_without_a_proven_worksheet_keeps_its_demand(text, reason):
    spans = sc._us_form_and_worksheet_shape_spans(text, MANUAL)[
        "worksheet-line-reference"
    ]
    released = [text[start:end] for start, end in spans]
    if reason in {"later line", "same line"}:
        # The other reference row of the worksheet is still proven.
        assert released == ["3", "4"]
    else:
        assert released == []


# --- 13. Manual part reference continuation ---------------------------------


@pytest.mark.parametrize(
    ("text", "released"),
    [
        ("Rules are described in Part XII.A.5 and 9. Income counts.", "9"),
        ("Deem income by the procedures in Part XII.C.3 and 5. It applies.", "5"),
        ("See Part IV.B.2 or 4 for the rules.", "4"),
    ],
)
def test_a_part_reference_continuation_is_released(text, released):
    spans = sc._us_form_and_worksheet_shape_spans(text, MANUAL)[
        "part-reference-continuation"
    ]
    assert [text[start:end] for start, end in spans] == [released]


@pytest.mark.parametrize(
    "text",
    [
        # Not greater than the item before.
        "Rules are described in Part XII.A.5 and 3. Income counts.",
        # A quantity after the number.
        "Apply Part XII.A.5 and 9 days later.",
        "Apply Part XII.A.5 and 9% of income.",
        # A decimal.
        "Apply Part XII.A.5 and 9.5 hours.",
        # No part reference.
        "Wait 5 and 9 months.",
        # The number runs on into a word or a list.
        "See Part XII.A.5 and 9b for the rule.",
        "Apply Part XII.A.5 and 9, the household size.",
    ],
)
def test_a_part_reference_continuation_without_its_structure_keeps_its_demand(text):
    assert (
        "part-reference-continuation"
        not in sc._us_form_and_worksheet_shape_spans(text, MANUAL)
        or sc._us_form_and_worksheet_shape_spans(text, MANUAL)[
            "part-reference-continuation"
        ]
        == []
    )


def test_the_part_reference_rule_is_manual_only():
    text = "Rules are described in Part XII.A.5 and 9. Income counts."
    assert "part-reference-continuation" not in sc._us_form_and_worksheet_shape_spans(
        text, REGULATION
    )


# --- Street address with the city on the next line --------------------------


@pytest.mark.parametrize(
    "address",
    [
        "5600 Cox Road\n\nGlen Allen, VA 23060",
        "5600 Cox Road\nGlen Allen, VA 23060",
        "5600 Cox Road, Glen Allen, VA 23060",
        "Please write to us.\n5600 Cox Road\nGlen Allen, VA 23060",
    ],
)
def test_a_street_address_with_its_city_line_is_released(address):
    source = f"Write to:\n\nDepartment of Social Services\n\n{address}\n\n{RULE}"
    assert 5600.0 not in _demanded(source)
    assert {125.0, 10.0} <= _demanded(source)


@pytest.mark.parametrize(
    "address",
    [
        # No city, state and ZIP line.
        "5600 Cox Road\n\nAttention: Hearings",
        # The city line three lines below.
        "5600 Cox Road\n\n\n\nGlen Allen, VA 23060",
        # An amount, not a house number.
        "$5600 Cox Road\nGlen Allen, VA 23060",
        # An amount that ends a line before a letterhead block.
        "The deduction is 5600\nEligibility Center\nRichmond, VA 23219",
        "Maximum deduction 5600\nCustomer Service Center\n\nRichmond, VA 23219",
        "Deduct 5600 Service Center\nRichmond, VA 23219",
        # A currency sign or code, a sign or an amount on the line above.
        "$\n5600 Cox Road\nGlen Allen, VA 23060",
        "USD\n5600 Cox Road\nGlen Allen, VA 23060",
        "Pay −\n5600 Cox Road\nGlen Allen, VA 23060",
        "The limit is $1,\n5600 Cox Road\nGlen Allen, VA 23060",
        "The limit is 1.\n5600 Cox Road\nGlen Allen, VA 23060",
        "Total 1\n5600 Cox Road\nGlen Allen, VA 23060",
        "The limit is $1,500 plus\n5600 Cox Road\nGlen Allen, VA 23060",
        # The street is not on the house number's line.
        "5600\nCox Road\nGlen Allen, VA 23060",
        # The number does not open its line in the source.
        "Page 3 5600 Cox Road\nGlen Allen, VA 23060",
        # The city line is not on one of the next two lines.
        "5600 Cox Road\nSuite 4\nGlen Allen, VA 23060",
    ],
)
def test_a_street_address_without_its_city_line_keeps_its_demand(address):
    source = f"Write to:\n\n{address}\n\n{RULE}"
    assert 5600.0 in _demanded(source)


def test_the_letterhead_address_rule_is_us_only():
    source = f"Write to:\n\n5600 Cox Road\n\nGlen Allen, VA 23060\n\n{RULE}"
    assert 5600.0 in _demanded(source, NON_US)


# --- Values next to these shapes keep their demand ---------------------------


def test_half_time_and_violation_ordinals_keep_their_demand():
    source = (
        "A student enrolled at least half-time in an institution of higher "
        "education is ineligible.\n\n"
        "Child Care Subsidy 3 months, 1st violation 12 months, 2nd violation "
        "permanently, 3rd violation\n\n"
        "FORM NUMBER - 032-03-0724\n"
    )
    demanded = _demanded(source)
    assert {0.5, 1.0, 2.0} <= demanded
    assert 724.0 not in demanded
