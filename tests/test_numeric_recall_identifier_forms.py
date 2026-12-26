"""Numbers that only name something leave numeric recall; a value beside them stays.

Section numbers, the numbers of an act or a form, and the year of a date are no
rule. ``PAGES`` holds pieces of public State pages; every other text is synthetic.
Both numeric gates read every case, and every look-alike puts a real value beside
the form, in the same shape.
"""

from __future__ import annotations

import functools

import pytest
import yaml

from axiom_encode.harness import numeric_recall_closed_forms as closed_forms
from axiom_encode.harness import numeric_recall_identifier_forms as forms
from axiom_encode.harness import numeric_recall_structural_labels as labels
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.validator_pipeline import (
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)

RULE = "us-zz/regulation/agency/chapter-9/block-4"
PLAN = "us-zz/policy/cms/state-plan/approval-document/page-14"
CT = "us-ct/guidance/dss/parents/block-1"
IL = "us-il/statute/305/5/1"
NC = "us-nc/manual/dhhs/fns/fns-360-benefit-levels--edition-2026-10/page-1"
OWN = "us-zz/manual/agency/snap/106-time-limits--edition-2026-08/page-1"
RUN = "us-zz/manual/agency/snap/600-standards--edition-2026-10/page-1"
WHOLE = "us-zz/manual/agency/fam/707-05-card-penalties/block-1"
CHECK = "complete-source-unit:numeric-recall/value-unnamed"
INVENTORY = functools.partial(
    extract_typed_numeric_inventory_occurrences_from_text, profile="legacy"
)


def _module(*values: float) -> str:
    rules = [
        {
            "name": f"value_{index}",
            "kind": "parameter",
            "versions": [{"effective_from": "2026-10-01", "formula": value}],
        }
        for index, value in enumerate(values)
    ]
    return yaml.safe_dump({"format": "rulespec/v1", "module": {}, "rules": rules})


def _typed(source: str, citation: str, *named: float) -> set[float]:
    """The values that the complete-source check asks of a module."""

    analysis = sc.analyze_complete_source_unit(
        _module(*named),
        source,
        corpus_citation_path=citation,
        test_cases=None,
        extract_numeric_occurrences=INVENTORY,
        extract_numeric_grounding_occurrences=functools.partial(
            extract_typed_numeric_occurrences_from_text, profile="legacy"
        ),
        extract_named_scalars=extract_named_scalar_occurrences,
        numeric_value_is_grounded=numeric_value_is_grounded,
    )
    return {
        float(issue.expected.removeprefix("named scalar for "))
        for issue in analysis.issues
        if getattr(issue, "check", None) == CHECK
    }


def _counted(source: str, citation: str) -> set[float]:
    """The values of the occurrences that the encode eval counts."""

    return {
        occurrence.value
        for occurrence in sc.complete_source_numeric_recall_occurrences(
            source,
            corpus_citation_path=citation,
            extract_numeric_occurrences=INVENTORY,
        )
    }


def _demanded(source: str, citation: str) -> set[float]:
    """The values that at least one of the two numeric gates demands."""

    return _typed(source, citation) | _counted(source, citation)


@pytest.fixture
def without_forms(monkeypatch):
    """Both gates with the forms of this module switched off."""

    def read(source: str, citation: str) -> tuple[set[float], set[float]]:
        with monkeypatch.context() as patch:
            patch.setattr(
                closed_forms, "identifier_form_spans", lambda *_args, **_kw: ()
            )
            return _typed(source, citation), _counted(source, citation)

    return read


def _assert_kept(without_forms, source: str, citation: str, kept: set[float]) -> None:
    """Each gate that demands `kept` with the forms off demands it with them on."""

    typed, counted = without_forms(source, citation)
    assert kept <= counted
    assert kept <= _counted(source, citation)
    assert kept & typed <= _typed(source, citation)


def _rules(source: str, citation: str) -> set[str]:
    return {
        item.rule
        for item in labels.structural_label_discharges(
            source, corpus_citation_path=citation
        )
    } & set(forms.IDENTIFIER_FORM_RULES)


def test_every_rule_is_registered():
    assert set(forms.IDENTIFIER_FORM_RULES) <= set(labels.STRUCTURAL_LABEL_RULES)


# -- an OMB control number -------------------------------------------------------


@pytest.mark.parametrize(
    "source",
    [
        "CMS-10434 OMB 0938-1188",
        "OMB No. 0938-1188 Expires soon.",
        "OMB Control Number: 0938‐1188",
        "OMB #: 0938-1188",
        "The OMB control number for this project is 0938-1188 (no fee).",
        "(Approved by the Office of Management and Budget under control number "
        "0584-0064)",
    ],
)
def test_an_omb_control_number_is_no_value(source):
    assert _demanded(source, PLAN) == set()
    assert _rules(source, PLAN) == {forms.RULE_OMB_NUMBER}


@pytest.mark.parametrize(
    ("source", "kept"),
    [
        # The same digits in the same sentence, as an amount.
        ("OMB 0938-1188 allows $1,188 each month.", {1188.0}),
        ("OMB No. 0938-1188 within 30 days", {30.0}),
        # Behind one number, a range in the same shape.
        ("OMB No. 0938-1188 and 1500-2000 a month", {1500.0, 2000.0}),
        ("OMB No. 0938-1188 or 1500-2000 a month", {1500.0, 2000.0}),
        # The range itself behind the name of the office.
        # (`OMB 1500` alone is a reference on main, `2000` is not.)
        ("OMB 1500-2000 dollars", {2000.0}),
        ("OMB 1500-2000 in fees", {2000.0}),
        ("The limit of OMB is 1500-2000.", {1500.0, 2000.0}),
        ("OMB counts 1500-2000 forms", {1500.0, 2000.0}),
        ("OMB form fee $1500-2000", {1500.0, 2000.0}),
        # Without the label the digits prove nothing.
        ("The fee is 1500-2000.", {1500.0, 2000.0}),
        ("OMB No. 0938-118", {938.0, 118.0}),
        ("The code is 0938-1188.", {938.0, 1188.0}),
        ("OMB form 7 costs 215 dollars", {215.0}),
        # Only the first number of a list goes: what follows can be a range.
        ("OMB control numbers 0584-0064 and 0584-0083 apply.", {584.0, 83.0}),
    ],
)
def test_a_value_beside_an_omb_number_stays(without_forms, source, kept):
    _assert_kept(without_forms, source, PLAN, kept)


# -- a Public Act ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("citation", "source"),
    [
        (CT, "A new state law (Public Act 24-81) raises the limit."),
        (CT, "Section 2 of public act 17-2 of the June special session"),
        (CT, "Public Act No. 05-280 applies."),
        (CT, "Under P.A. 24-81, the limit falls."),
        (IL, "the effective date of Public Act 99-170."),
        (IL, "amended by Public Act 103-592;"),
    ],
)
def test_the_number_of_a_public_act_is_no_value(citation, source):
    assert _demanded(source, citation) == set()
    assert _rules(source, citation) == {forms.RULE_PUBLIC_ACT}


@pytest.mark.parametrize(
    ("citation", "source", "kept"),
    [
        (CT, "Public Act 24-81 pays $24 at age 81.", {24.0, 81.0}),
        (CT, "Public Act 24-81 and 18-64 as the ages", {18.0, 64.0}),
        (CT, "Under the public act 18-64 year olds pay.", {18.0, 64.0}),
        (CT, "Under the Public Act 18-64 adults pay.", {18.0, 64.0}),
        (CT, "Under the act 18-64 pay.", {18.0, 64.0}),
        (CT, "P.A. 18-64 members pay.", {18.0, 64.0}),
        # Only the first number of a list goes.
        (CT, "Public Acts 23-204 and 24-81 apply.", {24.0, 81.0}),
        # Another State does not number its acts so.
        (RULE, "Public Act 24-81 applies.", {24.0, 81.0}),
    ],
)
def test_a_value_beside_a_public_act_stays(without_forms, citation, source, kept):
    _assert_kept(without_forms, source, citation, kept)


# -- the year of a date before an amount ------------------------------------------


@pytest.mark.parametrize(
    ("source", "kept"),
    [
        ("Effective October 1, 2026 $616", {616.0}),
        ("Effective October 1, 2026 $217 $229", {217.0, 229.0}),
        ("Effective Oct. 1, 2026\n$ 616", {616.0}),
        ("Effective Date: January 1st, 2026 $50.25 per month", {50.25}),
        # The same number as an amount, directly behind the date.
        ("Effective October 1, 2026 $2,026", {2026.0}),
        ("Effective October 1, 2026 $616 or 2026 meals", {616.0, 2026.0}),
        ("HCUA\nEffective October 1, 2026 $616\nB. Allowance", {616.0}),
        (
            "Household Size 1-3 4 5 6+\nEffective October 1, 2026 $217 $229 $268 $308",
            {1.0, 3.0, 4.0, 5.0, 6.0, 217.0, 229.0, 268.0, 308.0},
        ),
    ],
)
def test_the_year_of_a_full_date_is_no_amount(source, kept):
    assert _demanded(source, RULE) == kept
    assert _rules(source, RULE) == {forms.RULE_DATE_YEAR}


@pytest.mark.parametrize(
    "source",
    [
        "Standard 2026 $616",
        "October 2026 $616",
        # Size 1, a limit of 2026 and an allotment: a row of a table.
        "October 1 2026 $616",
        "size 1, 2026 $616",
        "By October 1, 2,026 dollars $616",
        # Without `Effective` the date can be three columns of a table.
        "October 1, 2026 $616",
        "October 1, 2025 – September 30, 2026 $616",
    ],
)
def test_a_number_without_the_whole_date_stays(without_forms, source):
    _assert_kept(without_forms, source, RULE, {2026.0})
    assert _rules(source, RULE) == set()


@pytest.mark.parametrize(
    ("source", "year"),
    [
        # A birth date and a contract date that decide who gets the amount.
        ("Married, one spouse born before January 2, 1960 $16,525", 1960.0),
        ("For contracts signed on or after January 1, 1983 $50 is excluded.", 1983.0),
        ("Contracts signed between May 1, 1982 and January 1, 1983 $50", 1983.0),
        # The same with `effective` beside the condition.
        ("Contracts effective January 1, 1983 $50", 1983.0),
        ("If born before the date: Effective January 2, 1960 $16,525", 1960.0),
        ("Contracts signed on or after, Effective Date: January 1, 1983 $50", 1983.0),
        ("Issued before or after Effective January 1, 1983 $50", 1983.0),
        ("Issued between dates, Effective January 1, 1983 $50", 1983.0),
        # Other words for a limit in time, and a range in a row of a table.
        ("Contracts signed prior to January 1, 1983 $50", 1983.0),
        ("Effective October 1, 2025 through September 30, 2026 $616", 2026.0),
        ("Rates as of January 1, 2026 $616", 2026.0),
        ("Date Irrevocable July 16, 1977 - Aug. 14, 1991 $1,500", 1991.0),
    ],
)
def test_the_year_of_a_date_that_decides_stays(without_forms, source, year):
    _assert_kept(without_forms, source, RULE, {year})
    assert _rules(source, RULE) == set()


# -- a section number that the path proves -----------------------------------------


@pytest.mark.parametrize(
    ("citation", "source"),
    [
        (
            NC,
            "CHANGE #04-2026 OCTOBER 01, 2026 360.01 DEDUCTIONS AND MAXIMUM "
            "ALLOWABLE RESOURCES",
        ),
        (
            OWN,
            "Change #3 - 2026 May 1, 2026\n106.14 WORK REGISTRATION RULES\nThe office "
            "reads 106.15 COUNTING MONTHS WORKED",
        ),
    ],
)
def test_the_own_section_number_before_its_title_is_no_value(citation, source):
    assert not {360.01, 106.14} & _demanded(source, citation)
    assert _rules(source, citation) == {forms.RULE_OWN_SECTION_HEADING}


@pytest.mark.parametrize(
    ("citation", "source", "kept"),
    [
        # The number of the section, as an amount in the same sentence.
        (OWN, "Section 106 Page 1 106.1 Purpose Pay $106.10 each.", 106.1),
        (OWN, "Section 106 Page 1 106.1 Purpose Work 106.1 hours.", 106.1),
        # An amount in the place of the number.
        (OWN, "Section 106 Page 1 $106.10 Purpose", 106.1),
        (OWN, "Section 106 Page 1 106.1 Dollars for one", 106.1),
        (OWN, "Section 106 Page 1 106.1 Conversion Factor", 106.1),
        # On a line of its own the path proves the section, not the subsection.
        (OWN, "The rule ends here. 106.50 Basic Grant", 106.5),
        (OWN, "The rule ends here.\n106.41 Work Registration\nPay it.", 106.41),
        (OWN, "The grant is 106.50 Work Registration", 106.5),
        (NC, "Maximum allowance 360.01 Household Size 1", 360.01),
        (NC, "The rule ends here. 360.01 Household Size 1", 360.01),
        (NC, "The rule ends here. 360.01 Shelter 1 $43", 360.01),
        (NC, "CHANGE #04-2026 OCTOBER 01, 2026 360.01 per month", 360.01),
        (NC, "CHANGE #04-2026 OCTOBER 01, 2026 360.01 dollars", 360.01),
        (NC, "CHANGE #04-2026 OCTOBER 01, 2026 360.01 hours", 360.01),
        (NC, "CHANGE #04-2026 OCTOBER 01, 2026 360.01 percent", 3.6001),
        (NC, "CHANGE #04-2026 OCTOBER 01, 2026 360.01% of", 3.6001),
        # Another section's number, and the header of another page.
        (OWN, "Section 106 Page 1 107.1 Standards and Limits", 107.1),
        (OWN, "Section 106 Page 2 106.1 Standards and Limits", 106.1),
        (NC, "Total 360.01 DEDUCTIONS AND MAXIMUM RESOURCES", 360.01),
        (
            NC,
            "CHANGE #04-2026 OCTOBER 01, 2026 $360.01 DEDUCTIONS AND MAXIMUM",
            360.01,
        ),
        (WHOLE, "707.06 Penalties for the Card", 707.06),
        (WHOLE, "The office pays 707.05 Penalties for the Card", 707.05),
        # Capitals that are no title: an acronym, or running text behind one word.
        (OWN, "Count it. 106.50 FPL applies.", 106.5),
        (OWN, "Count it.\n106.50 TANF", 106.5),
        (OWN, "Count it. 106.50 SNAP TANF cases count.", 106.5),
        (WHOLE, "707.05 SSI", 707.05),
        # A row of a quantity table, also for a title that is a heading elsewhere.
        (OWN, "Benefit amounts, in dollars:\n106.4 Work Registration", 106.4),
        (WHOLE, "Pay one of these:\n707.05 Penalties for the Card", 707.05),
        (
            WHOLE,
            "Benefit amounts, in dollars:\n700.01 Other Fees\n707.05 Penalties",
            707.05,
        ),
        (WHOLE, "Applicable rates, in percent:\n707.05 Penalties", 707.05),
        # The number in the title of this document is an amount.
        (
            "us-zz/manual/agency/faa/na-200-percent-standard/block-1",
            "The rule ends here. 200.5 Work Registration",
            200.5,
        ),
        # The header of a page and the whole number in the path don't prove it: a row
        # of a table can stand there.
        (OWN, "Section 106 Page 1 106.14 Standards and Limits", 106.14),
        (WHOLE, "707.05 Penalties for the Card\n\nThe office", 707.05),
        # Behind the change notice, rows of two sections, and a title in small letters.
        (
            NC,
            "CHANGE #04-2026 OCTOBER 01, 2026 360.01 BASIC GRANT AMOUNT\n420.01 "
            "SUPPLEMENTAL GRANT AMOUNT",
            360.01,
        ),
        (NC, "CHANGE #04-2026 OCTOBER 01, 2026 360.01 Basic Grant", 360.01),
        # A regulation: only a manual has such pages.
        (RULE, "9.1 Purpose and Scope", 9.1),
    ],
)
def test_a_value_in_the_place_of_a_section_number_stays(
    without_forms, citation, source, kept
):
    _assert_kept(without_forms, source, citation, {kept})


# -- a run of numbered headings -----------------------------------------------------


@pytest.mark.parametrize(
    ("citation", "source"),
    [
        (OWN, "The time limit applies (see 106.14 below)."),
        (OWN, "For the exceptions refer to 106.14C for more."),
        (NC, "The conditions referenced in 360.04 Loss of eligibility apply."),
        (NC, "Use the allowance provided at 360.04 (G) instead."),
    ],
)
def test_the_own_section_number_in_a_reference_is_no_value(citation, source):
    assert _demanded(source, citation) == set()
    assert _rules(source, citation) == {forms.RULE_OWN_SECTION_REFERENCE}


@pytest.mark.parametrize(
    ("citation", "source", "kept"),
    [
        (OWN, "See 106.14 and pay 106.14 to each.", 106.14),
        (OWN, "See 106.14 dollars for one.", 106.14),
        (OWN, "See 106.14 3 persons.", 106.14),
        (OWN, "The formula results in 106.14 for one.", 106.14),
        (OWN, "The unit pays in 106.14 parts.", 106.14),
        (OWN, "The sum described in $106.14 is paid.", 106.14),
        (OWN, "The conditions described in 107.14 apply.", 107.14),
        # `provided at` stands before amounts too; a range and a rate go on.
        (NC, "Benefits are provided at 360.04.", 360.04),
        (NC, "The grant is found at 360.04 Dollar Hall.", 360.04),
        (NC, "The sums described in 360.04 to 425.25 count.", 360.04),
        (NC, "The sum described in 360.04 a month counts.", 360.04),
        # One digit behind the point: a decimal is printed so, a section isn't.
        (OWN, "Count it; see 106.5; then stop.", 106.5),
        (OWN, "The conditions described in 106.4 apply.", 106.4),
    ],
)
def test_a_value_behind_other_words_stays(without_forms, citation, source, kept):
    _assert_kept(without_forms, source, citation, {kept})


PAGE = (
    "MANUAL Section 600\n\nPage 1 1.1 Standards for Eligibility A. The table is on "
    "page 3 of this part. 1.2 Formula Calculation A. Round the product up. The "
    "office pays at least $25 1.3 Deduction Standards Household of 4 $229 Shelter "
    "$205.66"
)


def test_a_run_of_headings_is_released_and_its_amounts_stay():
    demanded = _demanded(PAGE, RUN)
    assert not {1.1, 1.2, 1.3} & demanded
    assert {25.0, 229.0, 205.66} <= demanded
    assert _rules(PAGE, RUN) == {forms.RULE_SECTION_RUN}
    # A module that names every amount passes, and one that forgets one doesn't.
    assert _typed(PAGE, RUN, *demanded) == set()
    assert _typed(PAGE, RUN, *(demanded - {205.66})) == {205.66}


@pytest.mark.parametrize(
    ("old", "new", "kept"),
    [
        # The next number of the run as a factor or an amount.
        ("1.3 Deduction Standards", "1.3 percent of it", 1.3 / 100),
        ("1.3 Deduction Standards", "1.3 Conversion Factor", 1.3),
        ("$25 1.3 Deduction Standards", "$1.3 Deduction Standards", 1.3),
        ("$205.66", "$205.66 times 1.3", 1.3),
        ("$205.66", "1.65 Shelter Share", 1.65),
        # The next number of the run at the end of a sentence about a factor.
        ("$25 1.3 Deduction", "$25. Multiply by 1.3 Deduction", 1.3),
        ("$25 1.3 Deduction", "$25 for 4 1.3 Deduction", 1.3),
        # A gap, one member, no header, no sentence between, one title word.
        ("1.2 Formula", "1.4 Formula", 1.4),
        ("1.2 Formula", "Formula", 1.3),
        ("Page 1 1.1", "Pay 1.1", 1.1),
        ("Page 1 1.1", "Page 2 1.1", 1.1),
        ("A. Round the product up. The office pays at least $25", "of $25", 1.3),
        ("1.2 Formula Calculation", "1.2 Standards of Count", 1.2),
    ],
)
def test_a_broken_run_keeps_its_numbers(without_forms, old, new, kept):
    source = PAGE.replace(old, new)
    assert source != PAGE
    _assert_kept(without_forms, source, RUN, {kept})


@pytest.mark.parametrize(
    "source",
    [
        "Section 600\n\nPage 1 1.1 1.2 1.3 are the factors.",
        "Section 600\n\nPage 1 Factor 1.1 Household Size 1.2 Household Size",
        "Section 600\n\nPage 1 1.1 Adult One. 1.2 Adult Two. 1.3 Adult Three.",
        "Section 600\n\nPage 1 1.1 Rural homes pay the whole rent. 1.2 Urban homes pay a "
        "small part.",
    ],
)
def test_a_row_of_rates_is_no_run(without_forms, source):
    _assert_kept(without_forms, source, RUN, {1.1, 1.2})


def test_a_run_under_a_quantity_caption_is_a_table(without_forms):
    rows = "1.1 Shelter\n1.2 Phone\n1.3 Water"
    _assert_kept(
        without_forms, f"Benefit amounts, in dollars:\n{rows}", RUN, {1.1, 1.2, 1.3}
    )


def test_two_headings_behind_the_header_are_a_run():
    source = (
        "Section 600 Page 1 1.1 Standards for All The office reads them aloud each day. "
        "1.2 Formula Calculation The office adds $25."
    )
    assert _demanded(source, RUN) == {25.0}
    # Without the header two of them prove nothing.
    assert {1.1, 1.2} <= _demanded(source.replace(" Page 1", "\n"), RUN)


def test_a_run_of_three_on_its_own_lines_stays(without_forms):
    text = "The office reads them aloud on the first day of the month."
    rows = f"1.1 Shelter {text}\n1.2 Phone {text}\n1.3 Water {text}"
    _assert_kept(without_forms, rows, RUN, {1.1, 1.2, 1.3})


# -- a footnote ---------------------------------------------------------------------

MEMO = "us/guidance/usda/fns/energy-memo/page-1"


@pytest.mark.parametrize(
    ("source", "kept"),
    [
        (
            "It contains an elderly1 or disabled member. The payment was $20. "
            "1 For SNAP purposes, an elderly member is 60 years of age or older.",
            {20.0, 60.0},
        ),
        (
            "It counts every vehicle.1 It pays $50 to a driver.2\n1 See the rule on cars "
            "that the office wrote this spring.\n2 A driver is a member who has a "
            "license and drives the car.",
            {50.0},
        ),
        # The same number as an amount or a count, also inside the note.
        (
            "An elderly1 member lives there. 1 The limit is 1 car for each of the "
            "members.",
            {1.0},
        ),
    ],
)
def test_the_mark_of_a_footnote_is_no_value(source, kept):
    assert _demanded(source, MEMO) == kept
    assert _rules(source, MEMO) == {forms.RULE_MARKED_NOTE}


@pytest.mark.parametrize(
    ("source", "kept"),
    [
        # No mark, another mark, or a mark that comes later.
        ("An elderly member lives there. 1 For SNAP purposes, ask.", {1.0}),
        ("An elderly2 member lives there. 1 For SNAP purposes, ask.", {1.0}),
        ("It ends here. 1 For SNAP purposes, ask an elderly1 member.", {1.0}),
        # The number counts what follows, or stands inside a sentence.
        ("An elderly1 member lives there. 1 Vehicle is excluded.", {1.0}),
        ("An elderly1 member lives there. 1 Member pays $5.", {1.0, 5.0}),
        (
            "An elderly1 member lives there.\n1 For each child in school the unit gets a "
            "meal on every day.",
            {1.0},
        ),
        # Two notes of one number: the page doesn't say which one the mark means.
        ("An elderly1 member lives there.\n1 For SNAP, ask.\n1 For TANF, ask.", {1.0}),
        ("An elderly1 member lives there.\n1 In 5 units pays.", {1.0, 5.0}),
        ("An elderly1 member lives there. The limit is 1 For all.", {1.0}),
        ("An elderly1 member lives there. It pays $1 For all.", {1.0}),
        # Two such numbers: the page doesn't say which one the mark means.
        ("An elderly1 member. 1 For all it holds. 1 For none it holds.", {1.0}),
        (
            "An elderly1 member lives there.\n1 For SNAP the office asks for a card of the "
            "member.\n1 For TANF the office asks for a letter of the member.",
            {1.0},
        ),
        # A mark whose lower numbers are missing.
        (
            "A member18 lives there.\n18 If the member works the unit counts every "
            "dollar of it.",
            {18.0},
        ),
        # Rows of a table: the name of the table is no mark, a short row, and a number
        # without its mark.
        (
            "See Table1 for ages.\n1 If the member is employed and lives in the unit all "
            "year.",
            {1.0},
        ),
        ("See table1 for ages.\n1 If employed.", {1.0}),
        (
            "See table1 for ages.\n1 If the member is employed and lives in the unit all "
            "year.\n2 If the member is unemployed.",
            {1.0, 2.0},
        ),
    ],
)
def test_a_count_in_the_place_of_a_footnote_stays(without_forms, source, kept):
    _assert_kept(without_forms, source, MEMO, kept)
    assert _rules(source, MEMO) == set()


# -- the count of a list ---------------------------------------------------------------

ITEMS = (
    " 1. The unit is not barred; and 2. The unit has income; and 3. The unit is here; "
    "and 4. The unit has a notice."
)
ALL = " to be eligible. The unit must meet all of the following criteria:"


@pytest.mark.parametrize(
    ("source", "kept"),
    [
        ("Units must meet four (4) criteria" + ALL + ITEMS, set()),
        ("Units must meet four (4) criteria" + ALL + ITEMS + " It has 4 cars.", {4.0}),
    ],
)
def test_the_count_of_the_list_behind_it_is_no_value(source, kept):
    assert _demanded(source, NC) == kept
    assert forms.RULE_LIST_COUNT in _rules(source, NC)


@pytest.mark.parametrize(
    ("source", "kept"),
    [
        # A period, a number of people, a limit.
        ("The unit must wait four (4) months" + ALL + ITEMS, 4.0),
        ("The unit must wait ten (10) days.", 10.0),
        ("The unit has four (4) members" + ALL + ITEMS, 4.0),
        ("The unit has four (4) or more criteria" + ALL + ITEMS, 4.0),
        ("The unit must meet at least four (4) criteria" + ALL + ITEMS, 4.0),
        ("The unit must meet any four (4) criteria" + ALL + ITEMS, 4.0),
        ("The unit must meet four (4) of the following criteria:" + ITEMS, 4.0),
        # A period of time in the sentence makes the count a limit.
        ("Each year units must meet four (4) criteria" + ALL + ITEMS, 4.0),
        ("Units must meet four (4) criteria per month" + ALL + ITEMS, 4.0),
        # The list isn't said to be all of them, or is a list of something else.
        ("The unit must meet four (4) criteria:" + ITEMS, 4.0),
        (
            "Four (4) visits are allowed per year. These are the only allowed visits:"
            + ITEMS,
            4.0,
        ),
        (
            "Units must meet four (4) criteria. Choose from the following criteria:"
            + ITEMS,
            4.0,
        ),
        ("The unit must make four (4) contacts" + ALL + ITEMS, 4.0),
        ("The unit must meet four (4) criteria. All of these apply:" + ITEMS, 4.0),
        # No list, or a list with another number of items.
        ("The unit must meet four (4) criteria.", 4.0),
        ("Units must meet five (5) criteria" + ALL + ITEMS, 5.0),
        ("Units must meet four (4) criteria" + ALL + ITEMS + " 5. It pays.", 4.0),
        ("Units must meet four (4) criteria" + ALL + ITEMS.replace("3. ", ""), 4.0),
        # Word and number differ.
        ("Units must meet four (5) criteria" + ALL + ITEMS, 4.0),
        ("Units must meet five (4) criteria" + ALL + ITEMS, 5.0),
    ],
)
def test_a_count_that_is_a_rule_stays(without_forms, source, kept):
    _assert_kept(without_forms, source, NC, {kept})


# -- the time of a digital signature ---------------------------------------------------


@pytest.mark.parametrize(
    "zone", ["-04'00'", "+05'30'", "-04" + chr(0x2019) + "00" + chr(0x2019)]
)
def test_the_time_zone_of_a_signature_is_no_value(zone):
    source = f"Signed by A. Date: 2026.08.21 PERSON 10:39:52 {zone} It pays $217."
    assert _demanded(source.replace("Signed by A.", "It is"), MEMO) > {217.0}
    assert _demanded(source, MEMO) == {217.0}
    assert _rules(source, MEMO) == {forms.RULE_SIGNATURE_ZONE}


@pytest.mark.parametrize(
    ("source", "kept"),
    [
        (
            "Signed by A. Date: 2026.08.21 10:39:52 -04'00' It pays $4 for 4 days.",
            {4.0},
        ),
        # No clock time, or no whole offset behind it.
        ("The board is 14'06' long.", {14.0}),
        ("At 10:39:52 -04 pay 14 dollars.", {14.0}),
        ("At 10:39 the board is 14'06' long.", {14.0}),
    ],
)
def test_a_value_beside_a_time_zone_stays(without_forms, source, kept):
    _assert_kept(without_forms, source, MEMO, kept)


# -- the title of a U.S. Code citation -----------------------------------------------------


CA = (
    "the federal Low-Income Home Energy Assistance Program (LIHEAP) (42 U.S.C. Sec. 8621 "
    "et seq.). A household that received the benefit in the previous 12 months is entitled "
    "to use the full standard utility allowance."
)


def test_the_california_page_loses_the_title_of_its_citation():
    assert _demanded(CA, "us-ca/statute/wic/18901.2") == {12.0}


def test_the_title_before_sec_is_no_value():
    source = "the program (42 U.S.C. Sec. 8621 et seq.) pays for 42 days"
    assert closed_forms.RULE_US_CODE_TITLE in {
        item.rule
        for item in labels.structural_label_discharges(
            source, corpus_citation_path=RULE
        )
    }
    assert [
        source[item.start - 10 : item.start]
        for item in sc.complete_source_numeric_recall_occurrences(
            source, corpus_citation_path=RULE, extract_numeric_occurrences=INVENTORY
        )
    ] == [" pays for "]
    assert 42.0 in _demanded("It pays $42 U.S.C. Sec. 8621", RULE)


@pytest.mark.parametrize(
    "before", ["under ", "pursuant to\n", "the Act, ", "[", "Title "]
)
def test_a_word_or_a_mark_before_the_title_proves_the_citation(before):
    assert _demanded(f"It is paid {before}42 U.S.C. sec. 8621.", RULE) == set()


@pytest.mark.parametrize("gap", ["\n", " "])
def test_a_value_beside_a_column_of_laws_stays(gap):
    source = f"Delay in days Authority{gap}42 U.S.C. Sec. 8621"
    assert _demanded(source, RULE) == {42.0}


# -- made-up texts of an outside review, in which each number is a value ------------------

FNS_360 = "us-nc/manual/dhhs/fns/fns-360-benefit-levels/page-1"


@pytest.mark.parametrize(
    ("citation", "source", "kept"),
    [
        (
            FNS_360,
            "Section 360 Page 1\n360.01 Basic Grant\n420.01 Supplemental Grant",
            [360.01, 420.01],
        ),
        (FNS_360, "Benefits are provided at 360.01 a month.", [360.01]),
        (FNS_360, "The grant is provided at 360.01 to 425.25.", [360.01, 425.25]),
        (
            RUN,
            "Multiply the grant by the number shown.\n1.1 Rural.\n1.2 Urban.\n1.3 Remote.",
            [1.1, 1.2, 1.3],
        ),
        (
            CT,
            "Under Public Acts 24-81 and 24-82, 30-60 minutes of care are covered.",
            [30.0, 60.0],
        ),
        (
            MEMO,
            "OMB control numbers 0938-1188 and 0584-0064; 1500-2000 applications weekly.",
            [1500.0, 2000.0],
        ),
        (
            MEMO,
            "See Table18.\nMinimum age\n18 If employed.\n21 If unemployed.",
            [18.0, 21.0],
        ),
        (
            MEMO,
            "Allow four (4) visits per year. Choose from the following visits: "
            "1. Dental. 2. Vision. 3. Medical. 4. Therapy.",
            [4.0],
        ),
        (
            MEMO,
            "Month and size, income cap, benefit\nOctober 1, 2026 $616",
            [616.0, 2026.0],
        ),
        (MEMO, "Apply a correction of 10:39:52 -04'30' minutes.", [4.0, 30.0]),
        (MEMO, "Delay in days Authority\n42 U.S.C. Sec. 8621", [42.0]),
    ],
)
def test_the_values_of_the_outside_review_stay(without_forms, citation, source, kept):
    typed, counted = without_forms(source, citation)
    assert set(kept) <= counted
    assert _counted(source, citation) >= set(kept)
    assert _typed(source, citation) >= set(kept) & typed
    if "Public Acts" not in source and "OMB" not in source:
        assert _typed(source, citation) == typed


def test_a_released_heading_does_not_take_an_equal_amount_with_it():
    source = (
        "CHANGE #04-2026 OCTOBER 01, 2026 360.01 DEDUCTIONS AND MAXIMUM ALLOWABLE "
        "RESOURCES\nBenefits are provided at 360.01 a month."
    )
    view = sc.complete_source_numeric_recall_occurrences(
        source, corpus_citation_path=FNS_360, extract_numeric_occurrences=INVENTORY
    )
    assert [item.start for item in view if item.value == 360.01] == [
        source.rindex("360.01")
    ]
    assert 360.01 in _typed(source, FNS_360)


# -- pieces of public State pages ---------------------------------------------------------

T1 = (
    "FOOD AND NUTRITION SERVICES CERTIFICATION INCOME AND RESOURCES FNS 360 "
    "DETERMINING BENEFIT LEVELS\n\n1 Section 360 Change #04-2026 October 01, 2026 FNS "
    "360 Determining Benefit Levels CHANGE #04-2026 OCTOBER 01, 2026 360.01 DEDUCTIONS "
    "AND MAXIMUM ALLOWABLE RESOURCES A. Standard Allowance for Utilities 1. Heating and "
    "Cooling Standard Utility Allowance (SUA) 2. Non-Heating/Non-Cooling Basic Utility "
    "Allowance (BUA) 3. Telephone Utility Allowance (TUA)\n\nThe amount is automatically "
    "calculated by NC FAST. Effective October 1, 2026: Household Size Standard Deduction "
    "1 $217 2 $217 3 $217 4 $229 5 $268 6+ $308 Current SUA, BUA, and TUA Amounts Food and "
    "Nutrition Services Unit Size SUA BUA TUA 1 $659 $406 $43 5 or more $944 $584 $43"
)
T2 = (
    "FNS 220 CATEGORICAL ELIGIBILITY\n\n2 Section 220 Change #02-2024 October 01, 2024 "
    "Once determined expanded (200%) categorically eligible at application disposition, "
    "the FNS unit retains the determination unless one of the conditions referenced in "
    "220.04 Loss of Categorical eligibility. Non-citizens are not automatically "
    "categorically eligible. 220.03\n\nINELIGIBLE FOR CATEGORICAL ELIGIBILITY STATUS"
)
T3 = (
    "DEPARTMENT OF HUMAN SERVICES FAMILY INVESTMENT ADMINISTRATION Supplemental Nutrition "
    "Assistance Program (SNAP) Manual STANDARDS FOR INCOME AND DEDUCTIONS Section 600\n\n"
    "Page 1 1.1 Standards for Eligibility and Maximum Allotments A. The standards for the "
    "following appear in Section 600, page 3. 1. Column A - Maximum Gross Monthly Income "
    "Standards (130% of poverty). 2. Column B - Maximum Net Monthly Income Standards (100% "
    "of poverty). B. Standards 1, 2, and 3 are used to determine household eligibility and "
    "not for computing allotments. 1.2 Formula Calculation A. Multiply the household's net "
    "monthly income by 30%. B. Round the product up to the next whole dollar if any cents "
    "result. NOTE: In an initial month, if the allotment is less than $10, no benefit is "
    "issued. Except in an initial month, all eligible one- and two-person households must "
    "be issued the minimum allotment of $25 1.3 Deduction Standards Standard Deductions "
    "Household size up to and including 3 people $217 Household of 4 $229 Maximum Excess "
    "Shelter Deduction $769* Homeless Household Shelter Allowance $205.66 Standard Utility "
    "Allowance (SUA) $592 Telephone Standard $42 REVISED AUGUST 2026 1"
)
T2_LIST = (
    "E. Expanded (200%) Categorical Eligibility: FNS units must meet four (4) criteria "
    "to be considered expanded categorically eligible. The FNS unit must meet all of the "
    "following criteria: 1. The FNS unit does not meet the criteria for A, B, C or D "
    "above; and 2. The income of the household is at or below the 200% maximum allowable "
    "gross income limit; and 3. The FNS unit is not ineligible per FNS 220.03; and 4. The "
    "FNS unit has been notified of TANF funded services. The notification for TANF funded "
    "services is included on all state approved applications."
)
USDA = (
    "Section 10103 of the OBBB amends how State agencies treat receipt of a payment, "
    "depending on whether the household contains an elderly1 or disabled member. Prior to "
    "the OBBB, State agencies were required to make the HCSUA available to any household "
    "that received a payment in the current month or in the immediately preceding 12 "
    "months, that was greater than $20 annually under LIHEAA. This provision made no other "
    "changes related to how they are treated. 1 For SNAP purposes, an elderly member means "
    "a member of a household who is 60 years of age or older. Guidance documents lack the "
    "force and effect of law, unless expressly authorized by statute."
)
COLA = (
    "The standard deduction for household sizes 1 through 3 is $217. The homeless shelter "
    "deduction is $205.66. The resource limit is $3,000 and it is $4,750 for households "
    "where at least one person is age 60 or older. Sincerely, SAMPLE NAME Digitally signed "
    "by SAMPLE Date: 2026.08.21 NAME 10:39:52 -04'00' for the Associate Administrator"
)
T4 = (
    "Women who are pregnant or post-partum, with household income at or below a standard "
    "established by the state. CMS-10434 OMB 0938-1188 Package Header Package ID "
    "IA2025MS0002O The state uses the following income standard for this group: FPL 215.00%"
)
T5 = (
    "A new state law (Public Act 24-81) has lowered the income limit for parents and "
    "caretaker relatives to qualify for HUSKY A health coverage from 160% to 138% of the "
    "federal poverty level (FPL). This change starts October 1, 2024."
)
NC_220 = "us-nc/manual/dhhs/fns/fns-220-categorical-eligibility/page-2"
MD_600 = "us-md/manual/dhs/snap/600-standards--edition-2026-10/page-1"
IA = "us-ia/policy/cms/medicaid-state-plan/spa/ia-25-0019/approval-document/page-14"
CO = "us-co/regulation/10-ccr-2506-1/4.407.31"

PAGES = [
    pytest.param(NC, T1, {360.01}, {217.0, 308.0, 659.0, 584.0}, id="nc-360"),
    pytest.param(NC_220, T2, {220.04}, {2.0}, id="nc-220"),
    pytest.param(NC_220, T2_LIST, {4.0}, {2.0}, id="nc-220-list"),
    pytest.param(MEMO, USDA, {1.0}, {12.0, 20.0, 60.0}, id="usda-energy-aid"),
    pytest.param(
        "us/guidance/usda/fns/snap-fy2027-cola/page-2",
        COLA,
        {4.0},
        {1.0, 3.0, 60.0, 205.66, 217.0, 3000.0, 4750.0},
        id="usda-amounts",
    ),
    pytest.param(
        "us-ma/regulation/106-cmr/364/400",
        "Shelter costs in excess of 50 percent count. The household may claim the "
        "deduction provided at 364.400 (G) or the Standard Utility Allowance provided at "
        "364.400 (G)(2), and expenses above $35 a month for a household size of six.",
        {364.4},
        {0.5, 6.0, 35.0},
        id="ma-364",
    ),
    # The PDF prints the fi of `Definition` as one letter.
    pytest.param(
        "us-md/manual/dhs/snap/115-categorical-eligibility--edition-2026-12/page-1",
        "CATEGORICAL ELIGIBILITY Section 115 Page 1 1.1 De" + chr(0xFB01) + "nition "
        "Categorical eligibility means that the household has income below 200 percent of "
        "the level. 1.2 Categorically Eligible Individuals and Households It pays less "
        "than $10.",
        {1.1, 1.2},
        {2.0, 10.0},
        id="md-115",
    ),
    # The 1.3 of `130% of poverty` stays, so 1.3 is no released value here.
    pytest.param(
        MD_600, T3, {1.1, 1.2}, {0.3, 1.3, 10.0, 25.0, 205.66, 592.0}, id="md-600"
    ),
    pytest.param(IA, T4, {1188.0}, {2.15}, id="ia-pregnant"),
    pytest.param(CT, T5, {24.0, 81.0}, {1.6, 1.38}, id="ct-parents"),
    pytest.param(
        CO,
        "HCUA Standard\nEffective October 1, 2026 $616\nB. Basic Utility Allowance",
        {2026.0},
        {616.0},
        id="co-utility",
    ),
]


@pytest.mark.parametrize(("citation", "source", "released", "kept"), PAGES)
def test_a_public_page_loses_the_names_and_nothing_else(
    without_forms, citation, source, released, kept
):
    typed, counted = without_forms(source, citation)
    assert released <= counted
    assert _counted(source, citation) == counted - released
    assert _typed(source, citation) == typed - released
    assert kept <= typed - released


def test_the_section_number_goes_and_the_equal_rate_stays():
    """In the Maryland page 1.3 is a section number and `130%`."""

    kept = [
        T3[item.start : item.end]
        for item in sc.complete_source_numeric_recall_occurrences(
            T3, corpus_citation_path=MD_600, extract_numeric_occurrences=INVENTORY
        )
        if item.value == 1.3
    ]
    assert kept == ["130"]
    assert 1.3 in _typed(T3, MD_600)


# -- the scope and the records ---------------------------------------------------------


def test_no_form_is_read_outside_the_us():
    source = "OMB 0938-1188. Public Act 24-81. October 1, 2026 $616"
    assert _rules(source, "ca/policy/agency/page-1") == set()


def test_each_release_is_recorded_with_its_rule_and_place():
    records: list[dict] = []
    source = "OMB 0938-1188 Effective October 1, 2026 $616"
    sc.complete_source_numeric_recall_occurrences(
        source,
        corpus_citation_path=PLAN,
        extract_numeric_occurrences=INVENTORY,
        discharge_records=records,
    )
    found = {
        item["rule"]: source[slice(*item["span"])]
        for item in records
        if item["rule"] in forms.IDENTIFIER_FORM_RULES
    }
    assert found == {
        forms.RULE_OMB_NUMBER: "0938-1188",
        forms.RULE_DATE_YEAR: "2026",
    }
