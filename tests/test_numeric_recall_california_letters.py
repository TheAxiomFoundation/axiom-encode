"""Reference numbers of California letters leave numeric recall.

All source text is synthetic. Each form is one whole printed shape. Every
look-alike that states a value keeps its demand.
"""

from __future__ import annotations

import functools
import time

import pytest

from axiom_encode.harness import numeric_recall_california_letters as forms
from axiom_encode.harness import numeric_recall_structural_labels as labels
from axiom_encode.harness import running_header_witness as witness
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.validator_pipeline import (
    extract_typed_numeric_inventory_occurrences_from_text,
)
from tests.test_numeric_recall_structural_labels import _typed, _view

DOCUMENT = "us-ca/guidance/cdss/acl-2030-30-01"
UNIT = f"{DOCUMENT}/block-1"
PAGE = f"{DOCUMENT}/page-9"
INVENTORY = functools.partial(
    extract_typed_numeric_inventory_occurrences_from_text, profile="legacy"
)


def _demanded(source: str, citation: str = UNIT, pages=None) -> list[float]:
    """The demand of the legacy profile; both gates agree in each profile."""

    with witness.document_pages_scope(lambda _citation: pages):
        for profile in ("legacy", "en-US"):
            assert {round(value, 3) for value in _typed(source, citation, profile)} == {
                round(value, 3) for value in _view(source, citation, profile)
            }
        return sorted(
            float(item.value)
            for item in sc.complete_source_numeric_recall_occurrences(
                source,
                corpus_citation_path=citation,
                extract_numeric_occurrences=INVENTORY,
            )
        )


def _released(source: str, citation: str = UNIT, pages=None) -> set[tuple[str, str]]:
    with witness.document_pages_scope(lambda _citation: pages):
        return {
            (item.rule, source[item.span[0] : item.span[1]])
            for item in labels.structural_label_discharges(
                source, corpus_citation_path=citation
            )
            if item.rule in forms.CALIFORNIA_LETTER_RULES
        }


def test_every_rule_is_registered():
    assert set(forms.CALIFORNIA_LETTER_RULES) <= set(labels.STRUCTURAL_LABEL_RULES)


CITED = "Amend Section 63-503.242 to read:\n\n"
FORMS = [
    (forms.RULE_LETTER_NUMBER, "ALL COUNTY LETTER NO. 30-31 TO: ALL COUNTIES"),
    (forms.RULE_LETTER_NUMBER, "ALL COUNTY LETTER (ACL) NO. 30-31; ACL NO. 29- 100."),
    (forms.RULE_LETTER_NUMBER, "All County Letters (ACL) 28-66 and 28-76."),
    (forms.RULE_LETTER_NUMBER, "See ACL NO 29-78, issued in May, and ACL 23-80."),
    (forms.RULE_LETTER_NUMBER, "ALL COUNTY LETTER NO. 21-66; 22-66; 24-59E; 25-70."),
    (forms.RULE_LETTER_NUMBER, "ACLs 22-25, 22-26, and 22-27."),
    (forms.RULE_LETTER_NUMBER, "ALL COUNTY INFORMATION NOTICE I-40-06. The purpose"),
    (forms.RULE_LETTER_NUMBER, "ALL COUNTY INFORMATION NOTICE (ACIN) NO. I-50- 13"),
    (forms.RULE_LETTER_NUMBER, "ALL COUNTY INFORMATION NOTICE NO I- 23-25; I-27-25."),
    (forms.RULE_LETTER_NUMBER, "See ACIN I-58-13E, dated March 28, 2014."),
    (forms.RULE_LETTER_PAGE, "All County Letter No. 24-100 Page Ten Required Form"),
    (forms.RULE_LETTER_PAGE, "All County Information Notice No. I-71-22\nPage Five a"),
    (forms.RULE_LETTER_PAGE, "ACL NO. 24-56 Page Five 200 percent"),
    (
        forms.RULE_MANUAL_SECTION,
        "Section 63-503.242, .251, .441(a), and .442(c) to read",
    ),
    (forms.RULE_MANUAL_SECTION, "MPP 63-502.2 and (MPP) 63-504.39, 21-115.2."),
    (forms.RULE_MANUAL_SECTION, "(MPP) SECTIONS 40-107; 40-118; 44-316 & 82-1101."),
    (forms.RULE_MANUAL_SECTION, "MPP §§49-005(q)(1), 49-055.4; and others"),
    (forms.RULE_MANUAL_SECTION, "Sections 44- 111.23 and .43.+} are kept"),
    (forms.RULE_MANUAL_SECTION, "Sections 63-301.33, .34, and 63-503.13 filed with it"),
    (forms.RULE_MANUAL_SECTION, "Sections 63-405.12, .13 et seq., as amended"),
    (forms.RULE_MANUAL_SECTION, "Sections 63-301.7 and .8, as amended herein, shall"),
    (forms.RULE_MANUAL_SECTION, "Section 63-503.242{+, .251, and .252+} to read"),
    (
        forms.RULE_MANUAL_HEADING,
        "Amend Section 63-503.2 to read: 63-503 DETERMINING ELIGIBILITY",
    ),
    (
        forms.RULE_MANUAL_HEADING,
        "Regulations ELIGIBILITY 63-407 (Cont.) 63-407 WORK AND TRAINING REQUIREMENTS",
    ),
    (forms.RULE_MANUAL_SUBSECTION, "MPP 63-501.3. 63-501\n\n.3 Exclusions from it"),
    (forms.RULE_MANUAL_SUBSECTION, f"{CITED}.442 (Continued)\n\n(c) Expenses"),
    (forms.RULE_MANUAL_SUBSECTION, "63-508 (Continued) .4 (Continued) .45 (Continued)"),
    (forms.RULE_MANUAL_SUBSECTION, "63-508 (Continued) .4 (Continued) [-.45 (Cont.)-]"),
    (forms.RULE_MANUAL_SUBSECTION, "MPP 63-408.1. 63-408 .4 (Continued) and so on"),
    (forms.RULE_MANUAL_SUBSECTION, f"{CITED}(Continued)\n\n.251 Billed Expenses\n\nIf"),
    (
        forms.RULE_MANUAL_SUBSECTION,
        f"{CITED}It ends.\n\n.7 Excess Deduction (Continued)",
    ),
    (forms.RULE_MANUAL_SUBSECTION, f"{CITED}INCOME TITLE\n\n.25 Billed Expenses"),
    (forms.RULE_MANUAL_SUBSECTION, ".25 Billed Expenses\n\nSee Section 63-503.242."),
    (
        forms.RULE_CODE_SECTIONS,
        "Sections 10553, 11265.1, .2 and .3, 11369, 18901.3, and 18910, Welfare and "
        "Institutions Code.",
    ),
    (forms.RULE_FEDERAL_CODE, "Code; 7 Code of Federal Regulations (CFR) 271.2; and"),
    (forms.RULE_FEDERAL_CODE, "TITLE 45 CODE OF FEDERAL REGULATIONS (CFR) 401.2;"),
    (
        forms.RULE_FEDERAL_CODE,
        "TITLE 7 CODE OF FEDERAL REGULATIONS (CFR) PART 273.10(e)",
    ),
    (forms.RULE_FEDERAL_CODE, "Code; 7 Code of Federal Regulations (CFR)."),
    (
        forms.RULE_FEDERAL_CODE,
        "[7 United States Code (U.S.C.) 2012, 2014{+(d)(6),+} (e), and 2017(c)(2)]",
    ),
    (forms.RULE_FEDERAL_CODE, "Under 42 US Code 675(4), a foster care payment"),
    (forms.RULE_FEDERAL_CODE, "26 U.S.C. 32(j)(5); 42 U.S.C.A. 5122 as amended"),
    (forms.RULE_FEDERAL_REGISTER, "in the Federal Register, Vol. 59, No. 235 on May 8"),
    (forms.RULE_FEDERAL_REGISTER, "Federal Register Volume 68, No. 168, Page 51933"),
    (forms.RULE_PUBLIC_LAW, "Public Law (P.L.) 100-435, Section 351"),
    (forms.RULE_FEDERAL_NOTICE, "U.S.D.A., FNS ANs 91-24, 91-30, and 94-39."),
    (
        forms.RULE_FEDERAL_NOTICE,
        "FNS, AN 94-58, dated July 5, 1994; Index Policy Memo 90-22",
    ),
    (
        forms.RULE_FEDERAL_NOTICE,
        "(FNS) Administrative Notice (AN) 23-23, dated May 1, 2023",
    ),
    (
        forms.RULE_FEDERAL_NOTICE,
        "Administrative Notice No. 89-12, No. 92-23, dated May 20, 1992, and No. 94-65;",
    ),
    (
        forms.RULE_FEDERAL_NOTICE,
        "Policy Memos 82-9 dated December 8, 1981, and 88-4 dated November 13, 1987",
    ),
    (forms.RULE_FEDERAL_NOTICE, "Waiver Letter WFS- 100:FS-10-6-CA, dated May 2, 1990"),
    (forms.RULE_FORM_CODE, "TEMP 2227 ENG/SP (7/06)"),
    (forms.RULE_FORM_CODE, "SAR 2 (3/15), AR 2 CR (3/15), CF 1468 TEMP (12/14)"),
    (forms.RULE_FORM_CODE, "M44-316C (08/22) and TM44-315O (07/24)"),
    (forms.RULE_LETTER_NUMBER, "ACL NO. 24-56, or ACL NO. 24-57; and ACINs I-58-13"),
    (forms.RULE_MANUAL_SECTION, "Sections 63-503.242, .251 & .30, or .31 dated May"),
    (forms.RULE_MANUAL_SECTION, "Sections 63-503.242 through .251 and Handbook parts"),
    (forms.RULE_MANUAL_SECTION, "Sections 63-503.242 and .251, .252 or .253 or .254"),
    (forms.RULE_MANUAL_SECTION, "Sections 63-503.242 and .251 through .254 shall end"),
    (forms.RULE_MANUAL_SECTION, "Sections 63-503.242 and .251 as specified in it"),
    (forms.RULE_MANUAL_SECTION, "Sections 63-503.242 and .251, offered to the county"),
    (forms.RULE_MANUAL_SECTION, "Sections 63-503.242 and .251 as amended by it"),
    (forms.RULE_MANUAL_SECTION, "Sections 63-503.242 and .251 issued in May"),
    (forms.RULE_MANUAL_SECTION, "Section 63-503.242, .251; 7 CFR 273.9"),
    (forms.RULE_MANUAL_SECTION, "Section 63-503.242, 63-504.3 for the county"),
    (forms.RULE_MANUAL_SECTION, "[-Section 63-503.242 and .251-] to read"),
    (forms.RULE_MANUAL_SECTION, "§63-503.242, .251; and §§ 63-504.39"),
    (forms.RULE_MANUAL_SECTION, "MPP Sections 63-102f and 63-102g(3), .251."),
    (forms.RULE_MANUAL_HEADING, "ELIGIBILITY 63-407 (CONT.) and 63-408 (CONTINUED)"),
    (forms.RULE_FEDERAL_CODE, "7 Code of Federal Regulations 271.2; and"),
    (forms.RULE_FEDERAL_CODE, "7 Code of Federal Regulations §273.9; and"),
    (forms.RULE_FEDERAL_CODE, "7 Code of Federal Regulations (CFR), Sections 273.9"),
    (
        forms.RULE_FEDERAL_CODE,
        "7 UNITED STATES CODE SECTION 2014; and 42 U.S. Code 1396aa",
    ),
    (forms.RULE_FORM_CODE, "The Temp 2227 (see it), Temp 2228; Temp 2229"),
    (forms.RULE_FORM_CODE, "See Temp 2227. It"),
    (forms.RULE_LETTER_NUMBER, "ACL NO. 24-56 casework"),
    (forms.RULE_FORM_CODE, "AR 2 SAR (3/15) and M44-316C (08/22)"),
    (forms.RULE_LETTER_PAGE, "ACL NO. 24-56 Page Fourteen of it"),
    (forms.RULE_FORM_CODE, "Temp 2225 – Notice. The Temp 2227 must be used."),
]


@pytest.mark.parametrize(("rule", "source"), FORMS)
def test_a_reference_number_is_released(rule, source):
    # Dates, the 200 percent and numbers of another citation are no matter here.
    assert rule in {name for name, _ in _released(source)}
    left = [value for value in _demanded(source) if value not in (2.0, 200.0)]
    assert left == []


@pytest.mark.parametrize(("rule", "source"), FORMS)
def test_the_forms_are_read_only_in_california_letters_and_manual(rule, source):
    for other in (
        "us-ca/guidance/cpuc/care-program/block-1",
        "us-nv/guidance/cdss/acl-2030-30-01/block-1",
    ):
        assert _released(source, other) == set()
    for own in (
        "us-ca/regulation/cdss-mpp/division-63/block-1",
        "us-ca/regulation/mpp/63-300",
    ):
        assert rule in {name for name, _ in _released(source, own)}


VALUES = [
    # A shape without the name of the numbered thing.
    ("a deduction of 63-502 dollars", [63, 502]),
    ("households of 10-16 persons", [10, 16]),
    ("ages 16-18", [16, 18]),
    (".36 of net income", [0.36]),
    ("multiply by .3", [0.3]),
    ("at a rate of .363", [0.363]),
    ("4 persons or more", [4]),
    ("10 days before the change", [10]),
    ("NO. 31 of 40 households", [31, 40]),
    ("Notice 10 days before", [10]),
    ("the rate of (7/06)", [6, 7]),
    ("7 of 06 cases", [6, 7]),
    ("{+$683+}", [683]),
    ("[-20-]{+25+} percent", [-20, 25]),
    ("All county letters 10-15 pages long", [10, 15]),
    ("10-160 HOUSEHOLDS WITH CHILDREN", [10, 160]),
    ("The table .25 (Continued)", [0.25]),
    ("Page Nine of the list\n\nand more", [9]),
    ("KACL 24-56 wide", [56]),
    ("ACL 24-56th wide", [56]),
    ("ACIN I-58-13th wide", [58]),
    ("PACF 11 (9/25)", [9, 25]),
    ("Room PTemp 2225 (wide)", [2225]),
    # The number behind the reference.
    ("Section 63-502 provides 30 days.", [30]),
    ("Sections 10553 and 10554, 30 days after notice", [30]),
    ("ACL 24-56, 12 months; ACIN I-58-13, 90 days", [12, 90]),
    ("Administrative Notice No. 92-23, 12 months", [12]),
    ("7 Code of Federal Regulations (CFR) 271.2 and 7 days", [7]),
    ("CF 11 (9/25) and 9/25 of the income", [9, 25]),
    # The number of the form with a unit, a count or an amount beside it.
    ("Administrative Notice 10-15 days before", [10, 15]),
    ("ACL 10-15 days before", [15]),
    ("ACIN I-10-15 days before", [10, 15]),
    ("ACL NO. 24-55 Page Four months", [4]),
    ("ACL NO. 24-55 Page Six-month", [6]),
    ("ACL 24-56 bedrooms", [56]),
    ("Federal Register, Vol. 59, No. 235 days", [235]),
    ("Public Law (P.L.) 100-200 persons", [100, 200]),
    ("Public Law (P.L.) 100-200%", [2, 100]),
    ("Hire Temp 2225 workers", [2225]),
    ("Section 63-503.3{+63+} applies", [63]),
    ("MPP 63-502 6 persons", [6, 502]),
    ("42 U.S.C.A. 5122 bedrooms", [42, 5122]),
    ("$7 United States Code 2014", [7]),
    ("7 Code of Federal Regulations (CFR) 271.2, 400, and 500.", [400, 500]),
    # A list whose last member is a value.
    ("Section 63-503.2 or .5, whichever is less", [0.5]),
    ("Section 63-503.2 and .5, times the income", [0.5]),
    ("Section 63-503.2 and .5, multiplied by it", [0.5]),
    ("Section 63-503.2 and .5, rounded down", [0.5]),
    ("Section 63-503.2 and .5, plus the rent", [0.5]),
    ("Section 63-503.2 and .5, minus the rent", [0.5]),
    ("Amend Section 63-503.242, .251, and 25 percent", [0.25, 0.251]),
    ("Section 63-503.242, .251, and $25", [0.251, 25]),
    ("Section 63-503.242, .251, and .25 percent", [0.25, 0.251]),
    ("Section 63-503.242 and .25 of the income", [0.25]),
    ("Sections 63-503.2 and .3 or .4 times the income", [0.3, 0.4]),
    ("Sections 63-503.2 and .3 and under", [0.3]),
    ("Section 44-316; 10-160 households", [10, 160]),
    ("Section 44-316; 10-160 wide", [10, 160]),
    ("ACL 23-32, 10-16 year olds must work", [10, 16]),
    ("ACL 23-32, 10-16, and 17-18 year olds must work", [10, 16, 17, 18]),
    ("ACL No. 24-56, 24-36, and 48 months", [24, 36, 48]),
    ("FNS ANs 91-24 and 10-16 adults", [10, 16]),
    ("7 United States Code (U.S.C.) 2012, 400 households", [400]),
    ("7 United States Code (U.S.C.) 2012, 400, and 500 households", [400, 500]),
    (
        "Sections 10553, .2 and .3 of the income, Welfare and Institutions Code",
        [0.2, 0.3],
    ),
    ("Sections 10553, .2 and .3 of the Health and Safety Code", [0.2, 0.3]),
    ("Section 63-503.311 or .3, of the net income", [0.3]),
    ("(Section 63-503.311, .3) of the net income", [0.3]),
    ("Sections 63-503.2 and .3 shallow", [0.3]),
    # A number that is shorter than the numbers of the form.
    ("See MPP 18-60, and act.", [60]),
    ("ACL 24-56, 10-8.", [10, 8]),
    ("ACL 24-56, 5-100.", [5, 100]),
    ("CF 11 (9/2) of it", [9, 2]),
    ("M44-31 (9/25)", [9, 25]),
    ("Temp 225.", [225]),
    ("Administrative Notice 10- to 15-day period", [10, 15]),
    ("Policy Memo 30- to 60-day", [30, 60]),
    ("ACIN I- -13 is", [-13]),
    ("Waiver Letter - 30 of them", [30]),
    ("Waiver Letter A-30 of them", [30]),
    ("ACL NO24-56 is", [56]),
    ("Sections 10553, .2 and .3, Welfare and Institutions Codes", [0.2, 0.3]),
    ("Sections 63-503.2 and .3 issuedly", [0.3]),
    ("Sections 10553, .2, 300 and 18910, Welfare and Institutions Code", [300]),
    ("Section 63-503. The range is 63-503 LB WEIGHT", [63, 503]),
    ("Section 63-503. The range is 63-503 WEIGHT LB", [63, 503]),
    ("7 United States Code (U.S.C.) 2012, 30.", [30]),
    ("Public Law (P.L.) 5-100 is", [5, 100]),
    ("Temp 2225 mustered", [2225]),
    ("Waiver Letter WFS- 100 households", [100]),
    ("Administrative Notice 10-15 workdays before", [10, 15]),
    ("Administrative Notice 10-15 workday limit", [10, 15]),
    ("Public Law (P.L.) 100-200 cases", [100, 200]),
    ("Public Law (P.L.) 100-200 case files", [100, 200]),
    ("Public Law (P.L.) 100-200 household files", [100, 200]),
    # The same digits once as a reference and once as a value.
    ("See ACL 30-31. The allowance is 31 dollars.", [31]),
    (f"{CITED}The rate is .242.", [0.242]),
    ("Section 63-502.36, .36 of the net income", [0.36]),
    ("See Section 63-502.36 .36 of the net income", [0.36]),
    ("Section 63-503. The range is 63-503 meals.", [63, 503]),
    ("Section 63-503. The range is 63-503 wide.", [63, 503]),
    ("Section 63-503. The range is 63-503 .3 of it", [0.3, 63, 503]),
    ("Section 63-503. KA63-503 WIDE ROOMS", [503]),
    # A section number or a label without its proof.
    ("It ends. .25 (Continued)", [0.25]),
    (f"{CITED}Multiply by 12" + "\n" * 78 + ".25 Billed Expenses", [0.25]),
    (f"{CITED}Multiply by" + "\n" * 90 + ".25 Billed Expenses", [0.25]),
    ("63-503 DETERMINING ELIGIBILITY", [63, 503]),
    ("Section 63-504. 63-503 DETERMINING ELIGIBILITY", [63, 503]),
    ("Section 63-503. 63-503 PERSONS IN HOUSEHOLD", [63, 503]),
    ("Section 63-503. 63-503 Adults", [63, 503]),
    ("Section 63-504. 63-503 .3 Exclusions", [0.3, 63, 503]),
    (".442 (Continued)", [0.442]),
    (f"{CITED}The rate .25 (Continued)", [0.25]),
    (f"{CITED}(Continued)\n\n.75 Medical Expenses", [0.75]),
    (f"{CITED}Multiply by\n\n.25 Medical Expenses", [0.25]),
    (f"{CITED}It ends.\n.25 Medical Expenses", [0.25]),
    (f"{CITED}It ends. .25 Medical Expenses", [0.25]),
    (f"{CITED}It ends.\n\n.25 Percent of income", [0.25]),
    (f"{CITED}It ends.\n\n.25 of income", [0.25]),
    (f"{CITED}It ends.\n\n.25 Of income", [0.25]),
    (f"{CITED}Multiply BY\n\n.25 Medical Expenses", [0.25]),
    (f"{CITED}It ends.\n\n.75 Medical share (Continued) of the income", [0.75]),
    (f"{CITED}Multiply by 12\n\n.25 Medical Expenses", [0.25]),
    (f"{CITED}It ends.\n\n.25 Meals for each", [0.25]),
    (f"{CITED}{'word ' * 30}\n\n.25 Medical Expenses", [0.25]),
]


@pytest.mark.parametrize(("source", "values"), VALUES)
def test_a_value_keeps_its_demand(source, values):
    demanded = _demanded(source)
    for value in values:
        assert value in demanded


@pytest.mark.xfail(
    strict=True,
    reason="Known gap: a rate-table row in its own paragraph reads as a section label. "
    "When a guard closes the gap, this test passes: then move the text to VALUES.",
)
def test_known_gap_a_row_of_a_rate_table_in_its_own_paragraph():
    text = "Under Section 63-503.311 the county uses this table.\n\n.30 Earned income"
    assert _demanded(text) == [0.3]


def test_a_number_is_not_released_because_it_is_struck():
    source = (
        "[-A standard allowance of $20 shall be used. Households certified for 24 "
        "months may switch.-] See Section 63-502.363."
    )
    assert _demanded(source) == [20, 24]


def _attachment(number: int, body: str = "The county shall act.") -> str:
    return f"{number}\n\n{body}"


PAGES = {page: _attachment(page - 6) for page in range(7, 24)}


def test_a_bare_page_number_needs_the_other_pages():
    source = _attachment(3)
    found = {(forms.RULE_ATTACHMENT_PAGE, "3")}
    assert _released(source, PAGE, PAGES) == found
    assert _demanded(source, PAGE, PAGES) == []
    few = {page: PAGES[page] for page in (7, 8, 10, 11)}
    assert _released(source, PAGE, few) == found
    # Too few pages, no pages, another offset, and a unit that is no page.
    del few[7]
    assert _demanded(source, PAGE, few) == [3]
    assert _demanded(source, PAGE, {**few, 9: source}) == [3]
    assert _demanded(source, PAGE) == [3]
    assert _demanded(_attachment(4), PAGE, PAGES) == [4]
    assert _demanded(source, UNIT, PAGES) == [3]
    # The nearest pages must prove it, not some pages far away.
    far = {page: "Text." for page in range(7, 24)} | {
        page: _attachment(page - 6) for page in range(30, 40)
    }
    assert _demanded(source, PAGE, far) == [3]


@pytest.mark.parametrize(
    "source",
    [
        "3 persons or more",
        "3\nThe county shall act.",
        "3\n\npersons or more",
        "3\n\n$1,305",
        "3\n\n25 percent",
        "$3\n\nThe county shall act.",
        "3.5\n\nThe county shall act.",
    ],
)
def test_a_page_that_opens_with_a_value_keeps_it(source):
    pages = {page: source.replace("3", str(page - 6), 1) for page in range(7, 24)}
    assert _released(source, PAGE, pages) == set()
    assert 3 in _demanded(source, PAGE, pages) or 3.5 in _demanded(source, PAGE, pages)


def test_a_page_name_opens_its_own_page():
    source = "Page Nine\n\nweb page noted below"
    assert _released(source, PAGE) == {(forms.RULE_LETTER_PAGE, "Nine")}
    assert _demanded(source, PAGE) == []
    assert _demanded(source, f"{DOCUMENT}/page-8") == [9]
    assert _demanded(source, UNIT) == [9]
    assert _released(source, f"{DOCUMENT}/page-29") == set()
    assert _demanded("Page Nine months\n\nweb page", PAGE) == [9]


def test_the_last_page_name_and_a_label_behind_a_page_number():
    assert _demanded("Page Twenty\n\nweb page", f"{DOCUMENT}/page-20") == []
    source = "16\n\n.25 Billed Expenses\n\nSee Section 63-503.242."
    assert _demanded(source) == [16]


def test_a_struck_label_is_released_with_its_mark():
    source = "63-508 (Continued) .4 (Continued) [-.45 (Continued)-]"
    assert (forms.RULE_MANUAL_SUBSECTION, "-.45") in _released(source)
    plain = "63-508 (Continued) .4 (Continued) .45 (Continued)"
    assert (forms.RULE_MANUAL_SUBSECTION, ".45") in _released(plain)


@pytest.mark.parametrize(
    "piece",
    [
        "{+",
        "[-",
        " ",
        "\n",
        "\n\n",
        "(a) ",
        "Section 63-503.2, .3, ",
        "ACL 24-56, 24-57; ",
        "Sections 10553, .2, ",
        "63-503 (Continued) ",
        "\n\n.25 Billed ",
        "63-503 AAA BBB ",
        "7 United States Code (U.S.C.) 2012, ",
        "Administrative Notice No. 89-12, dated May 1, 1990, No. ",
        "1",
    ],
)
def test_long_texts_are_read_in_a_short_time(piece):
    source = "Section 63-503.2 " + piece * (120_000 // len(piece))
    started = time.perf_counter()
    list(forms.california_letter_spans(source, corpus_citation_path=PAGE))
    assert time.perf_counter() - started < 10
