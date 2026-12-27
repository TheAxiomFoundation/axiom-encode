"""Unit classification: structure excludes, a signal routes, a value encodes.

A form may exclude only on a positive proof. Every known-bad case below is a
text that looks like document furniture and holds, or can hold, a rule.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from axiom_encode import unit_classification as uc

PATH = "us-xx/manual/agency/handbook/100/block-1"
REFERENCES_PATH = "us/manual/ssa/poms/si/01130.600/block-14"
RELEASE_HEADINGS = {
    "SI 00830.500": [
        "POMS SI 00830.500: Dividends and Interest",
        "A. Definitions",
        "B. Policy - Month Dividends/interest are Unearned Income",
    ],
    "SI 01130.601": ["POMS SI 01130.601: Dedicated accounts"],
    "SI 01120.201": ["POMS SI 01120.201: Trusts"],
    "SI 00835.200": ["POMS SI 00835.200: The One-Third Reduction Provision"],
    "SI 00820.510": ["POMS SI 00820.510: Student Earned Income Exclusion"],
}


def lookup(designator: str):
    return RELEASE_HEADINGS.get(designator, ())


def classify(body: str, heading: str | None = None, siblings=()):
    return uc.classify_unit(
        PATH, body, heading=heading, sibling_headings=list(siblings)
    )


def references(body: str, *, headings=lookup):
    return uc.classify_unit(
        REFERENCES_PATH, body, heading="E. References", reference_headings=headings
    )


def facts(record):
    return (record.status, record.unit_class, record.suspected_class)


# -- reserved_section ------------------------------------------------------------


@pytest.mark.parametrize(
    "body, heading",
    [
        ("(Reserved)", "10:87-3.19 (Reserved)"),
        ("[Reserved]", "Section 12"),
        ("Repealed.", "65A-1.204"),
        ("10:87-3.19 (Reserved)", "10:87-3.19"),
        ("100 Reserved", "Other heading"),  # `100` is a segment of the path
        ("605-3 A. RESERVED", "605-3 A. Reserved"),
        ("385.7(a) Repealed.", "385.7(a)"),
    ],
)
def test_reserved_marker_is_excluded(body, heading):
    assert facts(classify(body, heading)) == (uc.EXCLUDED, "reserved_section", None)


def test_a_designator_from_the_citation_path_is_accepted():
    record = uc.classify_unit(
        "us-xx/manual/agency/handbook1435/block-1",
        "1435 Reserved",
        heading="1000 Administration",
    )
    assert record.status == uc.EXCLUDED
    record = uc.classify_unit(
        "us-xx/manual/agency/452-452-2-budgeting/block-1",
        "452-2 RESERVED",
        heading="452-2 BUDGETING EXCEPTIONS",
    )
    assert record.status == uc.EXCLUDED


@pytest.mark.parametrize(
    "body, heading",
    [
        # a number the release does not hold for this unit can be a value
        ("2750 Reserved", "Resource limit"),
        ("36 Repealed.", "36-month time limit"),
        ("10:87-3.19 (Reserved)", "10:87-3.20"),
        ("B. Reserved", "Income Limits"),
        ("10 Reserved", None),
    ],
)
def test_a_leading_number_that_is_not_the_units_designator_is_not_excluded(
    body, heading
):
    assert classify(body, heading).status != uc.EXCLUDED


@pytest.mark.parametrize(
    "body, heading",
    [
        # the heading shows the number as a value, after its words
        ("65 Repealed.", "Age 65"),
        ("2750 Reserved", "Resource limit 2750"),
        ("10-1-2025 Repealed.", "Repealed 10-1-2025"),
        # a money amount is not a designator, also when the heading is that amount
        ("$50 Reserved", "$50"),
        ("$50 Reserved", "$50 Reserved"),
        ("2,750 Reserved", "2,750"),
        ("30% Reserved", "30%"),
    ],
)
def test_a_value_before_the_marker_is_never_a_designator(body, heading):
    record = classify(body, heading)
    assert (record.status, record.unit_class) == (uc.ENCODE, None)


def test_a_word_with_a_period_is_not_a_lettered_marker():
    record = uc.classify_unit(
        "us-xx/manual/agency/strikers/block-1",
        "Strikers. Repealed.",
        heading="Strikers. Repealed.",
    )
    assert record.status != uc.EXCLUDED
    # one letter with a period is a marker when the heading opens with it
    assert classify("B. Reserved", "B. Reserved").status == uc.EXCLUDED


@pytest.mark.parametrize(
    "path", ["tw/statute/x/5", "uk/legislation/x/5", "ca-on/regulation/x/5"]
)
def test_a_reserved_marker_is_read_on_a_us_path_only(path):
    assert uc.classify_unit(path, "Repealed.").status == uc.ENCODE
    assert uc.classify_unit("us/statute/12/1841/m", "[Repealed]").status == (
        uc.EXCLUDED
    )


# -- authority_note: a named authority is a known one ----------------------------


@pytest.mark.parametrize(
    "line",
    [
        "Statutory Authority: 7 C.F.R. 273.12 .",
        "Statutory Authority: Food Stamp Act of 1977, 7 U.S.C. 2011 et seq ; "
        "7 C.F.R. 271 et seq ; Code of Ala. 1975 , § 38-2-6(17) .",
        "Statutory Authority: Southeast Region Office, Food and Nutrition Service "
        "Interpretation; Code of Ala. 1975 , § 38-2-6 .",
    ],
)
def test_an_authority_note_with_known_authorities_is_excluded(line):
    record = classify("Author: Jane Q. Smith\n" + line, "Notes")
    assert facts(record) == (uc.EXCLUDED, "authority_note", None)


@pytest.mark.parametrize(
    "line",
    [
        "Statutory Authority: Limit Is Doubled Act of 2025 .",
        "Statutory Authority: Food Stamp Act of 1977, 7 U.S.C. 2011 ; "
        "Strikers Are Ineligible Act of 2025 .",
        "Statutory Authority: Southeast Region Office, Households and Strikers "
        "and Students Interpretation .",
        "Statutory Authority: Northern Region Office, Food and Nutrition Service "
        "Interpretation .",
    ],
)
def test_an_authority_named_in_words_that_is_not_known_is_not_excluded(line):
    assert classify(line, "Notes").status == uc.ENCODE


HEADER = (
    "Georgia Division of Family and Children Services SNAP Policy Manual "
    "Policy Title: {title} Effective Date: May 2024 Chapter: 3600 "
    "Policy Number: 3616 Previous MT Number(s): MT-75 "
    "Updated or Reviewed in MT: MT-77"
)


def test_a_document_header_with_its_own_title_is_excluded():
    record = classify(
        HEADER.format(title="Child Support Deduction"),
        "3616 Child Support Deduction | SNAP",
    )
    assert facts(record) == (uc.EXCLUDED, "document_header", None)


def test_a_document_header_record_keeps_the_effective_date():
    heading = "3616 Child Support Deduction | SNAP"
    body = HEADER.format(title="Child Support Deduction")
    record = classify(body, heading)
    assert record.effective_date == "2024-05"
    assert record.to_dict()["effective_date"] == "2024-05"
    later = classify(body.replace("May 2024", "October 2025"), heading)
    assert later.effective_date == "2025-10"
    # the date is a proof input: a record of another date is another record
    assert later.proof_inputs_sha256 != record.proof_inputs_sha256
    assert classify("(Reserved)", "x").to_dict()["effective_date"] is None


@pytest.mark.parametrize("date", ["May 3024", "May 0024", "May 1824"])
def test_a_document_header_without_a_strict_date_is_not_excluded(date):
    body = HEADER.format(title="Child Support Deduction").replace("May 2024", date)
    record = classify(body, "3616 Child Support Deduction | SNAP")
    assert facts(record) == (uc.ENCODE, None, None)
    assert record.effective_date is None
    assert uc.header_effective_date(body) is None


def test_the_header_date_is_read_from_its_own_field_only():
    body = HEADER.format(title="Child Support Deduction")
    assert uc.header_effective_date(body) == "2024-05"
    assert uc.header_effective_date("Effective Date: May 2024") is None
    twice = body + " Effective Date: June 2024 Chapter: 3600"
    assert uc.header_effective_date(twice) is None


@pytest.mark.parametrize(
    "title",
    [
        "Limit Rises 10/1/2025",  # a date inside the title
        "Limit Rises in 2025",  # a year
        "Three Month Time Limit",  # a number word
        "Double Allotment",
    ],
)
def test_a_document_header_whose_title_prints_a_value_is_not_excluded(title):
    record = classify(HEADER.format(title=title), f"3616 {title} | SNAP")
    assert facts(record) == (uc.ENCODE, None, None)


@pytest.mark.parametrize(
    "unit_class, effective",
    [
        ("document_header", None),  # the header's date is not optional
        ("document_header", "May 2024"),
        ("document_header", "2024-13"),
        ("reserved_section", "2024-05"),  # no other class has a date
    ],
)
def test_the_effective_date_belongs_to_a_document_header_record(unit_class, effective):
    with pytest.raises(ValueError):
        uc.UnitClassification(
            PATH, "0" * 64, uc.EXCLUDED, unit_class, "r", True, effective_date=effective
        )
    with pytest.raises(ValueError):
        uc.UnitClassification(
            PATH, "0" * 64, uc.ENCODE, None, "r", True, effective_date="2024-05"
        )


@pytest.mark.parametrize(
    "title",
    [
        "Deduction Support Child",  # the heading words in another order
        "Child Deduction",  # a subset of the heading words, not one run
        "Child Support Deduction Limit",  # one word more than the heading
    ],
)
def test_a_document_header_with_another_title_is_not_excluded(title):
    record = classify(HEADER.format(title=title), "3616 Child Support Deduction | SNAP")
    assert record.status == uc.ENCODE


@pytest.mark.parametrize(
    "body, heading",
    [
        (
            "(Reserved) Households that received benefits before repeal keep them.",
            "10:87-3.19 (Reserved)",
        ),
        ("Repealed effective 10/1/2025. The limit is $2,750 until then.", None),
        ("Reserved for households of eight or more.", None),
        # a heading in words before the marker is not a designator
        ("Strikers are ineligible: Repealed.", "Strikers are ineligible"),
        ("Resource limit is $2,750 (Reserved)", "Resource limit is $2,750"),
        ("Income Limits (Reserved)", "Income Limits"),
        # the marker is a title-case or upper-case word, with nothing after it
        ("reserved", None),
        ("repealed.", "65A-1.204"),
        ("Repealed effective 10/1/2025.", "65A-1.204"),
        ("(Reserved) effective 10/1/2025", None),
        # a word with a digit is not a section designator
        ("36-month Reserved", None),
        # more than three designators
        ("1 2 3 4 (Reserved)", "1 2 3 4"),
    ],
)
def test_reserved_marker_with_anything_else_is_not_excluded(body, heading):
    assert classify(body, heading).status != uc.EXCLUDED


# -- heading_only is a signal, never a proof -------------------------------------


@pytest.mark.parametrize(
    "body, heading",
    [
        ("Income Limits", "Income Limits"),
        ("B. Income Limits", "Income Limits"),
        ("Income Limits", "273.9 Income Limits"),
    ],
)
def test_text_equal_to_its_heading_needs_a_decision(body, heading):
    assert facts(classify(body, heading)) == (uc.NEEDS_DECISION, None, "heading_only")


@pytest.mark.parametrize(
    "text",
    [
        # Corpus headings that are the paragraph's own text (seen in ingests).
        "A veteran or a person on active duty in the U.S. armed forces is "
        "eligible. The spouse is also eligible.",
        "That individual shall be ineligible to participate until he/she complies.",
        "The CWD shall not impose any durational residency requirements.",
        "(a) countable income will be equal to the sum of each individual's "
        "earned and unearned income, as set forth in this Part;",
        "(i) An applicant who fails to comply with assessment requirements "
        "shall be ineligible for public assistance",
        "36-month time limit",
        "60 day notice period",
        "10 days",
        "18 or older",
        "Maximum allotment $291",
        "Gross income limit 130 percent",
    ],
)
def test_a_rule_that_is_its_own_heading_is_never_excluded(text):
    assert classify(text, text).status != uc.EXCLUDED


def test_a_count_under_a_heading_is_not_excluded():
    assert classify("3 members", "Members").status == uc.ENCODE


@pytest.mark.parametrize(
    "body, heading",
    [
        ("Income Limits apply", "Income Limits"),  # one added word
        ("Part B Income Limits", "Income Limits"),  # two leading tokens differ
        ("Net Income Limits", "Income Limits"),  # the lead is a word
        ("Limits Income", "Income Limits"),  # same words, another order
        ("Income", "Income Limits"),  # the body is a prefix of the heading
        ("Income Limits", "Income"),  # the heading is a prefix of the body
    ],
)
def test_the_heading_signal_needs_the_exact_word_sequence(body, heading):
    assert facts(classify(body, heading)) == (uc.ENCODE, None, None)


def test_no_heading_gives_no_heading_signal():
    assert facts(classify("Income Limits", None)) == (uc.ENCODE, None, None)


# -- reference_list: every title is a heading of the release ---------------------


def test_reference_titles_that_are_release_headings_are_excluded():
    body = "• SI 00830.500 Dividends and Interest\n• SI 01130.601 Dedicated accounts"
    record = references(body)
    assert facts(record) == (uc.EXCLUDED, "reference_list", None)
    assert record.items == 2


def test_leading_words_of_a_heading_and_bare_designators_are_accepted():
    body = (
        "The following is a partial list of references that relate to these "
        "instructions:\n• SI 00830.500 Dividends\n• SI 01130.601"
    )
    assert facts(references(body)) == (uc.EXCLUDED, "reference_list", None)


def test_a_title_first_item_is_accepted():
    assert references("Dedicated accounts, SI 01130.601").status == uc.EXCLUDED


def test_a_heading_of_a_unit_under_the_section_is_accepted():
    assert references("• SI 00830.500 Definitions").status == uc.EXCLUDED


@pytest.mark.parametrize(
    "body",
    [
        # a short title that restates a rule
        "• SI 00830.500 Interest on excluded funds is not income",
        # a date and a condition
        "• SI 01120.201 Trusts established on or after 1/1/2000 are countable "
        "resources",
        # a rate
        "• SI 00835.200 One-third reduction applies when living in another's household",
        # title first
        "Students under age twenty-two may exclude earned income, SI 00820.510",
        # a sentence-long title
        "• SI 00830.500 Interest earned by funds excluded under this provision "
        "is not excluded from income under this provision\n"
        "• SI 01130.601 Dedicated accounts",
        # more words than the heading has
        "• SI 01130.601 Dedicated accounts are excluded",
        # the words of the heading in another order
        "• SI 00830.500 Interest and Dividends",
        # the heading of another section than the designator names
        "• SI 01130.601 Dividends and Interest",
        # a section the release does not hold
        "• SI 09999.001 Dedicated accounts",
    ],
)
def test_a_title_that_is_not_the_named_heading_is_never_excluded(body):
    record = references(body)
    assert record.status != uc.EXCLUDED
    assert record.unit_class is None
    assert record.suspected_class == "citation_list"


@pytest.mark.parametrize(
    "item, heading",
    [
        # each title is the heading of the unit its designator names
        ("SI 00835.200 The One-Third Reduction Provision", None),
        (
            "SI 09999.001 Trusts established on or after 1/1/2000 are countable "
            "resources",
            "POMS SI 09999.001: Trusts established on or after 1/1/2000 are "
            "countable resources",
        ),
        (
            "SI 09999.002 The resource limit is two thousand dollars",
            "a. The resource limit is two thousand dollars",
        ),
        ("SI 09999.003 Payment in dollars", "POMS SI 09999.003: Payment in dollars"),
        ("SI 09999.004 Form A5 Diary", "POMS SI 09999.004: Form A5 Diary"),
    ],
)
def test_a_title_that_prints_a_value_is_never_excluded(item, heading):
    known = dict(RELEASE_HEADINGS)
    if heading:
        known[item[:12]] = [heading]
    record = references("• " + item, headings=lambda key: known.get(key, ()))
    assert facts(record) == (uc.ENCODE, None, "citation_list")
    # the same shape without a value is proven
    known["SI 09999.009"] = ["POMS SI 09999.009: Gift card is income"]
    plain = references(
        "• SI 09999.009 Gift card is income", headings=lambda key: known.get(key, ())
    )
    assert plain.status == uc.EXCLUDED


def test_an_unfound_title_with_a_value_goes_to_encode():
    record = references(
        "• SI 01120.201 Trusts established on or after 1/1/2000 are countable resources"
    )
    assert record.status == uc.ENCODE


def test_an_unfound_title_without_a_value_needs_a_decision():
    record = references("• SI 00830.500 Interest on excluded funds is not income")
    assert record.status == uc.NEEDS_DECISION


def test_no_release_headings_means_no_reference_proof():
    body = "• SI 00830.500 Dividends and Interest"
    assert references(body, headings=None).status == uc.NEEDS_DECISION
    assert references(body, headings=lambda key: ()).status == uc.NEEDS_DECISION


def test_a_lead_in_line_does_not_decide_the_class():
    # The 14-word lead-in is not an item; only the items are judged.
    lead_in = (
        "The following is a partial list of references that relate to these "
        "instructions:\n"
    )
    assert references(lead_in + "• SI 01130.601 Dedicated accounts").status == (
        uc.EXCLUDED
    )
    assert references(lead_in + "• SI 01130.601 Accounts are excluded").status != (
        uc.EXCLUDED
    )


# -- navigation_list ---------------------------------------------------------------

NAVIGATION = "See the following for more information:\n• Coal\n• Oil\n• Water"


def test_a_navigation_list_of_sibling_headings_is_excluded():
    record = classify(NAVIGATION, "Utility Types", ["Coal", "Oil", "Water", "Wood"])
    assert facts(record) == (uc.EXCLUDED, "navigation_list", None)


@pytest.mark.parametrize(
    "item", ["Two Month Limit", "Limit Rises 10/1/2025", "Double Allotment"]
)
def test_a_navigation_item_that_prints_a_value_is_not_excluded(item):
    body = NAVIGATION.replace("Oil", item)
    record = classify(body, "Utility Types", ["Coal", item, "Water"])
    assert facts(record) == (uc.ENCODE, None, None)


# -- reused proof forms -----------------------------------------------------------


def test_existing_proof_forms_are_reused():
    assert facts(classify("This page intentionally left blank.")) == (
        uc.EXCLUDED,
        "blank_page",
        None,
    )


def test_a_proof_kind_this_file_does_not_know_never_excludes(monkeypatch):
    monkeypatch.setattr(
        uc,
        "prove_non_computational",
        lambda *args, **kwargs: SimpleNamespace(kind="new_kind", items=1),
    )
    assert classify("Some new furniture").status == uc.ENCODE


@pytest.mark.parametrize("kind", ["notice_contents", "worked_example"])
def test_a_proof_of_a_judgment_class_never_excludes(monkeypatch, kind):
    # Only the five proof forms of the reused module exclude through it.
    monkeypatch.setattr(
        uc,
        "prove_non_computational",
        lambda *args, **kwargs: SimpleNamespace(kind=kind, items=1),
    )
    assert classify("Some new furniture").status == uc.ENCODE


# -- signals route, they never exclude -------------------------------------------


@pytest.mark.parametrize(
    "body, heading, suspected",
    [
        (
            "The purpose of this chapter is to describe the program.",
            "Purpose",
            "purpose_or_scope",
        ),
        (
            "Nothing in this section shall be construed to limit the agency.",
            "c",
            "rule_of_construction",
        ),
        ("should be referred for the entire program.", "Page 12", "page_fragment"),
        ("Recodified from another chapter.", "10:87-3.20 History", "history_note"),
        (
            "Head of household means the person in whose name the case is.",
            "Definitions",
            "glossary",
        ),
        (
            "The worker reviews the case of a client who moved.",
            "Example",
            "worked_example",
        ),
    ],
)
def test_a_signal_routes_to_a_decision_and_never_excludes(body, heading, suspected):
    assert facts(classify(body, heading)) == (uc.NEEDS_DECISION, None, suspected)


@pytest.mark.parametrize(
    "body, heading",
    [
        ("The purpose of this chapter is to set the $2,750 resource limit.", "Purpose"),
        (
            "Nothing in this section shall be construed to waive the 30 percent limit.",
            "c",
        ),
        ("Gross income means income before the 20% deduction.", "Definitions"),
        ("A household of 3 with $1,000 of income receives $291.", "Example"),
        # a year-like amount, a fraction, a spelled count, a date
        ("The resource limit is set at 2000 dollars.", "Purpose"),
        ("The deduction is 1/10 of gross income.", "Definitions"),
        ("This applies to a household of two.", "Purpose"),
        ("Applies to claims filed on or after 10/1/2025.", "Scope"),
        ("Eighty hours of work each month are required.", "Purpose"),
        ("Recertify every thirteen months.", "Overview"),
        ("The limit is one hundred percent of the poverty line.", "Purpose"),
        ("Twice the monthly allotment is issued.", "Overview"),
        # a page frame prints its page number: it is not sent to a decision
        ("POLICY MANUAL Page 12 of 40", "Page 12"),
    ],
)
def test_a_signal_with_any_value_goes_to_encode(body, heading):
    record = classify(body, heading)
    assert (record.status, record.unit_class) == (uc.ENCODE, None)
    assert record.suspected_class is not None


def test_plain_rule_text_is_encode_with_no_suspicion():
    record = classify(
        "A household is eligible when its gross income is at or below the limit.",
        "Eligibility",
    )
    assert facts(record) == (uc.ENCODE, None, None)


def test_heading_word_inside_a_longer_heading_does_not_route():
    # `Purpose` must be the whole heading; a heading that contains it is a topic.
    assert (
        classify(
            "Loans for an educational purpose are excluded.", "Purpose of a loan"
        ).status
        == uc.ENCODE
    )


# -- guards -----------------------------------------------------------------------


@pytest.mark.parametrize(
    "body",
    [
        "The limit is 130",
        "Up to $50",
        "twenty percent",
        "ten dollars",
        "40%",
        "two members",
        "eighty hours",
        "thirteen months",
        "one-third",
        "a quarter of income",
        "10/1/2025",
        "1/10",
    ],
)
def test_value_signal_is_wide(body):
    assert uc.has_value_signal(body)


@pytest.mark.parametrize(
    "body",
    [
        "The allowance is stated in dollars.",
        "Round to whole cents.",
        "A dollar amount.",
    ],
)
def test_money_words_are_a_value_signal(body):
    assert uc.has_value_signal(body)
    assert classify(body, "Purpose").status == uc.ENCODE


def test_text_without_a_value_has_no_value_signal():
    assert not uc.has_value_signal("See the following for more information")


@pytest.mark.parametrize(
    "body, heading",
    [
        # A text the classifier cannot read is never excluded or routed.
        ("Definitions 所得稅率為百分之五", "Definitions"),
        ("Income Limits не применяются", "Income Limits"),
        ("Income ≤ Limits", "Income Limits"),
        ("(Reserved) 保留", None),
        ("(Reserved)", "Раздел"),
        ("The purpose is to describe the program here.", "Purpose"),
    ],
)
def test_text_outside_the_alphabet_is_always_encode(body, heading):
    assert classify(body, heading).status == uc.ENCODE


def test_unreadable_text_is_encode_on_any_path():
    record = uc.classify_unit("tw/statute/a/1", "(Reserved) 保留", heading=None)
    assert record.status == uc.ENCODE


# -- notice_contents: a list of what a notice must contain ----------------------
#
# The form was tried as an exclusion class (``no_computation``) and refused:
# an eligibility condition or a time limit can be stated without a condition
# word or a digit. It routes a unit without a value to a decision.

REGULATION_PATH = "us/regulation/7/999/1"
NOTICE_LEAD = (
    "The agency must send a closure notice to the household that includes the "
    "following information:\n"
)


def notice(*items: str) -> str:
    return NOTICE_LEAD + "\n".join(items) + "\n"


def regulation(body: str):
    return uc.classify_unit(REGULATION_PATH, body)


@pytest.mark.parametrize(
    "body",
    [
        notice(
            "(a) A statement that the case is closed;",
            "(b) A statement explaining the right to a fair hearing; and",
            "(c) An explanation of how to reapply.",
        ),
        # a section-sign citation is not a value
        notice(
            "(a) A statement that the case is closed under § 273.13(a);",
            "(b) An explanation of how to reapply.",
        ),
        "The closure notice must contain the following information:\n"
        "(1) A statement that the case is closed;\n"
        "(2) An explanation of how to reapply.\n",
        # a condition read by the analyzers
        notice(
            "(a) A statement that the case is closed;",
            "(b) A statement that if the household reapplies, the agency acts.",
        ),
        # conditions and time limits without a condition word or a digit
        notice(
            "(a) A statement that households with an elderly member are exempt "
            "from the gross income test;",
            "(b) An explanation of how to reapply.",
        ),
        notice(
            "(a) A statement that the household is ineligible because its "
            "resources exceed the limit;",
            "(b) An explanation of how to reapply.",
        ),
        notice(
            "(a) A statement that benefits end on the last day of the "
            "certification period;",
            "(b) An explanation of how to reapply.",
        ),
    ],
)
def test_a_notice_contents_list_without_a_value_needs_a_decision(body):
    record = regulation(body)
    assert facts(record) == (uc.NEEDS_DECISION, None, "notice_contents")
    assert record.items == len(body.splitlines()) - 1
    assert record.proof_inputs_sha256 is not None


@pytest.mark.parametrize(
    "item",
    [
        "(b) A statement that a hearing may be requested within 90 days.",
        "(b) A statement that the household must report within thirty days.",
        "(b) A statement that the benefit is $50.",
        "(b) A statement that the benefit is reduced by 10 percent.",
        "(b) A statement that the notice is mailed each October.",
        "(b) A statement that both members must sign.",
        # a number after a citation is not part of the citation
        "(b) A statement that a hearing may be requested under § 273.15(g), 90 "
        "days after the notice.",
        "(b) A statement that a hearing may be requested within 7 C.F.R. "
        "273.15(g), 90 days.",
    ],
)
def test_a_notice_contents_list_with_a_value_stays_encode(item):
    record = regulation(notice("(a) A statement that the case is closed;", item))
    assert (record.status, record.unit_class) == (uc.ENCODE, None)
    assert record.suspected_class == "notice_contents"


@pytest.mark.parametrize(
    "body",
    [
        # an item that is not a statement or an explanation the notice gives
        notice("(a) The benefit amount of the household;", "(b) An explanation."),
        # items out of sequence, or one item only
        notice("(a) A statement that the case is closed;", "(c) An explanation."),
        notice("(a) A statement that the case is closed."),
        # a lead-in that does not name a notice
        "The agency must keep a case record that includes the following "
        "information:\n(a) A statement that the case is closed;\n"
        "(b) An explanation of how to reapply.\n",
        # a sentence after the list
        notice(
            "(a) A statement that the case is closed;",
            "(b) An explanation of how to reapply.",
            "The household is eligible if it reapplies.",
        ),
        # punctuation that does not close the list
        notice(
            "(a) A statement that the case is closed.",
            "(b) An explanation of how to reapply.",
        ),
    ],
)
def test_a_text_that_is_not_the_notice_form_is_encode(body):
    assert facts(regulation(body)) == (uc.ENCODE, None, None)


def test_a_procedure_paragraph_with_an_eligibility_condition_stays_encode():
    record = regulation(
        "The agency must process the application and send the notice. A "
        "household is eligible only if every member is a resident."
    )
    assert facts(record) == (uc.ENCODE, None, None)


def test_a_procedure_without_a_value_or_a_condition_is_not_routed_by_absence():
    # No positive form, so no class: the absence of a value proves nothing.
    record = regulation("The agency must send the notice to the household.")
    assert facts(record) == (uc.ENCODE, None, None)


def test_the_notice_form_is_read_on_a_us_path_only():
    body = notice(
        "(a) A statement that the case is closed;", "(b) An explanation of it."
    )
    assert uc.classify_unit("ca/regulation/1/2", body).status == uc.ENCODE


def test_an_unread_notice_list_is_encode(monkeypatch):
    monkeypatch.setattr(uc, "_computation_evidence", lambda *args: None)
    body = notice(
        "(a) A statement that the case is closed;", "(b) An explanation of it."
    )
    record = regulation(body)
    assert record.status == uc.ENCODE
    assert "cannot read" in record.reason


# -- worked_example: a block that is wholly an example ----------------------------
#
# The form was tried as an exclusion class and refused: a rule value or a
# rule sentence can sit in a sentence that names a person. A block with a
# value stays encode with the suspicion recorded.

EXAMPLE = (
    "1) Ann applies for herself and her son Ben. Ben is disqualified. "
    "Ann earns $800 per month, which is the income for Ann. "
    "The $800 is divided by 2, which equals $400. "
    "The total countable income is $400."
)
WHOLLY = "Every sentence names one of the example's persons"


def example(body: str, heading: str | None = "Examples"):
    return classify(body, heading)


@pytest.mark.parametrize(
    "body, heading",
    [
        (EXAMPLE, "Examples"),
        (EXAMPLE, "Example 2: Prorated income"),
        (EXAMPLE, "B. Examples"),
        # the block marks itself, under any heading
        ("Example: " + EXAMPLE[3:], "Income"),
        # honorific names and a checked sum
        (
            "Mr. H earns $910 a month. Mrs. H earns $600 for her own work. Mr. H "
            "and Mrs. H have $1,510 in total ($910 + $600 = $1,510).",
            "Example 1: Income",
        ),
        # a rule value inside a sentence that names a person is not excluded
        (
            "1) Ann earns $800 for her work. Ann's income is below the limit, so "
            "Ann is eligible; the gross limit for Ann's size is $2,152.",
            "Examples",
        ),
    ],
)
def test_a_block_that_is_wholly_an_example_with_a_value_stays_encode(body, heading):
    record = example(body, heading)
    assert facts(record) == (uc.ENCODE, None, "worked_example")
    assert record.reason.startswith(WHOLLY)
    assert record.items >= 2
    assert record.proof_inputs_sha256 is not None


def test_a_wholly_named_example_without_a_value_needs_a_decision():
    record = example("Ann moves out of her home. Ben stays, and Ann visits Ben.")
    assert facts(record) == (uc.NEEDS_DECISION, None, "worked_example")
    assert record.reason.startswith(WHOLLY)


@pytest.mark.parametrize(
    "extra",
    [
        # a rule sentence with its own value
        " The standard deduction is $198.",
        # a rule sentence without a value
        " Income of a disqualified member is prorated.",
        # a figure the example does not account for
        " The $400 is reduced by $35.",
        # a pronoun is not a name: the sentence is not anchored
        " She also receives $50.",
    ],
)
def test_an_example_with_a_rule_sentence_is_not_wholly_an_example(extra):
    record = example(EXAMPLE + extra)
    assert (record.status, record.unit_class) == (uc.ENCODE, None)
    assert not record.reason.startswith(WHOLLY)


def test_an_example_with_a_condition_is_not_wholly_an_example():
    record = example(EXAMPLE + " If Ben moves out, Ann is the only member.")
    assert record.status == uc.ENCODE
    assert "condition" in record.reason


def test_an_example_with_an_imperative_operation_is_not_wholly_an_example():
    record = example(EXAMPLE + " Divide the $800 by 2.")
    assert record.status == uc.ENCODE
    assert "imperative" in record.reason


@pytest.mark.parametrize(
    "body",
    [
        # a generic household is not a named person
        "A household of 3 with $1,000 of income receives $291.",
        # a capitalized word after a determiner is not a name
        "The State agency counts $500. The State agency divides the $500 by 2.",
        # a name needs two occurrences, one inside a sentence
        "Ann earns $800 for her work. The $800 is divided by 2, which equals $400.",
        # place and program words: no personal pronoun
        "Medicaid limits income to $1,500 a month for a household of 3. "
        "Households above the limit lose Medicaid.",
        "Texas counts $300 of resources. Applicants in Texas keep $2,750.",
    ],
)
def test_a_block_without_named_persons_is_not_wholly_an_example(body):
    record = example(body, "Example")
    assert record.status == uc.ENCODE
    assert not record.reason.startswith(WHOLLY)


@pytest.mark.parametrize("heading", ["Policy", "Examples of verification", None])
def test_a_block_without_an_example_marker_is_not_read_as_one(heading):
    record = example(EXAMPLE, heading)
    # the older heading signal may still name a suspicion; the form does not
    assert (record.status, record.unit_class) == (uc.ENCODE, None)
    assert not record.reason.startswith(WHOLLY)


def test_a_worked_example_record_binds_its_names():
    first = example(EXAMPLE)
    renamed = example(EXAMPLE.replace("Ben", "Cal"))
    assert first.proof_inputs_sha256 != renamed.proof_inputs_sha256


def test_a_worked_example_is_read_on_a_us_path_only():
    record = uc.classify_unit("ca/manual/a/1", EXAMPLE, heading="Examples")
    assert not record.reason.startswith(WHOLLY)


def test_the_new_forms_never_exclude():
    assert "worked_example" not in uc.STRUCTURAL_CLASSES
    assert "notice_contents" not in uc.STRUCTURAL_CLASSES
    assert "no_computation" not in uc.STRUCTURAL_CLASSES


# -- record -----------------------------------------------------------------------


def test_record_binds_the_text_hash():
    first = classify("(Reserved)", "x (Reserved)")
    second = classify("(Reserved) ", "x (Reserved)")
    assert first.source_sha256 == uc.source_sha256("(Reserved)")
    assert first.source_sha256 != second.source_sha256


def test_record_binds_the_heading_and_the_rules_version():
    first = classify("(Reserved)", "10:87-3.19 (Reserved)").to_dict()
    second = classify("(Reserved)", "10:87-3.20 (Reserved)").to_dict()
    assert first["heading_sha256"] == uc.source_sha256("10:87-3.19 (Reserved)")
    assert first["heading_sha256"] != second["heading_sha256"]
    assert first["proof_inputs_sha256"] != second["proof_inputs_sha256"]
    assert first["rules_version"] == uc.RULES_VERSION


def test_record_binds_the_release_headings_the_proof_read():
    body = "• SI 01130.601 Dedicated accounts"
    first = references(body)
    longer = {"SI 01130.601": ["POMS SI 01130.601: Dedicated accounts and trusts"]}
    second = references(body, headings=lambda key: longer.get(key, ()))
    assert first.status == second.status == uc.EXCLUDED
    assert first.proof_inputs_sha256 != second.proof_inputs_sha256
    assert classify("Plain rule text applies.").proof_inputs_sha256 is None


def test_class_is_set_only_for_an_excluded_unit():
    decision = classify("Income Limits", "Income Limits").to_dict()
    assert decision["status"] == uc.NEEDS_DECISION
    assert decision["class"] is None and decision["decided_by"] is None
    assert decision["suspected_class"] == "heading_only"
    encode = classify("The limit is $5.", "Purpose").to_dict()
    assert encode["class"] is None and encode["suspected_class"] == "purpose_or_scope"


@pytest.mark.parametrize(
    "status, unit_class, suspected",
    [
        (uc.EXCLUDED, "heading_only", None),  # a judgment class cannot exclude
        (uc.EXCLUDED, None, None),
        (uc.EXCLUDED, "reserved_section", "glossary"),
        (uc.NEEDS_DECISION, "glossary", "glossary"),  # no class on a decision
        (uc.NEEDS_DECISION, None, None),
        (uc.NEEDS_DECISION, None, "reserved_section"),
        (uc.ENCODE, "blank_page", None),
        ("done", None, None),
    ],
)
def test_a_record_that_breaks_the_status_rules_cannot_be_built(
    status, unit_class, suspected
):
    with pytest.raises(ValueError):
        uc.UnitClassification(
            PATH, "0" * 64, status, unit_class, "r", False, suspected_class=suspected
        )


def test_structural_and_judgment_classes_do_not_overlap():
    assert not set(uc.JUDGMENT_CLASSES) & set(uc.STRUCTURAL_CLASSES)
    assert "heading_only" in uc.JUDGMENT_CLASSES
    assert "heading_only" not in uc.STRUCTURAL_CLASSES


def _write(tmp_path, rows):
    path = tmp_path / "p.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


def test_classify_rows_uses_scope_headings_and_bodyless_rows(tmp_path):
    rows = [
        {
            "citation_path": "us/manual/ssa/poms/si/01130.600/block-14",
            "heading": "E. References",
            "body": "• SI 01130.601 Dedicated accounts",
        },
        {
            "citation_path": "us/manual/ssa/poms/si/01130.600/block-2",
            "heading": "Shelter",
            "body": "The shelter deduction is $672.",
        },
        # the referenced section: a row without a body holds its heading
        {
            "citation_path": "us/manual/ssa/poms/si/01130.601",
            "heading": "POMS SI 01130.601: Dedicated accounts",
            "body": None,
        },
        {
            "citation_path": "us/manual/ssa/poms/si/01130.601/block-1",
            "heading": "A. Policy",
            "body": "A dedicated account is an excluded resource.",
        },
        {
            "citation_path": "us/manual/ssa/poms/si/02000.001/block-1",
            "heading": "Other",
            "body": "Other",
        },
    ]
    path = _write(tmp_path, rows)
    scope = ["us/manual/ssa/poms/si/01130.600", "us/manual/ssa/poms/si/01130.601"]
    records = uc.classify_rows(
        list(uc.read_provision_rows([path])),
        scope_prefixes=scope,
        headings=uc.read_headings([path]),
    )
    assert [(r.citation_path.rsplit("/", 1)[1], r.status) for r in records] == [
        ("block-14", uc.EXCLUDED),
        ("block-2", uc.ENCODE),
        ("block-1", uc.ENCODE),
    ]
    summary = uc.summarize(records)
    assert summary["units"] == 3
    assert summary["excluded_by_class"] == {"reference_list": 1}
    assert summary["needs_decision_by_suspected_class"] == {}
    # without the bodyless row's heading there is no proof
    unproven = uc.classify_rows(
        list(uc.read_provision_rows([path])),
        scope_prefixes=scope,
    )
    assert unproven[0].status == uc.NEEDS_DECISION


def _reference_rows(
    *, named_body, named_heading="POMS SI 01130.601: Dedicated accounts"
):
    return [
        uc.CorpusRow(
            "us/manual/ssa/poms/si/01130.600/block-14",
            "E. References",
            "• SI 01130.601 Dedicated accounts",
        ),
        *(
            [
                uc.CorpusRow(
                    "us/manual/ssa/poms/si/01130.601/block-1", "A. Policy", named_body
                )
            ]
            if named_body
            else []
        ),
    ], {"us/manual/ssa/poms/si/01130.601": named_heading}


def test_a_pointer_to_a_unit_without_body_text_is_not_excluded():
    rows, headings = _reference_rows(named_body="A dedicated account is excluded.")
    assert uc.classify_rows(rows, headings=headings)[0].status == uc.EXCLUDED
    # the release holds the heading of the named section and no text under it
    rows, headings = _reference_rows(named_body=None)
    record = uc.classify_rows(rows, headings=headings)[0]
    assert facts(record) == (uc.NEEDS_DECISION, None, "citation_list")


def test_a_title_proven_by_a_unit_heading_needs_that_unit_to_have_text():
    section = "us/manual/ssa/poms/si/01130.601"
    references_row = uc.CorpusRow(
        "us/manual/ssa/poms/si/01130.600/block-14",
        "E. References",
        "• SI 01130.601 Dedicated accounts",
    )
    other = uc.CorpusRow(f"{section}/block-2", "B. Procedure", "Verify the account.")
    headings = {section: "POMS SI 01130.601: Accounts"}
    named = uc.CorpusRow(
        f"{section}/block-1", "A. Dedicated accounts", "The account is excluded."
    )
    proven = uc.classify_rows([references_row, named, other], headings=headings)
    assert proven[0].status == uc.EXCLUDED
    # the unit whose heading is the title has no text; its section has
    bodyless = {**headings, f"{section}/block-1": "A. Dedicated accounts"}
    record = uc.classify_rows([references_row, other], headings=bodyless)[0]
    assert facts(record) == (uc.NEEDS_DECISION, None, "citation_list")


def test_a_pointer_to_a_unit_outside_the_scope_is_not_excluded():
    rows, headings = _reference_rows(named_body="A dedicated account is excluded.")
    both = ["us/manual/ssa/poms/si/01130.600", "us/manual/ssa/poms/si/01130.601"]
    assert (
        uc.classify_rows(rows, scope_prefixes=both, headings=headings)[0].status
        == uc.EXCLUDED
    )
    # the named section gets no record in this document: no proof
    record = uc.classify_rows(rows, scope_prefixes=both[:1], headings=headings)[0]
    assert facts(record) == (uc.NEEDS_DECISION, None, "citation_list")


def test_a_navigation_item_must_name_a_sibling_in_scope():
    parent = "us-xx/manual/agency/handbook/utilities"
    rows = [
        uc.CorpusRow(f"{parent}/block-1", "Utility Types", NAVIGATION),
        uc.CorpusRow(f"{parent}/block-2", "Coal", "Coal is an allowable expense."),
        uc.CorpusRow(f"{parent}/block-3", "Oil", "Oil is an allowable expense."),
        uc.CorpusRow(f"{parent}/block-4", "Water", "Water is an allowable expense."),
    ]
    assert uc.classify_rows(rows)[0].status == uc.EXCLUDED
    assert uc.classify_rows(rows, scope_prefixes=[parent])[0].status == uc.EXCLUDED
    # only the list itself is in scope: its siblings get no record here
    alone = uc.classify_rows(rows, scope_prefixes=[f"{parent}/block-1"])
    assert [record.status for record in alone] == [uc.ENCODE]


def test_summary_never_counts_a_decision_as_a_class():
    records = [
        classify("Income Limits", "Income Limits"),
        classify("(Reserved)", "x"),
    ]
    summary = uc.summarize(records)
    assert summary["excluded_by_class"] == {"reserved_section": 1}
    assert summary["needs_decision_by_suspected_class"] == {"heading_only": 1}


def test_duplicate_rows_are_read_once_and_a_conflict_is_refused():
    row = uc.CorpusRow("us-xx/manual/a/1", "X", "(Reserved)")
    assert len(uc.classify_rows([row, row])) == 1
    with pytest.raises(ValueError):
        uc.classify_rows([row, uc.CorpusRow("us-xx/manual/a/1", "X", "A rule.")])


def test_a_document_record_names_its_release():
    with pytest.raises(ValueError):
        uc.document_record("d", [], release="")


def test_command_writes_a_record(tmp_path, capsys):
    path = _write(
        tmp_path,
        [
            {
                "citation_path": "us-xx/manual/a/1",
                "heading": "X (Reserved)",
                "body": "(Reserved)",
            },
            {"citation_path": "us-xx/manual/a", "heading": "Chapter", "body": None},
        ],
    )
    out = tmp_path / "record.json"
    arguments = [str(path), "--document", "us-xx/manual/a", "--out", str(out)]
    with pytest.raises(SystemExit):
        uc.main(arguments)  # the release is required
    assert uc.main([*arguments, "--release", "r1"]) == 0
    record = json.loads(out.read_text(encoding="utf-8"))
    assert record["schema"] == uc.SCHEMA
    assert record["rules_version"] == uc.RULES_VERSION
    assert record["corpus_release"] == "r1"
    assert record["rows_without_body"] == 1
    unit = record["units"][0]
    assert unit["class"] == "reserved_section"
    assert unit["decided_by"] == "structure"
    assert unit["heading_sha256"] and unit["proof_inputs_sha256"]
