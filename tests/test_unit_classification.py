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
            "citation_path": "us/manual/ssa/poms/si/02000.001/block-1",
            "heading": "Other",
            "body": "Other",
        },
    ]
    path = _write(tmp_path, rows)
    records = uc.classify_rows(
        list(uc.read_provision_rows([path])),
        scope_prefixes=["us/manual/ssa/poms/si/01130.600"],
        headings=uc.read_headings([path]),
    )
    assert [(r.citation_path.rsplit("/", 1)[1], r.status) for r in records] == [
        ("block-14", uc.EXCLUDED),
        ("block-2", uc.ENCODE),
    ]
    summary = uc.summarize(records)
    assert summary["units"] == 2
    assert summary["excluded_by_class"] == {"reference_list": 1}
    assert summary["needs_decision_by_suspected_class"] == {}
    # without the bodyless row's heading there is no proof
    unproven = uc.classify_rows(
        list(uc.read_provision_rows([path])),
        scope_prefixes=["us/manual/ssa/poms/si/01130.600"],
    )
    assert unproven[0].status == uc.NEEDS_DECISION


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
