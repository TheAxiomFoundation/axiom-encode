"""Unit classification: structure excludes, a signal routes, a value encodes."""

from __future__ import annotations

import json

import pytest

from axiom_encode import unit_classification as uc

PATH = "us-xx/manual/agency/handbook/100/block-1"


def classify(body: str, heading: str | None = None, siblings=()):
    return uc.classify_unit(
        PATH, body, heading=heading, sibling_headings=list(siblings)
    )


# -- structural exclusions and their known-bad twins ----------------------------


@pytest.mark.parametrize(
    "body, heading",
    [
        ("(Reserved)", "10:87-3.19 (Reserved)"),
        ("[Reserved]", "Section 12"),
        ("Repealed.", "65A-1.204"),
        ("10:87-3.19 (Reserved)", "10:87-3.19"),
    ],
)
def test_reserved_marker_is_excluded(body, heading):
    record = classify(body, heading)
    assert (record.status, record.unit_class) == (uc.EXCLUDED, "reserved_section")


@pytest.mark.parametrize(
    "body",
    [
        "(Reserved) Households that received benefits before repeal keep them.",
        "Repealed effective 10/1/2025. The limit is $2,750 until then.",
        "Reserved for households of eight or more.",
    ],
)
def test_reserved_marker_with_other_text_is_not_excluded(body):
    assert classify(body, "10:87-3.19 (Reserved)").status != uc.EXCLUDED


@pytest.mark.parametrize(
    "body, heading",
    [
        ("Income Limits", "Income Limits"),
        ("B. Income Limits", "Income Limits"),
        ("Income Limits", "273.9 Income Limits"),
    ],
)
def test_text_that_only_repeats_its_heading_is_excluded(body, heading):
    record = classify(body, heading)
    assert (record.status, record.unit_class) == (uc.EXCLUDED, "heading_only")


@pytest.mark.parametrize(
    "body, heading",
    [
        # one added word
        ("Income Limits apply", "Income Limits"),
        # the heading itself prints an amount
        ("Maximum allotment $291", "Maximum allotment $291"),
        ("Gross income limit 130 percent", "Gross income limit 130 percent"),
        # two leading tokens differ
        ("Part B Income Limits", "Income Limits"),
        # the leading token is a word, not a designator
        ("Net Income Limits", "Income Limits"),
    ],
)
def test_heading_with_more_or_with_a_value_is_not_excluded(body, heading):
    assert classify(body, heading).status == uc.ENCODE


def test_no_heading_gives_no_heading_only_proof():
    assert classify("Income Limits", None).status == uc.ENCODE


def test_existing_proof_forms_are_reused():
    record = classify("This page intentionally left blank.")
    assert (record.status, record.unit_class) == (uc.EXCLUDED, "blank_page")


def test_reference_list_with_short_titles_is_excluded():
    body = "• SI 00830.500 Interest and dividends\n• SI 01130.601 Dedicated accounts"
    record = uc.classify_unit(
        "us/manual/ssa/poms/si/01130.600/block-14", body, heading="E. References"
    )
    assert (record.status, record.unit_class) == (uc.EXCLUDED, "reference_list")


def test_reference_item_as_long_as_a_sentence_needs_a_decision():
    # Seen in production: a reference title that restates the referenced rule.
    body = (
        "• SI 00830.500 Interest earned by funds excluded under this provision "
        "is not excluded from income under this provision\n"
        "• SI 01130.601 Dedicated accounts"
    )
    record = uc.classify_unit(
        "us/manual/ssa/poms/si/01130.600/block-14", body, heading="E. References"
    )
    assert (record.status, record.unit_class) == (uc.NEEDS_DECISION, "citation_list")


# -- signals route, they never exclude ------------------------------------------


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
    record = classify(body, heading)
    assert (record.status, record.unit_class) == (uc.NEEDS_DECISION, suspected)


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
    ],
)
def test_a_signal_with_an_amount_goes_to_encode(body, heading):
    record = classify(body, heading)
    assert record.status == uc.ENCODE
    assert record.suspected_class is not None


def test_plain_rule_text_is_encode_with_no_suspicion():
    record = classify(
        "A household is eligible when its gross income is at or below the limit.",
        "Eligibility",
    )
    assert (record.status, record.unit_class, record.suspected_class) == (
        uc.ENCODE,
        None,
        None,
    )


def test_heading_word_inside_a_longer_heading_does_not_route():
    # `Purpose` must be the whole heading; a heading that contains it is a topic.
    assert (
        classify(
            "Loans for an educational purpose are excluded.", "Purpose of a loan"
        ).status
        == uc.ENCODE
    )


# -- guards ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "body, expected",
    [
        ("Page 12 Chapter 3 (10/2024)", False),
        ("Revised 01/15/2025", False),
        ("The limit is 130", True),
        ("Up to $50", True),
        ("twenty percent", True),
    ],
)
def test_prints_amount(body, expected):
    assert uc.prints_amount(body) is expected


def test_value_signal_is_wide():
    assert uc.has_value_signal("two members")
    assert not uc.has_value_signal("See the following for more information")


# -- record -----------------------------------------------------------------------


def test_record_binds_the_text_hash():
    first = classify("(Reserved)", "x (Reserved)")
    second = classify("(Reserved) ", "x (Reserved)")
    assert first.source_sha256 == uc.source_sha256("(Reserved)")
    assert first.source_sha256 != second.source_sha256


def test_classify_rows_uses_scope_and_sibling_headings(tmp_path):
    rows = [
        {
            "citation_path": "us-xx/manual/a/1",
            "heading": "Deductions",
            "body": "Deductions",
        },
        {
            "citation_path": "us-xx/manual/a/2",
            "heading": "Shelter",
            "body": "The shelter deduction is $672.",
        },
        {"citation_path": "us-xx/manual/b/1", "heading": "Other", "body": "Other"},
        {"citation_path": "us-xx/manual/a", "heading": "Chapter", "body": None},
    ]
    path = tmp_path / "p.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    records = uc.classify_rows(
        list(uc.read_provision_rows([path])), scope_prefixes=["us-xx/manual/a"]
    )
    assert [(r.citation_path, r.status) for r in records] == [
        ("us-xx/manual/a/1", uc.EXCLUDED),
        ("us-xx/manual/a/2", uc.ENCODE),
    ]
    summary = uc.summarize(records)
    assert summary["units"] == 2 and summary[uc.EXCLUDED] == 1


def test_command_writes_a_record(tmp_path, capsys):
    path = tmp_path / "p.jsonl"
    path.write_text(
        json.dumps(
            {
                "citation_path": "us-xx/manual/a/1",
                "heading": "X (Reserved)",
                "body": "(Reserved)",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "record.json"
    assert (
        uc.main(
            [
                str(path),
                "--document",
                "us-xx/manual/a",
                "--release",
                "r1",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    record = json.loads(out.read_text(encoding="utf-8"))
    assert record["schema"] == uc.SCHEMA
    assert record["corpus_release"] == "r1"
    assert record["units"][0]["class"] == "reserved_section"
    assert record["units"][0]["decided_by"] == "structure"


def test_judgment_classes_are_never_an_exclusion_class():
    assert not set(uc.JUDGMENT_CLASSES) & set(uc.STRUCTURAL_CLASSES)
