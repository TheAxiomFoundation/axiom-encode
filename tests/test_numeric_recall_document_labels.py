"""Labels of a document leave numeric recall when the module does not use them.

All source text is synthetic, but for the two real sentences of ``REAL_VALUES``.
"""

from __future__ import annotations

import functools
import time

import pytest

from axiom_encode.harness import numeric_recall_document_labels as forms
from axiom_encode.harness import running_header_witness as witness
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.validator_pipeline import (
    extract_typed_numeric_inventory_occurrences_from_text,
)

PAGE = "us-zz/manual/agency/handbook/page-40"
NO_RULES = "format: rulespec/v1\nrules: []\n"
CLAUSE = "The household must sign the form."
NEXT = "A worker keeps the signed form."
HEADING = f"The form is signed. C. Joint Application Procedure 1. {CLAUSE}"


def _module(formula: object, *, key: str = "formula") -> str:
    return (
        "format: rulespec/v1\nrules:\n  - name: a\n    kind: derived\n    versions:\n"
        f"      - effective_from: '2025-01-01'\n        {key}: {formula}\n"
    )


def _demanded(source, content=NO_RULES, citation=PAGE, pages=None) -> list[float]:
    with witness.document_pages_scope(lambda _citation: pages):
        return sorted(
            float(item.value)
            for item in sc.complete_source_numeric_recall_occurrences(
                source,
                corpus_citation_path=citation,
                extract_numeric_occurrences=functools.partial(
                    extract_typed_numeric_inventory_occurrences_from_text,
                    profile="legacy",
                ),
                rulespec_content=content,
            )
        )


@pytest.mark.parametrize(
    ("source", "value"),
    [
        (HEADING, 1),
        (f"A. Telephonic Signature 1. {CLAUSE}", 1),
        (f"It ends\nA. Telephonic Signature 1. {CLAUSE}", 1),
        (f"1.14 Notices A. Notice for Mass Changes 1. {CLAUSE}", 1),
        (f"It ends; B. Income of the SSI/SNAP Household 1. {CLAUSE}", 1),
        ("See Table 25.2.a, Treatment of Assets.", 25.2),
        ("Table 25.5 .b. Verification Chart", 25.5),
        ("the Act, 42 U.S.C. Chapter 7, when it applies", 42),
        ("A provision in 11 U.S.C. Section 1301 applies", 11),
        ("a public institution in 42 CFR section 435.1010", 42),
        ("a public institution (42 CFR Part 435)", 42),
    ],
)
def test_the_label_leaves_when_the_module_does_not_use_it(source, value):
    assert value not in _demanded(source)
    # Without a module, in another country, and when the module uses the number.
    assert value in _demanded(source, None)
    assert value in _demanded(source, "rules: [")
    assert value in _demanded(source, "rules: none")
    assert value in _demanded(source, _module(value))
    assert value in _demanded(source, _module(f"count(members) >= {value}"))
    assert value in _demanded(source, _module(f"{{{value}: 100}}", key="values"))
    assert value not in _demanded(source, _module("person_age_71 >= 717.5"))


def test_a_number_that_the_module_writes_with_a_group_mark_counts():
    assert forms._module_numbers(_module("'1,042 + 2_000'")) == {1042, 2000}
    assert forms._module_numbers(_module("true")) == frozenset()


#: Two real values that look like a label: 7 U.S.C. 2015(e)(8) and a Utah manual page.
REAL_VALUES = [
    ("a parent of a dependent child under age 12. The household is eligible.", 12),
    ("Prorate the payment by dividing the total amount by 12. See the policy.", 12),
]


@pytest.mark.parametrize(
    ("source", "value"),
    [
        *REAL_VALUES,
        # The heading names a quantity or a key, is no title, or has no letter.
        (f"It ends. C. Household Size 1. {CLAUSE}", 1),
        (f"It ends. C. Income Tiers 1. {CLAUSE}", 1),
        (f"It ends. C. Number of Persons in the Home for Rent 1. {CLAUSE}", 1),
        (f"It ends. C. Household Size and the Grant Paid 1. {CLAUSE}", 1),
        (f"It ends. C. Households With Less Than 1. {CLAUSE}", 1),
        (f"It ends. C. the household counts 1. {CLAUSE}", 1),
        (f"It ends. Joint Application Procedure 1. {CLAUSE}", 1),
        (f"the class C. Joint Application Procedure 1. {CLAUSE}", 1),
        # Another number, and an item that is no clause or that a number opens.
        (f"It ends. C. Joint Application Procedure 3. {CLAUSE}", 3),
        ("It ends. C. Joint Application Procedure 1. Individual.", 1),
        ("It ends. C. Joint Application Procedure 1. First violation of the rule.", 1),
        (
            "It ends. C. Joint Application Procedure 1. Up to thirty days of benefits.",
            1,
        ),
        ("It ends. C. Joint Application Procedure 1. one of the four forms.", 1),
        # No letter behind the table number, and no named division.
        ("Table 25.2 Treatment of Assets", 25.2),
        ("Table 25.2. a household has assets", 25.2),
        ("Table 25.2.a household has assets", 25.2),
        ("the household has 42 U.S. citizens in chapter 7", 42),
        # A count in front of a citation, no such title, a unit word behind it.
        ("At least 7 CFR Part 273 applies.", 7),
        ("in 5 to 7 CFR Part 273 applies", 7),
        ("in 55 U.S.C. Chapter 7", 55),
        ("in 51 CFR Part 273", 51),
        ("under 5 U.S.C. Chapter 85 dollars are paid", 5),
    ],
)
def test_a_look_alike_keeps_its_demand(source, value):
    before = _demanded(source, None)
    assert _demanded(source) == before
    if (source, value) in REAL_VALUES or value in (1, 3):
        assert value in before


HEAD = "ESA Policy Manual"


def _pages(offset: int = -16, head: str = HEAD, count: int = 9) -> dict[int, str]:
    first = 36
    return {
        page: f"{head} {page + offset} Nonfinancial Eligibility. The rule goes on."
        for page in range(first, first + count)
    }


def test_the_page_counter_behind_a_repeated_head_leaves():
    source = f"{HEAD} 24 Nonfinancial Eligibility. The rule goes on."
    assert _demanded(source, pages=_pages()) == []
    assert _demanded(source, _module("x >= 24"), pages=_pages()) == [24]
    # Four other pages prove it, three do not, and no pages prove nothing.
    assert _demanded(source, pages=_pages(count=4)) == []
    assert _demanded(source, pages=_pages(count=3)) == [24]
    assert _demanded(source) == [24]


@pytest.mark.parametrize(
    "head",
    [
        "Household Size",
        "Household Size Monthly Allotment Table For Homes",
        "Basic Allotment Household Size",
        "Income Tier",
        "Benefit Month",
    ],
)
def test_a_schedule_key_that_goes_up_with_the_page_keeps_its_demand(head):
    source = f"{head} 24 The table lists the amounts."
    assert _demanded(source, pages=_pages(head=head)) == [24]


@pytest.mark.parametrize(
    ("source", "pages"),
    [
        # Another distance to the page of the path, another head, no head.
        (f"{HEAD} 24 Nonfinancial Eligibility.", _pages(offset=-15)),
        (f"{HEAD} 24 Nonfinancial Eligibility.", _pages(head="Another Policy Manual")),
        (
            "24 Nonfinancial Eligibility.",
            {page: str(page - 16) for page in range(30, 50)},
        ),
        # The same value on each page: an amount that a repeated form prints.
        (
            "Standard Deduction Amount 24 The household",
            {
                page: "Standard Deduction Amount 24 The household"
                for page in range(30, 50)
            },
        ),
        # The number does not stand first.
        ("ESA Policy Manual The limit is 24 for all.", _pages()),
    ],
)
def test_a_first_number_without_that_proof_keeps_its_demand(source, pages):
    assert _demanded(source, pages=pages) == [24]


def test_a_unit_outside_the_us_is_read_as_before():
    assert forms.document_label_discharges(HEADING, NO_RULES, corpus_citation_path=PAGE)
    assert not forms.document_label_discharges(
        HEADING, NO_RULES, corpus_citation_path="nz/manual/agency/page-40"
    )


def test_the_older_rules_do_not_read_a_module():
    source = "Office Rules 1. Read the form. 2. Sign the form. 3. Send the form."
    assert _demanded(source, None) == _demanded(source, _module("x >= 1"))


def test_odd_modules_are_read():
    assert forms._module_numbers(_module("1" + "0" * 400)) == {float("inf")}
    loop = "rules: &r\n  - versions:\n      - formula: *r\n        values: {1: 2}\n"
    assert forms._module_numbers(loop) == {1, 2}


def test_long_texts_are_read_fast():
    started = time.monotonic()
    for source in (
        "A. " + "Word " * 20_000 + "1. The household must sign it.",
        "C. Rules 1. " * 2_000,
        "1.1 " * 20_000,
        "Table " + " " * 50_000,
        f"It ends. 1. {CLAUSE} " * 100,
        "C. Rules" + " " * 50_000 + "1. The household must sign it.",
    ):
        forms.document_label_discharges(source, NO_RULES, corpus_citation_path=PAGE)
    assert time.monotonic() - started < 10
