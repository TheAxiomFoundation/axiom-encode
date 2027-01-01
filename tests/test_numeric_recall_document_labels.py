"""Labels of a document leave numeric recall when the module does not use them.

All source text is synthetic, but for the two real sentences of ``REAL_VALUES``.
"""

from __future__ import annotations

import functools
import re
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


def test_a_label_behind_a_sentence_leaves():
    first = f"The rules are in this part. 1. {CLAUSE}"
    assert _demanded(first, None) == [1]
    assert _demanded(first) == []
    assert _demanded(first, _module("x >= 1")) == [1]
    # A label above 1 needs the label before it: in the unit ...
    pair = f"{first} The form is long. 2. {NEXT}"
    assert _demanded(pair) == []
    assert _demanded(pair, _module("x >= 2")) == [2]
    assert _demanded(f"{HEADING} 2. {NEXT}") == []
    # ... or as the last label of the page before.
    second = f"The form is long; and 2. {CLAUSE}"
    before = {39: f"3. {CLAUSE} 1. {CLAUSE}", 38: f"1. {CLAUSE}"}
    assert _demanded(second, pages=before) == []
    for pages in (None, {}, {41: before[39]}, {38: before[39]}, {39: f"2. {CLAUSE}"}):
        assert _demanded(second, pages=pages) == [2]


@pytest.mark.parametrize(
    "lead",
    [
        # The quantity or the key stands early in the sentence.
        "The rules below apply by the number of children in the home.",
        "These rules vary with the number of people who work outside the home.",
        "The rules below depend on how many work outside.",
        "The household size sets the benefit for the home.",
        "Count the parents in the home.",
        "The rules below depend on how\nmany work outside.",
        "These rules apply to a couple who live in the home.",
        # A conjunction, an abbreviation or a short piece ends no sentence.
        "The benefit varies by the number of children in the home; and",
        "The rules depend on how many work; or",
        "The number of children in the U.S. home sets the rule.",
        "The number of children in St. Louis sets the rule for all.",
        "The number of children under sec. 5 sets the rule for all.",
        "The number of children, e.g. TANF children, sets the rule for all.",
        "The rules apply by the number of children in the home. See below.",
        # The same, far in front of the label, and a sentence too long to be read.
        "The number of children sets the rule, "
        + "as the office says, " * 20
        + "here.",
        "The office reads the rules " + "as the office says, " * 60 + "here.",
    ],
)
def test_a_sentence_with_a_quantity_opens_no_list(lead):
    pair = f"1. {CLAUSE} 2. {NEXT}"
    assert _demanded(f"{lead} {pair}") == [1, 2]
    assert _demanded(f"The rules are in this part. {pair}") == []


@pytest.mark.parametrize(
    "header", ["", "Agency Handbook\n", "Page 40.\n", "5.2. Benefits\n"]
)
def test_a_list_at_the_top_of_a_page_is_read_with_the_page_before(header):
    page = f"{header}1. {CLAUSE} 2. {NEXT}"
    keyed = "It ends. The rules apply by the number of children in the home.{}"
    for foot in ("", "\n39"):
        assert 2 in _demanded(page, pages={39: keyed.format(foot)})
    assert 2 not in _demanded(page, pages={39: "The rules are in this part."})
    after = f"It ends. 3. {CLAUSE}"
    pages = {39: page, 38: keyed.format("")}
    assert _demanded(after, pages=pages) == [3]
    assert _demanded(after, pages={**pages, 38: "The rules are in this part."}) == []


@pytest.mark.parametrize("header", ["", "Agency Handbook\n"])
def test_a_sentence_that_crosses_the_page_is_read_whole(header):
    page = f"{header}home of the worker. 1. {CLAUSE} 2. {NEXT}"
    before = "It ends. The rules below apply by the {} in the"
    assert _demanded(page, pages={39: before.format("number of children")}) == [1, 2]
    assert _demanded(page, pages={39: before.format("worker")}) == []


def test_an_amount_inside_an_item_does_not_refuse_the_next_label():
    source = (
        "The rules are in this part. 1. The office takes $20 from the grant and signs "
        f"the form. 2. {NEXT}"
    )
    assert _demanded(source) == [20]


LADDER = (
    "1. The member is warned in writing. 2. A member loses benefits until compliance is "
    "shown. 3. This member is barred until the hearing ends. 4. No benefits go to the "
    "member again."
)


@pytest.mark.parametrize(
    "lead",
    [
        "Number of violations:",
        "Household size:",
        "Sanction by number of violations:",
        "Each violation has its own penalty.",
        "The benefit follows the household size.",
    ],
)
def test_no_label_of_a_keyed_ladder_leaves(lead):
    first, last = (f"{part}." for part in LADDER.rstrip(".").split(". 3. "))
    assert _demanded(f"{lead} {first}") == [1, 2]
    assert _demanded(f"The office acts as follows. {first}") == []
    # The ladder goes on on the next page.
    after = f"It ends. 3. {last}"
    assert _demanded(after, pages={39: f"{lead} {first}"}) == [3, 4]
    assert _demanded(after, pages={39: f"The office acts as follows. {first}"}) == []


FIRST, SECOND, THIRD, FOURTH = (
    f"{part.rstrip('.')}." for part in re.split(r"(?<=[.]) (?=[1-4][.])", LADDER)
)


@pytest.mark.parametrize(
    ("source", "kept"),
    [
        # The older rules drop the first label behind a bare heading.
        (f"Household Size {LADDER}", [1, 2, 3, 4]),
        (f"Number of Violations {LADDER}", [1, 2, 3, 4]),
        (f"Household Size Gross Income Net Income Allotment {LADDER}", [1, 2, 3, 4]),
        # A schedule key early in the lead of a later label.
        (f"The office acts. {FIRST} Size of the home for rent: {SECOND}", [1, 2]),
        (f"Number of violations on record for this member: {LADDER}", [1, 2, 3, 4]),
        # A nested list, a number in an item, an item that a number opens.
        (
            "Number of violations: 1. The member is warned as follows: 1. The worker "
            f"sends the letter. 2. A copy goes to the file. {SECOND} {THIRD} {FOURTH}",
            [2, 3, 4],
        ),
        (
            f"Number of violations: {FIRST} The rule is no. 7.5. 6. The office then "
            f"waits. {SECOND} {THIRD}",
            [2, 3],
        ),
        (
            "Household size: 1. The unit gets the small grant. 2. 40 dollars more go to "
            f"the unit. {THIRD} {FOURTH}",
            [3, 4],
        ),
        # A second lead inside the list.
        (
            "The office acts as follows. 1. The worker sends the letter. Number of "
            f"violations: {SECOND} {THIRD} {FOURTH}",
            [2, 3, 4],
        ),
        # No `1.` in front of the run.
        (f"It ends. {THIRD} {FOURTH}", [3, 4]),
    ],
)
def test_a_ladder_whose_run_is_cut_keeps_its_demand(source, kept):
    assert set(kept) <= set(_demanded(source))
    assert _demanded(source) == _demanded(source, None)


def test_a_label_behind_a_colon_has_no_proof_of_its_own():
    assert _demanded(f"It ends. {FIRST} The rule goes on: {SECOND}") == [2]


def test_a_list_is_read_back_to_the_page_that_opens_it():
    source = f"It ends. {FOURTH}"
    plain, keyed = "The office acts as follows.", "Number of violations:"

    def pages(lead, middle=f"It goes on. {THIRD}"):
        return {39: middle, 38: f"{lead} {FIRST} {SECOND}"}

    assert _demanded(source, pages=pages(plain)) == []
    assert _demanded(source, pages=pages(keyed)) == [4]
    assert _demanded(source, pages={39: f"It goes on. {THIRD}"}) == [4]
    assert _demanded(source, pages=pages(plain, "No list is on this page.")) == [4]
    # Page 39 ends in label 1, or a second list of this page has no `1.`.
    assert _demanded(source, pages={39: f"{plain} {FIRST}"}) == [4]
    assert _demanded(f"{source} It ends. 4. {NEXT}", pages=pages(plain)) == [4]
    # The lead ends page 37, the ladder opens page 38.
    far = {39: f"It goes on. {THIRD}", 38: f"{FIRST} {SECOND}", 37: "Household size:"}
    assert _demanded(source, pages=far) == [4]
    assert _demanded(source, pages={**far, 37: "It ends."}) == []
    # A list is read back over twelve pages.
    long = {40 - back: f"It goes on. {16 - back}. {NEXT}" for back in range(1, 13)}
    opened = f"{plain} 1. {CLAUSE} It is long. 2. {NEXT} It goes on. 3. {CLAUSE}"
    source = f"It ends. 16. {NEXT}"
    near = {**long, 28: f"{opened} It goes on. 4. {NEXT}"}
    assert _demanded(source, pages=near) == []
    assert _demanded(source, pages={**long, 27: opened}) == [16]
    # The lead alone ends the page before.
    source = f"{FIRST} {SECOND}"
    assert 2 in _demanded(source, pages={39: "It ends. Household size:"})
    assert 2 not in _demanded(source, pages={39: "It ends. The office acts."})


@pytest.mark.parametrize(
    "items",
    [
        # One word opens every item, one template, a number that counts the first word.
        "1. Disqualify for one year only. 2. Disqualify for a longer time.",
        "1. The unit gets the lower grant. 2. The unit gets the lower grant.",
        "1. Violation means the lower grant. 2. Violations mean no grant at all.",
        "1. Forms go to the office first. 2. Form letters go to the household.",
    ],
)
def test_no_label_of_a_schedule_of_like_items_leaves(items):
    source = f"The office acts as follows. {items}"
    assert _demanded(source) == _demanded(source, None) != []


@pytest.mark.parametrize(
    ("source", "value"),
    [
        # A real value directly behind a complete sentence.
        (f"The office keeps the form. 3. {CLAUSE}", 3),
        (f"1. {CLAUSE} The office keeps the form. 3. {NEXT}", 3),
        ("The size is as follows. 1. Individual.", 1),
        (f"This is the household size. 1. {CLAUSE}", 1),
        (f"Each tier has its amount. 1. {CLAUSE}", 1),
        ("The sanction is in this part. 1. First violation of the rule.", 1),
        ("The sanction is in this part. 1. Up to thirty days of benefits.", 1),
        # No end of a sentence in front of the number.
        (f"The household has a member who is 1. {CLAUSE}", 1),
        (f"How many months does the household wait? 1. {CLAUSE}", 1),
        (f"See the rule in No. 1. {CLAUSE}", 1),
        (f"See the chart in Fig. 1. {CLAUSE}", 1),
        (f"The office asks for 1. {CLAUSE}", 1),
        (f"The office does this: 1. {CLAUSE}", 1),
        # The sentence in front ends in a quantity, and an item of three words.
        (f"It ends. 1. The office pays the maximum. 2. {NEXT}", 2),
        ("The office acts. 1. Adults sign forms.", 1),
        # The item starts with a small letter.
        ("The office asks for proof. 1. the household must sign the form.", 1),
    ],
)
def test_a_value_behind_a_sentence_keeps_its_demand(source, value):
    assert value in _demanded(source, None)
    assert value in _demanded(source)


def test_a_label_too_far_behind_the_label_before_it_keeps_its_demand():
    start, end = "It ends. 1. The office asks each applicant. ", f"2. {CLAUSE}"
    filler = "The office keeps the record. "
    assert _demanded(start + filler * 10 + end) == []
    assert _demanded(start + filler * 420 + end) == [2]


def test_a_label_in_front_of_a_unit_word_keeps_its_demand():
    ask = "It ends. 1. The office asks the applicant for proof."
    assert _demanded(f"{ask} 2. The office later closes the case.") == []
    assert _demanded(f"{ask} 2. Days later the office closes the case.") == [2]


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
