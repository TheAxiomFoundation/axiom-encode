"""A bare condition cue takes its words from one listed item."""

import pytest

from axiom_encode.harness import source_completeness as sc
from tests.test_exception_pair_non_condition_text import _case, _findings

SOURCE = """A person is eligible for coverage if:
(A) The license is current.
(B) The permit is valid.
"""


def _missing(source, name="permit_valid", *, inverse=False):
    yes, no = ("false", "true") if inverse else ("true", "false")
    return _findings(
        source,
        f"if {name}:\n    {yes}\nelse:\n    {no}",
        {name: "Boolean"},
        [_case({name: value}, value ^ inverse) for value in (False, True)],
    )


def _reads(clause, items="\n(1) The license is current; or\n(2) The permit is valid."):
    """Whether the right rule and the reversed one have the pair that the check asks."""

    return (
        not _missing(clause + items),
        not _missing(clause + items, inverse=True),
    )


@pytest.mark.parametrize("cue", ["if:", "if—"])
def test_item_after_period_can_supply_condition(cue):
    source = SOURCE.replace("if:", cue)
    assert not _missing(source)
    assert _missing(source, inverse=True)


@pytest.mark.parametrize("name", ["license_current", "permit_valid"])
def test_one_item_suffices(name):
    assert not _missing(SOURCE, name)


@pytest.mark.parametrize(
    "name", ["account_closed", "coverage_renewal", "license_valid"]
)
def test_selector_must_belong_to_one_item(name):
    assert _missing(SOURCE.replace("coverage", "coverage renewal"), name)


def test_inline_condition_keeps_its_own_words():
    assert not _missing("Coverage is required if the permit is valid.")
    assert _missing(SOURCE.replace("if:", "if the account is closed:"))


LICENSE, PERMIT = "The license is current.", "The permit is valid."


@pytest.mark.parametrize(
    ("source", "items"),
    [
        # The next subsection.
        (
            f"(a) A person is eligible if:\n(1) {LICENSE}\n(2) {PERMIT}\n"
            "(b) The account is closed.",
            [(LICENSE, PERMIT)],
        ),
        # The same, where "(a)" isn't recognized and all labels stand side by side.
        (
            f"Sec. 16. (a) A person is eligible if:\n(1) {LICENSE}\n(2) {PERMIT}\n"
            "(b) The county shall close the account.",
            [(LICENSE, PERMIT)],
        ),
        # The numbers run on in another clause, which stays unread.
        (
            f"A person is eligible if:\n\n(1) {LICENSE}\n\n(2) The fee is paid;\n\n"
            f"and a refund is allowed only if—\n\n(3) {PERMIT}\n\n(4) The lease is signed.",
            [(LICENSE, "The fee is paid;"), ()],
        ),
        # Items below an item belong to it.
        (
            "A person is eligible if:\n\n(1) The license is—\n\n(A) current; or\n\n"
            f"(B) renewed; and\n\n(2) {PERMIT}",
            [("The license is—", PERMIT)],
        ),
        # Another "(a)", later or earlier in the source.
        (
            "(a) A person is eligible if:\n(b) Reserved.\n"
            f"(a) The account has these terms:\n(1) {PERMIT}",
            [()],
        ),
        (
            f"(a) The account has these terms:\n(1) {LICENSE}\n(b) Reserved.\n"
            f"(a) A person is eligible if:\n(1) {PERMIT}",
            [(PERMIT,)],
        ),
    ],
)
def test_a_list_ends_where_its_labels_or_paragraphs_do(source, items):
    branches = sc.recognize_source_structure(source)
    clauses = sc._source_exception_branches(
        source, branches=branches, active_branches=branches, deferred_paths=set()
    )
    assert [clause.condition_items for clause in clauses] == items


def test_a_definition_is_not_an_item():
    root, item, term = (
        sc.SourceStructureBranch(path, "", "", "text", start, 90)
        for path, start in (((), 0), (("1",), 20), ((), 40))
    )
    assert sc._listed_item_starts((root, item, term), root, 10) == {20}


@pytest.mark.parametrize(
    ("first", "starts"),
    [
        # Ten stored rows of federal law print their paragraphs in one line: item (i)
        # holds the real (ii), and the "(ii)" that is recognized stands in a later
        # paragraph.
        (
            "(i) the license is current, and (ii) the fee is paid. "
            "(B) Permits (i) In general A permit lasts one year. ",
            {20},
        ),
        (
            "(i) the fee is due (or, if later, was so described), (ii) the fee is "
            "paid. (C) Presence (i) In general ",
            {20},
        ),
        # A reference that prints the next label is no item.
        ("(i) the account in paragraph (1)(A)(ii) is open; or ", {20, 400}),
        (
            "(i) the account in section 410( l )(ii) of this title is open; or ",
            {20, 400},
        ),
        ("(i) the account in clause (i) or (ii) is open; or ", {20, 400}),
        ("(i) the license is current; and ", {20, 400}),
    ],
)
def test_a_list_ends_when_an_item_prints_the_next_label(first, starts):
    root, item, later = (
        sc.SourceStructureBranch(path, "", "", text, start, 900)
        for path, text, start in (
            ((), "text", 0),
            (("i",), first, 20),
            (("ii",), "(ii) Renewal The permit is valid.", 400),
        )
    )
    assert sc._listed_item_starts((root, item, later), root, 10) == starts


def test_a_deferred_first_item_leaves_the_other():
    branches = sc.recognize_source_structure(SOURCE)
    (clause,) = sc._source_exception_branches(
        SOURCE,
        branches=branches,
        active_branches=[branch for branch in branches if branch.path != ("a",)],
        deferred_paths=set(),
    )
    assert clause.condition_items == (PERMIT,)


@pytest.mark.parametrize(
    ("name", "shown"), [("license_revoked", True), ("license_not_revoked", False)]
)
def test_an_item_gives_the_direction(name, shown):
    source = f"A person is eligible if:\n(A) The license is revoked.\n(B) {PERMIT}"
    assert not _missing(source, name, inverse=not shown)
    assert _missing(source, name, inverse=shown)


@pytest.mark.parametrize(
    "clause",
    [
        "A family is eligible for benefits if:",
        "A homeowner shall be eligible for counseling under this subsection if—",
        "A grandparent may be eligible to receive payments under this section if:",
        "The household is to be considered to qualify as a tenant if—",
        "The abatement in this section shall be allowed only if:",
        "A person is allowed a credit against tax on a house, or a barn, if:",
        "The credit applies if—",
        "A credit is allowed, only if—",
    ],
)
def test_a_clause_that_allows_accepts_the_right_rule_alone(clause):
    assert _reads(clause) == (True, False)


@pytest.mark.parametrize(
    "clause",
    [
        "The term “coverage month” means any month if—",
        "Income includes a gift if:",
        "A fund is treated as a trust if—",
        "A trust is considered a qualified trust if:",
    ],
)
def test_a_definition_accepts_a_change_in_either_direction(clause):
    # As main does when the same words stand in one sentence.
    assert _reads(clause) == (True, True)


@pytest.mark.parametrize(
    "clause",
    [
        # Another cue.
        "A household is eligible unless—",
        "A household is eligible except if:",
        "There shall be allowed a credit, but only if—",
        # A statement that denies, 26 U.S.C. 224(d)(2) and 25C(h)(1) among them.
        "A family is not eligible if:",
        "Paragraph (1) shall not apply if—",
        "Such term shall not include any amount received by an individual unless—",
        "No credit is allowed for any item of specified property unless—",
        # A bar in other words.
        "A claim for refund is barred unless—",
        "Nothing is paid to an applicant under this section unless—",
        # The word of effect describes the subject.
        "A person who is not entitled to benefits under part A may enroll if—",
        "A household which would otherwise be ineligible may participate if—",
        "A person who is entitled to benefits shall lose such benefits if—",
        "The benefits to which a household is entitled end if—",
        "An amount not allowed as a deduction shall be carried forward unless—",
        # A double denial.
        "A household shall not be treated as not eligible if—",
        # Zero.
        "The exemption amount is zero unless—",
        "The applicable percentage equals 0 unless—",
        # Neither a definition nor an effect that the check knows.
        "Coverage is required if:",
    ],
)
def test_any_other_clause_keeps_its_items_unread(clause):
    # Both rules are refused, as on main. For most of these, a list that is read
    # would accept the reversed rule alone.
    assert _reads(clause) == (False, False)


@pytest.mark.parametrize(
    "name",
    [
        "head_of_household_leaves_household",
        "head_of_household_becomes_exempt_from_work_requirements",
    ],
)
def test_a_disqualified_household_is_only_the_subject(name):
    # 7 CFR 273.7(f)(5)(iii).
    source = (
        "A household disqualified under this provision may reestablish eligibility if:"
        "\n\n(A) The head of the household leaves the household;\n\n(B) A new and "
        "eligible person joins the household as the head of the household, as defined "
        "in § 273.1(d)(2); or\n\n(C) The head of the household becomes exempt from "
        "work requirements during the disqualification period."
    )
    assert _missing(source, name)
    assert _missing(source, name, inverse=True)


TURNS = """no non not nor never none neither cannot nothing nil zero 0 unless except
without fails lacks refuses unable unwilling unlawful prohibited barred forbidden
precluded deny denies denied denial disallowed withheld withholds terminated
suspended revoked ceases lose loses losing lost forfeited ineligible ineligibility
excluded excludes unqualified disqualified disqualifies disregarded reduced isn't
isn’t"""


@pytest.mark.parametrize("word", [*TURNS.split(), "but only"])
def test_a_word_that_can_turn_a_clause_leaves_it_unread(word):
    for clause in (
        "A person {}is eligible for benefits if—",
        "The term “benefit” means a sum {}paid if—",
    ):
        assert sc._plainly_allows_or_defines(clause.format(""))
        assert not sc._plainly_allows_or_defines(clause.format(word + " "))


@pytest.mark.parametrize(
    "clause",
    [
        *(
            f"A person is eligible for benefits the county {verb} pay if—"
            for verb in "shall may must is are does do will can".split()
        ),
        "A person is eligible for benefits and the payment ends if—",
        "A person is eligible for benefits but the payment ends if—",
        "A person is eligible for benefits. Payment ends if—",
        "A person is eligible for benefits; payment ends if—",
        "Where a person is eligible for benefits, payment ends if—",
        "A person who is eligible for benefits repays them if—",
        "A person whose child is eligible for benefits repays them if—",
        "A person for whom a credit is allowed repays it if—",
        "Benefits to which a person is entitled end if—",
        "Benefits that a person is entitled to end if—",
        # The effect reader finds no direction here, because of "subject to".
        "A person is eligible for benefits subject to a yearly cap if—",
        # It takes the word that is defined for an exclusion.
        "The term “ausgeschlossen” means any person if—",
    ],
)
def test_the_phrase_that_allows_must_be_the_only_statement(clause):
    assert not sc._plainly_allows_or_defines(clause)


@pytest.mark.parametrize(
    "item",
    [
        "The teen has no living parent.",
        "The parent is a non-living person.",
        "The parent is not living.",
        "The home is empty, nor is the parent living.",
        "The parent was never living.",
        "None of the parents is living.",
        "Neither parent is living.",
        "The teen is without a living parent.",
        "The parent cannot be living.",
        "The parent isn’t living.",
        "The teen fails to show that the parent is living.",
        "The teen lacks a living parent.",
        "The teen refuses to say that the parent is living.",
        "The county denies that the parent is living.",
        "The parent ceases to be living.",
        "The county is unable to find a living parent.",
        "The county is unwilling to find a living parent.",
        "An ineligible teen has a living parent.",
        "The person is other than a living parent.",
        "The teen lives alone unless the parent is living.",
        "The teen lives alone except with a living parent.",
        "The teen lives at home if the parent is living.",
        "The teen lives at home when the parent is living.",
    ],
)
def test_an_item_is_read_up_to_a_word_that_can_turn_it_round(item):
    source = f"A person is eligible if:\n(A) {{}}\n(B) {PERMIT}"
    plain = "The parent is living and does not work."
    assert not _missing(source.format(plain), "parent_living")
    for inverse in (False, True):
        (finding,) = _missing(source.format(item), "parent_living", inverse=inverse)
        assert "`A person is eligible if:`" in str(finding)


@pytest.mark.parametrize(
    "source",
    [
        "A person is eligible for coverage if:",
        SOURCE.replace("if:", "when:"),
        SOURCE.replace("if:", "if-"),
        SOURCE.replace("The permit is valid.", "The fee is paid. The permit is valid."),
    ],
)
def test_no_matching_list_item(source):
    assert _missing(source)
