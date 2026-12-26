"""A bare condition cue takes its words from one listed item."""

from pathlib import Path

import pytest

from axiom_encode.harness import source_completeness as sc
from tests.test_exception_pair_non_condition_text import _case, _findings

SOURCE = (
    Path(__file__).parent / "fixtures/us_replay_benchmark/local-bare-if-2142/source.txt"
).read_text()


def _missing(source, name="permit_valid", *, inverse=False):
    yes, no = ("false", "true") if inverse else ("true", "false")
    return _findings(
        source,
        f"if {name}:\n    {yes}\nelse:\n    {no}",
        {name: "Boolean"},
        [_case({name: value}, value ^ inverse) for value in (False, True)],
    )


@pytest.mark.parametrize("cue", ["if:", "if—", "unless:", "unless—"])
def test_item_after_period_can_supply_condition(cue):
    source = SOURCE.replace("if:", cue)
    assert not _missing(source, inverse=True)
    assert bool(_missing(source)) == cue.startswith("unless")


@pytest.mark.parametrize("name", ["license_current", "permit_valid"])
def test_one_item_suffices(name):
    assert not _missing(SOURCE, name)


@pytest.mark.parametrize(
    "name", ["account_closed", "coverage_renewal", "license_valid"]
)
def test_selector_must_belong_to_one_item(name):
    assert _missing(SOURCE.replace("Coverage", "Coverage renewal"), name)


def test_inline_condition_keeps_its_own_words():
    assert not _missing("Coverage is required if the permit is valid.")
    assert _missing(SOURCE.replace("if:", "if the account is closed:"))


LICENSE, PERMIT = "The license is current.", "The permit is valid."


@pytest.mark.parametrize(
    ("source", "items"),
    [
        # The next subsection.
        (
            f"(a) Coverage is required if:\n(1) {LICENSE}\n(2) {PERMIT}\n"
            "(b) The account is closed.",
            [(LICENSE, PERMIT)],
        ),
        # The same, where "(a)" isn't recognized and all labels stand side by side.
        (
            f"Sec. 16. (a) Coverage is required if:\n(1) {LICENSE}\n(2) {PERMIT}\n"
            "(b) The county shall close the account.",
            [(LICENSE, PERMIT)],
        ),
        # The numbers run on in another clause, which stays unread.
        (
            f"Coverage is required if:\n\n(1) {LICENSE}\n\n(2) The fee is paid;\n\n"
            f"and a refund is due only if—\n\n(3) {PERMIT}\n\n(4) The lease is signed.",
            [(LICENSE, "The fee is paid;"), ()],
        ),
        # Items below an item belong to it.
        (
            "Coverage is required if:\n\n(1) The license is—\n\n(A) current; or\n\n"
            f"(B) renewed; and\n\n(2) {PERMIT}",
            [("The license is—", PERMIT)],
        ),
        # Another "(a)", later or earlier in the source.
        (
            "(a) Coverage is required if:\n(b) Reserved.\n"
            f"(a) The account has these terms:\n(1) {PERMIT}",
            [()],
        ),
        (
            f"(a) The account has these terms:\n(1) {LICENSE}\n(b) Reserved.\n"
            f"(a) Coverage is required if:\n(1) {PERMIT}",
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


@pytest.mark.parametrize("outcome", ["is eligible", "is not eligible"])
@pytest.mark.parametrize(
    ("name", "shown"), [("license_revoked", True), ("license_not_revoked", False)]
)
def test_an_item_gives_the_direction(outcome, name, shown):
    source = f"A person {outcome} if:\n(A) The license is revoked.\n(B) {PERMIT}"
    right = shown == (outcome == "is eligible")
    assert not _missing(source, name, inverse=not right)
    assert _missing(source, name, inverse=right)


# 26 U.S.C. 224(d)(2) and 25C(h)(1), shortened. The effect reader takes both for
# "exclude".
TIP = (
    "Such term shall not include any amount received by an individual unless—\n\n"
    "(A) such amount is paid voluntarily, and\n\n"
    "(B) the trade or business is not a specified service trade or business."
)
PRODUCT = (
    "No credit is allowed for any item of specified property placed in "
    "service after December 31, 2024, unless—\n\n"
    "(A) such item is produced by a qualified manufacturer, and\n\n"
    "(B) the taxpayer includes the product identification number on the return."
)


@pytest.mark.parametrize(
    ("source", "name"),
    [
        (TIP, "amount_paid_voluntarily"),
        (PRODUCT, "item_produced_by_qualified_manufacturer"),
    ],
)
def test_a_reversed_rule_does_not_count_after_no_unless(source, name):
    # Neither the right rule nor the reversed one, as without the listed items.
    assert _missing(source, name)
    assert _missing(source, name, inverse=True)


def test_a_plain_direction_still_counts():
    plain = PRODUCT.replace("No credit", "A credit").replace("unless—", "if—")
    name = "item_produced_by_qualified_manufacturer"
    assert not _missing(plain, name)
    assert _missing(plain, name, inverse=True)


@pytest.mark.parametrize(
    ("clause", "fits"),
    [
        ("A person is eligible if—", True),
        ("(2) a person is eligible if—", True),
        ("A person is not eligible if—", True),
        ("A person is ineligible if:", True),
        ("The vehicle is excluded if:", True),
        ("A person is disqualified if:", True),
        ("A person is unqualified if:", True),
        ("Coverage is required unless—", True),
        ("The refund shall not be allowed unless:", True),
        ("Coverage is required if:", True),
        ("No credit is allowed for an item if—", False),
        ("No credit is allowed for an item unless—", False),
        ("The amendment may not take effect unless—", False),
        ("Nor may the county pay a benefit unless—", False),
        ("The county may never pay a benefit unless—", False),
        ("None of the amount shall be paid unless—", False),
        ("Neither parent may apply unless—", False),
        ("The county cannot pay a benefit unless—", False),
        ("The numbers shall not be released to the public, except if:", False),
        ("Shares shall not be excluded if—", False),
        ("Except as otherwise provided, the sale is exempt if:", False),
        ("The credit amount shall be zero unless—", False),
        ("The sale is void unless—", False),
        ("The sale is invalid unless—", False),
        ("The election shall be ineffective unless:", False),
        ("(1) agricultural labor unless—", False),
    ],
)
def test_the_effect_read_must_fit_the_wording(clause, fits):
    assert sc._effect_fits_the_wording(clause) is fits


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
        "Coverage is required if:",
        SOURCE.replace("if:", "when:"),
        SOURCE.replace("if:", "if-"),
        SOURCE.replace("The permit is valid.", "The fee is paid. The permit is valid."),
    ],
)
def test_no_matching_list_item(source):
    assert _missing(source)
