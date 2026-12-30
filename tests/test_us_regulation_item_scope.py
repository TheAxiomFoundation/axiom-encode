"""The item that an excerpt of a federal regulation opens must be one that the rule cites.

All source text here is synthetic.
"""

import pytest

from axiom_encode.harness import proof_validator as pv
from axiom_encode.harness.us_regulation_item_scope import (
    cited_provisions,
    item_that_the_regulation_source_leaves_out,
)

SECTION = "us/regulation/7/9999/9"
CITE = "7 CFR 9999.9"


def printed(*lines):
    return "\n\n".join(lines)


PARAGRAPH = printed(
    "(c) Income that does not count. These kinds do not count:",
    "(1) A gain in kind.",
    "(i) A house;",
    "(ii) A car, if:",
    "(A) the car is old;",
    "(B) the car is leased;",
    "(C) the car is lent; or",
    "(D) the car is shared.",
    "(2) A payment to another person, if it is:",
    "(i) rent, for:",
    "(A) one month;",
    "(B) two months; or",
    "(C) a season; or",
    "(ii) a fee.",
    "(3) A loan.",
)
UNIT = f"{SECTION}/c"


def left_out(quote, source, *, text=PARAGRAPH, unit=UNIT):
    values = {
        "source_text": text,
        "evidence_text": quote,
        "rule_source": source,
        "corpus_citation_path": unit,
    }
    item = item_that_the_regulation_source_leaves_out(**values)
    issues = pv._proof_excerpt_subsection_scope_issues(
        **values, label="rule `r` proof atom 0", field="excerpt"
    )
    # The proof check gives one finding for the item that is left out.
    assert item is None or (
        len(issues) == 1 and f"excerpt begins at `({item})`" in str(issues[0])
    )
    return item


ITEMS = [
    ("(1) A gain in kind.", "(c)(1)"),
    ("(i) A house;", "(c)(1)(i)"),
    ("(ii) A car, if:", "(c)(1)(ii)"),
    ("(A) the car is old;", "(c)(1)(ii)(A)"),
    ("(C) the car is lent; or", "(c)(1)(ii)(C)"),
    ("(D) the car is shared.", "(c)(1)(ii)(D)"),
    ("(2) A payment to another person, if it is:", "(c)(2)"),
    ("(i) rent, for:", "(c)(2)(i)"),
    ("(C) a season; or", "(c)(2)(i)(C)"),
    ("(ii) a fee.", "(c)(2)(ii)"),
    ("(3) A loan.", "(c)(3)"),
]


def chain(cited):
    return tuple(cited.strip("()").split(")("))


@pytest.mark.parametrize(("quote", "item"), ITEMS)
@pytest.mark.parametrize("other", [cited for _, cited in ITEMS])
def test_the_quoted_item_must_be_a_cited_one(quote, item, other):
    related = item.startswith(other) or other.startswith(item)
    found = left_out(quote, CITE + other)
    assert found == (None if related else chain(item)[-1])


@pytest.mark.parametrize(
    "tail",
    [
        "(c)",
        "(c)(1)",
        "(c)(1)(ii)",
        "(c)(1), (c)(1)(i)",
        "(c)(1)(ii)(A)-(C)",
        "(c)(1)(ii)(A), (B), and (C)",
        "(c)(1)(ii), including (A)–(C)",
        "(c)(1)(ii)(C), first sentence",
        "(c)(1) introductory text",
        "(c)(2); 7 CFR 9999.9(c)(1)(ii)(C)",
    ],
)
def test_a_level_above_a_list_and_a_range_cover_the_item(tail):
    assert left_out("(C) the car is lent; or", CITE + tail) is None


@pytest.mark.parametrize(
    "tail",
    [
        "(c)(2)",
        "(c)(1)(ii)(A)-(B)",
        "(c)(1)(ii)(A), (B), and (D)",
        "(c)(1)(i), (2), and (3)",
        "(c)(2)(i)(C)",
        "(c)(1)(ii)(D), second and third sentences",
        "(c)(2); 7 CFR 9999.9(c)(1)(ii)(A)",
    ],
)
def test_lists_and_ranges_without_the_item_leave_it_out(tail):
    assert left_out("(C) the car is lent; or", CITE + tail) == "C"


@pytest.mark.parametrize(
    "source",
    [
        "",
        "Regulation on income",
        "8 CFR 9999.9(c)(2)",
        "7 CFR 9999.90(c)(2)",
        "7 CFR 9999.9-1(c)(2)",
        "7 CFR 9999.9-(ii)",
        "7 CFR 9999.9(d)",
        "7 CFR 9999.9(c)(2), (d)",
        "7 CFR 9999.9(c)(2), subject to 9999.9(b)",
        "7 CFR 9999.9(c)(2) as amended",
        "7 CFR 9999.9(c)(2), (C)",
        "7 CFR 9999.9(c)(two)",
        "7 CFR 9999.9(c)(2)(I)",
        "7 CFR 9999.9(c)(3)-(2)",
        "7 CFR 9999.9(c)(2)-(C)",
        "7 USC 9999(c)(2)",
        "(c)(2)",
        "first sentence",
        "7 CFR 9999.9(c)(2)first sentence",
        "7 CFR 9999.9(c)(2), first sentence(1)",
        "7 CFR 9999.9(c)(2), first sentence-like text",
        "7 CFR 9999.9(c)(2)(3x)",
        "7 CFR 9999.9(c)(2) (3)",
        "7 CFR 9999.9(c)(2)-(3)(i)",
        "7 CFR 9999.9(c)(2), (3)x",
        "7 CFR 9999.9(c)(2)(i), including (iii)",
        "us/regulation/7/9999/90/c/2",
        "us/regulation/7/9999/9/c/2x",
    ],
)
def test_a_source_that_is_no_plain_citation_of_the_unit_says_nothing(source):
    assert cited_provisions(source, UNIT) == ()
    assert left_out("(ii) A car, if:", source) is None


@pytest.mark.parametrize(
    ("tail", "chains"),
    [
        ("(c)(1)(i), (ii)", ["(c)(1)(i)", "(c)(1)(ii)"]),
        ("(c)(1)(iv), (v)", ["(c)(1)(iv)", "(c)(1)(v)"]),
        ("(c)(1), (i)", ["(c)(1)", "(c)(1)(i)"]),
        ("(c)(1), (v)-(vi)", ["(c)(1)", "(c)(1)(v)", "(c)(1)(vi)"]),
        ("(c)(1)(iii)-(iv), (v)", ["(c)(1)(iii)", "(c)(1)(iv)", "(c)(1)(v)"]),
        ("(c)(1)(i)(A), (B)(2)", ["(c)(1)(i)(A)", "(c)(1)(i)(B)(2)"]),
        ("(c)(1)(i)(A), (ii)", ["(c)(1)(i)(A)", "(c)(1)(ii)"]),
        ("(c)(1) and (2)", ["(c)(1)", "(c)(2)"]),
        ("(c)(1) or (2)", ["(c)(1)", "(c)(2)"]),
        ("(c)(1), or (2)", ["(c)(1)", "(c)(2)"]),
        ("(c)(1); (2)", ["(c)(1)", "(c)(2)"]),
        ("(c)(1) through (2)", ["(c)(1)", "(c)(2)"]),
        ("(c)(1) to (2)", ["(c)(1)", "(c)(2)"]),
        ("(c)(1)–(2)", ["(c)(1)", "(c)(2)"]),
        ("(c)(1)—(2)", ["(c)(1)", "(c)(2)"]),
        ("(c)(1), paragraphs (2) and (4).", ["(c)(1)", "(c)(2)", "(c)(4)"]),
        ("(c)(1), paragraph (2) ", ["(c)(1)", "(c)(2)"]),
        ("(c)(1), (c)(1)", ["(c)(1)"]),
        ("(c)(1), including (i)", ["(c)(1)", "(c)(1)(i)"]),
        # "including" goes one level down, where (2) alone would go on from (1).
        ("(c)(1)(i)(A)(1), including (2)", None),
        ("(c)(1)(iv), including (v)", None),
        ("(c)(12)(xxx)(ZZ)(99)(i)", ["(c)(12)(xxx)(ZZ)(99)(i)"]),
        # (v) is a paragraph or a clause, and (2) a paragraph or an item under (A).
        ("(c)(1), (v)", None),
        ("(c)(1)(iv), (ii)", None),
        ("(c)(1)(i)(A), (3)", None),
        ("(c)(1)(i)(A), (2)", None),
        ("(c)(1)(i)(A)(1), (2)", None),
        ("(c)(2)(i)(B)(1), (3)", None),
        ("(c)(3)(i)(B)(4), (2)", None),
        ("(c)(2)(i)(B)(3), (3)", ["(c)(2)(i)(B)(3)", "(c)(3)"]),
        ("(c)(2)(i)(B)(1) and (3)", None),
        ("(c)(2)(i)(B)(4), (3)", ["(c)(2)(i)(B)(4)", "(c)(3)"]),
        ("(c)(2)(i)(B)(1), (2)", ["(c)(2)(i)(B)(1)", "(c)(2)(i)(B)(2)"]),
        ("(c)(1)(i)(A)(1)(i)(A)", None),
    ],
)
def test_a_label_without_its_section_has_one_place(tail, chains):
    found = cited_provisions(CITE + tail, UNIT)
    assert [provision.chain for provision in found] == list(map(chain, chains or []))
    assert not any(provision.part for provision in found)


@pytest.mark.parametrize(
    "words",
    [
        ", first sentence",
        " second and third sentences",
        ", the first, second, and last sentences",
        " chapeau",
        "; introductory text",
        ", fourth, fifth, sixth, and final sentences",
    ],
)
def test_words_for_a_part_mark_the_provisions_before_them(words):
    found = cited_provisions(f"{CITE}(c)(1), (2){words}, (3)", UNIT)
    part = words.lstrip(",; ")
    assert [(provision.chain[-1], provision.part) for provision in found] == [
        ("1", part),
        ("2", part),
        ("3", ""),
    ]


def test_a_provision_keeps_the_words_after_it():
    tail = "(c)(1), second sentence, and (2), first sentence; (3) chapeau"
    found = cited_provisions(CITE + tail, UNIT)
    assert [provision.part for provision in found] == [
        "second sentence",
        "first sentence",
        "chapeau",
    ]


def test_an_item_is_not_left_out_if_its_label_can_stand_at_two_levels():
    text = printed(
        "(c) Gains:",
        "(1) First.",
        "(2) Second:",
        "(i) wages:",
        "(A) old;",
        "(B) paid:",
        *(f"({number}) kind {number};" for number in range(1, 5)),
        "(3) Third.",
    )
    quote = "(3) kind 3;"
    assert left_out(quote, f"{CITE}(c)(2)(i)(B)(1), (3)", text=text) is None
    assert left_out(quote, f"{CITE}(c)(2)(i)(B)(1), (2)", text=text) == "3"


@pytest.mark.parametrize(
    "base", [CITE, "7 C.F.R. 9999.9", "7 CFR § 9999.9", "7 CFR §9999.9", SECTION]
)
def test_each_spelling_of_the_section_reads_the_same(base):
    expected = [("c", "1", "i"), ("c", "2")]
    source = f" {base}(c)(1)(i); {SECTION}/c(2) "
    assert [each.chain for each in cited_provisions(source, UNIT)] == expected


def test_a_section_number_of_title_26_is_read():
    unit = "us/regulation/26/1/36B-3/d"
    (provision,) = cited_provisions("26 CFR 1.36B-3(d)(1)", unit)
    assert provision.chain == ("d", "1")


@pytest.mark.parametrize(
    "unit",
    [
        "",
        "us/statute/7/9999/c",
        "us/guidance/7/9999/9/c",
        "us-ne/regulation/7/9999/9/c",
        "us/regulation/7/9999/9/C",
        "us/regulation/7/9999/9/c/i",
        "us/regulation/7/9999",
    ],
)
def test_other_documents_and_other_addresses_say_nothing(unit):
    assert cited_provisions(f"{CITE}(c)(1)", unit) == ()
    assert left_out("(3) A loan.", f"{CITE}(c)(1)", unit=unit) is None


@pytest.mark.parametrize(
    "quote", ["", " ", "the car is old;", "(A) the car is new;", "(A) the car is"]
)
def test_only_a_quote_that_stands_at_an_item_can_be_left_out(quote):
    expected = "A" if quote == "(A) the car is" else None
    assert left_out(quote, f"{CITE}(c)(2)") == expected


def test_a_quote_may_hold_the_items_under_its_own():
    quote = "(ii) A car, if: (A) the car is old; (B) the car is leased;"
    assert left_out(quote, f"{CITE}(c)(2)") == "ii"
    assert left_out(quote, f"{CITE}(c)(1)(ii)(A)") is None


def test_the_opening_of_the_unit_holds_each_cited_item():
    assert left_out("(c) Income that does not count.", f"{CITE}(c)(2)") is None


def test_words_that_stand_twice_must_be_left_out_at_each_place():
    text = printed(
        "(1) First time, until the later of:",
        "(i) the day of the visit;",
        "(ii) one month.",
        "(2) Second time, until the later of:",
        "(i) the day of the visit;",
        "(ii) six months.",
        "(3) Other cases.",
    )
    quote = "(i) the day of the visit;"
    where = {"text": text, "unit": f"{SECTION}/f"}
    assert left_out(quote, f"{CITE}(f)(1)(i)", **where) is None
    assert left_out(quote, f"{CITE}(f)(2)(i)", **where) is None
    assert left_out(quote, f"{CITE}(f)(1)", **where) is None
    assert left_out(quote, f"{CITE}(f)(2)", **where) is None
    assert left_out(quote, f"{CITE}(f)(3)", **where) == "i"


def test_words_that_also_stand_inside_a_line_say_nothing():
    text = printed("(1) One.", "(2) Two, but see (1) One.", "(3) Three.")
    unit = f"{SECTION}/f"
    assert left_out("(1) One.", f"{CITE}(f)(3)", text=text, unit=unit) is None


@pytest.mark.parametrize(
    ("text", "quote", "tail"),
    [
        # (i) is a paragraph of the section here, not a clause of (c)(1).
        (
            printed(
                "(a) A.",
                "(b) B.",
                "(c) Income:",
                "(1) wages.",
                "(d)-(h) [Reserved]",
                "(i) Appeals.",
            ),
            "(i) Appeals.",
            "(i)",
        ),
        # The clauses belong to (2), which stands on the line of (1).
        (
            printed(
                "(c) Income.",
                "(1) Wages count. (2) Tips count if:",
                "(i) they are paid;",
                "(ii) they are kept.",
            ),
            "(ii) they are kept.",
            "(c)(2)",
        ),
        (
            printed("(1) Wages.", "(2)Tips, if:", "(i) paid;", "(ii) kept."),
            "(ii) kept.",
            "(c)(2)",
        ),
    ],
)
def test_a_right_citation_in_an_unusual_print_is_not_left_out(text, quote, tail):
    unit = SECTION if text.startswith("(a)") else UNIT
    assert left_out(quote, CITE + tail, text=text, unit=unit) is None


def test_a_range_must_stay_in_the_unit():
    unit = f"{SECTION}/c/2"
    assert len(cited_provisions(f"{CITE}(c)(2)(i)-(ii)", unit)) == 2
    assert cited_provisions(f"{CITE}(c)(2)-(3)", unit) == ()


def test_the_whole_address_must_be_a_unit_of_a_section():
    for unit in (f"{UNIT}/", f"{UNIT}#note", f"{UNIT} "):
        assert cited_provisions(f"{CITE}(c)(1)", unit) == ()


def test_a_text_that_the_outline_refuses_says_nothing():
    assert left_out("(C) x.", f"{CITE}(c)(1)", text="No label here (C) x.") is None


@pytest.mark.parametrize("gap", ["; ", "; or ", ", ", ", and ", " or ", ". ", "\n"])
def test_a_list_that_begins_inside_a_line_can_hold_the_item(gap):
    lines = ["(c) Gains:", "(1) Pay.", "(2) Costs:", "(i) rent, for:", "(A) a house:"]
    text = printed(*lines, f"(1) old{gap}(2) new; or", "(3) lent.")
    for tail in ("(c)(2)(i)(A)", "(c)(2)(i)", "(c)(1)"):
        assert left_out("(3) lent.", CITE + tail, text=text) is None


def test_a_reference_before_an_item_inside_a_line_does_not_hide_the_item():
    lines = ["(c) Gains:", "(1) Pay.", "(2) Costs:", "(i) rent, for:", "(A) a house:"]
    old = "(1) old, as in paragraph (b), or (2) new; or"
    text = printed(*lines, old, "(3) lent.")
    assert left_out("(3) lent.", f"{CITE}(c)(2)(i)(A)", text=text) is None
    # Without the (2) inside the line, (3) is the next paragraph of (c).
    text = text.replace("(2) new", "new")
    assert left_out("(3) lent.", f"{CITE}(c)(2)(i)(A)", text=text) == "3"


def test_an_unseen_list_hides_all_that_comes_after_it():
    # (3) to (5) can stand under (A), and then (i) and (ii) stand under (5).
    lines = ["(c) Gains:", "(1) Pay.", "(2) Costs:", "(i) rent, for:", "(A) a house:"]
    lines += ["(1) old, or (2) new;", "(3) lent;", "(4) kept;", "(5) sold:"]
    text = printed(*lines, "(i) once;", "(ii) twice.")
    for quote in ("(4) kept;", "(5) sold:", "(i) once;", "(ii) twice."):
        assert left_out(quote, f"{CITE}(c)(2)(i)(A)", text=text) is None
    text = text.replace("(2) new", "new")
    for quote, item in (("(4) kept;", "4"), ("(ii) twice.", "ii")):
        assert left_out(quote, f"{CITE}(c)(2)(i)(A)", text=text) == item


@pytest.mark.parametrize(
    ("unit", "lines", "quote", "tail"),
    [
        # (iii) can stand under (1), or be the clause after the unit (ii).
        (
            "/c/1/ii",
            ["(ii) Costs:", "(A) a car:", "(1) rent:", "(i) old, or (ii) new;"],
            "(iii) lent.",
            "(c)(1)(ii)(A)(1)",
        ),
        # (3) can stand under (A), or be the paragraph after the unit (2).
        (
            "/c/2",
            ["(2) Costs:", "(i) rent:", "(A) a car:", "(1) old, or (2) new;"],
            "(3) lent.",
            "(c)(2)(i)(A)",
        ),
        # (d) can go on after "(c)", or be the paragraph after (c), above the unit.
        (
            "/c/1/i",
            ["(i) Rent:", "(A) a car, (b) a hut or (c) a boat;", "(d) a house, for:"],
            "(1) old.",
            "(c)(1)(i)(A)",
        ),
        # (3) can stand under (A), or be the paragraph after (2), above the unit (i).
        (
            "/c/2/i",
            ["(i) rent, for:", "(A) a house:", "(1) old; (2) new; or"],
            "(3) lent.",
            "(c)(2)(i)(A)",
        ),
    ],
)
def test_a_list_inside_a_line_can_go_on_after_the_unit(unit, lines, quote, tail):
    where = {"text": printed(*lines, quote), "unit": SECTION + unit}
    assert left_out(quote, CITE + tail, **where) is None


def test_a_unit_after_the_known_labels_is_not_read():
    lines = ["(xxxi) Rent, for:", "(A) a house:", "(1) old:", "(i) one;", "(ii) two."]
    where = {"text": printed(*lines, "(2) new."), "unit": f"{SECTION}/c/1/xxxi"}
    assert left_out("(ii) two.", f"{CITE}(c)(1)", **where) is None


def test_a_whole_section_can_be_the_unit():
    where = {"text": printed("(a) Pay.", "(b) Tips."), "unit": SECTION}
    assert left_out("(b) Tips.", f"{CITE}(a)", **where) == "b"
    assert left_out("(b) Tips.", CITE, **where) is None


def test_the_paragraph_after_the_unit_is_left_out():
    for first in ("(b) Income:", "Income:"):
        text = printed(first, "(1) pay;", "(2) tips.", "(c) Costs:", "(1) rent.")
        where = {"text": text, "unit": f"{SECTION}/b"}
        assert left_out("(c) Costs:", f"{CITE}(b)(1)", **where) == "c"
        assert left_out("(1) rent.", f"{CITE}(b)(1)", **where) == "1"
    lines = ("(1) Costs, not (1):", "(i) rent;", "(ii) gas.", "(d) Tips:", "(1) pay;")
    where = {"text": printed(*lines, "(2) x;", "(3) y."), "unit": f"{SECTION}/c/1"}
    assert left_out("(3) y.", f"{CITE}(c)(1)(i)", **where) == "3"
    text = printed("(b) Income under (c) or (b):", "(1) pay;", "(2) tips.")
    where = {"text": text, "unit": f"{SECTION}/b"}
    assert left_out("(2) tips.", f"{CITE}(b)(1)", **where) == "2"


def test_a_list_inside_a_line_hides_what_comes_after_it():
    # (iii) can go on after the blue, and then (2) and (3) stand under (A).
    lines = ["(c) Costs:", "(1) rent:", "(i) cost:", "(ii) hut:", "(A) house:"]
    lines += ["(1) old:", "(i) red, or (ii) blue;", "(iii) green.", "(2) new:"]
    text = printed(*lines, "(3) lent.")
    for quote in ("(iii) green.", "(2) new:", "(3) lent."):
        assert left_out(quote, f"{CITE}(c)(1)(ii)(A)", text=text) is None


@pytest.mark.parametrize(
    ("unit", "text", "quote", "tails"),
    [
        # The outline takes "(iii) six" for (c)(1)(iii), and (ii) for a later one.
        (
            "/c",
            "(c) Pay: / (1) rent: / (i) cost: / (A) gas; / (2) tips; / (3) fee: / "
            "(i) hut: / (A) old: / (1) lent: / (i) one, or (ii) two; / (iii) six. / "
            "(2) new.",
            "(2) tips;",
            ["(c)(2)"],
        ),
        # The cited (ii) begins in the line of (i), not at the boat.
        (
            "/c/2",
            "(2) Pay: / (i) rent, or (ii) cost, if: / (A) gas: / (1)(i) a hut; / "
            "(ii) a boat; / (B) wage; / (iii) tips.",
            "(A) gas:",
            ["(c)(2)(ii)"],
        ),
        # The same, and the text has no gap.
        (
            "/c/2",
            "(2) Pay: / (i) rent, or (ii) cost, if: / (A) gas; / (B) oil: / "
            "(1)(i) a hut; / (ii) a boat. / (iii) tips: / (A) old.",
            "(A) gas;",
            ["(c)(2)(ii)"],
        ),
        (
            "/c",
            "(c) Pay: / (1) rent, or (2) cost, if: / (i) hut; / (ii) car: / (A) old; / "
            "(B)(1) red; / (2) blue. / (3) Tips: / (i) wage: / (A) new.",
            "(ii) car:",
            ["(c)(2)", "(c)(2)(ii)"],
        ),
        # The same for (2), a level above the cited (i).
        (
            "/c",
            "(c) Pay: / (1) rent, or (2) cost, if: / (i) hut; / (ii) car: / (A) old; / "
            "(B)(1) red; / (2) blue: / (i) one; / (A) six. / (3) Tips.",
            "(i) hut;",
            ["(c)(2)(i)"],
        ),
        # The wage after the boat moves the boat to (c)(2).
        (
            "/c",
            "(c) Pay: / (1) rent: / (i) cost: / (A)(1) a hut; / "
            "(2) a boat, or (ii) wage, if: / (A) old; / (B) new. / (iii) tips. / "
            "(2) Costs.",
            "(2) a boat,",
            ["(c)(1)(i)", "(c)(1)(i)(A)"],
        ),
    ],
)
def test_an_item_inside_a_line_can_make_each_place_unsure(unit, text, quote, tails):
    where = {"text": text.replace(" / ", "\n\n"), "unit": SECTION + unit}
    for tail in tails:
        assert left_out(quote, CITE + tail, **where) is None


def test_a_label_in_another_list_changes_no_place():
    text = printed(
        "(c) Pay:",
        "(1) rent:",
        "(i) cost:",
        "(A) gas;",
        "(B) oil;",
        "(ii) hut, no (A).",
    )
    assert left_out("(B) oil;", f"{CITE}(c)(1)(i)(A)", text=text) == "B"


def test_the_last_place_of_an_item_begins_its_list():
    # One reading takes the (2) after "not" for an item, and (2) begins again later.
    lines = ["(c) Pay:", "(1) rent:", "(i) gas;", "(2) hut:", "(i) oil;", "(ii) car:"]
    lines += ["(A) old:", "(1) red, not (2) x;", "(2) blue;", "(3) green."]
    assert left_out("(2) hut:", f"{CITE}(c)(1)", text=printed(*lines)) == "2"


def test_a_quote_that_also_opens_the_unit_is_not_left_out():
    lines = [
        "(i) Rent.",
        "(A) a hut;",
        "(B) a car.",
        "(ii) Tips:",
        "(A) old.",
        "(iii) x.",
    ]
    where = {"text": printed(*lines), "unit": f"{SECTION}/c/1/i"}
    where["text"] += printed("", "(2) Costs:", "(i) Rent.")
    assert left_out("(i) Rent.", f"{CITE}(c)(1)(i)(A)", **where) is None


def test_the_first_words_of_the_unit_can_name_the_levels_above_it():
    text = printed("(c)(1) Income:", "(i) pay;", "(ii) tips.")
    where = {"text": text, "unit": f"{SECTION}/c/1"}
    assert left_out("(c)(1) Income:", f"{CITE}(c)(1)(i)", **where) is None
    assert left_out("(ii) tips.", f"{CITE}(c)(1)(i)", **where) == "ii"


def test_a_reference_to_the_label_before_hides_no_list():
    for words, item in [
        ("see paragraph (2).", "3"),
        ("see paragraphs (2) and (4).", "3"),
        ("see (2)(i) and (1) of this section.", None),
        ("see (2)(i) of this section.", "3"),
        ("see (2) of this sectional plan.", None),
        ("see (c)(2).", "3"),
        ("see 9.9(2).", "3"),
        ("as in this paragraph (2).", None),
        ("as in that paragraph (2).", None),
        ("as in each paragraph (2).", None),
        ("as in the paragraph (2).", None),
        ("This paragraph (2).", None),
        ("as in the next paragraph (2).", None),
        ("as in these paragraphs (2).", None),
        ("See paragraph (2).", "3"),
        ("as in such paragraph (2).", None),
        ("as in any paragraph (2).", None),
        ("as in a paragraph (2).", None),
        ("as in subparagraph (2).", None),
        ("as in these paragraphs, (2).", None),
        ("see (2).", None),
        ("see (2)(i).", None),
    ]:
        text = printed("(c) Gains:", "(1) Pay.", f"(2) Costs, {words}", "(3) Rent.")
        assert left_out("(3) Rent.", f"{CITE}(c)(1)", text=text) == item


@pytest.mark.parametrize(
    "word", ["at", "by", "in", "of", "see", "to", "under", "with", "and", "or"]
)
def test_these_words_before_a_paragraph_make_a_reference(word):
    for words, item in [
        (f"{word} paragraph (2)", "3"),
        (f"{word} paragraphs (2)", "3"),
        (f"{word} subparagraph (2)", None),
        (f"x{word} paragraph (2)", None),
    ]:
        text = printed("(c) Gains:", "(1) Pay.", f"(2) Costs {words}.", "(3) Rent.")
        assert left_out("(3) Rent.", f"{CITE}(c)(1)", text=text) == item


def test_a_reference_before_the_label_before_hides_no_list():
    text = printed("(c) Gains, but see (2):", "(1) Pay.", "(2) Costs.", "(3) Rent.")
    assert left_out("(3) Rent.", f"{CITE}(c)(1)", text=text) == "3"
    # The cited (2) can also begin in the first line.
    assert left_out("(1) Pay.", f"{CITE}(c)(2)", text=text) is None


def test_a_list_without_its_first_item_has_no_plain_place():
    # The outline takes (2) and (3) for items under (C).
    lines = ["(c) Gains:", "(1) Pay:", "(i) wages, if:", "(A) old;", "(B) new;"]
    text = printed(*lines, "(C) lent. (2) Costs.", "(3) Tips.")
    for quote in ("(3) Tips.", "(2) Costs.", "(C) lent."):
        assert left_out(quote, f"{CITE}(c)(1)(i)(B)", text=text) is None


def test_a_label_past_the_known_ones_says_nothing():
    lines = [f"({number}) Kind {number}." for number in range(1, 102)]
    for last, item in ((99, "98"), (100, None), (101, None)):
        text = printed("(c) Kinds:", *lines[:last])
        assert left_out(lines[97], f"{CITE}(c)(1)", text=text) == item
    assert left_out(lines[99], f"{CITE}(c)(1)", text=text) is None
