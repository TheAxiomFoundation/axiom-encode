"""The item that an excerpt of a federal regulation opens must be one that the rule cites.

All source text here is synthetic.
"""

from string import ascii_uppercase

import pytest

from axiom_encode.harness import proof_validator as pv
from axiom_encode.harness.us_regulation_item_scope import (
    cited_chains,
    item_that_the_regulation_source_leaves_out,
    items_that_open,
)

SECTION = "us/regulation/7/9999/9"
CITE = "7 CFR 9999.9"
PARAGRAPH = "\n\n".join(
    [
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
        "(C) a season:",
        "(1) in the north;",
        "(2) in the south; or",
        "(ii) a fee.",
        "(3) A loan.",
    ]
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
    issues = pv._proof_excerpt_subsection_scope_issues(label="r", field="x", **values)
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
    ("(C) a season:", "(c)(2)(i)(C)"),
    ("(1) in the north;", "(c)(2)(i)(C)(1)"),
    ("(ii) a fee.", "(c)(2)(ii)"),
    ("(3) A loan.", "(c)(3)"),
]


def chain(cited):
    return tuple(cited.strip("()").split(")("))


@pytest.mark.parametrize(("quote", "item"), ITEMS)
def test_an_item_has_the_chain_of_its_place(quote, item):
    assert items_that_open(PARAGRAPH, quote, UNIT) == (chain(item),)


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
        "(c)(1)(ii)(A)-(C)",
        "(c)(1)(ii)(A), (B), and (C)",
        "(c)(1)(ii), including (A)–(C)",
        "(c)(1)(ii)(A) through (D)",
        "(c)(1)(ii)(C), first sentence",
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
        "(c)(1)(ii), including (A)",
    ],
)
def test_lists_and_ranges_without_the_item_leave_it_out(tail):
    source = CITE + tail
    above = "(c)(1)(ii)," in tail
    assert left_out("(C) the car is lent; or", source) == (None if above else "C")


@pytest.mark.parametrize(
    "source",
    [
        "",
        "Regulation on income",
        "8 CFR 9999.9(c)(2)",
        "7 CFR 9999.90(c)(2)",
        "7 CFR 9999.9-1(c)(2)",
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
        "7 CFR 9999.9(c)(2)(3x)",
        "7 CFR 9999.9(c)(2), first sentence(1)",
        "7 CFR 9999.9(c)(2) (3)",
        "7 CFR 9999.9(c)(2)-(3)(i)",
        "7 CFR 9999.9(c)(2), (3)x",
        "7 CFR 9999.9(c)(2)(i), including (iii)",
        "us/regulation/7/9999/90/c/2",
        "us/regulation/7/9999/9/c/2x",
    ],
)
def test_a_source_that_is_no_plain_citation_of_the_unit_says_nothing(source):
    assert cited_chains(source, UNIT) == ()
    assert left_out("(ii) A car, if:", source) is None


@pytest.mark.parametrize(
    ("tail", "chains"),
    [
        ("(c)(1)(i), (ii)", ["(c)(1)(i)", "(c)(1)(ii)"]),
        ("(c)(1)(iv), (v)", ["(c)(1)(iv)", "(c)(1)(v)"]),
        ("(c)(1), (i)", ["(c)(1)", "(c)(1)(i)"]),
        (
            "(c)(1), (i)-(iii)",
            ["(c)(1)"] + [f"(c)(1)({n})" for n in ("i", "ii", "iii")],
        ),
        ("(c)(1), (v)-(vi)", ["(c)(1)", "(c)(1)(v)", "(c)(1)(vi)"]),
        ("(c)(1)(i)(A), (B)(2)", ["(c)(1)(i)(A)", "(c)(1)(i)(B)(2)"]),
        ("(c)(1)(i)(A), (ii)", ["(c)(1)(i)(A)", "(c)(1)(ii)"]),
        ("(c)(1) and (2)", ["(c)(1)", "(c)(2)"]),
        ("(c)(1), paragraphs (2) and (4)", ["(c)(1)", "(c)(2)", "(c)(4)"]),
        ("(c)(1), (c)(1)", ["(c)(1)"]),
        ("(c), chapeau and (1)-(2)", ["(c)", "(c)(1)", "(c)(2)"]),
        ("(c)(1) introductory text", ["(c)(1)"]),
        # (v) is a paragraph or a clause, and (2) a paragraph or an item under (A).
        ("(c)(1), (v)", None),
        ("(c)(1)(iv), (ii)", None),
        ("(c)(1)(i)(A), (3)", None),
        ("(c)(1)(i)(A)(1), (2)", None),
    ],
)
def test_a_label_without_its_section_has_one_place(tail, chains):
    expected = () if chains is None else tuple(map(chain, chains))
    assert cited_chains(CITE + tail, UNIT) == expected


def test_a_section_by_its_corpus_address_reads_the_same():
    assert cited_chains(f"{UNIT}/1(i); {UNIT}(2)", UNIT) == (
        ("c", "1", "i"),
        ("c", "2"),
    )


@pytest.mark.parametrize(
    "text",
    [
        # A label is absent, comes twice or fits two levels.
        "(1) One:\n\n(i) a;\n\n(iii) c.",
        "(1) One:\n\n(i) a;\n\n(i) b.",
        "(2) Two:\n\n(i) a;\n\n(ii) b.",
        "(1) One:\n\n(A) a;\n\n(B) b.",
        "(1) One:\n\n(i) a:\n\n(A) b:\n\n(1) c.\n\n(2) d.",
        "(1) One:\n\n(i) a;\n\n(ii) b.\n\n(II) c.",
        "(1) One:\n\n(i) a;\n\n(ii) b.\n\n(ab) c.",
        # The label of the unit comes again, or the next one after the unit.
        "(1) One:\n\n(i) a;\n\n(ii) b.\n\n(d) c.",
        "(1) One:\n\n(i) a;\n\n(ii) b.\n\n(e) c.",
    ],
)
def test_a_unit_whose_labels_have_no_one_place_says_nothing(text):
    assert items_that_open(text, "(i) a", f"{SECTION}/d") == ()


def test_a_paragraph_after_h_or_a_first_clause_says_nothing():
    text = "(g) One.\n\n(h) Two:\n\n(1) a.\n\n(i) Three."
    head = "\n\n".join(f"({letter}) Text." for letter in "abcdef")
    assert items_that_open(f"{head}\n\n{text}", "(i) Three.", SECTION) == ()
    assert items_that_open(f"{head}\n\n(g) One.", "(g) One.", SECTION) == (("g",),)


@pytest.mark.parametrize(
    "quote",
    [
        "",
        " ",
        "the car is old;",
        "A house;",
        "(A) the car is new;",
        # It goes on into the next item.
        "(A) the car is old;\n\n(B) the car is leased;",
        "(ii) A car, if:\n\n(A) the car is old;\n\n(B) the car is leased;\n\n"
        "(C) the car is lent; or\n\n(D) the car is shared.\n\n(2) A payment",
    ],
)
def test_a_quote_that_is_not_one_item_says_nothing(quote):
    assert items_that_open(PARAGRAPH, quote, UNIT) == ()


@pytest.mark.parametrize("end", ["Wages. ", "Wages—", "Wages are: ", "Wages:"])
def test_a_list_may_open_inside_the_line_of_the_item_above(end):
    text = f"(1) {end}(i) pay;\n\n(ii) tips.\n\n(2) {end}(i) One. (A) Pay.\n\n(B) Tips."
    unit = f"{SECTION}/d"
    assert items_that_open(text, "(i) pay;", unit) == (("d", "1", "i"),)
    assert items_that_open(text, "(ii) tips.", unit) == (("d", "1", "ii"),)
    assert items_that_open(text, "(i) One.", unit) == (("d", "2", "i"),)
    assert items_that_open(text, "(A) Pay.", unit) == (("d", "2", "i", "A"),)
    assert items_that_open(text, "(B) Tips.", unit) == (("d", "2", "i", "B"),)


@pytest.mark.parametrize(
    "text",
    [
        # Not the end of a heading or a sentence, or the first label comes twice.
        "(1) Wages (i) pay;\n\n(ii) tips.",
        "(1) Wages, as in paragraph (i) pay;\n\n(ii) tips.",
        "(1) Wages. (i) Pay. (i) Gifts.\n\n(ii) tips.",
        "(1) Wages. (i)Pay.\n\n(ii) tips.",
        "(1) Wages. (ii) Pay.\n\n(iii) tips.",
        "(1) Wages.\nSee: (i) Pay.\n\n(ii) tips.",
        # The second list goes on from the line before the last one.
        "(1) Wages. (i) Pay.\n\n(2) Tips.\n\n(ii) Gifts.",
        "(1) Wages. (i) Pay.\n\n(2)(ii) Gifts.",
    ],
)
def test_a_list_that_does_not_open_plainly_inside_a_line_says_nothing(text):
    assert items_that_open(text, "(ii) tips.", f"{SECTION}/d") == ()
    assert items_that_open(text, "(1) Wages", f"{SECTION}/d") == ()


def test_an_inside_label_counts_only_if_the_next_line_needs_it():
    text = "(1) Wages. (i) Pay.\n\n(2) Tips."
    unit = f"{SECTION}/d"
    assert items_that_open(text, "(2) Tips.", unit) == (("d", "2"),)
    assert items_that_open(text, "(i) Pay.", unit) == ()


def test_a_label_with_a_place_in_each_reading_says_nothing():
    # (i) is the paragraph after (h), or the first clause under (h)(1).
    head = "\n\n".join(f"({letter}) Text." for letter in "abcdefg")
    text = f"{head}\n\n(h) Pay. (1) It counts if:\n\n(i) it is paid."
    assert items_that_open(text, "(a) Text.", SECTION) == ()


def test_a_quote_inside_an_item_gives_no_finding():
    assert left_out("the car is old;", f"{CITE}(c)(2)") is None


def test_a_long_list_goes_on_with_double_letters():
    lines = [f"({letter}) Text {letter}." for letter in ascii_uppercase]
    text = "\n\n".join([*lines, "(AA) More.", "(BB) The end."])
    unit = f"{SECTION}/c/1/i"
    assert items_that_open(text, "(AA) More.", unit) == (("c", "1", "i", "AA"),)
    assert (
        left_out("(BB) The end.", f"{CITE}(c)(1)(i)(AA)", text=text, unit=unit) == "BB"
    )


def test_a_bracket_inside_a_word_is_no_label():
    text = "(1) The owner pays.\n\n(s)he may ask for time.\n\n(2) A loan."
    assert items_that_open(text, "(2) A loan.", f"{SECTION}/d") == (("d", "2"),)


def test_a_quote_may_hold_the_items_under_its_own():
    quote = "(ii) A car, if: (A) the car is old; (B) the car is leased;"
    assert left_out(quote, f"{CITE}(c)(2)") == "ii"
    assert left_out(quote, f"{CITE}(c)(1)(ii)(A)") is None


def test_words_that_stand_twice_must_be_left_out_at_each_place():
    text = "\n\n".join(
        [
            "(1) First time, until the later of:",
            "(i) the day of the visit;",
            "(ii) one month.",
            "(2) Second time, until the later of:",
            "(i) the day of the visit;",
            "(ii) six months.",
            "(3) Other cases: the day of the visit.",
        ]
    )
    quote = "(i) the day of the visit;"
    where = {"text": text, "unit": f"{SECTION}/f"}
    assert left_out(quote, f"{CITE}(f)(1)(i)", **where) is None
    assert left_out(quote, f"{CITE}(f)(2)(i)", **where) is None
    assert left_out(quote, f"{CITE}(f)(3)", **where) == "i"


def test_words_that_also_stand_inside_a_line_say_nothing():
    text = "(1) One.\n\n(2) Two, but see (1) One."
    assert items_that_open(text, "(1) One.", f"{SECTION}/f") == ()


def test_two_labels_on_one_line_are_no_single_item():
    text = "(1)(i) A house;\n\n(ii) a car.\n\n(2) A loan."
    unit = f"{SECTION}/d"
    assert items_that_open(text, "(1)(i) A house;", unit) == ()
    assert items_that_open(text, "(ii) a car.", unit) == (("d", "1", "ii"),)


@pytest.mark.parametrize(
    ("line", "read"),
    [
        ("(1) a house; (2) a car", False),
        ("(1) a house;(2) a car", False),
        ("(1) a house, or— (2) a car", False),
        ("(1) a house under paragraph (2) of this section", True),
        ("(1) a house under paragraph (b)(2) of this section", True),
        ("(1) a house under 7 CFR 9998.1(d)(2)", True),
        ("(1) a house under Part 7(2)", True),
    ],
)
def test_the_next_item_on_the_same_line_says_nothing(line, read):
    text = f"{line}\n\n(2) a boat"
    found = items_that_open(text, "(1) a house", f"{SECTION}/d")
    assert found == ((("d", "1"),) if read else ())


@pytest.mark.parametrize("mark", ["“", '"', "‘", "'", "``"])
def test_an_item_after_an_open_quotation_is_no_item_of_the_unit(mark):
    text = f"(1) The form says: {mark}Tick one:\n\n(2) a house;\n\n(3) a car."
    assert items_that_open(text, "(2) a house;", f"{SECTION}/d") == ()


@pytest.mark.parametrize("mark", ["\r", "\r\n", "\u2028", "\x85"])
def test_each_line_break_character_ends_a_line(mark):
    text = f"(1) a house;{mark}(2) a car."
    assert items_that_open(text, "(1) a house;", f"{SECTION}/d") == (("d", "1"),)


@pytest.mark.parametrize("own", ["(ii) A car:", "(ii) A car: ", "A car:"])
def test_the_unit_may_begin_with_its_own_label(own):
    text = f"{own}\n\n(A) old;\n\n(B) new."
    unit = f"{SECTION}/c/1/ii"
    assert left_out("(B) new.", f"{CITE}(c)(1)(ii)(A)", text=text, unit=unit) == "B"
    assert left_out("(B) new.", f"{CITE}(c)(1)(ii)", text=text, unit=unit) is None
    if own.startswith("("):
        assert items_that_open(text, "(ii) A car:", unit) == (("c", "1", "ii"),)


@pytest.mark.parametrize(
    "unit",
    [
        "",
        "us/statute/7/9999/c",
        "us/guidance/7/9999/9/c",
        "us-ne/regulation/7/9999/9/c",
        "us/regulation/7/9999/9/C",
        "us/regulation/7/9999/9/c/i",
        "us/regulation/7/9999/9/c/1/i/A/1/i/A",
        "us/regulation/7/9999",
    ],
)
def test_other_documents_and_other_addresses_say_nothing(unit):
    assert items_that_open(PARAGRAPH, "(3) A loan.", unit) == ()
    assert cited_chains(f"{CITE}(c)(1)", unit) == ()
