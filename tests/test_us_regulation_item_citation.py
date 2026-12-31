"""A rule that cites a paragraph of a federal regulation may quote that paragraph.

All source text here is synthetic.
"""

import pytest

from axiom_encode.harness import proof_validator as pv
from axiom_encode.harness.us_regulation_item_scope import (
    stands_in_what_the_regulation_source_cites,
)

SECTION = "us/regulation/7/9999/9"
CITE = "7 CFR 9999.9"


def printed(*lines):
    return "\n\n".join(lines)


CLAUSE = printed(
    "(i) The agency counts the income, but not the income of:",
    *(f"({letter}) Group {letter};" for letter in "ABCDEF"),
)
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
    "(A) one month; or",
    "(B) a season; or",
    "(ii) a fee.",
)


def is_refused(quote, source, *, text=PARAGRAPH, unit=f"{SECTION}/c"):
    issues = pv._proof_excerpt_subsection_scope_issues(
        source_text=text,
        evidence_text=quote,
        rule_source=source,
        corpus_citation_path=unit,
        label="rule `r` proof atom 0",
        field="excerpt",
    )
    return bool(issues)


@pytest.mark.parametrize("quoted", "ABCDEF")
@pytest.mark.parametrize("cited", "ABCDEF")
@pytest.mark.parametrize("base", [f"{CITE}(c)(3)(i)", f"{SECTION}/c/3(i)"])
def test_each_letter_under_a_clause_reads_alike(quoted, cited, base):
    quote = f"({quoted}) Group {quoted};"
    unit = f"{SECTION}/c/3/i"
    refused = is_refused(quote, f"{base}({cited})", text=CLAUSE, unit=unit)
    assert refused == (quoted != cited)


@pytest.mark.parametrize("quoted", ["i", "ii", "iii", "iv", "v"])
@pytest.mark.parametrize("cited", ["i", "ii", "iii", "iv", "v"])
def test_each_clause_under_a_paragraph_reads_alike(quoted, cited):
    labels = ["i", "ii", "iii", "iv", "v"]
    text = printed("(1) These:", *(f"({label}) kind {label};" for label in labels))
    source = f"{CITE}(c)(1)({cited})"
    quote = f"({quoted}) kind {quoted};"
    refused = is_refused(quote, source, text=text, unit=f"{SECTION}/c/1")
    assert refused == (quoted != cited)


@pytest.mark.parametrize(
    ("quote", "tail"),
    [
        ("(C) the car is lent; or", "(c)(1)(ii)(C)"),
        ("(D) the car is shared.", "(c)(1)(ii)(D)"),
        ("(D) the car is shared.", "(c)(1)(ii)"),
        ("(D) the car is shared.", "(c)(1)"),
        ("(D) the car is shared.", "(c)"),
        ("(D) the car is shared.", ""),
        ("(D) the car is shared.", "(c)(1), (c)(2)(i)"),
        ("(D) the car is shared.", "(c)(1)(ii)(A)-(D)"),
        ("(D) the car is shared.", "(c)(1)(ii), including (A)–(D)"),
        ("(D) the car is shared.", "(c)(1)(ii), introductory text and (A)-(D)"),
        ("(D) the car is shared.", "(c)(1)(ii)(D), first sentence"),
        ("(D) the car is shared.", "(c)(2); 7 CFR 9999.9(c)(1)(ii)(D)"),
        ("(i) A house;", "(c)(1)(i)"),
        ("(ii) a fee.", "(c)(2)(ii)"),
        ("(ii) A car, if:", "(c)(1)(ii), introductory text"),
        ("(ii) A car, if:", "(c)(1)(ii), (c)(1)(ii)(A)"),
        ("(ii) A car, if: (A) the car is old; (B) the car is leased;", "(c)(1)(ii)"),
        ("(C) the car is lent; or (D) the car is shared.", "(c)(1)(ii)"),
    ],
)
def test_a_quote_inside_a_cited_provision_is_in_scope(quote, tail):
    assert not is_refused(quote, CITE + tail)


@pytest.mark.parametrize(
    ("quote", "tail"),
    [
        # Another item, or the same label at another place.
        ("(D) the car is shared.", "(c)(1)(ii)(C)"),
        ("(D) the car is shared.", "(c)(1)(i)(D)"),
        ("(D) the car is shared.", "(c)(1)(ii)(A)-(C)"),
        ("(ii) a fee.", "(c)(1)(ii)"),
        ("(ii) A car, if:", "(c)(2)(ii)"),
        # The quote goes on into an item that the source doesn't cite.
        ("(C) the car is lent; or (D) the car is shared.", "(c)(1)(ii)(C)"),
        ("(i) A house; (ii) A car, if:", "(c)(1)(i)"),
        # A level above that is cited only in part, or with an item under it.
        ("(D) the car is shared.", "(c)(1)(ii), introductory text"),
        ("(D) the car is shared.", "(c)(1)(ii) chapeau"),
        ("(D) the car is shared.", "(c)(1)(ii), first sentence"),
        ("(D) the car is shared.", "(c)(1)(ii), including (A)"),
        ("(ii) A car, if: (A) the car is old;", "(c)(1)(ii), introductory text"),
        # A list whose last item alone is cited in part leaves this open.
        ("(D) the car is shared.", "(c)(1)(ii), (c)(2), introductory text"),
        # Another paragraph, words on other law, a small letter.
        ("(D) the car is shared.", "(d)(1)(ii)(D)"),
        ("(D) the car is shared.", "(c)(1)(ii)(D), subject to (d)"),
        ("(D) the car is shared.", "(c)(1)(ii)(d)"),
    ],
)
def test_a_wrong_or_partial_citation_stays_refused(quote, tail):
    assert is_refused(quote, CITE + tail)


APPEALS = printed(
    "(a) A.",
    "(b) B.",
    "(c) Income:",
    "(1) wages.",
    "(d)-(h) [Reserved]",
    "(i) Appeals.",
)


@pytest.mark.parametrize(
    ("text", "unit", "quote", "tail"),
    [
        # (i) is a paragraph of the section, not a clause of (c)(1).
        (APPEALS, "", "(i) Appeals.", "(c)(1)"),
        (APPEALS, "", "(i) Appeals.", "(c)(1)(i)"),
        # The clauses belong to (2).
        (
            printed("(1) Wages.", "(2)Tips, if:", "(i) paid;", "(ii) kept."),
            "/c",
            "(i) paid;",
            "(c)(1)(i)",
        ),
        (
            printed("(1) Wages.", "\u00a0(2) Tips, if:", "(i) paid;", "(ii) kept."),
            "/c",
            "(i) paid;",
            "(c)(1)(i)",
        ),
        (
            printed("(1) Wages count. (2) Tips, if:", "(i) paid;", "(ii) kept."),
            "/c",
            "(i) paid;",
            "(c)(1)(i)",
        ),
        (
            printed(
                "(1) Wages.",
                "(2) A person in paragraph",
                "(3) of this section, if:",
                "(i) paid;",
                "(ii) kept.",
            ),
            "/c",
            "(i) paid;",
            "(c)(3)(i)",
        ),
        # The letters belong to (ii), or to a paragraph without a label.
        (
            printed(
                "(i) A house. (ii) A car, if:", "(A) old;", "(B) new;", "(C) lent."
            ),
            "/c/1",
            "(C) lent.",
            "(c)(1)(i)(C)",
        ),
        (
            printed(
                "(1) Wages:",
                "(i) a car;",
                "(ii) tips.",
                "Notice means:",
                "(A) a letter;",
                "(B) a call;",
                "(C) a visit.",
            ),
            "/c",
            "(C) a visit.",
            "(c)(1)(ii)(C)",
        ),
        # The quote goes on into the next item of the list above, on the same line.
        (
            printed("(1) Wages:", "(i) A car. (2) A house."),
            "/c",
            "(i) A car. (2) A house.",
            "(c)(1)(i)",
        ),
    ],
)
def test_an_unusual_print_proves_no_place(text, unit, quote, tail):
    assert is_refused(quote, CITE + tail, text=text, unit=SECTION + unit)


def test_words_that_stand_twice_are_in_scope_at_the_cited_place():
    text = printed(
        "(1) First time:",
        "(i) the day of the visit;",
        "(ii) one month.",
        "(2) Second time:",
        "(i) the day of the visit;",
        "(ii) six months.",
    )
    values = {"text": text, "unit": f"{SECTION}/f"}
    quote = "(i) the day of the visit;"
    assert not is_refused(quote, f"{CITE}(f)(2)(i)", **values)
    assert not is_refused(quote, f"{CITE}(f)(1)", **values)
    assert is_refused(quote, f"{CITE}(f)(2)(ii)", **values)


def cites(quote, source, *, text, unit):
    return stands_in_what_the_regulation_source_cites(
        source_text=text,
        evidence_text=quote,
        rule_source=source,
        corpus_citation_path=unit,
    )


@pytest.mark.parametrize(
    ("unit", "lines", "quote", "tail"),
    [
        (
            "c/1",
            ["(1) Gains:", "(ii) new;", "(iii) lent;", "(iv) old."],
            "(iii) lent;",
            "(c)(1)(iii)",
        ),
        (
            "c/1",
            ["(1) Gains:", "(i) hut:", "(B) new;", "(C) lent;", "(ii) old."],
            "(C) lent;",
            "(c)(1)(i)(C)",
        ),
    ],
)
def test_an_item_of_a_list_without_its_first_item_is_not_cited(
    unit, lines, quote, tail
):
    where = {"unit": f"{SECTION}/{unit}"}
    assert not cites(quote, CITE + tail, text=printed(*lines), **where)
    # With the first item of the list, the text shows the place.
    first = "(A) gas;" if "(B) new;" in lines else "(i) gas;"
    lines = [
        part for line in lines for part in ([first, line] if "new;" in line else [line])
    ]
    assert cites(quote, CITE + tail, text=printed(*lines), **where)


@pytest.mark.parametrize("tail", ["(b)", "", "(b)(2)", "(b), first sentence"])
def test_text_after_the_end_of_the_unit_is_not_in_the_unit(tail):
    text = printed("(b) Income:", "(1) pay;", "(2) tips.", "(c) Costs:", "(1) rent.")
    where = {"text": text, "unit": f"{SECTION}/b"}
    assert not cites("(c) Costs:", CITE + tail, **where)
    assert not cites("(2) tips. (c) Costs:", CITE + tail, **where)
    assert not cites("(1) rent.", CITE + tail, **where)
    assert cites("(2) tips.", f"{CITE}(b)", **where)
    where["text"] = "(b) Income: pay. (c) Costs: rent."
    assert not cites(where["text"], CITE + tail, **where)


def test_an_item_under_the_paragraph_after_the_unit_is_not_in_the_unit():
    text = printed("(a) Income:", "(1) pay;", "(2) tips.", "(b) Costs:", "(1) rent.")
    where = {"text": text, "unit": f"{SECTION}/a"}
    assert cites("(1) pay;", CITE, **where)
    assert not cites("(1) rent.", CITE, **where)


def test_a_part_of_the_unit_or_of_a_level_above_it_is_not_the_unit():
    where = {"text": CLAUSE, "unit": f"{SECTION}/c/3/i"}
    opening = "(i) The agency counts the income, but not the income of:"
    assert not cites("(C) Group C;", f"{CITE}(c)(3), first sentence", **where)
    assert not cites("(C) Group C;", f"{CITE}(c)(3)(i), first sentence", **where)
    assert not cites(opening, f"{CITE}(c)(3), first sentence", **where)
    assert cites("(C) Group C;", f"{CITE}(c)(3)", **where)
    assert cites(opening, f"{CITE}(c)(3)(i), first sentence", **where)
    # A blank before the first label, and a first line with the levels above.
    where["text"] = f"\n {CLAUSE}"
    assert cites(opening, f"{CITE}(c)(3)(i), first sentence", **where)
    text = printed("(c)(1) Income:", "(i) pay;", "(ii) tips.")
    assert cites("(ii) tips.", f"{CITE}(c)", text=text, unit=f"{SECTION}/c/1")


@pytest.mark.parametrize(
    ("items", "quote", "accepted"),
    [
        (("(i) One.",), "(i) One.", False),
        (("(i) One.", "(ii) Two."), "(i) One.", True),
        # (A) has one level only, and under the lone (i) the letters are a list.
        (("(i) One:", "(A) old;", "(B) new."), "(i) One:", False),
        (("(i) One:", "(A) old;", "(B) new."), "(B) new.", True),
        (("(i) One:", "(A) old;", "(B) new."), "(i) One: (A) old; (B) new.", False),
    ],
)
def test_a_lone_label_that_fits_two_levels_stays_refused(items, quote, accepted):
    where = {"text": printed("(3) Text.", *items), "unit": f"{SECTION}/a/3"}
    for tail in ("(a)", "(a)(3)", "(a)(3)(i)"):
        assert cites(quote, CITE + tail, **where) == accepted


def test_a_lone_letter_that_is_no_numeral_has_one_level():
    where = {"text": printed("(i) Text:", "(A) old."), "unit": f"{SECTION}/a/3/i"}
    assert cites("(A) old.", f"{CITE}(a)(3)(i)(A)", **where)
    where = {"text": printed("(a) Text:", "(1) old."), "unit": SECTION}
    assert cites("(a) Text:", f"{CITE}(a)", **where)


@pytest.mark.parametrize(
    "part",
    [", introductory text", ", first sentence", ", including (B)", ", (c)(1)(ii)(B)"],
)
def test_an_item_on_the_opening_line_is_not_the_opening(part):
    lines = ("(ii) Status. (A) The agency checks it.", "(B) It asks.", "(C) It waits.")
    where = {"text": printed(*lines), "unit": f"{SECTION}/c/1/ii"}
    source = f"{CITE}(c)(1)(ii)"
    assert not cites(lines[0], source + part, **where)
    assert cites("(ii) Status.", source + part, **where)
    assert cites(lines[0], source, **where)


def test_a_part_without_the_first_words_is_not_the_opening():
    where = {"text": PARAGRAPH, "unit": f"{SECTION}/c"}
    for item, quote in (("(c)(1)(i)", "(i) A house;"), ("(c)", "(c) Income")):
        assert not cites(quote, f"{CITE}{item}, second sentence", **where)
        assert not cites(quote, f"{CITE}{item}, last sentence", **where)
        assert cites(quote, f"{CITE}{item}, first and last sentences", **where)
        assert cites(quote, f"{CITE}{item}, chapeau", **where)


@pytest.mark.parametrize(
    ("lines", "quote"),
    [
        (("(ii)–(iv) [Reserved]", "(A) rent;", "(B) gas;", "(C) heat."), "(C) heat."),
        (("(ii)Costs:", "(A) rent;", "(B) gas;", "(C) heat."), "(C) heat."),
        (("(A) A house;", "Effective Date Note: It adds (C) A car."), "(C) A car."),
        (("(A) A house;", "(B) A hut.", "Notes: (C) A car."), "(C) A car."),
        (("[Reserved]",), "(i) Income counts. [Reserved]"),
    ],
)
def test_text_that_may_follow_the_unit_is_not_in_the_unit(lines, quote):
    where = {"text": printed("(i) Income counts.", *lines), "unit": f"{SECTION}/c/1/i"}
    for tail in ("", "(c)", "(c)(1)(i)"):
        assert not cites(quote, CITE + tail, **where)


@pytest.mark.parametrize(
    ("text", "quotes"),
    [
        (
            "(1) Gains:\n\n(i) old;\n(ii) new;\n(iii) lent.",
            ["(i) old; (ii) new;", "(ii) new;"],
        ),
        (
            "(1) Gains:\n\n(i) A house, or (ii) a hut.",
            ["(i) A house, or (ii) a hut.", "(ii) a hut."],
        ),
        (
            "(1) Gains:\n\n(i) A house, (A) old, (B) new.\n\n(ii) A hut.",
            ["(i) A house, (A) old, (B) new.", "(B) new."],
        ),
    ],
)
def test_a_label_that_the_outline_does_not_place_stays_refused(text, quotes):
    where = {"text": text, "unit": f"{SECTION}/c/1"}
    for quote in quotes:
        assert not cites(quote, f"{CITE}(c)(1)(i)", **where)


def test_a_reference_to_the_next_item_is_read_as_its_label():
    # Strict: the excerpt could go on into (ii).
    text = printed("(1) Gains:", "(i) Not under (ii) here.", "(ii) A hut.")
    where = {"text": text, "unit": f"{SECTION}/c/1"}
    assert not cites("(i) Not under (ii) here.", f"{CITE}(c)(1)(i)", **where)
    assert cites("(i) Not under", f"{CITE}(c)(1)(i)", **where)
    lines = ("(i) Not under (iii) or 9.9(ii).", "(ii) A hut.", "(iii) A car.")
    where["text"] = printed("(1) Gains:", *lines)
    assert cites(lines[0], f"{CITE}(c)(1)(i)", **where)


def test_a_list_longer_than_the_known_labels_stays_refused():
    lines = [f"({number}) Kind {number}." for number in range(1, 102)]
    where = {"text": printed("(a) Kinds:", *lines[:99]), "unit": f"{SECTION}/a"}
    assert cites(lines[97], f"{CITE}(a)(98)", **where)
    # The label after (99) isn't known, so its end could stand unseen in the quote.
    assert not cites(lines[98], f"{CITE}(a)(99)", **where)
    where["text"] = printed("(a) Kinds:", *lines)
    for number in (98, 99, 100):
        assert not cites(lines[number - 1], f"{CITE}(a)({number})", **where)


GAPS = [", or ", " or ", ", and ", ", ", "\n", ". ", "; ", ": ", "; or ", " ", "—"]


@pytest.mark.parametrize("gap", GAPS)
def test_the_next_item_of_a_list_above_is_not_under_the_item_before_it(gap):
    # Because (3) follows, the outline takes (2) for an item under (C).
    lines = ["(c) Gains:", "(1) Pay:", "(i) wages, if:", "(A) old;", "(B) new;"]
    lines += [f"(C) lent{gap}(2) Costs, if:", "(i) rent;", "(ii) gas.", "(3) Tips."]
    where = {"text": printed(*lines), "unit": f"{SECTION}/c"}
    for item in ("(c)(1)(i)(C)", "(c)(1)(i)", "(c)(1)"):
        assert not cites(lines[5], CITE + item, **where)
        assert not cites("(ii) gas.", CITE + item, **where)
        assert not cites("(3) Tips.", CITE + item, **where)
    # A text with such a gap proves no place, also not before it.
    assert not cites("(B) new;", f"{CITE}(c)(1)(i)(B)", **where)
    where["text"] = printed(*lines[:5], "(C) lent.", "(ii) tips.", "(2) Costs.")
    assert cites("(B) new;", f"{CITE}(c)(1)(i)(B)", **where)


@pytest.mark.parametrize("gap", GAPS)
@pytest.mark.parametrize(
    "part",
    [", introductory text", ", first sentence", ", including (B)", ", (c)(1)(ii)(C)"],
)
@pytest.mark.parametrize(
    "rest", ["", "(B) New.\n\n", "(B) New.\n\n(C) It is lent.\n\n"]
)
def test_an_unseen_item_on_the_opening_line_is_not_the_opening(gap, part, rest):
    line = f"(ii) Status{gap}(A) It is old."
    text = printed("(1) Gains:", "(i) Rent.", line, f"{rest}(iii) A car.")
    where = {"text": text, "unit": f"{SECTION}/c/1"}
    source = f"{CITE}(c)(1)(ii)"
    assert not cites(line, source + part, **where)
    # A label after a single line break is no part of the line, so (B) has a gap.
    accepted = gap != "\n" or not rest
    assert cites("(ii) Status", source + part, **where) == accepted


def test_a_reference_on_the_opening_line_is_part_of_the_opening():
    line = "(ii) Status under paragraph (A), if:"
    lines = ["(1) Gains:", "(i) Rent.", line, "(A) old;", "(B) new.", "(iii) A car."]
    text = printed(*lines)
    where = {"text": text, "unit": f"{SECTION}/c/1"}
    assert cites(line, f"{CITE}(c)(1)(ii), introductory text", **where)
    where["text"] = text.replace("Rent.", "Rent under (A).").replace(line, "(ii) If:")
    assert cites("(ii) If:", f"{CITE}(c)(1)(ii), introductory text", **where)


def test_an_item_that_can_go_on_a_list_inside_a_line_stays_refused():
    lines = ["(1) Pay:", "(i) rent.", "(ii) costs:", "(A) gas:", "(1) old:"]
    lines += ["(i) a hut, and (ii) a car;", "(iii) a boat.", "(iv) Tips."]
    where = {"text": printed(*lines), "unit": f"{SECTION}/c/1"}
    assert not cites("(iii) a boat.", f"{CITE}(c)(1)(iii)", **where)
    where["text"] = where["text"].replace("(ii) a car", "a car")
    assert cites("(iii) a boat.", f"{CITE}(c)(1)(iii)", **where)


UNSEEN = [", or ", " or ", ", and ", ", "]


@pytest.mark.parametrize("gap", [*UNSEEN, "\n", ". ", "; ", ": ", "; or "])
@pytest.mark.parametrize(
    ("text", "quote", "tail"),
    [
        # The quote goes on into the next item of a list above.
        (
            "(1) Gains:/(i) A house:/(A) new;/(B) old;/(C) lent{}(ii) a hut.",
            "(C) lent{}(ii) a hut.",
            "(c)(1)(i)(C)",
        ),
        (
            "(1) Gains:/(i) A house:/(A) new;/(B) old;/(C) lent{}(ii) a hut.",
            "(C) lent{}(ii) a hut.",
            "(c)(1)(i)",
        ),
        (
            "(1) Gains:/(i) A house:/(A) new;/(B) lent{}(2) a hut.",
            "(B) lent{}(2) a hut.",
            "(c)(1)(i)(B)",
        ),
        # The list belongs to an item that begins inside a line.
        (
            "(1) Gains:/(i) A house{}(ii) a car, if:/(A) old;/(B) new;/(C) lent.",
            "(C) lent.",
            "(c)(1)(i)(C)",
        ),
        (
            "(1) Gains:/(i) A house{}(ii) a car, if:/(A) old;/(B) new;/(C) lent.",
            "(C) lent.",
            "(c)(1)(i)",
        ),
        (
            "(1) Gains:/(i) A house:/(A) new{}(ii) a hut:/(B) old;/(C) lent.",
            "(C) lent.",
            "(c)(1)(i)(C)",
        ),
        ("(1) Gains{}(2) costs, if:/(i) paid;/(ii) kept.", "(ii) kept.", "(c)(1)(ii)"),
        # The opening line of the unit, with two of its items.
        (
            "(1) A house{}(2) a hut, if:/(i) old;/(ii) new.",
            "(1) A house{}(2) a hut, if: (i) old;",
            "(c)(1)",
        ),
    ],
)
def test_an_item_that_begins_inside_a_line_is_not_cited(gap, text, quote, tail):
    where = {"text": text.format(gap).replace("/", "\n\n"), "unit": f"{SECTION}/c/1"}
    assert not cites(quote.format(gap), CITE + tail, **where)


@pytest.mark.parametrize("gap", UNSEEN)
def test_the_level_that_holds_both_items_covers_the_quote(gap):
    lines = f"(1) Gains:/(i) A house{gap}(ii) a car, if:/(A) old;/(B) new."
    where = {"text": lines.replace("/", "\n\n"), "unit": f"{SECTION}/c/1"}
    assert cites("(B) new.", f"{CITE}(c)(1)", **where)
    assert not cites("(B) new.", f"{CITE}(c)(1)(i)", **where)


@pytest.mark.parametrize("gap", GAPS)
@pytest.mark.parametrize("more", [", introductory text", ", first sentence", ", (iii)"])
def test_an_item_that_can_begin_elsewhere_in_its_list_stays_refused(gap, more):
    # The boat is (c)(2)(i)(A)(1)(ii), and (c)(2)(ii) begins in the line of (B).
    text = printed(
        "(2) Costs:",
        "(i) rent:",
        "(A) a house:",
        "(1)(i) a car;",
        "(ii) a boat;",
        f"(B) a wage{gap}(ii) a tip;",
        "(iii) a gift.",
    )
    where = {"text": text, "unit": f"{SECTION}/c/2"}
    assert not cites("(ii) a boat;", f"{CITE}(c)(2)(ii){more}", **where)


@pytest.mark.parametrize(
    ("text", "quote", "tail"),
    [
        # The wage is under (1), and the text has no (c)(2)(iii).
        (
            "(2) Pay: / (i) rent: / (A) gas: / (1) cost: / (i) a hut, or (ii) a boat; / "
            "(iii) wage; / (iv) fee. / (2) tips: / (i) old; / (ii) new.",
            "(iii) wage;",
            "(c)(2)(iii)",
        ),
        # The boat is under (1), and the text has no (c)(2)(ii).
        (
            "(2) Pay: / (i) rent: / (A) gas: / (1)(i) a hut; / "
            "(ii) a boat, or (B) wage; / (C) tips.",
            "(ii) a boat,",
            "(c)(2)(ii), introductory text",
        ),
    ],
)
def test_a_provision_that_does_not_exist_holds_no_quote(text, quote, tail):
    where = {"text": text.replace(" / ", "\n\n"), "unit": f"{SECTION}/c/2"}
    assert not cites(quote, CITE + tail, **where)


@pytest.mark.parametrize("gap", GAPS)
def test_an_unseen_item_on_the_first_line_of_the_unit_is_not_the_opening(gap):
    # The first line of the unit needs no proven place, also in a text with a gap. The
    # outline reads (B) in this line and no (A).
    line = f"(ii) Status{gap}(A) It is old"
    text = printed(f"{line}, and (B) new.", "(C) It is lent.")
    where = {"text": text, "unit": f"{SECTION}/c/1/ii"}
    source = f"{CITE}(c)(1)(ii), introductory text"
    assert not cites(line, source, **where)
    assert cites("(ii) Status", source, **where)


def test_an_item_that_can_begin_before_its_place_stays_refused():
    # The boat is (c)(2)(i)(A)(1)(i), and (c)(2)(i) begins in the first line.
    text = printed(
        "(2) Rent.\n(i) A car. (A) A gain, or (1) a hut:", "(i) a boat;", "(ii) a tip."
    )
    where = {"text": text, "unit": f"{SECTION}/c/2"}
    assert not cites("(i) a boat;", f"{CITE}(c)(2)(i), first sentence", **where)


@pytest.mark.parametrize("gap", GAPS)
def test_a_level_above_the_item_that_can_begin_elsewhere_stays_refused(gap):
    lines = ["(2) a tip:", "(i) wet;", "(ii) dry."]
    text = printed("(c) Gains:", f"(1) pay{gap}(2)(i)(A)(1) a fee;", *lines)
    where = {"text": text, "unit": f"{SECTION}/c"}
    assert not cites("(ii) dry.", f"{CITE}(c)(2)(ii)", **where)
    assert cites(
        "(ii) dry.",
        f"{CITE}(c)(2)(ii)",
        **where | {"text": text.replace("(2)(i)(A)(1) a", "a")},
    )


def test_the_same_label_in_another_list_is_no_other_place():
    lines = ("(1) pay:", "(i) x, or (ii) y;", "(2) tip:", "(i) a;", "(ii) b.")
    text = printed("(c) Gains:", *lines)
    where = {"text": text, "unit": f"{SECTION}/c"}
    assert cites("(ii) b.", f"{CITE}(c)(2)(ii), first sentence", **where)


def test_only_the_list_of_the_item_itself_can_hold_another_place():
    lines = ["(i) tax:", "(A) x;", "(B) y;", "(C) b;", "(D) q.", "(ii) hut or (C) red."]
    where = {"text": printed("(c) X:", "(1) pay:", *lines, "(2) z.")}
    where["unit"] = f"{SECTION}/c"
    assert cites("(C) b;", f"{CITE}(c)(1)(i)(C)", **where)


def test_a_quote_up_to_an_inline_item_does_not_hold_it():
    text = printed("(1) Gains:", "(i) A house—(A) old;", "(B) new.", "(ii) Hut.")
    where = {"text": text, "unit": f"{SECTION}/c/1"}
    assert cites("(i) A house—", f"{CITE}(c)(1)(i), introductory text", **where)


def test_the_same_label_at_a_deeper_level_is_not_the_next_item():
    lines = ["(1) Gains:", "(i) A car:", "(A) old:", "(1) lent:", "(i) paid;"]
    lines += ["(ii) free.", "(2) kept.", "(B) new.", "(ii) A hut.", "(iii) A boat."]
    where = {"text": printed(*lines), "unit": f"{SECTION}/c/1"}
    assert cites("(ii) free.", f"{CITE}(c)(1)(i)", **where)
    assert not cites("(ii) free.", f"{CITE}(c)(1)(ii)", **where)


@pytest.mark.parametrize(
    ("unit", "lines", "quote", "tail", "accepted"),
    [
        # The label after a level counts from the start of that level on.
        (
            "/c/1",
            ("(1) Gains, but see (ii):", "(i) A house;", "(ii) A hut."),
            "(i) A house;",
            "(c)(1)(i)",
            True,
        ),
        # One reading takes "(i) red" for (i) again. The unit still begins above.
        (
            "/c/2/i",
            ("(i) Pay, or (ii) cost:", "(A) hut:", "(1) old:", "(i) red.", "(B) new."),
            "(i) Pay, or (ii) cost:",
            "(c)(2)(i)",
            False,
        ),
        # The unit ends before the paragraph after it, so "(2)" is a reference.
        (
            "/c/1/i",
            ("(i) Old, as (2) says:", "(A) new;", "(B) lent."),
            "(B) lent.",
            "(c)(1)(i)(B)",
            True,
        ),
        # A unit without its own label: the list can belong to (d).
        (
            "/c",
            ("Gains count, or (d) costs, if:", "(1) old;", "(2) new."),
            "(1) old;",
            "(c)(1)",
            False,
        ),
        (
            "/c",
            ("Gains count, if:", "(1) old;", "(2) new."),
            "(1) old;",
            "(c)(1)",
            True,
        ),
    ],
)
def test_where_the_next_label_counts(unit, lines, quote, tail, accepted):
    where = {"text": printed(*lines), "unit": SECTION + unit}
    assert cites(quote, CITE + tail, **where) == accepted


@pytest.mark.parametrize(
    ("words", "is_reference"),
    [
        ("paragraph (ii)", True),
        ("paragraphs (ii) and (iv)", True),
        ("(ii)(A) of\nthis\nsection", True),
        # The label could begin the next item here.
        ("paragraph (iv), or (ii)", False),
        ("(iv) of this section, or (ii)", False),
        ("this paragraph (ii)", False),
        ("the next paragraph (ii)", False),
        ("a part (ii)", False),
        # "(i)" is the item's own label here, and "of this section" stands later.
        ("(i) and (ii) of this section", False),
        ("a subparagraph, (ii)", False),
        ("(ii) of this kind", False),
        ("(ii) for a part of this section", False),
        ("(ii) of this sectional plan", False),
    ],
)
def test_a_reference_to_a_paragraph_begins_no_item(words, is_reference):
    lines = (f"(i) A car under {words} counts, if:", "(A) old;", "(B) new.")
    where = {"text": printed("(1) Gains:", *lines, "(ii) Hut.", "(iii) Boat.")}
    where["unit"] = f"{SECTION}/c/1"
    for quote, item in ((lines[0], "(c)(1)(i)"), ("(B) new.", "(c)(1)(i)(B)")):
        assert cites(quote, CITE + item, **where) == is_reference


@pytest.mark.parametrize(
    "reference",
    [
        "that paragraph (i) names",
        "under paragraph (i)",
        "under (i) of this section",
        "Paragraph (i) names",
        "paragraphs (i) and (iv) name",
        "that clause (i) names",
        "under subparagraph (i)",
        "under paragraph (b)(1) or (i)",
        "of (i) kinds",
    ],
)
@pytest.mark.parametrize("gap", [", or ", "\n  "])
def test_a_reference_is_not_the_label_before_an_item_inside_a_line(reference, gap):
    # One reading takes (i) and (ii) for items under (1), but (ii) can follow (i) Rent.
    lines = [
        "(2) Pay:",
        "(i) Rent:",
        "(A) old:",
        f"(1) a car {reference}{gap}(ii)(A) x;",
    ]
    lines += ["(B) a fee;", "(C) a tip."]
    where = {"text": printed(*lines), "unit": f"{SECTION}/c/2"}
    for item in ("(c)(2)(i)(C)", "(c)(2)(i)"):
        assert not cites("(C) a tip.", CITE + item, **where)
    where["text"] = where["text"].replace(f" {reference}{gap}(ii)(A) x", "")
    assert cites("(C) a tip.", f"{CITE}(c)(2)(i)(C)", **where)


def test_a_reference_with_its_levels_is_no_label():
    lines = ("(i) Not under (c)(1)(ii) here.", "(ii) A hut.")
    where = {"text": printed("(1) Gains:", *lines), "unit": f"{SECTION}/c/1"}
    assert cites(lines[0], f"{CITE}(c)(1)(i)", **where)


def test_each_provision_keeps_its_own_words_for_a_part():
    text = printed(
        "(c) Gains:",
        "(1) Old:",
        "(i) a hut. It is wood.",
        "(ii) a car. It is lent.",
        "(2) New.",
    )
    where = {"text": text, "unit": f"{SECTION}/c"}
    quote = "(ii) a car."
    rest = "(c)(2), first sentence"
    assert not cites(quote, f"{CITE}(c)(1)(ii), second sentence, and {rest}", **where)
    assert cites(quote, f"{CITE}(c)(1)(ii), first sentence, and {rest}", **where)


def test_a_quote_must_begin_at_an_item_and_not_only_reach_one():
    text = printed("(1) Gains:", "(i) A house or (C) hut.", "(ii) A car.")
    where = {"text": text, "unit": f"{SECTION}/c/1"}
    for item in ("(c)(1)", "(c)(1)(ii)"):
        assert not cites("(C) hut. (ii) A car.", CITE + item, **where)


def test_the_opening_line_ends_at_the_line_break():
    text = "(1) Gains:\n\n(i) A house.\nThe agency asks.\n\n(ii) A car."
    where = {"text": text, "unit": f"{SECTION}/c/1"}
    source = f"{CITE}(c)(1)(i)"
    assert cites("(i) A house.", f"{source}, first sentence", **where)
    quote = "(i) A house. The agency asks."
    assert not cites(quote, f"{source}, first sentence", **where)
    assert cites(quote, source, **where)


def test_a_note_after_the_last_item_is_not_in_the_item():
    note = "Effective Date Note: At 80 FR 1, this paragraph was amended."
    where = {"text": printed("(1) Gains:", "(i) Old.", "(ii) New.", note)}
    where["unit"] = f"{SECTION}/c/1"
    for item in ("(c)(1)", "(c)(1)(ii)"):
        assert not cites(f"(ii) New. {note}", CITE + item, **where)


def test_a_quote_may_go_over_items_of_one_cited_provision():
    where = {"text": PARAGRAPH, "unit": f"{SECTION}/c"}
    quote = "(ii) a fee."
    over = "(B) a season; or (ii) a fee."
    assert cites(over, f"{CITE}(c)(2)", **where)
    assert not cites(over, f"{CITE}(c)(2)(i)", **where)
    assert not cites(over, f"{CITE}(c)(2)(ii)", **where)
    assert cites(quote, f"{CITE}(c)(2)(ii)", **where)
