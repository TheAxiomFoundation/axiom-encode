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


@pytest.mark.parametrize("tail", ["(b)", "", "(b)(2)", "(b), first sentence"])
def test_text_after_the_end_of_the_unit_is_not_in_the_unit(tail):
    text = printed("(b) Income:", "(1) pay;", "(2) tips.", "(c) Costs:", "(1) rent.")
    where = {"text": text, "unit": f"{SECTION}/b"}
    assert not cites("(c) Costs:", CITE + tail, **where)
    assert not cites("(2) tips. (c) Costs:", CITE + tail, **where)
    assert cites("(2) tips.", f"{CITE}(b)", **where)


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
