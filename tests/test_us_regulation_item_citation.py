"""A rule that cites the item of a federal regulation may quote that item.

All source text here is synthetic.
"""

import pytest

from axiom_encode.harness import proof_validator as pv
from axiom_encode.harness.us_regulation_item_scope import (
    cites_the_regulation_item_that_opens,
)

SECTION = "us/regulation/7/9999/9"
CITE = "7 CFR 9999.9"
CLAUSE = "\n\n".join(
    [
        "(i) The agency counts the income, but not of a person:",
        *(f"({letter}) of group {letter};" for letter in "ABCDEF"),
    ]
)
PARAGRAPH = "\n\n".join(
    [
        "(c) Income that does not count.",
        "(1) A gain in kind:",
        "(i) a house;",
        "(ii) a car that is:",
        "(A) old;",
        "(B) leased;",
        "(C) lent; or",
        "(D) shared.",
        "(2) A payment. (i) Rent;",
        "(ii) a fee.",
    ]
)


def issues(quote, source, *, text=PARAGRAPH, unit=f"{SECTION}/c"):
    return pv._proof_excerpt_subsection_scope_issues(
        source_text=text,
        evidence_text=quote,
        rule_source=source,
        corpus_citation_path=unit,
        label="rule `r` proof atom 0",
        field="excerpt",
    )


@pytest.mark.parametrize("quoted", "ABCDEF")
@pytest.mark.parametrize("cited", "ABCDEF")
@pytest.mark.parametrize("base", [f"{CITE}(c)(3)(i)", f"{SECTION}/c/3(i)"])
def test_each_letter_under_a_clause_reads_alike(quoted, cited, base):
    found = issues(
        f"({quoted}) of group {quoted};",
        f"{base}({cited})",
        text=CLAUSE,
        unit=f"{SECTION}/c/3/i",
    )
    assert bool(found) == (quoted != cited)


@pytest.mark.parametrize("quoted", ["i", "ii", "iii", "iv", "v"])
@pytest.mark.parametrize("cited", ["i", "ii", "iii", "iv", "v"])
def test_each_clause_under_a_paragraph_reads_alike(quoted, cited):
    labels = ["i", "ii", "iii", "iv", "v"]
    text = "\n\n".join(["(1) These:", *(f"({n}) kind {n};" for n in labels)])
    found = issues(
        f"({quoted}) kind {quoted};",
        f"{CITE}(c)(1)({cited})",
        text=text,
        unit=f"{SECTION}/c/1",
    )
    assert bool(found) == (quoted != cited)


@pytest.mark.parametrize(
    ("quote", "tail"),
    [
        ("(C) lent; or", "(c)(1)(ii)(C)"),
        ("(D) shared.", "(c)(1)(ii)(D)"),
        ("(D) shared.", "(c)(1)(ii)"),
        ("(D) shared.", "(c)(1)"),
        ("(D) shared.", "(c)"),
        ("(D) shared.", "(c)(1)(ii)(A)-(D)"),
        ("(D) shared.", "(c)(1)(ii), including (A)–(D)"),
        ("(D) shared.", "(c)(1)(ii)(D), first sentence"),
        ("(D) shared.", "(c)(2); 7 CFR 9999.9(c)(1)(ii)(D)"),
        ("(i) a house;", "(c)(1)(i)"),
        ("(ii) a fee.", "(c)(2)(ii)"),
        ("(i) Rent;", "(c)(2)(i)"),
        ("(ii) a car that is: (A) old; (B) leased;", "(c)(1)(ii)"),
    ],
)
def test_a_cited_item_and_a_cited_level_above_it_are_in_scope(quote, tail):
    assert issues(quote, CITE + tail) == []


@pytest.mark.parametrize(
    ("quote", "tail"),
    [
        # Another item, or the same label at another place.
        ("(D) shared.", "(c)(1)(ii)(C)"),
        ("(D) shared.", "(c)(1)(i)(D)"),
        ("(ii) a fee.", "(c)(1)(ii)"),
        ("(ii) a car that is:", "(c)(2)(ii)"),
        ("(D) shared.", "(c)(1)(ii)(A)-(C)"),
        # The quote goes on into an item that the source doesn't cite.
        ("(C) lent; or\n\n(D) shared.", "(c)(1)(ii)(C)"),
        # Another section, a remark on other law, a small letter.
        ("(D) shared.", "(d)(1)(ii)(D)"),
        ("(D) shared.", "(c)(1)(ii)(d)"),
    ],
)
def test_a_wrong_citation_stays_refused(quote, tail):
    assert issues(quote, CITE + tail)


@pytest.mark.parametrize(
    ("source", "in_scope"),
    [
        (f"{CITE}(c)(1), (c)(1)(i)", False),
        (f"{CITE}(c)(1), (c)(1)(ii)", True),
        (f"{CITE}(c)(1)", True),
        (f"{CITE}(c)(1), (c)(2)(i)", True),
        (f"{CITE}(c)(1)(ii), (c)(1)(ii)(A)", True),
        (f"{CITE}(c)(1)(ii)(A)", False),
        (f"{CITE}(c)(1)(ii), subject to 9999.9(d)", False),
        ("8 CFR 9999.9(c)(1)(ii)", False),
        ("", False),
    ],
)
def test_a_level_above_with_a_label_under_it_stands_for_that_label(source, in_scope):
    assert (
        cites_the_regulation_item_that_opens(
            source_text=PARAGRAPH,
            evidence_text="(ii) a car that is:",
            rule_source=source,
            corpus_citation_path=f"{SECTION}/c",
        )
        is in_scope
    )


def test_words_that_stand_twice_are_in_scope_at_the_cited_place():
    text = "\n\n".join(
        [
            "(1) First time:",
            "(i) the day of the visit;",
            "(ii) one month.",
            "(2) Second time:",
            "(i) the day of the visit;",
            "(ii) six months.",
        ]
    )
    values = {"text": text, "unit": f"{SECTION}/f"}
    quote = "(i) the day of the visit;"
    assert issues(quote, f"{CITE}(f)(2)(i)", **values) == []
    assert issues(quote, f"{CITE}(f)(1)", **values) == []
    assert issues(quote, f"{CITE}(f)(2)(ii)", **values)
