"""An excerpt "(C) ..." of a U.S. Code paragraph unit, when the rule cites (C).

All source text here is synthetic.
"""

import pytest

from axiom_encode.harness import proof_validator as pv

UNIT = "us/statute/20/9999/o/3"
TEXT = (
    "Paragraph (2) shall not apply to an individual if the individual is—\n\n"
    "(A) under 18 years of age;\n\n"
    "(B) certified as unfit for work;\n\n"
    "(C) a parent of a child under 14 years of age;\n\n"
    "(D) otherwise exempt under subsection (d)(2); or\n\n"
    "(E) a student."
)
ITEM = {line[1]: line.strip() for line in TEXT.split("\n\n") if line.startswith("(")}


def refusals(letter, source, *, text=TEXT, unit=UNIT, excerpt=None):
    return pv._proof_excerpt_subsection_scope_issues(
        source_text=text,
        evidence_text=excerpt or ITEM[letter],
        rule_source=source,
        label="rule `r` proof atom 0",
        field="excerpt",
        corpus_citation_path=unit,
    )


@pytest.mark.parametrize("letter", "ABCDE")
@pytest.mark.parametrize(
    "form", ["20 U.S.C. 9999(o)(3)({})", "20 USC 9999(o)(3)({})", UNIT + "/{}"]
)
def test_the_cited_item_is_in_scope(letter, form):
    assert refusals(letter, form.format(letter)) == []


def test_a_list_of_items_covers_each_of_them():
    source = "20 USC 9999(o)(3)(C), (D)"
    assert refusals("C", source) == [] and refusals("D", source) == []


def test_a_section_without_subsections_has_the_same_levels():
    assert refusals("C", "38 USC 101(4)(C)", unit="us/statute/38/101/4") == []


# Known bad: each of these stays refused.
@pytest.mark.parametrize(
    ("letter", "source"),
    [
        ("C", "20 U.S.C. 9999(o)(3)(D)"),
        ("D", "20 U.S.C. 9999(o)(3)(C)"),
        # Another paragraph, another section and a deeper item.
        ("C", "20 U.S.C. 9999(o)(4)(C)"),
        ("C", "20 U.S.C. 9998(o)(3)(C)"),
        ("C", "20 U.S.C. 9999(o)(3)(C)(i)"),
        # The label in a remark or in another law proves nothing.
        ("C", "20 U.S.C. 9999(o)(3)(D), see (C) of the Act"),
    ],
)
def test_another_citation_stays_refused(letter, source):
    assert len(refusals(letter, source)) == 1


CITED = "20 U.S.C. 9999(o)(3)(C)"


def test_an_excerpt_that_runs_into_the_next_item_stays_refused():
    both = f"{ITEM['C']}\n\n{ITEM['D']}"
    assert len(refusals("C", CITED, excerpt=both)) == 1


@pytest.mark.parametrize(
    "text",
    [
        # A gap in the list, two lists, another indent, and a text that isn't there once.
        TEXT.replace("(B) certified as unfit for work;\n\n", ""),
        TEXT + "\n\n(A) a second list;\n\n(B) goes on.",
        TEXT.replace("(D) otherwise", "  (D) otherwise"),
        TEXT + f"\n\nIt says: {ITEM['C']}",
    ],
)
def test_a_list_that_is_not_plain_stays_refused(text):
    assert len(refusals("C", CITED, text=text)) == 1


@pytest.mark.parametrize(
    "unit",
    [
        # In these units the list below is no list of subparagraphs.
        "us/statute/20/9999/o/3/A/i",
        "us/statute/20/9999/o",
        "us/regulation/7/273/o/3",
        "",
    ],
)
def test_another_unit_stays_refused(unit):
    assert len(refusals("C", CITED, unit=unit)) == 1


def lettered(count, *, before_last=""):
    lines = [f"({chr(65 + n)}) item number {n} of the list;" for n in range(count)]
    return "\n\n".join(["It is one of these:", *lines[:-1], before_last + lines[-1]])


@pytest.mark.parametrize("letter", "CDILMVX")
def test_each_letter_that_is_a_numeral_too_is_a_subparagraph_in_a_plain_list(letter):
    text = lettered(24)
    line = next(part for part in text.split("\n\n") if part.startswith(f"({letter})"))
    cited = f"20 U.S.C. 9999(o)(3)({letter})"
    assert refusals(letter, cited, text=text, excerpt=line) == []
    # Known bad: the rule cites another item whose letter is a numeral too.
    for other in set("CDILMVX") - {letter}:
        cited = f"20 U.S.C. 9999(o)(3)({other})"
        assert len(refusals(letter, cited, text=text, excerpt=line)) == 1


@pytest.mark.parametrize("letter", "IVX")
def test_a_subclause_in_the_place_of_the_next_letter_stays_refused(letter):
    # Known bad: (I) under clause (i) of (H) looks like the item after (H).
    text = lettered(
        ord(letter) - 64, before_last="(i) a clause of the item before:\n\n"
    )
    line = text.split("\n\n")[-1]
    cited = f"20 U.S.C. 9999(o)(3)({letter})"
    assert len(refusals(letter, cited, text=text, excerpt=line)) == 1


ROMAN = (
    "(A) the first item, which has these clauses:\n\n"
    "(i) clause one;\n\n(ii) clause two, with subclauses:\n\n"
    "(I) subclause one;\n\n(II) subclause two;\n\n(iii) clause three;\n\n"
    "(iv) clause four;\n\n(v) clause five;\n\n"
    "(B) the second item."
)


@pytest.mark.parametrize(
    ("label", "source"),
    [
        ("i", "20 U.S.C. 9999(o)(3)(A)(ii)"),
        ("v", "20 U.S.C. 9999(o)(3)(A)(i)"),
        ("v", "20 U.S.C. 9999(o)(3)(B)"),
        ("I", "20 U.S.C. 9999(o)(3)(I)"),
        ("I", "20 U.S.C. 9999(o)(3)(C)"),
    ],
)
def test_a_roman_item_quoted_for_another_item_stays_refused(label, source):
    line = next(p for p in ROMAN.split("\n\n") if p.startswith(f"({label})"))
    assert len(refusals(label, source, text=ROMAN, excerpt=line)) == 1


@pytest.mark.parametrize("label", "CDILMVX")
def test_a_numeral_at_the_level_of_the_subclauses_stays_refused(label):
    # Known bad: in a clause unit these labels are numerals, and the source names
    # another one.
    text = "\n\n".join(
        f"({n}) subclause {n};" for n in ("I", "V", "X", "L", "C", "D", "M")
    )
    line = f"({label}) subclause {label};"
    unit = "us/statute/20/9999/o/3/A/i"
    source = "20 U.S.C. 9999(o)(3)(A)(i)(II)"
    assert len(refusals(label, source, text=text, unit=unit, excerpt=line)) == 1
