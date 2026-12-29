"""An excerpt "(C) ..." of a U.S. Code paragraph unit, when the rule cites (C).

All source text here is synthetic.
"""

import pytest

from axiom_encode.harness import proof_validator as pv
from axiom_encode.harness.us_code_item_scope import cites_the_capital_letter_that_opens

UNIT = "us/statute/20/9999/o/3"
TEXT = (
    "A visitor pays no entrance fee on a day when the visitor—\n\n"
    "(A) arrives before 9 o'clock;\n\n"
    "(B) holds a blue card;\n\n"
    "(C) brings a guest who holds a green card;\n\n"
    "(D) pays a fee under subsection (q)(8); or\n\n"
    "(E) works at the museum."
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
        TEXT.replace("(B) holds a blue card;\n\n", ""),
        TEXT + "\n\n(A) a second list;\n\n(B) goes on.",
        TEXT.replace("(D) pays", "  (D) pays"),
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


@pytest.mark.parametrize("letter", "IVX")
@pytest.mark.parametrize(
    ("before", "after"),
    [
        # A clause inside the line of the item before, and a longer numeral after it.
        ("in a case where (i) the State elects this option:", ""),
        ("in a case where (i) the State elects this option;", ""),
        ("either:", "(II) subclause two."),
        ("either:", "or (II) subclause two."),
        ("either (I) or (II);", ""),
        ("either:", ""),
    ],
)
def test_a_subclause_after_an_inline_clause_or_before_a_longer_numeral(
    letter, before, after
):
    # Known bad: the quote is a subclause of the item before.
    items = lettered(ord(letter) - 64).split("\n\n")
    items[-2] = f"{items[-2][:4]}{before}"
    text = "\n\n".join([*items, after])
    cited = f"20 U.S.C. 9999(o)(3)({letter})"
    assert len(refusals(letter, cited, text=text, excerpt=items[-1])) == 1


@pytest.mark.parametrize("letter", "IVX")
def test_two_subclauses_on_one_line_stay_refused(letter):
    # Known bad: the line after "(H) either:" holds subclauses (I) and (II) of (H).
    items = lettered(ord(letter) - 65)
    line = f"({letter}) sub one; or ({letter}I) sub two."
    text = f"{items}\n\n{line}"
    cited = f"20 U.S.C. 9999(o)(3)({letter})"
    for quote in (line, f"({letter}) sub one;"):
        assert len(refusals(letter, cited, text=text, excerpt=quote)) == 1


@pytest.mark.parametrize("quote", ["(C) a guest; and (D) a member.", "(C) a guest;"])
def test_a_line_that_holds_the_next_item_too_stays_refused(quote):
    # Known bad: the last line of the list holds item (C) and item (D).
    text = f"{lettered(2)}\n\n(C) a guest; and (D) a member."
    assert len(refusals("C", CITED, text=text, excerpt=quote)) == 1


@pytest.mark.parametrize("mark", ["\r", "\r\n", "\v", "\f", "\x85", "\u2028", "\u2029"])
def test_each_line_break_character_ends_the_line_of_an_item(mark):
    both = f"{ITEM['C']}{mark}{ITEM['D']}"
    text = TEXT.replace("\n\n", mark)
    assert refusals("C", CITED, text=text) == []
    assert len(refusals("C", CITED, text=text, excerpt=both)) == 1
    quote = f"{ITEM['C']}{mark}A State may waive this paragraph."
    text = lettered(2) + "\n\n" + quote
    assert len(refusals("C", CITED, text=text, excerpt=quote)) == 1


C_LINE = "(C) item number 2 of the list;"


@pytest.mark.parametrize(
    "tail",
    [
        "(D)(i) item D, clause one; or",
        "(4) Another paragraph.",
        "A State may waive this paragraph.",
    ],
)
def test_an_excerpt_that_leaves_the_line_of_the_item_stays_refused(tail):
    text = f"{lettered(3)}\n\n{tail}"
    assert refusals("C", CITED, text=text, excerpt=C_LINE) == []
    assert len(refusals("C", CITED, text=text, excerpt=f"{C_LINE}\n\n{tail}")) == 1


@pytest.mark.parametrize(
    "opening",
    [
        "(1) one;\n\n(2) two:",
        "(i) clause one:",
        "(3)(A) one; and",
        "The section is applied as if it read: “It is one of these:",
        'The section is applied as if it read: "It is one of these:',
        "The section is applied as if it read: ‘It is one of the State’s:",
        "The section is applied as if it read: 'It is one of the State's:",
    ],
)
def test_a_list_of_another_provision_stays_refused(opening):
    text = lettered(5).replace("It is one of these:", opening)
    assert len(refusals("C", CITED, text=text, excerpt=C_LINE)) == 1
    own = lettered(5).replace("It is one of these:", "(3) It is one of these:")
    assert refusals("C", CITED, text=own, excerpt=C_LINE) == []


@pytest.mark.parametrize(
    "quoted",
    [
        "“One is",
        '"One is',
        "‘One is",
        "'One is",
        "“One is:\n\n“Also",
        '"One is:\n\n"Also',
        "a card” or “one is",
    ],
)
def test_an_item_inside_quoted_law_stays_refused(quoted):
    # Known bad: item (B) ends with an open quotation, and "(C)" is quoted.
    text = lettered(2).replace("item number 1 of the list;", f"as if it read: {quoted}")
    text = f"{text}\n\n{C_LINE}"
    assert len(refusals("C", CITED, text=text, excerpt=C_LINE)) == 1


def test_a_label_inside_a_line_is_no_item_of_the_list():
    line = "(C) the lesser of the two."
    text = lettered(5).replace("It is one of these:", f"The amount is {line}")
    assert len(refusals("C", CITED, text=text, excerpt=line)) == 1


@pytest.mark.parametrize(
    "source",
    ["20 U.S.C. 9999(o)(3)(c)", "20 U.S.C. 9999(o)(3)(C), applicable amount"],
)
def test_a_small_letter_and_a_citation_with_a_remark_stay_refused(source):
    assert len(refusals("C", source)) == 1


def test_the_reading_as_a_letter_is_for_paragraph_units_only():
    clauses = "It is:\n\n(i) one;\n\n(ii) two."
    for unit, text, quote, cited, answer in [
        ("us/statute/20/9999/o/3/A", clauses, "(ii) two.", "(A)(ii)", False),
        (UNIT, TEXT, ITEM["C"], "(C)", True),
    ]:
        assert (
            cites_the_capital_letter_that_opens(
                source_text=text,
                evidence_text=quote,
                rule_source=f"20 U.S.C. 9999(o)(3){cited}",
                corpus_citation_path=unit,
            )
            is answer
        )
