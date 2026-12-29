"""The item that an excerpt of a U.S. Code unit opens must be one that the rule cites.

All source text here is synthetic.
"""

import pytest

from axiom_encode.harness import proof_validator as pv
from axiom_encode.harness.us_code_item_scope import item_that_the_source_leaves_out

PARAGRAPH = ("us/statute/20/9999/o/3", "20 U.S.C. 9999(o)(3)")
SUBPARAGRAPH = ("us/statute/20/9999/o/3/A", "20 U.S.C. 9999(o)(3)(A)")
NO_SUBSECTION = ("us/statute/38/101/4", "38 USC 101(4)")
CLAUSES = ["i", "ii", "iii", "iv", "v"]


def printed(labels, opening="It is one of these:"):
    lines = [f"({label}) item {label} of the list;" for label in labels]
    return "\n\n".join([opening, *lines])


def excerpt(label):
    return f"({label}) item {label} of the list;"


def left_out(label, source, *, text, unit, quote=None):
    values = {
        "source_text": text,
        "evidence_text": quote or excerpt(label),
        "rule_source": source,
        "corpus_citation_path": unit,
    }
    item = item_that_the_source_leaves_out(**values)
    issues = pv._proof_excerpt_subsection_scope_issues(
        **values, label="rule `r` proof atom 0", field="excerpt"
    )
    # The proof check gives one finding for each item that is left out.
    assert item is None or (
        len(issues) == 1 and f"excerpt begins at `({item})`" in str(issues[0])
    )
    return item


@pytest.mark.parametrize(
    ("unit", "labels"),
    [(PARAGRAPH, "ABCDEF"), (NO_SUBSECTION, "ABCD"), (SUBPARAGRAPH, CLAUSES)],
)
def test_the_quoted_item_must_be_a_cited_one(unit, labels):
    address, base = unit
    text = printed(labels)
    for quoted in labels:
        for cited in labels:
            for source in (f"{base}({cited})", f"{address}/{cited}"):
                found = left_out(quoted, source, text=text, unit=address)
                assert found == (None if quoted == cited else quoted)


@pytest.mark.parametrize("tail", ["", "(B)", "(B)(i)", "(A), (B)", "(A)-(C)"])
def test_the_unit_a_deeper_level_and_a_list_cover_the_item(tail):
    address, base = PARAGRAPH
    assert left_out("B", base + tail, text=printed("ABCD"), unit=address) is None


@pytest.mark.parametrize("tail", ["(A), (C)", "(C)-(D)", "(A)(ii)"])
def test_lists_and_ranges_without_the_item_leave_it_out(tail):
    address, base = PARAGRAPH
    assert left_out("B", base + tail, text=printed("ABCD"), unit=address) == "B"


@pytest.mark.parametrize(
    "source",
    [
        "20 U.S.C. 9999(o)(3)(C), applicable amount",
        "20 U.S.C. 9998(o)(3)(C)",
        "20 U.S.C. 9999(o)(3)(C); 7 CFR 273.9(a)",
        "the Act",
    ],
)
def test_a_source_that_is_no_plain_citation_of_the_unit_says_nothing(source):
    address, _ = PARAGRAPH
    assert left_out("B", source, text=printed("ABCD"), unit=address) is None


@pytest.mark.parametrize(
    "text",
    [
        printed("ACD") + "\n\n(B) item B of the list;",
        printed("BCD"),
        printed("ABC") + "\n\n" + printed("AB").replace("item", "new item"),
        printed("ABCD").replace("(C)", "  (C)"),
        printed("ABCD", "(1) one;\n\n(2) two:"),
        printed("ABCD", "(3)(A) one; and"),
        printed("ABCD", "It reads: “It is one of these:"),
        printed("ABCD", 'It reads: "It is one of these:'),
        printed("ABCD", "It reads: ‘It is one of the State’s:"),
        printed("ABCD", "It reads: 'It is one of the State's:"),
        printed("ABCD") + "\n\nIt says: (B) item B of the list;",
        "(B) item B of the list;",
    ],
)
def test_a_list_that_is_not_plain_says_nothing(text):
    address, base = PARAGRAPH
    assert left_out("B", f"{base}(C)", text=text, unit=address) is None


def test_one_item_is_no_list():
    address, base = PARAGRAPH
    assert left_out("A", f"{base}(C)", text=printed("A"), unit=address) is None
    assert left_out("A", f"{base}(C)", text=printed("AB"), unit=address) == "A"


@pytest.mark.parametrize(
    "opening",
    [
        "It is one of the State's or States' items:",
        "“It” is one of these:",
        '"It" (or "one") is one of—"these":',
        "“It is “one” of” these:",
    ],
)
def test_an_apostrophe_and_a_closed_quotation_are_no_open_quotation(opening):
    address, base = PARAGRAPH
    text = printed("ABCD", opening)
    assert left_out("B", f"{base}(C)", text=text, unit=address) == "B"


@pytest.mark.parametrize("quote", [" ", "\n"])
def test_an_empty_quote_says_nothing(quote):
    address, base = PARAGRAPH
    source = f"{base}(C)"
    assert (
        left_out("B", source, text=printed("ABCD"), unit=address, quote=quote) is None
    )


@pytest.mark.parametrize(
    "end", [".", ";", ",", "; and", ", or", " (a part).", " [x.]."]
)
def test_the_item_before_a_letter_that_is_a_numeral_too_ends_plainly(end):
    address, base = PARAGRAPH
    text = printed("ABCDEFGHI").replace(
        "item H of the list;", f"item H of the list{end}"
    )
    assert left_out("I", f"{base}(H)", text=text, unit=address) == "I"


def test_the_own_number_of_the_unit_may_stand_before_the_list():
    address, base = PARAGRAPH
    text = printed("ABCD", "(3) It is one of these:")
    assert left_out("B", f"{base}(C)", text=text, unit=address) == "B"


def test_a_quote_that_opens_inside_an_item_says_nothing():
    address, base = PARAGRAPH
    text = printed("ABCD").replace("item A of", "the sum of (B) other amounts and")
    quote = "(B) other amounts and the list;"
    source = f"{base}(A)"
    assert left_out("B", source, text=text, unit=address, quote=quote) is None


@pytest.mark.parametrize("letter", "IVX")
@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("in a case where (i) the State agrees:", ""),
        ("in a case where (i) the State agrees;", ""),
        ("either:", "(II) another;"),
        ("either:", "or (II) another."),
        ("either (I) or (II);", ""),
        ("either:", ""),
        ("in this case—", ""),
        ("the parts and", ""),
    ],
)
def test_a_subclause_is_not_the_next_letter(letter, before, after):
    # The quote is subclause (I) of the item before, which the source cites.
    address, base = PARAGRAPH
    letters = [chr(65 + n) for n in range(ord(letter) - 64)]
    lines = printed(letters).split("\n\n")
    lines[-2] = f"({letters[-2]}) {before}"
    text = "\n\n".join([*lines, after])
    source = f"{base}({letters[-2]})"
    assert left_out(letter, source, text=text, unit=address) is None
    # In a plain list the same quote is the item.
    assert left_out(letter, source, text=printed(letters), unit=address) == letter


@pytest.mark.parametrize(
    "address",
    ["us/statute/20/9999/o/3/A/i", "us/statute/20/9999/o", "us-md/statute/gtg/10/3"],
)
def test_other_levels_and_other_documents_say_nothing(address):
    values = {"source_text": printed("ABCD"), "evidence_text": excerpt("B")}
    source = f"{address}/C"
    assert (
        item_that_the_source_leaves_out(
            **values, rule_source=source, corpus_citation_path=address
        )
        is None
    )


@pytest.mark.parametrize("letter", "IVX")
def test_two_subclauses_on_one_line_are_no_letters(letter):
    address, base = PARAGRAPH
    letters = [chr(65 + n) for n in range(ord(letter) - 65)]
    line = f"({letter}) sub one; or ({letter}I) sub two."
    text = f"{printed(letters)}\n\n{line}"
    source = f"{base}({letters[-1]})"
    for quote in (line, f"({letter}) sub one;"):
        assert left_out(letter, source, text=text, unit=address, quote=quote) is None


@pytest.mark.parametrize("gap", [" ", "\nand ", "\n\nand "])
def test_a_quote_that_holds_the_next_label_too_says_nothing(gap):
    # The quote holds item (C) and item (D), and the source cites (D).
    address, base = PARAGRAPH
    last = f"(C) a parent;{gap}(D) a student."
    text = f"{printed('AB')}\n\n{last}"
    source = f"{base}(D)"
    assert left_out("C", source, text=text, unit=address, quote=last) is None
    # Without the next label the item is plain.
    alone = "(C) a parent."
    text = f"{printed('AB')}\n\n{alone}"
    assert left_out("C", source, text=text, unit=address, quote=alone) == "C"


@pytest.mark.parametrize("mark", ["\r", "\r\n", "\v", "\f", "\x85", "\u2028", "\u2029"])
def test_each_line_break_character_ends_a_line(mark):
    address, base = PARAGRAPH
    plain = printed("ABCD").replace("\n", mark)
    assert left_out("B", f"{base}(C)", text=plain, unit=address) == "B"
    # A label of an inner list, after such a break, before the lettered list.
    text = printed("ABCD", f"It has these parts:{mark}(1) one:")
    assert left_out("B", f"{base}(C)", text=text, unit=address) is None


OPEN_QUOTATIONS = [
    "“One is",
    '"One is',
    "‘One is",
    "'One is",
    "'\n",
    "``One is",
    "„One is",
    "«One is",
    # Each paragraph of the quotation has its own opening mark.
    "“One is:\n\n“Also",
    '"One is:\n\n"Also',
    # A quotation in the quotation is closed, and a closing mark stands alone before.
    "“One “card” is",
    '(a "card" too) "One is',
    "a card” or “one is",
    'a card" or "one is',
]


@pytest.mark.parametrize("quoted", OPEN_QUOTATIONS)
def test_an_item_inside_quoted_law_is_no_item_of_the_unit(quoted):
    # Item (D) of the unit ends with an open quotation, and "(E)" is quoted.
    address, base = PARAGRAPH
    text = printed("ABCDE").replace("item D of the list;", f"as if it read: {quoted}")
    assert left_out("E", f"{base}(D)", text=text, unit=address) is None
    # The items before the quotation are plain.
    assert left_out("B", f"{base}(D)", text=text, unit=address) == "B"


def test_a_quote_of_a_part_of_a_line_that_holds_the_next_label_says_nothing():
    address, base = PARAGRAPH
    text = f"{printed('AB')}\n\n(C) a parent; and (D) a student."
    source = f"{base}(D)"
    quote = "(C) a parent;"
    assert left_out("C", source, text=text, unit=address, quote=quote) is None
