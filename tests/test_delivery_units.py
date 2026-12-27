"""The shared encode-unit definition: largest row inside the size limits."""

from __future__ import annotations

from axiom_encode.delivery.scope import CorpusUnits
from axiom_encode.delivery.units import (
    ACT_PAGE,
    COVERED,
    NEEDS_SPLIT,
    SHORT_UNIT,
    SPLIT_PARENT,
    UNIT,
    UNPROVEN_PARENT,
    EncodeUnits,
    SizeLimits,
    encode_units,
    is_act_page,
    source_class,
)


def _corpus(chars: dict[str, int]) -> CorpusUnits:
    return CorpusUnits(tuple(sorted(chars)), chars, "test")


def test_source_class_is_the_second_path_segment():
    assert source_class("us/statute/7/2014") == "statute"
    assert source_class("us-co/regulation/10-ccr/1") == "regulation"
    assert source_class("us-va/manual/dss/snap/page-4") == "manual"
    assert source_class("us/guidance/usda/fns/memo") == "manual"
    assert source_class("us") == "manual"


def test_the_largest_row_inside_the_limits_is_the_unit_and_covers_its_children():
    part = "The " + _rule(40, "part")
    text = {
        "us/statute/7/2014/d": f"(1) Heading {part} " + _rule(60, "rest"),
        "us/statute/7/2014/d/1": part,  # a heading stands before its place
        "us/statute/7/2014/d/2": "The rate is 10 percent.",
    }
    found = encode_units(_texts(text), ["us/statute/7/2014/d"], text=text)
    assert found.states == {
        "us/statute/7/2014/d": UNIT,
        "us/statute/7/2014/d/1": COVERED,
        # short, and no text shows that the unit holds it: owed on its own
        "us/statute/7/2014/d/2": SHORT_UNIT,
    }
    assert found.counts() == {
        UNIT: 1,
        COVERED: 1,
        SPLIT_PARENT: 0,
        NEEDS_SPLIT: 0,
        SHORT_UNIT: 1,
        ACT_PAGE: 0,
        UNPROVEN_PARENT: 0,
        "short_covered": 0,
    }
    # with no text nothing shows that the unit holds a row under it
    blind = encode_units(_texts(text), ["us/statute/7/2014/d"])
    assert blind.owed == set(text)


def _rule(words: int, word: str) -> str:
    """A text of its own: ``words`` numbered words, so no two texts are equal."""
    return " ".join(f"{word}{n}" for n in range(words)) + "."


def test_a_long_row_gives_its_place_to_the_rows_under_it():
    a = "(a) " + _rule(100, "alpha")
    b1 = "(1) " + _rule(180, "beta")
    b2 = "(2) " + _rule(300, "gamma")  # long leaf
    c = "(c) " + _rule(8, "delta")  # short, parent is not a unit
    text = {
        "us/statute/7/2014": f"{a} (b) {b1} {b2} {c}",
        "us/statute/7/2014/a": a,
        "us/statute/7/2014/b": f"(b) {b1} {b2}",
        "us/statute/7/2014/b/1": b1,
        "us/statute/7/2014/b/2": b2,
        "us/statute/7/2014/c": c,
    }
    corpus = _texts(text)
    # without text nothing shows where the text of a long row is: all are owed
    blind = encode_units(corpus, ["us/statute/7/2014"])
    assert blind.of(SPLIT_PARENT) == set()
    assert blind.needs_split == {
        "us/statute/7/2014",
        "us/statute/7/2014/b",
        "us/statute/7/2014/b/2",
    }
    found = encode_units(corpus, ["us/statute/7/2014"], text=text)
    assert found.units == {"us/statute/7/2014/a", "us/statute/7/2014/b/1"}
    assert found.of(SPLIT_PARENT) == {"us/statute/7/2014", "us/statute/7/2014/b"}
    assert found.needs_split == {"us/statute/7/2014/b/2"}
    assert found.short_units == {"us/statute/7/2014/c"}
    # the total of a program: units, long rows and short rows on their own
    assert found.owed == {
        "us/statute/7/2014/a",
        "us/statute/7/2014/b/1",
        "us/statute/7/2014/b/2",
        "us/statute/7/2014/c",
    }


def test_the_limit_follows_the_source_class_of_the_row():
    corpus = _corpus(
        {
            "us/statute/7/2014/e": 2800,
            "us-co/regulation/10-ccr/1": 1501,
            "us-va/manual/dss/snap/page-4": 2800,
            "us-va/manual/dss/snap/page-5": 3001,
        }
    )
    found = encode_units(corpus, list(corpus.paths))
    assert found.units == {"us-va/manual/dss/snap/page-4"}
    assert found.needs_split == {
        "us/statute/7/2014/e",
        "us-co/regulation/10-ccr/1",
        "us-va/manual/dss/snap/page-5",
    }


def test_the_floor_and_the_limit_are_inclusive():
    corpus = _corpus(
        {
            "us/statute/1/a": 149,
            "us/statute/1/b": 150,
            "us/statute/1/c": 1500,
            "us/statute/1/d": 1501,
        }
    )
    found = encode_units(corpus, ["us/statute/1"])
    assert found.units == {"us/statute/1/b", "us/statute/1/c"}
    assert found.short_units == {"us/statute/1/a"}
    assert found.needs_split == {"us/statute/1/d"}


def test_a_row_is_judged_once_when_cited_paths_overlap():
    rule = _rule(40, "rule")
    text = {"us/statute/7/2014/d": f"(1) {rule}", "us/statute/7/2014/d/1": rule}
    paths = ["us/statute/7/2014/d/1", "us/statute/7/2014/d"]
    found = encode_units(_texts(text), paths, text=text)
    assert found.units == {"us/statute/7/2014/d"}
    assert found.states["us/statute/7/2014/d/1"] == COVERED


def test_an_ancestor_outside_the_cited_paths_does_not_cover_a_row():
    corpus = _corpus({"us/statute/7/2014/d": 1200, "us/statute/7/2014/d/1": 500})
    found = encode_units(corpus, ["us/statute/7/2014/d/1"])
    assert found.states == {"us/statute/7/2014/d/1": UNIT}


def test_a_cited_path_with_no_row_counts_through_the_row_that_holds_it():
    corpus = _corpus({"us/statute/7/2014/d": 1200, "us/statute/7/2015": 7000})
    found = encode_units(
        corpus,
        ["us/statute/7/2014/d/1/A", "us/statute/7/2015/e/2", "us/statute/7/9999"],
    )
    assert found.states == {"us/statute/7/2014/d": UNIT}
    assert found.held == {"us/statute/7/2014/d/1/A": "us/statute/7/2014/d"}
    assert found.not_carried == {"us/statute/7/2015/e/2": "us/statute/7/2015"}
    assert found.missing == ["us/statute/7/9999"]


def test_a_path_in_a_long_holder_is_reported_when_the_holder_is_also_a_parent():
    rule = _rule(40, "rule")
    text = {
        "us/statute/7/2014": "x" * 9000,
        "us/statute/7/2014/d": f"(1) {rule}",
        "us/statute/7/2014/d/1": rule,
    }
    paths = ["us/statute/7/2014/z", "us/statute/7/2014/d"]
    found = encode_units(_texts(text), paths, text=text)
    assert found.states == {
        "us/statute/7/2014/d": UNIT,
        "us/statute/7/2014/d/1": COVERED,
    }
    assert found.not_carried == {"us/statute/7/2014/z": "us/statute/7/2014"}
    assert found.missing == []


def test_the_holder_is_never_above_the_document():
    corpus = _corpus({"us-va/manual": 400, "us-va/manual/dss": 900})
    found = encode_units(
        corpus, ["us-va/manual/dss/snap/page-999", "us-va/manual/other/page-1"]
    )
    assert found.held == {"us-va/manual/dss/snap/page-999": "us-va/manual/dss"}
    assert found.missing == ["us-va/manual/other/page-1"]
    assert found.units == {"us-va/manual/dss"}


def test_a_sized_holder_is_the_unit_and_covers_the_cited_rows_under_it():
    rule = _rule(40, "rule")
    text = {"us/statute/1/s": f"(1) {rule}", "us/statute/1/s/1": rule}
    paths = ["us/statute/1/s/1", "us/statute/1/s/9"]
    found = encode_units(_texts(text), paths, text=text)
    assert found.states == {"us/statute/1/s": UNIT, "us/statute/1/s/1": COVERED}


def test_a_long_row_stays_owed_when_the_rows_under_it_hold_little_of_its_text():
    """Known bad: a long row left the total because one small row was under it."""
    corpus = _corpus(
        {"us/statute/1/s": 4000, "us/statute/1/s/1": 90, "us/statute/1/s/2": 149}
    )
    found = encode_units(corpus, ["us/statute/1/s"])
    assert found.owed == set(corpus.paths)
    assert found.states == {
        "us/statute/1/s": NEEDS_SPLIT,
        "us/statute/1/s/1": SHORT_UNIT,
        "us/statute/1/s/2": SHORT_UNIT,
    }


def test_known_bad_a_long_row_with_text_of_its_own_stays_owed():
    """Known bad: a long row left the total by the sizes of the rows under it."""
    child = "(1) " + _rule(200, "definition")
    own = "The deduction is 20 percent of earned income. " * 40
    # the row under it is large, and holds none of the rule of the long row
    text = {"us/statute/1/s": own, "us/statute/1/s/1": child}
    found = encode_units(_texts(text), ["us/statute/1/s"], text=text)
    assert found.states["us/statute/1/s"] == NEEDS_SPLIT
    assert found.owed == {"us/statute/1/s", "us/statute/1/s/1"}

    # known bad: a one-line rate outside the rows under it left the total
    for rate in ("The rate is 20 percent.", "The rate is twenty percent."):
        text = {
            "us/statute/1/s": f"{child} {rate}",
            "us/statute/1/s/1": child,
        }
        found = encode_units(_texts(text), ["us/statute/1/s"], text=text)
        assert found.states["us/statute/1/s"] == NEEDS_SPLIT, rate
    # text that is not the full text of the long row shows nothing
    text = {"us/statute/1/s": child, "us/statute/1/s/1": child}
    corpus = _corpus({"us/statute/1/s": 9000, "us/statute/1/s/1": len(child)})
    found = encode_units(corpus, ["us/statute/1/s"], text=text)
    assert found.states["us/statute/1/s"] == NEEDS_SPLIT


def test_only_the_rows_directly_under_a_long_row_count_each_at_one_place():
    inner = "(A) " + _rule(120, "inner")
    middle = "(1) " + _rule(200, "middle") + " " + inner  # long, text of its own
    text = {
        "us/statute/1/s": inner + " " + middle,
        "us/statute/1/s/1": middle,
        "us/statute/1/s/1/A": inner,
    }
    found = encode_units(_texts(text), ["us/statute/1/s"], text=text)
    # the top row has the text of "inner" twice; the row under it holds one
    assert found.states == {
        "us/statute/1/s": NEEDS_SPLIT,
        "us/statute/1/s/1": NEEDS_SPLIT,
        "us/statute/1/s/1/A": UNIT,
    }
    # the same text twice in the long row, one row under it: one place is left
    same = "(1) " + _rule(200, "same")
    text = {"us/statute/1/t": same + " " + same, "us/statute/1/t/1": same}
    found = encode_units(_texts(text), ["us/statute/1/t"], text=text)
    assert found.states["us/statute/1/t"] == NEEDS_SPLIT
    # a short text that is also inside a longer one: the longer one goes first
    small = _rule(30, "small")
    large = "(2) " + _rule(200, "large") + " " + small
    text = {
        "us/statute/1/u": large + " " + small,
        "us/statute/1/u/1": small,
        "us/statute/1/u/2": large,
    }
    found = encode_units(_texts(text), ["us/statute/1/u"], text=text)
    assert found.states["us/statute/1/u"] == SPLIT_PARENT
    # two rows that share a part of the text: the part counts one time
    one, both, two = _rule(100, "one"), _rule(100, "both"), _rule(100, "two")
    text = {
        "us/statute/1/v": f"{one} {both} {two}",
        "us/statute/1/v/1": f"{one} {both}",
        "us/statute/1/v/2": f"{both} {two}",
    }
    found = encode_units(_texts(text), ["us/statute/1/v"], text=text)
    assert found.states["us/statute/1/v"] == NEEDS_SPLIT


def test_a_short_row_and_a_sized_row_under_it_are_both_owed():
    corpus = _corpus({"us/statute/1/s": 80, "us/statute/1/s/1": 400})
    found = encode_units(corpus, ["us/statute/1/s"])
    assert found.states == {"us/statute/1/s": SHORT_UNIT, "us/statute/1/s/1": UNIT}


def test_known_bad_a_row_longer_than_the_unit_above_it_stays_owed():
    """Known bad: a unit covered a row with more text than the unit has."""
    text = {
        "us-pa/regulation/t/c": _rule(40, "unit"),
        "us-pa/regulation/t/c/1": _rule(40, "unit") + " " + _rule(300, "more"),
    }
    found = encode_units(_texts(text), ["us-pa/regulation/t/c"], text=text)
    assert found.states == {
        "us-pa/regulation/t/c": UNIT,
        "us-pa/regulation/t/c/1": NEEDS_SPLIT,
    }


def test_known_bad_a_title_page_does_not_cover_the_sections_under_it():
    """Known bad: a covered row shared little text with its unit, or none."""
    one, two = _rule(40, "one"), _rule(40, "two")
    text = {
        "de/statute/code": _rule(40, "title") + " (1) The rate is 10 percent.",
        "de/statute/code/1": "(1) " + one + " (2) " + two,
        "de/statute/code/1/1": one,  # held by the section, now a unit
        "de/statute/code/1/3": "The rate is 12 percent.",
        "de/statute/code/2": _rule(300, "long"),
        "de/statute/code/3": "Section 5 is repealed. " * 8,
    }
    found = encode_units(_texts(text), ["de/statute/code"], text=text)
    assert found.states == {
        "de/statute/code": UNIT,
        "de/statute/code/1": UNIT,
        "de/statute/code/1/1": COVERED,
        "de/statute/code/1/3": SHORT_UNIT,
        "de/statute/code/2": NEEDS_SPLIT,
        "de/statute/code/3": ACT_PAGE,
    }


def test_known_bad_a_row_is_not_covered_by_text_that_is_cut_or_used():
    row = "The deduction for " + " ".join(f"item{n}" for n in range(30)) + " is 10"
    rest = " " + _rule(30, "rest")
    owed = [
        row + "0 dollars." + rest,  # inside a number
        row + ".5 percent." + rest,
        row + " 500 dollars." + rest,
        row + " percent only if income is low." + rest,  # inside a clause
        row.replace("item7", "item8") + rest,  # one word differs
        row.replace(" ", "", 1) + rest,
    ]
    for unit in owed:
        text = {"us/statute/1/s": unit, "us/statute/1/s/1": row}
        found = encode_units(_texts(text), ["us/statute/1/s"], text=text)
        assert found.owed == set(text), unit
    held = [
        (rest + " (1) Heading " + row + " (2) Next." + rest, row),
        (rest + " (1) " + row, row),
        (rest + " (1) t" + row[1:], "t" + row[1:]),
        (row + ". Next." + rest, row + "."),
        ("(1) " + row + ", and (2) more" + rest, row + ", and"),
        ("(1) " + row + ", a person is eligible" + rest, row + ","),
        (row.replace(" ", "\n ") + ";" + rest, row + ";"),  # white space only
    ]
    for unit, child in held:
        text = {"us/statute/1/s": unit.strip(), "us/statute/1/s/1": child}
        found = encode_units(_texts(text), ["us/statute/1/s"], text=text)
        assert found.states["us/statute/1/s/1"] == COVERED, unit
    # one place covers one row: the same text under another paragraph stays owed
    text = {
        "us/statute/1/s": f"(1)(A) {row}. (2) " + rest,
        "us/statute/1/s/1/A": f"{row}.",
        "us/statute/1/s/2/A": f"{row}.",
    }
    found = encode_units(_texts(text), ["us/statute/1/s"], text=text)
    assert found.owed == {"us/statute/1/s", "us/statute/1/s/2/A"}
    # a part of the text of the unit or of the row shows nothing
    for path in ("us/statute/1/s", "us/statute/1/s/1/A"):
        chars = {key: len(body) for key, body in text.items()}
        cut = _corpus({**chars, path: chars[path] + 9})
        found = encode_units(cut, ["us/statute/1/s"], text=text)
        assert "us/statute/1/s/1/A" in found.owed, path


def test_known_bad_a_row_is_not_covered_from_inside_a_word_or_a_clause():
    """Known bad: a match that starts inside a word, a clause or a number."""
    row = " deduction for " + " ".join(f"item{n}" for n in range(30)) + " is $10."
    for before, start in [
        ("Any", "The"),  # "AnyThe deduction for"
        ("If income is low, ", "the"),
        ("For each of the 10 ", "500"),
    ]:
        for lead, state in ((before, UNIT), ("", COVERED)):
            text = {
                "us/statute/1/s": f"(1) {lead}{start}{row} " + _rule(30, "rest"),
                "us/statute/1/s/1": start + row,
            }
            found = encode_units(_texts(text), ["us/statute/1/s"], text=text)
            assert found.states["us/statute/1/s/1"] == state, lead + start


def test_known_bad_a_row_is_covered_only_in_its_own_paragraph():
    """Known bad: a unit covered a row at the place of another paragraph."""
    rule = (
        "The Secretary shall pay to the individual a monthly benefit equal to $943,"
        " reduced by the countable income of the individual for that month, and shall"
        " round the result to the next lower whole dollar."
    )
    small = "t" + rule[1:]
    agency = "State agency shall count " + _rule(30, "asset")
    amount = "$198 is the standard deduction for " + _rule(30, "month")
    summary = "Summary of the program. "
    owed = [
        # the unit has no paragraph (c)
        (f"(a) Blind individuals {rule} (b) Reports are due.", "c", rule),
        (f"(c) Reports are due. (a) Blind individuals {rule}", "c", rule),
        # a condition stands before a capital letter
        (f"{summary}Until December 31, 2026 {rule}", "2", rule),
        (f"{summary}In the case of a blind individual, {rule}", "2", rule),
        (f"{summary}Except in Guam, {rule}", "2", rule),
        (f"(1) No {agency}", "2", agency),
        # a condition that ends in a clause end stands before a small letter
        (f"{summary}If blind (as defined in section 5) {small}", "2", small),
        (f"{summary}If the individual is blind: {small}", "2", small),
        (f"{summary}If the individual is blind\u2014 {small}", "2", small),
        # a dollar sign
        (f"(1) For a household with an elderly member {amount}", "3", amount),
        # a reference names the mark of the row
        (f"(a) Under section 5(c) {rule}", "c", rule),
        (f"(a) Under section 5(b)(2) {rule}", "2", rule),
        (f"(a) Under subsection (c) {rule}", "c", rule),
        (f"(a) Under subsection (c) {rule}", "c", f"(c) {rule}"),
        (f"(a) Under paragraph (1) or (2) {rule}", "2", rule),
        (f"(a) Under paragraphs (1) and (2) {rule}", "2", rule),
        (f"(a) Under paragraphs (1) through (3) {rule}", "3", rule),
        (f"(a) Under paragraphs (1) to (3) {rule}", "3", rule),
        (f"(a) SUBSECTION (c) {rule}", "c", rule),
        # another paragraph opens after a reference in the heading
        (f"(2) Coordination with section 5(a) (b) Aged individuals {rule}", "2", rule),
        (f"(a) Under paragraphs (1), (2), {rule}", "2", rule),
    ]
    for unit, mark, row in owed:
        text = {"us/statute/1/s": unit, f"us/statute/1/s/{mark}": row}
        found = encode_units(_texts(text), ["us/statute/1/s"], text=text)
        assert found.owed == set(text), unit
    held = [
        # the words before the place are in the paragraph of the row
        (f"(a) Reports are due. (c) {rule}", "c", rule),
        (f"(a) Reports are due. (c) Blind individuals {rule}", "c", rule),
        (f"(a) Reports are due. (c) Until December 31, 2026 {rule}", "c", rule),
        (f"(1) Reports under section 5, and (2) {small}", "2", small),
        # a reference between the mark of the row and its text is no new place
        (f"(2) Reports. (3) Coordination with subsection (a)(12) {rule}", "3", rule),
        (f"(1) Reports. (2) Persons to whom paragraph (1) applies {rule}", "2", rule),
        (f"(1) Reports. (2) Limit under section 1211(b)(1) or (2) {rule}", "2", rule),
        (f"(1) Reports. (2) Limit under section 9(b)(2) {rule}", "2", rule),
        # the first place is the place of another row
        (f"(a) Blind individuals {rule} (c) {rule}", "c", rule),
        # the row starts with its mark, or its text starts the unit
        (f"{summary}(c) {rule}", "c", f"(c) {rule}"),
        (f"{rule} (a) Reports are due.", "block-1", rule),
    ]
    for unit, mark, row in held:
        text = {"us/statute/1/s": unit, f"us/statute/1/s/{mark}": row}
        found = encode_units(_texts(text), ["us/statute/1/s"], text=text)
        assert found.owed == {"us/statute/1/s"}, unit
    # a row that differs from the unit leaves its place to no other row
    text = {
        "us/statute/1/s": f"(a) Blind individuals {rule} (b) Reports are due.",
        "us/statute/1/s/a": rule.replace("$943", "$ 943"),
        "us/statute/1/s/c": rule,
    }
    found = encode_units(_texts(text), ["us/statute/1/s"], text=text)
    assert found.owed == set(text)


def test_curly_and_straight_quotation_marks_are_the_same_sign():
    """Known bad: rows that differ from their unit only in these were owed twice."""
    curly = (
        "The term \u201chousehold\u201d means the applicant\u2019s family, \u2018boarders\u2019"
        " included, and " + _rule(30, "member")
    )
    straight = curly
    for sign, plain in zip("\u201c\u201d\u2018\u2019", "\"\"''"):
        straight = straight.replace(sign, plain)
    assert straight.isascii() and not curly.isascii()
    short = "The \u201crate\u201d is 10 percent."
    for unit, row in ((curly, straight), (straight, curly)):
        text = {
            "us/statute/1/s": f'(1) {unit} (2) The "rate" is 10 percent.',
            "us/statute/1/s/1": row,
            "us/statute/1/s/2": short,
        }
        found = encode_units(_texts(text), ["us/statute/1/s"], text=text)
        assert found.owed == {"us/statute/1/s"}
        # a long row gives its place to the same rows
        long = _rule(200, "long")
        text = {
            "us/statute/1/t": f"(1) {unit} (2) {long}",
            "us/statute/1/t/1": row,
            "us/statute/1/t/2": long,
        }
        found = encode_units(_texts(text), ["us/statute/1/t"], text=text)
        assert found.states["us/statute/1/t"] == SPLIT_PARENT


def test_the_nearest_unit_that_holds_a_row_gives_it_a_place():
    """Known bad: a row took the one place that another row had in a higher unit."""
    rule = "The deduction for " + _rule(30, "item")
    text = {
        "us/statute/1/s": "Summary. " + _rule(30, "rest") + f" (2)(a) {rule}",
        "us/statute/1/s/1": f"(a) {rule} (b) " + _rule(30, "more"),
        "us/statute/1/s/1/a": rule,
        "us/statute/1/s/2/a": rule,
    }
    found = encode_units(_texts(text), ["us/statute/1/s"], text=text)
    assert found.states == {
        "us/statute/1/s": UNIT,
        "us/statute/1/s/1": UNIT,  # a unit can stand under a unit
        "us/statute/1/s/1/a": COVERED,
        "us/statute/1/s/2/a": COVERED,
    }
    # the same for short rows
    text = {
        "us/statute/1/t": _rule(30, "rest") + " (2)(a) The rate is 10 percent.",
        "us/statute/1/t/1": "(a) The rate is 10 percent. (b) " + _rule(30, "more"),
        "us/statute/1/t/1/a": "The rate is 10 percent.",
        "us/statute/1/t/2/a": "The rate is 10 percent.",
    }
    found = encode_units(_texts(text), ["us/statute/1/t"], text=text)
    assert found.short_covered == {
        "us/statute/1/t/1/a": "us/statute/1/t/1",
        "us/statute/1/t/2/a": "us/statute/1/t",
    }


def test_cited_paths_are_cleaned_of_spaces_and_end_slashes():
    corpus = _corpus({"us/statute/7/2014": 9000, "us/statute/7/2014/a": 800})
    found = encode_units(corpus, [" us/statute/7/2014/ ", "", "/", None])
    assert found.units == {"us/statute/7/2014/a"}
    assert found.missing == []


def test_a_sibling_path_with_the_same_prefix_is_not_under_the_cited_path():
    corpus = _corpus(
        {
            "us/statute/7/2014": 1600,
            "us/statute/7/2014-1": 400,  # sorts between the row and its children
            "us/statute/7/2014.5": 400,
            "us/statute/7/2014/a": 800,
            "us/statute/7/20145": 400,
        }
    )
    found = encode_units(corpus, ["us/statute/7/2014"])
    assert found.states == {
        "us/statute/7/2014": NEEDS_SPLIT,
        "us/statute/7/2014/a": UNIT,
    }


def test_other_limits_can_be_given():
    corpus = _corpus({"us/statute/7/2014/e": 2800, "us/statute/7/2014/f": 100})
    limits = SizeLimits(floor=50, statute=3000)
    found = encode_units(corpus, ["us/statute/7/2014"], limits)
    assert found.units == {"us/statute/7/2014/e", "us/statute/7/2014/f"}
    assert limits.limit_of("us-co/regulation/10-ccr/1") == 1500
    assert hash(limits) == hash(SizeLimits(floor=50, statute=3000))


def test_a_short_row_is_covered_only_when_the_unit_text_contains_its_text():
    text = {
        "us/statute/1/s": "(1) The rate is\n 10 percent. " + "x" * 300,
        "us/statute/1/s/1": "The rate is 10  percent.",
        "us/statute/1/s/2": "The rate is 12 percent.",  # not in the unit text
    }
    corpus = _texts(text)
    found = encode_units(corpus, ["us/statute/1/s"], text=text)
    assert found.states == {
        "us/statute/1/s": UNIT,
        "us/statute/1/s/1": COVERED,
        "us/statute/1/s/2": SHORT_UNIT,
    }
    # known bad: a part of the text of the short row was taken for all of it
    part = _corpus({**corpus.chars, "us/statute/1/s/1": 140})
    cut = encode_units(part, ["us/statute/1/s"], text=text)
    assert cut.states["us/statute/1/s/1"] == SHORT_UNIT
    assert found.short_covered == {"us/statute/1/s/1": "us/statute/1/s"}
    assert found.owed == {"us/statute/1/s", "us/statute/1/s/2"}
    assert found.counts()["short_covered"] == 1


def test_a_short_row_waits_until_the_long_rows_have_their_places():
    long = "(a) The rate is 10 percent. (b) " + _rule(40, "long")
    text = {
        "us/statute/1/s": f"Summary. (2) {long}",
        "us/statute/1/s/2": long,
        "us/statute/1/s/1/a": "The rate is 10 percent.",
    }
    found = encode_units(_texts(text), ["us/statute/1/s"], text=text)
    assert found.states["us/statute/1/s/2"] == COVERED
    assert found.states["us/statute/1/s/1/a"] == SHORT_UNIT


def test_known_bad_a_short_row_with_a_rule_never_leaves_the_total():
    """Known bad: a short row whose rule no unit holds fell out of the total."""
    rule = "The credit is $500."
    cases = {
        "no unit above it": ({"us/statute/1/s": 4000, "us/statute/1/s/1": 19}, {}),
        "no text given": ({"us/statute/1/s": 400, "us/statute/1/s/1": 19}, None),
        "unit text lacks it": (
            {"us/statute/1/s": 400, "us/statute/1/s/1": 19},
            {"us/statute/1/s": "y" * 400, "us/statute/1/s/1": rule},
        ),
        "unit text not given": (
            {"us/statute/1/s": 400, "us/statute/1/s/1": 19},
            {"us/statute/1/s/1": rule},
        ),
        "own text is blank": (
            {"us/statute/1/s": 400, "us/statute/1/s/1": 19},
            {"us/statute/1/s": "y" * 400, "us/statute/1/s/1": "  "},
        ),
    }
    for name, (chars, text) in cases.items():
        found = encode_units(_corpus(chars), ["us/statute/1/s"], text=text)
        assert "us/statute/1/s/1" in found.owed, name


def _texts(text: dict[str, str]) -> CorpusUnits:
    return _corpus({path: len(body) for path, body in text.items()})


def test_an_act_page_is_structural_amending_instructions_and_nothing_else():
    assert is_act_page("Section 5(a) of the Act is amended by striking paragraph (2).")
    assert is_act_page("Subsection (b) is hereby repealed.")
    assert is_act_page(
        "Paragraphs (3) and (4) are redesignated as paragraphs (2) and (3)."
    )
    # no amending instruction: the path or the document never decides
    assert not is_act_page("An Act to amend the Food and Nutrition Act.")
    assert not is_act_page("")
    rule = "A household is one or more persons who live together. " * 4
    text = {
        "us/statute/pl/1/a": "Section 5(a) is amended by striking paragraph (2).",
        "us/statute/pl/1/b": rule,
    }
    found = encode_units(_texts(text), ["us/statute/pl/1"], text=text)
    assert found.act_pages == {"us/statute/pl/1/a"}
    assert found.owed == {"us/statute/pl/1/b"}
    assert found.counts()[ACT_PAGE] == 1
    # with no text no row is an act page
    assert encode_units(_texts(text), ["us/statute/pl/1"]).act_pages == set()
    # text that is not the full text of the row shows nothing
    cut = _corpus({"us/statute/pl/1/a": 9000})
    assert encode_units(cut, ["us/statute/pl/1"], text=text).owed == {
        "us/statute/pl/1/a"
    }


def test_known_bad_an_amending_page_with_a_rule_stays_owed():
    """Known bad: a page that amends and also states a rule fell out of the total."""
    pages = [
        "Section 5 is amended by striking '130' and inserting '200'.",
        "Section 5 is amended to read: 'The deduction shall be 20 percent.'",
        "Section 5 is amended by inserting 'a household may deduct shelter costs'.",
        "Section 5 is amended by striking '$2,250' and inserting '$2,750'.",
        "Section 5 is amended by adding: the period is 30 days.",
        "Section 5 is repealed. A household is eligible if income is low.",
        # number words, numbers with no quotes, text with no modal word
        "Section 5 is amended by striking 'thirty' and inserting 'sixty'.",
        'Section 5 is amended by striking "one hundred and thirty" and inserting "two hundred".',
        "Section 5 is amended by striking 'one-third' and inserting 'one-half of the remainder'.",
        "Section 5 is amended by inserting 'not more than twice the poverty line'.",
        "Section 5 is amended by striking 130 and inserting 185.",
        "Section 5 is amended to read as follows: Family size 1: 1580; family size 2: 2137",
        'Section 5 is amended by adding "(H) an individual who is pregnant or is a veteran is exempt."',
        'Section 5 is amended by inserting "or is not a citizen of the United States".',
        "Section 5 is repealed. The tax is 20 cents on each pack.",
        "Section 5 is repealed. Income in excess of 1580 is counted.",
        # curly and GPO quotes
        "Section 5 is amended by inserting \u201cthe household\u2019s size times 30\u201d after \u201cincome\u201d.",
        "Section 5 is amended by inserting ``, 185'' after ``family''.",
        # a sunset date is a time limit
        "This part 47 is repealed, effective December 31, 2028.",
        # the words of an amendment in a normal rule, and in a footnote
        "A person whose name is stricken from the rolls is disqualified from assistance.",
        "A county that is redesignated as a high unemployment area is exempt from the work requirement.",
        "Payments under paragraphs 61 to 64 are disregarded. Note: section 8 is repealed by the Welfare Reform Act 2012.",
    ]
    for body in pages:
        assert not is_act_page(body), body
        text = {"us/statute/pl/2/a": body}
        found = encode_units(_texts(text), ["us/statute/pl/2"], text=text)
        assert found.owed == {"us/statute/pl/2/a"}, body


def test_an_act_page_covers_no_row_holds_no_text_and_carries_no_cited_path():
    text = {
        "us/statute/pl/3/a": "Section 5 is repealed. " * 8,  # at the size of a unit
        "us/statute/pl/3/a/1": "A household is one or more persons who live together. "
        * 4,
    }
    found = encode_units(_texts(text), ["us/statute/pl/3"], text=text)
    assert found.states == {
        "us/statute/pl/3/a": ACT_PAGE,
        "us/statute/pl/3/a/1": UNIT,
    }
    # an act page as the holder of a cited path with no row: no unit carries it
    alone = {"us/statute/pl/4/a": "Section 5 is repealed."}
    held = encode_units(_texts(alone), ["us/statute/pl/4/a/9"], text=alone)
    assert held.not_carried == {"us/statute/pl/4/a/9": "us/statute/pl/4/a"}
    assert held.held == {} and held.states == {}
    # known bad: a long row with a rule and only an act page under it left the total
    repeal = "Subsection (i) is repealed. " * 90
    long = {
        "us/statute/pl/5/a": "The deduction shall be 20 percent. " + repeal,
        "us/statute/pl/5/a/i": repeal.strip(),  # large: it would hold the row
    }
    found = encode_units(_texts(long), ["us/statute/pl/5"], text=long)
    assert found.states == {
        "us/statute/pl/5/a": NEEDS_SPLIT,
        "us/statute/pl/5/a/i": ACT_PAGE,
    }
    assert found.owed == {"us/statute/pl/5/a"}


def test_known_bad_a_short_row_is_not_covered_by_a_part_of_a_word_or_number():
    """Known bad: text with no white space matched inside other words and numbers."""
    filler = " and the rest of the section goes on for a long time" * 4
    cases = [
        ("The credit is $5000 for a joint return." + filler, "The credit is $500"),
        ("The limit is 1130 percent." + filler, "130 percent"),
        ("Household size 1 5 percent." + filler, "15 percent"),
        (
            "No individual under 18 is eligible." + filler,
            "individual under 18 is eligible.",
        ),
        ("The rate is 12.5 percent." + filler, "The rate is 12"),
        ("The rate is 2.5 percent." + filler, "5 percent."),
        ("(a) one or (b) two." + filler, "-"),
    ]
    for unit, row in cases:
        text = {"us/statute/1/s": unit, "us/statute/1/s/1": row}
        found = encode_units(_texts(text), ["us/statute/1/s"], text=text)
        assert found.states["us/statute/1/s/1"] == SHORT_UNIT, row
    # whole words are held; white space runs count as one space
    text = {
        "us/statute/1/s": "(1) The rate  is\n10 percent." + filler,
        "us/statute/1/s/1": "The rate is 10 percent.",
    }
    found = encode_units(_texts(text), ["us/statute/1/s"], text=text)
    assert found.short_covered == {"us/statute/1/s/1": "us/statute/1/s"}


def test_one_place_in_the_unit_text_covers_one_short_row():
    filler = " and the rest of the section goes on for a long time" * 4
    text = {
        "us/statute/1/s": "(1)(B) in any other case, $200,000." + filler,
        "us/statute/1/s/1/B": "in any other case, $200,000.",
        "us/statute/1/s/2/B": "in any other case, $200,000.",
    }
    found = encode_units(_texts(text), ["us/statute/1/s"], text=text)
    assert sorted(found.states.values()) == [COVERED, SHORT_UNIT, UNIT]
    assert len(found.short_covered) == 1


def test_known_bad_a_short_holder_of_a_cited_path_stays_in_the_total():
    """Known bad: a short row that holds a cited path with no row left the total."""
    corpus = _corpus({"us/statute/1/s": 19})
    found = encode_units(corpus, ["us/statute/1/s/1"])
    assert found.states == {"us/statute/1/s": SHORT_UNIT}
    assert (
        found.held == {"us/statute/1/s/1": "us/statute/1/s"} and found.not_carried == {}
    )
    # a cited row with no text is held by the row above it
    empty = _corpus({"us/statute/1/p": 400, "us/statute/1/p/1": 0})
    found = encode_units(empty, ["us/statute/1/p/1"])
    assert found.held == {"us/statute/1/p/1": "us/statute/1/p"} and found.units == {
        "us/statute/1/p"
    }


def test_known_bad_a_short_row_is_covered_only_as_a_whole_clause():
    """Known bad: a match that starts or ends inside a clause covered the row."""
    after = " And the rest of the section goes on for a long time" * 4
    before = "The start of the section goes on for a long time. " * 4
    owed = [
        # the mark of the row does not stand directly before the place
        ("Intro rule. The rate is 10 percent.", "The rate is 10 percent."),
        ("(1) (A) The rate is 10 percent.", "The rate is 10 percent."),
        # the match ends inside a clause
        ("A household is eligible only if income is low.", "A household is eligible"),
        ("The share is one-half of income.", "The share is one"),
        ("The rate is 1/2 of income.", "The rate is 1"),
        ("The rate is 10-15 percent.", "The rate is 10"),
        ("The rate is 12.5 percent.", "The rate is 12."),
        ("The limit is 10 500 francs.", "The limit is 10"),
        (
            "A person (as defined in section 5) is eligible.",
            "A person (as defined in section 5)",
        ),
        # the match starts inside a clause or a word
        (
            "A non-citizen is eligible for benefits.",
            "citizen is eligible for benefits.",
        ),
        ("The rate is 10-15 percent.", "15 percent."),
        ("The adjustment is -5 percent.", "5 percent."),
        ("If the person is not disabled, the credit is $500.", "the credit is $500."),
        ("A person described in paragraph (2) is eligible.", "is eligible."),
        ("The household\u2019s income is counted.", "s income is counted."),
        ("The income is low, or the person is aged.", "the person is aged."),
    ]
    for unit, row in owed:
        text = {"us/statute/1/s": unit + after, "us/statute/1/s/1": row}
        found = encode_units(_texts(text), ["us/statute/1/s"], text=text)
        assert found.states["us/statute/1/s/1"] == SHORT_UNIT, row
    held = [
        (
            "(a) In general.\u2014 (1) The rate is 10 percent.",
            "The rate is 10 percent.",
        ),
        ("(1) the income is low; or (2) the person is aged.", "the income is low; or"),
        ("(2) the income is low, or (1) the person is aged.", "the person is aged."),
        ("(1) The rate is 10 percent", "The rate is 10 percent"),  # the unit text ends
    ]
    for unit, row in held:
        text = {"us/statute/1/s": before + unit, "us/statute/1/s/1": row}
        found = encode_units(_texts(text), ["us/statute/1/s"], text=text)
        assert found.states["us/statute/1/s/1"] == COVERED, row


def test_known_bad_one_place_covers_two_rows_only_when_one_is_above_the_other():
    after = " And the rest of the section goes on for a long time" * 4
    text = {
        "us/statute/1/s": "(1) In general.\u2014 (A) The limit is $2,000."
        " (3) The floor is $50." + after,
        "us/statute/1/s/3": "The floor is $50.",  # a place of its own
        "us/statute/1/s/1": "In general.\u2014 (A) The limit is $2,000.",
        "us/statute/1/s/1/A": "The limit is $2,000.",  # a part of the row above it
        "us/statute/1/s/2": "The limit is $2,000.",  # no second place in the unit
    }
    found = encode_units(_texts(text), ["us/statute/1/s"], text=text)
    assert found.states == {
        "us/statute/1/s": UNIT,
        "us/statute/1/s/1": COVERED,
        "us/statute/1/s/1/A": COVERED,
        "us/statute/1/s/2": SHORT_UNIT,
        "us/statute/1/s/3": COVERED,
    }


def test_a_unit_further_up_holds_a_short_row_when_the_nearest_unit_does_not():
    text = {
        "us/statute/1/s": "(1) " + _rule(40, "top") + " (A) The rate is 10 percent.",
        "us/statute/1/s/1": _rule(40, "low"),  # its text is in no unit above it
        "us/statute/1/s/1/A": "The rate is 10 percent.",
    }
    found = encode_units(_texts(text), ["us/statute/1/s"], text=text)
    assert found.short_covered == {"us/statute/1/s/1/A": "us/statute/1/s"}


def test_known_bad_an_act_page_takes_no_inserted_value_and_no_cut_text():
    """Known bad: a value after the instruction, or a cut text, made an act page."""
    pages = [
        "Section 5 is amended by striking paragraph 130 and inserting, 185.",
        "Section 5 is amended by striking item thirty and substituting, sixty.",
        "Section 5 is amended by striking paragraph 130 total, 185.",
        "Section 5 is amended by striking paragraph 2.The-tax-is-20-cents.",
        "Section thirty is amended by striking paragraph two hundred.",
    ]
    for body in pages:
        assert not is_act_page(body), body
    assert is_act_page(
        "Sections 5, 6, and 7 are repealed; section 8(a)(1) is further stricken."
    )
    assert is_act_page(
        "Title IV is repealed.\nParagraphs (1) through (3) are redesignated as"
        " paragraphs (2) through (4)."
    )
    # a rule in the part of the text that was not given
    text = {"us/statute/pl/6/a": "Section 5 is repealed. " * 20}
    corpus = _corpus({"us/statute/pl/6/a": 493})
    found = encode_units(corpus, ["us/statute/pl/6"], text=text)
    assert found.owed == {"us/statute/pl/6/a"}
    # an act page under a unit is a part of that unit, like any other row
    text = {
        "us/statute/pl/7/a": _rule(40, "unit")
        + " (1) "
        + "Section 5 is repealed. " * 8,
        "us/statute/pl/7/a/1": "Section 5 is repealed. " * 8,
    }
    found = encode_units(_texts(text), ["us/statute/pl/7"], text=text)
    assert found.states["us/statute/pl/7/a/1"] == COVERED
    # known bad: a short act page under a unit that does not hold it was owed
    text = {
        "us/statute/pl/8/a": _rule(40, "unit") + " (1) Section 5 is repealed.",
        "us/statute/pl/8/a/1": "Section 5 is repealed.",
        "us/statute/pl/8/a/2": "Section 6 is repealed.",
    }
    found = encode_units(_texts(text), ["us/statute/pl/8"], text=text)
    assert found.states == {
        "us/statute/pl/8/a": UNIT,
        "us/statute/pl/8/a/1": COVERED,
        "us/statute/pl/8/a/2": ACT_PAGE,
    }


def test_the_act_page_rule_takes_little_time_on_a_long_list():
    import time

    start = time.perf_counter()
    assert not is_act_page("Items " + "doctors, " * 60 + "are counted.")
    assert time.perf_counter() - start < 1


def _long_row(before: str, between: str = "", after: str = "") -> str:
    """The state of a long row with two rows under it and this text of its own."""
    one, two = "(1) " + _rule(200, "one"), "(2) " + _rule(200, "two")
    text = {
        "us/statute/1/s": " ".join(f"{before} {one} {between} {two} {after}".split()),
        "us/statute/1/s/1": one,
        "us/statute/1/s/2": two,
    }
    found = encode_units(_texts(text), ["us/statute/1/s"], text=text)
    assert {"us/statute/1/s/1", "us/statute/1/s/2"} <= found.owed
    state = found.states["us/statute/1/s"]
    assert (state == SPLIT_PARENT) != ("us/statute/1/s" in found.owed)
    return state


def test_a_long_row_gives_its_place_only_when_no_text_of_its_own_is_left():
    assert _long_row("") == SPLIT_PARENT
    assert _long_row("(s)") == SPLIT_PARENT  # its own paragraph mark is not text
    assert _long_row("(30)") != SPLIT_PARENT and _long_row("", "+") != SPLIT_PARENT
    assert _long_row("", "%") != SPLIT_PARENT and _long_row("", ";") == SPLIT_PARENT
    assert _long_row("", "$") != SPLIT_PARENT
    # known bad: a lead-in and a heading held rules and left the total
    for before in (
        "For purposes of this section\u2014",
        "The tax is twenty percent of the sum of\u2014",
        "A household is ineligible if:",
        "In general",
        "Income means all income from any source",
        "The rate is twenty percent.",
    ):
        assert _long_row(before) == UNPROVEN_PARENT, before
    assert _long_row("In general", "Special rule") == UNPROVEN_PARENT
    assert _long_row("", after="The rate is twenty percent.") == NEEDS_SPLIT


def test_the_report_group_is_short_text_with_no_digit_directly_before_a_row():
    assert _long_row(" ".join(["word"] * 12)) == UNPROVEN_PARENT
    assert _long_row(" ".join(["word"] * 13)) == NEEDS_SPLIT
    assert _long_row("If income is under 130 percent:") == NEEDS_SPLIT
    assert _long_row("", between="130") == NEEDS_SPLIT
    assert _long_row("In general", after="Special rule") == NEEDS_SPLIT
    # "(30)" inside the text is not a paragraph mark
    assert (
        _long_row("A household that applies within thirty (30) days receives:")
        == NEEDS_SPLIT
    )
    assert _long_row("", after="(blind)") == NEEDS_SPLIT
    found = EncodeUnits(states={"us/statute/1/s": UNPROVEN_PARENT})
    assert found.owed == {"us/statute/1/s"} and found.counts()[UNPROVEN_PARENT] == 1
    # no row under the long row has a place in its text: its text proves nothing
    text = {
        "us/statute/1/n": "Name: " + "_" * 1600 + ":",
        "us/statute/1/n/1": _rule(60, "x"),
    }
    found = encode_units(_texts(text), ["us/statute/1/n"], text=text)
    assert found.states["us/statute/1/n"] == NEEDS_SPLIT


def test_known_bad_a_cited_path_with_rows_under_it_and_no_text_names_its_holder():
    corpus = _corpus({"us/statute/1/s": 4000, "us/statute/1/s/a/1": 400})
    found = encode_units(corpus, ["us/statute/1/s/a"])
    assert found.units == {"us/statute/1/s/a/1"}
    assert found.not_carried == {"us/statute/1/s/a": "us/statute/1/s"}
    assert found.missing == []


def test_known_bad_more_false_covers_of_a_short_row():
    after = " And the rest of the section goes on for a long time" * 4
    cases = [
        (
            "A person described in subparagraph (A), or (B) is not eligible.",
            "is not eligible.",
        ),
        (
            "The limit is the amount in section 5(b) of the Act.",
            "The limit is the amount in section 5",
        ),
        ("The rate is .50 percent of wages.", "50 percent of wages."),
        (
            "An individual must live in the U.S. for 5 years.",
            "An individual must live in the U.S.",
        ),
        (
            "No U.S. citizen living abroad is eligible.",
            "citizen living abroad is eligible.",
        ),
        ("The period is 10:30 days.", "30 days."),
        (
            "(1) one. (2) The limit is $50.",
            "The limit is $50.",
        ),  # the mark of another row
    ]
    for unit, row in cases:
        text = {"us/statute/1/s": unit + after, "us/statute/1/s/1": row}
        found = encode_units(_texts(text), ["us/statute/1/s"], text=text)
        assert found.states["us/statute/1/s/1"] == SHORT_UNIT, row
    # the text of the unit must be its full text
    text = {
        "us/statute/1/s": "(1) The credit is $500",
        "us/statute/1/s/1": "The credit is $500",
    }
    corpus = _corpus({"us/statute/1/s": 400, "us/statute/1/s/1": 18})
    found = encode_units(corpus, ["us/statute/1/s"], text=text)
    assert found.states["us/statute/1/s/1"] == SHORT_UNIT
    # a place inside a large row under the unit is the place of that row
    large = "(1) " + _rule(30, "large") + " The limit is $2,000."
    text = {
        "us/statute/1/t": large + " " + _rule(30, "more"),
        "us/statute/1/t/1": large,
        "us/statute/1/t/2": "The limit is $2,000.",
    }
    found = encode_units(_texts(text), ["us/statute/1/t"], text=text)
    assert found.states["us/statute/1/t/2"] == SHORT_UNIT
    assert found.states["us/statute/1/t/1"] == COVERED


def test_the_rules_take_little_time_on_long_lists():
    import time

    start = time.perf_counter()
    assert not is_act_page("Items " + "I, " * 40 + "I are counted.")
    assert not is_act_page("Title civil is repealed.")
    romans = ["i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x"] * 4
    marks = ", ".join(f"({mark})" for mark in romans)
    assert not is_act_page(f"Clauses {marks} of paragraph (2) apply to a household.")
    for form in (
        {
            "us/statute/1/f": "(X) " * 60 + _rule(20, "form"),
            "us/statute/1/f/1": "form1 applies to the household in the month.",
        },
        {
            "us/statute/1/f": "Form " + "(X) " * 60 + _rule(30, "form"),
            "us/statute/1/f/1": "form0",
        },
    ):
        encode_units(_texts(form), ["us/statute/1/f"], text=form)
    same = _rule(3, "same")
    text = {"us/statute/1/s": " ".join([same] * 1500)}
    text.update({f"us/statute/1/s/{n}": same for n in range(1500)})
    found = encode_units(_texts(text), ["us/statute/1/s"], text=text)
    assert time.perf_counter() - start < 5
    assert found.states["us/statute/1/s"] == NEEDS_SPLIT  # short rows with no mark
