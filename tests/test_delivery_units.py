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
    corpus = _corpus(
        {
            "us/statute/7/2014/d": 1200,
            "us/statute/7/2014/d/1": 500,
            "us/statute/7/2014/d/2": 60,
        }
    )
    found = encode_units(corpus, ["us/statute/7/2014/d"])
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
        "short_covered": 0,
    }


def test_a_long_row_gives_its_place_to_the_rows_under_it():
    corpus = _corpus(
        {
            "us/statute/7/2014": 9000,
            "us/statute/7/2014/a": 800,
            "us/statute/7/2014/b": 4000,  # long, with rows under it
            "us/statute/7/2014/b/1": 1500,
            "us/statute/7/2014/b/2": 2400,  # long leaf
            "us/statute/7/2014/c": 90,  # short, parent is not a unit
        }
    )
    found = encode_units(corpus, ["us/statute/7/2014"])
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
    corpus = _corpus({"us/statute/7/2014/d": 1200, "us/statute/7/2014/d/1": 500})
    found = encode_units(corpus, ["us/statute/7/2014/d/1", "us/statute/7/2014/d"])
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
    corpus = _corpus(
        {
            "us/statute/7/2014": 9000,
            "us/statute/7/2014/d": 1200,
            "us/statute/7/2014/d/1": 500,
        }
    )
    found = encode_units(corpus, ["us/statute/7/2014/z", "us/statute/7/2014/d"])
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
    corpus = _corpus({"us/statute/1/s": 1400, "us/statute/1/s/1": 300})
    found = encode_units(corpus, ["us/statute/1/s/1", "us/statute/1/s/9"])
    assert found.states == {"us/statute/1/s": UNIT, "us/statute/1/s/1": COVERED}


def test_a_long_row_stays_owed_when_the_rows_under_it_hold_little_of_its_text():
    """Known bad: a long row left the total because one small row was under it."""
    corpus = _corpus(
        {"us/statute/1/s": 4000, "us/statute/1/s/1": 90, "us/statute/1/s/2": 149}
    )
    found = encode_units(corpus, ["us/statute/1/s"])
    assert found.owed == set(corpus.paths)
    table = _corpus({"us/regulation/1/t": 43245, "us/regulation/1/t/1": 300})
    assert encode_units(table, ["us/regulation/1/t"]).states == {
        "us/regulation/1/t": NEEDS_SPLIT,
        "us/regulation/1/t/1": UNIT,
    }
    half = _corpus({"us/statute/1/h": 2000, "us/statute/1/h/1": 1000})
    assert (
        encode_units(half, ["us/statute/1/h"]).states["us/statute/1/h"] == SPLIT_PARENT
    )
    assert found.states == {
        "us/statute/1/s": NEEDS_SPLIT,
        "us/statute/1/s/1": SHORT_UNIT,
        "us/statute/1/s/2": SHORT_UNIT,
    }


def test_a_short_row_and_a_sized_row_under_it_are_both_owed():
    corpus = _corpus({"us/statute/1/s": 80, "us/statute/1/s/1": 400})
    found = encode_units(corpus, ["us/statute/1/s"])
    assert found.states == {"us/statute/1/s": SHORT_UNIT, "us/statute/1/s/1": UNIT}


def test_a_covered_row_can_be_longer_than_the_unit_above_it():
    corpus = _corpus({"us-pa/regulation/t/c": 1400, "us-pa/regulation/t/c/1": 5000})
    found = encode_units(corpus, ["us-pa/regulation/t/c"])
    assert found.states == {
        "us-pa/regulation/t/c": UNIT,
        "us-pa/regulation/t/c/1": COVERED,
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
        "us/statute/7/2014": SPLIT_PARENT,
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
    corpus = _corpus(
        {"us/statute/1/s": 400, "us/statute/1/s/1": 40, "us/statute/1/s/2": 40}
    )
    text = {
        "us/statute/1/s": "(1) The rate is\n 10 percent. " + "x" * 300,
        "us/statute/1/s/1": "The rate is 10  percent.",
        "us/statute/1/s/2": "The rate is 12 percent.",  # not in the unit text
    }
    found = encode_units(corpus, ["us/statute/1/s"], text=text)
    assert found.states == {
        "us/statute/1/s": UNIT,
        "us/statute/1/s/1": COVERED,
        "us/statute/1/s/2": SHORT_UNIT,
    }
    assert found.short_covered == {"us/statute/1/s/1": "us/statute/1/s"}
    assert found.owed == {"us/statute/1/s", "us/statute/1/s/2"}
    assert found.counts()["short_covered"] == 1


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
        "us/statute/pl/3/a": "Section 5 is repealed.",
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
    long = {
        "us/statute/pl/5/a": "The deduction shall be 20 percent of earned income. "
        * 80,
        "us/statute/pl/5/a/i": "Subsection (i) is repealed.",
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
