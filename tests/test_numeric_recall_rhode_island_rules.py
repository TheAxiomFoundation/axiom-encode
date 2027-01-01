"""Labels and citations of the Rhode Island Code of Regulations leave numeric recall.

All source text is synthetic. Each form is one whole printed shape. Every look-alike
that states a value keeps its demand.
"""

from __future__ import annotations

import functools
import time

import pytest

from axiom_encode.harness import numeric_recall_rhode_island_rules as forms
from axiom_encode.harness import numeric_recall_structural_labels as labels
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.running_header_witness import document_pages_scope
from axiom_encode.harness.validator_pipeline import (
    extract_typed_numeric_inventory_occurrences_from_text,
)
from tests.test_numeric_recall_structural_labels import _typed, _view

PART = "us-ri/regulation/918-ricr/20/00/7"
UNIT = f"{PART}/page-40"
INVENTORY = functools.partial(
    extract_typed_numeric_inventory_occurrences_from_text, profile="legacy"
)
LIST = forms.RULE_LIST_LABEL
SECTION = forms.RULE_SECTION_HEADING
LAW = forms.RULE_PUBLIC_LAW
CODE = forms.RULE_CODE_CITATION


def _demanded(source: str, citation: str = UNIT) -> list[float]:
    """The numbers that recall asks for without a module, in the legacy profile.

    With a module, older rules release more list labels, and never fewer numbers.
    """

    for profile in ("legacy", "en-US"):
        assert _typed(source, citation, profile) <= set(
            _view(source, citation, profile)
        )
    return sorted(
        float(item.value)
        for item in sc.complete_source_numeric_recall_occurrences(
            source, corpus_citation_path=citation, extract_numeric_occurrences=INVENTORY
        )
    )


def _found(source: str, citation: str = UNIT) -> list[tuple[str, str]]:
    return [
        (rule, source[slice(*number)])
        for rule, number, _matched in forms.rhode_island_rule_spans(
            source, corpus_citation_path=citation
        )
    ]


def _listed(source: str) -> list[str]:
    return [number for rule, number in _found(source) if rule == LIST]


def test_every_rule_is_registered():
    assert set(forms.RHODE_ISLAND_RULES) <= set(labels.STRUCTURAL_LABEL_RULES)


ONE = "A. Homes With Boarders 1. The office reads the form. "
FORMS = [
    (LIST, ONE + "2. The home signs the form."),
    (LIST, "A. The office asks each home. 1. The home signs the form."),
    (LIST, "A. The office must ask these: 1. The home signs the form."),
    (LIST, "A. The Form (Short) 1. The home signs the form."),
    (LIST, ONE + "2. Indian Lands a. The office skips these."),
    (SECTION, "The office reads it. 7.12 Quality Control A. The office reads it."),
    (SECTION, "The office reads it. 7.3 Fair Hearings 7.3.1 Notice A. It reads."),
    (SECTION, "7.12 Quality Control A. The office reads it."),
    (LAW, "The money under Pub. Law 103-322 is left out."),
    (LAW, "The money under Pub. Law 110- 246, as told, is left out."),
    (LAW, "The money under Pub. Law 118-05 is left out."),
    (LAW, "The money (Pub. Law 101-201, 103 Stat. 1795) is left out."),
    (CODE, "It follows 7 C.F.R. Parts 271 through 282. The office reads it."),
    (CODE, "The plan (7 C.F.R. Parts 250, 253, and 254) is read."),
    (CODE, "The plan (7 C.F.R. Parts 250 and 254) is read."),
    (CODE, "The plan (7 C.F.R. Part 251) is read."),
    (CODE, "The help under 42 U.S.C. §§ 8621 through 8630, is left out."),
    (CODE, "The help under 42 U.S.C. §§8621 through 8630; it is left out."),
    (CODE, "It follows R.I. Gen. Laws Chapter 40-6. The office reads it."),
]


@pytest.mark.parametrize(("rule", "source"), FORMS)
def test_a_form_leaves_recall(rule, source, monkeypatch):
    assert _demanded(source) == []
    assert {found for found, _number in _found(source)} == {rule}
    monkeypatch.setattr(labels, "rhode_island_rule_spans", lambda *a, **k: ())
    assert _demanded(source) != []


@pytest.mark.parametrize(
    ("source", "listed"),
    [
        (ONE + "2. The home signs it. 3. The home sends it.", ["1", "2", "3"]),
        (ONE + "2. The home signs it; and 3. The home sends it.", ["1", "2", "3"]),
        (ONE + "2. The home signs it; or, 3. The home sends it.", ["1", "2", "3"]),
        (ONE + "2. The home signs it, and 3. The home sends it.", ["1", "2", "3"]),
        (ONE + "2. The home signs it (or not.) 3. The home sends it.", list("123")),
        (ONE + "2. Does the home sign it? 3. The home sends it.", list("123")),
        # A new letter opens a new list.
        (ONE + "B. Homes With Pets 1. The office reads it.", ["1", "1"]),
        (ONE + "B. The office asks. 1. The home signs the form.", ["1", "1"]),
        # The title of a section, and then the first letter.
        ("7.3 Fair Hearings A. The home asks. 1. The home signs it.", ["1"]),
        ("7.3.2 Hearings A. The Right to It 1. The home signs it.", ["1"]),
        # The label before it is not there.
        ("A. The office asks. 2. The home signs the form.", []),
        (ONE + "3. The home signs the form.", ["1"]),
        (ONE + "3. The home signs it. 4. The home sends it.", ["1"]),
        (ONE + "1. The home signs the form.", ["1"]),
        (ONE + "B. The office asks. 2. The home signs the form.", ["1"]),
        (ONE + "7.3 Fair Hearings A. The office asks. 2. The home signs it.", ["1"]),
        ("The office asks the home. 1. The home signs the form.", []),
        ("7.3 Fair Hearings 1. The home signs the form.", []),
        # A title joins a letter to its section only, and a `1.` to its letter only.
        ("B. It asks. 1. Homes With Pets A. The office. 1. The home signs it.", ["1"]),
        ("7.3 Fair Hearings C. The office asks. 1. The home signs the form.", []),
        (
            "A. It asks. 1. Homes With Many Pets 1. The home signs it. 2. The home asks "
            "for it.",
            ["1", "2"],
        ),
        # The number ends a sentence, or a word takes it.
        (ONE + "The limit is 2. The home signs the form.", ["1"]),
        (ONE + "The home has 2. The home signs the form.", ["1"]),
        (ONE + "See Form No. 2. The home signs the form.", ["1"]),
        (ONE + "It ends on Nov. 2. The home signs the form.", ["1"]),
        (ONE + "It goes to J. 2. The home signs the form.", ["1"]),
        (ONE + "The office reads it.2. The home signs the form.", ["1"]),
        (ONE + "At St. Ives. 2. The home signs the form.", ["1", "2"]),
        (ONE + "The casino. 2. The home signs the form.", ["1", "2"]),
        (ONE + "The home has pets (at most) 2. The home signs the form.", ["1"]),
        (ONE + "The home has at most, 2. The home signs the form.", ["1"]),
        (ONE + "See form no. 2. The home signs the form.", ["1"]),
        ("A. Marriage 1. The home signs the form.", ["1"]),
        (ONE + "It pays $2. The home signs the form.", ["1"]),
        (ONE + "The office reads it 2. The home signs it.", ["1"]),
        (ONE + "2 homes sign the form.", ["1"]),
        (ONE + "2. homes sign the form each day.", ["1"]),
        ("A. Homes With Less Than 1. The home signs the form.", []),
        ("A. Homes ask 1. The home signs the form.", []),
        ("A. Benefit Level 1. The home signs the form.", []),
        ("A. The home gets 1. The home signs the form.", []),
        ("A. Homes - Tier 1. The home signs the form.", []),
        ("A. Homes: Pets 1. The home signs the form.", []),
        ("A. " + "Home " * 15 + "1. The home signs the form.", []),
        ("A. " + "H" * 160 + " 1. The home signs the form.", []),
        ("A. 1. The home signs the form.", []),
        ("A. ( ) 1. The home signs the form.", []),
        # The words in front count or measure.
        ("A. Household Size 1. The home gets the first sum.", []),
        ("A. Number of Homes 1. The home gets the first sum.", []),
        ("A. It pays by the number of homes. 1. The home gets the sum.", []),
        ("A. It pays by the size: 1. The home gets the sum. 2. The home asks it.", []),
        ("A. It has a number. It asks. 1. The home gets the sum.", []),
        # No clause and no title follows.
        (ONE + "2. Two homes. 3. The home sends the form.", ["1"]),
        (ONE + "2. Pets: 3. The home sends the form.", ["1"]),
        (ONE + "2. Indian lands (a) The office skips.", ["1", "2"]),
    ],
)
def test_the_outline_proves_a_list_label(source, listed):
    assert _listed(source) == listed


@pytest.mark.parametrize(
    "source",
    [
        "A. Income Limits by Household Members 1. The limit is $1,696 a month. 2. The "
        "limit is $2,292 a month.",
        "A. Deduction. It is as follows for persons: 1. The deduction is $209 a month. "
        "2. The deduction is $223 a month.",
        "A. Household Size. It is so: 1. The home gets $209 a month. 2. The home "
        "gets $223 a month.",
        "A. Allotments by Home Member. It is as told: 1. The home gets $209 a month.",
        "A. The penalties for each violation are: 1. The person waits for a while. 2. "
        "The case is closed for good.",
        "A. The penalties for every later violation are: 1. The person waits a while.",
        "A. The penalties per violation are: 1. The person waits for a while.",
        "A. Allotments 1. Person in the home gets $298 a month. 2. Persons in the home "
        "get $546 a month.",
        "A. Allotments 1. The office reads the form. 2. Child in the home gets it. 3. "
        "Children in the home get it.",
        "A. Violations 1. The person is out for one (1) year. 2. The person is out for "
        "two (2) years. 3. The case is closed for good.",
        "A. Prior Violations 1. Loss of benefits for a month. 2. Loss of benefits for a "
        "while. 3. The case is closed for good.",
        "A. Prior Violations. It is so: 1. The home waits for a while.",
        "A. Persons in the Home 1. The limit is $1,696 a month. 2. Income may not exceed "
        "$2,292 a month.",
        "A. People in the Home 1. The limit is $1,696 a month. 2. Income may not exceed $2,292 "
        "a month.",
        "A. Members of the Home 1. The limit is $1,696 a month. 2. Income may not exceed "
        "$2,292 a month.",
        "A. Months of Work 1. The office disregards $170 and half the rest. 2. The office "
        "disregards $90 of the earnings.",
        "A. Years of Work 1. The office disregards $170 and half the rest. 2. The office "
        "disregards $90 of the earnings.",
        "A. Home Members 1. The limit is $1,696 a month. 2. The limit is $2,292 a month. "
        "3. For each other member, the office adds $596.",
        "A. Allotments 1. Person in the home gets it. 2. Persons get more. 3. Persons in "
        "the home get the most.",
        "A. Allotments 1. First violation ends the benefits of the home.",
        "A. Notices 1. The office writes to the home. 2. Second violation ends the "
        "benefits. 3. Upon the third violation the case is closed.",
    ],
)
def test_a_list_whose_numbers_are_keys_keeps_its_demand(source):
    numbers = [float(n) for n in "123" if f" {n}. " in source]
    assert _listed(source) == []
    assert [value for value in _demanded(source) if value < 4] == numbers


@pytest.mark.parametrize(
    "source",
    [
        "A. The office asks each home. 1. The home signs the form.",
        "A. Notices 1. The office writes to the home. 2. Second homes are left out.",
        "A. Notices 1. A home signs the form. 2. If told, the home asks for it. 3. "
        "As told, the home signs it.",
        "A. The office asks by letter. The home gets it. 1. The home signs the form.",
    ],
)
def test_a_list_without_keys_leaves_recall(source):
    assert _listed(source) == [n for n in "123" if f" {n}. " in source]


TAKES_A_NUMBER = (
    "Level Tier Step Class Category Phase Part Section Chapter Table Form Group Type "
    "Code Schedule Page Appendix Title Item Line Unit Zone Region Stage Option Round "
    "Grade Violation Offense Occurrence Age Aged Ages Day Month Year Week Than Least "
    "Most Exceed Exceeds Equal Equals Is Are A An The And Or Of To By For From In At On "
    "With Over Under Above Below Per Until Through Before After Between Each Every Has "
    "Only Up Within through"
).split()
ABBREVIATIONS = (
    "No Nos Sec Secs Pub Stat Art Arts Ch Chs Vol Vols Rev Fig Figs Pt Pts Par Pars "
    "Subsec Subsecs Cf vs approx Jan Feb Mar Apr Jun Jul Aug Sep Sept Oct Nov Dec St Dr "
    "Mr Mrs Ms Jr Sr Inc Co Corp J"
).split()


@pytest.mark.parametrize("word", TAKES_A_NUMBER)
def test_a_heading_does_not_end_in_a_word_that_takes_the_number(word):
    assert _listed(f"A. Homes {word} 1. The home signs the form.") == []
    source = "The office reads it. 7.5 Homes {} A. The home signs the form."
    assert SECTION in {rule for rule, _number in _found(source.format(f"{word} Pets"))}
    assert SECTION not in {rule for rule, _number in _found(source.format(word))}


@pytest.mark.parametrize(
    "word", ["Violations", "Tier", "Points", "Categories", "Level", "Levels"]
)
def test_a_title_that_names_a_schedule_key_is_in_front_of_no_list(word):
    item = "1. The home signs the form."
    assert _listed(f"A. {word} of Homes {item}") == []
    assert _listed(f"A. {word} of Homes: {item}") == []
    assert _listed(f"A. {word} of Homes. The office asks. {item}") == []
    for mark in ".:":
        assert _listed(f"A. Home {word}{mark} {item}") == []
    # A sentence is no title.
    assert _listed(f"A. The office reads the {word.lower()} it has. {item}") == ["1"]


@pytest.mark.parametrize(
    "word", ["Ineligible", "Ineligibility", "Permanently", "Disqualified", "Barred"]
)
def test_an_item_that_opens_with_a_penalty_shows_that_the_numbers_are_keys(word):
    one = "A. Periods Out 1. Out for twelve (12) months in a row."
    assert _listed(f"{one} 2. {word} out of the program for good.") == []
    assert _listed(f"{one} 2. The person is {word.lower()} out for good.") == ["1", "2"]


def test_behind_a_colon_only_the_first_number_is_a_label():
    item = "The home signs the form."
    assert _listed(f"A. The home does this: 1. {item} 2. It reads the form.") == [
        "1",
        "2",
    ]
    assert _listed(f"{ONE}Members of the home: 2. {item}") == ["1"]
    assert _listed(f"{ONE}Members of the home; 2. {item}") == ["1", "2"]


def test_a_stop_behind_pub_ends_no_repeated_sentence():
    item = "Sums paid to homes under Pub. Law 103-322 are left out."
    assert _listed(f"{ONE}2. {item} 3. {item}") == ["1", "2", "3"]


@pytest.mark.parametrize("word", ABBREVIATIONS)
def test_a_stop_behind_an_abbreviation_ends_no_sentence(word):
    assert _listed(ONE + f"See {word}. 2. The home signs the form.") == ["1"]
    assert _listed(ONE + f"See {word}x. 2. The home signs the form.") == ["1", "2"]


@pytest.mark.parametrize("word", ["Number", "Size", "Count", "How Many", "Times"])
def test_words_that_count_are_in_front_of_no_list(word):
    assert _listed(f"A. {word} Homes Have 1. The home signs the form.") == []
    assert _listed(f"A. The {word} it has. 1. The home signs the form.") == []
    assert _listed(f"A. The {word}xy it has. 1. The home signs the form.") == ["1"]
    assert _listed(f"A. The xy{word} it has. 1. The home signs the form.") == ["1"]
    source = f"The office reads it. 7.5 {word} the Sum Due A. The office reads it."
    assert _demanded(source) == [7.5]


@pytest.mark.parametrize(
    "word",
    "person persons member members home homes household households child children adult "
    "adults bedroom bedrooms violation violations offense offenses occurrence occurrences "
    "month months year years".split(),
)
def test_a_phrase_that_names_the_key_is_in_front_of_no_list(word):
    item = "1. The office reads the form."
    for phrase in ("by", "per", "for each", "for every", "by the new"):
        assert _listed(f"A. The sums {phrase} {word} are told. {item}") == []
    assert _listed(f"A. The sums by the {word}xy are told. {item}") == ["1"]
    assert _listed(f"A. The sums nearby {word} are told. {item}") == ["1"]
    assert _listed(f"A. The sums for the {word} are told. {item}") == ["1"]


def test_the_outline_is_read_from_the_pages_before():
    source = "3. The home sends the form. 4. The office reads it."
    first = "A. Homes With Pets 1. The home asks. It signs it at the office."
    second = "2. The home signs the form."
    pages = {38: first + " ", 39: second, 40: source}

    def listed(found):
        with document_pages_scope(lambda _path: found):
            return _listed(source)

    # `1. The home asks.` has three words: it is no item, so the list has no start.
    assert listed(pages) == []
    pages[38] = "A. Homes With Pets 1. The home asks for it."
    assert listed(pages) == ["3", "4"]
    with document_pages_scope(lambda _path: pages):
        assert _demanded(source) == []
    assert _listed(source) == []
    # A page is missing, or another label stands between.
    assert listed({38: pages[38], 40: source}) == []
    assert listed({**pages, 39: ""}) == []
    assert listed({**pages, 39: second + " B. The home asks for it."}) == []
    # The page before ends inside a sentence: the number can be the end of it.
    assert listed({**pages, 39: second + " The limit is"}) == []
    # The first page is too far away.
    far = {n: "The office reads the form." for n in range(20, 40)}
    assert listed({**far, 28: pages[38], 39: second}) == ["3", "4"]
    assert listed({**far, 27: pages[38], 39: second}) == []
    # The pages before are too long.
    assert listed({**pages, 39: "H" * 100_000 + ". " + second}) == ["3", "4"]
    assert listed({**pages, 39: "H" * 200_000 + ". " + second}) == []


def test_the_next_page_can_show_that_the_numbers_are_keys():
    source = "A. Allotments 1. Person in the home gets $298 a month."
    cut = (
        "A. Notices 1. The office writes to the home. 2. Second violation ends it all."
    )

    def listed(source, after):
        with document_pages_scope(lambda _path: {40: source, 41: after}):
            return _listed(source)

    assert listed(source, "B. The office reads the form.") == ["1"]
    assert listed(source, "2. Persons in the home get $546 a month.") == []
    assert listed(cut, "3. The office reads the form.") == ["1", "2"]
    assert listed(cut, "3. Third violation closes the case.") == []
    # The next page adds no label and completes no form.
    assert listed("A. The office asks.", "1. The home signs the form.") == []
    assert listed(ONE + "2. The home", "signs the form each day.") == ["1"]
    assert listed(ONE + "2.", "The home signs the form.") == ["1"]
    with document_pages_scope(lambda _path: {41: "Control A. The office reads it."}):
        assert _found("7.12 Quality") == []


@pytest.mark.parametrize("gap", ["\n", "\f", "  "])
def test_a_gap_of_another_kind_is_read_as_a_space(gap):
    source = (
        f"A. Allotments 1.{gap}The home signs the form. 2.{gap}The office reads it."
    )
    assert _listed(source) == (["1", "2"] if len(gap) == 1 else [])
    source = f"A. Allotments 1.{gap}Person in the home asks. 2.{gap}Persons ask for it."
    assert _listed(source) == []
    source = f"The factor is this:{gap}7.5 Pay Periods A. The office reads it."
    assert SECTION not in {rule for rule, _number in _found(source)}


def test_a_section_can_open_a_page():
    source = "7.12 Quality Control A. The office reads it. 1. The home signs the form."
    with document_pages_scope(lambda _path: {39: "The table ends", 40: source}):
        assert _found(source) == [(LIST, "1"), (SECTION, "7.12")]
    source = "3. The home signs the form."
    page = "A. The office asks. 1. The home reads it all. 2. The home may ask it"
    with document_pages_scope(lambda _path: {39: page, 40: source}):
        assert _found(source) == []


@pytest.mark.parametrize(
    ("source", "kept"),
    [
        # A number of the shape of a section is a value.
        ("The office reads it. 1.12 Quality Control A. The office.", [1.12]),
        ("The factor is 7.5 Quality Control A. The office reads.", [7.5]),
        ("The factor is this: 7.5 Pay Periods A. The office reads it.", [7.5]),
        ("It is so; 7.5 Pay Periods A. The office reads it.", [7.5]),
        ("The office reads it. 7.5 Times the Level A. The office reads it.", [7.5]),
        ("The office reads it. 7.5 times the level A. The office reads it.", [7.5]),
        ("The office reads it. 7.5 The home reads it. A. The office.", [7.5]),
        ("The office reads it. 7.5 The home gets A. The office.", [7.5]),
        ("The office reads it. 7.5 Quality Control B. The office.", [7.5]),
        ("The office reads it. 7.5 Quality Control 7.6.1 Notice A. It.", [7.5]),
        ("The office reads it. 7.5 Quality Control A. the office.", [7.5]),
        ("The office reads it. 7.125 Quality Control A. The office.", [7.125]),
        ("The office reads it. $7.12 Quality Control A. The office.", [7.12]),
        ("The office reads it. 7.5 Bs A. The office reads it.", [7.5]),
        ("A. Homes 7.3 Fair Hearings A. The office reads it.", [7.3]),
        # Another shape of law or code number.
        ("The money under Law 103-322 is left out.", [103, 322]),
        ("The money under Pub. Laws 103-322 is left out.", [103, 322]),
        ("The money under Pub. Law 103 is left out.", [103]),
        ("The money under Pub. Law 9-322 is left out.", [9, 322]),
        ("The money under Pub. Law 103- is left out.", [103]),
        ("The money under SPub. Law 103-322 is left out.", [103, 322]),
        ("The money (Pub. Law 101-201, 3 Stat. 1795) is left out.", [3, 1795]),
        ("The money under Pub. Law 1030-322 is left out.", [322, 1030]),
        ("The money under Pub. Law 103-3220 is left out.", [103, 3220]),
        ("The money under Pub. Law 103-32.5 is left out.", [32.5, 103]),
        ("The money under Pub. Law 103-32% is left out.", [0.32, 103]),
        ("The money (Pub. Law 101-201, 103 homes) is left out.", [103]),
        ("The money (Pub. Law 101-201, 103 Stat. 1795.5) is left out.", [103, 1795.5]),
        ("The money of 103 Stat. 1795) is left out.", [103, 1795]),
        # A value behind the citation.
        ("In 42 U.S.C. §§ 8621 through 8630 homes it is read.", [8630]),
        ("In 42 U.S.C. §§ 8621 and 300 homes it is read.", [300]),
        ("It follows R.I. Gen. Laws Chapter 40-6.3. The office.", [6.3, 40]),
        ("The money under Pub. Law 103-322 is $322.", [322]),
        ("The money under Pub. Law 103-322, 30 days late, is left out.", [30]),
        ("The plan (7 C.F.R. Part 251) gives 251 homes the sum.", [251]),
        # The same digits as a label and as a value.
        (ONE + "2. The home gets $2 each day.", [2]),
        (ONE + "2. The home waits 30 days.", [30]),
    ],
)
def test_a_value_keeps_its_demand(source, kept):
    demanded = _demanded(source)
    assert demanded == kept


def test_another_shape_of_code_number_is_no_citation():
    assert _found("The plan (142 C.F.R. Part 251) is read.") == []
    assert _found("The plan (7 C.F.R. Part 25) is read.") == []


@pytest.mark.parametrize(
    "citation",
    [
        "us-zz/regulation/918-ricr/20/00/7/page-40",
        "us/us-ri/regulation/918-ricr/20/00/7/page-40",
        "us-ri/manual/918-ricr/20/00/7/page-40",
        "us-ri/regulation/zzz/reg-7/page-40",
        "us-ri/regulation/918-ricr/20/7/page-40",
        "us-ri/regulation/91-ricr/20/00/7/page-40",
        "us-ri/regulation/918-ricr/20/00/7/block-40",
        "us-ri/regulation/918-ricr/20/00/7/page-40/x",
        "us-ri/regulation/918-ricr/20/00/0/page-40",
    ],
)
def test_other_paths_have_no_rule(citation):
    for _rule, source in FORMS:
        assert not _found(source, citation)


def test_a_part_without_pages_is_read():
    for rule, source in FORMS:
        with document_pages_scope(lambda _path: {39: "The home", 40: "The home"}):
            assert {found for found, _number in _found(source, PART)} == {rule}


@pytest.mark.parametrize(
    "part",
    [
        "1. The ",
        "A. Home 1. The ",
        "A. ",
        "Home ",
        "7.12 Home ",
        "7.12 Home A. The ",
        "Pub. Law 101-201, 103 Stat. ",
        "7 C.F.R. Parts 250",
        ", 253",
        ", and 253",
        " through 253",
        "H",
        " ",
        ". ",
        "2. The home signs it all. 3. The home sends it all. ",
    ],
)
def test_a_long_text_is_read_in_time(part):
    for lead in ("", "A. ", "7 C.F.R. Parts 250", "7.12 "):
        text = lead + part * (200_000 // len(part))
        pages = {page: text[: 200_000 // 13] for page in range(28, 40)}
        with document_pages_scope(lambda _path, pages=pages: pages):
            start = time.perf_counter()
            list(forms.rhode_island_rule_spans(text, corpus_citation_path=UNIT))
            assert time.perf_counter() - start < 3


@pytest.mark.parametrize("width", [1, 11, 12, 13, 40])
def test_a_wide_gap_is_no_end_of_a_sentence(width):
    gap = " " * width
    assert _listed(f"{ONE}The limit is{gap}2. The home must ask for it.") == ["1"]


def test_a_title_opens_with_what_it_counts():
    item = "1. The home signs the form."
    assert _listed(f"A. Ineligible Members {item}") == ["1"]
    assert _listed(f"A. Membership Rules {item}") == ["1"]
    assert _listed(f"A. Persons who are out sign it. {item}") == ["1"]


def test_a_missing_page_ends_the_outline():
    base = UNIT.rsplit("/page-", 1)[0]
    pages = {
        3: "A. Homes With Pets 1. The home asks for it.",
        5: "2. The home signs the form.",
    }

    def listed():
        with document_pages_scope(lambda _path: pages):
            return [
                n
                for rule, n in _found(pages[5], f"{base}/page-5")
                if rule == "rhode-island-rule/list-label"
            ]

    assert listed() == []
    pages[4] = "The office reads it."
    assert listed() == ["2"]


@pytest.mark.parametrize(
    ("one", "other"),
    [
        ("one (1) month", "three (3) months"),
        ("two (2) years", "ten (10) years"),
        ("twelve (12) months", "twenty-four (24) months"),
        (
            "three hundred twenty-seven dollars ($327.00)",
            "four hundred and forty-nine dollars ($449.00)",
        ),
        ("one thousand dollars ($1,000)", "two million dollars ($2,000,000)"),
        ("thirteen (13) weeks", "ninety (90) weeks"),
        ("five months", "eleven months"),
    ],
)
def test_one_sentence_with_amounts_in_words_shows_that_the_numbers_are_keys(one, other):
    source = "A. Time Out 1. The person is out for {}. 2. The person is out for {}."
    assert _listed(source.format(one, other)) == []
    assert _listed(source.format(one, f"{other} of pay")) == ["1", "2"]
    source = "A. Time Out 1. {} are lost for good. 2. {} are lost for good."
    assert _listed(source.format(one.capitalize(), other.capitalize())) == []
