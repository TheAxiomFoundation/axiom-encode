"""Subsections and paragraphs of the U.S. Code whose clauses have subclauses (#2874).

The address says at which level the labels of a stored unit begin:
``us/statute/20/9999/z`` lists paragraphs and ``.../z/1`` subparagraphs. All text is made
up, except the public law text of the fixture for 42 U.S.C. 1396a(xx).
"""

from __future__ import annotations

import functools
import hashlib
import itertools
from pathlib import Path

import pytest

from axiom_encode.harness import source_completeness
from axiom_encode.harness.leaf_paragraph_roman import us_code_upper_unit_items
from axiom_encode.harness.source_completeness import (
    analyze_complete_source_unit,
    recognize_source_structure,
)
from axiom_encode.harness.validator_pipeline import (
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)

SUBSECTION = "us/statute/20/9999/z"
PARAGRAPH = f"{SUBSECTION}/1"
FIXTURES = Path(__file__).parent / "fixtures" / "source_completeness"

PARTS = """\
A borrower gets a grant if the borrower—
(A) is a student, or
(B) is a parent who—
(i) has a child at the school, or
(ii) has no child at the school, if—
(I) the parent lives in the district,
(II) the parent works at the school, and
(III) the parent is not a student.
For purposes of clause (ii), a district is a school district.
(C) Limit No grant is made to a parent who—
(i) is abroad, or
(ii) is in default."""
PLACES = "a b b/i b/ii b/ii/i b/ii/ii b/ii/iii c c/i c/ii".split()


def _paths(text: str, unit: str) -> list[str]:
    return [
        "/".join(branch.path)
        for branch in recognize_source_structure(text, corpus_citation_path=unit)
        if branch.label.startswith("(")
    ]


def _keeps_the_earlier_reading(monkeypatch, text: str, unit: str) -> bool:
    read = _paths(text, unit)
    with monkeypatch.context() as patch:
        patch.setattr(source_completeness, "us_code_upper_unit_items", lambda *_: ())
        return read == _paths(text, unit)


# -- the places ---------------------------------------------------------------


@pytest.mark.parametrize(
    "unit", [PARAGRAPH, "us/statute/38/9999/4", "us/statute/42/9999w\u20134/bb/3"]
)
def test_each_label_of_a_paragraph_is_read_at_its_place(unit):
    assert _paths(PARTS, unit) == PLACES
    branches = recognize_source_structure(PARTS, corpus_citation_path=unit)
    texts = {"/".join(branch.path): branch.text for branch in branches}
    assert texts["b/ii/ii"] == "(II) the parent works at the school, and"
    assert texts["b/ii"].startswith("(ii) has no child at the school, if—\n(I)")
    assert texts["b"].endswith("a school district.")


def test_each_label_of_a_subsection_is_read_at_its_place():
    text = f"(1) Grants {PARTS}\n(2) Loans A loan bears no interest."
    places = ["1", *(f"1/{place}" for place in PLACES), "2"]
    assert _paths(text, SUBSECTION) == places
    for branch in recognize_source_structure(text, corpus_citation_path=SUBSECTION):
        # The kinds of the reading that an outline's own text proves.
        assert branch.kind == ("paragraph" if len(branch.path) == 1 else "letter")


def test_the_address_alone_gives_the_official_places_of_1396a_xx(monkeypatch):
    monkeypatch.setattr(source_completeness, "_US_CODE_OUTLINE_RECORDS", ())
    text = (FIXTURES / "usc_42_1396a_xx_body.txt").read_bytes().decode()
    places = (FIXTURES / "usc_42_1396a_xx_olrc_paths.txt").read_text().split()
    assert len(places) == 111
    assert _paths(text, "us/statute/42/1396a/xx") == places


LEVELS = [
    ("1", "2", "3", "4"),
    ("A", "B", "C", "D"),
    ("i", "ii", "iii", "iv"),
    ("I", "II", "III", "IV"),
    ("aa", "bb", "cc", "dd"),
    ("AA", "BB", "CC", "DD"),
]


def _outline(seed: int, top: int) -> tuple[str, list[str]]:
    """A made-up outline and its places. Each list has two to four entries."""

    drawn = itertools.count()
    lines, places = ["The rule is—"], []

    def draw(limit: int) -> int:
        text = f"{seed}/{next(drawn)}"
        return hashlib.sha256(text.encode()).digest()[0] % limit

    def write(level: int, above: tuple[str, ...]) -> None:
        for label in LEVELS[level][: 2 + draw(3)]:
            place = (*above, label)
            places.append("/".join(place).lower())
            lines.append(f"({label}) part {len(places)} holds")
            # The first way down holds every level, so there is a subclause.
            first = len(places) == len(place)
            if level + 1 < len(LEVELS) and (first or draw(4) == 0):
                write(level + 1, place)

    write(top, ())
    return "\n".join(lines), places


@pytest.mark.parametrize("seed", range(40))
@pytest.mark.parametrize(("unit", "top"), [(SUBSECTION, 0), (PARAGRAPH, 1)])
def test_an_outline_comes_back_as_it_was_written(seed, unit, top):
    text, places = _outline(seed, top)
    assert _paths(text, unit) == places


# -- what keeps the earlier reading -------------------------------------------


@pytest.mark.parametrize(
    ("old", "new"),
    [
        # A label that is skipped, stands twice, is alone, bracketed or attached.
        ("(II) the parent works", "(IV) the parent works"),
        ("(C) Limit", "(D) Limit"),
        ("(C) Limit", "(B) Limit"),
        ("(C) Limit", "[(C) Repealed.]\n(D) Limit"),
        ("(C) Limit", "(C)(1) Limit"),
        ("\n(ii) is in default.", ""),
        # A sentence without a label may close (B) before the list of (I) and (II).
        ("if—\n(I)", "or is a teacher.\nThe parent is a person who—\n(I)"),
        # A reference that wrapped onto a new line.
        ("(C) Limit", "The grant is that of subparagraph\n(C) Limit"),
    ],
)
def test_a_label_without_its_place_keeps_the_earlier_reading(monkeypatch, old, new):
    assert PARTS.count(old) == 1
    text = PARTS.replace(old, new)
    assert us_code_upper_unit_items(text, PARAGRAPH) == ()
    assert _keeps_the_earlier_reading(monkeypatch, text, PARAGRAPH)


@pytest.mark.parametrize(
    "after_h",
    [
        "(i) one, and\n(ii) two, if—\n(I) a, or\n(II) b.",
        "(I) the duty I, and\n(J) the duty J.",
    ],
)
def test_a_capital_i_after_h_keeps_the_earlier_reading(monkeypatch, after_h):
    # (I) can be the first subclause or the letter after (H).
    letters = "".join(f"({x}) the duty {x},\n" for x in "ABCDEFGH")
    text = f"The duties are—\n{letters}{after_h}"
    assert us_code_upper_unit_items(text, PARAGRAPH) == ()
    assert _keeps_the_earlier_reading(monkeypatch, text, PARAGRAPH)


def test_a_unit_without_subclauses_keeps_the_earlier_reading(monkeypatch):
    start, stop = PARTS.index(", if—\n(I)"), PARTS.index("\n(C) Limit")
    paragraph = f"{PARTS[:start]}.{PARTS[stop:]}"
    subsection = f"(1) Grants {paragraph}\n(2) Loans A loan bears no interest."
    for text, unit in ((paragraph, PARAGRAPH), (subsection, SUBSECTION)):
        assert us_code_upper_unit_items(text, unit) == ()
        assert _keeps_the_earlier_reading(monkeypatch, text, unit)


def test_a_label_inside_a_line_is_not_lost(monkeypatch):
    text = f"{PARTS} (D) Loans A loan bears no interest."
    assert len(us_code_upper_unit_items(text, PARAGRAPH)) == len(PLACES)
    assert "d" in _paths(text, PARAGRAPH)
    assert _keeps_the_earlier_reading(monkeypatch, text, PARAGRAPH)


def test_a_list_with_other_labels_below_a_subclause_is_kept():
    works = "(II) the parent works at the school, and"
    text = PARTS.replace(works, f"{works}\na) teaches, or\nb) cooks, and")
    read = recognize_source_structure(text, corpus_citation_path=PARAGRAPH)
    bare = {
        branch.label: branch.path for branch in read if branch.label in ("a)", "b)")
    }
    assert bare == {"a)": ("b", "ii", "ii", "a"), "b)": ("b", "ii", "ii", "b")}


@pytest.mark.parametrize(
    "unit",
    [
        "us/statute/20/9999",
        "us/statute/20/9999/Z",
        "us/statute/20/9999/zy/1",
        "us/statute/20/9999/z/0",
        "us/statute/20/9999/z/1/A",
        "us/statute/20/9999/1/2",
        "us/regulation/20/9999/1/z/1",
        "us-co/statute/20/9999/z/1",
        "uk/statute/20/9999/z/1",
        "",
    ],
)
def test_another_address_opens_nothing(unit):
    assert us_code_upper_unit_items(PARTS, unit) == ()


# -- the findings -------------------------------------------------------------

ABOVE = "(B) (B)(ii) (C)".split()
PRINTED = "(A) (B)(i) (B)(ii)(I) (B)(ii)(II) (B)(ii)(III) (C)(i) (C)(ii)".split()


def _missed(*cited: str) -> list[str]:
    """What the check says of the parts that a file with these citations misses."""

    target = "us:statutes/20/9999/z/1"
    rules = "".join(
        f"""\
  - name: rule_{number}
    kind: derived
    dtype: Judgment
    source: 20 U.S.C. 9999(z)(1){place}
    versions:
      - effective_from: '2026-01-01'
        formula: is_student
"""
        for number, place in enumerate(cited)
    )
    case = {
        "name": "student",
        "period": "2026-01",
        "input": {f"{target}#input.is_student": True},
        "output": {f"{target}#rule_{n}": "holds" for n in range(len(cited))},
    }
    result = analyze_complete_source_unit(
        f"""format: rulespec/v1
module:
  source_verification:
    corpus_citation_path: {PARAGRAPH}
rules:
{rules}""",
        PARTS,
        corpus_citation_path=PARAGRAPH,
        test_cases=[case],
        extract_numeric_occurrences=functools.partial(
            extract_typed_numeric_inventory_occurrences_from_text, profile="en-US"
        ),
        extract_numeric_grounding_occurrences=functools.partial(
            extract_typed_numeric_occurrences_from_text, profile="en-US"
        ),
        extract_named_scalars=extract_named_scalar_occurrences,
        numeric_value_is_grounded=numeric_value_is_grounded,
    )
    return [str(x) for x in result.issues if "neither encoded nor" in str(x)]


def test_a_file_that_cites_the_printed_places_misses_nothing():
    assert _missed(*ABOVE, *PRINTED) == []


@pytest.mark.parametrize("left_out", PRINTED[2:5])
def test_a_finding_names_the_printed_place_of_a_subclause(left_out):
    cited = [place for place in PRINTED if place != left_out]
    [finding] = _missed(*ABOVE, *cited)
    assert f"at provision {left_out} of {PARAGRAPH} is neither" in finding
    assert f"write `20 U.S.C. 9999(z)(1){left_out.lower()}`" in finding


def test_a_citation_beside_the_subparagraphs_covers_no_subclause():
    cited = [place for place in PRINTED if place != "(B)(ii)(I)"]
    assert len(_missed("(I)", "(i)", *ABOVE, *cited)) == 1
