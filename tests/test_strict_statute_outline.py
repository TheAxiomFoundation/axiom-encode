"""Statute outlines whose upper-case roman items have only one reading (#2874).

All statute text here is made up, except the signed 42 U.S.C. 1396a(xx) body and
the 19 U.S.C. 1401a(h)(4) row, which tests/test_parenthesized_outline_us_code_levels.py
already holds.
"""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from axiom_encode.harness import source_completeness
from axiom_encode.harness.source_completeness import recognize_source_structure
from axiom_encode.harness.strict_statute_outline import strict_statute_outline

from . import test_parenthesized_outline_us_code_levels as us_code_levels

USC = "us/statute/26/36B/g"
COLORADO = "us-co/statute/39/39-22-104"

ISSUE_USC = "(1) One.\n(A) Up a.\n(i) clause one.\n(I) sub one.\n(II) sub two.\n(ii) clause two."
ISSUE_USC_PATHS = ["1", "1/a", "1/a/i", "1/a/i/i", "1/a/i/ii", "1/a/ii"]


def _paths(text: str, citation: str = USC) -> list[str]:
    return [
        "/".join(branch.path)
        for branch in recognize_source_structure(text, corpus_citation_path=citation)
    ]


def _strict_paths(text: str, citation: str = USC) -> list[str]:
    return ["/".join(label.path) for label in strict_statute_outline(text, citation)]


def _general_paths(text: str, citation: str) -> list[str]:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(source_completeness, "strict_statute_outline", lambda *_: ())
        return _paths(text, citation)


def test_us_code_subclauses_nest_under_their_clause():
    assert _paths(ISSUE_USC) == ISSUE_USC_PATHS


def test_a_leading_subsection_line_keeps_every_level():
    assert _paths("(a) Lead.\n" + ISSUE_USC) == [
        "a",
        *(f"a/{path}" for path in ISSUE_USC_PATHS),
    ]


def test_colorado_roman_items_after_letters_stay_beside_the_first_ones():
    text = (
        "(1) One.\n(a) Let a.\n(I) First.\n(II) Second.\n(A) Up a.\n(B) Up b.\n"
        "(III) Third.\n(IV) Fourth.\n(b) Let b.\n(2) Two."
    )
    assert _paths(text, COLORADO) == [
        "1",
        "1/a",
        "1/a/i",
        "1/a/ii",
        "1/a/ii/a",
        "1/a/ii/b",
        "1/a/iii",
        "1/a/iv",
        "1/b",
        "2",
    ]


def test_branch_spans_hold_their_children():
    branches = {
        "/".join(branch.path): branch
        for branch in recognize_source_structure(ISSUE_USC, corpus_citation_path=USC)
    }
    assert branches["1/a/i"].text.endswith("(II) sub two.")
    assert branches["1/a/i/ii"].text == "(II) sub two."
    assert branches["1/a/ii"].text == "(ii) clause two."


def test_the_signed_1396a_xx_body_reads_as_its_official_paths():
    assert (
        _strict_paths(us_code_levels._signed_body(), "us/statute/42/1396a/xx")
        == us_code_levels._olrc_paths()
    )


@pytest.mark.parametrize(
    "name",
    [
        "round 4 bare-letter list under (aa)",
        "round 4 wrapped citation after a colon",
        "19 USC 1401a(h)(4)",
        "12 USC 1463(e)(3)(B)",
        "(aa) after (z)",
        "Colorado (ee)(I)",
    ],
)
def test_the_regression_inputs_of_2366_keep_their_reading(name):
    text, citation = us_code_levels._READ_DIFFERENTLY_IF_LISTED[name]
    assert _strict_paths(text, citation) == []
    assert _paths(text, citation) == _general_paths(text, citation)


@pytest.mark.parametrize(
    "name",
    [
        "attached chains",
        "items after subclause (II), then clause (ii)",
        "item (ii) after (hh), then clause (ii)",
    ],
)
def test_the_other_inputs_of_2366_read_as_if_listed(name):
    text, citation = us_code_levels._READ_DIFFERENTLY_IF_LISTED[name]
    assert _paths(text, citation) != _general_paths(text, citation)
    with us_code_levels._listing(us_code_levels._record(text, citation)):
        listed = us_code_levels._reading(text, citation)
    assert us_code_levels._reading(text, citation) == listed


@pytest.mark.parametrize("name", sorted(us_code_levels._READ_THE_SAME_IF_LISTED))
def test_the_ambiguous_inputs_of_2366_keep_their_reading(name):
    text, citation = us_code_levels._READ_THE_SAME_IF_LISTED[name]
    assert _strict_paths(text, citation) == []


def _clause(*lines: str) -> str:
    # A lone (i) is refused for itself, so each case gets a clause (ii).
    if not any(line.startswith("(ii)") for line in lines):
        lines = (*lines, "(ii) clause two.")
    return "(1) One.\n(A) Up a.\n" + "\n".join(lines) + "\n(B) Up b.\n(2) Two."


SUBCLAUSES = ("(I) sub one;", "(II) sub two.")

REFUSED = {
    "unlabelled line before the list": _clause(
        "(i) clause one.", "(ii) clause two.", "Such term excludes—", *SUBCLAUSES
    ),
    "clause (ii) inside a line": _clause(
        "(i) one;", "(ii) two; and (iii) three that includes—", *SUBCLAUSES
    ),
    "subclause (III) after a number": _clause(
        "(i) clause one—", "(I) sub one;", "(II) at most 30 (III) sub three."
    ),
    "bare letter list": _clause("(i) clause one—", *SUBCLAUSES, "a) other list."),
    "decimal label": _clause("(i) clause one—", *SUBCLAUSES, "(1.5) inserted."),
    "marker glued to a word": _clause(
        "(i) clause one—", *SUBCLAUSES, "(ii) two.", "(iii)clause three."
    ),
    "wrapped reference": _clause(
        "(i) clause one applies under subclause", "(I) sub one;", "(II) sub two."
    ),
    "reference after a colon": _clause(
        "(i) see the following:", "(I) of section 5.", "(II) of section 6."
    ),
    "double quotes": _clause(
        "(i) the notice states “the “terms” are:",
        "(I) sub one;",
        "(II) sub two” in print.",
    ),
    "straight quotes": _clause('(i) the notice states "the terms are:', *SUBCLAUSES),
    "skipped level": "(1) One.\n(A) Up a—\n(I) sub one;\n(II) sub two.\n(2) Two.",
    "skipped label": _clause("(i) clause one—", *SUBCLAUSES, "(IV) sub four."),
    "list that starts late": _clause("(i) clause one—", "(II) two;", "(III) three."),
    "inline items that skip a level": ISSUE_USC
    + "\n(2) Exceptions.—(I) Not x. (II) Not y.\n(3) End.",
    "two provisions with one label": "(a) Rule.\n(1) One.\n(A) Up.\n(i) c—\n"
    "(I) sub one; or\n(II) sub two.\n(ii) d.\n"
    + "".join(f"({letter}) Rule.\n" for letter in "bcdefgh")
    + "(1) One.\n(2) Two shall—\n(A) x; and\n(B) y.\n"
    "(i) Reports.\n(i) Study.\n(j) End.",
    "doubled letters after (z)": "".join(
        f"({letter}) Rule.\n" for letter in "abcdefghijklmnopqrstuvwxyz"
    )
    + "(1) One.\n(A) Up a.\n(i) one.\n(ii) two—\n(I) x; or\n(II) y.\n"
    "(aa) Guam.\n(bb) Year.",
    "wrapped reference after a comma": _clause(
        "(i) clause one—", "(I) one;", "(II) meets clause (i)(I), or", "(III) if so."
    ),
    "wrapped section number": _clause(
        "(i) clause one—", "(I) one;", "(II) meets section 12, or", "(III) if so."
    ),
    "repealed range": _clause("(i) one—", "(I) one.", "(II) to (IV) Repealed."),
    "spaced label": _clause(
        "(i) clause one—", *SUBCLAUSES, "(ii) two.", "( iii ) three."
    ),
    "carriage returns": ISSUE_USC.replace("\n", "\r\n"),
    "line separators": ISSUE_USC.replace("\n", "\u2028"),
}


@pytest.mark.parametrize("name", sorted(REFUSED))
def test_a_text_with_a_doubtful_marker_is_not_read(name):
    text = REFUSED[name]
    assert _strict_paths(text) == []
    assert _paths(text) == _general_paths(text, USC)


def test_two_possible_readings_are_not_read():
    # The last (I) could be the letter after (H) or a subclause of (H)(ii).
    letters = "".join(f"({letter}) Duty.\n" for letter in "ABCDEFG")
    text = (
        "(1) One.\n(A) Up a.\n(i) x.\n(I) s.\n(II) t.\n(ii) y.\n(2) Two.\n"
        + letters
        + "(H) Duty.\n(i) Clause.\n(ii) Clause.\n(I) Which?"
    )
    assert _strict_paths(text) == []
    assert _strict_paths(text.replace("(I) Which?", "(I) Sub.\n(II) Sub.")) != []


@pytest.mark.parametrize(
    "citation",
    ["", "us/regulation/42/435/558", "us-wy/statute/39/39-15-101", "nz/statute/x"],
)
def test_other_citation_paths_are_not_read(citation):
    assert _strict_paths(ISSUE_USC, citation) == []


def test_a_body_that_starts_below_a_paragraph_is_not_read():
    text = "(A) Up a.\n(i) one—\n(I) x;\n(II) y.\n(ii) two.\n(B) Up b."
    assert _strict_paths(text) == []


def test_a_lone_clause_is_not_read():
    text = "(1) One.\n(A) Up a.\n(i) one—\n(I) x;\n(II) y.\n(B) Up b.\n(2) Two."
    assert _strict_paths(text) == []


def test_an_outline_without_subclauses_is_not_read():
    text = _clause("(i) as in section 36(b)(1)(A)(i)(II).")
    assert _strict_paths(text) == []


def test_a_reference_inside_a_line_does_not_stop_the_reading():
    text = _clause(
        "(i) as section 36(b)(1)(A)(i)(I) and clause (ii) require—", *SUBCLAUSES
    )
    assert "1/a/i/ii" in _strict_paths(text)


USC_LEVELS = (
    "abc",
    "123",
    "ABC",
    ("i", "ii", "iii"),
    ("I", "II", "III"),
    ("aa", "bb", "cc"),
    ("AA", "BB", "CC"),
)


@st.composite
def _outlines(draw):
    first = draw(st.sampled_from((0, 1)))
    lines: list[str] = []
    paths: list[str] = []

    def render(level: int, parent: tuple[str, ...]) -> None:
        for index in range(draw(st.integers(2, 3))):
            label = USC_LEVELS[level][index]
            path = (*parent, label.lower())
            paths.append("/".join(path))
            lines.append(f"({label}) Duty.")
            if level + 1 < len(USC_LEVELS) and len(lines) < 60 and draw(st.booleans()):
                render(level + 1, path)

    render(first, ())
    return "\n".join(lines), paths


@settings(max_examples=300, deadline=None, derandomize=True)
@given(_outlines())
def test_generated_outlines_read_back_or_are_not_read(outline):
    text, paths = outline
    read = _strict_paths(text)
    assert read in ([], paths)
    if "(II)" in text:
        assert read == paths
