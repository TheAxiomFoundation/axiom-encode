"""Listed Colorado sections read (I), (II) as items under a letter (#2874).

The stored text of the listed sections is not in this repository, so every text
here is made up and listed for the test.
"""

from __future__ import annotations

import contextlib
import string

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from axiom_encode.harness import coverage_index
from axiom_encode.harness import source_completeness as completeness

CITATION = "us-co/statute/39/39-1-999"
TEXT = (
    "(1) One.\n(a) Let a.\n(I) First.\n(II) Second.\n(A) Up a.\n(B) Up b.\n"
    "(III) Third.\n(IV) Fourth.\n(b) Let b.\n(2) Two."
)
NESTED = ("1 1/a 1/a/i 1/a/ii 1/a/ii/a 1/a/ii/b 1/a/iii 1/a/iv 1/b 2").split()
# Main files (III) and (IV) under (II), as the letters after (B) would be.
UNLISTED = ("1 1/a 1/a/i 1/a/ii 1/a/ii/a 1/a/ii/b 1/a/ii/iii 1/a/ii/iv 1/b 2").split()


@contextlib.contextmanager
def _listing(text: str, citation: str = CITATION):
    text = text.strip()
    digest = completeness.hashlib.sha256(text.encode()).hexdigest()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            completeness,
            "_COLORADO_OUTLINE_RECORDS",
            ((citation, digest, len(text)),),
        )
        yield


def _paths(text: str, citation: str = CITATION) -> list[str]:
    return [
        "/".join(branch.path)
        for branch in completeness.recognize_source_structure(
            text, corpus_citation_path=citation
        )
    ]


def _listed_paths(text: str) -> list[str]:
    with _listing(text):
        return _paths(text)


def test_the_list_holds_the_six_compared_sections():
    assert [
        (path, digest[:8], length)
        for path, digest, length in completeness._COLORADO_OUTLINE_RECORDS
    ] == [
        ("us-co/statute/10/10-16-104.9", "7d0c010a", 2368),
        ("us-co/statute/10/10-16-1204", "b775ed3a", 3798),
        ("us-co/statute/39/39-22-2001", "88cd5a2b", 4015),
        ("us-co/statute/39/39-22-5404", "6633a5ac", 1351),
        ("us-co/statute/39/39-31-104.5", "4b6650b9", 6876),
        ("us-co/statute/39/39-5-204", "5eb6564f", 1062),
    ]
    assert all(
        len(bytes.fromhex(digest)) == 32
        for _path, digest, _length in completeness._COLORADO_OUTLINE_RECORDS
    )


def test_a_listed_section_nests_its_roman_items():
    assert _listed_paths(TEXT) == NESTED


def test_only_the_listed_text_under_its_own_citation_reads_differently():
    assert _paths(TEXT) == UNLISTED
    with _listing(TEXT):
        assert _paths(TEXT, "us-co/statute/39/39-1-998") == UNLISTED
        assert _paths(TEXT, "us/statute/26/36B/g") == UNLISTED
        assert _paths(TEXT.replace("Two", "Too")) == UNLISTED


def test_a_section_with_one_subsection_nests_too():
    text = "(1) One.\n(a) Let a.\n(b) Let b.\n(I) First.\n(II) Second."
    assert _paths(text) == ["1", "a", "b", "i"]
    assert _listed_paths(text) == ["1", "1/a", "1/b", "1/b/i", "1/b/ii"]


def test_letters_i_and_upper_i_follow_h():
    lower = "".join(f"({letter}) Let.\n" for letter in "abcdefghij")
    upper = "".join(f"({letter}) Up.\n" for letter in "ABCDEFGHIJ")
    assert _listed_paths(f"(1) One.\n{lower}(I) First.\n{upper}(II) Second.") == [
        "1",
        *(f"1/{letter}" for letter in "abcdefghij"),
        "1/j/i",
        *(f"1/j/i/{letter}" for letter in "abcdefghij"),
        "1/j/ii",
    ]


def test_a_lower_case_letter_is_never_a_roman_item():
    # (V) would follow (IV), and (d) would follow nothing once (b), (c) is lost.
    letters = "".join(f"({letter}) Let.\n" for letter in "abcdefghijklmnopqrstu")
    text = f"(1) One.\n{letters}(I) x.\n(II) y.\n(III) z.\n(IV) w.\n(v) Let.\n(2) Two."
    assert _listed_paths(text)[-3:] == ["1/u/iv", "1/v", "2"]
    text = (
        "(1) One.\n(a) Let a.\n(I) x.\n(II) y.\n(b), (c) Repealed.\n"
        "(d) Let d.\n(I) z.\n(2) Two."
    )
    assert _listed_paths(text) == "1 1/a 1/a/i 1/a/ii 1/d 1/d/i 2".split()


def test_a_text_whose_first_subsection_is_not_seen_reads_as_before():
    text = (
        "39-1-999. Credit. (1) The credit is allowed.\n(a) Let a.\n(I) x.\n"
        "(II) y.\n(b) Let b.\n(2) Two.\n(3) Three."
    )
    unlisted = _paths(text)
    assert _listed_paths(text) == unlisted == ["a", "i", "b", "2", "3"]


def test_attached_labels_nest():
    text = "(1) (a) Let a.\n(b) (I) (A) Up a.\n(B) Up b.\n(II) Second.\n(2) Two."
    assert _listed_paths(text) == "1 1/a 1/b 1/b/i 1/b/i/a 1/b/i/b 1/b/ii 2".split()


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
def test_every_spelling_reads_alike_from_the_stored_text(newline):
    stored = "\n" + TEXT.replace("\n", newline) + newline
    with _listing(TEXT):
        branches = completeness.recognize_source_structure(
            stored, corpus_citation_path=CITATION
        )
    assert ["/".join(branch.path) for branch in branches] == NESTED
    for branch in branches:
        assert branch.text == stored[branch.start : branch.end].strip()
    assert branches[2].text == "(I) First."


def test_the_coverage_index_reads_the_listed_outline(monkeypatch):
    seen = []
    formulas = completeness._source_formula_branches

    def recording(text, *, branches, **kwargs):
        seen.append(["/".join(branch.path) for branch in branches])
        return formulas(text, branches=branches, **kwargs)

    monkeypatch.setattr(completeness, "_source_formula_branches", recording)
    coverage_index.format_coverage_index(TEXT, CITATION)
    with _listing(TEXT):
        coverage_index.format_coverage_index(TEXT, CITATION)
    assert seen == [UNLISTED, NESTED]


LEVELS = (
    [str(number) for number in range(1, 12)],
    string.ascii_lowercase[:11],
    "I II III IV V VI VII VIII IX X XI".split(),
    string.ascii_uppercase[:11],
)


@st.composite
def _outlines(draw):
    lines: list[str] = []
    paths: list[str] = []

    def render(level: int, parent: tuple[str, ...]) -> None:
        for label in LEVELS[level][: draw(st.sampled_from((1, 2, 3, 9, 11)))]:
            path = (*parent, label.lower())
            paths.append("/".join(path))
            lines.append(f"({label}) Duty.")
            if level < 3 and len(lines) < 60 and draw(st.booleans()):
                render(level + 1, path)

    render(0, ())
    return "\n".join(lines), paths


@settings(max_examples=200, deadline=None, derandomize=True)
@given(_outlines())
def test_generated_outlines_of_whole_lines_read_back(outline):
    text, paths = outline
    assert _listed_paths(text) == paths
