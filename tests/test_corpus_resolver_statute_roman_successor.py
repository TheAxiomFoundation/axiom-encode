"""US Code letter boundaries after nested Roman clauses."""

from pathlib import Path

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from axiom_encode.corpus_resolver import (
    CorpusSourceSliceError,
    resolve_local_corpus_source,
)
from tests.test_corpus_resolver import _release, _scope, _write_rows, _write_selector

SECTION = "us/statute/7/9999"
ROMANS = "i ii iii iv v vi vii viii ix x xi xii".split()


def _statute(root: Path, body: str):
    version = "2026-01-01-statute-successor"
    _write_selector(root, [_scope(version)])
    _write_rows(root, version, [{"citation_path": SECTION, "body": body}])
    release = _release(root)

    def paragraph(path: str) -> str:
        return resolve_local_corpus_source(f"{SECTION}/{path}", release).body

    return paragraph


@pytest.mark.parametrize("target", ["b", "c"])
def test_statute_boundary_after_ii(tmp_path, target):
    spans = {
        "b": "(b) Previous.\n\n(1) Child.\n\n(A) Subparagraph.\n\n(i) First.\n\n(ii) Second.",
        "c": "(c) Target.\n\n(1) Target child.",
        "d": "(d) Following.",
    }
    paragraph = _statute(tmp_path, "\n\n".join(spans.values()))
    assert paragraph(target) == spans[target]


@pytest.mark.parametrize("previous, target", ["bc", "cd", "hi", "uv", "wx", "kl", "lm"])
def test_statute_roman_ambiguous_successor(tmp_path, previous, target):
    expected = f"({target}) Target paragraph.\n\n(1) Target child."
    body = (
        f"({previous}) Previous paragraph.\n\n(1) Nested paragraph.\n\n"
        "(A) Subparagraph.\n\n(i) First clause.\n\n(ii) Second clause.\n\n"
        f"{expected}\n\n({chr(ord(target) + 1)}) Following paragraph."
    )
    assert _statute(tmp_path, body)(target) == expected


@pytest.mark.parametrize(
    "prefix, previous, target, child, following",
    [
        ("", "c", "d", "1", "e"),
        ("(a) Subsection.\n\n(1) Paragraph.\n\n", "C", "D", "i", "E"),
    ],
    ids=["statute-to-d", "upper-D"],
)
def test_statute_successor_after_one_roman(
    tmp_path, prefix, previous, target, child, following
):
    path = "a/1/" if prefix else ""
    nested = (
        "(i) Clause.\n\n(I) Subclause."
        if prefix
        else "(1) Child.\n\n(A) A.\n\n(i) Clause."
    )
    before = f"({previous}) Previous.\n\n{nested}"
    expected = f"({target}) Target paragraph.\n\n({child}) Target child."
    paragraph = _statute(
        tmp_path, f"{prefix}{before}\n\n{expected}\n\n({following}) Following."
    )
    assert paragraph(path + target) == expected
    assert paragraph(path + previous) == before


@pytest.mark.parametrize(
    "previous, clauses, token, expected, following",
    [
        (
            "b",
            "(xcix) Ninety-nine.",
            "c",
            "(c) One hundred.",
            "(ci) One hundred one.\n\n(d) Next.",
        ),
        (
            "u",
            "(i) First.\n\n(ii) Second.",
            "v",
            "(v) Fifth.",
            "(vi) Sixth.\n\n(w) Next.",
        ),
        ("w", "(ix) Ninth.", "x", "(x) Tenth.", "(y) Next."),
        ("a", "(ii) Second.", "c", "(c) One hundred.", "(b) Next."),
    ],
    ids=["contiguous-c", "skipped-v", "contiguous-x", "non-successor-c"],
)
def test_statute_keeps_genuine_roman_list(
    tmp_path, previous, clauses, token, expected, following
):
    body = f"({previous}) Parent.\n\n(1) Child.\n\n(A) A.\n\n{clauses}\n\n{expected}\n\n{following}"
    paragraph = _statute(tmp_path, body)
    assert paragraph(f"{previous}/1/A/{token}") == expected
    assert expected in paragraph(previous)
    with pytest.raises(CorpusSourceSliceError, match="missing structural marker"):
        paragraph(token)


@pytest.mark.parametrize(
    "text",
    [
        "Fifth. (1) A reference, not a child.",
        "Roman (closed)",
        "See paragraph\n(1) for details.\n",
    ],
    ids=["inline-reference", "closed-parenthesis", "wrapped-number"],
)
def test_statute_keeps_v_with_later_vi(tmp_path, text):
    expected = (
        "(u) U.\n(1) N.\n(A) A.\n(i) First.\n(ii) Second.\n"
        f"(v) {text}\n(vi) Continuation."
    )
    paragraph = _statute(tmp_path, f"{expected}\n(w) W.")
    assert paragraph("u") == expected
    with pytest.raises(CorpusSourceSliceError):
        paragraph("v")


def test_statute_inline_child_needs_sibling_before_successor(tmp_path):
    body = (
        "(b) Deductions from income (1) Numeric child.\n\n(A) A.\n\n(ii) Roman.\n\n"
        "(c) New subsection.\n\n(2) Child of c."
    )
    paragraph = _statute(tmp_path, body)
    with pytest.raises(CorpusSourceSliceError):
        paragraph("b/1")


BEFORE_C = "(b) Previous.\n(1) Child.\n(A) Subparagraph.\n(ii) Roman.\n"


def test_statute_keeps_wrapped_reference_in_successor(tmp_path):
    expected = "(c) See paragraph\n(d) for details."
    paragraph = _statute(tmp_path, f"{BEFORE_C}{expected}\n\n(e) Following.")
    assert paragraph("c") == expected


@pytest.mark.parametrize(
    "target, tail",
    [
        ("c", "(c) Target (unclosed prose.\n(d) Following."),
        ("e", "(c) C.\n(1) N.\n(e) E (open\n(f) F."),
        ("c", "(c) Target (closed)\n(d) Plausible ending."),
        (
            "c",
            "(c) Target (closed)\n(d) Plausible ending.\n(e) Later accepted boundary.",
        ),
        ("c/1", "(c) Recovered.\n(1) Target child (unclosed prose.\n(d) Following."),
        ("c", "(c) Target.\n(i) First clause.\n(ii) Second clause.\n(d) Following."),
    ],
    ids=[
        "unclosed",
        "later-target",
        "vetoed-end",
        "vetoed-before-e",
        "descendant",
        "roman-child-read-as-i",
    ],
)
def test_statute_rejects_uncertain_end_after_successor(tmp_path, target, tail):
    paragraph = _statute(tmp_path, BEFORE_C + tail)
    with pytest.raises(CorpusSourceSliceError):
        paragraph(target)


@pytest.mark.parametrize(
    "later", ["", " (unclosed later prose"], ids=["balanced", "unclosed-later"]
)
def test_statute_recovers_bounded_successor(tmp_path, later):
    expected = "(c) Target (closed prose)."
    paragraph = _statute(tmp_path, f"{BEFORE_C}{expected}\n(d) Following{later}.")
    assert paragraph("c") == expected


ROMAN_LIST = (
    "(i) In general .— Except as provided in clause (ii), one acts. "
    "(ii) Exception .— Another acts."
)


@pytest.mark.parametrize(
    "target, body",
    [
        ("f", f"(e) E.\n\n(f) Frequency of reporting.— {ROMAN_LIST}\n\n(j) J."),
        (
            "f",
            "(e) E.\n\n(f) F (1) (A) First rule. (B) Second rule. "
            f"(C) Frequency of reporting.— {ROMAN_LIST}\n\n(g) G.",
        ),
        ("h", f"(g) G.\n\n(h) Frequency of reporting.— {ROMAN_LIST}\n\n(j) J."),
        (
            "h/1/B",
            "(h) H.\n\n(1) One who—\n\n(A) meets a test,\n\n"
            "(B) (i) meets a second test, and (ii) of the schedule,\n\n"
            "(C) is paid.\n\n(i) I.",
        ),
    ],
    ids=["skipped-letters", "skipped-letters-nested", "mid-line-in-h", "adjacent-in-h"],
)
def test_statute_refuses_to_end_at_a_possible_roman_list(tmp_path, target, body):
    with pytest.raises(CorpusSourceSliceError, match="may start a Roman list"):
        _statute(tmp_path, body)(target)


@pytest.mark.parametrize("letter", ["f", "h"])
def test_statute_keeps_paired_headings(tmp_path, letter):
    expected = f"({letter}) Frequency of reporting.— {ROMAN_LIST}"
    following = chr(ord(letter) + 1)
    body = f"({chr(ord(letter) - 1)}) Previous.\n\n{expected}\n\n({following}) Next."
    assert _statute(tmp_path, body)(letter) == expected


def test_statute_refuses_second_possible_list_at_boundary(tmp_path):
    body = f"(g) G.\n\n(h) Filing dates.— {ROMAN_LIST}\n\n(i) First.\n(ii) Second."
    with pytest.raises(CorpusSourceSliceError):
        _statute(tmp_path, body)("h")


@pytest.mark.parametrize("join", [", and", "; or"])
def test_statute_keeps_parallel_adjacent_items(tmp_path, join):
    expected = f"(B) (i) meets a second test{join} (ii) meets a third,"
    body = (
        "(h) H.\n\n(1) One who—\n\n(A) meets a test,\n\n"
        f"{expected}\n\n(C) is paid.\n\n(i) I."
    )
    assert _statute(tmp_path, body)("h/1/B") == expected


@pytest.mark.parametrize(
    "items",
    [
        ROMAN_LIST.split(" (ii) Exception")[0],
        ROMAN_LIST.replace(" (ii) Exception", " See clause\n(ii) Exception"),
        ROMAN_LIST.replace("one acts", "one acts (g) in secret"),
        ROMAN_LIST.replace("one acts", "one acts (I) first"),
        ROMAN_LIST.replace("one acts", "one acts (1) first"),
        ROMAN_LIST.replace("one acts", "one acts (ii) twice"),
        ROMAN_LIST.replace("Another acts", "See paragraph\n(g) for details"),
        ROMAN_LIST.replace("Another acts", "Another acts (g) too"),
        ROMAN_LIST.replace("Another acts", "Another acts (unclosed"),
        ROMAN_LIST.replace("Exception .—", "of this section"),
        ROMAN_LIST.replace("Another acts", "Another acts (iii) later"),
    ],
)
def test_statute_refuses_uncertain_heading_list(tmp_path, items):
    body = f"(e) E.\n\n(f) Frequency of reporting.— {items}\n\n(g) G."
    with pytest.raises(CorpusSourceSliceError):
        _statute(tmp_path, body)("f")


@pytest.mark.parametrize(
    "items",
    [
        "(i) files, and (ii) of this title,",
        "(i) files under clause (ii) only,",
        "(i) see paragraph one, and (ii) see paragraph two,",
    ],
)
def test_statute_refuses_adjacent_reference(tmp_path, items):
    body = f"(h) H.\n\n(1) One who—\n\n(B) {items}\n\n(C) is paid."
    with pytest.raises(CorpusSourceSliceError):
        _statute(tmp_path, body)("h/1/B")


@pytest.mark.parametrize("letter", "bcdef")
def test_statute_refuses_dash_without_parent_heading(tmp_path, letter):
    following = chr(ord(letter) + 1)
    body = f"({letter}) One who—\n{ROMAN_LIST}\n\n({following}) Next."
    with pytest.raises(CorpusSourceSliceError):
        _statute(tmp_path, body)(letter)


def test_statute_still_ends_h_at_line_start_i(tmp_path):
    expected = "(h) H.\n\n(1) One.\n\n(2) Two."
    paragraph = _statute(tmp_path, f"{expected}\n\n(i) I.\n\n(1) One.\n\n(j) J.")
    assert paragraph("h") == expected
    assert paragraph("i") == "(i) I.\n\n(1) One."


def test_statute_accepts_unambiguous_skip_after_successor(tmp_path):
    paragraph = _statute(tmp_path, f"{BEFORE_C}(c) Target.\n(e) Paragraph d is gone.")
    assert paragraph("c") == "(c) Target."


@st.composite
def _statute_outlines(draw):
    letters = draw(st.sampled_from(("abcd", "klmn", "uvw", "wxy", "ghij")))
    letters = letters[: draw(st.integers(1, len(letters)))]
    levels = ("12", "ABC", ROMANS[:4], ("I", "II"))
    spans = {}

    def render(path):
        parts = [f"({path[-1]}) Paragraph {'/'.join(path)}."]
        if len(path) <= len(levels):
            children = levels[len(path) - 1]
            count = draw(st.integers(0, len(children)))
            # Exclude ambiguous lone (i) under (h) and contiguous (iv)/(v).
            if path[0] == "h" and children == ROMANS[:4] and count:
                count = max(count, 2)
            if path[0] == "h" and path[-1] == "i":
                count = 0
            if path[0] == "u" and "v" in letters and children == ROMANS[:4]:
                count = min(count, 3)
            parts.extend(render((*path, child)) for child in children[:count])
        spans["/".join(path)] = "\n\n".join(parts)
        return spans["/".join(path)]

    return "\n\n".join(render((letter,)) for letter in letters), spans


@settings(max_examples=50, deadline=None, database=None, derandomize=True)
@example(
    outline=(
        "(k) K.\n\n(1) N.\n\n(A) A.\n\n(i) I.\n\n(l) L.",
        {"k/1/A": "(A) A.\n\n(i) I."},
    )
)
@given(outline=_statute_outlines())
def test_statute_generated_slices_match_rendered_spans(tmp_path_factory, outline):
    body, spans = outline
    paragraph = _statute(tmp_path_factory.mktemp("outline"), body)
    for path, span in spans.items():
        try:
            actual = paragraph(path)
        except CorpusSourceSliceError:
            continue
        assert actual == span, path


@settings(max_examples=50, deadline=None, database=None, derandomize=True)
@example(target="c", numbers=1, romans=2, separator="\n")
@given(
    target=st.sampled_from(tuple("cdlmvx")),
    numbers=st.integers(1, 3),
    romans=st.integers(1, 3),
    separator=st.sampled_from(("\n", "\n\n", "\n \n")),
)
def test_statute_successors_partition_section(
    tmp_path_factory, target, numbers, romans, separator
):
    spans = {}
    for letter in (chr(ord(target) - 1), target, chr(ord(target) + 1)):
        parts = [f"({letter}) Paragraph {letter}."]
        for number in range(1, numbers + 1):
            parts.extend([f"({number}) Child.", "(A) Subparagraph."])
            parts.extend(f"({token}) Clause." for token in ROMANS[:romans])
        spans[letter] = separator.join(parts)
    paragraph = _statute(
        tmp_path_factory.mktemp("partition"), separator.join(spans.values())
    )
    for letter, span in spans.items():
        assert paragraph(letter) == span


@pytest.mark.parametrize("length", range(1, 13))
def test_statute_contiguous_roman_list_stays_nested(tmp_path, length):
    for letter in "bkuw":
        clauses = [f"({token}) Clause {token}." for token in ROMANS[:length]]
        expected = "\n\n".join(
            [f"({letter}) Parent.", "(1) Child.", "(A) A.", *clauses]
        )
        following = "e" if letter == "b" else "y"
        paragraph = _statute(
            tmp_path / letter, f"{expected}\n\n({following}) Following."
        )
        assert paragraph(letter) == expected
        for token, clause in zip(ROMANS[:length], clauses, strict=True):
            assert paragraph(f"{letter}/1/A/{token}") == clause
