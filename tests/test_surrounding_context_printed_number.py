"""Ancestors that only the printed number of a row states.

Some state regulations are stored as one flat list: the paths of 006.02(G) and
006.02(G)(iii) differ by a dot, not by a path segment, so the text around the
unit was empty. The rows state the printed number. These tests pin which rows
it makes an ancestor, and the cases that look the same and are none: a section
of a code with a decimal number, a tariff code, a plain section number, and a
row of another document.
"""

import pytest

from axiom_encode.corpus_resolver import parent_citation_paths
from axiom_encode.harness import limiting_text as lt
from axiom_encode.harness import surrounding_context as sc
from axiom_encode.harness.evals import resolve_corpus_source_unit
from axiom_encode.harness.proof_validator import validate_rulespec_proofs
from tests.release_object_fixtures import bind_test_corpus_release
from tests.test_corpus_attestation_carry import _write_rows

SCOPE = ("us-xx", "regulation", "2026-01-01-snap")
CHAPTER = "us-xx/regulation/title-1/chapter-1"
UNIT = f"{CHAPTER}/006.02.g.iii"
PARENT = f"{CHAPTER}/006.02.g"
PARENT_TEXT = "Benefits continue at the same level, unless the household waives it."
UNIT_TEXT = "After a mass change this applies only when the amount is contested."
OWN_LIST = "The notice states: (1) The action; (2) The reason; and (3) The hearing."


def _row(path: str, label: str | None, body: str, **fields) -> dict:
    metadata = {} if label is None else {"section_label": label}
    return {"citation_path": path, "body": body, "metadata": metadata, **fields}


def _rows(*, parent=PARENT_TEXT, unit=UNIT_TEXT) -> list[dict]:
    return [
        _row(CHAPTER, None, ""),
        _row(f"{CHAPTER}/006", "006", "A household can appeal an action."),
        _row(f"{CHAPTER}/006.02", "006.02", "A request is made within 90 days."),
        _row(f"{CHAPTER}/006.02.f", "006.02(F)", "A sibling of the parent."),
        _row(PARENT, "006.02(G)", parent, heading="006.02(G) CONTINUATION."),
        _row(f"{PARENT}.ii", "006.02(G)(ii)", "A sibling of the unit."),
        _row(UNIT, "006.02(G)(iii)", unit),
    ]


def _release(root, rows, scope=SCOPE):
    corpus = root / "axiom-corpus"
    _write_rows(corpus, scope, rows)
    return bind_test_corpus_release(corpus, "printed-number-test", [scope])


def _context(root, rows, path=UNIT, scope=SCOPE):
    return sc.surrounding_context(path, _release(root, rows, scope))


def _given(context) -> list[str]:
    return [item.citation_path for item in context.ancestors]


def _pair(folder, upper, lower, *, segments, scope=SCOPE, upper_fields=None):
    """Two rows whose printed numbers are ``upper`` and ``lower``."""

    base = "/".join([*scope[:2], *folder.split("/")])
    paths = [f"{base}/{segment}" for segment in segments]
    return paths, [
        _row(paths[0], upper, "The rule above.", **(upper_fields or {})),
        _row(paths[1], lower, "The rule below."),
    ]


def test_the_rows_above_in_a_flat_list_are_given_outermost_first(tmp_path):
    context = _context(tmp_path, _rows())

    assert _given(context) == [f"{CHAPTER}/006", f"{CHAPTER}/006.02", PARENT]
    assert context.ancestors[-1].pieces == (PARENT_TEXT,)
    assert context.ancestors[-1].heading == "006.02(G) CONTINUATION."
    assert context.unproven == ()
    assert not any("sibling" in str(item.pieces) for item in context.ancestors)
    assert UNIT_TEXT not in context.text
    # The resolver does not use these rows: it would cut the unit out of them.
    assert PARENT not in parent_citation_paths(UNIT)


@pytest.mark.parametrize(
    ("upper", "lower", "segments"),
    [
        ("9026", "9026.3", ("9026", "9026.3")),
        ("3.606", "3.606.1", ("3.606", "3.606.1")),
        # No row for the number between them.
        ("006.02", "006.02(G)(iii)", ("006.02", "006.02.g.iii")),
    ],
)
def test_each_form_of_a_printed_step_is_read(tmp_path, upper, lower, segments):
    paths, rows = _pair("title-1/part-1", upper, lower, segments=segments)
    assert _given(_context(tmp_path, rows, paths[1])) == [paths[0]]


def test_a_path_child_of_a_numbered_row_gets_the_rows_above_both(tmp_path):
    unit = f"{PARENT}/1"
    rows = _rows(parent=f"{PARENT_TEXT}\n\nAn item.")
    context = _context(tmp_path, [*rows, _row(unit, None, "An item.")], unit)
    assert _given(context) == [f"{CHAPTER}/006", f"{CHAPTER}/006.02", PARENT]


# -- known bad: rows that look like a parent and a child ----------------------


@pytest.mark.parametrize(
    ("scope", "folder", "upper", "lower", "segments"),
    [
        pytest.param(
            ("us-ok", "regulation", "v"),
            "oac/340/50",
            "340:50-5-7",
            "340:50-5-7.1",
            ("340-50-5-7", "340-50-5-7.1"),
            id="inserted-section-of-a-code",
        ),
        pytest.param(
            ("us", "statute", "v"),
            "hts",
            "7201",
            "7201.10.00.00",
            ("7201", "7201.10.00.00"),
            id="tariff-code",
        ),
        pytest.param(
            ("us-az", "statute", "v"),
            "23",
            None,
            None,
            ("23-618", "23-618.01"),
            id="plain-section-without-a-stated-number",
        ),
        pytest.param(
            SCOPE,
            "title-1/part-1",
            None,
            None,
            ("9026", "9026.3"),
            id="only-the-path-has-a-dot",
        ),
        pytest.param(
            SCOPE,
            "title-1/part-1",
            "9025",
            "9026.3",
            ("9026", "9026.3"),
            id="the-numbers-do-not-agree",
        ),
        pytest.param(
            SCOPE,
            "title-1/part-1",
            "9026",
            "90263",
            ("9026", "9026.3"),
            id="a-longer-number-is-no-step",
        ),
        pytest.param(
            SCOPE,
            "title-1/part-1",
            "9026",
            "9026.3 and 9026.4",
            ("9026", "9026.3"),
            id="a-label-that-is-no-number",
        ),
    ],
)
def test_a_dot_alone_makes_no_ancestor(tmp_path, scope, folder, upper, lower, segments):
    paths, rows = _pair(folder, upper, lower, segments=segments, scope=scope)
    assert _context(tmp_path, rows, paths[1], scope) == sc.SurroundingContext()


def test_a_row_of_another_source_document_is_no_ancestor(tmp_path):
    rows = _rows()
    for row in rows:
        if row["citation_path"] == PARENT:
            row["source_path"] = "sources/another-document.pdf"
    assert _given(_context(tmp_path, rows)) == [f"{CHAPTER}/006", f"{CHAPTER}/006.02"]


# -- what text of an ancestor is proven ---------------------------------------


def test_the_own_list_of_an_ancestor_is_given(tmp_path):
    context = _context(tmp_path, _rows(parent=OWN_LIST))
    assert context.ancestors[-1].pieces == (OWN_LIST,)
    assert context.unproven == ()


@pytest.mark.parametrize(
    "text",
    [
        "It continues when: (i) The household asks; and (iii) The period runs.",
        "It continues when:\n(i) The household asks.",
        "The notice states: (1) The action; (2) One of these: (a) A cut.",
        "It continues when (i) the household asks and (iv) the period runs",
        "It continues: (1)(i) The household asks.",
        "It continues when\ni. The household asks",
        # The paragraph prints its full number.
        "Benefits continue. 006.02(G)(1) FIRST. The household asks.",
        "Benefits continue\n006.02 (G) (1) FIRST. The household asks.",
        "006.02(G)(1) FIRST. The household asks.",
        "006.02(G)(1) the household asks.",
        "Benefits continue\n006.02(G)(1) the household asks.",
        # Before a heading, after text without a closing mark.
        "Household composition 006.02(G)(1) FIRST. The household asks.",
        "Benefits. 5 DE Reg. 894 (10/01/01) 006.02(G)(1)(a) First. It asks.",
    ],
)
def test_text_that_can_hold_a_paragraph_without_a_row_is_not_given(tmp_path, text):
    context = _context(tmp_path, _rows(parent=text))

    assert _given(context) == [f"{CHAPTER}/006", f"{CHAPTER}/006.02"]
    assert [(item.citation_path, item.reason) for item in context.unproven] == [
        (PARENT, sc.MARKER_WITHOUT_ROW)
    ]


def test_the_same_number_in_another_chapter_is_not_below_the_ancestor(tmp_path):
    other = "us-xx/regulation/title-1/chapter-2/006.02.g.1"
    rows = [*_rows(parent=OWN_LIST), _row(other, "006.02(G)(1)", "The action;")]
    context = _context(tmp_path, rows)
    assert context.ancestors[-1].pieces == (OWN_LIST,)


@pytest.mark.parametrize("text", [OWN_LIST, "It continues 006.02(G)(1) FIRST. A."])
def test_a_list_beside_path_children_is_not_given(tmp_path, text):
    """A path child prints its marker in any style: the style proves nothing."""

    rows = _rows(parent=f"{text}\n\nAn item.")
    context = _context(tmp_path, [*rows, _row(f"{PARENT}/x", None, "An item.")])
    assert [(item.citation_path, item.reason) for item in context.unproven] == [
        (PARENT, sc.MARKER_WITHOUT_ROW)
    ]


def test_a_row_that_prints_an_unsplit_paragraph_with_a_dot_is_not_given(tmp_path):
    """Delaware 9034: the row holds 9034.1, and only 9034.2 has a row."""

    paths, rows = _pair("title-16/9000", "9034", "9034.2", segments=("9034", "9034.2"))
    rows[0]["body"] = "9034. 1 Documentary Evidence Use documentary evidence."
    context = _context(tmp_path, rows, paths[1])
    assert context.ancestors == ()
    assert [item.reason for item in context.unproven] == [sc.MARKER_WITHOUT_ROW]


@pytest.mark.parametrize(
    "text",
    [
        # Rows below print their full number, so a bare "1." is an own list.
        "A household is entitled when: 1. It has no income. 2. It has no cash.",
        "A household is entitled when: (1) It has no income; (2) It has no cash.",
        "Benefits stop, except as DSSM 9034.3 or 9034.4 states.",
        "Benefits stop, except under DSSM 9034.3. The household asks.",
        "Benefits stop under DSSM 19034.1 The household asks.",
        # Delaware 9068: a reference, then a register note.
        "Benefits stop, except in DSSM 9034.3. 13 DE Reg. 1086 (02/01/10)",
        "Each member(s) counts under 7 CFR 273.2(d).",
    ],
)
def test_an_own_list_or_a_reference_above_a_dot_row_is_given(tmp_path, text):
    paths, rows = _pair("title-16/9000", "9034", "9034.2", segments=("9034", "9034.2"))
    rows[0]["body"] = text
    context = _context(tmp_path, rows, paths[1])
    assert context.ancestors[0].pieces == (text,)


def test_a_word_ending_or_a_citation_is_no_marker(tmp_path):
    text = "Each member(s) counts under 7 CFR 273.2(d) and (1) is an own item."
    context = _context(tmp_path, _rows(parent=text))
    assert context.ancestors[-1].pieces == (text,)


def test_a_unit_without_a_row_gets_no_ancestor_by_number(tmp_path):
    """Nothing states the printed number of the unit."""

    context = _context(tmp_path, _rows(), f"{PARENT}.iv")
    assert context.ancestors == ()
    assert [(item.citation_path, item.reason) for item in context.unproven] == [
        (CHAPTER, sc.UNIT_HAS_NO_ROW)
    ]


@pytest.mark.parametrize("printed", [UNIT_TEXT, "A sibling of the unit."])
def test_an_ancestor_that_prints_a_row_below_it_is_not_given(tmp_path, printed):
    context = _context(tmp_path, _rows(parent=f"{PARENT_TEXT}\n{printed}"))

    assert _given(context) == [f"{CHAPTER}/006", f"{CHAPTER}/006.02"]
    assert [(item.citation_path, item.reason) for item in context.unproven] == [
        (PARENT, sc.CHILD_TEXT_PRINTED)
    ]


def test_the_text_of_an_ancestor_is_quoted_under_its_own_path_only(tmp_path):
    release = _release(tmp_path, _rows())
    module = """format: rulespec/v1
module:
  summary: |-
    A summary.
rules:
- name: benefits_continue
  kind: derived
  entity: Household
  dtype: Judgment
  period: Month
  source: 1 XXC 1-006.02(G)(iii)
  versions:
  - effective_from: '2026-01-01'
    formula: amount_is_contested
  metadata:
    proof:
      atoms:
      - path: versions[0].formula
        kind: predicate
        source:
          corpus_citation_path: {unit}
          excerpt: {unit_text}
      - path: versions[0].formula
        kind: predicate
        source:
          corpus_citation_path: {path}
          excerpt: {parent_text}
"""

    def issues(path):
        return validate_rulespec_proofs(
            module.format(
                unit=UNIT, unit_text=UNIT_TEXT, path=path, parent_text=PARENT_TEXT
            ),
            source_texts={
                item: resolve_corpus_source_unit(item, release).body
                for item in (UNIT, PARENT)
            },
        ).issues

    assert issues(PARENT) == []
    assert "Proof source evidence not found" in str(issues(UNIT))


# -- rows beside the unit that can limit it -----------------------------------

BELOW_TEXT = "New proof is required when the household reports a change."


def _limiting(context) -> list[str]:
    return [item.citation_path for item in context.limiting]


def _more_rows() -> list[dict]:
    return [
        *_rows(),
        _row(f"{UNIT}.1", "006.02(G)(iii)(1)", BELOW_TEXT),
        _row(f"{PARENT}.iv", "006.02(G)(iv)", "A later sibling."),
        _row(f"{PARENT}.iv.1", "006.02(G)(iv)(1)", "Below the later sibling."),
        _row(f"{CHAPTER}/006.02.h", "006.02(H)", "A sibling of the parent, later."),
        _row(f"{CHAPTER}/007", "007", "Another section."),
        _row(
            "us-xx/regulation/title-1/chapter-2/006.02.g.v",
            "006.02(G)(v)",
            "The same number in another chapter.",
        ),
    ]


def test_a_flat_row_gets_the_rows_below_it_and_its_siblings(tmp_path):
    """Known bad: 18 units of a flat list missed a limit that no input showed."""

    context = _context(tmp_path, _more_rows())
    assert _limiting(context) == [
        f"{UNIT}.1",
        f"{PARENT}.ii",
        f"{PARENT}.iv",
        f"{PARENT}.iv.1",
    ]
    for guidance in (sc.encoder_guidance(context), sc.reviewer_guidance(context)):
        assert BELOW_TEXT in guidance
    # The rows above stay as they were, and the unit is not repeated.
    assert _given(context) == [f"{CHAPTER}/006", f"{CHAPTER}/006.02", PARENT]
    assert UNIT_TEXT not in context.text
    assert context.left_out == ()


def test_a_flat_row_without_a_row_above_gets_only_the_rows_below_it(tmp_path):
    context = _context(tmp_path, _more_rows(), f"{CHAPTER}/006.02.g.iv")
    assert f"{PARENT}.iv.1" in _limiting(context)
    top = _context(tmp_path / "top", _more_rows(), f"{CHAPTER}/006")
    # 007 is another section: no row states that the two belong together.
    assert f"{CHAPTER}/007" not in _limiting(top)
    assert f"{CHAPTER}/006.02" in _limiting(top)


def test_a_row_of_another_source_document_is_no_sibling(tmp_path):
    rows = _more_rows()
    for row in rows:
        if row["citation_path"] == f"{PARENT}.iv":
            row["source_path"] = "sources/another-document.pdf"
    context = _context(tmp_path, rows)
    assert _limiting(context) == [f"{UNIT}.1", f"{PARENT}.ii", f"{PARENT}.iv.1"]


def test_flat_siblings_that_are_too_long_are_named_and_the_rows_below_stay(tmp_path):
    rows = _more_rows()
    for row in rows:
        if row["citation_path"] == f"{PARENT}.iv":
            row["body"] = "a" * sc.CONTEXT_TEXT_LIMIT
    context = _context(tmp_path, rows)
    assert _limiting(context) == [f"{UNIT}.1"]
    [left] = context.left_out
    assert left.group == lt.SIBLINGS
    assert left.citation_paths == (
        f"{PARENT}.ii",
        f"{PARENT}.iv",
        f"{PARENT}.iv.1",
    )


def test_a_code_with_a_decimal_number_has_no_flat_siblings(tmp_path):
    """The same look, no containment: 340:50-5-7.1 stands beside 340:50-5-7."""

    scope = ("us-ok", "regulation", "v")
    base = "us-ok/regulation/oac/340/50"
    rows = [
        _row(f"{base}/340-50-5-7", "340:50-5-7", "The section."),
        _row(f"{base}/340-50-5-7.1", "340:50-5-7.1", "The inserted section."),
        _row(f"{base}/340-50-5-7.2", "340:50-5-7.2", "Another section."),
    ]
    context = _context(tmp_path, rows, rows[1]["citation_path"], scope)
    assert context == sc.SurroundingContext()
