"""A CFR paragraph unit's branch text, read by the section slicer, for a deferral.

A CFR paragraph unit's citation path proves the paragraph's ancestors and its
position among its siblings. When the source reader holds no branch at a
deferral's path, the unit's body is read by the section slicer
(`cfr_block_outline`) with that proof printed in front of it, and the deferral
binds to the branch's own text. Each reading has known-bad twins that read
nothing, and each newly bound deferral has known-bad twins that stay refused.
"""

from __future__ import annotations

import pytest

from axiom_encode.harness.cfr_paragraph_unit_branches import (
    _own_text,
    cfr_paragraph_unit_branch_text,
)
from axiom_encode.harness.source_completeness import (
    CHECK_DEFERRAL_REASON_IMPRECISE,
    SourceStructureBranch,
    _deferred_coverage,
    _deferred_source_scope_text,
    _unread_deferral_branch_note,
    recognize_source_structure,
)

LEAF = "us/regulation/7/999/9/b/1"
SECTION_LETTER = "us/regulation/7/999/11/b"
ROMAN_LEAF = "us/regulation/7/999/10/e/2/ii"
LEAF_ANCHOR = "us:regulations/7-cfr/999/9/b/1"
SECTION_ANCHOR = "us:regulations/7-cfr/999/11/b"
ROMAN_ANCHOR = "us:regulations/7-cfr/999/10/e/2/ii"
REASON = "Cannot be computed until 7 CFR 999.11(a) is encoded."

# A run-in first item after the chapeau, then items in their own blocks.
INLINE_ROMAN = (
    "(1) Earned income shall include: (i) All wages.\n\n"
    "(ii) Gain from a business, as determined under § 999.11(a).\n\n"
    "(iii) Training allowances.\n"
)
# A heading with a run-in first paragraph, and nested roman and capital items.
NESTED = (
    "(b) Allowable costs. (1) Costs include labor.\n\n"
    "(2) The following are not allowable:\n\n"
    "(i) Net losses;\n\n"
    "(ii) Income taxes, as determined under § 999.30(a).\n\n"
    "(3) A State agency may use a standard:\n\n"
    "(i) For day care, the amount under § 999.20(b).\n\n"
    "(ii) For boarders, use:\n\n"
    "(A) The maximum allotment; or\n\n"
    "(B) A flat amount.\n\n"
    "(iii) For foster care boarders, the amount under § 999.11(c)(6).\n"
)
# The root glued to its first child, and an italic level under (A).
GLUED = (
    "(ii)(A) The allotment is determined under § 999.40(a):\n\n"
    "(1) Round up; or\n\n"
    "(2) Do not round.\n\n"
    "(B) If the allotment is less than $10, none is issued.\n"
)


# -- the reading --------------------------------------------------------------


@pytest.mark.parametrize(
    ("source", "citation_path", "path", "expected"),
    [
        (INLINE_ROMAN, LEAF, ("ii",), "(ii) Gain from a business"),
        (INLINE_ROMAN, LEAF, ("iii",), "(iii) Training allowances."),
        (NESTED, SECTION_LETTER, ("2",), "(2) The following are not allowable:"),
        (NESTED, SECTION_LETTER, ("2", "ii"), "(ii) Income taxes"),
        (NESTED, SECTION_LETTER, ("3", "ii"), "(ii) For boarders, use:"),
        (NESTED, SECTION_LETTER, ("3", "ii", "b"), "(B) A flat amount."),
        (GLUED, ROMAN_LEAF, ("a",), "(A) The allotment is determined"),
        (GLUED, ROMAN_LEAF, ("a", "2"), "(2) Do not round."),
        (
            INLINE_ROMAN.replace(
                "Gain from a business", "Gain from a household\u2019s business"
            ),
            LEAF,
            ("ii",),
            "(ii) Gain from a household\u2019s business",
        ),
        (
            "\n  " + INLINE_ROMAN + "  \n",
            LEAF,
            ("ii",),
            "(ii) Gain from a business",
        ),
        (
            "(12) Items: (i) a.\n\n(ii) b.\n\n(iii) c.\n\n(iv) d.\n\n(v) e.\n\n"
            "(vi) Amounts under § 999.11(a).\n",
            "us/regulation/7/999/9/x/12",
            ("vi",),
            "(vi) Amounts under",
        ),
    ],
)
def test_branch_own_text(source, citation_path, path, expected):
    text = cfr_paragraph_unit_branch_text(source, citation_path, path)
    assert text.startswith(expected)
    # Its own text only: never a child's.
    assert "(A)" not in text[3:] and "(1) Round" not in text


@pytest.mark.parametrize(
    ("label", "source", "citation_path", "path"),
    [
        ("section unit", NESTED, "us/regulation/7/999/11", ("b", "2")),
        ("statute unit", NESTED, "us/statute/7/999/11/b", ("2",)),
        ("state regulation", NESTED, "us-tn/regulation/7/999/11/b", ("2",)),
        ("regulation of another country", NESTED, "uk/regulation/7/999/11/b", ("2",)),
        ("a path with a prefix", NESTED, "xus/regulation/7/999/11/b", ("2",)),
        ("empty path", NESTED, SECTION_LETTER, ()),
        ("branch that does not exist", INLINE_ROMAN, LEAF, ("iv",)),
        ("path label of the wrong level", NESTED, SECTION_LETTER, ("ii",)),
        (
            "unit label of the wrong level",
            INLINE_ROMAN,
            "us/regulation/7/999/9/1/1",
            ("ii",),
        ),
        (
            "root label differs from the unit",
            INLINE_ROMAN,
            "us/regulation/7/999/9/b/2",
            ("ii",),
        ),
        (
            "a flush sentence after the last child",
            "(b) Head.\n\n(1) Income:\n\n(i) wages.\n\n(ii) tips.\n\n"
            "The State agency shall use the amounts under § 999.5(c).\n\n(2) Other.\n",
            SECTION_LETTER,
            ("1", "ii"),
        ),
        (
            "a note after the last child",
            INLINE_ROMAN + "\nNote to paragraph (b)(1): see § 999.5(c).\n",
            LEAF,
            ("iii",),
        ),
        (
            "a line break other than a newline",
            INLINE_ROMAN.replace(
                "\n\n(iii) Training allowances.",
                "\r(iii) Amounts under § 999.11(a).",
            ),
            LEAF,
            ("ii",),
        ),
        (
            "a cross-reference wrapped onto a new line",
            "(1) Earned income shall include: (i) All wages.\n\n"
            "(ii) Gain, except as provided in paragraph\n\n"
            "(iii) of this section and the amounts under § 999.11(a).\n",
            LEAF,
            ("iii",),
        ),
        (
            "a run-in item that could end the branch",
            "(1) Income includes: (i) wages; (ii) tips, as determined under "
            "§ 999.11(a).\n\n(ii) Gifts.\n",
            LEAF,
            ("i",),
        ),
        (
            "children read through an omitted level",
            "(e) Head.\n\n(1) Foo.\n\n(2) Bar:\n\n(i) Baz.\n\n(ii) The allotment:\n\n"
            "(1) Use the amount under § 999.50(b).\n",
            "us/regulation/7/999/10/e",
            ("2", "ii"),
        ),
        (
            "a first child that is not printed",
            "(1) Income:\n\n(i) wages.\n\n(ii) The allotment is:\n\n"
            "(B) The amount under § 999.50(b).\n",
            LEAF,
            ("ii",),
        ),
        (
            "children on single line breaks",
            "(b) Head.\n\n(1) Income:\n\n(i) wages.\n\n(ii) The allotment is the "
            "greater of:\n(A) The amount under § 999.50(b); or\n(B) $10.\n\n(2) Other.\n",
            SECTION_LETTER,
            ("1", "ii"),
        ),
        (
            "a flush sentence on a single line break",
            INLINE_ROMAN.strip()
            + "\nThe State agency shall use the amounts under § 999.5(c).\n",
            LEAF,
            ("iii",),
        ),
        (
            "a wrapped cross-reference after a colon",
            "(1) Income includes: (i) All wages.\n\n(ii) The amount stated in:\n\n"
            "(iii) above, plus the amounts under § 999.11(a).\n",
            LEAF,
            ("iii",),
        ),
        (
            "a curly measurement mark inside a quotation",
            "(1) Income: (i) Wages.\n\n(ii) The State agency shall post this notice: "
            "\u201cBoards of 12\u201d width are counted.\n\n"
            "(iii) Amounts under § 999.11(a) are excluded.\u201d\n",
            LEAF,
            ("iii",),
        ),
        (
            "a straight quotation mark",
            INLINE_ROMAN.replace(
                "Training allowances.", 'The "allowance" under § 999.11(a).'
            ),
            LEAF,
            ("iii",),
        ),
        (
            "a measurement mark inside a straight single quotation",
            "(1) Notices: (i) Wages.\n\n(ii) The State agency shall post: 'Boards of "
            "5\u2019 width are counted.\n\n(iii) Amounts under § 999.11(a) are excluded.'\n",
            LEAF,
            ("iii",),
        ),
        (
            "a measurement mark inside a low-9 single quotation",
            "(1) Notices: (i) Wages.\n\n(ii) The State agency shall post: \u201aBoards of "
            "5\u2019 width are counted.\n\n(iii) Amounts under § 999.11(a) are excluded.\u2019\n",
            LEAF,
            ("iii",),
        ),
        (
            "a measurement mark inside a closing curly single quotation",
            "(1) Notices: (i) Wages.\n\n(ii) The State agency shall post: \u2019Boards of "
            "5\u2019 width are counted.\n\n(iii) Amounts under § 999.11(a) are excluded.\u2019\n",
            LEAF,
            ("iii",),
        ),
        (
            "a nested single quotation",
            "(1) Notices: (i) Wages.\n\n(ii) The statement is: 'The term 'eligible' "
            "includes you.\n\n(iii) You may appeal under § 999.11(a).'\n",
            LEAF,
            ("iii",),
        ),
        (
            "a colon block at the end of the body",
            "(1) Income: (i) Wages.\n\n(ii) Tips.\n\n"
            "(iii) The amounts under § 999.11(a), as follows:\n",
            LEAF,
            ("iii",),
        ),
        (
            "a colon block followed by a later label",
            "(1) Income: (i) The amount stated in:\n\n"
            "(ii) above, plus the amounts under § 999.11(a).\n",
            LEAF,
            ("ii",),
        ),
        (
            "a run-in that starts at the third child after a colon",
            "(a) Requirements: (3)(i)(A) Upper paragraph.\n\n"
            "(1) First italic paragraph under § 999.11(a).\n\n(2) Second.\n",
            "us/regulation/7/999/1/a",
            ("1",),
        ),
        (
            "a run-in that starts at the third child after a dash",
            "(a) Requirements\u2014(3)(i)(A) Upper paragraph.\n\n"
            "(1) First italic paragraph under § 999.11(a).\n\n(2) Second.\n",
            "us/regulation/7/999/1/a",
            ("1",),
        ),
        (
            "a table row",
            INLINE_ROMAN.strip() + "\n\n(iv) Size | Amount under § 999.11(a).\n",
            LEAF,
            ("iv",),
        ),
        (
            "a parenthetical heading glued to run-in labels",
            "(a) Required reports (annual)(1)(i)(A) Income under § 999.11(a).\n\n"
            "(1) Wages.\n\n(2) Benefits.\n",
            "us/regulation/7/999/1/a",
            ("1",),
        ),
        (
            "a run-in that starts at the third child",
            "(a) Requirements. (3)(i)(A) Upper paragraph.\n\n"
            "(1) First italic paragraph under § 999.11(a).\n\n(2) Second.\n",
            "us/regulation/7/999/1/a",
            ("1",),
        ),
        (
            "a run that starts at its second label",
            "(1) Income.\n\n(ii) wages under § 999.11(a).\n\n(iii) tips.\n",
            LEAF,
            ("ii",),
        ),
        (
            "a reading that needs an omitted paragraph",
            "(1) Income.\n\n(i) wages.\n\n(ii) tips.\n\n(1) Amounts under § 999.11(a).\n",
            LEAF,
            ("ii", "a", "1"),
        ),
        (
            "a repeated label",
            "(1) Income includes: (i) wages; (ii) tips.\n\n"
            "(ii) Gifts, as determined under § 999.11(a).\n",
            LEAF,
            ("ii",),
        ),
    ],
)
def test_known_bad_inputs_read_nothing(label, source, citation_path, path):
    assert cfr_paragraph_unit_branch_text(source, citation_path, path) == "", label


@pytest.mark.parametrize(
    "line_break",
    ["\r", "\x0b", "\x0c", "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029"],
)
def test_a_line_break_other_than_a_newline_reads_nothing(line_break):
    source = INLINE_ROMAN.replace(
        "(iii) Training allowances.",
        "(iii) Training allowances" + line_break + "The amounts under § 999.11(a).",
    )
    assert cfr_paragraph_unit_branch_text(source, LEAF, ("iii",)) == ""
    assert cfr_paragraph_unit_branch_text(INLINE_ROMAN, LEAF, ("iii",))


# -- deferral binding ---------------------------------------------------------


def _deferral(
    *, citation_path: str, source: str, output: str, reason: str
) -> tuple[set[tuple[str, ...]], list[str | None]]:
    payload = {
        "format": "rulespec/v1",
        "module": {"deferred_outputs": [{"output": output, "reason": reason}]},
        "rules": [],
    }
    source = source.strip()
    covered, issues = _deferred_coverage(
        payload,
        corpus_citation_path=citation_path,
        source_text=source,
        branches=recognize_source_structure(source, corpus_citation_path=citation_path),
    )
    return covered, [getattr(issue, "check", None) for issue in issues]


@pytest.mark.parametrize(
    ("citation_path", "source", "output", "reason", "path"),
    [
        (LEAF, INLINE_ROMAN, f"{LEAF_ANCHOR}/ii#business_gain", REASON, ("ii",)),
        (
            SECTION_LETTER,
            NESTED,
            f"{SECTION_ANCHOR}/2/ii#income_taxes",
            "Cannot be computed until 7 CFR 999.30(a) is encoded.",
            ("2", "ii"),
        ),
        (
            ROMAN_LEAF,
            GLUED,
            f"{ROMAN_ANCHOR}/A#allotment",
            "Cannot be computed until 7 CFR 999.40(a) is encoded.",
            ("a",),
        ),
    ],
)
def test_reason_binds_to_the_branch_own_text(
    citation_path, source, output, reason, path
):
    covered, checks = _deferral(
        citation_path=citation_path, source=source, output=output, reason=reason
    )
    assert checks == []
    assert covered == {path}


@pytest.mark.parametrize(
    ("label", "citation_path", "source", "output", "reason"),
    [
        (
            "reason names a dependency of a sibling branch",
            LEAF,
            INLINE_ROMAN,
            f"{LEAF_ANCHOR}/iii#training_allowances",
            REASON,
        ),
        (
            "reason names a dependency of a child, not of the branch",
            ROMAN_LEAF,
            GLUED.replace("(2) Do not round.", "(2) Use the amount under § 999.50(b)."),
            f"{ROMAN_ANCHOR}/A#allotment",
            "Cannot be computed until 7 CFR 999.50(b) is encoded.",
        ),
        ("empty reason", LEAF, INLINE_ROMAN, f"{LEAF_ANCHOR}/ii#business_gain", ""),
        (
            "generic reason",
            LEAF,
            INLINE_ROMAN,
            f"{LEAF_ANCHOR}/ii#business_gain",
            "Cannot be computed until the business rules are encoded.",
        ),
        (
            "branch that does not exist",
            LEAF,
            INLINE_ROMAN,
            f"{LEAF_ANCHOR}/iv#business_gain",
            REASON,
        ),
        (
            "the unit's own paragraph as a child",
            LEAF,
            INLINE_ROMAN,
            f"{LEAF_ANCHOR}/1/ii#business_gain",
            REASON,
        ),
        (
            "own section",
            SECTION_LETTER,
            NESTED,
            f"{SECTION_ANCHOR}/3/iii#foster_care",
            "Cannot be computed until 7 CFR 999.11(c)(6) is encoded.",
        ),
        (
            # The source reader holds `i` where (3)(i) starts: two readings of
            # one marker read nothing.
            "the source reader reads the same marker under another path",
            SECTION_LETTER,
            NESTED,
            f"{SECTION_ANCHOR}/3/i#day_care",
            "Cannot be computed until 7 CFR 999.20(b) is encoded.",
        ),
    ],
)
def test_known_bad_deferrals_stay_refused(label, citation_path, source, output, reason):
    covered, checks = _deferral(
        citation_path=citation_path, source=source, output=output, reason=reason
    )
    assert covered == set(), label
    assert checks == [CHECK_DEFERRAL_REASON_IMPRECISE.id], label


def test_a_branch_the_source_reader_holds_keeps_its_text():
    held = SourceStructureBranch(("ii",), "paragraph", "(ii)", "held text", 0, 9)
    source = INLINE_ROMAN.strip()
    assert (
        _deferred_source_scope_text(
            ("ii",), source_text=source, branches=(held,), corpus_citation_path=LEAF
        )
        == "held text"
    )
    assert _deferred_source_scope_text(
        ("ii",), source_text=source, branches=(), corpus_citation_path=LEAF
    ).startswith("(ii) Gain from a business")
    # Without the unit's citation path there is no fallback.
    assert _deferred_source_scope_text(("ii",), source_text=source, branches=()) == ""


def test_a_held_branch_with_leading_space_at_the_same_marker_blocks_the_fallback():
    source = INLINE_ROMAN.strip()
    start = source.index("(ii)")
    held = SourceStructureBranch(
        ("v",),
        "paragraph",
        "(v)",
        source[start - 2 : start + 10],
        start - 2,
        start + 10,
    )
    assert (
        _deferred_source_scope_text(
            ("ii",), source_text=source, branches=(held,), corpus_citation_path=LEAF
        )
        == ""
    )


def test_unread_branch_note_stays_for_a_branch_that_does_not_exist():
    source = INLINE_ROMAN.strip()
    branches = recognize_source_structure(source, corpus_citation_path=LEAF)
    kwargs = {"source_text": source, "corpus_citation_path": LEAF}
    assert _unread_deferral_branch_note(("ii",), branches, **kwargs) == ""
    assert "finds no branch `iv`" in _unread_deferral_branch_note(
        ("iv",), branches, **kwargs
    )


# -- fail-closed guards that the slicer does not reach on known text ---------


def test_a_child_the_slicer_refuses_leaves_the_branch_without_text(monkeypatch):
    from axiom_encode.harness import cfr_paragraph_unit_branches as module

    _own_text.cache_clear()
    real_slice = module._slice

    def refuse_children(text, path):
        return "" if len(path) > 3 else real_slice(text, path)

    monkeypatch.setattr(module, "_slice", refuse_children)
    try:
        # (3)(ii) has children (A) and (B); without them its span would hold
        # their text, so it reads nothing.
        assert cfr_paragraph_unit_branch_text(NESTED, SECTION_LETTER, ("3", "ii")) == ""
        # A branch without children keeps its text.
        assert cfr_paragraph_unit_branch_text(
            NESTED, SECTION_LETTER, ("2", "ii")
        ).startswith("(ii) Income taxes")
    finally:
        _own_text.cache_clear()


def test_a_branch_text_that_occurs_twice_binds_to_nothing(monkeypatch):
    from axiom_encode.harness import source_completeness as module

    source = INLINE_ROMAN.strip()
    twice = source + "\n\n(ii) Gain from a business, as determined under § 999.11(a)."
    monkeypatch.setattr(
        module,
        "cfr_paragraph_unit_branch_text",
        lambda text, citation_path, path: cfr_paragraph_unit_branch_text(
            source, citation_path, path
        ),
    )
    assert module._cfr_paragraph_unit_fallback_text(
        ("ii",), source_text=source, branches=(), corpus_citation_path=LEAF
    )
    assert (
        module._cfr_paragraph_unit_fallback_text(
            ("ii",), source_text=twice, branches=(), corpus_citation_path=LEAF
        )
        == ""
    )
