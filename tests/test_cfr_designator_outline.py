"""CFR paragraph designators read by their grammar for a deferral's branch text.

A CFR paragraph unit's citation path proves the level and label of its own
paragraph. Below it, the six CFR levels ``(a) (1) (i) (A) (1) (i)`` follow in a
fixed order. When the source reader holds no branch at a deferral's path, the
deferral binds to the branch that this grammar reads (its own text, up to the
next marker). Each reading below has a known-bad twin that reads nothing, and
each newly bound deferral has known-bad twins that stay refused.
"""

from __future__ import annotations

import pytest

from axiom_encode.harness.cfr_designator_outline import cfr_designator_branches
from axiom_encode.harness.source_completeness import (
    CHECK_DEFERRAL_REASON_IMPRECISE,
    SourceStructureBranch,
    _deferred_coverage,
    _deferred_source_scope_text,
    _reason_dependency_is_source_bound,
    _unread_deferral_branch_note,
    recognize_source_structure,
)

LEAF = "us/regulation/7/999/9/b/1"
SECTION_LETTER = "us/regulation/7/999/11/b"
ROMAN_LEAF = "us/regulation/7/999/10/e/2/ii"

# Inline first item after the chapeau, then a line-leading run.
INLINE_ROMAN = (
    "(1) Earned income shall include: (i) All wages.\n\n"
    "(ii) Gain from a business, as determined under § 999.11(a).\n\n"
    "(iii) Training allowances.\n"
)
# A heading, an inline first paragraph, and nested roman and capital items.
NESTED = (
    "(b) Allowable costs. (1) Costs include labor.\n\n"
    "(2) The following are not allowable:\n\n"
    "(i) Net losses;\n\n"
    "(ii) Income taxes.\n\n"
    "(3) A State agency may use a standard:\n\n"
    "(i) For day care, the amount under § 999.20(b).\n\n"
    "(ii) For boarders, use:\n\n"
    "(A) The maximum allotment; or\n\n"
    "(B) A flat amount.\n\n"
    "(iii) For foster care boarders, refer to § 999.1(c)(6).\n"
)
# The root glued to its first child, and an italic level under (A).
GLUED = (
    "(ii)(A) The allotment equals the maximum minus 30 percent of net income:\n\n"
    "(1) Round up; or\n\n"
    "(2) Do not round.\n\n"
    "(B) If the allotment is less than $10, none is issued.\n"
)


def _paths(text: str, citation_path: str) -> list[str]:
    return [
        "/".join(branch.path) for branch in cfr_designator_branches(text, citation_path)
    ]


# -- the grammar ------------------------------------------------------------


def test_inline_first_roman_item_after_the_chapeau():
    assert _paths(INLINE_ROMAN, LEAF) == ["i", "ii", "iii"]
    # The main reader misses the inline (i) and the run behind it.
    assert "ii" not in [
        "/".join(branch.path)
        for branch in recognize_source_structure(
            INLINE_ROMAN, corpus_citation_path=LEAF
        )
    ]


def test_section_letter_unit_reads_inline_paragraph_and_nested_levels():
    assert _paths(NESTED, SECTION_LETTER) == [
        "1",
        "2",
        "2/i",
        "2/ii",
        "3",
        "3/i",
        "3/ii",
        "3/ii/a",
        "3/ii/b",
        "3/iii",
    ]


def test_glued_root_and_italic_level():
    assert _paths(GLUED, ROMAN_LEAF) == ["a", "a/1", "a/2", "b"]


def test_branch_text_is_its_own_text_up_to_the_next_marker():
    texts = {
        "/".join(branch.path): branch.text
        for branch in cfr_designator_branches(NESTED, SECTION_LETTER)
    }
    assert texts["3/ii"] == "(ii) For boarders, use:"
    assert texts["1"] == "(1) Costs include labor."


@pytest.mark.parametrize(
    ("label", "text", "citation_path"),
    [
        ("section unit", NESTED, "us/regulation/7/999/11"),
        ("statute unit", NESTED, "us/statute/7/2014/b"),
        ("state regulation", NESTED, "us-tn/regulation/1240/1/b"),
        ("root label differs", INLINE_ROMAN, "us/regulation/7/999/9/b/2"),
        ("text before the root", "Note.\n" + INLINE_ROMAN, LEAF),
        (
            "sibling of the root",
            "(1) Income: (i) wages.\n\n(ii) tips.\n\n(2) Other income.\n",
            LEAF,
        ),
        (
            "a skipped label",
            "(1) Income:\n\n(i) wages.\n\n(iii) tips.\n",
            LEAF,
        ),
        (
            "a run that starts at its second label",
            "(1) Income:\n\n(ii) wages.\n\n(iii) tips.\n",
            LEAF,
        ),
        (
            "a level skipped",
            "(1) Income:\n\n(A) wages.\n\n(B) tips.\n",
            LEAF,
        ),
        (
            "an italic (2) that can also continue the plain (2)",
            "(b) Head.\n\n(1) One:\n\n(i) Item:\n\n(A) Sub:\n\n(1) x\n\n(2) y\n",
            SECTION_LETTER,
        ),
        (
            "two inline first labels on one line",
            "(1) Income: (i) wages. Also: (i) tips.\n\n(ii) gifts.\n",
            LEAF,
        ),
        (
            "an inline label inside a citation",
            "(1) Income under paragraph (i) of this section.\n\n(ii) tips.\n",
            LEAF,
        ),
        (
            "a path deeper than six levels",
            "(i) x\n",
            "us/regulation/7/1/2/a/1/i/a/1/i/x",
        ),
        ("a path label of the wrong level", "(i) x\n", "us/regulation/7/1/2/a/i"),
        (
            "a flush sentence after the last child",
            "(b) Head.\n\n(1) Income:\n\n(i) wages.\n\n(ii) tips.\n\n"
            "The State agency shall use the amounts under § 999.5(c).\n\n(2) Other.\n",
            SECTION_LETTER,
        ),
        (
            "a note after the last child",
            INLINE_ROMAN + "\nNote to paragraph (b)(1): see § 999.5(c).\n",
            LEAF,
        ),
        (
            "an example block with its own capital items",
            INLINE_ROMAN + "\nExample:\n(A) A worker earns $100.\n",
            LEAF,
        ),
        (
            "a table row",
            INLINE_ROMAN + "\n| Size | Amount under § 999.5(c) |\n",
            LEAF,
        ),
        (
            "a label that may be a sibling of the root or a child",
            "(h) Head.\n(1) a.\n(2) b.\n(i) Service under § 999.5(c).\n",
            "us/regulation/7/999/2/h",
        ),
        (
            "an italic (2) that may also continue the root's level",
            "(1) Head:\n\n(i) x:\n\n(A) y:\n\n(1) p\n\n(2) q\n",
            LEAF,
        ),
        (
            "an inline label after a comma",
            "(1) Income, (i) wages.\n\n(ii) tips.\n",
            LEAF,
        ),
        (
            "an inline label after a semicolon",
            "(1) Income; (i) wages.\n\n(ii) tips.\n",
            LEAF,
        ),
        (
            "two inline first labels of different levels on one line",
            "(1) Income: (i) wages. Gifts: (A) cash.\n\n(B) checks.\n",
            LEAF,
        ),
        (
            "an ancestor label of the wrong level",
            "(1) Head:\n\n(i) x\n\n(ii) y\n",
            "us/regulation/7/1/2/1/1",
        ),
    ],
)
def test_known_bad_texts_read_nothing(label, text, citation_path):
    assert cfr_designator_branches(text, citation_path) == (), label


def test_an_outline_with_an_inline_label_it_does_not_need_reads_nothing():
    # (1) is needed (the run below starts at (2)); the inline (i) of (3) is
    # not: without it the outline still reads. Ambiguity reads nothing.
    text = "(b) Head. (1) One.\n\n(2) Two.\n\n(3) Three: (i) x.\n"
    assert cfr_designator_branches(text, SECTION_LETTER) == ()
    assert _paths(text.replace(": (i) x.", "."), SECTION_LETTER) == ["1", "2", "3"]


# -- deferral binding ---------------------------------------------------------


def _deferral_checks(
    *, citation_path: str, source: str, output: str, reason: str
) -> tuple[set[tuple[str, ...]], list[str | None]]:
    payload = {
        "format": "rulespec/v1",
        "module": {"deferred_outputs": [{"output": output, "reason": reason}]},
        "rules": [],
    }
    covered, issues = _deferred_coverage(
        payload,
        corpus_citation_path=citation_path,
        source_text=source,
        branches=recognize_source_structure(source, corpus_citation_path=citation_path),
    )
    return covered, [getattr(issue, "check", None) for issue in issues]


LEAF_ANCHOR = "us:regulations/7-cfr/999/9/b/1"
SECTION_ANCHOR = "us:regulations/7-cfr/999/11/b"


def test_reason_binds_to_a_grammar_read_branch():
    covered, checks = _deferral_checks(
        citation_path=LEAF,
        source=INLINE_ROMAN,
        output=f"{LEAF_ANCHOR}/ii#business_gain",
        reason="Cannot be computed until 7 CFR 999.11(a) is encoded.",
    )
    assert checks == []
    assert covered == {("ii",)}


def test_nested_grammar_branch_binds_its_own_citation():
    covered, checks = _deferral_checks(
        citation_path=SECTION_LETTER,
        source=NESTED,
        output=f"{SECTION_ANCHOR}/3/i#day_care_standard",
        reason="Cannot be computed until 7 CFR 999.20(b) is encoded.",
    )
    assert checks == []
    assert covered == {("3", "i")}


@pytest.mark.parametrize(
    ("label", "citation_path", "source", "output", "reason"),
    [
        (
            "reason names a dependency of a sibling branch",
            LEAF,
            INLINE_ROMAN,
            f"{LEAF_ANCHOR}/iii#training_allowances",
            "Cannot be computed until 7 CFR 999.11(a) is encoded.",
        ),
        (
            "reason names a dependency of the parent's sibling",
            SECTION_LETTER,
            NESTED,
            f"{SECTION_ANCHOR}/3/ii/a#maximum_allotment",
            "Cannot be computed until 7 CFR 999.20(b) is encoded.",
        ),
        (
            "empty reason",
            LEAF,
            INLINE_ROMAN,
            f"{LEAF_ANCHOR}/ii#business_gain",
            "",
        ),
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
            "Cannot be computed until 7 CFR 999.11(a) is encoded.",
        ),
        (
            "the unit's own paragraph as a child",
            LEAF,
            INLINE_ROMAN,
            f"{LEAF_ANCHOR}/1/ii#business_gain",
            "Cannot be computed until 7 CFR 999.11(a) is encoded.",
        ),
        (
            "own section",
            SECTION_LETTER,
            NESTED.replace("§ 999.1(c)(6)", "§ 999.11(c)(6)"),
            f"{SECTION_ANCHOR}/3/iii#foster_care",
            "Cannot be computed until 7 CFR 999.11(c)(6) is encoded.",
        ),
    ],
)
def test_known_bad_deferrals_stay_refused(label, citation_path, source, output, reason):
    covered, checks = _deferral_checks(
        citation_path=citation_path, source=source, output=output, reason=reason
    )
    assert covered == set(), label
    assert checks == [CHECK_DEFERRAL_REASON_IMPRECISE.id], label


def test_a_branch_the_source_reader_holds_keeps_its_text():
    held = SourceStructureBranch(("ii",), "paragraph", "(ii)", "held text", 0, 9)
    assert (
        _deferred_source_scope_text(
            ("ii",),
            source_text=INLINE_ROMAN,
            branches=(held,),
            corpus_citation_path=LEAF,
        )
        == "held text"
    )
    assert _deferred_source_scope_text(
        ("ii",), source_text=INLINE_ROMAN, branches=(), corpus_citation_path=LEAF
    ).startswith("(ii) Gain from a business")


def test_unread_branch_note_stays_for_a_branch_that_does_not_exist():
    branches = recognize_source_structure(INLINE_ROMAN, corpus_citation_path=LEAF)
    kwargs = {"source_text": INLINE_ROMAN, "corpus_citation_path": LEAF}
    assert _unread_deferral_branch_note(("ii",), branches, **kwargs) == ""
    assert "finds no branch `iv`" in _unread_deferral_branch_note(
        ("iv",), branches, **kwargs
    )


# -- a bare list member is not read -------------------------------------------


def test_bare_list_member_still_does_not_bind():
    # Reading `999.2(j)(4)` in `§ 999.2(j)(2) or 999.2(j)(4)` would let a
    # branch that also states law (here a dollar limit) be deferred on the
    # list; it stays unread.
    source = (
        "(1) The limit is $2,000. Households categorically eligible "
        "(as defined in § 999.2(j)(2) or 999.2(j)(4)) do not have to meet it.\n"
    )
    for reason in (
        "Cannot be computed until 7 CFR 999.2(j)(4) is encoded.",
        "Cannot be computed until § 999.2(j)(4) is encoded.",
    ):
        assert not _reason_dependency_is_source_bound(
            reason, source, corpus_citation_path=LEAF, path=("i",)
        )
