"""Roman items under the root of a leaf CFR paragraph unit.

A leaf unit such as ``us/regulation/7/273/4/a/3`` holds paragraph (a)(3)
only: its body starts at ``(3)`` with no ``(a)`` heading. The unit's citation
path proves the root, so the ``(i)``, ``(ii)``, ... run under it is read as
its roman level by the branch reader and by the proof scope check. Each
acceptance below has a known-bad twin that stays refused.
"""

from __future__ import annotations

import json

import pytest

from axiom_encode.harness.leaf_paragraph_roman import (
    leaf_paragraph_roman_items,
    leaf_paragraph_unit_chain,
)
from axiom_encode.harness.proof_validator import validate_rulespec_proofs
from axiom_encode.harness.source_completeness import recognize_source_structure

LEAF_A3 = "us/regulation/7/273/4/a/3"
LEAF_C3 = "us/regulation/7/273/4/c/3"

A3_BODY = (
    "(3) A person who is:\n\n"
    "(i) Born in place P; or\n\n"
    "(ii) A member of group G; or\n\n"
    "(iii) A child of such a member.\n"
)
C3_BODY = (
    "(3) Exempt persons. These rules do not apply to:\n\n"
    "(i) A person of kind I, as follows:\n\n"
    "(A) Sub one; or\n\n"
    "(B) Sub two.\n\n"
    "(ii) A person of kind II.\n\n"
    "(iii) A person of kind III.\n\n"
    "(iv) A person of kind IV.\n\n"
    "(v) A person of kind V.\n\n"
    "(vi) A person of kind VI.\n\n"
    "(vii) A person of kind VII.\n"
)
EXCERPTS = {
    "3": "(3) A person who is:",
    "i": "(i) Born in place P; or",
    "ii": "(ii) A member of group G; or",
    "iii": "(iii) A child of such a member.",
}
OUT_OF_SCOPE = "outside the rule's declared subsection scope"


def _paths(text: str, citation_path: str) -> list[str]:
    return [
        "/".join(branch.path)
        for branch in recognize_source_structure(
            text, corpus_citation_path=citation_path
        )
    ]


def _proof_module(*, rule_source: str, excerpt: str, citation_path: str) -> str:
    return f"""format: rulespec/v1
rules:
  - name: person_category
    kind: derived
    dtype: Judgment
    source: {rule_source}
    metadata:
      proof:
        atoms:
          - path: versions[0].formula
            kind: formula
            source:
              corpus_citation_path: {citation_path}
              excerpt: {json.dumps(excerpt)}
    versions:
      - effective_from: '2026-01-01'
        formula: born_in_place_p
"""


def _scope_refused(
    *,
    rule_source: str,
    excerpt: str,
    source_text: str = A3_BODY,
    citation_path: str = LEAF_A3,
) -> bool:
    result = validate_rulespec_proofs(
        _proof_module(
            rule_source=rule_source, excerpt=excerpt, citation_path=citation_path
        ),
        source_texts={citation_path: source_text},
    )
    assert not [
        issue
        for issue in result.issues
        if "does not appear in" in issue or "not found in corpus" in issue
    ], result.issues
    return any(OUT_OF_SCOPE in issue for issue in result.issues)


# -- the unit chain ---------------------------------------------------------


@pytest.mark.parametrize(
    ("citation_path", "chain"),
    [
        (LEAF_A3, ("a", "3")),
        ("us/regulation/42/435/554/c/12", ("c", "12")),
        ("us/regulation/7/273/4", None),
        ("us/regulation/7/273/4/a", None),
        ("us/regulation/7/273/4/a/3/ii", None),
        ("us/regulation/7/273/4/a/0", None),
        ("us/statute/26/32/c/3", None),
        ("us-ca/regulation/7/273/4/a/3", None),
        ("us/regulation/7/273/4/A/3", None),
    ],
)
def test_only_a_leaf_cfr_paragraph_path_gives_a_chain(citation_path, chain):
    assert leaf_paragraph_unit_chain(citation_path) == chain


# -- the branch reader ------------------------------------------------------


def test_leaf_unit_reads_every_roman_item_and_nests_uppercase_children():
    assert _paths(C3_BODY, LEAF_C3) == [
        "3",
        "i",
        "i/a",
        "i/b",
        "ii",
        "iii",
        "iv",
        "v",
        "vi",
        "vii",
    ]
    branches = {
        "/".join(branch.path): branch.text
        for branch in recognize_source_structure(C3_BODY, corpus_citation_path=LEAF_C3)
    }
    # (ii) no longer runs into (B), and (iv) is its own branch.
    assert branches["i/b"] == "(B) Sub two."
    assert branches["iv"] == "(iv) A person of kind IV."


def test_leaf_unit_roman_run_is_indent_tolerant_but_needs_one_indent():
    indented = "(3) A person who is:\n  (i) One; or\n  (ii) Two; or\n  (iii) Three.\n"
    assert _paths(indented, LEAF_A3) == ["3", "i", "ii", "iii"]
    mixed = "(3) A person who is:\n  (i) One; or\n(ii) Two; or\n  (iii) Three.\n"
    # The run stops at the indent change, leaving (i) alone: no run.
    assert leaf_paragraph_roman_items(mixed, LEAF_A3) == ()


@pytest.mark.parametrize(
    ("label", "text", "citation_path"),
    [
        # A section unit: no chain from the path, flat reading as on main.
        ("section unit", C3_BODY, "us/regulation/7/273/4"),
        # The body opens at another marker than the unit's own paragraph.
        ("other root", C3_BODY, "us/regulation/7/273/4/c/4"),
        # A true alpha (i) between (h) and (j).
        ("alpha i", "(h) Item H.\n\n(i) Item I.\n\n(j) Item J.\n", LEAF_A3),
        # A lone (i) with no (ii) after it.
        ("lone i", "(3) Text one.\n\n(i) Inline detail.\n", LEAF_A3),
        # (i) is not the first marker after the root.
        ("not first", "(3) Text.\n\n(4) Other.\n\n(i) One.\n\n(ii) Two.\n", LEAF_A3),
        # A statute path never opens the rule.
        ("statute", C3_BODY, "us/statute/26/32/c/3"),
    ],
)
def test_known_bad_shapes_open_no_roman_run(label, text, citation_path):
    assert leaf_paragraph_roman_items(text, citation_path) == (), label


def test_alpha_list_and_nonoutline_stay_flat_in_a_leaf_unit():
    assert _paths("(h) Item H.\n\n(i) Item I.\n\n(j) Item J.\n", LEAF_A3) == [
        "h",
        "i",
        "j",
    ]
    assert _paths("(2) Text.\n\n(3) More.\n\n(i) Inline detail.\n", LEAF_A3) == [
        "2",
        "3",
        "i",
    ]


def test_section_unit_reading_is_unchanged():
    # Without the leaf chain the flat reader drops (ii)-(iv) as before.
    assert _paths(C3_BODY, "us/regulation/7/273/4") == [
        "3",
        "i",
        "a",
        "b",
        "v",
    ]


def test_run_ends_at_an_out_of_sequence_marker():
    text = (
        "(3) Exempt persons:\n\n(i) One.\n\n(A) Sub.\n\n(C) Skipped letter.\n\n"
        "(ii) Two.\n\n(iii) Three.\n"
    )
    # (C) after (A) is not the next child: the run ends after (A) and holds
    # only (i), so nothing opens.
    assert leaf_paragraph_roman_items(text, LEAF_A3) == ()


# -- proof scope ------------------------------------------------------------


@pytest.mark.parametrize("key", ["3", "i", "ii", "iii"])
def test_parent_paragraph_rule_admits_its_leaf_roman_items(key):
    assert not _scope_refused(
        rule_source="us/regulation/7/273/4(a)(3)", excerpt=EXCERPTS[key]
    )


@pytest.mark.parametrize("key", ["i", "ii", "iii"])
def test_exact_roman_rule_admits_its_own_leaf_item(key):
    assert not _scope_refused(
        rule_source=f"us/regulation/7/273/4(a)(3)({key})", excerpt=EXCERPTS[key]
    )


def test_ancestor_letter_rule_admits_a_leaf_roman_item():
    assert not _scope_refused(rule_source="7 CFR 273.4(a)", excerpt=EXCERPTS["i"])


def test_roman_range_rule_admits_items_inside_and_refuses_outside():
    assert not _scope_refused(
        rule_source="7 CFR 273.4(a)(3)(i)-(ii)", excerpt=EXCERPTS["ii"]
    )
    assert _scope_refused(
        rule_source="7 CFR 273.4(a)(3)(i)-(ii)", excerpt=EXCERPTS["iii"]
    )


@pytest.mark.parametrize(
    ("rule_source", "key"),
    [
        # Sibling roman items.
        ("us/regulation/7/273/4(a)(3)(ii)", "i"),
        ("us/regulation/7/273/4(a)(3)(i)", "ii"),
        ("us/regulation/7/273/4(a)(3)(i)", "iii"),
        # Another numeric parent and another letter.
        ("us/regulation/7/273/4(a)(4)", "i"),
        ("us/regulation/7/273/4(a)(4)(i)", "i"),
        ("us/regulation/7/273/4(b)(3)", "i"),
        ("us/regulation/7/273/4(b)", "i"),
    ],
)
def test_known_bad_rule_sources_stay_refused(rule_source, key):
    assert _scope_refused(rule_source=rule_source, excerpt=EXCERPTS[key])


def test_excerpt_from_another_unit_path_stays_refused():
    # The text is the same, but the atom names unit (a)(4): its root is (4),
    # so the body's (3) opens nothing.
    assert _scope_refused(
        rule_source="us/regulation/7/273/4(a)(3)",
        excerpt=EXCERPTS["i"],
        citation_path="us/regulation/7/273/4/a/4",
    )


def test_section_unit_text_without_a_heading_stays_refused():
    assert _scope_refused(
        rule_source="us/regulation/7/273/4(a)(3)",
        excerpt=EXCERPTS["i"],
        citation_path="us/regulation/7/273/4",
    )


def test_lone_inline_i_in_a_leaf_unit_stays_refused():
    assert _scope_refused(
        rule_source="us/regulation/7/273/4(a)(3)",
        excerpt="(i) Inline detail.",
        source_text="(3) Text one.\n\n(i) Inline detail.\n",
    )


def test_true_alpha_i_between_h_and_j_stays_refused():
    assert _scope_refused(
        rule_source="us/regulation/7/273/4(h)",
        excerpt="(i) Item I, a separate alpha paragraph.",
        source_text=(
            "(h) Item H.\n\n(i) Item I, a separate alpha paragraph.\n\n(j) Item J.\n"
        ),
        citation_path="us/regulation/7/273/4/h/1",
    )


def test_roman_item_under_a_sibling_root_stays_refused():
    assert _scope_refused(
        rule_source="us/regulation/7/273/4(a)(3)",
        excerpt="(i) Other I.",
        source_text=(
            "(3) First:\n\n(i) One.\n\n(ii) Two.\n\n(4) Second:\n\n(i) Other I.\n"
        ),
    )


def test_another_record_lends_no_owner():
    # Only the record that holds the excerpt is read; the first record's run
    # gives the second record's (i) no owner.
    assert _scope_refused(
        rule_source="us/regulation/7/273/4(a)(3)",
        excerpt="(i) Other I.",
        source_text="(3) First:\n\n(i) One.\n\n(ii) Two.\n\x1e\n(4) Second:\n\n(i) Other I.\n",
    )


def test_repeated_excerpt_text_stays_refused():
    # The excerpt occurs twice, so it has no single owner. The second copy
    # also breaks the run's sequence after (iii).
    body = (
        "(3) A person who is:\n\n(i) Same text.\n\n(ii) Other.\n\n"
        "(iii) Next.\n\n(i) Same text.\n"
    )
    assert _scope_refused(
        rule_source="us/regulation/7/273/4(a)(3)(i)",
        excerpt="(i) Same text.",
        source_text=body,
    )


@pytest.mark.parametrize(
    "rule_source",
    [
        "7 CFR 273.4(a)(3)",
        "§ 273.4(a)(3)",
        "us/regulation/7/273/4(a)(3)",
    ],
)
def test_every_cfr_form_of_the_units_own_section_admits(rule_source):
    assert not _scope_refused(rule_source=rule_source, excerpt=EXCERPTS["i"])


@pytest.mark.parametrize(
    "rule_source",
    [
        # Another section, part or title with the same paragraph chain.
        "us/regulation/7/999/9(a)(3)",
        "7 CFR 273.9(a)(3)",
        "§ 273.9(a)(3)",
        "8 CFR 273.4(a)(3)",
        "42 CFR 435.4(a)",
        # A statute, or a second citation beside the unit's own section.
        "26 USC 32(a)(3)",
        "us/statute/7/2014(a)(3)",
        "7 CFR 273.4(a)(3); 8 U.S.C. 1612(a)",
        "7 CFR 273.4(a)(3) and 7 CFR 273.9(a)",
        # A bare second section whose subsection would widen the scope.
        "7 CFR 273.4(b) and 273.9(a)",
        "7 CFR 273.4(b), 273.9(a)",
        "§§ 273.4(b) and 273.9(a)",
        # Another instrument's coordinates after the unit's own citation.
        "7 CFR 273.4(a)(3) and section 6(f) of the Act",
        "7 CFR 273.4(a)(3), Pub. L. 104-193 sec. 402(f)(3)",
        # A path with a tail is another provision's path.
        "us/regulation/7/273/4/b/3(a)(3)",
        "us/regulation/7/273/4/b(a)(3)",
        # No section at all.
        "(a)(3)",
    ],
)
def test_rule_source_of_another_provision_stays_refused(rule_source):
    assert _scope_refused(rule_source=rule_source, excerpt=EXCERPTS["i"])


def test_uppercase_child_left_of_its_item_ends_the_run():
    text = (
        "(3) Exempt persons:\n  (i) One:\n(A) Outdented.\n  (ii) Two.\n  (iii) Three.\n"
    )
    # (A) sits left of (i), so it is not (i)'s child: the run ends with (i)
    # alone, and nothing opens.
    assert leaf_paragraph_roman_items(text, LEAF_A3) == ()


def test_excerpt_running_into_the_next_item_stays_refused():
    # The rule cites (ii) only; the excerpt also holds item (iii).
    assert _scope_refused(
        rule_source="7 CFR 273.4(a)(3)(ii)",
        excerpt="(ii) A member of group G; or\n\n(iii) A child of such a member.",
    )


def test_excerpt_holding_its_own_children_is_admitted():
    assert not _scope_refused(
        rule_source="7 CFR 273.4(c)(3)(i)",
        excerpt="(i) A person of kind I, as follows:\n\n(A) Sub one; or",
        source_text=C3_BODY,
        citation_path=LEAF_C3,
    )


def test_roman_list_in_the_rule_reads_its_first_item_only():
    # The existing rule-source parser reads `(a)(3)(i) and (iii)` as (i) only,
    # so (iii) is refused too: fail-closed, never wider than the rule.
    rule_source = "7 CFR 273.4(a)(3)(i) and (iii)"
    assert not _scope_refused(rule_source=rule_source, excerpt=EXCERPTS["i"])
    for key in ("ii", "iii"):
        assert _scope_refused(rule_source=rule_source, excerpt=EXCERPTS[key])


@pytest.mark.parametrize(
    ("rule_source", "excerpt"),
    [
        (
            "7 CFR 273.4(c)(3)(i)(B)",
            "(i) A person of kind I, as follows:\n\n(A) Sub one; or",
        ),
        (
            "7 CFR 273.4(c)(3)(i)(A)",
            "(i) A person of kind I, as follows:\n\n(A) Sub one; or\n\n(B) Sub two.",
        ),
    ],
)
def test_rule_citing_a_child_does_not_admit_an_excerpt_holding_children(
    rule_source, excerpt
):
    assert _scope_refused(
        rule_source=rule_source,
        excerpt=excerpt,
        source_text=C3_BODY,
        citation_path=LEAF_C3,
    )


def test_rule_citing_a_child_admits_the_items_lead_text():
    assert not _scope_refused(
        rule_source="7 CFR 273.4(c)(3)(i)(B)",
        excerpt="(i) A person of kind I, as follows:",
        source_text=C3_BODY,
        citation_path=LEAF_C3,
    )
