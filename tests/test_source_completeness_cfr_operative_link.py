"""A CFR deferral binds through an operative link in the branch's own text.

`_cfr_scope_binds_dependency_by_operative_link` adds two things to the CFR
dependency reader, for CFR units only: the links `as specified in` and
`as provided in`, and a paragraph of the unit's own section (as a citation or
as `paragraph (x) of this section`). The form is strict: every sentence of
the deferred scope cites the dependency, one citation has an operative link
right before it with no negation or exception before that link, the scope
states no number or comparison of its own, and the whole unit is never bound
when it has branches. Each acceptance has known-bad twins that stay refused.
All texts are synthetic (part 999).
"""

from __future__ import annotations

import functools

import pytest

from axiom_encode.harness.source_completeness import (
    _cfr_fragments_nest,
    _cfr_unit_fragments,
    _reason_dependency_is_source_bound,
    analyze_complete_source_unit,
)
from axiom_encode.harness.validator_pipeline import (
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)

OTHER_SECTION_UNIT = "us/regulation/7/999/5/b/11"
SAME_SECTION_UNIT = "us/regulation/7/999/9/b/2"
OTHER_REASON = "Cannot be computed until 7 CFR 999.7(e)(1) is encoded."
SAME_REASON = "Cannot be computed until 7 CFR 999.9(c)(5) is encoded."
IMPRECISE = "does not name an exact missing dependency"
BRANCHED_SOURCE = (
    "(11) Be placed through one of the following programs:\n\n"
    "(i) A program under a Federal training act;\n\n"
    "(ii) A program under a Federal job act;\n\n"
    "(iii) A program under a State work plan; or\n\n"
    "(iv) A State program is an approved placement as specified in "
    "§ 999.7(e)(1).\n"
)


def _bound(
    reason: str,
    scope: str,
    *,
    citation_path: str = OTHER_SECTION_UNIT,
    path: tuple[str, ...] = ("iv",),
    unit_has_branches: bool = True,
) -> bool:
    return _reason_dependency_is_source_bound(
        reason,
        scope,
        corpus_citation_path=citation_path,
        path=path,
        unit_has_branches=unit_has_branches,
    )


def _analyze_issues(*, citation_path: str, source: str, output: str, reason: str):
    content = f"""format: rulespec/v1
module:
  source_verification:
    corpus_citation_path: {citation_path}
  deferred_outputs:
    - output: {output}
      reason: "{reason}"
rules: []
"""
    return analyze_complete_source_unit(
        content,
        source,
        corpus_citation_path=citation_path,
        test_cases=[],
        extract_numeric_occurrences=functools.partial(
            extract_typed_numeric_inventory_occurrences_from_text, profile="en-US"
        ),
        extract_numeric_grounding_occurrences=functools.partial(
            extract_typed_numeric_occurrences_from_text, profile="en-US"
        ),
        extract_named_scalars=extract_named_scalar_occurrences,
        numeric_value_is_grounded=numeric_value_is_grounded,
    ).issues


# -- helpers -----------------------------------------------------------------


def test_unit_fragments_and_nesting():
    assert _cfr_unit_fragments("us/regulation/7/999/9/b/2") == ("b", "2")
    assert _cfr_unit_fragments("us/regulation/7/999/9") == ()
    assert _cfr_unit_fragments("us/statute/7/2014/c") == ()
    assert _cfr_fragments_nest(("b", "2"), ("b", "2"))
    assert _cfr_fragments_nest(("b",), ("b", "2"))
    assert _cfr_fragments_nest(("b", "2", "i"), ("b", "2"))
    assert _cfr_fragments_nest((), ("b", "2"))
    assert not _cfr_fragments_nest(("c", "5"), ("b", "2"))
    assert not _cfr_fragments_nest(("b", "3"), ("b", "2"))


# -- accepted forms ------------------------------------------------------------


@pytest.mark.parametrize(
    "scope",
    [
        "(iv) A State program is an approved placement as specified in § 999.7(e)(1).",
        "(iv) A State program is an approved placement as provided in "
        "7 CFR 999.7(e)(1).",
        "(iv) A State program is an approved placement as specified in "
        "§ 999.7(e)(1). Using the criteria in § 999.7(e)(1), the State agency "
        "shall decide whether a program qualifies.",
    ],
)
def test_new_link_to_another_section_binds(scope):
    assert _bound(OTHER_REASON, scope)


@pytest.mark.parametrize(
    "scope",
    [
        "(v) Such payments are treated on the same basis as other payments in "
        "accordance with paragraph (c)(5) of this section.",
        "(v) Such payments are treated on the same basis as other payments "
        "under paragraph (c)(5) of this section.",
        "(v) Such payments are treated on the same basis as other payments as "
        "provided in paragraph (c)(5) of this section.",
        "(v) Such payments are treated on the same basis as other payments "
        "under § 999.9(c)(5).",
    ],
)
def test_sibling_paragraph_of_the_same_section_binds(scope):
    assert _bound(SAME_REASON, scope, citation_path=SAME_SECTION_UNIT, path=("v",))


def test_leaf_unit_without_branches_binds_at_its_root():
    assert _bound(
        OTHER_REASON,
        "A State program is an approved placement as specified in § 999.7(e)(1).",
        path=(),
        unit_has_branches=False,
    )


def test_end_to_end_branch_deferral_is_accepted():
    source = BRANCHED_SOURCE
    issues = _analyze_issues(
        citation_path=OTHER_SECTION_UNIT,
        source=source,
        output="us:regulations/7-cfr/999/5/b/11/iv#approved_state_placement",
        reason=OTHER_REASON,
    )
    assert not any(
        IMPRECISE in issue and "deferred_outputs[0]" in issue for issue in issues
    )


# -- known-bad twins -------------------------------------------------------------


@pytest.mark.parametrize(
    ("label", "reason", "scope"),
    [
        (
            "another sentence states its own rule",
            OTHER_REASON,
            "(iv) A State program is an approved placement as specified in "
            "§ 999.7(e)(1). A member who is placed is exempt from the work rule.",
        ),
        (
            "the reason names another paragraph",
            "Cannot be computed until 7 CFR 999.7(e)(2) is encoded.",
            "(iv) A State program is an approved placement as specified in "
            "§ 999.7(e)(1).",
        ),
        (
            "the reason names the parent of the cited paragraph",
            "Cannot be computed until 7 CFR 999.7(e) is encoded.",
            "(iv) A State program is an approved placement as specified in "
            "§ 999.7(e)(1).",
        ),
        (
            "bare mention",
            OTHER_REASON,
            "(iv) § 999.7(e)(1) also applies to a State program.",
        ),
        (
            "described in",
            OTHER_REASON,
            "(iv) A State program is a placement described in § 999.7(e)(1).",
        ),
        (
            "criteria in, no operative link",
            OTHER_REASON,
            "(iv) Using the criteria in § 999.7(e)(1), the State agency shall "
            "decide whether a program qualifies.",
        ),
        (
            "except as provided in",
            OTHER_REASON,
            "(iv) A State program is an approved placement, except as provided "
            "in § 999.7(e)(1).",
        ),
        (
            "other than ... as provided in",
            OTHER_REASON,
            "(iv) A program other than a State program as provided in "
            "§ 999.7(e)(1) is an approved placement.",
        ),
        (
            "link separated from the citation",
            OTHER_REASON,
            "(iv) A State program is an approved placement as specified "
            "generally in § 999.7(e)(1).",
        ),
        (
            "link separated by a comma phrase",
            OTHER_REASON,
            "(iv) A State program is an approved placement as specified, for "
            "the program, in § 999.7(e)(1).",
        ),
        (
            "an operative link word elsewhere in the clause",
            OTHER_REASON,
            "(iv) A program under a State plan is a placement described in "
            "§ 999.7(e)(1).",
        ),
        (
            "the scope states its own number",
            OTHER_REASON,
            "(iv) A State program of 20 hours a week is an approved placement "
            "as specified in § 999.7(e)(1).",
        ),
        (
            "the scope states a spelled number",
            OTHER_REASON,
            "(iv) A State program of twenty hours a week is an approved "
            "placement as specified in § 999.7(e)(1).",
        ),
        (
            "the scope states a comparison",
            OTHER_REASON,
            "(iv) The payment is counted in excess of the amount as provided "
            "in § 999.7(e)(1).",
        ),
    ],
)
def test_known_bad_operative_links_stay_refused(label, reason, scope):
    assert not _bound(reason, scope), label


@pytest.mark.parametrize(
    ("label", "reason", "scope"),
    [
        (
            "the unit's own paragraph",
            "Cannot be computed until 7 CFR 999.9(b)(2) is encoded.",
            "(v) Such payments are treated as provided in paragraph (b)(2) of "
            "this section.",
        ),
        (
            "an ancestor of the unit",
            "Cannot be computed until 7 CFR 999.9(b) is encoded.",
            "(v) Such payments are treated as provided in paragraph (b) of "
            "this section.",
        ),
        (
            "a descendant of the unit",
            "Cannot be computed until 7 CFR 999.9(b)(2)(i) is encoded.",
            "(v) Such payments are treated as provided in paragraph (b)(2)(i) "
            "of this section.",
        ),
        (
            "the whole section",
            "Cannot be computed until 7 CFR 999.9 is encoded.",
            "(v) Such payments are treated as provided in § 999.9.",
        ),
        (
            "a relative reference without `of this section`",
            SAME_REASON,
            "(v) Such payments are treated in accordance with paragraph (c)(5).",
        ),
        (
            "a relative reference to another sibling paragraph",
            SAME_REASON,
            "(v) Such payments are treated in accordance with paragraph (c)(6) "
            "of this section.",
        ),
        (
            "a plural relative reference",
            SAME_REASON,
            "(v) Such payments are treated in accordance with paragraphs (c)(5) "
            "and (c)(6) of this section.",
        ),
        (
            "`this paragraph`",
            SAME_REASON,
            "(v) Such payments are treated in accordance with this paragraph "
            "(c)(5) of this section.",
        ),
        (
            "see",
            SAME_REASON,
            "(v) For such payments, see paragraph (c)(5) of this section.",
        ),
        (
            "not ... under",
            SAME_REASON,
            "(v) Such payments are not treated as income under paragraph (c)(5) "
            "of this section.",
        ),
        (
            "unless otherwise exempt under a sibling paragraph",
            SAME_REASON,
            "(v) Such withdrawals are counted as income unless otherwise exempt "
            "under paragraph (c)(5) of this section.",
        ),
    ],
)
def test_known_bad_same_section_references_stay_refused(label, reason, scope):
    assert not _bound(reason, scope, citation_path=SAME_SECTION_UNIT, path=("v",)), (
        label
    )


def test_whole_unit_with_branches_stays_refused():
    scope = "A State program is an approved placement as specified in § 999.7(e)(1)."
    assert not _bound(OTHER_REASON, scope, path=(), unit_has_branches=True)


def test_end_to_end_whole_unit_with_branches_stays_refused():
    source = BRANCHED_SOURCE
    issues = _analyze_issues(
        citation_path=OTHER_SECTION_UNIT,
        source=source,
        output="us:regulations/7-cfr/999/5/b/11#approved_state_placement",
        reason=OTHER_REASON,
    )
    assert any(IMPRECISE in issue for issue in issues)


def test_new_links_stay_refused_outside_a_cfr_unit():
    scope = (
        "(2) A State program is an approved placement as specified in "
        "7 CFR 999.7(e)(1)."
    )
    assert not _bound(OTHER_REASON, scope, citation_path="us/statute/7/2015/d")


@pytest.mark.parametrize(
    "scope",
    [
        "(iv) The amount of 20 percent is determined under § 999.7(e)(1).",
        "(iv) For approved placements, see § 999.7(e)(1).",
        "(iv) Such withdrawals are counted unless otherwise exempt under "
        "§ 999.7(e)(1).",
    ],
)
def test_main_forms_for_another_section_are_unchanged(scope):
    # The clause reader of main binds these citations of another section
    # (`under`, the `see` pointer). This change leaves them as they are; the
    # stricter form applies to the new links and to the unit's own section.
    assert _bound(OTHER_REASON, scope)
