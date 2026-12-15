"""CFR dependencies in deferral reasons bind as U.S.C. dependencies do.

A deferral reason that names a not-yet-encoded CFR section binds when the
deferred branch's own text cites the same title, part and section (and the
same paragraph fragments) in a clause that links it, the rule that already
holds for a U.S.C. citation. The part-only form `§ 999` no longer binds. Each
acceptance has a known-bad twin that stays refused.
"""

from __future__ import annotations

import functools

import pytest

from axiom_encode.harness.source_completeness import (
    _cfr_dependency_citations,
    _reason_dependency_is_source_bound,
    analyze_complete_source_unit,
)
from axiom_encode.harness.validator_pipeline import (
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)

LEAF = "us/regulation/7/999/4/c/2"
SECTION = "us/regulation/7/999/4"
SRC_SIGN = "(2) Sponsor income. The sponsor income is determined under § 999.9(b).\n"
SRC_DISPLAY = (
    "(2) Sponsor income. The sponsor income is determined under 7 CFR 999.9(b).\n"
)
IMPRECISE = "does not name an exact missing dependency"


def _bound(reason: str, source: str, citation_path: str = LEAF) -> bool:
    return _reason_dependency_is_source_bound(
        reason, source, corpus_citation_path=citation_path, path=("2",)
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


# -- the grammar ------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("§ 999.9(b) is", [(("7", "999", "9"), ("b",))]),
        ("7 CFR 999.9(b)(1).", [(("7", "999", "9"), ("b", "1"))]),
        ("7 C.F.R. 999.9", [(("7", "999", "9"), ())]),
        ("us/regulation/7/999/9/b is", [(("7", "999", "9"), ("b",))]),
        ("us/regulation/7/999/9(b) is", [(("7", "999", "9"), ("b",))]),
        ("us/regulation/07/0999/9/b", [(("7", "999", "9"), ("b",))]),
        # Trailing zeros of a section stay significant.
        ("§ 999.90", [(("7", "999", "90"), ())]),
        # Not read: part-only, lists, ranges, lettered and hyphenated sections,
        # import references.
        ("§ 999", []),
        ("7 CFR part 999", []),
        ("§§ 999.9 and 999.10", []),
        ("§ 999.9-999.12", []),
        ("§ 999.9 through 999.12", []),
        ("§ 999.9a", []),
        ("§ 1.414-1", []),
        ("us:regulations/7-cfr/999/9/b#income", []),
    ],
)
def test_closed_cfr_grammar(text, expected):
    assert [
        (citation.identity, citation.fragments)
        for citation in _cfr_dependency_citations(text, unit_title="7")
    ] == expected


def test_section_sign_needs_a_cfr_unit_title():
    assert _cfr_dependency_citations("§ 999.9(b)", unit_title=None) == ()


# -- binding: each form, with its known-bad twins -------------------------


@pytest.mark.parametrize(
    "reason",
    [
        "Cannot be computed until § 999.9(b) is encoded.",
        "Cannot be computed until 7 CFR 999.9(b) is encoded.",
        "Cannot be computed until us/regulation/7/999/9/b is encoded.",
        "Cannot be computed until us/regulation/7/999/9(b) is encoded.",
    ],
)
@pytest.mark.parametrize("source", [SRC_SIGN, SRC_DISPLAY])
@pytest.mark.parametrize("citation_path", [LEAF, SECTION])
def test_cfr_dependency_binds_in_leaf_and_section_units(reason, source, citation_path):
    assert _bound(reason, source, citation_path)


@pytest.mark.parametrize(
    ("label", "reason", "source"),
    [
        ("wrong section", "Cannot be computed until § 999.2(b) is encoded.", SRC_SIGN),
        ("wrong part", "Cannot be computed until § 998.9(b) is encoded.", SRC_SIGN),
        (
            "wrong title",
            "Cannot be computed until 8 CFR 999.9(b) is encoded.",
            SRC_SIGN,
        ),
        (
            "wrong path title",
            "Cannot be computed until us/regulation/8/999/9/b is encoded.",
            SRC_SIGN,
        ),
        ("wrong fragment", "Cannot be computed until § 999.9(c) is encoded.", SRC_SIGN),
        ("missing fragment", "Cannot be computed until § 999.9 is encoded.", SRC_SIGN),
        (
            "extra fragment",
            "Cannot be computed until § 999.9(b)(1) is encoded.",
            SRC_SIGN,
        ),
        (
            "trailing zero twin",
            "Cannot be computed until § 999.90(b) is encoded.",
            SRC_SIGN,
        ),
        (
            "source cites nothing",
            "Cannot be computed until § 999.9(b) is encoded.",
            "(2) Sponsor income. The sponsor income is counted monthly.\n",
        ),
        (
            "source cites without a link",
            "Cannot be computed until § 999.9(b) is encoded.",
            "(2) Sponsor income. The table in § 999.9(b) lists the sponsor income.\n",
        ),
        (
            "generic reason",
            "Cannot be computed until the income rules are encoded.",
            SRC_SIGN,
        ),
        (
            "no missing-state claim",
            "The sponsor income is determined under § 999.9(b).",
            SRC_SIGN,
        ),
        (
            "own section",
            "Cannot be computed until § 999.4(b) is encoded.",
            "(2) Sponsor income. The sponsor income is determined under § 999.4(b).\n",
        ),
        (
            "range endpoint in the source",
            "Cannot be computed until § 999.9 is encoded.",
            "(2) Sponsor income is determined under § 999.9 through 999.12.\n",
        ),
        (
            "list in the source",
            "Cannot be computed until § 999.9 is encoded.",
            "(2) Sponsor income is determined under §§ 999.9 and 999.10.\n",
        ),
    ],
)
def test_known_bad_cfr_reasons_stay_refused(label, reason, source):
    assert not _bound(reason, source), label


def test_part_only_section_sign_no_longer_binds():
    # Accepted on main: `§ 999` was keyed on its number and found in
    # `§ 999.9(b)`.
    source = (
        "(a) Head.\n\n(b) Sponsor income. The sponsor income is determined "
        "under § 999.9(b).\n"
    )
    reason = "Cannot be computed until eligibility under § 999 is encoded."
    assert not _bound(reason, source, SECTION)
    issues = _analyze_issues(
        citation_path=SECTION,
        source=source,
        output="us:regulations/7-cfr/999/4/b#sponsor_income",
        reason=reason,
    )
    assert any(IMPRECISE in issue for issue in issues)


def test_bare_section_sign_number_no_longer_binds_in_a_cfr_unit():
    source = "(2) Sponsor income. The sponsor income is determined under § 11.\n"
    assert not _bound("Cannot be computed until § 11 is encoded.", source)


def test_display_citation_binds_in_a_statute_unit_and_section_sign_does_not():
    source = "(2) The amount is determined under 7 CFR 999.9(b).\n"
    assert _reason_dependency_is_source_bound(
        "Cannot be computed until 7 CFR 999.9(b) is encoded.",
        source,
        corpus_citation_path="us/statute/7/2014/c",
        path=("2",),
    )
    assert not _reason_dependency_is_source_bound(
        "Cannot be computed until § 999.9(b) is encoded.",
        "(2) The amount is determined under § 999.9(b).\n",
        corpus_citation_path="us/statute/7/2014/c",
        path=("2",),
    )


def test_end_to_end_leaf_unit_deferral_is_accepted():
    issues = _analyze_issues(
        citation_path=LEAF,
        source=SRC_SIGN,
        output="us:regulations/7-cfr/999/4/c/2/2#sponsor_income",
        reason="Cannot be computed until 7 CFR 999.9(b) is encoded.",
    )
    assert not any(IMPRECISE in issue for issue in issues)


def test_end_to_end_wrong_section_stays_refused():
    issues = _analyze_issues(
        citation_path=LEAF,
        source=SRC_SIGN,
        output="us:regulations/7-cfr/999/4/c/2/2#sponsor_income",
        reason="Cannot be computed until 7 CFR 999.2(b) is encoded.",
    )
    assert any(IMPRECISE in issue for issue in issues)


# -- the definitional link --------------------------------------------------


@pytest.mark.parametrize("link", ["as defined in", "as defined at", "as defined by"])
@pytest.mark.parametrize(
    ("citation", "reason"),
    [
        ("8 CFR 103.12(a)", "Cannot be computed until 8 CFR 103.12(a) is encoded."),
        ("8 U.S.C. 1631(b)", "Cannot be computed until 8 U.S.C. 1631(b) is encoded."),
    ],
)
def test_definitional_link_that_closes_its_phrase_binds(link, citation, reason):
    source = (
        f"(7) For this section, the term means lawfully present {link} {citation}.\n"
    )
    assert _bound(reason, source, "us/regulation/7/999/4/a/7")


def test_parenthesized_definitional_link_binds():
    source = (
        "(1) In general. The term means a qualifying child of the taxpayer "
        "(as defined in section 152(c)) who has not attained age 17.\n"
    )
    assert _reason_dependency_is_source_bound(
        "Cannot be computed until 26 U.S.C. 152(c) is encoded.",
        source,
        corpus_citation_path="us/statute/26/24/c",
        path=("1",),
    )


@pytest.mark.parametrize(
    ("label", "source"),
    [
        (
            "phrase continues past the citation",
            "(7) The term means lawfully present as defined at 8 CFR 103.12(a) "
            "and adjusted by the agency.\n",
        ),
        (
            "negated link",
            "(7) The term means lawfully present other than as defined at "
            "8 CFR 103.12(a).\n",
        ),
        (
            "not as defined",
            "(7) The term does not mean lawfully present as defined at "
            "8 CFR 103.12(a).\n",
        ),
        (
            "no definitional link",
            "(7) The term means lawfully present within the meaning of "
            "8 CFR 103.12(a).\n",
        ),
        (
            "another provision is defined",
            "(7) The term means lawfully present as defined at 8 CFR 103.12(b).\n",
        ),
    ],
)
def test_known_bad_definitional_links_stay_refused(label, source):
    assert not _bound(
        "Cannot be computed until 8 CFR 103.12(a) is encoded.",
        source,
        "us/regulation/7/999/4/a/7",
    ), label


@pytest.mark.parametrize(
    ("label", "source", "reason"),
    [
        (
            "U.S.C. phrase continues past the citation",
            "(7) The term means lawfully present as defined in 8 U.S.C. 1631(b) "
            "and adjusted by the agency.\n",
            "Cannot be computed until 8 U.S.C. 1631(b) is encoded.",
        ),
        (
            "U.S.C. another fragment is defined",
            "(7) The term means lawfully present as defined in 8 U.S.C. 1631(c).\n",
            "Cannot be computed until 8 U.S.C. 1631(b) is encoded.",
        ),
        (
            "U.S.C. negated link",
            "(7) The term means lawfully present other than as defined in "
            "8 U.S.C. 1631(b).\n",
            "Cannot be computed until 8 U.S.C. 1631(b) is encoded.",
        ),
    ],
)
def test_known_bad_usc_definitional_links_stay_refused(label, source, reason):
    assert not _bound(reason, source, "us/regulation/7/999/4/a/7"), label


def test_known_bad_relative_usc_definitional_link_stays_refused():
    source = (
        "(1) In general. The term means a qualifying child of the taxpayer "
        "(as defined in section 152(d)) who has not attained age 17.\n"
    )
    assert not _reason_dependency_is_source_bound(
        "Cannot be computed until 26 U.S.C. 152(c) is encoded.",
        source,
        corpus_citation_path="us/statute/26/24/c",
        path=("1",),
    )


def test_negation_before_another_cfr_citation_still_resets_the_link():
    # The dot of the earlier `§ 999.1` is not a clause stop, so the
    # `other than` in front of it stays in the defining clause.
    source = (
        "(2) The amount, other than as provided in § 999.1 and as defined in "
        "§ 999.9(b), is counted.\n"
    )
    assert not _bound("Cannot be computed until § 999.9(b) is encoded.", source)


@pytest.mark.parametrize(
    "reason",
    [
        "Cannot be computed until 7 CFR 999.1 and 7 CFR 999.9(b) are encoded.",
        "Cannot be computed until § 999.1 and § 999.9(b) are encoded.",
    ],
)
def test_coordinated_cfr_list_binds_as_the_usc_list_does(reason):
    assert _bound(reason, SRC_DISPLAY)
    assert _bound(
        "Cannot be computed until 26 U.S.C. 151 and 26 U.S.C. 152(c) are encoded.",
        "(2) The amount is determined under 26 U.S.C. 152(c).\n",
    )


def test_coordinated_cfr_list_without_the_cited_section_stays_refused():
    assert not _bound(
        "Cannot be computed until 7 CFR 999.1 and 7 CFR 999.2(b) are encoded.",
        SRC_DISPLAY,
    )


def test_paragraph_range_in_the_source_binds_its_first_paragraph_only():
    # The source cites (b) itself, so (b) binds; the range's other end is not
    # read as a citation of its own.
    source = "(2) Income is determined under § 999.9(b) through (d).\n"
    assert _bound("Cannot be computed until § 999.9(b) is encoded.", source)
    assert not _bound("Cannot be computed until § 999.9(d) is encoded.", source)


@pytest.mark.parametrize(
    ("reason", "source"),
    [
        (
            "Cannot be computed until § 999.9 is encoded.",
            "(2) Income is determined under § 999.9(b) through 999.12.\n",
        ),
        (
            "Cannot be computed until § 999.9 is encoded.",
            "(2) Income is determined under § 999.9(b)-999.12.\n",
        ),
        (
            "Cannot be computed until § 999.9(b) is encoded.",
            "(2) Income is determined under § 999.9(b)(1) through 999.12.\n",
        ),
        (
            "Cannot be computed until us/regulation/7/999/9/b is encoded.",
            "(2) Income is determined under us/regulation/7/999/9/b(1)-999.12.\n",
        ),
    ],
)
def test_range_with_fragments_in_the_source_stays_refused(reason, source):
    # A shorter fragment tail must not dodge the range guard.
    assert not _bound(reason, source)


def test_section_sign_of_another_title_stays_refused():
    source = "(2) The sponsor income is determined under § 999.9(b) of title 8.\n"
    assert not _bound("Cannot be computed until 7 CFR 999.9(b) is encoded.", source)
    assert not _bound("Cannot be computed until § 999.9(b) is encoded.", source)


def test_section_sign_of_this_chapter_binds():
    source = "(2) The sponsor income is determined under § 999.9(b) of this chapter.\n"
    assert _bound("Cannot be computed until 7 CFR 999.9(b) is encoded.", source)


@pytest.mark.parametrize("tail", ["of title 8", "of the Act"])
def test_display_citation_of_another_instrument_stays_refused(tail):
    source = f"(2) The sponsor income is determined under 7 CFR 999.9(b) {tail}.\n"
    assert not _bound("Cannot be computed until 7 CFR 999.9(b) is encoded.", source)


@pytest.mark.parametrize(
    ("source", "reason"),
    [
        (
            "(7) The term means lawfully present as defined in 8 U.S.C. 1631(b), "
            "and adjusted by the agency.\n",
            "Cannot be computed until 8 U.S.C. 1631(b) is encoded.",
        ),
        (
            "(7) The term means lawfully present as defined at 8 CFR 103.12(a), "
            "but does not include parolees.\n",
            "Cannot be computed until 8 CFR 103.12(a) is encoded.",
        ),
    ],
)
def test_comma_after_an_unopened_definitional_phrase_stays_refused(source, reason):
    assert not _bound(reason, source, "us/regulation/7/999/4/a/7")


def test_comma_enclosed_definitional_phrase_binds():
    source = "(7) Income, as defined at 8 CFR 103.12(a), is counted.\n"
    assert _bound(
        "Cannot be computed until 8 CFR 103.12(a) is encoded.",
        source,
        "us/regulation/7/999/4/a/7",
    )


@pytest.mark.parametrize(
    "source",
    [
        "(2) Income is determined under us/regulation/7/999/9 through 999.12.\n",
        "(2) Income is determined under us/regulation/7/999/9 to "
        "us/regulation/7/999/12.\n",
    ],
)
def test_path_range_in_the_source_stays_refused(source):
    assert not _bound("Cannot be computed until § 999.9 is encoded.", source)


@pytest.mark.parametrize("tail", ["in title 8", "under title 8", "of Title 8"])
def test_section_sign_in_another_title_stays_refused(tail):
    source = f"(2) The sponsor income is determined under § 999.9(b) {tail}.\n"
    assert not _bound("Cannot be computed until § 999.9(b) is encoded.", source)


@pytest.mark.parametrize(
    ("prior", "citation", "reason"),
    [
        ("§ 999.1a", "§ 999.9(b)", "Cannot be computed until § 999.9(b) is encoded."),
        (
            "§§ 999.1 and 999.2",
            "§ 999.9(b)",
            "Cannot be computed until § 999.9(b) is encoded.",
        ),
        (
            "§ 999.1 of title 8",
            "§ 999.9(b)",
            "Cannot be computed until § 999.9(b) is encoded.",
        ),
        (
            "§ 999.1a",
            "26 U.S.C. 152(c)",
            "Cannot be computed until 26 U.S.C. 152(c) is encoded.",
        ),
    ],
)
def test_negation_before_an_unread_citation_still_resets_the_link(
    prior, citation, reason
):
    source = (
        f"(2) The amount is counted, other than as provided in {prior} or as "
        f"defined in {citation}.\n"
    )
    assert not _bound(reason, source)


@pytest.mark.parametrize(
    "tail",
    ["of 8 CFR", "in 8 CFR", "of 8 C.F.R.", "of 8 CFR chapter I", ", 8 CFR", "(8 CFR)"],
)
def test_section_sign_with_another_cfr_title_in_its_clause_stays_refused(tail):
    source = f"(2) The sponsor income is determined under § 999.9(b) {tail}.\n"
    assert not _bound("Cannot be computed until § 999.9(b) is encoded.", source)


def test_section_sign_with_the_units_own_title_in_its_clause_binds():
    source = "(2) The sponsor income is determined under § 999.9(b) of 7 CFR.\n"
    assert _bound("Cannot be computed until § 999.9(b) is encoded.", source)
