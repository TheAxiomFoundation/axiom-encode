"""A rule's `source:` that names parts of its own U.S. Code unit stays in the unit."""

from __future__ import annotations

import pytest

from axiom_encode.harness.source_completeness import _paths_from_source_reference
from axiom_encode.harness.us_code_source_labels import read_unit_source_label
from axiom_encode.harness.validator_pipeline import (
    find_out_of_scope_rule_source_issues,
)

# Labels of stored encodes that the scope check refused, and the parts they name.
IN_THE_UNIT = [
    ("us/statute/42/18795a/c/3", "42 USC 18795a(c)(3)(A), (A)(i)", ["a", "a i"]),
    (
        "us/statute/42/18795a/c/4",
        "42 USC 18795a(c)(4)(A)(i), (B)(i), (C)(i)(II)",
        ["a i", "b i", "c i ii"],
    ),
    (
        "us/statute/42/18795a/c/4",
        "42 USC 18795a(c)(4), (A)(i)-(ii), (C)(ii)(I)-(II)",
        ["", "a i", "a ii", "c ii i", "c ii ii"],
    ),
    ("us/statute/26/1402/j", "26 USC 1402(j)(1), (1)(B), and (3)", ["1", "1 b", "3"]),
    ("us/statute/26/62/b", "26 USC 62(b)(3)(B), (3)(B)(ii), (1)(C)", None),
    ("us/statute/7/2014/e/1", "7 USC 2014(e)(1)(A)(i)(I)-(II), (B)(i)(I)-(II)", None),
    ("us/statute/7/2012/l", "7 USC 2012(l), (1), (2)(A)–(D)", None),
    ("us/statute/26/911/a", "us/statute/26/911/a(1)", ["1"]),
    ("us/statute/7/2017/e", "us/statute/7/2017/e(1), us/statute/7/2017/e(1)(A)", None),
    (
        "us/statute/26/170/p",
        "26 USC 170(p), including paragraphs (1) and (2)",
        ["", "1", "2"],
    ),
    ("us/statute/42/1382b/d/2", "42 U.S.C. 1382b(d)(2), including (A) and (B)", None),
    (
        "us/statute/26/199A/g/3",
        "26 USC 199A(g)(3)(A), including (i) and (ii)",
        ["a", "a i", "a ii"],
    ),
    ("us/statute/26/152/d/2", "26 USC 152(d)(2), chapeau and (A)–(C)", None),
    ("us/statute/7/2012/j/6", "7 USC 2012(j)(6) chapeau and (B)", ["", "b"]),
    ("us/statute/42/1382/h", "42 USC 1382(h), chapeau and paragraphs (1)–(4)", None),
]
WITH_A_REMARK = [
    ("us/statute/7/2017/a", "7 USC 2017(a), proviso"),
    ("us/statute/42/1481", "42 USC 1481, second sentence, security"),
    ("us/statute/42/1481", "42 USC 1481, fifth sentence, securities and proceeds"),
    ("us/statute/26/1/a", "26 USC 1(a), chapeau and tax table"),
    ("us/statute/26/112/b", "26 USC 112(b), chapeau, (1), (2), and final sentence"),
]
# Labels of stored encodes that also name a provision outside the unit.
OUTSIDE = [
    ("us/statute/26/911/a", "26 USC 911(a), 42 USC 1320d"),
    (
        "us/statute/7/2017/a",
        "7 USC 2017(a), income determined under section 2014(d) and (e)",
    ),
    (
        "us/statute/26/152/f/5",
        "26 USC 152(f)(5), including (A) and (B), for purposes of 152(c)(1)(D)",
    ),
    (
        "us/statute/26/152/f/1",
        "26 USC 152(f)(1)(B), for relationships in 152(f)(1)(A)(i) and 152(f)(4)",
    ),
    (
        "us/statute/26/32/c/4",
        "26 USC 32(c)(4), first sentence; purposes limited to 32(c)(1)(A)(ii)(I) "
        "and 32(c)(3)(C)",
    ),
    # And labels written for this test.
    ("us/statute/26/24/h/3", "26 USC 24(h)(3), (4)"),
    ("us/statute/26/152/f/1", "26 USC 152(f)(1), (f)(2)"),
    ("us/statute/26/911/a", "26 USC 911(a), and (b)(2)"),
    ("us/statute/26/911/a", "26 USC 911(a), 912"),
    ("us/statute/26/911/a", "26 USC 911(a), 26 USC 911(b)"),
    ("us/statute/26/911/a", "us/statute/26/911/b(1)"),
    ("us/statute/26/911/a", "26 USC 911(a), b"),
    ("us/statute/26/911/a", "26 USC 911(a), subsection b"),
    ("us/statute/26/911/a", "26 USC 911(a), section b"),
    ("us/statute/26/911/a", "26 USC 911(a), and note"),
    ("us/statute/42/1381", "42 USC 1381, subsections a and b"),
    ("us/statute/42/1381", "42 USC 1381-(a)"),
    ("us/statute/42/1381", "42 USC 1381 through (c)"),
    ("us/statute/26/911/a", "26 USC 911(a), HIPAA"),
    ("us/statute/26/911/a", "26 USC 911(a), irc 152"),
    ("us/statute/26/911/a", "26 USC 911(a), proviso, (b)"),
    ("us/statute/26/170/p", "26 USC 170(p), as limited by subsection (b)(1) and (2)"),
    ("us/statute/42/402/a", "42 USC 402(a)(2), 416(l)"),
    ("us/statute/7/2017/a", "42 USC 2017(a)(1)"),
]
# (i) and (ii) may be clauses here or subsections of a long section.
TWO_PLACES = [
    ("us/statute/26/152/b", "26 USC 152(b)(3)(B), (i), (ii)"),
    ("us/statute/26/62/a/21", "26 USC 62(a)(21)(A)(ii), (I)-(III)"),
]


def _issues(source: str, unit: str) -> list[str]:
    content = (
        "format: rulespec/v1\nrules:\n  - name: probe\n    kind: derived\n"
        f"    entity: Person\n    dtype: Judgment\n    period: Year\n    source: '{source}'\n"
        "    versions:\n      - effective_from: '2026-01-01'\n        formula: a or b\n"
    )
    return find_out_of_scope_rule_source_issues(content, requested_source=unit)


@pytest.mark.parametrize(("unit", "source", "parts"), IN_THE_UNIT)
def test_labels_of_the_unit_are_in_scope(unit, source, parts):
    label = read_unit_source_label(source, unit)

    assert label is not None
    assert not label.remarks
    if parts is not None:
        assert label.paths == tuple(tuple(part.split()) for part in parts)
    assert _issues(source, unit) == []


@pytest.mark.parametrize(("unit", "source"), WITH_A_REMARK)
def test_a_remark_in_words_names_no_section(unit, source):
    label = read_unit_source_label(source, unit)

    assert label is not None
    assert label.remarks
    assert _issues(source, unit) == []


@pytest.mark.parametrize(("unit", "source"), OUTSIDE)
def test_a_label_outside_the_unit_is_still_refused(unit, source):
    assert read_unit_source_label(source, unit) is None
    assert len(_issues(source, unit)) == 1


@pytest.mark.parametrize(("unit", "source"), TWO_PLACES)
def test_a_label_with_two_possible_places_is_still_refused(unit, source):
    assert read_unit_source_label(source, unit) is None
    assert len(_issues(source, unit)) == 1


@pytest.mark.parametrize(
    ("unit", "source"),
    [
        ("us/regulation/7/273/4", "7 CFR 273.4(a), (1)"),
        ("us-co/statute/39/39-22-104", "39-22-104, proviso"),
        ("26 USC 911(a)", "26 USC 911(a), proviso"),
        ("us/statute/26/911/a", "section 911(a), proviso"),
        # "including" names a part of paragraph (2), and paragraph (3) is none.
        ("us/statute/26/24/b/2", "26 USC 24(b)(2), including paragraph (3)"),
        # A citation of other law holds a number, so it is no remark.
        ("us/statute/26/911/a", "26 USC 911(a), 45 cfr 164.502"),
        ("us/statute/26/911/a", "26 USC 911(a), hipaa section 264"),
    ],
)
def test_other_forms_are_left_to_the_reading_before(unit, source):
    assert read_unit_source_label(source, unit) is None


@pytest.mark.parametrize("law", ["45 cfr 164.502", "hipaa section 264"])
def test_the_reading_before_misses_other_law_in_lower_case(law):
    # A known gap of the older reading: this reader leaves the label to it.
    source, unit = f"26 USC 911(a), {law}", "us/statute/26/911/a"

    assert read_unit_source_label(source, unit) is None
    assert _issues(source, unit) == []


def _cited(source: str, unit: str, *, principal: bool = True):
    return _paths_from_source_reference(
        source, corpus_citation_path=unit, list_continuations=principal
    )


def test_a_principal_output_covers_the_parts_that_it_names_after_the_unit():
    unit = "us/statute/26/170/p"

    for source in (
        "26 USC 170(p), including paragraphs (1) and (2)",
        "26 USC 170(p), (p)(1), and (p)(2)",
        "26 USC 170(p), chapeau and (1)-(2)",
    ):
        assert _cited(source, unit) == {(), ("1",), ("2",)}
        assert _cited(source, unit, principal=False) == {()}


def test_a_remark_or_an_exclusion_covers_no_further_part():
    unit = "us/statute/26/170/p"

    for source in (
        "26 USC 170(p), including paragraphs (1) and (2), second sentence",
        "26 USC 170(p), except paragraphs (1) and (2)",
        "26 USC 170(p), excluding (1) and (2)",
        "26 USC 170(p), not (1)",
    ):
        assert _cited(source, unit) == {()}


def test_a_citation_of_a_part_does_not_cover_the_whole_unit():
    assert _cited("26 USC 170(p)(1), 26 USC 170(p)", "us/statute/26/170/p") == {("1",)}


def test_a_repeated_citation_of_a_whole_section_sets_the_levels_of_its_labels():
    assert _cited("42 USC 1481, 42 USC 1481(1)-(3)", "us/statute/42/1481") == {
        ("1",),
        ("2",),
        ("3",),
    }
    assert _cited("26 USC 63, 26 USC 63(c)(1), (2)", "us/statute/26/63") == {
        ("c", "1"),
        ("c", "2"),
    }


def test_the_parts_come_on_top_of_the_reading_before():
    unit = "us/statute/26/170/p"

    assert _cited("26 USC § 170(p)(1), 26 USC 170(p)", unit) == {(), ("1",)}


def test_a_unit_that_skips_a_level_is_left_to_the_reading_before():
    unit = "us/statute/42/402/a/A"

    assert read_unit_source_label("42 USC 402(a)(A), (B)", unit) is None
