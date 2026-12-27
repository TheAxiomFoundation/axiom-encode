"""The title number of a `7 CFR § 273.9` citation is not a rule value.

The numeric tokenizer reads a Code of Federal Regulations citation whole,
with or without the section sign. The recall view deleted `§ 273.9` first and
left `7 CFR`, which is no longer a citation, so both numeric gates demanded a
named scalar for the title: typed numeric recall and the positional
occurrence view.

The recall text is not changed. The US locator filter drops the title from
the numeric inventory, and only when a re-read of the recall text with the
title digits blanked yields every other occurrence unchanged. The filter
then compares its result with the result it has without titles, occurrence
by occurrence: the difference must lie inside title digits. So each gate
reads the inventory it has without the rule, or that inventory without
title occurrences. Typed recall keeps a title demanded when the source text
holds another number of the same value.

A title is one positive shape on one line: a number from 1 to 50, the marker
`CFR` or `C.F.R.`, one or two section signs and a dotted `part.section`
number, with nothing before the number that binds it.

All source text here is synthetic.
"""

from __future__ import annotations

import functools
import random
from collections import Counter

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.validator_pipeline import (
    _numeric_profile_for_citation_path,
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)

MANUAL = "us-zz/manual/agency/snap/570-reporting-changes/block-1"
REGULATION = "us-zz/regulation/code/17/676/page-7"
STATUTE = "us-zz/statute/12/34"
NON_US = "uk/legislation/uksi/2013/376/regulation/22"
PROFILES = ("legacy", "en-US")
PREFIX = "[complete-source-unit:numeric-recall] Authoritative corpus numeric value "


def _extractor(profile: str):
    return functools.partial(
        extract_typed_numeric_inventory_occurrences_from_text, profile=profile
    )


def _occurrence_view(source: str, citation: str, profile: str) -> list[float]:
    """The numbers the encode eval's occurrence count demands."""

    return sorted(
        occurrence.value
        for occurrence in sc.complete_source_numeric_recall_occurrences(
            source,
            corpus_citation_path=citation,
            extract_numeric_occurrences=_extractor(profile),
        )
    )


def _analysis(source: str, profile: str, citation: str = MANUAL):
    candidate = yaml.safe_dump({"format": "rulespec/v1", "module": {}, "rules": []})
    return sc.analyze_complete_source_unit(
        candidate,
        source,
        corpus_citation_path=citation,
        test_cases=[],
        extract_numeric_occurrences=_extractor(profile),
        extract_numeric_grounding_occurrences=functools.partial(
            extract_typed_numeric_occurrences_from_text, profile=profile
        ),
        extract_named_scalars=extract_named_scalar_occurrences,
        numeric_value_is_grounded=numeric_value_is_grounded,
    )


def _typed_values(source: str, profile: str) -> tuple[float, ...]:
    """Typed recall's own inventory, with multiplicity."""

    return _analysis(source, profile).source_numeric_occurrence_values


def _typed_recall(source: str, citation: str, profile: str) -> list[float]:
    """The values typed numeric recall demands of a module without scalars."""

    issues = _analysis(source, profile, citation).issues
    return sorted(
        {
            float(issue[len(PREFIX) :].split(" ", 1)[0])
            for issue in issues
            if issue.startswith(PREFIX)
        }
    )


def _assert_both_gates(source: str, citation: str, profile: str, demanded) -> None:
    assert _occurrence_view(source, citation, profile) == sorted(demanded)
    assert _typed_recall(source, citation, profile) == sorted(set(demanded))


def _views(source: str, profile: str, path: str = MANUAL) -> tuple[Counter, Counter]:
    return (
        Counter(_occurrence_view(source, path, profile)),
        Counter(_typed_recall(source, path, profile)),
    )


RULE = "Report a change within 10 days if income exceeds $500."

# Citation shapes whose title is dropped. Each is placed after `RULE`, whose
# 10 and 500 must stay demanded.
MASKED_CITATIONS = (
    "7 CFR § 273.12(d)",
    "7 CFR § 273.12",
    "7 CFR §273.12(a)(1)(i)",
    "7 CFR §§ 273.9(a), 273.10(c)",
    "7 C.F.R. § 273.2(i)(3)(i)",
    "7 C.F.R § 273.2(f)",
    "45 CFR § 400.2(d)",
    "50 CFR § 17.11",
    "See: 7 CFR § 273.9(b)(1)",
    "(Imp: 7 CFR § 273.10(e))",
    "Reference: 7 CFR § 273.11(c)",
    "The agency acts under 7 CFR § 273.12(d) in each case.",
    "7 CFR § 273.9(a) & 7 CFR § 273.10(c)",
    "7\u00a0CFR\u00a0§\u00a0273.12(d)",
    "See Appendix 7 CFR § 273.9(a)",
    "Income tax 26 CFR § 1.32-2",
)


def _switch_rule_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sc, "_us_cfr_section_sign_title_spans", lambda text: ())


def _titles(source: str) -> Counter:
    return Counter(
        float(source[start:end])
        for start, end in sc._us_cfr_section_sign_title_spans(source)
    )


def _assert_only_titles_dropped(
    source: str, profile: str, monkeypatch: pytest.MonkeyPatch, path: str = MANUAL
) -> tuple[Counter, Counter]:
    """Each gate reads what it reads without the rule, minus titles only.

    Returns the values the rule dropped from the occurrence view and from
    typed recall.
    """

    titles = _titles(source)
    occurrence, typed = _views(source, profile, path)
    with monkeypatch.context() as patch:
        _switch_rule_off(patch)
        occurrence_off, typed_off = _views(source, profile, path)

    assert not occurrence - occurrence_off
    assert not typed - typed_off
    assert occurrence_off - occurrence <= titles
    assert set(typed_off - typed) <= set(titles)
    # A title that typed recall drops is dropped at every occurrence.
    assert all(occurrence[value] == 0 for value in typed_off - typed)
    return occurrence_off - occurrence, typed_off - typed


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("citation_text", MASKED_CITATIONS)
@pytest.mark.parametrize("path", (MANUAL, REGULATION, STATUTE))
def test_title_of_a_complete_cfr_section_sign_citation_is_not_demanded(
    citation_text: str, path: str, profile: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = f"{RULE}\n\n{citation_text}\n\nReissued March 1, 2012"

    _assert_both_gates(source, path, profile, [10, 500])
    dropped, _typed = _assert_only_titles_dropped(source, profile, monkeypatch, path)
    assert dropped == _titles(source)


@pytest.mark.parametrize("profile", PROFILES)
def test_section_sign_and_plain_spellings_read_alike(profile: str) -> None:
    with_sign = f"{RULE}\n\n7 CFR § 273.12(d)"
    without_sign = f"{RULE}\n\n7 CFR 273.12(d)"

    assert _views(with_sign, profile) == _views(without_sign, profile)


@pytest.mark.parametrize("profile", PROFILES)
def test_recall_text_is_not_changed(profile: str) -> None:
    source = "Allow 20 days for the report. 7 CFR § 273.9(b)(1) Deduct $177."
    with sc._us_manual_prose_scope(MANUAL):
        recall = sc.authoritative_numeric_recall_text(
            source, corpus_citation_path=MANUAL
        )

    assert "7 CFR (b)(1)" in recall
    assert sc._us_cfr_title_recall_spans(
        source, recall, corpus_citation_path=MANUAL
    ) == ((30, 31),)
    _assert_both_gates(source, MANUAL, profile, [20, 177])


# A number before `CFR §` that is not a title: the shape is incomplete, or a
# sign or number binds it. The gates read these as without the rule.
NOT_TITLES = (
    # A currency sign makes the number an amount, across any horizontal space.
    "The fee is $7 CFR § 273.12(d).",
    "The fee is $ 7 CFR § 273.12(d).",
    "The fee is $  7 CFR § 273.10(f).",
    "The fee is $\u2009 7 CFR § 273.12(d).",
    "The fee is $\u202f7 CFR § 273.12(d).",
    "The fee is $" + " " * 72 + "7 CFR § 273.9.",
    # A number above 50 is not a title of the Code.
    "A household of 75 CFR § 273.1(a) members.",
    "Pay 51 CFR § 273.9(a) dollars.",
    "Count 0 CFR § 273.9(a) members.",
    # A part without a dotted section is not this shape.
    "At least 7 CFR § 273 applies.",
    "At least 7 CFR § 273(a) applies.",
    # The title and the marker stand on separate lines.
    "The limit for a household is 7\nCFR § 273.1(a) defines a household.",
    # The number is part of a decimal, a grouped number or a range.
    "Multiply by 1.7 CFR § 273.9(a) for the result.",
    "A total of 1,7 CFR § 273.9(a) for the result.",
    "Sections 273.2-7 CFR § 273.9(a) apply.",
    # An operator or a number before it binds the number.
    "Multiply 3 x 7 CFR § 273.9(a) for the result.",
    "Multiply 3 x\u20097 CFR § 273.9(a) for the result.",
    "Multiply 3 x  7 CFR § 273.10(f) for the result.",
    "Multiply 3 × 7 CFR § 273.9(a) for the result.",
    "Multiply 3x 7 CFR § 273.9(a) for the result.",
    "Multiply 3 * 7 CFR § 273.9(a) for the result.",
    "Divide 1 / 7 CFR § 273.9(a) for the result.",
    "Subtract 30 - 7 CFR § 273.9(a) for the result.",
    "Subtract 30 -  7 CFR § 273.10(f) for the result.",
    "Add 30 + 7 CFR § 273.9(a) for the result.",
    "Add 30 +  7 CFR § 273.10(f) for the result.",
    "The rows are 12 7 CFR § 273.9(a) in the table.",
    "Gross income limit  130    7 CFR § 273.9    100 net",
    "Gross income limit\t130\t\t7 CFR § 273.9\t\t100",
    "Subtract 30 x\n7 CFR § 273.9 for the result.",
    "The fee is $\n7 CFR § 273.9.",
    # A dash before it, also after a word.
    "The limit - 7 CFR § 273.9 applies.",
    "Reference - 7 CFR § 273.11(c)",
    # A number and a list or range connector before it.
    "From 5 to 7 CFR § 273.9 days.",
    "between 5 and 7 CFR § 273.9(a)",
    "ages 6 to 17 CFR § 273.7(b)",
    "sizes 5, 6, 7 CFR § 273.9 apply",
    "limits of 130, 7 CFR § 273.9",
    "3 or 7 CFR § 273.9 members",
    "1 through 7 CFR § 273.9 members",
    "5\nto 7 CFR § 273.9",
    "5 to\n7 CFR § 273.9",
    "5 units to 7 CFR § 273.9",
    "5%, 7 CFR § 273.9",
    "5 percent, 7 CFR § 273.9",
    "Members 5 and 7 CFR § 273.9 apply",
    # A dash or asterisk bullet.
    "- 7 CFR § 273.9",
    "* 7 CFR § 273.9",
    # A three-letter upper-case currency code before it.
    "USD 24 CFR § 273.9",
    "EUR 24 CFR § 273.9",
    # No section sign, or another marker.
    "At least 7 CFRs § 273.9(a) apply.",
    "At least 7 CFR Part 273 applies.",
    "At least 7 FR § 273.9(a) applies.",
    "At least 7 cfr § 273.9(a) applies.",
    "At least 7 U.S.C. § 2014(e) applies.",
)


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("source", NOT_TITLES)
def test_similar_shape_keeps_the_reading_without_the_rule(
    source: str, profile: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert sc._us_cfr_section_sign_title_spans(source) == ()
    with_rule = _views(source, profile)
    _switch_rule_off(monkeypatch)

    assert with_rule == _views(source, profile)


# Sources where the number before `CFR §` is a rule value: it must be
# demanded by both gates.
DEMANDED_VALUES = (
    ("The fee is $7 CFR § 273.12(d).", 7),
    ("The fee is $ 7 CFR § 273.12(d).", 7),
    ("The fee is $\u2009 7 CFR § 273.12(d).", 7),
    ("A household of 75 CFR § 273.1(a) members.", 75),
    ("Subtract 30 - 7 CFR § 273.9(a) for the result.", 7),
    ("From 5 to 7 CFR § 273.9 days.", 7),
    ("ages 6 to 17 CFR § 273.7(b)", 17),
    ("sizes 5, 6, 7 CFR § 273.9 apply", 7),
    ("USD 24 CFR § 273.9", 24),
    ("The limit - 7 CFR § 273.9 applies.", 7),
    ("The fee is $\n7 CFR § 273.9.", 7),
    ("5\nto 7 CFR § 273.9", 7),
    ("5 to\n7 CFR § 273.9", 7),
    ("5 units to 7 CFR § 273.9", 7),
    ("5%, 7 CFR § 273.9", 7),
    ("Members 5 and 7 CFR § 273.9 apply", 7),
)


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize(("source", "value"), DEMANDED_VALUES)
def test_bound_number_before_the_marker_stays_demanded(
    source: str, value: float, profile: str
) -> None:
    assert value in _occurrence_view(source, MANUAL, profile)
    assert value in _typed_recall(source, MANUAL, profile)


# Rule values next to a dropped title keep their demand.
NEIGHBORS = (
    ("Certify for 12 months. 7 CFR § 273.10(f)", [12]),
    ("7 CFR § 273.10(f) Certify for 12 months.", [12]),
    ("7 CFR § 273.9(a)(1) sets the limit at $130.", [130]),
    ("Deduct $177 (7 CFR § 273.9(d)(1)) and $20.", [20, 177]),
    ("Children under age 7 are exempt. 7 CFR § 273.7(b)", [7]),
    ("7 CFR § 273.7(b) Children under age 7 are exempt.", [7]),
    ("45 CFR § 400.2(d) allows 8 months of assistance.", [8]),
)


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize(("source", "demanded"), NEIGHBORS)
def test_values_next_to_the_citation_stay_demanded(
    source: str, demanded: list[float], profile: str
) -> None:
    _assert_both_gates(source, MANUAL, profile, demanded)


# Texts in which a blanked title changes the reading of a neighbour: a value
# before it joins the leftover marker, or another citation leftover after it
# (`7 U.S.C.`, `7 cfr`, `7 CFR` of a part, a bound `7 CFR`) takes the next
# number as its section. The re-read differs, so no title is dropped and no
# other value changes. Each entry names a real value that both gates demand
# without the rule (legacy profile).
REREAD_DIFFERS = (
    ("7 CFR § 273.10\n7 U.S.C. § 2014\n24 months", 24),
    (
        "Authority:\n7 CFR § 273.9\n7 U.S.C. § 2014\n\n"
        "130 percent of the poverty level applies.",
        1.3,
    ),
    ("Legal basis: 7 CFR § 273.8 7 U.S.C. § 2014\n60 years or older", 60),
    ("7 CFR § 273.2\n7 CFR § 273\n10 days", 10),
    ("7 CFR § 273.10\n7 cfr § 273.2\n24 months", 24),
    ("7 CFR § 273.9 7 CFR § 273.10\n10 days", 10),
    ("Legal basis: 7 CFR § 273.2 45 CFR § 400.2\n30 days to process", 30),
    ("7 CFR §§ 273.9, 273.10 7 CFR § 273.12\n10 days", 10),
    ("The period may not exceed 12\n7 CFR § 273.10\n24 months applies.", 12),
    ("Limited to 3\n7 CFR § 273.24\n36 month period", 3),
    ("Household size 8\n7 CFR § 273.10\n1,751 dollars per month", 8),
    ("Resource limit $2,000\n7 CFR § 273.8\n60 years or older: $3,000", 2000),
)
# Texts of the same kinds without a named value: no demand may appear,
# disappear or change, in either profile.
OTHER_TEXTS = (
    "Authority: 7 CFR § 273.9\n7 U.S.C. § 2014\n\n$2,000 is the limit.",
    "7 U.S.C. § 2014\n7 CFR § 273.9\n\n$2,000 is the limit.",
    "7 CFR § 273.10\n42 U.S.C. § 1382\n$2,000 for an individual",
    "7 CFR § 273.9\n1 291\n2 535",
    "7 CFR § 273.10\n30 100",
    "7 CFR § 273.9 7 CFR § 273.10\n(1) 20 percent",
    "Authority\t7 CFR § 273.9\t7 CFR § 273.10\n130\t100",
    "Standard deduction: $198 7 CFR § 273.9\n7 CFR § 273.10(f)",
    "Deduct $20 7 CFR § 273.9\n7 CFR § 273.2",
    "26 CFR § 1.32-2\t7 CFR § 273.10\t30  30% of net income",
    "7 CFR § 273.9 7 CFR § 273.10 30 30% of net income",
    "7 CFR § 273.10\n24 months applies.",
    "Standard deduction $20\n7 CFR § 273.9\n6 or more members",
    "See: Chapter 535.3 . 7 CFR §273.24(c)(5) 04 Yes N/A Pregnant",
    "7 USC § 2014(e), 7 CFR § 273.10(d) 13.5 Calculation of Net Income",
    "Authority 7 C.F.R. § 272.12-.14; 7 C.F.R. § 273.2; Code §§ 4-5-202",
    "Regulations 7 CFR § 273.9; Code Ann. §§ 4-5-202, 71-1-105",
    "100\n7 CFR § 273.9\n130\n7 CFR § 273.9\n165\n7 CFR § 273.9\n200",
    "7 CFR § 273.24\n(a) 80 hours\n(b) 3 months",
    "7 CFR § 273.9(a); 7 CFR § 273.10(c)\n10 days",
    "Minimum benefit 23\n\n7 CFR § 273.10\n\n1 and 2 person households",
    "Household size 8  7 C.F.R. § 273.1 30 days",
    "Age 60  7 CFR § 271.2  $3,000",
    "The limit is 24 CFR § 273.10(f) months.",
    # A bibliographic locator next to a title. Where the filter keeps the
    # locator numbers without the rule, it keeps them with it.
    "1 C.F.R. § 435.7 82 FR 54321 (Nov. 17, 1997); 82 FR 54321 (Jan. 7, 2019)",
    "$45: 2 C.F.R. §§ 273.9-1.7 82 FR 54321 (Nov. 17, 1997): Pub. L. 104-2",
    "the Social Security Amendments of 1972\nage 50 [7 C.F.R. § 273.10\n45 Fed. Reg. 45",
    "Pub. L. 104-193 applies. 7 CFR § 273.9(a) sets $20.",
    "62 FR 61344, Nov. 17, 1997. See 7 CFR § 273.9(a) for the $20 amount.",
    # A real value equal to the title.
    "See 7 CFR § 273.9(a) 7 persons.",
    "7 CFR § 273.9(a) 7 persons 7 CFR § 273.9(b) 7 days",
    "Report within 7 days.\n\n7 CFR § 273.12(d)",
)
# An earlier deletion of the recall view (`Page 1`, `Attachment 2`) puts a
# value next to a marker. The value is not a title in the source text itself,
# so it stays demanded.
VALUE_JOINED_BY_A_DELETION = (
    ("The limit is 50 Page 1 CFR § 273.2(a).", 50),
    ("0 U.S.C. § 2014(a)(1)\t50\tPage\t1 CFR § 273.2", 50),
    ("A household of 8 Page 2 CFR § 200.1 applies", 8),
)


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize(("source", "value"), VALUE_JOINED_BY_A_DELETION)
def test_value_joined_to_a_marker_by_a_deletion_stays_demanded(
    source: str, value: float, profile: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    with_rule = _views(source, profile)
    assert value in with_rule[0]
    assert value in with_rule[1]
    _switch_rule_off(monkeypatch)

    assert with_rule == _views(source, profile)


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize(
    "source",
    [
        *(text for text, _value in VALUE_JOINED_BY_A_DELETION),
        *(text for text, _value in REREAD_DIFFERS),
        *OTHER_TEXTS,
        *NOT_TITLES,
        *(text for text, _demanded in NEIGHBORS),
        *MASKED_CITATIONS,
    ],
)
def test_rule_drops_titles_and_changes_no_other_demand(
    source: str, profile: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _assert_only_titles_dropped(source, profile, monkeypatch)


@pytest.mark.parametrize(("source", "value"), REREAD_DIFFERS)
def test_text_keeps_its_reading_when_the_reread_differs(
    source: str, value: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert sc._us_cfr_section_sign_title_spans(source)
    with_rule = _views(source, "legacy")
    _switch_rule_off(monkeypatch)

    assert with_rule == _views(source, "legacy")
    assert value in with_rule[0]
    assert value in with_rule[1]


BIBLIOGRAPHIC_KEPT = (
    (
        "1 C.F.R. § 435.7 82 FR 54321 (Nov. 17, 1997); 82 FR 54321 (Jan. 7, 2019)",
        [82, 82],
        [82],
    ),
    (
        "$45: 2 C.F.R. §§ 273.9-1.7 82 FR 54321 (Nov. 17, 1997): Pub. L. 104-2",
        # `citation/public-law-number` discharges 104-2 on its own.
        [45, 82],
        [45],
    ),
    (
        "the Social Security Amendments of 1972\nage 50 [7 C.F.R. § 273.10\n"
        "45 Fed. Reg. 45",
        # `citation/amendments-act-year` discharges 1972 on its own.
        [45, 50],
        [50],
    ),
)


@pytest.mark.parametrize(("source", "occurrence", "typed"), BIBLIOGRAPHIC_KEPT)
def test_title_does_not_change_the_decision_on_bibliographic_locators(
    source: str, occurrence: list[float], typed: list[float]
) -> None:
    """Without the rule the filter keeps these locator numbers; so with it."""

    assert _views(source, "legacy") == (Counter(occurrence), Counter(typed))


def test_title_joins_a_consistent_bibliographic_decision() -> None:
    source = "Pub. L. 104-193 applies. 7 CFR § 273.9(a) sets $20."

    assert _views(source, "legacy") == (Counter([20.0]), Counter([20.0]))


@pytest.mark.parametrize(
    "source",
    (
        "See 7 CFR § 273.9(a) 7 persons.",
        "7 CFR § 273.9(a) 7 persons 7 CFR § 273.9(b) 7 days",
        "Report within 7 days.\n\n7 CFR § 273.12(d)",
    ),
)
@pytest.mark.parametrize("profile", PROFILES)
def test_typed_recall_keeps_a_value_equal_to_the_title(
    source: str, profile: str
) -> None:
    """The tokenizer can read `7 CFR (a) 7` as one citation.

    Typed recall then demands the real 7 only through the title, so the title
    stays demanded there. The occurrence view drops the title and keeps the
    real 7.
    """

    occurrence, typed = _views(source, profile)

    assert occurrence[7.0] >= 1
    assert typed[7.0] == 1


def _filter_keys(recall: str, spans, profile: str) -> Counter:
    inventory = sc._us_locator_filtered_inventory(
        recall,
        corpus_citation_path=MANUAL,
        extract_numeric_occurrences=_extractor(profile),
        cfr_title_spans=spans,
    )
    return Counter(
        sc._us_locator_occurrence_key(item)
        for item in (inventory.kept if inventory.consistent else inventory.occurrences)
    )


def _random_texts(seed: int, count: int) -> list[str]:
    """Texts of a small grammar: citations, locators, values, connectors."""

    rng = random.Random(seed)
    titles = ("7", "7", "45", "42", "2", "1", "24", "50", "26", "75")
    sections = ("273.9", "273.10", "435.7", "1.7", "400.2", "17.11")
    suffixes = ("", "", "(a)", "(d)(1)", "(7)")
    values = (
        "$20", "7 persons", "7 days", "24 months", "45", "$2,000", "age 50",
        "130 percent", "2", "1", "3 members", "$7", "42 hours", "1,751",
    )  # fmt: skip
    separators = (
        " ", " ", "\n", "\n\n", "  ", "\t", ", ", "; ", ". ", ": ", " - ", " and ",
        " to ", " or ", " x ", " (", ") ", " [", "/", "-", " — ", "\n(a) ",
    )  # fmt: skip
    words = ("See", "Authority", "applies", "Page", "of", "less than", "USD")

    def citation() -> str:
        title, marker = rng.choice(titles), rng.choice(("CFR", "CFR", "C.F.R."))
        section = rng.choice(sections) + rng.choice(suffixes)
        return rng.choice(
            (
                f"{title} {marker} § {section}",
                f"{title} {marker} § {section}",
                f"{title} {marker} §§ {section}, {rng.choice(sections)}",
                f"{title} {marker} §§ {section}-{rng.choice(sections)}",
                f"{title} {marker} {section}",
                f"{title} U.S.C. § 2014{rng.choice(suffixes)}",
                f"{title} cfr § {section}",
                f"{title} {marker} § 273",
            )
        )

    def locator() -> str:
        return rng.choice(
            (
                f"Pub. L. {rng.choice((104, 111, 7, 45))}-{rng.choice((193, 2, 7))}",
                f"{rng.choice((61, 82, 7, 45))} FR {rng.choice((1234, 54321, 45))}",
                f"{rng.choice((82, 45))} Fed. Reg. {rng.choice((54321, 45))}",
                "82 FR 54321 (Nov. 17, 1997)",
                "the Social Security Amendments of 1972",
                "Page 2",
            )
        )

    texts = []
    for _ in range(count):
        parts = []
        for _part in range(rng.randint(2, 5)):
            kind = rng.random()
            parts.append(
                citation()
                if kind < 0.4
                else locator()
                if kind < 0.6
                else rng.choice(values)
                if kind < 0.9
                else rng.choice(words)
            )
            parts.append(rng.choice(separators))
        texts.append("".join(parts[:-1]))
    return texts


@pytest.mark.parametrize(
    ("profile", "seed", "count"), (("legacy", 2382, 2000), ("en-US", 2383, 500))
)
def test_random_texts_lose_only_title_occurrences(
    profile: str, seed: int, count: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both gates, with multiplicity, on generated texts with a fixed seed."""

    dropped_titles = 0
    for source in _random_texts(seed, count):
        with sc._us_manual_prose_scope(MANUAL), sc._condition_cue_scope(MANUAL):
            recall = sc.authoritative_numeric_recall_text(
                source.strip(), corpus_citation_path=MANUAL
            )
            spans = sc._us_cfr_title_recall_spans(
                source.strip(), recall, corpus_citation_path=MANUAL
            )
        # The filter: by position.
        without = _filter_keys(recall, (), profile)
        with_titles = _filter_keys(recall, spans, profile)
        assert not with_titles - without, source
        for key in without - with_titles:
            assert any(start <= key[1] and key[2] <= end for start, end in spans), (
                source
            )
        # The gates: with multiplicity.
        titles = _titles(source)
        occurrence, typed = _views(source, profile)
        values = Counter(_typed_values(source, profile))
        with monkeypatch.context() as patch:
            _switch_rule_off(patch)
            occurrence_off, typed_off = _views(source, profile)
            values_off = Counter(_typed_values(source, profile))
        assert not occurrence - occurrence_off, source
        assert not values - values_off, source
        assert not typed - typed_off, source
        assert occurrence_off - occurrence <= titles, source
        assert values_off - values <= titles, source
        assert set(typed_off - typed) <= set(titles), source
        assert all(occurrence[value] == 0 for value in typed_off - typed), source
        dropped_titles += sum((occurrence_off - occurrence).values())
    # The generator reaches the rule.
    assert dropped_titles > count // 10


def test_two_recall_views_share_the_title_decision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A represented span gives typed recall a second, masked recall view."""

    from axiom_encode.harness import worksheet_operation_evidence as evidence

    source = "7 CFR § 273.9(a) applies. The cap is $226 and 226,000 households."
    start = source.index("$226") + 1
    monkeypatch.setattr(
        evidence,
        "certify_worksheet_operations",
        lambda *args, **kwargs: evidence.WorksheetOperationCoverage(
            annual_spans=((start, start + 3),)
        ),
    )
    located = sc._us_cfr_title_recall_spans
    views = []

    def spy(text: str, recall: str, **kwargs):
        views.append(text)
        return located(text, recall, **kwargs)

    monkeypatch.setattr(sc, "_us_cfr_title_recall_spans", spy)
    with_rule = _analysis(source, "legacy")
    assert len(set(views)) == 2
    with monkeypatch.context() as patch:
        _switch_rule_off(patch)
        without = _analysis(source, "legacy")

    assert Counter(without.source_numeric_occurrence_values) - Counter(
        with_rule.source_numeric_occurrence_values
    ) == Counter([7.0])
    assert not Counter(with_rule.source_numeric_occurrence_values) - Counter(
        without.source_numeric_occurrence_values
    )
    assert (
        without.source_numeric_occurrence_count
        - with_rule.source_numeric_occurrence_count
        == 1
    )
    assert (
        with_rule.covered_source_numeric_occurrence_count
        <= with_rule.source_numeric_occurrence_count
    )


@pytest.mark.parametrize("connector", ("and", "or"))
@pytest.mark.parametrize("profile", PROFILES)
def test_title_after_a_complete_citation_and_a_connector_is_a_title(
    connector: str, profile: str
) -> None:
    """`7 CFR § 273.9 and 7 CFR § 273.10`: the number before `and` is a section."""

    source = f"See 7 CFR § 273.9 {connector} 7 CFR § 273.10(c). Pay $20."

    assert _titles(source) == Counter({7.0: 2})
    assert _views(source, profile) == (Counter([20.0]), Counter([20.0]))


@pytest.mark.parametrize(
    "source",
    (
        # The number before the connector is not the section of a citation.
        "Members 5 and 7 CFR § 273.9 apply",
        "Sizes 273.9 and 7 CFR § 273.10 apply",
        "7 CFR 273.9 and 7 CFR § 273.10 apply",
        "75 CFR § 273.9 and 7 CFR § 273.10 apply",
        "7 CFR § 273 and 7 CFR § 273.10 apply",
        # Another connector, or a comma.
        "7 CFR § 273.9 to 7 CFR § 273.10 apply",
        "7 CFR § 273.9, 7 CFR § 273.10 apply",
    ),
)
def test_other_numbers_before_a_connector_still_bind_the_title(source: str) -> None:
    second = source.rindex("7 CFR §")

    assert all(
        start != second for start, _end in sc._us_cfr_section_sign_title_spans(source)
    )


def test_title_bound_only_by_a_word_is_a_title() -> None:
    """The residual reading: no word list decides whether a number is a title."""

    source = "The limit is 24 CFR § 273.10(f) months."

    assert _titles(source) == Counter({24.0: 1})
    assert _views(source, "legacy") == (Counter(), Counter())


@pytest.mark.parametrize("profile", PROFILES)
def test_non_us_paths_keep_their_reading(
    profile: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = f"{RULE}\n\n7 CFR § 273.12(d)"
    with_rule = _views(source, profile, NON_US)
    _switch_rule_off(monkeypatch)

    assert with_rule == _views(source, profile, NON_US)


@pytest.mark.parametrize(
    "path",
    (MANUAL, REGULATION, STATUTE, "us/regulation/7/273/9", "us/statute/7/2014"),
)
def test_us_paths_use_the_legacy_numeric_profile(path: str) -> None:
    """The en-US cases above are a second reading, not the one US paths use."""

    assert _numeric_profile_for_citation_path(path) == "legacy"
