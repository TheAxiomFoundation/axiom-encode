"""`the 48 States` in a list that also names Alaska and Hawaii is not a value.

7 CFR 273.9(a)(3) revises the SNAP income limits to the poverty guidelines
"for the 48 States and the District of Columbia, for Alaska, and for Hawaii".
Numeric recall demanded the 48 as a named scalar, so every candidate for
273.9(a)(3) and for its parent 273.9(a) was refused. The list names the 50
States as the 48, Alaska and Hawaii: the 48 is the size of the set that the
two sibling names leave, so it states no value of its own. Every other 48
keeps its demand.
"""

from __future__ import annotations

import functools

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.validator_pipeline import (
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    numeric_value_is_grounded,
)

CITATION = "us/regulation/7/273/9/a/3"
GENERIC = "us/guidance/example/page-1"
PARAGRAPH = (
    "(3) The income eligibility limits, as described in this paragraph, are "
    "revised each October 1 to reflect the annual adjustment to the Federal "
    "income poverty guidelines for the 48 States and the District of "
    "Columbia, for Alaska, and for Hawaii. (i) 130 percent of the annual "
    "income poverty guidelines shall be divided by 12 to determine the "
    "monthly gross income standards."
)


def _values(source: str, citation: str = GENERIC) -> list[float]:
    recall = sc.authoritative_numeric_recall_text(source, corpus_citation_path=citation)
    return [
        float(item.value)
        for item in extract_typed_numeric_inventory_occurrences_from_text(
            recall, profile="legacy"
        )
    ]


def _demanded(source: str, citation: str, scalars=()) -> set[float]:
    candidate = yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "module": {},
            "rules": [
                {"name": f"supplied_{index}", "versions": [{"formula": value}]}
                for index, value in enumerate(scalars)
            ],
        }
    )
    issues = sc.analyze_complete_source_unit(
        candidate,
        source,
        corpus_citation_path=citation,
        test_cases=[],
        extract_numeric_occurrences=functools.partial(
            extract_typed_numeric_inventory_occurrences_from_text, profile="legacy"
        ),
        extract_named_scalars=extract_named_scalar_occurrences,
        numeric_value_is_grounded=numeric_value_is_grounded,
    ).issues
    prefix = "[complete-source-unit:numeric-recall] Authoritative corpus numeric value "
    return {
        float(issue[len(prefix) :].split(" ", 1)[0])
        for issue in issues
        if issue.startswith(prefix)
    }


def _spans(source: str) -> list[tuple[int, int]]:
    return list(sc._contiguous_states_numeric_recall_spans(source))


def test_273_9_a_3_does_not_demand_the_48():
    assert 48 not in _values(PARAGRAPH, CITATION)
    demanded = _demanded(PARAGRAPH, CITATION)
    assert 48 not in demanded
    # Every operative number of the paragraph stays demanded.
    assert {1.3, 12} <= demanded
    # The same text with a recognizer-rejected spelling keeps the 48.
    assert 48 in _values(PARAGRAPH.replace("48 States", "48 Stat3s"), CITATION)


@pytest.mark.parametrize(
    "source",
    (
        "guidelines for the 48 States and the District of Columbia, for Alaska, "
        "and for Hawaii.",
        "The shelter cap will increase to $672 for the 48 States and D.C., Alaska, "
        "Guam, Hawaii, and the U.S. Virgin Islands.",
        "The amounts remain unchanged for the 48 States and DC, Hawaii, Alaska, "
        "Guam and the Virgin Islands.",
        "in the 48 States, in Alaska and in Hawaii",
        "The 48 States, Alaska, and Hawaii.",
        "for the 48 States, Alaska, and Hawaii; other areas differ",
        "for the 48 States, Alaska, and Hawaii: the table below",
        "(for the 48 States, Alaska, and Hawaii)",
        "[for the 48 States, Alaska, and Hawaii]",
        "for the 48 States and DC, the U.S. Virgin Islands, Alaska, and Hawaii.",
    ),
)
def test_partition_48_is_masked(source):
    spans = _spans(source)
    assert len(spans) == 1
    start, end = spans[0]
    assert source[start:end] == "48"
    assert 48 not in _values(source)


@pytest.mark.parametrize(
    "source",
    (
        # No sibling, or only one of the two.
        "The 48 States and DC must approve the compact.",
        "guidelines for the 48 States and the District of Columbia, for Alaska.",
        "guidelines for the 48 States and Hawaii.",
        # The siblings are outside the list (a new sentence, other words).
        "to $217 a month for the 48 States and D.C. The amounts in Alaska and "
        "Hawaii differ.",
        "for the 48 States and DC. Alaska and Hawaii have their own table.",
        "for the 48 States and DC. Alaska and Hawaii.",
        "for the 48 States and D.C. with the exception of Alaska and Hawaii",
        "for the 48 States, except Alaska and Hawaii",
        "for the 48 States and Puerto Rico, Alaska, and Hawaii",
        "for the 48 States and D.C. (Alaska and Hawaii differ)",
        # A preposition that does not repeat the one before `the 48 States`.
        "for the 48 States and DC, in Alaska, and in Hawaii",
        "the 48 States, for Alaska, and for Hawaii",
        # Another number, noun or form.
        "for the 47 States, Alaska, and Hawaii",
        "for the 148 States, Alaska, and Hawaii",
        "for the 48.5 States, Alaska, and Hawaii",
        "for the $48 States, Alaska, and Hawaii",
        "for the 48 hours, Alaska, and Hawaii",
        "for the 48 months, Alaska, and Hawaii",
        "for the 48 states, Alaska, and Hawaii",
        "for the 48 Statesmen, Alaska, and Hawaii",
        "for the 48 States' share, Alaska, and Hawaii",
        "for the 48 States, Alaskan and Hawaiian tribes",
        "for the 48 States, Hawaii, and Alaskan tribes",
        # A sibling name that only starts a longer noun phrase.
        "for the 48 States, Hawaii, and Alaska Native villages",
        "for the 48 States, Alaska, and Hawaii County",
        "for the 48 States, Alaska, and Hawaii residents",
        "for the 48 States, Alaska, and Hawaii's share",
        # The last sibling must end the list; a following word is not proof.
        "The 48 States, Alaska, and Hawaii use the same table.",
        "for the 48 States and DC, for rural Alaska, and for rural Hawaii",
        # Another coordinator, or another leading word inside the list.
        "for the 48 States or Alaska or Hawaii",
        "for the 48 States or DC, Alaska, or Hawaii",
        "for the 48 States, Alaska, and Hawaii or Guam",
        # The list does not end after the last sibling.
        "for the 48 States, Alaska, Hawaii and Guam residents.",
        "for the 48 States, Alaska, Hawaii and Puerto Rico.",
        "for the 48 States, Alaska, Hawaii, and Puerto Rico residents.",
        "for the 48 States and D.C., Alaska, Guam, Hawaii, and the U.S. Virgins "
        "Islands.",
        # `the` after a comma, a currency sign or a period is no definite head.
        ",the 48 States, Alaska, and Hawaii.",
        "$the 48 States, Alaska, and Hawaii.",
        "e.g.for the 48 States, for Alaska, and for Hawaii.",
        "for the 48 States, for Alaska, in Guam, and for Hawaii",
        # A leading word that only ends in the preposition.
        "afor the 48 States, for Alaska, and for Hawaii",
        "Xfor the 48 States, for Alaska, and for Hawaii",
        "2for the 48 States, for Alaska, and for Hawaii",
        # `the` only as a whole word.
        "for lathe 48 States, Alaska, and Hawaii",
        # Not definite.
        "for 48 States, Alaska, and Hawaii",
        "for all 48 States, Alaska, and Hawaii",
        "for these 48 States, Alaska, and Hawaii",
        # The list breaks across a line.
        "for the 48 States and D.C.,\nAlaska, and Hawaii",
    ),
)
def test_48_outside_a_partition_list_stays_demanded(source):
    assert _spans(source) == []
    number = next(
        float(token)
        for token in ("148", "48.5", "47", "48")
        if f" {token} " in source or f"${token} " in source
    )
    assert number in _values(source)


def test_a_count_beside_the_partition_stays_demanded():
    source = (
        "The limits apply for the 48 States and the District of Columbia, for "
        "Alaska, and for Hawaii. A State agency may certify a household for up "
        "to 48 months."
    )
    assert _values(source).count(48) == 1
    assert 48 in _demanded(source, GENERIC)
    assert 48 not in _demanded(source, GENERIC, scalars=(48,))


def test_an_amount_of_48_in_the_same_list_sentence_stays_demanded():
    source = (
        "The minimum benefit is $48 for the 48 States and D.C., Alaska, and Hawaii."
    )
    assert _values(source).count(48) == 1
    assert 48 in _demanded(source, GENERIC)
