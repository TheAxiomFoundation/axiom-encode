"""The reviewed entries for 26 USC 32(c)(1), (d)(2)(B) and (l), each with a small rule.

The texts are the stored ones, and of (c)(1) only subparagraph (A), with the entry bound
to this part. The rules, facts and cases are made up for these tests.
"""

import hashlib
import json
import re
from pathlib import Path

import pytest

from axiom_encode.harness import reviewed_readings as rr
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp

EVIDENCE = "docs/review-evidence/reviewed-readings/earned-income-26-usc-32.md"
SECTION = "us/statute/26/32/"
PAGES = {
    page["citation_path"]: page
    for page in map(
        json.loads,
        (Path(__file__).parent / "fixtures/earned_income_32/texts.jsonl")
        .read_text("utf8")
        .splitlines(),
    )
}
TEXTS = {cite: page["text"] for cite, page in PAGES.items()}
# Each place: path in the section, first character of the entry, the source that the
# rule cites, and the rule. The first facts are those that the entry names, each with
# its value where the rule holds. The others are the same in both cases.
PLACES = {
    "separated spouse": (
        "d/2/B",
        46,
        "(d)(2)(B)",
        "married_under_section_7703a"
        " and not files_joint_return"
        " and lives_with_qualifying_child_for_more_than_half_of_year"
        " and (apart_from_spouse_in_all_of_last_6_months_of_taxable_year"
        " or (has_written_separation_agreement_with_spouse"
        " and not in_same_household_as_spouse_by_end_of_year))",
        {
            "apart_from_spouse_in_all_of_last_6_months_of_taxable_year": True,
            "has_written_separation_agreement_with_spouse": True,
        },
        {
            "married_under_section_7703a": True,
            "files_joint_return": False,
            "lives_with_qualifying_child_for_more_than_half_of_year": True,
            "in_same_household_as_spouse_by_end_of_year": False,
        },
    ),
    "no qualifying child": (
        "c/1",
        209,
        # The check reads the items of (A) as items of (c)(1).
        "(c)(1)(i)",
        "not has_qualifying_child"
        " and home_is_in_united_states_for_more_than_half_of_year"
        " and age_of_individual_at_close_of_taxable_year >= 25"
        " and age_of_individual_at_close_of_taxable_year < 65"
        " and not dependent_with_deduction_allowable_to_another",
        {"age_of_individual_at_close_of_taxable_year": 40},
        {
            "has_qualifying_child": False,
            "home_is_in_united_states_for_more_than_half_of_year": True,
            "dependent_with_deduction_allowable_to_another": False,
        },
    ),
    "housing sections": (
        "l",
        174,
        "(l)(4)",
        "refund_is_made_by_reason_of_section"
        " and purpose_is_a_listed_section_of_national_housing_act",
        {"purpose_is_a_listed_section_of_national_housing_act": True},
        {"refund_is_made_by_reason_of_section": True},
    ),
}
# What each entry settles: a condition by its first words, or numbers.
OWN = {
    "separated spouse": {"An individual shall not be tre"},
    "no qualifying child": {"(i) any individual who has a q"},
    "housing sections": {"235", "236"},
}
# Names that a reader could take for the right fact. No entry names them.
OTHER_FACTS = {
    "apart_from_spouse_in_all_of_last_6_months_of_taxable_year": (
        "apart_from_spouse_in_last_3_months_of_taxable_year"
    ),
    "has_written_separation_agreement_with_spouse": "has_decree_of_divorce",
    "age_of_individual_at_close_of_taxable_year": (
        "age_of_spouse_at_close_of_taxable_year"
    ),
    "purpose_is_a_listed_section_of_national_housing_act": (
        "purpose_is_a_section_of_national_housing_act"
    ),
}


def entries():
    # tests/test_arithmetic_step_entries.py has the entries for the steps of section 32,
    # and tests/test_spouse_number_reading.py the one for (c)(1)(E)(ii).
    return tuple(
        r
        for r in rr.load()
        if r["citation_path"].startswith(SECTION)
        and r["reading"] != "arithmetic_step"
        and (r["citation_path"], r["physical_start"]) != (SECTION + "c/1", 1859)
    )


def kind(name, value):
    if isinstance(value, bool):
        return "Judgment"
    return "Rate" if "share" in name else "Money" if "support" in name else "Integer"


def given(value):
    if isinstance(value, bool):
        return "holds" if value else "not_holds"
    return value


def owed(
    monkeypatch, place, *, pair=True, turned=False, listed=True, text=None, names=None
):
    """What the check still asks for: conditions without a pair, unnamed numbers."""
    path, _start, provision, formula, facts, others = PLACES[place]
    for name, other in (names or {}).items():
        formula = formula.replace(name, other)
        facts = {other if n == name else n: v for n, v in facts.items()}
    cite = SECTION + path
    text = text or TEXTS[cite]
    rows = ()
    if listed:
        rows = tuple(
            dict(r, source_text_sha256=rr.text_sha256(TEXTS[r["citation_path"]]))
            for r in entries()
        )
    absent = {n: False if isinstance(v, bool) else 0 for n, v in facts.items()}
    rule = {
        "name": "result",
        "kind": "derived",
        "dtype": "Judgment",
        "entity": "Person",
        "period": "Year",
        "source": f"26 USC 32{provision}",
        "versions": [
            {
                "effective_from": "2019-01-01",
                "formula": f"not ({formula})" if turned else formula,
            }
        ],
    }
    payload = {
        "format": "rulespec/v1",
        "inputs": [
            {"name": n, "dtype": kind(n, v), "entity": "Person", "period": "Year"}
            for n, v in (facts | others).items()
        ],
        "rules": [rule],
    }
    sides = [(facts, not turned), (absent if pair else facts, turned if pair else True)]
    cases = [
        {
            "period": "2026",
            "input": {n: given(v) for n, v in (side | others).items()},
            "output": {"result": given(result)},
        }
        for side, result in sides
    ]
    with monkeypatch.context() as patch:
        patch.setattr(rr, "load", lambda: rows)
        issues = sc.analyze_complete_source_unit(
            json.dumps(payload),
            text,
            corpus_citation_path=cite,
            test_cases=cases,
            extract_numeric_occurrences=vp.extract_typed_numeric_inventory_occurrences_from_text,
            extract_named_scalars=vp.extract_named_scalar_occurrences,
            numeric_value_is_grounded=vp.numeric_value_is_grounded,
        ).issues
    found = set()
    for issue in issues:
        if issue.check == sc.CHECK_TESTS_EXCEPTION_PAIR_MISSING.id:
            found |= set(re.findall(r" \[\w+\]: `([^`]{30})", str(issue)))
        if issue.check == sc.CHECK_NUMERIC_RECALL_VALUE_UNNAMED.id:
            found |= set(re.findall(r"numeric value (\S+) has no", str(issue)))
    return found


def test_the_entries_and_their_evidence():
    page = (rr.ROOT / EVIDENCE).read_text("utf8")
    rows = entries()
    assert [
        (r["citation_path"][len(SECTION) :], r["physical_start"]) for r in rows
    ] == [place[:2] for place in PLACES.values()]
    for row in rows:
        held, start = PAGES[row["citation_path"]], row["physical_start"]
        text = held["text"]
        assert held["sha256"] == row["source_text_sha256"]
        assert ("part" in held) == (rr.text_sha256(text) != held["sha256"])
        assert text.startswith(row["text"], start)
        assert row["review_evidence"] == EVIDENCE
        heading = f": characters {start}–{start + len(row['text'])}\n\nReader: "
        assert page.count(heading) == 1
        said = page.split(heading)[1].split("\n")[0]
        assert said.startswith("GPT-6 Codex, ") and " Finding: " in said


def test_each_entry_belongs_to_one_text():
    for row in entries():
        cite = row["citation_path"]
        others = [TEXTS[c] for c in TEXTS if c != cite]
        assert (row in rr.lookup(cite, TEXTS[cite])) == ("part" not in PAGES[cite])
        assert row not in rr.lookup(cite + "/1", TEXTS[cite])
        for text in [TEXTS[cite][:-1], *others]:
            assert row not in rr.lookup(cite, text)


@pytest.mark.parametrize("place", PLACES)
def test_an_entry_counts_with_its_pair(monkeypatch, place):
    """It settles its own demand and no other one."""
    before = owed(monkeypatch, place, listed=False)
    assert OWN[place] <= before
    assert owed(monkeypatch, place) == before - OWN[place]


def _whole_paragraph() -> str:
    """The stored (c)(1)(A), then filler words with the other labels of (c)(1)."""
    fixture = "fixtures/source_completeness/usc_26_24_32_outline_places.jsonl"
    rows = map(
        json.loads, (Path(__file__).parent / fixture).read_text("utf8").splitlines()
    )
    [row] = [row for row in rows if row["citation_path"] == SECTION + "c/1"]
    text = f"{TEXTS[SECTION + 'c/1']}\n"
    others = [place for place in row["places"] if place[0] >= len(text)]
    text += ("words " * row["length"])[: row["length"] - len(text) - 1] + "."
    for start, path in others:
        line = f"{path[path.rindex('(') :]} The rule"
        text = f"{text[: start - 1]}\n{line}{text[start + len(line) :]}"
    assert len(text) == row["length"]
    return text


def test_the_pair_of_the_ages_in_the_listed_paragraph(monkeypatch):
    """There the opening stands at (A)(ii). The ages at (II) keep their own demand."""
    cite, place, text = SECTION + "c/1", "no qualifying child", _whole_paragraph()
    record = cite, hashlib.sha256(text.encode()).hexdigest(), len(text), None
    monkeypatch.setattr(sc, "_US_CODE_EXACT_RECORDS", (record,))
    monkeypatch.setitem(TEXTS, cite, text)
    path, start, earlier, *rest = PLACES[place]
    opening, ages = "(ii) any other individual who ", "(II) such individual (or, if t"
    monkeypatch.setitem(PLACES, place, (path, start, "(c)(1)(A)(ii)", *rest))
    before = owed(monkeypatch, place, listed=False)
    assert before == {opening, ages, "0.5", "25", "65"}
    assert owed(monkeypatch, place) == before - {opening}
    for change in ({"pair": False}, {"names": OTHER_FACTS}, {"turned": True}):
        assert owed(monkeypatch, place, **change) == before
    # The place that the rule for the text without the outline cites.
    monkeypatch.setitem(PLACES, place, (path, start, earlier, *rest))
    assert owed(monkeypatch, place) == before


@pytest.mark.parametrize("place", PLACES)
def test_refused_without_the_pair(monkeypatch, place):
    assert OWN[place] <= owed(monkeypatch, place, pair=False)


@pytest.mark.parametrize("place", PLACES)
def test_refused_with_another_fact(monkeypatch, place):
    assert OWN[place] <= owed(monkeypatch, place, names=OTHER_FACTS)


@pytest.mark.parametrize("place", ["separated spouse", "no qualifying child"])
def test_refused_when_the_facts_work_the_other_way(monkeypatch, place):
    assert OWN[place] <= owed(monkeypatch, place, turned=True)


@pytest.mark.parametrize("place", PLACES)
def test_refused_with_a_changed_text(monkeypatch, place):
    text = TEXTS[SECTION + PLACES[place][0]]
    assert text[-1] == "."
    assert OWN[place] <= owed(monkeypatch, place, text=text[:-1] + ";")
