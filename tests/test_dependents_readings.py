"""The reviewed entries for 26 USC 152(b), (d) and (e), each with a small rule.

The texts are the stored ones. The rules, facts and cases are made up for these tests.
"""

import json
import re
from pathlib import Path

import pytest

from axiom_encode.harness import reviewed_readings as rr
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp

EVIDENCE = "docs/review-evidence/reviewed-readings/dependents-26-usc-152.md"
SECTION = "us/statute/26/152/"
TEXTS = {
    page["citation_path"]: page["text"]
    for page in map(
        json.loads,
        (Path(__file__).parent / "fixtures/dependents_152/texts.jsonl")
        .read_text("utf8")
        .splitlines(),
    )
}
# Each place: subsection, first character of the entry, provision, and a rule for it.
# The first facts are those that the entry names, each with its value where the rule
# holds. The others are the same in both cases.
PLACES = {
    "adopted child": (
        "b",
        878,
        "(3)(B)",
        "child_adopted_by_or_placed_with_taxpayer"
        " and child_has_same_principal_place_of_abode_as_taxpayer"
        " and child_is_member_of_taxpayer_household"
        " and taxpayer_is_citizen_or_national",
        {
            "child_adopted_by_or_placed_with_taxpayer": True,
            "child_has_same_principal_place_of_abode_as_taxpayer": True,
            "child_is_member_of_taxpayer_household": True,
            "taxpayer_is_citizen_or_national": True,
        },
        {},
    ),
    "multiple support": (
        "d",
        1792,
        "(3)",
        "no_one_person_gave_over_half_of_support"
        " and number_of_eligible_persons >= 2"
        " and combined_share_of_support_from_eligible_persons > 0.5"
        " and share_of_support_from_taxpayer > 0.1"
        " and other_persons_filed_written_declaration",
        {
            "no_one_person_gave_over_half_of_support": True,
            "number_of_eligible_persons": 3,
            "combined_share_of_support_from_eligible_persons": 0.9,
            "share_of_support_from_taxpayer": 0.3,
            "other_persons_filed_written_declaration": True,
        },
        {},
    ),
    "sheltered workshop": (
        "d",
        2912,
        "(4)(A)",
        "individual_is_permanently_and_totally_disabled"
        " and services_are_performed_at_sheltered_workshop"
        " and medical_care_is_principal_reason_for_presence"
        " and income_is_solely_from_activities_incident_to_medical_care",
        {
            "medical_care_is_principal_reason_for_presence": True,
            "income_is_solely_from_activities_incident_to_medical_care": True,
        },
        {
            "individual_is_permanently_and_totally_disabled": True,
            "services_are_performed_at_sheltered_workshop": True,
        },
    ),
    "alimony": (
        "d",
        4167,
        "(5)(B)",
        "cash_is_received_by_or_for_spouse_under_instrument"
        " and not (separated_under_decree and spouses_share_household)"
        " and not payments_go_on_after_death_of_payee",
        {"cash_is_received_by_or_for_spouse_under_instrument": True},
        {
            "separated_under_decree": True,
            "spouses_share_household": False,
            "payments_go_on_after_death_of_payee": False,
        },
    ),
    "parents apart": (
        "e",
        15,
        "(1)",
        "share_of_support_received_from_parents > 0.5"
        " and (parents_are_divorced_under_decree"
        " or parents_are_legally_separated_under_decree"
        " or parents_are_separated_under_written_agreement"
        " or parents_lived_apart_in_last_six_months)"
        " and share_of_year_in_custody_of_one_or_both_parents > 0.5"
        " and paragraph_two_or_three_is_met",
        {
            "share_of_support_received_from_parents": 0.8,
            "parents_are_divorced_under_decree": True,
            "parents_are_legally_separated_under_decree": True,
            "parents_are_separated_under_written_agreement": True,
            "parents_lived_apart_in_last_six_months": True,
            "share_of_year_in_custody_of_one_or_both_parents": 0.9,
        },
        {"paragraph_two_or_three_is_met": True},
    ),
    "one or both": (
        "e",
        467,
        "(1)(B)",
        "share_of_year_in_custody_of_one_or_both_parents > 0.5"
        " and paragraph_two_or_three_is_met",
        {"share_of_year_in_custody_of_one_or_both_parents": 0.9},
        {"paragraph_two_or_three_is_met": True},
    ),
    "released claim": (
        "e",
        741,
        "(2)",
        "custodial_parent_signed_written_declaration"
        " and noncustodial_parent_attached_declaration_to_return",
        {
            "custodial_parent_signed_written_declaration": True,
            "noncustodial_parent_attached_declaration_to_return": True,
        },
        {},
    ),
    "old instrument": (
        "e",
        1525,
        "(3)(A)",
        "instrument_is_qualified_and_from_before_1985"
        " and instrument_is_applicable_to_year"
        " and instrument_gives_deduction_to_noncustodial_parent"
        " and support_provided_for_child_by_noncustodial_parent >= 600",
        {
            "instrument_is_applicable_to_year": True,
            "instrument_gives_deduction_to_noncustodial_parent": True,
            "support_provided_for_child_by_noncustodial_parent": 900,
        },
        {"instrument_is_qualified_and_from_before_1985": True},
    ),
}


def entries():
    return tuple(r for r in rr.load() if r["citation_path"].startswith(SECTION))


def own(place):
    """What the entry of this place settles: a condition, or the number 1."""
    return "1" if place == "one or both" else PLACES[place][2]


def kind(name, value):
    if isinstance(value, bool):
        return "Judgment"
    return "Rate" if "share" in name else "Money" if "support" in name else "Integer"


def given(value):
    if isinstance(value, bool):
        return "holds" if value else "not_holds"
    return value


def owed(monkeypatch, place, *, pair=True, turned=False, listed=True, text=None):
    """What the check still asks for: provisions without a pair, unnamed numbers."""
    letter, _start, provision, formula, facts, others = PLACES[place]
    cite = SECTION + letter
    text = text or TEXTS[cite]
    rows = entries() if listed else ()
    absent = {n: False if isinstance(v, bool) else 0 for n, v in facts.items()}
    rule = {
        "name": "result",
        "kind": "derived",
        "dtype": "Judgment",
        "entity": "Person",
        "period": "Year",
        "source": f"26 USC 152({letter}){provision}",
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
            found |= set(re.findall(r"provision (\S+) of us/", str(issue)))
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
        text, start = TEXTS[row["citation_path"]], row["physical_start"]
        assert rr.text_sha256(text) == row["source_text_sha256"]
        assert text.startswith(row["text"], start)
        assert row["review_evidence"] == EVIDENCE
        heading = f": characters {start}–{start + len(row['text'])}\n\nReader: "
        assert page.count(heading) == 1
        said = page.split(heading)[1].split("\n")[0]
        assert said.startswith("GPT-6 Codex, ") and " Finding: " in said


@pytest.mark.parametrize("place", PLACES)
def test_an_entry_counts_with_its_pair(monkeypatch, place):
    """It settles its own demand and no other one."""
    before = owed(monkeypatch, place, listed=False)
    assert own(place) in before
    assert owed(monkeypatch, place) == before - {own(place)}


@pytest.mark.parametrize("place", PLACES)
def test_refused_without_the_pair(monkeypatch, place):
    assert own(place) in owed(monkeypatch, place, pair=False)


@pytest.mark.parametrize("place", [p for p in PLACES if p != "one or both"])
def test_refused_when_the_facts_work_the_other_way(monkeypatch, place):
    assert own(place) in owed(monkeypatch, place, turned=True)


@pytest.mark.parametrize("place", PLACES)
def test_refused_with_a_changed_text(monkeypatch, place):
    text = TEXTS[SECTION + PLACES[place][0]].replace("year", "period", 1)
    assert own(place) in owed(monkeypatch, place, text=text)
