"""The reviewed entry for 7 CFR 273.11(o)(2)(i), with a small rule.

The text is the stored one, but only the opening and its list, with the entry bound to
this part. The rule, facts and cases are made up for these tests.
"""

import json
import re
from pathlib import Path

import pytest

from axiom_encode.harness import reviewed_readings as rr
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp

EVIDENCE = "docs/review-evidence/reviewed-readings/good-cause-7-cfr-273-11-o.md"
CITE = "us/regulation/7/273/11/o"
PAGE = json.loads(
    (Path(__file__).parent / "fixtures/good_cause_273_11/text.json").read_text("utf8")
)
TEXT = PAGE["text"]
QUOTE = "The individual's failure to cooperate is deemed to be for \u201cgood cause\u201d if:"
# The condition that the entry settles, by its first words.
OWN = "(i) Circumstances under which "
VERIFIED = "evidence_verifies_the_claim"
TANF = "meets_good_cause_criteria_of_tanf_program"
SUPPORT = "meets_good_cause_criteria_of_child_support_program"
VIOLENCE = "parent_or_child_is_was_or_would_be_subject_to_domestic_violence"
ESCAPE = "cooperating_would_make_escape_from_domestic_violence_harder"
VICTIM = "cooperating_would_unfairly_penalize_present_victim_of_domestic_violence"
PAST = "cooperating_would_unfairly_penalize_past_victim_of_domestic_violence"
RISK = "cooperating_would_unfairly_penalize_person_at_risk_of_more_domestic_violence"
OTHER = "meets_other_good_cause_criteria_of_state_plan"
FACTS = {
    TANF: "(A): the parent meets the criteria of the program under Part A.",
    SUPPORT: "(A): the parent meets the criteria of the program under Part D.",
    VIOLENCE: "(B): the parent or the child is, was or would be subject to it.",
    ESCAPE: "(B): cooperating would make it harder for the parent to escape it.",
    VICTIM: "(B): cooperating would unfairly penalize a parent who suffers it now.",
    PAST: "(B): cooperating would unfairly penalize a parent who suffered it before.",
    RISK: "(B): cooperating would unfairly penalize a parent at risk of more of it.",
    OTHER: "(C): the parent meets another criterion from the State plan.",
}
FORMULA = (
    f"{VERIFIED} and ({TANF} or {SUPPORT}"
    f" or ({VIOLENCE} and ({ESCAPE} or {VICTIM} or {PAST} or {RISK})) or {OTHER})"
)
# One way to meet each item: the facts that the second case has.
ITEMS = {
    "(A), Part A": [TANF],
    "(A), Part D": [SUPPORT],
    "(B), harder to escape": [VIOLENCE, ESCAPE],
    "(B), a victim is penalized": [VIOLENCE, VICTIM],
    "(B), a past victim is penalized": [VIOLENCE, PAST],
    "(B), a person at risk is penalized": [VIOLENCE, RISK],
    "(C)": [OTHER],
}
# Facts that only sound like an item. The entry names none of them.
LOOKALIKES = [
    "good_cause_claim_is_pending",
    "domestic_violence_claim_is_pending",
    "evidence_of_domestic_violence_was_furnished",
    "good_cause_was_found_for_tanf",
    "good_cause_was_found_by_child_support_agency",
    "other_good_cause_claim_is_pending",
    "good_cause_criteria_were_explained",
    "good_cause_criteria_for_lack_of_child_care_are_met",
]


def entry():
    [row] = [r for r in rr.load() if r["citation_path"] == CITE]
    return row


def given(value):
    return "holds" if value else "not_holds"


def asked(monkeypatch, *items, turned=False, listed=True, text=TEXT, lookalike=None):
    """The conditions for which the check asks for a pair, by their first words.

    One of the two cases has none of the listed facts, and the other has all facts of the
    given items. A lookalike is one more fact that is enough for the result.
    """
    formula, facts = FORMULA, dict(FACTS)
    met = {name for item in items for name in ITEMS[item]}
    if lookalike:
        formula, facts[lookalike] = f"({FORMULA}) or {lookalike}", "No item."
        met.add(lookalike)
    row = entry()
    # The entry holds places in the whole paragraph, and the text here is a part of it.
    part = row | {
        "source_text_sha256": rr.text_sha256(TEXT),
        "physical_start": row["physical_start"] - PAGE["start"],
    }
    source = {"corpus_citation_path": CITE, "excerpt": QUOTE}
    rule = {
        "name": "result",
        "kind": "derived",
        "dtype": "Judgment",
        "entity": "Person",
        "period": "Month",
        "source": CITE,
        "metadata": {
            "proof": {"atoms": [{"path": "versions[0].formula", "source": source}]}
        },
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
            {
                "name": name,
                "dtype": "Judgment",
                "entity": "Person",
                "period": "Month",
                "description": words,
            }
            for name, words in (facts | {VERIFIED: "The claim is verified."}).items()
        ],
        "rules": [rule],
    }
    cases = [
        {
            "period": "2026-08",
            "input": {n: given(n in side) for n in facts} | {VERIFIED: "holds"},
            "output": {"result": given(bool(side) != turned)},
        }
        for side in (met, set())
    ]
    with monkeypatch.context() as patch:
        patch.setattr(rr, "load", lambda: (part,) if listed else ())
        issues = sc.analyze_complete_source_unit(
            json.dumps(payload),
            text,
            corpus_citation_path=CITE,
            test_cases=cases,
            extract_numeric_occurrences=vp.extract_typed_numeric_inventory_occurrences_from_text,
            extract_named_scalars=vp.extract_named_scalar_occurrences,
            numeric_value_is_grounded=vp.numeric_value_is_grounded,
        ).issues
    return {
        words
        for issue in issues
        if issue.check == sc.CHECK_TESTS_EXCEPTION_PAIR_MISSING.id
        for words in re.findall(r" \[\w+\]: `([^`]{30})", str(issue))
    }


def test_the_entry_and_its_evidence():
    row, page = entry(), (rr.ROOT / EVIDENCE).read_text("utf8")
    start = row["physical_start"]
    assert PAGE["sha256"] == row["source_text_sha256"]
    assert PAGE["end"] - PAGE["start"] == len(TEXT)
    assert TEXT.count(row["text"]) == 1
    assert TEXT.startswith(row["text"], start - PAGE["start"])
    assert row["review_evidence"] == EVIDENCE
    assert row["operand_words"] == row["pair"]["facts"]
    assert f"(characters {PAGE['start']}\u2013{PAGE['end']}):" in page
    assert TEXT in page
    heading = f": characters {start}\u2013{start + len(row['text'])}\n\nReader: "
    assert page.count(heading) == 1
    said = page.split(heading)[1].split("\n")[0]
    assert said.startswith("GPT-6 Codex, ") and " Finding: " in said
    for point in row["not_examined"] + row["reviewer_must_verify"]:
        assert f"- {point}\n" in page


def test_the_entry_belongs_to_the_whole_paragraph():
    assert entry() not in rr.lookup(CITE, TEXT)


@pytest.mark.parametrize("item", ITEMS)
def test_each_item_alone_gives_the_pair(monkeypatch, item):
    """The entry settles its own demand and no other one."""
    before = asked(monkeypatch, item, listed=False)
    assert OWN in before
    assert asked(monkeypatch, item) == before - {OWN}


def test_the_items_can_change_together(monkeypatch):
    before = asked(monkeypatch, *ITEMS, listed=False)
    assert asked(monkeypatch, *ITEMS) == before - {OWN}


def test_refused_without_the_pair(monkeypatch):
    assert OWN in asked(monkeypatch)


@pytest.mark.parametrize("name", LOOKALIKES)
def test_refused_with_a_fact_that_only_sounds_like_an_item(monkeypatch, name):
    """The result follows this fact alone, and no item is met."""
    assert not rr.fits(name, entry()["operand_words"])
    assert OWN in asked(monkeypatch, lookalike=name)


@pytest.mark.parametrize("item", ITEMS)
def test_refused_when_the_facts_work_the_other_way(monkeypatch, item):
    assert OWN in asked(monkeypatch, item, turned=True)


def test_refused_with_a_changed_text(monkeypatch):
    assert TEXT[-1] == "."
    assert OWN in asked(monkeypatch, *ITEMS, text=TEXT[:-1] + ";")
