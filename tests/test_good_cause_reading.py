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
CRITERIA = "meets_good_cause_criteria_of_tanf_program"
VIOLENCE = "parent_or_child_faces_domestic_violence"
ESCAPE = "cooperating_makes_escape_from_domestic_violence_harder"
PENALTY = "cooperating_unfairly_penalizes_victim_of_domestic_violence"
OTHER = "meets_other_good_cause_criteria_of_state_plan"
FORMULA = (
    f"{VERIFIED} and ({CRITERIA}"
    f" or ({VIOLENCE} and ({ESCAPE} or {PENALTY})) or {OTHER})"
)
# The facts of each item. The rule reads all of them.
ITEMS = {
    "(A)": [CRITERIA],
    "(B), escape": [VIOLENCE, ESCAPE],
    "(B), penalty": [VIOLENCE, PENALTY],
    "(C)": [OTHER],
}
FACTS = [CRITERIA, VIOLENCE, ESCAPE, PENALTY, OTHER]
# Names that a reader could take for the right fact. The entry names none of them.
OTHER_FACTS = {
    CRITERIA: "good_cause_was_found_for_tanf",
    VIOLENCE: "parent_or_child_faces_violence",
    ESCAPE: "escape_gets_harder",
    PENALTY: "penalty_is_unfair",
    OTHER: "good_cause_claim_is_pending",
}


def entry():
    [row] = [r for r in rr.load() if r["citation_path"] == CITE]
    return row


def given(value):
    return "holds" if value else "not_holds"


def asked(monkeypatch, *items, turned=False, listed=True, text=TEXT, names=None):
    """The conditions for which the check asks for a pair, by their first words.

    The two cases have none of the listed facts, and all facts of the given items.
    """
    names = names or {}
    formula = re.sub(r"\w+", lambda word: names.get(word[0], word[0]), FORMULA)
    facts = [names.get(name, name) for name in FACTS]
    met = {names.get(name, name) for item in items for name in ITEMS[item]}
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
            {"name": n, "dtype": "Judgment", "entity": "Person", "period": "Month"}
            for n in [*facts, VERIFIED]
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


def test_refused_with_other_facts(monkeypatch):
    assert OWN in asked(monkeypatch, *ITEMS, names=OTHER_FACTS)


@pytest.mark.parametrize("item", ITEMS)
def test_refused_when_the_facts_work_the_other_way(monkeypatch, item):
    assert OWN in asked(monkeypatch, item, turned=True)


def test_refused_with_a_changed_text(monkeypatch):
    assert TEXT[-1] == "."
    assert OWN in asked(monkeypatch, *ITEMS, text=TEXT[:-1] + ";")
