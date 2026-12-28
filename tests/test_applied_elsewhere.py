"""A reviewed entry for a number that one text prints and another module applies.

Made-up law, rules and entries.
"""

from __future__ import annotations

import json

import pytest
import yaml

from axiom_encode.harness import applied_elsewhere
from axiom_encode.harness import reviewed_readings as rr
from scripts.replay_us_failure_bundles import ReplayCase, replay_case
from tests.pair_cases import CITATION, MODULE

WORDS = (
    "Housing expenses in excess of 40 percent of the household's income after all other"
    " deductions of this section have been allowed."
)
ALLOWED = "Only rent and taxes are housing expenses."
LAW = f"Housing costs. {WORDS} {ALLOWED}"
TO = "us:statutes/7/9998/b#excess_housing_expense"
NAMED = {"citation_path": "us/statute/7/9998/b", "text": "deductions of section 9999"}
SHARE, TOTAL = "housing_income_share", "housing_expenses"


def entry(text=WORDS, law=LAW, by=None, **change):
    row = {
        "citation_path": CITATION,
        "source_text_sha256": rr.text_sha256(law),
        "physical_start": law.index(text),
        "text": text,
        "reading": "applied_elsewhere",
        "applied_by": {"address": TO, "named_in": NAMED} | (by or {}),
        "reason": "Made up",
        "not_examined": ["Meaning"],
        "author": "A",
        "reviewer": "B",
        "reviewed_at": "2026-01-01",
        "review_evidence": "docs/reviewed-readings.md",
    }
    row["reviewer_must_verify"] = applied_elsewhere.questions(row)
    return row | change


def made(name, formula, quote, **change):
    source = {"corpus_citation_path": CITATION, "excerpt": quote}
    atom = {"path": "versions[0].formula", "kind": "formula", "source": source}
    return {
        "name": name,
        "kind": "derived",
        "entity": "Household",
        "dtype": "Money",
        "period": "Month",
        "source": CITATION,
        "metadata": {"proof": {"atoms": [atom]}},
        "versions": [{"effective_from": "2020-01-01", "formula": formula}],
    } | change


def share(formula="0.40", quote=WORDS, **change):
    told = f"The share that {TO} applies. That file isn't there yet."
    fields = {"kind": "parameter", "dtype": "Rate", "description": told}
    return made(SHARE, formula, quote, **(fields | change))


def shown(*rules, row=None, law=LAW, total="rent + taxes", **change):
    file = {"rules": [*(rules or [share(**change)]), made(TOTAL, total, ALLOWED)]}
    return applied_elsewhere.shown(row or entry(law=law), law, file)


def test_a_parameter_that_nothing_here_reads_holds_the_number():
    assert shown()
    assert shown(formula="0.4") and shown(quote=f"Housing costs. {WORDS}")
    # What a person reads may name the parameter.
    noted = made("note", "rent", ALLOWED, description=f"Beside {SHARE}.")
    assert shown(share(), noted)


@pytest.mark.parametrize(
    "change",
    [
        {"formula": "0.04"},
        {"formula": "40"},
        {"formula": "0.4 + 0"},
        {"formula": "0.41"},
        {"quote": "in excess of 40 percent of the household's income"},
        {"kind": "derived"},
        {"description": "A share."},
        {"description": None},
        {"description": f"The share that {TO}_2 applies."},
        {"versions": []},
        {
            "versions": [
                {"effective_from": "2020-01-01", "formula": "0.40"},
                {"effective_from": "2022-01-01", "formula": "0.40"},
            ]
        },
        {"versions": [{"effective_from": "2020-01-01", "values": {"1": 0.4}}]},
    ],
)
def test_the_parameter_holds_this_number_and_says_who_applies_it(change):
    try:
        assert not shown(**change)
    except KeyError:
        # The whole check takes a broken file as one that shows nothing.
        assert "formula" not in change["versions"][0]


def test_no_rule_here_reads_or_repeats_it():
    assert not shown(total=f"max(0, rent + taxes - {SHARE} * income)")
    other = made("other", "rent", ALLOWED, source_relation={"target": f"us:x#{SHARE}"})
    assert not shown(share(), other)
    assert not shown(share(), made("other", "rent", WORDS))
    assert not shown(share(), share())
    # Another rule that writes the number applies it too.
    for number in ("0.4", ".40", "0.400"):
        assert not shown(total=f"rent + taxes - {number} * income")
    assert shown(total="rent + taxes - 0.04 * income")
    assert not shown(made("other", "rent", ALLOWED))


def test_the_quote_belongs_to_the_place_of_the_entry():
    twice = f"(1) For a couple: {WORDS}\n(2) For a child: {WORDS}"
    second = entry(law=twice, physical_start=twice.rindex(WORDS))
    assert not shown(law=twice, row=second)
    assert shown(law=twice, row=second, quote=f"(2) For a child: {WORDS}")


def findings(monkeypatch, entries, held=None, law=LAW, value="=0.4"):
    """The findings of the whole check that ask for a case at a number."""
    lines = "\n".join(map(json.dumps, entries))
    monkeypatch.setattr(rr, "load", lambda: rr.parse(lines))
    subject = {"entity": "Household", "period": "Month", "dtype": "Money"}
    module = {
        "format": "rulespec/v1",
        "module": {"source_verification": {"corpus_citation_path": CITATION}},
        "inputs": [{"name": name, **subject} for name in ("rent", "taxes")],
        "rules": [held or share(), made(TOTAL, "rent + taxes", ALLOWED)],
    }
    case = {
        "name": "rent_and_taxes",
        "period": "2021-01",
        "input": {f"{MODULE}#input.rent": 500, f"{MODULE}#input.taxes": 20},
        "output": {f"{MODULE}#{TOTAL}": 520},
    }
    texts = [yaml.safe_dump(part, sort_keys=False) for part in (module, [case])]
    path = "statutes/7/9999/a.yaml"
    report = replay_case(
        ReplayCase("made-up", "0", CITATION, path, *texts, law, None, "us", {})
    )
    assert report["error"] is None
    return [issue for issue in report["issues"] if value in issue]


def test_the_whole_check_asks_for_no_case_at_the_number(monkeypatch):
    (asked,) = findings(monkeypatch, [])
    assert "applies the number" not in asked
    assert findings(monkeypatch, [entry()]) == []
    # With another value the demand stays, and says what would meet the entry.
    (kept,) = findings(monkeypatch, [entry()], share("0.04"))
    assert f"{TO} applies the number" in kept
    # So it does for another number of the same text.
    more = f"{LAW} Expenses in excess of 40 percent of the wages are not paid."
    assert findings(monkeypatch, [entry(law=more)], law=more)


def test_another_number_of_the_same_words_keeps_its_case(monkeypatch):
    words = f"For a household of more than two persons, housing{WORDS[7:]}"
    law = f"Housing costs. {words} {ALLOWED}"
    row, held = entry(words, law=law), share(quote=words)
    assert shown(held, row=row, law=law)
    assert findings(monkeypatch, [], held, law, "=2")
    assert findings(monkeypatch, [row], held, law, "=2")


@pytest.mark.parametrize(
    "by",
    [
        {"address": None},
        {"address": [TO]},
        {"address": f"{TO} "},
        {"address": TO.replace("#", ".yaml#")},
        {"address": "us:statutes/7/9999/a#excess"},
        {"address": "us:policies/usda/fns/page-6#excess"},
        {"named_in": None},
        {"named_in": NAMED | {"text": ""}},
        {"named_in": NAMED | {"more": "x"}},
        # The words name no section, another one, or a longer number.
        {"named_in": NAMED | {"text": "the other deductions"}},
        {"named_in": NAMED | {"text": "deductions of section 9997"}},
        {"named_in": NAMED | {"text": "deductions of section 99990"}},
        {"named_in": NAMED | {"text": "deductions of section 9999.1"}},
        # They stand in a third section, or name their own.
        {"named_in": NAMED | {"citation_path": "us/statute/7/9997"}},
        {"named_in": {"citation_path": CITATION, "text": "under section 9999"}},
        {"more": "x"},
    ],
)
def test_a_broken_entry_is_refused(by):
    assert rr.parse(json.dumps(entry()))
    row = entry()
    row["applied_by"] |= by
    with pytest.raises((ValueError, TypeError)):
        rr.parse(json.dumps(row))


def test_a_printed_number_has_one_entry():
    other = {"address": TO.replace("excess", "other")}
    part = WORDS[WORDS.index("in excess") :]
    for second in (entry(by=other), entry(part, by=other), entry(part)):
        with pytest.raises(ValueError):
            rr.parse("\n".join(map(json.dumps, (entry(), second))))
    # The same words at another place are another number.
    law = f"(1) {WORDS}\n(2) {WORDS}"
    last = entry(law=law, by=other, physical_start=law.rindex(WORDS))
    assert len(rr.parse("\n".join(map(json.dumps, (entry(law=law), last))))) == 2


def test_either_section_can_name_the_other():
    here = {"citation_path": "us/statute/7/9999/b", "text": "as section 9998(b) says"}
    assert rr.parse(json.dumps(entry(by={"named_in": here})))
    named = {"citation_path": "us/regulation/7/9999/10/e/1"}
    row = {
        "citation_path": "us/regulation/7/9999/9/d/6",
        "text": WORDS,
        "applied_by": {
            "address": "us:regulations/7-cfr/9999/10/e/1#excess",
            "named_in": named | {"text": "in accordance with § 9999.9(d)(5)"},
        },
    }
    assert applied_elsewhere.valid(row)
    named["text"] = "in accordance with § 9999.95"
    row["applied_by"]["named_in"] = named
    assert not applied_elsewhere.valid(row)


@pytest.mark.parametrize(
    "text", ["in excess of a share", "40 percent, and 20 percent for a couple"]
)
def test_the_words_print_exactly_one_number(text):
    row = entry(text, law=f"(1) {text}.")
    with pytest.raises(ValueError):
        rr.parse(json.dumps(row))


@pytest.mark.parametrize("number", range(4))
def test_the_entry_holds_every_question(number):
    questions = entry()["reviewer_must_verify"]
    assert len(questions) == 4
    del questions[number]
    with pytest.raises(ValueError):
        rr.parse(json.dumps(entry(reviewer_must_verify=questions)))
