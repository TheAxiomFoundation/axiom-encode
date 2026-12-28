"""A reviewed entry with one output of another module, and one rule for each entry.

Made-up law, rules and entries.
"""

from __future__ import annotations

import json

import pytest

from axiom_encode.harness import decided_elsewhere
from axiom_encode.harness import reviewed_readings as rr
from tests.pair_cases import CITATION, MODULE, pair_finding

FIRST = (
    "(1) When it moves, a household may choose its allowance, unless the State has"
    " opted to set one."
)
SECOND = (
    "(2) A household with a long period may also change its allowance at the yearly"
    " talk if the State has not opted to set one."
)
LAW = f"{FIRST}\n{SECOND}"
OTHER = "us:statutes/7/9998"
OPTED = f"{OTHER}#state_has_opted"
SETS, MOVES, TALKS = "state_sets_allowance", "household_moves", "yearly_talk"
CHOOSES, CHANGES, MAY = "may_choose_at_move", "may_change_at_talk", "may_choose_now"
RULES = {
    SETS: "state_has_opted",
    MOVES: "household_moves_this_month",
    TALKS: "household_has_yearly_talk",
    CHOOSES: f"{MOVES} and not {SETS}",
    CHANGES: f"{TALKS} and not {SETS}",
    MAY: f"{CHOOSES} or {CHANGES}",
}
QUOTES = {CHOOSES: (FIRST,), CHANGES: (SECOND,)}
# The State has opted, the household moves, it has the talk.
CASES = [
    (False, True, False),
    (True, True, False),
    (False, False, True),
    (True, False, True),
]


def entry(text=FIRST, effect="lowers", address=OPTED, law=LAW, **change):
    decided = {"address": address, "effect": effect}
    row = {
        "citation_path": CITATION,
        "source_text_sha256": rr.text_sha256(law),
        "physical_start": law.index(text),
        "text": text,
        "reading": "decided_elsewhere",
        "decided_by": decided,
        "reason": "Made up",
        "not_examined": ["Meaning"],
        "author": "A",
        "reviewer": "B",
        "reviewed_at": "2026-01-01",
        "review_evidence": "docs/reviewed-readings.md",
    }
    row["reviewer_must_verify"] = decided_elsewhere.questions(row)
    return row | change


BOTH = [entry(), entry(SECOND)]


def made(name, formula, *quotes, **change):
    path = {"path": "versions[0].formula", "kind": "formula"}
    return {
        "name": name,
        "kind": "derived",
        "entity": "Household",
        "dtype": "Judgment",
        "period": "Month",
        "metadata": {
            "proof": {
                "atoms": [
                    path
                    | {"source": {"corpus_citation_path": CITATION, "excerpt": quote}}
                    for quote in quotes or ["its allowance"]
                ]
            }
        },
        "versions": [{"effective_from": "2020-01-01", "formula": formula}],
    } | change


def answers(rules, values):
    """What each rule gives for these facts, by its own formula."""
    known = dict(
        zip(
            (
                "state_has_opted",
                "household_moves_this_month",
                "household_has_yearly_talk",
            ),
            values,
        )
    )
    left = dict(rules)
    while left:
        for name, formula in list(left.items()):
            try:
                known[name] = bool(eval(formula, {"__builtins__": {}}, known))
            except NameError:
                continue
            del left[name]
    return {name: known[name] for name in rules}


def met(
    change=None,
    entries=BOTH,
    cases=CASES,
    quotes=None,
    state=None,
    extra=(),
    fields=None,
    drop=(),
):
    """The texts of the entries that a file with these rules meets."""
    rules = RULES | (change or {})
    file = {
        "imports": [OPTED],
        "inputs": [
            {"name": "household_moves_this_month"},
            {"name": "household_has_yearly_talk"},
        ],
        "rules": [
            made(name, formula, *(QUOTES | (quotes or {})).get(name, ()))
            | (fields or {}).get(name, {})
            for name, formula in rules.items()
        ]
        + list(extra),
    }
    tests = []
    for values in cases:
        result = answers(rules, values) | (state or {})
        tests.append(
            {
                "period": "2021-01",
                "input": {f"{OTHER}#input.opted": values[0]},
                "output": {
                    f"{MODULE}#{name}": "holds" if yes else "not_holds"
                    for name, yes in result.items()
                    if name not in drop
                },
            }
        )
    rows = decided_elsewhere.settled(entries, LAW, file, tests)
    return [row["text"] for row in rows]


def test_one_output_settles_each_sentence_with_a_pair_of_its_own():
    assert met() == [FIRST, SECOND]
    assert met(cases=CASES[:2]) == [FIRST]
    assert met(cases=CASES[2:]) == [SECOND]
    assert met(cases=[CASES[0], CASES[3]]) == []


def test_the_whole_check_takes_these_entries(monkeypatch):
    def finding(entries, rules=RULES, cases=CASES):
        lines = "\n".join(map(json.dumps, entries))
        monkeypatch.setattr(rr, "load", lambda: rr.parse(lines))
        provider = {
            "format": "rulespec/v1",
            "inputs": [{"name": "opted"}],
            "rules": [made("state_has_opted", "opted")],
        }
        return pair_finding(
            LAW,
            {
                name: [("2020-01-01", formula, QUOTES.get(name, ("its allowance",))[0])]
                for name, formula in rules.items()
            },
            [
                (
                    "2021-01",
                    {
                        f"{OTHER}#input.opted": values[0],
                        "household_moves_this_month": values[1],
                        "household_has_yearly_talk": values[2],
                    },
                    answers(rules, values),
                )
                for values in cases
            ],
            where="7 USC 9999(a)(1), 7 USC 9999(a)(2)",
            imports={
                SETS: [
                    {
                        "target": OPTED,
                        "output": "state_has_opted",
                        "hash": "sha256:" + "0" * 64,
                    }
                ]
            },
            context={OTHER: json.dumps(provider)},
        )

    assert finding(BOTH) is None
    unread = finding([])
    assert FIRST in unread and SECOND in unread
    one = finding(BOTH[:1])
    assert FIRST not in one and SECOND in one
    ignored = finding(BOTH, RULES | {CHOOSES: f"{MOVES} and ({MOVES} or {SETS})"})
    assert "never turns to yes" in ignored and "It serves no other entry" in ignored


@pytest.mark.parametrize(
    "formula",
    [
        MOVES,
        f"{MOVES} and {SETS}",
        f"{MOVES} and not state_has_opted",
        f"{MOVES} and not {SETS} and household_moves_this_month",
        # With another answer beside it, the output moves the result the other way.
        f"({MOVES} and not {SETS}) or (not {MOVES} and {SETS})",
        f"{MOVES} and (not {SETS} or {SETS})",
        f"{MOVES} and not {SETS}  # as printed",
    ],
)
def test_the_result_follows_the_output_as_the_entry_says(formula):
    assert FIRST not in met({CHOOSES: formula})


def test_the_opposite_can_be_handed_on():
    turned = {SETS: "not state_has_opted"}
    assert met(turned) == []
    free = {CHOOSES: f"{MOVES} and {SETS}", CHANGES: f"{TALKS} and {SETS}"}
    assert met(turned | free) == [FIRST, SECOND]


def test_a_wrong_effect_or_address_settles_nothing():
    assert met(entries=[entry(effect="raises")]) == []
    assert met(entries=[entry(address=f"{OTHER}#state_may_opt")]) == []
    raised = {CHOOSES: f"{MOVES} and {SETS}"}
    assert met(raised, entries=[entry(effect="raises")]) == [FIRST]


def test_the_other_rules_keep_their_answer_in_the_pair():
    # A move that turns with the output shows nothing about the output itself.
    assert met({MOVES: "household_moves_this_month and not state_has_opted"}) == [
        SECOND
    ]
    for name in (SETS, MOVES, CHOOSES):
        assert FIRST not in met(drop=[name])
    assert FIRST not in met(state={CHOOSES: True})


@pytest.mark.parametrize(
    "change",
    [
        {"dtype": "Money"},
        {"kind": "parameter"},
        {"entity": "Person"},
        {"period": "Year"},
        {"versions": [{"effective_from": "2022-01-01", "formula": "true"}]},
    ],
)
def test_the_other_rules_are_yes_or_no_rules_of_this_file(change):
    assert met(fields={MOVES: {}}) == [FIRST, SECOND]
    assert FIRST not in met(fields={MOVES: change})


def test_the_output_can_be_the_whole_condition():
    alone = {CHOOSES: f"not {SETS}"}
    assert met(alone, entries=BOTH[:1], cases=CASES[:2]) == [FIRST]
    # Without the rule that hands the output on, nothing here can state it.
    past = {CHOOSES: "not state_has_opted"}
    assert met(past, entries=BOTH[:1], cases=CASES[:2]) == []


def test_one_rule_hands_the_output_on():
    second = made("second_name", "state_has_opted")
    assert met(extra=[second]) == []


def test_one_rule_serves_one_entry():
    # The change at the talk works in spite of the State's choice.
    wrong = {CHOOSES: f"({MOVES} and not {SETS}) or {TALKS}", CHANGES: TALKS}
    quotes = {CHOOSES: (FIRST, SECOND), CHANGES: ("its allowance",)}
    assert met(wrong, quotes=quotes) == []
    # The same rule for one entry alone leaves the other sentence to its own demand.
    assert met(wrong, quotes=quotes, entries=BOTH[:1]) == [FIRST]


def test_each_entry_has_two_cases_of_its_own():
    shared = [(False, True, True), (True, True, True)]
    assert met(cases=shared) == [FIRST]
    assert met(cases=[*shared, shared[1]]) == [FIRST, SECOND]


@pytest.mark.parametrize(
    "decided_by",
    [
        {},
        {"address": OPTED},
        {"address": OPTED, "effect": "changes"},
        {"address": OPTED, "effect": ["lowers"]},
        {"address": OPTED, "effect": "lowers", "more": 1},
        {"address": [OPTED], "effect": "lowers"},
        {"address": f"{MODULE}#x", "effect": "lowers"},
        {"address": f"{OTHER}.yaml#x", "effect": "lowers"},
        [OPTED],
    ],
)
def test_a_broken_single_address_is_refused(decided_by):
    assert rr.parse(json.dumps(entry()))
    with pytest.raises((ValueError, TypeError)):
        rr.parse(json.dumps(entry(decided_by=decided_by)))


@pytest.mark.parametrize("number", range(4))
def test_the_entry_holds_every_question(number):
    questions = entry()["reviewer_must_verify"]
    assert len(questions) == 4
    del questions[number]
    with pytest.raises(ValueError):
        rr.parse(json.dumps(entry(reviewer_must_verify=questions)))
