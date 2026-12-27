"""A reviewed entry names the outputs of other modules that decide one condition.

Made-up law, rules and entries, after 26 USC 2(a), 151(d)(5) and 25B(b)(1).
"""

from __future__ import annotations

import hashlib
import json

import pytest

from axiom_encode.harness import decided_elsewhere
from axiom_encode.harness import reviewed_readings as rr
from tests.pair_cases import CITATION, MODULE, pair_finding

ALIEN_WORDS = "(1) A credit is allowed unless the taxpayer is a nonresident alien."
DEPENDENT_WORDS = (
    "(2) The credit is allowed unless the taxpayer is a dependent of another taxpayer."
)
LAW = f"{ALIEN_WORDS}\n{DEPENDENT_WORDS}"
STATUS, CLAIM, INCOME = (
    f"us:statutes/7/9998#{name}" for name in ("alien_status", "claim_status", "income")
)
ALIEN, CLAIMED, CREDIT = "alien_here", "claimed_here", "credit_is_allowed"
RIGHT = {
    ALIEN: "alien_status",
    CLAIMED: "claim_status",
    CREDIT: f"not {ALIEN} and not {CLAIMED}",
}
OUTPUTS = {"alien_status": "is_alien", "claim_status": "is_claimed", "income": "wages"}


def entry(text, decided_by, law=LAW, **change):
    return {
        "citation_path": CITATION,
        "source_text_sha256": rr.text_sha256(law),
        "physical_start": law.index(text),
        "text": text,
        "reading": "decided_elsewhere",
        "decided_by": decided_by,
        "reason": "Made up",
        "not_examined": ["Meaning"],
        "reviewer_must_verify": [
            f"Is {address} the right output for this condition?"
            for address in decided_by
        ],
        "author": "A",
        "reviewer": "B",
        "reviewed_at": "2026-01-01",
        "review_evidence": "docs/reviewed-readings.md",
    } | change


BOTH = [entry(ALIEN_WORDS, {STATUS: []}), entry(DEPENDENT_WORDS, {CLAIM: []})]


@pytest.fixture
def finding(monkeypatch):
    """The pair finding of a file; a case is ``(facts there, facts here, results)``."""

    def run(rules, cases, entries=BOTH, law=LAW, where=None, day="2021", targets=None):
        lines = "\n".join(e if isinstance(e, str) else json.dumps(e) for e in entries)
        monkeypatch.setattr(rr, "load", lambda: rr.parse(lines))
        provider = json.dumps(
            {
                "format": "rulespec/v1",
                "inputs": [{"name": name} for name in OUTPUTS.values()],
                "rules": [
                    {
                        "name": name,
                        "kind": "derived",
                        "entity": "Person",
                        "dtype": "Money" if name == "income" else "Judgment",
                        "period": "Year",
                        "versions": [{"effective_from": "2020-01-01", "formula": fact}],
                    }
                    for name, fact in OUTPUTS.items()
                ],
            }
        )
        digest = "sha256:" + hashlib.sha256(provider.encode()).hexdigest()
        read = {n: str(f).replace("'", " ").replace("(", " ") for n, f in rules.items()}
        module = "us:statutes/7/9998#"
        return pair_finding(
            law,
            rules,
            [
                (
                    c[3] if len(c) > 3 else day,
                    {f"{module}input.{n}": v for n, v in c[0].items()} | c[1],
                    c[2],
                )
                for c in cases
            ],
            where=where or "7 USC 9999(a)(1), 7 USC 9999(a)(2)",
            imports={
                rule: [
                    {
                        "target": (targets or {}).get(name, module + name),
                        "output": name,
                        "hash": digest,
                    }
                    for name in OUTPUTS
                    if name in text.split()
                ]
                for rule, text in read.items()
            },
            context={module[:-1]: provider},
        )

    return run


def case(alien, claimed, here=None, credit=None, **results):
    allowed = not alien and not claimed if credit is None else credit
    stated = {ALIEN: alien, CLAIMED: claimed, CREDIT: allowed} | results
    return {"is_alien": alien, "is_claimed": claimed}, here or {}, stated


NEITHER, AN_ALIEN, A_CLAIM = case(False, False), case(True, False), case(False, True)
CASES = [NEITHER, AN_ALIEN, A_CLAIM]


def without(name, source):
    return (*source[:2], {n: v for n, v in source[2].items() if n != name})


def test_the_entries_settle_their_conditions(finding):
    assert finding(RIGHT, CASES) is None
    unread = finding(RIGHT, CASES, entries=[])
    assert ALIEN_WORDS in unread and DEPENDENT_WORDS in unread


def test_the_other_condition_is_asked_for_as_before(finding):
    asked = finding(RIGHT, CASES, entries=BOTH[:1])
    assert ALIEN_WORDS not in asked and DEPENDENT_WORDS in asked


def test_a_yes_or_no_may_be_handed_on_as_its_opposite(finding):
    rules = {
        **RIGHT,
        ALIEN: "not alien_status",
        CREDIT: f"{ALIEN} and not {CLAIMED}",
    }
    cases = [(there, here, out | {ALIEN: not out[ALIEN]}) for there, here, out in CASES]
    assert finding(rules, cases) is None


FACT = "return_is_filed"
AT_FACT = [
    case(alien, claimed, {FACT: True})
    for alien, claimed in ((False, False), (True, False), (False, True))
]


@pytest.mark.parametrize(
    "rules",
    [
        pytest.param({ALIEN: f"alien_status and {FACT}"}, id="does more"),
        pytest.param({"alien_again": "alien_status"}, id="two rules for one address"),
        pytest.param({CREDIT: f"not alien_status and not {CLAIMED}"}, id="not read"),
        pytest.param(
            {CREDIT: f"not {ALIEN} and not {CLAIMED} and not alien_status"},
            id="also read directly",
        ),
        pytest.param({CREDIT: f"not {ALIEN}"}, id="only repeats"),
        pytest.param(
            {
                ALIEN: [
                    ("2020-01-01", "alien_status", LAW),
                    ("2023-01-01", "alien_status", LAW),
                ]
            },
            id="two versions of the handing-on rule",
        ),
        pytest.param(
            {
                CREDIT: [
                    ("2020-01-01", RIGHT[CREDIT], LAW),
                    ("2023-01-01", FACT, LAW),
                ]
            },
            id="two versions of the result",
        ),
    ],
)
def test_other_rules_leave_the_demand(finding, rules):
    assert finding(RIGHT, AT_FACT) is None
    assert ALIEN_WORDS in finding({**RIGHT, **rules}, AT_FACT)


@pytest.mark.parametrize(
    "cases",
    [
        pytest.param([NEITHER, A_CLAIM], id="no pair"),
        pytest.param([NEITHER, case(True, True), A_CLAIM], id="another one changes"),
        pytest.param([NEITHER, without(ALIEN, AN_ALIEN), A_CLAIM], id="not stated"),
        pytest.param(
            [NEITHER, without(CLAIMED, AN_ALIEN), A_CLAIM], id="another one not stated"
        ),
        pytest.param([NEITHER, without(CREDIT, AN_ALIEN), A_CLAIM], id="no result"),
        pytest.param(
            [NEITHER, case(True, False, credit=True), A_CLAIM], id="the same result"
        ),
        pytest.param([NEITHER, (*AN_ALIEN, "2022"), A_CLAIM], id="another year"),
    ],
)
def test_other_pairs_leave_the_demand(finding, cases):
    assert ALIEN_WORDS in finding(RIGHT, cases)


def test_a_fact_of_this_file_may_not_change_too(finding):
    cases = [
        case(False, False, {FACT: True}),
        case(True, False, {FACT: False}),
        case(False, True, {FACT: True}),
    ]
    assert ALIEN_WORDS in finding(RIGHT, cases)


def test_the_address_is_exact(finding):
    other = {"alien_status": "us:statutes/7/9997#alien_status"}
    assert ALIEN_WORDS in finding(RIGHT, CASES, targets=other)


EITHER = (
    "(1) A credit is allowed unless the taxpayer is a nonresident alien or a dependent."
)
EITHER_LAW = f"{EITHER}\n(2) The credit is allowed unless the return is late."
LATE, TIMELY = "return_is_late", "return_allows_the_credit"


def test_each_address_of_one_condition_needs_its_pair(finding):
    rules = {
        **RIGHT,
        TIMELY: f"not {LATE}",
        CREDIT: f"not {ALIEN} and not {CLAIMED} and {TIMELY}",
    }
    cases = [
        case(
            alien,
            claimed,
            {LATE: late},
            not (alien or claimed or late),
            **{TIMELY: not late},
        )
        for alien, claimed, late in (
            (False, False, False),
            (False, False, True),
            (True, False, False),
            (False, True, False),
        )
    ]
    entries = [entry(EITHER, {STATUS: [], CLAIM: []}, EITHER_LAW)]
    assert finding(rules, cases, entries, EITHER_LAW) is None
    for kept in (cases[:3], [*cases[:2], cases[3]]):
        asked = finding(rules, kept, entries, EITHER_LAW)
        assert EITHER in asked and "the return is late" not in asked
        # What would meet the entry stands in the finding.
        assert f"hands on {STATUS}; {CLAIM}: its whole formula is the import" in asked


STEPS = (
    "(1) If the income is not over $30,000, the credit is $50.\n"
    "(2) If the income is at least $32,500, the credit is $0."
)
LOW, HIGH = STEPS.split("\n")
STEP_RULES = {
    "income_here": "income",
    "first_step": "50",
    "second_step": "20",
    "credit": "if income_here <= 30000: first_step else: "
    "(if income_here < 32500: second_step else: 0)",
}
STEP_ENTRIES = [
    entry(LOW, {INCOME: [["$30,000", "lower"]]}, STEPS),
    entry(HIGH, {INCOME: [["$32,500", "higher"]]}, STEPS),
]


def steps(*amounts):
    return [
        ({"wages": amount}, {}, {"income_here": amount, "credit": credit})
        for amount, credit in amounts
    ]


STEP_CASES = [(30_000, 50), (30_001, 20), (32_499, 20), (32_500, 0)]


@pytest.mark.parametrize(
    ("cases", "missing"),
    [
        (STEP_CASES, ()),
        # Only one side, too far, and a border that's one off in rule and cases.
        (STEP_CASES[1:], (LOW,)),
        (STEP_CASES[:3], (HIGH,)),
        ([STEP_CASES[0], (31_000, 20), *STEP_CASES[2:]], (LOW,)),
        ([(29_999, 50), (30_000, 20), *STEP_CASES[1:]], (LOW,)),
        ([*STEP_CASES[:3], (32_500, 20), (32_501, 0)], (HIGH,)),
    ],
)
def test_an_amount_has_one_case_at_its_border(finding, cases, missing):
    asked = finding(STEP_RULES, steps(*cases), STEP_ENTRIES, STEPS) or ""
    assert [words for words in (LOW, HIGH) if words in asked] == list(missing)


GOOD = entry(LOW, {INCOME: [["$30,000", "lower"]]}, STEPS)


@pytest.mark.parametrize(
    "decided_by",
    [
        {},
        {INCOME.split("#")[0]: []},
        {f"{INCOME} ": []},
        {INCOME: [["$30,000", "both"]]},
        {INCOME: [["$30,00", "lower"]]},
        {INCOME: [["$3,000", "lower"]]},
        {INCOME: [["30,000", "lower"]]},
    ],
)
def test_a_broken_list_of_addresses_is_refused(decided_by):
    rr.parse(json.dumps(GOOD))
    with pytest.raises(ValueError):
        rr.parse(json.dumps(entry(LOW, decided_by, STEPS)))


@pytest.mark.parametrize(
    "change",
    [
        {"decided_by": [INCOME]},
        {"reviewer_must_verify": ["Meaning"]},
        {"operand_words": [["income", "here"]]},
    ],
)
def test_a_broken_entry_is_refused(change):
    with pytest.raises(ValueError):
        rr.parse(json.dumps(GOOD | change))


def test_an_amount_needs_a_border(finding):
    entries = [entry(LOW, {INCOME: []}, STEPS), STEP_ENTRIES[1]]
    asked = finding(STEP_RULES, steps(*STEP_CASES), entries, STEPS)
    assert LOW in asked and HIGH not in asked


def test_one_broken_line_makes_the_list_unreadable(finding):
    asked = finding(RIGHT, CASES, entries=[*BOTH, GOOD | {"decided_by": {}}])
    assert ALIEN_WORDS in asked and DEPENDENT_WORDS in asked


def test_an_entry_for_a_part_of_the_condition_changes_nothing(finding):
    part = entry("unless the taxpayer is a nonresident alien.", {STATUS: []})
    for cases in (CASES, [NEITHER, A_CLAIM]):
        asked = finding(RIGHT, cases, entries=[part, BOTH[1]])
        assert ALIEN_WORDS in asked and "hands on" not in asked


def test_a_case_that_states_less_spoils_nothing(finding):
    assert finding(RIGHT, [without(CLAIMED, AN_ALIEN), *CASES]) is None


def shown(rules=(), module=MODULE, given=None, **payload):
    """The check itself, for files that the helper can't write."""

    made = [
        {"name": name, "dtype": "Judgment", "versions": [{"formula": formula}]}
        for name, formula in RIGHT.items()
    ]
    cases = [
        {
            "name": str(n),
            "period": "2021",
            "input": {"us:statutes/7/9998#input.given": (given or list)()},
            "output": {f"{module}#{name}": value for name, value in results.items()},
        }
        for n, (_there, _here, results) in enumerate(CASES)
    ]
    file = {"imports": [STATUS, CLAIM], "rules": [*made, *rules]} | payload
    return decided_elsewhere.shown(BOTH[0], [CREDIT], file, cases)


def test_a_name_that_could_come_from_elsewhere_counts_for_nothing():
    assert shown()
    assert not shown(imports=[STATUS, CLAIM, "us:statutes/7/9997"])
    assert not shown(imports=[STATUS, CLAIM, "us:statutes/7/9997#alien_status"])
    assert not shown(inputs=[{"name": "alien_status"}])
    assert not shown([{"name": "sets_credit", "source_relation": {"type": "sets"}}])


def test_the_cases_state_results_of_this_file():
    assert not shown(module="us:statutes/7/9997")


def test_a_list_of_rows_may_not_change():
    count = iter(range(9))
    assert shown(given=lambda: next(count))
    assert not shown(given=lambda: [next(count)])
