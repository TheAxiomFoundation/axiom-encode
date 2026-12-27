"""A condition that only another module answers has its pair beside other conditions.

Made-up law and rules, after 26 USC 2(a) and 151(d)(5): each rule hands on one yes
or no of another module, and the cases assert it.
"""

from __future__ import annotations

import hashlib
import itertools
import json

import pytest

from axiom_encode.harness import pair_handed_on_result
from tests.pair_cases import pair_finding

FIRST = "(1) A credit is allowed unless the taxpayer is a nonresident alien."
LAW = (
    f"{FIRST}\n(2) The credit is allowed unless the taxpayer is a dependent of "
    "another taxpayer."
)
WHERE = "7 USC 9999(a)(1), 7 USC 9999(a)(2)"
ALIEN = "taxpayer_is_a_nonresident_alien"
DEPENDENT = "taxpayer_is_a_dependent_of_another_taxpayer"
CREDIT = "credit_is_allowed"
TARGET = "us:statutes/7/9998#"
OUTPUTS = {
    "alien_status": "is_alien",
    "dependent_status": "is_dependent",
    "both_status": "is_alien or is_dependent",
    "other_amount": "5",
}
RIGHT = {
    ALIEN: "alien_status",
    DEPENDENT: "dependent_status",
    CREDIT: f"not {ALIEN} and not {DEPENDENT}",
}
FACT = "person_is_a_dependent"


def _provider():
    return json.dumps(
        {
            "format": "rulespec/v1",
            "inputs": [{"name": name} for name in ("is_alien", "is_dependent", FACT)],
            "rules": [
                {
                    "name": name,
                    "kind": "derived",
                    "entity": "Person",
                    "dtype": "Money" if formula == "5" else "Judgment",
                    "period": "Year",
                    "versions": [{"effective_from": "2020-01-01", "formula": formula}],
                }
                for name, formula in OUTPUTS.items()
            ],
        }
    )


def _finding(rules, cases, law=LAW, where=WHERE):
    """Cases are ``(is_alien, is_dependent, own facts, results)``."""

    provider = _provider()
    digest = "sha256:" + hashlib.sha256(provider.encode()).hexdigest()
    given = [f"{TARGET}input.{name}" for name in ("is_alien", "is_dependent")]
    return pair_finding(
        law,
        rules,
        [
            ("2021", {given[0]: alien, given[1]: dependent, **own}, results)
            for alien, dependent, own, results in cases
        ],
        where=where,
        imports={
            rule: [
                {"target": TARGET + name, "output": name, "hash": digest}
                for name in OUTPUTS
                if name in str(formula).replace("'", " ").split()
            ]
            for rule, formula in rules.items()
        },
        context={TARGET[:-1]: provider},
    )


def _results(alien, dependent):
    return {ALIEN: alien, DEPENDENT: dependent, CREDIT: not alien and not dependent}


# No condition is met, then each one alone.
ALONE = [(False, False), (True, False), (False, True)]
CASES = [(*pair, {}, _results(*pair)) for pair in ALONE]
BESIDE_A_FACT = [
    (alien, False, {FACT: fact}, _results(alien, fact)) for alien, fact in ALONE
]


def test_each_handed_on_condition_has_its_pair():
    assert _finding(RIGHT, CASES) is None


def test_a_fact_of_the_module_has_its_pair_beside_a_handed_on_condition():
    assert _finding({**RIGHT, DEPENDENT: FACT}, BESIDE_A_FACT) is None


def test_the_rule_may_read_the_fact_itself():
    rules = {ALIEN: "alien_status", CREDIT: f"not {ALIEN} and not {DEPENDENT}"}
    cases = [
        (
            alien,
            False,
            {DEPENDENT: fact},
            {ALIEN: alien, CREDIT: not alien and not fact},
        )
        for alien, fact in ALONE
    ]
    assert _finding(rules, cases) is None


FILED = "return_is_filed"
JOINED = "taxpayer_is_an_alien_or_a_dependent"
REBATE = "rebate_is_allowed"
APART = {
    ALIEN: "alien_status",
    DEPENDENT: "dependent_status",
    CREDIT: f"{FILED} and not {ALIEN}",
    REBATE: f"{FILED} and not {DEPENDENT}",
}


def _apart(*pairs):
    """Cases for ``APART``, given as the two results."""

    return [
        (a, d, {FILED: True}, {ALIEN: x, DEPENDENT: y, CREDIT: not x, REBATE: not y})
        for (a, d), (x, y) in pairs
    ]


def _joined(rule):
    return {
        ALIEN: "alien_status",
        "taxpayer_status": rule,
        JOINED: f"{ALIEN} or taxpayer_status",
        CREDIT: f"{FILED} and not {JOINED}",
    }


def _joined_results(alien, other):
    barred = alien or other
    return {ALIEN: alien, "taxpayer_status": other, JOINED: barred, CREDIT: not barred}


def test_two_results_and_a_result_joined_with_a_fact_have_their_pairs():
    assert _finding(APART, _apart(*zip(ALONE, ALONE, strict=True))) is None
    cases = [
        (alien, False, {FACT: fact, FILED: True}, _joined_results(alien, fact))
        for alien, fact in ALONE
    ]
    assert _finding(_joined(FACT), cases) is None


def test_a_handed_on_amount_is_no_yes_or_no():
    rules = {**RIGHT, "amount_of_the_other_section": "other_amount"}
    cases = [
        (*given, {**results, "amount_of_the_other_section": 5})
        for *given, results in CASES
    ]
    assert _finding(rules, cases) is None


WRONG = {
    "same import behind both": (
        {**APART, DEPENDENT: "alien_status"},
        _apart(((False, False), (False, False)), ((True, False), (True, True))),
    ),
    "the same, and each pair leaves the other result out": (
        {**APART, DEPENDENT: "alien_status"},
        [
            (alien, False, {FILED: True}, {name: alien, result: not alien})
            for name, result in ((ALIEN, CREDIT), (DEPENDENT, REBATE))
            for alien in (False, True)
        ],
    ),
    "one fact behind two results": (
        {**APART, DEPENDENT: "both_status"},
        _apart(((False, False), (False, False)), ((True, False), (True, True))),
    ),
    "one result read by two rules": (
        {**APART, REBATE: f"{FILED} and not {ALIEN}"},
        [
            (a, d, given, {**results, REBATE: not a})
            for a, d, given, results in _apart(*zip(ALONE, ALONE, strict=True))[:2]
        ],
    ),
    "one fact of the module read by two rules": (
        {
            ALIEN: "alien_status",
            "taxpayer_status": FACT,
            CREDIT: f"not {ALIEN} and not taxpayer_status",
            REBATE: f"not taxpayer_status and not {ALIEN}",
        },
        [
            (
                False,
                False,
                {FACT: fact},
                {
                    ALIEN: False,
                    "taxpayer_status": fact,
                    CREDIT: not fact,
                    REBATE: not fact,
                },
            )
            for fact in (False, True)
        ],
    ),
    "the second condition left out": (
        {**RIGHT, CREDIT: f"{FILED} and not {ALIEN}"},
        [(a, d, {FILED: True}, {**_results(a, d), CREDIT: not a}) for a, d in ALONE],
    ),
    "left out, and a rule says its opposite": (
        {**APART, REBATE: f"not {DEPENDENT}"},
        _apart(*zip(ALONE, ALONE, strict=True)),
    ),
    "left out, and two rules say it again": (
        {**APART, "taxpayer_status": DEPENDENT, REBATE: "not taxpayer_status"},
        [
            (*given, {**results, "taxpayer_status": results[DEPENDENT]})
            for *given, results in _apart(*zip(ALONE, ALONE, strict=True))
        ],
    ),
    "the results asserted in no case": (
        RIGHT,
        [(*pair, {}, {CREDIT: _results(*pair)[CREDIT]}) for pair in ALONE],
    ),
    "no case for the second condition": (RIGHT, CASES[:2]),
    "a result that also reads a fact of the module": (
        {**RIGHT, DEPENDENT: f"dependent_status and {FACT}"},
        [(*pair, {FACT: True}, _results(*pair)) for pair in ALONE],
    ),
    "a fact and a result change": (
        _joined(FACT),
        [
            (
                alien,
                False,
                {FACT: fact, FILED: True},
                _joined_results(alien or fact, fact),
            )
            for alien, fact in ALONE
        ],
    ),
    "the module's fact beside an import in one rule": (
        {**APART, DEPENDENT: f"alien_status and {FACT}"},
        [
            (
                alien,
                False,
                {FACT: fact, FILED: True},
                {
                    ALIEN: alien,
                    DEPENDENT: alien and fact,
                    CREDIT: not alien,
                    REBATE: not (alien and fact),
                },
            )
            for alien, fact in ((False, False), (True, False), (True, True))
        ],
    ),
}


@pytest.mark.parametrize("form", WRONG)
def test_a_condition_without_its_own_pair_stays_open(form):
    rules, cases = WRONG[form]
    assert "missing: provision (" in _finding(rules, cases)


# The first condition is a fact of the module here and has its pair without the import.
SECOND_ONLY = {CREDIT: f"not {ALIEN}"}


def _second_only(rules, cases, **options):
    """``cases`` as for ``_finding``; the first condition gets its two cases."""

    first = [
        (False, False, {**cases[0][2], ALIEN: alien}, {CREDIT: not alien})
        for alien in (False, True)
    ]
    rest = [(a, d, {**own, ALIEN: False}, results) for a, d, own, results in cases]
    return _finding({**SECOND_ONLY, **rules}, [*first, *rest], **options)


def test_the_pair_goes_through_the_handed_on_result():
    def finding(rule, **others):
        rules = {"other_status": "dependent_status", DEPENDENT: rule}
        return _second_only(
            {**rules, REBATE: f"{FILED} and not {DEPENDENT}"},
            [
                (
                    False,
                    dependent,
                    {FACT: True, FILED: True},
                    {
                        "other_status": dependent,
                        DEPENDENT: dependent,
                        REBATE: not dependent,
                    },
                )
                for dependent in (False, True)
            ],
        )

    assert finding(f"other_status and {FACT}") is None
    assert finding(f"dependent_status and {FACT}") is not None


def test_a_module_without_a_handed_on_result_has_no_such_pair():
    def finding(**handed_on):
        rules = {
            "other_status": f"alien_status and {FILED}",
            DEPENDENT: FACT,
            REBATE: f"not other_status and not {DEPENDENT}",
        }
        return _second_only(
            {**rules, **handed_on},
            [
                (
                    False,
                    False,
                    {FACT: fact, FILED: True},
                    {
                        "other_status": False,
                        DEPENDENT: fact,
                        REBATE: not fact,
                        **dict.fromkeys(handed_on, False),
                    },
                )
                for fact in (False, True)
            ],
        )

    assert finding(status_of_the_other_section="alien_status") is None
    assert finding() is not None


def test_a_better_named_fact_that_no_pair_switches_keeps_the_condition_open():
    law = f"{FIRST}\n(2) The credit is allowed unless the trust is a covered trust."

    def finding(rule, given):
        return _second_only(
            {"trust_is_revocable": "dependent_status", REBATE: rule},
            [
                (
                    False,
                    revocable,
                    given,
                    {"trust_is_revocable": revocable, REBATE: not revocable},
                )
                for revocable in (False, True)
            ],
            law=law,
        )

    rule = f"{FILED} and not trust_is_revocable"
    assert finding(rule, {FILED: True}) is None
    named = {FILED: True, "covered_trust": False}
    assert finding(f"not covered_trust and {rule}", named) is not None


def test_a_pair_from_before_the_last_version_shows_nothing():
    def finding(last):
        versions = [
            (start, f"{FILED} and {rule}", LAW)
            for start, rule in (
                ("2020-01-01", f"not {DEPENDENT}"),
                ("2023-01-01", last),
            )
        ]
        return _second_only(
            {DEPENDENT: "dependent_status", REBATE: versions},
            [
                (
                    False,
                    dependent,
                    {FILED: True},
                    {DEPENDENT: dependent, REBATE: not dependent},
                )
                for dependent in (False, True)
            ],
        )

    assert finding(f"not {DEPENDENT}") is None
    assert finding(f"({DEPENDENT} or not {DEPENDENT})") is not None


def test_a_rule_that_needs_the_exception_stays_refused():
    """The pair on the residence would show this condition by itself."""

    resident, confined = "is_resident", "confined_to_public_institution"
    supplement = "entitled_to_supplement"
    rules = {
        resident: "alien_status",
        confined: "dependent_status",
        supplement: f"{resident} and {confined}",
    }
    cases = [
        (a, d, {}, {resident: a, confined: d, supplement: a and d})
        for a, d in itertools.product((False, True), repeat=2)
    ]
    law = (
        f"{FIRST}\n(2) A person is entitled to the supplement if the person is a "
        "resident, unless the person is confined to a public institution."
    )
    assert _second_only(rules, cases, law=law) is not None


@pytest.fixture
def asked(monkeypatch):
    """A list that grows when the pairs of this module are worked out."""

    calls = []
    monkeypatch.setattr(
        pair_handed_on_result,
        "pairs_beside_imports",
        lambda *_args, **_kwargs: calls.append(1) or {},
    )
    return calls


ONE = {ALIEN: "alien_status", CREDIT: f"not {ALIEN}"}
ONE_CASES = [(a, False, {}, {ALIEN: a, CREDIT: not a}) for a in (False, True)]
OUTLINE = (
    "a\nA credit is allowed unless the taxpayer is a nonresident alien.\n"
    "b\nThe credit is allowed unless the taxpayer is a dependent of another taxpayer."
)


def test_one_condition_and_an_outline_without_brackets_stay_as_they_were(asked):
    assert _finding(ONE, ONE_CASES, law=FIRST, where=None) is None
    assert _finding(ONE, ONE_CASES[:1], law=FIRST, where=None) is not None
    assert _finding(RIGHT, CASES, law=OUTLINE, where=None) is not None
    assert not asked


def test_the_pairs_are_worked_out_only_for_an_open_condition(asked):
    rules = {CREDIT: f"not {ALIEN} and not {DEPENDENT}", REBATE: "alien_status"}
    cases = [
        (
            False,
            False,
            {ALIEN: alien, DEPENDENT: dependent},
            {CREDIT: not alien and not dependent, REBATE: False},
        )
        for alien, dependent in ALONE
    ]
    assert _finding(rules, cases) is None
    assert not asked
    assert _finding(rules, cases[:2]) is not None
    assert asked
