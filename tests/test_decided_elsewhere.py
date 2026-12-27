"""A reviewed entry names the outputs of other modules that decide one condition.

Made-up law, rules and entries, after 26 USC 2(a), 151(d)(5) and 25B(b)(1).
"""

from __future__ import annotations

import hashlib
import json

import pytest

from axiom_encode.harness import capital_gift_evidence, decided_elsewhere
from axiom_encode.harness import reviewed_readings as rr
from axiom_encode.harness import source_completeness as sc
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


def asked(decided_by):
    """The questions that an entry holds for its reviewer."""
    places = [(a, *b) for a, borders in decided_by.items() for b in borders]
    return [
        *(
            f"Is {address} the right output for this condition?"
            for address in decided_by
        ),
        *(
            f"Is {amount} the right amount for {address}, and does it go with the {side}"
            " amounts?"
            for address, amount, side in places
        ),
        "How are the addresses joined: does each one alone decide where the text says so?"
        " Name one case for each address alone.",
        "Does the unit's own result depend on the result in which the pairs are shown?",
    ]


def year(number):
    return {
        "period_kind": "tax_year",
        "start": f"{number}-01-01",
        "end": f"{number}-12-31",
    }


def entry(text, decided_by, law=LAW, questions=("Meaning",), **change):
    return {
        "citation_path": CITATION,
        "source_text_sha256": rr.text_sha256(law),
        "physical_start": law.index(text),
        "text": text,
        "reading": "decided_elsewhere",
        "decided_by": decided_by,
        "reason": "Made up",
        "not_examined": ["Meaning"],
        "reviewer_must_verify": list(questions),
        "author": "A",
        "reviewer": "B",
        "reviewed_at": "2026-01-01",
        "review_evidence": "docs/reviewed-readings.md",
    } | change


def reviewed(text, decided_by, law=LAW, **change):
    return entry(text, decided_by, law, asked(decided_by), **change)


BOTH = [reviewed(ALIEN_WORDS, {STATUS: []}), reviewed(DEPENDENT_WORDS, {CLAIM: []})]


@pytest.fixture
def finding(monkeypatch):
    """The pair finding of a file; a case is ``(facts there, facts here, results)``."""

    def run(rules, cases, entries=BOTH, law=LAW, where=None, day=None, targets=None):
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
                    c[3] if len(c) > 3 else day or year(2021),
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
            {CREDIT: f"not {CLAIMED} and {FACT}  # {ALIEN}"}, id="only in a comment"
        ),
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
        pytest.param(
            {
                "between": [
                    ("2020-01-01", f"not {ALIEN}", LAW),
                    ("2023-01-01", FACT, LAW),
                ],
                CREDIT: f"between and not {CLAIMED}",
            },
            id="two versions of a rule between",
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
        pytest.param([NEITHER, (*AN_ALIEN, year(2022)), A_CLAIM], id="another year"),
    ],
)
def test_other_pairs_leave_the_demand(finding, cases):
    assert ALIEN_WORDS in finding(RIGHT, cases)


def test_one_result_shows_a_pair_for_each_address(finding):
    audit = {"audit_is_open": f"not {CLAIMED} and {FACT}"}
    rules = {**RIGHT, CREDIT: f"not {ALIEN} and {FACT}"} | audit
    entries = [reviewed(EITHER, {STATUS: [], CLAIM: []}, EITHER_LAW)]
    cases = [
        case(both, both, {FACT: True}, not both, audit_is_open=not both)
        for both in (False, True)
    ]
    assert EITHER in finding(rules, cases, entries, EITHER_LAW)


MONTH = {"period_kind": "month", "start": "2024-03-01", "end": "2024-03-31"}


def test_the_runner_takes_the_period_and_both_cases_write_it_alike(finding):
    for period in ("2024-03", MONTH):
        assert finding(RIGHT, [(*c, period) for c in CASES]) is None
    mixed = [(*NEITHER, "2024-03"), (*AN_ALIEN, MONTH), (*A_CLAIM, MONTH)]
    # The runner takes no bare year.
    for cases in (mixed, [(*c, "2021") for c in CASES]):
        assert ALIEN_WORDS in finding(RIGHT, cases)


@pytest.mark.parametrize(
    ("value", "other"),
    [(True, False), (True, "true"), ("true", "TRUE"), (11, 11.0), (11, "11.00")],
)
def test_a_fact_of_this_file_is_written_alike(finding, value, other):
    def cases(second):
        facts = zip((False, True, False), (False, False, True), (value, second, value))
        return [case(alien, claimed, {FACT: fact}) for alien, claimed, fact in facts]

    assert finding(RIGHT, cases(value)) is None
    assert ALIEN_WORDS in finding(RIGHT, cases(other))


DEFINED = """qualifying applicant means a resident sponsor unless the applicant is suspended.
sponsor means a person who has—
a
a permit; and
b
insurance."""
FIRST, SECOND = DEFINED.split("\n")[:2]


def test_the_one_output_of_the_definition_shows_the_pairs(finding):
    def quoting(words, formula):
        return [("2020-01-01", formula, words)]

    rules = {
        ALIEN: quoting(SECOND, "alien_status"),
        "sponsor": quoting(SECOND, f"not {ALIEN} and {FACT}"),
        "qualifying": quoting(FIRST, "sponsor and is_resident"),
    }
    entries = [reviewed(FIRST, {STATUS: []}, DEFINED)]

    def asked_for(rules, *names, once=()):
        cases = [
            (
                {"is_alien": alien},
                {FACT: True, "is_resident": True},
                {ALIEN: alien}
                | dict.fromkeys(names if alien else (*names, *once), not alien),
            )
            for alien in (False, True)
        ]
        issue = finding(rules, cases, entries, DEFINED, where="7 USC 9999(a)")
        return FIRST in (issue or "")

    assert not asked_for(rules, "sponsor", "qualifying")
    assert asked_for(rules, "sponsor", once=["qualifying"])
    second = {"also_qualifying": quoting(FIRST, "sponsor and is_resident")}
    names = ("sponsor", "qualifying", "also_qualifying")
    assert asked_for(rules | second, *names)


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
    entries = [reviewed(EITHER, {STATUS: [], CLAIM: []}, EITHER_LAW)]
    assert finding(rules, cases, entries, EITHER_LAW) is None
    for kept in (cases[:3], [*cases[:2], cases[3]]):
        asked = finding(rules, kept, entries, EITHER_LAW)
        assert EITHER in asked and "the return is late" not in asked
        # What would meet the entry stands in the finding.
        assert f"hands on {STATUS}; {CLAIM}: its whole formula is the import" in asked
        assert "have one version" in asked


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
    reviewed(LOW, {INCOME: [["$30,000", "lower"]]}, STEPS),
    reviewed(HIGH, {INCOME: [["$32,500", "higher"]]}, STEPS),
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
        ([*STEP_CASES[:2], (32_496, 20), STEP_CASES[3]], (HIGH,)),
    ],
)
def test_an_amount_has_one_case_at_its_border(finding, cases, missing):
    asked = finding(STEP_RULES, steps(*cases), STEP_ENTRIES, STEPS) or ""
    assert [words for words in (LOW, HIGH) if words in asked] == list(missing)


def border_law(amount, side):
    words = f"(1) If the income is {side} {amount}, the credit is $50."
    return f"{words}\n(2) The credit is allowed unless the return is late.", words


@pytest.mark.parametrize(
    ("printed", "cutoff", "at", "beyond", "met"),
    [
        ("$1.20", "1.20", 1.2, 2.2, True),
        ("$1.20", "1.20", 1.2, 2.21, False),
        # At most two decimals.
        ("$1.20", "1.20", 1.2, 1.201, False),
        (
            "$9007199254740993",
            "9007199254740993",
            9007199254740993,
            9007199254740994,
            True,
        ),
        (
            "$9007199254740993",
            "9007199254740992",
            9007199254740992,
            9007199254740993,
            False,
        ),
    ],
)
def test_the_border_is_exact(finding, printed, cutoff, at, beyond, met):
    law, words = border_law(printed, "not over")
    rules = {
        "income_here": "income",
        "first_step": "50",
        "credit": f"if income_here <= {cutoff}: first_step else: 0",
    }
    entries = [reviewed(words, {INCOME: [[printed, "lower"]]}, law)]
    issue = finding(rules, steps((at, 50), (beyond, 0)), entries, law) or ""
    assert (words not in issue) == met


def test_each_border_of_one_address_needs_its_pair(finding):
    words = "(1) If the income is over $30,000 but not over $32,500, the credit is $20."
    law = f"{words}\n(2) The credit is allowed unless the return is late."
    rules = {
        "income_here": "income",
        "step": "20",
        "credit": "if income_here > 30000 and income_here <= 32500: step else: 0",
    }
    borders = [["$30,000", "lower"], ["$32,500", "lower"]]
    entries = [reviewed(words, {INCOME: borders}, law)]
    cases = steps((30_000, 0), (30_001, 20), (32_500, 20), (32_501, 0))
    assert words not in (finding(rules, cases, entries, law) or "")
    assert words in finding(rules, cases[:3], entries, law)
    assert words in finding(rules, cases[1:], entries, law)


def test_the_finding_names_the_side_of_each_border(finding):
    issue = finding(STEP_RULES, steps((30_000, 50)), STEP_ENTRIES, STEPS)
    assert "with exactly $30,000 in one case and at most 1 more in the other" in issue
    assert "with exactly $32,500 in one case and at most 1 less in the other" in issue


def test_an_amount_is_not_handed_on_with_its_sign_changed(finding):
    rules = {
        **STEP_RULES,
        "income_here": "-income",
        "credit": "if income_here >= -30000: first_step else: "
        "(if income_here > -32500: second_step else: 0)",
    }
    cases = [
        (there, here, out | {"income_here": -out["income_here"]})
        for there, here, out in steps(*STEP_CASES)
    ]
    issue = finding(rules, cases, STEP_ENTRIES, STEPS)
    assert LOW in issue and HIGH in issue


GOOD = reviewed(LOW, {INCOME: [["$30,000", "lower"]]}, STEPS)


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
        {INCOME: {}},
        {INCOME: ""},
        {INCOME: [], f"{MODULE}#credit": []},
        *(
            {address: []}
            for address in (
                f"{MODULE}.yaml#credit",
                f"{MODULE.replace('/9999', '/./9999')}#credit",
                f"{MODULE.replace('/9999', '//9999')}#credit",
                f"{MODULE.replace('/a', '/A')}#credit",
                "us:/#income",
                "us:income#income",
                "uk:statutes/7/9998#income",
            )
        ),
    ],
)
def test_a_broken_list_of_addresses_is_refused(decided_by):
    rr.parse(json.dumps(GOOD))
    broken = reviewed(LOW, decided_by, STEPS)
    with pytest.raises(ValueError):
        rr.parse(json.dumps(broken))


@pytest.mark.parametrize(
    "change",
    [
        {"decided_by": [INCOME]},
        {"citation_path": None},
        {"citation_path": "us"},
        *(
            {
                "reviewer_must_verify": [
                    q for q in GOOD["reviewer_must_verify"] if q != one
                ]
            }
            for one in GOOD["reviewer_must_verify"]
        ),
        {"operand_words": [["income", "here"]]},
    ],
)
def test_a_broken_entry_is_refused(change):
    with pytest.raises(ValueError):
        rr.parse(json.dumps(GOOD | change))


def test_a_printed_amount_has_at_most_two_decimals():
    for amount, broken in (("$1.25", False), ("$1.255", True)):
        law, words = border_law(amount, "not over")
        line = json.dumps(reviewed(words, {INCOME: [[amount, "lower"]]}, law))
        if broken:
            with pytest.raises(ValueError):
                rr.parse(line)
        else:
            rr.parse(line)


def test_each_question_of_several_addresses_is_held():
    good = reviewed(EITHER, {STATUS: [], CLAIM: []}, EITHER_LAW)
    rr.parse(json.dumps(good))
    for one in good["reviewer_must_verify"]:
        kept = [q for q in good["reviewer_must_verify"] if q != one]
        with pytest.raises(ValueError):
            rr.parse(json.dumps(good | {"reviewer_must_verify": kept}))


def test_an_amount_needs_a_border(finding):
    entries = [reviewed(LOW, {INCOME: []}, STEPS), STEP_ENTRIES[1]]
    asked = finding(STEP_RULES, steps(*STEP_CASES), entries, STEPS)
    assert LOW in asked and HIGH not in asked


def test_one_broken_line_makes_the_list_unreadable(finding):
    asked = finding(RIGHT, CASES, entries=[*BOTH, GOOD | {"decided_by": {}}])
    assert ALIEN_WORDS in asked and DEPENDENT_WORDS in asked


def test_an_entry_for_a_part_of_the_condition_changes_nothing(finding):
    part = reviewed("unless the taxpayer is a nonresident alien.", {STATUS: []})
    for cases in (CASES, [NEITHER, A_CLAIM]):
        asked = finding(RIGHT, cases, entries=[part, BOTH[1]])
        assert ALIEN_WORDS in asked and "hands on" not in asked


def test_an_entry_leaves_the_formula_clauses_as_they_are(finding, monkeypatch):
    words = "If the income is not over $30,000"
    law = f"(1) {words}, the credit is 10 percent of the income.\n{HIGH}"
    rules = {
        "income_here": "income",
        "share": "0.1",
        "credit": "if income_here <= 30000: share * income_here else: 0",
    }
    seen, companion = [], sc._companion_test_issues

    def record(*args, **options):
        seen.append(options["formula_branches"])
        return companion(*args, **options)

    monkeypatch.setattr(sc, "_companion_test_issues", record)

    def clauses(*entries):
        finding(rules, steps((30_000, 3_000), (30_001, 0)), entries, law)
        return seen.pop()

    entry = reviewed(words, {INCOME: [["$30,000", "lower"]]}, law)
    assert clauses() and clauses(entry) == clauses()
    # Another check answers for the formula clauses.
    monkeypatch.setattr(
        capital_gift_evidence.CapitalGiftEvidence,
        "partition",
        lambda _self, branches, kind: (() if kind == "formula" else branches, ()),
    )
    assert clauses() == clauses(entry) == ()


def test_a_case_that_states_less_spoils_nothing(finding):
    assert finding(RIGHT, [without(CLAIMED, AN_ALIEN), *CASES]) is None


def shown(
    rules=(),
    module=MODULE,
    given=None,
    row=BOTH[0],
    more=(),
    owners=(CREDIT,),
    change=None,
    apart=dict,
    facts=lambda _number: {},
    state=lambda _number, _name, value: value,
    **payload,
):
    """The check itself, for files that the helper can't write."""

    made = [
        {"name": name, "dtype": "Judgment", "versions": [{"formula": formula}]}
        | (change or {}).get(name, {})
        for name, formula in RIGHT.items()
    ]
    cases = [
        {
            "name": str(n),
            "period": year(2021),
            "input": {"us:statutes/7/9998#input.given": (given or list)()} | facts(n),
            "output": {
                f"{module}#{name}": state(n, name, ("not_holds", "holds")[value])
                for name, value in results.items()
            },
        }
        | apart()
        for n, (_there, _here, results) in enumerate(CASES)
    ]
    file = {"imports": [STATUS, CLAIM], "rules": [*made, *rules]} | payload
    return decided_elsewhere.shown(row, owners, file, [*more, *cases])


def test_a_name_that_could_come_from_elsewhere_counts_for_nothing():
    assert shown()
    assert not shown(owners=())
    assert not shown(imports=[STATUS, CLAIM, "us:statutes/7/9997"])
    assert not shown(imports=[STATUS, CLAIM, "us:statutes/7/9997#alien_status"])
    assert not shown(inputs=[{"name": "alien_status"}])


@pytest.mark.parametrize(
    "formula",
    [
        f"not {ALIEN}",
        f"(not {ALIEN})",
        f"not ({ALIEN})",
        f"not (not ({ALIEN}))",
        f"({ALIEN})  # again",
        f'"""Again."""\nnot {ALIEN}',
        f"{ALIEN} == false",
        f"if {ALIEN}: false else: true",
    ],
)
def test_a_rule_that_only_repeats_another_is_no_result(formula):
    assert not shown(change={CREDIT: {"versions": [{"formula": formula}]}})


def test_only_a_yes_or_no_has_an_opposite():
    def handed_on(formula, dtype="Judgment"):
        def state(_number, name, value):
            return 0 if name == CLAIMED and dtype == "Money" else value

        rule = {"versions": [{"formula": formula}], "dtype": dtype}
        return shown(change={CLAIMED: rule}, state=state)

    assert handed_on("(claim_status)") and handed_on("not (claim_status)")
    assert handed_on("claim_status", "Money")
    assert not handed_on("not claim_status", "Money") and not handed_on("-claim_status")


def test_a_relation_counts_only_where_the_result_is_reached():
    def sets(target):
        return {"type": "sets", "target": f"{MODULE}#{target}"}

    assert shown([{"name": "sets_other", "source_relation": sets("another_amount")}])
    assert not shown([{"name": "sets_credit", "source_relation": sets(CREDIT)}])
    for key in ("source_relation", "derived_relation", "indexed_by"):
        assert not shown(change={CREDIT: {key: "another_name"}})


def test_the_cases_state_results_of_this_file():
    assert not shown(module="us:statutes/7/9997")
    regulation = BOTH[0] | {"citation_path": "us/regulation/7/273/1/b"}
    assert shown(module="us:regulations/7-cfr/273/1/b", row=regulation)
    assert not shown(module="us:regulations/7/273/1/b", row=regulation)


@pytest.mark.parametrize("other", [None, False, "HOLDS", "no", ["not_holds"], 0])
@pytest.mark.parametrize("name", [ALIEN, CREDIT, CLAIMED])
def test_only_the_two_words_state_a_yes_or_no(name, other):
    # The case in which only the status differs.
    assert not shown(
        state=lambda n, rule, value: other if (n, rule) == (1, name) else value
    )


def with_amount(first, second):
    """The check when the rule that the entry doesn't list hands on an amount."""

    def state(n, rule, value):
        return value if rule != CLAIMED else second if n == 1 else first

    amount = {"dtype": "Money", "versions": [{"formula": "claim_status"}]}
    return shown(change={CLAIMED: amount}, state=state)


@pytest.mark.parametrize("other", [None, True, "50", 50.0, 51, float("nan"), [50]])
def test_an_unlisted_amount_is_a_number_written_alike(other):
    assert with_amount(50, 50) and with_amount(50.0, 50.0)
    assert not with_amount(50, other)
    if not isinstance(other, (int, float)) or other is True or other != other:
        assert not with_amount(other, other)


def test_a_list_of_one_is_no_plain_value(monkeypatch):
    # For a row that is bound to its facts, main takes the value out of the list.
    monkeypatch.setattr(
        sc,
        "_asserted_cases_with_bound_formula_inputs",
        lambda _rules, asserted: asserted,
    )
    assert shown()
    assert not shown(state=lambda _n, _rule, value: [value])


def test_the_same_amount_in_two_spellings_is_no_change():
    def with_result(second):
        def state(n, rule, value):
            return value if rule != CREDIT else second if n == 1 else 50

        return shown(change={CREDIT: {"dtype": "Money"}}, state=state)

    assert with_result(0) and not with_result(50.0)


def test_a_case_without_facts_spoils_nothing():
    other = {"name": "other", "period": year(2021), "output": {}}
    assert shown(more=[other, other | {"input": None}, {"name": "empty"}])


@pytest.mark.parametrize(
    "key",
    [
        f"{MODULE}.yaml#input.x",
        f"{MODULE.replace('/a', '/A')}#input.x",
        "x",
        "#input.x",
    ],
)
def test_a_fact_that_could_be_one_of_ours_may_not_change(key):
    def numbered(position):
        return lambda n: {position: n}

    assert shown(facts=numbered("us:statutes/7/9998#input.x"))
    assert not shown(facts=numbered(key))


def test_a_list_of_rows_may_not_change():
    count = iter(range(9))
    assert shown(given=lambda: next(count))
    assert not shown(given=lambda: [next(count)])
    assert not shown(apart=lambda: {"tables": {"Person": [next(count)]}})


def test_the_numbers_of_the_text_are_read_as_without_the_entry(monkeypatch):
    law = "(4) the sum of—\n(i) collectibles gain, and\n(ii) 28-percent rate gain, plus"
    cite, start = "us/statute/26/1/h/4", law.index("28-percent")
    before = rr.numeric(rr.lookup(cite, law))
    assert before == ((start, start + len("28-percent rate gain")),)
    for text in (law, "28-percent rate gain"):
        row = reviewed(text, {STATUS: []}, law, citation_path=cite)
        monkeypatch.setattr(rr, "load", lambda row=row: rr.parse(json.dumps(row)))
        rows = rr.lookup(cite, law)
        assert rr.numeric(rows) == before and len(rows) == 2
