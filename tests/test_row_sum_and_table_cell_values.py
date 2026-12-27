"""An amount that is one sum over rows or one table cell takes its asserted value.

The case evaluator can't read rows or tables (#3284). The rules and the manual's
sentences here are made up.
"""

import copy
import json
import os
from decimal import Decimal

import pytest
import yaml

from axiom_encode.harness.validator_pipeline import ValidatorPipeline
from axiom_encode.rules_engine_compat import run_rulespec_compile
from scripts.replay_us_failure_bundles import ReplayCase, replay_case

CITATION = "us/manual/fns/synthetic-handbook/page-9"
MODULE = "policies/fns/synthetic-handbook/page-9"
PREFIX = f"us:{MODULE}"
AMOUNT = "household_net_income"
SUM = "sum_where(member_of_household, person_income, person_is_elderly)"
CELL = "income_by_size[household_size]"

INCOME = "The household's net income is the income of its elderly members."
LIMIT = INCOME, "A household whose net income is more than $35 gets $175."
SHARE = (
    INCOME,
    (
        "The household's monthly allotment is $1000 reduced by 30 percent of the "
        "household's net income."
    ),
)
ROUNDED = (
    *SHARE,
    (
        "If 30 percent of the household's net income ends in cents, the Agency will "
        "round the allotment down to the nearest lower dollar."
    ),
)
DENIAL = (
    INCOME,
    (
        "For a household with three or more members which has no net income, except in "
        "an initial month, the Agency will deny the household's application."
    ),
)
MONTHLY = {"entity": "Household", "period": "Month"}
FORMULA = "complete-source-unit:tests/formula-branch-unwitnessed"
PAIR = "complete-source-unit:tests/exception-pair-missing"
BOUNDARY = "complete-source-unit:tests/boundary-unexercised"
ROUNDING = "complete-source-unit:tests/rounding-unwitnessed"


def typed(dtype):
    return {"dtype": dtype, **({"unit": "USD"} if dtype == "Money" else {})}


def rule(name, dtype, formula, sentences, *, kind="derived", **extra):
    atoms = [
        {
            "path": "versions[0].formula",
            "kind": "formula",
            "source": {"corpus_citation_path": CITATION, "excerpt": sentence},
        }
        for sentence in sentences
    ]
    return {
        "name": name,
        "kind": kind,
        **(MONTHLY if kind == "derived" else {}),
        **typed(dtype),
        "source": "synthetic",
        "metadata": {"proof": {"atoms": atoms}},
        "versions": [{"effective_from": "2026-01-01", "formula": formula}],
        **extra,
    }


def module(source, amount, constants, results, incomes, *, facts=()):
    """A file whose amount has the formula ``amount``, and one table for ``incomes``."""
    inputs = [
        {"name": "person_income", "entity": "Person", "period": "Month"}
        | typed("Money"),
        {"name": "person_is_elderly", "entity": "Person", "period": "Month"}
        | typed("Boolean"),
    ] + [{"name": name, **MONTHLY, **typed(dtype)} for name, dtype in facts]
    return {
        "format": "rulespec/v1",
        "module": {
            "summary": "Synthetic test.",
            "source_verification": {"corpus_citation_path": CITATION},
        },
        "inputs": inputs,
        "rules": [
            {
                "name": "member_of_household",
                "kind": "data_relation",
                "data_relation": {
                    "predicate": "member_of_household",
                    "arity": 2,
                    "arguments": ["Person", "Household"],
                },
            },
            {
                "name": "income_by_size",
                "kind": "parameter",
                **typed("Money"),
                "indexed_by": "household_size",
                "source": "synthetic",
                "versions": [
                    {
                        "effective_from": "2026-01-01",
                        "values": dict(enumerate(incomes, start=1)),
                    }
                ],
            },
            *(
                rule(name, dtype, str(value), source, kind="parameter")
                for name, dtype, value in constants
            ),
            rule(AMOUNT, "Money", amount, source[:1]),
            *(rule(name, dtype, text, source[1:]) for name, dtype, text in results),
        ],
    }


def income_inputs(amount, income, size):
    """The facts for an income: a household size for a table, rows for a sum."""
    row = f"{PREFIX}#input."
    if "income_by_size" in amount:
        return {f"{row}household_size": size}
    return {
        f"{PREFIX}#relation.member_of_household": [
            {f"{row}person_income": income, f"{row}person_is_elderly": True},
            {f"{row}person_income": 7, f"{row}person_is_elderly": False},
        ]
    }


def case(name, given, result):
    said = {True: "holds", False: "not_holds"}
    return {
        "name": name,
        "period": "2026-05",
        "input": {
            key if "#" in key else f"{PREFIX}#input.{key}": value
            for key, value in given.items()
        },
        "output": {
            f"{PREFIX}#{key}": said[value] if isinstance(value, bool) else value
            for key, value in result.items()
        },
    }


SIZE = (("household_size", "Integer"),)


def limit(amount, *, wrong=False):
    incomes = (0, 34, 35, 36, 100)
    sign = ">=" if wrong else ">"
    return (
        LIMIT,
        module(
            LIMIT,
            amount,
            [("income_limit", "Money", 35), ("standard_deduction", "Money", 175)],
            [
                (
                    "deduction",
                    "Money",
                    f"if {AMOUNT} {sign} income_limit: standard_deduction else: 0",
                )
            ],
            incomes,
            facts=SIZE,
        ),
        [
            case(
                f"income {income}",
                income_inputs(amount, income, size),
                {
                    AMOUNT: income,
                    "deduction": 175 if income > 35 or (wrong and income == 35) else 0,
                },
            )
            for size, income in enumerate(incomes, start=1)
        ],
    )


def allotment(amount, *, source=SHARE, wrong=False, facts=()):
    """1000 less 30 percent of the income, rounded down if the source says so."""
    incomes = (0, 100, 501, 903, 555)
    rounded = source == ROUNDED
    text = f"maximum - income_share * {AMOUNT}"
    if rounded and not wrong:
        text = f"floor({text})"
    if wrong and not rounded:
        text = f"maximum - {AMOUNT}"
    cases = []
    for size, income in enumerate(incomes, start=1):
        share = Decimal(1) if wrong and not rounded else Decimal("0.3")
        value = 1000 - share * income
        cases.append(
            case(
                f"income {income}",
                income_inputs(amount, income, size),
                {
                    AMOUNT: income,
                    "allotment": int(value) if rounded and not wrong else float(value),
                },
            )
        )
    return (
        source,
        module(
            source,
            amount,
            [("maximum", "Money", 1000), ("income_share", "Rate", 0.3)],
            [("allotment", "Money", text)],
            incomes,
            facts=(*SIZE, *facts),
        ),
        cases,
    )


def rounded(amount, *, wrong=False):
    return allotment(amount, source=ROUNDED, wrong=wrong)


def denial(amount, *, wrong=False):
    incomes = (0, 50, 100)
    initial = "" if wrong else "not "
    return (
        DENIAL,
        module(
            DENIAL,
            amount,
            [("smallest_size", "Integer", 3)],
            [
                (
                    "application_is_denied",
                    "Judgment",
                    f"{initial}initial_month and members >= smallest_size "
                    f"and {AMOUNT} <= 0",
                )
            ],
            incomes,
            facts=(*SIZE, ("members", "Integer"), ("initial_month", "Boolean")),
        ),
        [
            case(
                f"{members} members, income {income}, initial {first}",
                income_inputs(amount, income, size)
                | {"members": members, "initial_month": first},
                {
                    AMOUNT: income,
                    "application_is_denied": first == wrong
                    and members > 2
                    and not income,
                },
            )
            for members in (2, 3, 4)
            for size, income in enumerate(incomes, start=1)
            for first in (True, False)
        ],
    )


def issues(source, payload, cases):
    result = replay_case(
        ReplayCase(
            case_id="opaque-amounts",
            run_id="synthetic",
            citation=CITATION,
            module_path=f"{MODULE}.yaml",
            candidate=yaml.safe_dump(payload, sort_keys=False),
            tests=yaml.safe_dump(cases, sort_keys=False),
            source=" ".join(source),
            source_metadata=None,
            policy_prefix="us",
        )
    )
    assert result["error"] is None, result
    return result["issues"]


def findings(source, payload, cases):
    checks = {issue.check for issue in issues(source, payload, cases)}
    return sorted(
        check for check in checks if check.startswith("complete-source-unit:tests/")
    )


@pytest.mark.parametrize(
    ("build", "amount"),
    [
        (allotment, SUM),
        (denial, SUM),
        (allotment, CELL),
        (rounded, CELL),
        (denial, CELL),
        (allotment, f"  {CELL}\n"),
    ],
)
def test_the_right_rule_takes_the_asserted_amount(build, amount):
    assert findings(*build(amount)) == []


@pytest.mark.parametrize("amount", [SUM, CELL])
@pytest.mark.parametrize(
    ("build", "finding"),
    [
        (limit, BOUNDARY),  # ">=" for "more than"
        (allotment, FORMULA),  # no 30 percent
        (rounded, "complete-source-unit:tests/rounding-formula-absent"),
        (denial, PAIR),  # denied only in an initial month
    ],
)
def test_a_wrong_rule_stays_refused(build, finding, amount):
    assert findings(*build(amount, wrong=True)) == [finding]


def test_a_count_of_rows_takes_its_asserted_value():
    count = "count_where(member_of_household, person_is_elderly)"
    source, payload, cases = denial(count)
    amount = next(item for item in payload["rules"] if item["name"] == AMOUNT)
    amount["dtype"] = "Count"
    del amount["unit"]
    rows = f"{PREFIX}#relation.member_of_household"
    for item in cases:
        elderly = item["output"][f"{PREFIX}#{AMOUNT}"] // 50
        item["output"][f"{PREFIX}#{AMOUNT}"] = elderly
        item["input"][rows] = [
            {**item["input"][rows][0], f"{PREFIX}#input.person_is_elderly": known}
            for known in [True] * elderly + [False]
        ]
    assert findings(source, payload, cases) == []


def with_a_person_rule(built, *, asserted=(True, False), **changed):
    """The same file, with a rule of its own for who is elderly."""
    source, payload, cases = copy.deepcopy(built)
    fact, name = f"{PREFIX}#input.person_is_young", "person_is_elderly"
    next(i for i in payload["inputs"] if i["name"] == name)["name"] = "person_is_young"
    condition = rule(name, "Judgment", "not person_is_young", source[:1])
    payload["rules"].insert(
        1, condition | {"entity": "Person", "period": "Month"} | changed
    )
    for item in cases:
        for row in item["input"][f"{PREFIX}#relation.member_of_household"]:
            row[fact] = not row.pop(f"{PREFIX}#input.{name}")
    people = [
        case(f"a person {elderly}", {"person_is_young": not elderly}, {name: elderly})
        for elderly in asserted
    ]
    return source, payload, [*cases, *people]


def test_the_condition_may_be_a_rule_of_the_person():
    assert findings(*with_a_person_rule(allotment(SUM))) == []


def test_the_condition_of_a_count_may_be_a_rule_of_the_person():
    source, payload, cases = allotment(SUM)
    amount = next(item for item in payload["rules"] if item["name"] == AMOUNT)
    amount["dtype"] = "Count"
    del amount["unit"]
    amount["versions"][0]["formula"] = (
        "count_where(member_of_household, person_is_elderly)"
    )
    rows = f"{PREFIX}#relation.member_of_household"
    for elderly, item in enumerate(cases):
        member, other = item["input"][rows]
        item["input"][rows] = [dict(member) for _ in range(elderly)] + [other]
        item["output"][f"{PREFIX}#{AMOUNT}"] = elderly
        item["output"][f"{PREFIX}#allotment"] = float(1000 - Decimal("0.3") * elderly)
    assert findings(source, payload, cases) == []
    assert findings(*with_a_person_rule((source, payload, cases))) == []


CONDITION = f"{PREFIX}#person_is_elderly"


def two_persons(second="not_holds"):
    """One case that asserts the rule of the person for two rows of a table."""
    young = f"{PREFIX}#input.person_is_young"
    return {
        "name": "both persons",
        "period": "2026-05",
        "input": {},
        "tables": {"Person": [{young: False}, {young: True}]},
        "output": {CONDITION: ["holds", second]},
    }


def test_one_case_may_show_the_condition_for_two_persons():
    source, payload, cases = with_a_person_rule(allotment(SUM), asserted=())
    assert findings(source, payload, [*cases, two_persons()]) == []


@pytest.mark.parametrize("asserted", [(True, False), (True,)])
def test_an_undetermined_answer_shows_neither(asserted):
    source, payload, cases = with_a_person_rule(allotment(SUM), asserted=asserted)
    unknown = copy.deepcopy(cases[-1])
    unknown |= {"name": "nobody knows", "output": {CONDITION: "undetermined"}}
    expected = [] if len(asserted) == 2 else [FORMULA]
    assert findings(source, payload, [*cases, unknown]) == expected


@pytest.mark.parametrize("odd", ["maybe", "false", True])
def test_an_answer_that_the_runner_refuses_spoils_the_evidence(odd):
    source, payload, cases = with_a_person_rule(allotment(SUM))
    more = copy.deepcopy(cases[-1]) | {"name": "odd", "output": {CONDITION: odd}}
    assert findings(source, payload, [*cases, more]) == [FORMULA]
    cases[-1]["output"][CONDITION] = odd
    assert findings(source, payload, cases) == [FORMULA]


OTHER = "us:policies/fns/synthetic-handbook/page-8"


def test_the_answer_of_another_module_shows_nothing():
    source, payload, cases = with_a_person_rule(allotment(SUM))
    answer = cases[-1]["output"].pop(CONDITION)
    cases[-1]["output"][f"{OTHER}#person_is_elderly"] = answer
    assert findings(source, payload, cases) == [FORMULA]


def test_the_sum_of_another_module_is_no_value_of_this_one():
    source, payload, cases = with_a_person_rule(allotment(SUM))
    for item in cases[:-2]:
        item["output"][f"{OTHER}#{AMOUNT}"] = item["output"].pop(f"{PREFIX}#{AMOUNT}")
    assert findings(source, payload, cases) == [FORMULA]


def versions(count, formula):
    """Versions with this formula and with its opposite by turns, one a year."""
    return [
        {
            "effective_from": f"{2027 - number}-01-01",
            **({"effective_to": f"{2027 - number}-12-31"} if number > 1 else {}),
            "formula": formula if number % 2 else f"not {formula}",
        }
        for number in range(count, 0, -1)
    ]


@pytest.mark.parametrize("count", [1, 2, 9])
@pytest.mark.parametrize("hops", [0, 1, 2])
def test_a_condition_with_a_second_version_stays_refused(hops, count):
    """Its own second version, or that of a rule one or two steps further down."""
    chain = ["person_is_elderly", "is_of_age", "is_past_the_limit"][: hops + 1]
    formulas = {
        name: versions(count if read == "is_grown_up" else 1, read)
        for name, read in zip(chain, [*chain[1:], "is_grown_up"], strict=True)
    }
    source, payload, cases = with_a_person_rule(
        allotment(SUM), versions=formulas.pop(chain[0])
    )
    formulas["is_grown_up"] = versions(1, "not person_is_young")
    for name, dated in formulas.items():
        more = rule(name, "Judgment", "", source[:1], versions=dated)
        payload["rules"].insert(1, more | {"entity": "Person", "period": "Month"})
        for item in cases[-2:]:
            item["output"][f"{PREFIX}#{name}"] = item["output"][CONDITION]
    assert findings(source, payload, cases) == ([] if count == 1 else [FORMULA])


def with_an_age_limit(limits, *more):
    """A person's rule that reads the limit ``older_age``; persons of 20 and 70."""
    source, payload, cases = with_a_person_rule(
        allotment(SUM), versions=versions(1, "person_age >= older_age")
    )
    young, age = f"{PREFIX}#input.person_is_young", f"{PREFIX}#input.person_age"
    fact = next(i for i in payload["inputs"] if i["name"] == "person_is_young")
    fact |= {"name": "person_age", "dtype": "Integer"}
    for item in cases:
        rows = item["input"].get(f"{PREFIX}#relation.member_of_household")
        for row in rows or [item["input"]]:
            row[age] = 20 if row.pop(young) else 70
    payload["rules"][1:1] = [
        *(
            rule(name, "Integer", "", source[:1], kind="parameter", versions=dated)
            for name, dated in limits
        ),
        *more,
    ]
    return source, payload, cases


def ages(count):
    """Versions of an age limit, one a year."""
    return [
        version | {"formula": str(60 + number)}
        for number, version in enumerate(versions(count, ""))
    ]


@pytest.mark.parametrize("count", [1, 2])
@pytest.mark.parametrize("alias", [False, True])
def test_a_condition_that_reads_a_limit_with_a_second_version_stays_refused(
    alias, count
):
    limits = [("older_age", ages(count))]
    if alias:
        limits = [("older_age", versions(1, "cutoff")), ("cutoff", ages(count))]
    expected = [] if count == 1 else [FORMULA]
    assert findings(*with_an_age_limit(limits)) == expected


def test_a_limit_declared_twice_stays_refused():
    """The engine joins the two entries to one limit with two versions."""
    first, second = ages(2)
    limits = [("older_age", [first]), ("older_age", [second])]
    assert findings(*with_an_age_limit(limits)) == [FORMULA]


def test_a_limit_with_a_slash_in_its_name_stays_refused():
    """The engine reads the name whole, so its second version decides here."""
    source, payload, cases = with_an_age_limit([("limits/older_age", ages(2))])
    condition = next(r for r in payload["rules"] if r["name"] == "person_is_elderly")
    condition["versions"][0]["formula"] = "person_age >= limits/older_age"
    assert findings(source, payload, cases) == [FORMULA]


def test_a_limit_that_another_limit_sets_stays_refused():
    """The engine gives the limit both versions of the other one."""
    record = {
        "type": "sets",
        "target": f"{PREFIX}#older_age",
        "value": f"{PREFIX}#state_age",
        "basis": {"delegation": f"{PREFIX}#delegation"},
    }
    setting = {
        "name": "state_age_sets_older_age",
        "kind": "source_relation",
        "source": "synthetic",
        "source_relation": record,
    }
    limits = [("older_age", ages(1)), ("state_age", ages(2))]
    assert findings(*with_an_age_limit(limits, setting)) == [FORMULA]
    # Any other record leaves the limit as it is.
    record["type"] = "restates"
    assert findings(*with_an_age_limit(limits, setting)) == []


def relation(name, formula, rows, **more):
    """A relation of the file that keeps only some of the rows of another one."""
    return {
        "name": name,
        "kind": "derived_relation",
        "derived_relation": {"arity": 2, "source_relation": rows, **more},
        "versions": versions(1, formula),
    }


def with_a_rule_over_visits(read, *relations, count=1):
    """A person's rule that reads the person's visits, of 20 or 70 minutes."""
    source, payload, cases = with_a_person_rule(
        allotment(SUM), versions=versions(1, read)
    )
    fact = next(i for i in payload["inputs"] if i["name"] == "person_is_young")
    fact |= {"name": "minutes", "dtype": "Integer"}
    for item in cases:
        rows = item["input"].get(f"{PREFIX}#relation.member_of_household")
        for row in rows or [item["input"]]:
            minutes = 20 if row.pop(f"{PREFIX}#input.person_is_young") else 70
            row[f"{PREFIX}#relation.visit_of_person"] = [
                {f"{PREFIX}#input.minutes": minutes}
            ]
    limit = rule(
        "least_minutes",
        "Integer",
        "",
        source[:1],
        kind="parameter",
        versions=ages(count),
    )
    payload["rules"][1:1] = [limit, *relations]
    return source, payload, cases


LONG = "minutes >= least_minutes"
MEMBER = {"entity": "Person", "member_relation": "visits"}


@pytest.mark.parametrize(("count", "found"), [(1, []), (2, [FORMULA])])
@pytest.mark.parametrize("member", ["visits", "long_visits"])
def test_a_condition_may_read_a_relation_by_its_own_name(member, count, found):
    more = MEMBER | {"member_relation": member}
    visits = relation("long_visits", LONG, "visit_of_person", **more)
    built = with_a_rule_over_visits("len(long_visits) > 0", visits, count=count)
    assert findings(*built) == found


@pytest.mark.parametrize("count", [1, 2])
@pytest.mark.parametrize(
    ("read", "relations"),
    [
        ("visits", [relation("long_visits", LONG, "visit_of_person", **MEMBER)]),
        *(
            (
                "late_visits",
                [
                    relation("long_visits", LONG, "visit_of_person"),
                    relation("late_visits", "minutes > 0", rows),
                ],
            )
            for rows in ("long_visits", f"{PREFIX}#relation.long_visits")
        ),
        (
            "late_visits",
            [
                relation("long_visits", LONG, "visit_of_person", **MEMBER),
                relation("late_visits", "minutes > 0", "visits"),
            ],
        ),
        (
            "long_visits",
            [relation("long_visits", LONG, None, source_path=["visit_of_person"])],
        ),
    ],
)
def test_a_relation_read_in_another_way_stays_refused(read, relations, count):
    """Under its member's name, through another relation, or along a path."""
    built = with_a_rule_over_visits(f"len({read}) > 0", *relations, count=count)
    assert FORMULA in findings(*built)


@pytest.mark.parametrize("count", [1, 2])
def test_a_relation_through_the_short_field_name_stays_refused(count):
    """The engine reads ``source`` as ``source_relation``."""
    late = relation("late_visits", "minutes > 0", "long_visits")
    fields = late["derived_relation"]
    fields["source"] = fields.pop("source_relation")
    longer = relation("long_visits", LONG, "visit_of_person")
    built = with_a_rule_over_visits("len(late_visits) > 0", longer, late, count=count)
    assert FORMULA in findings(*built)


def test_a_member_with_a_slash_in_its_name_stays_refused():
    member = MEMBER | {"member_relation": "visits/long"}
    visits = relation("long_visits", LONG, "visit_of_person", **member)
    built = with_a_rule_over_visits("len(visits/long) > 0", visits, count=2)
    assert FORMULA in findings(*built)


@pytest.mark.parametrize("read", ["long_visits", "visits"])
def test_a_relation_declared_twice_stays_refused(read):
    """Also under a member's name that only the first entry has."""
    first = relation("long_visits", LONG, "visit_of_person", **MEMBER)
    second = relation("long_visits", "minutes > 65", "visit_of_person")
    built = with_a_rule_over_visits(f"len({read}) > 0", first, second)
    assert FORMULA in findings(*built)


def test_a_condition_with_its_formula_outside_its_versions_stays_refused():
    source, payload, cases = with_a_person_rule(allotment(SUM))
    condition = next(r for r in payload["rules"] if r["name"] == "person_is_elderly")
    condition["formula"] = condition.pop("versions")[0]["formula"]
    assert findings(source, payload, cases) == [FORMULA]


def test_a_name_in_a_comment_is_no_second_name():
    source, payload, cases = with_a_person_rule(allotment(SUM))
    payload["rules"][-1]["versions"][0]["formula"] += "  # income_share"
    assert findings(source, payload, cases) == []


def test_a_share_taken_off_twice_stays_refused():
    source, payload, cases = with_a_person_rule(allotment(SUM))
    share = f" - income_share * {AMOUNT}"
    payload["rules"][-1]["versions"][0]["formula"] = f"maximum{share}{share}"
    for item in cases[:-2]:
        income = item["output"][f"{PREFIX}#{AMOUNT}"]
        item["output"][f"{PREFIX}#allotment"] = float(1000 - Decimal("0.6") * income)
    assert findings(source, payload, cases) == [FORMULA]


def test_a_function_that_stands_twice_counts_as_a_name():
    source, payload, cases = allotment(SUM)
    payload["rules"][-1]["versions"][0]["formula"] = (
        f"max(0, maximum - max(0, income_share * {AMOUNT}))"
    )
    assert findings(source, payload, cases) == []
    assert findings(*with_a_person_rule((source, payload, cases))) == [FORMULA]


@pytest.mark.parametrize("asserted", [(True, False), (True,)])
def test_the_year_of_the_shown_clause_is_no_open_number(asserted):
    """The year in the heading stays open. The first open year is the one reported."""
    clause = "The credit is total foreign taxes paid for 2026 divided by 2."
    heading = "Use this form to calculate the foreign tax credit for 2026."
    credit = ("credit", "Money", f"{AMOUNT} / divisor")
    payload = module((INCOME, clause), SUM, [("divisor", "Integer", 2)], [credit], (1,))
    credit = payload["rules"][-1]
    credit["versions"][0]["effective_to"] = "2026-12-31"
    credit["metadata"]["proof"]["atoms"] += [
        {
            "path": f"versions[0].{field}",
            "kind": "definition",
            "source": {"corpus_citation_path": CITATION, "excerpt": heading},
        }
        for field in ("effective_from", "effective_to")
    ]
    cases = [
        case(
            f"income {income}",
            income_inputs(SUM, income, 1),
            {AMOUNT: income, "credit": income / 2},
        )
        for income in (0, 100, 502)
    ]
    source = INCOME, f"{clause}\n{heading}"
    built = with_a_person_rule((source, payload, cases), asserted=asserted)
    shown = len(asserted) == 2
    text = " ".join(source)
    year = text.rindex("2026") if shown else text.index("2026")
    *unwitnessed, number = sorted(issues(*built), key=lambda issue: issue.check)[::-1]
    assert [issue.check for issue in unwitnessed] == ([] if shown else [FORMULA])
    assert number.check == "complete-source-unit:numeric-recall/value-unnamed"
    assert f"First source location of 2026: character (code point) offsets {year}:" in (
        str(number)
    )


def test_a_condition_that_is_also_added_up_stays_refused():
    source, payload, cases = with_a_person_rule(allotment(SUM))
    amount = next(item for item in payload["rules"] if item["name"] == AMOUNT)
    amount["versions"][0]["formula"] = (
        "sum_where(member_of_household, person_is_elderly, person_is_elderly)"
    )
    assert findings(source, payload, cases) == [FORMULA]


@pytest.mark.parametrize("asserted", [(True,), (False,), (True, True)])
def test_a_condition_shown_one_way_stays_refused(asserted):
    built = with_a_person_rule(allotment(SUM), asserted=asserted)
    assert findings(*built) == [FORMULA]


def test_a_condition_that_no_case_asserts_stays_refused():
    assert FORMULA in findings(*with_a_person_rule(allotment(SUM), asserted=()))


@pytest.mark.parametrize("changed", [{"entity": "Household"}, {"dtype": "Boolean"}])
def test_a_condition_that_is_no_judgment_of_a_person_stays_refused(changed):
    built = with_a_person_rule(allotment(SUM), **changed)
    assert FORMULA in findings(*built)


def test_a_wrong_rule_stays_refused_beside_a_rule_of_the_person():
    assert findings(*with_a_person_rule(allotment(SUM, wrong=True))) == [FORMULA]


def test_the_amount_added_up_still_needs_a_value_of_its_own():
    source, payload, cases = with_a_person_rule(allotment(SUM))
    names = [item["name"] for item in payload["rules"]]
    counted = rule("person_counted_income", "Money", "person_income", source[:1])
    payload["rules"].insert(1, counted | {"entity": "Person", "period": "Month"})
    amount = payload["rules"][names.index(AMOUNT) + 1]["versions"][0]
    amount["formula"] = SUM.replace("person_income", "person_counted_income")
    person = case(
        "a person's income", {"person_income": 5}, {"person_counted_income": 5}
    )
    assert findings(source, payload, [*cases, person]) == [FORMULA]


@pytest.mark.parametrize(
    "amount",
    [
        f"{SUM} + other_income",
        f"max({SUM}, 0)",
        f"{SUM} * 1",
        f"if other_income == 0: {SUM} else: other_income",
        f"{SUM} + {CELL}",
        f"{CELL} + other_income",
        "income_by_size[household_size + other_size]",
        "sum_where(member_of_household, person_income, not person_is_elderly)",
    ],
)
def test_a_sum_or_cell_with_anything_else_stays_refused(amount):
    facts = (("other_income", "Money"), ("other_size", "Integer"))
    source, payload, cases = allotment(amount, facts=facts)
    for size, item in enumerate(cases, start=1):
        item["input"].update(
            income_inputs(SUM, item["output"][f"{PREFIX}#{AMOUNT}"], size)
            | income_inputs(CELL, 0, size)
            | {f"{PREFIX}#input.{name}": 0 for name, _dtype in facts}
        )
    assert findings(source, payload, cases) == [FORMULA]


@pytest.mark.parametrize("amount", [SUM, CELL])
def test_a_field_that_changes_the_value_stays_refused(amount):
    source, payload, cases = allotment(amount)
    changed = next(item for item in payload["rules"] if item["name"] == AMOUNT)
    changed["rounding"] = "floor"
    assert FORMULA in findings(source, payload, cases)


@pytest.mark.parametrize("amount", [SUM, CELL])
def test_a_case_without_the_assertion_stays_refused(amount):
    source, payload, cases = allotment(amount)
    asserted = copy.deepcopy(cases[0])
    del asserted["output"][f"{PREFIX}#allotment"]
    asserted["name"] = "the amount alone"
    for item in cases:
        del item["output"][f"{PREFIX}#{AMOUNT}"]
    assert findings(source, payload, [*cases, asserted]) == [FORMULA]


@pytest.mark.parametrize("known", [True, False])
def test_the_key_of_a_cell_needs_a_value_of_its_own(known):
    source, payload, cases = allotment("income_by_size[counted_size]")
    payload["rules"].insert(
        -1, rule("counted_size", "Integer", "household_size", source[:1])
    )
    sized = copy.deepcopy(cases[0])
    for size, item in enumerate(cases, start=1):
        if known:
            item["output"][f"{PREFIX}#counted_size"] = size
    sized["name"] = "the size alone"
    sized["output"] = {f"{PREFIX}#counted_size": 1}
    assert findings(source, payload, [*cases, sized]) == ([] if known else [FORMULA])


def engine_run(tmp_path, real_engine, payload):
    """Compile the file and return what the engine says of a list of cases."""
    root = tmp_path / "rulespec-us"
    path = root / "us" / f"{MODULE}.yaml"
    path.parent.mkdir(parents=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False))
    artifact = tmp_path / "compiled.json"
    built = run_rulespec_compile(
        binary=real_engine.binary,
        program=path,
        rulespec_roots=[root],
        output=artifact,
        cwd=real_engine.root,
        env={"PATH": os.environ.get("PATH", "")},
    )
    assert built.returncode == 0, built.stderr or built.stdout
    pipeline = ValidatorPipeline(
        policy_repo_path=root / "us",
        axiom_rules_path=real_engine.root,
        local_corpus_release=None,
        enable_oracles=False,
        enforce_repository_layout=False,
    )

    def run(tests):
        return pipeline._run_rulespec_test_cases(
            rules_file=path,
            compiled_path=artifact,
            compiled_payload=json.loads(artifact.read_text()),
            cases=yaml.safe_load(yaml.safe_dump(tests)),
        )

    return run


@pytest.mark.parametrize("amount", [SUM, CELL])
def test_the_engine_refuses_a_wrong_asserted_amount(tmp_path, real_engine, amount):
    """The one thing that the asserted value rests on: the engine works it out."""
    source, payload, cases = allotment(amount)
    wrong = copy.deepcopy(cases)
    for item in wrong:
        item["output"][f"{PREFIX}#{AMOUNT}"] += 10
    # The source check alone can't tell.
    assert findings(source, payload, wrong) == []

    run = engine_run(tmp_path, real_engine, payload)
    assert run(cases) == []
    failures = run(wrong)
    assert len(failures) == len(wrong)
    assert all(f"#{AMOUNT}`" in str(failure) for failure in failures)


def test_the_engine_refuses_a_wrong_answer_about_a_person(tmp_path, real_engine):
    source, payload, cases = with_a_person_rule(allotment(SUM), asserted=(True, True))
    wrong = copy.deepcopy(cases)
    wrong[-1]["output"][CONDITION] = "not_holds"
    # The source check alone can't tell.
    assert findings(source, payload, wrong) == []

    run = engine_run(tmp_path, real_engine, payload)
    assert run(cases) == []
    (failure,) = run(wrong)
    assert f"{CONDITION}`" in str(failure)


def test_the_engine_reads_the_answers_of_two_persons(tmp_path, real_engine):
    _source, payload, cases = with_a_person_rule(allotment(SUM), asserted=())
    run = engine_run(tmp_path, real_engine, payload)
    assert run([*cases, two_persons()]) == []
    (failure,) = run([*cases, two_persons("holds")])
    assert f"{CONDITION}`" in str(failure) and "row #2" in str(failure)
