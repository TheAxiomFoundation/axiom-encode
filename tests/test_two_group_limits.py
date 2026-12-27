"""The question about two printed limits that a yes/no decides between.

The rules here are made up, and so are the sentences, except the one of page 447 of
South Carolina's SNAP manual (edition of October 2026).
"""

import copy
import re

import pytest
import yaml

from axiom_encode.checks import get_check
from axiom_encode.harness import two_group_limits
from axiom_encode.harness.validator_pipeline import (
    extract_typed_numeric_inventory_occurrences_from_text as extract_numbers,
)
from scripts.replay_us_failure_bundles import ReplayCase, replay_case

CITATION = "us/manual/fns/synthetic-handbook/page-9"
MODULE = "policies/fns/synthetic-handbook/page-9"
PREFIX = f"us:{MODULE}"
QUESTION = "complete-source-unit:tests/limit-for-each-group"
MONTHLY = {"entity": "Household", "period": "Month"}
TOTAL = "The resources of a household are the resources of its members."
SOURCE = (
    "The resources of a household will not exceed $3,000, except that, for a household "
    "with a member age 60 or older, the resources will not exceed $4,750."
)
PAGE_447 = (
    "The maximum allowable financial resources, including both liquid and non-liquid "
    "assets, of all members of the household will not exceed $3000 for the household, "
    "except that, for households including one or more disabled members or members age "
    "60 or older, such resources will not exceed $4750."
)
R = "household_resources"
WITHIN = f"if has_older: {R} <= higher_limit else: {R} <= lower_limit"
TOTAL_OF_MEMBERS = "sum_where(member_of_household, person_resources, true)"
TURNED = f"if has_older: {R} <= lower_limit else: {R} <= higher_limit"
ASKED = (
    "Does each group have the limit that its sentence gives it, and is a group missing?"
)
LEFT_OUT = (
    "Is this the group that the source leaves out of the limit, and is a group missing?"
)


def rule(name, formula, dtype="Judgment", *, kind="derived", source=SOURCE, **fields):
    return {
        "name": name,
        "kind": kind,
        **(MONTHLY if kind == "derived" else {}),
        "dtype": dtype,
        **({"unit": "USD"} if dtype == "Money" else {}),
        "source": "synthetic",
        "metadata": {
            "proof": {
                "atoms": [
                    {
                        "path": "versions[0].formula",
                        "kind": "formula",
                        "source": {
                            "corpus_citation_path": CITATION,
                            "excerpt": source,
                        },
                    }
                ]
            }
        },
        "versions": [{"effective_from": "2026-01-01", "formula": str(formula)}],
        **fields,
    }


def module(*rules, facts=("has_older",), total=False, limits=(3000, 4750), imports=()):
    """A module whose resources are a plain fact, or a sum over the members."""

    amounts = (
        [
            {
                "name": "member_of_household",
                "kind": "data_relation",
                "data_relation": {
                    "predicate": "member_of_household",
                    "arity": 2,
                    "arguments": ["Person", "Household"],
                },
            },
            rule(
                R,
                "sum_where(member_of_household, person_resources, true)",
                "Money",
                source=TOTAL,
            ),
        ]
        if total
        else [rule(R, "given_resources", "Money", source=TOTAL)]
    )
    given = (
        {"name": "person_resources", "entity": "Person", "period": "Month"}
        if total
        else {"name": "given_resources", **MONTHLY}
    )
    return {
        "format": "rulespec/v1",
        "module": {
            "summary": "Synthetic test.",
            "source_verification": {"corpus_citation_path": CITATION},
        },
        **({"imports": list(imports)} if imports else {}),
        "inputs": [
            {**given, "dtype": "Money", "unit": "USD"},
            *({"name": name, **MONTHLY, "dtype": "Boolean"} for name in facts),
        ],
        "rules": [
            *amounts,
            rule("lower_limit", limits[0], "Money", kind="parameter"),
            rule("higher_limit", limits[1], "Money", kind="parameter"),
            *rules,
        ],
    }


def case(name, resources, facts, output, *, total=False):
    given = (
        {
            f"{PREFIX}#relation.member_of_household": [
                {f"{PREFIX}#input.person_resources": resources}
            ]
        }
        if total
        else {f"{PREFIX}#input.given_resources": resources}
    )
    return {
        "name": name,
        "period": {
            "period_kind": "month",
            "start": "2027-01-01",
            "end": "2027-01-31",
        },
        "input": given | {f"{PREFIX}#input.{key}": v for key, v in facts.items()},
        "output": {
            f"{PREFIX}#{key}": {True: "holds", False: "not_holds"}.get(value, value)
            if isinstance(value, bool)
            else value
            for key, value in {R: resources, **output}.items()
        },
    }


def pair_of_cases(*names, fact="has_older"):
    """One case with a yes and one with a no, which assert the named rules."""

    return [
        case(
            f"{'with' if truth else 'without'} a yes",
            3001,
            {fact: truth},
            dict.fromkeys(names, truth),
        )
        for truth in (True, False)
    ]


def ask(payload, cases, source=SOURCE):
    return [
        text.removeprefix("[complete-source-unit:tests] A question for the reviewer: ")
        for _condition, text in two_group_limits.limit_questions(
            payload, cases, source, extract_numbers
        )
    ]


def findings(source, payload, cases):
    result = replay_case(
        ReplayCase(
            case_id="two-group-limits",
            run_id="synthetic",
            citation=CITATION,
            module_path=f"{MODULE}.yaml",
            candidate=yaml.safe_dump(payload, sort_keys=False),
            tests=yaml.safe_dump(cases, sort_keys=False),
            source=f"{TOTAL} {source}",
            source_metadata=None,
            policy_prefix="us",
        )
    )
    assert result["error"] is None, result
    return result["issues"], result["advisory"]


def test_the_question_holds_both_amounts_their_sentence_and_the_cases():
    assert ask(module(rule("meets_test", WITHIN)), pair_of_cases("meets_test")) == [
        "`meets_test` reads 4,750 with a yes of `has_older`, and 3,000 with a no. The "
        f"source prints this in `{SOURCE}`. Cases: yes with 4,750: `with a yes`; no "
        f"with 3,000: `without a yes`. {ASKED}"
    ]


def test_an_exchanged_rule_gets_the_same_question_with_its_own_amounts():
    (asked,) = ask(module(rule("meets_test", TURNED)), pair_of_cases("meets_test"))
    assert asked.startswith(
        "`meets_test` reads 3,000 with a yes of `has_older`, and 4,750 with a no."
    )
    assert (
        "Cases: yes with 3,000: `with a yes`; no with 4,750: `without a yes`" in asked
    )
    assert asked.endswith(ASKED)


OLDER = "a yes of `has_older`"
FORMS = {
    "limit rule": (
        [
            rule("limit", "if has_older: higher_limit else: lower_limit", "Money"),
            rule("meets_test", f"{R} <= limit"),
        ],
        f"`limit` reads 4,750 with {OLDER}, and 3,000 with a no",
    ),
    "limit inside the comparison": (
        [rule("meets_test", f"{R} <= (if has_older: 4750 else: 3000)")],
        f"`meets_test` reads 4,750 with {OLDER}, and 3,000 with a no",
    ),
    "one rule for each group": (
        [
            rule("exceeds_lower", f"not has_older and {R} > lower_limit"),
            rule("exceeds_higher", f"has_older and {R} > higher_limit"),
        ],
        f"`exceeds_higher`, `exceeds_lower` reads 4,750 with {OLDER}, and 3,000 with "
        "a no",
    ),
    "one limit for everybody": (
        [rule("meets_test", f"{R} <= lower_limit or (has_older and {R} <= 4750)")],
        f"`meets_test` reads 3,000 and 4,750 with {OLDER}, and 3,000 with a no",
    ),
    "a table": (
        [
            rule(
                "limits",
                0,
                "Money",
                kind="parameter",
                versions=[
                    {"effective_from": "2026-01-01", "values": {1: 3000, 2: 4750}}
                ],
            ),
            rule("group", "if has_older: 2 else: 1", "Integer"),
            rule("meets_test", f"{R} <= limits[group]"),
        ],
        f"`meets_test` reads 4,750 with {OLDER}, and 3,000 with a no",
    ),
    "a rule on the fact": (
        [
            rule("raises_limit", "not has_older"),
            rule("meets_test", f"if raises_limit: {R} <= 3000 else: {R} <= 4750"),
        ],
        f"`meets_test` reads 4,750 with {OLDER}, and 3,000 with a no",
    ),
    "a rule that says yes or no by choice": (
        [
            rule("raises_limit", "if has_older: true else: false"),
            rule("meets_test", f"if raises_limit: {R} <= 4750 else: {R} <= 3000"),
        ],
        f"`meets_test` reads 4,750 with {OLDER}, and 3,000 with a no",
    ),
    "a raise": (
        [rule("meets_test", f"{R} <= 3000 + (if has_older: 4750 else: 0)")],
        f"`meets_test` reads 3,000 and 4,750 with {OLDER}, and 3,000 with a no",
    ),
    "a third choice": (
        [
            rule(
                "limit",
                f"if has_older:\n  4750\nelif {R} > 4750:\n  3000\nelse:\n  3000",
                "Money",
            ),
            rule("meets_test", f"{R} <= limit"),
        ],
        f"`limit` reads 4,750 with {OLDER}, and 3,000 with a no",
    ),
    "a third choice in a yes/no rule": (
        [
            rule(
                "meets_test",
                f"if has_older: {R} <= 4750\nelif {R} > 3000: false\nelse: true",
            )
        ],
        f"`meets_test` reads 4,750 with {OLDER}, and 3,000 with a no",
    ),
    "a calculation": (
        [rule("aid", "if has_older: 4750 * size else: 3000 * size", "Money")],
        f"`aid` reads 4,750 with {OLDER}, and 3,000 with a no",
    ),
    "a remark in the formula": (
        [rule("limit", 'if has_older """ not 3000 """: 4750 else: 3000', "Money")],
        f"`limit` reads 4,750 with {OLDER}, and 3,000 with a no",
    ),
}


@pytest.mark.parametrize("form", FORMS)
def test_every_way_to_write_two_limits_is_asked_about_once(form):
    rules, told = FORMS[form]
    asserted = [
        item["name"] for item in rules if item["name"] not in ("raises_limit", "group")
    ]
    (asked,) = ask(module(*rules), pair_of_cases(*asserted))
    assert asked.startswith(told + ". ")
    assert re.search(r"yes with [^:]*4,750: `with a yes`; no with 3,000: ", asked)


def test_two_facts_that_stand_joined_are_one_condition():
    limit = "if has_older or has_disabled: higher_limit else: lower_limit"
    payload = module(
        rule("limit", limit, "Money"),
        rule("meets_test", f"{R} <= limit"),
        facts=("has_older", "has_disabled"),
        total=True,
    )
    cases = [
        case(
            f"{older} {disabled}",
            0,
            facts,
            {"limit": 4750 if any(facts.values()) else 3000},
        )
        for older in (True, False)
        for disabled in (True, False)
        for facts in ({"has_older": older, "has_disabled": disabled},)
    ]
    (asked,) = ask(payload, cases)
    assert "with a yes of `has_older or has_disabled`, and 3,000 with a no" in asked
    assert (
        "yes with 4,750: `True True`, `True False`, `False True`; no with 3,000: "
        "`False False`" in asked
    )


@pytest.mark.parametrize(
    ("formula", "condition"),
    [
        (
            "if has_older or not lives_alone: 4750 else: 3000",
            "has_older or not lives_alone",
        ),
        ("if lives_alone: 4750 else: if has_older: 4750 else: 3000", "has_older"),
        ("if lives_alone and age > 6 or has_older: 4750 else: 3000", "has_older"),
    ],
)
def test_a_group_may_have_two_parts(formula, condition):
    payload = module(
        rule("limit", formula, "Money"), facts=("has_older", "lives_alone")
    )
    (asked,) = ask(payload, pair_of_cases("limit"))
    assert f"`limit` reads 4,750 with a yes of `{condition}`, and " in asked


def test_a_table_beside_the_choice_is_read_whole():
    table = {"effective_from": "2026-01-01", "values": {1: 1000, 2: 2000, 3: 3000}}
    payload = module(
        rule("limits", 0, "Money", kind="parameter", versions=[table]),
        rule("limit", "if has_older: higher_limit else: limits[size]", "Money"),
        rule(
            "other_limit",
            "if has_older: 9000 else:\n  match size:\n    1 => 1000\n    2 => 2000",
            "Money",
        ),
    )
    source = "$1,000, $2,000 or $3,000 by size; $4,750 or $9,000 with an older member."
    asked = ask(payload, pair_of_cases("limit"), source)
    assert [text.split(" with a yes")[0] for text in asked] == [
        "`limit` reads 4,750",
        "`limit` reads 4,750",
        "`limit` reads 4,750",
        "`other_limit` reads 9,000",
        "`other_limit` reads 9,000",
    ]


def test_an_imported_condition_is_asked_about():
    payload = module(
        rule("meets_test", WITHIN),
        facts=(),
        imports=["us:policies/fns/synthetic-handbook/page-8#has_older"],
    )
    (asked,) = ask(payload, pair_of_cases("meets_test", fact="member_is_old"))
    assert "Cases: no case shows it for a yes; no case shows it for a no." in asked


def test_a_case_that_does_not_assert_the_rule_shows_nothing():
    cases = pair_of_cases("meets_test")
    del cases[0]["output"][f"{PREFIX}#meets_test"]
    (asked,) = ask(module(rule("meets_test", WITHIN)), cases)
    assert "Cases: no with 3,000: `without a yes`; no case shows it for a yes." in asked


def test_every_sentence_that_prints_an_amount_is_shown():
    source = (
        "A `burial fund` of up to $3,000 is left out for each member. Loans don't count. "
        f"{SOURCE}"
    )
    (asked,) = ask(
        module(rule("meets_test", WITHIN)), pair_of_cases("meets_test"), source
    )
    assert (
        "in `A 'burial fund' of up to $3,000 is left out for each member.`; "
        f"`{SOURCE}`. Cases" in asked
    )
    assert "Loans" not in asked


def test_a_very_long_sentence_is_shown_around_each_amount():
    source = f"Up to $3,000 {'and so on ' * 200}up to $4,750 with an older member."
    (asked,) = ask(
        module(rule("meets_test", WITHIN)), pair_of_cases("meets_test"), source
    )
    shown = re.findall("`([^`]*and so on[^`]*)`", asked)
    assert ["$3,000" in text for text in shown] == [True, False]
    assert ["$4,750" in text for text in shown] == [False, True]
    assert max(map(len, shown)) <= 800


@pytest.mark.parametrize(
    ("source", "limits"),
    [
        (
            "No more than 130 percent, but 165 percent with an older member.",
            (1.3, 1.65),
        ),
        ("No more than 3,000 dollars, but 4,750 dollars with a child.", (3000, 4750)),
        ("No more than £3,000, but £4,750.50 with a child.", (3000, 4750.5)),
    ],
)
def test_money_and_percentages_are_read(source, limits):
    payload = module(rule("meets_test", WITHIN), limits=limits)
    assert len(ask(payload, pair_of_cases("meets_test"), source)) == 1


@pytest.mark.parametrize(
    ("source", "rules"),
    [
        ("No more than $3,000, whoever lives there.", [rule("meets_test", WITHIN)]),
        ("Within 3000 days, or within 4750 days.", [rule("meets_test", WITHIN)]),
        (SOURCE, [rule("meets_test", f"{R} <= higher_limit and {R} > lower_limit")]),
        (SOURCE, [rule("meets_test", f"has_older or {R} <= lower_limit")]),
        (SOURCE, [rule("meets_test", f"if age >= 60: {R} <= 4750 else: {R} <= 3000")]),
        (
            "Only $1, but $3,000 for some.",
            [rule("fee", "if has_older: 1 else: 3000", "Money")],
        ),
        (
            SOURCE,
            [rule("aid", "4750 * size + (if has_older: 3000 * size else: 0)", "Money")],
        ),
        (
            SOURCE,
            [
                rule("aid", "if has_older: 3000 * size else: size", "Money"),
                rule("fee", "if has_older: size else: 4750 * size", "Money"),
            ],
        ),
        (
            SOURCE,
            [
                rule(
                    "aid",
                    f"if has_older: {TOTAL_OF_MEMBERS} - 3000 else: size",
                    "Money",
                ),
            ],
        ),
        (
            SOURCE,
            [
                rule(
                    "meets_test",
                    "",
                    versions=[
                        {
                            "effective_from": "2020-01-01",
                            "effective_to": "2025-12-31",
                            "formula": WITHIN,
                        }
                    ],
                )
            ],
        ),
    ],
    ids=[
        "one-printed",
        "days",
        "no-condition",
        "left-out-without-a-sum",
        "comparison",
        "one-dollar",
        "added-to-a-calculation",
        "two-calculations",
        "taken-from-a-sum",
        "no-longer-in-force",
    ],
)
def test_nothing_is_asked_without_a_choice_between_printed_amounts(source, rules):
    assert ask(module(*rules), pair_of_cases("meets_test"), source) == []


def test_nothing_is_asked_without_cases():
    assert ask(module(rule("meets_test", WITHIN)), []) == []


@pytest.mark.parametrize(
    ("formula", "told"),
    [
        (f"has_older or {R} <= 3000", "no limit with a yes of `has_older`, and 3,000"),
        (f"has_older and {R} > 3000", "3,000 with a yes of `has_older`, and no limit"),
    ],
)
def test_a_group_without_the_limit_of_a_sum_is_asked_about(formula, told):
    (asked,) = ask(
        module(rule("meets_test", formula), total=True), pair_of_cases("meets_test")
    )
    assert asked.startswith(f"`meets_test` reads {told} with a no.")
    assert asked.endswith(LEFT_OUT)


def test_a_group_left_out_of_another_limit_is_asked_about_too():
    payload = module(
        rule("fee", "if has_older: higher_limit else: lower_limit", "Money"),
        rule("meets_other_test", f"has_older or {R} <= 9000"),
        total=True,
    )
    source = f"{SOURCE} Without an older member, no more than $9,000 may be saved."
    limits, left_out = ask(payload, pair_of_cases("fee"), source)
    assert limits.startswith("`fee` reads 4,750 with a yes")
    assert left_out.startswith("`meets_other_test` reads no limit with a yes")


def test_page_447_asks_about_the_limits_and_about_the_status():
    payload = module(
        rule("exceeds_maximum", f"if has_older: {R} > 4750 else: {R} > 3000"),
        rule("standards_met", "keeps_status or not exceeds_maximum"),
        facts=("has_older", "keeps_status"),
        total=True,
    )
    source = f"No limit binds a household that keeps its status. {PAGE_447}"
    limits, status = ask(payload, pair_of_cases("exceeds_maximum"), source)
    assert limits.startswith(
        "`exceeds_maximum` reads 4,750 with a yes of `has_older`, and 3,000 with a no."
    )
    assert status.startswith(
        "`standards_met` reads no limit with a yes of `keeps_status`, and 3,000 and "
        "4,750 with a no."
    )
    # The case with a yes asserts the other rule too; its amounts still count.
    assert "Cases: no case shows it for a yes; no case shows it for a no." in status
    cases = pair_of_cases("exceeds_maximum", "standards_met", fact="keeps_status")
    _limits, status = ask(payload, cases, source)
    assert (
        "Cases: yes with no limit: `with a yes`; no with 3,000 and 4,750: `without a "
        "yes`." in status
    )


def test_more_than_five_questions_become_one():
    names = [f"fact_{number}" for number in range(6)]
    source = " ".join(f"${10 + n} or ${20 + n} for group {n}." for n in range(6))
    rules = [
        rule(f"amount_{n}", f"if {name}: {10 + n} else: {20 + n}", "Money")
        for n, name in enumerate(names)
    ]
    assert len(ask(module(*rules[:5], facts=names), pair_of_cases(), source)) == 5
    more = rule("more", "if fact_0: 10 else: if other: 20 else: 21", "Money")
    left_out = rule("meets_test", f"fact_1 or {R} <= 15")
    payload = module(*rules[:5], more, left_out, facts=names)
    (asked,) = ask(payload, pair_of_cases(), source)
    assert "meets_test" not in asked
    assert "decide between printed amounts in 7 places" in asked
    assert "`more` reads 10 with a yes of `fact_0`, and 20 and 21 with a no" in asked
    (asked,) = ask(module(*rules, facts=names), pair_of_cases(), source)
    assert "decide between printed amounts in 6 places" in asked
    assert "`amount_5` reads 15 with a yes of `fact_5`, and 25 with a no" in asked
    assert asked.endswith(ASKED)


def test_the_amounts_are_those_of_the_last_day_of_the_cases():
    formula = f"{R} <= (if has_older: {{}} else: {{}})"
    versions = [
        {"effective_from": "2020-01-01", "formula": formula.format(3000, 4750)},
        {"effective_from": "2026-01-01", "formula": formula.format(4750, 3000)},
        {"effective_from": "2028-01-01", "formula": formula.format(3000, 4750)},
    ]
    payload = module(rule("meets_test", "", versions=versions))
    cases = pair_of_cases("meets_test")
    cases.append(cases[0] | {"name": "earlier", "period": "2025-06"})
    (asked,) = ask(payload, cases)
    assert "reads 4,750 with a yes" in asked
    assert "; yes with 3,000: `earlier`." in asked


def test_long_lists_are_cut():
    cases = pair_of_cases("meets_test")
    cases += [cases[0] | {"name": f"case {number}"} for number in range(5)]
    (asked,) = ask(module(rule("meets_test", WITHIN)), cases)
    assert (
        "yes with 4,750: `with a yes`, `case 0`, `case 1`, `case 2` and 2 more; no "
        in asked
    )


@pytest.mark.parametrize(
    "change",
    [
        lambda payload, cases: payload.update(rules="text"),
        lambda payload, cases: payload.update(inputs={"has_older": 1}, imports=3),
        lambda payload, cases: payload["rules"].extend(["text", None, {}]),
        lambda payload, cases: payload["rules"][-1].update(versions="text"),
        lambda payload, cases: payload["rules"][-1].update(versions=[None, "text"]),
        lambda payload, cases: payload["rules"][-1]["versions"][0].update(formula=[1]),
        lambda payload, cases: payload["rules"][-1]["versions"][0].update(
            formula="if has_older: ( else: 3000"
        ),
        lambda payload, cases: payload["rules"][1]["versions"][0].update(
            formula="sNaN"
        ),
        lambda payload, cases: payload["rules"][1]["versions"][0].update(
            values={"a": 1, 2: None}
        ),
        lambda payload, cases: payload["rules"].append(
            rule("lower_limit", "meets_test and lower_limit")
        ),
        lambda payload, cases: cases.extend(["text", None, {}, {"input": 1}]),
        lambda payload, cases: cases[0].update(input=["text"], output="text"),
        lambda payload, cases: cases[0]["input"].update({7: float("nan"), "8": True}),
        lambda payload, cases: cases[0].update(period=[1]),
    ],
)
def test_a_malformed_file_stops_nothing(change):
    payload = module(rule("meets_test", WITHIN))
    cases = pair_of_cases("meets_test")
    payload, cases = copy.deepcopy((payload, cases))
    change(payload, cases)
    assert isinstance(ask(payload, cases), list)


@pytest.mark.parametrize("total", [True, False])
@pytest.mark.parametrize("formula", [WITHIN, TURNED])
def test_the_question_changes_no_other_finding(formula, total, monkeypatch):
    payload = module(rule("meets_test", formula), total=total)
    higher = formula == WITHIN
    cases = [
        case(
            f"{resources} {older}",
            resources,
            {"has_older": older},
            {"meets_test": resources <= (4750 if older is higher else 3000)},
            total=total,
        )
        for resources in (2999, 3000, 3001, 4749, 4750, 4751)
        for older in (True, False)
    ]
    issues, advisory = findings(SOURCE, payload, cases)
    assert [note.check for note in advisory] == [QUESTION]
    monkeypatch.setattr(two_group_limits, "limit_questions", lambda *args: [])
    assert findings(SOURCE, payload, cases) == (issues, [])


def test_the_question_is_for_the_reviewer():
    assert get_check(QUESTION).enforcement == "advisory"
