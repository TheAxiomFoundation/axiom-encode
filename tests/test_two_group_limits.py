"""Two printed limits, each for its own group of households.

The rules here are made up, and so are the sentences, except the one of page 447 of
South Carolina's SNAP manual (edition of October 2026).
"""

import copy
import json
from types import SimpleNamespace

import pytest
import yaml

from axiom_encode.checks import get_check
from axiom_encode.harness import two_group_limits
from scripts.replay_us_failure_bundles import ReplayCase, replay_case

CITATION = "us/manual/fns/synthetic-handbook/page-9"
MODULE = "policies/fns/synthetic-handbook/page-9"
PREFIX = f"us:{MODULE}"
MISMATCH = "complete-source-unit:tests/limit-group-mismatch"
UNCLEAR = "complete-source-unit:tests/limit-group-unclear"
PAIR = "complete-source-unit:tests/exception-pair-missing"
BOUNDARY = "complete-source-unit:tests/boundary-unexercised"
MONTHLY = {"entity": "Household", "period": "Month"}
AMOUNTS = (2999, 3000, 3001, 4749, 4750, 4751)
OLDER = "a member age 60 or older"
TOTAL = "The resources of a household are the resources of its members."
PAGE_447 = (
    "The maximum allowable financial resources, including both liquid and non-liquid "
    "assets, of all members of the household will not exceed $3000 for the household, "
    "except that, for households including one or more disabled members or members age "
    "60 or older, such resources will not exceed $4750."
)
SECTIONS_OF_PAGE_447 = (
    "10.1 Uniform Standards for SNAP Resource Eligibility Standards The Agency will "
    "apply the uniform national resource standards of eligibility to all applicant and "
    "recipient households unless the household is categorically eligible as defined in "
    "Chapter 4, Categorically Eligible Households. 10.2 Maximum Allowable Financial "
    f"Resources {PAGE_447} 10.3 Definition of Resources"
)
WORDINGS = {
    "will not exceed": (
        "The resources of a household will not exceed $3,000, except that, for a "
        f"household with {OLDER}, the resources will not exceed $4,750."
    ),
    "page 447": PAGE_447,
    "sections of page 447": SECTIONS_OF_PAGE_447,
    "other group first": (
        f"For a household with {OLDER}, the resources will not exceed $4,750, except "
        "that, for all other households, the resources will not exceed $3,000."
    ),
    "limit before group": (
        "The resources must be no more than $3,000, except that they must be no more "
        f"than $4,750 for a household with {OLDER}."
    ),
    "eligible if": (
        "A household is eligible if its resources are $3,000 or less, except that a "
        f"household with {OLDER} is eligible if its resources are $4,750 or less."
    ),
    "two sentences": (
        f"The resources of a household with {OLDER} will not exceed $4,750. The "
        "resources of any other household will not exceed $3,000."
    ),
    "without and with": (
        f"The resources of a household without {OLDER} will not exceed $3,000. The "
        f"resources of a household with {OLDER} will not exceed $4,750."
    ),
}
FORMS = ("within", "exceeds", "limit rule", "rule for each group")


def rule(name, dtype, formula, sentence, *, kind="derived"):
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
                            "excerpt": sentence,
                        },
                    }
                ]
            }
        },
        "versions": [{"effective_from": "2026-01-01", "formula": str(formula)}],
    }


def results(form, group, own):
    """The answers of one form; ``own`` gives each group its own printed limit."""

    with_it, without = (
        ("higher_limit", "lower_limit") if own else ("lower_limit", "higher_limit")
    )
    amount = "household_resources"
    if form == "within":
        return [
            (
                "meets_resource_test",
                "Judgment",
                f"if {group}: {amount} <= {with_it} else: {amount} <= {without}",
            )
        ]
    if form == "exceeds":
        return [
            (
                "resources_exceed_limit",
                "Judgment",
                f"if {group}: {amount} > {with_it} else: {amount} > {without}",
            )
        ]
    if form == "limit rule":
        return [
            ("resource_limit", "Money", f"if {group}: {with_it} else: {without}"),
            ("meets_resource_test", "Judgment", f"{amount} <= resource_limit"),
        ]
    lower, higher = (f"not {group}", group) if own else (group, f"not {group}")
    return [
        ("exceeds_lower_limit", "Judgment", f"{lower} and {amount} > lower_limit"),
        ("exceeds_higher_limit", "Judgment", f"{higher} and {amount} > higher_limit"),
    ]


def answers(form, resources, in_group, own, low=3000, high=4750):
    limit = high if in_group is own else low
    holds = {True: "holds", False: "not_holds"}
    if form == "within":
        return {"meets_resource_test": holds[resources <= limit]}
    if form == "exceeds":
        return {"resources_exceed_limit": holds[resources > limit]}
    if form == "limit rule":
        return {
            "resource_limit": limit,
            "meets_resource_test": holds[resources <= limit],
        }
    return {
        "exceeds_lower_limit": holds[limit == low and resources > low],
        "exceeds_higher_limit": holds[limit == high and resources > high],
    }


def module(source, form, own, *, group="has_older", total=False, more=(), facts=()):
    amount = (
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
                "household_resources",
                "Money",
                "sum_where(member_of_household, person_resources, true)",
                TOTAL,
            ),
        ]
        if total
        else [rule("household_resources", "Money", "given_resources", TOTAL)]
    )
    given = (
        {"name": "person_resources", "entity": "Person", "period": "Month"}
        if total
        else {"name": "given_resources", **MONTHLY}
    )
    taken = {name for name, *_rest in more}
    return {
        "format": "rulespec/v1",
        "module": {
            "summary": "Synthetic test.",
            "source_verification": {"corpus_citation_path": CITATION},
        },
        "inputs": [
            {**given, "dtype": "Money", "unit": "USD"},
            *(
                {"name": name, **MONTHLY, "dtype": dtype}
                for name, dtype in (*facts, (group, "Boolean"))
                if name not in taken
            ),
        ],
        "rules": [
            *amount,
            rule("lower_limit", "Money", 3000, source, kind="parameter"),
            rule("higher_limit", "Money", 4750, source, kind="parameter"),
            *(rule(name, dtype, formula, source) for name, dtype, formula in more),
            *(
                rule(name, dtype, formula, source)
                for name, dtype, formula in results(form, group, own)
            ),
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
            f"{PREFIX}#{key}": value
            for key, value in {"household_resources": resources, **output}.items()
        },
    }


def cases(form, own, *, group="has_older", total=False, amounts=AMOUNTS):
    return [
        case(
            f"{resources} {'with' if in_group else 'without'}",
            resources,
            {group: in_group},
            answers(form, resources, in_group, own),
            total=total,
        )
        for resources in amounts
        for in_group in (True, False)
    ]


def findings(source, payload, companion):
    result = replay_case(
        ReplayCase(
            case_id="two-group-limits",
            run_id="synthetic",
            citation=CITATION,
            module_path=f"{MODULE}.yaml",
            candidate=yaml.safe_dump(payload, sort_keys=False),
            tests=yaml.safe_dump(companion, sort_keys=False),
            source=f"{TOTAL} {source}",
            source_metadata=None,
            policy_prefix="us",
        )
    )
    assert result["error"] is None, result
    return sorted(
        {
            issue.check
            for issue in result["issues"]
            if issue.check.startswith("complete-source-unit:tests/")
        }
    )


def read(source, payload, companion):
    return two_group_limits.read_two_group_limits(payload, companion, source)


def told(reading):
    """Every group with its limit, by what the reading says of it."""

    return {
        kind: sorted(
            (item.name, int(item.with_it), int(item.without))
            for item in getattr(reading, kind)
        )
        for kind in ("agreed", "against", "unclear", "unshown")
        if getattr(reading, kind)
    }


def own_or_other(own):
    """Each group gets its own printed limit, or the one of the other group."""

    low, high = 3000, 4750
    return (
        {"agreed": [("has_older", high, low)]}
        if own
        else {"against": [("has_older", low, high)]}
    )


SHOWN = [
    *(("limit before group", form, total) for form in FORMS for total in (True, False)),
    *(("page 447", form, True) for form in FORMS if form != "limit rule"),
    *(("eligible if", form, True) for form in FORMS if form != "limit rule"),
    ("eligible if", "exceeds", False),
]


@pytest.mark.parametrize(("wording", "form", "total"), SHOWN)
def test_each_group_has_its_own_limit(wording, form, total):
    source = WORDINGS[wording]
    payload = module(source, form, True, total=total)
    assert findings(source, payload, cases(form, True, total=total)) == []


@pytest.mark.parametrize("total", [True, False])
@pytest.mark.parametrize("wording", ["will not exceed", "page 447", "two sentences"])
@pytest.mark.parametrize("form", FORMS)
def test_a_limit_of_the_other_group_is_refused(wording, form, total):
    source = WORDINGS[wording]
    payload = module(source, form, False, total=total)
    assert MISMATCH in findings(source, payload, cases(form, False, total=total))


def test_the_answer_must_turn_on_the_printed_side_of_a_limit():
    source = WORDINGS["limit before group"]
    payload = module(source, "exceeds", True)
    answer = payload["rules"][-1]["versions"][0]
    answer["formula"] = answer["formula"].replace(" > ", " >= ")
    companion = cases("exceeds", True)
    for item in companion:
        # At the limit itself this rule already says "exceeds".
        if item["name"] in ("3000 without", "4750 with"):
            item["output"][f"{PREFIX}#resources_exceed_limit"] = "holds"
    assert {BOUNDARY, PAIR} & set(findings(source, payload, companion))
    reading = read(source, payload, companion)
    assert told(reading) == own_or_other(True)
    assert not reading.agreed[0].is_exact()


@pytest.mark.parametrize("own", [True, False])
@pytest.mark.parametrize("total", [True, False])
@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("wording", WORDINGS)
def test_the_cases_and_the_words_are_read_apart(wording, form, total, own):
    source = WORDINGS[wording]
    reading = read(
        source,
        module(source, form, own, total=total),
        cases(form, own, total=total),
    )
    assert told(reading) == own_or_other(own)


@pytest.mark.parametrize("own", [True, False])
def test_a_limit_may_be_lower_for_the_named_group(own):
    source = (
        "The resources of a household will not exceed $4,750, but $3,000 for a "
        f"household with {OLDER}."
    )
    # Here the group's own limit is the lower one.
    reading = read(source, module(source, "within", not own), cases("within", not own))
    assert told(reading) == (
        {"agreed": [("has_older", 3000, 4750)]}
        if own
        else {"against": [("has_older", 4750, 3000)]}
    )


def two_facts(own, *, ages=(None,), rule_for_both=True):
    """Two facts that each raise the limit, with or without a rule that joins them."""

    return [
        case(
            f"{resources} {disabled} {older} {age}",
            resources,
            {"has_disabled": disabled}
            | ({"has_older": older} if age is None else {"oldest_age": age}),
            answers("within", resources, disabled or older, own)
            | (
                {"has_older_or_disabled": "holds" if disabled or older else "not_holds"}
                if rule_for_both
                else {}
            ),
        )
        for resources in AMOUNTS
        for disabled in (True, False)
        for age in ages
        for older in ((True, False) if age is None else (age >= 60,))
    ]


@pytest.mark.parametrize("own", [True, False])
def test_two_facts_of_one_group_are_read_one_at_a_time(own):
    both = [("has_older_or_disabled", "Judgment", "has_older or has_disabled")]
    reading = read(
        PAGE_447,
        module(
            PAGE_447,
            "within",
            own,
            group="has_older_or_disabled",
            more=both,
            facts=[("has_older", "Boolean"), ("has_disabled", "Boolean")],
        ),
        two_facts(own),
    )
    names = ("has_disabled", "has_older", "has_older_or_disabled")
    if own:
        assert told(reading) == {"agreed": [(name, 4750, 3000) for name in names]}
    else:
        assert [(int(r.with_it), int(r.without)) for r in reading.against] == [
            (3000, 4750)
        ]


@pytest.mark.parametrize("own", [True, False])
@pytest.mark.parametrize("rule_for_both", [True, False])
def test_an_age_may_stand_beside_the_fact(own, rule_for_both):
    condition = "(has_disabled or oldest_age >= 60)"
    group = "has_older_or_disabled" if rule_for_both else condition
    payload = module(
        PAGE_447,
        "within",
        own,
        group=group,
        more=[(group, "Judgment", condition[1:-1])] if rule_for_both else (),
        facts=[("oldest_age", "Integer"), ("has_disabled", "Boolean")],
    )
    if not rule_for_both:
        payload["inputs"].pop()
    reading = read(
        PAGE_447,
        payload,
        two_facts(own, ages=(59, 60, 61), rule_for_both=rule_for_both),
    )
    assert bool(reading.agreed) == own
    assert bool(reading.against) != own
    assert not reading.unclear and not reading.unshown


@pytest.mark.parametrize("own", [True, False])
def test_an_age_alone_leaves_a_question(own):
    payload = module(
        PAGE_447,
        "within",
        own,
        group="(oldest_age >= 60)",
        facts=[("oldest_age", "Integer")],
    )
    payload["inputs"].pop()
    companion = [
        case(
            f"{resources} at {age}",
            resources,
            {"oldest_age": age},
            answers("within", resources, age >= 60, own),
        )
        for resources in AMOUNTS
        for age in (59, 60)
    ]
    reading = read(PAGE_447, payload, companion)
    assert list(told(reading)) == ["unclear"]
    message = two_group_limits.unclear_message(reading.unclear[0])
    assert "`oldest_age: 59`" in message and "`oldest_age: 60`" in message


QUESTIONS = {
    "another group in the plain part": (
        "The resources will not exceed $3,000 for a household with a student, except "
        f"that they will not exceed $4,750 for a household with {OLDER}."
    ),
    "another negative word": (
        "The resources of a household will not exceed $3,000, except that a household "
        f"with {OLDER} is not subject to this and has a limit of $4,750."
    ),
    "one limit printed twice": (
        "The resources of a household will not exceed $3,000, except that, for a "
        f"household with {OLDER}, they will not exceed $4,750 instead of $3,000."
    ),
    "a limit for each person": (
        "The resources will not exceed $3,000 per person, except that, for a household "
        f"with {OLDER}, they will not exceed $4,750 per person."
    ),
    "three limits": (
        "The resources of a household will not exceed $3,000, or $4,000 with a "
        f"student, except that, for a household with {OLDER}, they will not exceed "
        "$4,750."
    ),
    "no word for the group": (
        "The resources of a household will not exceed $3,000, except that, for a "
        "household of the second kind, they will not exceed $4,750."
    ),
    "both parts name the group": (
        f"The resources of a household with {OLDER} who works will not exceed $3,000, "
        f"but for a household with {OLDER} they will not exceed $4,750."
    ),
}


@pytest.mark.parametrize("own", [True, False])
@pytest.mark.parametrize("doubt", QUESTIONS)
def test_a_doubt_leaves_a_question_for_the_reviewer(doubt, own):
    source = QUESTIONS[doubt]
    payload = module(source, "within", own, facts=[("has_student", "Boolean")])
    companion = cases("within", own)
    for item in companion:
        item["input"][f"{PREFIX}#input.has_student"] = True
    reading = read(source, payload, companion)
    assert list(told(reading)) == ["unclear"]
    message = two_group_limits.unclear_message(reading.unclear[0])
    assert message.endswith("?") and "$3,000" in message and "$4,750" in message


@pytest.mark.parametrize(
    "name", ["older_member_is_absent", "has_only_older_members", "group_b"]
)
def test_a_name_with_other_words_leaves_a_question(name):
    source = WORDINGS["will not exceed"]
    for own in (True, False):
        reading = read(
            source,
            module(source, "within", own, group=name),
            cases("within", own, group=name),
        )
        assert list(told(reading)) == ["unclear"]


@pytest.mark.parametrize("own", [True, False])
def test_a_name_may_deny_the_group(own):
    source, name = WORDINGS["will not exceed"], "has_no_older_member"
    # A yes of this name stands for the households that the source names second.
    reading = read(
        source,
        module(source, "within", not own, group=name),
        cases("within", not own, group=name),
    )
    assert list(told(reading)) == ["agreed" if own else "against"]


@pytest.mark.parametrize("own", [True, False])
def test_the_fact_may_be_one_of_a_person(own):
    source = WORDINGS["will not exceed"]
    payload = module(source, "within", own)
    row = f"{PREFIX}#input."
    companion = []
    for item in cases("within", own):
        older = item["input"].pop(f"{row}has_older")
        companion.append(
            item
            | {
                "input": item["input"]
                | {
                    f"{PREFIX}#relation.member_of_household": [
                        {f"{row}person_is_older": older},
                        {f"{row}person_is_older": False},
                    ]
                }
            }
        )
    reading = read(source, payload, companion)
    assert list(told(reading)) == ["agreed" if own else "against"]


def test_a_module_whose_cases_disagree_leaves_a_question():
    source = WORDINGS["will not exceed"]
    other = copy.deepcopy(cases("within", False))
    for item in other:
        item["input"][f"{PREFIX}#input.other"] = 1
    companion = [
        *(
            i | {"input": i["input"] | {f"{PREFIX}#input.other": 0}}
            for i in cases("within", True)
        ),
        *other,
    ]
    reading = read(source, module(source, "within", True), companion)
    assert list(told(reading)) == ["unclear"]


def test_cases_with_tables_leave_a_question():
    source = PAGE_447
    companion = [cases("within", True)[0] | {"tables": {"Household": [{}]}}]
    reading = read(source, module(source, "within", True), companion)
    assert list(told(reading)) == ["unclear"]
    assert two_group_limits.unclear_message(reading.unclear[0]).endswith("?")


@pytest.mark.parametrize("own", [True, False])
def test_cases_that_also_differ_elsewhere_are_not_refused(own):
    source = PAGE_447
    payload = module(source, "within", own, facts=[("household_size", "Integer")])
    companion = cases("within", own)
    for item in companion:
        given = item["input"]
        given[f"{PREFIX}#input.household_size"] = (
            2 if given[f"{PREFIX}#input.has_older"] else 1
        )
    assert list(told(read(source, payload, companion))) == ([] if own else ["unclear"])


def test_a_fact_that_no_rule_reads_asks_for_no_cases():
    source = PAGE_447
    payload = module(source, "within", True, group="group_b")
    payload["inputs"].append({"name": "has_older", **MONTHLY, "dtype": "Boolean"})
    few = cases("within", True, group="group_b", amounts=(10,))
    assert told(read(source, payload, few)) == {}


def test_the_four_cases_are_asked_for():
    source = PAGE_447
    payload = module(source, "within", True)
    few = cases("within", True, amounts=(10,))
    reading = read(source, payload, few)
    assert told(reading) == {"unshown": [("has_older", 4750, 3000)]}
    message = two_group_limits.unshown_message(reading.unshown[0])
    assert "with a no, one at 3,000 and one just beyond it" in message
    assert "with a yes, one at 4,750 and one just beyond it" in message
    four = [
        item
        for item in cases("within", True)
        if item["name"] in ("3000 without", "3001 without", "4750 with", "4751 with")
    ]
    assert told(read(source, payload, [*few, *four])) == own_or_other(True)


@pytest.mark.parametrize(
    "source",
    [
        "The resources of a household will not exceed $3,000.",
        "A vehicle counts with $3,000. The fee is $4,750.",
        "",
    ],
)
def test_other_amounts_are_not_read_as_two_limits(source):
    payload = module(source, "within", True)
    assert told(read(source, payload, cases("within", True, amounts=(10,)))) == {}


def test_a_case_beyond_the_limit_must_lie_on_the_other_side_alone():
    # No case lies on a limit, so the turns prove nothing.
    source = PAGE_447
    loose = cases("within", False, amounts=(2999, 3001, 4749, 4751))
    assert list(told(read(source, module(source, "within", False), loose))) == [
        "unshown"
    ]


def test_a_shown_limit_leaves_any_other_condition_open():
    source = PAGE_447
    reading = read(source, module(source, "within", True), cases("within", True))

    def left(text, start=0):
        branch = SimpleNamespace(text=text, start=start, end=start + len(text))
        return reading.conditions_left([branch])

    assert left(source) == ()
    assert left("If the household moves, it reports.", start=len(source) + 1) != ()
    assert left(f"If the household has moved, {source}") != ()


def test_the_limit_checks_are_declared():
    assert get_check(MISMATCH).enforcement == "blocking"
    assert get_check(UNCLEAR).enforcement == "advisory"
    assert json.dumps(get_check(UNCLEAR).to_dict())
