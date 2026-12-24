"""A formula that multiplies by a count of rows, and the engine's record of it (#2880).

The provisions, modules and cases are made up. The quick tests hand the check a
record in the engine's own shape. The tests with ``real_engine`` run the whole
CI step on the engine's own record.
"""

import copy
import functools
import math
import subprocess
from decimal import Decimal
from fractions import Fraction
from types import SimpleNamespace

import pytest
import yaml

from axiom_encode.harness import local_relation_source_evidence as evidence
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.actual_local_relation_evidence import (
    local_relation_snapshot_eligible,
    recorded_row_counts,
    row_count_rules,
)
from axiom_encode.harness.printed_product import is_printed_product
from tests.test_bound_form_real_engine import _NoBuildPipeline
from tests.test_cli import _bind_test_corpus_release

FORMULA_CHECK = sc.CHECK_TESTS_FORMULA_BRANCH_UNWITNESSED.id
PAIR_CHECK = sc.CHECK_TESTS_EXCEPTION_PAIR_MISSING.id
CITATION = "ca/policy/kites/daily-share"
MODULE = "ca:policies/kites/daily-share"
YEARLY = f"{MODULE}#input.yearly_amount"
FLOWN = f"{MODULE}#input.kite_flown_on_day"
DAYS = f"{MODULE}#relation.day_of_person"
PRODUCT = "yearly amount × counted days ÷ 365"
SHARE = f"The share for the year is calculated using the formula: {PRODUCT}."
DEFINITION = "Counted days is the number of days in the year on which a kite is flown."
SOURCE = f"{SHARE} {DEFINITION}"
PERIOD = {"period_kind": "tax_year", "start": "2025-01-01", "end": "2025-12-31"}
NEXT_PERIOD = {"period_kind": "tax_year", "start": "2026-01-01", "end": "2026-12-31"}
# Every case: the yearly amount, and for each day whether a kite is flown.
ROWS = [
    (3650, [False, False]),
    (3650, [True, False]),
    (3650, [True, True]),
    (7300, [True, False, True]),
    (1000, [True, True, False]),
]


def rule(name, entity, dtype, formula, kind, excerpt, **extra):
    source = {"corpus_citation_path": CITATION, "excerpt": excerpt}
    atom = {"path": "versions[0].formula", "kind": kind, "source": source}
    return {
        "name": name,
        "kind": "derived",
        "entity": entity,
        "dtype": dtype,
        "period": "Year",
        "source": "made up",
        "metadata": {"proof": {"atoms": [atom]}},
        "versions": [{"effective_from": "2025-01-01", "formula": formula}],
        **extra,
    }


def module(
    share="yearly_amount * counted_days / year_days",
    count="count_where(day_of_person, day_counted)",
    day="kite_flown_on_day",
    year_days="365",
    clause=SHARE,
):
    year = rule("year_days", None, "Integer", year_days, "parameter", clause)
    year["kind"] = "parameter"
    del year["entity"], year["period"]
    return {
        "format": "rulespec/v1",
        "module": {
            "proof_validation": {"required": True},
            "source_verification": {"corpus_citation_path": CITATION},
            "summary": "A made-up share of a yearly amount.",
        },
        "imports": [],
        "units": [{"name": "CAD", "kind": "currency", "minor_units": 2}],
        "inputs": [
            {
                "name": "yearly_amount",
                "entity": "Person",
                "dtype": "Money",
                "unit": "CAD",
                "period": "Year",
            },
            {
                "name": "kite_flown_on_day",
                "entity": "Day",
                "dtype": "Boolean",
                "period": "Year",
            },
        ],
        "rules": [
            {
                "name": "day_of_person",
                "kind": "data_relation",
                "data_relation": {
                    "predicate": "day_of_person",
                    "arity": 2,
                    "arguments": ["Day", "Person"],
                },
                "source": "made up",
            },
            year,
            rule("day_counted", "Day", "Judgment", day, "condition", DEFINITION),
            rule("counted_days", "Person", "Integer", count, "definition", DEFINITION),
            rule("yearly_share", "Person", "Money", share, "formula", clause)
            | {"unit": "CAD"},
        ],
    }


def the(payload, name):
    return next(r for r in payload["rules"] if r["name"] == name)


def person_case(yearly, days, share=None, count=sum):
    share = (lambda y, n: Fraction(y * n, 365)) if share is None else share
    number = count(days)
    return {
        "name": f"{yearly} over {days}",
        "period": PERIOD,
        "input": {YEARLY: yearly, DAYS: [{FLOWN: flown} for flown in days]},
        "output": {
            f"{MODULE}#yearly_share": float(share(yearly, number)),
            f"{MODULE}#counted_days": number,
        },
    }


def day_case(flown, counted=None):
    counted = flown if counted is None else counted
    return {
        "name": f"day {flown}",
        "period": PERIOD,
        "input": {FLOWN: flown},
        "output": {f"{MODULE}#day_counted": "holds" if counted else "not_holds"},
    }


def cases(share=None, count=sum, rows=ROWS, day=None):
    return [
        *(person_case(yearly, days, share, count) for yearly, days in rows),
        *(day_case(flown, day and day(flown)) for flown in (True, False)),
    ]


def next_year(case):
    return case | {"name": f"{case['name']} in 2026", "period": NEXT_PERIOD}


def recorded(case):
    """The engine's request and answer for one case of ``module()``."""
    interval = {key: case["period"][key] for key in ("start", "end")}
    if DAYS not in case["input"]:
        outcome = {
            "name": "day_counted",
            "outcome": case["output"][f"{MODULE}#day_counted"],
        }
        query = {
            "entity_id": "day",
            "period": case["period"],
            "outputs": [f"{MODULE}#day_counted"],
        }
        trace = {f"{MODULE}#day_counted": outcome}
        return {"dataset": {"relations": []}, "queries": [query]}, {
            "results": [{"trace": trace}]
        }
    days = {f"day-{i}": row[FLOWN] for i, row in enumerate(case["input"][DAYS])}
    number = sum(days.values())
    amount = sc._rulespec_decimal_binary_operation(
        Decimal(case["input"][YEARLY] * number), Decimal(365), "SLASH"
    )
    trace = {
        f"{MODULE}#day_counted@entity:{day.encode().hex()}": {
            "name": "day_counted",
            "outcome": "holds" if flown else "not_holds",
        }
        for day, flown in days.items()
    }
    for name, kind, value in (
        ("counted_days", "integer", number),
        ("yearly_share", "decimal", str(amount)),
    ):
        trace[f"{MODULE}#{name}"] = {
            "name": name,
            "value": {"kind": kind, "value": value},
        }
    relations = [
        {"name": DAYS, "tuple": [day, "person"], "interval": interval} for day in days
    ]
    query = {
        "entity_id": "person",
        "period": case["period"],
        "outputs": [f"{MODULE}#yearly_share", f"{MODULE}#counted_days"],
    }
    return {"dataset": {"relations": relations}, "queries": [query]}, {
        "results": [{"trace": trace}]
    }


def messages(payload, test_cases, source=SOURCE, **context):
    """What the source check finds, as a message for each check."""
    content = yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
    bindings = sc.collect_artifact_numeric_bindings(
        content,
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        imported_symbol_contents=(),
    )
    profile = vp._numeric_profile_for_citation_path(CITATION)
    analysis = sc.analyze_complete_source_unit(
        content,
        source,
        corpus_citation_path=CITATION,
        test_cases=test_cases,
        extract_numeric_occurrences=functools.partial(
            vp.extract_typed_numeric_inventory_occurrences_from_text, profile=profile
        ),
        extract_numeric_grounding_occurrences=functools.partial(
            vp.extract_typed_numeric_occurrences_from_text, profile=profile
        ),
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
        artifact_numeric_values=tuple(value for _name, value in bindings),
        artifact_numeric_bindings=bindings,
        **context,
    )
    return {issue.check: str(issue) for issue in analysis.issues}


def findings(*args, **context):
    return set(messages(*args, **context))


@pytest.fixture
def with_record(monkeypatch):
    """Analyse a module with a record of its cases, changed by ``change``."""

    def analyse(
        payload,
        test_cases,
        change=lambda records: None,
        fresh=lambda: True,
        bound=(),
    ):
        content = yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
        policy, normalized = evidence._normalized_source_inputs(payload, test_cases)
        records = []
        for case, analysed in zip(test_cases, normalized, strict=True):
            request, response = recorded(case)
            keys = frozenset(map(evidence._source_key, (case, analysed)))
            records.append([keys, request, response])
        change(records)
        observations = [
            (*record, recorded_row_counts(policy, *record[1:])) for record in records
        ]
        token = object()
        monkeypatch.setitem(
            evidence._row_count_contexts,
            token,
            SimpleNamespace(
                **{
                    "fresh": fresh,
                    "content": content,
                    "sources": {CITATION: SOURCE},
                    "policy": policy,
                    "observations": evidence._with_shown_counts(observations),
                    **dict(bound),
                }
            ),
        )
        return findings(payload, test_cases, local_relation_context=token)

    return analyse


def test_no_case_shows_the_formula_without_a_record():
    # Each case asserts the count and the share. An asserted value never counts alone.
    assert findings(module(), cases()) == {FORMULA_CHECK}


def test_a_record_of_the_same_cases_shows_the_formula(with_record):
    assert with_record(module(), cases()) == set()


def test_a_case_need_not_assert_the_recorded_count(with_record):
    test_cases = [person_case(1000, [True, False]), day_case(True), day_case(False)]
    del test_cases[0]["output"][f"{MODULE}#counted_days"]
    counted = person_case(1000, [True, True])
    del counted["output"][f"{MODULE}#yearly_share"]
    assert with_record(module(), [*test_cases, counted]) == set()


def test_another_factor_must_not_read_the_count(with_record):
    """The count could then act twice, once in a factor that has a fitting name."""
    for formula, checks in (
        ("yearly_amount", set()),
        ("if counted_days > 0: yearly_amount else: 0", {FORMULA_CHECK}),
    ):
        payload = module(share="yearly_amount_due * counted_days / year_days")
        due = rule(
            "yearly_amount_due", "Person", "Money", formula, "definition", DEFINITION
        )
        payload["rules"].append(due | {"unit": "CAD"})
        test_cases = cases(rows=ROWS[1:])
        for case, (yearly, _days) in zip(test_cases, ROWS[1:]):
            case["output"][f"{MODULE}#yearly_amount_due"] = yearly
        assert with_record(payload, test_cases) == checks


def test_a_record_of_other_inputs_never_counts(with_record):
    def swap(records):
        first, second = records[1], records[2]
        first[0], second[0] = frozenset({"another case"}), frozenset({"a third case"})

    rows = [ROWS[1], ROWS[2]]
    assert with_record(module(), cases(rows=rows)) == set()
    moved = [person_case(*ROWS[0]), *cases(rows=rows)]
    del moved[0]["output"][f"{MODULE}#yearly_share"]
    assert with_record(module(), moved) == set()
    assert with_record(module(), moved, change=swap) == {FORMULA_CHECK}


@pytest.mark.parametrize(
    "bound",
    [
        {"content": "another file"},
        {"sources": {CITATION: "Another text."}},
        {"policy": module(share="yearly_amount * counted_days / 365")},
    ],
    ids=["file", "source", "rules"],
)
def test_a_record_of_another_file_or_source_never_counts(with_record, bound):
    assert with_record(module(), cases(), bound=bound) == {FORMULA_CHECK}


def test_a_formula_that_gives_the_amounts_by_chance_is_refused(with_record):
    # Over no day and one day, the count and its square are the same number.
    squared = module(share="yearly_amount * counted_days * counted_days / year_days")
    by_chance = cases(rows=ROWS[:2])
    assert with_record(module(), by_chance) == set()
    assert with_record(squared, by_chance) == {FORMULA_CHECK}


def test_the_formula_must_give_the_amount_that_the_engine_gave(with_record):
    def another_amount(records):
        for _keys, _request, response in records:
            node = response["results"][0]["trace"].get(f"{MODULE}#yearly_share")
            if node is not None:
                node["value"]["value"] = "7"

    assert with_record(module(), cases(), change=another_amount) == {FORMULA_CHECK}


def test_a_record_that_expires_while_it_is_read_never_counts(with_record, monkeypatch):
    read = []
    witnesses = sc._formula_branch_test_witnesses

    def reading(*args, **kwargs):
        read.append(kwargs.get("recorded_counts"))
        return witnesses(*args, **kwargs)

    monkeypatch.setattr(sc, "_formula_branch_test_witnesses", reading)
    fresh = lambda: not any(counts is not None for counts in read)  # noqa: E731
    # One case with an amount, so that the record expires only after its last use.
    test_cases = cases(rows=[ROWS[1]])
    assert with_record(module(), test_cases, fresh=fresh) == {FORMULA_CHECK}
    assert any(counts == {"counted_days": 1} for counts in read)


def test_a_case_of_the_same_period_must_have_a_row_that_is_not_counted(with_record):
    every_row = cases(rows=[(3650, [True]), (3650, [True, True])])
    left_out = person_case(3650, [True, False])
    # A day by itself shows the row rule, but not that the count leaves a row out.
    assert every_row[-1] == day_case(False)
    assert with_record(module(), every_row) == {FORMULA_CHECK}
    # The law of another period can have another row rule.
    assert with_record(module(), [*every_row, next_year(left_out)]) == set()
    del left_out["output"][f"{MODULE}#yearly_share"]
    assert with_record(module(), [*every_row, next_year(left_out)]) == {FORMULA_CHECK}
    assert with_record(module(), [*every_row, left_out]) == set()


def test_the_refusal_says_what_a_count_needs():
    text = messages(module(), cases())[FORMULA_CHECK]
    assert "The rules for this clause count related rows (`counted_days`)." in text
    payload = module(share="yearly_amount / year_days")
    payload["rules"] = [the(payload, name) for name in ("year_days", "yearly_share")]
    assert "related rows" not in messages(payload, cases())[FORMULA_CHECK]


def test_recorded_counts_are_counted_again():
    request, response = recorded(person_case(7300, [True, False, True]))
    assert recorded_row_counts(module(), request, response) == {"counted_days": (2, 3)}
    # Rows of another relation or of another person are not counted.
    others = [
        dict(edge, name=f"{MODULE}#relation.other")
        for edge in request["dataset"]["relations"]
    ]
    others.append(dict(request["dataset"]["relations"][0], tuple=["day-9", "someone"]))
    request["dataset"]["relations"] += others
    assert recorded_row_counts(module(), request, response) == {"counted_days": (2, 3)}


@pytest.mark.parametrize("change", ["count", "outcome", "unrecorded row", "row twice"])
def test_a_count_that_differs_from_its_rows_is_no_record(change):
    request, response = recorded(person_case(7300, [True, False, True]))
    edges, trace = request["dataset"]["relations"], response["results"][0]["trace"]
    if change == "count":
        trace[f"{MODULE}#counted_days"]["value"]["value"] = 3
    elif change == "outcome":
        trace[f"{MODULE}#day_counted@entity:{b'day-0'.hex()}"]["outcome"] = "not_holds"
    elif change == "unrecorded row":
        edges.append(dict(edges[0], tuple=["day-9", "person"]))
    else:
        edges.append(copy.deepcopy(edges[0]))
    with pytest.raises((ValueError, KeyError)):
        recorded_row_counts(module(), request, response)


def test_a_row_that_is_there_twice_closes_a_count_of_none():
    request, response = recorded(person_case(7300, [False]))
    edges = request["dataset"]["relations"]
    edges.append(copy.deepcopy(edges[0]))
    with pytest.raises(ValueError, match="unsupported rows"):
        recorded_row_counts(module(), request, response)


def test_a_count_of_picked_rows_is_eligible_for_a_record():
    assert row_count_rules(module()) == {"counted_days"}
    assert local_relation_snapshot_eligible(module())
    folded = module(count="count_where(\n  day_of_person,\n  day_counted\n)\n")
    assert row_count_rules(folded) == {"counted_days"}
    noted = module(count="count_where(day_of_person, day_counted)  # each day")
    assert row_count_rules(noted) == {"counted_days"}
    noted = module(
        count="# each day\n# in turn\ncount_where(day_of_person, day_counted)"
    )
    assert row_count_rules(noted) == {"counted_days"}
    hidden = module(
        count="# count_where(day_of_person, day_counted)\nlen(day_of_person)"
    )
    assert row_count_rules(hidden) == set()


@pytest.mark.parametrize(
    ("change", "formula"),
    [
        ("all rows", "len(day_of_person)"),
        ("more than the count", "count_where(day_of_person, day_counted) + 1"),
        ("an input picks the rows", "count_where(day_of_person, kite_flown_on_day)"),
        ("an unknown relation", "count_where(week_of_person, day_counted)"),
        ("a later version is no count", None),
        ("not a count by type", None),
        ("a parameter", None),
        ("a derived relation", None),
        ("three slots", None),
        ("the slots the other way round", None),
        ("both slots the same entity", None),
        ("the row rule is no judgment", None),
        ("the row rule is a parameter", None),
        ("a relation without slots", None),
        ("no version", None),
        ("no list of versions", None),
        ("a broken version", None),
    ],
)
def test_any_other_rule_is_no_count_of_rows(change, formula):
    payload = module() if formula is None else module(count=formula)
    count, relation = the(payload, "counted_days"), the(payload, "day_of_person")
    if change == "a later version is no count":
        count["versions"].append({"effective_from": "2026-01-01", "formula": "2"})
    elif change == "not a count by type":
        count["dtype"] = "Money"
    elif change == "a parameter":
        count["kind"] = "parameter"
    elif change == "a derived relation":
        relation["kind"] = "derived_relation"
    elif change == "three slots":
        relation["data_relation"]["arity"] = 3
    elif change == "the slots the other way round":
        relation["data_relation"]["arguments"].reverse()
    elif change == "both slots the same entity":
        the(payload, "day_counted")["entity"] = "Person"
        relation["data_relation"]["arguments"] = ["Person", "Person"]
    elif change == "the row rule is no judgment":
        the(payload, "day_counted")["dtype"] = "Boolean"
    elif change == "the row rule is a parameter":
        the(payload, "day_counted")["kind"] = "parameter"
    elif change == "a relation without slots":
        del relation["data_relation"]
    elif change == "no version":
        count["versions"] = []
    elif change == "no list of versions":
        count["versions"] = 5
    elif change == "a broken version":
        count["versions"].append("2")
    assert row_count_rules(payload) == set()
    assert not local_relation_snapshot_eligible(payload)


PLAIN = "yearly_amount * counted_days / year_days"
RULES = [
    {"name": name, "versions": [{"formula": formula} for formula in formulas]}
    for name, *formulas in (
        ("year_days", "365", "365"),
        ("days_in_this_year", "365", "366"),
        ("half", 0.5),
        ("yearly_limit", "5000"),
        ("day_counted", "kite_flown_on_day"),
        ("day_share", "if day_counted: 1 else: 0"),
    )
] + [
    {"name": "day_of_person", "kind": "data_relation"},
    {"name": "share_by_size", "versions": [{"values": {1: 365}}]},
]


def is_product(clause, *formulas, **keys):
    """Whether a rule with these versions is the product that the clause prints."""
    versions = [{"formula": formula} for formula in formulas]
    rule = {"name": "yearly_share", "versions": versions, **keys}
    return is_printed_product(clause, rule, RULES)


@pytest.mark.parametrize(
    "formula",
    [
        PLAIN,
        "yearly_amount * counted_days / 365",
        "counted_days / year_days * yearly_amount",
        "yearly_amount * (counted_days / year_days)",
        "yearly_amount / (year_days / counted_days)",
        "yearly_amount\n  * counted_days\n  / year_days",
        "full_yearly_amount * number_of_counted_days / year_days",
        "yearly_amount * counted_day_total / year_days",
        "yearly_amount * counted_days / year_days  # as printed",
    ],
)
def test_the_printed_product_is_recognised(formula):
    assert is_product(SHARE, formula)
    assert is_product(SHARE, PLAIN, formula)


@pytest.mark.parametrize(
    "formula",
    [
        "yearly_amount * (counted_days + 1) / year_days",
        "yearly_amount * counted_days / year_days + 1",
        "(yearly_amount + counted_days) / year_days",
        "yearly_amount * counted_days * counted_days / year_days",
        "yearly_amount * counted_days * 2 / year_days",
        "yearly_amount * counted_days * year_days",
        "yearly_amount * counted_days / year_days / year_days",
        "yearly_amount * counted_days / 360",
        "yearly_amount * counted_days / yearly_limit",
        "yearly_amount * counted_days / days_in_this_year",
        "yearly_amount * counted_days / days_in_the_year",
        "yearly_amount * year_days / counted_days",
        "counted_days / year_days",
        "yearly_amount / year_days",
        "-yearly_amount * counted_days / year_days",
        "yearly_amount * counted_days // year_days",
        "max(100, yearly_amount * counted_days / year_days)",
        "if counted_days > 1: yearly_amount else: yearly_amount * counted_days / 365",
        "yearly_amount * counted_days /",
        "",
        # Each printed factor needs a factor of its own with the printed words.
        "yearly_amount * windy_days / year_days",
        "yearly_rate * counted_days / year_days",
        "yearly_limit * counted_days / year_days",
        "counted_days * counted_days / year_days",
        "yearly_amount * counted_days * yearly_limit / year_days",
    ],
)
def test_any_other_formula_is_not_the_printed_product(formula):
    assert not is_product(SHARE, formula)
    # No version of the rule may differ, whether or not a case reaches it.
    assert not is_product(SHARE, PLAIN, formula)


def test_the_whole_rule_must_be_the_printed_product():
    assert is_product(SHARE, PLAIN, unit="CAD", rounding=None)
    assert not is_product(SHARE, PLAIN, rounding="ceil")
    assert not is_product(SHARE)


@pytest.mark.parametrize(
    "opening",
    [
        "The share for the year is",
        "The shares are",
        "The share must be",
        "The share for the month is",
        "The share for a child is",
        "The share equals",
        "The share is equal to",
        "The shares are equal to",
        "share =",
        "The share is:",
        "The share is calculated using the formula:",
        "The share is calculated using the formula—\n",
        "The share is worked out by this formula –",
        "The share is determined using the following formula:",
        "The share is calculated as follows:",
        "The share is the amount calculated using the formula",
        "1\nThe share of the person's family for a season is",
        "(1)(a) The share under section 9(2) is",
        "8A. The share is",
        "(iv) The share is",
        "1\nFor the purposes of this subpart, the share for a season is",
        "When a kite is flown, and by whom\n2A\nThe share for a season is",
        "For the purposes of sections MG 2(1)\ufeff(b) and 8A to 9, the share is",
        "For the purposes of paragraph (a), clause 2, schedule 3, part 4, and rule 5, "
        "the share is",
        "(iv) For the purposes of the Act or regulation 3, the share is",
        "For the purposes of sections KF 9 to KF 12 the share is",
    ],
)
def test_the_words_before_the_product_name_its_result(opening):
    assert is_product(f"{opening} {PRODUCT}.", PLAIN)


@pytest.mark.parametrize(
    "clause",
    [
        PRODUCT,
        "The share: @",
        "is @",
        # A sum, or a statement about something else than the product.
        "The basic and the yearly share is @",
        "The person gets the basic share and the amount that is @",
        "The share for the year is the basic share and the amount given by: @",
        "The share may go up to the amount that is @",
        "The share may go up to the amount which is @",
        "The basic share, and the share is @",
        "The basic share or the yearly share is @",
        "The basic but yearly share is @",
        "The basic share: the share is @",
        "The basic share; the share is @",
        "The basic share — the share is @",
        "The basic share is due. The share is @",
        "Twice the share is @",
        "The share less the offset is @",
        "The share is the basic share = @",
        "The share is not @",
        # A condition.
        "If a kite is flown, the share is @",
        "If the person flies a kite the share is @",
        "Unless the person lives abroad the share is @",
        "The share except for the first day is @",
        "The share when a kite flies is @",
        "The share where a kite flies is @",
        "The share of a person who flies a kite is @",
        "The share of a person whose kite flies is @",
        "For the first year, the share is @",
        "For the purposes of the first year, the share is @",
        "For the purposes of section 8 as it applies abroad, the share is @",
        "If so for the purposes of section 8, the share is @",
        "When a kite flies\n(a) the share is @",
        "When a kite flies:\n1\nThe share is @",
        "When a kite flies\nor a drone\n1\nThe share is @",
        "Twice the share\n1\nThe share is @",
        "The share less the offset\n1\nThe share is @",
        # Another operation inside the product.
        "The share is twice the @",
        "The share is the square of the @",
        "The share is the x @",
        "The share is income - offset + @",
        "The share is A x @",
        "The share is the $@",
        # A name for the result that says more than the name of the rule.
        "The share to the nearest dollar is @",
        "The share in a leap year is @",
        "The share as well as the bonus is @",
        "The share only during summer is @",
        "The share for a person living abroad is @",
        "The share for the first year is @",
        "The square of the share is @",
        "The share cannot be @",
        "The share may not be @",
        "The share until July is @",
        "The share after the third day is @",
        "The maximum share is @",
        "The bonus is @",
        "The amount is @",
        # Anything after it.
        "The share is @, reduced by the offset",
        "The share is @, but not above the yearly limit",
        "The share is @, and the bonus for the year",
        "The share is @, to the nearest dollar",
        "The share is @ for each child",
        "The share is @ days",
        "The share is @; and",
        "The share is @\nThe share must not exceed the yearly limit",
        "The share is @. The share must not exceed the yearly limit",
        "The share is @ × 1 000",
        "The share is @ ÷ days in the year",
    ],
)
def test_a_clause_that_says_more_than_a_product_is_not_read(clause):
    assert not is_product(f"{clause.replace('@', PRODUCT)}.", PLAIN)


def test_a_clause_without_a_full_stop_is_not_read():
    """The clause of "... ÷ 365 (a) reduced by the offset" ends before the list."""
    assert is_product(f"The share is ({PRODUCT}.)", PLAIN)
    assert not is_product(f"The share is {PRODUCT}", PLAIN)
    ends_with_a_word = "The share is yearly amount ÷ 365 × counted days"
    assert is_product(f"{ends_with_a_word}.", PLAIN)
    assert not is_product(ends_with_a_word, PLAIN)


@pytest.mark.parametrize(
    ("product", "formula"),
    [
        ("the yearly amount * the counted days / 365", PLAIN),
        ("yearly amount · counted days/365", PLAIN),
        ("the yearly amount times the number of counted days divided by 365", PLAIN),
        ("the yearly amount multiplied by counted days, and divided by 365", PLAIN),
        (
            "the yearly amount, multiplied by counted days and then divided by 365",
            PLAIN,
        ),
        ("the yearly amount divided by 365, multiplied by the counted days", PLAIN),
        ("(yearly amount × counted days) ÷ 365", PLAIN),
        ("yearly amount × (counted days ÷ 365)", PLAIN),
        ("the year's amount × days", "amount_of_year * counted_days"),
        ("the year’s full-time amount × days", "full_time_amount_of_year * days_open"),
        ("$1,250.50 times the number of days", "1250.50 * counted_days"),
        ("$ 50 multiplied by the number of children", "50 * child_count"),
        ("50% × yearly amount × days", "half * yearly_amount * counted_days"),
        # A named number that the clause doesn't print is a factor in words.
        ("the yearly limit × days ÷ 365", "yearly_limit * counted_days / year_days"),
        ("counted days × days", "counted_days * days_open"),
    ],
)
def test_a_product_in_signs_or_words_is_read(product, formula):
    assert is_product(f"The share is {product}.", formula)


@pytest.mark.parametrize(
    ("product", "formula"),
    [
        (
            "yearly amount × counted days ÷ (5 × 7)",
            "yearly_amount * counted_days / 5 * 7",
        ),
        ("yearly amount", "yearly_amount"),
        # A factor in words is no divisor.
        ("counted days ÷ yearly limit", "counted_days * yearly_limit"),
        ("counted days × yearly limit", "counted_days / yearly_limit"),
        ("yearly amount x counted days ÷ 365", "counted_days / year_days"),
        ("the × counted days", "yearly_amount * counted_days"),
        ("A × counted days", "a_rate * counted_days"),
        ("counted days × days", "counted_days * counted_days"),
        ("counted days × days", "counted_days * yearly_amount"),
        ("50% × counted days", "50 * counted_days"),
        ("5 days × counted days", "days_5 * counted_days"),
        # An operation in the words for a factor: the product binds first.
        ("income less offset × days", "income_less_offset * counted_days"),
        ("income after costs × days", "income_after_costs * counted_days"),
        ("income and costs × days", "income_and_costs * counted_days"),
        ("income net of offset × days", "income_net_of_offset * counted_days"),
        ("lesser of income × days", "lesser_of_income * counted_days"),
        ("lower of income × days", "lower_of_income * counted_days"),
        ("income minus offset × days", "income_minus_offset * counted_days"),
        ("income without costs × days", "income_without_costs * counted_days"),
        ("income over limit × days", "income_over_limit * counted_days"),
        # A rounding after the last factor can be meant for the result.
        ("days × amount in whole dollars", "counted_days * amount_in_whole_dollars"),
        # No version of this rule is both of the printed numbers.
        ("days × 365 ÷ 366", "counted_days * days_in_this_year / 366"),
    ],
)
def test_a_factor_that_is_not_understood_closes_the_product(product, formula):
    assert not is_product(f"The share is {product}.", formula)


def test_a_name_with_more_words_than_the_rule_closes_the_clause():
    """The words for the result count even if they are in the name of the rule."""
    for result, name, same in (
        ("maximum share", "maximum_share", True),
        ("share to the nearest dollar", "share_to_nearest_dollar", False),
        ("rounded share", "rounded_share", False),
        ("share only in summer", "share_only_in_summer", False),
        ("income less offset", "income_less_offset", False),
    ):
        assert is_product(f"The {result} is {PRODUCT}.", PLAIN, name=name) is same


@pytest.mark.parametrize(
    ("formulas", "same"),
    [
        (["income"], True),
        (["if income > 9000: income * counted_days else: income"], False),
        (["income", "income * counted_days"], False),
        (["income + len(day_of_person)"], False),
        (["income + bonus"], False),
    ],
)
def test_no_other_factor_can_read_the_rows_in_any_part(formulas, same):
    payload = module()
    bonus = rule("bonus", "Person", "Money", "counted_days", "definition", DEFINITION)
    due = rule("yearly_amount_due", "Person", "Money", "", "definition", DEFINITION)
    due["versions"] = [{"formula": formula} for formula in formulas]
    share = the(payload, "yearly_share")
    share["versions"] = [{"formula": "yearly_amount_due * counted_days / year_days"}]
    rules = [*payload["rules"], bonus, due]
    assert is_printed_product(SHARE, share, rules) is same


def test_a_product_of_many_factors_is_not_compared():
    colours = "red blue green white black brown".split()
    for number, same in ((5, True), (6, False)):
        clause = " × ".join(f"{colour} amount" for colour in colours[:number])
        formula = " * ".join(f"{colour}_amount" for colour in colours[:number])
        assert is_product(f"The share is {clause}.", formula) is same


# The whole CI step, on the engine's own record.


@pytest.fixture
def ci(tmp_path, real_engine):
    """Run the CI step on a made-up file, with the engine commit named or not."""
    pin = subprocess.check_output(
        ["git", "-C", str(real_engine.root), "rev-parse", "HEAD"], text=True
    ).strip()

    def run(
        payload,
        test_cases,
        source=SOURCE,
        *,
        named=True,
        citation=CITATION,
        path=MODULE,
        metadata=None,
    ):
        country, below = path.split(":", 1)
        root = tmp_path.resolve() / f"run-{len(list(tmp_path.iterdir()))}"
        checkout = root / f"rulespec-{country}"
        file = checkout / country / f"{below}.yaml"
        file.parent.mkdir(parents=True)
        file.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True))
        file.with_suffix(".test.yaml").write_text(
            yaml.safe_dump(test_cases, sort_keys=False)
        )
        release = _bind_test_corpus_release(
            checkout,
            root / "axiom-corpus",
            citation_path=citation,
            body=source,
            metadata=metadata,
        )
        user = ["-c", "user.name=Test", "-c", "user.email=test@example.invalid"]
        for arguments in (["init", "-q"], ["add", "."], [*user, "commit", "-qm", "x"]):
            subprocess.run(["git", *arguments], cwd=checkout, check=True)
        pipeline = (_NoBuildPipeline if named else vp.ValidatorPipeline)(
            checkout / country,
            real_engine.root,
            local_corpus_release=release,
            enable_oracles=False,
            max_workers=1,
            require_complete_source_unit=True,
            source_citation_path=citation,
            axiom_rules_engine_ref=pin if named else None,
        )
        with (
            vp._authoritative_corpus_scope(release),
            vp._authoritative_rulespec_dependency_scope(()),
        ):
            issues = pipeline._run_rulespec_ci(file).issues
        failed = [str(i) for i in issues if str(i).startswith("Test case")]
        return {getattr(i, "check", None) for i in issues} - {None}, failed

    return run


def test_the_engine_named_or_not_decides(ci, monkeypatch):
    seen = []

    def reading(*args):
        seen.append(recorded_row_counts(*args))
        return seen[-1]

    def analysing(*args, **kwargs):
        token = kwargs["local_relation_context"]
        readers.append(
            (token in evidence._row_count_contexts, token in evidence._contexts)
        )
        return analyse(*args, **kwargs)

    readers, analyse = [], vp.analyze_complete_source_unit
    monkeypatch.setattr(vp, "analyze_complete_source_unit", analysing)
    monkeypatch.setattr(evidence, "recorded_row_counts", reading)
    assert ci(module(), cases(), named=False) == ({FORMULA_CHECK}, [])
    assert seen == []
    assert ci(module(), cases()) == (set(), [])
    # Only the formula check reads the first of these two registries.
    assert readers == [(False, False), (True, False)]
    counts = [counts.get("counted_days") for counts in seen]
    assert counts == [*((sum(days), len(days)) for _yearly, days in ROWS), None, None]


def test_comments_in_the_formulas_pass(ci):
    payload = module(
        share="yearly_amount * counted_days / year_days  # as printed",
        count="# as defined\ncount_where(day_of_person, day_counted)  # each day",
    )
    assert ci(payload, cases()) == (set(), [])


@pytest.mark.parametrize(
    ("result", "factor"),
    [
        ("share to the nearest dollar", "yearly amount"),
        ("share in a leap year", "yearly amount"),
        ("share as well as the bonus", "yearly amount"),
        ("share", "yearly amount less yearly offset"),
        ("share", "yearly amount in whole dollars"),
    ],
)
def test_words_that_say_more_keep_the_clause_refused(ci, result, factor):
    clause = f"The {result} is {factor} × counted days ÷ 365."
    payload = module(clause=clause)
    test_cases = cases()
    if factor != "yearly amount":
        text = yaml.safe_dump([payload, test_cases], width=9999)
        text = text.replace("yearly_amount", factor.replace(" ", "_"))
        payload, test_cases = yaml.safe_load(text)
    checks, failed = ci(payload, test_cases, f"{clause} {DEFINITION}")
    assert failed == []
    assert FORMULA_CHECK in checks


def test_a_count_as_drafts_write_it_passes(ci):
    """A second fact and relation, open versions, a derived amount, monthly cases."""
    clause = "The yearly amount is the income multiplied by 0.2."
    payload = module(day="kite_flown_on_day and not day_is_excluded")
    payload["inputs"][0]["name"] = "income"
    for name, entity in (("day_is_excluded", "Day"), ("child_is_young", "Child")):
        payload["inputs"].append(
            {"name": name, "entity": entity, "dtype": "Boolean", "period": "Year"}
        )
    year = the(payload, "year_days")
    year["versions"].insert(0, {"effective_from": "2015-01-01", "formula": "365"})
    rate = copy.deepcopy(year) | {"name": "yearly_rate", "dtype": "Rate"}
    rate["versions"] = [{"effective_from": "2015-01-01", "formula": "0.2"}]
    rate["metadata"]["proof"]["atoms"][0]["source"]["excerpt"] = clause
    amount = rule(
        "yearly_amount", "Person", "Money", "income * yearly_rate", "formula", clause
    )
    children = copy.deepcopy(the(payload, "day_of_person")) | {
        "name": "child_of_person"
    }
    children["data_relation"] = {"arity": 2, "arguments": ["Child", "Person"]}
    young = rule(
        "child_counted", "Child", "Judgment", "child_is_young", "condition", DEFINITION
    )
    number = rule(
        "young_children",
        "Person",
        "Integer",
        "count_where(child_of_person, child_counted)",
        "definition",
        DEFINITION,
    )
    payload["rules"] += [rate, amount | {"unit": "CAD"}, children, young, number]
    excluded, child = (
        f"{MODULE}#input.{n}" for n in ("day_is_excluded", "child_is_young")
    )
    test_cases = cases()
    for case in test_cases:
        given, expected = case["input"], case["output"]
        if DAYS in given:
            yearly = given.pop(YEARLY)
            given[f"{MODULE}#input.income"] = yearly * 5
            expected[f"{MODULE}#yearly_amount"] = yearly
            for day in given[DAYS]:
                day[excluded] = False
            given[DAYS].append({FLOWN: True, excluded: True})
            given[f"{MODULE}#relation.child_of_person"] = [
                {child: True},
                {child: False},
            ]
            expected[f"{MODULE}#young_children"] = 1
        else:
            given[excluded] = False
    test_cases += [
        {
            "name": f"child {value}",
            "period": PERIOD,
            "input": {child: value},
            "output": {f"{MODULE}#child_counted": "holds" if value else "not_holds"},
        }
        for value in (True, False)
    ]
    for declared in (*payload["inputs"], *payload["rules"]):
        if "period" in declared:
            declared["period"] = "Month"
    for case in test_cases:
        case["period"] = "2025-03"
    assert ci(payload, test_cases, f"{SOURCE} {clause}") == (set(), [])


def test_a_new_zealand_clause_with_publisher_marks_passes(ci):
    product = "full-season amount × days ÷ 365."
    definition = "days is the number of days in the season on which a kite is flown."
    body = (
        "When a kite is flown\n1\n"
        "For the purposes of this subpart, the amount of the share for a person for "
        f"a season is calculated using the formula—\n{product}\n2\nIn the formula,—\na\n"
        f"full-season amount is the amount for the whole season:\nb\n{definition}\n"
    )
    citation, path = "nz/statute/kites/section/8", "nz:statutes/kites/section/8"
    marks = [
        [start, start + 1, "label"]
        for start in (body.index(f"\n{m}\n") + 1 for m in "12ab")
    ]
    renamed = {
        MODULE: path,
        CITATION: citation,
        SHARE: product,
        DEFINITION: definition,
        "CAD": "NZD",
        "yearly_amount": "full_season_amount",
        "counted_days": "days_flown",
    }

    def translate(value):
        text = yaml.safe_dump(value, sort_keys=False, allow_unicode=True, width=9999)
        for old, new in renamed.items():
            text = text.replace(old, new)
        return yaml.safe_load(text)

    def run(payload, test_cases, named=True):
        return ci(
            translate(payload),
            translate(test_cases),
            body,
            citation=citation,
            path=path,
            metadata={"publisher_spans": marks},
            named=named,
        )

    assert run(module(), cases()) == (set(), [])
    assert run(module(), cases(), named=False) == ({FORMULA_CHECK}, [])


def rounded_up():
    payload = module()
    the(payload, "yearly_share")["rounding"] = "ceil"
    cents = lambda y, n: math.ceil(Fraction(y * n * 100, 365))  # noqa: E731
    return payload, cases(lambda y, n: Fraction(cents(y, n), 100))


def the_whole_amount_from_the_next_year_on():
    payload = module()
    later = {"effective_from": "2026-01-01", "formula": "yearly_amount"}
    the(payload, "yearly_share")["versions"].append(later)
    return payload, cases()


def every_day_in_the_tested_year():
    payload = module(day="kite_flown_on_day or not kite_flown_on_day")
    later = {"effective_from": "2026-01-01", "formula": "kite_flown_on_day"}
    the(payload, "day_counted")["versions"].append(later)
    left_out = person_case(3650, [True, False])
    del left_out["output"][f"{MODULE}#yearly_share"]
    counted = day_case(False, counted=True)
    return payload, [*cases(count=len)[:-1], counted, next_year(left_out)]


def the_count_again_in_another_factor():
    payload = module(share="yearly_amount_due * counted_days / year_days")
    formula = "yearly_amount * counted_days"
    due = rule(
        "yearly_amount_due", "Person", "Money", formula, "definition", DEFINITION
    )
    payload["rules"].append(due | {"unit": "CAD"})
    test_cases = cases(lambda y, n: Fraction(y * n * n, 365))
    for case, (yearly, days) in zip(test_cases, ROWS):
        case["output"][f"{MODULE}#yearly_amount_due"] = yearly * sum(days)
    return payload, test_cases


def the_count_again_where_no_case_reaches():
    payload = module(share="yearly_amount_due * counted_days / year_days")
    formula = (
        "if yearly_amount > 9000: yearly_amount * counted_days else: yearly_amount"
    )
    due = rule(
        "yearly_amount_due", "Person", "Money", formula, "definition", DEFINITION
    )
    payload["rules"].append(due | {"unit": "CAD"})
    test_cases = cases()
    for case, (yearly, _days) in zip(test_cases, ROWS):
        case["output"][f"{MODULE}#yearly_amount_due"] = yearly
    return payload, test_cases


def the_number_of_other_days():
    payload = module(share="yearly_amount * windy_days / year_days")
    payload["inputs"].append(
        {"name": "wind_blows", "entity": "Day", "dtype": "Boolean", "period": "Year"}
    )
    number = "count_where(day_of_person, day_windy)"
    payload["rules"] += [
        rule("day_windy", "Day", "Judgment", "wind_blows", "condition", DEFINITION),
        rule("windy_days", "Person", "Integer", number, "definition", DEFINITION),
    ]
    test_cases = cases(lambda y, _: Fraction(y, 365))
    for case in test_cases:
        for i, day in enumerate(case["input"].get(DAYS, [case["input"]])):
            day[f"{MODULE}#input.wind_blows"] = i == 0
        if DAYS in case["input"]:
            case["output"][f"{MODULE}#windy_days"] = 1
    return payload, test_cases


# Each entry gives the changes to the module and to its cases, or makes both.
WRONG = {
    "360 for 365": (
        {"year_days": "360"},
        {"share": lambda y, n: Fraction(y * n, 360)},
    ),
    "the count left out": (
        {"share": "yearly_amount / year_days"},
        {"share": lambda y, _: Fraction(y, 365)},
    ),
    "all days": ({"count": "len(day_of_person)"}, {"count": len}),
    "a row rule that takes every day": (
        {"day": "kite_flown_on_day or not kite_flown_on_day"},
        {"count": len, "day": lambda _: True},
    ),
    "one day too many": (
        {"share": "yearly_amount * (counted_days + 1) / year_days"},
        {"share": lambda y, n: Fraction(y * (n + 1), 365)},
    ),
    "added and not multiplied": (
        {"share": "(yearly_amount + counted_days) / year_days"},
        {"share": lambda y, n: Fraction(y + n, 365)},
    ),
    "the count twice": (
        {"share": "yearly_amount * counted_days * counted_days / year_days"},
        {"share": lambda y, n: Fraction(y * n * n, 365)},
    ),
    "365 over the count": (
        {"share": "yearly_amount * year_days / counted_days"},
        {"share": lambda y, n: Fraction(y * 365, n), "rows": ROWS[1:]},
    ),
    "a count inside the formula": (
        {
            "share": "yearly_amount * count_where(day_of_person, day_counted) "
            "/ year_days"
        },
        {},
    ),
    "the whole amount from two days on": (
        {
            "share": "if counted_days > 1: yearly_amount "
            "else: yearly_amount * counted_days / year_days"
        },
        {"share": lambda y, n: Fraction(y if n > 1 else y * n / 365)},
    ),
    "a cap that the clause doesn't print": (
        {"share": "min(1, yearly_amount * counted_days / year_days)"},
        {"share": lambda y, n: min(1, Fraction(y * n, 365))},
    ),
    "rounded up": rounded_up,
    "the whole amount from the next year on": the_whole_amount_from_the_next_year_on,
    "every day in the tested year": every_day_in_the_tested_year,
    "the count again in another factor": the_count_again_in_another_factor,
    "the count again where no case reaches": the_count_again_where_no_case_reaches,
    "the number of other days": the_number_of_other_days,
}


def wrong_module(name):
    made = WRONG[name]
    return made() if callable(made) else (module(**made[0]), cases(**made[1]))


@pytest.mark.parametrize("name", WRONG)
def test_a_wrong_module_is_refused_even_by_its_own_cases(ci, name):
    checks, failed = ci(*wrong_module(name))
    # Every case passes in the engine, so the check itself has to refuse.
    assert failed == []
    assert FORMULA_CHECK in checks


@pytest.mark.parametrize("name", ["360 for 365", "the count left out", "all days"])
def test_a_wrong_module_is_refused_by_the_right_cases(ci, name):
    checks, failed = ci(module(**WRONG[name][0]), cases())
    assert failed
    assert FORMULA_CHECK in checks


def test_an_asserted_count_that_the_engine_does_not_give_is_refused(ci):
    test_cases = cases()
    test_cases[1]["output"][f"{MODULE}#counted_days"] = 2
    checks, failed = ci(module(), test_cases)
    assert len(failed) == 1 and "counted_days" in failed[0]
    assert FORMULA_CHECK in checks


def test_a_derived_factor_must_be_asserted_in_the_same_case(ci):
    """Only the count is taken from the record."""
    payload = module(share="yearly_amount_due * counted_days / year_days")
    due = rule(
        "yearly_amount_due",
        "Person",
        "Money",
        "yearly_amount",
        "definition",
        DEFINITION,
    )
    payload["rules"].append(due | {"unit": "CAD"})
    elsewhere = {
        "name": "due",
        "period": PERIOD,
        "input": {YEARLY: 10},
        "output": {f"{MODULE}#yearly_amount_due": 10},
    }
    assert ci(payload, [*cases(), elsewhere]) == ({FORMULA_CHECK}, [])
    beside = cases()
    for case in beside[: len(ROWS)]:
        case["output"][f"{MODULE}#yearly_amount_due"] = case["input"][YEARLY]
    assert ci(payload, beside) == (set(), [])


def test_only_the_formula_check_reads_the_count(ci):
    """The same missing pair of cases with a named engine as without one."""
    clause = "The person gets the share only if a kite is flown on at least one day."
    payload = module(clause=clause)
    payload["inputs"].pop(0)
    payload["rules"] = [
        r for r in payload["rules"] if r["name"] not in ("year_days", "yearly_share")
    ]
    payload["rules"].append(
        rule(
            "gets_share", "Person", "Judgment", "counted_days >= 1", "condition", clause
        )
    )
    test_cases = cases()
    for case in test_cases[: len(ROWS)]:
        del case["input"][YEARLY], case["output"][f"{MODULE}#yearly_share"]
        number = case["output"][f"{MODULE}#counted_days"]
        case["output"][f"{MODULE}#gets_share"] = "holds" if number else "not_holds"
    source = f"{clause} {DEFINITION}"
    checks, failed = ci(payload, test_cases, source, named=False)
    assert PAIR_CHECK in checks and failed == []
    assert ci(payload, test_cases, source) == (checks, [])


@pytest.mark.parametrize(
    ("sign", "until", "with_an_engine"),
    [
        ("×", "2030-12-31", set()),
        ("×", None, {FORMULA_CHECK}),
        ("÷", None, {FORMULA_CHECK}),
    ],
)
def test_a_sum_keeps_its_result(ci, sign, until, with_an_engine):
    """A sum has its own narrow route, which this change leaves as it was."""
    printed = f"yearly amount + children amount {sign} 2"
    clause = f"The share for the year is calculated using the formula: {printed}."
    written = "*" if sign == "×" else "/"
    payload = module(
        share=f"yearly_amount + children_amount {written} two", clause=clause
    )
    payload["inputs"][1] = {
        "name": "child_amount_given",
        "entity": "Child",
        "dtype": "Money",
        "unit": "CAD",
        "period": "Year",
    }
    relation = the(payload, "day_of_person")
    relation["name"] = "child_of_person"
    relation["data_relation"] = {"arity": 2, "arguments": ["Child", "Person"]}
    two = the(payload, "year_days") | {"name": "two"}
    two["versions"][0]["formula"] = "2"
    child, total = (
        rule(name, entity, "Money", formula, "definition", DEFINITION, unit="CAD")
        for name, entity, formula in (
            ("child_amount", "Child", "child_amount_given"),
            ("children_amount", "Person", "sum(child_of_person.child_amount)"),
        )
    )
    payload["rules"] = [relation, two, child, total, the(payload, "yearly_share")]
    if until is not None:
        for dated in payload["rules"][1:]:
            dated["versions"][0]["effective_to"] = until
    given = f"{MODULE}#input.child_amount_given"
    test_cases = [
        {
            "name": f"{yearly} and {amounts}",
            "period": PERIOD,
            "input": {
                YEARLY: yearly,
                f"{MODULE}#relation.child_of_person": [{given: a} for a in amounts],
            },
            "output": {
                f"{MODULE}#children_amount": sum(amounts),
                f"{MODULE}#yearly_share": yearly
                + (sum(amounts) * 2 if sign == "×" else sum(amounts) / 2),
            },
        }
        for yearly, amounts in ((100, [10, 20]), (50, [6]))
    ]
    test_cases.append(
        {
            "name": "child",
            "period": PERIOD,
            "input": {given: 5},
            "output": {f"{MODULE}#child_amount": 5},
        }
    )
    source = f"{clause} {DEFINITION}"
    assert ci(payload, test_cases, source, named=False) == ({FORMULA_CHECK}, [])
    assert ci(payload, test_cases, source) == (with_an_engine, [])
