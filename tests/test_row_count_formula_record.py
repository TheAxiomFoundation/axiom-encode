"""A formula that multiplies by a count of rows, and the engine's record of it (#2880).

The provisions, modules and cases are made up. The quick tests hand the source
scope a record in the engine's own shape. The tests with ``real_engine`` run the whole
CI step on the engine's own record.
"""

import copy
import functools
import json
import math
import subprocess
from dataclasses import replace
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
from axiom_encode.harness.local_case_custody import _Record
from axiom_encode.harness.printed_product import printed_product
from tests.test_bound_form_real_engine import _NoBuildPipeline
from tests.test_cli import _bind_test_corpus_release

FORMULA_CHECK = sc.CHECK_TESTS_FORMULA_BRANCH_UNWITNESSED.id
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


def with_a_derived_amount(formula):
    """A module and cases whose yearly amount is a rule of its own."""
    payload = module(share="yearly_amount_due * counted_days / year_days")
    due = rule(
        "yearly_amount_due", "Person", "Money", formula, "definition", DEFINITION
    )
    payload["rules"].append(due | {"unit": "CAD"})
    test_cases = cases()
    for case, (yearly, _days) in zip(test_cases, ROWS):
        case["output"][f"{MODULE}#yearly_amount_due"] = yearly
    return payload, test_cases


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
def with_record(monkeypatch, tmp_path):
    """Analyse a module in the source scope of a finished run of its cases.

    The run and its custody are stand-ins. ``change`` can alter its records.
    """

    def analyse(
        payload,
        test_cases,
        change=lambda records: None,
        fresh=lambda: True,
        bound=lambda context: {},
        source=SOURCE,
        recorded_source=None,
    ):
        content = yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
        records = [recorded(case) for case in test_cases]
        requests = [copy.deepcopy(request) for request, _ in records]
        change(records)
        output, companion = tmp_path / "compiled.json", tmp_path / "rules.test.yaml"
        output.write_bytes(b"{}")
        pipeline = SimpleNamespace(_rulespec_test_path=lambda _: companion)
        files = (
            SimpleNamespace(relative="rules.yaml", raw=content.encode()),
            SimpleNamespace(
                relative=companion.name, raw=json.dumps(test_cases).encode()
            ),
        )
        owner = SimpleNamespace(
            capture="capture",
            generation=1,
            receipt=SimpleNamespace(output=output, raw=b"{}", pipeline=pipeline),
            consumed=True,
            binding=(None, tmp_path, "rules.yaml", files),
            case_records=tuple(
                _Record(ordinal, json.dumps(request), json.dumps(response))
                for ordinal, (request, response) in enumerate(records, 1)
            ),
        )
        monkeypatch.setattr(evidence.custody, "_owner", lambda _: owner)
        monkeypatch.setattr(evidence.custody, "_fresh", lambda _: fresh())
        monkeypatch.setattr(evidence, "_live_seal", lambda *_: "seal")
        monkeypatch.setattr(evidence, "_request", lambda *a: requests[a[-1] - 1])
        if recorded_source is None:
            recorded_source = source
        with evidence.local_relation_source_scope(
            "capture", pipeline, content, test_cases, {CITATION: recorded_source}
        ) as token:
            # Only the formula check reads the first of these two registries.
            assert token in evidence._row_count_contexts
            assert token not in evidence._contexts
            context = evidence._row_count_contexts[token]
            evidence._row_count_contexts[token] = replace(context, **bound(context))
            found = findings(payload, test_cases, source, local_relation_context=token)
        assert token not in evidence._row_count_contexts
        return found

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


def test_a_record_of_other_inputs_never_counts(with_record):
    def drop(context):
        return {"observations": context.observations[1:]}

    test_cases = cases(rows=[ROWS[1]])
    assert with_record(module(), test_cases) == set()
    assert with_record(module(), test_cases, bound=drop) == {FORMULA_CHECK}


@pytest.mark.parametrize(
    "bound",
    [
        {"content": "another file"},
        {"policy": module(share="yearly_amount * counted_days / 365")},
    ],
    ids=["file", "rules"],
)
def test_a_record_of_another_file_never_counts(with_record, bound):
    assert with_record(module(), cases(), bound=lambda _: bound) == {FORMULA_CHECK}


def test_a_record_of_another_source_never_counts(with_record):
    other = SOURCE + " Another sentence."
    assert with_record(module(), cases(), recorded_source=other) == {FORMULA_CHECK}


@pytest.mark.parametrize(
    "condition",
    [
        "Where the season is open",
        "If the kite is red",
        "When the kite is red",
        "In the case of a red kite",
        "For a red kite",
        "The season has begun. WHERE the kite is red",
        "The colour; in the case of a red kite",
        "For  a red kite",
        "(a) For a red kite",
        "1. For a red kite",
        "a. If the kite is red",
        "(1) Where the season is open",
        "(1) If the kite is red",
        "1. Where the season is open",
        "For an owner of a red kite",
        "For any red kite",
        "Provided that the kite is red",
    ],
)
def test_a_count_does_not_show_a_condition_before_a_semicolon(with_record, condition):
    assert FORMULA_CHECK in with_record(
        module(), cases(), source=f"{condition}; {SOURCE}"
    )


@pytest.mark.parametrize(
    "item",
    [
        "The colour of the kite",
        "If a kite is lost, see section 5. A kite is a toy on a string",
        "For a red kite, see Part A. A kite is a toy on a string",
    ],
)
def test_a_list_item_before_a_semicolon_leaves_the_share_alone(with_record, item):
    assert with_record(module(), cases(), source=f"{item}; {SOURCE}") == set()


def test_a_heading_above_a_number_is_not_a_condition(with_record):
    source = f"When a kite is flown\n1\nA kite is a toy on a string; {SOURCE}"
    # Without publisher marks the number can have a separate numeric finding.
    assert FORMULA_CHECK not in with_record(module(), cases(), source=source)


def test_a_share_with_its_own_label_starts_a_new_item(with_record):
    source = f"(a) If the kite is red; (b) {SOURCE}"
    assert with_record(module(), cases(), source=source) == set()


def test_a_condition_in_a_separate_sentence_leaves_the_share_alone(with_record):
    assert (
        with_record(module(), cases(), source=f"If the kite is red. {SOURCE}") == set()
    )


def test_a_product_missing_from_the_source_never_counts(with_record, monkeypatch):
    # Extra whitespace leaves the product readable but breaks the exact match.
    monkeypatch.setattr(
        sc.SourceStructureBranch, "computation_text", property(lambda b: b.text + "  ")
    )
    assert with_record(module(), cases()) == {FORMULA_CHECK}


def test_a_formula_that_gives_the_amounts_by_chance_is_refused(with_record):
    # Over no day and one day, the count and its square are the same number.
    squared = module(share="yearly_amount * counted_days * counted_days / year_days")
    by_chance = cases(rows=ROWS[:2])
    assert with_record(module(), by_chance) == set()
    assert with_record(squared, by_chance) == {FORMULA_CHECK}


def test_the_formula_must_give_the_amount_that_the_engine_gave(with_record):
    def another_amount(records):
        for _request, response in records:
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
    fresh = lambda: not any(read)  # noqa: E731
    test_cases = cases(rows=[ROWS[1]])
    assert with_record(module(), test_cases, fresh=fresh) == {FORMULA_CHECK}
    assert {"counted_days": 1} in read


def with_version(name, formula):
    """The right module, with another formula and its proof from 2026 on."""
    payload = module()
    changed = the(payload, name)
    changed["versions"].append({"effective_from": "2026-01-01", "formula": formula})
    atoms = changed["metadata"]["proof"]["atoms"]
    atoms.append(atoms[0] | {"path": "versions[1].formula"})
    return payload


# The first four are the examples of an outside review.
@pytest.mark.parametrize(
    ("name", "formula", "shown_later"),
    [
        ("yearly_share", "yearly_amount * counted_days / 365.00000000000001", False),
        ("yearly_share", "yearly_amount / (year_days / counted_days)", False),
        # Main reads a number of days that is an input, if a case shows it.
        ("yearly_share", "yearly_amount * not_counted_days / year_days", True),
        ("yearly_share", "yearly_amount * counted_days / 360", False),
        ("yearly_share", "yearly_amount * counted_days / 365", True),
        ("yearly_share", "yearly_amount * counted_days / year_days", True),
        ("year_days", "365.00000000000001", False),
        ("year_days", "365", True),
        ("counted_days", "count_where(day_of_person, day_counted)", True),
        ("day_counted", "kite_flown_on_day or not kite_flown_on_day", True),
    ],
)
def test_each_version_needs_a_case_of_its_own(with_record, name, formula, shown_later):
    """A later version never borrows the record of an earlier one."""
    payload = with_version(name, formula)
    payload["inputs"].append(
        {
            "name": "not_counted_days",
            "entity": "Person",
            "dtype": "Integer",
            "period": "Year",
        }
    )
    assert with_record(payload, cases()) == {FORMULA_CHECK}
    later = [next_year(person_case(*row)) for row in ROWS]
    for case in later:
        case["input"][f"{MODULE}#input.not_counted_days"] = 1
    checks = with_record(payload, [*cases(), *later])
    assert checks == (set() if shown_later else {FORMULA_CHECK})
    # The case of the later version must itself assert the amount.
    for case in later:
        del case["output"][f"{MODULE}#yearly_share"]
    assert with_record(payload, [*cases(), *later]) == {FORMULA_CHECK}


def test_a_rule_that_sets_another_one_closes_the_record(with_record):
    """The engine then runs a formula that the versions of the set rule don't show."""
    for name in ("counted_days", "yearly_share", "year_days"):
        payload = module()
        relation = {"type": "sets", "target": f"{MODULE}#{name}", "value": "other"}
        payload["rules"].append(
            {"name": "swap", "kind": "source_relation", "source_relation": relation}
        )
        assert with_record(payload, cases()) == {FORMULA_CHECK}


def test_every_rule_for_the_clause_must_be_the_product(with_record):
    payload = module()
    twice = "yearly_amount * counted_days * counted_days / year_days"
    payload["rules"].append(
        rule("yearly_share_paid", "Person", "Money", twice, "formula", SHARE)
        | {"unit": "CAD"}
    )
    test_cases = cases()
    for case, (yearly, days) in zip(test_cases, ROWS):
        paid = float(Fraction(yearly * sum(days) ** 2, 365))
        case["output"][f"{MODULE}#yearly_share_paid"] = paid
    assert with_record(payload, test_cases) == {FORMULA_CHECK}


@pytest.mark.parametrize("name", ["extra", "extra/amount"])
@pytest.mark.parametrize("spelling", ["versions", "rule", "values"])
def test_no_spelling_hides_a_second_count(name, spelling):
    share = "yearly_amount_due * counted_days / year_days"
    payload, _ = with_a_derived_amount(f"if abroad: {name} else: yearly_amount")
    formula = "yearly_amount * counted_days"
    extra = rule(name, "Person", "Money", formula, "definition", DEFINITION)
    if spelling == "rule":
        extra |= extra.pop("versions")[0]
    elif spelling == "values":
        extra["versions"][0] |= {"formula": "yearly_amount", "values": {0: 1}}
    rules = [*payload["rules"], extra]
    assert the(payload, "yearly_share")["versions"][0]["formula"] == share
    assert printed_product(SHARE, the(payload, "yearly_share"), rules) is None


@pytest.mark.parametrize("space", [" ", "\t", "\n", " # a note\n "])
def test_white_space_hides_no_second_count(with_record, space):
    payload, test_cases = the_count_again_where_no_case_reaches()
    version = the(payload, "yearly_amount_due")["versions"][0]
    version["formula"] = version["formula"].replace(
        " counted_days", f"{space}counted_days"
    )
    assert with_record(payload, test_cases) == {FORMULA_CHECK}


@pytest.mark.parametrize("note", ["", " # counted_days", "  # len(day_of_person)"])
def test_a_comment_changes_nothing(with_record, note):
    payload, test_cases = with_a_derived_amount("yearly_amount" + note)
    the(payload, "yearly_share")["versions"][0]["formula"] += note
    assert with_record(payload, test_cases) == set()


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
    noted = module(
        share="yearly_amount * counted_days / year_days  # count_where",
        count="len(day_of_person)  # count_where(day_of_person, day_counted)",
    )
    assert "related rows" not in messages(noted, cases())[FORMULA_CHECK]
    the(noted, "counted_days")["versions"] = 5
    assert "related rows" not in messages(noted, cases())[FORMULA_CHECK]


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


def test_only_a_count_of_picked_rows_is_eligible_for_a_record():
    for count, same in (
        ("count_where(\n  day_of_person,\n  day_counted\n)\n", True),
        ("# each day\ncount_where(day_of_person, day_counted)  # in turn", True),
        ("# count_where(day_of_person, day_counted)\nlen(day_of_person)", False),
        ("count_where(day_of_person, day_counted) + 1", False),
        ("count_where(day_of_person, kite_flown_on_day)", False),
        ("count_where(week_of_person, day_counted)", False),
        ("sum(day_of_person, day_counted)", False),
        ("count_where(day_of_person + day_counted)", False),
        ("", False),
    ):
        payload = module(count=count)
        assert row_count_rules(payload) == ({"counted_days"} if same else set())
        assert local_relation_snapshot_eligible(payload) is same


SLOTS = {"arity": 2, "arguments": ["Day", "Person"]}


@pytest.mark.parametrize(
    ("name", "change"),
    [
        ("counted_days", {"dtype": "Money"}),
        ("counted_days", {"kind": "parameter"}),
        ("counted_days", {"versions": []}),
        ("counted_days", {"versions": 5}),
        ("day_of_person", {"kind": "derived_relation"}),
        ("day_of_person", {"data_relation": None}),
        ("day_of_person", {"data_relation": SLOTS | {"arity": 3}}),
        ("day_of_person", {"data_relation": SLOTS | {"arguments": ["Person", "Day"]}}),
        ("day_counted", {"entity": "Person"}),
        ("day_counted", {"dtype": "Boolean"}),
        ("day_counted", {"kind": "parameter"}),
    ],
)
def test_any_other_rule_is_no_count_of_rows(name, change):
    payload = module()
    the(payload, name).update(change)
    assert row_count_rules(payload) == set()


def test_every_version_and_both_entities_make_a_count():
    payload = module()
    versions = the(payload, "counted_days")["versions"]
    versions.append({"effective_from": "2026-01-01", "formula": "2"})
    assert row_count_rules(payload) == set()
    versions[1] = "2"
    assert row_count_rules(payload) == set()
    payload = module()
    the(payload, "day_counted")["entity"] = "Person"
    the(payload, "day_of_person")["data_relation"]["arguments"] = ["Person", "Person"]
    assert row_count_rules(payload) == set()


PLAIN = "yearly_amount * counted_days / year_days"
RULES = [
    {"name": name, "versions": [{"formula": formula} for formula in formulas]}
    for name, *formulas in (
        ("year_days", "365", "365"),
        ("days_in_this_year", "365", "366"),
        ("half", 0.5),
        ("yearly_limit", "5000"),
    )
] + [
    {"name": "share_by_size", "versions": [{"values": {1: 365}}]},
]


COUNTED = [
    r for r in module()["rules"] if r["name"] in ("day_of_person", "day_counted")
]
COUNTED.append(the(module(), "counted_days"))


def is_product(clause, *formulas, **keys):
    """Whether a rule with these versions is the product that the clause prints."""
    versions = [{"formula": formula} for formula in formulas]
    rule = {"name": "yearly_share", "versions": versions, **keys}
    return printed_product(clause, rule, RULES + COUNTED) is not None


@pytest.mark.parametrize(
    "formula",
    [
        PLAIN,
        "yearly_amount * counted_days / 365",
        "counted_days / year_days * yearly_amount",
        "yearly_amount\n  *\tcounted_days\n  / year_days",
        "full_yearly_amount * counted_days / year_days",
        "yearly_amount * counted_days / year_days  # as printed",
    ],
)
def test_the_printed_product_is_recognised(formula):
    assert is_product(SHARE, formula)
    assert is_product(SHARE, PLAIN, formula)


@pytest.mark.parametrize(
    "formula",
    [
        "yearly_amount / (year_days / counted_days)",
        "yearly_amount * (counted_days / year_days)",
        "(yearly_amount * counted_days / year_days)",
        "yearly_amount * counted_days / 365.0",
        "yearly_amount * counted_days / 3_65",
        "yearly_amount * counted_days / 365.00000000000001",
        "yearly_amount * counted_days / year_days * 1",
        "yearly_amount * (counted_days + 1) / year_days",
        "yearly_amount * counted_days / year_days + 1",
        "yearly_amount * counted_days * counted_days / year_days",
        "yearly_amount * counted_days * year_days",
        "yearly_amount * counted_days / year_days / year_days",
        "yearly_amount * counted_days / 360",
        "yearly_amount * counted_days / yearly_limit",
        "yearly_amount * counted_days / days_in_this_year",
        "yearly_amount * year_days / counted_days",
        "yearly_amount * counted_days // year_days",
        "yearly_amount + counted_days / year_days",
        "max(100, yearly_amount * counted_days / year_days)",
        "if counted_days > 1: yearly_amount else: yearly_amount * counted_days / 365",
        "yearly_amount * counted_days /",
        "",
        # The count must be the rule that the engine's record names.
        "yearly_amount * not_counted_days / year_days",
        # Each printed factor needs a factor of its own with the printed words.
        "yearly_amount * windy_days / year_days",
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
        "share =",
        "The share is calculated using the formula—\n",
        "1\nThe share of the person's family for a season is",
        "(1)(a) The share under section 9(2) is",
        "8A. The share is",
        "When a kite is flown, and by whom\n2A\nThe share for a season is",
        "For the purposes of sections MG 2(1)\ufeff(b) and 8A to 9, the share is",
        "(iv) For the purposes of the Act or regulation 3, the share is",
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
        "The basic share: the share is @",
        "The share less the offset is @",
        # A condition.
        "If a kite is flown, the share is @",
        "The share when a kite flies is @",
        "For the first year, the share is @",
        "For the purposes of section 8 as it applies abroad, the share is @",
        "When a kite flies\n(a) the share is @",
        "When a kite flies:\n1\nThe share is @",
        "Twice the share\n1\nThe share is @",
        "The share less the offset\n1\nThe share is @",
        # Another operation inside the product.
        "The share is twice the @",
        "The share is income - offset + @",
        # A name for the result that says more than the name of the rule.
        "The share to the nearest dollar is @",
        "The square of the share is @",
        "The amount is @",
        # Anything after it.
        "The share is @, reduced by the offset",
        "The share is @. The share must not exceed the yearly limit",
        "The share is @ × 1 000",
        "The share is @ ÷ days in the year",
    ],
)
def test_a_clause_that_says_more_than_a_product_is_not_read(clause):
    assert not is_product(f"{clause.replace('@', PRODUCT)}.", PLAIN)


def test_a_clause_with_two_results_is_not_read():
    longer = PRODUCT.replace("365", "3650")
    assert not is_product(f"The share is {longer} is the bonus.", PLAIN)
    assert not is_product(f"NET share is {PRODUCT}.", PLAIN)


def test_a_clause_without_a_full_stop_is_not_read():
    """The clause of "... ÷ 365 (a) reduced by the offset" ends before the list."""
    assert not is_product(f"The share is {PRODUCT}", PLAIN)
    ends_with_a_word = "The share is yearly amount ÷ 365 × counted days"
    assert is_product(f"{ends_with_a_word}.", PLAIN)
    assert not is_product(ends_with_a_word, PLAIN)


@pytest.mark.parametrize(
    ("product", "formula"),
    [
        ("the yearly amount * the counted days / 365", PLAIN),
        ("yearly amount × counted days/365", PLAIN),
        ("the year's amount × days", "amount_of_year * counted_days"),
        ("the year’s full-time amount × days", "full_time_amount_of_year*counted_days"),
        ("1250.50 × the number of days", "1250.50 * counted_days"),
        # A named number that the clause doesn't print is a factor in words.
        ("the yearly limit × days ÷ 365", "yearly_limit * counted_days / year_days"),
        ("counted days × days", "counted_days * days_open"),
    ],
)
def test_a_product_in_signs_is_read(product, formula):
    assert is_product(f"The share is {product}.", formula)


@pytest.mark.parametrize(
    ("product", "formula"),
    [
        ("yearly amount × (counted days ÷ 365)", PLAIN),
        ("yearly amount times counted days ÷ 365", PLAIN),
        ("counted days", "counted_days"),
        # A factor in words is no divisor.
        ("counted days ÷ yearly limit", "counted_days * yearly_limit"),
        ("counted days × yearly limit", "counted_days / yearly_limit"),
        ("yearly amount x counted days ÷ 365", "counted_days / year_days"),
        ("the × counted days", "yearly_amount * counted_days"),
        ("counted days × days", "counted_days * counted_days"),
        # Only the printed digits are the number.
        ("50% × counted days", "50 * counted_days"),
        ("1,250 × counted days", "1250 * counted_days"),
        ("1250.50 × counted days", "1250.5 * counted_days"),
        ("counted days × 365·25", "counted_days * 365 * 25"),
        # An operation in the words for a factor: the product binds first.
        ("income less offset × days", "income_less_offset * counted_days"),
        ("income net of offset × days", "income_net_of_offset * counted_days"),
        # A rounding after the last factor can be meant for the result.
        ("days × amount in whole dollars", "counted_days * amount_in_whole_dollars"),
        # No version of this rule is both of the printed numbers.
        ("days × 365 ÷ 366", "counted_days * days_in_this_year / 366"),
        # One factor is the count, not none and not two.
        ("yearly amount × days ÷ 365", "yearly_amount * open_days / year_days"),
        ("counted days × windy days", "counted_days * windy_counted_days"),
    ],
)
def test_a_factor_that_is_not_understood_closes_the_product(product, formula):
    windy = the(module(), "counted_days") | {"name": "windy_counted_days"}
    rule = {"name": "yearly_share", "versions": [{"formula": formula}]}
    clause = f"The share is {product}."
    assert printed_product(clause, rule, [*RULES, *COUNTED, windy]) is None


def test_all_versions_have_the_same_count():
    other = the(module(), "counted_days") | {"name": "windy_counted_days"}
    formulas = [PLAIN, PLAIN.replace("counted_days", "windy_counted_days")]
    for used, same in ((formulas[:1], True), (formulas[1:], True), (formulas, False)):
        share = {"name": "yearly_share", "versions": [{"formula": f} for f in used]}
        product = printed_product(SHARE, share, [*RULES, *COUNTED, other])
        assert (product is not None) is same


def test_a_name_with_more_words_than_the_rule_closes_the_clause():
    """The words for the result count even if they are in the name of the rule."""
    for result, name, same in (
        ("maximum share", "maximum_share", True),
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
    product = printed_product(SHARE, share, [*payload["rules"], bonus, due])
    assert (product is not None) is same


def test_a_product_of_many_factors_is_not_compared():
    colours = "red blue green white black".split()
    for number, same in ((4, True), (5, False)):
        clause = " × ".join(f"{colour} amount" for colour in colours[:number])
        formula = " * ".join(f"{colour}_amount" for colour in colours[:number])
        clause, formula = f"{clause} × days", f"{formula} * counted_days"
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

    monkeypatch.setattr(evidence, "recorded_row_counts", reading)
    assert ci(module(), cases(), named=False) == ({FORMULA_CHECK}, [])
    assert seen == []
    assert ci(module(), cases()) == (set(), [])
    counts = [counts.get("counted_days") for counts in seen]
    assert counts == [*((sum(days), len(days)) for _yearly, days in ROWS), None, None]


def test_a_count_as_drafts_write_it_passes(ci):
    """A second fact, an open version, a derived amount and monthly cases."""
    clause = "The yearly amount is the income multiplied by 0.2."
    payload = module(day="kite_flown_on_day and not day_is_excluded")
    payload["inputs"][0]["name"] = "income"
    payload["inputs"].append(payload["inputs"][1] | {"name": "day_is_excluded"})
    year = the(payload, "year_days")
    year["versions"][0]["effective_from"] = "2015-01-01"
    rate = copy.deepcopy(year) | {"name": "yearly_rate", "dtype": "Rate"}
    rate["versions"][0]["formula"] = "0.2"
    rate["metadata"]["proof"]["atoms"][0]["source"]["excerpt"] = clause
    amount = rule(
        "yearly_amount", "Person", "Money", "income * yearly_rate", "formula", clause
    )
    payload["rules"] += [rate, amount | {"unit": "CAD"}]
    excluded = f"{MODULE}#input.day_is_excluded"
    test_cases = cases()
    for case in test_cases:
        given = case["input"]
        for day in given.get(DAYS, [given]):
            day[excluded] = False
        if DAYS in given:
            given[DAYS].append({FLOWN: True, excluded: True})
            yearly = given.pop(YEARLY)
            given[f"{MODULE}#input.income"] = yearly * 5
            case["output"][f"{MODULE}#yearly_amount"] = yearly
        case["period"] = "2025-03"
    for declared in (*payload["inputs"], *payload["rules"]):
        if "period" in declared:
            declared["period"] = "Month"
    assert ci(payload, test_cases, f"{SOURCE} {clause}") == (set(), [])


@pytest.mark.parametrize(
    ("heading", "prefix", "expected"),
    [
        ("When a kite is flown", "", set()),
        ("When a kite is flown", "A kite is a toy on a string; ", set()),
        ("Seasonal shares", "Where the season is open; ", {FORMULA_CHECK}),
    ],
)
def test_a_new_zealand_clause_with_publisher_marks(ci, heading, prefix, expected):
    product = "full-season amount × days ÷ 365."
    definition = "days is the number of days in the season on which a kite is flown."
    body = (
        f"{heading}\n1\n{prefix}"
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
        payload = translate(payload)
        # The marks make (2) and its paragraph (a) parts, so the file cites both.
        the(payload, "days_flown")["source"] = f"{citation}(2)"
        the(payload, "yearly_share")["source"] = f"{citation}(2)(a)"
        return ci(
            payload,
            translate(test_cases),
            body,
            citation=citation,
            path=path,
            metadata={"publisher_spans": marks},
            named=named,
        )

    assert run(module(), cases()) == (expected, [])
    assert run(module(), cases(), named=False) == ({FORMULA_CHECK}, [])


def rounded_up():
    payload = module()
    the(payload, "yearly_share")["rounding"] = "ceil"
    cents = lambda y, n: math.ceil(Fraction(y * n * 100, 365))  # noqa: E731
    return payload, cases(lambda y, n: Fraction(cents(y, n), 100))


def all_days_set_from_the_next_year_on():
    payload, test_cases = module(), cases()
    other = copy.deepcopy(the(payload, "counted_days")) | {"name": "other_count"}
    later = {"effective_from": "2026-01-01", "formula": "len(day_of_person)"}
    other["versions"].append(later)
    other_count = f"{MODULE}#other_count"
    relation = {
        "type": "sets",
        "target": f"{MODULE}#counted_days",
        "value": other_count,
        "basis": {"delegation": other_count},
    }
    swap = {"name": "swap", "kind": "source_relation", "source": "made up"}
    payload["rules"] += [other, swap | {"source_relation": relation}]
    for case, (_yearly, days) in zip(test_cases, ROWS):
        case["output"][other_count] = sum(days)
    return payload, test_cases


def every_day_in_the_tested_year():
    payload = module(day="kite_flown_on_day or not kite_flown_on_day")
    later = {"effective_from": "2026-01-01", "formula": "kite_flown_on_day"}
    the(payload, "day_counted")["versions"].append(later)
    left_out = person_case(3650, [True, False])
    del left_out["output"][f"{MODULE}#yearly_share"]
    counted = day_case(False, counted=True)
    return payload, [*cases(count=len)[:-1], counted, next_year(left_out)]


def the_count_again_where_no_case_reaches():
    return with_a_derived_amount(
        "if yearly_amount > 9000: yearly_amount * counted_days else: yearly_amount"
    )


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
    "rounded up": rounded_up,
    "all days set from the next year on": all_days_set_from_the_next_year_on,
    "every day in the tested year": every_day_in_the_tested_year,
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
    payload, beside = with_a_derived_amount("yearly_amount")
    elsewhere = {
        "name": "due",
        "period": PERIOD,
        "input": {YEARLY: 10},
        "output": {f"{MODULE}#yearly_amount_due": 10},
    }
    assert ci(payload, [*cases(), elsewhere]) == ({FORMULA_CHECK}, [])
    assert ci(payload, beside) == (set(), [])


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
