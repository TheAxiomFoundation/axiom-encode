"""A formula that multiplies by a count of rows, and the engine's record of it (#2880).

The provisions, modules and cases are made up. The quick tests hand the check a
record in the engine's own shape. The tests with ``real_engine`` run the whole
CI step on the engine's own record.
"""

import copy
import functools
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


def cases(share=None, count=sum, rows=ROWS):
    return [
        *(person_case(yearly, days, share, count) for yearly, days in rows),
        day_case(True),
        day_case(False),
    ]


def recorded(case):
    """The engine's request and answer for one case of ``module()``."""
    interval = {key: PERIOD[key] for key in ("start", "end")}
    if DAYS not in case["input"]:
        outcome = {
            "name": "day_counted",
            "outcome": case["output"][f"{MODULE}#day_counted"],
        }
        query = {
            "entity_id": "day",
            "period": PERIOD,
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
        "period": PERIOD,
        "outputs": [f"{MODULE}#yearly_share", f"{MODULE}#counted_days"],
    }
    return {"dataset": {"relations": relations}, "queries": [query]}, {
        "results": [{"trace": trace}]
    }


def findings(payload, test_cases, source=SOURCE, **context):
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
    return {issue.check for issue in analysis.issues}


@pytest.fixture
def with_record(monkeypatch):
    """Analyse a module with a record of its cases, changed by ``change``."""

    def analyse(
        payload,
        test_cases,
        change=lambda records: None,
        fresh=lambda: True,
        **bound,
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
                    "observations": evidence._with_shown_counts(
                        observations, row_count_rules(policy)
                    ),
                    **bound,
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


def test_another_factor_can_read_the_recorded_count(with_record):
    payload = module(share="base_amount * counted_days / year_days")
    formula = "if counted_days > 0: yearly_amount else: 0"
    base = rule("base_amount", "Person", "Money", formula, "definition", DEFINITION)
    payload["rules"].append(base | {"unit": "CAD"})
    test_cases = cases()
    for case, (yearly, days) in zip(test_cases, ROWS):
        case["output"][f"{MODULE}#base_amount"] = yearly if any(days) else 0
    assert with_record(payload, test_cases) == set()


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
    assert with_record(module(), cases(), **bound) == {FORMULA_CHECK}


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


def test_the_count_must_leave_a_row_out_in_some_case(with_record):
    all_rows = [(3650, [True]), (3650, [True, True])]
    without = [case for case in cases(rows=all_rows) if case["name"] != "day False"]
    assert with_record(module(), without) == {FORMULA_CHECK}
    assert with_record(module(), cases(rows=all_rows)) == set()


def test_recorded_counts_are_counted_again():
    request, response = recorded(person_case(7300, [True, False, True]))
    assert recorded_row_counts(module(), request, response) == {"counted_days": 2}
    # Rows of another relation or of another person are not counted.
    others = [
        dict(edge, name=f"{MODULE}#relation.other")
        for edge in request["dataset"]["relations"]
    ]
    others.append(dict(request["dataset"]["relations"][0], tuple=["day-9", "someone"]))
    request["dataset"]["relations"] += others
    assert recorded_row_counts(module(), request, response) == {"counted_days": 2}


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


def test_a_count_of_picked_rows_is_eligible_for_a_record():
    assert row_count_rules(module()) == {"counted_days": {"day_counted"}}
    assert local_relation_snapshot_eligible(module())
    folded = module(count="count_where(\n  day_of_person,\n  day_counted\n)\n")
    assert row_count_rules(folded) == {"counted_days": {"day_counted"}}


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
        count["versions"] = None
    elif change == "a broken version":
        count["versions"].append("2")
    assert row_count_rules(payload) == {}
    assert not local_relation_snapshot_eligible(payload)


CONSTANTS = {"year_days": 365, "half": Decimal("0.5"), "limit": 5000}


@pytest.mark.parametrize(
    ("clause", "formula"),
    [
        (SHARE, "yearly_amount * counted_days / year_days"),
        (SHARE, "yearly_amount * counted_days / 365"),
        (SHARE, "counted_days / year_days * yearly_amount"),
        (
            "It is calculated using the formula—\nfull-year amount × days ÷ 365.\n",
            "yearly_amount * counted_days / year_days",
        ),
        (
            "The share is the yearly amount multiplied by the number of counted days "
            "and divided by 365.",
            "yearly_amount * counted_days / year_days",
        ),
        (
            "The share is (yearly amount × counted days) ÷ 365.",
            "yearly_amount * counted_days / year_days",
        ),
        (
            "The share is the yearly amount × (counted days/365).",
            "yearly_amount * counted_days / year_days",
        ),
        ("The credit is $1,250.50 times the number of days.", "1250.50 * counted_days"),
        ("Share = 50% × yearly amount × days", "half * yearly_amount * counted_days"),
        # A named amount whose value the clause doesn't print is a factor in words.
        ("The credit is the yearly limit × days ÷ 365.", "limit * counted_days / 365"),
    ],
)
def test_the_printed_product_is_recognised(clause, formula):
    assert is_printed_product(
        clause, formula, constants=CONSTANTS, counts={"counted_days"}
    )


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
        "yearly_amount * counted_days / limit",
        "yearly_amount * year_days / counted_days",
        "counted_days / year_days",
        "yearly_amount / year_days",
        "yearly_amount * other_days / year_days",
        "yearly_amount * counted_days / days_in_the_year",
        "-yearly_amount * counted_days / year_days",
        "max(100, yearly_amount * counted_days / year_days)",
        "yearly_amount * counted_days /",
    ],
)
def test_any_other_formula_is_not_the_printed_product(formula):
    assert not is_printed_product(
        SHARE, formula, constants=CONSTANTS, counts={"counted_days"}
    )


@pytest.mark.parametrize(
    "clause",
    [
        "The share depends on the yearly amount.",
        "The share is the yearly amount for each counted day.",
        "The share is twice the yearly amount × counted days.",
        "The share is half of the yearly amount × counted days.",
        "The share is income - offset × counted days.",
        "The share is income–offset × counted days.",
        "The share is (income + bonus) × counted days.",
        "The share is yearly amount × counted days ÷ (5 × 7).",
        "The share is income and bonus × counted days.",
        "The share is the amount in line 5 × counted days.",
        "The share is yearly amount × counted days, reduced by the offset.",
        "The share is yearly amount × counted days, but not more than the limit.",
        "The share is yearly amount × counted days ÷ days in the year.",
        "The share is yearly amount × counted days × 1 000.",
    ],
)
def test_a_clause_that_states_more_than_a_product_is_not_read(clause):
    for formula in (
        "yearly_amount * counted_days",
        "yearly_amount * counted_days * days_in_the_year",
        "5 * counted_days",
    ):
        assert not is_printed_product(
            clause, formula, constants=CONSTANTS, counts={"counted_days"}
        )


def test_a_factor_in_words_is_no_divisor():
    clause = "The share is rate × yearly amount × counted days."
    for formula, same in (
        ("rate * yearly_amount * counted_days", True),
        ("yearly_amount * counted_days / rate", False),
    ):
        assert same is is_printed_product(
            clause, formula, constants=CONSTANTS, counts={"counted_days"}
        )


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
    assert counts == [*(sum(days) for _yearly, days in ROWS), None, None]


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
        "1\nFor the purposes of this subpart, the share for a person for a season is "
        f"calculated using the formula—\n{product}\n2\nIn the formula,—\na\n"
        f"full-season amount is the amount for the whole season:\nb\n{definition}\n"
    )
    citation, path = "nz/statute/kites/section/8", "nz:statutes/kites/section/8"
    marks = [
        [start, start + 1, "label"]
        for start in (0, *(body.index(f"\n{m}\n") + 1 for m in "2ab"))
    ]
    renamed = {
        MODULE: path,
        CITATION: citation,
        SHARE: product,
        DEFINITION: definition,
        "CAD": "NZD",
    }

    def translate(value):
        text = yaml.safe_dump(value, sort_keys=False, allow_unicode=True, width=9999)
        for old, new in renamed.items():
            text = text.replace(old, new)
        return yaml.safe_load(text)

    def run(payload, test_cases, **options):
        return ci(
            translate(payload),
            translate(test_cases),
            body,
            citation=citation,
            path=path,
            metadata={"publisher_spans": marks},
            **options,
        )

    assert run(module(), cases()) == (set(), [])
    assert run(module(), cases(), named=False) == ({FORMULA_CHECK}, [])


WRONG = {
    "360 for 365": (
        {"year_days": "360"},
        {"share": lambda y, n: Fraction(y * n, 360)},
    ),
    "the count left out": (
        {"share": "yearly_amount / year_days"},
        {"share": lambda y, n: Fraction(y, 365)},
    ),
    "all days": ({"count": "len(day_of_person)"}, {"count": len}),
    "a row rule that takes every day": (
        {"day": "kite_flown_on_day or not kite_flown_on_day"},
        {"count": len},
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
}


@pytest.mark.parametrize("wrong", WRONG)
def test_a_wrong_module_is_refused_even_by_its_own_cases(ci, wrong):
    written, expected = WRONG[wrong]
    test_cases = cases(**expected)
    if "takes every day" in wrong:
        test_cases[-1] = day_case(False, counted=True)
    checks, failed = ci(module(**written), test_cases)
    # Every case passes in the engine, so the check itself has to refuse.
    assert failed == []
    assert FORMULA_CHECK in checks


@pytest.mark.parametrize("wrong", ["360 for 365", "the count left out", "all days"])
def test_a_wrong_module_is_refused_by_the_right_cases(ci, wrong):
    checks, failed = ci(module(**WRONG[wrong][0]), cases())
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
    payload = module(share="base_amount * counted_days / year_days")
    base = rule(
        "base_amount", "Person", "Money", "yearly_amount", "definition", DEFINITION
    )
    payload["rules"].append(base | {"unit": "CAD"})
    elsewhere = {
        "name": "base",
        "period": PERIOD,
        "input": {YEARLY: 10},
        "output": {f"{MODULE}#base_amount": 10},
    }
    assert ci(payload, [*cases(), elsewhere]) == ({FORMULA_CHECK}, [])
    beside = cases()
    for case in beside[: len(ROWS)]:
        case["output"][f"{MODULE}#base_amount"] = case["input"][YEARLY]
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
