"""Rates and bounds that stand in a table read by a band number.

The encoder's prompt asks for this form for income bands. The law, the module and
the cases are made up; each set of cases expects what its own module gives, as
after a run of the engine without a finding.
"""

from __future__ import annotations

import copy
import dataclasses
import functools
import math
from types import SimpleNamespace

import pytest
import yaml

from axiom_encode.harness import case_cell_reading as cells
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.validator_pipeline import ValidatorPipeline
from tests.case_cell_samples import (
    AMOUNT,
    CITATION,
    DUES,
    LOCAL,
    RATES,
    SOURCE,
    TOPS,
    cases,
    derived,
    findings,
    module,
    table,
)

ALL = {2, 3, 4}, {5000, 9000, 15000}
NONE = set(), set()


@pytest.mark.parametrize(
    "dues",
    [DUES, "if dues_band == 0: flat_dues\nelse: dues_rate[dues_band] * farm_income"],
)
def test_a_right_table_is_read(dues):
    assert findings(module(dues=dues), cases()) == NONE


def test_the_flat_band_needs_its_flat_amount():
    # Without an `if`, a zero rate stands for the $40 of the first band. The three
    # printed rates are shown, but no case on $5,000 gives the $40.
    rates = {0: 0.0, **RATES}
    tests = cases(rates=rates)
    for case in tests:
        if case["output"][f"{LOCAL}#dues_band"] == 0:
            case["output"][f"{LOCAL}#yearly_dues"] = 0
    payload = module(dues="farm_income * dues_rate[dues_band]", rates=rates)
    assert findings(payload, tests) == (set(), {5000})


def test_nothing_changes_without_a_passed_engine_run():
    assert findings(module(), cases(), passed=()) == ALL


@pytest.mark.parametrize("step", [0, 1, None])
def test_a_case_that_lists_a_result_shows_nothing(step):
    # One listed result makes the engine read a row for every result.
    tests = cases()
    for case in tests:
        ((income, amount),) = case["input"].items()
        if step is not None:
            case["tables"] = {"Person": [{income: amount + step}]}
        if step != 0:
            band = f"{LOCAL}#dues_band"
            case["output"][f"{LOCAL}#other_dues"] = [case["output"][band]]
    assert findings(module(), tests) == ALL


def test_the_rate_must_stand_on_the_income_of_the_band():
    payload = module(
        dues="if dues_band == 0: flat_dues\nelse: town_income * dues_rate[dues_band]"
    )
    payload["inputs"].append({"name": "town_income", **AMOUNT})
    tests = cases(lambda income, band, rate: 1000 * rate)
    for case in tests:
        case["input"][f"{LOCAL}#input.town_income"] = 1000
    assert findings(payload, tests) == ({2, 3, 4}, {9000, 15000})


def test_a_rule_that_rounds_its_result_is_not_read():
    payload = module()
    payload["units"] = [{"name": "USD", "kind": "currency", "minor_units": 2}]
    payload["rules"][0]["rounding"] = "half_up"
    assert findings(payload, cases()) == ALL


def test_a_band_number_is_no_amount():
    # The law prints $0 for the first band, whose number is 0. The rule gives $40.
    free = SOURCE.replace("is $40;", "is $0;")
    assert findings(module(), cases(), source=free) == (set(), {5000})


def test_only_the_modules_own_targets_count():
    other = "us:statutes/77/7/a"
    tests = cases()
    for case in tests:
        ((_income, amount),) = case["input"].items()
        case["input"] = {f"{other}#input.farm_income": amount}
    assert findings(module(), tests) == ALL
    tests = cases()
    for case in tests:
        case["output"][f"{other}#dues_band"] = case["output"].pop(f"{LOCAL}#dues_band")
    assert findings(module(), tests) == ALL


@pytest.mark.parametrize("top", ["15000", "dues_top[2]"])
def test_an_edge_needs_the_rate_of_its_own_clause(top):
    # $15,000 belongs to the clause with 5 percent. The band of that case is right,
    # and $12,000 shows the 5 percent, but on the edge the rule takes 7.
    dues = (
        f"if dues_band == 0: flat_dues\nelse: if farm_income >= {top}: "
        "farm_income * dues_rate[3]\nelse: farm_income * dues_rate[dues_band]"
    )
    tests = cases()
    for case in tests:
        if case["name"] == "income 15000":
            case["output"][f"{LOCAL}#yearly_dues"] = 1050
    assert findings(module(dues=dues), tests) == (set(), {15000})


def two_years(second, years=(2025, 2026)):
    payload = module()
    rate = next(rule for rule in payload["rules"] if rule["name"] == "dues_rate")
    rate["versions"] = [
        {
            "effective_from": "2025-01-01",
            "effective_to": "2025-12-31",
            "values": dict(RATES),
        },
        {"effective_from": "2026-01-01", "values": dict(second)},
    ]
    tests = []
    for year in years:
        for case in cases(rates=RATES if year == 2025 else second):
            case["name"] += f" in {year}"
            case["period"] |= {"start": f"{year}-01-01", "end": f"{year}-12-31"}
            tests.append(case)
    return payload, tests


def test_each_version_needs_its_own_case():
    wrong = {**RATES, 2: 0.07}
    assert findings(*two_years(RATES)) == NONE
    # The right rate of 2025 doesn't cover the wrong one of 2026.
    assert findings(*two_years(wrong)) == ({3}, {15000})
    assert findings(*two_years(wrong, years=(2025,))) == ALL
    assert findings(*two_years(RATES, years=(2026,))) == ALL
    payload, tests = two_years(RATES)
    tests = [case for case in tests if case["name"] != "income 9000 in 2025"]
    assert findings(payload, tests) == (set(), {9000})


@pytest.mark.parametrize(
    ("shape", "missing"),
    [
        (["dues_band"], NONE),
        (["dues_band", "year"], ALL),
        ([], ALL),
        ({"name": "dues_band"}, ALL),
        ([["dues_band"]], ALL),
    ],
)
def test_the_shapes_of_an_index(shape, missing):
    payload = module()
    for rule in payload["rules"]:
        if "indexed_by" in rule:
            rule["indexed_by"] = copy.deepcopy(shape)
    assert findings(payload, cases()) == missing


def test_a_case_that_the_engine_refused_shows_nothing():
    tests = cases()
    passed = [case for case in tests if case["name"] != "income 7000"]
    # 5,001 and 9,000 still show band 1.
    assert findings(module(), tests, passed=passed) == NONE
    passed = [c for c in tests if c["output"][f"{LOCAL}#dues_band"] != 1]
    assert findings(module(), tests, passed=passed) == ({2}, {9000})


@pytest.mark.parametrize(
    ("rates", "clauses"),
    [
        ({1: 0.03, 2: 0.07, 3: 0.07}, {3}),  # the rate of the next band
        ({1: 0.05, 2: 0.03, 3: 0.07}, {2, 3}),  # two bands swapped
        ({1: 0.03, 2: 0.05, 3: 0.04}, {4}),
        ({1: 0.03, 2: 0.05, 3: 3}, {4}),  # the band's own number as the rate
    ],
)
def test_a_wrong_cell_stays_refused(rates, clauses):
    missing = findings(module(rates=rates), cases(rates=rates))
    # The edge that belongs to a wrong clause stays open too.
    assert missing == (clauses, {TOPS[c - 1] for c in clauses if c - 1 in TOPS})


def test_a_missing_cell_stays_refused():
    # The engine can't run the cases of band 3, so they don't pass.
    rates = {1: 0.03, 2: 0.05}
    tests = cases(rates=rates)
    passed = [c for c in tests if c["output"][f"{LOCAL}#dues_band"] != 3]
    assert findings(module(rates=rates), tests, passed=passed) == ({4}, set())
    # Nor would the reading find a rate if they were said to pass.
    assert findings(module(rates=rates), tests) == ({4}, set())


@pytest.mark.parametrize(
    ("changed", "expected"),
    [
        ({"below": (1,)}, (set(), {9000})),
        ({"below": (0, 1, 2)}, (set(), {5000, 9000, 15000})),
        ({"skip": 2}, ({3, 4}, {15000})),
    ],
)
def test_a_wrong_band_stays_refused(changed, expected):
    assert findings(module(**changed), cases(**changed)) == expected


@pytest.mark.parametrize(
    ("result", "amount"),
    [
        ("farm_income + dues_rate[dues_band]", lambda i, b, r: i + r),
        ("farm_income * dues_rate[dues_band] + 1", lambda i, b, r: i * r + 1),
        ("farm_income * dues_rate[dues_band] / 12", lambda i, b, r: i * r / 12),
        ("farm_income * dues_rate[dues_band] + farm_income", lambda i, b, r: i * r + i),
        ("farm_income * dues_rate[dues_band] - flat_dues", lambda i, b, r: i * r - 40),
        (
            "farm_income * dues_rate[dues_band] * dues_rate[dues_band]",
            lambda i, b, r: i * r * r,
        ),
        ("farm_income * farm_income * dues_rate[dues_band]", lambda i, b, r: i * i * r),
        ("-(farm_income * dues_rate[dues_band])", lambda i, b, r: -i * r),
        (
            "floor(farm_income * dues_rate[dues_band])",
            lambda i, b, r: math.floor(i * r),
        ),
        ("ceil(farm_income * dues_rate[dues_band])", lambda i, b, r: math.ceil(i * r)),
        ("max(0, farm_income * dues_rate[dues_band])", lambda i, b, r: i * r),
        ("max(0, farm_income) * dues_rate[dues_band]", lambda i, b, r: i * r),
        (
            "(farm_income + flat_dues) * dues_rate[dues_band]",
            lambda i, b, r: (i + 40) * r,
        ),
    ],
)
def test_another_calculation_with_the_right_rate_stays_refused(result, amount):
    payload = module(dues=f"if dues_band == 0: flat_dues\nelse: {result}")
    # Only $5,000 belongs to the flat band, which the rule has right.
    assert findings(payload, cases(amount)) == ({2, 3, 4}, {9000, 15000})


def test_one_cell_for_every_band_stays_refused():
    payload = module(
        dues="if dues_band == 0: flat_dues\nelse: farm_income * dues_rate[2]"
    )
    assert findings(payload, cases(lambda i, b, r: i * 0.05)) == ({2, 4}, {9000})


def test_missing_cases_stay_missing():
    tests = cases(incomes=(3000, 5000, 5001, 7000, 9000, 15001, 20000))
    assert findings(module(), tests) == ({3}, {15000})
    assert findings(module(), cases(incomes=(3000, 7000, 12000, 20000))) == (
        set(),
        {5000, 9000, 15000},
    )


def test_an_expected_result_that_the_table_does_not_give_shows_nothing():
    # Such a case fails in the engine; the reading compares the result as well.
    wrong = cases(lambda i, b, r: i * r + 0.5)
    assert findings(module(), wrong) == ({2, 3, 4}, {9000, 15000})


def reading(**changed):
    rule = {**table("dues_rate", RATES, "Rate"), **changed}
    band = derived("dues_band", "if farm_income <= 5000: 1\nelse: 2", "Integer")
    case = {"name": "one", "period": "2026", "input": {}, "output": {}}
    with cells.engine_passed_cases([case]):
        return cells.case_cell_reading(
            {"rules": [band, rule]},
            {"dues_band": band},
            {},
            module=LOCAL,
            source=SOURCE,
            run_cases=[case],
            cases=[case],
        )


@pytest.mark.parametrize(
    ("source", "edge", "holder"),
    [
        (SOURCE, 5000, ("flat", (40,))),
        (SOURCE, 9000, ("rate", (0.03,))),
        (SOURCE, 7000, None),
        # The same edge in two schedules.
        (f"{SOURCE} (c) Town dues (1) not more than $5,000, is $70;", 5000, None),
        ("If the dues are less than $10, the dues shall be $10.", 10, ("edge", (10,))),
        ("If the dues are less than $10, the dues shall be $12.", 10, None),
        (
            "If the dues are not more than $10, the dues shall be $12.",
            10,
            ("flat", (12,)),
        ),
    ],
)
def test_which_clause_holds_an_edge(source, edge, holder):
    extract = functools.partial(
        vp.extract_typed_numeric_inventory_occurrences_from_text,
        profile=vp._numeric_profile_for_citation_path(CITATION),
    )
    read = dataclasses.replace(reading(), source=source)
    stated = read._owner(edge, extract)
    assert (stated and (stated.kind, stated.numbers)) == holder


def test_which_tables_are_read():
    start = {"effective_from": "2020-01-01"}
    assert reading().selectors == {"dues_rate": "dues_band"}
    for changed in (
        {"indexed_by": "household_size"},  # no rule of the module
        {"indexed_by": None},
        {"indexed_by": ["dues_band", "year"]},
        {"indexed_by": {"name": "dues_band"}},
        {"kind": "derived"},
        {"rounding": {"to": 1}},
        {"versions": []},
        {"versions": [{**start, "formula": "0.03"}]},
        {"versions": [{**start, "values": {1: {1: 0.03}}}]},
        {"versions": [{**start, "values": {"1": 0.03}}]},
        {"versions": [{**start, "values": {1: True}}]},
        # A band that one version lacks could borrow the other version's cell.
        {
            "versions": [
                {**start, "values": RATES},
                {"effective_from": "2024-01-01", "values": {1: 0.04}},
            ]
        },
    ):
        assert reading(**changed) is None, changed


def test_a_cell_never_takes_a_name_that_exists():
    rate, band = table("dues_rate", RATES, "Rate"), derived("dues_band", "1", "Integer")
    case = {"name": "one", "period": "2026", "input": {}, "output": {}}
    for other in (derived("dues_rate__1", "2"), rate):
        with cells.engine_passed_cases([case]):
            assert (
                cells.case_cell_reading(
                    {"rules": [band, rate, other]},
                    {"dues_band": band},
                    {},
                    module=LOCAL,
                    source=SOURCE,
                    run_cases=[case],
                    cases=[case],
                )
                is None
            )


def test_a_fixed_index_is_named_and_the_band_waits_for_its_case():
    formula = "if income <= dues_rate[1]: 0 else: income * dues_rate[dues_band]"
    band = derived("dues_band", formula, "Integer")
    case = {"name": "one", "period": "2026", "input": {}, "output": {}}
    with cells.engine_passed_cases([case]):
        read = cells.case_cell_reading(
            {"rules": [band, table("dues_rate", RATES, "Rate")]},
            {"dues_band": band},
            {},
            module=LOCAL,
            source=SOURCE,
            run_cases=[case],
            cases=[case],
        )
    assert read.rules["dues_band"]["versions"][0]["formula"] == (
        "if income <= dues_rate__1: 0 else: income * dues_rate[dues_band]"
    )


def test_only_a_plain_index_is_replaced():
    def cell(name, index):
        return f"{name}__{index}" if index == "1" else None

    replaced = cells._replace_cells
    assert replaced("a * rate[1] + rate[1]", {"rate"}, cell) == "a * rate__1 + rate__1"
    assert replaced("a * other[1]", {"rate"}, cell) == "a * other[1]"
    for text in ("a * rate[2]", "a * rate[n + 1]", "a * rate[max(1, n)]"):
        assert replaced(text, {"rate"}, cell) is None


def test_the_pipeline_notes_the_cases_that_pass(tmp_path):
    root = tmp_path / "repos" / "rulespec-us" / "us"
    root.mkdir(parents=True)
    pipeline = ValidatorPipeline(
        policy_repo_path=root,
        axiom_rules_path=tmp_path / "missing-rules-engine",
        enable_oracles=False,
        local_corpus_release=None,
    )
    pipeline._axiom_rules_binary = lambda: tmp_path / "missing-rules-engine"
    pipeline._rulespec_companion_input_entities = lambda *_args: {}

    def run(*, case, **_kwargs):
        bad = case["name"] == "bad"
        answer = {"kind": "scalar", "value": {"kind": "integer", "value": 5}}
        return (None, ["refused"]) if bad else ({derived_rule["id"]: answer}, [])

    pipeline._run_rulespec_derived_test_case = run
    derived_rule = {
        "name": "eligible",
        "id": "us:policies/example/rules#eligible",
        "entity": "Household",
        "versions": [{"effective_from": "2020-01-01"}],
    }

    def case(name, expected=5):
        output = {"us:policies/example/rules#eligible": expected}
        return {"name": name, "period": "2026-01", "input": {}, "output": output}

    good, bad, wrong = case("good"), case("bad"), case("wrong", 6)
    issues = pipeline._run_rulespec_test_cases(
        rules_file=root / "policies/example/rules.yaml",
        compiled_path=tmp_path / "compiled.json",
        compiled_payload={"program": {"derived": [derived_rule], "parameters": []}},
        cases=[good, bad, "no case", wrong, {"name": "no period", "output": {}}],
    )
    assert "refused" in issues
    assert not any("`good`" in issue for issue in issues)
    assert any("`wrong`" in issue for issue in issues)
    assert [id(c) for c in pipeline._passed_companion_cases] == [id(good)]


def test_the_pipeline_hands_the_passed_cases_to_the_check(tmp_path):
    root = tmp_path / "rulespec-us" / "us"
    rules_file = root / "statutes/99/9998/b.yaml"
    rules_file.parent.mkdir(parents=True)
    payload = module()
    del payload["module"]  # No law text is looked up here.
    rules_file.write_text(yaml.safe_dump(payload, sort_keys=False))
    rules_file.with_suffix(".test.yaml").write_text(yaml.safe_dump(cases()))
    pipeline = ValidatorPipeline(
        policy_repo_path=root,
        axiom_rules_path=tmp_path / "missing-rules-engine",
        enable_oracles=False,
        local_corpus_release=None,
        require_complete_source_unit=True,
        source_text=SOURCE,
        source_citation_path=CITATION,
    )
    compiled = SimpleNamespace(returncode=0, stdout="", stderr="")
    pipeline._compile_rulespec_to_artifact = lambda *_args: (compiled, {"program": {}})
    for texts in ("_source", "_numeric_source", "_proof_source"):
        setattr(pipeline, f"{texts}_texts_for_rulespec_content", lambda *_a, **_k: {})
    pipeline._companion_test_payload_issues = lambda *_args, **_kwargs: []
    seen = []

    def run(*, cases, **_kwargs):
        pipeline._passed_companion_cases = cases[1:]
        return []

    def check(_content, *, test_cases, **_kwargs):
        seen.append((test_cases, cells._ENGINE_PASSED_CASES.get()))
        return []

    pipeline._run_rulespec_test_cases = run
    pipeline._complete_source_unit_issues = check
    pipeline._run_rulespec_ci_impl(rules_file)
    ((tests, passed),) = seen
    assert len(tests) == 10
    assert passed == {id(case) for case in tests[1:]}
    assert not cells._ENGINE_PASSED_CASES.get()
