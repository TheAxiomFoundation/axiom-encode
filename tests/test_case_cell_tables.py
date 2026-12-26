"""Rates and bounds that stand in a table read by a band number.

The encoder's prompt asks for this form for income bands. The law, the module and
the cases are made up; each set of cases expects what its own module gives, as
after a run of the engine without a finding.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from axiom_encode.harness import case_cell_reading as cells
from axiom_encode.harness.allocation_sentence import allocation_subject
from axiom_encode.harness.source_completeness import SourceStructureBranch
from axiom_encode.harness.validator_pipeline import ValidatorPipeline
from tests.case_cell_samples import (
    DUES,
    LOCAL,
    RATES,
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


def test_a_table_without_a_condition_is_read():
    # No `if` in the rule itself: only the band says which income it is.
    rates = {0: 0.0, **RATES}
    payload = module(dues="farm_income * dues_rate[dues_band]", rates=rates)
    tests = cases(incomes=(5001, 7000, 9000, 9001, 12000, 15000, 15001, 20000))
    assert findings(payload, tests)[0] == set()


def test_nothing_changes_without_a_passed_engine_run():
    assert findings(module(), cases(), passed=()) == ALL


@pytest.mark.parametrize(("step", "missing"), [(0, NONE), (1, ALL)])
def test_the_result_of_another_row_shows_nothing(step, missing):
    # One listed result makes the engine read the row for every result, so the
    # plain input counts only if the row repeats it.
    tests = cases()
    for case in tests:
        ((income, amount),) = case["input"].items()
        case["tables"] = {"Person": [{income: amount + step}]}
        dues = f"{LOCAL}#yearly_dues"
        case["output"][dues] = [case["output"][dues]]
    assert findings(module(), tests) == missing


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
    assert findings(module(rates=rates), cases(rates=rates))[0] == clauses


def test_a_missing_cell_stays_refused():
    # The engine can't run the cases of band 3, so they don't pass.
    rates = {1: 0.03, 2: 0.05}
    tests = cases(rates=rates)
    passed = [c for c in tests if c["output"][f"{LOCAL}#dues_band"] != 3]
    assert findings(module(rates=rates), tests, passed=passed)[0] == {4}
    # Nor would the reading find a rate if they were said to pass.
    assert findings(module(rates=rates), tests)[0] == {4}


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
    ],
)
def test_another_calculation_with_the_right_rate_stays_refused(result, amount):
    payload = module(dues=f"if dues_band == 0: flat_dues\nelse: {result}")
    assert findings(payload, cases(amount))[0] == {2, 3, 4}


def test_one_cell_for_every_band_stays_refused():
    payload = module(
        dues="if dues_band == 0: flat_dues\nelse: farm_income * dues_rate[2]"
    )
    assert findings(payload, cases(lambda i, b, r: i * 0.05))[0] == {2, 4}


def test_missing_cases_stay_missing():
    tests = cases(incomes=(3000, 5000, 5001, 7000, 9000, 15001, 20000))
    assert findings(module(), tests) == ({3}, {15000})
    assert findings(module(), cases(incomes=(3000, 7000, 12000, 20000))) == (
        set(),
        {5000, 9000, 15000},
    )


def test_an_expected_result_that_the_table_does_not_give_shows_nothing():
    # Such a case fails in the engine; the reading compares the result as well.
    assert findings(module(), cases(lambda i, b, r: i * r + 0.5))[0] == {2, 3, 4}


def reading(**changed):
    rule = {**table("dues_rate", RATES, "Rate"), **changed}
    band = derived("dues_band", "if farm_income <= 5000: 1\nelse: 2", "Integer")
    case = {"name": "one", "period": "2026", "input": {}, "output": {}}
    with cells.engine_passed_cases([case]):
        return cells.case_cell_reading(
            {"rules": [band, rule]},
            {"dues_band": band},
            {},
            run_cases=[case],
            cases=[case],
        )


def test_which_tables_are_read():
    start = {"effective_from": "2020-01-01"}
    assert reading().selectors == {"dues_rate": "dues_band"}
    for changed in (
        {"indexed_by": "household_size"},  # no rule of the module
        {"indexed_by": None},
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


def test_an_allocation_sentence_keeps_its_own_check():
    # Its owner asks for more than a reached formula (`allocation_sentence`).
    sentence = (
        "The expenses shall be allocated among the classes of income in accordance "
        "with regulations prescribed by the Secretary."
    )
    branch = SourceStructureBranch((), "formula-clause", "", sentence, 0, len(sentence))
    assert allocation_subject(sentence)
    assert (
        reading().formula_witnesses(branch, rule_names=(), asserted_by_rule={}) == set()
    )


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
            run_cases=[case],
            cases=[case],
        )
    assert read.rules["dues_band"]["versions"][0]["formula"] == (
        "if income <= dues_rate__1: 0 else: income * dues_rate[dues_band]"
    )


@pytest.mark.parametrize(
    ("leaf", "text", "rates", "numbers", "printed"),
    [
        ("a * r", "3 percent of a", {0.03}, [{0.03}], True),
        ("max(a, r)", "3 percent of a", {0.03}, [{0.03}], False),
        ("a * r * b", "3 percent of a", {0.03}, [{0.03}], False),
        ("a + b", "the sum of a and b", set(), [], True),
        ("a + b", "the greater of a and b", set(), [], False),
        (
            "(a - 40) * r",
            "3 percent of a in excess of 40",
            {0.03},
            [{40}, {0.03}],
            True,
        ),
        ("(a - 40) * r", "3 percent of a over 40", {0.03}, [{40}, {0.03}], False),
        ("max(0, a)", "the amount a", set(), [], True),
        ("max(1, a)", "the amount a", set(), [], False),
    ],
)
def test_the_result_holds_only_what_the_clause_prints(
    leaf, text, rates, numbers, printed
):
    run = SimpleNamespace(leaf=leaf, constant_environment={"r": 0.03})
    assert cells._is_printed_arithmetic(run, text, rates, numbers) is printed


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
