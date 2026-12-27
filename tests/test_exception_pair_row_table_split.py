"""Independent rows of one table case supply paired exception evidence.

A row-ordered case asserts one value per row of its one table. When every
asserted rule reads only its own row, row k is the one-row case with that row,
so two rows that differ in one input form a pair. Every other shape keeps the
old refusal.
"""

from __future__ import annotations

import copy
import functools

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.validator_pipeline import (
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    numeric_value_is_grounded,
)

CITATION = "nz/statute/act/synthetic/section/1"
REFERENCE = "nz:statutes/act/synthetic/section/1#"
OUTPUT = "payment_is_payable"
SOURCE = "(1) The payment is payable unless an exemption applies."
EXTRACT = functools.partial(
    extract_typed_numeric_inventory_occurrences_from_text, profile="en-US"
)
EXEMPT = REFERENCE + "input.exemption_applies"
RESIDENT = REFERENCE + "input.resident"
PERIOD = {
    "period_kind": "custom",
    "name": "day",
    "start": "2026-01-01",
    "end": "2026-01-01",
}


def _payload(formula="not exemption_applies"):
    return {
        "format": "rulespec/v1",
        "module": {"source_verification": {"corpus_citation_path": CITATION}},
        "inputs": [
            {
                "name": "exemption_applies",
                "entity": "Payment",
                "dtype": "Boolean",
                "period": "Day",
            },
            {
                "name": "resident",
                "entity": "Payment",
                "dtype": "Boolean",
                "period": "Day",
            },
        ],
        "rules": [
            {
                "name": OUTPUT,
                "kind": "derived",
                "entity": "Payment",
                "dtype": "Judgment",
                "period": "Day",
                "source": CITATION + "(1)",
                "versions": [{"formula": formula}],
            }
        ],
    }


def _table_case(rows, values, *, entity="Payment"):
    return {
        "name": "rows",
        "period": dict(PERIOD),
        "input": {},
        "tables": {entity: [dict(row) for row in rows]},
        "output": {REFERENCE + OUTPUT: list(values)},
    }


def _paired_issues(cases, *, payload=None):
    result = sc.analyze_complete_source_unit(
        yaml.safe_dump(_payload() if payload is None else payload),
        SOURCE,
        corpus_citation_path=CITATION,
        test_cases=cases,
        extract_numeric_occurrences=EXTRACT,
        extract_named_scalars=extract_named_scalar_occurrences,
        numeric_value_is_grounded=numeric_value_is_grounded,
    )
    return [
        issue for issue in result.issues if "require paired positive/blocking" in issue
    ]


def _one_row_cases(rows, values):
    return [
        {
            "name": f"row_{index}",
            "period": dict(PERIOD),
            "input": {},
            "tables": {"Payment": [dict(row)]},
            "output": {REFERENCE + OUTPUT: [value]},
        }
        for index, (row, value) in enumerate(zip(rows, values))
    ]


PAIR_ROWS = [{EXEMPT: False}, {EXEMPT: True}]
PAIR_VALUES = ["holds", "not_holds"]


def test_two_independent_rows_of_one_table_supply_the_pair():
    case = _table_case(PAIR_ROWS, PAIR_VALUES)
    untouched = copy.deepcopy(case)

    assert _paired_issues(_one_row_cases(PAIR_ROWS, PAIR_VALUES)[:1])
    assert not _paired_issues(_one_row_cases(PAIR_ROWS, PAIR_VALUES))
    assert not _paired_issues([case])
    assert case == untouched


def test_a_pair_inside_a_longer_table_is_found():
    rows = [
        {EXEMPT: False, RESIDENT: True},
        {EXEMPT: True, RESIDENT: False},
        {EXEMPT: True, RESIDENT: True},
    ]
    payload = _payload("not exemption_applies or not resident")
    values = ["holds", "holds", "not_holds"]

    assert not _paired_issues([_table_case(rows, values)], payload=payload)


def test_a_row_identity_key_does_not_count_as_an_input():
    rows = [{"id": "a", EXEMPT: False}, {"id": "b", EXEMPT: True}]

    assert not _paired_issues([_table_case(rows, PAIR_VALUES)])


def test_rows_that_differ_in_two_inputs_still_fail():
    rows = [{EXEMPT: False, RESIDENT: True}, {EXEMPT: True, RESIDENT: False}]
    payload = _payload("not exemption_applies and resident")

    issues = _paired_issues([_table_case(rows, PAIR_VALUES)], payload=payload)
    assert issues


def test_equal_row_outputs_still_fail():
    assert _paired_issues([_table_case(PAIR_ROWS, ["holds", "holds"])])


@pytest.mark.parametrize(
    "values",
    [["holds"], ["holds", "not_holds", "holds"], ["holds", None], ["holds", ["x"]]],
)
def test_a_list_that_does_not_give_one_plain_value_per_row_still_fails(values):
    assert _paired_issues([_table_case(PAIR_ROWS, values)])


def test_two_tables_still_fail():
    case = _table_case(PAIR_ROWS, PAIR_VALUES)
    case["tables"]["Household"] = [{}]

    assert _paired_issues([case])


def test_flat_input_beside_the_table_still_fails():
    case = _table_case(PAIR_ROWS, PAIR_VALUES)
    case["input"] = {RESIDENT: True}

    assert _paired_issues([case])


def test_a_table_of_another_entity_still_fails():
    case = _table_case(PAIR_ROWS, PAIR_VALUES, entity="Person")

    assert _paired_issues([case])


@pytest.mark.parametrize(
    "formula",
    [
        # Aggregates read every row of the table.
        "not exemption_applies and count_where(payments, exemption_applies) < 2",
        "not exemption_applies and sum(payments.amount) >= 0",
        "not exemption_applies and len(payments) > 0",
        # A relation read or an imported path leaves the row.
        "not exemption_applies and household.resident",
        "not exemption_applies and household->resident",
        "not exemption_applies and other/module/resident",
        # A name that is not declared is not proven to be a row fact.
        "not exemption_applies and undeclared_fact",
    ],
)
def test_a_rule_that_reads_beyond_its_row_still_fails(formula):
    payload = _payload(formula)

    assert _paired_issues([_table_case(PAIR_ROWS, PAIR_VALUES)], payload=payload)


def test_an_input_of_another_entity_still_fails():
    payload = _payload("not exemption_applies and resident")
    payload["inputs"][1]["entity"] = "Household"
    rows = [{EXEMPT: False, RESIDENT: True}, {EXEMPT: True, RESIDENT: True}]

    assert _paired_issues([_table_case(rows, PAIR_VALUES)], payload=payload)


def test_a_helper_rule_that_sums_rows_still_fails():
    payload = _payload("not exemption_applies and payment_count_is_small")
    payload["rules"].append(
        {
            "name": "payment_count_is_small",
            "kind": "derived",
            "entity": "Payment",
            "dtype": "Boolean",
            "period": "Day",
            "versions": [{"formula": "count_where(payments, resident) < 2"}],
        }
    )

    assert _paired_issues([_table_case(PAIR_ROWS, PAIR_VALUES)], payload=payload)


def test_a_helper_rule_of_another_entity_still_fails():
    payload = _payload("not exemption_applies and household_is_resident")
    payload["rules"].append(
        {
            "name": "household_is_resident",
            "kind": "derived",
            "entity": "Household",
            "dtype": "Boolean",
            "period": "Day",
            "versions": [{"formula": "true"}],
        }
    )

    assert _paired_issues([_table_case(PAIR_ROWS, PAIR_VALUES)], payload=payload)


def test_a_same_entity_helper_and_a_parameter_keep_the_row_proof():
    payload = _payload("not exemption_applies and payment_is_large")
    payload["inputs"].append(
        {"name": "amount", "entity": "Payment", "dtype": "Money", "period": "Day"}
    )
    payload["rules"].extend(
        [
            {
                "name": "payment_is_large",
                "kind": "derived",
                "entity": "Payment",
                "dtype": "Boolean",
                "period": "Day",
                "versions": [{"formula": "max(amount, 0) >= minimum_amount"}],
            },
            {
                "name": "minimum_amount",
                "kind": "parameter",
                "dtype": "Money",
                "versions": [{"effective_from": "2000-01-01", "formula": "10"}],
            },
        ]
    )
    amount = REFERENCE + "input.amount"
    rows = [{EXEMPT: False, amount: 50}, {EXEMPT: True, amount: 50}]

    assert sc._rule_reads_only_its_row(
        OUTPUT,
        "Payment",
        local_rules={rule["name"]: rule for rule in payload["rules"]},
        input_declarations={item["name"]: item for item in payload["inputs"]},
        parameter_rules={"minimum_amount": payload["rules"][-1]},
    )
    principal = {rule["name"]: rule for rule in payload["rules"]}
    case = _table_case(rows, PAIR_VALUES)
    _views, _originals, split = sc._exception_row_witness_views(
        principal,
        {OUTPUT: [case]},
        local_rules=principal,
        input_declarations={item["name"]: item for item in payload["inputs"]},
        parameter_rules={"minimum_amount": payload["rules"][-1]},
        module_imports_nothing=True,
    )
    assert split == {id(case)}

    inline = _payload("not exemption_applies and amount >= 10")
    inline["inputs"].append(payload["inputs"][-1])
    assert not _paired_issues([case], payload=inline)


def test_the_row_proof_refuses_a_cycle_free_unknown_and_untokenized_formula():
    declarations = {
        "exemption_applies": {"name": "exemption_applies", "entity": "Payment"}
    }

    def proof(formula, kind="derived"):
        rule = {
            "name": OUTPUT,
            "kind": kind,
            "entity": "Payment",
            "versions": [{"formula": formula}],
        }
        return sc._rule_reads_only_its_row(
            OUTPUT,
            "Payment",
            local_rules={OUTPUT: rule},
            input_declarations=declarations,
            parameter_rules={},
        )

    assert proof("not exemption_applies")
    assert proof("if exemption_applies: 0 else: 1")
    assert not proof("not exemption_applies", kind="derived_relation")
    assert not proof("exemption_applies ? 1")
    assert not proof("x = exemption_applies")
    assert not proof("unknown_call(exemption_applies)")
    assert not proof('"unterminated')


def test_split_rows_are_distinct_pair_identities():
    payload = _payload("not exemption_applies or not resident")
    rows = [
        {EXEMPT: False, RESIDENT: True},
        {EXEMPT: True, RESIDENT: True},
        {EXEMPT: True, RESIDENT: False},
    ]
    case = _table_case(rows, ["holds", "not_holds", "holds"])
    principal = {rule["name"]: rule for rule in payload["rules"]}
    views, originals, split = sc._exception_row_witness_views(
        principal,
        {OUTPUT: [case]},
        local_rules=principal,
        input_declarations={item["name"]: item for item in payload["inputs"]},
        parameter_rules={},
        module_imports_nothing=True,
    )

    assert split == {id(case)}
    assert len(views[OUTPUT]) == 3
    assert len(set(originals.values())) == 3
    assert all(originals[id(view)] == id(view) for view in views[OUTPUT])


DECLARATIONS = {
    "exemption_applies": {"name": "exemption_applies", "entity": "Payment"},
    "resident": {"name": "resident", "entity": "Payment"},
    "household_size": {"name": "household_size", "entity": "Household"},
}


def _rules(formula, *, kind="derived", entity="Payment", extra=()):
    rules = {
        OUTPUT: {
            "name": OUTPUT,
            "kind": kind,
            "entity": entity,
            "versions": [{"formula": formula}],
        }
    }
    for rule in extra:
        rules[rule["name"]] = rule
    return rules


CONSTANT = {"kind": "parameter", "versions": [{"formula": "10"}]}


def _proof(rules, *, parameters=()):
    return sc._rule_reads_only_its_row(
        OUTPUT,
        "Payment",
        local_rules=rules,
        input_declarations=DECLARATIONS,
        parameter_rules={name: CONSTANT for name in parameters},
    )


@pytest.mark.parametrize(
    "formula",
    [
        "not exemption_applies",
        "if exemption_applies: 0 else: max(1, 2)",
        "not exemption_applies and limit_table[resident]",
    ],
)
def test_the_row_proof_accepts_row_facts_parameters_and_scalar_calls(formula):
    assert _proof(_rules(formula), parameters=("limit_table",))


@pytest.mark.parametrize(
    "formula",
    [
        # Every name below is declared, so only the named guard can refuse.
        "not exemption_applies and sum(resident) > 0",
        "not exemption_applies and count_where(resident, exemption_applies) < 2",
        "not exemption_applies and len(resident) > 0",
        "not exemption_applies and resident.exemption_applies",
        "not exemption_applies and resident->exemption_applies",
        "not exemption_applies and statutes/other/resident",
        "not exemption_applies and household_size > 2",
        "not exemption_applies and undeclared_fact",
        "exemption_applies ? 1",
    ],
)
def test_the_row_proof_refuses_reads_beyond_the_row(formula):
    assert not _proof(_rules(formula))


def test_the_row_proof_refuses_other_rule_kinds_entities_and_empty_rules():
    assert not _proof(_rules("not exemption_applies", kind="derived_relation"))
    assert not _proof(_rules("not exemption_applies", entity="Household"))
    rules = _rules("true")
    rules[OUTPUT]["versions"] = [{"effective_from": "2026-01-01"}]
    assert not _proof(rules)
    assert not _proof({})


@pytest.mark.parametrize(
    ("helper_entity", "helper_formula", "accepted"),
    [
        ("Payment", "resident", True),
        ("Payment", "sum(resident) > 0", False),
        ("Payment", "undeclared_fact", False),
        ("Household", "true", False),
    ],
)
def test_the_row_proof_follows_local_helper_rules(
    helper_entity, helper_formula, accepted
):
    helper = {
        "name": "helper",
        "kind": "derived",
        "entity": helper_entity,
        "versions": [{"formula": helper_formula}],
    }
    rules = _rules("not exemption_applies and helper", extra=(helper,))
    assert _proof(rules) is accepted


def _split(case, formula="not exemption_applies"):
    rules = _rules(formula)
    return sc._row_local_table_rows(
        case,
        principal_rules=rules,
        local_rules=rules,
        input_declarations=DECLARATIONS,
        parameter_rules={},
        module_imports_nothing=True,
    )


def test_the_splitter_gives_one_case_per_row():
    case = _table_case(PAIR_ROWS, PAIR_VALUES)
    rows = _split(case)

    assert [row["tables"] for row in rows] == [
        {"Payment": [PAIR_ROWS[0]]},
        {"Payment": [PAIR_ROWS[1]]},
    ]
    assert [row["output"] for row in rows] == [
        {REFERENCE + OUTPUT: ["holds"]},
        {REFERENCE + OUTPUT: ["not_holds"]},
    ]
    assert all(row["period"] == case["period"] for row in rows)


def _bad_shapes():
    flat = _table_case(PAIR_ROWS, PAIR_VALUES)
    flat["input"] = {RESIDENT: True}
    two_tables = _table_case(PAIR_ROWS, PAIR_VALUES)
    two_tables["tables"]["Household"] = [{}]
    not_rows = _table_case(PAIR_ROWS, PAIR_VALUES)
    not_rows["tables"]["Payment"] = [{EXEMPT: False}, "row"]
    foreign = _table_case(PAIR_ROWS, PAIR_VALUES)
    foreign["output"] = {REFERENCE + "other_output": PAIR_VALUES}
    no_output = _table_case(PAIR_ROWS, PAIR_VALUES)
    no_output["output"] = {}
    scalar = _table_case(PAIR_ROWS, PAIR_VALUES)
    scalar["output"] = {REFERENCE + OUTPUT: "holds"}
    return {
        "flat_input": flat,
        "two_tables": two_tables,
        "row_not_a_mapping": not_rows,
        "output_not_a_principal_rule": foreign,
        "no_output": no_output,
        "scalar_output": scalar,
        "one_row": _table_case(PAIR_ROWS[:1], PAIR_VALUES[:1]),
        "short_list": _table_case(PAIR_ROWS, PAIR_VALUES[:1]),
        "null_value": _table_case(PAIR_ROWS, ["holds", None]),
        "nested_value": _table_case(PAIR_ROWS, ["holds", ["not_holds"]]),
        "other_entity": _table_case(PAIR_ROWS, PAIR_VALUES, entity="Person"),
    }


@pytest.mark.parametrize("shape", sorted(_bad_shapes()))
def test_the_splitter_refuses_every_other_shape(shape):
    assert _split(_bad_shapes()[shape]) is None


def test_the_splitter_refuses_a_rule_that_reads_beyond_its_row():
    assert _split(_table_case(PAIR_ROWS, PAIR_VALUES), "sum(resident) > 0") is None


def test_a_split_table_without_a_pair_is_not_called_row_ordered():
    issues = _paired_issues([_table_case(PAIR_ROWS, ["holds", "holds"])])
    assert issues
    assert "Row-ordered outputs" not in " ".join(issues)

    unsplit = _table_case(PAIR_ROWS, ["holds", "holds"])
    unsplit["input"] = {RESIDENT: True}
    assert "Row-ordered outputs" in " ".join(_paired_issues([unsplit]))


def test_the_splitter_refuses_an_output_of_a_local_rule_that_is_not_principal():
    helper = {
        "name": "helper",
        "kind": "derived",
        "entity": "Payment",
        "versions": [{"formula": "resident"}],
    }
    local = _rules("not exemption_applies", extra=(helper,))
    case = _table_case(PAIR_ROWS, PAIR_VALUES)
    case["output"] = {REFERENCE + "helper": PAIR_VALUES}

    assert (
        sc._row_local_table_rows(
            case,
            principal_rules=_rules("not exemption_applies"),
            local_rules=local,
            input_declarations=DECLARATIONS,
            parameter_rules={},
            module_imports_nothing=True,
        )
        is None
    )


def test_the_row_proof_resolves_a_local_rule_before_an_input_of_that_name():
    shadow = {
        "name": "resident",
        "kind": "derived",
        "entity": "Household",
        "versions": [{"formula": "true"}],
    }
    assert not _proof(_rules("not exemption_applies and resident", extra=(shadow,)))


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ({}, True),
        ({"imports": None}, True),
        ({"imports": []}, True),
        ({"imports": ["nz:statutes/other#something_else"]}, False),
        ({"imports": "nz:statutes/other"}, False),
        ({"imports": [{"from": "x"}]}, False),
        ({"rules": [{"name": "a", "kind": "derived"}]}, True),
        ({"rules": "a"}, False),
        ({"rules": ["a"]}, False),
        ({"rules": [{"name": "s", "kind": "source_relation"}]}, False),
        ({"rules": [{"name": "s", "source_relation": {"type": "sets"}}]}, False),
    ],
)
def test_module_imports_nothing(payload, expected):
    assert sc._module_imports_nothing(payload) is expected


def test_the_splitter_needs_a_module_that_imports_nothing():
    rules = _rules("not exemption_applies")
    assert (
        sc._row_local_table_rows(
            _table_case(PAIR_ROWS, PAIR_VALUES),
            principal_rules=rules,
            local_rules=rules,
            input_declarations=DECLARATIONS,
            parameter_rules={},
        )
        is None
    )


@pytest.mark.parametrize(
    "parameter",
    [
        {"kind": "parameter", "versions": [{"formula": "10"}]},
        {"kind": "parameter", "versions": [{"formula": "1 / 3"}]},
        {"kind": "parameter", "versions": [{"formula": '"A"'}]},
        {"kind": "parameter", "versions": [{"values": {"1": 10, "2": 20}}]},
    ],
)
def test_a_constant_parameter_keeps_the_row_proof(parameter):
    rules = _rules("not exemption_applies and limit > 0")
    assert sc._rule_reads_only_its_row(
        OUTPUT,
        "Payment",
        local_rules=rules,
        input_declarations=DECLARATIONS,
        parameter_rules={"limit": parameter},
    )


@pytest.mark.parametrize(
    "parameter",
    [
        # The engine reads these as derived rules.
        {"kind": "parameter", "entity": "Payment", "versions": [{"formula": "10"}]},
        {"kind": "parameter", "versions": [{"formula": "count_where(p, q) < 2"}]},
        {"kind": "parameter", "versions": [{"formula": "other_limit"}]},
        {"kind": "parameter", "versions": [{"effective_from": "2026-01-01"}]},
        {"kind": "parameter", "versions": []},
        {"kind": "parameter"},
    ],
)
def test_a_computed_parameter_gives_no_row_proof(parameter):
    rules = _rules("not exemption_applies and limit > 0")
    assert not sc._rule_reads_only_its_row(
        OUTPUT,
        "Payment",
        local_rules=rules,
        input_declarations=DECLARATIONS,
        parameter_rules={"limit": parameter},
    )


@pytest.mark.parametrize(
    "ids",
    [
        ({"id": "a"}, {"id": "a"}),
        ({"entity_id": "a"}, {"entity_id": "a"}),
        ({"payment_id": "a"}, {"payment_id": "a"}),
        # The runner takes entity_id, then id, then payment_id.
        ({"id": "a"}, {"payment_id": "a"}),
        ({"entity_id": "a", "id": "x"}, {"entity_id": "a", "id": "y"}),
        # A stated id equal to the id the runner makes for another row (the
        # runners count rows from 1).
        ({}, {"id": "payment-1"}),
        ({"id": "payment-2"}, {}),
        ({}, {"payment_id": "payment-1"}),
    ],
)
def test_rows_with_one_runner_id_are_not_split(ids):
    rows = [{**ids[0], EXEMPT: False}, {**ids[1], EXEMPT: True}]

    assert _split(_table_case(rows, PAIR_VALUES)) is None
    assert _paired_issues([_table_case(rows, PAIR_VALUES)])


def test_any_import_in_the_module_stops_the_split_end_to_end():
    # The engine merges every rule of an imported module, so even an import of
    # another name could bring a rule named `resident`.
    payload = _payload("not exemption_applies and resident")
    payload["imports"] = ["nz:statutes/other#something_else"]
    rows = [{EXEMPT: False, RESIDENT: True}, {EXEMPT: True, RESIDENT: True}]

    assert not _paired_issues(
        [_table_case(rows, PAIR_VALUES)],
        payload=_payload("not exemption_applies and resident"),
    )
    assert _paired_issues([_table_case(rows, PAIR_VALUES)], payload=payload)


@pytest.mark.parametrize(
    "rows",
    [
        [{}, {}],
        [{"id": "payment-1"}, {}],
        [{"id": "a"}, {"id": "b"}],
        [{"entity_id": "a", "id": "x"}, {"entity_id": "b", "id": "x"}],
    ],
)
def test_rows_with_distinct_runner_ids_are_split(rows):
    rows = [{**row, EXEMPT: index == 1} for index, row in enumerate(rows)]
    assert _split(_table_case(rows, PAIR_VALUES)) is not None


@pytest.mark.parametrize("entity", ["Payment", "TaxUnit", "Tax-Unit", "SPMUnit"])
@pytest.mark.parametrize(
    "row",
    [{}, {"id": "a"}, {"entity_id": "b", "id": "c"}, {"tax_unit_id": "d"}],
)
def test_runner_row_ids_cover_both_runners(entity, row):
    from axiom_encode import cli
    from axiom_encode.harness import validator_pipeline

    ids = sc._runner_row_entity_ids(entity, row, 3)
    assert cli._rulespec_table_row_entity_id(entity, row, 3) in ids
    runner = validator_pipeline.ValidatorPipeline.__new__(
        validator_pipeline.ValidatorPipeline
    )
    assert runner._rulespec_table_row_entity_id(entity, row, 3) in ids


def test_a_sets_relation_in_the_module_stops_the_split_end_to_end():
    # A `sets` relation replaces the principal's formula after lowering, so
    # the formula the proof reads is not the one the engine runs.
    payload = _payload("not exemption_applies")
    payload["rules"].append(
        {
            "name": "payable_set",
            "kind": "source_relation",
            "source_relation": {
                "type": "sets",
                "target": f"{REFERENCE}{OUTPUT}",
                "value": f"{REFERENCE}other_rule",
            },
        }
    )
    rows = [{EXEMPT: False}, {EXEMPT: True}]

    assert not _paired_issues([_table_case(rows, PAIR_VALUES)])
    assert _paired_issues([_table_case(rows, PAIR_VALUES)], payload=payload)


def test_a_triple_quote_in_a_formula_gives_no_row_proof():
    assert not _proof(_rules('not exemption_applies """'))


@pytest.mark.parametrize(
    ("last", "refused"),
    [
        ("if exemption_applies: false else: resident", False),
        ("resident", True),
        ("if exemption_applies: resident else: false", True),
    ],
)
def test_rows_of_an_ended_version_need_the_effect_in_the_last_one(last, refused):
    right = "if exemption_applies: false else: resident"
    payload = _payload()
    payload["rules"][0]["versions"] = [
        {"effective_from": "2020-01-01", "formula": right},
        {"effective_from": "2026-06-01", "formula": last},
    ]
    rows = [{EXEMPT: False, RESIDENT: True}, {EXEMPT: True, RESIDENT: True}]
    case = _table_case(rows, ["holds", "not_holds"])
    assert bool(_paired_issues([case], payload=payload)) is refused
