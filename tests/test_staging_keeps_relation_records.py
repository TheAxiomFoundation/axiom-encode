"""Staging keeps relation and table member records, and String outputs, as written.

`_normalize_test_case_value` collapses a one-key mapping to its value, to unwrap
entity-shaped values such as `{child: true}`. Applied to a list of relation
member records (`- '#input.amount': 80`) it dropped the field name and left
`[80]`; a later artifact repair then attached the value to an inferred input.
List items that are mappings are now never collapsed, and a field that names no
input is refused by a typed check. A quoted `'93'` or `"1,000"` asserted for a
`dtype: String` output became a number; it now stays as the model wrote it.
"""

from pathlib import Path

import pytest
import yaml

from axiom_encode.harness.evals import (
    _normalize_test_case_value,
    _normalize_test_periods_to_effective_dates,
)
from axiom_encode.harness.validator_pipeline import (
    CHECK_RELATION_RECORD_FIELD_NOT_INPUT,
    _input_names_from_mapping,
    find_relation_record_field_issues,
)

P = "us-xx:policies/x/block-1#"
RULESPEC_PATH = Path("generated/runner/policies/x/block-1.yaml")

_MODULE = """format: rulespec/v1
rules:
  - name: notice_code
    kind: derived
    entity: Household
    dtype: String
    period: Month
    versions:
      - effective_from: '2026-01-01'
        formula: '"93"'
  - name: total_resources
    kind: derived
    entity: Household
    dtype: Money
    period: Month
    versions:
      - effective_from: '2026-01-01'
        formula: sum(countable_resources, input.resource_value)
"""


def _staged(case: dict, *, raw_text: str | None = None) -> dict:
    staged = _normalize_test_periods_to_effective_dates(
        raw_text or yaml.safe_dump([case], sort_keys=False),
        rulespec_content=_MODULE,
        rulespec_path=RULESPEC_PATH,
    )
    return yaml.safe_load(staged)[0]


def test_one_key_relation_records_keep_their_input_names():
    records = [{f"{P}input.resource_value": 600}, {f"{P}input.resource_value": 900}]
    case = {
        "name": "case",
        "period": "2026-01",
        "input": {f"{P}relation.countable_resources": records},
        "output": {f"{P}total_resources": 1500},
    }

    staged = _staged(case)

    assert staged["input"][f"{P}relation.countable_resources"] == records
    assert _input_names_from_mapping(staged["input"]) == {"resource_value"}


def test_record_values_are_still_normalized():
    assert _normalize_test_case_value([{f"{P}input.amount": "350"}]) == [
        {f"{P}input.amount": 350}
    ]


@pytest.mark.parametrize(
    "record",
    [
        {"child": 2},  # bare key
        {f"{P}imput.amount": 2},  # misspelled input reference
        {"amount": 2},
    ],
)
def test_one_key_list_items_are_never_collapsed(record):
    assert _normalize_test_case_value([record]) == [record]


def test_table_records_keep_their_input_names():
    table = {"Asset": [{f"{P}input.paper_bond_series": "Other"}]}
    assert _normalize_test_case_value(table) == table


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        # Entity-shaped and period-keyed wrappers (not list items) still unwrap.
        ({"child": True}, True),
        ({"2026": 100}, 100),
        ({"values": {"2026": 7}}, 7),
    ],
)
def test_wrappers_are_still_unwrapped(value, expected):
    assert _normalize_test_case_value(value) == expected


def _issues(records: list[dict], *, tables: bool = False) -> list:
    key = f"{P}relation.countable_resources"
    case = (
        {"name": "case", "tables": {"Asset": records}}
        if tables
        else {"name": "case", "input": {key: records}}
    )
    return find_relation_record_field_issues(_MODULE, [case])


@pytest.mark.parametrize(
    "field",
    [
        f"{P}child",
        f"{P}imput.resource_value",
        # The fragment contains `input.` but does not start with it.
        f"{P}member_input.resource_value",
    ],
)
def test_record_field_that_names_no_input_is_refused(field):
    issues = _issues([{field: 600}])

    assert len(issues) == 1
    assert issues[0].check == CHECK_RELATION_RECORD_FIELD_NOT_INPUT.id
    assert field in str(issues[0])
    assert "#input.<name>" in str(issues[0])


def test_one_bad_field_among_good_ones_is_refused():
    issues = _issues([{f"{P}input.resource_value": 600, f"{P}amount": 1}])

    assert len(issues) == 1
    assert f"`{P}amount`" in str(issues[0])


def test_table_record_field_is_checked_too():
    assert len(_issues([{f"{P}amount": 1}], tables=True)) == 1


@pytest.mark.parametrize(
    "record",
    [
        {f"{P}input.resource_value": 600},
        {"input.resource_value": 600, "id": "m1"},
        {"entity_id": "m1", f"{P}relation.owners": []},
    ],
)
def test_valid_record_fields_pass(record):
    assert _issues([record]) == []


@pytest.mark.parametrize(
    "field",
    [
        # The engine refuses a dataset input that names a derived rule
        # (`DerivedRuleDatasetInput`), so a referenced rule is refused here.
        f"{P}total_resources",
        # A rule of another module with a local rule's name.
        "us-xx:policies/other/block-9#total_resources",
    ],
)
def test_rule_name_in_a_member_record_is_refused(field):
    assert len(_issues([{field: 5}])) == 1


@pytest.mark.parametrize(
    ("table", "id_key"),
    [("Person", "person_id"), ("TaxUnit", "tax_unit_id"), ("Asset", "asset_id")],
)
def test_table_row_entity_id_key_passes(table, id_key):
    case = {"name": "case", "tables": {table: [{id_key: "r1", f"{P}input.x": 1}]}}
    assert find_relation_record_field_issues(_MODULE, [case]) == []


@pytest.mark.parametrize(
    "field", ["snap_member_is_elderly_or_disabled", "child", "total_resources"]
)
def test_bare_friendly_field_is_left_to_the_test_runner(field):
    # The runner refuses a bare friendly name in a module with legal ids and
    # names the exact legal id (the real-engine test
    # test_rulespec_ci_rejects_repo_backed_friendly_relation_child_input_keys
    # pins that message); in a module without legal ids it binds the name.
    assert _issues([{field: True}]) == []


def test_repo_backed_friendly_relation_child_key_reaches_the_runner_refusal():
    # The case of the real-engine test, without the engine: the static
    # companion checks must not refuse it first, so the runner's message
    # ("must use an absolute legal RuleSpec id", with the exact id) is shown.
    from axiom_encode.harness.validator_pipeline import ValidatorPipeline

    module = """format: rulespec/v1
module:
  summary: 7 USC 2012(j) defines SNAP elderly or disabled household members.
rules:
  - name: member_of_household
    kind: data_relation
    data_relation:
      arity: 2
      arguments: [Person, Household]
  - name: snap_household_has_elderly_or_disabled_member
    kind: derived
    entity: Household
    dtype: Judgment
    period: Month
    versions:
      - effective_from: '2025-10-01'
        formula: count_where(member_of_household, snap_member_is_elderly_or_disabled) > 0
"""
    case = {
        "name": "base",
        "period": "2026-01",
        "input": {
            "us:statutes/7/2012/j#relation.member_of_household": [
                {"snap_member_is_elderly_or_disabled": True}
            ]
        },
        "output": {
            "us:statutes/7/2012/j#snap_household_has_elderly_or_disabled_member": "holds"
        },
    }
    issues = object.__new__(ValidatorPipeline)._companion_test_payload_issues(
        module,
        [case],
        rules_file=Path("us/statutes/7/2012/j.yaml"),
        strict_layout_checks=False,
    )
    assert not any(
        getattr(issue, "check", None) == CHECK_RELATION_RECORD_FIELD_NOT_INPUT.id
        for issue in issues
    )


def test_table_row_id_keys_are_the_runner_keys():
    from axiom_encode.harness.validator_pipeline import (
        ValidatorPipeline,
        _table_row_id_keys,
    )

    pipeline = object.__new__(ValidatorPipeline)
    for entity in ("Person", "TaxUnit", "SnapUnit", "Asset"):
        assert f"{pipeline._snake_case(entity)}_id" in _table_row_id_keys(entity)


def test_string_output_keeps_the_model_scalar():
    case = {
        "name": "case",
        "period": "2026-01",
        "input": {},
        "output": {f"{P}notice_code": "93", f"{P}total_resources": "1500"},
    }

    staged = _staged(case)

    assert staged["output"][f"{P}notice_code"] == "93"
    # A non-String output is normalized as before.
    assert staged["output"][f"{P}total_resources"] == 1500


def test_string_output_keeps_its_thousands_separator():
    raw = (
        "- name: case\n  period: 2026-01\n  input: {}\n  output:\n"
        f"    {P}notice_code: '1,000'\n    {P}total_resources: 1,500\n"
    )

    staged = _staged({}, raw_text=raw)

    assert staged["output"][f"{P}notice_code"] == "1,000"
    assert staged["output"][f"{P}total_resources"] == 1500


def test_imported_output_with_a_local_string_name_is_normalized():
    other = "us-xx:policies/other/block-9#notice_code"
    case = {"name": "case", "period": "2026-01", "input": {}, "output": {other: "93"}}

    assert _staged(case)["output"][other] == 93


@pytest.mark.parametrize("key", ["notice_code", "#notice_code"])
def test_bare_local_string_output_keeps_the_model_scalar(key):
    case = {"name": "case", "period": "2026-01", "input": {}, "output": {key: "93"}}
    assert _staged(case)["output"][key] == "93"


def test_companion_payload_check_reports_the_typed_issue():
    from axiom_encode.harness.validator_pipeline import ValidatorPipeline

    pipeline = object.__new__(ValidatorPipeline)
    case = {
        "name": "case",
        "period": "2026-01",
        "input": {f"{P}relation.countable_resources": [{f"{P}amount": 600}]},
        "output": {f"{P}total_resources": 600},
    }
    issues = pipeline._companion_test_payload_issues(
        _MODULE,
        [case],
        rules_file=RULESPEC_PATH,
        strict_layout_checks=False,
    )
    assert any(
        getattr(issue, "check", None) == CHECK_RELATION_RECORD_FIELD_NOT_INPUT.id
        for issue in issues
    )


def test_string_output_of_a_legislation_module_keeps_the_model_scalar():
    uk_key = "uk:legislation/ukpga/2020/1/section/2#notice_code"
    staged = _normalize_test_periods_to_effective_dates(
        yaml.safe_dump(
            [
                {
                    "name": "case",
                    "period": "2026-01",
                    "input": {},
                    "output": {uk_key: "93"},
                }
            ],
            sort_keys=False,
        ),
        rulespec_content=_MODULE,
        rulespec_path=Path("generated/runner/legislation/ukpga/2020/1/section/2.yaml"),
    )
    assert yaml.safe_load(staged)[0]["output"][uk_key] == "93"


@pytest.mark.parametrize("row", [True, 80, "Other"])
def test_bare_relation_row_is_refused_with_the_typed_hint(row):
    issues = _issues([row])

    assert len(issues) == 1
    assert issues[0].check == CHECK_RELATION_RECORD_FIELD_NOT_INPUT.id
    assert "bare value" in str(issues[0])
    assert "#input.<name>" in str(issues[0])


def test_bare_table_row_is_refused():
    assert len(_issues([5], tables=True)) == 1


def test_bare_items_of_a_plain_list_input_are_not_member_rows():
    case = {"name": "case", "input": {f"{P}input.codes": ["a", "b"]}}
    assert find_relation_record_field_issues(_MODULE, [case]) == []


def test_staging_keeps_a_bare_relation_row_for_the_validator():
    # Staging neither wraps nor renames a bare row; the typed check refuses it.
    assert _normalize_test_case_value([True]) == [True]
