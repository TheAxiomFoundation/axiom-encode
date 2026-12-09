"""Staging keeps relation and table member records, and String outputs, as written.

`_normalize_test_case_value` collapses a one-key mapping to its value, to unwrap
entity-shaped values such as `{child: true}`. Applied to a list of relation
member records (`- '#input.amount': 80`) it dropped the input name and left
`[80]`, which the validator refuses ("relation item must be a mapping") or reads
as a missing input assignment. A quoted `'93'` asserted for a `dtype: String`
output became the integer 93.
"""

import pytest
import yaml

from axiom_encode.harness.evals import (
    _normalize_test_case_value,
    _normalize_test_periods_to_effective_dates,
)
from axiom_encode.harness.validator_pipeline import _input_names_from_mapping

P = "us-xx:policies/x/block-1#"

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


def _staged(case: dict) -> dict:
    staged = _normalize_test_periods_to_effective_dates(
        yaml.safe_dump([case], sort_keys=False), rulespec_content=_MODULE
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
    assert _normalize_test_case_value([{"input.flag": True}]) == [{"input.flag": True}]


def test_table_records_keep_their_input_names():
    table = {"Asset": [{f"{P}input.paper_bond_series": "Other"}]}
    assert _normalize_test_case_value(table) == table


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        # Entity-shaped and period-keyed wrappers are still unwrapped.
        ({"child": True}, True),
        ({"2026": 5}, 5),
        ([{"child": 2}], [2]),
        ({"values": {"2026": 7}}, 7),
    ],
)
def test_wrappers_are_still_unwrapped(value, expected):
    assert _normalize_test_case_value(value) == expected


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
