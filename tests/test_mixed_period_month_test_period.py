"""A month test of a Month rule survives staging in a module that also has Day rules.

In the 0.2.2416 batches the encoder wrote `period: 2026-10` for cases that
assert only `period: Month` rules. The module's first rule was a `Day` rule, so
staging took the day treatment for every case and rewrote the month to the
string `2026-10-01`. The validator then refused the case as an unsupported
period shorthand (6 units refused for this alone). The model output was a valid
month; the case now follows the period of the rules that it asserts.
"""

import pytest
import yaml

from axiom_encode.cli import _rulespec_period_spec
from axiom_encode.harness.evals import (
    _case_period_granularity,
    _extract_rulespec_rule_periods,
    _normalize_test_periods_to_effective_dates,
)
from axiom_encode.harness.validator_pipeline import ValidatorPipeline

_MIXED_MODULE = """format: rulespec/v1
rules:
  - name: ending_event_today
    kind: derived
    entity: Person
    dtype: Judgment
    period: Day
    versions:
      - effective_from: '{effective_from}'
        formula: input.dies_today
  - name: termination_effective_this_month
    kind: derived
    entity: Person
    dtype: Judgment
    period: Month
    versions:
      - effective_from: '{effective_from}'
        formula: input.month_after_end
"""

_PREFIX = "us:policies/ssa/poms/si/00501.150/block-7#"


def _case(period: str, *outputs: str) -> str:
    return yaml.safe_dump(
        [
            {
                "name": "case",
                "period": period,
                "input": {f"{_PREFIX}input.month_after_end": True},
                "output": {f"{_PREFIX}{name}": "holds" for name in outputs},
            }
        ],
        sort_keys=False,
    )


def _staged_period(period: str, *outputs: str, effective_from="2026-10-01"):
    staged = _normalize_test_periods_to_effective_dates(
        _case(period, *outputs),
        rulespec_content=_MIXED_MODULE.format(effective_from=effective_from),
    )
    return yaml.safe_load(staged)[0]["period"]


def _coerce(period: object) -> dict:
    return object.__new__(ValidatorPipeline)._coerce_rulespec_period(period)


def test_month_case_of_a_month_rule_stays_a_month_and_the_validator_accepts_it():
    staged = _staged_period("2026-10", "termination_effective_this_month")

    assert staged == "2026-10"
    month = {"period_kind": "month", "start": "2026-10-01", "end": "2026-10-31"}
    assert _coerce(staged) == month
    assert _rulespec_period_spec(staged) == month


def test_day_rule_case_keeps_the_earlier_behavior():
    # A month is not a period of a Day rule; the case stays refused as before.
    assert _staged_period("2026-10", "ending_event_today") == "2026-10-01"


def test_case_that_mixes_day_and_month_outputs_keeps_the_earlier_behavior():
    assert (
        _staged_period(
            "2026-10", "ending_event_today", "termination_effective_this_month"
        )
        == "2026-10-01"
    )


def test_day_mapping_of_a_day_rule_is_unchanged():
    day = {
        "period_kind": "custom",
        "name": "day",
        "start": "2026-10-15",
        "end": "2026-10-15",
    }
    staged = _normalize_test_periods_to_effective_dates(
        yaml.safe_dump(
            [
                {
                    "name": "case",
                    "period": day,
                    "input": {},
                    "output": {f"{_PREFIX}ending_event_today": "holds"},
                }
            ],
            sort_keys=False,
        ),
        rulespec_content=_MIXED_MODULE.format(effective_from="2026-10-01"),
    )
    assert yaml.safe_load(staged)[0]["period"] == day


def test_output_named_by_an_unknown_rule_keeps_the_module_granularity():
    rule_periods = _extract_rulespec_rule_periods(
        _MIXED_MODULE.format(effective_from="2026-10-01")
    )
    assert rule_periods == {
        "ending_event_today": "Day",
        "termination_effective_this_month": "Month",
    }
    case = {"output": {"us:policies/other#imported_rule": "holds"}}
    assert _case_period_granularity(case, "Day", rule_periods) == "Day"


@pytest.mark.parametrize("granularity", [None, "Year", "Month", "Week"])
def test_modules_without_local_month_outputs_keep_their_granularity(granularity):
    case = {"output": {"x": 1}}
    assert _case_period_granularity(case, granularity, {}) == granularity
