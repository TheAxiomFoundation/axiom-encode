"""A month test period of a module with no `period:` rule survives staging.

In local batches the encoder wrote `period: 2026-06` for a parameter-only
module whose version starts on 2026-06-01. Staging rewrote the month to the
string `2026-06-01`, and the validator then refused the case as an unsupported
period shorthand. Staging no longer rewrites test periods, so the month stays
as written and the validator decides.
"""

import pytest
import yaml

from axiom_encode.cli import _rulespec_period_spec
from axiom_encode.harness.evals import _normalize_test_periods_to_effective_dates
from axiom_encode.harness.validator_pipeline import ValidatorPipeline

_PARAMETER_ONLY_MODULE = """format: rulespec/v1
rules:
  - name: response_deadline_days
    kind: parameter
    dtype: Integer
    versions:
      - effective_from: '{effective_from}'
        formula: |-
          10
"""

_MONTH_CASE = """- name: deadline_snapshot
  period: {period}
  input: {{}}
  output:
    response_deadline_days: 10
"""


def _coerce(period: object) -> dict:
    # Period coercion reads no pipeline state, so no engine or corpus is needed.
    return object.__new__(ValidatorPipeline)._coerce_rulespec_period(period)


def _staged_period(effective_from: str, period: str) -> object:
    staged = _normalize_test_periods_to_effective_dates(
        _MONTH_CASE.format(period=period),
        rulespec_content=_PARAMETER_ONLY_MODULE.format(effective_from=effective_from),
    )
    return yaml.safe_load(staged)[0]["period"]


@pytest.mark.parametrize("period", ["2026-06", "'2026-06'"])
def test_effective_month_stays_a_month_and_the_validator_accepts_it(period):
    staged = _staged_period("2026-06-01", period)

    assert staged == "2026-06"
    month = {"period_kind": "month", "start": "2026-06-01", "end": "2026-06-30"}
    assert _coerce(staged) == month
    assert _rulespec_period_spec(staged) == month


@pytest.mark.parametrize(
    ("effective_from", "period"),
    [("2026-06-15", "2026-06"), ("2026-06-01", "2026-07")],
)
def test_other_months_and_mid_month_dates_keep_the_model_period(effective_from, period):
    assert _staged_period(effective_from, period) == period
