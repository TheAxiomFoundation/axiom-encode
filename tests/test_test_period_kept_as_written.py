"""Staging keeps each companion test period as the model wrote it.

Staging used to rewrite test periods from the module's first declared
`period:` and its effective date. On the stored traces every rewrite turned a
period that the validator accepts into one that it refuses (for example a
`YYYY-MM` of a Month rule in a module whose first rule is a Day rule became
the string `'2026-10-01'`), and none made a refused period valid. The period
now stays as written, and the validator decides. Each case below pins both:
the staged period equals the model's, and the validator outcome for it.
"""

from datetime import date

import pytest
import yaml

from axiom_encode.harness.evals import _normalize_test_periods_to_effective_dates
from axiom_encode.harness.validator_pipeline import ValidatorPipeline


def _module(*rules: tuple[str, str], effective_from: str = "2026-10-01") -> str:
    body = "".join(
        f"""  - name: {name}
    kind: derived
    entity: Person
    dtype: Judgment
    period: {period}
    versions:
      - effective_from: '{effective_from}'
        formula: input.fact
"""
        for name, period in rules
    )
    return "format: rulespec/v1\nrules:\n" + body


def _staged_period(module: str, period_yaml: str, output: str) -> object:
    test = (
        f"- name: case\n  period: {period_yaml}\n  input:\n    input.fact: true\n"
        f"  output:\n    {output}: holds\n"
    )
    staged = _normalize_test_periods_to_effective_dates(test, rulespec_content=module)
    return yaml.safe_load(staged)[0]["period"]


def _accepted(period: object) -> bool:
    try:
        object.__new__(ValidatorPipeline)._coerce_rulespec_period(period)
    except ValueError:
        return False
    return True


DAY_THEN_MONTH = _module(("ending_event_today", "Day"), ("ends_this_month", "Month"))


@pytest.mark.parametrize(
    ("module", "period_yaml", "output", "kept", "accepted"),
    [
        # Month rule in a module whose first rule is a Day rule (the 0.2.2416 units).
        (DAY_THEN_MONTH, "2026-10", "us:x#ends_this_month", "2026-10", True),
        # Imported output named like a local Month rule.
        (DAY_THEN_MONTH, "2026-10", "us:other#ends_this_month", "2026-10", True),
        # Year-first module, unquoted day: stays a day (one-day period).
        (
            _module(("annual_flag", "Year"), ("monthly_flag", "Month")),
            "2026-10-20",
            "us:x#monthly_flag",
            date(2026, 10, 20),
            True,
        ),
        # Week-first module, ISO week shorthand: kept, and the validator refuses it.
        (
            _module(("weekly_flag", "Week"), ("monthly_flag", "Month")),
            "2026-W42",
            "us:x#monthly_flag",
            "2026-W42",
            False,
        ),
        # Month-first module, quoted day on a Day output: kept and refused.
        (
            _module(("ends_this_month", "Month"), ("ending_event_today", "Day")),
            "'2026-10-15'",
            "us:x#ending_event_today",
            "2026-10-15",
            False,
        ),
        # A quoted first-of-month day written by the model is not repaired.
        (DAY_THEN_MONTH, "'2026-10-01'", "us:x#ends_this_month", "2026-10-01", False),
        # Same in a Month-only module: it used to become an accepted `2023-10`;
        # now the validator's message names what the model wrote.
        (
            _module(("ends_this_month", "Month"), effective_from="2023-10-01"),
            "'2023-10-01'",
            "us:x#ends_this_month",
            "2023-10-01",
            False,
        ),
        # Year module, bare year in the effective year: kept (used to become the
        # effective day), and the validator refuses a bare year.
        (_module(("annual_flag", "Year")), "2026", "us:x#annual_flag", 2026, False),
        (_module(("annual_flag", "Year")), "'2026'", "us:x#annual_flag", "2026", False),
        # A later bare year is kept too (used to become `2027-01-01`).
        (_module(("annual_flag", "Year")), "2027", "us:x#annual_flag", 2027, False),
    ],
)
def test_staged_period_is_the_model_period(module, period_yaml, output, kept, accepted):
    staged = _staged_period(module, period_yaml, output)

    assert staged == kept
    assert _accepted(staged) is accepted


def test_month_before_a_mid_month_effective_date_is_kept():
    module = _module(("ends_this_month", "Month"), effective_from="2018-12-03")
    assert _staged_period(module, "2018-12", "us:x#ends_this_month") == "2018-12"


@pytest.mark.parametrize("granularity", ["Month", "Day", "Year"])
def test_missing_period_is_not_filled_in(granularity):
    # A Month module used to get the effective month, others the effective day.
    module = _module(("flag", granularity))
    staged = _normalize_test_periods_to_effective_dates(
        "- name: case\n  input:\n    input.fact: true\n  output:\n    us:x#flag: holds\n",
        rulespec_content=module,
    )
    assert "period" not in yaml.safe_load(staged)[0]


def test_misindented_period_mapping_is_still_repaired():
    module = _module(("annual_flag", "Year"))
    staged = _normalize_test_periods_to_effective_dates(
        "- name: case\n  period:\n    period_kind: tax_year\n    start: '2026-01-01'\n"
        "  end: '2026-12-31'\n  input: {}\n  output:\n    annual_flag: holds\n",
        rulespec_content=module,
    )
    case = yaml.safe_load(staged)[0]
    assert case["period"] == {
        "period_kind": "tax_year",
        "start": "2026-01-01",
        "end": "2026-12-31",
    }
    assert "end" not in case
