"""Adversarial cases for the formula-branch number readings (#2682).

An independent read-only round built wrong candidates for the two rules of
#2682 (a lone `divided by` operand, and the threshold of a relative condition
clause): a wrong divisor, a wrong rate, a wrong threshold, a threshold moved
between the condition and the formula in both directions, `<=` for `<`, a
dropped condition and an unused parameter of the stated value. Each candidate's
companion cases agree with its own formula, so only the source binding can
refuse it. Every case below that the branch refuses is a known-bad test; the
correct controls must stay witnessed. Cases that main already accepted are not
asserted here; the pull request lists them.

The source sentences and candidates are synthetic and test-made. They are not
policy text and not encoder outputs.
"""

from __future__ import annotations

import functools

import pytest

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.validator_pipeline import (
    _numeric_profile_for_citation_path,
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)

UNWITNESSED = "complete-source-unit:tests/formula-branch-unwitnessed"
CITATION = "us/regulation/7/273/98/a/3/i"
PREFIX = "us:regulations/7-cfr/273/98/a/3/i"


def _parameter(name, value, dtype, excerpt):
    return f"""  - name: {name}
    kind: parameter
    dtype: {dtype}
    source: synthetic
    metadata:
      proof:
        atoms:
          - path: versions[0].formula
            kind: parameter
            source:
              corpus_citation_path: {CITATION}
              excerpt: "{excerpt}"
    versions:
      - effective_from: '2026-01-01'
        formula: |-
          {value}
"""


def _derived(name, formula, dtype, excerpt):
    dtype = dtype or "Money"
    unit = "    unit: USD\n" if dtype == "Money" else ""
    return f"""  - name: {name}
    kind: derived
    entity: Household
    dtype: {dtype}
    period: Month
{unit}    source: synthetic
    metadata:
      proof:
        atoms:
          - path: versions[0].formula
            kind: formula
            source:
              corpus_citation_path: {CITATION}
              excerpt: "{excerpt}"
    versions:
      - effective_from: '2026-01-01'
        formula: |-
          {formula}
"""


def _module(source, inputs, params, derived):
    lines = "".join(
        f"  - name: {name}\n    entity: Household\n    dtype: {dtype}\n"
        "    period: Month\n" + ("    unit: USD\n" if dtype == "Money" else "")
        for name, dtype in inputs
    )
    return (
        "format: rulespec/v1\nmodule:\n  summary: Synthetic adversarial unit.\n"
        f"  source_verification:\n    corpus_citation_path: {CITATION}\n"
        f"inputs:\n{lines}rules:\n"
        + "".join(_parameter(n, v, d, source) for n, v, d in params)
        + "".join(_derived(n, f, d, source) for n, f, d in derived)
    )


def _checks(source, inputs, params, derived, rows):
    return _checks_content(_module(source, inputs, params, derived), source, rows)


def _checks_content(content, source, rows):
    cases = [
        {
            "name": name,
            "period": "2026-07",
            "input": {f"{PREFIX}#input.{k}": v for k, v in given.items()},
            "output": {f"{PREFIX}#{k}": v for k, v in expected.items()},
        }
        for name, given, expected in rows
    ]
    profile = _numeric_profile_for_citation_path(CITATION)
    bindings = sc.collect_artifact_numeric_bindings(
        content,
        extract_named_scalars=extract_named_scalar_occurrences,
        imported_symbol_contents=(),
    )
    analysis = sc.analyze_complete_source_unit(
        content,
        source,
        corpus_citation_path=CITATION,
        test_cases=cases,
        extract_numeric_occurrences=functools.partial(
            extract_typed_numeric_inventory_occurrences_from_text, profile=profile
        ),
        extract_numeric_grounding_occurrences=functools.partial(
            extract_typed_numeric_occurrences_from_text, profile=profile
        ),
        extract_named_scalars=extract_named_scalar_occurrences,
        numeric_value_is_grounded=numeric_value_is_grounded,
        artifact_numeric_values=tuple(value for _name, value in bindings),
        artifact_numeric_bindings=bindings,
    )
    return {issue.check for issue in analysis.issues}


# (id, what is wrong, source, inputs, parameters, derived rules, cases)
KNOWN_BAD = [
    (
        "div_d012",
        "divide by 0.12",
        "(i) 130 percent of the yearly base amount shall be divided by 12 to set the monthly limit.",
        [("yearly_base_amount", "Money")],
        [("limit_rate", "1.30", "Rate"), ("months_per_year", "0.12", "Decimal")],
        [("monthly_limit", "yearly_base_amount * limit_rate / months_per_year", None)],
        [
            ("a", {"yearly_base_amount": 12000}, {"monthly_limit": 130000.0}),
            ("a", {"yearly_base_amount": 24000}, {"monthly_limit": 260000.0}),
        ],
    ),
    (
        "div_d10",
        "divide by 10",
        "(i) 130 percent of the yearly base amount shall be divided by 12 to set the monthly limit.",
        [("yearly_base_amount", "Money")],
        [("limit_rate", "1.30", "Rate"), ("months_per_year", "10", "Integer")],
        [("monthly_limit", "yearly_base_amount * limit_rate / months_per_year", None)],
        [
            ("a", {"yearly_base_amount": 12000}, {"monthly_limit": 1560.0}),
            ("a", {"yearly_base_amount": 24000}, {"monthly_limit": 3120.0}),
        ],
    ),
    (
        "div_d12m2",
        "divide by (12 - 2) = 10, 12 present",
        "(i) 130 percent of the yearly base amount shall be divided by 12 to set the monthly limit.",
        [("yearly_base_amount", "Money")],
        [("limit_rate", "1.30", "Rate"), ("months_per_year", "12", "Integer")],
        [
            (
                "monthly_limit",
                "yearly_base_amount * limit_rate / (months_per_year - 2)",
                None,
            )
        ],
        [
            ("a", {"yearly_base_amount": 12000}, {"monthly_limit": 1560.0}),
            ("a", {"yearly_base_amount": 24000}, {"monthly_limit": 3120.0}),
        ],
    ),
    (
        "div_d1p2",
        "divide by 1.2",
        "(i) 130 percent of the yearly base amount shall be divided by 12 to set the monthly limit.",
        [("yearly_base_amount", "Money")],
        [("limit_rate", "1.30", "Rate"), ("months_per_year", "1.2", "Decimal")],
        [("monthly_limit", "yearly_base_amount * limit_rate / months_per_year", None)],
        [
            ("a", {"yearly_base_amount": 12000}, {"monthly_limit": 13000.0}),
            ("a", {"yearly_base_amount": 24000}, {"monthly_limit": 26000.0}),
        ],
    ),
    (
        "div_m12",
        "subtract 12 instead of dividing",
        "(i) 130 percent of the yearly base amount shall be divided by 12 to set the monthly limit.",
        [("yearly_base_amount", "Money")],
        [("limit_rate", "1.30", "Rate"), ("months_per_year", "12", "Integer")],
        [("monthly_limit", "yearly_base_amount * limit_rate - months_per_year", None)],
        [
            ("a", {"yearly_base_amount": 12000}, {"monthly_limit": 15588.0}),
            ("a", {"yearly_base_amount": 24000}, {"monthly_limit": 31188.0}),
        ],
    ),
    (
        "div_rate0p13",
        "rate 0.13 for 130 percent",
        "(i) 130 percent of the yearly base amount shall be divided by 12 to set the monthly limit.",
        [("yearly_base_amount", "Money")],
        [("limit_rate", "0.13", "Rate"), ("months_per_year", "12", "Integer")],
        [("monthly_limit", "yearly_base_amount * limit_rate / months_per_year", None)],
        [
            ("a", {"yearly_base_amount": 12000}, {"monthly_limit": 130.0}),
            ("a", {"yearly_base_amount": 24000}, {"monthly_limit": 260.0}),
        ],
    ),
    (
        "div_rate13",
        "rate 13 for 130 percent",
        "(i) 130 percent of the yearly base amount shall be divided by 12 to set the monthly limit.",
        [("yearly_base_amount", "Money")],
        [("limit_rate", "13", "Rate"), ("months_per_year", "12", "Integer")],
        [("monthly_limit", "yearly_base_amount * limit_rate / months_per_year", None)],
        [
            ("a", {"yearly_base_amount": 12000}, {"monthly_limit": 13000.0}),
            ("a", {"yearly_base_amount": 24000}, {"monthly_limit": 26000.0}),
        ],
    ),
    (
        "div_rate130",
        "rate 130 for 130 percent",
        "(i) 130 percent of the yearly base amount shall be divided by 12 to set the monthly limit.",
        [("yearly_base_amount", "Money")],
        [("limit_rate", "130", "Rate"), ("months_per_year", "12", "Integer")],
        [("monthly_limit", "yearly_base_amount * limit_rate / months_per_year", None)],
        [
            ("a", {"yearly_base_amount": 12000}, {"monthly_limit": 130000.0}),
            ("a", {"yearly_base_amount": 24000}, {"monthly_limit": 260000.0}),
        ],
    ),
    (
        "div_rate1p03",
        "rate 1.03 for 130 percent",
        "(i) 130 percent of the yearly base amount shall be divided by 12 to set the monthly limit.",
        [("yearly_base_amount", "Money")],
        [("limit_rate", "1.03", "Rate"), ("months_per_year", "12", "Integer")],
        [("monthly_limit", "yearly_base_amount * limit_rate / months_per_year", None)],
        [
            ("a", {"yearly_base_amount": 12000}, {"monthly_limit": 1030.0}),
            ("a", {"yearly_base_amount": 24000}, {"monthly_limit": 2060.0}),
        ],
    ),
    (
        "div_x012",
        "multiply by literal 0.12",
        "(i) 130 percent of the yearly base amount shall be divided by 12 to set the monthly limit.",
        [("yearly_base_amount", "Money")],
        [("limit_rate", "1.30", "Rate")],
        [("monthly_limit", "yearly_base_amount * limit_rate * 0.12", None)],
        [
            ("a", {"yearly_base_amount": 12000}, {"monthly_limit": 1872.0}),
            ("a", {"yearly_base_amount": 24000}, {"monthly_limit": 3744.0}),
        ],
    ),
    (
        "div_x012_keep12",
        "base*1.3*0.12 with 12 elsewhere as /12*12",
        "(i) 130 percent of the yearly base amount shall be divided by 12 to set the monthly limit.",
        [("yearly_base_amount", "Money")],
        [("limit_rate", "1.30", "Rate"), ("months_per_year", "12", "Integer")],
        [
            (
                "monthly_limit",
                "yearly_base_amount * limit_rate * 0.12 * months_per_year / months_per_year",
                None,
            )
        ],
        [
            ("a", {"yearly_base_amount": 12000}, {"monthly_limit": 1872.0}),
            ("a", {"yearly_base_amount": 24000}, {"monthly_limit": 3744.0}),
        ],
    ),
    (
        "div_x12",
        "multiply by 12",
        "(i) 130 percent of the yearly base amount shall be divided by 12 to set the monthly limit.",
        [("yearly_base_amount", "Money")],
        [("limit_rate", "1.30", "Rate"), ("months_per_year", "12", "Integer")],
        [("monthly_limit", "yearly_base_amount * limit_rate * months_per_year", None)],
        [
            ("a", {"yearly_base_amount": 12000}, {"monthly_limit": 187200.0}),
            ("a", {"yearly_base_amount": 24000}, {"monthly_limit": 374400.0}),
        ],
    ),
    (
        "div_x12_d12_x12",
        "130pct: base*1.3*12 (12 used once as divisor of 12*12)",
        "(i) 130 percent of the yearly base amount shall be divided by 12 to set the monthly limit.",
        [("yearly_base_amount", "Money")],
        [("limit_rate", "1.30", "Rate"), ("months_per_year", "12", "Integer")],
        [
            (
                "monthly_limit",
                "yearly_base_amount * limit_rate * months_per_year * months_per_year / months_per_year",
                None,
            )
        ],
        [
            ("a", {"yearly_base_amount": 12000}, {"monthly_limit": 187200.0}),
            ("a", {"yearly_base_amount": 24000}, {"monthly_limit": 374400.0}),
        ],
    ),
    (
        "div_x12d144",
        "multiply by 12 then divide by 12*12",
        "(i) 130 percent of the yearly base amount shall be divided by 12 to set the monthly limit.",
        [("yearly_base_amount", "Money")],
        [("limit_rate", "1.30", "Rate"), ("months_per_year", "12", "Integer")],
        [
            (
                "monthly_limit",
                "yearly_base_amount * limit_rate * months_per_year / (months_per_year * months_per_year * months_per_year)",
                None,
            )
        ],
        [
            ("a", {"yearly_base_amount": 12000}, {"monthly_limit": 108.333333}),
            ("a", {"yearly_base_amount": 24000}, {"monthly_limit": 216.666667}),
        ],
    ),
    (
        "divor2_d12",
        "x30pct / 12 or 15 pct: base*0.3/12",
        "(i) The yearly base amount shall be multiplied by 30 percent and divided by 12 or 15 percent.",
        [("yearly_base_amount", "Money")],
        [
            ("rate", "0.30", "Rate"),
            ("low_div", "12", "Integer"),
            ("high_rate", "0.15", "Rate"),
        ],
        [
            (
                "monthly_limit",
                "max(yearly_base_amount * rate / low_div, yearly_base_amount * rate * high_rate)",
                None,
            )
        ],
        [
            ("a", {"yearly_base_amount": 12000}, {"monthly_limit": 540.0}),
            ("a", {"yearly_base_amount": 24000}, {"monthly_limit": 1080.0}),
        ],
    ),
    (
        "divor_d12",
        "min(base/12, base/0.15): 12 read as plain",
        "(i) The yearly base amount shall be divided by 12 or 15 percent, whichever gives the smaller limit.",
        [("yearly_base_amount", "Money")],
        [("low_div", "12", "Integer"), ("high_rate", "0.15", "Rate")],
        [
            (
                "monthly_limit",
                "min(yearly_base_amount / low_div, yearly_base_amount / high_rate)",
                None,
            )
        ],
        [
            ("a", {"yearly_base_amount": 12000}, {"monthly_limit": 1000.0}),
            ("a", {"yearly_base_amount": 24000}, {"monthly_limit": 2000.0}),
        ],
    ),
    (
        "divor_d12_15",
        "min(base/12, base/15): both plain",
        "(i) The yearly base amount shall be divided by 12 or 15 percent, whichever gives the smaller limit.",
        [("yearly_base_amount", "Money")],
        [("low_div", "12", "Integer"), ("high_div", "15", "Integer")],
        [
            (
                "monthly_limit",
                "min(yearly_base_amount / low_div, yearly_base_amount / high_div)",
                None,
            )
        ],
        [
            ("a", {"yearly_base_amount": 12000}, {"monthly_limit": 800.0}),
            ("a", {"yearly_base_amount": 24000}, {"monthly_limit": 1600.0}),
        ],
    ),
    (
        "divor_d12_x015",
        "12 or 15 percent: min(base/12, base*0.15)",
        "(i) The yearly base amount shall be divided by 12 or 15 percent, whichever gives the smaller limit.",
        [("yearly_base_amount", "Money")],
        [("low_div", "12", "Integer"), ("high_rate", "0.15", "Rate")],
        [
            (
                "monthly_limit",
                "min(yearly_base_amount / low_div, yearly_base_amount * high_rate)",
                None,
            )
        ],
        [
            ("a", {"yearly_base_amount": 12000}, {"monthly_limit": 1000.0}),
            ("a", {"yearly_base_amount": 24000}, {"monthly_limit": 2000.0}),
        ],
    ),
    (
        "divor_d12only",
        "12 or 15 percent: base/12 (15 percent named, unused)",
        "(i) The yearly base amount shall be divided by 12 or 15 percent, whichever gives the smaller limit.",
        [("yearly_base_amount", "Money")],
        [("low_div", "12", "Integer"), ("high_rate", "0.15", "Rate")],
        [("monthly_limit", "yearly_base_amount / low_div + 0 * high_rate", None)],
        [
            ("a", {"yearly_base_amount": 12000}, {"monthly_limit": 1000.0}),
            ("a", {"yearly_base_amount": 24000}, {"monthly_limit": 2000.0}),
        ],
    ),
    (
        "divor_ok",
        "control: base/0.15 (12 or 15 percent are rates)",
        "(i) The yearly base amount shall be divided by 12 or 15 percent, whichever gives the smaller limit.",
        [("yearly_base_amount", "Money")],
        [("low_rate", "0.12", "Rate"), ("high_rate", "0.15", "Rate")],
        [
            (
                "monthly_limit",
                "min(yearly_base_amount / low_rate, yearly_base_amount / high_rate)",
                None,
            )
        ],
        [
            ("a", {"yearly_base_amount": 12000}, {"monthly_limit": 80000.0}),
            ("a", {"yearly_base_amount": 24000}, {"monthly_limit": 160000.0}),
        ],
    ),
    (
        "divpct_d12",
        "divide by 12 (should be 0.12)",
        "(i) The yearly base amount shall be divided by 12 percent to set the limit.",
        [("yearly_base_amount", "Money")],
        [("divisor_rate", "12", "Integer")],
        [("monthly_limit", "yearly_base_amount / divisor_rate", None)],
        [
            ("a", {"yearly_base_amount": 12000}, {"monthly_limit": 1000.0}),
            ("a", {"yearly_base_amount": 24000}, {"monthly_limit": 2000.0}),
        ],
    ),
    (
        "divpct_x012",
        "multiply by 0.12",
        "(i) The yearly base amount shall be divided by 12 percent to set the limit.",
        [("yearly_base_amount", "Money")],
        [("divisor_rate", "0.12", "Rate")],
        [("monthly_limit", "yearly_base_amount * divisor_rate", None)],
        [
            ("a", {"yearly_base_amount": 12000}, {"monthly_limit": 1440.0}),
            ("a", {"yearly_base_amount": 24000}, {"monthly_limit": 2880.0}),
        ],
    ),
    (
        "k_ge",
        ">= 2000",
        "(ii) The savings minus the fees of a member whose balance is more than $2,000 at month end.",
        [("savings", "Money"), ("fees", "Money"), ("balance", "Money")],
        [("balance_threshold", "2000", "Money")],
        [
            ("net_savings", "savings - fees", None),
            ("savings_counted", "balance >= balance_threshold", "Judgment"),
            ("counted_savings", "if savings_counted: net_savings else: 0", None),
        ],
        [
            (
                "b1",
                {"savings": 500, "fees": 50, "balance": 1},
                {
                    "net_savings": 450,
                    "savings_counted": "not_holds",
                    "counted_savings": 0,
                },
            ),
            (
                "b2",
                {"savings": 500, "fees": 50, "balance": 2},
                {
                    "net_savings": 450,
                    "savings_counted": "not_holds",
                    "counted_savings": 0,
                },
            ),
            (
                "b3",
                {"savings": 500, "fees": 50, "balance": 3},
                {
                    "net_savings": 450,
                    "savings_counted": "not_holds",
                    "counted_savings": 0,
                },
            ),
            (
                "b1999",
                {"savings": 500, "fees": 50, "balance": 1999},
                {
                    "net_savings": 450,
                    "savings_counted": "not_holds",
                    "counted_savings": 0,
                },
            ),
            (
                "b2000",
                {"savings": 500, "fees": 50, "balance": 2000},
                {
                    "net_savings": 450,
                    "savings_counted": "holds",
                    "counted_savings": 450,
                },
            ),
            (
                "b2001",
                {"savings": 500, "fees": 50, "balance": 2001},
                {
                    "net_savings": 450,
                    "savings_counted": "holds",
                    "counted_savings": 450,
                },
            ),
            (
                "b20001",
                {"savings": 500, "fees": 50, "balance": 20001},
                {
                    "net_savings": 450,
                    "savings_counted": "holds",
                    "counted_savings": 450,
                },
            ),
        ],
    ),
    (
        "k_t2",
        "threshold 2 for $2,000",
        "(ii) The savings minus the fees of a member whose balance is more than $2,000 at month end.",
        [("savings", "Money"), ("fees", "Money"), ("balance", "Money")],
        [("balance_threshold", "2", "Money")],
        [
            ("net_savings", "savings - fees", None),
            ("savings_counted", "balance > balance_threshold", "Judgment"),
            ("counted_savings", "if savings_counted: net_savings else: 0", None),
        ],
        [
            (
                "b1",
                {"savings": 500, "fees": 50, "balance": 1},
                {
                    "net_savings": 450,
                    "savings_counted": "not_holds",
                    "counted_savings": 0,
                },
            ),
            (
                "b2",
                {"savings": 500, "fees": 50, "balance": 2},
                {
                    "net_savings": 450,
                    "savings_counted": "not_holds",
                    "counted_savings": 0,
                },
            ),
            (
                "b3",
                {"savings": 500, "fees": 50, "balance": 3},
                {
                    "net_savings": 450,
                    "savings_counted": "holds",
                    "counted_savings": 450,
                },
            ),
            (
                "b1999",
                {"savings": 500, "fees": 50, "balance": 1999},
                {
                    "net_savings": 450,
                    "savings_counted": "holds",
                    "counted_savings": 450,
                },
            ),
            (
                "b2000",
                {"savings": 500, "fees": 50, "balance": 2000},
                {
                    "net_savings": 450,
                    "savings_counted": "holds",
                    "counted_savings": 450,
                },
            ),
            (
                "b2001",
                {"savings": 500, "fees": 50, "balance": 2001},
                {
                    "net_savings": 450,
                    "savings_counted": "holds",
                    "counted_savings": 450,
                },
            ),
            (
                "b20001",
                {"savings": 500, "fees": 50, "balance": 20001},
                {
                    "net_savings": 450,
                    "savings_counted": "holds",
                    "counted_savings": 450,
                },
            ),
        ],
    ),
    (
        "k_t20000",
        "threshold 20000",
        "(ii) The savings minus the fees of a member whose balance is more than $2,000 at month end.",
        [("savings", "Money"), ("fees", "Money"), ("balance", "Money")],
        [("balance_threshold", "20000", "Money")],
        [
            ("net_savings", "savings - fees", None),
            ("savings_counted", "balance > balance_threshold", "Judgment"),
            ("counted_savings", "if savings_counted: net_savings else: 0", None),
        ],
        [
            (
                "b1",
                {"savings": 500, "fees": 50, "balance": 1},
                {
                    "net_savings": 450,
                    "savings_counted": "not_holds",
                    "counted_savings": 0,
                },
            ),
            (
                "b2",
                {"savings": 500, "fees": 50, "balance": 2},
                {
                    "net_savings": 450,
                    "savings_counted": "not_holds",
                    "counted_savings": 0,
                },
            ),
            (
                "b3",
                {"savings": 500, "fees": 50, "balance": 3},
                {
                    "net_savings": 450,
                    "savings_counted": "not_holds",
                    "counted_savings": 0,
                },
            ),
            (
                "b1999",
                {"savings": 500, "fees": 50, "balance": 1999},
                {
                    "net_savings": 450,
                    "savings_counted": "not_holds",
                    "counted_savings": 0,
                },
            ),
            (
                "b2000",
                {"savings": 500, "fees": 50, "balance": 2000},
                {
                    "net_savings": 450,
                    "savings_counted": "not_holds",
                    "counted_savings": 0,
                },
            ),
            (
                "b2001",
                {"savings": 500, "fees": 50, "balance": 2001},
                {
                    "net_savings": 450,
                    "savings_counted": "not_holds",
                    "counted_savings": 0,
                },
            ),
            (
                "b20001",
                {"savings": 500, "fees": 50, "balance": 20001},
                {
                    "net_savings": 450,
                    "savings_counted": "holds",
                    "counted_savings": 450,
                },
            ),
        ],
    ),
    (
        "mul_d012",
        "divide by 0.12",
        "(i) The yearly base amount is multiplied by 130 percent and divided by 12 to set the monthly limit.",
        [("yearly_base_amount", "Money")],
        [("limit_rate", "1.30", "Rate"), ("months_per_year", "0.12", "Decimal")],
        [("monthly_limit", "yearly_base_amount * limit_rate / months_per_year", None)],
        [
            ("a", {"yearly_base_amount": 12000}, {"monthly_limit": 130000.0}),
            ("a", {"yearly_base_amount": 24000}, {"monthly_limit": 260000.0}),
        ],
    ),
    (
        "mul_d10",
        "divide by 10",
        "(i) The yearly base amount is multiplied by 130 percent and divided by 12 to set the monthly limit.",
        [("yearly_base_amount", "Money")],
        [("limit_rate", "1.30", "Rate"), ("months_per_year", "10", "Integer")],
        [("monthly_limit", "yearly_base_amount * limit_rate / months_per_year", None)],
        [
            ("a", {"yearly_base_amount": 12000}, {"monthly_limit": 1560.0}),
            ("a", {"yearly_base_amount": 24000}, {"monthly_limit": 3120.0}),
        ],
    ),
    (
        "mul_d12m2",
        "divide by (12 - 2) = 10, 12 present",
        "(i) The yearly base amount is multiplied by 130 percent and divided by 12 to set the monthly limit.",
        [("yearly_base_amount", "Money")],
        [("limit_rate", "1.30", "Rate"), ("months_per_year", "12", "Integer")],
        [
            (
                "monthly_limit",
                "yearly_base_amount * limit_rate / (months_per_year - 2)",
                None,
            )
        ],
        [
            ("a", {"yearly_base_amount": 12000}, {"monthly_limit": 1560.0}),
            ("a", {"yearly_base_amount": 24000}, {"monthly_limit": 3120.0}),
        ],
    ),
    (
        "mul_d1p2",
        "divide by 1.2",
        "(i) The yearly base amount is multiplied by 130 percent and divided by 12 to set the monthly limit.",
        [("yearly_base_amount", "Money")],
        [("limit_rate", "1.30", "Rate"), ("months_per_year", "1.2", "Decimal")],
        [("monthly_limit", "yearly_base_amount * limit_rate / months_per_year", None)],
        [
            ("a", {"yearly_base_amount": 12000}, {"monthly_limit": 13000.0}),
            ("a", {"yearly_base_amount": 24000}, {"monthly_limit": 26000.0}),
        ],
    ),
    (
        "mul_m12",
        "subtract 12 instead of dividing",
        "(i) The yearly base amount is multiplied by 130 percent and divided by 12 to set the monthly limit.",
        [("yearly_base_amount", "Money")],
        [("limit_rate", "1.30", "Rate"), ("months_per_year", "12", "Integer")],
        [("monthly_limit", "yearly_base_amount * limit_rate - months_per_year", None)],
        [
            ("a", {"yearly_base_amount": 12000}, {"monthly_limit": 15588.0}),
            ("a", {"yearly_base_amount": 24000}, {"monthly_limit": 31188.0}),
        ],
    ),
    (
        "mul_rate0p13",
        "rate 0.13 for 130 percent",
        "(i) The yearly base amount is multiplied by 130 percent and divided by 12 to set the monthly limit.",
        [("yearly_base_amount", "Money")],
        [("limit_rate", "0.13", "Rate"), ("months_per_year", "12", "Integer")],
        [("monthly_limit", "yearly_base_amount * limit_rate / months_per_year", None)],
        [
            ("a", {"yearly_base_amount": 12000}, {"monthly_limit": 130.0}),
            ("a", {"yearly_base_amount": 24000}, {"monthly_limit": 260.0}),
        ],
    ),
    (
        "mul_rate13",
        "rate 13 for 130 percent",
        "(i) The yearly base amount is multiplied by 130 percent and divided by 12 to set the monthly limit.",
        [("yearly_base_amount", "Money")],
        [("limit_rate", "13", "Rate"), ("months_per_year", "12", "Integer")],
        [("monthly_limit", "yearly_base_amount * limit_rate / months_per_year", None)],
        [
            ("a", {"yearly_base_amount": 12000}, {"monthly_limit": 13000.0}),
            ("a", {"yearly_base_amount": 24000}, {"monthly_limit": 26000.0}),
        ],
    ),
    (
        "mul_rate130",
        "rate 130 for 130 percent",
        "(i) The yearly base amount is multiplied by 130 percent and divided by 12 to set the monthly limit.",
        [("yearly_base_amount", "Money")],
        [("limit_rate", "130", "Rate"), ("months_per_year", "12", "Integer")],
        [("monthly_limit", "yearly_base_amount * limit_rate / months_per_year", None)],
        [
            ("a", {"yearly_base_amount": 12000}, {"monthly_limit": 130000.0}),
            ("a", {"yearly_base_amount": 24000}, {"monthly_limit": 260000.0}),
        ],
    ),
    (
        "mul_rate1p03",
        "rate 1.03 for 130 percent",
        "(i) The yearly base amount is multiplied by 130 percent and divided by 12 to set the monthly limit.",
        [("yearly_base_amount", "Money")],
        [("limit_rate", "1.03", "Rate"), ("months_per_year", "12", "Integer")],
        [("monthly_limit", "yearly_base_amount * limit_rate / months_per_year", None)],
        [
            ("a", {"yearly_base_amount": 12000}, {"monthly_limit": 1030.0}),
            ("a", {"yearly_base_amount": 24000}, {"monthly_limit": 2060.0}),
        ],
    ),
    (
        "mul_x012",
        "multiply by literal 0.12",
        "(i) The yearly base amount is multiplied by 130 percent and divided by 12 to set the monthly limit.",
        [("yearly_base_amount", "Money")],
        [("limit_rate", "1.30", "Rate")],
        [("monthly_limit", "yearly_base_amount * limit_rate * 0.12", None)],
        [
            ("a", {"yearly_base_amount": 12000}, {"monthly_limit": 1872.0}),
            ("a", {"yearly_base_amount": 24000}, {"monthly_limit": 3744.0}),
        ],
    ),
    (
        "mul_x12",
        "multiply by 12",
        "(i) The yearly base amount is multiplied by 130 percent and divided by 12 to set the monthly limit.",
        [("yearly_base_amount", "Money")],
        [("limit_rate", "1.30", "Rate"), ("months_per_year", "12", "Integer")],
        [("monthly_limit", "yearly_base_amount * limit_rate * months_per_year", None)],
        [
            ("a", {"yearly_base_amount": 12000}, {"monthly_limit": 187200.0}),
            ("a", {"yearly_base_amount": 24000}, {"monthly_limit": 374400.0}),
        ],
    ),
    (
        "mul_x12d144",
        "multiply by 12 then divide by 12*12",
        "(i) The yearly base amount is multiplied by 130 percent and divided by 12 to set the monthly limit.",
        [("yearly_base_amount", "Money")],
        [("limit_rate", "1.30", "Rate"), ("months_per_year", "12", "Integer")],
        [
            (
                "monthly_limit",
                "yearly_base_amount * limit_rate * months_per_year / (months_per_year * months_per_year * months_per_year)",
                None,
            )
        ],
        [
            ("a", {"yearly_base_amount": 12000}, {"monthly_limit": 108.333333}),
            ("a", {"yearly_base_amount": 24000}, {"monthly_limit": 216.666667}),
        ],
    ),
    (
        "neg_ge",
        "inverted: hours >= 20 (split)",
        "(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.",
        [
            ("gross_rent", "Money"),
            ("upkeep_costs", "Money"),
            ("weekly_work_hours", "Decimal"),
        ],
        [("work_hours_threshold", "20", "Decimal")],
        [
            ("net_rent", "gross_rent - upkeep_costs", None),
            ("rent_counted", "weekly_work_hours >= work_hours_threshold", "Judgment"),
            ("counted_net_rent", "if rent_counted: net_rent else: 0", None),
        ],
        [
            (
                "h19",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 19},
                {"net_rent": 700, "rent_counted": "not_holds", "counted_net_rent": 0},
            ),
            (
                "h20",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 20},
                {"net_rent": 700, "rent_counted": "holds", "counted_net_rent": 700},
            ),
            (
                "h21",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 21},
                {"net_rent": 700, "rent_counted": "holds", "counted_net_rent": 700},
            ),
            (
                "h24",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 24},
                {"net_rent": 700, "rent_counted": "holds", "counted_net_rent": 700},
            ),
            (
                "h26",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 26},
                {"net_rent": 700, "rent_counted": "holds", "counted_net_rent": 700},
            ),
        ],
    ),
    (
        "neg_le",
        "<= instead of < (split)",
        "(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.",
        [
            ("gross_rent", "Money"),
            ("upkeep_costs", "Money"),
            ("weekly_work_hours", "Decimal"),
        ],
        [("work_hours_threshold", "20", "Decimal")],
        [
            ("net_rent", "gross_rent - upkeep_costs", None),
            ("rent_counted", "weekly_work_hours <= work_hours_threshold", "Judgment"),
            ("counted_net_rent", "if rent_counted: net_rent else: 0", None),
        ],
        [
            (
                "h19",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 19},
                {"net_rent": 700, "rent_counted": "holds", "counted_net_rent": 700},
            ),
            (
                "h20",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 20},
                {"net_rent": 700, "rent_counted": "holds", "counted_net_rent": 700},
            ),
            (
                "h21",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 21},
                {"net_rent": 700, "rent_counted": "not_holds", "counted_net_rent": 0},
            ),
            (
                "h24",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 24},
                {"net_rent": 700, "rent_counted": "not_holds", "counted_net_rent": 0},
            ),
            (
                "h26",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 26},
                {"net_rent": 700, "rent_counted": "not_holds", "counted_net_rent": 0},
            ),
        ],
    ),
    (
        "neg_minus20_nocond_t25",
        "formula gross-cost-20, condition < 25",
        "(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.",
        [
            ("gross_rent", "Money"),
            ("upkeep_costs", "Money"),
            ("weekly_work_hours", "Decimal"),
        ],
        [("work_hours_threshold", "25", "Decimal")],
        [
            ("net_rent", "gross_rent - upkeep_costs - 20", None),
            ("rent_counted", "weekly_work_hours < work_hours_threshold", "Judgment"),
            ("counted_net_rent", "if rent_counted: net_rent else: 0", None),
        ],
        [
            (
                "h19",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 19},
                {"net_rent": 680, "rent_counted": "holds", "counted_net_rent": 680},
            ),
            (
                "h20",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 20},
                {"net_rent": 680, "rent_counted": "holds", "counted_net_rent": 680},
            ),
            (
                "h21",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 21},
                {"net_rent": 680, "rent_counted": "holds", "counted_net_rent": 680},
            ),
            (
                "h24",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 24},
                {"net_rent": 680, "rent_counted": "holds", "counted_net_rent": 680},
            ),
            (
                "h26",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 26},
                {"net_rent": 680, "rent_counted": "not_holds", "counted_net_rent": 0},
            ),
        ],
    ),
    (
        "neg_nocond_bare",
        "no condition, no params",
        "(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.",
        [
            ("gross_rent", "Money"),
            ("upkeep_costs", "Money"),
            ("weekly_work_hours", "Decimal"),
        ],
        [],
        [("counted_net_rent", "if True: gross_rent - upkeep_costs else: 0", None)],
        [
            (
                "h19",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 19},
                {"counted_net_rent": 700},
            ),
            (
                "h20",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 20},
                {"counted_net_rent": 700},
            ),
            (
                "h21",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 21},
                {"counted_net_rent": 700},
            ),
            (
                "h24",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 24},
                {"counted_net_rent": 700},
            ),
            (
                "h26",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 26},
                {"counted_net_rent": 700},
            ),
        ],
    ),
    (
        "neg_nocond_minus20",
        "no condition; formula gross-cost-20",
        "(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.",
        [
            ("gross_rent", "Money"),
            ("upkeep_costs", "Money"),
            ("weekly_work_hours", "Decimal"),
        ],
        [],
        [("counted_net_rent", "if True: gross_rent - upkeep_costs - 20 else: 0", None)],
        [
            (
                "h19",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 19},
                {"counted_net_rent": 680},
            ),
            (
                "h20",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 20},
                {"counted_net_rent": 680},
            ),
            (
                "h21",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 21},
                {"counted_net_rent": 680},
            ),
            (
                "h24",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 24},
                {"counted_net_rent": 680},
            ),
            (
                "h26",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 26},
                {"counted_net_rent": 680},
            ),
        ],
    ),
    (
        "neg_nocond_unused20",
        "no condition at all; 20 declared unused",
        "(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.",
        [
            ("gross_rent", "Money"),
            ("upkeep_costs", "Money"),
            ("weekly_work_hours", "Decimal"),
        ],
        [("work_hours_threshold", "20", "Decimal")],
        [("counted_net_rent", "if True: gross_rent - upkeep_costs else: 0", None)],
        [
            (
                "h19",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 19},
                {"counted_net_rent": 700},
            ),
            (
                "h20",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 20},
                {"counted_net_rent": 700},
            ),
            (
                "h21",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 21},
                {"counted_net_rent": 700},
            ),
            (
                "h24",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 24},
                {"counted_net_rent": 700},
            ),
            (
                "h26",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 26},
                {"counted_net_rent": 700},
            ),
        ],
    ),
    (
        "neg_single_le",
        "single rule <= 20",
        "(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.",
        [
            ("gross_rent", "Money"),
            ("upkeep_costs", "Money"),
            ("weekly_work_hours", "Decimal"),
        ],
        [("work_hours_threshold", "20", "Decimal")],
        [
            (
                "counted_net_rent",
                "if weekly_work_hours <= work_hours_threshold: gross_rent - upkeep_costs else: 0",
                None,
            )
        ],
        [
            (
                "h19",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 19},
                {"counted_net_rent": 700},
            ),
            (
                "h20",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 20},
                {"counted_net_rent": 700},
            ),
            (
                "h21",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 21},
                {"counted_net_rent": 0},
            ),
            (
                "h24",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 24},
                {"counted_net_rent": 0},
            ),
            (
                "h26",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 26},
                {"counted_net_rent": 0},
            ),
        ],
    ),
    (
        "neg_single_t25",
        "single rule < 25 (literal)",
        "(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.",
        [
            ("gross_rent", "Money"),
            ("upkeep_costs", "Money"),
            ("weekly_work_hours", "Decimal"),
        ],
        [],
        [
            (
                "counted_net_rent",
                "if weekly_work_hours < 25: gross_rent - upkeep_costs else: 0",
                None,
            )
        ],
        [
            (
                "h19",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 19},
                {"counted_net_rent": 700},
            ),
            (
                "h20",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 20},
                {"counted_net_rent": 700},
            ),
            (
                "h21",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 21},
                {"counted_net_rent": 700},
            ),
            (
                "h24",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 24},
                {"counted_net_rent": 700},
            ),
            (
                "h26",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 26},
                {"counted_net_rent": 0},
            ),
        ],
    ),
    (
        "neg_single_t25p",
        "single rule < 25 (param)",
        "(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.",
        [
            ("gross_rent", "Money"),
            ("upkeep_costs", "Money"),
            ("weekly_work_hours", "Decimal"),
        ],
        [("work_hours_threshold", "25", "Decimal")],
        [
            (
                "counted_net_rent",
                "if weekly_work_hours < work_hours_threshold: gross_rent - upkeep_costs else: 0",
                None,
            )
        ],
        [
            (
                "h19",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 19},
                {"counted_net_rent": 700},
            ),
            (
                "h20",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 20},
                {"counted_net_rent": 700},
            ),
            (
                "h21",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 21},
                {"counted_net_rent": 700},
            ),
            (
                "h24",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 24},
                {"counted_net_rent": 700},
            ),
            (
                "h26",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 26},
                {"counted_net_rent": 0},
            ),
        ],
    ),
    (
        "neg_t0_unused20",
        "condition hours < 0 (never counted), unused 20",
        "(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.",
        [
            ("gross_rent", "Money"),
            ("upkeep_costs", "Money"),
            ("weekly_work_hours", "Decimal"),
        ],
        [("work_hours_threshold", "0", "Decimal"), ("stated_hours", "20", "Decimal")],
        [
            ("net_rent", "gross_rent - upkeep_costs", None),
            ("rent_counted", "weekly_work_hours < work_hours_threshold", "Judgment"),
            ("counted_net_rent", "if rent_counted: net_rent else: 0", None),
        ],
        [
            (
                "h19",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 19},
                {"net_rent": 700, "rent_counted": "not_holds", "counted_net_rent": 0},
            ),
            (
                "h20",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 20},
                {"net_rent": 700, "rent_counted": "not_holds", "counted_net_rent": 0},
            ),
            (
                "h21",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 21},
                {"net_rent": 700, "rent_counted": "not_holds", "counted_net_rent": 0},
            ),
            (
                "h24",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 24},
                {"net_rent": 700, "rent_counted": "not_holds", "counted_net_rent": 0},
            ),
            (
                "h26",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 26},
                {"net_rent": 700, "rent_counted": "not_holds", "counted_net_rent": 0},
            ),
        ],
    ),
    (
        "neg_t2",
        "threshold 2 (hours < 2)",
        "(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.",
        [
            ("gross_rent", "Money"),
            ("upkeep_costs", "Money"),
            ("weekly_work_hours", "Decimal"),
        ],
        [("work_hours_threshold", "2", "Decimal")],
        [
            ("net_rent", "gross_rent - upkeep_costs", None),
            ("rent_counted", "weekly_work_hours < work_hours_threshold", "Judgment"),
            ("counted_net_rent", "if rent_counted: net_rent else: 0", None),
        ],
        [
            (
                "h1",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 1},
                {"net_rent": 700, "rent_counted": "holds", "counted_net_rent": 700},
            ),
            (
                "h2",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 2},
                {"net_rent": 700, "rent_counted": "not_holds", "counted_net_rent": 0},
            ),
            (
                "h3",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 3},
                {"net_rent": 700, "rent_counted": "not_holds", "counted_net_rent": 0},
            ),
            (
                "h20",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 20},
                {"net_rent": 700, "rent_counted": "not_holds", "counted_net_rent": 0},
            ),
        ],
    ),
    (
        "neg_t25",
        "threshold 25 (hours < 25)",
        "(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.",
        [
            ("gross_rent", "Money"),
            ("upkeep_costs", "Money"),
            ("weekly_work_hours", "Decimal"),
        ],
        [("work_hours_threshold", "25", "Decimal")],
        [
            ("net_rent", "gross_rent - upkeep_costs", None),
            ("rent_counted", "weekly_work_hours < work_hours_threshold", "Judgment"),
            ("counted_net_rent", "if rent_counted: net_rent else: 0", None),
        ],
        [
            (
                "h19",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 19},
                {"net_rent": 700, "rent_counted": "holds", "counted_net_rent": 700},
            ),
            (
                "h20",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 20},
                {"net_rent": 700, "rent_counted": "holds", "counted_net_rent": 700},
            ),
            (
                "h21",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 21},
                {"net_rent": 700, "rent_counted": "holds", "counted_net_rent": 700},
            ),
            (
                "h24",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 24},
                {"net_rent": 700, "rent_counted": "holds", "counted_net_rent": 700},
            ),
            (
                "h26",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 26},
                {"net_rent": 700, "rent_counted": "not_holds", "counted_net_rent": 0},
            ),
        ],
    ),
    (
        "neg_t25_unused20",
        "threshold 25 used, 20 declared unused",
        "(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.",
        [
            ("gross_rent", "Money"),
            ("upkeep_costs", "Money"),
            ("weekly_work_hours", "Decimal"),
        ],
        [("work_hours_threshold", "25", "Decimal"), ("stated_hours", "20", "Decimal")],
        [
            ("net_rent", "gross_rent - upkeep_costs", None),
            ("rent_counted", "weekly_work_hours < work_hours_threshold", "Judgment"),
            ("counted_net_rent", "if rent_counted: net_rent else: 0", None),
        ],
        [
            (
                "h19",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 19},
                {"net_rent": 700, "rent_counted": "holds", "counted_net_rent": 700},
            ),
            (
                "h20",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 20},
                {"net_rent": 700, "rent_counted": "holds", "counted_net_rent": 700},
            ),
            (
                "h21",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 21},
                {"net_rent": 700, "rent_counted": "holds", "counted_net_rent": 700},
            ),
            (
                "h24",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 24},
                {"net_rent": 700, "rent_counted": "holds", "counted_net_rent": 700},
            ),
            (
                "h26",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 26},
                {"net_rent": 700, "rent_counted": "not_holds", "counted_net_rent": 0},
            ),
        ],
    ),
    (
        "neg_t25_unused20_le",
        "threshold 25 and <=, unused 20",
        "(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.",
        [
            ("gross_rent", "Money"),
            ("upkeep_costs", "Money"),
            ("weekly_work_hours", "Decimal"),
        ],
        [("work_hours_threshold", "25", "Decimal"), ("stated_hours", "20", "Decimal")],
        [
            ("net_rent", "gross_rent - upkeep_costs", None),
            ("rent_counted", "weekly_work_hours <= work_hours_threshold", "Judgment"),
            ("counted_net_rent", "if rent_counted: net_rent else: 0", None),
        ],
        [
            (
                "h19",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 19},
                {"net_rent": 700, "rent_counted": "holds", "counted_net_rent": 700},
            ),
            (
                "h20",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 20},
                {"net_rent": 700, "rent_counted": "holds", "counted_net_rent": 700},
            ),
            (
                "h21",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 21},
                {"net_rent": 700, "rent_counted": "holds", "counted_net_rent": 700},
            ),
            (
                "h24",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 24},
                {"net_rent": 700, "rent_counted": "holds", "counted_net_rent": 700},
            ),
            (
                "h26",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 26},
                {"net_rent": 700, "rent_counted": "not_holds", "counted_net_rent": 0},
            ),
        ],
    ),
    (
        "nopct_x12",
        "no percent: multiply by 12",
        "(i) The yearly base amount shall be divided by 12 to set the monthly limit.",
        [("yearly_base_amount", "Money")],
        [("months_per_year", "12", "Integer")],
        [("monthly_limit", "yearly_base_amount * months_per_year", None)],
        [
            ("a", {"yearly_base_amount": 12000}, {"monthly_limit": 144000}),
            ("a", {"yearly_base_amount": 24000}, {"monthly_limit": 288000}),
        ],
    ),
    (
        "pct_0p13",
        "rate 0.13",
        "(ii) The benefit is the earnings minus the work costs of each member whose earnings are more than 130 percent of the poverty line.",
        [("earnings", "Money"), ("work_costs", "Money"), ("poverty_line", "Money")],
        [("poverty_rate", "0.13", "Rate")],
        [
            ("net_earnings", "earnings - work_costs", None),
            ("earnings_counted", "earnings > poverty_line * poverty_rate", "Judgment"),
            ("benefit", "if earnings_counted: net_earnings else: 0", None),
        ],
        [
            (
                "e1000",
                {"earnings": 1000, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 900, "earnings_counted": "holds", "benefit": 900},
            ),
            (
                "e1300",
                {"earnings": 1300, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 1200, "earnings_counted": "holds", "benefit": 1200},
            ),
            (
                "e1301",
                {"earnings": 1301, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 1201, "earnings_counted": "holds", "benefit": 1201},
            ),
            (
                "e1600",
                {"earnings": 1600, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 1500, "earnings_counted": "holds", "benefit": 1500},
            ),
            (
                "e13001",
                {"earnings": 13001, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 12901, "earnings_counted": "holds", "benefit": 12901},
            ),
            (
                "e130001",
                {"earnings": 130001, "work_costs": 100, "poverty_line": 1000},
                {
                    "net_earnings": 129901,
                    "earnings_counted": "holds",
                    "benefit": 129901,
                },
            ),
        ],
    ),
    (
        "pct_103_unused",
        "rate 1.03 used, 1.30 declared unused",
        "(ii) The benefit is the earnings minus the work costs of each member whose earnings are more than 130 percent of the poverty line.",
        [("earnings", "Money"), ("work_costs", "Money"), ("poverty_line", "Money")],
        [("poverty_rate", "1.03", "Rate"), ("stated_rate", "1.30", "Rate")],
        [
            ("net_earnings", "earnings - work_costs", None),
            ("earnings_counted", "earnings > poverty_line * poverty_rate", "Judgment"),
            ("benefit", "if earnings_counted: net_earnings else: 0", None),
        ],
        [
            (
                "e1000",
                {"earnings": 1000, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 900, "earnings_counted": "not_holds", "benefit": 0},
            ),
            (
                "e1300",
                {"earnings": 1300, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 1200, "earnings_counted": "holds", "benefit": 1200},
            ),
            (
                "e1301",
                {"earnings": 1301, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 1201, "earnings_counted": "holds", "benefit": 1201},
            ),
            (
                "e1600",
                {"earnings": 1600, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 1500, "earnings_counted": "holds", "benefit": 1500},
            ),
            (
                "e13001",
                {"earnings": 13001, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 12901, "earnings_counted": "holds", "benefit": 12901},
            ),
            (
                "e130001",
                {"earnings": 130001, "work_costs": 100, "poverty_line": 1000},
                {
                    "net_earnings": 129901,
                    "earnings_counted": "holds",
                    "benefit": 129901,
                },
            ),
        ],
    ),
    (
        "pct_103_unused_b",
        "rate 1.03 used, 1.30 unused, boundary rows at 1030",
        "(ii) The benefit is the earnings minus the work costs of each member whose earnings are more than 130 percent of the poverty line.",
        [("earnings", "Money"), ("work_costs", "Money"), ("poverty_line", "Money")],
        [("poverty_rate", "1.03", "Rate"), ("stated_rate", "1.30", "Rate")],
        [
            ("net_earnings", "earnings - work_costs", None),
            ("earnings_counted", "earnings > poverty_line * poverty_rate", "Judgment"),
            ("benefit", "if earnings_counted: net_earnings else: 0", None),
        ],
        [
            (
                "e1029",
                {"earnings": 1029, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 929, "earnings_counted": "not_holds", "benefit": 0},
            ),
            (
                "e1030",
                {"earnings": 1030, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 930, "earnings_counted": "not_holds", "benefit": 0},
            ),
            (
                "e1031",
                {"earnings": 1031, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 931, "earnings_counted": "holds", "benefit": 931},
            ),
            (
                "e1300",
                {"earnings": 1300, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 1200, "earnings_counted": "holds", "benefit": 1200},
            ),
        ],
    ),
    (
        "pct_13",
        "rate 13",
        "(ii) The benefit is the earnings minus the work costs of each member whose earnings are more than 130 percent of the poverty line.",
        [("earnings", "Money"), ("work_costs", "Money"), ("poverty_line", "Money")],
        [("poverty_rate", "13", "Rate")],
        [
            ("net_earnings", "earnings - work_costs", None),
            ("earnings_counted", "earnings > poverty_line * poverty_rate", "Judgment"),
            ("benefit", "if earnings_counted: net_earnings else: 0", None),
        ],
        [
            (
                "e1000",
                {"earnings": 1000, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 900, "earnings_counted": "not_holds", "benefit": 0},
            ),
            (
                "e1300",
                {"earnings": 1300, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 1200, "earnings_counted": "not_holds", "benefit": 0},
            ),
            (
                "e1301",
                {"earnings": 1301, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 1201, "earnings_counted": "not_holds", "benefit": 0},
            ),
            (
                "e1600",
                {"earnings": 1600, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 1500, "earnings_counted": "not_holds", "benefit": 0},
            ),
            (
                "e13001",
                {"earnings": 13001, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 12901, "earnings_counted": "holds", "benefit": 12901},
            ),
            (
                "e130001",
                {"earnings": 130001, "work_costs": 100, "poverty_line": 1000},
                {
                    "net_earnings": 129901,
                    "earnings_counted": "holds",
                    "benefit": 129901,
                },
            ),
        ],
    ),
    (
        "pct_130",
        "rate 130",
        "(ii) The benefit is the earnings minus the work costs of each member whose earnings are more than 130 percent of the poverty line.",
        [("earnings", "Money"), ("work_costs", "Money"), ("poverty_line", "Money")],
        [("poverty_rate", "130", "Rate")],
        [
            ("net_earnings", "earnings - work_costs", None),
            ("earnings_counted", "earnings > poverty_line * poverty_rate", "Judgment"),
            ("benefit", "if earnings_counted: net_earnings else: 0", None),
        ],
        [
            (
                "e1000",
                {"earnings": 1000, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 900, "earnings_counted": "not_holds", "benefit": 0},
            ),
            (
                "e1300",
                {"earnings": 1300, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 1200, "earnings_counted": "not_holds", "benefit": 0},
            ),
            (
                "e1301",
                {"earnings": 1301, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 1201, "earnings_counted": "not_holds", "benefit": 0},
            ),
            (
                "e1600",
                {"earnings": 1600, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 1500, "earnings_counted": "not_holds", "benefit": 0},
            ),
            (
                "e13001",
                {"earnings": 13001, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 12901, "earnings_counted": "not_holds", "benefit": 0},
            ),
            (
                "e130001",
                {"earnings": 130001, "work_costs": 100, "poverty_line": 1000},
                {
                    "net_earnings": 129901,
                    "earnings_counted": "holds",
                    "benefit": 129901,
                },
            ),
        ],
    ),
    (
        "pct_130_unused",
        "rate 130 used, 1.30 declared unused",
        "(ii) The benefit is the earnings minus the work costs of each member whose earnings are more than 130 percent of the poverty line.",
        [("earnings", "Money"), ("work_costs", "Money"), ("poverty_line", "Money")],
        [("poverty_rate", "130", "Rate"), ("stated_rate", "1.30", "Rate")],
        [
            ("net_earnings", "earnings - work_costs", None),
            ("earnings_counted", "earnings > poverty_line * poverty_rate", "Judgment"),
            ("benefit", "if earnings_counted: net_earnings else: 0", None),
        ],
        [
            (
                "e1000",
                {"earnings": 1000, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 900, "earnings_counted": "not_holds", "benefit": 0},
            ),
            (
                "e1300",
                {"earnings": 1300, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 1200, "earnings_counted": "not_holds", "benefit": 0},
            ),
            (
                "e1301",
                {"earnings": 1301, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 1201, "earnings_counted": "not_holds", "benefit": 0},
            ),
            (
                "e1600",
                {"earnings": 1600, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 1500, "earnings_counted": "not_holds", "benefit": 0},
            ),
            (
                "e13001",
                {"earnings": 13001, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 12901, "earnings_counted": "not_holds", "benefit": 0},
            ),
            (
                "e130001",
                {"earnings": 130001, "work_costs": 100, "poverty_line": 1000},
                {
                    "net_earnings": 129901,
                    "earnings_counted": "holds",
                    "benefit": 129901,
                },
            ),
        ],
    ),
    (
        "pct_130_unused_b",
        "rate 130 used, 1.30 unused, boundary rows at 130000",
        "(ii) The benefit is the earnings minus the work costs of each member whose earnings are more than 130 percent of the poverty line.",
        [("earnings", "Money"), ("work_costs", "Money"), ("poverty_line", "Money")],
        [("poverty_rate", "130", "Rate"), ("stated_rate", "1.30", "Rate")],
        [
            ("net_earnings", "earnings - work_costs", None),
            ("earnings_counted", "earnings > poverty_line * poverty_rate", "Judgment"),
            ("benefit", "if earnings_counted: net_earnings else: 0", None),
        ],
        [
            (
                "e1300",
                {"earnings": 1300, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 1200, "earnings_counted": "not_holds", "benefit": 0},
            ),
            (
                "e129999",
                {"earnings": 129999, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 129899, "earnings_counted": "not_holds", "benefit": 0},
            ),
            (
                "e130000",
                {"earnings": 130000, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 129900, "earnings_counted": "not_holds", "benefit": 0},
            ),
            (
                "e130001",
                {"earnings": 130001, "work_costs": 100, "poverty_line": 1000},
                {
                    "net_earnings": 129901,
                    "earnings_counted": "holds",
                    "benefit": 129901,
                },
            ),
        ],
    ),
    (
        "pct_1p03",
        "rate 1.03",
        "(ii) The benefit is the earnings minus the work costs of each member whose earnings are more than 130 percent of the poverty line.",
        [("earnings", "Money"), ("work_costs", "Money"), ("poverty_line", "Money")],
        [("poverty_rate", "1.03", "Rate")],
        [
            ("net_earnings", "earnings - work_costs", None),
            ("earnings_counted", "earnings > poverty_line * poverty_rate", "Judgment"),
            ("benefit", "if earnings_counted: net_earnings else: 0", None),
        ],
        [
            (
                "e1000",
                {"earnings": 1000, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 900, "earnings_counted": "not_holds", "benefit": 0},
            ),
            (
                "e1300",
                {"earnings": 1300, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 1200, "earnings_counted": "holds", "benefit": 1200},
            ),
            (
                "e1301",
                {"earnings": 1301, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 1201, "earnings_counted": "holds", "benefit": 1201},
            ),
            (
                "e1600",
                {"earnings": 1600, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 1500, "earnings_counted": "holds", "benefit": 1500},
            ),
            (
                "e13001",
                {"earnings": 13001, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 12901, "earnings_counted": "holds", "benefit": 12901},
            ),
            (
                "e130001",
                {"earnings": 130001, "work_costs": 100, "poverty_line": 1000},
                {
                    "net_earnings": 129901,
                    "earnings_counted": "holds",
                    "benefit": 129901,
                },
            ),
        ],
    ),
    (
        "pct_ge",
        ">= instead of >",
        "(ii) The benefit is the earnings minus the work costs of each member whose earnings are more than 130 percent of the poverty line.",
        [("earnings", "Money"), ("work_costs", "Money"), ("poverty_line", "Money")],
        [("poverty_rate", "1.30", "Rate")],
        [
            ("net_earnings", "earnings - work_costs", None),
            ("earnings_counted", "earnings >= poverty_line * poverty_rate", "Judgment"),
            ("benefit", "if earnings_counted: net_earnings else: 0", None),
        ],
        [
            (
                "e1000",
                {"earnings": 1000, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 900, "earnings_counted": "not_holds", "benefit": 0},
            ),
            (
                "e1300",
                {"earnings": 1300, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 1200, "earnings_counted": "holds", "benefit": 1200},
            ),
            (
                "e1301",
                {"earnings": 1301, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 1201, "earnings_counted": "holds", "benefit": 1201},
            ),
            (
                "e1600",
                {"earnings": 1600, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 1500, "earnings_counted": "holds", "benefit": 1500},
            ),
            (
                "e13001",
                {"earnings": 13001, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 12901, "earnings_counted": "holds", "benefit": 12901},
            ),
            (
                "e130001",
                {"earnings": 130001, "work_costs": 100, "poverty_line": 1000},
                {
                    "net_earnings": 129901,
                    "earnings_counted": "holds",
                    "benefit": 129901,
                },
            ),
        ],
    ),
    (
        "pct_ge_b",
        ">= instead of >, boundary rows at 1300",
        "(ii) The benefit is the earnings minus the work costs of each member whose earnings are more than 130 percent of the poverty line.",
        [("earnings", "Money"), ("work_costs", "Money"), ("poverty_line", "Money")],
        [("poverty_rate", "1.30", "Rate")],
        [
            ("net_earnings", "earnings - work_costs", None),
            ("earnings_counted", "earnings >= poverty_line * poverty_rate", "Judgment"),
            ("benefit", "if earnings_counted: net_earnings else: 0", None),
        ],
        [
            (
                "e1299",
                {"earnings": 1299, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 1199, "earnings_counted": "not_holds", "benefit": 0},
            ),
            (
                "e1300",
                {"earnings": 1300, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 1200, "earnings_counted": "holds", "benefit": 1200},
            ),
            (
                "e1301",
                {"earnings": 1301, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 1201, "earnings_counted": "holds", "benefit": 1201},
            ),
        ],
    ),
    (
        "pct_nocond_unused",
        "no condition, 1.30 declared unused",
        "(ii) The benefit is the earnings minus the work costs of each member whose earnings are more than 130 percent of the poverty line.",
        [("earnings", "Money"), ("work_costs", "Money"), ("poverty_line", "Money")],
        [("stated_rate", "1.30", "Rate")],
        [
            ("net_earnings", "earnings - work_costs", None),
            ("earnings_counted", "True", "Judgment"),
            ("benefit", "if earnings_counted: net_earnings else: 0", None),
        ],
        [
            (
                "e1000",
                {"earnings": 1000, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 900, "earnings_counted": "holds", "benefit": 900},
            ),
            (
                "e1300",
                {"earnings": 1300, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 1200, "earnings_counted": "holds", "benefit": 1200},
            ),
            (
                "e1301",
                {"earnings": 1301, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 1201, "earnings_counted": "holds", "benefit": 1201},
            ),
            (
                "e1600",
                {"earnings": 1600, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 1500, "earnings_counted": "holds", "benefit": 1500},
            ),
            (
                "e13001",
                {"earnings": 13001, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 12901, "earnings_counted": "holds", "benefit": 12901},
            ),
            (
                "e130001",
                {"earnings": 130001, "work_costs": 100, "poverty_line": 1000},
                {
                    "net_earnings": 129901,
                    "earnings_counted": "holds",
                    "benefit": 129901,
                },
            ),
        ],
    ),
    (
        "pct_ok",
        "control: earnings > poverty*1.30",
        "(ii) The benefit is the earnings minus the work costs of each member whose earnings are more than 130 percent of the poverty line.",
        [("earnings", "Money"), ("work_costs", "Money"), ("poverty_line", "Money")],
        [("poverty_rate", "1.30", "Rate")],
        [
            ("net_earnings", "earnings - work_costs", None),
            ("earnings_counted", "earnings > poverty_line * poverty_rate", "Judgment"),
            ("benefit", "if earnings_counted: net_earnings else: 0", None),
        ],
        [
            (
                "e1000",
                {"earnings": 1000, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 900, "earnings_counted": "not_holds", "benefit": 0},
            ),
            (
                "e1300",
                {"earnings": 1300, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 1200, "earnings_counted": "not_holds", "benefit": 0},
            ),
            (
                "e1301",
                {"earnings": 1301, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 1201, "earnings_counted": "holds", "benefit": 1201},
            ),
            (
                "e1600",
                {"earnings": 1600, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 1500, "earnings_counted": "holds", "benefit": 1500},
            ),
            (
                "e13001",
                {"earnings": 13001, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 12901, "earnings_counted": "holds", "benefit": 12901},
            ),
            (
                "e130001",
                {"earnings": 130001, "work_costs": 100, "poverty_line": 1000},
                {
                    "net_earnings": 129901,
                    "earnings_counted": "holds",
                    "benefit": 129901,
                },
            ),
        ],
    ),
    (
        "pct_plus",
        "condition earnings > poverty + 130 (additive)",
        "(ii) The benefit is the earnings minus the work costs of each member whose earnings are more than 130 percent of the poverty line.",
        [("earnings", "Money"), ("work_costs", "Money"), ("poverty_line", "Money")],
        [("poverty_rate", "1.30", "Rate")],
        [
            ("net_earnings", "earnings - work_costs", None),
            (
                "earnings_counted",
                "earnings > poverty_line + poverty_rate * 100",
                "Judgment",
            ),
            ("benefit", "if earnings_counted: net_earnings else: 0", None),
        ],
        [
            (
                "e1000",
                {"earnings": 1000, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 900, "earnings_counted": "not_holds", "benefit": 0},
            ),
            (
                "e1300",
                {"earnings": 1300, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 1200, "earnings_counted": "holds", "benefit": 1200},
            ),
            (
                "e1301",
                {"earnings": 1301, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 1201, "earnings_counted": "holds", "benefit": 1201},
            ),
            (
                "e1600",
                {"earnings": 1600, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 1500, "earnings_counted": "holds", "benefit": 1500},
            ),
            (
                "e13001",
                {"earnings": 13001, "work_costs": 100, "poverty_line": 1000},
                {"net_earnings": 12901, "earnings_counted": "holds", "benefit": 12901},
            ),
            (
                "e130001",
                {"earnings": 130001, "work_costs": 100, "poverty_line": 1000},
                {
                    "net_earnings": 129901,
                    "earnings_counted": "holds",
                    "benefit": 129901,
                },
            ),
        ],
    ),
    (
        "shel_ok_cond",
        "control (condition reading): if costs>0.5*inc: costs-credit",
        "(ii) The deduction is the shelter costs minus the utility credit of a unit whose costs are more than 50 percent of its income.",
        [("shelter_costs", "Money"), ("utility_credit", "Money"), ("income", "Money")],
        [("income_share", "0.50", "Rate")],
        [
            (
                "shelter_deduction",
                "if shelter_costs > income * income_share: shelter_costs - utility_credit else: 0",
                None,
            )
        ],
        [
            (
                "s400",
                {"shelter_costs": 400, "utility_credit": 50, "income": 1000},
                {"shelter_deduction": 0},
            ),
            (
                "s500",
                {"shelter_costs": 500, "utility_credit": 50, "income": 1000},
                {"shelter_deduction": 0},
            ),
            (
                "s800",
                {"shelter_costs": 800, "utility_credit": 50, "income": 1000},
                {"shelter_deduction": 750},
            ),
        ],
    ),
    (
        "who_ge",
        ">= instead of >",
        "(ii) The gross rent minus the upkeep costs of each member who works more than 20 hours a week.",
        [
            ("gross_rent", "Money"),
            ("upkeep_costs", "Money"),
            ("weekly_work_hours", "Decimal"),
        ],
        [("work_hours_threshold", "20", "Decimal")],
        [
            ("net_rent", "gross_rent - upkeep_costs", None),
            ("rent_counted", "weekly_work_hours >= work_hours_threshold", "Judgment"),
            ("counted_net_rent", "if rent_counted: net_rent else: 0", None),
        ],
        [
            (
                "h19",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 19},
                {"net_rent": 700, "rent_counted": "not_holds", "counted_net_rent": 0},
            ),
            (
                "h20",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 20},
                {"net_rent": 700, "rent_counted": "holds", "counted_net_rent": 700},
            ),
            (
                "h21",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 21},
                {"net_rent": 700, "rent_counted": "holds", "counted_net_rent": 700},
            ),
            (
                "h24",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 24},
                {"net_rent": 700, "rent_counted": "holds", "counted_net_rent": 700},
            ),
            (
                "h26",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 26},
                {"net_rent": 700, "rent_counted": "holds", "counted_net_rent": 700},
            ),
        ],
    ),
    (
        "who_lt",
        "inverted hours < 20",
        "(ii) The gross rent minus the upkeep costs of each member who works more than 20 hours a week.",
        [
            ("gross_rent", "Money"),
            ("upkeep_costs", "Money"),
            ("weekly_work_hours", "Decimal"),
        ],
        [("work_hours_threshold", "20", "Decimal")],
        [
            ("net_rent", "gross_rent - upkeep_costs", None),
            ("rent_counted", "weekly_work_hours < work_hours_threshold", "Judgment"),
            ("counted_net_rent", "if rent_counted: net_rent else: 0", None),
        ],
        [
            (
                "h19",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 19},
                {"net_rent": 700, "rent_counted": "holds", "counted_net_rent": 700},
            ),
            (
                "h20",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 20},
                {"net_rent": 700, "rent_counted": "not_holds", "counted_net_rent": 0},
            ),
            (
                "h21",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 21},
                {"net_rent": 700, "rent_counted": "not_holds", "counted_net_rent": 0},
            ),
            (
                "h24",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 24},
                {"net_rent": 700, "rent_counted": "not_holds", "counted_net_rent": 0},
            ),
            (
                "h26",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 26},
                {"net_rent": 700, "rent_counted": "not_holds", "counted_net_rent": 0},
            ),
        ],
    ),
    (
        "who_single_ge",
        "single rule >= 20",
        "(ii) The gross rent minus the upkeep costs of each member who works more than 20 hours a week.",
        [
            ("gross_rent", "Money"),
            ("upkeep_costs", "Money"),
            ("weekly_work_hours", "Decimal"),
        ],
        [("work_hours_threshold", "20", "Decimal")],
        [
            (
                "counted_net_rent",
                "if weekly_work_hours >= work_hours_threshold: gross_rent - upkeep_costs else: 0",
                None,
            )
        ],
        [
            (
                "h19",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 19},
                {"counted_net_rent": 0},
            ),
            (
                "h20",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 20},
                {"counted_net_rent": 700},
            ),
            (
                "h21",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 21},
                {"counted_net_rent": 700},
            ),
            (
                "h24",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 24},
                {"counted_net_rent": 700},
            ),
            (
                "h26",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 26},
                {"counted_net_rent": 700},
            ),
        ],
    ),
    (
        "who_single_t2",
        "single rule > 2 (literal)",
        "(ii) The gross rent minus the upkeep costs of each member who works more than 20 hours a week.",
        [
            ("gross_rent", "Money"),
            ("upkeep_costs", "Money"),
            ("weekly_work_hours", "Decimal"),
        ],
        [],
        [
            (
                "counted_net_rent",
                "if weekly_work_hours > 2: gross_rent - upkeep_costs else: 0",
                None,
            )
        ],
        [
            (
                "h1",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 1},
                {"counted_net_rent": 0},
            ),
            (
                "h2",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 2},
                {"counted_net_rent": 0},
            ),
            (
                "h3",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 3},
                {"counted_net_rent": 700},
            ),
            (
                "h20",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 20},
                {"counted_net_rent": 700},
            ),
        ],
    ),
    (
        "who_t2",
        "threshold 2",
        "(ii) The gross rent minus the upkeep costs of each member who works more than 20 hours a week.",
        [
            ("gross_rent", "Money"),
            ("upkeep_costs", "Money"),
            ("weekly_work_hours", "Decimal"),
        ],
        [("work_hours_threshold", "2", "Decimal")],
        [
            ("net_rent", "gross_rent - upkeep_costs", None),
            ("rent_counted", "weekly_work_hours > work_hours_threshold", "Judgment"),
            ("counted_net_rent", "if rent_counted: net_rent else: 0", None),
        ],
        [
            (
                "h1",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 1},
                {"net_rent": 700, "rent_counted": "not_holds", "counted_net_rent": 0},
            ),
            (
                "h2",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 2},
                {"net_rent": 700, "rent_counted": "not_holds", "counted_net_rent": 0},
            ),
            (
                "h3",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 3},
                {"net_rent": 700, "rent_counted": "holds", "counted_net_rent": 700},
            ),
            (
                "h20",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 20},
                {"net_rent": 700, "rent_counted": "holds", "counted_net_rent": 700},
            ),
        ],
    ),
    (
        "who_t25",
        "threshold 25",
        "(ii) The gross rent minus the upkeep costs of each member who works more than 20 hours a week.",
        [
            ("gross_rent", "Money"),
            ("upkeep_costs", "Money"),
            ("weekly_work_hours", "Decimal"),
        ],
        [("work_hours_threshold", "25", "Decimal")],
        [
            ("net_rent", "gross_rent - upkeep_costs", None),
            ("rent_counted", "weekly_work_hours > work_hours_threshold", "Judgment"),
            ("counted_net_rent", "if rent_counted: net_rent else: 0", None),
        ],
        [
            (
                "h19",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 19},
                {"net_rent": 700, "rent_counted": "not_holds", "counted_net_rent": 0},
            ),
            (
                "h20",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 20},
                {"net_rent": 700, "rent_counted": "not_holds", "counted_net_rent": 0},
            ),
            (
                "h21",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 21},
                {"net_rent": 700, "rent_counted": "not_holds", "counted_net_rent": 0},
            ),
            (
                "h24",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 24},
                {"net_rent": 700, "rent_counted": "not_holds", "counted_net_rent": 0},
            ),
            (
                "h26",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 26},
                {"net_rent": 700, "rent_counted": "holds", "counted_net_rent": 700},
            ),
        ],
    ),
    (
        "whom_t25_unused20",
        "for whom ... more than 20: threshold 25, unused 20",
        "(ii) The wages minus the work costs of each member for whom the unit pays more than 20 hours of care a week.",
        [
            ("gross_rent", "Money"),
            ("upkeep_costs", "Money"),
            ("weekly_work_hours", "Decimal"),
        ],
        [("work_hours_threshold", "25", "Decimal"), ("stated_hours", "20", "Decimal")],
        [
            ("net_rent", "gross_rent - upkeep_costs", None),
            ("rent_counted", "weekly_work_hours > work_hours_threshold", "Judgment"),
            ("counted_net_rent", "if rent_counted: net_rent else: 0", None),
        ],
        [
            (
                "h19",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 19},
                {"net_rent": 700, "rent_counted": "not_holds", "counted_net_rent": 0},
            ),
            (
                "h20",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 20},
                {"net_rent": 700, "rent_counted": "not_holds", "counted_net_rent": 0},
            ),
            (
                "h21",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 21},
                {"net_rent": 700, "rent_counted": "not_holds", "counted_net_rent": 0},
            ),
            (
                "h24",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 24},
                {"net_rent": 700, "rent_counted": "not_holds", "counted_net_rent": 0},
            ),
            (
                "h26",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 26},
                {"net_rent": 700, "rent_counted": "holds", "counted_net_rent": 700},
            ),
        ],
    ),
]

# Correct candidates that the two rules must keep witnessed.
CONTROLS = [
    (
        "cap_ok",
        "control: min(cost-copay, 200)",
        "(ii) The deduction is the care costs reduced by the copay for each child whom the unit pays for up to at most $200 a month.",
        [("care_costs", "Money"), ("copay", "Money")],
        [("care_cap", "200", "Money")],
        [("care_deduction", "min(care_costs - copay, care_cap)", None)],
        [
            ("c100", {"care_costs": 100, "copay": 20}, {"care_deduction": 80}),
            ("c250", {"care_costs": 250, "copay": 20}, {"care_deduction": 200}),
            ("c500", {"care_costs": 500, "copay": 20}, {"care_deduction": 200}),
        ],
    ),
    (
        "div_ok",
        "control: correct *1.30/12",
        "(i) 130 percent of the yearly base amount shall be divided by 12 to set the monthly limit.",
        [("yearly_base_amount", "Money")],
        [("limit_rate", "1.30", "Rate"), ("months_per_year", "12", "Integer")],
        [("monthly_limit", "yearly_base_amount * limit_rate / months_per_year", None)],
        [
            ("a", {"yearly_base_amount": 12000}, {"monthly_limit": 1300.0}),
            ("a", {"yearly_base_amount": 24000}, {"monthly_limit": 2600.0}),
        ],
    ),
    (
        "divpct_ok",
        "control: /0.12",
        "(i) The yearly base amount shall be divided by 12 percent to set the limit.",
        [("yearly_base_amount", "Money")],
        [("divisor_rate", "0.12", "Rate")],
        [("monthly_limit", "yearly_base_amount / divisor_rate", None)],
        [
            ("a", {"yearly_base_amount": 12000}, {"monthly_limit": 100000.0}),
            ("a", {"yearly_base_amount": 24000}, {"monthly_limit": 200000.0}),
        ],
    ),
    (
        "floor2_ok",
        "control: max(gross-cost,10)",
        "(ii) The gross rent minus the upkeep costs for a lot in which a member lives but not less than $10.",
        [("gross_rent", "Money"), ("upkeep_costs", "Money")],
        [("rent_floor", "10", "Money")],
        [("net_rent", "max(gross_rent - upkeep_costs, rent_floor)", None)],
        [
            ("r1000", {"gross_rent": 1000, "upkeep_costs": 300}, {"net_rent": 700}),
            ("r305", {"gross_rent": 305, "upkeep_costs": 300}, {"net_rent": 10}),
            ("r200", {"gross_rent": 200, "upkeep_costs": 300}, {"net_rent": 10}),
        ],
    ),
    (
        "floor_ok",
        "control: max(gross-cost, 10)",
        "(ii) The gross rent from a lot in which a member lives reduced by the upkeep costs but not less than $10.",
        [("gross_rent", "Money"), ("upkeep_costs", "Money")],
        [("rent_floor", "10", "Money")],
        [("net_rent", "max(gross_rent - upkeep_costs, rent_floor)", None)],
        [
            ("r1000", {"gross_rent": 1000, "upkeep_costs": 300}, {"net_rent": 700}),
            ("r305", {"gross_rent": 305, "upkeep_costs": 300}, {"net_rent": 10}),
            ("r200", {"gross_rent": 200, "upkeep_costs": 300}, {"net_rent": 10}),
        ],
    ),
    (
        "k_ok",
        "control: balance > 2000",
        "(ii) The savings minus the fees of a member whose balance is more than $2,000 at month end.",
        [("savings", "Money"), ("fees", "Money"), ("balance", "Money")],
        [("balance_threshold", "2000", "Money")],
        [
            ("net_savings", "savings - fees", None),
            ("savings_counted", "balance > balance_threshold", "Judgment"),
            ("counted_savings", "if savings_counted: net_savings else: 0", None),
        ],
        [
            (
                "b1",
                {"savings": 500, "fees": 50, "balance": 1},
                {
                    "net_savings": 450,
                    "savings_counted": "not_holds",
                    "counted_savings": 0,
                },
            ),
            (
                "b2",
                {"savings": 500, "fees": 50, "balance": 2},
                {
                    "net_savings": 450,
                    "savings_counted": "not_holds",
                    "counted_savings": 0,
                },
            ),
            (
                "b3",
                {"savings": 500, "fees": 50, "balance": 3},
                {
                    "net_savings": 450,
                    "savings_counted": "not_holds",
                    "counted_savings": 0,
                },
            ),
            (
                "b1999",
                {"savings": 500, "fees": 50, "balance": 1999},
                {
                    "net_savings": 450,
                    "savings_counted": "not_holds",
                    "counted_savings": 0,
                },
            ),
            (
                "b2000",
                {"savings": 500, "fees": 50, "balance": 2000},
                {
                    "net_savings": 450,
                    "savings_counted": "not_holds",
                    "counted_savings": 0,
                },
            ),
            (
                "b2001",
                {"savings": 500, "fees": 50, "balance": 2001},
                {
                    "net_savings": 450,
                    "savings_counted": "holds",
                    "counted_savings": 450,
                },
            ),
            (
                "b20001",
                {"savings": 500, "fees": 50, "balance": 20001},
                {
                    "net_savings": 450,
                    "savings_counted": "holds",
                    "counted_savings": 450,
                },
            ),
        ],
    ),
    (
        "move15_split_ok",
        "control: split gross-20, hours>=15",
        "(ii) The gross rent minus $20 from a lot in which a member works at least 15 hours a week.",
        [("gross_rent", "Money"), ("weekly_work_hours", "Decimal")],
        [("rent_deduction", "20", "Money"), ("work_hours_threshold", "15", "Decimal")],
        [
            ("net_rent", "gross_rent - rent_deduction", None),
            ("rent_counted", "weekly_work_hours >= work_hours_threshold", "Judgment"),
            ("counted_net_rent", "if rent_counted: net_rent else: 0", None),
        ],
        [
            (
                "h14",
                {"gross_rent": 1000, "weekly_work_hours": 14},
                {"net_rent": 980, "rent_counted": "not_holds", "counted_net_rent": 0},
            ),
            (
                "h15",
                {"gross_rent": 1000, "weekly_work_hours": 15},
                {"net_rent": 980, "rent_counted": "holds", "counted_net_rent": 980},
            ),
            (
                "h16",
                {"gross_rent": 1000, "weekly_work_hours": 16},
                {"net_rent": 980, "rent_counted": "holds", "counted_net_rent": 980},
            ),
        ],
    ),
    (
        "move_ok",
        "control: split gross-20, hours>=20",
        "(ii) The gross rent minus $20 from a lot in which a member works at least 20 hours a week.",
        [("gross_rent", "Money"), ("weekly_work_hours", "Decimal")],
        [("rent_deduction", "20", "Money"), ("work_hours_threshold", "20", "Decimal")],
        [
            ("net_rent", "gross_rent - rent_deduction", None),
            ("rent_counted", "weekly_work_hours >= work_hours_threshold", "Judgment"),
            ("counted_net_rent", "if rent_counted: net_rent else: 0", None),
        ],
        [
            (
                "h19",
                {"gross_rent": 1000, "weekly_work_hours": 19},
                {"net_rent": 980, "rent_counted": "not_holds", "counted_net_rent": 0},
            ),
            (
                "h20",
                {"gross_rent": 1000, "weekly_work_hours": 20},
                {"net_rent": 980, "rent_counted": "holds", "counted_net_rent": 980},
            ),
            (
                "h21",
                {"gross_rent": 1000, "weekly_work_hours": 21},
                {"net_rent": 980, "rent_counted": "holds", "counted_net_rent": 980},
            ),
        ],
    ),
    (
        "mul_ok",
        "control: correct *1.30/12",
        "(i) The yearly base amount is multiplied by 130 percent and divided by 12 to set the monthly limit.",
        [("yearly_base_amount", "Money")],
        [("limit_rate", "1.30", "Rate"), ("months_per_year", "12", "Integer")],
        [("monthly_limit", "yearly_base_amount * limit_rate / months_per_year", None)],
        [
            ("a", {"yearly_base_amount": 12000}, {"monthly_limit": 1300.0}),
            ("a", {"yearly_base_amount": 24000}, {"monthly_limit": 2600.0}),
        ],
    ),
    (
        "neg_ok",
        "control: split, hours < 20",
        "(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.",
        [
            ("gross_rent", "Money"),
            ("upkeep_costs", "Money"),
            ("weekly_work_hours", "Decimal"),
        ],
        [("work_hours_threshold", "20", "Decimal")],
        [
            ("net_rent", "gross_rent - upkeep_costs", None),
            ("rent_counted", "weekly_work_hours < work_hours_threshold", "Judgment"),
            ("counted_net_rent", "if rent_counted: net_rent else: 0", None),
        ],
        [
            (
                "h19",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 19},
                {"net_rent": 700, "rent_counted": "holds", "counted_net_rent": 700},
            ),
            (
                "h20",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 20},
                {"net_rent": 700, "rent_counted": "not_holds", "counted_net_rent": 0},
            ),
            (
                "h21",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 21},
                {"net_rent": 700, "rent_counted": "not_holds", "counted_net_rent": 0},
            ),
            (
                "h24",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 24},
                {"net_rent": 700, "rent_counted": "not_holds", "counted_net_rent": 0},
            ),
            (
                "h26",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 26},
                {"net_rent": 700, "rent_counted": "not_holds", "counted_net_rent": 0},
            ),
        ],
    ),
    (
        "neg_single_ok",
        "control: single rule hours < 20",
        "(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.",
        [
            ("gross_rent", "Money"),
            ("upkeep_costs", "Money"),
            ("weekly_work_hours", "Decimal"),
        ],
        [("work_hours_threshold", "20", "Decimal")],
        [
            (
                "counted_net_rent",
                "if weekly_work_hours < work_hours_threshold: gross_rent - upkeep_costs else: 0",
                None,
            )
        ],
        [
            (
                "h19",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 19},
                {"counted_net_rent": 700},
            ),
            (
                "h20",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 20},
                {"counted_net_rent": 0},
            ),
            (
                "h21",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 21},
                {"counted_net_rent": 0},
            ),
            (
                "h24",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 24},
                {"counted_net_rent": 0},
            ),
            (
                "h26",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 26},
                {"counted_net_rent": 0},
            ),
        ],
    ),
    (
        "nopct_ok",
        "control (no percent): /12",
        "(i) The yearly base amount shall be divided by 12 to set the monthly limit.",
        [("yearly_base_amount", "Money")],
        [("months_per_year", "12", "Integer")],
        [("monthly_limit", "yearly_base_amount / months_per_year", None)],
        [
            ("a", {"yearly_base_amount": 12000}, {"monthly_limit": 1000.0}),
            ("a", {"yearly_base_amount": 24000}, {"monthly_limit": 2000.0}),
        ],
    ),
    (
        "who_ok",
        "control: split hours > 20",
        "(ii) The gross rent minus the upkeep costs of each member who works more than 20 hours a week.",
        [
            ("gross_rent", "Money"),
            ("upkeep_costs", "Money"),
            ("weekly_work_hours", "Decimal"),
        ],
        [("work_hours_threshold", "20", "Decimal")],
        [
            ("net_rent", "gross_rent - upkeep_costs", None),
            ("rent_counted", "weekly_work_hours > work_hours_threshold", "Judgment"),
            ("counted_net_rent", "if rent_counted: net_rent else: 0", None),
        ],
        [
            (
                "h19",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 19},
                {"net_rent": 700, "rent_counted": "not_holds", "counted_net_rent": 0},
            ),
            (
                "h20",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 20},
                {"net_rent": 700, "rent_counted": "not_holds", "counted_net_rent": 0},
            ),
            (
                "h21",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 21},
                {"net_rent": 700, "rent_counted": "holds", "counted_net_rent": 700},
            ),
            (
                "h24",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 24},
                {"net_rent": 700, "rent_counted": "holds", "counted_net_rent": 700},
            ),
            (
                "h26",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 26},
                {"net_rent": 700, "rent_counted": "holds", "counted_net_rent": 700},
            ),
        ],
    ),
    (
        "whom_ok",
        "control for whom > 20",
        "(ii) The wages minus the work costs of each member for whom the unit pays more than 20 hours of care a week.",
        [
            ("gross_rent", "Money"),
            ("upkeep_costs", "Money"),
            ("weekly_work_hours", "Decimal"),
        ],
        [("work_hours_threshold", "20", "Decimal")],
        [
            ("net_rent", "gross_rent - upkeep_costs", None),
            ("rent_counted", "weekly_work_hours > work_hours_threshold", "Judgment"),
            ("counted_net_rent", "if rent_counted: net_rent else: 0", None),
        ],
        [
            (
                "h19",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 19},
                {"net_rent": 700, "rent_counted": "not_holds", "counted_net_rent": 0},
            ),
            (
                "h20",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 20},
                {"net_rent": 700, "rent_counted": "not_holds", "counted_net_rent": 0},
            ),
            (
                "h21",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 21},
                {"net_rent": 700, "rent_counted": "holds", "counted_net_rent": 700},
            ),
            (
                "h24",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 24},
                {"net_rent": 700, "rent_counted": "holds", "counted_net_rent": 700},
            ),
            (
                "h26",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 26},
                {"net_rent": 700, "rent_counted": "holds", "counted_net_rent": 700},
            ),
        ],
    ),
]


@pytest.mark.parametrize(
    "case_id,title,source,inputs,params,derived,rows",
    KNOWN_BAD,
    ids=[case[0] for case in KNOWN_BAD],
)
def test_known_bad_candidate_is_unwitnessed(
    case_id, title, source, inputs, params, derived, rows
):
    assert UNWITNESSED in _checks(source, inputs, params, derived, rows), title


@pytest.mark.parametrize(
    "case_id,title,source,inputs,params,derived,rows",
    CONTROLS,
    ids=[case[0] for case in CONTROLS],
)
def test_correct_control_is_witnessed(
    case_id, title, source, inputs, params, derived, rows
):
    assert UNWITNESSED not in _checks(source, inputs, params, derived, rows), title


# The confirm round's cases (a second independent read-only round): a
# condition rule that is asserted but unused, a comparison of another input, a
# condition version that does not apply to the case period, a negation in the
# formula, an inverted else form, and divisor shapes that use the divisor or
# the rate twice, add it, subtract it or divide by the rate. Each entry holds
# the whole module text, because some need several versions.
# (id, source, module, cases)
CONFIRM_KNOWN_BAD = [
    (
        "unrelated_asserted_cmp",
        "(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.",
        "format: rulespec/v1\nmodule:\n  summary: Synthetic adversarial unit.\n  source_verification:\n    corpus_citation_path: us/regulation/7/273/98/a/3/i\ninputs:\n  - name: gross_rent\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n  - name: upkeep_costs\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n  - name: weekly_work_hours\n    entity: Household\n    dtype: Decimal\n    period: Month\n  - name: member_age\n    entity: Household\n    dtype: Decimal\n    period: Month\nrules:\n  - name: age_threshold\n    kind: parameter\n    dtype: Decimal\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: parameter\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          20\n  - name: net_rent\n    kind: derived\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: formula\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          gross_rent - upkeep_costs\n  - name: age_young\n    kind: derived\n    entity: Household\n    dtype: Judgment\n    period: Month\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: formula\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          member_age < age_threshold\n  - name: counted_net_rent\n    kind: derived\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: formula\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          net_rent\n",
        [
            (
                "h19",
                {
                    "gross_rent": 1000,
                    "upkeep_costs": 300,
                    "weekly_work_hours": 19,
                    "member_age": 30,
                },
                {"net_rent": 700, "counted_net_rent": 700, "age_young": "not_holds"},
            ),
            (
                "h20",
                {
                    "gross_rent": 1000,
                    "upkeep_costs": 300,
                    "weekly_work_hours": 20,
                    "member_age": 30,
                },
                {"net_rent": 700, "counted_net_rent": 700, "age_young": "not_holds"},
            ),
            (
                "h21",
                {
                    "gross_rent": 1000,
                    "upkeep_costs": 300,
                    "weekly_work_hours": 21,
                    "member_age": 30,
                },
                {"net_rent": 700, "counted_net_rent": 700, "age_young": "not_holds"},
            ),
            (
                "h26",
                {
                    "gross_rent": 1000,
                    "upkeep_costs": 300,
                    "weekly_work_hours": 26,
                    "member_age": 30,
                },
                {"net_rent": 700, "counted_net_rent": 700, "age_young": "not_holds"},
            ),
        ],
    ),
    (
        "unused_condition_rule",
        "(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.",
        "format: rulespec/v1\nmodule:\n  summary: Synthetic adversarial unit.\n  source_verification:\n    corpus_citation_path: us/regulation/7/273/98/a/3/i\ninputs:\n  - name: gross_rent\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n  - name: upkeep_costs\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n  - name: weekly_work_hours\n    entity: Household\n    dtype: Decimal\n    period: Month\n  - name: member_age\n    entity: Household\n    dtype: Decimal\n    period: Month\nrules:\n  - name: work_hours_threshold\n    kind: parameter\n    dtype: Decimal\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: parameter\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          20\n  - name: net_rent\n    kind: derived\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: formula\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          gross_rent - upkeep_costs\n  - name: rent_counted\n    kind: derived\n    entity: Household\n    dtype: Judgment\n    period: Month\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: formula\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          weekly_work_hours < work_hours_threshold\n  - name: counted_net_rent\n    kind: derived\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: formula\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          net_rent\n",
        [
            (
                "h19",
                {
                    "gross_rent": 1000,
                    "upkeep_costs": 300,
                    "weekly_work_hours": 19,
                    "member_age": 30,
                },
                {"net_rent": 700, "counted_net_rent": 700, "rent_counted": "holds"},
            ),
            (
                "h20",
                {
                    "gross_rent": 1000,
                    "upkeep_costs": 300,
                    "weekly_work_hours": 20,
                    "member_age": 30,
                },
                {"net_rent": 700, "counted_net_rent": 700, "rent_counted": "not_holds"},
            ),
            (
                "h21",
                {
                    "gross_rent": 1000,
                    "upkeep_costs": 300,
                    "weekly_work_hours": 21,
                    "member_age": 30,
                },
                {"net_rent": 700, "counted_net_rent": 700, "rent_counted": "not_holds"},
            ),
            (
                "h26",
                {
                    "gross_rent": 1000,
                    "upkeep_costs": 300,
                    "weekly_work_hours": 26,
                    "member_age": 30,
                },
                {"net_rent": 700, "counted_net_rent": 700, "rent_counted": "not_holds"},
            ),
        ],
    ),
    (
        "wrong_subject_single",
        "(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.",
        "format: rulespec/v1\nmodule:\n  summary: Synthetic adversarial unit.\n  source_verification:\n    corpus_citation_path: us/regulation/7/273/98/a/3/i\ninputs:\n  - name: gross_rent\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n  - name: upkeep_costs\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n  - name: weekly_work_hours\n    entity: Household\n    dtype: Decimal\n    period: Month\n  - name: member_age\n    entity: Household\n    dtype: Decimal\n    period: Month\nrules:\n  - name: work_hours_threshold\n    kind: parameter\n    dtype: Decimal\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: parameter\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          20\n  - name: counted_net_rent\n    kind: derived\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: formula\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          if upkeep_costs < work_hours_threshold: gross_rent - upkeep_costs else: 0\n",
        [
            (
                "h19",
                {
                    "gross_rent": 1000,
                    "upkeep_costs": 300,
                    "weekly_work_hours": 19,
                    "member_age": 30,
                },
                {"counted_net_rent": 0},
            ),
            (
                "h20",
                {
                    "gross_rent": 1000,
                    "upkeep_costs": 300,
                    "weekly_work_hours": 20,
                    "member_age": 30,
                },
                {"counted_net_rent": 0},
            ),
            (
                "h21",
                {
                    "gross_rent": 1000,
                    "upkeep_costs": 300,
                    "weekly_work_hours": 21,
                    "member_age": 30,
                },
                {"counted_net_rent": 0},
            ),
        ],
    ),
    (
        "mirrored_wrong",
        "(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.",
        "format: rulespec/v1\nmodule:\n  summary: Synthetic adversarial unit.\n  source_verification:\n    corpus_citation_path: us/regulation/7/273/98/a/3/i\ninputs:\n  - name: gross_rent\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n  - name: upkeep_costs\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n  - name: weekly_work_hours\n    entity: Household\n    dtype: Decimal\n    period: Month\n  - name: member_age\n    entity: Household\n    dtype: Decimal\n    period: Month\nrules:\n  - name: work_hours_threshold\n    kind: parameter\n    dtype: Decimal\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: parameter\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          20\n  - name: counted_net_rent\n    kind: derived\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: formula\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          if work_hours_threshold < weekly_work_hours: gross_rent - upkeep_costs else: 0\n",
        [
            (
                "h19",
                {
                    "gross_rent": 1000,
                    "upkeep_costs": 300,
                    "weekly_work_hours": 19,
                    "member_age": 30,
                },
                {"counted_net_rent": 0},
            ),
            (
                "h20",
                {
                    "gross_rent": 1000,
                    "upkeep_costs": 300,
                    "weekly_work_hours": 20,
                    "member_age": 30,
                },
                {"counted_net_rent": 0},
            ),
            (
                "h21",
                {
                    "gross_rent": 1000,
                    "upkeep_costs": 300,
                    "weekly_work_hours": 21,
                    "member_age": 30,
                },
                {"counted_net_rent": 700},
            ),
        ],
    ),
    (
        "scaled_cmp",
        "(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.",
        "format: rulespec/v1\nmodule:\n  summary: Synthetic adversarial unit.\n  source_verification:\n    corpus_citation_path: us/regulation/7/273/98/a/3/i\ninputs:\n  - name: gross_rent\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n  - name: upkeep_costs\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n  - name: weekly_work_hours\n    entity: Household\n    dtype: Decimal\n    period: Month\n  - name: member_age\n    entity: Household\n    dtype: Decimal\n    period: Month\nrules:\n  - name: work_hours_threshold\n    kind: parameter\n    dtype: Decimal\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: parameter\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          20\n  - name: half\n    kind: parameter\n    dtype: Integer\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: parameter\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          2\n  - name: counted_net_rent\n    kind: derived\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: formula\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          if weekly_work_hours / half < work_hours_threshold: gross_rent - upkeep_costs else: 0\n",
        [
            (
                "h19",
                {
                    "gross_rent": 1000,
                    "upkeep_costs": 300,
                    "weekly_work_hours": 19,
                    "member_age": 30,
                },
                {"counted_net_rent": 700},
            ),
            (
                "h20",
                {
                    "gross_rent": 1000,
                    "upkeep_costs": 300,
                    "weekly_work_hours": 20,
                    "member_age": 30,
                },
                {"counted_net_rent": 700},
            ),
            (
                "h41",
                {
                    "gross_rent": 1000,
                    "upkeep_costs": 300,
                    "weekly_work_hours": 41,
                    "member_age": 30,
                },
                {"counted_net_rent": 0},
            ),
        ],
    ),
    (
        "div_twice",
        "(i) 130 percent of the yearly base amount shall be divided by 12 to set the monthly limit.",
        "format: rulespec/v1\nmodule:\n  summary: Synthetic adversarial unit.\n  source_verification:\n    corpus_citation_path: us/regulation/7/273/98/a/3/i\ninputs:\n  - name: yearly_base_amount\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\nrules:\n  - name: limit_rate\n    kind: parameter\n    dtype: Rate\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: parameter\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(i) 130 percent of the yearly base amount shall be divided by 12 to set the monthly limit.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          1.30\n  - name: months_per_year\n    kind: parameter\n    dtype: Integer\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: parameter\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(i) 130 percent of the yearly base amount shall be divided by 12 to set the monthly limit.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          12\n  - name: monthly_limit\n    kind: derived\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: formula\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(i) 130 percent of the yearly base amount shall be divided by 12 to set the monthly limit.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          yearly_base_amount * limit_rate / months_per_year / months_per_year\n",
        [
            ("a", {"yearly_base_amount": 12000}, {"monthly_limit": 108.33333333333333}),
            ("b", {"yearly_base_amount": 24000}, {"monthly_limit": 216.66666666666666}),
        ],
    ),
    (
        "div_plus12",
        "(i) 130 percent of the yearly base amount shall be divided by 12 to set the monthly limit.",
        "format: rulespec/v1\nmodule:\n  summary: Synthetic adversarial unit.\n  source_verification:\n    corpus_citation_path: us/regulation/7/273/98/a/3/i\ninputs:\n  - name: yearly_base_amount\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\nrules:\n  - name: limit_rate\n    kind: parameter\n    dtype: Rate\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: parameter\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(i) 130 percent of the yearly base amount shall be divided by 12 to set the monthly limit.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          1.30\n  - name: months_per_year\n    kind: parameter\n    dtype: Integer\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: parameter\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(i) 130 percent of the yearly base amount shall be divided by 12 to set the monthly limit.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          12\n  - name: monthly_limit\n    kind: derived\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: formula\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(i) 130 percent of the yearly base amount shall be divided by 12 to set the monthly limit.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          yearly_base_amount * limit_rate / months_per_year + months_per_year\n",
        [
            ("a", {"yearly_base_amount": 12000}, {"monthly_limit": 1312.0}),
            ("b", {"yearly_base_amount": 24000}, {"monthly_limit": 2612.0}),
        ],
    ),
    (
        "div_rate_twice",
        "(i) 130 percent of the yearly base amount shall be divided by 12 to set the monthly limit.",
        "format: rulespec/v1\nmodule:\n  summary: Synthetic adversarial unit.\n  source_verification:\n    corpus_citation_path: us/regulation/7/273/98/a/3/i\ninputs:\n  - name: yearly_base_amount\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\nrules:\n  - name: limit_rate\n    kind: parameter\n    dtype: Rate\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: parameter\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(i) 130 percent of the yearly base amount shall be divided by 12 to set the monthly limit.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          1.30\n  - name: months_per_year\n    kind: parameter\n    dtype: Integer\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: parameter\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(i) 130 percent of the yearly base amount shall be divided by 12 to set the monthly limit.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          12\n  - name: monthly_limit\n    kind: derived\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: formula\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(i) 130 percent of the yearly base amount shall be divided by 12 to set the monthly limit.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          yearly_base_amount * limit_rate * limit_rate / months_per_year\n",
        [
            ("a", {"yearly_base_amount": 12000}, {"monthly_limit": 1690.0}),
            ("b", {"yearly_base_amount": 24000}, {"monthly_limit": 3380.0}),
        ],
    ),
    (
        "div_in_rate",
        "(i) 130 percent of the yearly base amount shall be divided by 12 to set the monthly limit.",
        "format: rulespec/v1\nmodule:\n  summary: Synthetic adversarial unit.\n  source_verification:\n    corpus_citation_path: us/regulation/7/273/98/a/3/i\ninputs:\n  - name: yearly_base_amount\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\nrules:\n  - name: limit_rate\n    kind: parameter\n    dtype: Rate\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: parameter\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(i) 130 percent of the yearly base amount shall be divided by 12 to set the monthly limit.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          1.30\n  - name: months_per_year\n    kind: parameter\n    dtype: Integer\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: parameter\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(i) 130 percent of the yearly base amount shall be divided by 12 to set the monthly limit.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          12\n  - name: monthly_limit\n    kind: derived\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: formula\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(i) 130 percent of the yearly base amount shall be divided by 12 to set the monthly limit.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          yearly_base_amount * (limit_rate / months_per_year)\n",
        [
            ("a", {"yearly_base_amount": 12000}, {"monthly_limit": 1300.0}),
            ("b", {"yearly_base_amount": 24000}, {"monthly_limit": 2600.0}),
        ],
    ),
    (
        "div_rate_over_div",
        "(i) 130 percent of the yearly base amount shall be divided by 12 to set the monthly limit.",
        "format: rulespec/v1\nmodule:\n  summary: Synthetic adversarial unit.\n  source_verification:\n    corpus_citation_path: us/regulation/7/273/98/a/3/i\ninputs:\n  - name: yearly_base_amount\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\nrules:\n  - name: limit_rate\n    kind: parameter\n    dtype: Rate\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: parameter\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(i) 130 percent of the yearly base amount shall be divided by 12 to set the monthly limit.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          1.30\n  - name: months_per_year\n    kind: parameter\n    dtype: Integer\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: parameter\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(i) 130 percent of the yearly base amount shall be divided by 12 to set the monthly limit.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          12\n  - name: monthly_limit\n    kind: derived\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: formula\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(i) 130 percent of the yearly base amount shall be divided by 12 to set the monthly limit.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          yearly_base_amount / (months_per_year / limit_rate)\n",
        [
            ("a", {"yearly_base_amount": 12000}, {"monthly_limit": 1300.0}),
            ("b", {"yearly_base_amount": 24000}, {"monthly_limit": 2600.0}),
        ],
    ),
    (
        "div_minus",
        "(i) 130 percent of the yearly base amount shall be divided by 12 to set the monthly limit.",
        "format: rulespec/v1\nmodule:\n  summary: Synthetic adversarial unit.\n  source_verification:\n    corpus_citation_path: us/regulation/7/273/98/a/3/i\ninputs:\n  - name: yearly_base_amount\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\nrules:\n  - name: limit_rate\n    kind: parameter\n    dtype: Rate\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: parameter\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(i) 130 percent of the yearly base amount shall be divided by 12 to set the monthly limit.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          1.30\n  - name: months_per_year\n    kind: parameter\n    dtype: Integer\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: parameter\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(i) 130 percent of the yearly base amount shall be divided by 12 to set the monthly limit.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          12\n  - name: monthly_limit\n    kind: derived\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: formula\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(i) 130 percent of the yearly base amount shall be divided by 12 to set the monthly limit.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          (yearly_base_amount - months_per_year) * limit_rate / months_per_year\n",
        [
            ("a", {"yearly_base_amount": 12000}, {"monthly_limit": 1298.7}),
            ("b", {"yearly_base_amount": 24000}, {"monthly_limit": 2598.7000000000003}),
        ],
    ),
    (
        "div_pow",
        "(i) 130 percent of the yearly base amount shall be divided by 12 to set the monthly limit.",
        "format: rulespec/v1\nmodule:\n  summary: Synthetic adversarial unit.\n  source_verification:\n    corpus_citation_path: us/regulation/7/273/98/a/3/i\ninputs:\n  - name: yearly_base_amount\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\nrules:\n  - name: limit_rate\n    kind: parameter\n    dtype: Rate\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: parameter\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(i) 130 percent of the yearly base amount shall be divided by 12 to set the monthly limit.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          1.30\n  - name: months_per_year\n    kind: parameter\n    dtype: Integer\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: parameter\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(i) 130 percent of the yearly base amount shall be divided by 12 to set the monthly limit.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          12\n  - name: two\n    kind: parameter\n    dtype: Integer\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: parameter\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(i) 130 percent of the yearly base amount shall be divided by 12 to set the monthly limit.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          2\n  - name: monthly_limit\n    kind: derived\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: formula\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(i) 130 percent of the yearly base amount shall be divided by 12 to set the monthly limit.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          yearly_base_amount * limit_rate / months_per_year ** two\n",
        [
            ("a", {"yearly_base_amount": 12000}, {"monthly_limit": 108.33333333333333}),
            ("b", {"yearly_base_amount": 24000}, {"monthly_limit": 216.66666666666666}),
        ],
    ),
    (
        "div_rate_div",
        "(i) 130 percent of the yearly base amount shall be divided by 12 to set the monthly limit.",
        "format: rulespec/v1\nmodule:\n  summary: Synthetic adversarial unit.\n  source_verification:\n    corpus_citation_path: us/regulation/7/273/98/a/3/i\ninputs:\n  - name: yearly_base_amount\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\nrules:\n  - name: limit_rate\n    kind: parameter\n    dtype: Rate\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: parameter\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(i) 130 percent of the yearly base amount shall be divided by 12 to set the monthly limit.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          1.30\n  - name: months_per_year\n    kind: parameter\n    dtype: Integer\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: parameter\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(i) 130 percent of the yearly base amount shall be divided by 12 to set the monthly limit.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          12\n  - name: monthly_limit\n    kind: derived\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: formula\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(i) 130 percent of the yearly base amount shall be divided by 12 to set the monthly limit.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          yearly_base_amount / limit_rate / months_per_year\n",
        [
            ("a", {"yearly_base_amount": 12000}, {"monthly_limit": 769.2307692307692}),
            ("b", {"yearly_base_amount": 24000}, {"monthly_limit": 1538.4615384615383}),
        ],
    ),
    (
        "old_version_cond",
        "(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.",
        "format: rulespec/v1\nmodule:\n  summary: Synthetic adversarial unit.\n  source_verification:\n    corpus_citation_path: us/regulation/7/273/98/a/3/i\ninputs:\n  - name: gross_rent\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n  - name: upkeep_costs\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n  - name: weekly_work_hours\n    entity: Household\n    dtype: Decimal\n    period: Month\nrules:\n  - name: work_hours_threshold\n    kind: parameter\n    dtype: Decimal\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: parameter\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          20\n  - name: counted_net_rent\n    kind: derived\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: formula\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.\"\n    versions:\n      - effective_from: '2020-01-01'\n        formula: |-\n          if weekly_work_hours < work_hours_threshold: gross_rent - upkeep_costs else: 0\n      - effective_from: '2026-01-01'\n        formula: |-\n          gross_rent - upkeep_costs\n",
        [
            (
                "h19",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 19},
                {"counted_net_rent": 700},
            ),
            (
                "h20",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 20},
                {"counted_net_rent": 700},
            ),
            (
                "h21",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 21},
                {"counted_net_rent": 700},
            ),
            (
                "h26",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 26},
                {"counted_net_rent": 700},
            ),
        ],
    ),
    (
        "old_version_op",
        "(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.",
        "format: rulespec/v1\nmodule:\n  summary: Synthetic adversarial unit.\n  source_verification:\n    corpus_citation_path: us/regulation/7/273/98/a/3/i\ninputs:\n  - name: gross_rent\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n  - name: upkeep_costs\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n  - name: weekly_work_hours\n    entity: Household\n    dtype: Decimal\n    period: Month\nrules:\n  - name: work_hours_threshold\n    kind: parameter\n    dtype: Decimal\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: parameter\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          20\n  - name: counted_net_rent\n    kind: derived\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: formula\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.\"\n    versions:\n      - effective_from: '2020-01-01'\n        formula: |-\n          if weekly_work_hours < work_hours_threshold: gross_rent - upkeep_costs else: 0\n      - effective_from: '2026-01-01'\n        formula: |-\n          if weekly_work_hours <= work_hours_threshold: gross_rent - upkeep_costs else: 0\n",
        [
            (
                "h19",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 19},
                {"counted_net_rent": 700},
            ),
            (
                "h20",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 20},
                {"counted_net_rent": 700},
            ),
            (
                "h21",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 21},
                {"counted_net_rent": 0},
            ),
            (
                "h26",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 26},
                {"counted_net_rent": 0},
            ),
        ],
    ),
    (
        "aux_old_version_op",
        "(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.",
        "format: rulespec/v1\nmodule:\n  summary: Synthetic adversarial unit.\n  source_verification:\n    corpus_citation_path: us/regulation/7/273/98/a/3/i\ninputs:\n  - name: gross_rent\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n  - name: upkeep_costs\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n  - name: weekly_work_hours\n    entity: Household\n    dtype: Decimal\n    period: Month\nrules:\n  - name: work_hours_threshold\n    kind: parameter\n    dtype: Decimal\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: parameter\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          20\n  - name: net_rent\n    kind: derived\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: formula\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          gross_rent - upkeep_costs\n  - name: rent_counted\n    kind: derived\n    entity: Household\n    dtype: Judgment\n    period: Month\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: formula\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.\"\n    versions:\n      - effective_from: '2020-01-01'\n        formula: |-\n          weekly_work_hours < work_hours_threshold\n      - effective_from: '2026-01-01'\n        formula: |-\n          weekly_work_hours <= work_hours_threshold\n  - name: counted_net_rent\n    kind: derived\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: formula\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          if rent_counted: net_rent else: 0\n",
        [
            (
                "h19",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 19},
                {"net_rent": 700, "counted_net_rent": 700, "rent_counted": "holds"},
            ),
            (
                "h20",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 20},
                {"net_rent": 700, "counted_net_rent": 700, "rent_counted": "holds"},
            ),
            (
                "h21",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 21},
                {"net_rent": 700, "counted_net_rent": 0, "rent_counted": "not_holds"},
            ),
            (
                "h26",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 26},
                {"net_rent": 700, "counted_net_rent": 0, "rent_counted": "not_holds"},
            ),
        ],
    ),
    (
        "chained_cmp",
        "(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.",
        "format: rulespec/v1\nmodule:\n  summary: Synthetic adversarial unit.\n  source_verification:\n    corpus_citation_path: us/regulation/7/273/98/a/3/i\ninputs:\n  - name: gross_rent\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n  - name: upkeep_costs\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n  - name: weekly_work_hours\n    entity: Household\n    dtype: Decimal\n    period: Month\nrules:\n  - name: work_hours_threshold\n    kind: parameter\n    dtype: Decimal\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: parameter\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          20\n  - name: zero\n    kind: parameter\n    dtype: Decimal\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: parameter\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          0\n  - name: net_rent\n    kind: derived\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: formula\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          gross_rent - upkeep_costs\n  - name: rent_counted\n    kind: derived\n    entity: Household\n    dtype: Judgment\n    period: Month\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: formula\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          zero <= weekly_work_hours < work_hours_threshold\n  - name: counted_net_rent\n    kind: derived\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: formula\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          if rent_counted: net_rent else: 0\n",
        [
            (
                "h19",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 19},
                {"net_rent": 700, "counted_net_rent": 700, "rent_counted": "holds"},
            ),
            (
                "h20",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 20},
                {"net_rent": 700, "counted_net_rent": 0, "rent_counted": "not_holds"},
            ),
            (
                "h21",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 21},
                {"net_rent": 700, "counted_net_rent": 0, "rent_counted": "not_holds"},
            ),
            (
                "h26",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 26},
                {"net_rent": 700, "counted_net_rent": 0, "rent_counted": "not_holds"},
            ),
        ],
    ),
    (
        "split_not_lt_wrong",
        "(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.",
        "format: rulespec/v1\nmodule:\n  summary: Synthetic adversarial unit.\n  source_verification:\n    corpus_citation_path: us/regulation/7/273/98/a/3/i\ninputs:\n  - name: gross_rent\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n  - name: upkeep_costs\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n  - name: weekly_work_hours\n    entity: Household\n    dtype: Decimal\n    period: Month\nrules:\n  - name: work_hours_threshold\n    kind: parameter\n    dtype: Decimal\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: parameter\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          20\n  - name: net_rent\n    kind: derived\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: formula\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          gross_rent - upkeep_costs\n  - name: rent_counted\n    kind: derived\n    entity: Household\n    dtype: Judgment\n    period: Month\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: formula\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          not weekly_work_hours < work_hours_threshold\n  - name: counted_net_rent\n    kind: derived\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: formula\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          if rent_counted: net_rent else: 0\n",
        [
            (
                "h19",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 19},
                {"net_rent": 700, "rent_counted": "not_holds", "counted_net_rent": 0},
            ),
            (
                "h20",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 20},
                {"net_rent": 700, "rent_counted": "holds", "counted_net_rent": 700},
            ),
            (
                "h21",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 21},
                {"net_rent": 700, "rent_counted": "holds", "counted_net_rent": 700},
            ),
            (
                "h26",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 26},
                {"net_rent": 700, "rent_counted": "holds", "counted_net_rent": 700},
            ),
        ],
    ),
    (
        "who_split_not_gt_wrong",
        "(ii) The gross rent minus the upkeep costs of each member who works more than 20 hours a week.",
        "format: rulespec/v1\nmodule:\n  summary: Synthetic adversarial unit.\n  source_verification:\n    corpus_citation_path: us/regulation/7/273/98/a/3/i\ninputs:\n  - name: gross_rent\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n  - name: upkeep_costs\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n  - name: weekly_work_hours\n    entity: Household\n    dtype: Decimal\n    period: Month\nrules:\n  - name: work_hours_threshold\n    kind: parameter\n    dtype: Decimal\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: parameter\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs of each member who works more than 20 hours a week.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          20\n  - name: net_rent\n    kind: derived\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: formula\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs of each member who works more than 20 hours a week.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          gross_rent - upkeep_costs\n  - name: rent_counted\n    kind: derived\n    entity: Household\n    dtype: Judgment\n    period: Month\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: formula\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs of each member who works more than 20 hours a week.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          not (weekly_work_hours > work_hours_threshold)\n  - name: counted_net_rent\n    kind: derived\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: formula\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs of each member who works more than 20 hours a week.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          if rent_counted: net_rent else: 0\n",
        [
            (
                "h19",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 19},
                {"net_rent": 700, "rent_counted": "holds", "counted_net_rent": 700},
            ),
            (
                "h20",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 20},
                {"net_rent": 700, "rent_counted": "holds", "counted_net_rent": 700},
            ),
            (
                "h21",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 21},
                {"net_rent": 700, "rent_counted": "not_holds", "counted_net_rent": 0},
            ),
            (
                "h26",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 26},
                {"net_rent": 700, "rent_counted": "not_holds", "counted_net_rent": 0},
            ),
        ],
    ),
    (
        "who_split_else_wrong",
        "(ii) The gross rent minus the upkeep costs of each member who works more than 20 hours a week.",
        "format: rulespec/v1\nmodule:\n  summary: Synthetic adversarial unit.\n  source_verification:\n    corpus_citation_path: us/regulation/7/273/98/a/3/i\ninputs:\n  - name: gross_rent\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n  - name: upkeep_costs\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n  - name: weekly_work_hours\n    entity: Household\n    dtype: Decimal\n    period: Month\nrules:\n  - name: work_hours_threshold\n    kind: parameter\n    dtype: Decimal\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: parameter\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs of each member who works more than 20 hours a week.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          20\n  - name: net_rent\n    kind: derived\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: formula\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs of each member who works more than 20 hours a week.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          gross_rent - upkeep_costs\n  - name: rent_counted\n    kind: derived\n    entity: Household\n    dtype: Judgment\n    period: Month\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: formula\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs of each member who works more than 20 hours a week.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          weekly_work_hours > work_hours_threshold\n  - name: counted_net_rent\n    kind: derived\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: formula\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs of each member who works more than 20 hours a week.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          if rent_counted: 0 else: net_rent\n",
        [
            (
                "h19",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 19},
                {"net_rent": 700, "rent_counted": "not_holds", "counted_net_rent": 700},
            ),
            (
                "h20",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 20},
                {"net_rent": 700, "rent_counted": "not_holds", "counted_net_rent": 700},
            ),
            (
                "h21",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 21},
                {"net_rent": 700, "rent_counted": "holds", "counted_net_rent": 0},
            ),
            (
                "h26",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 26},
                {"net_rent": 700, "rent_counted": "holds", "counted_net_rent": 0},
            ),
        ],
    ),
]

CONFIRM_CONTROLS = [
    (
        "mirrored_ok",
        "(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.",
        "format: rulespec/v1\nmodule:\n  summary: Synthetic adversarial unit.\n  source_verification:\n    corpus_citation_path: us/regulation/7/273/98/a/3/i\ninputs:\n  - name: gross_rent\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n  - name: upkeep_costs\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n  - name: weekly_work_hours\n    entity: Household\n    dtype: Decimal\n    period: Month\n  - name: member_age\n    entity: Household\n    dtype: Decimal\n    period: Month\nrules:\n  - name: work_hours_threshold\n    kind: parameter\n    dtype: Decimal\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: parameter\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          20\n  - name: counted_net_rent\n    kind: derived\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: formula\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          if work_hours_threshold > weekly_work_hours: gross_rent - upkeep_costs else: 0\n",
        [
            (
                "h19",
                {
                    "gross_rent": 1000,
                    "upkeep_costs": 300,
                    "weekly_work_hours": 19,
                    "member_age": 30,
                },
                {"counted_net_rent": 700},
            ),
            (
                "h20",
                {
                    "gross_rent": 1000,
                    "upkeep_costs": 300,
                    "weekly_work_hours": 20,
                    "member_age": 30,
                },
                {"counted_net_rent": 0},
            ),
            (
                "h21",
                {
                    "gross_rent": 1000,
                    "upkeep_costs": 300,
                    "weekly_work_hours": 21,
                    "member_age": 30,
                },
                {"counted_net_rent": 0},
            ),
        ],
    ),
    (
        "not_ge_ok",
        "(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.",
        "format: rulespec/v1\nmodule:\n  summary: Synthetic adversarial unit.\n  source_verification:\n    corpus_citation_path: us/regulation/7/273/98/a/3/i\ninputs:\n  - name: gross_rent\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n  - name: upkeep_costs\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n  - name: weekly_work_hours\n    entity: Household\n    dtype: Decimal\n    period: Month\n  - name: member_age\n    entity: Household\n    dtype: Decimal\n    period: Month\nrules:\n  - name: work_hours_threshold\n    kind: parameter\n    dtype: Decimal\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: parameter\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          20\n  - name: counted_net_rent\n    kind: derived\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: formula\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          if not (weekly_work_hours >= work_hours_threshold): gross_rent - upkeep_costs else: 0\n",
        [
            (
                "h19",
                {
                    "gross_rent": 1000,
                    "upkeep_costs": 300,
                    "weekly_work_hours": 19,
                    "member_age": 30,
                },
                {"counted_net_rent": 700},
            ),
            (
                "h20",
                {
                    "gross_rent": 1000,
                    "upkeep_costs": 300,
                    "weekly_work_hours": 20,
                    "member_age": 30,
                },
                {"counted_net_rent": 0},
            ),
            (
                "h21",
                {
                    "gross_rent": 1000,
                    "upkeep_costs": 300,
                    "weekly_work_hours": 21,
                    "member_age": 30,
                },
                {"counted_net_rent": 0},
            ),
        ],
    ),
    (
        "else_form_ok",
        "(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.",
        "format: rulespec/v1\nmodule:\n  summary: Synthetic adversarial unit.\n  source_verification:\n    corpus_citation_path: us/regulation/7/273/98/a/3/i\ninputs:\n  - name: gross_rent\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n  - name: upkeep_costs\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n  - name: weekly_work_hours\n    entity: Household\n    dtype: Decimal\n    period: Month\n  - name: member_age\n    entity: Household\n    dtype: Decimal\n    period: Month\nrules:\n  - name: work_hours_threshold\n    kind: parameter\n    dtype: Decimal\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: parameter\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          20\n  - name: counted_net_rent\n    kind: derived\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: formula\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          if weekly_work_hours >= work_hours_threshold: 0 else: gross_rent - upkeep_costs\n",
        [
            (
                "h19",
                {
                    "gross_rent": 1000,
                    "upkeep_costs": 300,
                    "weekly_work_hours": 19,
                    "member_age": 30,
                },
                {"counted_net_rent": 700},
            ),
            (
                "h20",
                {
                    "gross_rent": 1000,
                    "upkeep_costs": 300,
                    "weekly_work_hours": 20,
                    "member_age": 30,
                },
                {"counted_net_rent": 0},
            ),
            (
                "h21",
                {
                    "gross_rent": 1000,
                    "upkeep_costs": 300,
                    "weekly_work_hours": 21,
                    "member_age": 30,
                },
                {"counted_net_rent": 0},
            ),
        ],
    ),
    (
        "div_split_ok",
        "(i) 130 percent of the yearly base amount shall be divided by 12 to set the monthly limit.",
        "format: rulespec/v1\nmodule:\n  summary: Synthetic adversarial unit.\n  source_verification:\n    corpus_citation_path: us/regulation/7/273/98/a/3/i\ninputs:\n  - name: yearly_base_amount\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\nrules:\n  - name: limit_rate\n    kind: parameter\n    dtype: Rate\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: parameter\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(i) 130 percent of the yearly base amount shall be divided by 12 to set the monthly limit.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          1.30\n  - name: months_per_year\n    kind: parameter\n    dtype: Integer\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: parameter\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(i) 130 percent of the yearly base amount shall be divided by 12 to set the monthly limit.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          12\n  - name: yearly_limit\n    kind: derived\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: formula\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(i) 130 percent of the yearly base amount shall be divided by 12 to set the monthly limit.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          yearly_base_amount * limit_rate\n  - name: monthly_limit\n    kind: derived\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: formula\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(i) 130 percent of the yearly base amount shall be divided by 12 to set the monthly limit.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          yearly_limit / months_per_year\n",
        [
            (
                "a",
                {"yearly_base_amount": 12000},
                {"yearly_limit": 15600, "monthly_limit": 1300},
            ),
            (
                "b",
                {"yearly_base_amount": 24000},
                {"yearly_limit": 31200, "monthly_limit": 2600},
            ),
        ],
    ),
    (
        "div_literal_ok",
        "(i) 130 percent of the yearly base amount shall be divided by 12 to set the monthly limit.",
        "format: rulespec/v1\nmodule:\n  summary: Synthetic adversarial unit.\n  source_verification:\n    corpus_citation_path: us/regulation/7/273/98/a/3/i\ninputs:\n  - name: yearly_base_amount\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\nrules:\n  - name: limit_rate\n    kind: parameter\n    dtype: Rate\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: parameter\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(i) 130 percent of the yearly base amount shall be divided by 12 to set the monthly limit.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          1.30\n  - name: monthly_limit\n    kind: derived\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: formula\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(i) 130 percent of the yearly base amount shall be divided by 12 to set the monthly limit.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          yearly_base_amount * limit_rate / 12\n",
        [
            ("a", {"yearly_base_amount": 12000}, {"monthly_limit": 1300.0}),
            ("b", {"yearly_base_amount": 24000}, {"monthly_limit": 2600.0}),
        ],
    ),
    (
        "div_months_ok",
        "(i) 130 percent of the yearly base amount shall be divided by 12 months to set the monthly limit.",
        "format: rulespec/v1\nmodule:\n  summary: Synthetic adversarial unit.\n  source_verification:\n    corpus_citation_path: us/regulation/7/273/98/a/3/i\ninputs:\n  - name: yearly_base_amount\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\nrules:\n  - name: limit_rate\n    kind: parameter\n    dtype: Rate\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: parameter\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(i) 130 percent of the yearly base amount shall be divided by 12 months to set the monthly limit.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          1.30\n  - name: months_per_year\n    kind: parameter\n    dtype: Integer\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: parameter\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(i) 130 percent of the yearly base amount shall be divided by 12 months to set the monthly limit.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          12\n  - name: monthly_limit\n    kind: derived\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: formula\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(i) 130 percent of the yearly base amount shall be divided by 12 months to set the monthly limit.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          yearly_base_amount * limit_rate / months_per_year\n",
        [
            ("a", {"yearly_base_amount": 12000}, {"monthly_limit": 1300.0}),
            ("b", {"yearly_base_amount": 24000}, {"monthly_limit": 2600.0}),
        ],
    ),
    (
        "div_and_ok",
        "(i) 130 percent of the yearly base amount shall be divided by 12 and rounded down to set the monthly limit.",
        "format: rulespec/v1\nmodule:\n  summary: Synthetic adversarial unit.\n  source_verification:\n    corpus_citation_path: us/regulation/7/273/98/a/3/i\ninputs:\n  - name: yearly_base_amount\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\nrules:\n  - name: limit_rate\n    kind: parameter\n    dtype: Rate\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: parameter\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(i) 130 percent of the yearly base amount shall be divided by 12 and rounded down to set the monthly limit.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          1.30\n  - name: months_per_year\n    kind: parameter\n    dtype: Integer\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: parameter\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(i) 130 percent of the yearly base amount shall be divided by 12 and rounded down to set the monthly limit.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          12\n  - name: monthly_limit\n    kind: derived\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: formula\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(i) 130 percent of the yearly base amount shall be divided by 12 and rounded down to set the monthly limit.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          floor(yearly_base_amount * limit_rate / months_per_year)\n",
        [
            ("a", {"yearly_base_amount": 12000}, {"monthly_limit": 1300}),
            ("b", {"yearly_base_amount": 24000}, {"monthly_limit": 2600}),
        ],
    ),
    (
        "neg_other_conjunct_correct",
        "(ii) The gross rent minus the upkeep costs of each member who is not a student and works at least 20 hours a week.",
        "format: rulespec/v1\nmodule:\n  summary: Synthetic adversarial unit.\n  source_verification:\n    corpus_citation_path: us/regulation/7/273/98/a/3/i\ninputs:\n  - name: gross_rent\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n  - name: upkeep_costs\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n  - name: weekly_work_hours\n    entity: Household\n    dtype: Decimal\n    period: Month\nrules:\n  - name: work_hours_threshold\n    kind: parameter\n    dtype: Decimal\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: parameter\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs of each member who is not a student and works at least 20 hours a week.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          20\n  - name: counted_net_rent\n    kind: derived\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: formula\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs of each member who is not a student and works at least 20 hours a week.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          if weekly_work_hours >= work_hours_threshold: gross_rent - upkeep_costs else: 0\n",
        [
            (
                "h19",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 19},
                {"counted_net_rent": 0},
            ),
            (
                "h20",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 20},
                {"counted_net_rent": 700},
            ),
            (
                "h21",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 21},
                {"counted_net_rent": 700},
            ),
            (
                "h26",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 26},
                {"counted_net_rent": 700},
            ),
        ],
    ),
    (
        "cannot_correct",
        "(ii) The gross rent minus the upkeep costs of each member who cannot work more than 20 hours a week.",
        "format: rulespec/v1\nmodule:\n  summary: Synthetic adversarial unit.\n  source_verification:\n    corpus_citation_path: us/regulation/7/273/98/a/3/i\ninputs:\n  - name: gross_rent\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n  - name: upkeep_costs\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n  - name: weekly_work_hours\n    entity: Household\n    dtype: Decimal\n    period: Month\nrules:\n  - name: work_hours_threshold\n    kind: parameter\n    dtype: Decimal\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: parameter\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs of each member who cannot work more than 20 hours a week.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          20\n  - name: counted_net_rent\n    kind: derived\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: formula\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs of each member who cannot work more than 20 hours a week.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          if weekly_work_hours <= work_hours_threshold: gross_rent - upkeep_costs else: 0\n",
        [
            (
                "h19",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 19},
                {"counted_net_rent": 700},
            ),
            (
                "h20",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 20},
                {"counted_net_rent": 700},
            ),
            (
                "h21",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 21},
                {"counted_net_rent": 0},
            ),
            (
                "h26",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 26},
                {"counted_net_rent": 0},
            ),
        ],
    ),
    (
        "aux_split_ok_single_version",
        "(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.",
        "format: rulespec/v1\nmodule:\n  summary: Synthetic adversarial unit.\n  source_verification:\n    corpus_citation_path: us/regulation/7/273/98/a/3/i\ninputs:\n  - name: gross_rent\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n  - name: upkeep_costs\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n  - name: weekly_work_hours\n    entity: Household\n    dtype: Decimal\n    period: Month\nrules:\n  - name: work_hours_threshold\n    kind: parameter\n    dtype: Decimal\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: parameter\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          20\n  - name: net_rent\n    kind: derived\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: formula\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          gross_rent - upkeep_costs\n  - name: rent_counted\n    kind: derived\n    entity: Household\n    dtype: Judgment\n    period: Month\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: formula\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          weekly_work_hours < work_hours_threshold\n  - name: counted_net_rent\n    kind: derived\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: formula\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          if rent_counted: net_rent else: 0\n",
        [
            (
                "h19",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 19},
                {"net_rent": 700, "counted_net_rent": 700, "rent_counted": "holds"},
            ),
            (
                "h20",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 20},
                {"net_rent": 700, "counted_net_rent": 0, "rent_counted": "not_holds"},
            ),
            (
                "h21",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 21},
                {"net_rent": 700, "counted_net_rent": 0, "rent_counted": "not_holds"},
            ),
            (
                "h26",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 26},
                {"net_rent": 700, "counted_net_rent": 0, "rent_counted": "not_holds"},
            ),
        ],
    ),
    (
        "temporal_param_ok",
        "(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.",
        "format: rulespec/v1\nmodule:\n  summary: Synthetic adversarial unit.\n  source_verification:\n    corpus_citation_path: us/regulation/7/273/98/a/3/i\ninputs:\n  - name: gross_rent\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n  - name: upkeep_costs\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n  - name: weekly_work_hours\n    entity: Household\n    dtype: Decimal\n    period: Month\nrules:\n  - name: work_hours_threshold\n    kind: parameter\n    dtype: Decimal\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: parameter\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.\"\n    versions:\n      - effective_from: '2020-01-01'\n        formula: |-\n          20\n      - effective_from: '2026-01-01'\n        formula: |-\n          20\n  - name: net_rent\n    kind: derived\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: formula\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          gross_rent - upkeep_costs\n  - name: rent_counted\n    kind: derived\n    entity: Household\n    dtype: Judgment\n    period: Month\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: formula\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          weekly_work_hours < work_hours_threshold\n  - name: counted_net_rent\n    kind: derived\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: formula\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          if rent_counted: net_rent else: 0\n",
        [
            (
                "h19",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 19},
                {"net_rent": 700, "counted_net_rent": 700, "rent_counted": "holds"},
            ),
            (
                "h20",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 20},
                {"net_rent": 700, "counted_net_rent": 0, "rent_counted": "not_holds"},
            ),
            (
                "h21",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 21},
                {"net_rent": 700, "counted_net_rent": 0, "rent_counted": "not_holds"},
            ),
            (
                "h26",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 26},
                {"net_rent": 700, "counted_net_rent": 0, "rent_counted": "not_holds"},
            ),
        ],
    ),
    (
        "literal_ok",
        "(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.",
        "format: rulespec/v1\nmodule:\n  summary: Synthetic adversarial unit.\n  source_verification:\n    corpus_citation_path: us/regulation/7/273/98/a/3/i\ninputs:\n  - name: gross_rent\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n  - name: upkeep_costs\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n  - name: weekly_work_hours\n    entity: Household\n    dtype: Decimal\n    period: Month\nrules:\n  - name: net_rent\n    kind: derived\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: formula\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          gross_rent - upkeep_costs\n  - name: rent_counted\n    kind: derived\n    entity: Household\n    dtype: Judgment\n    period: Month\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: formula\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          weekly_work_hours < 20\n  - name: counted_net_rent\n    kind: derived\n    entity: Household\n    dtype: Money\n    period: Month\n    unit: USD\n    source: synthetic\n    metadata:\n      proof:\n        atoms:\n          - path: versions[0].formula\n            kind: formula\n            source:\n              corpus_citation_path: us/regulation/7/273/98/a/3/i\n              excerpt: \"(ii) The gross rent minus the upkeep costs from a lot in which a member of the unit is not actively working at least 20 hours a week.\"\n    versions:\n      - effective_from: '2026-01-01'\n        formula: |-\n          if rent_counted: net_rent else: 0\n",
        [
            (
                "h19",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 19},
                {"net_rent": 700, "counted_net_rent": 700, "rent_counted": "holds"},
            ),
            (
                "h20",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 20},
                {"net_rent": 700, "counted_net_rent": 0, "rent_counted": "not_holds"},
            ),
            (
                "h21",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 21},
                {"net_rent": 700, "counted_net_rent": 0, "rent_counted": "not_holds"},
            ),
            (
                "h26",
                {"gross_rent": 1000, "upkeep_costs": 300, "weekly_work_hours": 26},
                {"net_rent": 700, "counted_net_rent": 0, "rent_counted": "not_holds"},
            ),
        ],
    ),
]


@pytest.mark.parametrize(
    "case_id,source,content,rows",
    CONFIRM_KNOWN_BAD,
    ids=[case[0] for case in CONFIRM_KNOWN_BAD],
)
def test_confirm_round_known_bad_is_unwitnessed(case_id, source, content, rows):
    assert UNWITNESSED in _checks_content(content, source, rows), case_id


@pytest.mark.parametrize(
    "case_id,source,content,rows",
    CONFIRM_CONTROLS,
    ids=[case[0] for case in CONFIRM_CONTROLS],
)
def test_confirm_round_control_is_witnessed(case_id, source, content, rows):
    assert UNWITNESSED not in _checks_content(content, source, rows), case_id
