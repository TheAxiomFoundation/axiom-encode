"""Shared numeric equality for RuleSpec runtime and expected values."""

import math
import re
from collections.abc import Mapping
from decimal import Decimal
from typing import Any

_DECIMAL_RESIDUE_TOLERANCE = Decimal("1e-18")
_BINARY64_EXACT_INTEGER_LIMIT = Decimal(2**53)
_FRACTION_FORMULA = re.compile(
    r"(?P<numerator>[1-9]\d{0,3})[ \t]*/[ \t]*(?P<denominator>[1-9]\d{0,3})"
)


def proper_fraction_value(rule: Mapping[str, Any], formula: object) -> float | None:
    """The one value of a parameter whose whole formula is a proper fraction.

    `1 / 2` as the whole formula of a `kind: parameter` rule names 0.5, as its
    decimal form does. Another formula, and a fraction of 1 or more, has none.
    """

    if rule.get("kind") != "parameter" or not isinstance(formula, str):
        return None
    match = _FRACTION_FORMULA.fullmatch(formula.strip())
    if match is None:
        return None
    numerator, denominator = int(match["numerator"]), int(match["denominator"])
    return numerator / denominator if numerator < denominator else None


def rulespec_numeric_values_equal(
    actual: Decimal,
    expected: Decimal,
    *,
    actual_kind: str,
    expected_kind: str,
) -> bool:
    """Accept exact decimal equality or one safe binary64 representation step."""

    if abs(actual - expected) <= _DECIMAL_RESIDUE_TOLERANCE:
        return True
    if actual_kind == expected_kind == "integer":
        return False
    if (
        abs(actual) >= _BINARY64_EXACT_INTEGER_LIMIT
        or abs(expected) >= _BINARY64_EXACT_INTEGER_LIMIT
    ):
        return False
    actual_float = float(actual)
    expected_float = float(expected)
    if not (math.isfinite(actual_float) and math.isfinite(expected_float)):
        return False
    return (
        actual_float == expected_float
        or math.nextafter(actual_float, expected_float) == expected_float
    )
