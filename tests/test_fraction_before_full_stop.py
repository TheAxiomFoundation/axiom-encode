"""Exact ASCII fractions in synthetic summaries."""

import pytest

from axiom_encode.harness.validator_pipeline import (
    _is_source_backed_simple_fraction_parameter,
)


@pytest.mark.parametrize(
    ("text", "expression", "supported"),
    [
        ("The share is 5/8 of the fee.", "5 / 8", True),
        ("The share is 5/8.", "5 / 8", True),
        ("5/8.", "5 / 8", True),
        ("5/8.5", "5 / 8", False),
        ("5/8/2026", "5 / 8", False),
        ("15/8.", "5 / 8", False),
        ("5/8", "5 / 8", True),
        ("1/5/25.", "1 / 5", False),
        ("1/5/25.", "5 / 25", False),
        # A two-component date has exactly the same spelling as a fraction.
        ("due 1/5.", "1 / 5", True),
    ],
)
def test_fraction_boundary(text, expression, supported):
    assert (
        _is_source_backed_simple_fraction_parameter(
            {"kind": "parameter"}, expression, text
        )
        is supported
    )
