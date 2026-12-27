"""Show the greater of two amounts from which an excess is taken.

26 U.S.C. 32(a)(2)(B) takes a percentage of "so much of the adjusted gross income (or, if
greater, the earned income) of the taxpayer for the taxable year as exceeds the phaseout
amount". The words "if greater" compare two amounts. No fact switches them, so the pair of
cases that shows them moves one amount from below the other one to above it.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Mapping, Sequence
from typing import Any

from . import source_completeness as sc

_SENTENCE = re.compile(
    r"\bso\s+much\s+of\s+the\s+[a-z\s]+\(or,\s+if\s+greater,\s+the\s+[a-z\s]+\)"
    r"(?:\s+of\s+the\s+taxpayer)?(?:\s+for\s+the\s+taxable\s+year)?"
    r"\s+as\s+exceeds\s+the\s+[a-z]",
    re.IGNORECASE,
)


def takes_excess_of_the_greater(text: str) -> bool:
    """Whether a text says "so much of the A (or, if greater, the B) as exceeds the C"."""

    return _SENTENCE.search(text) is not None


def greater_amount_is_shown(
    *,
    rule: dict[str, Any],
    witness: Any,
    principal_rules: Mapping[str, dict[str, Any]],
    cases: Sequence[dict[str, Any]],
) -> bool:
    """Whether a rule is the greater of two amounts and a pair shows it.

    The pair has already shown that one input moves, that one amount passes the other,
    and that both cases assert what the rule gives, and the caller compares the two
    names with the sentence. Here the rule has to be ``max(A, B)`` and nothing else, and
    another rule has to take the excess from it, ``max(0, this - ...)``, without reading
    ``A`` or ``B``.
    """

    formula = sc._parse_formula_expression(
        sc._rule_formula_text_for_case(rule, cases[0]) or ""
    )
    name = str(rule["name"])
    if formula is None or not any(
        sc._is_exact_named_maximum(formula, left, right)
        and any(
            _takes_the_excess_from(name, (left, right), reader)
            for reader in principal_rules.values()
        )
        for left, _relation, right in witness.maximum_transitions
    ):
        return False
    # The amount that moves is the result of one case only. If it were the result of
    # both, the two amounts would be equal in one of them, and the other one would
    # never decide.
    results = [
        sc._test_case_asserted_output_value(case, name, principal_rules=principal_rules)
        for case in cases
    ]
    moved = witness.numeric_transition or ()
    return sum(float(result) in moved for result in results) == 1


def _takes_the_excess_from(
    name: str, operands: Sequence[str], reader: Mapping[str, Any]
) -> bool:
    """Whether a rule has ``max(0, name - ...)`` and reads neither of the two amounts."""

    versions = reader.get("versions")
    formulas = [
        sc._parse_formula_expression(str(version.get("formula") or ""))
        for version in (versions if isinstance(versions, list) else ())
        if isinstance(version, dict)
    ]
    return bool(formulas) and all(
        formula is not None
        and not any(
            isinstance(node, ast.Name) and node.id in operands
            for node in ast.walk(formula)
        )
        and any(_is_excess(node, name) for node in ast.walk(formula))
        for formula in formulas
    )


def _is_excess(node: ast.AST, name: str) -> bool:
    """Whether a part of a formula is ``max(0, name - ...)``, in either order."""

    if not (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "max"
        and len(node.args) == 2
    ):
        return False
    return any(
        ast.unparse(floor) == "0"
        and isinstance(excess, ast.BinOp)
        and isinstance(excess.op, ast.Sub)
        and ast.unparse(excess.left) == name
        for floor, excess in (node.args, node.args[::-1])
    )
