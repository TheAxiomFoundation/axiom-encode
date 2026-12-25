"""Take a pair of cases beside an imported yes-or-no value (#2835).

A case can't set another module's output, so a rule such as
``imported and not exception`` has no value the check can compute, and its pair
was refused. Two facts settle the imported value without running the other
module. It is the same in both cases when its module provably doesn't read the
one input that differs. And it is known when only one yes or no gives the results
that both cases assert, which the test run checks.
"""

from __future__ import annotations

import ast
import itertools
from collections.abc import Callable, Mapping
from typing import Any

from . import source_completeness as sc

_LIMIT = 3


def _plain_operands(formula: str) -> set[str] | None:
    """The names that a bare `and`/`or`/`not` formula reads as yes or no only."""

    expression = sc._parse_formula_expression(formula)
    if expression is None:
        return None
    plain: set[str] = set()
    inside: set[str] = set()
    pending = [expression]
    while pending:
        node = pending.pop()
        if isinstance(node, ast.BoolOp):
            pending.extend(node.values)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            pending.append(node.operand)
        elif isinstance(node, ast.Name):
            plain.add(node.id)
        else:
            inside.update(n.id for n in ast.walk(node) if isinstance(n, ast.Name))
    return plain - inside


def pair_beside_imported_value(
    build: Callable[[Mapping[str, bool]], Any],
    rule: dict[str, Any],
    pair: tuple[dict[str, Any], dict[str, Any]],
    dependencies: tuple[dict[str, Any], dict[str, Any]],
    *,
    formula_environment: dict[str, Any],
    principal_rules: dict[str, dict[str, Any]],
    imported_input_reads: Any,
) -> Any:
    """The witness that ``build`` gives for the settled values, or ``None``."""

    if rule.get("dtype") != "Judgment" or any(case.get("tables") for case in pair):
        return None
    formula = sc._rule_formula_text_for_case(rule, pair[0]) or ""
    operands = _plain_operands(formula)
    imported = sorted(
        (operands or set())
        & sc._rule_external_import_output_names(rule) - principal_rules.keys()
    )
    if not 0 < len(imported) <= _LIMIT:
        return None
    left, right = (case["input"] for case in pair)
    changed = {
        name
        for key in left
        if not sc._formula_runtime_values_equal(left[key], right[key])
        for name in sc._input_key_names(key)
    }
    if not sc._formula_imports_ignore_changed_inputs(
        rule,
        sc._formula_read_names(formula),
        imported_input_reads=imported_input_reads,
        changed_input_names=changed,
    ):
        return None

    def gives_the_results(values: Mapping[str, bool]) -> bool:
        for case, known in zip(pair, dependencies, strict=True):
            execution = sc._case_formula_execution(
                rule,
                case,
                formula_environment=formula_environment,
                dependency_environment={**known, **values},
            )
            asserted = sc._test_case_asserted_output_value(
                case, str(rule.get("name")), principal_rules=principal_rules
            )
            if execution is None or not sc._formula_runtime_values_equal(
                sc._formula_execution_runtime_value(execution), asserted
            ):
                return False
        return True

    settled = [
        values
        for row in itertools.product((False, True), repeat=len(imported))
        if gives_the_results(values := dict(zip(imported, row, strict=True)))
    ]
    return build(settled[0]) if len(settled) == 1 else None
