"""Witness a source boundary whose threshold resolves to a named number.

The companion-test boundary check (``complete-source-unit:tests/boundary-
unexercised``) accepts a case only when it can bind the source number to the
formula's threshold. A threshold held by a parameter of an imported module, a
comparison inside an imported derived rule, or a ``max(0, x - K)`` clamp is
not bound by that path, so a candidate whose cases sit at and across the
number was refused.

This module adds one positive structural witness. All of these must hold:

* The source interval of the boundary is read (its direction and whether the
  number itself is inside). Without it there is no witness.
* A rule that covers the source branch reaches, through its own formula and
  the local or imported derived rules it names, a comparison ``x OP T``
  (``<``, ``<=``, ``>``, ``>=``) or a clamp ``max(0, x - T)``. ``x`` is an
  input name; ``T`` is a numeric literal or a parameter whose every version is
  the same numeric literal, in the scope of the formula (local parameters, or
  the parameters of the imported module that holds the formula). ``T`` equals
  the source number.
* Every use of ``x`` in those formulas is such a comparison or clamp with the
  same number. A use of ``x`` anywhere else (as an amount, in a match, in a
  different comparison) gives no witness.
* Two same-period cases that assert the covering rule differ in exactly the
  input ``x``: one holds ``x`` at the number, the other holds ``x`` on the side
  the source puts across the number (inside the interval when the number is
  excluded, outside it when the number is included). Their asserted values of
  the covering rule differ.

Anything that does not resolve (a table, a derived threshold, an unknown
import, a missing case at the number, equal outputs, a second differing input)
gives no witness, and the boundary stays missing.
"""

from __future__ import annotations

import ast
import contextlib
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import yaml

_MAX_DEPTH = 4
_COMPARISONS = (ast.Lt, ast.LtE, ast.Gt, ast.GtE)


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _literal_number(text: str, parse: Callable[[str], ast.expr | None]) -> float | None:
    expression = parse(str(text))
    if isinstance(expression, ast.Constant):
        return _number(expression.value)
    if (
        isinstance(expression, ast.UnaryOp)
        and isinstance(expression.op, ast.USub)
        and isinstance(expression.operand, ast.Constant)
    ):
        number = _number(expression.operand.value)
        return None if number is None else -number
    return None


def _versions(rule: Mapping[str, Any]) -> list[str] | None:
    versions = rule.get("versions")
    if not isinstance(versions, list) or not versions:
        return None
    texts = []
    for version in versions:
        if not isinstance(version, dict) or "formula" not in version:
            return None
        texts.append(str(version["formula"]))
    return texts


def _parameter_value(
    rule: Mapping[str, Any] | None, parse: Callable[[str], ast.expr | None]
) -> float | None:
    if not isinstance(rule, Mapping):
        return None
    if str(rule.get("kind") or "").strip().lower() != "parameter":
        return None
    texts = _versions(rule)
    if texts is None:
        return None
    values = [_literal_number(text, parse) for text in texts]
    if any(value is None for value in values):
        return None
    first = values[0]
    assert first is not None
    if not all(math.isclose(value, first) for value in values if value is not None):
        return None
    return first


class _Scope:
    """The rules a formula can name: one module's local rules."""

    def __init__(self, rules: Mapping[str, Mapping[str, Any]]):
        self.rules = dict(rules)


def _imported_scopes(
    imported_exports: Sequence[Any],
) -> dict[str, tuple[_Scope, Mapping[str, Any]]]:
    """Map an imported export name to its module scope and rule.

    A name exported by two different modules is ambiguous and left out.
    """

    found: dict[str, list[tuple[_Scope, Mapping[str, Any]]]] = {}
    modules: dict[str, _Scope | None] = {}
    for record in imported_exports:
        path = str(getattr(record, "resolved_path", "") or "")
        name = str(getattr(record, "export_name", "") or "")
        content = getattr(record, "content", None)
        if not name or not isinstance(content, str):
            continue
        if path not in modules:
            scope = None
            with contextlib.suppress(yaml.YAMLError, TypeError, ValueError):
                payload = yaml.safe_load(content)
                rules = payload.get("rules") if isinstance(payload, dict) else None
                if isinstance(rules, list):
                    scope = _Scope(
                        {
                            str(rule.get("name")): rule
                            for rule in rules
                            if isinstance(rule, dict) and rule.get("name")
                        }
                    )
            modules[path] = scope
        scope = modules[path]
        if scope is None or name not in scope.rules:
            continue
        found.setdefault(name, []).append((scope, scope.rules[name]))
    return {
        name: entries[0]
        for name, entries in found.items()
        if len({id(scope) for scope, _rule in entries}) == 1
    }


def _formula_expressions(
    text: str,
    *,
    parse: Callable[[str], ast.expr | None],
    first_branch_node: Callable[[str], Any],
    branch_spans_expression: Callable[[str, Any], bool],
    depth: int = 0,
) -> list[ast.expr] | None:
    """Split one RuleSpec formula into parsed selector and leaf expressions."""

    if depth > 32:
        return None
    text = text.strip()
    node = first_branch_node(text)
    if node is None:
        expression = parse(text)
        return None if expression is None else [expression]
    if not branch_spans_expression(text, node):
        return None
    expressions: list[ast.expr] = []
    for selector in (*node.selectors, *node.patterns):
        parsed = _formula_expressions(
            selector,
            parse=parse,
            first_branch_node=first_branch_node,
            branch_spans_expression=branch_spans_expression,
            depth=depth + 1,
        )
        if parsed is None:
            return None
        expressions.extend(parsed)
    for choice in node.choices:
        parsed = _formula_expressions(
            choice,
            parse=parse,
            first_branch_node=first_branch_node,
            branch_spans_expression=branch_spans_expression,
            depth=depth + 1,
        )
        if parsed is None:
            return None
        expressions.extend(parsed)
    return expressions


def _threshold_value(
    node: ast.expr,
    scope: _Scope,
    parse: Callable[[str], ast.expr | None],
    external_parameters: Mapping[str, Mapping[str, Any]],
) -> float | None:
    if isinstance(node, ast.Constant):
        return _number(node.value)
    if isinstance(node, ast.Name):
        rule = scope.rules.get(node.id)
        if rule is None:
            rule = external_parameters.get(node.id)
        return _parameter_value(rule, parse)
    return None


def _sites(
    expression: ast.expr,
    *,
    scope: _Scope,
    parse: Callable[[str], ast.expr | None],
    external_parameters: Mapping[str, Mapping[str, Any]],
) -> tuple[dict[str, list[float]], dict[str, int]]:
    """Return threshold values per input name and the input's use count."""

    sites: dict[str, list[float]] = {}
    site_names: set[int] = set()
    for node in ast.walk(expression):
        if (
            isinstance(node, ast.Compare)
            and len(node.ops) == 1
            and isinstance(node.ops[0], _COMPARISONS)
        ):
            left, right = node.left, node.comparators[0]
            for amount, threshold in ((left, right), (right, left)):
                if isinstance(amount, ast.Name):
                    value = _threshold_value(
                        threshold, scope, parse, external_parameters
                    )
                    if value is not None:
                        sites.setdefault(amount.id, []).append(value)
                        site_names.add(id(amount))
                        break
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "max"
            and len(node.args) == 2
            and not node.keywords
        ):
            for zero, difference in (node.args, reversed(node.args)):
                if (
                    isinstance(zero, ast.Constant)
                    and _number(zero.value) == 0
                    and isinstance(difference, ast.BinOp)
                    and isinstance(difference.op, ast.Sub)
                    and isinstance(difference.left, ast.Name)
                ):
                    value = _threshold_value(
                        difference.right, scope, parse, external_parameters
                    )
                    if value is not None:
                        sites.setdefault(difference.left.id, []).append(value)
                        site_names.add(id(difference.left))
                        break
    uses: dict[str, int] = {}
    for node in ast.walk(expression):
        if isinstance(node, ast.Name) and id(node) not in site_names:
            uses[node.id] = uses.get(node.id, 0) + 1
    return sites, uses


def _reached_formula_expressions(
    rule: Mapping[str, Any],
    scope: _Scope,
    *,
    imported: Mapping[str, tuple[_Scope, Mapping[str, Any]]],
    parse: Callable[[str], ast.expr | None],
    first_branch_node: Callable[[str], Any],
    branch_spans_expression: Callable[[str, Any], bool],
) -> list[tuple[ast.expr, _Scope]] | None:
    """The covering rule's formulas and those of derived rules it names."""

    result: list[tuple[ast.expr, _Scope]] = []
    pending: list[tuple[Mapping[str, Any], _Scope, int]] = [(rule, scope, 0)]
    seen: set[int] = set()
    while pending:
        current, current_scope, depth = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        texts = _versions(current)
        if texts is None:
            return None
        for text in texts:
            expressions = _formula_expressions(
                text,
                parse=parse,
                first_branch_node=first_branch_node,
                branch_spans_expression=branch_spans_expression,
            )
            if expressions is None:
                return None
            for expression in expressions:
                result.append((expression, current_scope))
                if depth >= _MAX_DEPTH:
                    continue
                for node in ast.walk(expression):
                    if not isinstance(node, ast.Name):
                        continue
                    dependency = current_scope.rules.get(node.id)
                    dependency_scope = current_scope
                    if dependency is None and current_scope is scope:
                        entry = imported.get(node.id)
                        if entry is not None:
                            dependency_scope, dependency = entry
                    if (
                        isinstance(dependency, Mapping)
                        and str(dependency.get("kind") or "").strip().lower()
                        == "derived"
                    ):
                        pending.append((dependency, dependency_scope, depth + 1))
    return result


def _output_value(case: Mapping[str, Any], rule_name: str) -> tuple[bool, Any]:
    outputs = case.get("output")
    if not isinstance(outputs, dict):
        return False, None
    matches = [
        value
        for key, value in outputs.items()
        if str(key).rsplit("#", 1)[-1] == rule_name
    ]
    if len(matches) != 1:
        return False, None
    return True, matches[0]


def _values_differ(left: Any, right: Any) -> bool:
    left_number, right_number = _number(left), _number(right)
    if left_number is not None and right_number is not None:
        return not math.isclose(left_number, right_number, abs_tol=1e-9)
    if isinstance(left, (str, bool)) and isinstance(right, (str, bool)):
        return left != right
    return False


def _input_key(
    case: Mapping[str, Any], name: str, key_names: Callable[[object], set[str]]
) -> str | None:
    inputs = case.get("input")
    if not isinstance(inputs, dict):
        return None
    keys = [key for key in inputs if name in key_names(key)]
    return keys[0] if len(keys) == 1 else None


def witnesses(
    boundary_value: float,
    source_interval: Any,
    *,
    covering_rule_names: Sequence[str],
    principal_rules: Mapping[str, Mapping[str, Any]],
    parameter_rules: Mapping[str, Mapping[str, Any]],
    asserted_by_rule: Mapping[str, Sequence[Mapping[str, Any]]],
    imported_exports: Sequence[Any],
    parse: Callable[[str], ast.expr | None],
    first_branch_node: Callable[[str], Any],
    branch_spans_expression: Callable[[str, Any], bool],
    key_names: Callable[[object], set[str]],
    case_period: Callable[[Mapping[str, Any]], str],
) -> bool:
    if source_interval is None:
        return False
    value = float(boundary_value)
    lower = getattr(source_interval, "lower", None)
    upper = getattr(source_interval, "upper", None)
    is_upper = upper is not None and math.isclose(float(upper.value), value)
    is_lower = lower is not None and math.isclose(float(lower.value), value)
    if is_upper == is_lower:
        # Neither bound, or both bounds the same number: no direction.
        return False
    included = (
        bool(source_interval.upper_inclusive)
        if is_upper
        else bool(source_interval.lower_inclusive)
    )
    inside_sign = -1 if is_upper else 1
    across_sign = -inside_sign if included else inside_sign

    local_scope = _Scope({**parameter_rules, **principal_rules})
    imported = _imported_scopes(imported_exports)
    for rule_name in covering_rule_names:
        rule = principal_rules.get(rule_name)
        if rule is None:
            continue
        reached = _reached_formula_expressions(
            rule,
            local_scope,
            imported=imported,
            parse=parse,
            first_branch_node=first_branch_node,
            branch_spans_expression=branch_spans_expression,
        )
        if not reached:
            continue
        thresholds: dict[str, list[float]] = {}
        other_uses: dict[str, int] = {}
        rule_names: set[str] = set()
        for expression, scope in reached:
            rule_names.update(scope.rules)
            sites, uses = _sites(
                expression,
                scope=scope,
                parse=parse,
                external_parameters=parameter_rules if scope is local_scope else {},
            )
            for name, values in sites.items():
                thresholds.setdefault(name, []).extend(values)
            for name, count in uses.items():
                other_uses[name] = other_uses.get(name, 0) + count
        candidates = [
            name
            for name, values in thresholds.items()
            if name not in rule_names
            and name not in imported
            and not other_uses.get(name)
            and all(math.isclose(item, value) for item in values)
        ]
        cases = asserted_by_rule.get(rule_name, ())
        for name in candidates:
            for at_case in cases:
                at_key = _input_key(at_case, name, key_names)
                if at_key is None:
                    continue
                at_value = _number(at_case["input"][at_key])
                if at_value is None or not math.isclose(at_value, value):
                    continue
                has_at, at_output = _output_value(at_case, rule_name)
                if not has_at:
                    continue
                for other in cases:
                    if other is at_case or case_period(other) != case_period(at_case):
                        continue
                    other_key = _input_key(other, name, key_names)
                    if other_key != at_key:
                        continue
                    other_value = _number(other["input"][other_key])
                    if other_value is None or math.isclose(other_value, value):
                        continue
                    if (1 if other_value > value else -1) != across_sign:
                        continue
                    rest_at = {k: v for k, v in at_case["input"].items() if k != at_key}
                    rest_other = {
                        k: v for k, v in other["input"].items() if k != other_key
                    }
                    if rest_at != rest_other:
                        continue
                    has_other, other_output = _output_value(other, rule_name)
                    if has_other and _values_differ(at_output, other_output):
                        return True
    return False
