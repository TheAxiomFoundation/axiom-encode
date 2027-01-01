"""Witness a source count boundary encoded with ``count_where``.

The companion-test boundary check (``complete-source-unit:tests/boundary-
unexercised``) binds a source number to a formula threshold through an input
that is compared with it. A count of related persons with a stated attribute
("at least one member who is age 60 or older") has no such input: the formula
counts the members of a relation for whom a Person rule holds,
``count_where(member_of_household, person_is_age_60_or_older) >= minimum``.

This module adds one positive structural witness for that shape. All of these
must hold:

* The source interval of the boundary is read: its direction and whether the
  number itself is inside it. The source fragment is not negated (polarity is
  not negative), and the branch states the number only once.
* A rule that covers the source branch has one formula text for all versions.
  That formula is the comparison ``count_where(R, P) OP K`` itself, or a
  top-level ``and`` with that comparison as one operand. There is no ``not``
  and no other ``count_where``. ``R`` is named only there. The other operands,
  and every local derived rule they reach, hold no call and compare with no
  number equal to the source number; every name they reach is a local rule, a
  resolved parameter, or a declared input of the module that both cases of the
  pair give under its own ``input.<name>`` key. After
  moving the count to the left, ``OP`` is the source operator: ``>=`` for an
  included lower bound, ``>`` for an excluded one, ``<=`` or ``<`` for an
  upper bound, ``==`` only for a point. ``K`` is a numeric literal or a
  ``dtype: Count`` parameter whose every version is the same literal, and it
  equals the source number.
* ``P`` is a local derived rule with ``entity: Person`` built only from
  comparisons, ``and``, ``or``, ``not``, numeric or Boolean literals, member
  input names, resolved parameters, and other local derived rules of the same
  form (no cycles). No number that ``P`` compares with equals the source number.
* ``true`` and ``false`` are truth values in the formula of every derived rule
  that is read here.
* Every case used is in a period whose first day is on or after the start,
  and not after the end, of every version of the covering rule,
  ``P`` (and the rules it reaches) and ``K`` is in effect.
* The unit's cases assert ``P`` true for one person and false for another, and
  the evaluation of ``P`` from each person's inputs agrees with every asserted
  value of ``P``.
* Two same-period cases that assert the covering rule have identical inputs
  except the member list of ``R``, and both give every other input the formula
  names. Every member carries every input that ``P`` reads. The evaluated
  counts are the source number and a count on the side the source puts across
  it (both sides for a point). The covering rule is a truth value: the case
  inside the source interval asserts it true and the other case asserts it
  false.

Anything that does not resolve gives no witness, and the boundary stays
missing.
"""

from __future__ import annotations

import ast
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

_OPS = (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq)
_MAX_DEPTH = 4


class _Unresolved(Exception):
    pass


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _version_texts(rule: Mapping[str, Any]) -> list[str] | None:
    versions = rule.get("versions")
    if not isinstance(versions, list) or not versions:
        return None
    texts = []
    for version in versions:
        if not isinstance(version, dict) or "formula" not in version:
            return None
        texts.append(str(version["formula"]).strip())
    return texts


def _kind(rule: Any) -> str:
    if not isinstance(rule, Mapping):
        return ""
    return str(rule.get("kind") or "").strip().lower()


def _parameter_value(
    rule: Any, parse: Callable[[str], ast.expr | None]
) -> float | None:
    if _kind(rule) != "parameter":
        return None
    texts = _version_texts(rule)
    if texts is None:
        return None
    values = []
    for text in texts:
        node = parse(text)
        if not isinstance(node, ast.Constant):
            return None
        value = _number(node.value)
        if value is None:
            return None
        values.append(value)
    if not all(math.isclose(value, values[0]) for value in values):
        return None
    return values[0]


class _TruthWords(ast.NodeTransformer):
    """Read ``true`` and ``false`` as RuleSpec does, not as names of inputs."""

    def visit_Name(self, node: ast.Name) -> ast.expr:
        if node.id not in ("true", "false"):
            return node
        return ast.copy_location(ast.Constant(node.id == "true"), node)


def _single_expression(
    rule: Mapping[str, Any], parse: Callable[[str], ast.expr | None]
) -> ast.expr | None:
    texts = _version_texts(rule)
    if texts is None or len(set(texts)) != 1:
        return None
    expression = parse(texts[0])
    return None if expression is None else _TruthWords().visit(expression)


_FLIP = {
    ast.Lt: ast.Gt,
    ast.Gt: ast.Lt,
    ast.LtE: ast.GtE,
    ast.GtE: ast.LtE,
    ast.Eq: ast.Eq,
}


def _applies(rule: Any, period: str) -> bool:
    """Whether every version of ``rule`` is in effect for the case period."""

    versions = rule.get("versions") if isinstance(rule, Mapping) else None
    if not isinstance(versions, list) or not versions:
        return False
    text = str(period)
    if len(text) == 4:
        period_start = f"{text}-01-01"
    elif len(text) == 7:
        period_start = f"{text}-01"
    else:
        period_start = text[:10]
    for version in versions:
        if not isinstance(version, dict):
            return False
        start = str(version.get("effective_from") or "")[:10]
        end = str(version.get("effective_to") or "")[:10]
        if len(start) != 10 or start > period_start:
            return False
        if end and end < period_start:
            return False
    return True


def _isolated_relation(
    expression: ast.expr,
    relation: str,
    predicate: str,
    rules: Mapping[str, Mapping[str, Any]],
    parse: Callable[[str], ast.expr | None],
) -> bool:
    """The relation is read only by the one count_where call.

    The covering formula and every local derived rule it reaches (other than
    the predicate) hold no other call and no other mention of the relation.
    """

    if (
        sum(
            1
            for node in ast.walk(expression)
            if isinstance(node, ast.Name) and node.id == relation
        )
        != 1
    ):
        return False
    if sum(1 for node in ast.walk(expression) if isinstance(node, ast.Call)) != 1:
        return False
    pending = [
        node.id
        for node in ast.walk(expression)
        if isinstance(node, ast.Name) and node.id != predicate
    ]
    seen: set[str] = set()
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        rule = rules.get(name)
        if _kind(rule) != "derived":
            continue
        assert rule is not None
        reached = _single_expression(rule, parse)
        if reached is None:
            return False
        for node in ast.walk(reached):
            if isinstance(node, ast.Call):
                return False
            if isinstance(node, ast.Name):
                if node.id == relation:
                    return False
                pending.append(node.id)
        if len(seen) > 64:
            return False
    return True


def _rest_names_and_numbers(
    terms: Sequence[ast.expr],
    principal_rules: Mapping[str, Mapping[str, Any]],
    rules: Mapping[str, Mapping[str, Any]],
    parse: Callable[[str], ast.expr | None],
) -> tuple[set[str], list[float]] | None:
    """Names the rest terms need as case inputs, and numbers they compare with.

    The rest terms and every local derived rule they reach hold no call. Each
    name they reach is a local derived rule (followed), a resolved parameter,
    or an input that both cases of the pair must give.
    """

    inputs: set[str] = set()
    numbers: list[float] = []
    pending: list[ast.expr] = list(terms)
    seen: set[str] = set()
    while pending:
        expression = pending.pop()
        for node in ast.walk(expression):
            if isinstance(node, ast.Call):
                return None
            if isinstance(node, ast.Constant):
                number = _number(node.value)
                if number is not None:
                    numbers.append(number)
            if not isinstance(node, ast.Name) or node.id in seen:
                continue
            seen.add(node.id)
            rule = rules.get(node.id)
            if rule is None:
                inputs.add(node.id)
                continue
            if _kind(rule) == "parameter":
                parameter = _parameter_value(rule, parse)
                if parameter is None:
                    return None
                numbers.append(parameter)
                continue
            if _kind(rule) != "derived" or node.id not in principal_rules:
                return None
            reached = _single_expression(rule, parse)
            if reached is None or len(seen) > 64:
                return None
            pending.append(reached)
    return inputs, numbers


def _count_comparisons(
    expression: ast.expr,
) -> list[tuple[ast.Call, ast.cmpop, ast.expr, bool]]:
    found = []
    for node in ast.walk(expression):
        if not (
            isinstance(node, ast.Compare)
            and len(node.ops) == 1
            and isinstance(node.ops[0], _OPS)
        ):
            continue
        for count, other, count_left in (
            (node.left, node.comparators[0], True),
            (node.comparators[0], node.left, False),
        ):
            if (
                isinstance(count, ast.Call)
                and isinstance(count.func, ast.Name)
                and count.func.id == "count_where"
                and len(count.args) == 2
                and not count.keywords
                and all(isinstance(arg, ast.Name) for arg in count.args)
            ):
                found.append((count, node.ops[0], other, count_left))
                break
    calls = [
        node
        for node in ast.walk(expression)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "count_where"
    ]
    if len(calls) != len(found):
        return []
    return found


class _Predicate:
    """Evaluate a local Person rule on one member's inputs."""

    def __init__(
        self,
        name: str,
        rules: Mapping[str, Mapping[str, Any]],
        parameters: Mapping[str, Mapping[str, Any]],
        parse: Callable[[str], ast.expr | None],
    ):
        self.rules = rules
        self.parameters = parameters
        self.parse = parse
        self.inputs: set[str] = set()
        self.expressions: dict[str, ast.expr] = {}
        self.visiting: set[str] = set()
        self.ok = self._load(name, 0)
        self.name = name

    def _load(self, name: str, depth: int) -> bool:
        if name in self.visiting:
            return False
        if name in self.expressions:
            return True
        if depth > _MAX_DEPTH:
            return False
        rule = self.rules.get(name)
        if _kind(rule) != "derived":
            return False
        assert rule is not None
        if str(rule.get("entity") or "") != "Person":
            return False
        expression = _single_expression(rule, self.parse)
        if expression is None:
            return False
        self.expressions[name] = expression
        self.visiting.add(name)
        try:
            return self._load_names(expression, depth)
        finally:
            self.visiting.discard(name)

    def _load_names(self, expression: ast.expr, depth: int) -> bool:
        for node in ast.walk(expression):
            if isinstance(node, ast.Name):
                if node.id in self.rules and _kind(self.rules[node.id]) == "derived":
                    if not self._load(node.id, depth + 1):
                        return False
                elif self._parameter(node.id) is None:
                    self.inputs.add(node.id)
            elif not isinstance(
                node,
                (
                    ast.Compare,
                    ast.BoolOp,
                    ast.UnaryOp,
                    ast.Constant,
                    ast.Load,
                    ast.And,
                    ast.Or,
                    ast.Not,
                    *_OPS,
                    ast.NotEq,
                ),
            ):
                return False
        return True

    def constants(self) -> list[float]:
        """Every number the predicate compares with (literals and parameters)."""

        numbers = []
        for expression in self.expressions.values():
            for node in ast.walk(expression):
                if isinstance(node, ast.Constant):
                    number = _number(node.value)
                    if number is not None:
                        numbers.append(number)
                elif isinstance(node, ast.Name):
                    parameter = self._parameter(node.id)
                    if parameter is not None:
                        numbers.append(parameter)
        return numbers

    def _parameter(self, name: str) -> float | None:
        rule = self.rules.get(name)
        if rule is None:
            rule = self.parameters.get(name)
        return _parameter_value(rule, self.parse)

    def evaluate(self, values: Mapping[str, Any]) -> bool:
        result = self._eval(self.expressions[self.name], values)
        if not isinstance(result, bool):
            raise _Unresolved
        return result

    def _eval(self, node: ast.expr, values: Mapping[str, Any]) -> Any:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or _number(node.value) is not None:
                return node.value
            raise _Unresolved
        if isinstance(node, ast.Name):
            if node.id in self.expressions:
                return self._eval(self.expressions[node.id], values)
            parameter = self._parameter(node.id)
            if parameter is not None:
                return parameter
            if node.id not in values:
                raise _Unresolved
            value = values[node.id]
            if isinstance(value, bool) or _number(value) is not None:
                return value
            raise _Unresolved
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            operand = self._eval(node.operand, values)
            if not isinstance(operand, bool):
                raise _Unresolved
            return not operand
        if isinstance(node, ast.BoolOp):
            items = [self._eval(value, values) for value in node.values]
            if not all(isinstance(item, bool) for item in items):
                raise _Unresolved
            return all(items) if isinstance(node.op, ast.And) else any(items)
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            left = self._eval(node.left, values)
            right = self._eval(node.comparators[0], values)
            op = node.ops[0]
            if isinstance(op, (ast.Eq, ast.NotEq)):
                if isinstance(left, bool) != isinstance(right, bool):
                    raise _Unresolved
                equal = left == right
                return equal if isinstance(op, ast.Eq) else not equal
            left_number, right_number = _number(left), _number(right)
            if left_number is None or right_number is None:
                raise _Unresolved
            if isinstance(op, ast.Lt):
                return left_number < right_number
            if isinstance(op, ast.LtE):
                return left_number <= right_number
            if isinstance(op, ast.Gt):
                return left_number > right_number
            return left_number >= right_number
        raise _Unresolved


def _gives_input(key: object, name: str) -> bool:
    """A case or member key gives the declared input ``name`` itself."""

    return str(key).rsplit("#", 1)[-1] == f"input.{name}"


def _member_values(
    member: Any, names: set[str], key_names: Callable[[object], set[str]]
) -> dict[str, Any]:
    if not isinstance(member, dict):
        raise _Unresolved
    values: dict[str, Any] = {}
    for name in names:
        keys = [key for key in member if _gives_input(key, name)]
        if len(keys) != 1:
            raise _Unresolved
        values[name] = member[keys[0]]
    return values


def _same_input(one: Any, other: Any) -> bool:
    """Equal values. In Python 1 equals True, but they are two inputs.

    Values nested too deep to compare, or that hold themselves, are not equal.
    """

    try:
        return _same_value(one, other)
    except RecursionError:
        return False


def _same_value(one: Any, other: Any) -> bool:
    if isinstance(one, dict) and isinstance(other, dict):
        return one.keys() == other.keys() and all(
            _same_value(value, other[key]) for key, value in one.items()
        )
    if isinstance(one, list) and isinstance(other, list):
        return len(one) == len(other) and all(map(_same_value, one, other))
    return isinstance(one, bool) is isinstance(other, bool) and bool(one == other)


def _relation_key(case: Mapping[str, Any], relation: str) -> str | None:
    inputs = case.get("input")
    if not isinstance(inputs, dict):
        return None
    keys = [
        key for key in inputs if str(key).rsplit("#", 1)[-1] == f"relation.{relation}"
    ]
    return keys[0] if len(keys) == 1 else None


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


def _as_truth(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if value in ("holds", "not_holds"):
        return value == "holds"
    return None


def _predicate_witnessed(
    predicate: _Predicate,
    cases: Sequence[Mapping[str, Any]],
    key_names: Callable[[object], set[str]],
) -> bool:
    seen: set[bool] = set()
    for case in cases:
        has, value = _output_value(case, predicate.name)
        truth = _as_truth(value) if has else None
        if truth is None:
            return False
        inputs = case.get("input")
        try:
            evaluated = predicate.evaluate(
                _member_values(inputs, predicate.inputs, key_names)
            )
        except _Unresolved:
            return False
        if evaluated != truth:
            return False
        seen.add(truth)
    return seen == {True, False}


def witnesses(
    boundary_value: float,
    source_interval: Any,
    *,
    covering_rule_names: Sequence[str],
    principal_rules: Mapping[str, Mapping[str, Any]],
    parameter_rules: Mapping[str, Mapping[str, Any]],
    asserted_by_rule: Mapping[str, Sequence[Mapping[str, Any]]],
    parse: Callable[[str], ast.expr | None],
    key_names: Callable[[object], set[str]],
    case_period: Callable[[Mapping[str, Any]], str],
    source_polarity: int = 0,
    boundary_value_is_unique: bool = False,
    declared_input_names: frozenset[str] = frozenset(),
) -> bool:
    if source_interval is None or source_polarity < 0 or not boundary_value_is_unique:
        return False
    value = float(boundary_value)
    lower = getattr(source_interval, "lower", None)
    upper = getattr(source_interval, "upper", None)
    is_upper = upper is not None and math.isclose(float(upper.value), value)
    is_lower = lower is not None and math.isclose(float(lower.value), value)
    if is_upper and is_lower:
        needed_sides = {-1, 1}
        number_inside = True
        required_op: type[ast.cmpop] = ast.Eq
    elif is_upper or is_lower:
        included = (
            bool(source_interval.upper_inclusive)
            if is_upper
            else bool(source_interval.lower_inclusive)
        )
        inside = -1 if is_upper else 1
        needed_sides = {-inside if included else inside}
        number_inside = included
        if is_upper:
            required_op = ast.LtE if included else ast.Lt
        else:
            required_op = ast.GtE if included else ast.Gt
    else:
        return False

    rules = {**parameter_rules, **principal_rules}
    for rule_name in covering_rule_names:
        rule = principal_rules.get(rule_name)
        if _kind(rule) != "derived":
            continue
        assert rule is not None
        expression = _single_expression(rule, parse)
        if expression is None:
            continue
        comparisons = _count_comparisons(expression)
        if len(comparisons) != 1:
            continue
        call, op, threshold, count_left = comparisons[0]
        normalized_op = type(op) if count_left else _FLIP[type(op)]
        if normalized_op is not required_op:
            continue
        if any(
            isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not)
            for node in ast.walk(expression)
        ):
            continue
        # The count comparison is the whole formula, or one operand of a
        # top-level ``and``; the other operands are the "rest" terms.
        if isinstance(expression, ast.Compare) and (
            expression.left is call or expression.comparators[0] is call
        ):
            rest_terms: list[ast.expr] = []
        elif isinstance(expression, ast.BoolOp) and isinstance(expression.op, ast.And):
            count_terms = [
                term
                for term in expression.values
                if isinstance(term, ast.Compare)
                and (term.left is call or term.comparators[0] is call)
            ]
            if len(count_terms) != 1:
                continue
            rest_terms = [
                term for term in expression.values if term is not count_terms[0]
            ]
        else:
            continue
        relation_name = call.args[0].id  # type: ignore[attr-defined]
        predicate_name = call.args[1].id  # type: ignore[attr-defined]
        threshold_rule = None
        if isinstance(threshold, ast.Constant):
            threshold_value = _number(threshold.value)
        elif isinstance(threshold, ast.Name):
            threshold_rule = rules.get(threshold.id)
            threshold_value = _parameter_value(threshold_rule, parse)
            if str((threshold_rule or {}).get("dtype") or "") != "Count":
                threshold_value = None
        else:
            threshold_value = None
        if threshold_value is None or not math.isclose(threshold_value, value):
            continue
        if not _isolated_relation(
            expression, relation_name, predicate_name, principal_rules, parse
        ):
            continue
        sides = needed_sides
        predicate = _Predicate(predicate_name, principal_rules, parameter_rules, parse)
        if not predicate.ok or not predicate.inputs <= declared_input_names:
            continue
        if any(math.isclose(number, value) for number in predicate.constants()):
            # The source number is also a predicate threshold: which of the
            # two the boundary names is ambiguous, so no witness.
            continue
        timed_rules = [rule, *(principal_rules[name] for name in predicate.expressions)]
        if threshold_rule is not None:
            timed_rules.append(threshold_rule)

        def in_effect(case: Mapping[str, Any]) -> bool:
            period = case_period(case)
            return all(_applies(item, period) for item in timed_rules)

        predicate_cases = asserted_by_rule.get(predicate_name, ())
        if not all(in_effect(case) for case in predicate_cases):
            continue
        if not _predicate_witnessed(predicate, predicate_cases, key_names):
            continue
        rest = _rest_names_and_numbers(rest_terms, principal_rules, rules, parse)
        if rest is None:
            continue
        other_names, rest_numbers = rest
        if not other_names <= declared_input_names:
            continue
        if any(math.isclose(number, value) for number in rest_numbers):
            # Another term of the formula compares with the source number.
            continue

        counted: list[tuple[Mapping[str, Any], str, int, Any]] = []
        for case in asserted_by_rule.get(rule_name, ()):
            key = _relation_key(case, relation_name)
            has, output = _output_value(case, rule_name)
            if key is None or not has or not in_effect(case):
                continue
            inputs = case["input"]
            if not all(
                any(_gives_input(item, name) for item in inputs) for name in other_names
            ):
                continue
            members = case["input"][key]
            if not isinstance(members, list):
                continue
            try:
                count = sum(
                    predicate.evaluate(
                        _member_values(member, predicate.inputs, key_names)
                    )
                    for member in members
                )
            except _Unresolved:
                continue
            counted.append((case, key, count, output))

        for at_case, at_key, at_count, at_output in counted:
            if at_count != value:
                continue
            rest_at = {k: v for k, v in at_case["input"].items() if k != at_key}
            witnessed_sides: set[int] = set()
            for other, other_key, other_count, other_output in counted:
                if other is at_case or other_key != at_key:
                    continue
                if case_period(other) != case_period(at_case) or other_count == value:
                    continue
                rest_other = {k: v for k, v in other["input"].items() if k != other_key}
                if not _same_input(rest_other, rest_at):
                    continue
                side = 1 if other_count > value else -1
                at_truth, other_truth = _as_truth(at_output), _as_truth(other_output)
                if at_truth is None or other_truth is None or at_truth == other_truth:
                    continue
                # The case inside the source interval asserts True.
                if side not in needed_sides or at_truth is not number_inside:
                    continue
                witnessed_sides.add(side)
            if sides <= witnessed_sides:
                return True
    return False
