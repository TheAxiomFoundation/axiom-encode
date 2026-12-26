"""Credit a printed edge that two cases of the file show together (#3223).

Rev. Proc. 2026-35, section 3.27, adds an amount "for each percentage point" above 25
percent. The points are an input of their own, so a right case at exactly 25 percent has 0
points and gives the same result just above the edge. The edge check moves one input of one
case, sees no change and drops the case.

``shown_by_two_cases`` is asked only after that check has found nothing. It credits the
edge in one closed form and says no in every other case:

* the source prints the number with one phrase of ``_BEFORE`` or ``_AFTER`` directly
  beside it, and the rule covers that branch;
* the rule's one formula is ``if CONDITION: AMOUNT else: AMOUNT``. The condition is one
  comparison ``input SIGN limit`` with the sign that the phrase asks for, alone or joined
  by ``and`` with yes/no inputs. The limit is a named amount or a number and is exactly
  the printed number on the date of the case. The amounts are inputs, named amounts and
  numbers, joined by ``+ - * /``;
* one case has exactly the number and another lies across it. Every other input is the
  same, except numbers that no condition of the module reads. The yes/no inputs are true;
* the formula gives the asserted output of both cases, and the two outputs differ. With
  the second case's amounts it still gives the first output at the number, so the
  comparison makes the difference and not the amounts;
* no other rule of the module reads that input or that limit, unless it has the same form
  and shows the edge with its own output.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Final

from . import formula_nodes as fn
from . import source_statement_checks as ss

#: A phrase and the sign it asks for, without and with a "not" directly before it.
_SIGNS: Final = {
    "more than": (">", "<="),
    "greater than": (">", "<="),
    "exceed": (">", "<="),
    "exceeds": (">", "<="),
    "exceeding": (">", "<="),
    "less than": ("<", ">="),
    "at least": (">=", None),
}
_BEFORE: Final = re.compile(
    r"(?P<lead>\b(?:or|and|to|as|not|cannot|no|nor)\s+|[/,(-]\s*)?"
    r"\b(?P<phrase>more\s+than|greater\s+than|exceed(?:s|ing)?|less\s+than|at\s+least)"
    r"\s+[$£€]?$",
    re.IGNORECASE,
)
_NUMBER: Final = re.compile(
    r"[$£€]?(?P<figure>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(?![\w]|[.,-]\d)"
    r"(?P<percent>\s?(?:%|per\s?cent(?:um)?\b))?"
)
_AFTER: Final = re.compile(r"\s+or\s+(?P<phrase>more|less)\b(?!\s+than)", re.IGNORECASE)
#: "25 percent or equal", "25 percent or a higher share": another phrase than it seems.
_WIDER: Final = re.compile(r"\s*,?\s*\(?(?:or|and|and/or)\b", re.IGNORECASE)
_SAME_BOTH_TIMES: Final = frozenset({"name", "input", "output"})


@dataclass(frozen=True)
class _Form:
    """The rule in the closed form."""

    rule: str
    input: str
    facts: frozenset[str]
    amounts: frozenset[str]
    limits: frozenset[str]


def _sign_and_number(text: str, start: int) -> tuple[str, Fraction] | None:
    """The sign that the words beside the number at ``start`` ask for."""

    number = _NUMBER.match(text, start)
    if number is None:
        return None
    value = Fraction(number["figure"].replace(",", ""))
    if number["percent"]:
        value /= 100
    before = _BEFORE.search(text[max(0, start - 40) : start])
    after = _AFTER.match(text, number.end())
    if before is not None and after is None:
        if _WIDER.match(text, number.end()):
            return None
        lead = (before["lead"] or "").strip().lower()
        if lead not in ("", "not", "cannot", "no"):
            return None
        phrase = " ".join(before["phrase"].lower().split())
        sign = _SIGNS[phrase][bool(lead)]
        return None if sign is None else (sign, value)
    if after is not None and before is None:
        lead_in = text[max(0, start - 12) : start]
        if re.search(r"\b(?:not|no|nor|or|to)\s+[$£€]?$", lead_in, re.IGNORECASE):
            return None
        return (">=" if after["phrase"].lower() == "more" else "<="), value
    return None


def _formula(rule: Mapping[str, Any]) -> fn.Node | None:
    """The one formula of a rule, or ``None``."""

    versions = rule.get("versions")
    formulas = ss._rule_formulas(rule)
    if not isinstance(versions, list) or len(versions) != 1 or len(formulas) != 1:
        return None
    return _tree(formulas[0][1])


def _tree(formula: str) -> fn.Node | None:
    if len(formula) > ss.MAX_FORMULA_CHARS:
        return None
    try:
        return ss.formula_tree(formula)
    except (ss._ParseExhausted, RecursionError):
        return None


def _formula_on(rule: Mapping[str, Any], day: str) -> str | None:
    """The formula of a rule on one day."""

    found: dict[str, str] = {}
    for version in rule.get("versions") or ():
        if not isinstance(version, Mapping) or version.get("formula") is None:
            return None
        first = str(version.get("effective_from") or "")[:10]
        last = str(version.get("effective_to") or "9999-12-31")[:10]
        if re.fullmatch(r"\d{4}-\d\d-\d\d", first) is None or first in found:
            return None
        if first <= day <= last:
            found[first] = str(version["formula"])
    return found[max(found)] if found else None


def _value_on(rule: Mapping[str, Any], day: str) -> Fraction | None:
    """The number of a named amount on one day."""

    formula = _formula_on(rule, day)
    return None if formula is None else ss._parameter_value(formula)


def _amount_names(node: fn.Node) -> frozenset[str] | None:
    """The names of an amount without any condition or call, or ``None``."""

    if isinstance(node, fn.Num):
        return frozenset()
    if isinstance(node, fn.Name):
        return frozenset({node.id})
    if isinstance(node, fn.Unary) and node.op == "-":
        return _amount_names(node.operand)
    if isinstance(node, fn.Bin) and node.op in ("+", "-", "*", "/"):
        left, right = _amount_names(node.left), _amount_names(node.right)
        return None if left is None or right is None else left | right
    return None


def _form(
    name: str,
    rule: Mapping[str, Any],
    sign: str,
    is_limit: Callable[[fn.Node], bool],
    is_parameter: Callable[[str], bool],
    is_input: Callable[[str], bool],
) -> _Form | None:
    tree = _formula(rule)
    if not isinstance(tree, fn.If):
        return None
    test = tree.test
    if isinstance(test, fn.BoolOp) and test.op == "and":
        parts = test.values
    else:
        parts = (test,)
    compared = [part for part in parts if isinstance(part, fn.Compare)]
    facts = [part.id for part in parts if isinstance(part, fn.Name)]
    if len(compared) != 1 or len(facts) != len(parts) - 1:
        return None
    (comparison,) = compared
    if (
        comparison.ops != (sign,)
        or not isinstance(comparison.left, fn.Name)
        or not is_limit(comparison.comparators[0])
    ):
        return None
    limit = comparison.comparators[0]
    arms = _amount_names(tree.body), _amount_names(tree.orelse)
    if arms[0] is None or arms[1] is None:
        return None
    amounts = {one for one in arms[0] | arms[1] if not is_parameter(one)}
    names = {comparison.left.id, *facts, *amounts}
    if (
        not all(is_input(one) for one in names)
        or len(names) != 1 + len(facts) + len(amounts)
        or (isinstance(limit, fn.Name) and limit.id in arms[0] | arms[1])
    ):
        return None
    return _Form(
        name,
        comparison.left.id,
        frozenset(facts),
        frozenset(amounts),
        frozenset({limit.id} if isinstance(limit, fn.Name) else ()),
    )


def _read_by_conditions(rules: Mapping[str, Mapping[str, Any]]) -> set[str] | None:
    """Every name that a condition of the module reads, also through another rule."""

    read: set[str] = set()
    everything: dict[str, set[str]] = {}
    for name, rule in rules.items():
        for _version, formula in ss._rule_formulas(rule):
            tree = _tree(formula)
            if tree is None:
                return None
            names = everything.setdefault(name, set())
            names.update(node.id for node in fn.walk(tree) if isinstance(node, fn.Name))
            for node in fn.walk(tree):
                if isinstance(node, fn.If):
                    conditions: tuple[fn.Node, ...] = (node.test,)
                elif isinstance(node, fn.Match):
                    conditions = (node.subject,)
                elif isinstance(node, (fn.Compare, fn.BoolOp, fn.Other)) or (
                    isinstance(node, fn.Unary) and node.op == "not"
                ):
                    conditions = (node,)
                else:
                    continue
                read.update(
                    part.id
                    for condition in conditions
                    for part in fn.walk(condition)
                    if isinstance(part, fn.Name)
                )
    pending = list(read)
    while pending:
        for name in everything.get(pending.pop(), set()) - read:
            read.add(name)
            pending.append(name)
    return read


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _pairs(
    form: _Form,
    cases: Sequence[Mapping[str, Any]],
    number: Fraction,
    sign: str,
    free: Collection[str],
    key_names: Callable[[object], Collection[str]],
) -> Iterator[tuple[Mapping[str, Any], Mapping[str, Any], object]]:
    """A case at the number and one across it that are the same household."""

    def key_of(case: Mapping[str, Any], name: str) -> object | None:
        inputs = case.get("input")
        if not isinstance(inputs, dict):
            return None
        keys = [key for key in inputs if name in key_names(key)]
        return keys[0] if len(keys) == 1 else None

    def exact(value: object) -> Fraction | None:
        try:
            return Fraction(str(value)) if _is_number(value) else None
        except (ValueError, OverflowError):
            return None

    for at_edge in cases:
        key = key_of(at_edge, form.input)
        if key is None or exact(at_edge["input"][key]) != number:
            continue
        inputs = at_edge["input"]
        if not all(
            (fact_key := key_of(at_edge, fact)) is not None and inputs[fact_key] is True
            for fact in form.facts
        ):
            continue
        for across in cases:
            others = across.get("input")
            if (
                not isinstance(others, dict)
                or others.keys() != inputs.keys()
                or (there := exact(others[key])) is None
                or not (there > number if sign in (">", "<=") else there < number)
                or {k: v for k, v in at_edge.items() if k not in _SAME_BOTH_TIMES}
                != {k: v for k, v in across.items() if k not in _SAME_BOTH_TIMES}
            ):
                continue
            if all(
                one == key
                or (
                    isinstance(value, bool) is isinstance(others[one], bool)
                    and value == others[one]
                )
                or (
                    _is_number(value)
                    and _is_number(others[one])
                    and any(name in free for name in key_names(one))
                )
                for one, value in inputs.items()
            ):
                yield at_edge, across, key


def shown_by_two_cases(
    text: str,
    start: int,
    value: float,
    *,
    covering: Iterable[str],
    rules: Mapping[str, Mapping[str, Any]],
    cases: Mapping[str, Sequence[Mapping[str, Any]]],
    key_names: Callable[[object], Collection[str]],
    day_of: Callable[[Mapping[str, Any]], str],
    gives: Callable[[Mapping[str, Any], Mapping[str, Any]], Any],
    asserted: Callable[[Mapping[str, Any], str], Any],
    equal: Callable[[Mapping[str, Any], Any, Any], bool],
) -> bool:
    """Whether two cases of the file show the edge printed at ``text[start:]``.

    ``gives`` runs a rule for a case, ``asserted`` reads the case's output for a rule and
    ``equal`` compares the two as the companion check does.
    """

    words = _sign_and_number(text, start)
    if words is None or words[1] != Fraction(str(value)):
        return False
    sign, number = words

    def is_parameter(name: str) -> bool:
        return str(rules.get(name, {}).get("kind") or "").strip() == "parameter"

    def is_limit_on(day: str | None) -> Callable[[fn.Node], bool]:
        def is_limit(node: fn.Node) -> bool:
            if isinstance(node, fn.Num):
                return node.value == number
            if not isinstance(node, fn.Name) or not is_parameter(node.id):
                return False
            return day is None or _value_on(rules[node.id], day) == number

        return is_limit

    def find(day: str | None) -> dict[str, _Form]:
        forms = {
            name: _form(
                name,
                rules[name],
                sign,
                is_limit_on(day),
                is_parameter,
                lambda one: one not in rules,
            )
            for name in dict.fromkeys(covering)
            if name in rules
            and not is_parameter(name)
            and (day is None or _formula_on(rules[name], day) is not None)
        }
        return {name: form for name, form in forms.items() if form is not None}

    covering = tuple(covering)
    # Most rules have another form: nothing below is read for them.
    candidates = find(None)
    if not candidates or (read := _read_by_conditions(rules)) is None:
        return False
    days = {day_of(case) for name in candidates for case in cases.get(name, ())}
    for day in sorted(days):
        forms = find(day) if re.fullmatch(r"\d{4}-\d\d-\d\d", day) else {}
        if forms and _alone(forms, rules, number, is_parameter, day):
            if all(
                _shows(
                    form,
                    rules[name],
                    [case for case in cases.get(name, ()) if day_of(case) == day],
                    number=number,
                    sign=sign,
                    free=form.amounts - read,
                    key_names=key_names,
                    gives=gives,
                    asserted=asserted,
                    equal=equal,
                )
                for name, form in forms.items()
            ):
                return True
    return False


def _alone(
    forms: Mapping[str, _Form],
    rules: Mapping[str, Mapping[str, Any]],
    number: Fraction,
    is_parameter: Callable[[str], bool],
    day: str,
) -> bool:
    """No rule outside ``forms`` reads the input or the number."""

    names = {form.input for form in forms.values()}
    names.update(
        name
        for name, rule in rules.items()
        if is_parameter(name) and _value_on(rule, day) == number
    )
    for name, rule in rules.items():
        if name in forms or is_parameter(name):
            continue
        for _version, formula in ss._rule_formulas(rule):
            tree = _tree(formula)
            if tree is None or any(
                (isinstance(node, fn.Name) and node.id in names)
                or (isinstance(node, fn.Num) and node.value == number)
                for node in fn.walk(tree)
            ):
                return False
    return True


def _shows(
    form: _Form,
    rule: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    *,
    number: Fraction,
    sign: str,
    free: Collection[str],
    key_names: Callable[[object], Collection[str]],
    gives: Callable[[Mapping[str, Any], Mapping[str, Any]], Any],
    asserted: Callable[[Mapping[str, Any], str], Any],
    equal: Callable[[Mapping[str, Any], Any, Any], bool],
) -> bool:
    for at_edge, across, key in _pairs(form, cases, number, sign, free, key_names):
        here, there = asserted(at_edge, form.rule), asserted(across, form.rule)
        if not _is_number(here) or not _is_number(there) or here == there:
            continue
        borrowed = {**across, "input": {**across["input"], key: at_edge["input"][key]}}
        if (
            equal(rule, gives(rule, at_edge), here)
            and equal(rule, gives(rule, across), there)
            and equal(rule, gives(rule, borrowed), here)
        ):
            return True
    return False
