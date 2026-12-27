"""Ask the reviewer about two printed limits that a yes/no decides between.

"Resources will not exceed $A, except that, for a household with C, they will not
exceed $B" prints one limit for each kind of household. Which words belong to which
limit is for a reader to say. This module only puts the facts side by side: the
amounts that a rule's formula reads with a yes and with a no of one condition, every
sentence of the source that prints one of them, and the cases that state the condition
and assert the rule. It asks one question for each two amounts and gives no answer.
"""

from __future__ import annotations

import ast
import functools
import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from decimal import Decimal, InvalidOperation
from typing import Any, NamedTuple

from . import source_completeness as sc

_MOST_QUESTIONS = 5
_MOST_LISTED = 20
_MOST_DEPTH = 24
_LONG_SENTENCE = 800
_SENTENCE_END = re.compile(
    r"[.!?][\"”’)]*\s+(?=[\"“(]?[A-Z0-9$£€])|\n\s*\n|\n(?=\s*(?:\(\w{1,4}\)|[-•*]\s))"
)
_MONEY_BEFORE = re.compile(r"(?:[$£€¥]|\b(?:kr|USD|EUR|GBP|DKK|CAD|NZD))\.?\s?$")
_UNIT_BEHIND = re.compile(
    r"\s?(?:[%£€]|(?:dollars?|euros?|pounds?|cents?|pence|kroner|kr|per\s?cent)\b)",
    re.IGNORECASE,
)
_NAME = re.compile(r"[A-Za-z_]\w*")
_JOINING = frozenset({"and", "or", "not"})
_JOINED = (ast.Name, ast.Load, ast.BoolOp, ast.boolop, ast.UnaryOp, ast.Not)
_SUM = re.compile(r"\b(?:sum|sum_where|count_where)\s*\(")
_TRUTHS = {"true": True, "holds": True, "false": False, "not_holds": False}
_Amounts = frozenset[Decimal]


class _Reading(NamedTuple):
    """What a formula can still be: its truth, the amounts it reads, its results."""

    truth: bool | None = None
    amounts: _Amounts = frozenset()
    results: _Amounts = frozenset()


class _Choice(NamedTuple):
    """The printed amounts that rules read with a yes and with a no of a condition."""

    rules: tuple[str, ...]
    condition: str
    yes: _Amounts
    no: _Amounts
    is_yes_no: bool = False


def limit_questions(
    payload: Mapping[str, Any],
    cases: Sequence[Any],
    source_text: str,
    extract_numbers: sc.NumericOccurrenceExtractor,
) -> list[tuple[str, str]]:
    """The condition and the text of each question; one text for more than five."""

    dated = [
        (sc._normalized_case_period(dict(case)), case)
        for case in cases
        if isinstance(case, Mapping)
    ]
    if not dated:
        return []
    module_on = functools.cache(lambda day: _Module(payload, day))
    module = module_on(max(day for day, _case in dated))
    if not (choices := _choices(module)):
        return []
    printed = _printed_amounts(source_text, extract_numbers)
    choices = _between_printed(choices, frozenset(printed))
    asked = _each_two_amounts(choices)
    told = {(choice.condition, pair) for pair, choice in asked.items()}
    questions = list(asked.values()) + [
        choice
        for choice in _limits_left_out(module, choices)
        if not any(
            choice.condition == condition and choice.yes | choice.no <= pair
            for condition, pair in told
        )
    ]
    if len(questions) > _MOST_QUESTIONS:
        places = {(choice.rules, choice.condition) for choice in questions}
        whole = [one for one in choices if (one.rules, one.condition) in places]
        return [(whole[0].condition, _one_for_all(whole))]
    return [
        (
            choice.condition,
            _question(
                choice,
                _sentences(source_text, printed, choice.yes | choice.no),
                _shown(module_on, dated, choice),
            ),
        )
        for choice in questions
    ]


# What the formulas read


class _Module:
    """The formulas and tables of a module that are in force on one day."""

    def __init__(self, payload: Mapping[str, Any], day: str) -> None:
        self.formulas: dict[str, str] = {}
        self.tables: dict[str, dict[Decimal, Decimal]] = {}
        self.judged: set[str] = set()
        self._read: dict[Any, _Reading] = {}
        self._parsed: dict[str, Any] = {}
        self._reached: dict[str, set[str]] = {}
        for rule in _mappings(payload.get("rules")):
            name, version = str(rule.get("name")), _version(rule, day)
            if rule.get("kind") == "parameter":
                values = version.get("values")
                if not isinstance(values, Mapping):
                    values = {0: version.get("formula")}
                self.tables[name] = {
                    _decimal(key): _decimal(value) for key, value in values.items()
                }
            elif rule.get("kind") == "derived":
                self.formulas[name] = sc._mask_formula_comments(
                    str(version.get("formula") or "")
                )
                if rule.get("dtype") == "Judgment":
                    self.judged.add(name)

    def reached(self, name: str) -> set[str]:
        """Every name that a rule reads, itself or through other rules."""

        if name not in self._reached:
            found: set[str] = set()
            pending = [name]
            while pending:
                if (item := pending.pop()) not in found:
                    found.add(item)
                    pending += _NAME.findall(self.formulas.get(item, ""))
            self._reached[name] = found
        return self._reached[name]

    def conditions(self, name: str) -> list[str]:
        """The named yes/nos behind a rule, alone and as they stand joined."""

        found = {
            condition
            for item in self.reached(name) & self.formulas.keys()
            for expression in sc._parsed_formula_expressions(self.formulas[item])
            for condition in _conditions(expression)
        }
        return sorted(found, key=lambda text: (text.count(" "), text))

    def rule(
        self, name: str, known: Mapping[str, bool | None], above: tuple[str, ...] = ()
    ) -> _Reading:
        """What a rule can still be when the truth of some conditions is known."""

        # Only the conditions that the rule reads can change what it is.
        known = {
            condition: truth
            for condition, truth in known.items()
            if self.reached(name).issuperset(set(_NAME.findall(condition)) - _JOINING)
        }
        key = name, frozenset(known.items())
        if key not in self._read:
            if name in above or len(above) > _MOST_DEPTH:
                return _Reading()
            self._read[key] = self.text(self.formulas[name], known, (*above, name))
        return self._read[key]

    def held(self, name: str, known: Mapping[str, bool | None]) -> _Amounts:
        """The amounts that a rule can be, or else those that it reads."""

        reading = self.rule(name, known)
        return reading.results or reading.amounts

    def text(
        self, text: str, known: Mapping[str, bool | None], above: tuple[str, ...]
    ) -> _Reading:
        if text not in self._parsed:
            self._parsed[text] = sc._first_formula_branch_node(
                text
            ) or sc._parse_formula_expression(text)
        node = self._parsed[text]
        if node is None:
            return _Reading()
        if isinstance(node, ast.expr):
            return self.expression(node, known, above)
        selectors = [self.text(part, known, above) for part in node.selectors]
        choices = list(node.choices)
        if not node.patterns:
            # Leave out what comes after a yes, and what stands behind a no.
            truths = [selector.truth for selector in selectors]
            last = truths.index(True) if True in truths else len(truths)
            choices = [
                choice
                for index, choice in enumerate(choices)
                if index == last or (index < last and truths[index] is None)
            ]
            selectors = selectors[: last + 1]
        read = [self.text(choice, known, above) for choice in choices]
        amounts = frozenset().union(*(item.amounts for item in (*selectors, *read)))
        if (text[: node.start] + text[node.end :]).strip():
            # The choice is a part of more, as in "income <= (if a: 1 else: 2)".
            rest = f"{text[: node.start]} 0 {text[node.end :]}"
            return _Reading(None, amounts | self.text(rest, known, above).amounts)
        truths = {item.truth for item in read}
        return _Reading(
            truths.pop() if len(truths) == 1 else None,
            amounts,
            frozenset().union(*(item.results for item in read)),
        )

    def expression(
        self, node: ast.expr, known: Mapping[str, bool | None], above: tuple[str, ...]
    ) -> _Reading:
        if (truth := known.get(ast.unparse(node))) is not None:
            return _Reading(truth)
        if isinstance(node, ast.Name) and node.id in self.formulas:
            return self.rule(node.id, known, above)
        if isinstance(node, ast.Name) and node.id not in self.tables:
            return _Reading(_TRUTHS.get(node.id))
        if isinstance(node, (ast.Name, ast.Constant)):
            amounts = frozenset(
                self.tables[node.id].values()
                if isinstance(node, ast.Name)
                else [_decimal(node.value)]
            )
            return _Reading(None, amounts, amounts)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            truth, amounts, _results = self.expression(node.operand, known, above)
            return _Reading(None if truth is None else not truth, amounts)
        if isinstance(node, ast.BoolOp):
            settled = isinstance(node.op, ast.Or)
            parts = [self.expression(part, known, above) for part in node.values]
            if any(part.truth is settled for part in parts):
                return _Reading(settled)
            unsettled = [part.amounts for part in parts if part.truth is None]
            truth = None if unsettled else not settled
            return _Reading(truth, frozenset().union(*unsettled))
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            table = self.tables.get(node.value.id, {})
            keys = self.expression(node.slice, known, above).results & table.keys()
            cells = frozenset(table[key] for key in keys or table)
            return _Reading(None, cells, cells)
        inner = (
            self.expression(child, known, above).amounts
            for child in ast.iter_child_nodes(node)
            if isinstance(child, ast.expr)
        )
        return _Reading(None, frozenset().union(*inner))


def _conditions(node: ast.expr) -> list[str]:
    """The names that stand where a yes/no stands, and those that stand joined."""

    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return _conditions(node.operand)
    if isinstance(node, ast.BoolOp):
        joined = all(isinstance(part, _JOINED) for part in ast.walk(node))
        return [name for part in node.values for name in _conditions(part)] + (
            [ast.unparse(node)] if joined else []
        )
    return [node.id] if isinstance(node, ast.Name) else []


def _mappings(value: Any) -> list[Mapping[str, Any]]:
    items = value if isinstance(value, list) else []
    return [item for item in items if isinstance(item, Mapping)]


def _version(rule: Mapping[str, Any], day: str) -> Mapping[str, Any]:
    in_force = [
        version
        for version in _mappings(rule.get("versions"))
        if str(version.get("effective_from") or "")[:10] <= day
        and str(version.get("effective_to") or "9999")[:10] >= day
    ]
    return max(in_force, key=lambda one: str(one.get("effective_from")), default={})


def _decimal(value: Any) -> Decimal | None:
    try:
        number = Decimal(str(value).replace("_", "").strip())
    except InvalidOperation:
        return None
    return number.normalize() if number.is_finite() else None


# Which amounts a condition decides about


def _choices(module: _Module) -> list[_Choice]:
    """Every rule and condition with other amounts for a yes than for a no."""

    found = []
    for name in module.formulas:
        for condition in module.conditions(name):
            yes, no = (module.held(name, {condition: truth}) for truth in (True, False))
            if name not in module.judged and not module.rule(name, {}).results:
                yes, no = yes - no, no - yes
            if yes != no:
                found.append(
                    _Choice((name,), condition, yes, no, name in module.judged)
                )
    return found


def _between_printed(choices: Iterable[_Choice], printed: _Amounts) -> list[_Choice]:
    """The choices between printed amounts, also where two rules hold one each."""

    found = [
        choice._replace(yes=choice.yes & printed, no=choice.no & printed)
        for choice in choices
        if choice.yes & printed != choice.no & printed
    ]
    by_condition = defaultdict(list)
    for choice in found:
        if choice.is_yes_no:
            by_condition[choice.condition].append(choice)
    return found + [
        _Choice(one.rules + two.rules, condition, one.yes, two.no)
        for condition, same in by_condition.items()
        for one in same
        for two in same
    ]


def _each_two_amounts(choices: Iterable[_Choice]) -> dict[_Amounts, _Choice]:
    """For each two amounts the choice that keeps them apart most clearly."""

    found: dict[_Amounts, tuple[int, _Choice]] = {}
    for rules, condition, yes, no, _is_yes_no in choices:
        for one in sorted(yes):
            for two in sorted(no):
                pair = frozenset((one, two))
                choice = _Choice(rules, condition, yes & pair, no & pair)
                if choice.yes == choice.no:
                    continue
                order = len(choice.yes) + len(choice.no)
                if pair not in found or order < found[pair][0]:
                    found[pair] = order, choice
    return {pair: choice for pair, (_order, choice) in found.items()}


def _limits_left_out(module: _Module, choices: Iterable[_Choice]) -> list[_Choice]:
    """Where a yes/no rule holds a sum against printed limits for one answer only."""

    return [
        choice
        for choice in choices
        if choice.is_yes_no
        and not (choice.yes and choice.no)
        and any(
            _SUM.search(module.formulas.get(name, ""))
            for name in module.reached(choice.rules[0])
        )
    ]


# What the source prints and what the cases show


def _printed_amounts(
    text: str, extract_numbers: sc.NumericOccurrenceExtractor
) -> dict[Decimal, list[int]]:
    """Every sum of money and every percentage of the source, with its places."""

    found: dict[Decimal, list[int]] = defaultdict(list)
    for number in extract_numbers(text):
        if (
            number.has_rate_context
            or _MONEY_BEFORE.search(text, max(0, number.start - 5), number.start)
            or _UNIT_BEHIND.match(text, number.end)
        ):
            for value in {number.value, number.source_value}:
                if (amount := _decimal(value)) not in (None, 0, 1):
                    found[amount].append(number.start)
    return found


def _sentences(
    text: str, printed: Mapping[Decimal, list[int]], amounts: Iterable[Decimal]
) -> list[str]:
    """Every sentence that prints one of these amounts, a very long one in part."""

    ends = [0, *(match.end() for match in _SENTENCE_END.finditer(text)), len(text)]
    found = {}
    for place in sorted({place for amount in amounts for place in printed[amount]}):
        start = max(end for end in ends if end <= place)
        end = min(end for end in ends if end > place)
        if end - start > _LONG_SENTENCE:
            start = max(start, place - _LONG_SENTENCE // 2)
            end = min(end, place + _LONG_SENTENCE // 2)
        found[" ".join(text[start:end].split()).replace("`", "'")] = None
    return list(found)


def _shown(
    module_on: Callable[[str], _Module],
    dated: Iterable[tuple[str, Mapping[str, Any]]],
    choice: _Choice,
) -> dict[tuple[bool, _Amounts], list[str]]:
    """The cases with a yes and with a no, by the amounts that the rules read there."""

    condition = sc._parse_formula_expression(choice.condition)
    amounts = choice.yes | choice.no
    shown = defaultdict(list)
    for day, case in dated:
        module, asserted = module_on(day), _stated(case.get("output"))
        stated = _stated(case.get("input")) | asserted
        # A rule that reads one of the amounts must not stand in for its formula.
        known = {
            name: sc._boolean_value(value)
            for name, value in stated.items()
            if name not in module.formulas
            or not module.rule(name, {}).amounts & amounts
        }
        rules = module.formulas.keys() & asserted.keys() & set(choice.rules)
        truth = module.expression(condition, known, ()).truth
        if rules and truth is not None:
            read = (module.held(name, known) & amounts for name in rules)
            shown[truth, frozenset().union(*read)].append(str(case.get("name")))
    return shown


def _stated(values: Any) -> dict[str, Any]:
    """What a case states, by short name: ``has_older`` for ``...#input.has_older``."""

    return {
        str(key).rpartition("#")[2].removeprefix("input."): value
        for key, value in (values.items() if isinstance(values, Mapping) else ())
    }


# The questions


def _question(
    choice: _Choice,
    sentences: Sequence[str],
    shown: Mapping[tuple[bool, _Amounts], Sequence[str]],
) -> str:
    cases = [
        f"{'yes' if truth else 'no'} with {_plain(amounts)}: {_named(names)}"
        for (truth, amounts), names in shown.items()
    ] + [
        f"no case shows it for a {'yes' if truth else 'no'}"
        for truth in (True, False)
        if not any(truth is answer for answer, _amounts in shown)
    ]
    ask = (
        "Does each group have the limit that its sentence gives it"
        if choice.yes and choice.no
        else "Is this the group that the source leaves out of the limit"
    )
    return (
        "[complete-source-unit:tests] A question for the reviewer: "
        f"{_told(choice)}. The source prints this in {_listed(sentences, '; ')}. "
        f"Cases: {'; '.join(cases)}. {ask}, and is a group missing?"
    )


def _one_for_all(choices: Iterable[_Choice]) -> str:
    told = list(map(_told, choices))
    return (
        "[complete-source-unit:tests] A question for the reviewer: yes/no conditions "
        f"decide between printed amounts in {len(told)} places. "
        f"{'; '.join(told[:_MOST_LISTED])}"
        f"{f'; and {len(told) - _MOST_LISTED} more' if len(told) > _MOST_LISTED else ''}."
        " Does each group have the limit that its sentence gives it, and is a group "
        "missing?"
    )


def _told(choice: _Choice) -> str:
    return (
        f"{_named(choice.rules)} reads {_plain(choice.yes)} with a yes of "
        f"`{choice.condition}`, and {_plain(choice.no)} with a no"
    )


def _plain(amounts: Iterable[Decimal]) -> str:
    return " and ".join(f"{amount:,f}" for amount in sorted(amounts)) or "no limit"


def _named(names: Sequence[str]) -> str:
    return _listed(names, ", ", most=4)


def _listed(texts: Sequence[str], link: str, most: int = 6) -> str:
    more = f" and {len(texts) - most} more" if len(texts) > most else ""
    return link.join(f"`{text}`" for text in texts[:most]) + more
