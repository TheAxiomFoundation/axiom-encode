"""Whether a rule does the operations that its quoted words print, and no more.

The formula check asks whether a test case shows the printed operation, not what else
the formula does. The engine's record of a case supplies values that the check can't
work out itself, so a record counts only for a rule that passes here. Every operation,
limit and condition of the rule, and of each rule that it reads, needs a printed sign
or word of its own in what that rule quotes, and every one that the clause prints must
be done. Words and formulas that can't be counted here are refused.

The operands aren't compared with the printed ones: a swapped or a wrong operand
passes, as it does without a record.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

# Exactly two amounts: a range of lines or a longer list has an unknown count.
_PAIR = (
    r"\b(?!\s+lines\s+\S+\s+to\b)(?=[^.,;:]*\s(?:and|to)\s[^.,;:]*(?:[.;:]|\Z))"
    r"(?![^.;:]*\s(?:and|to)\s[^.;:]*\s(?:and|to)\s)"
)
# One match is one operation. A label is none: the signs after "Add:" count.
_PRINTED = re.compile(
    rf"""
    (?P<label>\badd: | \bif\s+negative,\s+show\s+in\s+brackets)
    | (?P<floor>\bif\s+(?:(?:the\s+result|it)\s+is\s+)?negative,\s+enter\s+["“]?
        (?:0|zero)\b)
    | (?P<add>\+ | \bplus\b | \b(?:add(?:ing)?|(?:sum|total)\s+of){_PAIR})
    | (?P<subtract>(?<=\s)[−–-](?=\s) | \bminus\b | \bsubtract(?:ing)?\b
        | \bdifference\s+between\b)
    | (?P<multiply>[×*] | (?:%|\bper\s?cent)\s+of\b | \bmultipl(?:y|ying|ied)\b)
    | (?P<divide>[÷/] | \bdivid(?:e|ing|ed)\b)
    | (?P<min>\b(?:less|low|small)er\s+of\b)
    | (?P<max>\b(?:great|high|larg)er\s+of\b)
    """,
    re.IGNORECASE | re.VERBOSE,
)
_NOT = re.compile(
    r"\b(?:not|no|nor|neither|never|unless|except|without|other\s+than)\b", re.I
)
_IF = re.compile(r"\b(?:if|when|only|provided)\b", re.I)
_SIGNS = {ast.Add: "add", ast.Sub: "subtract", ast.Mult: "multiply", ast.Div: "divide"}
_SMALL_WORDS = frozenset("a an and are by for has have is of or the to was".split())


class _Unread(Exception):
    """Words or a formula whose operations can't be counted."""


@dataclass
class _Formula:
    """What one formula writes, whether a case reaches it or not."""

    done: list[str] = field(default_factory=list)
    operands: list[str] = field(default_factory=list)
    numbers: list[float] = field(default_factory=list)
    facts: list[str] = field(default_factory=list)


def _read(text: str, *, judgment: bool) -> _Formula:
    from . import source_completeness as s

    formula, parts = _Formula(), []
    while not judgment and (branch := s._parse_first_formula_branch_node(text)):
        # An amount under a condition, else 0. Another second result would be an
        # amount of its own.
        around = text[: branch.start] + text[branch.end :]
        if around.strip() or branch.kind != "if" or branch.choices[1].strip() != "0":
            raise _Unread
        parts.append((s._parse_formula_expression(branch.selectors[0]), True))
        text = branch.choices[0]
    parts.append((s._parse_formula_expression(text), judgment))
    while parts:
        node, condition = parts.pop()
        match node:
            case ast.Name(name):
                (formula.facts if condition else formula.operands).append(name)
            case ast.BoolOp(ast.And(), facts) if condition:
                parts += [(fact, True) for fact in facts]
            case ast.Constant(value) if not condition and type(value) in (int, float):
                formula.numbers.append(value)
            case ast.BinOp(left, sign, right) if not condition and type(sign) in _SIGNS:
                formula.done.append(_SIGNS[type(sign)])
                parts += [(left, False), (right, False)]
            case ast.Call(ast.Name("max" | "min" as limit), [left, right], []) if (
                not condition
            ):
                floor = limit == "max" and ast.unparse(left) == "0"
                formula.done.append("floor" if floor else limit)
                parts += [(right, False)] if floor else [(left, False), (right, False)]
            case _:
                raise _Unread
    return formula


def _printed(text: str, start: int, end: int) -> tuple[set[tuple[str, int]], str]:
    """The operations that a part of the source prints, by place, and its other words."""
    from . import source_completeness as s

    rest = _PRINTED.sub("@", text[start:end])
    unread = (s._UNREAD_OPERATION, _NOT, *s._MARKED_CLAUSE_OPERATIONS.values())
    if s._formula_operation_kinds(rest) or any(w.search(rest) for w in unread):
        raise _Unread
    found = _PRINTED.finditer(text, start, end)
    return {(str(m.lastgroup), m.start()) for m in found if m["label"] is None}, rest


def _figures(words: str) -> set[float]:
    """The numbers in the words, also as a share of 100, without those of lines."""
    figures = re.findall(r"(?<!line )(?<!lines )\b\d[\d,]*(?:\.\d+)?", words, re.I)
    values = {float(figure.replace(",", "")) for figure in figures}
    return values | {round(value / 100, 9) for value in values}


def _says(words: str, name: str) -> bool:
    """Whether the words hold every telling word of a name, whatever its ending."""
    printed = {word[:5] for word in re.findall(r"[a-z0-9]+", words.casefold())}
    telling = {*name.casefold().split("_")} - _SMALL_WORDS
    return bool(telling) and all(word[:5] in printed for word in telling)


def does_only_what_is_printed(
    name: str,
    case: dict[str, Any],
    branch: Any,
    *,
    source_text: str,
    citation: str,
    rules: Mapping[str, dict[str, Any]],
) -> bool:
    """Compare a rule, and every rule that it reads, with the words that they quote."""
    from . import source_completeness as s

    formulas: dict[str, _Formula] = {}
    # Each operation done, with the printed ones that it can stand for.
    done: dict[tuple[str, int], set[tuple[str, int]]] = {}
    printed: set[tuple[str, int]] = set()

    def compare(rule: dict[str, Any]) -> _Formula:
        text = s._rule_formula_text_for_case(rule, case)
        version = s._selected_rule_formula_version_index(rule, case)
        if text is None or version is None or rule.get("rounding") is not None:
            raise _Unread
        formula = _read(text, judgment=rule.get("dtype") == "Judgment")
        cues, words = set(), ""
        for path, cited, excerpt in s._rule_source_excerpt_atoms(rule):
            quote = r"\s+".join(map(re.escape, excerpt.split()))
            place = re.search(quote, source_text, re.IGNORECASE)
            if (
                formula.done + formula.facts
                and place is not None
                and s._formula_proof_version_index(path) == version
                and cited.strip("/").casefold() == citation.strip("/").casefold()
            ):
                cues |= _printed(source_text, *place.span())[0]
                words += f" {place[0]}"
        if not all(fact in rules or _says(words, fact) for fact in formula.facts) or (
            {*formula.numbers} - _figures(words)
        ):
            raise _Unread
        for number, kind in enumerate(formula.done):
            done[rule["name"], number] = {cue for cue in cues if cue[0] == kind}
        return formula

    def origin(operand: str) -> str:
        """What an operand holds, past the rules that only pass it on."""
        while (copy := formulas.get(operand)) and not copy.done + copy.facts:
            if not copy.operands:
                break
            operand = copy.operands[0]
        return operand

    try:
        pending = [name]
        while pending:
            rule_name = pending.pop()
            if rule_name in rules and rule_name not in formulas:
                formulas[rule_name] = formula = compare(rules[rule_name])
                pending += formula.operands + formula.facts
        parts = [(start, end) for start, end, _text in branch.computation_chapeaux]
        for start, end in [(branch.start, branch.end), *parts]:
            cues, rest = _printed(source_text, start, end)
            printed |= cues
            if _IF.search(rest) and not any(f.facts for f in formulas.values()):
                raise _Unread
    except _Unread:
        return False
    # Every operation done and every one printed has a partner of its own, and no
    # operand is used twice.
    shown = {cue: {d for d, cues in done.items() if cue in cues} for cue in printed}
    return (
        bool(printed)
        and not s._unmatched_evidence_obligations(done)
        and not s._unmatched_evidence_obligations(shown)
        and all(
            len({*map(origin, formula.operands)}) == len(formula.operands)
            for formula in formulas.values()
        )
    )
