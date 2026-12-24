"""Whether a rule does the operations that its quoted words print, and no more.

The formula check asks whether a test case shows the printed operation. It doesn't
see what a formula does beside it. The engine's record of a case supplies values that
the check can't work out itself, so a record counts only for a rule that passes here.
Every operation, limit and condition of the rule, and of each rule that it reads,
needs a printed sign or word of its own in what that rule quotes, and every one that
the clause prints must be done. Formulas are read whole, also where no case reaches
them. Words and formulas that can't be counted here are refused.

The operands aren't compared with the printed ones: a swapped or a wrong operand
passes, as it does without a record.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Callable, Mapping
from typing import Any

# Exactly two amounts joined by "and". A longer list has an unknown count.
_PAIR = r"\b(?=[^.,;:]*\sand\s[^.,;:]*(?:[.;:]|\Z))(?![^.;:]*\sand\s[^.;:]*\sand\s)"
# One match is one operation. A label is none: the signs after "Add:" count.
_PRINTED = re.compile(
    rf"""
    (?P<label>\badd: | \bif\s+negative,\s+show\s+in\s+brackets)
    | (?P<floor>\bif\s+(?:(?:the\s+result|it)\s+is\s+)?negative,\s+enter\s+["“]?
        (?:0|nil|zero)\b)
    | (?P<add>\+ | \bplus\b | \badd(?:ing)?\b(?!\s+lines\b)[^.,;:]*?\sto\b
        | \b(?:add(?:ing)?|(?:sum|total)\s+of){_PAIR})
    | (?P<subtract>(?<=\s)[−–-](?=\s) | \bminus\b | \bdifference\s+between\b
        | \bsubtract(?:ing)?\b[^.,;:]*?\sfrom\b)
    | (?P<multiply>[×*] | \bmultiplied\s+by\b | \bmultiply(?:ing)?\b[^.,;:]*?\sby\b
        | (?<!\ball\s)\btimes\b | (?:%|\bper\s?cent)\s+of\b | \bproduct\s+of{_PAIR})
    | (?P<divide>÷ | (?<!\band)/(?!or\b) | \bdivided\s+by\b
        | \bdivid(?:e|ing)\b[^.,;:]*?\sby\b)
    | (?P<min>\b(?:less|low|small)er\s+of\b | \bmaximum(?:\s+of)?\s+(?=\$)
        | \bwhichever\s+is\s+(?:less|lower|smaller)\b)
    | (?P<max>\b(?:great|high|larg)er\s+of\b | \bminimum(?:\s+of)?\s+(?=\$)
        | \bwhichever\s+is\s+(?:more|greater|higher|larger)\b)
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


class _Formula:
    """What one formula writes: its operations, operands, numbers and conditions."""

    def __init__(self, text: str, *, judgment: bool) -> None:
        from . import source_completeness as s

        self.done: list[str] = []
        self.operands: list[str] = []
        self.numbers: list[float] = []
        self.facts: list[str] = []
        while not judgment and (branch := s._parse_first_formula_branch_node(text)):
            # An amount under a condition, else 0: any other second result would be
            # an amount of its own.
            around = text[: branch.start] + text[branch.end :]
            if (
                around.strip()
                or branch.kind != "if"
                or branch.choices[1].strip() != "0"
            ):
                raise _Unread
            self._condition(s._parse_formula_expression(branch.selectors[0]))
            text = branch.choices[0]
        read = self._condition if judgment else self._operation
        read(s._parse_formula_expression(text))

    def _condition(self, node: ast.AST | None) -> None:
        match node:
            case ast.Name(name):
                self.facts.append(name)
            case ast.BoolOp(ast.And(), facts):
                for fact in facts:
                    self._condition(fact)
            case _:
                raise _Unread

    def _operation(self, node: ast.AST | None) -> None:
        parts = []
        match node:
            case ast.Name(name):
                self.operands.append(name)
            case ast.Constant(value) if type(value) in (int, float):
                self.numbers.append(float(value))
            case ast.BinOp(left, sign, right) if type(sign) in _SIGNS:
                self.done.append(_SIGNS[type(sign)])
                parts = [left, right]
            case ast.Call(ast.Name("max" | "min" as limit), [first, second], []):
                parts = [first, second]
                if limit == "max" and ast.unparse(first) == "0":
                    limit, parts = "floor", [second]
                self.done.append(limit)
            case _:
                raise _Unread
        for part in parts:
            self._operation(part)


def _printed(text: str, start: int, end: int) -> tuple[set[tuple[str, int]], str]:
    """The operations that a part of the source prints, by place, and its other words."""
    from . import source_completeness as s

    cues, rest = set(), text[start:end]
    for match in _PRINTED.finditer(text, start, end):
        if match.lastgroup != "label":
            cues.add((str(match.lastgroup), match.start()))
        blank = "@" * len(match[0])
        rest = rest[: match.start() - start] + blank + rest[match.end() - start :]
    unread = (s._UNREAD_OPERATION, _NOT, *s._MARKED_CLAUSE_OPERATIONS.values())
    if s._formula_operation_kinds(rest) or any(w.search(rest) for w in unread):
        raise _Unread
    return cues, rest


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
    law_numbers: Mapping[str, Any],
    case_amounts: Mapping[str, Any],
    extract_numeric_occurrences: Callable[..., Any],
    numeric_value_is_grounded: Callable[..., bool],
) -> bool:
    """Compare a rule, and every rule that it reads, with the words that they quote.

    ``law_numbers`` are the values of the names that no case changes, and
    ``case_amounts`` the imported ones that a case sets: such an amount doesn't stand
    for a printed number, also when it happens to be the same.
    """
    from . import source_completeness as s

    formulas: dict[str, _Formula] = {}
    # Each operation done, with the printed ones that it can stand for.
    done: dict[tuple[str, int], set[tuple[str, int]]] = {}

    def read(rule: dict[str, Any]) -> _Formula:
        text = s._rule_formula_text_for_case(rule, case)
        version = s._selected_rule_formula_version_index(rule, case)
        if text is None or version is None or rule.get("rounding") is not None:
            raise _Unread
        judgment = str(rule.get("dtype")).casefold() == "judgment"
        formula = _Formula(text, judgment=judgment)
        cues, words = set(), ""
        if formula.done or formula.facts:
            for path, cited, excerpt in s._rule_source_excerpt_atoms(rule):
                quote = r"\s+".join(map(re.escape, excerpt.split()))
                place = re.search(quote, source_text, re.IGNORECASE)
                if (
                    place is not None
                    and s._formula_proof_version_index(path) == version
                    and cited.strip("/").casefold() == citation.strip("/").casefold()
                ):
                    cues |= _printed(source_text, *place.span())[0]
                    words += f" {place[0]}"
        if not all(fact in rules or _says(words, fact) for fact in formula.facts):
            raise _Unread
        for place, kind in enumerate(formula.done):
            done[rule["name"], place] = {cue for cue in cues if cue[0] == kind}
        return formula

    def origin(operand: str) -> str:
        """What an operand holds, past the rules that only pass it on."""
        for _ in formulas:
            copy = formulas.get(operand)
            if copy is None or copy.done or copy.facts or len(copy.operands) != 1:
                break
            operand = copy.operands[0]
        return operand

    printed: set[tuple[str, int]] = set()
    try:
        pending = [name]
        while pending:
            rule_name = pending.pop()
            if rule_name in rules and rule_name not in formulas:
                formulas[rule_name] = formula = read(rules[rule_name])
                pending += formula.operands + formula.facts
        read_formulas = formulas.values()
        parts = [(start, end) for start, end, _text in branch.computation_chapeaux]
        for start, end in [(branch.start, branch.end), *parts]:
            cues, rest = _printed(source_text, start, end)
            printed |= cues
            if _IF.search(rest) and not any(f.facts for f in read_formulas):
                raise _Unread
    except _Unread:
        return False
    numbers = [number for formula in read_formulas for number in formula.numbers]
    numbers += [
        law_numbers[operand]
        for formula in read_formulas
        for operand in formula.operands
        if operand in law_numbers
    ]

    def stands_for(values: Any, number: Any) -> bool:
        return any(numeric_value_is_grounded(value, (number,)) for value in values)

    return (
        bool(printed)
        # Every operation done and every one printed has a partner of its own.
        and not s._unmatched_evidence_obligations(done)
        and not s._unmatched_evidence_obligations(
            {cue: {d for d, cues in done.items() if cue in cues} for cue in printed}
        )
        # No operand is used twice.
        and all(
            len({*map(origin, f.operands)}) == len(f.operands) for f in read_formulas
        )
        and not any(
            stands_for(case_amounts.values(), number)
            and not stands_for(numbers, number)
            for number in s._formula_branch_computation_occurrences(
                branch,
                interval=s._formula_branch_interval(
                    branch, extract_numeric_occurrences=extract_numeric_occurrences
                ),
                extract_numeric_occurrences=extract_numeric_occurrences,
            )
        )
    )
