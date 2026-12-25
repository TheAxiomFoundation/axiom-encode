"""Whether a rule does the operations that its quoted words print, and no more.

The formula check asks whether a test case shows the printed operation, not what else
the formula does. The engine's record supplies values that the check can't work out,
so a record counts only for a rule that passes here. Every operation, limit and
condition of the rule, and of each rule that it reads, needs a printed sign or word of
its own in what that rule quotes, and every one that the clause prints must be done.
An operand is used once, or as often as the clause prints its name. A difference or a
quotient of two operands is refused where the clause prints the two the other way round.
Words and formulas that can't be counted here are refused. The operands aren't compared
with the printed ones in any other way: a wrong one passes, as it does without a record.
Without a record, that holds for a person only. So for a tax unit or a household more is
asked: where the clause prints a percentage of an amount, a product takes the printed
percentage of the printed amount, and no product or quotient is made of a sum, a
difference or a limit.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Mapping
from decimal import Decimal
from typing import Any, NamedTuple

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
        (?:0|zero)\b | \bbut\s+not\s+less\s+than\s+zero\b)
    | (?P<add>\+ | \bplus\b | \b(?:add(?:ing)?|(?:sum|total)\s+of){_PAIR})
    | (?P<subtract>(?<=\s)[−–-](?=\s) | \bminus\b | \bsubtract(?:ing)?\b
        | \bdifference\s+between\b)
    | (?P<multiply>[×*] | (?:%|\bper\s?cent)\s+of\b | \bmultipl(?:y|ying|ied)\b
        | \bone-half\s+of\b | \bproduct\s+of{_PAIR})
    | (?P<divide>[÷/] | \bdivid(?:e|ing|ed)\b)
    | (?P<min>\b(?:less|low|small)er\s+of\b)
    | (?P<max>\b(?:great|high|larg)er\s+of\b)
    | (?P<round>\bround(?:ed|ing)?\b)
    """,
    re.IGNORECASE | re.VERBOSE,
)
_NOT = re.compile(
    r"\b(?:not|no|nor|neither|never|unless|except|without|other\s+than)\b", re.I
)
# A sentence that prints no operation, such as "Do not include a refund.", says "not" of
# something else, unless it sets a limit.
_SENTENCE_END = re.compile(r"(?<=[.])\s+(?=[A-Z])")
_LIMIT = re.compile(
    r"\b(?:zero|negative|more|less|fewer|greater|higher|lower|larger|smaller|above|below"
    r"|exceed\w*|limit\w*|maximum|minimum)\b",
    re.I,
)
_IF = re.compile(r"\b(?:if|when|only|provided)\b", re.I)
# A printed percentage and the words of its base, up to the next amount or operation.
_SHARE = re.compile(
    r"(?:(?P<percent>\d+(?:\.\d+)?)\s*(?:%|per\s?cent)|(?P<half>\bone-half))\s+of\b"
    r"(?P<base>(?:(?!\b(?:and|or|plus|minus)\b)[^.,;:()+×÷*/@−–])*)",
    re.I,
)
_SIGNS = {ast.Add: "add", ast.Sub: "subtract", ast.Mult: "multiply", ast.Div: "divide"}
_SMALL_WORDS = frozenset("a an and are by for has have is of or the to was".split())


class _Unread(Exception):
    """Words or a formula whose operations can't be counted."""


class _Formula(NamedTuple):
    """What one formula writes, whether a case reaches it or not."""

    done: list[str]
    operands: list[str]
    numbers: list[float]
    facts: list[str]
    pairs: list[tuple[str, str, str]]
    products: list[tuple[str, ast.expr, ast.expr]]


def _read(text: str, *, judgment: bool) -> _Formula:
    from . import source_completeness as s

    formula, parts = _Formula([], [], [], [], [], []), []
    while branch := s._parse_first_formula_branch_node(text):
        # An amount under a condition, else 0: a second amount has no printed words.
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
            case ast.Constant(value) if type(value) in (int, float):
                formula.numbers.append(value)
            case ast.BinOp(left, sign, right) if type(sign) in _SIGNS:
                formula.done.append(_SIGNS[type(sign)])
                if formula.done[-1] in ("multiply", "divide"):
                    formula.products.append((formula.done[-1], left, right))
                if isinstance(left, ast.Name) and isinstance(right, ast.Name):
                    formula.pairs.append((formula.done[-1], left.id, right.id))
                parts += [(left, False), (right, False)]
            case ast.Call(ast.Name("max" | "min" as limit), [left, right], []):
                if ast.unparse(right) == "0":
                    left, right = right, left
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
    unread = (s._UNREAD_OPERATION, *s._MARKED_CLAUSE_OPERATIONS.values())
    if any(words.search(rest) for words in unread) or any(
        _NOT.search(sentence)
        and ("@" in sentence or _figures(sentence) or _LIMIT.search(sentence))
        for sentence in _SENTENCE_END.split(rest)
    ):
        raise _Unread
    found = _PRINTED.finditer(text, start, end)
    return {(str(m.lastgroup), m.start()) for m in found if m["label"] is None}, rest


def _figures(words: str) -> set[float]:
    """The numbers in the words, also as a share of 100, without those of lines."""
    figures = re.findall(r"(?<!line )(?<!lines )\b\d[\d,]*(?:\.\d+)?", words, re.I)
    values = {float(figure.replace(",", "")) for figure in figures}
    if re.search(r"\bone-half\s+of\b", words, re.I):
        values.add(0.5)
    return values | {round(value / 100, 9) for value in values}


def _says(words: str, name: str) -> bool:
    """Whether the words hold every telling word of a name, whatever its ending."""
    printed = {word[:5] for word in re.findall(r"[a-z0-9]+", words.casefold())}
    telling = {*name.casefold().split("_")} - _SMALL_WORDS
    return all(word[:5] in printed for word in telling)


def _in_print(name: str) -> str:
    """A pattern for a name as words: ``line 2`` for ``line_2``."""
    return rf"\b{r'[\s_]+'.join(map(re.escape, name.split('_')))}\b"


def _turned_round(words: str, kind: str, left: str, right: str) -> bool:
    """Whether the words print this difference or quotient the other way round."""
    forms = {
        "subtract": r"{0}\s*(?:[−–-]|minus)\s*{1}|subtract(?:ing)?\s+{1}\s+from\s+{0}",
        "divide": r"{0}\s*(?:[÷/]|divided\s+by)\s*{1}|divid(?:e|ing)\s+{0}\s+by\s+{1}",
    }
    if kind not in forms:
        return False
    a, b = _in_print(left), _in_print(right)
    this_way, other_way = (forms[kind].format(*pair) for pair in ((a, b), (b, a)))
    return not re.search(this_way, words, re.I) and bool(
        re.search(other_way, words, re.I)
    )


def _takes_the_printed_share(
    words: str, formula: _Formula, rates: Mapping[str, Any]
) -> bool:
    """Whether the products take the percentages of the amounts that the words print."""
    shares = [
        (Decimal(m["percent"]) / 100 if m["percent"] else Decimal("0.5"), m["base"])
        for m in _SHARE.finditer(words)
        if not _PRINTED.search(m["base"])
    ]

    def is_a_share(factor: ast.expr, base: ast.expr) -> bool:
        match factor:
            case ast.Constant(value):
                rate = value
            case ast.Name(name) if type(rates.get(name)) in (int, float, Decimal):
                rate = rates[name]
            case _:
                return False
        return isinstance(base, ast.Name) and any(
            Decimal(str(rate)) == share and _says(of, base.id) for share, of in shares
        )

    for kind, left, right in formula.products:
        for factor in (left, right):
            chained = isinstance(factor, ast.BinOp) and type(factor.op) in (
                ast.Mult,
                ast.Div,
            )
            if not chained and not isinstance(factor, ast.Name | ast.Constant):
                return False
        if kind == "multiply" and _SHARE.search(words):
            if not (is_a_share(left, right) or is_a_share(right, left)):
                return False
    return True


def does_only_what_is_printed(
    name: str,
    case: dict[str, Any],
    branch: Any,
    *,
    source_text: str,
    rules: Mapping[str, dict[str, Any]],
    rates: Mapping[str, Any],
) -> bool:
    """Compare a rule, and every rule that it reads, with the words that they quote.

    ``rates`` are the numbers of the law by name.
    """
    from . import source_completeness as s

    formulas: dict[str, _Formula] = {}
    # Where the source prints what each rule does.
    clauses: dict[str, set[tuple[int, int]]] = {}
    # Each operation done, with the printed ones that it can stand for.
    done: dict[tuple[str, int], set[tuple[str, int]]] = {}

    def compare(rule: dict[str, Any]) -> _Formula:
        text = s._rule_formula_text_for_case(rule, case)
        version = s._selected_rule_formula_version_index(rule, case)
        if text is None or version is None:
            raise _Unread
        formula = _read(text, judgment=rule.get("dtype") == "Judgment")
        if rule.get("rounding") is not None:
            formula.done.append("round")
        cues, words = set(), ""
        quoted = clauses.setdefault(rule["name"], set())
        for path, _citation, excerpt in s._rule_source_excerpt_atoms(rule):
            quote = r"\s+".join(map(re.escape, excerpt.split()))
            place = re.search(quote, source_text, re.IGNORECASE)
            if (
                formula.done + formula.facts + formula.numbers
                and place is not None
                and s._formula_proof_version_index(path) == version
            ):
                cues |= _printed(source_text, *place.span())[0]
                quoted.add(place.span())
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
        copy = formulas.get(operand)
        if copy is None or copy.done + copy.facts or not copy.operands:
            return operand
        return origin(copy.operands[0])

    try:
        pending = [name]
        while pending:
            rule_name = pending.pop()
            if rule_name in rules and rule_name not in formulas:
                formulas[rule_name] = formula = compare(rules[rule_name])
                pending += formula.operands + formula.facts
        printed, rest = _printed(source_text, branch.start, branch.end)
        if _IF.search(rest) and not any(f.facts for f in formulas.values()):
            raise _Unread
    except _Unread:
        return False
    clauses[name] = {(branch.start, branch.end)}

    def reads_as_printed(rule_name: str, formula: _Formula) -> bool:
        """No operand more often than the clause prints it, and no pair turned round."""
        used: dict[str, list[str]] = {}
        for operand in formula.operands:
            used.setdefault(origin(operand), []).append(operand)
        for names in used.values():
            words = "|".join(map(_in_print, {*names}))
            places = {
                match.start()
                for start, end in clauses[rule_name]
                for match in re.compile(words, re.I).finditer(source_text, start, end)
            }
            if len(names) > max(1, len(places)):
                return False
        if rules[rule_name].get("entity") != "Person" and not all(
            _takes_the_printed_share(source_text[start:end], formula, rates)
            for start, end in clauses[rule_name]
        ):
            return False
        return not any(
            _turned_round(source_text[start:end], *pair)
            for pair in formula.pairs
            for start, end in clauses[rule_name]
        )

    # Every operation done and every one printed has a partner of its own.
    shown = {cue: {d for d, cues in done.items() if cue in cues} for cue in printed}
    return (
        bool(printed)
        and not s._unmatched_evidence_obligations(done)
        and not s._unmatched_evidence_obligations(shown)
        and all(reads_as_printed(*formula) for formula in formulas.items())
    )
