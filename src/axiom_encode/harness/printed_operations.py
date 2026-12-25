"""Whether a rule surely does something else than the words print that it quotes.

The formula check asks whether a test case shows the printed operation, not what else
the formula does. The engine's record supplies values that the check can't work out, so
a record doesn't count for a rule that surely does something else. These forms are
checked, for the rule and for each rule that it reads:

- an operation, a limit or a rounding that the lines don't print from which it quotes,
- a number, or a condition by its name, that the source doesn't print,
- a condition turned round by a "not" that isn't printed,
- an operand used more often than the lines print its name,
- a difference or a quotient of two operands that the lines print the other way round,
- a limit such as "not more than 1,000" in the lines, where the formula has none.

For the rule itself, an operation or a condition that the clause prints and the formula
leaves out is checked too. For a rule that it reads, the check of that rule's own line
asks for it.

Everything else passes as it does without this comparison: words with an operation that
isn't counted here, a list of amounts, formulas of another shape, and an operand in a
wrong place in any other way.

That holds for a person, whose record counts without this comparison. For a rule about a
tax unit, a household or another entity, a record counts only where all of it can be
compared and the formula does what is printed, and no more. There, where the clause
prints a percentage of an amount, a product takes the printed percentage of the printed
amount, and no product or quotient is made of a sum, a difference or a limit.
"""

from __future__ import annotations

import ast
import itertools
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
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
    | (?P<divide>÷ | (?<!\band)/(?!or\b) | \bdivid(?:e|ing|ed)\b)
    | (?P<min>\b(?:less|low|small)er\s+of\b)
    | (?P<max>\b(?:great|high|larg)er\s+of\b)
    | (?P<round>\bround(?:ed|ing)?\b)
    """,
    re.IGNORECASE | re.VERBOSE,
)
_TERMS, _FACTORS = frozenset({"add", "subtract"}), frozenset({"multiply", "divide"})
_LIMITS = frozenset({"min", "max", "floor"})
_SENTENCE_END = re.compile(r"(?<=[.])\s+(?=[A-Z])")
# A quotation can hold a part of a line, and the next one can limit the result.
_LINE_END = re.compile(r"(?<=[.;])\s+|\n|(?=\bLine\s+\d+\w*:)", re.I)
_NOT = re.compile(
    r"\b(?:not|no|nor|neither|never|unless|except|without|other\s+than)\b", re.I
)
# Words for what a condition with a "not" says.
_DENIAL = re.compile(
    rf"{_NOT.pattern}|\b(?:0|zero|nil|nothing|other|outside|exempt)\b", re.I
)
# With a "not", these set a limit: "Do not enter more than 1,000."
_CAP = re.compile(
    r"\b(?:more|less|fewer|greater|higher|lower|larger|smaller)\b"
    r"(?=\s+than\b(?!\s+one\b)|\s*(?:[.,;:)]|\Z))"
    r"|\b(?:over|above|below|past|beyond|exceed\w*|limit\w*|maximum|minimum)\b"
    r"|\benter\s+a\s+negative\b",
    re.I,
)
_ZERO_IF = re.compile(r"\bif\b[^.;]*\benter\s+[\"“]?(?:0|zero|nil)\b", re.I)
# Other words that may print a limit or a rounding.
_LIMIT_OR_ROUND = re.compile(
    r"\b(?:round\w*|0|zero|nil|negative|positive|more|less|fewer|great\w*|high\w*|low\w*|larg\w*"
    r"|small\w*|above|below|over|under|past|beyond|exce\w*|limit\w*|max\w*|min\w*|least"
    r"|most|cap\w*|ceiling|floor|up\s+to|whichever|either)\b",
    re.I,
)
# Words that may print an operation which neither this file nor the formula check counts.
_UNCOUNTED = re.compile(
    r"%|\b(?:per\s?cent\w*|times|twice|thrice|double|triple|half|halves|quarter|squared?"
    r"|rates?|shares?|portion|fraction|together|combined|again|sums?|(?:the|in)\s+total"
    r"|average|mean|nearest|whole\s+dollars?|annual\w*|yearly|monthly|weekly|daily)\b",
    re.I,
)
_NUMBER_WORD = re.compile(
    r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|\w+teen"
    r"|(?:twen|thir|for|fif|six|seven|eigh|nine)ty|hundred|thousand|million|dozen"
    r"|(?:four|fif|six|seven|eigh|nin|ten|eleven|twelf)th|third)\b",
    re.I,
)
_IF = re.compile(
    r"(?<!\beven )(?<!\bas )(?<!\bsee )\bif\b"
    r"(?!\s+(?:any|applicable|necessary|needed|required)\b)|\bprovided\s+that\b",
    re.I,
)
_ONLY_IF = re.compile(r"\bonly\s+(?:if|when|for|in\s+the\s+case\s+of)\b", re.I)
# These may print a condition too.
_ANY_IF = re.compile(r"\b(?:if|when|only|provided)\b", re.I)
# An "and" that a printed operation doesn't need can join further amounts: "plus wages
# and tips".
_AND = re.compile(r"\band\b", re.I)
_OF_TWO = re.compile(r"add|sum|total|product|difference|\w+er\s+of", re.I)
# These may name an operand once more.
_AGAIN = re.compile(
    r"\b(?:it|its|that|this|those|these|same|such|result|balance|remainder)\b", re.I
)
# A printed percentage and the words of its base, up to the next amount or operation.
_SHARE = re.compile(
    r"(?:(?P<percent>\d+(?:\.\d+)?)\s*(?:%|per\s?cent)|(?P<half>\bone-half))\s+of\b"
    r"(?P<base>(?:(?!\b(?:and|or|plus|minus)\b)[^.,;:()+×÷*/@−–])*)",
    re.I,
)
_SIGNS = {ast.Add: "add", ast.Sub: "subtract", ast.Mult: "multiply", ast.Div: "divide"}
_SMALL_WORDS = frozenset(
    "a an and are as at be by for from had has have in is it its of on or that the their "
    "this to was were with family household individual person taxpayer".split()
)


@dataclass
class _Formula:
    """What a formula writes, whether a case reaches it or not.

    Where it chooses between amounts, each count is that of the amount with the most.
    """

    done: Counter[str] = field(default_factory=Counter)
    operands: Counter[str] = field(default_factory=Counter)
    pairs: Counter[tuple[str, str, str]] = field(default_factory=Counter)
    products: list[tuple[str, ast.expr, ast.expr]] = field(default_factory=list)
    numbers: set[float] = field(default_factory=set)
    facts: set[str] = field(default_factory=set)
    denied: set[str] = field(default_factory=set)
    chooses: bool = False
    # Whether nothing in it was passed over.
    whole: bool = True

    def join(self, other: _Formula) -> None:
        self.done |= other.done
        self.operands |= other.operands
        self.pairs |= other.pairs
        self.products += other.products
        self.numbers |= other.numbers
        self.facts |= other.facts
        self.denied |= other.denied
        self.chooses |= other.chooses
        self.whole &= other.whole


def _read(text: str, *, judgment: bool) -> _Formula:
    from . import source_completeness as s

    branch = s._parse_first_formula_branch_node(text)
    if branch is None:
        return _read_expression(s._parse_formula_expression(text), judgment)
    if len(re.findall(r"\b(?:if|elif|match)\b", text)) > 8:
        return _Formula(chooses=True, whole=False)
    around = text[: branch.start], text[branch.end :]
    alone = not "".join(around).strip()
    formula = _Formula(chooses=True)
    # An amount under a condition, else 0. Another amount can have words elsewhere.
    others = [choice.strip() for choice in branch.choices[1:]]
    formula.whole = alone and branch.kind == "if" and others == ["0"]
    for choice in branch.choices[: 1 if formula.whole else None]:
        inner = choice if alone else f"({choice})".join(around)
        formula.join(_read(inner, judgment=judgment))
    for selector in branch.selectors:
        formula.join(_read_expression(s._parse_formula_expression(selector), True))
    return formula


def _read_expression(expression: ast.expr | None, condition: bool) -> _Formula:
    formula, parts = _Formula(), [(expression, condition)]
    while parts:
        node, condition = parts.pop()
        match node:
            case ast.Name(name) if condition:
                formula.facts.add(name)
            case ast.Name(name):
                formula.operands[name] += 1
            case ast.BoolOp(sign, facts) if condition:
                parts += [(fact, True) for fact in facts]
                formula.whole &= isinstance(sign, ast.And)
            case ast.UnaryOp(ast.Not(), ast.Name(name)) if condition:
                formula.denied.add(name)
                formula.whole = False
            case ast.Constant(value) if type(value) in (int, float):
                formula.numbers.add(value)
            case ast.BinOp(left, sign, right) if type(sign) in _SIGNS:
                formula.done[_SIGNS[type(sign)]] += 1
                if _SIGNS[type(sign)] in _FACTORS:
                    formula.products.append((_SIGNS[type(sign)], left, right))
                if _SIGNS[type(sign)] in _ORDERS and {type(left), type(right)} == {
                    ast.Name
                }:
                    formula.pairs[_SIGNS[type(sign)], left.id, right.id] += 1
                parts += [(left, False), (right, False)]
            case ast.Call(ast.Name("max" | "min" as limit), [left, right], []):
                if ast.unparse(right) == "0":
                    left, right = right, left
                floor = limit == "max" and ast.unparse(left) == "0"
                formula.done["floor" if floor else limit] += 1
                parts += [(right, False)] if floor else [(left, False), (right, False)]
            case _:
                formula.whole = False
    return formula


@dataclass
class _Words:
    """What some parts of the source print."""

    text: str = ""
    # The words without the counted operations.
    rest: str = ""
    # Each operation and its place. A sentence that says "not" needn't mean its own.
    asked: set[tuple[str, int]] = field(default_factory=set)
    other: set[tuple[str, int]] = field(default_factory=set)
    capped: bool = False
    quoted: bool = True
    conditional: bool = False
    listed: bool = False

    @property
    def counted(self) -> bool:
        from . import source_completeness as s

        unread = (
            _UNCOUNTED,
            s._UNREAD_OPERATION,
            *s._MARKED_CLAUSE_OPERATIONS.values(),
        )
        return not (
            any(words.search(self.rest) for words in unread)
            or s._formula_operation_kinds(self.rest)
        )


def _printed(source_text: str, spans: Iterable[tuple[int, int]]) -> _Words:
    words = _Words()
    for start, end in spans:
        ends = [m.end() for m in _SENTENCE_END.finditer(source_text, start, end)]
        for here, there in itertools.pairwise((start, *ends, end)):
            sentence = source_text[here:there]
            found = {
                (str(m.lastgroup), here + m.start())
                for m in _PRINTED.finditer(sentence)
                if m["label"] is None
            }
            rest = _PRINTED.sub("@", sentence)
            words.text += sentence + "\n"
            words.rest += rest + "\n"
            of_two = sum(bool(_OF_TWO.match(m[0])) for m in _PRINTED.finditer(sentence))
            words.listed |= len(_AND.findall(rest)) > of_two
            denied = _NOT.search(rest)
            words.capped |= bool(denied and _CAP.search(rest) or _ZERO_IF.search(rest))
            words.conditional |= bool(
                (found and _IF.search(rest)) or _ONLY_IF.search(rest)
            )
            (words.other if denied else words.asked).update(found)
    return words


def _figures(words: str) -> set[float]:
    """The numbers in the words, also as a share of 100, without those of lines."""
    figures = re.findall(r"(?<!line )(?<!lines )\b\d[\d,]*(?:\.\d+)?", words, re.I)
    values = {float(figure.replace(",", "")) for figure in figures}
    if re.search(r"\bone-half\s+of\b", words, re.I):
        values.add(0.5)
    return values | {round(value / 100, 9) for value in values}


def _says(words: str, name: str) -> bool:
    """Whether the words hold every telling word of a name, give or take a plural s."""
    printed = {
        word.removesuffix("s") for word in re.findall(r"[a-z0-9]+", words.casefold())
    }
    telling = {*name.casefold().split("_")} - _SMALL_WORDS
    return all(word.removesuffix("s") in printed for word in telling)


def _in_print(name: str) -> str:
    """A pattern for a name as words: ``line 2`` for ``line_2``."""
    return rf"\b{r'[\s_]+'.join(map(re.escape, name.split('_')))}\b"


def _alike(kind: str, other: str) -> bool:
    """Whether one operation can stand for the other: a + b - c is a - (c - b)."""
    return kind == other or any(
        {kind, other} <= kinds for kinds in (_TERMS, _FACTORS, {"max", "floor"})
    )


def _places(pattern: str, text: str, spans: Iterable[tuple[int, int]]) -> set[int]:
    find = re.compile(rf"(?={pattern})", re.I).finditer
    return {match.start() for span in spans for match in find(text, *span)}


# Two operands and what may stand around them: "line 2 minus (the local_amount)".
_ORDERS = {
    "subtract": r"{0}\s*(?:[−–-]|minus)\s*{1}|subtract(?:ing)?\s+{1}\s+from\s+{0}",
    "divide": r"{0}\s*(?:[÷/]|divided\s+by)\s*{1}|divid(?:e|ing)\s+{0}\s+by\s+{1}",
}


def _ordered(kind: str, left: str, right: str) -> str:
    """A pattern for the difference or quotient of two operands in this order."""
    around = (
        rf"(?:\(\s*|(?:the|an?|your)\s+)*{_in_print(name)}(?:\s*\))*"
        for name in (left, right)
    )
    return rf"(?:{_ORDERS[kind].format(*around)})"


class _Rule(NamedTuple):
    """A rule of the comparison: its formula, and the lines that it quotes from."""

    formula: _Formula
    spans: set[tuple[int, int]]
    said: _Words
    # The line after each quotation can limit or round the result.
    after: str


def _compared(
    rule: dict[str, Any],
    case: dict[str, Any],
    source_text: str,
    clause: set[tuple[int, int]],
) -> _Rule:
    """The formula of the case's version, and the lines that this version quotes from."""
    from . import source_completeness as s

    text = s._rule_formula_text_for_case(rule, case)
    version = s._selected_rule_formula_version_index(rule, case)
    formula = _Formula(whole=False)
    if text is not None and version is not None:
        formula = _read(text, judgment=rule.get("dtype") == "Judgment")
    if rule.get("rounding") is not None:
        formula.done["round"] += 1
    breaks = [m.span() for m in _LINE_END.finditer(source_text)]
    spans, after = set(clause), ""
    for path, _citation, excerpt in s._rule_source_excerpt_atoms(rule):
        quote = r"\s+".join(map(re.escape, excerpt.split()))
        place = re.search(quote, source_text, re.IGNORECASE)
        if place and s._formula_proof_version_index(path) == version:
            start = max((e for _, e in breaks if e <= place.start()), default=0)
            ends = [b for b, _ in breaks if b >= place.end()] + [len(source_text)] * 2
            spans.add((start, ends[0]))
            after += source_text[ends[0] : ends[1]]
    if spans:
        return _Rule(formula, spans, _printed(source_text, spans), after)
    # A rule without a quotation can do whatever the source prints.
    said = _printed(source_text, page := {(0, len(source_text))})
    said.capped = said.quoted = False
    return _Rule(formula, page, said, after)


def _has_no_words(rule: _Rule, rules: Mapping[str, Any], source_text: str) -> bool:
    """Whether a number or a condition of a rule surely isn't printed."""
    formula, text = rule.formula, rule.said.text
    unprinted = formula.numbers - _figures(source_text) - {0}
    if formula.done["multiply"] + formula.done["divide"]:
        # The 1 of `line_2 * (1 + rate)` has no words.
        unprinted -= {1}
    if unprinted and rule.said.counted and not _NUMBER_WORD.search(text):
        return True
    return any(
        name not in rules and not _says(source_text, name) for name in formula.facts
    ) or any(
        name not in rules and _says(text, name) and not _DENIAL.search(text)
        for name in formula.denied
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


def _origin(found: Mapping[str, _Rule], operand: str) -> str:
    """What an operand holds, past the rules that only pass it on."""
    copy = found[operand].formula if operand in found else _Formula(whole=False)
    if not copy.whole or copy.done or copy.facts or len(copy.operands) != 1:
        return operand
    return _origin(found, *copy.operands)


def _does_what_is_printed(
    name: str,
    found: Mapping[str, _Rule],
    clause: set[tuple[int, int]],
    source_text: str,
    rates: Mapping[str, Any],
) -> bool:
    """Whether every word and formula can be compared, and each does what is printed."""
    from . import source_completeness as s

    done: dict[tuple[str, str, int], set[tuple[str, int]]] = {}
    for rule_name, (formula, spans, said, _after) in found.items():
        if formula == _Formula(operands=formula.operands) and rule_name != name:
            # It only passes on what another line says.
            continue
        spans = clause if rule_name == name else spans
        used = Counter(
            _origin(found, operand) for operand in formula.operands.elements()
        )
        if (
            not (formula.whole and said.counted and said.quoted)
            or said.capped
            or said.other
            or said.listed
            or _LIMIT_OR_ROUND.search(said.rest)
            or formula.numbers - _figures(said.text)
            or not all(
                fact in found or _says(said.text, fact) for fact in formula.facts
            )
            or not all(
                _takes_the_printed_share(source_text[start:end], formula, rates)
                for start, end in spans
            )
        ):
            return False
        for held, count in used.items():
            names = {o for o in formula.operands if _origin(found, o) == held}
            named = "|".join(map(_in_print, sorted(names)))
            if count > max(1, len(_places(named, source_text, spans))):
                return False
        for number, kind in enumerate(formula.done.elements()):
            done[rule_name, kind, number] = {
                cue for cue in said.asked if cue[0] == kind
            }
    said = _printed(source_text, clause)
    if _ANY_IF.search(said.rest) and not any(
        rule.formula.facts for rule in found.values()
    ):
        return False
    shown = {cue: {d for d, cues in done.items() if cue in cues} for cue in said.asked}
    # An operation too many is found for every entity, by the caller.
    return bool(shown) and not s._unmatched_evidence_obligations(shown)


def contradicts_the_print(
    name: str,
    case: dict[str, Any],
    branch: Any,
    *,
    source_text: str,
    rules: Mapping[str, dict[str, Any]],
    rates: Mapping[str, Any],
) -> bool:
    """Whether a rule, or one that it reads, surely does something else than it quotes.

    For another entity than a person, also whether that can't be told. ``rates`` are the
    numbers of the law by name.
    """
    from . import source_completeness as s

    clause = {(branch.start, branch.end)}
    found: dict[str, _Rule] = {}
    pending = [name]
    while pending:
        rule_name = pending.pop()
        if rule_name in rules and rule_name not in found:
            found[rule_name] = _compared(
                rules[rule_name],
                case,
                source_text,
                clause if rule_name == name else set(),
            )
            read = found[rule_name].formula
            pending += {*read.operands, *read.facts, *read.denied}

    if rules[name].get("entity") != "Person" and not _does_what_is_printed(
        name, found, clause, source_text, rates
    ):
        return True
    # Each operation done, and each pair of operands, with its partners in print.
    done: dict[tuple[str, str, int], set[tuple[str, int]]] = {}
    pairs: dict[tuple[str, tuple[str, str, str], int], set[int]] = {}
    unsure = set()
    for rule_name, rule in found.items():
        formula, said = rule.formula, rule.said
        if _has_no_words(rule, rules, source_text):
            return True
        limits = formula.done.keys() & _LIMITS
        if said.capped and formula.whole and not formula.chooses and not limits:
            return True
        for number, kind in enumerate(formula.done.elements()):
            item = rule_name, kind, number
            done[item] = {
                cue for cue in said.asked | said.other if _alike(cue[0], kind)
            }
            other_words = said.listed
            if kind not in _TERMS | _FACTORS:
                other_words = _LIMIT_OR_ROUND.search(said.rest + rule.after)
            if other_words or not said.counted:
                unsure.add(item)
        used: dict[str, list[str]] = {}
        for operand in formula.operands.elements():
            used.setdefault(_origin(found, operand), []).append(operand)
        for names in used.values():
            named = "|".join(map(_in_print, sorted({*names})))
            places = len(_places(named, source_text, rule.spans))
            if (
                len(names) > places > 0
                and said.counted
                and not _AGAIN.search(said.text)
            ):
                return True
        for number, (kind, left, right) in enumerate(formula.pairs.elements()):
            this_way, other_way = (
                _places(_ordered(kind, *order), source_text, rule.spans)
                for order in ((left, right), (right, left))
            )
            if this_way or other_way:
                pairs[rule_name, (kind, left, right), number] = this_way

    # Every operation done and every pair has a partner of its own.
    missing = s._unmatched_evidence_obligations
    if missing(pairs) or missing({d: done[d] for d in done.keys() - unsure}):
        return True
    formula, said = found[name].formula, _printed(source_text, clause)
    kinds = {kind for _rule, kind, _number in done}
    if (
        said.conditional
        and not kinds & _LIMITS
        and not any(
            rule.formula.chooses or rule.formula.facts for rule in found.values()
        )
    ):
        return True
    # A printed operation is surely left out only where the formula names all it uses.
    if not said.counted or not all(rule.formula.whole for rule in found.values()):
        return False
    if not all(
        re.search(_in_print(used), said.text, re.I) for used in formula.operands
    ):
        return False
    # One factor can stand for two: (a + b) * 0.05 is 5% of a plus 5% of b.
    asked = {cue for cue in said.asked if not (kinds & _FACTORS and cue[0] in _FACTORS)}
    return bool(
        missing({cue: {d for d, cues in done.items() if cue in cues} for cue in asked})
    )
