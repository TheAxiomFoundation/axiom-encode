"""A share that a sentence states in words: "5 percent of", "the same ratio as A bears to B".

The formula check asks a formula for the numbers and the operations that a clause names.
In these words it reads no operation, so `income + credit_rate` met "5 percent of the
income". ``why_no_share`` names what can't be the share. It runs nothing, and it says
nothing wherever it can't be sure.
"""

from __future__ import annotations

import ast
import functools
import re
import textwrap
from collections.abc import Callable, Collection, Iterable, Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .source_completeness import NumericOccurrenceExtractor, SourceStructureBranch

# Two closed forms that say what an amount is. "In the same proportion as" can also be a
# fact, a duty or a choice, so it isn't one of them.
_SAME_SHARE = re.compile(
    r"\b(?:(?:treated|regarded|considered)\s+as\s+consisting"
    r"|(?:treated|considered|deemed)\s+to\s+consist)\s+of\s+the\s+same\s+"
    r"(?:proportion|ratio)\b(?P<first>(?:[^.]|\.\S){0,900}?)\bbears?\s+to\b"
    r"|\b(?:is|are|be|equals?)\s+(?:(?:an\s+amount\s+)?equal\s+to\s+)?(?:an|the|that)\s+"
    r"(?:amount|part|portion|share)\s+(?:which|that)\s+bears\s+the\s+same\s+"
    r"(?:proportion|ratio)\s+to\b(?P<second>(?:[^.]|\.\S){0,900}?)\bbears?\s+to\b",
    re.IGNORECASE,
)
# With one of these words before it, the form can be part of a condition or a fact.
_ASIDE = re.compile(
    r"\b(?:if|unless|whether|when(?:ever)?|where(?:ver)?|while|until|once|long|extent"
    r"|event|conditions?|in\s+case|provided|insofar|should|which|that|who(?:se|m)?|not?"
    r"|nor|neither|never|nothing|before|after|prior|must|requir\w*|qualif\w*)\b",
    re.IGNORECASE,
)
# A sentence ends after a word in small letters, and a label may follow: "the trust. (b)
# The amount". A list's "2. The payment", "26 U.S.C. Section 21", "Treas. Reg.", "par. (2)
# applies" and "par. B" end none.
_SENTENCE_END = re.compile(
    r"\b[a-z][a-z-]{2,}\.[\"”’)]*\s+(?=(?:\(\w{1,4}\)\s+)*[\"“]?[A-Z][a-z])"
)
_LABEL = re.compile(r"\((\w{1,4})\)\s")
_LEAD = 10_000
# A fact with such a name may be the share itself: `partner_share_of_partnership_tax`.
_NAMES_A_SHARE = re.compile(
    r"(?:\A|_)(?:(?:pro)?portion|alloca|apportion|attribut|prorat|(?:shares?|rata)(?:_|\Z))"
)
_LIMITS = frozenset(("min", "max", "ceil", "floor", "round"))
# A product, a quotient, a table, an attribute or a function that is no limit.
_MAY_DO_MORE = re.compile(
    r"[*/%\[]|\.(?=[^\W\d])"
    r"|\b(?!(?:if|elif|else|and|or|not|in|match|min|max|ceil|floor|round)\b)\w+\s*\("
)


def _in_a_condition(text: str) -> bool:
    """Whether the sentence that a text ends in can be part of a condition or a fact.

    The words that open its list count too: "A fund for which: (1) The fee is due. (2)
    The tax" is one condition.
    """
    for _ in range(20):
        sentence = _SENTENCE_END.split(text[-_LEAD:])[-1]
        if len(sentence) >= _LEAD or _ASIDE.search(sentence):
            return True
        text, label = text[: len(text) - len(sentence)], _LABEL.match(sentence)
        if not label or not text.strip():
            return False
        first = "i" if label[1][0] in "ivxIVX" else "1" if label[1].isdigit() else "a"
        first = first.upper() if label[1].isupper() else first
        # Its list opens with "(a) The fee", and not with the "(a)" of "paragraph (a) is".
        opens = [*re.finditer(rf"\({first}\)\s+(?:\(\w+\)\s+)*[\"“]?[A-Z]", text)]
        if not opens:
            return True
        text = text[: opens[-1].start()]
    return True


def _states_a_proportion(clause: str, before: str) -> bool:
    """Whether a clause surely says that an amount is as large a part as A is of B."""
    return any(
        re.search(r"\bas\b", words["first"] or words["second"] or "")
        and not _in_a_condition(before + clause[: words.start()])
        for words in _SAME_SHARE.finditer(clause)
    )


@functools.lru_cache(maxsize=4096)
def _results(formula: str) -> tuple[frozenset[str | float] | None, ...]:
    """What each result of a formula adds, takes off, limits or passes on.

    ``None`` for a result that may do more, such as multiply. What a condition or a
    comparison reads is no part of a result.
    """
    from . import source_completeness as s

    def parts(node: ast.AST | None) -> set[str | float] | None:
        match node:
            case ast.Name():
                return {node.id}
            case ast.Constant(value=int() | float()):
                return {round(float(node.value), 6)}
            case ast.Compare() | ast.BoolOp() | ast.UnaryOp(op=ast.Not()):
                return set()
            case ast.UnaryOp():
                return parts(node.operand)
            case ast.BinOp(op=ast.Add() | ast.Sub()):
                found = [parts(node.left), parts(node.right)]
            case ast.Call(func=ast.Name(id=name), keywords=[]) if name in _LIMITS:
                found = [parts(value) for value in node.args]
            case _:
                return None
        return None if None in found else set().union(*found)

    def results(text: str) -> list[set[str | float] | None]:
        text = textwrap.dedent(text).strip()
        branch = s._first_formula_branch_node(text)
        if branch and s._formula_branch_spans_expression(text, branch):
            return [result for choice in branch.choices for result in results(choice)]
        inside: list[set[str | float] | None] = []
        while branch:
            inside += [
                result for choice in branch.choices for result in results(choice)
            ]
            text = f"{text[: branch.start]}0{text[branch.end :]}"
            branch = s._first_formula_branch_node(text)
        found = [parts(s._parse_formula_expression(text)), *inside]
        return [None if None in found else set().union(*found)]

    try:
        return tuple(None if x is None else frozenset(x) for x in results(formula))
    except (OverflowError, RecursionError):
        return (None,)


def _reached(start: Iterable[str], step: Callable[[str], Collection[str]]) -> set[str]:
    waiting, seen = [*start], set()
    while waiting:
        if (name := waiting.pop()) not in seen:
            seen.add(name)
            waiting += step(name)
    return seen


def why_no_share(
    clause: SourceStructureBranch,
    source: str,
    *,
    numbers: NumericOccurrenceExtractor,
    imports_nothing: bool,
    rules: Mapping[str, Mapping[str, Any]],
    declared: Mapping[str, Mapping[str, Any]],
) -> str:
    """Why no rule works out the share that a clause states in words, or ``""``.

    ``declared`` has the rules, parameters and inputs of the module.
    """
    from . import source_completeness as s

    def printed(text: str, *, percent: bool) -> set[float]:
        found = [
            number for number in numbers(text) if number.has_rate_context == percent
        ]
        return {round(number.value, 6) for number in found}

    percentages = printed(clause.text, percent=True) - {0}
    if percentages:
        # The rate of "a rate of $0.05" is an amount, and it equals 5 percent.
        percentages -= printed(source, percent=False)
    proportion = _states_a_proportion(clause.text, source[: clause.start])
    if not percentages and not proportion:
        return ""
    formulas = {
        name: [
            str(version.get("formula", version.get("value")))
            for version in s._rule_version_mappings(about)
        ]
        for name, about in declared.items()
    }
    given = {
        name: [result for text in texts for result in _results(text)]
        for name, texts in formulas.items()
    }

    def dtype(name: str | float) -> str:
        return str(declared[name].get("dtype")).lower() if name in declared else ""

    reads = {
        name: set().union(*map(s._formula_read_names, formulas[name])) for name in rules
    }

    def readers(*names: str) -> list[str]:
        return [other for other in rules if reads[other].intersection(names)]

    def rates_with(part: str | float) -> list[str]:
        return [
            name
            for name in declared
            if dtype(name) == "rate" and any(part in (x or ()) for x in given[name])
        ]

    def may_do_more(names: Iterable[str]) -> bool:
        return any(
            map(_MAY_DO_MORE.search, (x for name in names for x in formulas[name]))
        )

    rates = _reached((n for p in percentages for n in rates_with(p)), rates_with)

    @functools.cache
    def multiply(some: frozenset[str]) -> set[str]:
        """The rules that may multiply one of these rates, or what a rule makes of it."""
        return {
            name for name in _reached(readers(*some), readers) if may_do_more((name,))
        }

    for name in sorted(rules):
        if dtype(name) in ("judgment", "boolean", "bool"):
            continue
        for parts in filter(None, given[name]):
            if parts & rates and (
                any(dtype(part) == "money" for part in parts)
                or (dtype(name) == "money" and not multiply(parts & rates) - {name})
            ):
                return (
                    f" The sentence states a percentage, but `{name}` uses the rate "
                    "itself as an amount: it adds the rate, takes it off, limits an "
                    "amount by it or gives it out. Multiply an amount by the rate."
                )

    # Only a module of facts and rules surely has the share nowhere. An import or a
    # constant can be the share, also where a rule compares an amount with it, and so can
    # a fact that is named so. Without imports, a name that the module doesn't declare is
    # a fact that the cases give.
    used = set().union(
        *reads.values(), *(x or () for name in rules for x in given[name])
    )
    others = {part for part in used - declared.keys() if part not in (0, 1)}
    if imports_nothing:
        others = {part for part in others if not isinstance(part, str)}
    if (
        not proportion
        or others
        or any(_NAMES_A_SHARE.search(str(part)) for part in used - rules.keys())
        or any(
            declared[part].get("kind") == "parameter" for part in used & declared.keys()
        )
        or may_do_more(rules)
        or any(dtype(name) in ("rate", "decimal", "number", "float") for name in rules)
        or any(not given[name] or None in given[name] for name in rules)
    ):
        return ""
    return (
        " The sentence states a share of an amount, as large as the part that one amount "
        "is of another, but no rule of this module multiplies or divides. Write a rule "
        "that works the share out."
    )
