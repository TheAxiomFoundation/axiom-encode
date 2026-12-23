"""Compare a whole rule with the one product that a clause of the source prints.

The formula check asks which operations and which numbers the reached part of a
formula has. It doesn't see a factor used twice, a day added to a number of
days, the other half of an ``if``, or words beside the printed product. So a
formula that needs the engine's count of rows must be the printed product
itself, and the clause nothing but that product, as in "The share is calculated
using the formula: yearly amount × counted days ÷ 365." The factors of a product
can change places, so none of them can stand in the wrong one.
"""

from __future__ import annotations

import ast
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from decimal import Decimal
from itertools import permutations
from typing import Any

# A heading, right above a line that holds only the number of a subsection.
_HEADING = re.compile(r"\s*[^.:;—\n]+\n(?=\d+[A-Z]{0,2}\s*\n)")
# A sign between two factors. A comma or "and" can stand before a sign in words.
_SIGN = re.compile(
    r"((?:,? and|,)?(?: then)? ?\b(?:times|multiplied by|divided by)\b|[×*·÷/])",
    re.IGNORECASE,
)
_DIVIDES = re.compile(r"[÷/]|divided", re.IGNORECASE)
_DIVIDED_BRACKET = re.compile(r"(?:[÷/]|\bdivided\s+by)\s*\(", re.IGNORECASE)
# What stands between the words for the result and the product.
_IS = re.compile(
    r"(?: (?:(?:is|are) equal to|is|are|be|equals)\b| ?=)"
    r"(?: (?:the amount )?(?:calculated|determined|worked out)"
    r" (?:(?:using|by) (?:the|this)(?: following)? formula|as follows))?"
    r" ?[:—–]? ?",
    re.IGNORECASE,
)
# A label, such as "(1)" without its brackets, and the provisions that a clause serves.
_LABEL = r"\d+[a-z]{0,2}|[a-z]|[ivx]+|(?-i:[A-Z]{2,3})"
_PREFACE = re.compile(
    rf"(?:(?:{_LABEL})\.? )*(?:for the purposes of (?:(?:{_LABEL}|this|the|and|or|to"
    r"|(?:sub)?(?:section|part|paragraph|clause)s?|schedules?|acts?|regulations?"
    r"|rules?)[ ,]+)*)?",
    re.IGNORECASE,
)
_ONE_PHRASE = re.compile(r"[^.,:;—]+")
# A second amount, a condition, or a clause whose own verb says something else.
_MORE = re.compile(
    r"\b(?:and|or|but|if|unless|except|when|where|who|whose|that|which)\b",
    re.IGNORECASE,
)
_NUMBER = re.compile(r"[$£€]? ?(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?) ?(%?)")
_PHRASE = re.compile(r"[^\W\d_]+(?:[ '’-][^\W\d_]+)*")
# Words of a phrase that say nothing about the factor.
_SMALL_WORDS = frozenset("a an the of for in number s".split())
# The ways to match factors to phrases grow fast, and no law multiplies so many.
_MOST_FACTORS = 5

# Factors in words or names, factors in numbers, and numbers divided by.
_Product = tuple[list, Counter[Decimal], Counter[Decimal]]


def _words(text: str) -> frozenset[str]:
    """The telling words of a phrase or of a name, each in the singular."""
    words = re.split(r"[ _'’-]", text.casefold())
    return frozenset(
        "child" if word == "children" else word.removesuffix("s")
        for word in words
        if word not in _SMALL_WORDS
    )


def _printed_product(clause: str) -> _Product | None:
    """Read the product, or nothing if the clause says anything else."""
    from . import source_completeness as sc

    # A publisher's page can hold invisible marks, as between "(1)" and "(b)".
    clause = re.sub(f"[{sc._US_LOCATOR_INVISIBLES}]", "", clause)
    heading = _HEADING.match(clause)
    heading = heading[0] if heading else ""
    # Brackets change nothing in a product, unless one follows a division.
    text = " ".join(re.sub(r"[()]", " ", clause[len(heading) :]).split())
    # Without a full stop, a list can follow that takes something off the product.
    if _DIVIDED_BRACKET.search(clause) or not text.endswith("."):
        return None
    head, *signed = _SIGN.split(text[:-1].rstrip())
    result, *first = _IS.split(head)
    result = result[_PREFACE.match(result).end() :]
    if (
        not signed
        or len(first) != 1
        or not _ONE_PHRASE.fullmatch(result)
        or _MORE.search(result)
        or sc._formula_operation_kinds(heading + result)
        or sc._UNREAD_OPERATION.search(heading + result)
    ):
        return None
    phrases, times, over = [], Counter(), Counter()
    for sign, factor in zip(("", *signed[::2]), (*first, *signed[1::2]), strict=True):
        divides = _DIVIDES.search(sign)
        factor = factor.strip()
        if number := _NUMBER.fullmatch(factor):
            value = Decimal(number[1].replace(",", ""))
            (over if divides else times)[value / 100 if number[2] else value] += 1
        elif not divides and _PHRASE.fullmatch(factor) and (words := _words(factor)):
            phrases.append(words)
        else:
            return None
    return phrases, times, over


def _formula_product(formula: Any, numbers: Mapping[str, Decimal]) -> _Product | None:
    """Read a formula that only multiplies, and divides by numbers alone."""
    from . import source_completeness as sc

    try:
        pending = [(ast.parse(f"({formula})", mode="eval").body, False)]
    except (SyntaxError, ValueError):
        return None
    names, times, over = [], Counter(), Counter()
    while pending:
        node, divides = pending.pop()
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.Div)):
            pending.append((node.left, divides))
            pending.append((node.right, divides != isinstance(node.op, ast.Div)))
            continue
        name = node.id if isinstance(node, ast.Name) else None
        number = numbers.get(name) if name else getattr(node, "value", None)
        number = sc._rulespec_runtime_decimal(number)
        if number is not None:
            (over if divides else times)[number] += 1
        elif name and not divides:
            names.append(name)
        else:
            return None
    return names, times, over


def _fixed_numbers(
    rules: Iterable[Mapping[str, Any]], printed: Counter[Decimal]
) -> dict[str, Decimal]:
    """The rules that are one and the same printed number in all their versions."""
    from . import source_completeness as sc

    fixed = {}
    for rule in rules:
        try:
            numbers = {
                sc._rulespec_runtime_decimal(ast.literal_eval(str(version["formula"])))
                for version in rule.get("versions") or ()
            }
        except (SyntaxError, ValueError, KeyError):
            continue
        if len(numbers) == 1 and numbers <= printed.keys():
            (fixed[rule["name"]],) = numbers
    return fixed


def _each_is_named(phrases: list[frozenset[str]], names: list[str]) -> bool:
    """Whether every phrase has its own factor, with all its words in the name."""
    return len({*names}) == len(names) == len(phrases) <= _MOST_FACTORS and any(
        all(map(frozenset.issubset, phrases, order))
        for order in permutations(map(_words, names))
    )


def row_count_advice(
    names: Iterable[str], rules: Mapping[str, Mapping[str, Any]]
) -> str:
    """Tell what an unshown formula clause needs if its rules count related rows."""
    from . import source_completeness as sc

    texts = {name: sc._rule_formula_text(rule) for name, rule in rules.items()}
    counts = {name for name in texts if re.search(r"\bcount_where\b", texts[name])}
    read = {word for name in names for word in (name, *re.findall(r"\w+", texts[name]))}
    if not counts & read:
        return ""
    found = ", ".join(f"`{name}`" for name in sorted(counts & read))
    return (
        f" The rules for this clause count related rows ({found}). Only an engine at a "
        "named commit can show such a number, in a file without imports and in one "
        "shape. The number is a rule of its own, exactly `count_where(<relation>, "
        "<rule>)`. The rule for the amount is, in every version, the product that the "
        "source prints and nothing more, without `rounding`. The name of each factor "
        "has all the words that the source prints for it. A case of the same period has "
        "a row that isn't counted. A clause that says more than one product stays "
        "refused."
    )


def is_printed_product(
    clause: str, rule: Mapping[str, Any], rules: Iterable[Mapping[str, Any]]
) -> bool:
    """Whether a rule is, in every version, the product that the clause prints.

    A rule among ``rules`` that is always one of the printed numbers stands for
    that number. Any other factor must bear the words that the clause prints.
    """
    printed = _printed_product(clause)
    if printed is None or rule.get("rounding") is not None:
        return False
    phrases, times, over = printed
    numbers = _fixed_numbers(rules, times + over)
    for version in rule.get("versions") or [{}]:
        formula = _formula_product(version.get("formula"), numbers)
        if (
            formula is None
            or formula[1:] != (times, over)
            or not _each_is_named(phrases, formula[0])
        ):
            return False
    return True
