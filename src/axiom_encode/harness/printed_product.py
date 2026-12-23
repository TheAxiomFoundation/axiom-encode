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

from .actual_local_relation_evidence import row_count_rules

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
# A second amount, a condition, another operation, or a verb of its own. None of
# them can stand in the words for the result or for a factor.
_MORE = re.compile(
    r"\b(?:and|or|but|if|unless|except|when|where|who|whose|that|which|not|no|never"
    r"|cannot|may|might|can|only|as|also|after|before|until|till|since|from|during"
    r"|within|outside|between|under|over|above|below|beyond|exceeding|by|with|without"
    r"|to|into|than|then|plus|minus|less|lesser|including|excluding|reduced|increased"
    r"|twice|double|triple|half|square|cube|root|sum|difference|excess"
    r"|(?:low|high|great|small|larg|few)(?:er|est) of|(?:max|min)imum of"
    r"|least|most)\b",
    re.IGNORECASE,
)
_ROUNDS = re.compile(r"\b(?:nearest|round\w*|whole|multiples?)\b", re.IGNORECASE)
# Words for the result that need not be in the name of its rule: the provision
# that gives it, and whose it is or for how long.
_UNDER = re.compile(
    rf" under (?:sub)?(?:section|part|paragraph|clause) (?:{_LABEL})(?: (?:{_LABEL}))*\b",
    re.IGNORECASE,
)
_WHOSE = re.compile(
    r" (?:for|of|in) (?:the|an?|this|that|each|any) (?:(?:tax|income) )?"
    r"(?:year|quarter|month|fortnight|week|day|period|season|child|person(?:['’]s family)?|family)\b",
    re.IGNORECASE,
)
_MUST = re.compile(r" (?:must|shall|will)$", re.IGNORECASE)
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


def _operates(text: str) -> bool:
    """Whether words name an operation, as in "income less the offset"."""
    from . import source_completeness as sc

    return bool(sc._formula_operation_kinds(text) or sc._UNREAD_OPERATION.search(text))


def _printed_product(clause: str) -> tuple[frozenset[str], _Product] | None:
    """Read the words for the result and the product, if the clause says no more."""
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
    result = _UNDER.sub("", result[_PREFACE.match(result).end() :])
    result = _MUST.sub("", _WHOSE.sub("", result))
    if (
        not signed
        or len(first) != 1
        or _ROUNDS.search(result)
        or _MORE.search(result)
        or _operates(heading + result)
    ):
        return None
    phrases, times, over = [], Counter(), Counter()
    for sign, factor in zip(("", *signed[::2]), (*first, *signed[1::2]), strict=True):
        divides = _DIVIDES.search(sign)
        factor = factor.strip()
        if number := _NUMBER.fullmatch(factor):
            value = Decimal(number[1].replace(",", ""))
            (over if divides else times)[value / 100 if number[2] else value] += 1
        elif (
            not divides
            and _PHRASE.fullmatch(factor)
            and not _MORE.search(factor)
            and not _ROUNDS.search(factor)
            and not _operates(factor)
            and (words := _words(factor))
        ):
            phrases.append(words)
        else:
            return None
    return _words(result) - {"amount"}, (phrases, times, over)


def _formula_product(formula: Any, numbers: Mapping[str, Decimal]) -> _Product | None:
    """Read a formula that only multiplies, and divides by numbers alone."""
    from . import source_completeness as sc

    try:
        # The line break ends a comment.
        pending = [(ast.parse(f"({formula}\n)", mode="eval").body, False)]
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


def _reads_rows(names: list[str], rules: Iterable[Mapping[str, Any]]) -> bool:
    """Whether a factor that is no count of rows can read one, or related rows.

    Every version and every half of an ``if`` counts, whether or not a case
    reaches it.
    """
    texts = {rule["name"]: str(rule.get("versions")) for rule in rules}
    counts = row_count_rules({"rules": list(rules)})
    # A rule that counts rows names their relation.
    rows = {rule["name"] for rule in rules if "relation" in str(rule.get("kind"))}
    pending, seen = [name for name in names if name not in counts], set()
    while pending:
        name = pending.pop()
        if name in rows:
            return True
        if name in texts and name not in seen:
            seen.add(name)
            pending += re.findall(r"\w+", texts[name])
    return False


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
        "source prints and nothing more, without `rounding`. The name of that rule has "
        "the words that the source prints for the result, and the name of each factor "
        "has all the words that the source prints for it. No other factor can read "
        "related rows, not even in a part that no case reaches. A case of the same period has "
        "a row that isn't counted. A clause that says more than one product stays "
        "refused."
    )


def is_printed_product(
    clause: str, rule: Mapping[str, Any], rules: list[Mapping[str, Any]]
) -> bool:
    """Whether a rule is, in every version, the product that the clause prints.

    A rule among ``rules`` that is always one of the printed numbers stands for
    that number. The rule and any other factor must bear the words that the clause
    prints for them, and no factor but a count itself may read related rows.
    """
    printed = _printed_product(clause)
    if printed is None or rule.get("rounding") is not None:
        return False
    result, (phrases, times, over) = printed
    if not result or not result <= _words(str(rule.get("name"))):
        return False
    numbers = _fixed_numbers(rules, times + over)
    for version in rule.get("versions") or [{}]:
        formula = _formula_product(version.get("formula"), numbers)
        if (
            formula is None
            or formula[1:] != (times, over)
            or not _each_is_named(phrases, formula[0])
            or _reads_rows(formula[0], rules)
        ):
            return False
    return True
