"""Compare a whole rule with the one product that a clause of the source prints.

The formula check asks which operations and which numbers the reached part of a
formula has. It doesn't see a factor used twice, the other half of an ``if``, or
words beside the printed product. So a formula that needs the engine's count of
rows must be the printed product itself, factor for factor, and the clause
nothing but that product, as in "The share is calculated using the formula:
yearly amount × counted days ÷ 365." Formulas are read as tokens of the RuleSpec
language, so white space and comments change nothing.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Mapping
from itertools import permutations
from typing import Any

from .actual_local_relation_evidence import formula_tokens, row_count_rules

# A heading, right above a line that holds only the number of a subsection.
_HEADING = re.compile(r"\s*[^.:;—\n]+\n(?=\d+[A-Z]{0,2}\s*\n)")
# A raised dot can also be a decimal point, as in "365·25".
_SIGN = re.compile(r"([×*÷/])")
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
    r"(?:(?:\d+[a-z]{0,2}|[a-z]|[ivx]+)\.? )*"
    rf"(?:for the purposes of (?:(?:{_LABEL}|this|the|and|or|to"
    r"|(?:sub)?(?:section|part|paragraph|clause)s?|schedules?|acts?|regulations?"
    r"|rules?)[ ,]+)*)?",
    re.IGNORECASE,
)
# A second amount, a condition, another operation, a rounding, or a verb of its
# own. None of them can stand in the words for the result or for a factor.
_MORE = re.compile(
    r"\b(?:and|or|but|if|unless|except|when|where|who|whose|that|which|not|no|never"
    r"|cannot|may|might|can|only|as|also|after|before|until|till|since|from|during"
    r"|within|outside|between|under|over|above|below|beyond|exceeding|by|with|without"
    r"|to|into|than|then|plus|minus|less|lesser|including|excluding|reduced|increased"
    r"|twice|double|triple|half|square|cube|root|sum|difference|excess"
    r"|times|multiplied|divided"
    r"|(?:low|high|great|small|larg|few)(?:er|est) of|(?:max|min)imum of"
    r"|least|most|nearest|round\w*|whole|multiples?)\b",
    re.IGNORECASE,
)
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
_NUMBER = re.compile(r"[0-9]+(?:\.[0-9]+)?")
_PHRASE = re.compile(r"[^\W\d_]+(?:[ '’-][^\W\d_]+)*")
# Words of a phrase that say nothing about the factor.
_SMALL_WORDS = frozenset("a an the of for in number s".split())
_VERSION_KEYS = frozenset({"effective_from", "effective_to", "formula"})
# The ways to match factors to phrases grow fast, and no law multiplies so many.
_MOST_FACTORS = 5


def _words(text: str) -> frozenset[str]:
    """The telling words of a phrase or of a name, each in the singular."""
    words = re.split(r"[ _'’-]", text.casefold())
    return frozenset(
        "child" if word == "children" else word.removesuffix("s")
        for word in words
        if word not in _SMALL_WORDS
    )


def _says_more(text: str) -> bool:
    """Whether words hold an operation or a condition, as in "income less offset"."""
    from . import source_completeness as sc

    return bool(
        _MORE.search(text)
        or sc._formula_operation_kinds(text)
        or sc._UNREAD_OPERATION.search(text)
    )


def _printed_product(
    clause: str,
) -> tuple[frozenset[str], list[frozenset[str]], Counter[tuple[str, bool]]] | None:
    """Read the words for the result, the factors in words, and the numbers.

    A number comes with its printed digits and whether the clause divides by it.
    A clause that says anything else gives nothing.
    """
    from . import source_completeness as sc

    # A publisher's page can hold invisible marks, as between "(1)" and "(b)".
    clause = re.sub(f"[{sc._US_LOCATOR_INVISIBLES}]", "", clause)
    heading = _HEADING.match(clause)
    heading = heading[0] if heading else ""
    text = " ".join(clause[len(heading) :].split())
    result, *products = _IS.split(text)
    result = " ".join(re.sub(r"[()]", " ", result).split())
    result = _UNDER.sub("", result[_PREFACE.match(result).end() :])
    result = _WHOSE.sub("", result)
    # Without a full stop, a list can follow that takes something off the product.
    if len(products) != 1 or not text.endswith(".") or _says_more(result):
        return None
    if sc._formula_operation_kinds(heading) or sc._UNREAD_OPERATION.search(heading):
        return None
    first, *signed = _SIGN.split(products[0][:-1])
    phrases, numbers = [], Counter()
    for sign, factor in zip(("×", *signed[::2]), (first, *signed[1::2]), strict=True):
        factor, divides = factor.strip(), sign in "÷/"
        if _NUMBER.fullmatch(factor):
            numbers[factor, divides] += 1
        elif divides or not _PHRASE.fullmatch(factor) or _says_more(factor):
            return None
        else:
            phrases.append(_words(factor))
    if not signed or not all(phrases):
        return None
    return _words(result) - {"amount"}, phrases, numbers


def _versions(rule: Mapping[str, Any]) -> list[dict[str, Any]]:
    versions = rule.get("versions")
    versions = versions if isinstance(versions, list) else []
    return [version for version in versions if isinstance(version, dict)]


def _formulas(rule: Mapping[str, Any]) -> list[list[tuple[str, str]]]:
    """The tokens of each version of a rule."""
    return [formula_tokens(version.get("formula")) for version in _versions(rule)]


def _reached(names: Iterable[str], rules: Mapping[str, Mapping[str, Any]]) -> set[str]:
    """The rules that these names read, in every version and every part."""
    pending, reached = [*names], set()
    while pending:
        name = pending.pop()
        if name in rules and name not in reached:
            reached.add(name)
            for kind, text in sum(_formulas(rules[name]), []):
                if kind in ("IDENT", "PATH"):
                    pending.append(text)
    return reached


def row_count_advice(
    names: Iterable[str], rules: Mapping[str, Mapping[str, Any]]
) -> str:
    """Tell what an unshown formula clause needs if its rules count related rows."""
    counts = [
        f"`{name}`"
        for name in sorted(_reached(names, rules))
        if ("IDENT", "count_where") in sum(_formulas(rules[name]), [])
    ]
    if not counts:
        return ""
    return (
        f" The rules for this clause count related rows ({', '.join(counts)})."
        " Only an engine at a named commit can show such a number, in a file without "
        "imports. The number is a rule of its own, exactly `count_where(<relation>, "
        "<rule>)`. The rule for the amount is in every version exactly the printed "
        "product: each factor once, joined by `*` and `/`, the numbers with the "
        "printed digits, and no brackets, conditions or `rounding`. The names of the "
        "rule and of its factors have the printed words, and no other factor reads "
        "related rows. Each version of the rule, and of every rule that it reads, has "
        "a case of its own that asserts the amount. A case of the same period has a "
        "row that isn't counted. A clause that says more than one product stays refused."
    )


def _factors(
    tokens: list[tuple[str, str]], digits: Mapping[str, str]
) -> tuple[list[str], Counter[tuple[str, bool]]] | None:
    """Read names and numbers in a chain of ``*`` and ``/``, and nothing else."""
    names, numbers = [], Counter()
    signs = [("STAR", "*"), *tokens[1::2]]
    if len(tokens) % 2 == 0 or any(s[0] not in ("STAR", "SLASH") for s in signs):
        return None
    for (sign, _), (kind, text) in zip(signs, tokens[::2], strict=True):
        divides = sign == "SLASH"
        if kind in ("INT", "FLOAT") or (kind == "IDENT" and text in digits):
            numbers[digits.get(text, text), divides] += 1
        elif kind == "IDENT" and not divides:
            names.append(text)
        else:
            return None
    return names, numbers


def printed_product(
    clause: str, rule: Mapping[str, Any], rules: list[Mapping[str, Any]]
) -> tuple[str, set[str]] | None:
    """Give the count of rows in a rule that is the product which the clause prints.

    Every version must be that product, with the same count of rows as one factor.
    The names of the rule and of its factors have the words that the clause prints.
    A rule that is only ever a number of the same digits stands for that number.
    The answer also names every rule that the amount reads, itself included.
    """
    printed = _printed_product(clause)
    if printed is None or rule.get("rounding") is not None:
        return None
    result, phrases, numbers = printed
    if not result or not result <= _words(str(rule.get("name"))):
        return None
    by_name = {r["name"]: r for r in rules}
    printed_digits = {number for number, _ in numbers}
    digits = {}
    for name, other in by_name.items():
        versions = _formulas(other)
        if versions and all(tokens == versions[0] for tokens in versions):
            kinds, texts = tuple(zip(*versions[0])) or ((), ())
            if kinds in (("INT",), ("FLOAT",)) and texts[0] in printed_digits:
                digits[name] = texts[0]
    # What the engine runs must be what the versions say. It also takes a formula
    # outside them, and a rule that sets another one swaps the formula of that rule.
    reached = _reached([rule["name"]], by_name)
    if any(r.get("source_relation") is not None for r in rules) or any(
        not _versions(by_name[name])
        or any(version.keys() - _VERSION_KEYS for version in by_name[name]["versions"])
        for name in reached
        if by_name[name].get("kind") != "data_relation"
    ):
        return None
    products = [_factors(tokens, digits) for tokens in _formulas(rule)]
    counts, used = row_count_rules({"rules": rules}), set()
    for product in products:
        if product is None or product[1] != numbers:
            return None
        names = product[0]
        if (
            not len({*names}) == len(names) == len(phrases) <= _MOST_FACTORS
            or not any(
                all(map(frozenset.issubset, phrases, order))
                for order in permutations(map(_words, names))
            )
            or not (counted := counts & {*names})
        ):
            return None
        used |= counted
        # A second count, which reads its relation, could act in another factor, even
        # where no case reaches it.
        if any(
            "relation" in str(by_name[name].get("kind"))
            for name in _reached({*names} - counted, by_name)
        ):
            return None
    if len(used) != 1:
        return None
    return *used, reached
