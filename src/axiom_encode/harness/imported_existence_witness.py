"""Prove a lower bound of one through a scoped imported Judgment.

"Households with at least one member who ... $4,750 All other households $3,000"
states the limit 1. A module that imports the statute's own count,
``count_where(R, P) > 0``, answers it with ``if J: X else: Y`` and two cases that
differ only in the member list. All of these must hold:

* The text states an included lower bound of one, once. Its sentence has no
  exception language, and no negative word stands before the number.
* The noun after the number names what is counted: one of the next three words,
  before any function word, is part of the name of ``R`` or ``P``.
* ``X`` is the first amount printed after the number and ``Y`` the next one, and
  each parameter's proof quotes its own row.
* ``J`` is bound by its import proof, and its formula is only that count.
* Two cases of one period differ only in the rows of ``R``. One holds exactly
  one qualifying member, the other at least one member and none that qualifies.
  They assert ``X`` and ``Y``.

Whether the imported rule tests the condition that the text states is not
checked here, as it is not for a count in the module's own rules.
"""

import ast
import re
from decimal import Decimal

from . import source_completeness as sc
from .count_where_witness import _count_comparisons, _output_value, _version_texts
from .imported_judgment_resolution import (
    evaluate_imported_judgment,
    scoped_imported_judgment_providers,
)

_NAME = r"([A-Za-z_]\w*)"
_SELECTOR = re.compile(rf"if\s+{_NAME}\s*:\s*{_NAME}\s+else\s*:\s*{_NAME}")
_NEGATIVE = re.compile(
    r"\b(?:no|not|none|nor|neither|never|without|cannot|lacks?|lacking|"
    r"exclud\w+|other\s+than|\w+n['\u2019]t)\b",
    re.IGNORECASE,
)
_FUNCTION_WORDS = frozenset(
    "a an and are as at by for from has have in is of on or such that the to "
    "which who whom whose with".split()
)
_CURRENCY = "$\u20ac\u00a3"


def _sentence(text, position):
    """The start and end of the sentence around ``position``.

    A mark that may belong to an abbreviation ends none, and neither does a
    line break or a semicolon, so an "unless" before a list still counts.
    """

    ends = [
        match.start()
        for match in re.finditer(r"[.!?]", text)
        if sc._excepted_item_sentence_ends_at(text, match.start())
    ]
    return (
        max((end + 1 for end in ends if end < position), default=0),
        min((end for end in ends if end >= position), default=len(text)),
    )


def eligible(value, interval, polarity, unique, text, position):
    if not (
        value == 1
        and unique
        and polarity >= 0
        and interval is not None
        and interval.lower is not None
        and interval.lower.value == 1
        and interval.lower_inclusive
        and interval.upper is None
    ):
        return False
    start, end = _sentence(text, position)
    return not (
        sc._EXCEPTION_LANGUAGE.search(text, start, end)
        or _NEGATIVE.search(text, start, position)
    )


def _dated(rule):
    versions = rule.get("versions")
    return isinstance(versions, list) and all(
        isinstance(version, dict) and version.get("effective_from")
        for version in versions
    )


def _count(provider, case):
    expressions, counts = {}, {}
    held = evaluate_imported_judgment(provider, case, expressions, counts)
    if held is None:
        return None
    if not all(_dated(provider.rules[name]) for name in expressions):
        return None
    expression = expressions.pop(provider.export_name)
    if not isinstance(expression, ast.Compare):
        return None
    comparisons = _count_comparisons(expression)
    if len(comparisons) != 1:
        return None
    call, op, limit, left = comparisons[0]
    if call is not (expression.left if left else expression.comparators[0]):
        return None
    if not isinstance(limit, ast.Constant) or type(limit.value) is not int:
        return None
    if (type(op), limit.value) not in (
        {(ast.Gt, 0), (ast.GtE, 1)} if left else {(ast.Lt, 0), (ast.LtE, 1)}
    ):
        return None
    # Also exclude a one supplied by a helper to a predicate comparison.
    if any(
        isinstance(node, ast.Constant) and node.value == 1
        for body in expressions.values()
        for node in ast.walk(body)
    ):
        return None
    relation, predicate = (argument.id for argument in call.args)
    key = f"{next(iter(provider.module_keys))}#relation.{relation}"
    if not case["input"].get(key):
        return None
    counted = {*relation.lower().split("_"), *predicate.lower().split("_")}
    return key, counts[call], counted


def _names_the_count(text, position, counted):
    """Whether the noun phrase after the number shares a word with the count."""

    for word in re.findall(r"[^\W_]+", text[position : position + 120])[1:4]:
        if word.lower() in _FUNCTION_WORDS:
            return False
        if word.lower() in counted:
            return True
    return False


def _printed_amounts(text, position, extract):
    """The two amounts printed next after the number, as decimals.

    When a currency mark follows the number at all, only marked amounts count,
    so an age in the condition is no amount.
    """

    after = sorted(
        (n for n in extract(text) if n.start > position), key=lambda n: n.start
    )
    marked = [
        n
        for n in after
        if text[n.start] in _CURRENCY
        or text[: n.start].rstrip(" ")[-1:] in tuple(_CURRENCY)
    ]
    return [Decimal(str(n.value)) for n in (marked or after)[:2]]


def _amounts(names, rules, case, text, extract, citation, printed):
    values, evidence = [], []
    for name in names:
        rule = rules.get(name)
        if not rule or rule.get("kind") != "parameter" or not _dated(rule):
            return None
        formula = sc._rule_formula_text_for_case(rule, case)
        if not formula or not re.fullmatch(r"\d+(?:\.\d+)?", formula.strip()):
            return None
        values.append(Decimal(formula))
        evidence.append(
            [
                (
                    path == citation and excerpt in text,
                    [Decimal(str(n.value)) for n in extract(excerpt)],
                )
                for path, excerpt in sc._rule_source_excerpts(rule)
            ]
        )
    x, y = values
    first, other = evidence
    if (
        [x, y] == printed
        and any(
            in_text and nums.count(1) == 1 and x in nums and y not in nums
            for in_text, nums in first
        )
        and not any(1 in nums for _, nums in other)
        and any(in_text and y in nums and x not in nums for in_text, nums in other)
    ):
        return y, x
    return None


def witnesses(
    value,
    interval,
    polarity,
    unique,
    *,
    text,
    covering,
    rules,
    inputs,
    cases,
    extract,
    citation,
):
    providers = scoped_imported_judgment_providers()
    if not providers or value != 1:
        return False
    # The boundary's own offsets count in a copy of the text without its page
    # numbers. The extractor's count in the text itself.
    ones = [n.start for n in extract(text) if n.value == 1]
    if len(ones) != 1:
        return False
    position = ones[0]
    if not eligible(value, interval, polarity, unique, text, position):
        return False
    printed = _printed_amounts(text, position, extract)
    for name in covering:
        rule = rules.get(name, {})
        formulas = _version_texts(rule)
        if (
            rule.get("kind") != "derived"
            or not formulas
            or not _dated(rule)
            or len(set(formulas)) != 1
        ):
            continue
        match = _SELECTOR.fullmatch(formulas[0])
        if not match:
            continue
        judgment, *names = match.groups()
        provider = providers.get(judgment)
        if not provider or judgment in rules or judgment in inputs:
            continue
        proof = sc._rule_external_imports(rule).get(judgment)
        if (
            not proof
            or len(proof) != 1
            or any(
                sc._rule_external_imports(other).get(judgment, set()) - proof
                for other in rules.values()
            )
        ):
            continue
        seen = []
        for case in cases.get(name, ()):
            if not sc._is_iso_calendar_date(sc._normalized_case_period(case)):
                continue
            if sc._rule_formula_text_for_case(rule, case) is None:
                continue
            result = _count(provider, case)
            if result is None:
                continue
            key, count, counted = result
            rest = {k: v for k, v in case["input"].items() if k != key}
            if (
                count not in (0, 1)
                or any(judgment in sc._input_key_names(k) for k in rest)
                or not _names_the_count(text, position, counted)
            ):
                continue
            expected = _amounts(names, rules, case, text, extract, citation, printed)
            found, actual = _output_value(case, name)
            if (
                not expected
                or not found
                or sc._rulespec_runtime_decimal(actual) != expected[count]
            ):
                continue
            # Python equality alone equates a Boolean input with 0 or 1.
            context = (case["period"], key, {k: repr(v) for k, v in rest.items()})
            if (1 - count, context) in seen:
                return True
            seen.append((count, context))
    return False


def repair_hint(missing, paths, rules, local_names):
    """Say what this witness needs when a covering rule has the right shape.

    A module import (``module`` without ``#name``) binds nothing, so the name
    the rule reads looks like an undeclared input here. The sentence is
    conditional for that reason.
    """

    for branch, boundary in missing:
        if boundary.value != 1 or boundary.has_rate_context:
            continue
        for name in sorted(sc._rules_covering_branch(branch, paths)):
            for formula in _version_texts(rules[name]) or ():
                match = _SELECTOR.fullmatch(formula)
                if not match or match[1] in local_names:
                    continue
                return (
                    f" If `{match[1]}` is an imported Judgment that counts members, "
                    f"import it by name (`<module>#{match[1]}`), put its import proof "
                    f"on `{name}`, and add two cases that differ only in the member "
                    "list: one with exactly one qualifying member, one with members "
                    "of whom none qualifies. Quote only each amount's own row in "
                    "its proof excerpt."
                )
    return ""
