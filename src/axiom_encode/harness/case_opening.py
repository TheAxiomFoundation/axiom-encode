"""Pairs of cases for one sentence that opens with a duty and its breach.

The exception-pair check takes the first "when" of a clause for its condition. In the
sentence below that "when" stands beside the amount, and the sentence opens with who had
to provide information and didn't. If a whole clause is this sentence, word for word, a
pair on the opening counts as well, if the module's cases show both of its parts. The
check loses nothing that it took before, and any other clause is read as before. The
form is narrow on purpose.
"""

from __future__ import annotations

import ast
import itertools
import re
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from . import source_completeness as sc
from .pair_version import _asserted

# Only the words in capitals and the number vary. Each is one word, and the same word
# wherever it comes back.
_SENTENCE = (
    "Special rule In the case of a PERSON who is required by the AUTHORITY to provide "
    "information to the AUTHORITY to determine the applicable monthly payment of the "
    "PERSON under this subparagraph, and who does not comply with such requirement, "
    "the applicable monthly payment of the PERSON shall be— (I) the sum of the monthly "
    "payment amounts the PERSON would have paid for each of the PERSON’s THINGs made "
    "under this part under a standard repayment plan with a fixed monthly repayment "
    "amount, paid over a period of 10 years, based on the outstanding principal due on "
    "such THING when such THING entered repayment; and (II) determined pursuant to "
    "this clause until the date on which the PERSON provides such information to the "
    "AUTHORITY."
)
_OUTPUT = "applicable_monthly_payment"
# The words that may make up the name of the stated result. "Standard" has to be there.
_RESULT_WORDS = frozenset(
    "noncompliance total standard fixed monthly payment repayment plan amount".split()
)


def _pattern() -> re.Pattern[str]:
    seen: set[str] = set()

    def varied(match: re.Match[str]) -> str:
        name = match[0]
        if name in seen:
            return f"(?P={name})"
        seen.add(name)
        return f"(?P<{name}>{'[A-Z]' if name == 'AUTHORITY' else ''}[a-z]+)"

    text = re.escape(_SENTENCE).replace("10", r"\d+").replace("’", "['’]")
    return re.compile(r"\([a-z]+\) " + re.sub(r"PERSON|AUTHORITY|THING", varied, text))


_CLAUSE = _pattern()


def read_sentence(source: str, start: int = 0) -> re.Match[str] | None:
    """The sentence, if it is the whole clause that starts at ``start``.

    The clause begins with its marker, and the source ends with it. It opens a line of
    its own, and the line before belongs to another marked clause, if there is one. So
    no other words stand before, between or after the sentence.
    """

    before = source[:start]
    if before.strip() and not (
        re.search(r"\n[ \t]*\Z", before)
        and re.match(r"\s*\([A-Za-z0-9]+\)\s", before.rstrip().splitlines()[-1])
    ):
        return None
    return _CLAUSE.fullmatch(sc._collapse_text(source[start:]))


def _reads(text: str, rules: Mapping[str, dict[str, Any]]) -> set[str]:
    """Every name that a formula reads, also behind the module's own rules."""

    found: set[str] = set()
    pending = [text]
    while pending:
        for name in sc._formula_read_names(pending.pop()) - found:
            found.add(name)
            if name in rules:
                pending.append(sc._rule_formula_text(rules[name]))
    return found


def _holds(
    text: str, facts: Mapping[str, bool], rules: dict[str, dict[str, Any]]
) -> bool:
    """Work out a condition of names, "and", "or" and "not"; else a ``ValueError``.

    No rule that it reads may lead back to itself.
    """

    def value(node: ast.AST | None) -> bool:
        if isinstance(node, ast.Name) and node.id in facts:
            return facts[node.id]
        if isinstance(node, ast.Name) and node.id in rules:
            return _holds(sc._rule_formula_text(rules[node.id]), facts, rules)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return not value(node.operand)
        if isinstance(node, ast.BoolOp):
            parts = [value(part) for part in node.values]
            return all(parts) if isinstance(node.op, ast.And) else any(parts)
        raise ValueError("another kind of condition")

    return value(sc._parse_formula_expression(text))


def _names_the_result(name: str) -> bool:
    words = set(name.split("_"))
    return "standard" in words and words <= _RESULT_WORDS


def _breach(
    clause: re.Match[str], rules: dict[str, dict[str, Any]]
) -> dict[str, bool] | None:
    """The values of the two facts for which the formula gives the stated result.

    The formula is one "if" on two facts and no third. One says that the person had to
    provide the information, or that the authority required it, and the other that the
    person provided it. Only a duty that isn't done gives the stated result. That is a
    single name in the words of the sentence, with no further condition behind it.
    Nothing that it rests on can be reached from the other result, and no rule behind
    the formula leads back to itself.
    """

    formula = sc._rule_formula_text(rules[_OUTPUT])
    if any(
        name in _reads(sc._rule_formula_text(rules[name]), rules)
        for name in _reads(formula, rules) & rules.keys()
    ):
        return None
    node = sc._first_formula_branch_node(formula)
    if (
        node is None
        or node.kind != "if"
        or len(node.choices) != 2
        or (formula[: node.start] + formula[node.end :]).strip()
    ):
        return None
    person, authority = clause["PERSON"], clause["AUTHORITY"].lower()
    told = "(?:payment_determination_)?information"
    duty = (
        f"{authority}_requires_{told}(?:_from_{person})?|"
        f"{person}_is_required_to_provide_{told}(?:_to_{authority})?"
    )
    done = f"{person}_has_provided_(?:required_)?{told}(?:_to_{authority})?"
    facts = sorted(_reads(node.selectors[0], rules) - rules.keys())
    breach = {
        fact: value
        for form, value in ((duty, True), (done, False))
        for fact in facts
        if re.fullmatch(form, fact)
    }
    if len(facts) != 2 or sorted(breach.values()) != [False, True]:
        return None
    try:
        first = {
            _holds(node.selectors[0], row, rules) == (row == breach)
            for values in itertools.product((False, True), repeat=len(facts))
            for row in [dict(zip(facts, values, strict=True))]
        }
    except ValueError:
        return None
    if len(first) != 1:
        return None
    stated, other = node.choices if first == {True} else node.choices[::-1]
    behind, elsewhere = _reads(stated, rules), _reads(other, rules)
    if (
        not _names_the_result(stated.strip())
        or behind & elsewhere
        or any(_names_the_result(name) for name in elsewhere)
        or any(
            sc._first_formula_branch_node(sc._rule_formula_text(rules[name]))
            for name in behind & rules.keys()
        )
    ):
        return None
    return breach


def sentence_pairs(
    witnesses: set[Any],
    source: str,
    start: int,
    *,
    principal_rules: dict[str, dict[str, Any]],
    asserted_by_rule: Mapping[str, Sequence[dict[str, Any]]],
) -> set[Any]:
    """The pairs that show both parts of the opening, or none.

    The clause starts at ``start`` of the source. Two pairs share the case with the
    breach. One switches the duty and the other the act, each as the only input that
    differs. All three cases assert the output that the sentence names, and it changes
    in both pairs.
    """

    clause = read_sentence(source, start) if _OUTPUT in principal_rules else None
    breach = _breach(clause, principal_rules) if clause else None
    if breach is None:
        return set()
    cases = {id(case): case for rows in asserted_by_rule.values() for case in rows}
    switched: dict[int, dict[str, set[Any]]] = {}
    for witness in witnesses:
        pair = [cases[key] for key in witness.case_pair_identity if key in cases]
        for case, other in itertools.permutations(pair, 2):
            here, there = (
                sc._case_input_formula_environment(c) or {} for c in (case, other)
            )
            before, after = (
                _asserted(c, _OUTPUT, principal_rules) for c in (case, other)
            )
            if (
                breach.items() <= here.items()
                and None not in (before, after)
                and not sc._formula_runtime_values_equal(before, after)
            ):
                for fact in breach:
                    if there.get(fact) != breach[fact]:
                        parts = switched.setdefault(id(case), {})
                        parts.setdefault(fact, set()).add(witness)
    # Marked so that they add matches and never displace an older one.
    return {
        replace(witness, one_version=True)
        for parts in switched.values()
        if len(parts) == 2
        for shown in parts.values()
        for witness in shown
    }
