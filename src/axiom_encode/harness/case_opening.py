"""Pairs of cases on an opening that states a duty and its breach.

"In the case of a member who is required by the Board to report the harvest, and who
does not report such harvest, the yearly dues of the member shall be the late dues,
based on the balance of the account when such account entered the register." The
exception-pair check takes the first "when" for the condition. Here it only says as of
which day the balance counts, so a right module has nothing to show for it. In this one
form a pair counts for the opening as well, if the module's cases show both of its
parts. Nothing that the check took before is lost, and no other clause is read anew.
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

# "Balance" and "principal" are the amounts that federal law dates in these words, and
# "entered" is its verb for it. With another amount or verb the clause stays as it was.
_CLAUSE = re.compile(
    r"(?:[A-Z][a-z]+(?: [a-z]+){0,5} )?"
    r"In the case of (?P<opening>an? (?P<who>[a-z]+) "
    r"who is required(?: by the \w+)? to (?P<act>[a-z]+) (?P<what>[^.;:,()—]+), and "
    r"who does not (?P<breach>comply with such requirement|(?P=act) such (?P<same>[a-z]+))), "
    r"the (?P<subject>[a-z]+(?: [a-z]+){0,3}) of the (?P=who) shall be"
    r"(?:— \([A-Z]+\))? (?P<result>the [^.;:()—]+), "
    r"based on the (?:[a-z]+ )?(?:balance|principal) (?:of|due on) (?:the|such) "
    r"(?P<thing>[a-z]+) when such (?P=thing) entered (?:the )?"
    r"(?!payment|receipt)[a-z]+[.;]"
)
# With one of these words the clause says more than a duty, its breach and one result.
_MORE = re.compile(
    r"\b(?:after|and|before|except|if|may|must|no|not|only|or|provided|shall|that|unless|"
    r"until|upon|when|whenever|where|which|while|who|(?:begin|ceas|end|terminat)\w*)\b",
    re.IGNORECASE,
)

_SMALL = frozenset(
    "a an are been by did do does for had has have in is no not of the to was were".split()
)
# Words of a result that don't tell it from another one.
_GENERIC = "amount sum total value each under over this part period year month paid"


def read_clause(text: str) -> dict[str, str] | None:
    """The parts of the clause, or ``None`` if it hasn't exactly this form."""

    clause = _CLAUSE.fullmatch(sc._collapse_text(sc._strip_source_clause_marker(text)))
    if (
        clause is None
        or any(_MORE.search(clause[part]) for part in ("what", "result"))
        or (clause["same"] and clause["same"] not in clause["what"].split())
    ):
        return None
    return {part: words.lower() for part, words in clause.groupdict("").items()}


def _stems(text: str) -> set[str]:
    """The words of a text or a name, without small words and endings.

    "Requires", "required" and "requirement" are one word here, and so are "comply"
    and "complied", or "determine" and "determination".
    """

    return {
        re.sub(
            r"(?<=\w{5})(?:ements?|ations?)$|(?<=\w{3})(?:ie[sd]|ing|e[sd]?|y|(?<!s)s)$",
            "",
            word,
        )
        for word in re.findall(r"[a-z]+|\d+", text.lower())
        if word not in _SMALL
    }


def _breached(clause: Mapping[str, str], duty: str, act: str) -> dict[str, bool] | None:
    """The values of the two facts when the duty exists and isn't done.

    Every word of both names stands in the opening. The first name says "required". The
    second has the verb of the duty, or "comply", as something done: "required to
    report" is no report.
    """

    done = _stems(re.sub(r"_to_[a-z]+", "", act))
    if (
        not _stems(f"{duty} {act}") <= _stems(clause["opening"])
        or "requir" not in _stems(duty)
        or not done & _stems(f"{clause['act']} comply")
    ):
        return None
    says_not = sc._selector_identifier_negation_count
    return {duty: says_not(duty) % 2 == 0, act: says_not(act) % 2 == 1}


def _formula(rule: dict[str, Any]) -> str:
    """The one formula of a rule, or nothing if its versions differ."""

    return sc._unambiguous_rule_formula_text(rule) or ""


def _facts(text: str, rules: dict[str, dict[str, Any]], depth: int = 0) -> set[str]:
    """The inputs that a condition reads, also through the module's own rules."""

    found: set[str] = set()
    for name in sc._formula_read_names(text):
        if name in rules and depth < 5:
            found |= _facts(_formula(rules[name]), rules, depth + 1)
        else:
            found.add(name)
    return found


def _holds(
    text: str, facts: Mapping[str, bool], rules: dict[str, dict[str, Any]]
) -> bool:
    """Work out a condition of names, "and", "or" and "not"; else a ``ValueError``."""

    def value(node: ast.AST | None) -> bool:
        if isinstance(node, ast.Name) and node.id in facts:
            return facts[node.id]
        if isinstance(node, ast.Name) and node.id in rules:
            return _holds(_formula(rules[node.id]), facts, rules)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return not value(node.operand)
        if isinstance(node, ast.BoolOp):
            parts = [value(part) for part in node.values]
            return all(parts) if isinstance(node.op, ast.And) else any(parts)
        raise ValueError("another kind of condition")

    return value(sc._parse_formula_expression(text))


def _breach_with_the_stated_result(
    clause: Mapping[str, str], formula: str, rules: dict[str, dict[str, Any]]
) -> dict[str, bool] | None:
    """The values of the two facts for which the formula gives the stated result.

    The formula is one "if" on these two facts alone. It gives one result for the
    breach and the other for the three other combinations. The result for the breach is
    a single name with a telling word of the clause's result ("late" in "the late
    dues"), without a further condition. The other result has no such word.
    """

    node = sc._first_formula_branch_node(formula)
    if (
        node is None
        or node.kind != "if"
        or len(node.choices) != 2
        or (formula[: node.start] + formula[node.end :]).strip()
    ):
        return None
    condition = node.selectors[0]
    facts = sorted(_facts(condition, rules))
    if len(facts) != 2:
        return None
    ways = [
        breach
        for duty, act in (facts, facts[::-1])
        if (breach := _breached(clause, duty, act)) is not None
    ]
    if len(ways) != 1:
        return None
    try:
        first = {
            _holds(condition, row, rules) == (row == ways[0])
            for values in itertools.product((False, True), repeat=2)
            for row in [dict(zip(facts, values, strict=True))]
        }
    except ValueError:
        return None
    if len(first) != 1:
        return None
    stated, other = node.choices if first == {True} else node.choices[::-1]

    name = stated.strip()
    telling = _stems(clause["result"]) - _stems(
        f"{clause['opening']} {clause['subject']} {_GENERIC}"
    )
    if (
        sc._formula_read_names(stated) != {name}
        or not _stems(name) & telling
        or _stems(" ".join(sc._formula_read_names(other))) & telling
    ):
        return None
    behind = {name, *sc._rule_transitive_read_names(name, rules)} & rules.keys()
    if any(
        sc._first_formula_branch_node(sc._rule_formula_text(rules[read])) is not None
        for read in behind
    ):
        return None
    return ways[0]


def opening_pairs(
    witnesses: set[Any],
    branch: Any,
    *,
    principal_rules: dict[str, dict[str, Any]],
    asserted_by_rule: Mapping[str, Sequence[dict[str, Any]]],
) -> set[Any]:
    """The pairs that show both parts of the opening, or none.

    Two pairs share the case with the breach. One switches the duty and the other the
    act, each as the only input that differs. All three cases assert the output that the
    clause names, and it changes in both pairs.
    """

    clause = read_clause(branch.text)
    output = clause["subject"].replace(" ", "_") if clause else ""
    if clause is None or output not in principal_rules:
        return set()
    formula = _formula(principal_rules[output])
    breach = _breach_with_the_stated_result(clause, formula, principal_rules)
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
                _asserted(c, output, principal_rules) for c in (case, other)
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
