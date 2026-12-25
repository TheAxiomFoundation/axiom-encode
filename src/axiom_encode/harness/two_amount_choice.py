"""Pairs of cases for "(or, if greater, X)" and "(or, if less, X)".

Such words pick one of two named amounts. A rule may write the choice as ``max``,
as an ``if``, as two comparisons or in a helper of its own, so this route doesn't
look at the form. It calculates the rule: the result must depend on the two amounts
only through the greater (or lesser) one. Then a pair counts if one case gives what
the first amount alone gives, and the other case, where one of the two amounts has
moved, doesn't. A rule that reads one amount only, or picks the wrong one, fails the
first test, and a pair in which the second amount never decides fails the second.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from decimal import Decimal
from itertools import combinations
from typing import Any

from . import source_completeness as sc

_OWN_ROUTE = "us/guidance/irs/rev-proc-2025-32/page-14"
_CHOICE = re.compile(
    r"\(\s*or\s*,\s*if\s+(?P<way>greater|higher|less|lower)\s*,\s*"
    r"(?P<second>[^(),]+?)\s*\)",
    re.IGNORECASE,
)
_DEFINED = re.compile(r"The [\"“](?P<amount>[^\"”]+)[\"”] is\b", re.IGNORECASE)
_LIMIT = re.compile(r"\s*(?P<at>at or )?(?P<side>above|below) which\b", re.IGNORECASE)
_LOOKUP = re.compile(r"\b(?P<table>[A-Za-z_]\w*)\s*\[(?P<index>[^\[\]]*)\]")
_NUMBER = re.compile(r"(?<![\w.])\d[\d_]*(?:\.\d+)?(?![\w.])")
_ARTICLES = frozenset("the a an his her their its your such any that".split())
# What may stand before a whole amount. "Gross income" isn't "adjusted gross income".
_BEFORE = _ARTICLES | frozenset("s of is are than exceeds and or by from to if".split())
_STEPS = (-1, -0.01, 0, 0.01, 1)
_MOST_NUMBERS = 12


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _choice(text: str) -> re.Match[str] | None:
    """The one choice of a sentence that states no other condition."""

    cues = sc._source_exception_or_applicability_matches(text)
    found = list(_CHOICE.finditer(text))
    if len(cues) != 1 or len(found) != 1:
        return None
    return found[0] if found[0].start() <= cues[0].start() < found[0].end() else None


def _amounts(
    text: str, choice: re.Match[str], names: set[str]
) -> tuple[str, str] | None:
    """The names that say the first and the second amount in the law's own words."""

    before, second = _words(text[: choice.start()]), _words(choice["second"])
    if second and second[0] in _ARTICLES:
        second = second[1:]
    firsts = [
        name
        for name in names
        if (own := name.lower().split("_")) == before[-len(own) :]
        and (len(own) == len(before) or before[-len(own) - 1] in _BEFORE)
    ]
    seconds = [name for name in names if name.lower().split("_") == second]
    if len(firsts) != 1 or len(seconds) != 1 or firsts == seconds:
        return None
    return firsts[0], seconds[0]


class _Rule:
    """A rule, and the local rules it reads, at the facts of one case."""

    def __init__(
        self,
        name: str,
        case: dict[str, Any],
        amounts: tuple[str, str],
        *,
        principal_rules: dict[str, dict[str, Any]],
        parameter_rules: Mapping[str, dict[str, Any]],
        formula_environment: dict[str, Any],
    ) -> None:
        self.name, self.case, self.amounts = name, case, amounts
        self.constants = formula_environment
        self.known = {
            **sc._formula_environment_for_case(formula_environment, case),
            **sc._case_dependency_environment(
                principal_rules,
                case,
                formula_environment=formula_environment,
                require_asserted_value=False,
            ),
            **(sc._case_input_formula_environment(case) or {}),
        }
        self.reads: set[str] = set()
        self.rules: dict[str, dict[str, Any]] = {}
        pending = [name]
        while pending:
            rule = principal_rules[current := pending.pop()]
            text = sc._mask_formula_comments(
                sc._rule_formula_text_for_case(rule, case) or ""
            )
            names = sc._formula_read_names(text)
            self.reads |= names
            formula = _LOOKUP.sub(
                lambda found: self._looked_up(found, parameter_rules), text
            )
            self.rules[current] = {**rule, "versions": [{"formula": formula}]}
            pending += (names & principal_rules.keys()) - {*self.rules, *amounts}
        # A helper that reads an amount gives no fixed number.
        case, helpers = self._at({})
        self.fixed = {
            **sc._formula_environment_for_case(formula_environment, case),
            **(sc._case_input_formula_environment(case) or {}),
            **helpers,
        }
        written = " ".join(
            rule["versions"][0]["formula"] for rule in self.rules.values()
        )
        self.numbers = {
            float(number)
            for value in (
                *(self.fixed.get(read) for read in self.reads),
                *(Decimal(n.replace("_", "")) for n in _NUMBER.findall(written)),
            )
            if (number := _number(value)) is not None
        }

    def _looked_up(
        self, found: re.Match[str], parameter_rules: Mapping[str, dict[str, Any]]
    ) -> str:
        """The number that a table gives for the case, in place of the lookup."""

        day = sc._normalized_case_period(self.case)
        versions = [
            version
            for version in parameter_rules.get(found["table"], {}).get("versions") or ()
            if isinstance(version, dict)
            and isinstance(version.get("values"), dict)
            and str(version.get("effective_from") or "") <= day
            and day <= str(version.get("effective_to") or "9999")
        ]
        index = sc._evaluate_rulespec_formula(
            " ".join(found["index"].split()), environment=self.known
        )
        if (number := _number(index)) is not None:
            index = int(number) if number == int(number) else number
        if len(versions) == 1:
            cells = {str(key): value for key, value in versions[0]["values"].items()}
            value = cells.get(str(index))
            if _number(value) is not None:
                return f"({value})"
        return found[0]

    def _at(self, amounts: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        """The case with these amounts, and what the local helpers then give."""

        inputs = {
            key: value
            for key, value in self.case["input"].items()
            if not sc._input_key_names(key) & {*self.amounts}
        }
        case = {**self.case, "input": {**inputs, **amounts}}
        return case, sc._case_dependency_environment(
            self.rules,
            case,
            formula_environment=self.constants,
            require_asserted_value=False,
        )

    def result(self, first: Any, second: Any) -> Any:
        case, helpers = self._at(dict(zip(self.amounts, (first, second))))
        execution = sc._case_formula_execution(
            self.rules[self.name],
            case,
            formula_environment=self.constants,
            dependency_environment=helpers,
        )
        if execution is None:
            return sc._UNRESOLVED_CONDITION_VALUE
        return sc._formula_execution_runtime_value(execution)

    def depends_only_on(
        self,
        pick: Any,
        limit: re.Match[str] | None,
        defined: set[str],
    ) -> bool:
        """Whether the picked amount alone gives the result, wherever it can change.

        The amounts tried stand at and just beside the numbers that the rule reads, and
        far above them. "Above which" and "at or above which" also say on which side
        of the defined amount the result changes.
        """

        if len(self.numbers) > _MOST_NUMBERS:
            return False
        numbers = {0.0, *self.numbers, 2 * max(self.numbers, default=0) + 100}
        tried = sorted({_plain(n + step) for n in numbers for step in _STEPS})
        alone = {amount: self.result(amount, amount) for amount in tried}
        if not all(
            _same(self.result(first, second), alone[pick(first, second)])
            for first in tried
            for second in tried
        ):
            return False
        if limit is None:
            return True
        upper = (limit["side"].lower() == "above") == bool(limit["at"])
        limits = {
            float(number)
            for name in defined
            if (number := _number(self.fixed.get(name))) is not None
        }
        sides = set()
        for number in limits or self.numbers:
            below, at, above = (alone[_plain(number + step)] for step in (-1, 0, 1))
            if _same(below, at) != _same(at, above):
                sides.add("upper" if _same(at, above) else "lower")
        return sides == {"upper" if upper else "lower"}


def _number(value: Any) -> Any:
    if sc._boolean_value(value) is not None:
        return None
    number = sc._rulespec_runtime_decimal(value)
    return number if number is not None and number.is_finite() else None


def _plain(value: float) -> int | float:
    value = round(value, 6)
    return int(value) if value == int(value) else value


def _same(left: Any, right: Any) -> bool:
    return left is not sc._UNRESOLVED_CONDITION_VALUE and (
        sc._formula_runtime_values_equal(left, right)
    )


def choice_witnesses(
    branch: Any,
    *,
    source_text: str,
    corpus_citation_path: str,
    principal_rules: dict[str, dict[str, Any]],
    parameter_rules: Mapping[str, dict[str, Any]],
    asserted_by_rule: Mapping[str, Sequence[dict[str, Any]]],
    formula_environment: dict[str, Any],
) -> set[Any]:
    """The pairs that show the second amount of the sentence's choice deciding."""

    text = sc._collapse_text(sc._strip_source_clause_marker(branch.text))
    choice = _choice(text)
    # The older route holds that page to the names of its reviewed outputs.
    if choice is None or corpus_citation_path == _OWN_ROUTE:
        return set()
    pick = max if choice["way"].lower() in {"greater", "higher"} else min
    title = _DEFINED.match(text)
    limit = _LIMIT.match(text, choice.end())
    witnesses = set()
    proved: dict[Any, bool] = {}
    for name, rule in principal_rules.items():
        reads = set(sc._rule_transitive_read_names(name, principal_rules))
        amounts = _amounts(text, choice, reads)
        # A sentence that defines an amount is about a rule that reads it.
        defined = {
            read
            for read in reads
            if title is not None
            and f"_{'_'.join(_words(title['amount']))}_"
            in f"_{read.lower().replace('amounts', 'amount')}_"
        }
        if amounts is None or (title is not None and not defined):
            continue
        for pair in combinations(asserted_by_rule.get(name, ()), 2):
            if (
                sc._normalized_case_period(pair[0])
                != sc._normalized_case_period(pair[1])
                or any(case.get("tables") for case in pair)
                or not sc._cases_differ_by_one_input(*pair)
                or not sc._cases_have_same_output_keys(*pair)
                or not sc._rule_cites_condition_clause(
                    branch,
                    rule=rule,
                    cases=pair,
                    source_text=source_text,
                    corpus_citation_path=corpus_citation_path,
                )
            ):
                continue
            moved = _deciding_amount(
                name,
                pair,
                amounts,
                pick,
                limit,
                defined,
                proved,
                principal_rules=principal_rules,
                parameter_rules=parameter_rules,
                formula_environment=formula_environment,
            )
            if moved is not None:
                witnesses.add(
                    sc._ExceptionWitness(
                        name,
                        *moved,
                        case_pair_identity=sc._case_pair_identity(*pair),
                        # It may add a match and never displace one.
                        one_version=True,
                    )
                )
    return witnesses


def _deciding_amount(
    name: str,
    pair: tuple[dict[str, Any], dict[str, Any]],
    amounts: tuple[str, str],
    pick: Any,
    limit: re.Match[str] | None,
    defined: set[str],
    proved: dict[Any, bool],
    **context: Any,
) -> tuple[Any, ...] | None:
    """What the pair shows, if the second amount decides in one of its cases only."""

    results = [
        sc._test_case_asserted_output_value(
            case, name, principal_rules=context["principal_rules"]
        )
        for case in pair
    ]
    if sc._formula_runtime_values_equal(*results):
        return None
    rules = [_Rule(name, case, amounts, **context) for case in pair]
    left, right = (case["input"] for case in pair)
    changed = {
        spelled
        for key in left
        if not sc._formula_runtime_values_equal(left[key], right[key])
        for spelled in sc._input_key_names(key)
    }
    if changed & (rules[0].reads - {*amounts}):
        return None  # The input that differs has another way into the result.
    firsts, seconds = (
        [_number(rule.known.get(amount)) for rule in rules] for amount in amounts
    )
    if None in firsts:
        return None
    # An imported second amount has no value here. If the first one stays and the
    # result changes, the second one decides in the case that the first can't explain.
    if None in seconds:
        moved = amounts[1] if firsts[0] == firsts[1] else None
    else:
        moves = [a for a, v in zip(amounts, (firsts, seconds)) if v[0] != v[1]]
        moved = moves[0] if len(moves) == 1 else None
        for rule, first, second, stated in zip(rules, firsts, seconds, results):
            if not _same(rule.result(_plain(first), _plain(second)), stated):
                return None
    if moved is None:
        return None
    by_first = [
        _same(rule.result(_plain(first), _plain(first)), stated)
        for rule, first, stated in zip(rules, firsts, results)
    ]
    if by_first[0] == by_first[1]:
        return None
    ordinary = by_first.index(True)
    if None not in seconds and (
        pick(firsts[ordinary], seconds[ordinary]) != firsts[ordinary]
    ):
        return None  # The second amount was already the picked one.
    # Pairs at the same facts share the costly part.
    facts = sorted((read, str(rules[0].fixed.get(read))) for read in rules[0].reads)
    key = name, sc._normalized_case_period(pair[0]), *facts
    if key not in proved:
        proved[key] = rules[0].depends_only_on(pick, limit, defined)
    if not proved[key]:
        return None
    values = seconds if moved == amounts[1] and None not in seconds else firsts
    return (
        moved,
        True,  # active
        sc._exception_effect_is_blocking(results[ordinary], results[1 - ordinary]),
        None not in map(sc._boolean_value, results),
        sc._exception_effect_is_zero(results[1 - ordinary]),
        (float(values[ordinary]), float(values[1 - ordinary])),
    )


def choice_note(text: str) -> str:
    """What the sentence of a missing pair asks for."""

    text = sc._collapse_text(sc._strip_source_clause_marker(text))
    choice = _choice(text)
    if choice is None:
        return ""
    way = "greater" if choice["way"].lower() in {"greater", "higher"} else "lesser"
    second = _words(choice["second"])
    second = "_".join(second[1:] if second and second[0] in _ARTICLES else second)
    return (
        f" That sentence takes the {way} of two amounts. A pair counts when the rule "
        "that quotes the sentence reads both under the law's own words (the second as "
        f"`{second}`) and depends on them only through the {way} one, however it is "
        "written. Its two cases keep the first amount and move the second across it, "
        "with another result."
    )
