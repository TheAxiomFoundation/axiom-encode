"""Read ``table[band]`` in the rules that a companion case ran.

The encoder writes the rates of an interval table as an indexed parameter and
reads them by a band number: ``income * rate[band]``. The formula and boundary
checks look for the printed number itself, so they saw no "3 percent" there.

This second reading names each cell of such a table and puts the name of the cell
that the case's own band selects into the reached formula. It reads only cases
that the engine ran without a finding (``engine_passed_cases``), and the result
that it works out must equal the result that the case asserts. It only adds
witnesses; it never takes one away.

An imported amount that the case asserts has its asserted value in that case
(``asserted_import_amounts``).
"""

from __future__ import annotations

import ast
import contextlib
import contextvars
import math
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from typing import Any

from . import source_completeness as sc
from .asserted_import_amounts import exact_case, imported_amounts
from .stated_result import StatedResult, clauses, shared_words, stated_result

_ENGINE_PASSED_CASES: contextvars.ContextVar[frozenset[int]] = contextvars.ContextVar(
    "engine_passed_cases", default=frozenset()
)

_MONEY = ("Money", "Decimal")


@contextlib.contextmanager
def engine_passed_cases(cases: Iterable[dict[str, Any]]) -> Iterator[None]:
    """Name the case objects that the engine ran without a finding."""

    token = _ENGINE_PASSED_CASES.set(frozenset(id(case) for case in cases))
    try:
        yield
    finally:
        _ENGINE_PASSED_CASES.reset(token)


def note_passed(
    cases: Iterable[Any], findings: Sequence[Any], passed: list[dict[str, Any]] | None
) -> Iterator[Any]:
    """Yield each case; note it in ``passed`` if its turn added no finding."""

    for case in cases:
        before = len(findings)
        yield case
        if passed is not None and isinstance(case, dict) and len(findings) == before:
            passed.append(case)


@dataclass
class CaseCellReading:
    module: str
    source: str
    rules: dict[str, dict[str, Any]]
    declared: Mapping[str, dict[str, Any]]  # every rule and input by its name
    environment: dict[str, Any]
    selectors: Mapping[str, str]  # table name -> its band selector
    passed: Collection[int]
    imports: Mapping[str, str]  # name -> exact target of an imported amount
    _runs: dict[tuple[str, int], tuple | None] = field(default_factory=dict)

    def run(self, name: str, case: dict[str, Any]) -> tuple | None:
        """``(exact case, asserted dependencies, execution)`` of one proven run."""

        key = (name, id(case))
        if key not in self._runs:
            self._runs[key] = self._run(name, case) if id(case) in self.passed else None
        return self._runs[key]

    def _run(self, name: str, case: dict[str, Any]) -> tuple | None:
        view = exact_case(case, self.module, self.imports)
        if view is None:
            return None
        dependencies = sc._case_asserted_dependency_environment(
            self.rules, view, formula_environment=self.environment
        )
        execution = sc._case_formula_execution(
            self.rules[name],
            view,
            formula_environment=self.environment,
            dependency_environment=dependencies,
        )
        if execution is None:
            return None
        value = sc._formula_execution_runtime_value(execution)
        if (
            value is sc._UNRESOLVED_CONDITION_VALUE
            or not sc._asserted_formula_runtime_values_equal(
                self.rules[name], value, sc._test_case_asserted_output_value(view, name)
            )
        ):
            return None

        leaf = _replace_cells(
            execution.leaf,
            self.selectors,
            lambda table, index: _cell_name(table, dependencies.get(index)),
        )
        if leaf is None:
            return None
        return view, dependencies, replace(execution, leaf=leaf)

    def _amount(self, name: str, run: tuple, stated: StatedResult) -> Any:
        """The one amount of a run in the stated form: its value, True for a flat
        result, None if the reached formula has another form."""

        view, dependencies, execution = run
        expression = sc._parse_formula_expression(execution.leaf)
        # A band number is no amount, even where it equals a printed one.
        if expression is None or self.rules[name].get("dtype") not in _MONEY:
            return None

        def constant(node: ast.expr) -> float | None:
            if not isinstance(node, (ast.Name, ast.Constant)):
                return None
            value = sc._known_numeric_formula_value(
                node, execution.constant_environment
            )
            return None if value is None else float(value)

        amount = stated.amount(expression, constant, self._named, self._counts)
        if not amount:
            return None if amount is None else True
        given = sc._case_input_formula_environment(view) or {}
        value = given.get(amount, dependencies.get(amount))
        return None if type(value) is bool else value

    def _named(self, name: str, words: str) -> bool:
        """Whether two words of the name are printed, more than of any other amount."""

        shared = {
            other: shared_words(other, words)
            for other in {*self.declared, *self.imports}
            if other in self.imports or self.declared[other].get("dtype") in _MONEY
        }
        own = shared.pop(name, 0)
        return own >= 2 and own > max(shared.values(), default=0)

    def _counts(self, name: str, noun: str) -> bool:
        dtype = self.declared.get(name, {}).get("dtype")
        return dtype in ("Count", "Integer") and shared_words(name, noun) == 1

    def _every_version(self, name: str, cases: Iterable[dict[str, Any]]) -> bool:
        """Whether the cases run every version of each rule behind the result."""

        behind, found = [name], set()
        while behind:
            rule = self.declared.get(behind.pop())
            if rule is None or rule["name"] in found:
                continue
            found.add(rule["name"])
            behind += sc._FORMULA_IDENTIFIER.findall(sc._rule_formula_text(rule))
            versions = rule.get("versions")
            if not isinstance(versions, list) or len(versions) < 2:
                continue
            dated = _dated(versions, range(len(versions)))
            chosen = {sc._selected_temporal_version_indexes(dated, c) for c in cases}
            if chosen != {(index,) for index in range(len(versions))}:
                return False
        return True

    def formula_witnesses(
        self,
        branch: Any,
        *,
        rule_names: Iterable[str],
        asserted_by_rule: Mapping[str, Sequence[dict[str, Any]]],
        **reading: Any,
    ) -> set[tuple[str, str]]:
        """Witnesses of one source formula, under the original case's identity."""

        stated = stated_result(self.source, branch.start, branch.end)
        if stated is None:
            return set()
        interval = sc._formula_branch_interval(
            branch, extract_numeric_occurrences=reading["extract_numeric_occurrences"]
        )
        found: set[tuple[str, str]] = set()
        for name in rule_names:
            shown = []
            for case in asserted_by_rule.get(name, ()):
                run = self.run(name, case)
                amount = run and self._amount(name, run, stated)
                if amount is None or (
                    stated.kind in ("rate", "excess")
                    and interval is not None
                    and not sc._interval_contains(interval, float(amount))
                ):
                    continue
                view, dependencies, execution = run
                if sc._formula_branch_test_witnesses(
                    branch,
                    principal_rules=self.rules,
                    rule_names={name},
                    asserted_by_rule={name: [view]},
                    formula_environment=self.environment,
                    dependency_cache={id(view): dependencies},
                    execution_cache={(name, id(view)): execution},
                    **reading,
                ):
                    shown.append(case)
            if self._every_version(name, shown):
                found |= {(name, f"case:{id(case)}") for case in shown}
        return found

    def shows_boundary(
        self,
        branch: Any,
        boundary: Any,
        *,
        asserted_by_rule: Mapping[str, Sequence[dict[str, Any]]],
        principal_rule_paths: dict[str, set[tuple[str, ...]]],
        **reading: Any,
    ) -> bool:
        """Whether a run on the edge has the form of the clause that holds the edge."""

        edge = float(boundary.value)
        stated = self._owner(edge, reading["extract_numeric_occurrences"])
        if stated is None:
            return False
        for name in sc._rules_covering_branch(branch, principal_rule_paths):
            # The amount shows the edge of a printed minimum only in a rule that
            # gives this minimum in another case.
            if stated.kind == "edge" and not any(
                self._amount(name, run, StatedResult("flat", stated.numbers))
                for case in asserted_by_rule.get(name, ())
                if (run := self.run(name, case))
            ):
                continue
            shown = []
            for case in asserted_by_rule.get(name, ()):
                run = self.run(name, case)
                amount = run and self._amount(name, run, stated)
                if (
                    amount is not None
                    and (amount is True or math.isclose(float(amount), edge))
                    and sc._branch_boundary_test_witnesses(
                        branch,
                        boundary,
                        principal_rules=self.rules,
                        principal_rule_paths=principal_rule_paths,
                        asserted_by_rule={name: [run[0]]},
                        formula_environment=self.environment,
                        **reading,
                    )
                ):
                    shown.append(case)
            if shown and self._every_version(name, shown):
                return True
        return False

    def _owner(self, edge: float, extract: Any) -> StatedResult | None:
        """What the one clause that holds the edge states."""

        held, beside = [], []
        for start, end in clauses(self.source):
            text = self.source[start:end].strip()
            interval = sc._formula_branch_interval(
                SimpleNamespace(text=text), extract_numeric_occurrences=extract
            )
            if interval is None:
                continue
            for bound, holds in (
                (interval.lower, interval.lower_inclusive),
                (interval.upper, interval.upper_inclusive),
            ):
                if bound is not None and math.isclose(float(bound.value), edge):
                    (held if holds else beside).append((start, end))
        if len(held) == 1:
            return stated_result(self.source, *held[0])
        # "If the dues are less than $10, the dues shall be $10": on the edge the
        # amount itself is the result.
        if not held and len(beside) == 1:
            flat = stated_result(self.source, *beside[0])
            if flat is not None and (flat.kind, flat.numbers) == ("flat", (edge,)):
                return StatedResult("edge", flat.numbers)
        return None


def _replace_cells(
    text: str, tables: Collection[str], cell: Callable[[str, str], str | None]
) -> str | None:
    """Put ``cell(table, index)`` for each ``table[index]``; None if one has none."""

    tokens = sc._rulespec_formula_tokens(text)
    if tokens is None:
        return None if any(table in text for table in tables) else text
    parts, end = [], 0
    for table, bracket, index, close in zip(tokens, tokens[1:], tokens[2:], tokens[3:]):
        if table[1] not in tables or bracket[0] != "LBRACKET":
            continue
        name = cell(table[1], index[1]) if close[0] == "RBRACKET" else None
        if name is None:
            return None
        parts += [text[end : table[2]], name]
        end = close[3]
    return "".join(parts) + text[end:]


def _cell_name(table: str, band: object) -> str:
    return f"{table}__{band}"


def _dated_values(rule: Mapping[str, Any]) -> dict[int | None, Any] | None:
    """A numeric table's dated values: whole (None) and one entry for each band.

    None unless every version prints the same whole-number bands.
    """

    versions = rule.get("versions")
    if (
        rule.get("kind") != "parameter"
        or rule.get("rounding") is not None
        or not isinstance(versions, list)
        or not all(
            isinstance(v, dict) and isinstance(v.get("values"), dict) for v in versions
        )
        or len({frozenset(v["values"]) for v in versions}) != 1
        or not all(
            type(band) is int and band >= 0 and type(value) in (int, float)
            for version in versions
            for band, value in version["values"].items()
        )
    ):
        return None

    return {None: _dated(versions, [dict(v["values"]) for v in versions])} | {
        band: _dated(versions, [v["values"][band] for v in versions])
        for band in versions[0]["values"]
    }


def _dated(versions: Sequence[Mapping[str, Any]], values: Iterable[Any]) -> Any:
    return sc._TemporalFormulaValue(
        tuple(
            (
                str(version.get("effective_from") or "").strip(),
                str(version.get("effective_to") or "").strip(),
                value,
            )
            for version, value in zip(versions, values)
        ),
        tuple(() for _ in versions),
    )


def case_cell_reading(
    payload: Mapping[str, Any] | None,
    principal_rules: Mapping[str, dict[str, Any]],
    formula_environment: Mapping[str, Any],
    *,
    module: str | None,
    source: str,
    exports: Iterable[Any] = (),
    run_cases: Sequence[Any] | None,
    cases: Sequence[Any] | None,
) -> CaseCellReading | None:
    """The second reading of a module that has such a table or import.

    ``cases`` are ``run_cases``, the ones the engine ran, with typed values.
    """

    engine_passed = _ENGINE_PASSED_CASES.get()
    passed = {
        id(case)
        for run, case in zip(run_cases or (), cases or ())
        if id(run) in engine_passed
    }
    if not passed or not payload or not module:
        return None
    declared = [
        item
        for kind in ("rules", "inputs")
        for item in payload.get(kind) or ()
        if isinstance(item, dict) and isinstance(item.get("name"), str)
    ]
    names = [item["name"] for item in declared]
    selectors, constants = {}, {}
    for rule in declared:
        table, band = rule["name"], rule.get("indexed_by")
        if isinstance(band, list) and len(band) == 1:
            band = band[0]
        known = isinstance(band, str) and band in principal_rules
        values = _dated_values(rule) if known else None
        if values is not None and names.count(table) == 1:
            selectors[table] = band
            constants[table] = values.pop(None)
            constants |= {_cell_name(table, k): dated for k, dated in values.items()}
    taken = {*names, *formula_environment}
    imports = imported_amounts(payload, exports, principal_rules, taken)
    if not (selectors or imports) or taken & (constants.keys() - selectors.keys()):
        return None

    def fixed(table: str, index: str) -> str | None:
        # `table[band]` waits for a case; only `table[3]` has one cell for all.
        if index == selectors[table]:
            return f"{table}[{index}]"
        name = _cell_name(table, index)
        return name if name in constants else None

    rules = {}
    for name, rule in principal_rules.items():
        versions = []
        for version in rule.get("versions") or ():
            formula = version.get("formula") if isinstance(version, dict) else None
            text = _replace_cells(str(formula), selectors, fixed) if formula else None
            versions.append(version if text is None else {**version, "formula": text})
        rules[name] = {**rule, "versions": versions} if versions else rule
    environment = {**formula_environment, **constants}
    by_name = {
        item["name"]: item for item in declared if names.count(item["name"]) == 1
    }
    return CaseCellReading(
        module, source, rules, by_name, environment, selectors, passed, imports
    )
