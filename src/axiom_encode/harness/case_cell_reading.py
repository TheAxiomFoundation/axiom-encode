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
import re
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from . import source_completeness as sc
from .asserted_import_amounts import imported_amounts, with_asserted_amounts

_ENGINE_PASSED_CASES: contextvars.ContextVar[frozenset[int]] = contextvars.ContextVar(
    "engine_passed_cases", default=frozenset()
)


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
    rules: dict[str, dict[str, Any]]
    environment: dict[str, Any]
    selectors: Mapping[str, str]  # table name -> its band selector
    passed: Collection[int]
    imports: Mapping[str, str]  # name -> exact target of an imported amount
    _runs: dict[tuple[str, int], tuple | None] = field(default_factory=dict)
    _views: dict[int, tuple[dict[str, Any], dict[str, Any]]] = field(
        default_factory=dict
    )

    def run(self, name: str, case: dict[str, Any]) -> tuple | None:
        """``(case view, asserted dependencies, execution)`` of one proven run."""

        key = (name, id(case))
        if key not in self._runs:
            self._runs[key] = self._run(name, case) if id(case) in self.passed else None
        return self._runs[key]

    def _view(self, case: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        """The case as this reading sees it, and its asserted dependencies."""

        if id(case) not in self._views:
            view = with_asserted_amounts(case, self.imports)
            self._views[id(case)] = (
                view,
                sc._case_asserted_dependency_environment(
                    self.rules, view, formula_environment=self.environment
                ),
            )
        return self._views[id(case)]

    def _run(self, name: str, case: dict[str, Any]) -> tuple | None:
        view, dependencies = self._view(case)
        execution = sc._case_formula_execution(
            self.rules[name],
            view,
            formula_environment=self.environment,
            dependency_environment=dependencies,
        )
        if execution is None:
            return None
        value = sc._formula_execution_runtime_value(execution)
        # One listed result makes the engine read a row for every result.
        expected = sc._test_case_asserted_output_value(
            case, name, principal_rules=self.rules
        )
        if (
            value is sc._UNRESOLVED_CONDITION_VALUE
            or not sc._asserted_formula_runtime_values_equal(
                self.rules[name], value, expected
            )
        ):
            return None

        def cell(table: str, index: str) -> str | None:
            band = dependencies.get(index)
            return _cell_name(table, band) if type(band) is int else None

        leaf = _replace_cells(execution.leaf, self.selectors, cell)
        if leaf is None:
            return None
        return view, dependencies, replace(execution, leaf=leaf)

    def formula_witnesses(
        self,
        branch: Any,
        *,
        rule_names: Iterable[str],
        asserted_by_rule: Mapping[str, Sequence[dict[str, Any]]],
        **reading: Any,
    ) -> set[tuple[str, str]]:
        """Witnesses of one source formula, under the original case's identity."""

        # The split of one item among classes has an owner with its own evidence.
        if sc.allocation_subject(branch.text):
            return set()
        extract = reading["extract_numeric_occurrences"]
        printed = sc._formula_branch_computation_occurrences(
            branch,
            interval=sc._formula_branch_interval(
                branch, extract_numeric_occurrences=extract
            ),
            extract_numeric_occurrences=extract,
        )
        rates = {float(o.value) for o in printed if o.has_rate_context}
        numbers: list[set[float]] = []
        end = -1
        # Without a percentage, a limit such as "less than $10" may be the result.
        for o in sorted(
            printed if rates else extract(branch.text), key=lambda o: (o.start, -o.end)
        ):
            if o.start >= end:
                numbers.append(set())
            numbers[-1].add(float(o.value))
            end = max(end, o.end)
        found: set[tuple[str, str]] = set()
        for name in rule_names:
            for case in asserted_by_rule.get(name, ()):
                run = self.run(name, case)
                if run is None:
                    continue
                view, dependencies, execution = run
                if not _is_printed_arithmetic(
                    execution, branch.computation_text, rates, list(numbers)
                ):
                    continue
                found.update(
                    (rule, witness.replace(f"case:{id(view)}", f"case:{id(case)}"))
                    for rule, witness in sc._formula_branch_test_witnesses(
                        branch,
                        principal_rules=self.rules,
                        rule_names={name},
                        asserted_by_rule={name: [view]},
                        formula_environment=self.environment,
                        dependency_cache={id(view): dependencies},
                        execution_cache={(name, id(view)): execution},
                        **reading,
                    )
                )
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
        """Whether a proven run stands on the boundary and turns on it."""

        views = {
            name: [
                run[0]
                for case in asserted_by_rule.get(name, ())
                if (run := self.run(name, case))
            ]
            for name in sc._rules_covering_branch(branch, principal_rule_paths)
        }
        return any(views.values()) and bool(
            sc._branch_boundary_test_witnesses(
                branch,
                boundary,
                principal_rules=self.rules,
                principal_rule_paths=principal_rule_paths,
                asserted_by_rule=views,
                formula_environment=self.environment,
                **reading,
            )
        )


def _is_printed_arithmetic(
    execution: Any, text: str, rates: set[float], numbers: list[set[float]]
) -> bool:
    """Whether the reached result holds nothing that the clause doesn't print.

    Each number stands in the clause, as often as it is used, and an addition or
    a division is named there. A percentage is a factor of one amount, used once.
    ``numbers`` holds the readings of each printed number.
    """

    leaf, constants = execution.leaf, execution.constant_environment
    expression = sc._parse_formula_expression(leaf)
    if expression is None:
        return False
    called = {id(n.func) for n in ast.walk(expression) if isinstance(n, ast.Call)}
    amounts = 0
    for node in ast.walk(expression):
        if not isinstance(node, (ast.Name, ast.Constant)) or id(node) in called:
            continue
        value = sc._known_numeric_formula_value(node, constants)
        if value is None:
            amounts += 1
        elif value != 0:
            same = [n for n in numbers if any(math.isclose(v, value) for v in n)]
            if not same:
                return False
            numbers.remove(same[0])
    named = sc._formula_operation_kinds(text) | {"multiply"}
    if re.search(r"\bexcess\b", text, flags=re.IGNORECASE):
        named.add("subtract")
    return sc._formula_ast_operation_kinds(leaf) <= named and (
        not rates
        or amounts == 1
        and all(sc._formula_has_numeric_factor(leaf, constants, r) for r in rates)
    )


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

    def dated(read: Callable[[dict[int, Any]], Any]) -> Any:
        return sc._TemporalFormulaValue(
            tuple(
                (
                    str(version.get("effective_from") or "").strip(),
                    str(version.get("effective_to") or "").strip(),
                    read(version["values"]),
                )
                for version in versions
            ),
            tuple(() for _ in versions),
        )

    return {None: dated(dict)} | {
        band: dated(lambda values, band=band: values[band])
        for band in versions[0]["values"]
    }


def case_cell_reading(
    payload: Mapping[str, Any] | None,
    principal_rules: Mapping[str, dict[str, Any]],
    formula_environment: Mapping[str, Any],
    *,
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
    if not passed or not payload:
        return None
    declared = [
        item
        for kind in ("rules", "inputs")
        for item in payload.get(kind) or ()
        if isinstance(item, dict)
    ]
    names = [item.get("name") for item in declared]
    selectors, constants = {}, {}
    for rule in declared:
        table, band = rule.get("name"), rule.get("indexed_by")
        values = _dated_values(rule) if band in principal_rules else None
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
    return CaseCellReading(rules, environment, selectors, passed, imports)
