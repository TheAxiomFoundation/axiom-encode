"""Give a companion case the imported amount that it asserts.

No case can set an amount of another module, so the formula and boundary checks
had no value for it. A case can assert it, under the exact target that the module
imports, and the engine then compares the asserted amount with its own. In that
one case the second reading (``case_cell_reading``) uses the asserted amount.
"""

from __future__ import annotations

import contextlib
from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import Any

import yaml

from . import source_completeness as sc

_AMOUNT_DTYPES = frozenset({"Money", "Decimal", "Rate", "Count", "Integer"})


def exact_case(
    case: dict[str, Any], module: str, imports: Mapping[str, str]
) -> dict[str, Any] | None:
    """The case with nothing but the module's own targets and its imported amounts.

    Names alone can't tell a local input from another module's input or result, so
    every other target goes out. An amount that is both an own input and an import
    can't be told apart, and a case that lists results reads its inputs from rows;
    neither is read at all.
    """

    given, asserted = case.get("input"), case.get("output")
    if (
        not isinstance(given, dict)
        or not isinstance(asserted, dict)
        or case.get("tables") is not None
        or any(isinstance(value, list) for value in asserted.values())
    ):
        return None
    own = {
        str(key): value
        for key, value in given.items()
        if str(key).startswith(f"{module}#input.")
    }
    names = {key.rpartition("#input.")[2] for key in own}
    amounts = {
        target: asserted[target]
        for target in imports.values()
        if type(asserted.get(target)) in (int, float)
    }
    if names & {target.rpartition("#")[2] for target in amounts}:
        return None
    results = {
        key: value
        for key, value in asserted.items()
        if str(key).startswith(f"{module}#")
    }
    return {**case, "input": {**own, **amounts}, "output": results}


def imported_amounts(
    payload: Mapping[str, Any],
    exports: Iterable[Any],
    rules: Mapping[str, dict[str, Any]],
    taken: Collection[str],
) -> dict[str, str]:
    """Name and exact target of each amount that the module may take this way."""

    return {
        export.export_name: export.import_uri
        for export in exports
        if export.export_name not in taken
        and _is_imported_amount(export, payload["imports"], rules)
    }


def _is_imported_amount(
    export: Any, imports: Sequence[str], rules: Mapping[str, dict[str, Any]]
) -> bool:
    """Whether the module imports, by exact target, a derived rule's amount."""

    name = export.export_name
    if (
        export.import_uri != export.canonical_target
        or [str(item).rpartition("#")[2] for item in imports].count(name) != 1
    ):
        return False
    with contextlib.suppress(yaml.YAMLError, AttributeError, TypeError):
        declared = [
            rule
            for rule in yaml.safe_load(export.content)["rules"]
            if rule.get("name") == name
        ]
        readers = {
            rule.get("entity")
            for rule in rules.values()
            if name in sc._FORMULA_IDENTIFIER.findall(sc._rule_formula_text(rule))
        }
        return [
            (
                rule.get("kind"),
                rule.get("dtype") in _AMOUNT_DTYPES,
                {rule.get("entity")},
            )
            for rule in declared
        ] == [("derived", True, readers)]
    return False
