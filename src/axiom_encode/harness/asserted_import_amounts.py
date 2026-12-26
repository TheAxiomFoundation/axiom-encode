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


def with_asserted_amounts(
    case: dict[str, Any], imports: Mapping[str, str]
) -> dict[str, Any]:
    """A copy of the case in which each asserted imported amount is an input."""

    given = sc._case_input_formula_environment(case)
    if given is None:
        return dict(case)
    asserted = {
        target: case["output"][target]
        for name, target in imports.items()
        if name not in given and type(case["output"].get(target)) in (int, float)
    }
    return {**case, "input": {**case["input"], **asserted}}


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
