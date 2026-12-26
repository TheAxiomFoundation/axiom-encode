"""Ask for a case above a printed row that stands for every larger count.

"6+ Members $308" gives one amount for six members and for every larger
household. A module can stop at six, so a companion case has to go beyond: a
count above six, in a case that asserts the row's amount. If no case asserts the
amount itself, any case with a larger count will do. A module whose cases give no
count at all (it imports the size, or derives it) is left alone.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Any

from axiom_encode.checks import ValidationIssue

from . import source_completeness as sc

_ROW_AMOUNT = re.compile(
    r"\s{0,2}(?P<unit>[A-Za-z]+)\s+(?:=\s*)?[$€£][ ]?(?P<amount>\d[\d,]*(?:\.\d+)?)"
)
_COUNT_NAME = re.compile(
    r"size|count|number|member|person|people|child|adult|individual|participant"
)
_COUNT_DTYPES = frozenset({"integer", "int", "count"})
# A number of another type counts by its name ("household_size", a Decimal).
_NO_COUNT_DTYPES = frozenset({"money", "rate", "percentage", "boolean", "judgment"})


def _givens(case: Mapping[str, Any]) -> Iterator[Mapping[str, Any]]:
    """The inputs of a case, and those of each row of its tables."""

    tables = case.get("tables")
    rows = (
        row
        for table in (tables.values() if isinstance(tables, dict) else ())
        for row in (table if isinstance(table, list) else ())
    )
    yield from (
        given for given in (case.get("input"), *rows) if isinstance(given, dict)
    )


def _counts(
    case: Mapping[str, Any], declarations: Mapping[str, Mapping[str, Any]]
) -> list[float]:
    """The counts that a case gives: inputs that count, and rows of relations."""

    counts: list[float] = []
    for given in _givens(case):
        for key, value in given.items():
            name = str(key).rsplit("#", 1)[-1].rsplit(".", 1)[-1]
            if isinstance(value, list):
                counts.append(len(value))
            elif isinstance(value, int | float) and not isinstance(value, bool):
                dtype = str((declarations.get(name) or {}).get("dtype") or "").lower()
                if dtype in _COUNT_DTYPES or (
                    dtype not in _NO_COUNT_DTYPES and _COUNT_NAME.search(name)
                ):
                    counts.append(value)
    return counts


def _asserts(case: Mapping[str, Any], amount: float) -> bool:
    outputs = case.get("output")
    values = outputs.values() if isinstance(outputs, dict) else ()
    return any(
        isinstance(item, int | float)
        and not isinstance(item, bool)
        and abs(item - amount) < 0.005
        for value in values
        for item in (value if isinstance(value, list) else (value,))
    )


def open_ended_row_issues(
    boundary_branches: Iterable[Any],
    *,
    branches: Sequence[Any],
    asserted_by_rule: Mapping[str, Sequence[Mapping[str, Any]]],
    declarations: Mapping[str, Mapping[str, Any]],
    corpus_citation_path: str,
) -> Iterator[ValidationIssue]:
    """Yield a finding for each open-ended row without a case above its count.

    Only where the plus of such a row is no addition (`_or_more_plus_spans`).
    Elsewhere the row asks for a formula, as before.
    """

    cases = {id(case): case for held in asserted_by_rule.values() for case in held}
    counted = [
        (case, counts)
        for case in cases.values()
        if (counts := _counts(case, declarations))
    ]
    if not counted:
        return
    for branch in boundary_branches:
        text = sc._source_branch_direct_text(branch, branches=branches)
        no_addition = set(sc._or_more_plus_spans(text))
        for label in sc._COUNT_OR_MORE_PLUS.finditer(text):
            row = _ROW_AMOUNT.match(text, label.end())
            if (
                label["label"] is not None
                or row is None
                or label.span("plus") not in no_addition
            ):
                continue
            count = int(label["count"])
            amount = float(row["amount"].replace(",", ""))
            stating = [held for held in counted if _asserts(held[0], amount)]
            if any(max(counts) > count for _case, counts in stating or counted):
                continue
            printed = " ".join(text[label.start() : row.end()].split())
            yield ValidationIssue(
                "[complete-source-unit:tests] Companion tests stop at the last printed "
                f"row: `{printed}` holds for every count from {count} up, and no case "
                f"goes above {count}. Add a case with {count + 1} that asserts the "
                "same amount, and let the formula read every larger count as "
                f"{count} (such as `min(size, {count})`).",
                check=sc.CHECK_TESTS_BOUNDARY_UNEXERCISED,
                subject=sc._branch_subject(corpus_citation_path, branch),
                expected=f"case above {count} {row['unit']}",
                found=f"no case above {count}",
                evidence=printed,
            )
