"""The two "(or, if greater, earned income)" definitions of the yearly earned income amounts.

They stand in the same words in Rev. Proc. 2025-32, § 4.06, for 2026 and in
Rev. Proc. 2026-35, § 3.06, for 2027.

Each definition says when an income meets an amount that the section prints in one
row for joint returns and one for all other filing statuses. The exception-pair
check takes the definition as shown only for this one form, in both columns:

- the output is one comparison of ``max(adjusted_gross_income, earned_income)`` with
  the column's own amount, with the definition's operator and nothing else;
- the amount is looked up by the number of children, three or more counted as three,
  in a table by that number alone whose four cells are the four printed ones;
- no income and no number of children is a rule of the module;
- two cases that differ in one input show the earned income deciding.

Any other form stays refused, also a right one. No other section can pass here, and
these two only with the exact text whose fingerprint stands below.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Mapping, Sequence
from datetime import date
from itertools import combinations
from typing import Any, NamedTuple

from . import source_completeness as sc
from .reviewed_alternative_lists import text_sha256

_EARNED_INCOME = "us:statutes/26/32/c/2#earned_income"
_FACTS = ("adjusted_gross_income", "earned_income", "qualifying_child_count")
# An input by the plain address of its module: no file ending and no "." for a folder.
_INPUT = re.compile(
    r"([a-z]{2}(?:-[a-z0-9]+)*:[a-zA-Z0-9][\w.-]*(?:/[a-zA-Z0-9][\w.-]*)*)#input\.\w+",
    re.ASCII,
)


class _Section(NamedTuple):
    """One yearly section: its address, its file, its year and the SHA-256 of its text."""

    path: str
    module: str
    year: str
    text_sha256: str


SECTIONS = (
    _Section(
        "us/guidance/irs/rev-proc-2025-32/section-4.06",
        "us:policies/irs/rev-proc-2025-32/section-4/06#",
        "2026",
        "ea0bfa0fd375ee0a6767156bb0f2990531727412792a150b47fa2c37dc966c45",
    ),
    _Section(
        "us/guidance/irs/rev-proc-2026-35/section-3.06",
        "us:policies/irs/rev-proc-2026-35/section-3/06#",
        "2027",
        "71e684eabc6778c75d08a1d84c285fe89f77fbe0e2f8b57a0d90c96bc3b0b74b",
    ),
)
_COLUMNS = {"joint": "Married Filing Jointly", "other": "All other filing statuses"}
# The sentence, the row's label, the output's word, and whether the amount itself counts.
_DEFINITIONS = {
    'The "threshold phaseout amount" is the amount of adjusted gross income (or, if '
    "greater, earned income) above which the maximum amount of the credit begins to "
    "phase out.": ("threshold", "begun", False),
    'The "completed phaseout amount" is the amount of adjusted gross income (or, if '
    "greater, earned income) at or above which no credit is allowed.": (
        "completed",
        "complete",
        True,
    ),
}


def definitions_left(
    missing: Sequence[Any],
    *,
    notes: dict[Any, str],
    source_text: str,
    corpus_citation_path: str,
    payload: Mapping[str, Any],
    cases: Sequence[dict[str, Any]],
) -> tuple[Any, ...]:
    """The conditions that still need a pair, each definition with what it lacks.

    ``source_text`` is the stored text as it is, with any blank before and after it.
    """

    here = (corpus_citation_path, text_sha256(source_text))
    section = next((s for s in SECTIONS if (s.path, s.text_sha256) == here), None)
    if section is None:
        return tuple(missing)
    left = []
    for branch in missing:
        text = sc._collapse_text(sc._strip_source_clause_marker(branch.text))
        if branch.path != ("1",) or text not in _DEFINITIONS:
            left.append(branch)
            continue
        for column in _COLUMNS:
            lack = _lack(text, column, section, source_text, payload, cases)
            if lack:
                left.append(branch)
                notes[branch] = f" For that definition, {lack}."
                break
    return tuple(left)


def _lack(
    sentence: str,
    column: str,
    section: _Section,
    source_text: str,
    payload: Mapping[str, Any],
    cases: Sequence[dict[str, Any]],
) -> str:
    """What one column lacks, or nothing."""

    word, verb, itself = _DEFINITIONS[sentence]
    output = f"eitc_printed_phaseout_{verb}_{column}"
    amount = f"eitc_printed_{word}_phaseout_amount_{column}"
    table = f"eitc_{word}_phaseout_amounts_{column}"
    imports = [str(item).strip() for item in payload.get("imports") or ()]
    imported = _EARNED_INCOME in imports
    rules = [rule for rule in payload.get("rules") or () if isinstance(rule, dict)]
    taken = [rule.get("name") for rule in rules]
    for fact in _FACTS:
        spoken = [item for item in imports if re.search(rf"\b{fact}\b", item)]
        if fact in taken or spoken not in (
            [],
            [_EARNED_INCOME] if fact == "earned_income" else [],
        ):
            return (
                f"`{fact}` must be a local input, or for earned income the import "
                f"`{_EARNED_INCOME}`, and never a rule of this module"
            )
    sign, turned = (">=", "<=") if itself else (">", "<")
    greater = (
        "max(adjusted_gross_income, earned_income)",
        "max(earned_income, adjusted_gross_income)",
    )
    form = f"{greater[0]} {sign} {amount}"
    rule = _only(rules, output, "derived", "Judgment")
    if not _is_one_of(
        rule,
        (
            *(f"{m} {sign} {amount}" for m in greater),
            f"{amount} {turned} {greater[0]}",
            f"{amount} {turned} {greater[1]}",
        ),
        section.year,
    ):
        return f"`{output}` must be exactly `{form}`, in one version"
    if not any(
        citation == section.path and sentence in sc._collapse_text(excerpt)
        for _path, citation, excerpt in sc._rule_source_excerpt_atoms(rule)
    ):
        return f"`{output}` must quote the whole sentence in its proof"
    lookup = f"{table}[min(qualifying_child_count, 3)]"
    if not _is_one_of(
        _only(rules, amount, "derived", "Money"),
        (lookup, f"{table}[min(3, qualifying_child_count)]"),
        section.year,
    ):
        return f"`{amount}` must be exactly `{lookup}`, in one version"
    printed = _printed_cells(source_text, word, column)
    parameter = _only(rules, table, "parameter", "Money")
    index = "qualifying_child_count"
    cells = _version(parameter, section.year).get("values")
    if (
        printed is None
        or parameter.get("indexed_by") not in (index, [index])
        or not isinstance(cells, dict)
        # Keys 0 and "0" would be two cells, and only one of them would be compared.
        or len(cells) != len(printed)
        # A decimal is rounded when the file is loaded, so it may not be what stands there.
        or any(type(cell) is not int for cell in cells.values())
        or {str(key): cell for key, cell in cells.items()}
        != {str(key): cell for key, cell in printed.items()}
    ):
        return (
            f"`{table}` must hold the four printed amounts of its row for 0 to 3, as "
            f"whole numbers and by `{index}` alone"
        )
    if not any(
        _shows_earned_income(pair, output, printed, itself, imported, section)
        for pair in combinations(cases, 2)
    ):
        return (
            f"two cases for the whole tax year {section.year} must assert `{output}` and "
            "differ in earned income alone, with an adjusted gross income that doesn't meet the amount: once "
            "with earned income below the adjusted gross income, and once with earned "
            "income above it that meets the amount"
        )
    return ""


def _only(rules: Sequence[dict[str, Any]], name: str, kind: str, dtype: str) -> Any:
    found = [rule for rule in rules if rule.get("name") == name]
    if len(found) == 1 and (found[0].get("kind"), found[0].get("dtype")) == (
        kind,
        dtype,
    ):
        return found[0]
    return {}


def _version(rule: Mapping[str, Any], year: str) -> Mapping[str, Any]:
    versions = rule.get("versions")
    if isinstance(versions, list) and len(versions) == 1:
        only = versions[0]
        if isinstance(only, dict) and (
            str(only.get("effective_from")),
            str(only.get("effective_to")),
        ) == (f"{year}-01-01", f"{year}-12-31"):
            return only
    return {}


def _is_one_of(rule: Mapping[str, Any], forms: Sequence[str], year: str) -> bool:
    text = sc._mask_formula_comments(str(_version(rule, year).get("formula") or ""))
    parsed = sc._parse_formula_expression(text)
    return parsed is not None and ast.dump(parsed) in {
        ast.dump(ast.parse(form, mode="eval").body) for form in forms
    }


def _printed_cells(text: str, word: str, column: str) -> dict[int, Any] | None:
    """The four amounts of one printed row, by the number of children.

    Both tables print one, two, three or more and no children, in this order.
    """

    lines = [" ".join(line.split()) for line in text.splitlines()]
    label = f"{word.capitalize()} Phaseout Amount ({_COLUMNS[column]})"
    rows = [
        found
        for line in lines
        if (
            found := re.fullmatch(
                re.escape(label) + r"((?: \$\d{1,3}(?:,\d{3})*){4})", line
            )
        )
    ]
    if len(rows) != 1:
        return None
    amounts = [int(cell[1:].replace(",", "")) for cell in rows[0][1].split()]
    return dict(zip((1, 2, 3, 0), amounts))


def _is_the_year(period: Any, year: str) -> bool:
    """Whether a case's period is the whole tax year of the section.

    It has these three fields, the dates written as YYYY-MM-DD, and may have a name.
    A year alone is none: the validator refuses it.
    """

    return isinstance(period, dict) and {
        str(key): str(value) for key, value in period.items() if key != "name"
    } == {
        "period_kind": "tax_year",
        "start": f"{year}-01-01",
        "end": f"{year}-12-31",
    }


def _same(left: Any, right: Any) -> bool:
    """Whether two values are written alike.

    The engine takes "holds" and "true" for equal, and Python takes false and 0.
    """

    return repr(left) == repr(right)


def _shows_earned_income(
    pair: tuple[dict[str, Any], dict[str, Any]],
    output: str,
    printed: Mapping[int, Any],
    itself: bool,
    imported: bool,
    section: _Section,
) -> bool:
    """Whether one input moves the earned income over the amount, and only that."""

    if (
        any(
            case.get("tables")
            or not isinstance(case.get("output"), dict)
            or not _is_the_year(case.get("period"), section.year)
            for case in pair
        )
        or not _same(*(sorted(case["period"].items()) for case in pair))
        or not sc._cases_differ_by_one_input(*pair)
        or not sc._cases_have_same_output_keys(*pair)
    ):
        return False
    results = [
        sc._boolean_value(case["output"].get(section.module + output)) for case in pair
    ]
    if set(results) != {True, False}:
        return False
    met, unmet = pair[results.index(True)], pair[results.index(False)]
    changed = [
        key
        for key, value in met["input"].items()
        if not _same(value, unmet["input"][key])
    ]
    if len(changed) != 1:
        return False
    adjusted, earned, children = (
        [
            sc._rulespec_runtime_decimal(
                case["input"].get(f"{section.module}input.{fact}")
            )
            for case in (met, unmet)
        ]
        for fact in _FACTS
    )
    if (
        None in (*adjusted, *children)
        or adjusted[0] != adjusted[1]
        or children[0] != children[1]
        or children[0] < 0
        or children[0] != int(children[0])
    ):
        return False
    limit = printed[min(int(children[0]), 3)]

    def meets(income: Any) -> bool:
        return income > limit or (itself and income == limit)

    if meets(adjusted[0]):
        return False
    if imported:
        # It has no value here. The adjusted gross income doesn't meet the amount, so
        # the true result says that the earned income does, and is the greater one;
        # the false result says that it doesn't.
        found = _INPUT.fullmatch(str(changed[0]))
        return (
            found is not None
            and not found[1].endswith(".yaml")
            and f"{found[1]}#".casefold() != section.module
            # The validator takes a date and its text for equal, so that is no change.
            and not any(isinstance(case["input"][changed[0]], date) for case in pair)
            and not any(
                re.search(r"\bearned_income\b", str(key)) for key in met["input"]
            )
        )
    return None not in earned and meets(earned[0]) and earned[1] < adjusted[1]
