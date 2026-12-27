"""Compare outputs by household size with the columns of a proven printed table.

The module's own formulas are worked out for each printed size and for two sizes
above the last row, at the start date of the table. An output that can't be
worked out from the household size and one table alone is left alone.
"""

from __future__ import annotations

import re
from decimal import Decimal

from axiom_encode.checks import ValidationIssue

from . import source_completeness as sc


def _amounts(row):
    return tuple(
        Decimal(cell[1:].replace(",", ""))
        for cell in re.findall(sc._PRINTED_SIZE_TABLE_AMOUNT, row)
    )


def _rated(label):
    return set(re.findall(r"(\d+(?:\.\d+)?)%", label))


def _said(text, labels):
    """The columns that a text may mean: by a percentage, and by a word."""
    # A number is read whole: the 130 of `$2,130` is no percentage.
    tokens = re.findall(r"[a-z]+|\d+(?:[.,]\d+)*", text.lower())
    words = {
        "Net": "net" in tokens,
        "Gross": "gross" in tokens,
        # The programme has the word "food" in its name too, and a State a plan.
        "Thrifty": "thrifty" in tokens or "food plan" in " ".join(tokens),
    }
    rated, named = set(), set()
    for column, label in enumerate(labels):
        if set(tokens) & _rated(label):
            rated.add(column)
        # The heading of the gross columns may stand over further ones, of which
        # only the percentage is printed.
        if any(
            said and (word in label or (word == "Gross" and "Maximum" not in label))
            for word, said in words.items()
        ):
            named.add(column)
    return rated, named


def _readings(payload, columns):
    """Each table that holds a printed column, and each output that gives it.

    Yields the rule, the column and, for an output, its amounts for one and two
    members above the last printed row.
    """
    rules = [rule for rule in payload["rules"] if isinstance(rule.get("name"), str)]
    for table in rules:
        size = table.get("indexed_by")
        if not isinstance(size, str):
            continue
        # A household size that the module works out is given like an input.
        others = {rule["name"]: rule for rule in rules if rule["name"] != size}
        for version in sc._rule_version_mappings(table):
            values = sc._rule_version_size_table(version)
            if values not in columns:
                continue
            column = columns.index(values)
            yield table, column, ()
            # No other table is given, so what also reads another one has no value.
            environment = {table["name"]: dict(enumerate(values, 1))}
            period = sc._rule_version_start(version)
            given = [
                sc._case_dependency_environment(
                    others,
                    {"period": period, "input": {size: members}},
                    formula_environment=environment,
                    require_asserted_value=False,
                )
                for members in range(1, len(values) + 3)
            ]
            for name, rule in others.items():
                amounts = tuple(
                    sc._rulespec_runtime_decimal(outputs.get(name)) for outputs in given
                )
                if amounts[:-2] == values:
                    yield rule, column, amounts[-2:]


def _problems(payload, citation, labels, columns, steps):
    readings = []
    for rule, column, above in _readings(payload, columns):
        rated, named = _said(rule["name"], labels)
        # In a name a percentage says more than a word: `gross_income_limit_130`.
        says = rated or named
        # The name of a table shows nothing about what an output gives.
        other = says if above and column not in says else set()
        readings.append((rule, column, above, other))
    # What another rule goes on with may be a part of the calculation.
    used = set().union(
        *(
            sc._formula_read_names(sc._rule_formula_text(rule))
            for rule in payload["rules"]
        )
    )
    for rule, column, above, other in readings:
        name, label = rule["name"], labels[column]
        quoted = set().union(
            *(
                said
                for path, excerpt in sc._rule_source_excerpts(rule)
                if path == citation
                for said in _said(excerpt, labels)
            )
        )
        # One name can be odd. Two that each say the other's column can't.
        swapped = [
            f"{second['name']} reads {labels[i]}"
            for second, i, _, says in readings
            if i in other and column in says
        ]
        if quoted and column not in quoted:
            said = " or ".join(labels[i] for i in sorted(quoted))
            yield f"{name} quotes {said} but reads {label}."
        elif swapped:
            yield (
                f"{name} reads {label} and {swapped[0]}, and each names the column "
                "of the other."
            )
        elif steps and name not in used:
            last, step, size = columns[column][-1], steps[column], len(columns[column])
            for more, amount in enumerate(above, 1):
                # At the last amount or below, the output leaves the step out.
                if amount is not None and last < amount != last + more * step:
                    yield (
                        f"{name} gives {amount:f} for a household of {size + more}. "
                        f"{label} prints {last} for {size} and {step} for each "
                        "additional member."
                    )
                    break


def printed_table_issues(payload, citation):
    """Use the same page, row and amount proofs as heading-star recognition."""
    for text in sorted(sc._PROVEN_PRINTED_SIZE_TABLES.get()):
        table = sc._PRINTED_SIZE_TABLE.fullmatch(text)
        readings = [
            re.findall(pattern, table["headings"])
            for pattern in sc._PRINTED_SIZE_TABLE_LABEL_READINGS
        ]
        # The net limit is 100% of the poverty line. A reading that gives it the
        # percentage of its neighbour has cut the headings in the wrong places.
        readings = [
            labels
            for labels in readings
            if not any("Net" in label and _rated(label) - {"100"} for label in labels)
        ] or readings
        labels = [
            " / ".join(dict.fromkeys(pair)) for pair in zip(*readings, strict=True)
        ]
        rows = re.split(r"\s+(?=\d)", table["rows"])[1:]
        columns = list(zip(*map(_amounts, rows), strict=True))
        steps = _amounts(table["further"] or "")
        for problem in _problems(payload, citation, labels, columns, steps):
            yield ValidationIssue(
                f"[complete-source-unit:structure] {problem}",
                check=sc.CHECK_STRUCTURE_BRANCH_UNENCODED,
            )
