"""Check direct lookups against the columns of a proven household-size table."""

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


def _links(text, labels):
    """Keep both possible owners of a percentage-adjacent heading."""
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    tokens = set(re.findall(r"[a-z]+|\d+(?:\.\d+)?", text.lower()))
    words = tokens & {"net", "gross", "food", "thrifty", "plan"}
    rates = {
        i
        for i, label in enumerate(labels)
        if tokens.intersection(re.findall(r"(\d+(?:\.\d+)?)%", label))
    }
    named = {
        i for i, label in enumerate(labels) if words.intersection(label.lower().split())
    }
    # A printed percentage can distinguish two readings of the same income label.
    return (rates & named) or rates or named


def _column_problem(rule, parameter, column, labels, require_link, citation):
    name = rule["name"]
    for owner in (rule, parameter):
        quoted = {
            i
            for path, excerpt in sc._rule_source_excerpts(owner)
            if path == citation
            for i in _links(excerpt, labels)
        }
        if quoted:
            # A broad quotation spanning several columns establishes no contradiction.
            if column in quoted:
                return
            return f"{name} quotes {' or '.join(labels[i] for i in sorted(quoted))} but reads {labels[column]}."
    if not require_link:
        return
    named = _links(name, labels)
    if not named:
        named = _links(parameter["name"], labels)
    if named:
        if column not in named:
            return f"{name} names {' or '.join(labels[i] for i in sorted(named))} but reads {labels[column]}."
        return
    # A wider income limit identifies the higher of two adjacent gross rates.
    gross = _links("gross", labels)
    if (
        {"wider", "higher", "expanded"} & set(name.lower().split("_"))
        and column in gross
        and len(gross) == 2
    ):
        rates = {
            i: re.search(sc._PRINTED_SIZE_TABLE_PERCENTAGE, labels[i]) for i in gross
        }
        if all(rates.values()) and column == max(
            gross, key=lambda i: Decimal(rates[i][0].split("%")[0])
        ):
            return
    return f"Name or quote the printed column {labels[column]} for {name}."


def _lookups(rules, columns):
    """Bind only a single direct lookup, optionally extended above the last row."""
    rules = [rule for rule in rules if isinstance(rule.get("name"), str)]
    tables = {}
    for rule in rules:
        versions = sc._rule_version_mappings(rule)
        if rule.get("kind") == "parameter" and len(versions) == 1:
            values = sc._rule_version_size_table(versions[0])
            if values in columns:
                tables[rule["name"]] = (rule, columns.index(values))
    for rule in rules:
        versions = sc._rule_version_mappings(rule)
        if rule.get("kind") != "derived" or len(versions) != 1:
            continue
        formula = "".join(str(versions[0].get("formula", "")).split())
        match = (
            sc._SIZE_TABLE_LOOKUP_FORMULA.fullmatch(formula)
            or re.fullmatch(r"(?P<table>\w+)\[(?P<size>\w+)\]", formula)
            or re.fullmatch(
                r"if(?P<size>\w+)<=(?P<largest>\w+):(?P<table>\w+)\[(?P=size)\]"
                r"else:(?P=table)\[(?P=largest)\]\+\w+",
                formula,
            )
        )
        if match and match["table"] in tables:
            parameter, index = tables[match["table"]]
            if parameter.get("indexed_by") == match["size"]:
                yield rule, parameter, index, match["size"]


def printed_table_issues(payload, cases, citation):
    """Use the same page, row and amount proofs as heading-star recognition."""
    for text in sorted(sc._PROVEN_PRINTED_SIZE_TABLES.get()):
        table = sc._PRINTED_SIZE_TABLE.fullmatch(text)
        readings = [
            re.findall(pattern, table["headings"])
            for pattern in sc._PRINTED_SIZE_TABLE_LABEL_READINGS
        ]
        if any(len(set(labels)) != len(labels) for labels in readings):
            continue
        labels = [
            " / ".join(dict.fromkeys(pair)) for pair in zip(*readings, strict=True)
        ]
        rows = re.split(r"\s+(?=\d)", table["rows"])[1:]
        columns = list(zip(*map(_amounts, rows), strict=True))
        steps = _amounts(table["further"] or "")
        lookups = list(_lookups(payload.get("rules", []), columns))
        require_link = len({index for _, _, index, _ in lookups}) > 1
        for rule, parameter, index, size in lookups:
            problem = _column_problem(
                rule, parameter, index, labels, require_link, citation
            )
            if problem:
                yield ValidationIssue(
                    f"[complete-source-unit:structure] {problem}",
                    check=sc.CHECK_STRUCTURE_BRANCH_UNENCODED,
                )
            if not steps:
                continue
            target = len(rows) + 2
            expected = columns[index][-1] + 2 * steps[index]
            if not any(
                isinstance(case, dict)
                and target
                in (
                    sc._case_named_value(case.get("input"), f"input.{size}"),
                    sc._case_named_value(case.get("input"), size),
                )
                and sc._case_named_value(case.get("output"), rule["name"]) == expected
                for case in cases or ()
            ):
                yield ValidationIssue(
                    f"[complete-source-unit:tests] Assert {rule['name']} = {expected} for {size} = {target} (two further members at {steps[index]} each).",
                    check=sc.CHECK_TESTS_FORMULA_BRANCH_UNWITNESSED,
                )
