"""Check direct lookups against the columns of a proven household-size table."""

from __future__ import annotations

import re
from decimal import Decimal

from axiom_encode.checks import ValidationIssue

from . import source_completeness as sc

# The amount for each further member: once for each of them, or only once.
_MORE = r"(?P<more>\((?P=size)-(?P=largest)\)\*\w+|\w+\*\((?P=size)-(?P=largest)\)|\w+)"
# Formulas that read one column by household size, without white space.
_LOOKUPS = tuple(
    map(
        re.compile,
        (
            r"(?P<table>\w+)\[(?P<size>\w+)\]",
            r"if(?P<size>\w+)<=(?P<largest>\w+):(?P<table>\w+)\[(?P=size)\]"
            rf"else:(?P=table)\[(?P=largest)\]\+{_MORE}",
            r"if(?P<size>\w+)>(?P<largest>\w+):(?P<table>\w+)\[(?P=largest)\]"
            rf"\+{_MORE}else:(?P=table)\[(?P=size)\]",
        ),
    )
)


def _amounts(row):
    return tuple(
        Decimal(cell[1:].replace(",", ""))
        for cell in re.findall(sc._PRINTED_SIZE_TABLE_AMOUNT, row)
    )


def _links(text, labels):
    """The columns that a quotation or a name may mean."""
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    # A number is read whole: the 130 of `$2,130` is no percentage.
    tokens = set(re.findall(r"[a-z]+|\d+(?:[.,]\d+)*", text.lower()))
    rates = [
        {
            i
            for i, label in enumerate(labels)
            if token in re.findall(r"(\d+(?:\.\d+)?)%", label)
        }
        for token in tokens
    ]
    said = {
        "Net": "net" in tokens,
        "Gross": "gross" in tokens,
        # The programme has the word "food" in its name too, and a State a plan.
        "Thrifty": "thrifty" in tokens or {"food", "plan"} <= tokens,
    }
    kinds = [
        {
            i
            for i, label in enumerate(labels)
            # The heading of the gross columns may stand over further ones, of which
            # only the percentage is printed.
            if kind in label or (kind == "Gross" and "Maximum" not in label)
        }
        for kind in said
        if said[kind]
    ]
    rated, named = set().union(*rates), set().union(*kinds)
    if len([rate for rate in rates if rate]) == len(kinds) == 1 and rated & named:
        # One percentage tells the columns of one label apart.
        return rated & named
    return rated | named


def _column_problem(rule, parameter, column, labels, compare_names, citation):
    """What a quotation or the name says, where it says another column."""
    name = rule["name"]
    for owner in (rule, parameter):
        quoted = {
            i
            for path, excerpt in sc._rule_source_excerpts(owner)
            if path == citation
            for i in _links(excerpt, labels)
        }
        if quoted and column not in quoted:
            return f"{name} quotes {' or '.join(labels[i] for i in sorted(quoted))} but reads {labels[column]}."
        if len(quoted) == 1:
            return None
        # A quotation of several headings leaves it to the name.
    named = compare_names and (
        _links(name, labels) or _links(parameter["name"], labels)
    )
    if named and column not in named:
        return f"{name} names {' or '.join(labels[i] for i in sorted(named))} but reads {labels[column]}."
    return None


def _lookups(rules, columns, steps):
    """Bind only a single direct lookup, optionally extended above the last row.

    The last value is the number of further members from which on a case shows
    that the module adds the printed step for each of them.
    """
    rules = [rule for rule in rules if isinstance(rule.get("name"), str)]
    tables, constants, read = {}, {}, {}
    for rule in rules:
        versions = sc._rule_version_mappings(rule)
        if rule.get("kind") == "parameter" and len(versions) == 1:
            constants[rule["name"]] = sc._rule_version_scalar(versions[0])
            values = sc._rule_version_size_table(versions[0])
            if values in columns:
                tables[rule["name"]] = (rule, columns.index(values))
        elif rule.get("kind") == "derived":
            read[rule["name"]] = {
                word
                for version in versions
                for word in re.findall(r"\w+", str(version.get("formula", "")))
            }
    for rule in rules:
        versions = sc._rule_version_mappings(rule)
        if rule.get("kind") != "derived" or len(versions) != 1:
            continue
        formula = "".join(str(versions[0].get("formula", "")).split())
        match = next(filter(None, (p.fullmatch(formula) for p in _LOOKUPS)), None)
        if not match or match["table"] not in tables:
            continue
        parameter, index = tables[match["table"]]
        if parameter.get("indexed_by") != match["size"]:
            continue
        more = match.groupdict().get("more")
        # An amount that is added only once is right for one further member.
        shown_from = 2 if more is None or more in constants else 1
        if more is None and steps:
            step = {name for name, value in constants.items() if value == steps[index]}
            if any(
                {rule["name"], match["table"]} & words
                for name, words in read.items()
                if name != rule["name"]
            ) and any(step & words for words in read.values()):
                # Another rule goes on from here above the last row.
                shown_from = None
        yield rule, parameter, index, match["size"], shown_from


def _further_problem(rule, size, shown_from, cases, last, amount, step):
    """What a case has to assert above the last printed row."""
    shown, wrong = False, None
    for case in cases or ():
        if not isinstance(case, dict):
            continue
        asserted = sc._case_named_value(case.get("output"), rule["name"])
        if asserted is None:
            continue
        # The size is an input, or a result that the case asserts.
        members = next(
            (
                value
                for values, key in (
                    ("input", f"input.{size}"),
                    ("input", size),
                    ("output", size),
                )
                if (value := sc._case_named_value(case.get(values), key)) is not None
            ),
            None,
        )
        if members is None:
            # Nothing is asked where a case doesn't say its size.
            shown = True
        elif members > last and asserted != amount + (members - last) * step:
            wrong = members
        elif members >= last + shown_from:
            shown = True
    if shown and wrong is None:
        return None
    members = wrong or last + 2
    more = members - last
    return (
        f"Assert {rule['name']} = {amount + more * step} for {size} = {members} "
        f"({more} further member{'s' if more > 1 else ''} at {step} each)."
    )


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
        lookups = list(_lookups(payload.get("rules", []), columns, steps))
        compare_names = len({index for _, _, index, *_ in lookups}) > 1
        for rule, parameter, index, size, shown_from in lookups:
            problem = _column_problem(
                rule, parameter, index, labels, compare_names, citation
            )
            if problem:
                yield ValidationIssue(
                    f"[complete-source-unit:structure] {problem}",
                    check=sc.CHECK_STRUCTURE_BRANCH_UNENCODED,
                )
            if not steps or shown_from is None:
                continue
            problem = _further_problem(
                rule,
                size,
                shown_from,
                cases,
                len(rows),
                columns[index][-1],
                steps[index],
            )
            if problem:
                yield ValidationIssue(
                    f"[complete-source-unit:tests] {problem}",
                    check=sc.CHECK_TESTS_FORMULA_BRANCH_UNWITNESSED,
                )
