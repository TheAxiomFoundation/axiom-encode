"""Readings that the words of a law prove by themselves.

A reviewed reading (`reviewed_readings`) needs an entry for one place in one
text. The words here have one meaning wherever the named law uses them, so no
entry is needed. The rest is the same: the demand of today is swapped for cases
that show a rule for these words using the amount that they name. A module that
doesn't show it keeps today's demand.
"""

import re
from itertools import islice

# 26 U.S.C. 1(h)(4) defines the "28-percent rate gain", a class of gain. Its rate
# is charged elsewhere, by "28 percent of the amount of taxable income" in
# 1(h)(1)(F), and that number stays demanded.
_RATE_GAIN = re.compile(
    r"(?<![\w.,$£€-])28[-\u2010\u2011]percent\s{1,8}rate\s{1,8}gain(?![\w-])", re.I
)
_RATE_GAIN_NAMES = [
    [*number, "percent", gain]
    for number in (["28"], ["twenty", "eight"])
    for gain in ("gain", "gains")
]
# Each place is shown by its own cases. A longer list keeps the demand.
_MOST_PLACES = 20
_DEFINES = re.compile(r"[\"”’']{1,2}\s{1,8}means\b", re.I)


def _is_amount(rule):
    from . import source_completeness as sc

    return str(rule.get("dtype")).lower() not in sc._BOOLEAN_INPUT_DTYPES


def _quoting(row, text, rules):
    """The amounts whose formula proof quotes the row's words at their place."""
    from . import source_completeness as sc

    start = row["physical_start"]
    end = start + len(row["text"])
    return {
        name
        for name, rule in rules.items()
        if _is_amount(rule)
        and any(
            cited.strip("/").casefold() == row["citation_path"].strip("/").casefold()
            and sc._formula_proof_version_index(path) is not None
            and any(
                quote.start() <= start and end <= quote.end()
                for quote in re.finditer(
                    r"\s+".join(map(re.escape, excerpt.split())), text
                )
            )
            for path, cited, excerpt in sc._rule_source_excerpt_atoms(rule)
        )
    }


def _results(rules, paths):
    """The amounts that no other amount reads, and the same for the whole unit.

    An amount for the unit stays a result when a rule for one item reads it. What
    the other results cite isn't asked.
    """
    from . import source_completeness as sc

    amounts = {name for name, rule in rules.items() if _is_amount(rule)}
    unit = {name for name in amounts if () in paths.get(name, ())}
    return set().union(
        *(
            group.difference(
                *(sc._rule_transitive_read_names(n, rules) - {n} for n in group)
            )
            for group in (amounts, unit)
        )
    )


def groups(row, text, rules, paths):
    """Sets of rules, each with a result of the module or None.

    In each set, one rule must show the pair of cases. The result must read that
    rule and move with it: a right amount that no result uses proves nothing. A
    module without a result has no sets, and today's demand stays.
    """
    names = _quoting(row, text, rules)
    sets = [(names, result) for result in sorted(_results(rules, paths))]
    if sets and not row["defines"]:
        # The definition has one result. Elsewhere each amount must use the class.
        sets += [({name}, None) for name in sorted(names)]
    return sets


def rows(cite, text):
    """One row for each such place, in the form of a reviewed entry."""
    if not (cite or "").startswith("us/statute/26/"):
        return
    places = [*islice(_RATE_GAIN.finditer(text), _MOST_PLACES + 1)]
    if len(places) > _MOST_PLACES:
        return
    for match in places:
        yield {
            "citation_path": cite,
            "physical_start": match.start(),
            "text": match[0],
            "reading": "names_a_class",
            "operand_words": _RATE_GAIN_NAMES,
            # In its definition the class is the result, not an operand.
            "defines": bool(_DEFINES.match(text, match.end())),
        }
