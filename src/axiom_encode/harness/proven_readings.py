"""Readings that the words of a law prove by themselves.

A reviewed reading (`reviewed_readings`) needs an entry for one place in one
text. The words here have one meaning wherever the named law uses them, so no
entry is needed. The rest is the same: the demand of today is swapped for cases
that show a rule for these words using the amount that they name. A module that
doesn't show it keeps today's demand.
"""

import json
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
# "The amount of taxable income taxed at a rate below 25 percent" in 26 U.S.C.
# 1(h)(1)(A)(ii)(I) is the income in some brackets of the tax tables. No taxpayer
# reports a rate to compare. "Which would be taxed at a rate below 25 percent", in
# (B) and (C), isn't read here: from 2018 section 1(j)(5) puts other words there.
_BRACKETS = re.compile(
    r"\b(?:amount|part|portion)\s{1,8}of\s{1,8}(?:the\s{1,8})?taxable\s{1,8}income\s{1,8}"
    r"(?P<words>taxed\s{1,8}at\s{1,8}a\s{1,8}rate\s{1,8}below\s{1,8}"
    r"(?P<rate>\d{1,2}(?:\.\d{1,2})?)\s{1,8}percent)"
    # "25 percent of" a rate, or "under the laws of" a country, says more.
    r"(?=\s{0,8}(?:[;,.]|\Z))",
    re.I,
)
# A tax "as if this subsection had not been enacted" is another amount of tax. The
# words state no fact about a taxpayer.
_NOT_ENACTED = re.compile(
    r"\bas\s{1,8}if\s{1,8}this\s{1,8}(?P<unit>subsection|section)\s{1,8}had\s{1,8}"
    r"not\s{1,8}been\s{1,8}enacted\b(?!\s{1,8}(?:after|before|by|in|on\s{1,8}or|prior|until)\b)",
    re.I,
)
# Each place is shown by its own cases. A longer list keeps the demand.
_MOST_PLACES = 20
_DEFINES = re.compile(r"[\"”’']{1,2}\s{1,8}means\b", re.I)


def _quoting(row, text, rules):
    """The amounts whose formula proof quotes the row's words at their place."""
    from . import source_completeness as sc

    start = row["physical_start"]
    end = start + len(row["text"])
    return {
        name
        for name, rule in rules.items()
        if str(rule.get("dtype")).lower() not in sc._BOOLEAN_INPUT_DTYPES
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


def _reads(name, rules):
    """Every rule that this one reads, also through other rules."""
    from . import source_completeness as sc

    seen, pending = set(), [name]
    while pending:
        text = json.dumps(rules[pending.pop()].get("versions"), default=str)
        found = (set(sc._FORMULA_IDENTIFIER.findall(text)) & rules.keys()) - seen
        seen |= found
        pending.extend(found)
    return seen


def groups(row, text, rules):
    """Sets of rules. In each set, one rule must show the pair of cases."""
    names = _quoting(row, text, rules)
    if row["defines"]:
        # The definition has one result.
        return [names]
    if row["reading"] == "hypothetical":
        # The amount that is taxed quotes the words too. It works for the tax.
        names -= set().union(*(_reads(name, rules) - {name} for name in names))
    # Elsewhere each amount must use what the words name.
    return [{name} for name in sorted(names)]


def _row(cite, match, words, reading, names):
    return {
        "citation_path": cite,
        "physical_start": match.start(words),
        "text": match[words],
        "reading": reading,
        "operand_words": names,
        "defines": False,
    }


def _found(cite, text):
    """Each such place, in the form of a reviewed entry."""
    for match in _RATE_GAIN.finditer(text):
        yield _row(cite, match, 0, "names_a_class", _RATE_GAIN_NAMES) | {
            # In its definition the class is the result, not an operand.
            "defines": bool(_DEFINES.match(text, match.end()))
        }
    for match in _BRACKETS.finditer(text):
        rate = [*match["rate"].split("."), "percent"]
        names = [["below", *rate], ["bracket", *rate], ["brackets", *rate]]
        yield _row(cite, match, "words", "names_a_class", names)
    for match in _NOT_ENACTED.finditer(text):
        names = [["without", match["unit"].lower()]]
        yield _row(cite, match, 0, "hypothetical", names)


def rows(cite, text):
    """The places in a unit of title 26, or none when there are very many."""
    if not (cite or "").startswith("us/statute/26/"):
        return ()
    places = (*islice(_found(cite, text), _MOST_PLACES + 1),)
    return places if len(places) <= _MOST_PLACES else ()
