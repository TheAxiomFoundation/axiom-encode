"""The old amount of a printed increase that complete-source numeric recall discharges.

A notice about a yearly adjustment prints the amount that ends beside the amount that
starts: ``The SUA amount increased from $663 to $686.`` The rule of the notice is the
new amount. This form prints no period for the old one, so a module that names it can
only give it a wrong start. The new amount keeps its demand, and the same old amount
keeps its demand wherever else recall reads it.

One rule, two closed forms:

``announced-increase/old-amount``
    ``The <amount> increased from $A to $B``, also ``will increase``, and ``The <amount>
    of $A will increase to $B``.

Each condition is part of the form:

- ``The`` opens the sentence, and the amount is one of a closed list that a food benefit
  program sets for all households of one kind (``_AMOUNT_NAME``). Any other name, and any
  word between the name and the verb, is another sentence.
- $B is higher than $A, and the sentence ends behind $B. Only an ``(Attachment I)`` may
  stand before or behind the full stop. A place, a date, a rate or a second pair behind
  $B is not this form.
- The unit holds none of the words of ``_OLD_IN_USE``, prints no month or date (but ``no
  earlier than`` a date), and names one fiscal year at most. These are signs that some households, months or claims still get the old amount, or
  that the unit prints its period. They only refuse, and no list of them is complete.
- The unit announces no example or question.

``old_amount_check`` refuses a module that states an amount discharged here.
"""

from __future__ import annotations

import re
from collections.abc import Iterator

RULE_OLD_AMOUNT = "announced-increase/old-amount"

#: The registered rule and what it proves.
OLD_AMOUNT_RULES = {
    RULE_OLD_AMOUNT: "the amount that a printed increase of a program amount ends",
}

_Span = tuple[int, int]
_Found = tuple[str, _Span, _Span]

_AMOUNT = r"\$(?:[1-9][0-9]{0,2}(?:,[0-9]{3})+|[1-9][0-9]*)(?:\.[0-9]{2})?"
_WITHOUT = r"for households without an elderly or disabled member"
_AMOUNT_NAME = (
    r"(?:minimum benefit allotment amount|homeless shelter (?:deduction|allowance)"
    rf"|maximum (?:excess )?shelter deduction(?: {_WITHOUT}| \({_WITHOUT}\))?"
    r"|(?:SUA|LUA|TUA) amount"
    r"|(?:Standard|Limited|Telephone) Utility Allowance \((?:SUA|LUA|TUA)\))"
)
_OPENS = r"(?:\A|(?<=\n)|(?<=[.)•] ))The "
_END = r"(?=(?: \((?:Attachment|ATTACHMENT) [IVX]+\))?(?:\.(?![0-9])|\s*\Z))"
_INCREASE = re.compile(
    rf"{_OPENS}{_AMOUNT_NAME} (?:(?:increased|will increase) from (?P<old>{_AMOUNT})"
    rf"|of (?P<was>{_AMOUNT}) will increase) to (?P<new>{_AMOUNT}){_END}"
)
_OLD_IN_USE = re.compile(
    r"\b(?i:before|prior|previous|former|old\b|lower|existing|(?<!no )earlier|ongoing|still"
    r"|until|through|only|order|respective|longer|keep|kept|stay|remain(?!s? at \$)"
    r"|continu|overissu|overpa|claim|retroactiv|restor|t(?:ake|ook|akes) effect"
    r"|on or after|certified|recertif|unless|new (?:household|applica|case)"
    r"|current (?:[a-z]+ ){0,3}(?:amount|allowance|deduction|allotment|limit|benefit"
    r"|standard|figure"
    r"|household|case)|temporar|in effect|ended"
    r"|example|instance|e\.g\.|scenario|sample|illustrat|question|suppose|assum)"
)
# A printed month or date. The unit then states a period, and the form does not read
# which amount it is for. "no earlier than" a date states no period.
_DATE = re.compile(
    r"(?<!no earlier than )(?:January|February|March|April|May|June|July|August"
    r"|September|October|November|December)|[0-9]/[0-9]+/[0-9]"
)
_FISCAL_YEAR = re.compile(r"(?:FY|[Ff]iscal [Yy]ear) (?P<year>[0-9]+)")


def _dollars(text: str) -> float:
    return float(text.replace("$", "").replace(",", ""))


def old_amount_spans(text: str, *, corpus_citation_path: str) -> Iterator[_Found]:
    """The rule, the span of the old amount and the whole match of each form."""

    if not corpus_citation_path.startswith(("us/", "us-")):
        return
    found = list(_INCREASE.finditer(text))
    if (
        not found
        or _OLD_IN_USE.search(text)
        or _DATE.search(text)
        or len({match["year"] for match in _FISCAL_YEAR.finditer(text)}) > 1
    ):
        return
    for match in found:
        old = "old" if match["old"] else "was"
        if _dollars(match[old]) < _dollars(match["new"]):
            yield RULE_OLD_AMOUNT, match.span(old), match.span()
