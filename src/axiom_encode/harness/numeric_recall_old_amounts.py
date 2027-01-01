"""The old amount of a printed increase that complete-source numeric recall discharges.

A notice about a yearly adjustment prints the amount that ends beside the amount that
starts: ``The SUA amount increased from $663 to $686.`` The rule of the notice is the
new amount. This form prints no period for the old one, so a module that names it can
only give it a wrong start. The new amount keeps its demand, and the same old amount
keeps its demand wherever else recall reads it.

One rule, ``announced-increase/old-amount``. The whole unit must consist of these closed
sentences, and at least one of the first two:

- ``The <amount> increased from $A to $B.``, also ``will increase``.
- ``The <amount> of $A will increase to $B.``
- One of the three sentences of ``_ELIGIBLE``, which say who gets a utility allowance.

The amount is one of a closed list that a food benefit program sets for all households of
one kind (``_AMOUNT_NAME``). An ``(Attachment I)`` may stand before or behind the full
stop. $B is higher than $A.

Any other text in the unit keeps every demand: a date, a second period, a group of
households that still gets the old amount, an example, a heading. So the form does not
have to know the words that say that an old amount is still in use.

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
_ATTACHMENT = r"\((?:Attachment|ATTACHMENT) [IVX]+\)"
_INCREASE = re.compile(
    rf"The {_AMOUNT_NAME} (?:(?:increased|will increase) from (?P<old>{_AMOUNT})"
    rf"|of (?P<was>{_AMOUNT}) will increase) to (?P<new>{_AMOUNT})"
    rf"(?: {_ATTACHMENT}\.|\. {_ATTACHMENT}|\.)"
)
_ELIGIBLE = (
    r"A household that (?:"
    r"has heating and cooling costs separate from their rent or mortgage"
    r" is eligible for the SUA"
    r"|does not qualify for the SUA but incurs expenses for at least two separate"
    r" utilities other than heating and cooling, is eligible for the LUA"
    r"|is not eligible for the SUA or LUA, but incurs a telephone expense, or an expense"
    r" for an equivalent form of communication, is eligible for the TUA)\."
)
_SENTENCE = re.compile(rf"\s*(?:(?P<increase>{_INCREASE.pattern})|{_ELIGIBLE})")


def _dollars(text: str) -> float:
    return float(text.replace("$", "").replace(",", ""))


def old_amount_spans(text: str, *, corpus_citation_path: str) -> Iterator[_Found]:
    """The rule, the span of the old amount and the whole match of each form."""

    if not corpus_citation_path.startswith(("us/", "us-")):
        return
    text = text.rstrip()
    found = []
    end = 0
    while end < len(text):
        match = _SENTENCE.match(text, end)
        if match is None:
            return
        found.append(match)
        end = match.end()
    for match in found:
        old = "old" if match["old"] else "was"
        if match["increase"] and _dollars(match[old]) < _dollars(match["new"]):
            yield RULE_OLD_AMOUNT, match.span(old), match.span("increase")
