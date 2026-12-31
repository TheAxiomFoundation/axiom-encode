"""The old amount of a printed increase that complete-source numeric recall discharges.

A notice about a yearly adjustment prints the amount that ends beside the amount that
starts: ``The SUA amount increased from $663 to $686.`` The rule of the notice is the
new amount. The notice prints no period for the old one, so a module that names it can
only give it a wrong start. The new amount keeps its demand, and the same old amount
elsewhere in the unit keeps its demand too.

One rule, two closed forms:

``announced-increase/old-amount``
    ``The <label> [has|will] increase(d|s) from $A to $B``, and ``The <label> of $A
    will increase to $B``.

Each condition is part of the form:

- ``The`` opens the sentence, and the label names an amount that one program sets for
  all: it holds ``maximum``, ``minimum``, ``standard``, ``homeless shelter`` or the
  short name of a utility allowance, and a word for an amount (``deduction``,
  ``allowance``, ``allotment``, ``benefit``, ``limit`` or ``amount``).
- No possessive, no digit and no word such as ``not``, ``never``, ``have`` or ``if``
  stands in the label. ``Her rent increased from $500 to $600`` states facts of a
  case.
- Both numbers are dollar amounts, and the second one is higher.
- The sentence ends behind the new amount, or an ``(Attachment ...)`` follows it. A
  start, an end, a rate or a second pair behind it is not this form: the notice then
  says more about the amounts than that one follows the other.
- No worked example is announced in the unit before the sentence.
- The unit says nowhere that an amount stays in use: ``until``, ``continue``,
  ``remain`` (but ``remains at $C`` states another amount), or a ``previous``,
  ``prior``, ``former``, ``old`` or ``current`` amount.

``old_amount_check`` refuses a module that names an amount discharged here.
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
_LABEL = r"(?P<label>[A-Za-z][A-Za-z() -]{0,120}?)"
_END = r"(?=[ \t]*(?:\((?:Attachment|ATTACHMENT)[^)\n]{0,12}\)|\.(?![0-9])|\Z))"
_OPENS = r"(?:\A|(?<=[.)\n•·])|(?<=[.)\n•·] ))The "
_FROM_TO = re.compile(
    rf"{_OPENS}{_LABEL} (?:has increased|will increase|increased|increases) from "
    rf"(?P<old>{_AMOUNT}) to (?P<new>{_AMOUNT}){_END}"
)
_OF_TO = re.compile(
    rf"{_OPENS}{_LABEL} of (?P<old>{_AMOUNT}) will increase to (?P<new>{_AMOUNT}){_END}"
)
_PROGRAM_WIDE = re.compile(
    r"\b(?:(?i:maximum|minimum|standard|homeless[ ]shelter)|SUA|LUA|TUA"
    r"|(?:Limited|Telephone) Utility Allowance)\b"
)
_AMOUNT_WORD = re.compile(
    r"\b(?i:deduction|allowance|allotment|benefit|limit|amount)s?\b"
)
_EXAMPLE = re.compile(r"(?i:example|for instance|e\.g\.|scenario)")
#: A label with one of these words does not say that the amount increased.
_NOT_PLAIN = re.compile(r"\b(?i:not|never|ha[ds]|have|if|when)\b")
_STAYS = re.compile(
    r"\b(?i:until|remain(?!s?[ ]at[ ]\$)|continu|(?:previous|prior|former|old|current)[ ]"
    r"(?:[a-z]+[ ]){0,3}(?:amount|allowance|deduction|allotment|limit|benefit))"
)


def _dollars(text: str) -> float:
    return float(text.replace("$", "").replace(",", ""))


def old_amount_spans(text: str, *, corpus_citation_path: str) -> Iterator[_Found]:
    """The rule, the span of the old amount and the whole match of each form."""

    if not corpus_citation_path.startswith(("us/", "us-")) or _STAYS.search(text):
        return
    for pattern in (_FROM_TO, _OF_TO):
        for match in pattern.finditer(text):
            label = match["label"]
            if (
                _PROGRAM_WIDE.search(label)
                and _AMOUNT_WORD.search(label)
                and not _NOT_PLAIN.search(label)
                and _dollars(match["old"]) < _dollars(match["new"])
                and not _EXAMPLE.search(text, 0, match.start())
            ):
                yield RULE_OLD_AMOUNT, match.span("old"), match.span()
