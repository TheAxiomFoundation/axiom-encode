""" "If an amount is not a multiple of $50, it shall be rounded" asks for no pair of cases.

Rounding to a multiple of $50 leaves a multiple of $50 as it is. So the sentence says the
same without its "if", and no pair of cases can show the words. The exception-pair check
leaves out a clause that is this one sentence and nothing else:

    If <an amount> is not a multiple of <a unit>, <that amount> shall be rounded
    to the <nearest | next lowest | next lower> multiple of <the same unit>.

The rounding itself is checked as before: a rule that doesn't round is refused.
"""

from __future__ import annotations

import re

from . import source_completeness as sc

_PART = r"(?:sentence|(?:sub)?(?:section|paragraph)|(?:sub)?clause)"
_PLACE = (
    rf"(?:(?:this|the\ preceding)\ {_PART}"
    rf"|{_PART}\ (?:\([0-9A-Za-z]{{1,5}}\))+(?:\ of\ this\ {_PART})?)"
)
_UNIT = (
    r"(?:\$?\d[\d,]*(?:\.\d+)?(?:\ cents?)?"
    r"|(?:ten|fifty)\ dollars(?:\ \(\$\d+\))?)"
)
_SENTENCE = re.compile(
    # The marker and the heading.
    r"(?:\([0-9A-Za-z]{1,5}\)\ )*"
    r"(?:(?:Rounding|In\ general|Disqualified\ income\ threshold\ amount)\.?[\ —])?"
    # The amount: which one, and what has been done to it.
    r"If\ (?:the\ amount\ of\ )?(?:any|the)"
    r"\ (?:(?:resulting|dollar|cost-of-living|[\d.]+\ cents?)\ )*"
    r"(?P<noun>amount|increase|adjustment)(?:\ so\ determined)?"
    rf"(?:\ (?:(?:(?:as\ )?(?:increased|adjusted|determined)|after\ adjustment)\ under"
    rf"|in|under)\ {_PLACE})*"
    rf"(?:,\ after\ being\ (?:increased|adjusted)\ under\ {_PLACE},)?"
    rf"\ is\ not\ a\ multiple\ of\ (?P<unit>{_UNIT}),?"
    # The same amount is rounded to a multiple of the same unit.
    r"\ (?:it|(?:such|the|that)\ (?:dollar\ )?(?P=noun)(?:\ so\ determined)?)"
    r"\ (?:shall\ be|is)\ rounded\ to\ the\ (?:nearest|next\ (?:lowest|lower))"
    r"\ multiple\ of\ (?P=unit)\.?",
    re.IGNORECASE,
)


def only_asks_for_rounding(clause: str) -> bool:
    """Whether the clause is the one sentence of this form."""

    return _SENTENCE.fullmatch(sc._collapse_text(clause)) is not None
