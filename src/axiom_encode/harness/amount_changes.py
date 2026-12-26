"""The former amount in a sentence of change: "increased from $744 to $769" (#3182).

A letter that gives a new amount often names the one before it. That amount is
history: it's no rule of the page once the new amount has one. Numeric recall
doesn't ask for it then, at that place only.

The amount before is still in force where the change has a condition ("increased from
$24 to $30 for households with an infant", "for a couple, the limit is increased from
$500 to $1,000"), a day to come or an example. So a sentence is read only in a plain
form: a verb of change directly before the two amounts, no introduction, and nothing
behind them that could narrow the change. "From $24 to $30" without the verb is a range.
The former amount itself proves nothing: neither the new one nor a rule, a limit or a
case.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

_DOLLARS = r"\$\s?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?!\d|[.,]\d)"
_VERB = (
    r"(?:increased|decreased|rose|risen|changed|adjusted"
    r"|will\s+(?:increase|decrease|rise|change|adjust))"
)
_CHANGE = re.compile(
    rf"\b{_VERB}\s+(?:from\s+(?P<former>{_DOLLARS})\s+to\s+(?P<new>{_DOLLARS})"
    rf"|to\s+(?P<new_first>{_DOLLARS}),?\s+from\s+(?P<former_last>{_DOLLARS}))"
    r"(?:\s+(?:per|an?|each)\s+month\b|\s+monthly\b)?",
    re.IGNORECASE,
)
# Where the sentence began: behind a full stop (not the one of "U.S.", "Sec." or
# "No. 5"), a blank line, or a line break in front of a bullet. Any other line break is
# a wrap.
_START = re.compile(
    r"(?<!\b[A-Z])(?<!\b[A-Z][a-z])(?<!\b[A-Z][a-z]{2})\.(?=\s+[^\sa-z\d])|[;!?](?=\s)"
    r"|\n(?=[^\S\n]*(?:\n|[^\w\s]))"
)
# In front of the verb: an introduction, a condition, or "is increased".
_NOT_PLAIN = re.compile(
    r"\A\W*(?:for|in|with|where|under|at|as|by)\b|,(?!\d)"
    r"|\b(?:if|when|whenever|unless|once|after|before|until|may|can|could|might|would"
    r"|should|must|shall|not|never|example|suppose)\b|n['\u2019]t\b"
    r"|\b(?:is|are|be|being)\s*\Z",
    re.IGNORECASE,
)
# "(Attachment I)" may stand behind the amounts, then the sentence ends or goes on to
# the next change.
_POINTER = re.compile(
    r"\s*\((?:see\s+)?(?:attachment|appendix|exhibit|table|chart)\b[^()$]{0,20}\)",
    re.IGNORECASE,
)
_END = re.compile(r"\s*(?:\Z|[.;](?=\s|\Z)|\n(?=\s*[^\sa-z\d]))")
_AND = re.compile(r",?\s+and\b", re.IGNORECASE)
_NARROWS = re.compile(
    r"[$.;!?]|\b(?:only|for|if|when|where|with|until|unless|except)\b", re.IGNORECASE
)


@dataclass(frozen=True)
class AmountChange:
    """The places of the two amounts of one change."""

    former: tuple[int, int]
    new: tuple[int, int]


def _goes_on_plainly(text: str, position: int, following: int | None) -> bool:
    """Whether nothing at ``position`` narrows the change before it."""

    if (pointer := _POINTER.match(text, position)) is not None:
        position = pointer.end()
    if _END.match(text, position):
        return True
    if (joined := _AND.match(text, position)) is None:
        return False
    between = text[joined.end() : following] if following is not None else ""
    return _END.match(text, joined.end()) is not None or bool(
        between and not _NARROWS.search(between)
    )


def printed_changes(text: str) -> tuple[AmountChange, ...]:
    """Every "increased from $A to $B" or "increased to $B from $A" of ``text``."""

    return tuple(_change(match) for match in _CHANGE.finditer(text))


def _change(match: re.Match[str]) -> AmountChange:
    if match["new"]:
        return AmountChange(former=match.span("former"), new=match.span("new"))
    return AmountChange(former=match.span("former_last"), new=match.span("new_first"))


def _plain_changes(text: str) -> tuple[AmountChange, ...]:
    matches = list(_CHANGE.finditer(text))
    starts = [found.end() for found in _START.finditer(text)] if matches else []
    changes = []
    for match, following in zip(matches, [*matches[1:], None]):
        start = max((place for place in starts if place <= match.start()), default=0)
        front = _CHANGE.sub(" ", text[start : match.start()])
        if _NOT_PLAIN.search(_AND.sub(" and", front)) is None and _goes_on_plainly(
            text, match.end(), following and following.start()
        ):
            changes.append(_change(match))
    return tuple(changes)


def former_amount_spans(
    text: str,
    confirmed: Sequence[tuple[int, int]],
    has_rule: Callable[[tuple[int, int]], bool] = lambda place: False,
) -> tuple[tuple[int, int], ...]:
    """The former amounts of ``text`` whose new amount is covered at its place.

    A ``confirmed`` place covers it (:mod:`.restated_amounts`), or a rule of the
    module with that amount.
    """

    return tuple(
        change.former
        for change in _plain_changes(text)
        if any(
            start <= change.new[0] and change.new[1] <= end for start, end in confirmed
        )
        or has_rule(change.new)
    )
