"""The condition of a clause that opens "In the case of a member who ...".

The exception-pair check took the first "when" of such a clause for its condition,
also one that only dates a word of the result: "In the case of a member who does not
report the income, the dues shall be the rate in force when the member joined." There
the opening is the condition. A later "if" is left alone. It often is the condition
itself, as in "this section shall apply only if a joint return is filed", and its
words alone don't tell.
"""

from __future__ import annotations

import re

# A heading may stand before the opening: "(c) Special rule In the case of ...".
_OPENING = re.compile(
    r"(?:[A-Z][^.;:,—]{0,90}\s)?"
    r"(?P<opening>In the case of (?:an?|any|each) "
    r"(?:(?!\b(?:shall|is|are|may|means)\b)[^.;:,—()]){1,120}?"
    r"\b(?:who|that|which|whose)\b)"
)
# The comma after which the result has its own subject and verb.
_RESULT = re.compile(
    r",\s+(?!(?:and|or|but|who|which|that|whose|if|when|unless|including|other|as|"
    r"for|in|on|at|by|under|with|without|to|of|from|except)\b)"
    r"(?=(?:[^,;—.()]|\([^()]*\)|\.\d)*?"
    r"\b(?:shall|may|must|will|is|are|means|does|do|applies|apply)\b)"
)


def opening_condition(clause: str, cue_start: int) -> str | None:
    """The opening, if it ends before the "when" at ``cue_start``."""

    opening = _OPENING.match(clause)
    if opening is None:
        return None
    result = _RESULT.search(clause, opening.end(), cue_start)
    if result is None or re.search(r"[;—]|\.\s", clause[: result.start()]):
        return None
    return clause[opening.start("opening") : result.start()]
