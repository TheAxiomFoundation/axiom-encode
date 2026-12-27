"""Does a sentence or a list run on over the break between two stored pages?

A manual that is stored as one row per PDF page (``<document>/page-<n>``) is cut
where the paper ends. A page can so end in the middle of a sentence, or between
two items of one list. :func:`break_state` decides from the printed characters
alone. It has no list of words, and it never judges what the text means.

**The running header and footer are left out first** (:func:`page_body`). They
are the tokens at the edge that a page has in common with at least two of the
four nearest pages, digits aside. A header that only one of them shares stays.
A footer holds no token with an end mark ("income.", "$25."), and a header does not
end in a bullet or a list marker ("2.", "b)"): near pages can end and start with the same words,
and these characters decide the state.

**Open** (:data:`OPEN`) needs a positive sign:

1. the page ends without a full stop, question mark or exclamation mark, and the
   next page starts with a small letter that is no roman page number; or
2. the page ends with a comma, a semicolon or a colon; or
3. the next page starts with a list marker that follows a marker of the same
   style on the page ("(3)" after "(2)", "c." after "b."); or
4. the next page starts with a bullet that the page prints too.

**Not proven** (:data:`NOT_PROVEN`): the page ends without an end mark and none
of these signs is there (a heading, a table or a cut sentence); or it ends with an
end mark and the next page starts with a small letter (a note can stand between the
two parts of a sentence).

**Closed** (:data:`CLOSED`): all else, so no sign of a cut. The next page can still
state an exception to a rule of this page.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

OPEN = "open"
CLOSED = "closed"
NOT_PROVEN = "not-proven"

#: How many of the four nearest pages must share an edge for it to be a header.
SHARED_BY = 2
#: How many markers back a list may have its last item (a sub-list can follow it).
_LAST_MARKERS = 12

_BULLETS = "•▪●○◦‣■□➢➤✓✔*\uf0b7\uf0a7\uf03c\uf0d8\uf0fc\uf076\uf0a8"
_ROMAN = "i ii iii iv v vi vii viii ix x xi xii xiii xiv xv".split()
_STEP = r"[0-9]{1,2}|[a-zA-Z]|[ivx]{2,5}"
# A list marker at the start of the text or a line, or after a closed item.
_MARKER = re.compile(
    r"(?:\A|\n|(?<=[.;:!?,])\s+|(?<=[;,] and)\s+|(?<=[;,] or)\s+)"
    rf"(?:\((?P<inner>{_STEP})\)|(?P<step>{_STEP})(?P<end>[.)]))(?=\s)"
)


# A page number of front matter ("xii Chapter 18"); a list marker has a point.
_ROMAN_PAGE_NUMBER = re.compile(r"(?=[ivx])x{0,3}(?:ix|iv|v?i{0,3})(?=\s)")
# Not "(2)": some manuals print the page of a section like that in the header.
_MARKER_TOKEN = re.compile(rf"(?:{_STEP})[.)]")
# A token that can close a sentence.
_ENDED_TOKEN = re.compile(r"[\w)%\]][.!?][\"”’')\]]*\Z")


def _shared_edge(one: list[str], two: list[str]) -> int:
    """How many tokens two pages have in common from the start, digits aside."""

    count = 0
    for a, b in zip(one, two, strict=False):
        if re.sub(r"\d+", "#", a) != re.sub(r"\d+", "#", b):
            break
        count += 1
    return count


def page_body(pages: Mapping[int, str], number: int) -> str:
    """The text of a page without its running header and footer."""

    text = pages[number]
    spans = [match.span() for match in re.finditer(r"\S+", text)]
    tokens = [text[start:end] for start, end in spans]
    near = [pages.get(number + step, "").split() for step in (-2, -1, 1, 2)]
    head, foot = (
        sorted(_shared_edge(tokens[::way], other[::way]) for other in near)[-SHARED_BY]
        for way in (1, -1)
    )
    foot = next(
        (at for at in range(foot) if _ENDED_TOKEN.search(tokens[-1 - at])), foot
    )
    while head and (
        tokens[head - 1] in _BULLETS or _MARKER_TOKEN.fullmatch(tokens[head - 1])
    ):
        head -= 1
    if head + foot >= len(tokens):
        return ""
    return text[spans[head][0] : spans[len(tokens) - 1 - foot][1]]


def _next_steps(step: str) -> set[str]:
    found = set()
    if step.isdigit():
        found.add(str(int(step) + 1))
    elif len(step) == 1:
        found.add(chr(ord(step) + 1))
    if step in _ROMAN[:-1]:
        found.add(_ROMAN[_ROMAN.index(step) + 1])
    return found


def _style_and_step(match: re.Match[str]) -> tuple[str, str]:
    if match.group("inner"):
        return "(", match.group("inner")
    return match.group("end"), match.group("step")


def _continues_a_list(before: str, after: str) -> bool:
    if after[0] in _BULLETS and after[0] in before:
        return True
    first = _MARKER.match(after)
    if first is None:
        return False
    style, step = _style_and_step(first)
    earlier = [
        old
        for old_style, old in map(_style_and_step, _MARKER.finditer(before))
        if old_style == style
    ]
    return any(step in _next_steps(old) for old in earlier[-_LAST_MARKERS:])


def break_state(before: str, after: str) -> str:
    """The state of the break between two page bodies that follow each other."""

    end = before.rstrip().rstrip("\"”’')]").rstrip()
    start = after.lstrip()
    if not end or not start:
        return NOT_PROVEN
    ended = end[-1] in ".!?"
    small = start[0].islower() and not _ROMAN_PAGE_NUMBER.match(start)
    if end[-1] in ",;:" or (small and not ended) or _continues_a_list(before, start):
        return OPEN
    if ended and (not small or _MARKER.match(start)):
        return CLOSED
    return NOT_PROVEN
