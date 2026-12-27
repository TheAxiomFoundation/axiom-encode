"""Does a sentence or a list run on over the break between two stored pages?

A manual that is stored as one row per PDF page (``<document>/page-<n>``) is cut
where the paper ends. A page can so end in the middle of a sentence, or between
two items of one list. :func:`break_state` decides from the printed characters
alone. It has no list of words, and it never judges what the text means.

**The running header and footer are left out first** (:func:`page_body`). They
are the tokens at the edge that a page has in common with at least two of the
four nearest pages, digits aside. A header that only one of them shares stays.
A footer holds no token with an end mark ("income.", "$25."), and a header does not
end in a bullet or a list marker ("2.", "b)", "(2)"): near pages can end and start
with the same words, and these characters decide the state.

**Open** (:data:`OPEN`) needs one of these printed forms:

1. the page ends without a full stop, question mark or exclamation mark, and the
   next page starts with a small letter that is no roman page number and no list
   marker; or
2. the page ends with a comma, a semicolon or a colon; or
3. the next page starts with the marker that continues an open list
   (:func:`_open_lists`): "(3)" after item "(2)"; or
4. the next page starts with a bullet, and the page ends inside a list with that
   bullet.

**Not proven** (:data:`NOT_PROVEN`): the page ends without an end mark and none of
these forms is there (a heading, a table or a cut sentence); or it ends with an end
mark and the next page starts with a small letter (a note can stand between the two
parts of a sentence), a bullet, an asterisk, a dash or a later list marker.

**Closed** (:data:`CLOSED`): all else, so no sign of a cut. The next page can still
state an exception to a rule of this page.

**Not covered:** sentences that continue with a capital letter, an acronym or an
amount, because headings print the same forms. Indiana's SNAP and TANF manual has
two: pages 340 and 341 ("costs equal", "$200"), and pages 387 and 388 ("the", "AG.").
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import NamedTuple

OPEN = "open"
CLOSED = "closed"
NOT_PROVEN = "not-proven"

#: How many of the four nearest pages must share an edge for it to be a header.
SHARED_BY = 2

_BULLETS = "•▪●○◦‣■□➢➤✓✔\uf0b7\uf0a7\uf03c\uf0d8\uf0fc\uf076\uf0a8"
# Bullets, note marks or pauses: they prove nothing.
_UNCLEAR_MARKS = "*-–—"
# Any single letter except the word "a" and roman page numbers.
_LONE_LETTER = re.compile(r"[b-hj-uwyz]\s")
_ROMAN = "i ii iii iv v vi vii viii ix x xi xii xiii xiv xv".split()
_STEP = r"[0-9]{1,2}|[a-zA-Z]|[ivx]{2,5}"
_BRACKETED = re.compile(rf"\((?:{_STEP})\)")
# Three kinds: a list marker that starts a line or follows a closed item; ``loose``,
# a number before capitals in a flattened table ("84. STRIKE"), read only as the next
# item of such a table; and a bullet, "o" included.
_MARKER = re.compile(
    r"(?:\A|\n|(?<=[.;:!?,])\s+|(?<=[;,] and)\s+|(?<=[;,] or)\s+)[^\S\n]*"
    rf"(?:\((?P<inner>{_STEP})\)|(?P<step>{_STEP})(?P<end>[.)]))(?=\s)"
    r"|(?<=\s)(?P<loose>[0-9]{1,2})\.(?=\s+[A-Z]{2})"
    rf"|(?<!\S)(?P<bullet>[{_BULLETS}]|o(?=\s))"
)
_CAPITALS = re.compile(r"\s+[A-Z]{2}")
# How a closed item ends; abbreviations ("Sec.", "No.") are too short to match.
_CLOSED_ITEM = re.compile(r"(?:[;:!?](?: and| or)?|[^\W\d_]{5}\.)\Z")
_BLANK_LINE = re.compile(r"\n[^\S\n]*\n")

# A page number of front matter ("xii Chapter 18"); a list marker has a point.
_ROMAN_PAGE_NUMBER = re.compile(r"(?=[ivx])x{0,3}(?:ix|iv|v?i{0,3})(?=\s)")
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


def page_body(
    pages: Mapping[int, str], number: int, *, bracket_is_item: bool = False
) -> str:
    """The text of a page without its running header and footer.

    A bracketed number that opens a line of text is a list marker and stays. Some
    headers print a section's page number alike ("MS 5420 (2)"): that one goes,
    except with ``bracket_is_item``.
    """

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

    def is_item(at: int) -> bool:
        token = tokens[at]
        if token in _BULLETS + _UNCLEAR_MARKS + "o":
            return True
        if _MARKER_TOKEN.fullmatch(token):
            return True
        if _BRACKETED.fullmatch(token) is None:
            return False
        start, end = spans[at]
        in_front = text[:start].rpartition("\n")[2].strip()
        behind = text[end:].partition("\n")[0].strip()
        return bracket_is_item or bool(behind and not in_front)

    while head and is_item(head - 1):
        head -= 1
    if head + foot >= len(tokens):
        return ""
    return text[spans[head][0] : spans[len(tokens) - 1 - foot][1]]


class _Item(NamedTuple):
    """A list, known by its last item."""

    style: str  # "(" for "(2)", "." for "2.", ")" for "2)", or the bullet
    kind: str  # digits, letters, capitals, roman or bullet
    at: int  # 2 for "(2)", "b." and "ii."; 0 for a bullet
    capitals: bool = False  # a word in capitals follows the marker


def _readings(match: re.Match[str], text: str) -> list[_Item]:
    """All meanings of a marker: "(i)" can be a letter or a roman number."""

    if bullet := match.group("bullet"):
        return [_Item(bullet, "bullet", 0)]
    step = match.group("inner") or match.group("step") or match.group("loose")
    style = "(" if match.group("inner") else match.group("end") or "."
    capitals = bool(_CAPITALS.match(text, match.end()))
    if step.isdigit():
        return [_Item(style, "digits", int(step), capitals)]
    found = []
    if len(step) == 1:
        kind = "letters" if step.islower() else "capitals"
        found.append(_Item(style, kind, ord(step.lower()) - ord("a") + 1))
    if step in _ROMAN:
        found.append(_Item(style, "roman", _ROMAN.index(step) + 1))
    return found


def _next_place(lists: list[_Item], readings: list[_Item]) -> tuple[int, _Item] | None:
    """The innermost list that one of the readings continues, and that reading."""

    for place in range(len(lists) - 1, -1, -1):
        last = lists[place]
        for item in readings:
            if (last.style, last.kind) == (item.style, item.kind) and (
                item.kind == "bullet" or item.at == last.at + 1
            ):
                return place, item
    return None


def _open_lists(text: str) -> list[_Item]:
    """The lists still open where the text ends, innermost last.

    Each marker continues the innermost list it fits and closes all lists within.
    A first marker ("1.", "a)") or a new bullet opens a nested list, and closes any
    earlier list of its own style and kind. A marker that fits nowhere contradicts
    every open list, so all of them close. Bullet lists also close at a blank line
    without a bullet behind it.
    """

    def without_bullets(end: int) -> list[_Item]:
        if _BLANK_LINE.search(text, since, end) is None:
            return lists
        return [item for item in lists if item.kind != "bullet"]

    lists: list[_Item] = []
    since = 0
    for match in _MARKER.finditer(text):
        if not match.group("bullet"):
            lists = without_bullets(match.end())
        readings = _readings(match, text)
        found = _next_place(lists, readings)
        if match.group("loose") and not (found and lists[found[0]].capitals):
            continue  # a number in a sentence
        if not found and match.start() and text[match.start() - 1] == ",":
            continue  # "see (1), (2) and (3)"
        since = match.end()
        if found:
            place, item = found
            lists[place:] = [item]
            continue
        new = next((r for r in readings if r.at <= 1), None)
        if new is None:
            # Perhaps a list from an earlier page, or just "See Sec. 2. It applies."
            starts_line = "\n" in match.group() or not match.start()
            before = text[max(0, match.start() - 8) : match.start()]
            last = readings[-1]
            real = starts_line or last.capitals or _CLOSED_ITEM.search(before)
            lists = [last] if real else []
            continue
        same = [(item.style, item.kind) for item in lists]
        if (new.style, new.kind) in same:
            del lists[same.index((new.style, new.kind)) :]
        lists.append(new)
    return without_bullets(len(text))


def break_state(before: str, after: str) -> str:
    """The state of the break between two page bodies that follow each other."""

    end = before.rstrip().rstrip("\"”’')]").rstrip()
    start = after.lstrip()
    if not end or not start:
        return NOT_PROVEN
    if end[-1] in ",;:":
        return OPEN
    ended = end[-1] in ".!?"
    marker = _MARKER.match(start)
    if marker is not None:
        readings = _readings(marker, start)
        if _next_place(_open_lists(before.rstrip()), readings):
            return OPEN
        first = all(item.kind != "bullet" and item.at == 1 for item in readings)
        return CLOSED if ended and first else NOT_PROVEN
    if start[0] in _UNCLEAR_MARKS or _LONE_LETTER.match(start):
        return NOT_PROVEN
    small = start[0].islower() and not _ROMAN_PAGE_NUMBER.match(start)
    if small == ended:
        return NOT_PROVEN
    return OPEN if small else CLOSED


def state_after(pages: Mapping[int, str], number: int) -> str:
    """The state of the break between a page and the page that follows it."""

    before = page_body(pages, number)
    state = break_state(before, page_body(pages, number + 1))
    if state == CLOSED:
        # "Manual (3) Heat counts." has a page number or a third item: unclear.
        other = page_body(pages, number + 1, bracket_is_item=True)
        if break_state(before, other) == OPEN:
            return NOT_PROVEN
    return state
