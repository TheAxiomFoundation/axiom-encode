"""Two number forms in a unit text that the start-date readers misread.

*A manual number* (#2781). "WAG 06-20-00" is a section of the Workers' Action
Guide, and it has the shape of a date. It is read as a number only where the
corpus row itself names the prefix: a metadata key ``<name>_toc_url`` with a
value links the table of contents of a manual, and the prefix is the initials
of that name (``workers_action_guide_toc_url`` gives ``WAG``). The prefix must
stand directly in front of the number. Every other number of that shape stays
a date.

*A range of years* (#2790). "2026-27" names the period that a text applies to,
but the year reader takes no year with a hyphen behind it.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping, Sequence

_CONTENTS_KEY = re.compile(r"(?P<name>[a-z]+(?:_[a-z]+)+)_toc_url")


def manual_prefixes(metadata: object) -> tuple[str, ...]:
    """The initials of each manual whose table of contents the row links."""

    prefixes: set[str] = set()
    for key, value in metadata.items() if isinstance(metadata, Mapping) else ():
        found = _CONTENTS_KEY.fullmatch(str(key))
        if found is not None and isinstance(value, str) and value.strip():
            words = found["name"].split("_")
            prefixes.add("".join(word[0] for word in words).upper())
    return tuple(sorted(prefixes))


# The hour in front of "PM": "3:00 PM 06-20-00" is a time and a date.
_CLOCK_TIME = re.compile(r"(?<![\d-])\d{1,2}(?::\d{2}){0,2}\s*\Z")


def without_manual_numbers(text: str, prefixes: Sequence[str]) -> str:
    """``text`` with each manual number blanked, at the same length.

    The form is a prefix, white space without a blank line and ``NN-NN-NN``. A
    prefix behind a number of one or two digits, or a clock time, is no prefix.
    """

    if not prefixes:
        return text

    def blanked(found: re.Match[str]) -> str:
        if _CLOCK_TIME.search(text, max(0, found.start() - 16), found.start()):
            return found.group(0)
        return found["lead"] + "#" * 8

    names = "|".join(re.escape(prefix) for prefix in prefixes)
    return re.sub(
        rf"(?<![\w.-])(?P<lead>(?:{names})(?:(?!\n\s*\n)\s)+)"
        r"\d{2}-\d{2}-\d{2}(?![\d/-])",
        blanked,
        text,
    )


_YEAR_RANGE = re.compile(
    r"(?<![\w.,$/\u2010-\u2014-])(?P<first>(?:19|20)\d{2})"
    r"[-/\u2010-\u2014](?P<last>(?:19|20)\d{2}|\d{2})"
    r"(?![\w/\u2010-\u2014-]|[.,]\d|\s*%)"
)
# "7 U.S.C. 2011-2036" and "sections 1911-1920": a range of sections.
_BEFORE_SECTIONS = re.compile(
    r"(?:\d\s+U\.?\s?S\.?\s?C\.?(?:\s?A\.?)?\s+(?:§{1,2}\s*)?"
    r"|\b[Ss]ections\s+)\Z"
)


def year_ranges(text: str) -> Iterator[tuple[int, int]]:
    """The place of each range of years that ``text`` prints.

    Either two full years, the later one last (``2006-2008``), or a year and
    the last two digits of the next one (``2026-27``, ``1999-00``). A number
    such as ``2025-39`` or ``2010-02`` is no range, and neither is a range
    directly behind "U.S.C." or "sections".
    """

    for found in _YEAR_RANGE.finditer(text):
        first, last = int(found["first"]), found["last"]
        if len(last) == 2 and int(last) != (first + 1) % 100:
            continue
        if len(last) == 4 and int(last) <= first:
            continue
        if _BEFORE_SECTIONS.search(text[max(0, found.start() - 20) : found.start()]):
            continue
        yield found.span()


def prints_year_range(text: str) -> bool:
    """Whether ``text`` prints a range of years (:func:`year_ranges`)."""

    return any(True for _place in year_ranges(text))
