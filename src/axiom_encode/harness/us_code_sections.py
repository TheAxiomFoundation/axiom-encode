"""Which sections of the U.S. Code a text or a citation path names (#2212).

One stored document of the Code is a whole title, so a match of the document says
nothing about the section. Everything unclear counts as "names it".
"""

from __future__ import annotations

import re

# Segments as ``_normalized_citation_path_segments`` writes them ("1396r 8").
_TITLE = re.compile(r"\d+[a-z]?")
_SECTION = re.compile(r"\d+[0-9a-z]*(?: [0-9a-z]+)*")
# "us", "statute", title, section.
SECTION_DEPTH = 4
_DASHES = str.maketrans(dict.fromkeys("\u2010\u2011\u2012\u2013\u2014\u2212", "-"))
_DESIGNATORS = r"(?:\s*\([0-9A-Za-z]+\))*"
# "December 31, 2028" and "fiscal year 2028" are no section 2028.
_YEAR_BEFORE = re.compile(
    r"(?:\b(?:January|February|March|April|May|June|July|August|September|October"
    r"|November|December)(?:\s+\d{1,2},)?|\b(?:fiscal|calendar)\s+year)\s+$"
)
_ISO_DATE = re.compile(r"(?<![\w-])\d{4}-\d\d-\d\d(?!\d)")
_RANGE = re.compile(
    rf"(?<![\w-])(\d+)[A-Za-z]*(?:-\d+[a-z]*)?{_DESIGNATORS}"
    r"\s*(?:-+|\b(?:through|thru|to)\b)\s*(?:and\s+including\s+)?(?:sections?\s+)?(\d+)",
    re.I,
)
# Words for a law or a part of it that no section number bounds.
_WHOLE_PART = re.compile(
    r"\bet\.?\s+seq|\band\s+(?:the\s+)?following\s+sections?\b|\d\)*\s+and\s+following\b"
    r"|\bU\.?\s*S\.?\s*C\.?\s*(?:ch|pt|subch)"
    r"|\b(?:chapter|part|subtitle)s?\s+[^.;]{1,60}?\s+of\s+(?:such\s+)?(?:title|Code|Act)\b"
    r"|\b(?:chapter|part|subtitle)s?\s+[^.;]{1,60}?\s+of\s+the\s+Internal\s+Revenue\s+Code\b"
    r"|\bsub(?:chapter|part)s?\s+[0-9IVXA-Z]+\s+of\b"
    r"|\b(?:Act|Code|title)(?:\s+of\s+\d{4})?,?\s+(?:is|are)\s+(?:further\s+)?amended",
    re.I,
)


def us_code_section(segments: tuple[str, ...]) -> tuple[str, ...] | None:
    """The section that a path of the U.S. Code stands in, or None for any other path."""

    if (
        len(segments) >= SECTION_DEPTH
        and segments[:2] == ("us", "statute")
        and _TITLE.fullmatch(segments[2])
        and _SECTION.fullmatch(segments[3])
    ):
        return segments[:SECTION_DEPTH]
    return None


def text_names_section(text: str, section: str) -> bool:
    """Whether a text can speak about ``section`` ("2015", "1396r-8").

    It can when it prints the number of the section in any form but a date, when
    a range of numbers holds it, and when it names a part of the Code, or amends
    a whole act or title, without a number of a section.
    """

    text = _ISO_DATE.sub(" ", text.translate(_DASHES))
    # The forms of a link: "/us/usc/t7/s2017/a", "USC-prelim-title7-section2017".
    text = re.sub(r"(/[ts]|section|sec)(?=\d)", r"\1 ", text, flags=re.I)
    number = re.compile(rf"(?<![\w-]){re.escape(section)}(?!\w|-\w|\.\d)(\s*\()?", re.I)
    if any(
        match.group(1) or not _YEAR_BEFORE.search(text[: match.start()][-40:])
        for match in number.finditer(text)
    ):
        return True
    base = int(re.match(r"\d+", section).group())
    for first, last in _RANGE.findall(text):
        if len(last) < len(first):  # "2017-18" ends in 2018.
            last = first[: -len(last)] + last
        if int(first) <= base <= int(last):
            return True
    return bool(_WHOLE_PART.search(text))
