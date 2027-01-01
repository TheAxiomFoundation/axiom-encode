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
_CHARACTERS = str.maketrans(
    # An em dash parts a heading from its text, another dash joins two numbers.
    dict.fromkeys("\u2010\u2011\u2012\u2013\u2212", "-")
    | {"\u2014": " - ", "\u200b": None}
    | dict.fromkeys("\u00b9\u00b2\u00b3\u2070\u2074\u2075\u2076\u2077\u2078\u2079", " ")
)
_DESIGNATORS = r"(?:\s*\([0-9A-Za-z]+\))*"
# "Public Law 96-422" holds no section number.
_LAW_NUMBER = re.compile(
    r"\b(?:Public\s+Laws?|Pub\.?\s*L\.?|P\.\s*L\.)\s*(?:No\.?\s*)?\d+-\d+", re.I
)
# "December 31, 2028" and "fiscal year 2028" are no section 2028.
_YEAR_BEFORE = re.compile(
    r"(?:\b(?:January|February|March|April|May|June|July|August|September|October"
    r"|November|December)(?:\s+\d{1,2},)?|\b(?:fiscal|calendar)\s+year)\s+$"
)
_ISO_DATE = re.compile(r"(?<![\w-])\d{4}-\d\d-\d\d(?!\d)")
_RANGE = re.compile(
    # A section with a hyphen has at most three digits behind it ("1395w-101").
    rf"(?<![\w-])(\d+)([A-Za-z]*)(?:-(?:\d{{1,2}}(?!\d)[a-z]*|\d{{3}}(?!\w)))?{_DESIGNATORS}"
    r"(?:\s+of\s+(?:such\s+|this\s+)?title(?:\s+\d+)?(?:,\s+United\s+States\s+Code,?)?)?"
    r"(\s*-+\s*|\s*\b(?:through|thru|to)\b\s*)"
    r"(?:and\s+including\s+)?(?:(?:sections?|secs?\.?|§+)\s*)?(\d+)",
    re.I,
)
_BETWEEN = re.compile(
    rf"\bbetween\s+(?:sections?\s+)?(\d+)[^\s()]*{_DESIGNATORS}"
    r"\s+and\s+(?:sections?\s+)?(\d+)",
    re.I,
)
# Words for a law or a part of it that no section number bounds.
_WHOLE_PART = re.compile(
    r"\bet\.?\s+seq|\band\s+(?:the\s+)?following\s+sections?\b|\d\)*\s+and\s+following\b"
    r"|\d\)*\s+ff\b"
    r"|\bU\.?\s*S\.?\s*C\.?\s*(?:ch|pt|subch)"
    r"|\b(?:chapter|part|subtitle)s?\s+[^.;]{1,60}?\s+of\s+(?:such\s+)?(?:title|Code|Act)\b"
    r"|\b(?:chapter|part|subtitle)s?\s+[^.;]{1,60}?\s+of\s+the\s+Internal\s+Revenue\s+Code\b"
    r"|\bsub(?:chapter|part)s?\s+[0-9IVXA-Z]+\s+of\b"
    r"|\bparts?\s+[0-9IVXA-Z]+\s+of\s+subchapter\b",
    re.I,
)
# "The Act of 2008 (as amended by section 4001) is amended": the whole act.
_WHOLE_AMENDED = re.compile(
    r"\b(?:Act|Code|title|(?:sub)?(?:chapter|part|title)\s+[0-9IVXA-Z]+)"
    r"(?:\s+of\s+\d{4})?"
    r"(?:\s*\((?:[^()]|\([^()]*\)){0,160}\)|,[^,;]{1,160},){0,3},?"
    r"\s+(?:is|are|shall\s+be)\s+(?:further\s+|hereby\s+)*(?:amended|repealed)\b",
    re.I,
)
# "Section 643(a) of the Internal Revenue Code", in front of such words: one section.
# Not where another act or a comma stands between: "Except as provided in section 4407
# of this Act, the Food and Nutrition Act of 2008 is amended".
_SECTION_OF = re.compile(
    r"\bsections?\s+\d(?:(?!amend|repeal|str(?:ik|uck))[^.;]){0,120}?\bof\b"
    r"((?:(?!amend|repeal|str(?:ik|uck))[^.;]){0,90})$",
    re.I,
)
_ANOTHER_ACT = re.compile(
    # At a comma directly in front of the match, the match names the other part itself
    # ("in section 4 of this Act, chapter 51 is amended").
    r"(?:,|\band)\s+(?:the|such|that)\b|,\s*$",
    re.I,
)


def _amends_one_section(front: str) -> bool:
    """Whether the words in front of "Act is amended" name one section of the act."""

    found = _SECTION_OF.search(front)
    return found is not None and not _ANOTHER_ACT.search(found[1])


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

    It can when it prints the number of the section in any form but a date or the
    number of a paragraph, when a range of numbers holds it, and when it names a part
    of the Code, or amends a whole act or title, without a number of a section.
    """

    text = text.translate(_CHARACTERS).replace("--", " - ")
    text = _ISO_DATE.sub(" ", _LAW_NUMBER.sub(" ", text))
    # "/us/usc/t7/s2017/a", "USC-prelim-title7-section2017", "7USC2017".
    text = re.sub(r"(/[ts]|sections?|sec|U\.?S\.?C\.?)(?=\d)", r"\1 ", text, flags=re.I)
    number = re.compile(rf"(?<![\w-]){re.escape(section)}(?!\w|-\w|\.\d)(\s*\()?", re.I)
    for match in number.finditer(text):
        # "(1)" is the number of a paragraph.
        alone = text[: match.start()].endswith("(") and text.startswith(
            ")", match.end()
        )
        if alone and len(section) < 3:
            continue
        if match.group(1) or not _YEAR_BEFORE.search(text[: match.start()][-40:]):
            return True
    base = int(re.match(r"\d+", section).group())
    ranges = [(first, last) for first, last in _BETWEEN.findall(text)]
    for first, letters, joint, last in _RANGE.findall(text):
        if letters and joint == "-" and len(last) < len(first):
            continue  # "1396r-8" is one section.
        ranges.append((first, last))
    for first, last in ranges:
        if len(last) < len(first):  # "2017-18" ends in 2018.
            last = first[: -len(last)] + last
        if int(first) <= base <= int(last):
            return True
    return bool(_WHOLE_PART.search(text)) or any(
        not _amends_one_section(text[max(0, match.start() - 220) : match.start()])
        for match in _WHOLE_AMENDED.finditer(text)
    )
