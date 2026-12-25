"""Where a colon ends a paragraph of a New Zealand list, as a semicolon does (#3005).

New Zealand ends the paragraphs of some lists with a colon, and prints each label alone
on its line. The same colon opens a list. The next label tells which one it is: `c`
after paragraph (b) goes on with the list, and `a` or `i` begins a new one.
"""

import functools
import re

from .publisher_spans import _next_roman, _suffix_follows

# A subsection's number and a capital letter end the lists above them.
_LABEL_LINE = re.compile(
    r"^[^\S\r\n]*(?:(?P<letters>[a-z]{1,6})|[0-9]+[A-Z]*|[A-Z]{1,2})[^\S\r\n]*\r?$",
    re.MULTILINE,
)


@functools.lru_cache(maxsize=16)
def nz_list_colons(text: str, corpus_citation_path: str) -> frozenset[int]:
    """The positions right behind the colons that end a paragraph or an item."""

    if not corpus_citation_path.startswith("nz/") or ":" not in text:
        return frozenset()
    lines = list(_LABEL_LINE.finditer(text))
    tokens = [line["letters"] for line in lines]
    ends = set()
    letter: str | None = None
    roman: tuple[int, str] | None = None
    for index, (line, token) in enumerate(zip(lines, tokens, strict=True)):
        if token is None:
            letter = roman = None
            continue
        next_letter = letter is not None and _suffix_follows(letter, token, "a")
        numeral = None if roman is None else _next_roman(roman, token)
        opens = numeral is None and token == "i"
        if opens:
            numeral = 1, ""
        if next_letter and numeral is not None:
            # Is `i` paragraph (i) after (h), or the first item of a list in (h)?
            next_letter = _is_paragraph(tokens[index + 1 :], token, numeral)
        if next_letter:
            letter, roman = token, None
        elif numeral is not None:
            roman = numeral
        elif token == "a":
            letter, roman, opens = token, None, True
        else:
            # A word such as "and" on a line of its own, or a label out of order.
            continue
        if opens and not next_letter:
            continue
        end = line.start()
        while end and text[end - 1].isspace():
            end -= 1
        if end and text[end - 1] == ":":
            ends.add(end)
    return frozenset(ends)


def _is_paragraph(
    later: list[str | None], token: str, numeral: tuple[int, str]
) -> bool:
    """Whether the next label that goes on from ``token`` reads it as a letter.

    A list has two items at least, so without such a label it is a letter too.
    """

    for label in later:
        if label is None or label == "i" or _suffix_follows(token, label, "a"):
            return _next_roman(numeral, label or "") is None
        if _next_roman(numeral, label) is not None:
            return False
    return True
