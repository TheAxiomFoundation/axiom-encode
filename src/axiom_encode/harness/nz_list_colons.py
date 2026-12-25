"""Which colons can end a paragraph of a New Zealand list (#3005).

New Zealand ends the paragraphs of some lists with a colon, and prints each label alone
on its line. The same colon opens a list. The next label tells which one it is: `c`
after paragraph (b) goes on with the list, and `a` or `i` begins a new one.
"""

import functools
import re

from .publisher_spans import _next_roman, _suffix_follows

# The number of a subsection ends the lists above it. A capital letter is a label of a
# list inside them, so the lists around it go on.
_LABEL_LINE = re.compile(
    r"^[^\S\r\n]*(?:(?P<letters>[a-z]+)|[0-9]+[A-Z]*)[^\S\r\n]*\r?$", re.MULTILINE
)
# A paragraph that opens so is on a case of its own. An amount or a description can be
# a part of one sum with the next one.
_CASE = re.compile(
    r"\s*(?:if|when|where|unless|in the case of|for an?)\b", re.IGNORECASE
)
_OTHER_CASE = re.compile(r"\s*(?:for any|in any other case)\b", re.IGNORECASE)
# Words above a list that add its paragraphs up, whatever they open with.
_ADDS_UP = re.compile(r"\b(?:all|both|each|sum|together|total)\b", re.IGNORECASE)


@functools.lru_cache(maxsize=16)
def nz_list_colons(text: str, corpus_citation_path: str) -> frozenset[int]:
    """The positions right behind the colons that close a paragraph on a case.

    The next line is the next label of the same list, and its paragraph is on a case
    too. What the colon closes is the whole paragraph or item from its label on, with
    the lists inside it. A list that adds its paragraphs up has no such colon.
    """

    if not corpus_citation_path.startswith("nz/"):
        return frozenset()
    lines = list(_LABEL_LINE.finditer(text))
    tokens = [line["letters"] for line in lines]
    ends = set()
    # The open paragraph and the open item: the label, where the words start, and
    # whether the list adds up.
    letter: str | None = None
    roman: tuple[int, str] | None = None
    letter_words = roman_words = above = 0
    letters_add_up = romans_add_up = False
    for index, (line, token) in enumerate(zip(lines, tokens, strict=True)):
        adds_up = _ADDS_UP.search(text, above, line.start()) is not None
        above = line.end()
        if token is None:
            letter = roman = None
            continue
        next_item = None if roman is None else _next_roman(roman, token)
        numeral = next_item or _next_roman(None, token)
        next_paragraph = (
            letter is not None
            and _suffix_follows(letter, token, "a")
            and (numeral is None or _is_paragraph(tokens[index + 1 :], token, numeral))
        )
        closed = None
        if next_paragraph:
            closed = None if letters_add_up else letter_words
        elif next_item:
            closed = None if romans_add_up else roman_words
        if next_paragraph or token == "a":
            letters_add_up = letters_add_up if next_paragraph else adds_up
            letter, roman, letter_words = token, None, line.end()
        elif numeral:
            romans_add_up = romans_add_up if next_item else adds_up
            roman, roman_words = numeral, line.end()
        if (
            closed is None
            or not _CASE.match(text, closed)
            or not (_CASE.match(text, above) or _OTHER_CASE.match(text, above))
        ):
            continue
        end = line.start()
        while text[end - 1].isspace():
            end -= 1
        if text[end - 1] == ":":
            ends.add(end)
    return frozenset(ends)


def _is_paragraph(
    later: list[str | None], token: str, numeral: tuple[int, str]
) -> bool:
    """Whether `i` after (h), or `v` after (u), is a paragraph and no item of a list.

    The next label tells it that goes on from one of the two: `j` or `ii`. A list has
    two items at least, so without such a label it is a paragraph.
    """

    for label in later:
        if label is None or label == "i":
            return True
        next_paragraph = _suffix_follows(token, label, "a")
        # `ia` can come after both, so it tells nothing.
        if next_paragraph != (_next_roman(numeral, label) is not None):
            return next_paragraph
    return True
