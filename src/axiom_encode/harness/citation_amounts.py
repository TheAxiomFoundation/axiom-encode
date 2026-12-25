"""Where a citation's list of numbers ends and an amount begins.

`Under chapter 51 and 100 hours of work` cites one chapter and states an amount.
The citation patterns of the tokenizer and of numeric recall also read lists
(`chapters 51 and 100`), so a further number belongs to the citation only when
nothing says that it is an amount. It is an amount when

- a unit follows it: `§ 273.2, 30 days`, `§ 273.9-7 days`, `§ 8 und 100 Euro`;
- it shares the unit of the next number: `chapter 51 and 100 to 120 hours`; or
- it opens a series of any length that ends in a unit: `chapter 51, 30, 60, and 90
  days`, `chapter 51, 30, 60, 90 days`.

A number of the citation itself must never be asked for. So

- a series and `100 and 120 hours` count only where the citation has all its numbers:
  after a singular (`chapter 51`), or after the `and` or `or` that closes the list of
  a plural (`chapters 51 and 52, 30, 60, and 90 days`). In `sections 3, 4, 5, and 90
  days` and in `7 CFR 273, 274, and 90 days` only the 90 is an amount;
- a further number of a list, and the one that closes it, belongs to the citation
  unless a unit of time, money or rate follows: `parts 271 and 273 households must`
  states no amount. After a section with a point, though, a whole number is no
  section: `7 CFR § 273.9, 7 persons`;
- a number with a decimal point counts no people and shares no unit (`7 CFR 273.1,
  273.4 persons`), and an English unit starts with a small letter (`273.4 Days of
  absence` is a heading);
- `$500` and `or more stringent law` after a number are no unit of it.

`30,60 days` and `30,60, and 90 days` print no blank after the comma. The tokenizer
would read 30.6 there, so the 30 stays with the citation: only 60 and 90 are read.

The patterns that use these fragments ignore case.
"""

from __future__ import annotations

import re

_BLANKS = r"[ \t\u00a0\u2007\u2009\u202f]{0,8}"
# After a line break only a word in lower case goes on with the sentence; a
# capital letter opens a heading or a table row.
_GAP = rf"{_BLANKS}(?:\r?\n{_BLANKS}(?-i:(?=[a-zäöü%(])))?"
# Bounded, so that a page of numbers without spaces stays linear to read.
_NUMBER = r"\d++(?:,\d{3}(?!\d)|\.\d++){0,6}+"
# Only the euro reader combines these groups. Otherwise "1 000 dollars"
# would introduce a demand for 1.
_GROUPED_EUROS = (
    rf"\d{{1,3}}(?:[ \u00a0\u202f]\d{{3}}){{1,6}}+{_GAP}(?:€|euros?\b|EUR\b)(?!\s*\d)"
)
_DECIMAL_COMMA = r"\d++(?:\.\d{3}){0,6}+,\d++"
_WHOLE_NUMBER = r"\d++(?:,\d{3}(?!\d)){0,6}+"
_NUMBER_WORD = r"(?:one|two|four|five|six|nine|ten)"
_SMALL_LETTER = r"(?-i:(?![A-Z]))"
_TIME = (
    r"(?:(?:business|calendar|consecutive|full|school|working)\s{1,8})?"
    r"(?:minutes?|hours?|days?|weeks?|months?|quarters?|years?)"
)
_PEOPLE = (
    rf"(?:{_SMALL_LETTER}(?:persons?|people|members?|children|adults?|households?"
    r"|dependents?|individuals?|families)|Personen|Kindern?)\b"
)
# `6 or more members`, but not `273.4 or more stringent law`.
_OR_MORE = (
    r"or\s{1,8}(?:more|less|fewer)"
    rf"(?=\s{{0,8}}(?:\Z|[.,;:)]|{_PEOPLE}|{_TIME}\b|dollars?\b))"
)
_ENGLISH_UNIT = (
    # `4 $500` prints two numbers, and the sign belongs to the second.
    r"[$£¥](?!\s*\d)|-?" + _SMALL_LETTER + rf"(?:{_TIME}"
    r"|percent(?:age)?|per\s{1,8}cent(?:um)?|(?:cents?|dollars?|pounds?|pence)(?!\s*\d)"
    rf"|hundred|thousand|million|billion|times|{_OR_MORE})\b"
    r"|-?(?:USD|GBP|CAD|AUD|NZD)\b(?!\s*\d)"
)
_OTHER_UNIT = (
    r"%|€(?!\s*\d)|-?(?:(?:euros?|EUR|DKK|kroner)(?!\s*\d)"
    r"|Prozent|vom\s{1,8}Hundert|(?:Arbeits|Kalender|Werk)?tage?n?"
    r"|Stunden?|Wochen?|Monate?n?|Jahre?n?"
    r"|pct|procent|dage|uger|måneder|år"
    r"|pour\s{1,8}cent|jours?|semaines?|mois|ans|dagen|weken|maanden|jaar"
    r")\b"
)
# What repeats the number in parentheses: `30 (thirty) days`.
_SMALL = "one two three four five six seven eight nine ten eleven twelve".split()
_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
# Keep the two readings paired. A qualifier or a different number in
# parentheses does not connect the preceding number to the unit.
_REPEATED = "|".join(
    rf"{number}{_BLANKS}\((?:{number}|{word})\)"
    for number, word in [
        *enumerate(_SMALL, 1),
        *((10 * i, word) for i, word in enumerate(_TENS, 2)),
        (100, "one hundred"),
    ]
)
_REPEATED += "|" + "|".join(
    rf"{word}{_BLANKS}\({number}\)" for number, word in enumerate(_SMALL, 1)
)
#: A number and its unit of time, money or rate.
_MEASURED_AMOUNT = (
    rf"(?:(?:{_NUMBER}|{_NUMBER_WORD}|{_REPEATED}){_GAP}(?:{_ENGLISH_UNIT}|{_OTHER_UNIT})"
    rf"|{_DECIMAL_COMMA}{_GAP}(?:{_OTHER_UNIT})|{_GROUPED_EUROS})"
)
_COUNTED_PEOPLE = rf"(?:{_WHOLE_NUMBER}|{_NUMBER_WORD}){_GAP}{_PEOPLE}"
_AMOUNT = rf"(?:{_MEASURED_AMOUNT}|{_COUNTED_PEOPLE})"
_TO = r"(?:to|through|bis)\s{1,8}|[-–—]\s{0,8}"
_AND = r"\s{1,8}(?:and|und)\s{1,8}"
#: At a number that a citation's list can still reach: `sections 3, 4 or 90 days`.
AMOUNT_IN_LIST = rf"(?:{_MEASURED_AMOUNT}|{_WHOLE_NUMBER}\s{{0,8}}(?:{_TO}){_AMOUNT})"
#: At a number after a citation that has all its numbers, or after its dash.
JOINED_AMOUNT = (
    rf"(?:{_AMOUNT}|{_WHOLE_NUMBER}\s{{0,8}}(?:{_TO}|(?:or|oder)\s{{1,8}}){_AMOUNT})"
)
#: The dash of `§ 273.9-7 days`, which a deleted citation takes along: left
#: behind, it would read as the sign of the 7.
DASH_BEFORE_AMOUNT = rf"(?:[-–—](?={JOINED_AMOUNT}))?"
#: As `JOINED_AMOUNT`, and at the first number of a series. The series is read once,
#: there, so its length has no limit.
_SERIES_AMOUNT = (
    rf"(?:{JOINED_AMOUNT}|{_WHOLE_NUMBER}{_AND}{_AMOUNT}"
    rf"|(?:{_WHOLE_NUMBER}\s{{0,8}},\s{{1,8}})++(?:{_WHOLE_NUMBER}"
    rf"(?:\s{{0,8}}(?:{_TO})|\s{{1,8}}(?:and|or|und|oder)\s{{1,8}})"
    rf"|(?:and|or|und|oder)\s{{1,8}})?{_AMOUNT})"
)
#: What stands for the section that numeric recall deletes from `7 CFR § 273.2 30
#: days`. Without it, the tokenizer would take the 30 for the section.
DELETED_SECTION = "\ue000"
_CODE_BEFORE = re.compile(
    r"\b(?:U\.?\s?S\.?\s?C\.?|C\.?\s?F\.?\s?R\.?|C\.?\s?C\.?\s?R\.?)\s{1,8}\Z",
    re.IGNORECASE,
)
# A list marker can stand between them: `7 CFR § 273.24 (a) 80 hours`.
_AMOUNT_AHEAD = re.compile(
    rf"(?:\s{{0,8}}\([a-z\d]{{1,4}}\))?\s{{0,8}}{_SERIES_AMOUNT}", re.IGNORECASE
)


def deleted_section(citation: re.Match[str]) -> str:
    """What numeric recall leaves of a citation: nothing, or `DELETED_SECTION`."""

    text, start = citation.string, citation.start()
    if _CODE_BEFORE.search(text[max(0, start - 40) : start]) and _AMOUNT_AHEAD.match(
        text, citation.end()
    ):
        return DELETED_SECTION
    return ""


def further_numbers(
    item: str,
    *,
    conjunction: str,
    others: str,
    sections: bool = False,
    ranges: bool = False,
    comma: str = r"\s*,\s*",
    plural: bool | None = None,
    comma_after_joiner: bool = True,
) -> str:
    """The rest of a citation's list, up to an amount.

    `conjunction`, `others` and `comma` are what may stand between two numbers:
    `and`, the other joining words with the dash, and the comma. `ranges` says that
    the others mean a range, which closes no list. `plural` says whether the
    citation's own word is a plural (`sections`), a singular (`chapter`) or shows
    neither (`7 CFR`). Without `comma_after_joiner` the commas come first and end at
    the first joining word.
    """

    # For section lists consume "item, " at each step, leaving the final
    # item to the end. The guard can then inspect the current section,
    # even after another item or with a long final component (1.1441).
    before, after = (item, "") if sections else ("", item)
    series = JOINED_AMOUNT if plural is None else _SERIES_AMOUNT

    def step(joiner: str, amount: str) -> str:
        """A further number of the list, unless an amount or a series begins there."""
        guard = ""
        if amount != _SERIES_AMOUNT:
            section = rf"(?=\d+[a-z]*\.\d){item}|" if sections else ""
            guard = rf"(?!(?:{section}{before}(?<=\))){joiner}{_SERIES_AMOUNT})"
        return rf"{guard}{before}{joiner}(?!{amount}){after}"

    # Within a run, only a completed section starts another series check.
    commas = rf"(?:{step(comma, series)}(?:{step(comma, JOINED_AMOUNT)})*)?"
    after_joiner = commas if comma_after_joiner else ""
    joined = (
        rf"(?:(?:{step(conjunction, series)}|{step(others, JOINED_AMOUNT)})"
        rf"{after_joiner})*"
    )
    if plural is False:
        # `section 5 or 6`, but no `chapter 51 and 6`: a singular has one number.
        alternate = step(others, AMOUNT_IN_LIST)
        return rf"{commas}(?:{alternate}{after_joiner})?{joined}{before}"
    closing = rf"(?:{conjunction}|{others})"
    closed = rf"{after_joiner}{joined}"
    open_commas = rf"(?:{step(comma, AMOUNT_IN_LIST)})*"
    open_list = open_commas
    if ranges:
        more = open_commas if comma_after_joiner else ""
        open_list += rf"(?:{step(others, AMOUNT_IN_LIST)}{more})*"
    open_list += rf"(?:{step(closing, AMOUNT_IN_LIST)}{closed})?"
    return open_list + before
