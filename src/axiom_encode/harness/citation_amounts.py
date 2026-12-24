"""Where a citation's list of numbers ends and an amount begins.

`Under chapter 51 and 100 hours of work` cites one chapter and states an amount.
The citation patterns of the tokenizer and of numeric recall also read lists
(`chapters 51 and 100`), so a further number belongs to the citation only when
nothing says that it is an amount. It is an amount when

- a unit follows it: `§ 273.2, 30 days`, `§ 273.9-7 days`, `§ 8 und 100 Euro`;
- it shares the unit of the next number: `chapter 51 and 100 to 120 hours`; or
- it opens a series that ends in a unit: `chapter 51, 30, 60, and 90 days`.

The numbers that a plural needs belong to the citation: the second one, and the
one that `and` or `or` closes the list with. So `sections 3 and 4, 30 or 60 days`
states two amounts, and `sections 651, 661, and 60 percent` one. Only a unit of
time, money or rate takes them away: in `parts 271 and 273 households must` the
people are the subject of the sentence. Nor does a number with a decimal point
count people (`7 CFR 273.1, 273.4 Persons who ...`).

The patterns that use these fragments ignore case.
"""

from __future__ import annotations

_BLANKS = r"[ \t\u00a0\u2007\u2009\u202f]{0,8}"
# After a line break only a word in lower case goes on with the sentence; a
# capital letter opens a heading or a table row.
_GAP = rf"{_BLANKS}(?:\r?\n{_BLANKS}(?-i:(?=[a-zäöü%(])))?"
# Bounded, so that a page of numbers without spaces stays linear to read.
_NUMBER = r"\d++(?:[.,]\d++|[ \u00a0\u2009\u202f]\d{3}(?!\d)){0,6}+"
_WHOLE_NUMBER = r"\d++(?:,\d{3}){0,6}+(?!\.\d)"
_NUMBER_WORD = r"(?:one|two|four|five|six|nine|ten)"
_UNIT = (
    # What repeats the number in parentheses: `30 (thirty) days`.
    rf"(?:\([^()\n]{{1,24}}\){_BLANKS})?"
    r"(?:[%$€£¥]|-?(?:"
    r"(?:(?:business|calendar|consecutive|full|school|working)\s{1,8})?"
    r"(?:minutes?|hours?|days?|weeks?|months?|quarters?|years?)"
    r"|percent(?:age)?|per\s{1,8}cent(?:um)?|cents?|dollars?|pounds?|pence|euros?"
    r"|hundred|thousand|million|billion|times|or\s{1,8}(?:more|less|fewer)"
    r"|USD|EUR|GBP|CAD|AUD|NZD|DKK"
    r"|Prozent|vom\s{1,8}Hundert|(?:Arbeits|Kalender|Werk)?tage?n?"
    r"|Stunden?|Wochen?|Monate?n?|Jahre?n?"
    r"|pct|procent|kroner|dage|uger|måneder|år"
    r"|pour\s{1,8}cent|jours?|semaines?|mois|ans|dagen|weken|maanden|jaar"
    r")\b)"
)
_PEOPLE = (
    r"(?:persons?|people|members?|children|adults?|households?|dependents?"
    r"|individuals?|families|Personen|Kindern?)\b"
)
#: A number and its unit of time, money or rate.
MEASURED_AMOUNT = rf"(?:{_NUMBER}|{_NUMBER_WORD}){_GAP}{_UNIT}"
_AMOUNT = rf"(?:{MEASURED_AMOUNT}|(?:{_WHOLE_NUMBER}|{_NUMBER_WORD}){_GAP}{_PEOPLE})"
_RANGE = r"\s{0,8}(?:(?:or|to|through|oder|bis)\s{1,8}|[-–—]\s{0,8})"
_AND = r"\s{1,8}(?:and|und)\s{1,8}"
_TAKEN_FROM_THE_LIST = rf"(?:{MEASURED_AMOUNT}|{_NUMBER}{_RANGE}{_AMOUNT})"
#: At a number after `and`, `or`, `to` or a dash.
JOINED_AMOUNT = rf"(?:{_AMOUNT}|{_NUMBER}{_RANGE}{_AMOUNT})"
#: The dash of `§ 273.9-7 days`, which a deleted citation takes along: left
#: behind, it would read as the sign of the 7.
DASH_BEFORE_AMOUNT = rf"(?:[-–—](?={JOINED_AMOUNT}))?"
#: At a number after a comma.
LISTED_AMOUNT = (
    rf"(?:{JOINED_AMOUNT}|{_NUMBER}{_AND}{_AMOUNT}"
    rf"|(?:{_NUMBER}\s{{0,8}},\s{{0,8}}){{1,8}}+"
    rf"(?:{_NUMBER}(?:{_RANGE}|{_AND})|(?:and|or|und|oder)\s{{1,8}}){_AMOUNT})"
)


def further_numbers(
    item: str,
    *,
    conjunction: str,
    others: str,
    comma: str = r"\s*,\s*",
    plural: bool | None = None,
    comma_after_joiner: bool = True,
) -> str:
    """The rest of a citation's list, up to an amount.

    `conjunction`, `others` and `comma` are what may stand between two numbers:
    `and`, the other joining words with the dash, and the comma. `plural` says
    whether the citation's own word is a plural (`sections`), a singular
    (`chapter`) or shows neither (`7 CFR`). Without `comma_after_joiner` the
    commas come first and end at the first joining word.
    """

    second = rf"(?:{comma}(?!{_TAKEN_FROM_THE_LIST}){item})?" if plural else ""
    # `section 5 or 6`, but no `chapter 51 and 6`: a singular has one number.
    closing = others if plural is False else rf"(?:{conjunction}|{others})"
    joined = LISTED_AMOUNT if plural is False else JOINED_AMOUNT
    listed = rf"{comma}(?!{LISTED_AMOUNT})"
    return (
        rf"{second}(?:{listed}{item})*"
        rf"(?:{closing}(?!{_TAKEN_FROM_THE_LIST}){item})?"
        rf"(?:(?:{conjunction}(?!{joined})|{others}(?!{JOINED_AMOUNT})"
        rf"{'|' + listed if comma_after_joiner else ''}){item})*"
    )
