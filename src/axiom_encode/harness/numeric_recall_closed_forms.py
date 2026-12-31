"""Closed forms that complete-source numeric recall discharges in US units.

Each rule recognizes one whole printed form whose grammar proves what its
numbers are. A form that is incomplete, or whose end a unit word, a percent
sign or an operator follows, keeps every number. A discharge removes only the
occurrences inside its own span; the same value elsewhere keeps its demand.

Rules (registered in ``numeric_recall_structural_labels``):

``unit-reading/english-article-an``
    The tokenizer reads ``<number> an`` as a number of years (French ``un an``)
    and adds the value in months: ``PAGE 8`` before ``an indication`` gives 96,
    ``$10 an hour`` gives 120. In a US unit ``an`` is the English article, so
    that derived reading is dropped. The printed number itself (8, 10) is
    another occurrence and keeps its demand.
``list-ordinal/paragraph-run``
    A run of labels ``N.``, ``N)`` or ``(N)`` of one form, ``n, n + 1, ...``
    with no gap, where every label opens a paragraph (the unit starts there, or
    a blank line is before it) and every item starts with a capital letter. A
    run that starts at 1 needs two members; its first label may also follow the
    word ``Example`` or ``Examples`` that alone opens the paragraph. A run that
    starts above 1 needs three members, and its first label must be the first
    label of its form on a unit that is a page (the list opened on the page
    before). A run whose numbers count or key its items, or with an item that
    starts with a unit of quantity, is refused. A run that starts above 1 is
    also refused when any item starts with a unit or a known counted noun
    (``7) Persons ...``; the list of nouns only refuses and is not complete),
    when all items start with the same word, or when every first word ends in
    ``s``.
``citation/public-law-number``
    ``P.L. <congress>-<law>`` (also ``Pub. L.``, ``Public Law``, with ``No.``),
    and the further ``<n>-<n>`` numbers of a list that one pair of parentheses
    encloses: ``(P.L. 99-498 and 100-50)``.
``citation/us-code-hyphen-section``
    ``Section <n><letters>-<n> et seq. of [the] [U.S. Code] Title <n>``: the
    section number (``300x-21``).
``citation/us-code-comma-et-seq``
    The title and section in a parenthesized citation such as
    ``(42 U.S.C., 651 et seq.)``, including the comma and closing words.
``citation/treasury-regulation-section``
    In 26 CFR, a section with a parenthesized letter before the hyphen,
    such as ``§ 1.661(c)-1``. A plain section can lead or continue the list.
``reference/example-in-paragraph``
    In federal regulations, the example number in a complete reference
    such as ``Example 1 in paragraph (e)(5) of this section``.
``citation/us-code-title``
    ``<title> U.S.C. chapter <n>`` (also ``part``, ``section`` and their
    plurals) or ``<title> United States Code section <n>`` (also ``U.S.
    Code``; singular words only, because ``3 United States Code sections`` counts
    sections): the title, a number from 1 to 54, one space before the name. The
    number behind the word is not touched. ``<title> U.S.C. Sec. <n>`` needs an open
    bracket, a comma or a word like ``under`` before the title: in a table, ``42`` can
    be the value of a row whose next column names the law.
``citation/federal-guidance-number``
    ``Admin. Notice A-<n>-<n>`` and ``Policy Memo <n>-<n>-<n>``, with ``No.`` or
    ``#``. A number of two parts (``Administrative Notice 97-44``, ``Policy Memo
    82-4``) and a list after the plural (``Policy Memos 81-1, 81-5, and 81-13``)
    also need an end of the citation behind them: a closing mark, the end of the
    text, ``dated``, ``re:``, ``(Part A``, ``and Admin``, or a comma before
    ``dated``, ``issued``, ``Indexed`` or ``No. <n>``. Name and number stand on
    one line. ``Memo 01/29/97`` is a date and is not read.
``citation/amendments-act-year``
    ``<Name> Act Amendments of <year>`` with two words of a name before ``Act``,
    and the amendments laws without ``Act`` in their name that
    ``_AMENDMENTS_LAWS`` lists (``Social Security Amendments of 1983``): the
    year.
``citation/lower-case-act-year``
    ``the <name> act of <year>`` in lower case, as some state codes print it, for
    the federal laws that ``_LOWER_CASE_ACTS`` lists (``the trade act of 1974``):
    the year. No blank line stands inside the name. The capitalized form is read
    elsewhere.
``citation/revenue-code-sections``
    ``Internal Revenue Codes <n> and <n>``: the sections of the list, of three
    or four digits, when the citation ends behind them.
``citation/cfr-part-list``
    ``<title> CFR <part>.<section>; <part>.<section>``: every further section,
    when a parenthesis encloses the whole list and each part has three digits
    or more and is in the same hundred as the first (``(7 CFR 273.2(g)(1);
    274.1)``).
``form-code/virginia-full``
    The complete form code of the Virginia Department of Social Services,
    ``032-<2 digits>-<3 or 4 digits>-<2 digits>-eng`` or ``-spa``, in a unit of
    that department's manuals.
``address/state-zip``
    ``<City>, <state code or D.C.> <ZIP>``: the ZIP code. The house number
    before it too, when the text between them is a whole street name with its
    suffix, an optional directional and suite, and the city. A street name that
    starts with a spelled number keeps the number before it.

The numbers that only name something (an OMB control number, a Public Act, the year
of a date before an amount, a section heading, a footnote, the count of a list, the
time zone of a signature) are in ``numeric_recall_identifier_forms``.
"""

from __future__ import annotations

import re
from collections.abc import Iterator

from axiom_encode.harness.numeric_recall_identifier_forms import (
    IDENTIFIER_FORM_RULES,
    identifier_form_spans,
)

RULE_ENGLISH_ARTICLE = "unit-reading/english-article-an"
RULE_PARAGRAPH_RUN = "list-ordinal/paragraph-run"
RULE_PUBLIC_LAW = "citation/public-law-number"
RULE_US_CODE_SECTION = "citation/us-code-hyphen-section"
RULE_US_CODE_COMMA = "citation/us-code-comma-et-seq"
RULE_TREASURY_SECTION = "citation/treasury-regulation-section"
RULE_EXAMPLE_PARAGRAPH = "reference/example-in-paragraph"
RULE_US_CODE_TITLE = "citation/us-code-title"
RULE_FEDERAL_GUIDANCE = "citation/federal-guidance-number"
RULE_AMENDMENTS_YEAR = "citation/amendments-act-year"
RULE_LOWER_CASE_ACT_YEAR = "citation/lower-case-act-year"
RULE_REVENUE_CODE = "citation/revenue-code-sections"
RULE_CFR_LIST = "citation/cfr-part-list"
RULE_VIRGINIA_FORM = "form-code/virginia-full"
RULE_STATE_ZIP = "address/state-zip"

#: The registered rules and what each proves.
CLOSED_FORM_RULES = {
    RULE_ENGLISH_ARTICLE: "a years reading of the English article `an`",
    RULE_PARAGRAPH_RUN: "a label of a consecutive run whose labels open paragraphs",
    RULE_PUBLIC_LAW: "the number of a Public Law citation",
    RULE_US_CODE_SECTION: "the hyphenated section of a whole U.S. Code citation",
    RULE_US_CODE_COMMA: "the title and section in a parenthesized U.S.C., et seq. citation",
    RULE_TREASURY_SECTION: "a Treasury regulation section with a letter before the hyphen",
    RULE_EXAMPLE_PARAGRAPH: "the example number in a paragraph of this section",
    RULE_US_CODE_TITLE: "the title of a U.S. Code citation of a chapter or section",
    RULE_FEDERAL_GUIDANCE: "the number of an administrative notice or policy memo",
    RULE_AMENDMENTS_YEAR: "the year in the name of an amendments act",
    RULE_LOWER_CASE_ACT_YEAR: "the year in the lower-case name of a federal act",
    RULE_REVENUE_CODE: "a section of a list after `Internal Revenue Codes`",
    RULE_CFR_LIST: "a further section of a parenthesized CFR citation list",
    RULE_VIRGINIA_FORM: "a complete form code of the Virginia department",
    RULE_STATE_ZIP: "the ZIP code or house number of a whole postal address",
    **IDENTIFIER_FORM_RULES,
}

_Span = tuple[int, int]

# -- the English article -------------------------------------------------------


def english_article_spans(text: str) -> Iterator[_Span]:
    """The whole span of each `<number> an` that the tokenizer reads as years."""

    from axiom_encode.harness.validator_pipeline import _YEAR_DURATION_PATTERN

    for match in _YEAR_DURATION_PATTERN.finditer(text):
        if re.search(r"\s[Aa][Nn]\Z", match.group(0)):
            yield match.span()


# -- paragraph lists -----------------------------------------------------------

# The text of its line before a label, and the end of the text before that line.
_LABEL_OPENING = re.compile(r"[ \t]*(?:(?P<example>Examples?)[ \t]+)?")
_BLANK_LINE_BEFORE = re.compile(r"\n[ \t]*\r?\n\Z")
_ABOVE_WINDOW = 64
_DAY_KIND_SUBJECT = re.compile(
    r"[ \t]+(?:Business|Calendar|Working)[ \t]+(?!(?i:days?|weeks?|months?|quarters?|years?)\b)[a-z]"
)


def paragraph_run_labels(
    text: str, *, corpus_citation_path: str
) -> Iterator[tuple[_Span, _Span]]:
    """The digits and the whole label of every member of a proven run."""

    from axiom_encode.harness import numeric_recall_structural_labels as labels
    from axiom_encode.harness.source_completeness import _MORE_VALUE_AFTER

    page_unit = labels._PAGE_UNIT.fullmatch(
        corpus_citation_path.strip("/").rsplit("/", 1)[-1]
    )
    for form in labels._LIST_FORMS.values():
        tokens = list(form.finditer(text))
        found = []
        for match in tokens:
            line = text.rfind("\n", 0, match.start()) + 1
            opening = _LABEL_OPENING.fullmatch(text, line, match.start())
            above = text[max(0, line - _ABOVE_WINDOW) : line]
            if opening is None or not (
                _BLANK_LINE_BEFORE.search(above)
                or (line <= _ABOVE_WINDOW and not above.strip())
            ):
                continue
            label = labels._inline_label(text, match, "line")
            if opening["example"] and label.value != 1:
                continue
            counted = _MORE_VALUE_AFTER.match(text, match.end()) is not None
            # `Working hours ...` names a subject; `Working days` is a unit.
            item = label.item or _DAY_KIND_SUBJECT.match(text, match.end()) is not None
            found.append((label, counted, item))
        index = 0
        while index < len(found):
            end = index + 1
            while (
                end < len(found)
                and found[end][0].value == found[end - 1][0].value + 1
                and found[end][0].label[0] - found[end - 1][0].label[0]
                <= labels.INLINE_RUN_WINDOW
            ):
                end += 1
            run = [label for label, _counted, _item in found[index:end]]
            counted = [count for _label, count, _item in found[index:end]]
            plain = all(item for _label, _counted, item in found[index:end])
            opens = (
                run[0].value == 1
                and len(run) >= 2
                and not (all(counted[1:]) and len({x.word for x in run}) == 1)
            )
            continues = (
                run[0].value > 1
                and len(run) >= 3
                and not any(counted)
                # Rows of one schedule (`6) Income limit is ...`) and counts of
                # plural nouns (`4) Quarters ...`) repeat the form of the item.
                and len({label.word for label in run}) > 1
                and not all(label.word.endswith("s") for label in run)
                and page_unit is not None
                and tokens[0].span() == run[0].label
            )
            # `1. ... 2. ... 4.`: the label that follows skips a number.
            gap = (
                end < len(found)
                and found[end][0].value > run[-1].value + 1
                and found[end][0].label[0] - run[-1].label[0]
                <= labels.INLINE_RUN_WINDOW
            )
            if (
                plain
                and (opens or continues)
                and not gap
                and not labels._inline_run_counts_its_items(run)
            ):
                for label in run:
                    yield label.digits, label.label
            index = end


# -- citations, form codes and addresses ---------------------------------------

_PUBLIC_LAW = r"(?:P\.[ \t]?L\.|Pub\.?[ \t]?L\.|Public[ \t]+Law)(?:[ \t]*No\.)?"
_LAW_NUMBER = r"[1-9][0-9]{0,2}[ \t]?[-–][ \t]?[1-9][0-9]{0,3}"
# A further number of a list has no `P.L.` of its own: its Congress is 60 or
# later, so that a range of ages or days (`18-49`) is not one.
_LISTED_LAW = r"(?:[6-9][0-9]|1[0-9]{2})[ \t]?[-–][ \t]?[1-9][0-9]{0,2}"
_PUBLIC_LAW_CITATION = re.compile(
    rf"(?<![\w.]){_PUBLIC_LAW}\s*(?P<number>{_LAW_NUMBER})(?![\w–-])"
)
_PUBLIC_LAW_LIST = re.compile(
    rf"\({_PUBLIC_LAW}\s*{_LAW_NUMBER}"
    rf"(?P<rest>(?:,[ \t]*{_LISTED_LAW})*,?\s+and\s+{_LISTED_LAW})\)"
)
_US_CODE_SECTION = re.compile(
    r"(?<![\w.])[Ss]ection[ \t]+(?P<section>[1-9][0-9]{0,4}[a-z]{1,2}-[ \t]?[1-9][0-9]{0,2}"
    r"[a-z]?)\s+et\.?\s+seq\.?,?\s+of\s+(?:the\s+)?"
    r"(?:(?:U\.S\.|United\s+States)\s+Code,?\s+)?Title\s+[1-9][0-9]?(?![\w-])"
)

# One space or one line break: a tab, a run of spaces and a blank line can part
# two cells or paragraphs.
_ONE_GAP = r"(?: | ?\n ?)"
_US_CODE_COMMA = re.compile(
    r"\( ?(?P<title>[1-9]|[1-4][0-9]|5[0-4]) (?:U\.S\.C\.|U\. S\. C\.),"
    rf"{_ONE_GAP}(?P<section>[1-9][0-9]{{0,4}}) et seq\. ?\)"
)
_TREASURY_START = re.compile(r"(?:§§?[ \t]*|\b[Ss]ections?[ \t]+)")
_TREASURY_JOIN = re.compile(
    r"(?:,[ \t]*(?:(?:and|or)[ \t]+)?|[ \t]+(?:and|or|through|to)[ \t]+)(?:§[ \t]*)?"
)
_TREASURY_SECTION = re.compile(
    r"[0-9]{1,3}\.[0-9]{1,4}[A-Z]?(?P<letter>\([a-z]{1,2}\))?(?:\([0-9]+\))?"
    r"-[0-9]{1,2}[A-Z]{0,2}(?!\w|\.\d)(?:\([A-Za-z0-9]+\))*"
)
_EXAMPLE_PARAGRAPH = re.compile(
    r"\bExample (?P<number>[0-9]{1,2}) (?:in|of) paragraph (?:\([A-Za-z0-9]+\))+"
    r" of this section\b"
)
_US_CODE_TITLE = re.compile(
    r"(?<!\w)(?P<title>[1-9]|[1-4][0-9]|5[0-4]) "
    rf"(?:U\. ?S\. ?C\.,?{_ONE_GAP}(?:chapter|part|section)s?"
    rf"|(?:U\.S\.|United{_ONE_GAP}States){_ONE_GAP}Code,?{_ONE_GAP}"
    rf"(?:chapter|part|section)){_ONE_GAP}[1-9]"
    r"[0-9]{0,4}(?![0-9])"
)
_US_CODE_TITLE_BEFORE_SEC = re.compile(
    r"(?:[(\[,;]\s*|\b(?i:under|in|by|to|of|with|from|at|and|or|see|title)\s+)"
    r"(?P<title>[1-9]|[1-4][0-9]|5[0-4]) "
    rf"U\. ?S\. ?C\.,?{_ONE_GAP}[Ss]ecs?\.{_ONE_GAP}[1-9][0-9]{{0,4}}(?![0-9])"
)

# A column of ages, limits or rates: `Age limit Authority` above `Under 18 U.S.C. Sec.`
_VALUE_HEADING = re.compile(r"(?i:\b(?:ages?|limits?|rates?)\b)")


def _is_under_a_value_heading(text: str, start: int) -> bool:
    """Whether one of the two lines above names an age, a limit or a rate."""

    above = text[: text.rfind("\n", 0, start) + 1].rstrip()
    lines = [line for line in above[-_HEADING_WINDOW:].split("\n") if line.strip()]
    return any(_VALUE_HEADING.search(line) for line in lines[-2:])


_HEADING_WINDOW = 2000


# What may stand after a citation whose number alone does not prove it: the end
# of the text, a closing mark, or a word that goes on with the citation. A unit
# word, an adjective before one ("81-5 and 30-60 consecutive days") and a verb
# ("529, 530 and 2000 is the limit") keep every number. A comma or an open
# parenthesis can stand before a unit too ("10-30 (days)", "18-49, years of
# age"), so that a word of the citation must follow it.
_CITATION_ENDS = (
    r"(?=[ \t]?[).;:](?!\d)|,[ \t]+(?:dated|issued|Indexed)\b|,[ \t]+No\.[ \t]*\d"
    r"|[ \t]+(?:dated\b|re:|\([ \t]*Part[ \t]+[A-Z0-9]|and[ \t]+Admin)|\s*\Z)"
)


def _guidance_pattern(name: str, whole: str, short: str) -> re.Pattern[str]:
    """One number of a series, or after the plural name a whole list of them.

    ``whole`` proves itself (`A-39-97`, `99-10-09`); ``short`` (`82-4`) can be
    a range, so that it and every list need an end of the citation.
    """

    number = rf"(?:{whole}|{short})"
    listed = rf"{number}(?:,[ \t]+{number})*,?[ \t]+and[ \t]+{number}"
    return re.compile(
        rf"(?<![\w.]){name}(?:(?<=s[ \t])(?P<list>{listed}){_CITATION_ENDS}"
        rf"|(?P<whole>{whole})(?![\w/–-])|(?P<short>{short}){_CITATION_ENDS})"
    )


_FEDERAL_GUIDANCE = (
    _guidance_pattern(
        r"Admin(?:istrative|\.)?[ \t]+Notices?(?:[ \t]*\(AN\))?(?:[ \t]*No\.)?[ \t]",
        r"A-[1-9][0-9]{0,2}-[0-9]{2,4}",
        r"[1-9][0-9]{0,2}-[0-9]{2,4}",
    ),
    _guidance_pattern(
        r"Policy[ \t]+Memos?(?:[ \t]*(?:No\.|\#))?[ \t]?",
        r"[0-9]{2}-[0-9]{2}-[0-9]{2}",
        r"[0-9]{2}-[0-9]{1,2}",
    ),
)
# The name of an amendments act: "<Name> Act Amendments of <year>" with two words
# of a name before "Act", or one of the federal laws that have no "Act" in
# their name. "The State amendments of 2010" and "State Plan Amendments of
# 2010" name no law.
_ACT_NAME_WORD = (
    r"(?!(?:A|All|Any|By|For|From|In|Of|On|State|The|This|To|Under)\b)[A-Z][A-Za-z]+,?"
)
_AMENDMENTS_LAWS = (
    r"(?:(?:Child[ \t]+Nutrition|Chronic[ \t]+Renal[ \t]+Disease"
    r"|Relief[ \t]+(?:Act[ \t]+)?(?:and|&)[ \t]+Emergency[ \t]+Assistance"
    r"|Higher[ \t]+Education"
    r"|Food[ \t]+Stamp[ \t]+and[ \t]+Commodity[ \t]+Distribution"
    r"|Housing[ \t]+and[ \t]+Community[ \t]+Development"
    r"|Job[ \t]+Training[ \t]+Reform|Social[ \t]+Security(?:[ \t]+Disability)?))"
)
_AMENDMENTS_YEAR = re.compile(
    rf"(?<![\w.])(?:{_ACT_NAME_WORD}[ \t]+(?:and[ \t]+)?{_ACT_NAME_WORD}[ \t]+Act"
    rf"|{_AMENDMENTS_LAWS})"
    r"[ \t]+[Aa]mendments[ \t]+of[ \t]+(?P<number>(?:19|20)[0-9]{2})(?![\w–-])"
)
# Federal laws that a state code prints in lower case. The list is closed: "a
# person who may act of 1974" and an unknown act keep their number.
_LOWER_CASE_ACTS = "|".join(
    name.replace(" ", _ONE_GAP)
    for name in (
        "american recovery and reinvestment",
        "automotive products trade",
        "employee retirement income security",
        "fair labor standards",
        "federal supplemental appropriations",
        "food stamp",
        "railroad retirement",
        "trade",
        "trade expansion",
        "unemployment compensation extension",
        "workforce investment",
    )
)
_LOWER_CASE_ACT_YEAR = re.compile(
    rf"(?<!\w)[Tt]he{_ONE_GAP}(?:{_LOWER_CASE_ACTS}){_ONE_GAP}act{_ONE_GAP}of{_ONE_GAP}"
    r"(?P<number>(?:19|20)[0-9]{2})(?![\w–-])"
)
_REVENUE_CODE_SECTION = r"[1-9][0-9]{2,3}[A-Z]?"
_REVENUE_CODES = re.compile(
    r"(?<![\w.])Internal[ \t]+Revenue[ \t]+Codes[ \t]+"
    rf"(?P<number>{_REVENUE_CODE_SECTION}(?:,[ \t]+{_REVENUE_CODE_SECTION})*"
    rf",?[ \t]+and[ \t]+{_REVENUE_CODE_SECTION}){_CITATION_ENDS}"
)
_CFR_SECTION = r"[1-9][0-9]{2,3}\.[1-9][0-9]{0,3}(?:\([a-z0-9]{1,4}\))*"
_CFR_LIST = re.compile(
    rf"\([1-9][0-9]?[ \t]+C\.?F\.?R\.?[ \t]+(?P<first>{_CFR_SECTION})"
    rf"(?P<rest>(?:;[ \t]*{_CFR_SECTION})+)\)"
)
_VIRGINIA_DEPARTMENT = "us-va/manual/dss/"
_VIRGINIA_FORM = re.compile(
    r"(?<![\w.,/‐-―−-])[A-Z]?032-[0-9]{2}-[0-9]{3,4}[A-Z]?-[0-9]{2}-"
    r"(?:eng|spa|ENG|SPA)(?![\w-])"
    r"(?:[ \t]*\((?:0?[1-9]|1[0-2])[/.](?:[0-9]{2}|(?:19|20)[0-9]{2})\))?"
)
_STATE = (
    r"(?:A[KLRSZ]|C[AOT]|D[CE]|D\.[ \t]?C\.(?=[ \t]+20[0-9]{3})|FL|G[AU]|HI|I[ADLN]|K[SY]|LA|"
    r"M[ADEINOPST]|N[CDEHJMVY]|O[HKR]|P[AR]|RI|S[CD]|T[NX]|UT|V[AIT]|W[AIVY])"
)
# A state name in full proves less than its code (`in Salem, Oregon 12000 people`),
# so that the end of the address must stand behind the ZIP code.
_STATE_NAME = (
    r"(?:Alabama|Alaska|Arizona|Arkansas|California|Colorado|Connecticut|Delaware"
    r"|Florida|Georgia|Hawaii|Idaho|Illinois|Indiana|Iowa|Kansas|Kentucky|Louisiana"
    r"|Maine|Maryland|Massachusetts|Michigan|Minnesota|Mississippi|Missouri|Montana"
    r"|Nebraska|Nevada|New[ \t]+(?:Hampshire|Jersey|Mexico|York)"
    r"|(?:North|South)[ \t]+(?:Carolina|Dakota)|Ohio|Oklahoma|Oregon|Pennsylvania"
    r"|Rhode[ \t]+Island|Tennessee|Texas|Utah|Vermont|(?:West[ \t]+)?Virginia"
    r"|Washington|Wisconsin|Wyoming)"
)
_ADDRESS_ENDS = (
    r"(?=[ \t]*(?:\Z|\r?\n|[.;)](?!\d)|\(?(?:Phone|Telephone|Tel|Fax|TTY)\b))"
)
_ADDRESS_CUE = re.compile(
    r"\b(?:(?:P\.?[ \t]?O\.?|Post[ \t]+Office)[ \t]+Box|Room|Suite)[ \t]+[0-9]{1,6}[A-Z]?"
    r"[ \t]*(?:,|\r?\n)?\s*\Z"
)
# A word of a place name. Only initials and a short abbreviation end in a full
# stop (`N.W.`, `St.`); another word before one ends a sentence.
_NAME = r"(?:(?:[A-Z]\.){1,3}|[A-Z][a-z]{1,2}\.|[A-Z][A-Za-z'’-]*(?![A-Za-z'’.-]))"
_CITY_STATE_ZIP = (
    rf"{_NAME}(?:[ \t]+{_NAME}){{0,3}},\s*"
    rf"(?:{_STATE}|(?P<named>{_STATE_NAME}))[ \t]+"
    r"(?P<zip>[0-9]{5}(?:-[0-9]{4})?)(?![\w-])(?![.,][0-9])"
    rf"(?(named){_ADDRESS_ENDS})"
)
_CITY_ZIP = re.compile(rf"(?<![\w.'’-]){_CITY_STATE_ZIP}")
_STREET_ADDRESS = re.compile(
    r"(?<![\w.,/$¢£¥€₹₩+‐-―−-])(?P<house>[1-9][0-9]{0,4})"
    # `900 East St. Louis`: the city, not a street of the name `East`.
    r"(?![ \t]+(?:(?:[NSEW]\.?|North|South|East|West|Port|Fort|New)[ \t]+)+St\b)"
    # `300 Two Person Road`: a spelled number after a number counts something.
    r"(?![ \t]+(?i:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve"
    r"|(?:thir|four|fif|six|seven|eigh|nine)teen|hundred|thousand"
    r"|(?:twen|thir|for|fif|six|seven|eigh|nine)ty)\b)"
    rf"[ \t]+(?:(?:[NSEW]\.?|[0-9]{{1,3}}(?:st|nd|rd|th)|{_NAME})[ \t]+){{1,5}}?"
    r"(?:Avenue|Ave\.?|Boulevard|Blvd\.?|(?<=Mail Service )Center|Drive|Dr\.?|Lane|"
    r"Ln\.?|Parkway|Pkwy\.?|Place|Pl\.?|Plaza|Road|Rd\.?|Street|St\.?|Way)(?![\w'’-])"
    r"(?:,?[ \t]+[NS]\.?[ \t]?[EW]\.?(?![\w'’-]))?"
    r"(?:,?[ \t]*(?:Suite|Ste\.?|Room|Rm\.?)[ \t]+[A-Z]?[0-9]{1,5}[A-Z]?(?![\w'’-]))?"
    # The city is on the same line or on one of the next two.
    rf",?(?:[ \t]+|[ \t]*\r?\n[ \t]*(?:\r?\n[ \t]*)?){_CITY_STATE_ZIP}"
)

_CURRENCY_CODE_BEFORE = re.compile(r"(?<![A-Za-z])USD\s*\Z", re.IGNORECASE)


def _is_free(text: str, start: int, end: int) -> bool:
    from axiom_encode.harness.source_completeness import _us_locator_is_bound

    return not _us_locator_is_bound(text, start, end)


def citation_and_address_spans(
    text: str, *, corpus_citation_path: str
) -> Iterator[tuple[str, _Span, _Span]]:
    """The rule, the discharged span and the whole match of each closed form."""

    from axiom_encode.harness.source_completeness import (
        _US_LOCATOR_QUANTITY_WORD,
        _us_letterhead_continues_amount,
    )

    yield from identifier_form_spans(text, corpus_citation_path=corpus_citation_path)
    for match in _PUBLIC_LAW_CITATION.finditer(text):
        if _is_free(text, match.start(), match.end()):
            yield RULE_PUBLIC_LAW, match.span("number"), match.span()
    for match in _PUBLIC_LAW_LIST.finditer(text):
        yield RULE_PUBLIC_LAW, match.span("rest"), match.span()
    for match in _US_CODE_SECTION.finditer(text):
        if _is_free(text, match.start(), match.end()):
            yield RULE_US_CODE_SECTION, match.span("section"), match.span()
    for match in _US_CODE_COMMA.finditer(text):
        if _is_free(text, match.start(), match.end()):
            for group in ("title", "section"):
                yield RULE_US_CODE_COMMA, match.span(group), match.span()
    if corpus_citation_path.startswith("us/regulation/26/"):
        pos = 0
        for opening in _TREASURY_START.finditer(text):
            if opening.start() < pos:
                continue
            pos = opening.end()
            while section := _TREASURY_SECTION.match(text, pos):
                if section["letter"] and _is_free(text, section.start(), section.end()):
                    yield RULE_TREASURY_SECTION, section.span(), section.span()
                join = _TREASURY_JOIN.match(text, section.end())
                if not join:
                    break
                pos = join.end()
    if corpus_citation_path.startswith("us/regulation/"):
        for match in _EXAMPLE_PARAGRAPH.finditer(text):
            if _is_free(text, match.start(), match.end()):
                yield RULE_EXAMPLE_PARAGRAPH, match.span("number"), match.span()
    for rule, patterns in (
        (RULE_US_CODE_TITLE, (_US_CODE_TITLE, _US_CODE_TITLE_BEFORE_SEC)),
        (RULE_FEDERAL_GUIDANCE, _FEDERAL_GUIDANCE),
        (RULE_AMENDMENTS_YEAR, (_AMENDMENTS_YEAR,)),
        (RULE_LOWER_CASE_ACT_YEAR, (_LOWER_CASE_ACT_YEAR,)),
        (RULE_REVENUE_CODE, (_REVENUE_CODES,)),
    ):
        for pattern in patterns:
            for match in pattern.finditer(text):
                if pattern is _US_CODE_TITLE_BEFORE_SEC and _is_under_a_value_heading(
                    text, match.start()
                ):
                    continue
                if _is_free(text, match.start(), match.end()):
                    yield rule, match.span(match.lastgroup), match.span()
    for match in _CFR_LIST.finditer(text):
        parts = re.findall(r"(?:\A|;\s*)([0-9]+)\.", match["first"] + match["rest"])
        if len({int(part) // 100 for part in parts}) == 1 and _is_free(
            text, match.start(), match.end()
        ):
            yield RULE_CFR_LIST, match.span("rest"), match.span()
    if corpus_citation_path.startswith(_VIRGINIA_DEPARTMENT):
        for match in _VIRGINIA_FORM.finditer(text):
            if _is_free(text, match.start(), match.end()):
                yield RULE_VIRGINIA_FORM, match.span(), match.span()
    for match in _CITY_ZIP.finditer(text):
        # A row of an area table looks the same (`Portland, Oregon 45000`), so
        # behind a full State name the box or the room must stand directly before
        # the city. `_STREET_ADDRESS` reads the address with its street.
        if (
            match["named"]
            and "-" not in match["zip"]
            and not _ADDRESS_CUE.search(text, max(0, match.start() - 40), match.start())
        ):
            continue
        if _is_free(text, match.start("zip"), match.end()):
            yield RULE_STATE_ZIP, match.span("zip"), match.span()
    for match in _STREET_ADDRESS.finditer(text):
        if (
            _is_free(text, match.start("zip"), match.end())
            and not _us_letterhead_continues_amount(text, match.start())
            and not _CURRENCY_CODE_BEFORE.search(
                text[max(0, match.start() - 200) : match.start()]
            )
            and _US_LOCATOR_QUANTITY_WORD.search(match.group(0)) is None
        ):
            yield RULE_STATE_ZIP, match.span(), match.span()
