"""Closed reference forms that complete-source numeric recall discharges.

A manual names its own sections, notices, codes and forms by number. Such a
number points to something; it is no value of the law. Each rule here reads one
whole printed form, and the form itself proves what the number is: the name of
the numbered thing and its number stand together in one fixed shape. There is
no list of words to ignore. A number that no form covers keeps its demand, a
form that touches an amount, an operator, a percent sign or a unit keeps every
number, and the same value elsewhere in the unit keeps its demand.

Rules (US units; registered in ``numeric_recall_structural_labels``):

``citation/federal-code-whole``
    ``<title> CFR § <section><paragraphs>`` and ``<title> U.S.C. § <section>
    <paragraphs>``: every number of one citation, also when a paragraph has a
    space before its closing mark (``(b)(3 )``) or lost the mark before the next
    paragraph (``(d(1)``).
``citation/section-sign-list``
    ``§§ <part>.<n>, <part>.<n> and <part>.<n>``: the sections of one part.
``citation/state-rule-number``
    The rule numbers of a state code in their full shape: Oregon ``461-110-0530``
    (also with a space or a line break at a hyphen), Washington ``388-02 WAC``
    and ``WAC 388-02-0005``, Michigan ``Mich Admin Code, R 400.3151 - 400.3180``
    and the Florida Statutes ``Sections 414.095(16) and 414.39(10), Florida
    Statutes``. Each is read only in units of its State.
``reference/example-label``
    ``Example <n>:``: the label only, never a number of the example. In capitals
    also ``EXAMPLE <n> <CAPITALS>:``.
``reference/own-chapter-section``
    A section of the manual chapter that the citation path names
    (``540-resources`` owns ``540.312``, ``2600-...`` owns ``2640.0118``), after
    ``Section``, ``§``, ``see``, ``refer to`` or the handbook's ``HB``, with a
    list; or a label of three decimals that opens a line with its title.
``reference/own-manual-section``
    A section of the manual that the citation path names, in the manual's own
    recorded grammar (``OWN_MANUAL_SECTIONS``): Montana ``CMA 602-1`` and the
    Arkansas Medical Services ``MS F-110``, or ``D-300`` on a page whose header
    names ``SECTION D``.
``reference/chapter-number``
    ``Chapter <n>`` with three or four digits.
``reference/reason-code``
    ``reason code <n>`` (also ``closing``, ``denial`` and ``action code``) with a
    list, and ``, option <n>`` behind it.
``reference/notice-option``
    ``notice <3 digits> option <n>``.
``reference/question-number``
    ``question <n>``, or a list after the plural (``questions 3 and 7``). ``3
    questions`` counts questions and is not read.
``reference/screen-or-form-position``
    ``Field <n>``, ``Fields <n>-<n>``, ``Option <n>``, ``Box <n>``, ``Step <n>``,
    ``Line <n>`` and ``Table <n>`` with a capital letter, and ``in field <n> of``.
    A ``Box`` above 99 is read only as a post office box. ``4 options``, ``Books
    per Box 250`` and a label directly before a dollar amount are not read.
``reference/appendix-number``
    ``Appendix <letter> <n>``, ``Appendix <letter>-<n>`` and ``Appendix <n>``.
``reference/operations-memorandum``
    ``Operations Memorandum <6 digits>``, also the plural with a list.
``reference/numbered-guide``
    ``<NAME> Provider Guide (<4 digits>)``: the publication number.
``reference/ordinal-requirement``
    The headings ``First Requirement:`` ... of one complete run that counts from
    the first.
``form-code/named-form``
    ``State Form <4 or 5 digits>`` and ``Schedule <letter> of <return>`` for the
    federal income tax returns, and the Illinois form codes (``IL444-2891``).
``form-code/nonimmigrant-class``
    A class of 8 U.S.C. 1101(a)(15) (``K-3``, ``U-1``), when the unit names
    nonimmigrants or visas.
``heading/letter-spaced-number``
    The section number of a heading that the extraction printed letter by letter
    (``8 . 1 2 D E F I N I T I O N``).
``running-header/own-page-number``
    The number behind the letter-spaced manual name that opens a page (``S N A P
    M A N U A L`` and then ``310``), when it is the page number that ends the
    unit's own citation path (``.../page-310``).
``address/telephone``
    ``(<3 digits>) <3 digits>-<4 digits>``, also with a space at the hyphen.
"""

from __future__ import annotations

import re
from collections.abc import Iterator

RULE_FEDERAL_CITATION = "citation/federal-code-whole"
RULE_SECTION_SIGN_LIST = "citation/section-sign-list"
RULE_STATE_RULE_NUMBER = "citation/state-rule-number"
RULE_EXAMPLE_LABEL = "reference/example-label"
RULE_OWN_CHAPTER_SECTION = "reference/own-chapter-section"
RULE_OWN_MANUAL_SECTION = "reference/own-manual-section"
RULE_CHAPTER_NUMBER = "reference/chapter-number"
RULE_REASON_CODE = "reference/reason-code"
RULE_NOTICE_OPTION = "reference/notice-option"
RULE_QUESTION_NUMBER = "reference/question-number"
RULE_FORM_POSITION = "reference/screen-or-form-position"
RULE_APPENDIX_NUMBER = "reference/appendix-number"
RULE_OPERATIONS_MEMO = "reference/operations-memorandum"
RULE_NUMBERED_GUIDE = "reference/numbered-guide"
RULE_ORDINAL_REQUIREMENT = "reference/ordinal-requirement"
RULE_NAMED_FORM = "form-code/named-form"
RULE_NONIMMIGRANT_CLASS = "form-code/nonimmigrant-class"
RULE_SPACED_HEADING = "heading/letter-spaced-number"
RULE_OWN_PAGE_NUMBER = "running-header/own-page-number"
RULE_TELEPHONE = "address/telephone"

#: The registered rules and what each proves.
REFERENCE_NUMBER_RULES = {
    RULE_FEDERAL_CITATION: "a number of one whole CFR or U.S. Code citation",
    RULE_SECTION_SIGN_LIST: "a section of a `§§` list within one part",
    RULE_STATE_RULE_NUMBER: "a rule number of the unit's own State code",
    RULE_EXAMPLE_LABEL: "the number of an example's label",
    RULE_OWN_CHAPTER_SECTION: "a section number of the unit's own manual chapter",
    RULE_OWN_MANUAL_SECTION: "a section number in the manual's recorded grammar",
    RULE_CHAPTER_NUMBER: "the number of a manual chapter",
    RULE_REASON_CODE: "a reason code, or the option behind it",
    RULE_NOTICE_OPTION: "the number and the option of a notice",
    RULE_QUESTION_NUMBER: "the number of a question on a form",
    RULE_FORM_POSITION: "the number of a field, option, box, step, line or table",
    RULE_APPENDIX_NUMBER: "the number of an appendix",
    RULE_OPERATIONS_MEMO: "the number of an operations memorandum",
    RULE_NUMBERED_GUIDE: "the publication number of a provider guide",
    RULE_ORDINAL_REQUIREMENT: "an ordinal of a complete run of requirement headings",
    RULE_NAMED_FORM: "the number of a named form or tax return",
    RULE_NONIMMIGRANT_CLASS: "a nonimmigrant class of 8 U.S.C. 1101(a)(15)",
    RULE_SPACED_HEADING: "the number of a letter-spaced heading",
    RULE_OWN_PAGE_NUMBER: "the unit's own page number behind the manual's name",
    RULE_TELEPHONE: "a complete telephone number",
}

_Span = tuple[int, int]

# Refusals only: words that make the number before them a value, beside the units
# that `_us_locator_is_bound` reads. The list is not complete.
_VALUE_AFTER = re.compile(
    r"\s*[(,]?\s*(?:(?i:per|each|times|monthly|weekly|yearly|annual(?:ly)?|daily|people"
    r"|children|adults|members|or[ \t]+(?:more|less|fewer|older|younger|over|under|above|below)"
    r"|and[ \t]+(?:over|under|older|younger|above|below)"
    r"|an?[ \t]+(?:day|week|month|year|hour))\b|%)"
)

# A number that stands free: no digit, letter, separator or sign touches it.
_FREE = r"(?<![\w.,/$¢£¥€₹₩+‐-―−-])"
_END = r"(?![\w%]|[.,/‐-―−-][0-9])"
_LIST = r"(?:,[ \t]*(?:(?:and|or)[ \t]+)?|[ \t]+(?:and|or|through)[ \t]+)"


def _listed(label: str) -> str:
    return rf"{label}(?:{_LIST}{label})*"


# -- citations ------------------------------------------------------------------

# One paragraph of a citation touches the text before it. A lost closing mark is
# read only when the next paragraph opens directly behind it.
_PARAGRAPH = r"\([ \t]?[A-Za-z0-9]{1,5}(?:[ \t]?\)|(?=\())"
_FEDERAL_CITATION = re.compile(
    rf"{_FREE}(?P<number>(?:[1-9]|[1-4][0-9]|5[0-4])[ \t]+"
    r"(?:C\.?[ \t]?F\.?[ \t]?R\.?(?:[ \t]*§{1,2}[ \t]*|[ \t]+)"
    r"[1-9][0-9]{0,3}\.[1-9][0-9]{0,3}[a-z]?"
    r"|U\.?[ \t]?S\.?[ \t]?C\.?(?:[ \t]*§{1,2}[ \t]*|[ \t]+)"
    r"[1-9][0-9]{0,4}[a-z]{0,2}(?:-[1-9][0-9]{0,2}[a-z]?)?)"
    rf"(?:{_PARAGRAPH})*){_END}"
)
_SECTION_SIGN_LIST = re.compile(
    r"§§[ \t]*(?P<first>[1-9][0-9]{1,3})\.[1-9][0-9]{0,3}(?:\([A-Za-z0-9]{1,5}\))*"
    r"(?P<number>(?:(?:,[ \t]*(?:and[ \t]+|or[ \t]+)?|[ \t]+(?:and|or)[ \t]+)"
    rf"(?P=first)\.[1-9][0-9]{{0,3}}(?:\([A-Za-z0-9]{{1,5}}\))*)+){_END}"
)

_FLORIDA_SECTION = r"[1-9][0-9]{1,3}\.[0-9]{2,4}(?:\([A-Za-z0-9]{1,3}\))*"
#: The rule-number shapes of a State's own code, by jurisdiction.
_STATE_RULE_NUMBERS = {
    "us-or": re.compile(
        r"(?<![\w.,/$-])(?P<number>[1-9][0-9]{2}[ \t]?-\s?[0-9]{3}[ \t]?-\s?[0-9]{4})(?![\w%-])"
    ),
    "us-wa": re.compile(
        r"(?<![\w.,/$-])(?P<number>[1-9][0-9]{2}-[0-9]{2,3}[A-Z]?(?:-[0-9]{3,5})?)"
        r"(?=[ \t]+WAC\b)|(?<![A-Za-z])WAC[ \t]+"
        r"(?P<behind>[1-9][0-9]{2}-[0-9]{2,3}[A-Z]?(?:-[0-9]{3,5})?)(?![\w%-])"
    ),
    "us-mi": re.compile(
        r"(?<![A-Za-z])Mich(?:igan)?\.?[ \t]+Admin\.?[ \t]+Code,?[ \t]+R[ \t]+"
        r"(?P<number>[1-9][0-9]{2}\.[0-9]{1,5}(?:[ \t]?[-–][ \t]?[1-9][0-9]{2}\.[0-9]{1,5})?)"
        r"(?![\w%])"
    ),
    "us-fl": re.compile(
        rf"(?<![A-Za-z])[Ss]ections?[ \t]+(?P<number>{_listed(_FLORIDA_SECTION)})"
        r"(?=,?[ \t]+(?:Florida[ \t]+Statutes|F\.[ \t]?S\.))"
    ),
}

# -- the manual's own numbers ----------------------------------------------------

_EXAMPLE_LABELS = (
    re.compile(
        r"(?<![A-Za-z])(?:Example|EXAMPLE)[ \t]+(?P<number>[1-9][0-9]?)[ \t]?:(?![0-9])"
    ),
    re.compile(
        r"(?<![A-Za-z])EXAMPLE[ \t]+(?P<number>[1-9][0-9]?)(?=(?:[ \t]+[A-Z]{2,}){1,8}:)"
    ),
)
_PATH_CHAPTER = re.compile(r"(?P<chapter>[1-9][0-9]{2,3})-[a-z]")
#: The section labels of a manual, by its citation prefix. The Arkansas pattern
#: takes the letter of the page's own `SECTION <letter>` header.
OWN_MANUAL_SECTIONS = {
    "us-mt/manual/dphhs/medicaid/": (
        r"(?<![A-Za-z])CMA[ \t]+(?P<number>[1-9][0-9]{2,3}-[1-9][0-9]?)(?![\w%-])"
    ),
    "us-ar/manual/dco/medicaid/": (
        r"(?<![A-Za-z])MS[ \t]+[A-Z]-[ \t]?(?P<number>[1-9][0-9]{2,3}(?:-[1-9][0-9]{2,3})?)(?![\w%-])"
    ),
}
_ARKANSAS_MANUAL = "us-ar/manual/dco/medicaid/"
_ARKANSAS_PAGE_SECTION = re.compile(
    r"(?i:Medical Services Policy Manual,[ \t]?Section)[ \t]+(?P<letter>[A-Z])\b"
)
_CHAPTER_NUMBER = re.compile(
    rf"(?<![A-Za-z])Chapter[ \t]+(?P<number>[1-9][0-9]{{2,3}}(?:\.[0-9]{{1,3}}){{0,2}}){_END}"
)
_CODE = r"[\"“‘']?[0-9]{2,4}(?![0-9])[\"”’']?"
_REASON_CODE = re.compile(
    rf"(?<![A-Za-z])(?:[Rr]eason|[Cc]losing|[Dd]enial|[Aa]ction)[ \t]+codes?[ \t]+(?P<number>{_listed(_CODE)}"
    rf"(?:,?[ \t]+option[ \t]+[1-9])?){_END}"
)
_NOTICE_OPTION = re.compile(
    rf"(?<![A-Za-z])[Nn]otice[ \t]+(?P<number>[0-9]{{3}}[ \t]+option[ \t]+[1-9]){_END}"
)
_QUESTION_NUMBER = re.compile(
    r"(?<![A-Za-z])[Qq]uestion(?:[ \t]+(?P<one>[1-9][0-9]?)"
    r"|s[ \t]+(?P<many>[1-9][0-9]?(?:,[ \t]*[1-9][0-9]?)*,?[ \t]+(?:and|or|through)[ \t]+"
    rf"[1-9][0-9]?)){_END}"
)
_FORM_POSITION = re.compile(
    r"(?<![A-Za-z])(?:(?:Field|Option|Step|Line|Table)[ \t]+(?P<one>[1-9][0-9]?)"
    r"|Fields[ \t]+(?P<many>[1-9][0-9]?[ \t]?(?:[-–]|and|or|through)[ \t]?[1-9][0-9]?)"
    r"|(?:P(?:ost)?\.?[ \t]?O(?:ffice)?\.?|PO)[ \t]+Box[ \t]+(?P<postal>[1-9][0-9]{0,5})"
    r"|(?<![Pp]er )Box[ \t]+(?P<box>[1-9][0-9]?)"
    rf"|in[ \t]+field[ \t]+(?P<field>[1-9][0-9]?)(?=[ \t]+of\b)){_END}(?!\s*\$)"
)
# The extraction can part the first letter from its word (`A ppendix`).
_APPENDIX_NUMBERS = (
    re.compile(
        r"(?<![A-Za-z])A[ \t]?(?:ppendix|PPENDIX)[ \t]+[A-Z][ \t]?(?P<number>[1-9])"
        r"(?=[ \t]?[).;:,](?![0-9])|\s*\Z|[ \t]+(?:lists|shows|contains|describes|provides|may)\b)"
    ),
    re.compile(
        r"(?<![A-Za-z])A[ \t]?(?:ppendix|PPENDIX)[ \t]+(?:[A-Z]-[ \t]?)?"
        rf"(?P<number>[1-9][0-9]?){_END}"
    ),
)
_OPERATIONS_MEMO = re.compile(
    r"(?<![A-Za-z])Operations[ \t]+Memorand(?:um|a)[ \t]+(?:No\.?[ \t]+|#[ \t]?)?"
    rf"(?P<number>{_listed(r'[0-9]{6}(?![0-9])')}){_END}"
)
_NUMBERED_GUIDE = re.compile(
    r"(?<![A-Za-z])[A-Z][A-Za-z]+[ \t]+Provider[ \t]+Guide[ \t]+\((?P<number>[1-9][0-9]{3})\)"
)
_ORDINALS = ("First", "Second", "Third", "Fourth", "Fifth", "Sixth", "Seventh")
_ORDINAL_REQUIREMENT = re.compile(
    rf"(?<![A-Za-z])(?P<number>{'|'.join(_ORDINALS)})[ \t]+Requirement[ \t]?:"
)
_NAMED_FORMS = (
    re.compile(
        r"(?<![A-Za-z])State[ \t]+Form[ \t]+(?P<number>[1-9][0-9]{3,4})"
        rf"(?=/[A-Z]{{2,3}}-[0-9]|{_END})"
    ),
    re.compile(
        r"(?<![A-Za-z])Schedules?[ \t]+[A-Z](?:-[1-9])?[ \t]+of[ \t]+(?:the[ \t]+)?"
        rf"(?:Form[ \t]+)?(?P<number>104[01]|1065|1120)S?{_END}"
    ),
    re.compile(
        r"(?<![\w-])IL[ \t]?(?P<number>[1-9][0-9]{2}-[ \t]?[0-9]{3,4})[A-Z]{0,3}(?![\w%])"
    ),
)
# 8 U.S.C. 1101(a)(15): the letter of the class and its highest printed number.
_NONIMMIGRANT_CLASS = re.compile(
    r"(?<![\w-])(?:A-(?P<a>[1-3])|B-(?P<b>[12])|C-(?P<c>[1-3])|E-(?P<e>[1-3])|F-(?P<f>[1-3])"
    r"|G-(?P<g>[1-5])|J-(?P<j>[12])|K-(?P<k>[1-4])|L-(?P<l>[12])|M-(?P<m>[1-3])"
    r"|N-(?P<n>[89])|O-(?P<o>[1-3])|P-(?P<p>[1-4])|Q-(?P<q>[1-3])|R-(?P<r>[12])"
    rf"|T-(?P<t>[1-6])|U-(?P<u>[1-5])|V-(?P<v>[1-3])){_END}"
)
_NONIMMIGRANT_TEXT = re.compile(r"(?i:\bnonimmigrants?\b|\bvisas?\b)")
_SPACED_HEADING = re.compile(
    r"(?<!\S)(?P<number>[1-9](?: [0-9])? ?\. ?[1-9](?: [0-9])?)"
    r"(?= [A-Z](?: [A-Z&/,'’-]){4,}(?![A-Za-z]))"
)
_OWN_PAGE = re.compile(
    r"\A\s*[A-Z](?: [A-Z&]){5,}\s*\n\s*(?P<number>[1-9][0-9]{0,3})(?=[ \t]+[A-Za-z])"
)
_PATH_PAGE = re.compile(r"/page-(?P<page>[1-9][0-9]{0,3})/?\Z")
_TELEPHONE = re.compile(
    r"(?<![\w$])(?P<number>\([2-9][0-9]{2}\)[ \t]?[2-9][0-9]{2}[ \t]?-[ \t]?[0-9]{4})(?![\w%-])"
)


def _own_chapter_patterns(corpus_citation_path: str) -> tuple[re.Pattern[str], ...]:
    """The section labels of the chapter that a segment of the path names."""

    chapters = {
        found["chapter"]
        for segment in corpus_citation_path.split("/")[3:]
        if (found := _PATH_CHAPTER.match(segment)) is not None
    }
    if len(chapters) != 1:
        return ()
    chapter = chapters.pop()
    if len(chapter) == 4:
        if not chapter.endswith("00"):
            return ()
        label = rf"{chapter[:2]}[0-9]{{2}}\.[0-9]{{4}}(?![0-9])"
        heading = label
    else:
        label = rf"{chapter}\.[1-9][0-9]{{0,3}}(?![0-9])"
        heading = rf"{chapter}\.[1-9][0-9]{{2}}(?![0-9])"
    return (
        re.compile(
            r"(?<![A-Za-z])(?:(?i:sections?|see|refer[ \t]+to|see[ \t]+section)|HB|§{1,2})"
            rf"[ \t]+(?P<number>{_listed(label)}){_END}"
        ),
        re.compile(
            rf"(?m:^)[ \t]*(?P<number>{heading})"
            r"(?=[ \t]+[A-Z][A-Za-z]+(?:[ \t]+[A-Za-z][A-Za-z,'’/-]*)*[ \t]*(?m:$))"
        ),
    )


def _own_manual_patterns(
    text: str, corpus_citation_path: str
) -> tuple[re.Pattern[str], ...]:
    """The section labels of the manual that the path names."""

    patterns = [
        re.compile(pattern)
        for prefix, pattern in OWN_MANUAL_SECTIONS.items()
        if corpus_citation_path.startswith(prefix)
    ]
    if corpus_citation_path.startswith(_ARKANSAS_MANUAL):
        letters = {item["letter"] for item in _ARKANSAS_PAGE_SECTION.finditer(text)}
        if len(letters) == 1:
            patterns.append(
                re.compile(
                    rf"(?<![\w-]){letters.pop()}-[ \t]?(?P<number>[1-9][0-9]{{2,3}})(?![\w%-])"
                )
            )
    return tuple(patterns)


def reference_number_spans(
    text: str, *, corpus_citation_path: str
) -> Iterator[tuple[str, _Span, _Span]]:
    """The rule, the discharged span and the whole match of each closed form."""

    from axiom_encode.harness.source_completeness import _us_locator_is_bound

    def free(match: re.Match[str]) -> bool:
        return not (
            _us_locator_is_bound(text, match.start(), match.end())
            or _VALUE_AFTER.match(text, match.end())
        )

    simple = (
        (RULE_FEDERAL_CITATION, (_FEDERAL_CITATION,)),
        (RULE_SECTION_SIGN_LIST, (_SECTION_SIGN_LIST,)),
        (RULE_OWN_CHAPTER_SECTION, _own_chapter_patterns(corpus_citation_path)),
        (RULE_OWN_MANUAL_SECTION, _own_manual_patterns(text, corpus_citation_path)),
        (RULE_CHAPTER_NUMBER, (_CHAPTER_NUMBER,)),
        (RULE_REASON_CODE, (_REASON_CODE,)),
        (RULE_NOTICE_OPTION, (_NOTICE_OPTION,)),
        (RULE_APPENDIX_NUMBER, _APPENDIX_NUMBERS),
        (RULE_OPERATIONS_MEMO, (_OPERATIONS_MEMO,)),
        (RULE_NUMBERED_GUIDE, (_NUMBERED_GUIDE,)),
        (RULE_NAMED_FORM, _NAMED_FORMS),
        (RULE_SPACED_HEADING, (_SPACED_HEADING,)),
        (RULE_TELEPHONE, (_TELEPHONE,)),
    )
    for rule, patterns in simple:
        for pattern in patterns:
            for match in pattern.finditer(text):
                if free(match):
                    yield rule, match.span("number"), match.span()
    for pattern in _EXAMPLE_LABELS:
        for match in pattern.finditer(text):
            yield RULE_EXAMPLE_LABEL, match.span("number"), match.span()
    own_code = _STATE_RULE_NUMBERS.get(corpus_citation_path.split("/")[0])
    for rule, pattern in (
        (RULE_STATE_RULE_NUMBER, own_code),
        (RULE_FORM_POSITION, _FORM_POSITION),
    ):
        for match in pattern.finditer(text) if pattern else ():
            if free(match):
                yield rule, match.span(match.lastgroup), match.span()
    for match in _QUESTION_NUMBER.finditer(text):
        if free(match):
            yield (
                RULE_QUESTION_NUMBER,
                match.span("one" if match["one"] else "many"),
                match.span(),
            )
    header = _OWN_PAGE.match(text)
    page = _PATH_PAGE.search(corpus_citation_path)
    if header and page and header["number"] == page["page"] and free(header):
        yield RULE_OWN_PAGE_NUMBER, header.span("number"), header.span()
    ordinals = list(_ORDINAL_REQUIREMENT.finditer(text))
    if len(ordinals) > 1 and [item["number"] for item in ordinals] == list(
        _ORDINALS[: len(ordinals)]
    ):
        for match in ordinals:
            yield RULE_ORDINAL_REQUIREMENT, match.span("number"), match.span()
    if _NONIMMIGRANT_TEXT.search(text) is not None:
        for match in _NONIMMIGRANT_CLASS.finditer(text):
            if free(match):
                yield RULE_NONIMMIGRANT_CLASS, match.span(match.lastgroup), match.span()
