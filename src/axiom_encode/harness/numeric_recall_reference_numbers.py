"""Closed reference forms that complete-source numeric recall discharges.

A manual names its own sections, notices, codes and forms by number. Such a
number points to something; it is no value of the law. Each rule here reads one
whole printed form, and the form itself proves what the number is: the name of
the numbered thing and its number stand together in one fixed shape. There is
no list of words to ignore. A number that no form covers keeps its demand, a
form with an amount, an operator, a percent sign or a unit directly beside it is
not read, and the same value elsewhere in the unit keeps its demand.

A bare label word is weak: ``Table 1 1,632`` is a pay grid and ``Option 3 meals``
is a count. So the forms with such a word also need a proof that the label ends
at the number (``_LABEL_ENDS``), and the label word must not end a title
(``Income Limits Table 1``).

Rules (US units; registered in ``numeric_recall_structural_labels``):

``citation/federal-code-whole``
    ``<title> CFR § <section><paragraphs>`` and ``<title> U.S.C. § <section>
    <paragraphs>``: every number of one citation, also when a paragraph has a
    space before its closing mark (``(b)(3 )``) or lost the mark before the next
    paragraph (``(d(1)``). A title that a number or a sign before it binds (``From
    5 to 7 CFR § 273.9 days``) is no citation. The title of ``7 CFR § 273.9`` has
    its own rule (``_us_cfr_section_sign_title_spans``), so this one leaves it.
``citation/section-sign-list``
    ``§§ <part>.<n>, <part>.<n> and <part>.<n>``: the sections of one part.
``citation/state-code-number``
    The rule numbers of a state code in their full shape: Oregon ``461-110-0530``
    (also with a space or a line break at a hyphen), Washington ``388-02 WAC``
    and ``WAC 388-02-0005``, Michigan ``Mich Admin Code, R 400.3151 - 400.3180``,
    Hawaii ``HRS §§346-14, 346-29`` (also ``§§231-51 to -59``) and the Florida
    Statutes ``Sections 414.095(16) and 414.39(10), Florida Statutes``. A list
    of Hawaii sections needs the sign ``§§``. Each is read only in units of its
    State.
``reference/example-label``
    ``Example <n>:`` and ``EXAMPLE <n> OF <CAPITALS>:``: the label only, never a
    number of the example.
``reference/own-chapter-section``
    A section of the manual chapter that the citation path names
    (``540-resources`` owns ``540.312``, ``2600-...`` owns ``2640.0118``), after
    ``Section``, ``§``, ``see``, ``refer to`` or the handbook's ``HB``, with a
    list. A label with one digit behind the point needs the word or the sign for
    a section (``Section 540.5``, not ``see 540.5``). A label with a number, a
    spelled number or a sign behind it (``See 540.34 3 persons``) is not read. A
    label that opens a line with its title has main's own reviewed rules.
``reference/own-manual-section``
    A section of the manual that the citation path names, in the manual's own
    recorded grammar (``OWN_MANUAL_SECTIONS``): Montana ``CMA 602-1`` and the
    Arkansas Medical Services ``MS F-110``, or ``D-300`` on a page whose header
    names ``SECTION D``. On the pages of the Arkansas SNAP manual, whose running
    line names the page's section (``SNAP CERTIFICATION MANUAL – SECTION 9000``):
    that number and the ones of the headings behind it, the number of a heading
    that the manual closes with its date (``9441 Verification SNAP Manual
    04/01/2022``), and a range of sections that counts up, behind the
    words that point to it (``See SNAP 9440-9446.``, ``explained in SNAP
    7710-7740``). A number of the running line or of a heading must
    belong to the section that the line names, and no sentence may end between it
    and the next mark of its form.
``reference/chapter-number``
    ``Chapter <n>`` with three or four digits.
``reference/reason-code``
    ``reason code <n>`` (also ``closing``, ``denial`` and ``action code``), with
    ``or <n>`` or ``, option <n>`` behind it; a list only after ``codes``. All codes
    of one form have the same number of digits.
``reference/notice-option``
    ``notice <3 digits> option <n>``.
``reference/question-number``
    ``question <n>``, or a list after the plural (``questions 3 and 7``). ``3
    questions`` counts questions, and ``in question 45`` is no form; neither is read.
``reference/screen-or-form-position``
    ``Field <n>``, ``Fields <n>-<n>``, ``Option <n>``, ``Step <n>``, ``Line <n>``
    and ``Table <n>`` with a capital letter, ``in field <n> of``, ``Box <n>`` after
    a word such as ``in`` or ``mark``, and a post office box. ``4 options`` and
    ``Books per Box 250`` are not read.
``reference/appendix-number``
    ``Appendix <letter> <n>``, ``Appendix <letter>-<n>`` and ``Appendix <n>``.
``reference/operations-memorandum``
    ``Operations Memorandum <6 digits>``; a list only after the plural.
``reference/numbered-guide``
    ``<NAME> Provider Guide (<4 digits>)``: the publication number.
``reference/ordinal-requirement``
    The headings ``First Requirement:`` ... of one complete run that counts from
    the first.
``form-code/named-form``
    ``State Form <4 or 5 digits>`` and ``Schedule <letter> of <return>`` for the
    federal income tax returns, in Illinois units ``IL444-2891``, and in Arkansas
    units ``DCO-254`` and ``SSA-2853``. With a space or a line break at the hyphen
    (``DCO- 254``) a ``DCO`` code stands behind a bracket, or the unit prints the
    code whole at another place. A split ``SSA`` code needs the whole code.
``form-code/nonimmigrant-class``
    A class of 8 U.S.C. 1101(a)(15) (``K-3``, ``U-1``), when the unit names
    nonimmigrants, that section or a visa status.
``heading/letter-spaced-number``
    The section number of a heading that the extraction printed letter by letter
    (``8 . 1 2 D E F I N I T I O N``), in South Carolina's SNAP manual only, whose
    pages are printed so, and where a line or a sentence opens. A word in
    small letters behind the spaced ones makes it a sentence (``2 . 5 R A T E S
    apply``), so a heading that runs into its text is not read.
``running-header/own-page-number``
    The number behind the letter-spaced manual name that opens a page as a
    paragraph of its own (``S N A P M A N U A L``, a blank line, then ``310``), when
    it is the page number that ends the unit's own citation path (``.../page-310``).
    A word, a bullet or a list mark with a capitalized item (``(4) Duties``) stands
    behind it.
``address/telephone``
    ``(<3 digits>) <3 digits>-<4 digits>``, also with a space at the hyphen.
"""

from __future__ import annotations

import re
from collections.abc import Iterator

RULE_FEDERAL_CITATION = "citation/federal-code-whole"
RULE_SECTION_SIGN_LIST = "citation/section-sign-list"
RULE_STATE_RULE_NUMBER = "citation/state-code-number"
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

_BARE_LABEL_RULES = frozenset(
    {
        RULE_FORM_POSITION,
        RULE_APPENDIX_NUMBER,
        RULE_QUESTION_NUMBER,
        RULE_REASON_CODE,
    }
)

_Span = tuple[int, int]

# Refusals only: words that make the number before them a value, beside the units
# that `_us_locator_is_bound` reads. The list is not complete.
_VALUE_AFTER = re.compile(
    r"\s*[(,]?\s*(?:(?i:per|each|times|monthly|weekly|yearly|annual(?:ly)?|daily|people"
    r"|child(?:ren)?(?![ \t]+of\b)|adults?|members?|individuals?|couples?|meals?|acres?|visits?|bedrooms?"
    r"|additional|more|or[ \t]+(?:more|less|fewer|older|younger|over|under|above|below)"
    r"|and[ \t]+(?:over|under|older|younger|above|below)"
    r"|an?[ \t]+(?:day|week|month|year|hour))\b|%)"
)
# Behind a bare label word also in a bracket or behind a dash: `Option 12 (month)`.
_UNIT_BESIDE = re.compile(
    r"\s*[(\[–—-]\s*(?i:calendar|business|working|days?|weeks?|months?|years?|hours?"
    r"|minutes?|persons?|people|percent|dollars?|cents?|times|members?|adults?)\b"
)

# A number that stands free: no digit, letter, separator or sign touches it.
_FREE = r"(?<![\w.,/$¢£¥€₹₩+‐-―−-])"
_END = r"(?![\w%]|[.,/‐-―−-][0-9])"
# What proves that a bare label word and its number end there: a closing mark, a
# dash before a word, a line end before a word, or one of these words. A noun, a
# number (also a spelled one) or an amount behind the number proves nothing
# (`Table 1 1,632`, `Option 3 meals`, `Table 1 - one person`).
_NO_NUMBER = (
    r"(?!\s*(?:[$0-9]|(?i:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve"
    r"|single|couple|up[ \t]+to)\b))"
)
_LABEL_ENDS = (
    rf"(?=\s*\Z|[ \t]*[.,;:?)\]\"”’']{_NO_NUMBER}|[ \t]*[—–]{_NO_NUMBER}\s*[A-Za-z(“\"]"
    rf"|[ \t]+-{_NO_NUMBER}[ \t]+[A-Za-z(“\"]|[ \t]*\({_NO_NUMBER}(?![^)\n]{{0,60}}\$)"
    rf"|[ \t]*\r?\n{_NO_NUMBER}\s*[A-Za-z(“\"•]"
    r"|[ \t]+(?:is|are|was|were|has|have|may|must|shall|should|will|can|cannot|does"
    r"|shows?|contains|lists|describes|provides|appl(?:y|ies)|exceeds|equals?"
    r"|in|on|for|by|from|as|at|with|if|when|that|which|under|above|below|before|after|of"
    rf"|and|or|to|through)\b{_NO_NUMBER})"
)
# A title that ends in the label word makes the number a row of its table
# (`Income Limits Table 1 in household 1,580`, `Gross income: Table 1 in household`).
# So a word directly before the label on its line must be one of these.
_BEFORE_LABEL = re.compile(r"(?P<word>[A-Za-z0-9][\w'’/&-]*)(?P<mark>[:,]?)[^\S\n]+\Z")
_LABEL_MAY_FOLLOW = frozenset(
    "see in use using under from to the on at of for complete enter select mark and or"
    " by with this per is as go through choose check that if".split()
)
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
_SIGNED_CFR_TITLE = re.compile(
    r"(?P<title>[0-9]{1,2})[ \t]+C\.?[ \t]?F\.?[ \t]?R\.?[ \t]*§"
)
# Between two citations: `7 U.S.C. § 2015, 7 U.S.C. § 2016 and 42 U.S.C. § 1396a`.
_NEXT_CITATION = re.compile(r"\s*(?:[,;]\s*)?(?:(?:and|or|see|see also)\s+)?")
_SECTION_SIGN_LIST = re.compile(
    r"§§[ \t]*(?P<first>[1-9][0-9]{1,3})\.[1-9][0-9]{0,3}(?:\([A-Za-z0-9]{1,5}\))*"
    r"(?P<number>(?:(?:,[ \t]*(?:and[ \t]+|or[ \t]+)?|[ \t]+(?:and|or)[ \t]+)"
    rf"(?P=first)\.[1-9][0-9]{{0,3}}(?:\([A-Za-z0-9]{{1,5}}\))*)+){_END}"
)

_FLORIDA_SECTION = r"[1-9][0-9]{1,3}\.[0-9]{2,4}(?:\([A-Za-z0-9]{1,3}\))*"
# A later section of a list repeats the chapter of the first, or leaves it out.
_HAWAII_SECTION = r"-[ \t]?[1-9][0-9]{0,2}(?:\.[0-9]{1,2})?"
_HAWAII_NEXT = (
    rf"(?:;|,(?:[ \t]*and)?|[ \t]+(?:and|to|through))[ \t]*"
    rf"(?:(?P=chapter){_HAWAII_SECTION}|-[1-9][0-9]{{0,2}})"
)
#: The rule-number shapes of a State's own code, by jurisdiction.
_STATE_RULE_NUMBERS = {
    "us-or": re.compile(
        r"(?<![\w.,/$-])(?P<number>[1-9][0-9]{2}(?:[ \t]?-|-\s)[0-9]{3}(?:[ \t]?-|-\s)[0-9]{4})"
        r"(?![\w%-])"
    ),
    "us-wa": re.compile(
        r"(?<![\w.,/$-])(?P<whole>[1-9][0-9]{2}-[0-9]{2,3}[A-Z]?-[0-9]{3,5})(?=[ \t]+WAC\b)"
        r"|(?<![A-Za-z])[Cc]hapter[ \t]+(?P<number>[1-9][0-9]{2}-[0-9]{2,3}[A-Z]?)(?=[ \t]+WAC\b)"
        r"|(?<![A-Za-z])WAC[ \t]+"
        r"(?P<behind>[1-9][0-9]{2}-[0-9]{2,3}[A-Z]?(?:-[0-9]{3,5})?)(?![\w%-])"
    ),
    "us-mi": re.compile(
        r"(?<![A-Za-z])Mich(?:igan)?\.?[ \t]+Admin\.?[ \t]+Code,?[ \t]+R[ \t]+"
        r"(?P<number>[1-9][0-9]{2}\.[0-9]{1,5}(?:[ \t]?[-–][ \t]?[1-9][0-9]{2}\.[0-9]{1,5})?)"
        r"(?![\w%])"
    ),
    "us-hi": re.compile(
        rf"(?<![A-Za-z])HRS[ \t]+§(?P<list>§)?[ \t]?(?P<number>(?P<chapter>[1-9][0-9]{{1,2}}[A-Z]?){_HAWAII_SECTION}"
        rf"(?(list)(?:{_HAWAII_NEXT})*)){_END}"
    ),
    "us-fl": re.compile(
        rf"(?<![A-Za-z])[Ss]ections?[ \t]+(?P<number>{_listed(_FLORIDA_SECTION)})"
        r"(?=,?[ \t]+(?:Florida[ \t]+Statutes|F\.[ \t]?S\.))"
    ),
}

# -- the manual's own numbers ----------------------------------------------------

_EXAMPLE_LABEL = re.compile(
    r"(?<![A-Za-z])(?:Example|EXAMPLE)[ \t]+(?P<number>[1-9][0-9]?)"
    r"(?=[ \t]?:(?![0-9])|[ \t]+OF(?:[ \t]+[A-Z]{2,}){1,8}:)"
)
# `See 540.34 3 persons`, `See 540.34 x 2`, `See 540.34 three persons`.
_COUNT_FOLLOWS = re.compile(
    r"[^\S\n]+(?:[^\w\s(\[{.,;:!?\"'“”‘’)\]}§&•*/–—-]|[*/–-][^\S\n]*[0-9]|[0-9]|[xX]\b"
    r"|(?i:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\b)"
)
_PATH_CHAPTER = re.compile(r"(?P<chapter>[1-9][0-9]{2,3})-(?!percent)[a-z]")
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
_ARKANSAS_SNAP_MANUAL = "us-ar/manual/dhs/snap-policy-manual/"
# `SNAP CERTIFICATION MANUAL – SECTION 9000`: the number of the page's section.
_SNAP_RUNNING_LINE = re.compile(
    r"(?<![A-Za-z])SNAP[ \t]?CERTIFICATION[ \t]+MANUAL[ \t]?[–-][ \t]?SECTION[ \t]+"
    r"(?P<number>(?P<lead>[1-9][0-9]?)000)(?=[ \t]+[0-9]|[ \t]*(?:\r?\n|\Z))"
)
_SNAP_TITLE = r"[ \t]+(?=[A-Z“\"(])"
_SNAP_IN_TITLE = r"(?![.;!?][ \t])"
_SNAP_HEADING_CLOSES = r"\??\s+SNAP[ \t]+(?:Manual|MANUAL)[ \t]+[01]?[0-9]/[0-3]?[0-9]/(?:[0-9]{4}|[0-9]{2})(?![\w/])"
_SNAP_SECTION = r"[1-9][0-9]{2,4}(?:\.[0-9]{1,2}){0,3}(?![0-9])"
# A range of sections; `SNAP 9441` alone is read in `source_completeness`. The
# words that point to a section stand before it (`gets SNAP 1500-1600`). What
# proves that the reference ends at its number: a closing mark, the end of
# the line, or a word of a sentence that goes on about the section.
_SNAP_REFERENCE = re.compile(
    r"\b(?:[Ss]ee|(?:appears?|below|contained|explained|found|instructed|provisions|specified)[ \t]+in"
    r"|accordance[ \t]+with|policies[ \t]+at)[ \t]+"
    rf"SNAP[ \t]+(?P<number>(?P<low>{_SNAP_SECTION})[ \t]?[-–]\s?(?P<high>{_SNAP_SECTION}))"
    rf"{_END}(?=[ \t]*(?:[.,;)]|\r?\n|\Z)|[ \t]+(?:for|and|or|when|if|will|may|must|are|is|below|above)\b)"
)
_ARKANSAS_PAGE_SECTION = re.compile(
    r"(?i:Medical Services Policy Manual,[ \t]?Section)[ \t]+(?P<letter>[A-Z])\b"
)
_CHAPTER_NUMBER = re.compile(
    rf"(?<![A-Za-z])Chapter[ \t]+(?P<number>[1-9][0-9]{{2,3}}(?:\.[0-9]{{1,3}}){{0,2}}){_END}"
)
_CODE = r"[\"“‘']?[0-9]{2,4}(?![0-9])[\"”’']?"
_REASON_CODE = re.compile(
    r"(?<![A-Za-z])(?:[Rr]eason|[Cc]losing|[Dd]enial|[Aa]ction)[ \t]+code"
    rf"(?:[ \t]+(?P<one>{_CODE}(?:(?<=[0-9]{{3}})[ \t]+or[ \t]+{_CODE}|,?[ \t]+option[ \t]+[1-9])?)"
    rf"|s[ \t]+(?P<many>{_listed(_CODE)})){_END}(?![ \t]+of\b){_LABEL_ENDS}"
)
_NOTICE_OPTION = re.compile(
    r"(?<![A-Za-z])[Nn]otice[ \t]+(?P<number>[0-9]{3}[ \t]+option[ \t]+[1-9])"
    rf"{_END}{_LABEL_ENDS}"
)
# `the income in question 2 pay stubs prove`: that is no number of a question.
_QUESTION_NUMBER = re.compile(
    r"(?<![A-Za-z])[Qq]uestion(?:[ \t]+(?P<one>[1-9][0-9]?)"
    r"|s[ \t]+(?P<many>[1-9][0-9]?(?:,[ \t]*[1-9][0-9]?)*,?[ \t]+(?:and|or|through)[ \t]+"
    rf"[1-9][0-9]?)){_END}{_LABEL_ENDS}"
)
_IN_QUESTION = re.compile(r"(?i:\b(?:in|into|beyond|without|under|open))\s+\Z")
_FORM_POSITION = re.compile(
    r"(?<![A-Za-z])(?:(?:Field|Option|Step|Line|Table)[ \t]+(?P<one>[1-9][0-9]?)"
    r"|Fields[ \t]+(?P<many>[1-9][0-9]?[ \t]?(?:[-–]|and|or|through)[ \t]?[1-9][0-9]?)"
    r"|(?i:in|to|from|on|see|mark|check|complete|change)[ \t]+Box[ \t]+(?P<box>[1-9][0-9]?)"
    rf"|in[ \t]+field[ \t]+(?P<field>[1-9][0-9]?)(?=[ \t]+of\b)){_END}{_LABEL_ENDS}"
)
_POST_OFFICE_BOX = re.compile(
    r"(?<![A-Za-z])(?:P(?:ost)?\.?[ \t]?O(?:ffice)?\.?|PO)[ \t]+Box[ \t]+"
    rf"(?P<number>[1-9][0-9]{{0,5}}){_END}(?!\s*\$)"
)
# The extraction can part the first letter from its word (`A ppendix`).
_APPENDIX_HYPHEN = re.compile(
    r"(?<![A-Za-z])A[ \t]?(?:ppendix|PPENDIX)[ \t]+[A-Z]-[ \t]?"
    rf"(?P<number>[1-9][0-9]?){_END}"
)
_APPENDIX_NUMBER = re.compile(
    r"(?<![A-Za-z])A[ \t]?(?:ppendix|PPENDIX)[ \t]+"
    rf"(?:[A-Z][ \t]?(?P<lettered>[1-9])|(?P<number>[1-9][0-9]?)){_END}{_LABEL_ENDS}"
)
_OPERATIONS_MEMO = re.compile(
    r"(?<![A-Za-z])Operations[ \t]+Memorand(?:um[ \t]+(?:No\.?[ \t]+|#[ \t]?)?(?P<one>[0-9]{6})"
    rf"|a[ \t]+(?:Nos?\.?[ \t]+)?(?P<many>{_listed(r'0[0-9]{5}(?![0-9])')})){_END}"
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
)
_ILLINOIS_FORM = re.compile(
    r"(?<![\w-])IL[ \t]?(?P<number>[1-9][0-9]{2}-[ \t]?[0-9]{3,4})[A-Z]{0,3}(?![\w%]|[ \t]+FPL\b)"
)
_ARKANSAS_FORM = re.compile(
    rf"(?<![\w-])(?P<agency>DCO|SSA)-\s?(?P<number>[1-9][0-9]{{0,3}})(?:-[A-Z]{{1,3}}[0-9]?)?{_END}"
)
_ARKANSAS_WHOLE_FORM = re.compile(
    r"(?<![\w-])(DCO|SSA)-([1-9][0-9]{0,3})(?![\w%]|[.,][0-9])"
)
_STATE_FORMS = {"us-il": _ILLINOIS_FORM, "us-ar": _ARKANSAS_FORM}
# 8 U.S.C. 1101(a)(15): the letter of the class and its highest printed number.
_NONIMMIGRANT_CLASS = re.compile(
    r"(?<![\w-])(?:A-(?P<a>[1-3])|B-(?P<b>[12])|C-(?P<c>[1-3])|E-(?P<e>[1-3])|F-(?P<f>[1-3])"
    r"|G-(?P<g>[1-5])|J-(?P<j>[12])|K-(?P<k>[1-4])|L-(?P<l>[12])|M-(?P<m>[1-3])"
    r"|N-(?P<n>[89])|O-(?P<o>[1-3])|P-(?P<p>[1-4])|Q-(?P<q>[1-3])|R-(?P<r>[12])"
    rf"|T-(?P<t>[1-6])|U-(?P<u>[1-5])|V-(?P<v>[1-3])){_END}"
)
_NONIMMIGRANT_TEXT = re.compile(
    r"(?i:\bnon-?[ \t]?immigrants?\b|\bvisa[ \t]+(?:holders?|status|class|category)\b"
    r"|\bderivative\b[^.\n]{0,20}\bvisas?\b)|(?<![A-Za-z])(?:[B-Z]|[A-Z]-[1-9])[ \t]+visas?\b"
    r"|101\(a\)\(15\)"
)
#: The one manual whose extraction prints headings letter by letter.
_SPACED_MANUAL = "us-sc/manual/dss/snap-policy-manual"
_SPACED_HEADING = re.compile(
    r"(?<!\S)(?P<number>[1-9](?: [0-9])? ?\. ?[1-9](?: [0-9])?)"
    r"(?! (?:P E R|P E O P L E|A D U L T|T I M E S|D O L L A R|D A Y|M O N T H|Y E A R"
    r"|W E E K|H O U R|M E M B E R|F O R |F A C T O R|A C R E|C E N T|M I N U T E))"
    r"(?= [A-Z](?: [A-Z&/,'’-]){4,}(?![A-Za-z]))"
)
# The letters of the heading, up to the first word that is not spelled out.
_SPACED_LETTERS = re.compile(r"(?: [A-Z&/,'’()-](?![A-Za-z]))+")
_SENTENCE_GOES_ON = re.compile(r"[ \t]+[a-z]")
_OWN_PAGE = re.compile(
    r"\A\s*(?:[A-Z&] )+M A N U A L[ \t]*\r?\n[ \t]*\r?\n\s*(?P<number>[1-9][0-9]{0,3})"
    r"(?=[ \t]+(?:[A-Za-z•]|\((?:[A-Z]{1,3}|[1-9][0-9]?)\)[ \t]+[A-Z]))"
)
_PATH_PAGE = re.compile(r"/page-(?P<page>[1-9][0-9]{0,3})/?\Z")
_TELEPHONE = re.compile(
    r"(?<![\w$])(?P<number>\([2-9][0-9]{2}\)[ \t]?[2-9][0-9]{2}[ \t]?-[ \t]?[0-9]{4})(?![\w%-])"
)


def _label_may_stand(text: str, start: int) -> bool:
    """No word of a title and no number stands directly before the label word."""

    if text[max(0, start - 40) : start].rstrip(" \t\u00a0").endswith(")"):
        return False  # `Income Limits (Monthly) Table 1 in household`
    before = _BEFORE_LABEL.search(text, max(0, start - 40), start)
    if before is None:
        return True
    word = before["word"]
    if before["mark"] and not text.startswith("Table", start):
        return True  # Only a table has rows: `M0710, Appendix 5`, `as follows: Step 1`.
    return word.lower() in _LABEL_MAY_FOLLOW


def _is_spaced_sentence(text: str, end: int) -> bool:
    """A word in small letters goes on behind the spaced letters from ``end``."""

    letters = _SPACED_LETTERS.match(text, end)
    return (
        letters is not None and _SENTENCE_GOES_ON.match(text, letters.end()) is not None
    )


def _one_width(codes: str) -> bool:
    return len({len(code) for code in re.findall(r"[0-9]{2,}", codes)}) == 1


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
        named = label
    else:
        named = rf"{chapter}\.[1-9][0-9]{{0,3}}(?![0-9])"
        label = rf"{chapter}\.[1-9][0-9]{{1,3}}(?![0-9])"
    return (
        re.compile(
            r"(?<![A-Za-z])(?:(?i:see|refer[ \t]+to)|HB)"
            rf"[ \t]+(?P<number>{_listed(label)}){_END}"
        ),
        # One digit behind the point can be a decimal (`see 540.5`), so the word
        # must name a section.
        re.compile(
            rf"(?<![A-Za-z])(?:(?i:sections?)|§{{1,2}})[ \t]+(?P<number>{_listed(named)}){_END}"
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
                    rf"(?<![\w-])(?<!Part )(?<!Class ){letters.pop()}-[ \t]?(?P<number>[1-9][0-9]{{2,3}})(?![\w%-])"
                )
            )
    return tuple(patterns)


def _is_an_amount(text: str, start: int) -> bool:
    """Whether a ``$`` stands before the number, also with a few blanks between."""

    return text[max(0, start - 8) : start].rstrip().endswith("$")


def _arkansas_snap_sections(text: str) -> Iterator[tuple[_Span, _Span]]:
    """The section numbers that a page of the Arkansas SNAP manual prints."""

    for match in _SNAP_REFERENCE.finditer(text):
        low, high = (
            float(".".join(match[end].split(".")[:2])) for end in ("low", "high")
        )
        if low < high and not _VALUE_AFTER.match(text, match.end()):
            yield match.span("number"), match.span()
    lines = list(_SNAP_RUNNING_LINE.finditer(text))
    if len(lines) != 1:
        return
    line = lines[0]
    yield line.span("number"), line.span()
    number = rf"(?P<number>{line['lead']}[0-9]{{3}}(?:\.[0-9]{{1,2}}){{0,3}}){_END}"
    # Behind the section number: each heading from its number to the next one.
    label = re.compile(
        rf"[ \t]+{number}{_SNAP_TITLE}(?:{_SNAP_IN_TITLE}[^\n])*?(?=[ \t]{{1,9}}{line['lead']}[0-9]{{3}}|[ \t]{{0,9}}(?:\r?\n|\Z))"
    )
    position = line.end()
    while (heading := label.match(text, position)) is not None:
        if _is_an_amount(text, heading.start("number")):
            break
        yield heading.span("number"), (line.start(), heading.end())
        position = heading.end()
    # A paragraph directly behind the running line that holds one heading only.
    alone = re.compile(
        rf"[ \t]*\r?\n\s*{number}{_SNAP_TITLE}(?:{_SNAP_IN_TITLE}[^\n]){{2,120}}(?<![.;:!,])[ \t]*(?=\r?\n\s*?\n)"
    )
    if (heading := alone.match(text, position)) is not None:
        yield heading.span("number"), (line.start(), heading.end())
    dated = re.compile(
        rf"{_FREE}{number}{_SNAP_TITLE}(?:{_SNAP_IN_TITLE}(?![ \t]{line['lead']}[0-9]{{3}})[^\n]){{2,160}}?"
        rf"{_SNAP_HEADING_CLOSES}"
    )
    for match in dated.finditer(text):
        if not _is_an_amount(text, match.start("number")):
            yield match.span("number"), match.span()


def reference_number_spans(
    text: str, *, corpus_citation_path: str
) -> Iterator[tuple[str, _Span, _Span]]:
    """The rule, the discharged span and the whole match of each closed form."""

    from axiom_encode.harness.source_completeness import (
        _us_cfr_title_is_bound,
        _us_locator_is_bound,
        _us_locator_opens_line_or_sentence,
    )

    def free(match: re.Match[str]) -> bool:
        return not (
            _us_locator_is_bound(text, match.start(), match.end())
            or _VALUE_AFTER.match(text, match.end())
        )

    simple = (
        (RULE_SECTION_SIGN_LIST, (_SECTION_SIGN_LIST,)),
        (RULE_OWN_CHAPTER_SECTION, _own_chapter_patterns(corpus_citation_path)),
        (RULE_OWN_MANUAL_SECTION, _own_manual_patterns(text, corpus_citation_path)),
        (RULE_CHAPTER_NUMBER, (_CHAPTER_NUMBER,)),
        (RULE_NOTICE_OPTION, (_NOTICE_OPTION,)),
        (RULE_APPENDIX_NUMBER, (_APPENDIX_HYPHEN,)),
        (RULE_FORM_POSITION, (_POST_OFFICE_BOX,)),
        (RULE_NUMBERED_GUIDE, (_NUMBERED_GUIDE,)),
        (RULE_NAMED_FORM, _NAMED_FORMS),
        (RULE_TELEPHONE, (_TELEPHONE,)),
    )
    for rule, patterns in simple:
        for pattern in patterns:
            for match in pattern.finditer(text):
                if rule == RULE_OWN_CHAPTER_SECTION and _COUNT_FOLLOWS.match(
                    text, match.end()
                ):
                    continue
                if free(match):
                    yield rule, match.span("number"), match.span()
    if corpus_citation_path.startswith(_ARKANSAS_SNAP_MANUAL):
        for number, whole in _arkansas_snap_sections(text):
            yield RULE_OWN_MANUAL_SECTION, number, whole
    previous = None
    for match in _FEDERAL_CITATION.finditer(text):
        in_a_row = previous is not None and _NEXT_CITATION.fullmatch(
            text, previous, match.start()
        )
        if not in_a_row and _us_cfr_title_is_bound(text, match.start()):
            previous = None
            continue
        previous = match.end()
        if free(match):
            title = _SIGNED_CFR_TITLE.match(text, match.start())
            start = title.end("title") if title else match.start("number")
            yield RULE_FEDERAL_CITATION, (start, match.end("number")), match.span()
    for match in _EXAMPLE_LABEL.finditer(text):
        yield RULE_EXAMPLE_LABEL, match.span("number"), match.span()
    state = corpus_citation_path.split("/")[0]
    whole_forms = set(_ARKANSAS_WHOLE_FORM.findall(text)) if state == "us-ar" else ()
    for rule, pattern in (
        (RULE_STATE_RULE_NUMBER, _STATE_RULE_NUMBERS.get(state)),
        (RULE_NAMED_FORM, _STATE_FORMS.get(state)),
        (RULE_FORM_POSITION, _FORM_POSITION),
        (RULE_APPENDIX_NUMBER, _APPENDIX_NUMBER),
        (
            RULE_SPACED_HEADING,
            _SPACED_HEADING
            if corpus_citation_path.startswith(_SPACED_MANUAL)
            else None,
        ),
        (RULE_OPERATIONS_MEMO, _OPERATIONS_MEMO),
        (RULE_QUESTION_NUMBER, _QUESTION_NUMBER),
        (RULE_REASON_CODE, _REASON_CODE),
    ):
        for match in pattern.finditer(text) if pattern else ():
            if rule == RULE_QUESTION_NUMBER and _IN_QUESTION.search(
                text, max(0, match.start() - 12), match.start()
            ):
                continue
            # `code in field 5 of the screen`: `in` and `of` hold that label.
            if (
                rule in (RULE_FORM_POSITION, RULE_APPENDIX_NUMBER)
                and match.lastgroup != "field"
                and not _label_may_stand(text, match.start())
            ):
                continue
            if rule in _BARE_LABEL_RULES and _UNIT_BESIDE.match(text, match.end()):
                continue
            # `2 . 5 P E O P L E` in a sentence is a value, no heading.
            if rule == RULE_SPACED_HEADING and not _us_locator_opens_line_or_sentence(
                text, match.start()
            ):
                continue
            if rule == RULE_SPACED_HEADING and _is_spaced_sentence(text, match.end()):
                continue
            # A split code: `(DCO- 254)`, or whole at another place of the unit.
            if (
                pattern is _ARKANSAS_FORM
                and (match["agency"], match["number"]) not in whole_forms
                and not text.endswith("(DCO", 0, match.start("number") - 2)
            ):
                continue
            # Codes of one system have one width: `052 and 1200` is no code list.
            if rule == RULE_REASON_CODE and not _one_width(match[match.lastgroup]):
                continue
            if free(match):
                yield rule, match.span(match.lastgroup), match.span()
    header = _OWN_PAGE.match(text)
    page = _PATH_PAGE.search(corpus_citation_path)
    # The path proves this number, so a noun behind it (`310 Individuals`) is text.
    if (
        header
        and page
        and header["number"] == page["page"]
        and not _us_locator_is_bound(text, header.start(), header.end())
    ):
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
