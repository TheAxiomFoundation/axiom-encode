"""Reference numbers of California letters that complete-source numeric recall discharges.

The California Department of Social Services (CDSS) writes to the counties in All
County Letters (ACL) and All County Information Notices (ACIN). A letter names other
letters, sections of the Manual of Policies and Procedures (MPP), sections of the
Welfare and Institutions Code, federal citations, notices and forms by number, and an
attachment prints the amended manual text with its section labels. Such a number
points to something; it is no value of the rule. Each rule here reads one whole
printed form, and the form itself proves what the number is. There is no list of words
to ignore. A number that no form covers keeps its demand, a number with a currency
sign, an operator, a percent sign or a unit beside it is not read, and the same value
elsewhere in the unit keeps its demand.

In a list, only the first member stands behind the name of the numbered thing. Each
later member has the same printed shape, and a closed end must follow it (``_ENDS``).
When one later member has no closed end, or when the list ends in a value, the later
members of that list keep their demand: ``Section 63-503.242, .3 or .4 times the
income`` states two rates. One kind of later member needs no closed end: a section that
repeats the division of the named one (``Sections 63-301.33 and 63-503.13``).

An amended text marks what it takes out and puts in: ``[-old-]`` and ``{+new+}``. The
forms read through these marks (``_without_marks``), and a number that a mark parts
(``.3{+63+}``) is not read. A number is never read only because it stands in a mark.

Rules (units of ``CALIFORNIA_LETTER_UNITS``; registered in
``numeric_recall_structural_labels``):

``citation/california-letter-number``
    ``ALL COUNTY LETTER (ACL) NO. 06-31``, ``ACL 12-62``, ``ACIN I-58-13`` and
    lists of such numbers (``ACL NO. 01-66; 02-66; 04-59``).
``running-header/california-letter-page``
    The page behind the letter's own running head (``All County Letter No. 14-100
    Page Ten``), and the ``Page Five`` that opens the fifth page of a document.
``running-header/california-attachment-page``
    A bare page number that opens a page as a paragraph of its own. Proof: at least
    ``MIN_SUPPORTING_PAGES`` of the nearest pages of the document open in the same
    form, and the number less the page ordinal of the path is the same on each.
``citation/california-manual-section``
    Sections of the MPP behind ``Section``, ``§`` or ``MPP``, with a list
    (``Section 63-503.242, .251, .441(a), and .442(c)``).
``heading/california-manual-section``
    ``63-503 DETERMINING HOUSEHOLD ELIGIBILITY``, ``63-503 (Continued)`` and
    ``63-501 .3 Exclusions``. Proof: the unit cites the same section with one of the
    names above, or prints it with ``(Continued)``.
``heading/california-manual-subsection``
    ``.442 (Continued)``; and ``.251 Billed Expenses`` as the opening of a paragraph,
    when the paragraph is a heading that ends in ``(Continued)`` or the unit cites a
    section with the same first digit behind its point (``63-503.242``).
``citation/california-code-section-list``
    ``Sections 10554, 11265.1, .2, and .3, and 18910, Welfare and Institutions
    Code``: the name of the code closes the list.
``citation/federal-code-spelled-out``
    ``7 Code of Federal Regulations (CFR) 271.2``, ``7 United States Code (U.S.C.)
    2012, 2014(e), and 2017(c)`` and ``42 U.S.C.A. 5122``.
``citation/federal-register-issue``
    ``Federal Register, Vol. 59, No. 235``.
``citation/public-law-abbreviated``
    ``Public Law (P.L.) 100-435``.
``citation/federal-notice-number``
    ``FNS ANs 91-24, 91-30``, ``Administrative Notice No. 89-12, No. 92-23``,
    ``Policy Memos 82-9 dated December 8, 1981, and 88-4`` and ``Waiver Letter
    WFS-100:FS-10-6-CA``.
``form-code/california-form``
    ``Temp 2225`` and the revision ``(7/06)`` directly behind a form code
    (``TEMP 2227 ENG/SP (7/06)``, ``SAR 2 (3/15)``, ``TM44-315O (07/24)``).
"""

from __future__ import annotations

import re
from collections.abc import Iterator

from axiom_encode.harness.numeric_recall_reference_numbers import (
    _COUNT_FOLLOWS,
    _VALUE_AFTER,
)
from axiom_encode.harness.running_header_witness import (
    MIN_SUPPORTING_PAGES,
    bound_document_pages,
    page_document,
)

RULE_LETTER_NUMBER = "citation/california-letter-number"
RULE_LETTER_PAGE = "running-header/california-letter-page"
RULE_ATTACHMENT_PAGE = "running-header/california-attachment-page"
RULE_MANUAL_SECTION = "citation/california-manual-section"
RULE_MANUAL_HEADING = "heading/california-manual-section"
RULE_MANUAL_SUBSECTION = "heading/california-manual-subsection"
RULE_CODE_SECTIONS = "citation/california-code-section-list"
RULE_FEDERAL_CODE = "citation/federal-code-spelled-out"
RULE_FEDERAL_REGISTER = "citation/federal-register-issue"
RULE_PUBLIC_LAW = "citation/public-law-abbreviated"
RULE_FEDERAL_NOTICE = "citation/federal-notice-number"
RULE_FORM_CODE = "form-code/california-form"

#: The registered rules and what each proves.
CALIFORNIA_LETTER_RULES = {
    RULE_LETTER_NUMBER: "the number of a letter or notice to the California counties",
    RULE_LETTER_PAGE: "the page of a California letter behind its running head",
    RULE_ATTACHMENT_PAGE: "the bare page number that opens the pages of a document",
    RULE_MANUAL_SECTION: "a section of the California Manual of Policies and Procedures",
    RULE_MANUAL_HEADING: "a heading number of a manual section that the unit cites",
    RULE_MANUAL_SUBSECTION: "a subsection label in an amended manual text",
    RULE_CODE_SECTIONS: "a section list that the Welfare and Institutions Code closes",
    RULE_FEDERAL_CODE: "a number of a federal citation with the code spelled out",
    RULE_FEDERAL_REGISTER: "the volume and the issue of the Federal Register",
    RULE_PUBLIC_LAW: "the number of a public law",
    RULE_FEDERAL_NOTICE: "the number of a federal notice, memo or waiver letter",
    RULE_FORM_CODE: "the number or the revision of a named California form",
}

#: The CDSS letters and the CDSS manual that the letters amend.
CALIFORNIA_LETTER_UNITS = (
    "us-ca/guidance/cdss/",
    "us-ca/regulation/cdss-mpp/",
    "us-ca/regulation/mpp/",
)

_Span = tuple[int, int]
_Found = tuple[str, _Span, _Span]

_MARK = re.compile(r"\{\+|\+\}|\[-|-\]")

# Blanks between two parts of a form, line breaks and blanked marks included.
_GAP = r"\s{1,12}"
_GAP0 = r"\s{0,12}"
# One paragraph of a citation (`(a)`, `(viii)`, `(3)`), up to eight in a row.
_PARAGRAPHS = r"(?:\s{0,6}\([A-Za-z0-9]{1,5}\)){0,8}"
_NO_LETTER_BEFORE = r"(?<![A-Za-z])"
_DATE = r"[A-Z][a-z]{2,8}\.?[ \t]{1,3}[0-9]{1,2},[ \t]{0,3}[0-9]{4}"
_JOIN = re.compile(
    rf"{_GAP0}(?:[,;]{_GAP0}(?:(?:and|or){_GAP})?|(?:and|or|through|&){_GAP})"
)
_NUMBER = re.compile(r"\$?[0-9]{1,9}(?:[.,-][0-9]{1,9}){0,3}")
# Counts of this source family that the shared unit words do not have.
_COUNTED_AFTER = re.compile(r"\s{1,12}(?:households?|cases?|workdays?)\b")
_GOES_ON = r"(?:of|whichever|multiplied|rounded|plus|minus)"
# What may follow a later member of a list. A noun, a number or `of` is no end.
_ENDS = re.compile(
    rf"{_GAP0}(?:[,;:.)\]](?!\s{{0,6}}{_GOES_ON}\b)|\Z"
    rf"|(?:and|or|through|&){_GAP}[0-9.A-Z]"
    r"|et[ \t]+seq|to[ \t]+read|as[ \t]+(?:amended|specified)|shall\b|(?i:dated|issued)\b)"
)

# -- letters -------------------------------------------------------------------

_NUMBER_WORD = r"(?i:nos?)\b\.?"
_LETTER_CUE = re.compile(
    rf"{_NO_LETTER_BEFORE}(?:(?:All[ \t-]{{1,3}}County[ \t]{{1,3}}Letters?"
    rf"|ALL[ \t-]{{1,3}}COUNTY[ \t]{{1,3}}LETTERS?)(?:{_GAP0}\(ACLs?\))?|ACLs?)"
    rf"{_GAP0},?{_GAP0}(?:{_NUMBER_WORD}{_GAP0})?"
)
_NOTICE_CUE = re.compile(
    rf"{_NO_LETTER_BEFORE}(?:(?i:all[ \t-]{{1,3}}county[ \t]{{1,3}}information[ \t]{{1,3}}"
    rf"notices?)(?:{_GAP0}\(ACINs?\))?|ACINs?){_GAP0},?{_GAP0}"
    rf"(?:{_NUMBER_WORD}{_GAP0})?"
)
_YEAR = r"[0-9]{2}"
_LETTER = re.compile(rf"{_YEAR}-\s?[0-9]{{2,3}}E?(?![A-Za-z])")
_NOTICE = re.compile(rf"I-\s?[0-9]{{1,3}}\s?-\s?{_YEAR}E?(?![A-Za-z])")
_PAGE_NAMES = (
    "One Two Three Four Five Six Seven Eight Nine Ten Eleven Twelve Thirteen Fourteen"
    " Fifteen Sixteen Seventeen Eighteen Nineteen Twenty"
).split()
_PAGE_NAME = rf"(?:{'|'.join(_PAGE_NAMES)})"
_PAGE_BEHIND_HEAD = re.compile(
    rf"[ \t]{{0,6}}\r?\n?[ \t]{{0,6}}Page[ \t]{{1,3}}(?P<number>{_PAGE_NAME})(?![\w-])"
)
_PAGE_OPENS = re.compile(rf"\s*Page[ \t]{{1,3}}(?P<number>{_PAGE_NAME})[ \t]*\r?\n")
_BARE_PAGE = re.compile(
    r"\s*(?P<number>[1-9][0-9]{0,2})[ \t]*\r?\n[ \t]*\r?\n\s*(?![\s$0-9])"
)
#: How many of the nearest pages the proof of a bare page number reads.
_NEAREST_PAGES = 12

# -- the manual ------------------------------------------------------------------

_BASE = r"[1-9][0-9]-\s?[0-9]{3,4}"
_POINT = r"\.[0-9]{1,4}"
_MANUAL_CUE = re.compile(
    rf"{_NO_LETTER_BEFORE}(?:(?:\(MPP\)|MPP),?{_GAP0}|(?:[Ss]ections?|SECTIONS?){_GAP})"
    rf"|§{{1,2}}{_GAP0}"
)
_SECTION = re.compile(rf"(?P<base>{_BASE})(?P<point>{_POINT})?[a-z]?{_PARAGRAPHS}")
_SUBSECTION = re.compile(rf"(?P<point>{_POINT}){_PARAGRAPHS}")
_CONTINUED = r"\((?i:continued|cont\.)\)"
_HEADING = re.compile(
    rf"{_NO_LETTER_BEFORE}(?P<base>{_BASE})(?=\s{{1,6}}(?:{_CONTINUED}"
    r"|[A-Z]{3,}[ \t,/-]{1,3}(?:[A-Z&/,-]{1,30}[ \t]{1,3}){0,3}?[A-Z]{3,}))"
)
_BASE_CONTINUED = re.compile(
    rf"{_NO_LETTER_BEFORE}(?P<base>{_BASE})(?=\s{{1,6}}{_CONTINUED})"
)
_BASE_WITH_LABEL = re.compile(
    rf"{_NO_LETTER_BEFORE}(?P<base>{_BASE})\s{{1,8}}(?P<label>{_POINT})"
    rf"(?=\s{{1,6}}(?:{_CONTINUED}|[A-Z][a-z]))"
)
_LABEL_CONTINUED = re.compile(rf"(?P<label>{_POINT})(?=\s{{1,6}}{_CONTINUED})")
_LABEL_WITH_TITLE = re.compile(
    rf"(?P<label>{_POINT})(?=[ \t]{{1,6}}[A-Z][a-z]{{2,}}(?P<title>[^\n]{{0,200}}))"
)
#: How far before a label its paragraph is looked for.
_BEFORE_LABEL = 80
_OPENS_PARAGRAPH = re.compile(r"\n[ \t\r]*\n\s*\Z")
# What stands before `.45 (Continued)`: a finished sentence, a closed bracket or the
# opening of a paragraph.
_LABEL_MAY_FOLLOW = re.compile(r"(?:[.)]|\n[ \t\r]*\n)\s*\Z")
_TITLE_CONTINUED = re.compile(rf"{_CONTINUED}[ \t]*\Z")
# The paragraph before a label is finished: a sentence, a bracket or a title.
_FINISHED = re.compile(r"(?:[.)]|[A-Z]{3}|\A\s*[1-9][0-9]{0,2})\s*\Z")

# -- citations --------------------------------------------------------------------

_WELFARE_CODE = rf"Welfare{_GAP}and{_GAP}Institutions{_GAP}Code\b"
_CODE_CUE = re.compile(rf"{_NO_LETTER_BEFORE}[Ss]ections?{_GAP}")
_CODE_SECTION = re.compile(
    rf"[1-9][0-9]{{3,4}}(?:{_POINT})?[a-z]?{_PARAGRAPHS}|{_POINT}{_PARAGRAPHS}"
)
_CODE_NAME = re.compile(rf"{_GAP0},?{_GAP0}(?i:{_WELFARE_CODE})")
_FEDERAL_REGULATIONS = re.compile(
    rf"(?P<number>[1-9][0-9]?{_GAP}(?i:code{_GAP}of{_GAP}federal{_GAP}regulations)"
    rf"(?:{_GAP0}\(C\.?F\.?R\.?\))?"
    rf"(?:{_GAP0},?{_GAP0}(?:(?i:part){_GAP})?"
    rf"[1-9][0-9]{{0,3}}\.[1-9][0-9]{{0,3}}{_PARAGRAPHS})?)"
)
_UNITED_STATES_CODE = re.compile(
    rf"(?P<number>[1-9][0-9]?{_GAP}(?:(?i:united{_GAP}states{_GAP}code)"
    rf"(?:{_GAP0}\(U\.?S\.?C\.?\))?|U\.?S\.?{_GAP}Code|U\.S\.C\.A\.){_GAP0}"
    rf"(?:(?i:sections?){_GAP})?[1-9][0-9]{{0,4}}[a-z]{{0,2}}{_PARAGRAPHS})"
)
_CODE_MEMBER = re.compile(rf"[1-9][0-9]{{2,4}}[a-z]?{_PARAGRAPHS}")
_FEDERAL_REGISTER = re.compile(
    rf"{_NO_LETTER_BEFORE}Federal{_GAP}Register,?{_GAP}Vol(?:ume|\.){_GAP0}"
    rf"(?P<number>[1-9][0-9]{{0,2}},?{_GAP}No\.{_GAP0}[1-9][0-9]{{0,2}})"
)
_PUBLIC_LAW = re.compile(
    rf"{_NO_LETTER_BEFORE}(?i:public{_GAP}law){_GAP0}\(P\.?[ \t]?L\.?\){_GAP0}"
    r"(?P<number>[1-9][0-9]{1,2}-\s?[1-9][0-9]{0,2})"
)
_FEDERAL_NOTICE_CUE = re.compile(
    rf"{_NO_LETTER_BEFORE}(?:FNS,?{_GAP}ANs?|Administrative{_GAP}Notices?"
    rf"(?:{_GAP0}\(ANs?\))?|Policy{_GAP}Memos?){_GAP0}"
)
_FEDERAL_NOTICE = re.compile(rf"(?:No\.{_GAP0})?{_YEAR}-\s?[0-9]{{1,3}}")
_NOTICE_DATE = re.compile(rf"{_GAP0},?{_GAP0}dated{_GAP}{_DATE}")
_WAIVER_LETTER = re.compile(
    rf"{_NO_LETTER_BEFORE}Waiver{_GAP}Letter{_GAP}(?P<number>[A-Z]{{2,4}}-\s?"
    r"[1-9][0-9]{0,3})"
)

# -- forms -------------------------------------------------------------------------

_FORM_REVISION = re.compile(
    r"(?<![\w-])(?:(?:TEMP|CF|SAR|AR)[ \t]?[1-9][0-9]{0,3}"
    r"(?:[ \t](?:ENG/SP|SAR|CR|TEMP))?|T?M[1-9][0-9]-[1-9][0-9]{2}[A-Z]?)"
    r"[ \t]{0,3}\((?P<number>(?:0?[1-9]|1[0-2])/[0-9]{2})\)"
)
_TEMP_FORM = re.compile(
    r"(?<![\w-])Temp[ \t]{1,3}(?P<number>[1-9][0-9]{3})"
    r"(?=\s{0,3}(?:\(|[–—]|must\b|[.,;]|\Z))"
)


def _without_marks(text: str) -> str:
    """The text with each redline mark as blanks; every position stays."""

    return _MARK.sub("  ", text)


def _opens_finished_paragraph(text: str, start: int) -> bool:
    """Whether ``start`` opens the text, or a paragraph behind a finished one."""

    before = text[max(0, start - _BEFORE_LABEL) : start]
    return not before.strip() or bool(
        _OPENS_PARAGRAPH.search(before) and _FINISHED.search(before)
    )


def _page_numbers(
    text: str, corpus_citation_path: str, value_beside
) -> Iterator[_Found]:
    """The page number that opens the unit, when the document proves it."""

    place = page_document(corpus_citation_path)
    if place is None:
        return
    ordinal = place[1]
    named = _PAGE_OPENS.match(text)
    if (
        named is not None
        and ordinal <= len(_PAGE_NAMES)
        and named["number"] == _PAGE_NAMES[ordinal - 1]
    ):
        yield RULE_LETTER_PAGE, named.span("number"), named.span()
    bare = _BARE_PAGE.match(text)
    if bare is None or value_beside(*bare.span("number")):
        return
    pages = bound_document_pages(corpus_citation_path) or {}
    nearest = sorted(
        (page for page in pages if page != ordinal),
        key=lambda page: (abs(page - ordinal), page),
    )[:_NEAREST_PAGES]
    offset = int(bare["number"]) - ordinal
    support = sum(
        other is not None and int(other["number"]) - page == offset
        for page in nearest
        for other in (_BARE_PAGE.match(pages[page]),)
    )
    if support >= MIN_SUPPORTING_PAGES:
        yield RULE_ATTACHMENT_PAGE, bare.span("number"), bare.span("number")


def california_letter_spans(
    text: str, *, corpus_citation_path: str
) -> Iterator[_Found]:
    """The rule, the discharged span and the whole match of each closed form."""

    from axiom_encode.harness.source_completeness import (
        _us_locator_is_bound,
    )

    if not corpus_citation_path.startswith(CALIFORNIA_LETTER_UNITS):
        return
    plain = _without_marks(text)

    def unit_beside(start: int, end: int) -> bool:
        return bool(
            _us_locator_is_bound(plain, start, end)
            or _VALUE_AFTER.match(plain, end)
            or _COUNTED_AFTER.match(plain, end)
        )

    def value_beside(start: int, end: int) -> bool:
        # A mark that parts a number leaves a digit behind blanks: `.3{+63+}`.
        return bool(unit_beside(start, end) or _COUNT_FOLLOWS.match(plain, end))

    def members(
        start: int,
        first: re.Pattern[str],
        later: tuple[re.Pattern[str], ...],
        dated: re.Pattern[str] | None = None,
        *,
        named: bool = True,
    ) -> list[re.Match[str]]:
        """The members of the list at ``start``.

        A member is named when it stands behind the name of the numbered thing, or
        when it repeats the division of the named one (``63-503.13`` behind ``Section
        63-301.33``). The end of any other member must be closed, and when one is
        not, no such member of the list is read: ``.3 or .4 times`` states two rates.
        """

        match = first.match(plain, start)
        found: list[tuple[re.Match[str], bool]] = []
        division = None
        while match is not None:
            here = match.groupdict().get("base")
            if named:
                division = here and here[:3]
            proven = named or (here is not None and here[:3] == division)
            if value_beside(match.start(), match.end()) or not (
                proven or _ENDS.match(plain, match.end())
            ):
                return [item for item, sure in found if sure]
            named = False
            found.append((match, proven))
            end = match.end()
            if dated is not None and (date := dated.match(plain, end)) is not None:
                end = date.end()
            join = _JOIN.match(plain, end)
            match = join and next(
                (
                    item
                    for pattern in later
                    if (item := pattern.match(plain, join.end())) is not None
                ),
                None,
            )
            # `24-36, and 48 months`: the list ends in a value, so it is one of values.
            if join:
                last = _NUMBER.match(plain, join.end())
                if last is not None and (
                    last[0].startswith("$") or unit_beside(*last.span())
                ):
                    return [item for item, sure in found if sure]
        return [item for item, _ in found]

    # Letters and notices, and the page behind a running head.
    for cue_pattern, member in ((_LETTER_CUE, _LETTER), (_NOTICE_CUE, _NOTICE)):
        for cue in cue_pattern.finditer(plain):
            for match in members(cue.end(), member, (member,)):
                yield RULE_LETTER_NUMBER, match.span(), (cue.start(), match.end())
                page = _PAGE_BEHIND_HEAD.match(plain, match.end())
                if page is not None and not unit_beside(*page.span("number")):
                    yield (
                        RULE_LETTER_PAGE,
                        page.span("number"),
                        (cue.start(), page.end()),
                    )
    yield from _page_numbers(text, corpus_citation_path, value_beside)

    # Sections of the manual. The cited ones prove the headings.
    cited: set[str] = set()
    points: set[str] = set()
    for cue in _MANUAL_CUE.finditer(plain):
        for match in members(cue.end(), _SECTION, (_SECTION, _SUBSECTION)):
            if "base" in match.groupdict():
                cited.add(re.sub(r"\s", "", match["base"]))
            if match["point"]:
                points.add(match["point"][1])
            yield RULE_MANUAL_SECTION, match.span(), (cue.start(), match.end())
    cited |= {
        re.sub(r"\s", "", match["base"]) for match in _BASE_CONTINUED.finditer(plain)
    }
    labels: list[re.Match[str]] = []
    for pattern in (_HEADING, _BASE_WITH_LABEL):
        for match in pattern.finditer(plain):
            if re.sub(r"\s", "", match["base"]) in cited and not value_beside(
                *match.span("base")
            ):
                yield RULE_MANUAL_HEADING, match.span("base"), match.span()
                if pattern is _BASE_WITH_LABEL:
                    labels.append(match)
    if cited:
        labels.extend(
            match
            for match in _LABEL_CONTINUED.finditer(plain)
            if _LABEL_MAY_FOLLOW.search(
                plain, max(0, match.start() - _BEFORE_LABEL), match.start()
            )
        )
        for match in _LABEL_WITH_TITLE.finditer(plain):
            if (
                _TITLE_CONTINUED.search(match["title"]) or match["label"][1] in points
            ) and _opens_finished_paragraph(plain, match.start()):
                labels.append(match)
    for match in labels:
        start, end = match.span("label")
        if not value_beside(start, end):
            # `[-.451 For` is a struck label; the reader takes its mark for a sign.
            if text.startswith("[-", start - 2):
                start -= 1
            yield RULE_MANUAL_SUBSECTION, (start, end), match.span()

    # Citations.
    for cue in _CODE_CUE.finditer(plain):
        found = _CODE_SECTION.match(plain, cue.end())
        listed = []
        while found is not None:
            listed.append(found.span())
            join = _JOIN.match(plain, found.end())
            found = join and _CODE_SECTION.match(plain, join.end())
        if listed and _CODE_NAME.match(plain, listed[-1][1]):
            for span in listed:
                yield RULE_CODE_SECTIONS, span, (cue.start(), listed[-1][1])
    for pattern in (_FEDERAL_REGULATIONS, _UNITED_STATES_CODE):
        for match in pattern.finditer(plain):
            if value_beside(*match.span()):
                continue
            yield RULE_FEDERAL_CODE, match.span("number"), match.span()
            if pattern is _UNITED_STATES_CODE:
                join = _JOIN.match(plain, match.end())
                for member in (
                    members(join.end(), _CODE_MEMBER, (_CODE_MEMBER,), named=False)
                    if join
                    else ()
                ):
                    yield (
                        RULE_FEDERAL_CODE,
                        member.span(),
                        (match.start(), member.end()),
                    )
    for rule, pattern in (
        (RULE_FEDERAL_REGISTER, _FEDERAL_REGISTER),
        (RULE_PUBLIC_LAW, _PUBLIC_LAW),
        (RULE_FEDERAL_NOTICE, _WAIVER_LETTER),
        (RULE_FORM_CODE, _FORM_REVISION),
        (RULE_FORM_CODE, _TEMP_FORM),
    ):
        for match in pattern.finditer(plain):
            if not value_beside(*match.span("number")):
                yield rule, match.span("number"), match.span()
    for cue in _FEDERAL_NOTICE_CUE.finditer(plain):
        for match in members(
            cue.end(), _FEDERAL_NOTICE, (_FEDERAL_NOTICE,), _NOTICE_DATE
        ):
            yield RULE_FEDERAL_NOTICE, match.span(), (cue.start(), match.end())
