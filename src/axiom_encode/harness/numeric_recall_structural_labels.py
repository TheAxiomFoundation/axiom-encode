"""Structural labels that complete-source numeric recall discharges, with records.

Numeric recall demands a named scalar for every number of the authoritative
unit. Some numbers are labels of the document's own structure, not rule
quantities. This module discharges such a number only when a grammar proves
what it is, and only that occurrence: the same value elsewhere in the unit
keeps its demand. Every discharge carries its rule id, the span of the number
and the span of the whole grammar match, so a reviewer can audit it.

Rules (``STRUCTURAL_LABEL_RULES``):

``list-ordinal/consecutive-run``
    A label ``N.``, ``N)`` or ``(N)`` is an ordinal only inside a proven run of
    labels of the same form, ``1, 2, ..., k`` (k >= 2) in text order with no gap,
    no repeat and at most ``LIST_RUN_WINDOW`` characters between two labels.
    Each item text starts with a letter (an item that starts with a number or an
    amount is a table row, whose key may be a quantity). The run must match one
    list grammar as a whole: a line list, an enumeration (``when: 1) ...; 2)
    ...; and 3) ...``) or a sentence list that opens a line (see
    ``_run_is_proven``). Lists flattened into running text are not admitted.
``list-ordinal/inline-run``
    A list flattened into running text, as the corpus stores the body of a
    manual page: labels ``N.`` in strict sequence, each in a list position
    (after the end of a sentence, an item separator, a lead-in colon or a
    section heading's revision stamp), each item starting with a capital
    letter and not with a unit of quantity, at most ``INLINE_RUN_WINDOW``
    characters between two labels. The run needs an opening proof (see
    ``_inline_run_is_proven``): label 1 directly follows the colon of a
    lead-in clause, the revision stamp of a section heading or the end of a
    sentence, or the unit is a page whose first ``N.`` token (label or not)
    opens a run that continues from the page before. A number directly after
    a word is never a label, and a run with a gap is not a run. A run whose
    numbers count or key its items is refused by two structural tests: number
    agreement (``1. Violation ... 2. Violations``) and one template (items
    that are the same text when digits are masked). The refusal word lists
    (quantity words after a label or at the end of a lead-in, abbreviations
    before a number) only tighten; no release rests on them, and they are no
    proof that every quantity is caught.
``list-ordinal/whole-run``
    The flattened ``N.`` lists that ``list-ordinal/inline-run`` does not read:
    an item has no full stop (``5. Stocks 6. Bonds 7. Savings bonds.``), the
    list opens the body of a heading (``Reporting Requirements 1. All
    households ...``), or the lead-in ends in a conjunction or a modal verb
    after a quantity word (``one month shall: 1. Receive ...``). The rule
    reads every ``N.`` token that text follows on its line, and proves a run
    as a whole or not at all. The tokens are exactly ``1..k`` with k >= 3,
    each within ``INLINE_RUN_WINDOW`` of the one before. Any other ``N.``
    token inside the run, or in reach after it, voids the run, except a ``1.``
    after its last label, which can only start another run. Label 1 follows a
    lead-in colon, or a title case phrase that opens its line or follows the
    end of a sentence. Every item starts with a capital letter, and the
    numbers do not count or key the items. At least one later label follows
    the end of a sentence, an item separator or a blank line. Any other later
    label is allowed only after a lead-in colon and only when its item ends in
    the list conjunction, in closed parentheses or curly quotes, or, before
    the last label of the first kind, as a short phrase of plain words with no
    auxiliary verb. Some closed word lists take part in the proof: the
    conjunctions and modal verbs that end a lead-in, the conjunctions that end
    an item, the small words of a heading, ``etc.`` before a label, and the
    articles and demonstratives that may open every item. The quantity, key
    and number word lists only refuse (a heading that names a quantity or a
    key, an item that opens with a number word, a word that takes a number
    before the label). They are no proof that every quantity is caught: a
    schedule with an unlisted key as its heading (``Priority 1. ...``) reads
    as a list. A run with an item longer than ``INLINE_RUN_WINDOW``, up to
    ``LONG_RUN_WINDOW``, needs more: every later label follows the end of a
    sentence or an item separator, and no other ``N.`` token stands in that longer
    reach. Beside the colon and the heading, a sentence that announces rules can
    open it (``The rules below apply.``; ``Rules.`` alone doesn't).
``list-ordinal/headed-pair``
    A flattened list of two items. Two numbers in series prove nothing, so the
    words must (``Special Certification Provisions 1. Special Issuance The
    county ... 2. Eligibility Determination The worker ...``). Label 1 follows a
    heading whose last word names a body of rules (``Provisions``, a closed list),
    or a sentence that announces one (``The rules below apply.``). Label 2 follows
    the end of a sentence. Each item opens with a title, two title case words that
    name no quantity, count or key. Every other heading (``Vehicles Owned``), two
    items that both state money or a rate, two plain sentences and every refusal
    of ``list-ordinal/whole-run`` keep both demands.
``register-history/state-register-note``
    A state register history note, as one whole citation: volume, the
    jurisdiction's own register reporter (a closed list per State), page, and a
    parenthesized date (``13 DE Reg. 1086 (02/01/10)``), at a history position
    (it opens a line or follows the end of a sentence or of another note).
    Every number inside the note is discharged.
``register-history/annotation-block``
    The History block that ends the stored body of a New Jersey Administrative
    Code section: one ``History HISTORY:`` marker after the end of a sentence,
    then only annotation notes to the end of the unit. Every sentence of the
    block must parse as an adoption note (``Amended by R.1989 d.121, effective
    February 21, 1989.``), a register note (``See: 20 N.J.R. 2689(a), 21 New
    Jersey Register 511(b).``), a scope note or an editorial note; one sentence
    that does not parse voids the whole block. Adoption, register and scope
    notes are discharged whole. In an editorial note only the code designators
    are discharged (``N.J.A.C. 10:87-2.20``, ``(a)2``); a quantity that it
    quotes keeps its demand. Nothing before the marker is read.
``footnote/us-code``
    The marks of the editors' notes that the U.S. Code prints inline, as the
    stored text flattens them: the marker, the note's own number and one of four
    note openings (``the $4,150 2 2 So in original. amount``). Both numbers are
    the same, from 1 to 99, and the unit's notes count up by one: from 1 in a
    whole section, from any number in a unit below it, because the Code numbers
    its notes by section. One note out of turn voids the release for the unit.
``section-label/us-code``
    The numbers of a U.S. Code section list (``sections 642(b), 651, and 661,``):
    items joined by commas and closed by one ``and`` or ``or``. The cue is the
    plural ``sections``, or the list ends in ``of this title``, ``of this
    chapter`` or ``of this subchapter``. After a last item without parentheses
    only an end (punctuation, those words, or ``and``/``or`` and a new noun
    phrase) keeps the release; any other text can make the number a quantity
    (``sections 642(b) and 3 dependents``) and keeps every demand.
``section-label/own-document``
    A cross-reference to a section of the unit's own document: a cue
    (``Section``, ``Sections``, ``§``, ``§§``, or a recorded document cue such as
    ``DSSM``) and a label that matches the document's section-number grammar,
    with an optional list of further labels and a ``Chart N`` suffix. The
    grammar is derived from the citation path (``.../9000-food-stamp-program/
    9046``: four digits that start with ``9``) or recorded for the document
    (``SECTION_LABEL_DOCUMENTS``).
``running-header/document-page-line``
    The running header that a document prints on every page, when the unit is
    one page of that document and the header grammar is recorded for the
    document (``RUNNING_HEADER_DOCUMENTS``). The Virginia SNAP manual prints
    ``10/24 VOLUME V, PART II, PAGE 12``: the revision month and year, the
    volume, the part, an optional appendix and the page. The header must be a
    whole line at the top of the page (at most two lines of text before it),
    and the unit must hold exactly one such line. A header inside
    a sentence, a second header line and ``10/24`` in body text keep their
    demand. The same proof keeps the line out of the complete-source
    arithmetic reading (`source_completeness._proven_running_header_scope`),
    so its ``MM/YY`` is not read as a division.
``running-header/sibling-page-counter``
    A running header or footer of any document, proven against the other
    pages of the same document in the bound corpus release
    (`running_header_witness`): an item at the top or the bottom edge of the
    page whose text is the same on at least four other pages except one page
    counter that advances with the page and reads as a page counter (a page
    word before it, ``of N`` after it, or the document's own number as a
    designator prefix). Only the counter, the page total, the designator
    prefix and a document-path number after its path word are released;
    dates and other numbers of the item keep their demand. It covers the
    ``N of N`` counter of the last page. The recorded grammar above stays; when both prove a
    different line at the top edge, neither is proven.
``running-header/date-label-page-counter``
    The bare page counter between the two footer labels of a state plan page
    (``Effective Date: March 1, 2020 5 Approval Date: ...``). The whole line
    must be that footer as the stored CHIP plan pages print it, with the same
    proof against the other pages (`running_header_witness`). Only the
    counter is released. The dates and every other number of the line keep
    their demand, and the line keeps its arithmetic reading. Without a
    whole effective date, only the Oklahoma CHIP first-line form can qualify.
    The bare labels alone cannot distinguish a counter from part of a date.
``footnote/table-cell-marker`` and ``footnote/definition-label``
    One narrow layout, the one of the stored flattened tables: the rows of a
    table on one physical line, each a capitalized row key and its amounts, a
    bare one-digit cell between two two-decimal amounts with one space on each
    side (``B All 540.10 1 0.00 540.10``), and footnote paragraphs that open
    with ``N``, whitespace and a capital letter (``1 Not the base; ...``). The
    paragraph labels in text order must be exactly ``1..k``. All or nothing
    for the unit: every bare integer between two amounts within one line must
    be one of ``1..k`` and stand before the first footnote, and every footnote
    must have a marker; one other such integer (a household-size column,
    ``24.00 1 310.00 9 2,050.00``) voids the release. Each row with a marker
    needs an unmarked data row with the same number of amounts in its table
    block (markers are sparse, so a marker is an extra cell and not a column).
    A data row opens after a row key that starts with a capital letter, has no
    digit and is no total word (``Total``, ``Subtotal``, ``Sum``, ``Grand``,
    also with ``:``, ``.`` or ``,``); a row with a marker needs such a key too.
    Two rows share a block when the text between them stays on the line and
    holds at most ``TABLE_ROW_GAP_WORDS`` words, each starting with a capital
    letter or ``or``,
    and no sentence end; a run of bare integers with no amount is no row and
    bridges no gap. A blank cell shortens its row, so a table whose unmarked
    rows all have a blank cell keeps its demand. Refusals only: a marker n >= 2
    that times one amount of its row gives another amount of the row (within
    0.01 per unit, ``45.00 2 90.00``, ``90.00 2 10.00 45.00``), a marker 1
    between two equal amounts, a footnote that opens with a number word (``1
    One visit.``), two footnotes whose first words agree in number (``1
    Dependent ...``, ``2 Dependents ...``; also ``-ies``, ``-es``, ``-ves`` and
    irregular plurals), two footnotes that open with the same word that is no
    article, demonstrative or ``Not`` (``1 Bedroom unit ...``, ``2 Bedroom
    unit ...``) and a footnote whose first three words hold a count or unit
    word (``1 Person households ...``, ``1 Additional person adds ...``).
    Known limits: a summary row whose key is no total word (``Average``,
    ``Mean``) counts as a data row, and number words above nine (``Ten``) are
    not read as count words.
    Only the markers and the paragraph labels are discharged; other numbers of
    the footnote text keep their demand.
``list-ordinal/sentence-enumeration``
    A run of ``N)`` or ``(N)`` labels (never ``N.``), ``1..k`` with k >= 2,
    whose label 1 follows a lead-in colon or opens a line and whose every later
    label follows the full stop that ends the item before it (``Apply these
    steps: 1) The worker asks for a copy. 2) The office checks it.``). A full
    stop after digits ends a sentence only when the digits are a discharged
    section label (``... under Section 4085. 3) Close ...``). The run
    is read from every token of its form and proven as a whole: a member in no
    list position (``household size is 2. 3) Bob``), a gap, a repeat, a lower
    case item, a lead-in that names a quantity or items that count or key the
    labels (a count noun, unit word or number word as the first word of an
    item, ``1) Child ...``, ``1) One child ...``; two items whose first words
    agree in number, ``1) Adult ... 2) Adults``, also with ``-ies``, ``-es``,
    ``-ves`` and irregular plurals; one masked template) void it. A label that ``list-ordinal/consecutive-run`` discharges
    already is recorded under that rule only.
``caption/chart-table-label``
    A paragraph whose whole text is ``Chart``, ``Table`` or ``Exhibit`` (or the
    upper case word) and a number with an optional capital suffix, when one of
    the next two paragraphs holds a pipe-table row (two ``|`` or more on a
    line). A reference in a sentence (``shown in Chart 6.``), a caption with any
    other word and a caption with no table after it keep their demand.
``form-code/labelled-repeat``
    A form code that the same unit names with the word ``Form`` or ``Forms``
    directly before it (``Form G-845``), where the unit repeats the whole code
    without that word (``the G-845 supplement``). Prefix, dash, number and
    suffix are the same. Another prefix, a longer code, a code between a sign or
    before a unit of quantity and the number alone (``845 dollars``) keep their
    demand.
``form-code/split-token``
    A form code whose extraction left one space after its dash: ``Form`` or
    ``Forms``, an optional parenthesized acronym of two to five capitals, a
    prefix of one to three capitals, ``-``, exactly one space and one to six
    digits (``Form (ABC) Q- 512``), not followed by a decimal point, a comma
    group, ``%`` or a unit word. The unsplit code is read in
    ``source_completeness``.

The closed forms of citations, form codes and addresses, the paragraph lists
and the English article are in ``numeric_recall_closed_forms``. The numbers that
only point to something are in ``numeric_recall_reference_numbers``.

No rule is a list of words near which numbers are ignored: each matches the
whole label, and a number that the grammar does not cover keeps its demand.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from axiom_encode.harness.numeric_recall_california_letters import (
    CALIFORNIA_LETTER_RULES,
    california_letter_spans,
)
from axiom_encode.harness.numeric_recall_closed_forms import (
    CLOSED_FORM_RULES,
    RULE_ENGLISH_ARTICLE,
    RULE_PARAGRAPH_RUN,
    citation_and_address_spans,
    english_article_spans,
    paragraph_run_labels,
)
from axiom_encode.harness.numeric_recall_hawaii_rules import (
    HAWAII_RULES,
    hawaii_rule_spans,
)
from axiom_encode.harness.numeric_recall_maryland_regulations import (
    MARYLAND_RULES,
    maryland_regulation_spans,
)
from axiom_encode.harness.numeric_recall_old_amounts import (
    OLD_AMOUNT_RULES,
    old_amount_spans,
)
from axiom_encode.harness.numeric_recall_page_references import (
    PAGE_REFERENCE_RULES,
    page_reference_spans,
)
from axiom_encode.harness.numeric_recall_reference_numbers import (
    REFERENCE_NUMBER_RULES,
    reference_number_spans,
)
from axiom_encode.harness.numeric_recall_rhode_island_rules import (
    RHODE_ISLAND_RULES,
    rhode_island_rule_spans,
)
from axiom_encode.harness.running_header_witness import (
    EDGE_BOTTOM,
    EDGE_TOP,
    KIND_DATE_LABELS,
    running_header_items,
)

RULE_NO_AMOUNT = "reviewed-number/no-amount"
RULE_LIST_ORDINAL = "list-ordinal/consecutive-run"
RULE_INLINE_LIST_ORDINAL = "list-ordinal/inline-run"
RULE_WHOLE_LIST_ORDINAL = "list-ordinal/whole-run"
RULE_HEADED_PAIR = "list-ordinal/headed-pair"
RULE_REGISTER_HISTORY = "register-history/state-register-note"
RULE_HISTORY_BLOCK = "register-history/annotation-block"
RULE_US_NOTE = "footnote/us-code"
RULE_US_SECTION_LIST = "section-label/us-code"
RULE_SECTION_LABEL = "section-label/own-document"
RULE_RUNNING_HEADER = "running-header/document-page-line"
RULE_SIBLING_PAGE_HEADER = "running-header/sibling-page-counter"
RULE_DATE_LABEL_COUNTER = "running-header/date-label-page-counter"
#: Not a discharge: the record of a number read after a digit joiner
#: (`888-1`), which the tokenizer reads as `1`, never `-1`.
RULE_DIGIT_JOINER = "digit-joiner/not-a-sign"
#: A number in a module-named requirement reference ("the five-year residency
#: requirement"); the grammar and the module test are in
#: `numeric_recall_requirement_references`.
RULE_REQUIREMENT_REFERENCE = "requirement-reference/module-named-compound"
RULE_FIRST_BEHIND_HEADING = "list-ordinal/first-behind-lettered-heading"
RULE_BEHIND_A_SENTENCE = "list-ordinal/behind-a-sentence"
RULE_LETTERED_TABLE = "reference/lettered-table"
RULE_NAMED_DIVISION = "citation/federal-code-named-division"
RULE_REPEATED_HEAD_COUNTER = "running-header/repeated-head-page-counter"
RULE_FOOTNOTE_MARKER = "footnote/table-cell-marker"
RULE_FOOTNOTE_DEFINITION = "footnote/definition-label"
RULE_SENTENCE_ENUMERATION = "list-ordinal/sentence-enumeration"
RULE_CAPTION_LABEL = "caption/chart-table-label"
RULE_FORM_SPLIT_TOKEN = "form-code/split-token"
RULE_LABELLED_FORM_REPEAT = "form-code/labelled-repeat"

#: The registered rules and what each proves.
STRUCTURAL_LABEL_RULES: Mapping[str, str] = {
    RULE_NO_AMOUNT: "a number identified by an exact reviewed source entry",
    RULE_LIST_ORDINAL: "a label of a proven consecutive list run 1..k",
    RULE_INLINE_LIST_ORDINAL: (
        "a label of a proven list run that is flattened into running text"
    ),
    RULE_WHOLE_LIST_ORDINAL: (
        "a label of a whole flattened run 1..k, k >= 3, that a lead-in colon or a "
        "heading opens"
    ),
    RULE_HEADED_PAIR: "a label of a flattened list of two items that open with titles",
    RULE_REGISTER_HISTORY: "a whole state register history note citation",
    RULE_HISTORY_BLOCK: (
        "a note of a New Jersey History block whose every sentence parses"
    ),
    RULE_US_NOTE: "a numbered inline editorial note in the US Code",
    RULE_US_SECTION_LIST: "a member of a US Code section list",
    RULE_SECTION_LABEL: "a cued label of the unit's own document's sections",
    RULE_RUNNING_HEADER: (
        "the one whole line that prints the document's recorded page header"
    ),
    RULE_SIBLING_PAGE_HEADER: (
        "a page edge item that the document's other pages print with the page counter"
    ),
    RULE_DATE_LABEL_COUNTER: (
        "a page counter between the labels Effective Date and Approval Date that "
        "the document's other pages print"
    ),
    RULE_DIGIT_JOINER: "a number after a dash between digit groups, read unsigned",
    RULE_REQUIREMENT_REFERENCE: (
        "the number of a definite requirement phrase that the module names"
    ),
    RULE_FIRST_BEHIND_HEADING: (
        "the label 1 directly behind a lettered heading; the module does not use the 1"
    ),
    RULE_BEHIND_A_SENTENCE: (
        "a label behind the end of a sentence, above 1 only with the label before it; the "
        "module does not use the number"
    ),
    RULE_LETTERED_TABLE: (
        "the number of a table named by a letter; the module does not use the number"
    ),
    RULE_REPEATED_HEAD_COUNTER: (
        "the page counter behind a head that the nearest pages repeat; the module does "
        "not use the number"
    ),
    RULE_NAMED_DIVISION: (
        "the title of a federal code in front of a named chapter, part or section; the "
        "module does not use the number"
    ),
    RULE_FOOTNOTE_MARKER: (
        "a one-digit table cell between two amounts that a footnote 1..k defines"
    ),
    RULE_FOOTNOTE_DEFINITION: (
        "the label of a footnote paragraph 1..k whose every label marks a cell"
    ),
    RULE_SENTENCE_ENUMERATION: (
        "a label N) or (N) of a whole run 1..k after a lead-in, one per sentence"
    ),
    RULE_CAPTION_LABEL: "the number of a caption paragraph above a pipe table",
    RULE_FORM_SPLIT_TOKEN: "the number of a form code split after its dash",
    RULE_LABELLED_FORM_REPEAT: "the number of a code that the unit names as a form",
    **CLOSED_FORM_RULES,
    **REFERENCE_NUMBER_RULES,
    **PAGE_REFERENCE_RULES,
    **RHODE_ISLAND_RULES,
    **OLD_AMOUNT_RULES,
    **MARYLAND_RULES,
    **HAWAII_RULES,
    **CALIFORNIA_LETTER_RULES,
}


@dataclass(frozen=True)
class StructuralLabelDischarge:
    """One discharged region of the (stripped) authoritative source text."""

    rule: str
    #: Every occurrence that lies wholly inside this span is discharged.
    span: tuple[int, int]
    #: The whole grammar match that proves the label.
    matched: tuple[int, int]
    #: Only the occurrence whose span is this whole span is discharged; a
    #: number inside it keeps its demand (a derived reading, not a label).
    whole: bool = False

    def covers(self, span: tuple[int, int] | None) -> bool:
        if self.whole:
            return span == self.span
        return (
            span is not None
            and self.span[0] <= span[0]
            and span[1] <= self.span[1]
            and span[0] < span[1]
        )

    def record(self, source_text: str) -> dict[str, Any]:
        return {
            "rule": self.rule,
            "span": list(self.span),
            "matched": list(self.matched),
            "text": source_text[self.matched[0] : self.matched[1]],
        }


def discharge_covering(
    discharges: Sequence[StructuralLabelDischarge],
    span: tuple[int, int] | None,
) -> StructuralLabelDischarge | None:
    """The first discharge whose span holds the whole occurrence span."""

    if span is None:
        return None
    for discharge in discharges:
        if discharge.covers(span):
            return discharge
    return None


def _jurisdiction(corpus_citation_path: str) -> str:
    return corpus_citation_path.strip("/").split("/", 1)[0].lower()


def _is_us(corpus_citation_path: str) -> bool:
    return (
        re.fullmatch(r"us(?:-[a-z]{2})?", _jurisdiction(corpus_citation_path))
        is not None
    )


# -- R1: list ordinals ---------------------------------------------------------

# A label never continues a number, an amount, a citation or a word.
_LABEL_BEFORE = r"(?<![\w.,$¢£€%/\-–−(+=×*#§&'’])"
_LIST_FORMS: Mapping[str, re.Pattern[str]] = {
    "dot": re.compile(_LABEL_BEFORE + r"(?P<n>[1-9]\d?)\.(?=[ \t]+\S)"),
    "close": re.compile(_LABEL_BEFORE + r"(?P<n>[1-9]\d?)\)(?=[ \t]+\S)"),
    "paren": re.compile(r"(?<![\w.,$¢£€%/\-–−()\]])\((?P<n>[1-9]\d?)\)(?=[ \t]+\S)"),
}
# The item text: a letter, optionally after an opening quote or parenthesis.
_ITEM_LETTER = re.compile(r"[ \t]+[\"“‘'(]?(?P<first>[^\W\d_])")
# The position of a label inside its line, read from the text before it on
# that line. `line`: nothing (or only a list conjunction). `lead`: the colon of
# a lead-in clause. `semicolon`: an item separator `;`, optionally with a list
# conjunction (`; or 2)`). `sentence`: a full stop after a word. Anything else
# (a label directly after a word, `household size is 2. Bob`) stands in no list
# position: `other`.
_LABEL_POSITIONS = (
    ("line", re.compile(r"\A[ \t]*(?:(?:and|or)[ \t]+)?\Z", re.IGNORECASE)),
    ("lead", re.compile(r":[ \t]*\Z")),
    ("semicolon", re.compile(r";[ \t]*(?:(?:and|or)[ \t]+)?\Z", re.IGNORECASE)),
    ("sentence", re.compile(r"[^\W\d_)\]][.][ \t]+\Z|[)\]][.][ \t]+\Z")),
)
#: The longest distance between two labels of one run, in characters.
LIST_RUN_WINDOW = 600


@dataclass(frozen=True)
class _ListLabel:
    value: int
    digits: tuple[int, int]
    label: tuple[int, int]
    position: str
    capital: bool
    # The first word of the item, lower case, without a plural `s`.
    stem: str
    # A count or unit word after the label (`2. Adults`, `3. Calendar ...`).
    count_word: bool


def _label_position(text: str, start: int) -> str:
    line = text[text.rfind("\n", 0, start) + 1 : start]
    for name, pattern in _LABEL_POSITIONS:
        if pattern.search(line):
            return name
    return "other"


def _list_labels(text: str, form: re.Pattern[str]) -> list[_ListLabel]:
    # Refusal guards shared with the structural locator reader (rule 9 of
    # `_us_structural_locator_spans_more`): they only ever keep a demand.
    from axiom_encode.harness.source_completeness import (
        _MORE_VALUE_AFTER,
        _US_MANUAL_ABBREVIATION_BEFORE,
        _US_MANUAL_QUANTITY_WORD,
    )

    labels = []
    for match in form.finditer(text):
        item = _ITEM_LETTER.match(text, match.end())
        if item is None:
            # An item that starts with a number or an amount is a table row.
            continue
        before = text[max(0, match.start() - 12) : match.start()].rstrip(" \t")
        if _US_MANUAL_ABBREVIATION_BEFORE.search(before):
            continue  # `pp. 4.`, `e.g. 1.`: a number after an abbreviation
        position = _label_position(text, match.start())
        capital = item["first"].isupper()
        if position == "other":
            continue  # no list grammar admits this position
        word = re.match(r"[ \t]+[\"“‘'(]?([^\W\d_]+)", text[match.end() :])
        stem = word.group(1).lower() if word else ""
        labels.append(
            _ListLabel(
                int(match["n"]),
                match.span("n"),
                match.span(),
                position,
                capital,
                stem[:-1] if stem.endswith("s") else stem,
                bool(
                    _MORE_VALUE_AFTER.match(text, match.end())
                    or re.match(
                        r"[ \t]+" + _US_MANUAL_QUANTITY_WORD, text[match.end() :]
                    )
                ),
            )
        )
    return labels


def _run_is_proven(run: Sequence[_ListLabel]) -> bool:
    """One of three list grammars, each a whole run from 1 with no gap.

    - Line list: every label opens a line (k >= 2).
    - Enumeration: label 1 opens a line or follows a lead-in colon; every
      later label follows the `;` that ends the item before it, or opens a
      line (k >= 2).
    - Sentence list: label 1 opens a line; every later label opens a line or
      follows a full stop; every item starts with a capital (k >= 3).

    A list flattened into running text (`A. Assets 1. Cash 2. Bonds`) is not
    admitted: between two labels that directly follow words, nothing proves
    that the text is an item and not a sentence that ends in a quantity
    (`Ann lives alone 2. Bob ...`).
    """

    if len(run) < 2:
        return False
    first, rest = run[0], run[1:]
    positions = {label.position for label in rest}
    # A series of one count noun (`1. Adult`, `2. Adults`) counts, it does not
    # number items.
    count_series = bool(rest) and (
        len({label.stem for label in run}) == 1
        and all(label.count_word for label in rest)
    )
    if not count_series:
        if first.position == "line" and positions <= {"line"}:
            return True
        if first.position in {"line", "lead"} and positions <= {"line", "semicolon"}:
            return True
    # A sentence list also refuses any count or unit word after a label, as
    # the structural locator reader does (`5. Days later`).
    if (
        len(run) < 3
        or not all(label.capital for label in run)
        or any(label.count_word for label in run)
    ):
        return False
    return first.position == "line" and positions <= {"line", "sentence"}


def _proven_runs(labels: Sequence[_ListLabel]) -> Iterable[list[_ListLabel]]:
    """Walk labels in text order into runs `1, 2, ..., k`; yield proven runs.

    A label that does not continue the run ends it: a `1` starts a new run, a
    gap or a repeated or earlier number starts none (it is not a member of
    any run), and so does a next number beyond ``LIST_RUN_WINDOW``. Of each
    run, the longest proven prefix is yielded, so a later member that stands
    in no list position keeps its demand.
    """

    run: list[_ListLabel] = []

    def proven_prefix() -> list[_ListLabel]:
        for end in range(len(run), 0, -1):
            if _run_is_proven(run[:end]):
                return run[:end]
        return []

    for label in labels:
        if (
            run
            and label.value == run[-1].value + 1
            and label.label[0] - run[-1].label[0] <= LIST_RUN_WINDOW
        ):
            run.append(label)
            continue
        if prefix := proven_prefix():
            yield prefix
        run = [label] if label.value == 1 else []
    if prefix := proven_prefix():
        yield prefix


def list_ordinal_discharges(text: str) -> tuple[StructuralLabelDischarge, ...]:
    found = []
    for form in _LIST_FORMS.values():
        for run in _proven_runs(_list_labels(text, form)):
            found.extend(
                StructuralLabelDischarge(RULE_LIST_ORDINAL, label.digits, label.label)
                for label in run
            )
    return tuple(found)


# -- R1b: list runs flattened into running text ---------------------------------

# The position of an inline label, read from the text before it on its line.
# `lead`: the colon of a lead-in clause. `stamp`: the revision stamp that ends
# a section heading (`<PROGRAM> Manual <m>/<d>/<y>`), so the label opens the
# body of the section. `stop`: the end of a sentence (a full stop, then a
# blank; a number after `?` or `!` can be an answer); the stop of a one-letter
# initial (`Mr. G. 2.`) ends no sentence. `semicolon` and `line`: as in the
# line grammars. A number in none of these positions (directly after a word:
# `aged 2. The`, `alone 2. Bob`) is no label.
_INLINE_POSITIONS = (
    ("line", re.compile(r"\A[ \t]*(?:(?:and|or)[ \t]+)?\Z", re.IGNORECASE)),
    ("lead", re.compile(r":[ \t]*\Z")),
    ("semicolon", re.compile(r";[ \t]*(?:(?:and|or)[ \t]+)?\Z", re.IGNORECASE)),
    (
        "stamp",
        re.compile(
            r"(?<![A-Za-z])[A-Z]{2,6}[ \t]+(?:Manual|MANUAL)[ \t]+"
            r"(?:0?[1-9]|1[0-2])/(?:0?[1-9]|[12][0-9]|3[01])/"
            r"(?:(?:19|20)[0-9]{2}|[0-9]{2})[ \t]+\Z"
        ),
    ),
    (
        "stop",
        re.compile(r"(?:[^\W_]{2}|[)\]\"”’%][^\W_]?|[0-9])[.][)\]\"”’]?[ \t]+\Z"),
    ),
)
# Refusal only. A lead-in clause whose last words name a quantity (`Minimum
# household size: 1.`) states the value of that quantity, it opens no list.
_INLINE_LEAD_NAMES_QUANTITY = re.compile(
    r"(?i:(?<![A-Za-z])(?:sizes?|numbers?|counts?|totals?|rates?|ages?|values?|"
    r"factors?|quantit(?:y|ies)|levels?|terms?|periods?))(?![A-Za-z])"
)
_PAGE_UNIT = re.compile(r"page-[0-9]+\Z")
#: The longest distance between two labels of one inline run. An item of a
#: flattened list can be a whole paragraph.
INLINE_RUN_WINDOW = 1200


@dataclass(frozen=True)
class _InlineLabel:
    value: int
    digits: tuple[int, int]
    label: tuple[int, int]
    # One of `_INLINE_POSITIONS`.
    position: str
    # The item starts with a capital letter and not with a unit of quantity
    # (`30. Days`).
    item: bool
    # The first word of the item, lower case.
    word: str
    # The first sentence of the item, with every digit group masked.
    template: str


def _inline_position(line: str) -> str | None:
    return next(
        (name for name, pattern in _INLINE_POSITIONS if pattern.search(line)), None
    )


def _lead_names_quantity(line: str) -> bool:
    """The last words of a lead-in clause name a quantity (refusal only)."""

    from axiom_encode.harness.source_completeness import _US_LOCATOR_QUANTITY_WORD

    final_words = " ".join(
        re.split(r"[.!?;][ \t]+", line.rstrip(" \t:"))[-1].split()[-4:]
    )
    return bool(
        _US_LOCATOR_QUANTITY_WORD.search(final_words)
        or _INLINE_LEAD_NAMES_QUANTITY.search(final_words)
    )


def _inline_label(text: str, match: re.Match[str], position: str) -> _InlineLabel:
    from axiom_encode.harness.source_completeness import _US_MANUAL_QUANTITY_WORD

    item = _ITEM_LETTER.match(text, match.end())
    word = re.match(r"[ \t]+[\"“‘'(]?([^\W\d_]+)", text[match.end() :])
    sentence = re.match(r"[^\n]*?[.!?;:](?=[ \t\n]|\Z)|[^\n]*", text[match.end() :])
    return _InlineLabel(
        int(match["n"]),
        match.span("n"),
        match.span(),
        position,
        item is not None
        and item["first"].isupper()
        and re.match(r"[ \t]+" + _US_MANUAL_QUANTITY_WORD, text[match.end() :]) is None,
        word.group(1).lower() if word else "",
        re.sub(r"\d+(?:[.,]\d+)*", "0", " ".join(sentence.group(0).split())),
    )


def _inline_labels(text: str) -> list[_InlineLabel]:
    from axiom_encode.harness.source_completeness import (
        _US_MANUAL_ABBREVIATION_BEFORE,
    )

    found = []
    for match in _LIST_FORMS["dot"].finditer(text):
        if _ITEM_LETTER.match(text, match.end()) is None:
            continue  # an item that starts with a number or an amount
        line = text[text.rfind("\n", 0, match.start()) + 1 : match.start()]
        last = line[-12:].rstrip(" \t")
        if _US_MANUAL_ABBREVIATION_BEFORE.search(last) or (
            _SHORT_MONTH_BEFORE.search(last)
        ):
            continue  # `pp. 4.`, `on Feb. 3.`: a number after an abbreviation
        position = _inline_position(line)
        if position is None or (position == "lead" and _lead_names_quantity(line)):
            continue
        found.append(_inline_label(text, match, position))
    return found


def _plural_of(word: str) -> set[str]:
    forms = {word + "s", word + "es"}
    if word.endswith("y"):
        forms.add(word[:-1] + "ies")
    return forms


def _inline_run_counts_its_items(run: Sequence[_InlineLabel]) -> bool:
    """The numbers of the run are quantities of its items, not ordinals.

    Two structural tests, with no list of nouns:

    - Number agreement: the first word of the item is in the singular at 1
      and the same word in the plural at every higher number (`1. Violation
      ... 2. Violations ... 3. Violations`). The number then counts that
      word. A run that starts above 1 with the same plural word at every
      member is read the same way.
    - One template: the first sentences of all items are the same text when
      every digit group is masked (`1. Bedroom units are capped at $500. 2.
      Bedroom units are capped at $700.`). The number is then the key of a
      schedule, and the items differ only in their values.
    """

    if len(run) < 2:
        return False
    if len({label.template for label in run}) == 1:
        return True
    words = [label.word for label in run]
    if not all(words):
        return False
    if run[0].value == 1:
        return len(set(words[1:])) == 1 and words[1] in _plural_of(words[0])
    return len(set(words)) == 1 and words[0].endswith("s")


def _inline_run_is_proven(
    run: Sequence[_InlineLabel], *, first_token: bool, page_unit: bool
) -> bool:
    """The opening proof and the size of a run of labels in list positions.

    - Lead-in run: label 1 directly follows the colon of a lead-in clause. Two
      members prove it.
    - Section body run: label 1 directly follows the revision stamp of a
      section heading. Three members prove it.
    - Sentence run: label 1 follows the end of a sentence. Three members
      prove it.
    - Continued run: the unit is a page, the run starts above 1 and its first
      label is the first `N.` token of the page, in a list position or not
      (the list opened on the page before). Three members prove it.

    Every later member follows the end of a sentence or an item separator, or
    opens a line. A run whose numbers count or key its items is no list (see
    `_inline_run_counts_its_items`).
    """

    if not run or any(label.position in {"lead", "stamp"} for label in run[1:]):
        return False
    first = run[0]
    if _inline_run_counts_its_items(run):
        return False
    if first.value != 1:
        return page_unit and first_token and len(run) >= 3
    if first.position == "lead":
        return len(run) >= 2
    return first.position in {"stamp", "stop"} and len(run) >= 3


def inline_list_ordinal_discharges(
    text: str, *, corpus_citation_path: str
) -> tuple[StructuralLabelDischarge, ...]:
    labels = _inline_labels(text)
    # The first `N.` token of the unit at all, whether or not it is a label in
    # a list position (`Households of size 1. Receive ...`).
    first_token = _LIST_FORMS["dot"].search(text)
    page_unit = (
        _PAGE_UNIT.fullmatch(corpus_citation_path.strip("/").rsplit("/", 1)[-1])
        is not None
    )
    found: list[StructuralLabelDischarge] = []
    index = 0
    while index < len(labels):
        # The maximal strict run from this label: n, n + 1, ... in the window.
        end = index + 1
        while (
            end < len(labels)
            and labels[end].value == labels[end - 1].value + 1
            and labels[end].label[0] - labels[end - 1].label[0] <= INLINE_RUN_WINDOW
        ):
            end += 1
        run = labels[index:end]
        # A gap (`1. 2. 4.`) is no run: the label that follows skips a number.
        gap = (
            end < len(labels)
            and labels[end].value > run[-1].value + 1
            and labels[end].label[0] - run[-1].label[0] <= INLINE_RUN_WINDOW
        )
        if not gap:
            items = 0
            while items < len(run) and run[items].item:
                items += 1
            for size in range(items, 0, -1):
                if _inline_run_is_proven(
                    run[:size],
                    first_token=first_token is not None
                    and first_token.span() == run[0].label,
                    page_unit=page_unit,
                ):
                    found.extend(
                        StructuralLabelDischarge(
                            RULE_INLINE_LIST_ORDINAL, label.digits, label.label
                        )
                        for label in run[:size]
                    )
                    break
        index = end
    return tuple(found)


# -- R3: state register history notes ------------------------------------------

#: Register reporters by jurisdiction: the citation token of each State's own
#: register of regulations. A closed list; a State that is not listed has no
#: register note grammar.
STATE_REGISTER_REPORTERS: Mapping[str, tuple[str, ...]] = {
    "us-de": (r"DE[ \t]+Reg\.",),
    "us-pa": (r"Pa\.[ \t]?B\.",),
    "us-nj": (r"N\.J\.R\.",),
    "us-il": (r"Ill\.[ \t]+Reg\.",),
    "us-md": (r"Md\.[ \t]+R\.",),
    "us-va": (r"Va\.[ \t]?R\.",),
}
_MONTH = (
    r"(?:Jan(?:uary|\.)?|Feb(?:ruary|\.)?|Mar(?:ch|\.)?|Apr(?:il|\.)?|May|"
    r"June?|July?|Aug(?:ust|\.)?|Sept?(?:ember|\.)?|Oct(?:ober|\.)?|"
    r"Nov(?:ember|\.)?|Dec(?:ember|\.)?)"
)
_REGISTER_DATE = (
    r"(?:(?:0?[1-9]|1[0-2])/(?:0?[1-9]|[12]\d|3[01])/(?:(?:19|20)\d{2}|\d{2})"
    rf"|{_MONTH}[ \t]+(?:0?[1-9]|[12]\d|3[01]),[ \t]+(?:19|20)\d{{2}})"
)


def _register_note_pattern(reporters: Sequence[str]) -> re.Pattern[str]:
    # A history position: the note opens a line (or the text), or follows the
    # end of a sentence or of another note (`.`, `!`, `?`, `)` or `]`, then a
    # space). `Households of 5 DE Reg. ...` is no history note.
    opening = r"(?:^[ \t]*|(?<=[.!?)\]][ \t]))"
    return re.compile(
        opening + r"(?P<vol>[1-9]\d{0,2})[ \t]+"
        rf"(?:{'|'.join(reporters)})[ \t]+(?P<page>[1-9]\d{{0,4}})[ \t]*"
        rf"\((?P<date>{_REGISTER_DATE})\)",
        re.MULTILINE,
    )


_REGISTER_NOTES = {
    jurisdiction: _register_note_pattern(reporters)
    for jurisdiction, reporters in STATE_REGISTER_REPORTERS.items()
}


def register_history_discharges(
    text: str, *, corpus_citation_path: str
) -> tuple[StructuralLabelDischarge, ...]:
    pattern = _REGISTER_NOTES.get(_jurisdiction(corpus_citation_path))
    if pattern is None:
        return ()
    return tuple(
        StructuralLabelDischarge(RULE_REGISTER_HISTORY, match.span(), match.span())
        for match in pattern.finditer(text)
    )


# -- R3b: the History block of a New Jersey rule --------------------------------
#
# The stored body of a New Jersey Administrative Code section ends with the
# code's own annotation block: one `History HISTORY:` marker after the rule
# text, then the adoption notes of the section to the end of the unit. The
# block states no rule. Its numbers are rule-making document numbers, register
# volumes and pages, and adoption dates.
#
# A release needs the whole block: exactly one marker, placed after the end of a
# sentence, and every sentence from the marker to the end of the unit must parse
# as one of the note forms below. One sentence that does not parse voids the
# block, and nothing in it is released. Text before the marker is never read by
# this rule. Inside an editorial note only the code designators are released; a
# quantity that such a note quotes (`substituted "30 days" for "10 days"`) keeps
# its demand.

_NJ_HISTORY_MARKER = re.compile(r"(?:\A|(?<=[.)\]][ \t\r\n]))History[ \t\r\n]+HISTORY:")
_NJ_LONG_MONTH = (
    r"(?:January|February|March|April|May|June|July|August|September|October|"
    r"November|December)"
)
_NJ_DATE = rf"{_NJ_LONG_MONTH}[ \t]+(?:[1-9]|[12]\d|3[01]),[ \t]+(?:19|20)\d{{2}}"
# A rule-making document number: `R.1989 d.121`.
_NJ_ADOPTION = r"R\.(?:19|20)\d{2}[ \t]+d\.[ \t]?\d{1,4}"
_NJ_CODE = r"\d{1,2}:\d{1,3}[A-Z]?(?:-\d{1,3}(?:\.\d{1,3})?)?(?:\([a-z0-9]{1,3}\))*"
_NJ_CODE_CITE = rf"N\.J\.A\.C\.[ \t]+{_NJ_CODE}"
# A section of the code named in full without the code's name: `10:87-11.27`.
# The title and the chapter have two digits or more (`10:87-`), so a ratio or a
# time range (`1:20-25`) is no section code.
_NJ_SECTION_CODE = (
    r"(?<![\w:.\-])\d{2}:\d{2,3}[A-Z]?-\d{1,3}[A-Z]?(?:\.\d{1,3})?"
    r"(?:\([a-z0-9]{1,3}\))*(?![\w:]|[.\-]\d)"
)
_NJ_SHORT_CODE = r"\d{1,2}\.\d{1,3}(?:\([a-z0-9]{1,3}\))*"
_NJ_ACTION = (
    r"(?:Amended|Repealed|Adopted|Readopted|New[ \t]+Rule|"
    r"Repeal[ \t]+and[ \t]+New[ \t]+Rule|"
    r"As[ \t]+amended(?:[ \t]+on[ \t]+an[ \t]+emergency[ \t]+basis)?|"
    r"The[ \t]+amendments[ \t]+were[ \t]+readopted|"
    r"Originally[ \t]+adopted[ \t]+as[ \t]+an[ \t]+Emergency[ \t]+Rule|"
    rf"Recodified[ \t]+from[ \t]+(?:{_NJ_CODE_CITE}|{_NJ_SHORT_CODE})"
    r"(?:[ \t]+and[ \t]+amended)?)"
)
# `Amended by R.1989 d.121, effective February 21, 1989.`
_NJ_ADOPTION_NOTE = re.compile(
    rf"(?:{_NJ_ACTION},?[ \t]+(?:by[ \t]+)?)?{_NJ_ADOPTION},[ \t]+"
    rf"(?:effective|eff\.)[ \t]+{_NJ_DATE}"
    rf"(?:[ \t]+\(operative[ \t]+{_NJ_DATE}\)|,[ \t]+operative[ \t]+{_NJ_DATE})?"
    rf"(?:,[ \t]+expired[ \t]+{_NJ_DATE})?\."
)
# `See: 20 N.J.R. 2689(a), 21 New Jersey Register 511(b).`
_NJ_REGISTER_CITE = (
    r"[1-9]\d{0,2}[ \t]+(?:N\.J\.R\.|New[ \t]+Jersey[ \t]+Register)[ \t]+"
    r"[1-9]\d{0,4}\([a-z]\)"
)
_NJ_SEE_NOTE = re.compile(
    rf"See:[ \t]+{_NJ_REGISTER_CITE}(?:,?[ \t]+{_NJ_REGISTER_CITE})*\."
)
# `The following annotations apply to N.J.A.C. 10:87-3.18 prior to its repeal by
# R.2012 d.031:`
_NJ_SCOPE_NOTE = re.compile(
    rf"The[ \t]+following[ \t]+annotations[ \t]+apply[ \t]+to[ \t]+{_NJ_CODE_CITE}"
    r"[ \t]+(?:prior[ \t]+to[ \t]+its[ \t]+repeal|"
    rf"subsequent[ \t]+to[ \t]+its[ \t]+recodification[ \t]+from[ \t]+{_NJ_CODE_CITE})"
    rf"[ \t]+by[ \t]+{_NJ_ADOPTION}:"
)
# An editorial note states what an adoption changed in the text. It opens with
# the verb of the change, after an optional paragraph designator, or names the
# former section.
_NJ_PARAGRAPH = r"\([a-z]\)(?:[1-9]\d?)?"
_NJ_EDITORIAL_NOTE = re.compile(
    rf"(?:In[ \t]+(?:former[ \t]+)?{_NJ_PARAGRAPH}(?:[ \t]+and[ \t]+{_NJ_PARAGRAPH})*"
    r"[,:]?[ \t]+)?"
    r"(?i:Amended|Added|Deleted|Inserted|Substituted|Rewrote|Recodified|Revised|"
    r"Updated|Codified)\b"
    rf"|Former[ \t]+(?:{_NJ_CODE_CITE}|{_NJ_CODE})"
    r"|Section[ \t]+was\b|This[ \t]+section[ \t]+was[ \t]+originally\b"
    r"|Substantially[ \t]+amended\.|Administrative[ \t]+change\."
    # The authority of an adoption: `The amendments are pursuant to the ... Act
    # of 1982 (P.L. 97-253).`
    r"|The[ \t]+[Aa]mendments?[ \t]+(?:is|are|was|were)[ \t]+pursuant[ \t]+to\b"
)
_NJ_SENTENCE_END = re.compile(r"\.[\"”)]?(?=[ \t\r\n]+[A-Z(\"“]|[ \t\r\n]*\Z)")
# The code designators of an editorial note. A designator with no `N.J.A.C.`
# before it must end its clause: `.`, `,`, `;` or `)` follows it directly. A
# number that a word follows (`originally 12.5 percent`, `(b)5 dollars`,
# `recodified to 1.5 times`) is a quantity and keeps its demand.
_NJ_CLAUSE_END = r"(?=[.,;)])"
_NJ_DESIGNATOR = re.compile(
    rf"{_NJ_CODE_CITE}|{_NJ_SECTION_CODE}{_NJ_CLAUSE_END}"
    rf"|(?<=Former[ \t]){_NJ_CODE}{_NJ_CLAUSE_END}"
    rf"|(?:(?<=[Rr]ecodified[ \t]from[ \t])|(?<=[Rr]ecodified[ \t]to[ \t])"
    rf"|(?<=was[ \t]originally[ \t])){_NJ_SHORT_CODE}{_NJ_CLAUSE_END}"
    rf"|\([a-z]\)[1-9]\d?(?!\d){_NJ_CLAUSE_END}"
    # A public law number, and the year of the act that it follows.
    r"|P\.L\.[ \t]+\d{2,3}-\d{1,3}(?!\d)"
    r"|(?<=[ \t]of[ \t])(?:19|20)\d{2}(?=[ \t]+\(P\.L\.[ \t]+\d)"
)


_NJ_SECTION_NAME = re.compile(rf"{_NJ_CODE_CITE}|{_NJ_SECTION_CODE}")


def history_block_discharges(
    text: str, *, corpus_citation_path: str
) -> tuple[StructuralLabelDischarge, ...]:
    """The notes of a fully parsed New Jersey History block."""

    if not corpus_citation_path.strip("/").lower().startswith("us-nj/regulation/"):
        return ()
    markers = list(_NJ_HISTORY_MARKER.finditer(text))
    if len(markers) == 1 and text.count("HISTORY:") == 1:
        position = markers[0].end()
    elif "HISTORY:" not in text and (
        _NJ_ADOPTION_NOTE.match(text) or _NJ_SEE_NOTE.match(text)
    ):
        # The body of a section with no current text is its History block alone.
        position = 0
    else:
        return ()
    found: list[StructuralLabelDischarge] = []
    register_notes = 0
    while True:
        while position < len(text) and text[position] in " \t\r\n":
            position += 1
        if position >= len(text):
            break
        note = (
            _NJ_ADOPTION_NOTE.match(text, position)
            or _NJ_SEE_NOTE.match(text, position)
            or _NJ_SCOPE_NOTE.match(text, position)
        )
        if note is not None:
            register_notes += 1
            found.append(
                StructuralLabelDischarge(RULE_HISTORY_BLOCK, note.span(), note.span())
            )
            position = note.end()
            continue
        end = _NJ_SENTENCE_END.search(text, position)
        if end is None:
            return ()
        if _NJ_EDITORIAL_NOTE.match(text, position) is None and re.search(
            r"\d", _NJ_SECTION_NAME.sub("", text[position : end.end()])
        ):
            # A sentence that is no note form may name sections of the code, and
            # nothing else in digits.
            return ()
        sentence = (position, end.end())
        found.extend(
            StructuralLabelDischarge(RULE_HISTORY_BLOCK, designator.span(), sentence)
            for designator in _NJ_DESIGNATOR.finditer(text, position, end.end())
        )
        position = end.end()
    if not register_notes:
        return ()
    return tuple(found)


# -- US Code: editors' notes and section lists ----------------------------------

_US_NOTE = re.compile(
    r"(?<!\S)([0-9]{1,6})\s{1,8}([0-9]{1,6})\s{1,8}"
    r"(?:So in original|See (?:References in Text|Codification) note below"
    r"|Another subpar)\.(?!\w)"
)


def _us_code_notes(
    text: str, *, corpus_citation_path: str
) -> Iterable[StructuralLabelDischarge]:
    notes = list(_US_NOTE.finditer(text))
    # The Code numbers its notes by section, so a unit below the section
    # (``us/statute/42/1472/h``) may open at any number.
    below_section = corpus_citation_path.strip("/").count("/") > 3
    first = int(notes[0][1]) if notes and below_section else 1
    if any(
        not 1 <= number <= 99 or not note[1] == note[2] == str(number)
        for number, note in enumerate(notes, first)
    ):
        return
    for note in notes:
        for mark in (1, 2):
            yield StructuralLabelDischarge(RULE_US_NOTE, note.span(mark), note.span())


_US_SECTION_ITEM = re.compile(
    r"[0-9]{1,5}+(?:\((?:[0-9]{1,3}|[a-z]{1,2}|[ivx]{3,5})\)){0,6}+(?![.,]\d)", re.I
)
# One list, which its own "and" or "or" before the last item closes. The bound
# keeps the records of a page of comma-separated numbers small.
_US_SECTION_LIST = re.compile(
    rf"\bsection(?P<plural>s)?\s{{1,16}}"
    rf"(?:{_US_SECTION_ITEM.pattern}\s{{0,8}},\s{{1,8}}){{0,62}}"
    rf"{_US_SECTION_ITEM.pattern}(?:\s{{0,8}},)?\s{{1,8}}(?:and|or)\s{{1,8}}"
    rf"{_US_SECTION_ITEM.pattern}",
    re.I,
)
# What may follow the last item. After an item without parentheses, anything
# else can be a unit, a count noun or a comparison that makes it a quantity.
_US_SECTION_TAIL = re.compile(
    r"\s{1,8}(?P<own>of\s{1,8}this\s{1,8}(?:title|chapter|subchapter)\b)"
    r"|(?<=\))"
    r"|\s{0,8}(?:\Z|[.;)]|,(?!\s{0,8}(?:\d|(?:and|or|but|not)\b)))"
    r"|(?:\s{0,8},)?\s{1,8}(?:and|or)\s{1,8}"
    r"(?:the|this|any|such|section|subsection|paragraph)\b"
    # "or any greater number of", "or such other number of", "and the 3
    # succeeding years"
    r"(?!(?:\s{1,8}\w{1,20})?\s{1,8}(?:greater|higher|larger|longer|lesser|lower"
    r"|shorter|smaller|fewer|number|more|less|additional|further|later|earlier"
    r"|succeeding|preceding|maximum|minimum|excess)\b)",
    re.I,
)


def _us_section_lists(text: str) -> Iterable[StructuralLabelDischarge]:
    for found in _US_SECTION_LIST.finditer(text):
        tail = _US_SECTION_TAIL.match(text, found.end())
        if tail and (found["plural"] or tail["own"]):
            for item in _US_SECTION_ITEM.finditer(text, *found.span()):
                yield StructuralLabelDischarge(
                    RULE_US_SECTION_LIST, item.span(), found.span()
                )


def us_code_discharges(
    text: str, *, corpus_citation_path: str
) -> tuple[StructuralLabelDischarge, ...]:
    """Proven editors' note marks and section list members of a US Code unit."""

    if not corpus_citation_path.startswith("us/statute/"):
        return ()
    return (
        *_us_code_notes(text, corpus_citation_path=corpus_citation_path),
        *_us_section_lists(text),
    )


# -- R4: labels of the unit's own document's sections --------------------------


@dataclass(frozen=True)
class SectionLabelGrammar:
    """The section-number grammar of one document."""

    label: str
    cues: tuple[str, ...] = ()


_GENERAL_SECTION_CUES = (r"(?i:sections?)", r"§§?")
#: Documents whose citation path does not carry the section number. Each entry
#: is the document's citation prefix and its recorded section-number grammar.
#: The Maine SNAP rules number sections `<three equal digits>-<n>` (`444-3`),
#: as the chapter's own tables of contents list them, and cite them with
#: `Section` or `FS`.
SECTION_LABEL_DOCUMENTS: Mapping[str, SectionLabelGrammar] = {
    "us-me/regulation/dhhs/ofi/chapter-301/": SectionLabelGrammar(
        label=r"(?:111|222|333|444|555|666|777|888|999)-[1-9]\d?",
        cues=(r"FS",),
    ),
}
#: Cues that one State's documents use for their own sections.
_STATE_SECTION_CUES: Mapping[str, tuple[str, ...]] = {
    "us-de": (r"DSSM",),
}
# A unit label in the path (`9046`, `9085.2`) under a document numbered with the
# same number of digits (`9000-food-stamp-program`).
_PATH_SECTION = re.compile(r"(?P<integer>\d{3,5})(?:\.\d{1,3}){0,2}")
_PATH_DOCUMENT = re.compile(r"(?P<number>\d{3,5})(?:-[a-z0-9]+)+")


def section_label_grammar(corpus_citation_path: str) -> SectionLabelGrammar | None:
    """The unit's own document's section-number grammar, or None if unproven."""

    path = corpus_citation_path.strip("/")
    if not _is_us(path):
        return None
    for prefix, grammar in SECTION_LABEL_DOCUMENTS.items():
        if path.startswith(prefix):
            return SectionLabelGrammar(
                grammar.label, _GENERAL_SECTION_CUES + grammar.cues
            )
    segments = path.split("/")
    if len(segments) < 3:
        return None
    unit = _PATH_SECTION.fullmatch(segments[-1])
    document = _PATH_DOCUMENT.fullmatch(segments[-2])
    if unit is None or document is None:
        return None
    number = document["number"]
    width = len(number)
    if len(unit["integer"]) != width:
        return None
    lead = number.rstrip("0")
    if not lead or len(lead) >= width or not unit["integer"].startswith(lead):
        return None
    label = rf"{re.escape(lead)}\d{{{width - len(lead)}}}(?:\.\d{{1,3}}){{0,2}}"
    cues = _GENERAL_SECTION_CUES + _STATE_SECTION_CUES.get(_jurisdiction(path), ())
    return SectionLabelGrammar(label, cues)


def _section_reference_pattern(grammar: SectionLabelGrammar) -> re.Pattern[str]:
    label = rf"(?<![\w.,$/\-–]){grammar.label}(?:\([A-Za-z0-9]{{1,3}}\))*(?![\w$%]|[.,\-–/]\d)"
    joiner = r"(?:[ \t]*,[ \t]*(?:(?:and|or)[ \t]+)?|[ \t]+(?:and|or|through)[ \t]+)"
    chart = (
        r"(?:[ \t]+(?:Charts?|pages?)[ \t]+[1-9]\d?(?:(?:[ \t]*,[ \t]*|[ \t]+(?:and|or)[ \t]+)[1-9]\d?)*"
        r"(?![\w$%]|[.,\-–/]\d|[ \t]*(?:%|percent\b|per[ \t]cent\b)))?"
    )
    # Refusal only: a label list followed by a unit of quantity is not proven.
    no_unit = r"(?![ \t]*(?:%|¢|percent\b|per[ \t]cent\b|dollars?\b|cents?\b))"
    return re.compile(
        rf"(?<![\w])(?P<cue>{'|'.join(grammar.cues)})[ \t]+"
        rf"(?P<labels>{label}(?:{joiner}{label})*{chart}){no_unit}"
    )


def section_label_discharges(
    text: str, *, corpus_citation_path: str
) -> tuple[StructuralLabelDischarge, ...]:
    grammar = section_label_grammar(corpus_citation_path)
    if grammar is None:
        return ()
    return tuple(
        StructuralLabelDischarge(RULE_SECTION_LABEL, match.span("labels"), match.span())
        for match in _section_reference_pattern(grammar).finditer(text)
    )


# -- R5: the running header of a document's pages --------------------------------
#
# A unit that is one PDF page holds the line that the document prints at the top
# of every page. Its numbers place the page in the document; they state no rule.
# The grammar of the line is recorded per document, and the line is proven only
# as a whole line of a page unit of that document, once per page.

_ROMAN_UPPER = r"(?=[IVXL])X{0,3}(?:IX|IV|V?I{0,3})"
_ROMAN_LOWER = r"(?=[ivxl])x{0,3}(?:ix|iv|v?i{0,3})"
#: Documents with a recorded running header: the document's citation prefix and
#: the grammar of the whole header line.
#: The Virginia SNAP manual: `MM/YY VOLUME <roman>[, PART <roman>][, APPENDIX
#: <roman>], PAGE <number or lower roman>`.
RUNNING_HEADER_DOCUMENTS: Mapping[str, str] = {
    "us-va/manual/dss/snap/full-manual/": (
        r"(?:0?[1-9]|1[0-2])/\d{2}[ \t]+VOLUME[ \t]+"
        + _ROMAN_UPPER
        + r"(?:,[ \t]+PART[ \t]+"
        + _ROMAN_UPPER
        + r")?(?:,[ \t]+APPENDIX[ \t]+"
        + _ROMAN_UPPER
        + r")?[ \t]*,?[ \t]+PAGE[ \t]+(?:[1-9]\d{0,2}[a-z]?|"
        + _ROMAN_LOWER
        + r")"
    ),
}
#: A running header stands at the top of its page: at most this many lines with
#: text come before it.
RUNNING_HEADER_LINES_BEFORE = 2
_RUNNING_HEADERS = {
    prefix: re.compile(rf"^[ \t]*(?P<header>{grammar})[ \t]*$", re.MULTILINE)
    for prefix, grammar in RUNNING_HEADER_DOCUMENTS.items()
}


def _recorded_header_discharge(
    text: str, *, corpus_citation_path: str
) -> tuple[StructuralLabelDischarge, ...]:
    """The one whole header line of a page unit of a recorded document."""

    path = corpus_citation_path.strip("/").lower()
    for prefix, pattern in _RUNNING_HEADERS.items():
        if not path.startswith(prefix):
            continue
        if _PAGE_UNIT.fullmatch(path[len(prefix) :]) is None:
            return ()
        headers = list(pattern.finditer(text))
        if len(headers) != 1:
            return ()
        span = headers[0].span("header")
        lines_before = [line for line in text[: span[0]].splitlines() if line.strip()]
        if len(lines_before) > RUNNING_HEADER_LINES_BEFORE:
            return ()
        return (StructuralLabelDischarge(RULE_RUNNING_HEADER, span, span),)
    return ()


def running_header_discharges(
    text: str, *, corpus_citation_path: str
) -> tuple[StructuralLabelDischarge, ...]:
    """The proven running header and footer items of a page unit.

    The recorded grammar (`RUNNING_HEADER_DOCUMENTS`) proves a top line and
    discharges the whole line. The sibling-page witness
    (`running_header_witness`) proves at most one item per page edge and
    discharges only its page counter, the page total, the designator prefix
    and a document-path number after its path word; `matched` is the whole
    item. In a line with the labels `Effective Date:` and `Approval Date:` it
    discharges only the counter between them (`RULE_DATE_LABEL_COUNTER`). A top line that the
    grammar proves and a different top item that the witness proves
    contradict each other: neither is proven. Units outside the US have none,
    as for every structural label rule.
    """

    if not _is_us(corpus_citation_path):
        return ()
    recorded = _recorded_header_discharge(
        text, corpus_citation_path=corpus_citation_path
    )
    by_edge: dict[str, tuple[StructuralLabelDischarge, ...]] = {}
    for item in running_header_items(text, corpus_citation_path=corpus_citation_path):
        if recorded and item.edge == EDGE_TOP and item.kind == KIND_DATE_LABELS:
            continue  # the recorded page line keeps its proof
        by_edge[item.edge] = tuple(
            StructuralLabelDischarge(
                RULE_DATE_LABEL_COUNTER
                if item.kind == KIND_DATE_LABELS
                else RULE_SIBLING_PAGE_HEADER,
                run,
                item.span,
            )
            for run in item.released
        )
    if recorded:
        top = by_edge.pop(EDGE_TOP, None)
        if top is None or all(found.matched == recorded[0].span for found in top):
            by_edge[EDGE_TOP] = recorded
    return tuple(
        sorted(
            (
                discharge
                for edge in (EDGE_TOP, EDGE_BOTTOM)
                for discharge in by_edge.get(edge, ())
            ),
            key=lambda item: item.span,
        )
    )


# -- R6: footnote markers of a flattened table -------------------------------------
#
# A table flattened into running text keeps the footnote reference of a cell as
# a bare one-digit token between two amounts (`540.10 1 0.00 540.10`), and the
# footnotes follow as paragraphs (`1 Not the base; ...`). Only the position
# proves a marker: a bare integer in a table of amounts can be a household size
# or another key column (`24.00 1 310.00 9 2,050.00 2 520.00`). The rule reads
# one narrow layout, the one of the stored flattened tables: the rows of one
# table stand on one physical line, each row is a capitalized row key and its
# amounts (`B All 540.10 1 0.00 540.10 C Blind 45.00 ...`), and the footnotes
# follow as paragraphs. The release is all or nothing for the unit: the
# footnote paragraphs are exactly 1..k, every bare integer between two amounts
# is one of 1..k, stands before the first footnote with one space on each side,
# every footnote is referenced, and each marked row has an unmarked data row of
# the same width in its own table block. A marker that reads as a count (it
# times one amount of its row is another), or footnotes that open with a count
# or number word, agree in number, or share a first word other than an article,
# a demonstrative or "not", void it. A marked row needs a capitalized row key.

# A two-decimal amount, with an optional dollar sign and thousands commas.
_FOOTNOTE_AMOUNT = re.compile(r"\$?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)\.[0-9]{2}")
# A paragraph (after a blank line, or the text start) that opens with a number,
# whitespace and a capital letter: a footnote, if the numbers prove it.
_FOOTNOTE_PARAGRAPH = re.compile(
    r"(?:\A|\n[ \t]*\n\s*?)(?<![^\n])[ \t]*(?P<n>[0-9]+)[ \t]+[A-Z][^\n]*"
)


@dataclass(frozen=True)
class _TableToken:
    text: str
    span: tuple[int, int]


@dataclass(frozen=True)
class _TableRow:
    """A run of amounts and bare integers on one line, with one amount or more."""

    span: tuple[int, int]
    cells: tuple[_TableToken, ...]
    key: _TableToken | None

    @property
    def amounts(self) -> tuple[_TableToken, ...]:
        return tuple(
            cell for cell in self.cells if _FOOTNOTE_AMOUNT.fullmatch(cell.text)
        )

    @property
    def unmarked_data_row(self) -> bool:
        return len(self.amounts) == len(self.cells) and _is_data_row_key(self.key)


def _line_tokens(text: str) -> Iterable[list[_TableToken]]:
    for line in re.finditer(r"[^\n]+", text):
        yield [
            _TableToken(
                token.group(0),
                (line.start() + token.start(), line.start() + token.end()),
            )
            for token in re.finditer(r"[^ \t]+", line.group(0))
        ]


_TOTAL_ROW_KEY = re.compile(r"(?i:(?:sub)?totals?|sums?|grand)[:.,]?")


def _is_data_row_key(token: _TableToken | None) -> bool:
    """The key of a data row: a capitalized word with no digit, no total word."""

    return (
        token is not None
        and token.text[:1].isupper()
        and re.search(r"[0-9]", token.text) is None
        and _TOTAL_ROW_KEY.fullmatch(token.text) is None
    )


def _amount_value(token: _TableToken) -> float:
    return float(token.text.lstrip("$").replace(",", ""))


#: First words that footnotes may share (`1 Not the base; ...`, `2 Not the
#: base; ...`): articles, demonstratives and the negation. Any other first word
#: that two footnotes share keys them, it voids the release.
_FOOTNOTE_FUNCTION_WORDS = frozenset(
    {"a", "an", "the", "this", "that", "these", "those", "not"}
)
#: A number word as a whole word (refusal only).
_NUMBER_WORD = r"(?i:one|two|three|four|five|six|seven|eight|nine)(?![A-Za-z])"
#: Rows of one table block: the text between two rows stays on the line and
#: holds at most this many words, each a capitalized row key or cell word
#: (`D A or B`, `Children Private Insurance`) or `or`.
TABLE_ROW_GAP_WORDS = 4
_TABLE_GAP_WORD = re.compile(r"[A-Z]\S*|or")


def _same_table_block(gap: str) -> bool:
    words = gap.split()
    return (
        "\n" not in gap
        and len(words) <= TABLE_ROW_GAP_WORDS
        and all(_TABLE_GAP_WORD.fullmatch(word) for word in words)
        and re.search(r"[.!?;:](?=\s)", gap) is None
    )


def _table_rows(text: str, end: int) -> list[_TableRow]:
    """The rows before `end`, in text order."""

    rows = []
    for tokens in _line_tokens(text):
        cells: list[_TableToken] = []
        key: _TableToken | None = None
        previous: _TableToken | None = None
        for token in [*tokens, None]:
            if (
                token is not None
                and token.span[0] < end
                and (
                    _FOOTNOTE_AMOUNT.fullmatch(token.text)
                    or re.fullmatch(r"[0-9]+", token.text)
                )
            ):
                if not cells:
                    key = previous
                cells.append(token)
                previous = token
                continue
            # A run of bare integers alone is no row: its tokens are gap words.
            if any(_FOOTNOTE_AMOUNT.fullmatch(cell.text) for cell in cells):
                rows.append(
                    _TableRow((cells[0].span[0], cells[-1].span[1]), tuple(cells), key)
                )
            cells = []
            previous = token
    return rows


def _marker_counts(
    middle: _TableToken, left: _TableToken, right: _TableToken, row: _TableRow
) -> bool:
    """The marker reads as a count of its row (refusal only).

    For n >= 2: n times one amount of the row is another amount of it, in
    either order (`45.00 2 90.00`, `90.00 2 10.00 45.00`), within 0.01 per unit.
    For 1 every repeated amount would match, so only the two cells around the
    marker are compared (`45.00 1 45.00`).
    """

    n = int(middle.text)
    if n == 1:
        return abs(_amount_value(left) - _amount_value(right)) < 0.005
    values = [_amount_value(amount) for amount in row.amounts]
    return any(
        index != other and abs(value * n - values[other]) <= 0.01 * n
        for index, value in enumerate(values)
        for other in range(len(values))
    )


def footnote_marker_discharges(text: str) -> tuple[StructuralLabelDischarge, ...]:
    """The cell markers and footnote labels of a fully proven flattened table."""

    from axiom_encode.harness.source_completeness import (
        _MORE_VALUE_AFTER,
        _US_MANUAL_QUANTITY_WORD,
    )

    definitions = list(_FOOTNOTE_PARAGRAPH.finditer(text))
    labels = [int(match["n"]) for match in definitions]
    # Labels above 9 need a marker of two digits, which voids the release
    # below, so no cap on k is needed here.
    if not labels or labels != list(range(1, len(labels) + 1)):
        return ()
    # Refusal only: a paragraph whose first three words hold a count or unit
    # word (`1 Person households ...`, `1 Additional person adds ...`) counts,
    # it is no footnote.
    for match in definitions:
        # A number word as the first word (`1 One visit.`, `2 Two or more
        # visits.`) counts too.
        if re.match(r"[ \t]+" + _NUMBER_WORD, text[match.end("n") :]):
            return ()
        for word in list(
            re.finditer(r"[ \t]+\S+", text[: match.end()][match.end("n") :])
        )[:3]:
            start = match.end("n") + word.start()
            if _MORE_VALUE_AFTER.match(text, start) or re.match(
                r"[ \t]+[\"“‘'(]?" + _US_MANUAL_QUANTITY_WORD, text[start:]
            ):
                return ()
    # Refusal only: two first words agree in number (`1 Dependent ...`, `2
    # Dependents ...`), or are one word that is no function word (`1 Bedroom
    # unit ...`, `2 Bedroom unit ...`), so the labels count or key them.
    first_words = [
        word.group(1).lower() if word else ""
        for word in (
            re.match(r"[ \t]+[\"“‘'(]?([^\W\d_]+)", text[match.end("n") :])
            for match in definitions
        )
    ]
    repeated = {word for word in first_words if word and first_words.count(word) > 1}
    if _words_agree_in_number(first_words) or repeated - _FOOTNOTE_FUNCTION_WORDS:
        return ()
    first_definition = definitions[0].start("n")
    # A row with a marker needs an unmarked data row of the same width (number
    # of amounts) in its own table block: the table has unmarked rows of that
    # shape, so the integer is an extra cell, not a column. A row whose key is
    # a total word (total, subtotal, sum, grand), a shorter row, a row with a
    # lower case or numeric key and a row of another line, table or sentence
    # prove nothing. A summary row with another key (Average) still counts: a
    # documented limit. A blank cell
    # shortens its row, so a table whose unmarked rows all have a blank cell
    # keeps its demand.
    rows = _table_rows(text, first_definition)
    row_of = {cell.span: row for row in rows for cell in row.cells}
    block_of: dict[tuple[int, int], int] = {}
    block = 0
    for index, row in enumerate(rows):
        if index and not _same_table_block(text[rows[index - 1].span[1] : row.span[0]]):
            block += 1
        block_of[row.span] = block
    unmarked = {
        (block_of[row.span], len(row.amounts)) for row in rows if row.unmarked_data_row
    }
    markers: list[tuple[_TableToken, _TableToken, _TableToken]] = []
    for tokens in _line_tokens(text):
        for left, middle, right in zip(tokens, tokens[1:], tokens[2:]):
            if not (
                re.fullmatch(r"[0-9]+", middle.text)
                and _FOOTNOTE_AMOUNT.fullmatch(left.text)
                and _FOOTNOTE_AMOUNT.fullmatch(right.text)
            ):
                continue
            # A bare integer between two amounts is a marker only in the proven
            # shape; any other one voids the whole release. A value above k
            # voids it below (every marker value must be a label).
            row = row_of.get(middle.span)
            if (
                row is None  # after the first footnote
                or re.fullmatch(r"[1-9]", middle.text) is None
                or text[left.span[1] : middle.span[0]] != " "
                or text[middle.span[1] : right.span[0]] != " "
                or not _is_data_row_key(row.key)
                or (block_of[row.span], len(row.amounts)) not in unmarked
                or _marker_counts(middle, left, right, row)
            ):
                return ()
            markers.append((left, middle, right))
    if {int(middle.text) for _, middle, _ in markers} != set(labels):
        return ()
    found = [
        StructuralLabelDischarge(
            RULE_FOOTNOTE_MARKER, middle.span, (left.span[0], right.span[1])
        )
        for left, middle, right in markers
    ]
    found.extend(
        StructuralLabelDischarge(
            RULE_FOOTNOTE_DEFINITION,
            match.span("n"),
            (match.start("n"), match.end()),
        )
        for match in definitions
    )
    return tuple(found)


# -- R7: enumerations whose items are sentences -------------------------------------
#
# `Apply these steps: 1) The worker asks for a copy. 2) The office checks
# it.`: a run of `N)` or `(N)` labels whose first
# label follows a lead-in colon or opens a line, and whose later labels each
# follow the full stop that ends the item before. The `N.` form is never read
# here: after a full stop, `2.` is as often the end of a sentence that states a
# quantity. A full stop directly after digits ends a sentence only when those
# digits are a proven section label (`... under Section 4085. 3) Close ...`);
# `household size is 2. 3) Bob ...` stands in no list position.
#
# The run is read from every token of its form, in a list position or not, and
# is proven as a whole or not at all: it starts at 1, no token in it stands in
# another position, and the next token of the form within the window is not a
# gap, a repeat or a member in no list position.

_SECTION_LABEL_STOP = re.compile(r"[0-9]\.[ \t]+\Z")


@dataclass(frozen=True)
class _EnumerationToken:
    value: int
    digits: tuple[int, int]
    label: tuple[int, int]
    position: str
    capital: bool
    word: str
    count_word: bool
    template: str


def _enumeration_tokens(
    text: str, form: re.Pattern[str], section_label_ends: frozenset[int]
) -> list[_EnumerationToken]:
    from axiom_encode.harness.source_completeness import (
        _MORE_VALUE_AFTER,
        _US_LOCATOR_QUANTITY_WORD,
        _US_MANUAL_ABBREVIATION_BEFORE,
        _US_MANUAL_QUANTITY_WORD,
    )

    tokens = []
    for match in form.finditer(text):
        line = text[text.rfind("\n", 0, match.start()) + 1 : match.start()]
        position = _label_position(text, match.start())
        stop = _SECTION_LABEL_STOP.search(line)
        if (
            position == "other"
            and stop is not None
            and match.start() - len(line) + stop.start() + 1 in section_label_ends
        ):
            # The full stop after a proven section label ends a sentence.
            position = "sentence"
        if _US_MANUAL_ABBREVIATION_BEFORE.search(line[-12:].rstrip(" \t")):
            position = "other"  # `pp. 4)`: a number after an abbreviation
        if position == "lead":
            final_words = " ".join(
                re.split(r"[.!?;][ \t]+", line.rstrip(" \t:"))[-1].split()[-4:]
            )
            if _US_LOCATOR_QUANTITY_WORD.search(
                final_words
            ) or _INLINE_LEAD_NAMES_QUANTITY.search(final_words):
                position = "other"  # `Household size: 1)` states a value
        item = _ITEM_LETTER.match(text, match.end())
        word = re.match(r"[ \t]+[\"“‘'(]?([^\W\d_]+)", text[match.end() :])
        sentence = re.match(r"[^\n]*?[.!?;:](?=[ \t\n]|\Z)|[^\n]*", text[match.end() :])
        tokens.append(
            _EnumerationToken(
                int(match["n"]),
                match.span("n"),
                match.span(),
                position,
                item is not None and item["first"].isupper(),
                word.group(1) if word else "",
                bool(
                    re.match(r"[ \t]+" + _US_MANUAL_QUANTITY_WORD, text[match.end() :])
                    # A count noun as the first word: `1) Child gets $10`.
                    or _MORE_VALUE_AFTER.match(text, match.end())
                    # A number word as the first word: `1) One child gets $10`.
                    or re.match(r"[ \t]+[\"“‘'(]?" + _NUMBER_WORD, text[match.end() :])
                ),
                re.sub(r"\d+(?:[.,]\d+)*", "0", " ".join(sentence.group(0).split())),
            )
        )
    return tokens


#: Irregular plurals, for the number agreement test (refusal only).
_IRREGULAR_PLURALS: Mapping[str, str] = {
    "children": "child",
    "people": "person",
    "women": "woman",
    "men": "man",
}


def _enumeration_counts_its_items(run: Sequence[_EnumerationToken]) -> bool:
    """The numbers of the run count or key its items (refusal only).

    Number agreement of two items (`1) Adult ... 2) Adults`: a stem in common), one
    template (the first sentences of all items are the same text when digits
    are masked) or a count or unit word after a label.
    """

    if any(token.count_word for token in run):
        return True
    if len(run) >= 2 and len({token.template for token in run}) == 1:
        return True
    return _words_agree_in_number([token.word.lower() for token in run])


def _number_stems(word: str) -> set[str]:
    """The word and every singular it may be the plural of."""

    stems = {word}
    if word in _IRREGULAR_PLURALS:
        stems.add(_IRREGULAR_PLURALS[word])
    if word.endswith("ies"):
        stems.add(word[:-3] + "y")
    if word.endswith("ves"):
        stems.update({word[:-3] + "f", word[:-3] + "fe"})
    if word.endswith("es"):
        stems.add(word[:-2])
    if word.endswith("s"):
        stems.add(word[:-1])
    return stems


def _words_agree_in_number(words: Sequence[str]) -> bool:
    """Two different words that are forms of one stem (`adult`, `adults`).

    Refusal only, so a stem in common is enough: `babies` and `baby`, `classes`
    and `class`, `wives` and `wife`, `children` and `child`.
    """

    present = sorted({word for word in words if word})
    return any(
        _number_stems(first) & _number_stems(second)
        for index, first in enumerate(present)
        for second in present[index + 1 :]
    )


def sentence_enumeration_discharges(
    text: str, *, section_labels: Sequence[StructuralLabelDischarge]
) -> tuple[StructuralLabelDischarge, ...]:
    """The labels of whole `N)` / `(N)` runs: lead-in, then one per sentence."""

    section_label_ends = frozenset(
        discharge.span[1]
        for discharge in section_labels
        if discharge.rule == RULE_SECTION_LABEL
    )
    found: list[StructuralLabelDischarge] = []
    # A label that a line grammar discharges already keeps that rule's record.
    covered = {item.span for item in list_ordinal_discharges(text)}
    for form in (_LIST_FORMS["close"], _LIST_FORMS["paren"]):
        tokens = _enumeration_tokens(text, form, section_label_ends)
        index = 0
        while index < len(tokens):
            if tokens[index].value != 1:
                index += 1
                continue
            end = index + 1
            while (
                end < len(tokens)
                and tokens[end].value == tokens[end - 1].value + 1
                and tokens[end].label[0] - tokens[end - 1].label[0] <= LIST_RUN_WINDOW
            ):
                end += 1
            run = tokens[index:end]
            follower = tokens[end] if end < len(tokens) else None
            if (
                len(run) >= 2
                # The next token of the form is a new run, or out of reach.
                and (
                    follower is None
                    or follower.value == 1
                    or follower.label[0] - run[-1].label[0] > LIST_RUN_WINDOW
                )
                and run[0].position in {"line", "lead"}
                and all(token.position == "sentence" for token in run[1:])
                and all(token.capital for token in run)
                and not _enumeration_counts_its_items(run)
            ):
                found.extend(
                    StructuralLabelDischarge(
                        RULE_SENTENCE_ENUMERATION, token.digits, token.label
                    )
                    for token in run
                    if token.digits not in covered
                )
            index = end
    return tuple(found)


# -- R1c: whole list runs flattened into running text --------------------------------
#
# R1b reads a flattened list only when every later label follows the end of a
# sentence, and label 1 follows a colon, a stamp or a sentence. The stored manuals
# also print items without a full stop (`5. Stocks 6. Bonds 7. ...`) and lists that
# open the body of a section (`Reporting Requirements 1. All households ...`).
# This rule reads every `N.` token of the unit, in a list position or not, and
# proves a run as a whole or not at all. Its proof is the series: a label that
# follows the end of a sentence is no quantity, and the numbers before it that
# complete its series 1..k with no other `N.` token between them are its labels.
# After the last such label, only a conjunction, closed parentheses or closed curly
# quotes end an item.

#: The fewest labels of a run that this rule proves.
WHOLE_RUN_MINIMUM = 3
#: The longest distance between two labels of a run whose later labels all follow
#: the end of a sentence.
LONG_RUN_WINDOW = 12_000
# The proof of a list of two: a heading that ends in a word for a body of rules, which
# no number counts, or a sentence that announces one.
_BODY_OF_RULES = (
    r"(?i:provisions|rules|requirements|procedures|polic(?:y|ies)|guidelines|"
    r"instructions|responsibilities|duties|overview|definitions|determination|"
    r"verification|certification|documentation|information|processing|reporting)"
)
_ANNOUNCES_RULES = re.compile(
    rf"(?<![A-Za-z])(?:(?i:following|these)[ \t]+(?:[A-Za-z-]+[ \t]+){{0,2}}"
    rf"{_BODY_OF_RULES}(?![A-Za-z])|{_BODY_OF_RULES}[ \t]+(?i:below|that[ \t]+follow)"
    r"(?![A-Za-z]))"
)
# Refusal only, for a list of two: the numbers can be the key of its items.
_KEYS_TWO_ITEMS = re.compile(
    r"(?<![A-Za-z])(?i:how[ \t]+many|depends?|single|sole|lone|both|double|couples?|"
    r"pair)(?![A-Za-z])"
)
_HOW_MANY = re.compile(r"(?<![A-Za-z])(?i:how[ \t]+many)(?![A-Za-z])")
_MONEY_OR_RATE = re.compile(r"[$¢£€%]|(?i:per[ \t]?cent|dollars?)(?![A-Za-z])")
#: The most words of an item without a full stop, and of a heading.
FRAGMENT_ITEM_WORDS = 6
HEADING_WORDS = 10

# The end of a lead-in clause that a noun phrase cannot be: a conjunction (`the
# card, PIN number and: 1.`) or a verb that takes the item (`one month shall: 1.`).
# A quantity word before it is no name of the number.
_LEAD_WITHOUT_QUANTITY = re.compile(
    r"[^\W\d_],?[ \t]+(?i:and|or|must|shall|should|will)[ \t]*:[ \t]*\Z"
)
_LIST_CONJUNCTION_BEFORE = re.compile(
    r"(?P<before>[^\W\d_]{2,}|[)\]\"”’]),?[ \t]+(?:and|or)[ \t]+\Z"
)
# Refusal only: the end of an item that a number can continue (`the steps in (b) and`,
# `section 273.9 (d)`, `lines 2 (if it applies) and`, `children between birth and`). A
# number, then one bracket, one quotation or up to three words, then `and`, takes the
# next number. So does a number, then a quotation, alone.
_NUMBER_CONTINUES_ITEM = re.compile(
    r"\((?:[0-9]{1,3}|[A-Za-z]|[ivx]{1,4})\)(?:,?[ \t]+(?:and|or))?[ \t]*\Z|"
    r"[0-9][A-Za-z]?(?:[ \t]*(?:\((?:[^()]|\([^()]*\))*\)|\[[^\[\]]*\]"
    r"|[“\"][^“”\"]*[”\"])|(?:[ \t]+[^\W\d_]+){1,3}),?[ \t]+(?:and|or)[ \t]*\Z|"
    r"[0-9][A-Za-z]?[ \t]*[“\"][^“”\"]*[”\"],?[ \t]*\Z|"
    r"(?i:(?<![A-Za-z])between(?![A-Za-z])[^,;.]*[ \t]and[ \t]*\Z)"
)
_SHORT_MONTH = r"jan|feb|mar|apr|jun|jul|aug|sept?|oct|nov|dec"
_SHORT_MONTH_BEFORE = re.compile(rf"(?<![A-Za-z])(?i:{_SHORT_MONTH})\.\Z")
# Refusal only: an abbreviation that takes a number, more than the shared list holds.
_REFERENCE_ABBREVIATION = re.compile(
    r"(?<![A-Za-z])(?i:app|art|attach|chap|exh?|fig|pt|pub|reg|sch|sect|stat|"
    rf"subpt|tab|vol|{_SHORT_MONTH})\.\Z"
)
_ETC_BEFORE = re.compile(r"[,;)\w][ \t]+etc\.[)\]\"”’]?\s+\Z")
# Refusal only: a word that takes the number after it (`households of 2.`, `Under
# Age 1.`, `See Section 3.`).
_TAKES_A_NUMBER = re.compile(
    r"(?i:about|above|after|age|aged|ages|an?|and|any|appendix|are|article|as|at|"
    r"attachment|be|before|below|between|by|category|chapter|class|count|during|"
    r"each|equals?|every|exceeds?|exhibit|figure|for|form|from|gets?|grade|group|"
    r"has|have|in|is|item|last|less|level|line|month|more|next|no|note|numbers?|of|"
    r"on|only|or|over|page|paragraph|part|per|phase|plus|quarter|receives?|rule|"
    r"schedule|section|series|size|step|subpart|table|than|that|the|tier|times|"
    r"title|to|total|type|under|unit|until|up|value|volume|was|week|were|when|with|"
    r"within|year|zone)"
)
# Refusal only: a word that names the key of a schedule (`Prior Violations 1. Loss of
# benefits for a month.`, `Income Tiers 1. Full benefit.`).
_NAMES_A_SCHEDULE_KEY = re.compile(
    r"(?<![A-Za-z])(?i:(?:class|offens|phas|penalt|categor)(?:e|es|y|ies)?|"
    r"(?:violation|occurrence|sanction|tier|step|group|region|zone|grade|stage|area|"
    r"district|bracket|bedroom|strike|infraction|rank|score|scoring|rating|point|"
    r"code)s?)(?![A-Za-z])"
)
# Refusal only, in a heading or a sentence that announces rules: `Length of
# Disqualification 1. Ineligible for a year.`
_NAMES_A_DISQUALIFICATION = re.compile(r"(?i:disqualif)")
# Refusal only: an item with an auxiliary verb is a clause, no fragment.
_AUXILIARY = re.compile(
    r"(?<![A-Za-z])(?i:is|are|was|were|be|been|has|have|had|do|does|did|may|might|"
    r"must|shall|should|will|would|can|could|cannot)(?![A-Za-z])"
)
_OPENING_NUMBER = (
    r"(?:(?i:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|ten|"
    r"eleven(?:th)?|twel(?:ve|fth)|(?:thir|four|fif|six|seven|eigh|nine)teen(?:th)?|"
    r"(?:twen|thir|for|fif|six|seven|eigh|nine)t(?:y|ieth)|hundred)(?![A-Za-z])|"
    + _NUMBER_WORD
    + ")"
)
# Refusal only: an item that opens with a number word, after up to three small words
# (`1. First violation`, `2. Two months`, `3. Upon the third violation`), is keyed by
# the number or states a value.
_NUMBER_OPENS_ITEM = re.compile(
    r"[ \t]+[\"“‘'(]?(?:(?i:an?|the|for|on|upon|after|at|in|to|any|each)[ \t]+){0,3}"
    + _OPENING_NUMBER
)
# Refusal only: so is a short item that opens with a limit in words (`1. Up to thirty
# days.`). A longer one is a sentence (`2. At least two members sign the form.`).
_LIMIT_OPENS_ITEM = re.compile(
    r"[ \t]+[\"“‘'(]?(?:(?i:an?|the|for|on|upon|after|at|in|to|any|each|up|over|under|"
    r"about|within|by|no|not|more|less|fewer|than|least|most|until|before)[ \t]+){0,4}"
    + _OPENING_NUMBER
)
_PLAIN_WORD = re.compile(r"[^\W\d_]+(?:['’/\-][^\W\d_]+)*")
_HEADING_SMALL_WORDS = frozenset(
    {"a", "an", "and", "by", "for", "from", "in", "of", "on", "or", "the", "to", "with"}
)
_SENTENCE_END = re.compile(r"[.!?][)\]\"”’]?(?=[ \t]|\Z)")


# Refusal only: a word that ends no item, so a number continues it after a blank line. A
# noun that takes a number can end one (`2. Record the household size`).
_ENDS_NO_ITEM = re.compile(
    r"(?<![A-Za-z])(?i:an?|and|are|as|at|be|between|by|during|every|for|from|in|is|of|"
    r"on|or|per|than|the|to|until|was|were|with|within) \Z"
)
# The end of the text before a label that opens a line: a blank line, or the end of a
# sentence or an item separator on the line before.
_ENDS_BEFORE_LINE = re.compile(
    r"(?:\A|\n[ \t]*\n\s*|[.!?;][)\]\"”’]?\s*?\n[ \t]*)(?:(?i:and|or)[ \t]+)?\Z"
)


def _plain_text(text: str) -> str:
    """`text` with its ligatures written out (`oﬀense`), for the word tests."""

    return unicodedata.normalize("NFKC", text)


def _word_takes_a_number(word: str) -> bool:
    from axiom_encode.harness.source_completeness import _US_LOCATOR_QUANTITY_WORD

    return any(
        pattern.fullmatch(word)
        for pattern in (
            _TAKES_A_NUMBER,
            _US_LOCATOR_QUANTITY_WORD,
            _INLINE_LEAD_NAMES_QUANTITY,
            re.compile(_NUMBER_WORD),
        )
    )


def _lead_opens_run(line: str) -> bool:
    """The colon of a lead-in clause that names no quantity or key ends `line`."""

    line = _plain_text(line)
    if re.search(r":[ \t]*\Z", line) is None:
        return False
    return _LEAD_WITHOUT_QUANTITY.search(line) is not None or not (
        _lead_names_quantity(line)
        or _NAMES_A_SCHEDULE_KEY.search(" ".join(line.split()[-4:]))
    )


def _names_a_quantity_or_key(phrase: str) -> bool:
    from axiom_encode.harness.source_completeness import _US_LOCATOR_QUANTITY_WORD

    return any(
        pattern.search(phrase)
        for pattern in (
            _US_LOCATOR_QUANTITY_WORD,
            _INLINE_LEAD_NAMES_QUANTITY,
            _NAMES_A_SCHEDULE_KEY,
            _NAMES_A_DISQUALIFICATION,
        )
    )


def _heading_opens_run(line: str) -> bool:
    """`line` ends in a heading: a title case phrase after the end of a sentence.

    Every word is alphabetic and starts with a capital letter, except the small
    words of a title inside it. The phrase starts the line or follows the end of a
    sentence. So `Ann lives alone 1. Bob` opens no run. No word of it names a quantity
    or a key (`Number of Children 1.`), and the last word takes no number, which
    every small word does.
    """

    line = _plain_text(line)
    ends = [match.end() for match in _SENTENCE_END.finditer(line)]
    words = line[ends[-1] if ends else 0 :].split()
    return (
        1 <= len(words) <= HEADING_WORDS
        and all(
            _PLAIN_WORD.fullmatch(word)
            and (word[0].isupper() or word in _HEADING_SMALL_WORDS)
            for word in words
        )
        and words[0][0].isupper()
        and not _word_takes_a_number(words[-1])
        and not _names_a_quantity_or_key(" ".join(words))
    )


def _fragment_ends_item(item: str, *, phrase: bool) -> bool:
    """`item`, the text between two labels, ends with no full stop.

    It ends in the list conjunction (`... remaining members and`), or its last words
    stand in parentheses or curly quotes that open inside it (`Program Violation
    (IPV)`), or, with `phrase`, it is one short phrase of plain words with no
    auxiliary verb (`Stocks`). No word directly before the label takes a number.
    """

    item = _plain_text(item)
    if "\n" in item or _NUMBER_CONTINUES_ITEM.search(item):
        return False
    if joined := _LIST_CONJUNCTION_BEFORE.search(item):
        # A sentence inside the item can end in a count (`a mother and 3.`).
        return _SENTENCE_END.search(item) is None and not _word_takes_a_number(
            joined["before"]
        )
    words = item.split()
    if not words:
        return False
    if closed := re.search(r"([^\s(“]+)[ \t]+[(“]([^()“”]+)[)”][ \t]+\Z", item):
        return not any(
            _word_takes_a_number(part.split()[-1])
            for part in closed.groups()
            if part.split()
        )
    return (
        phrase
        and len(words) <= FRAGMENT_ITEM_WORDS
        and all(_PLAIN_WORD.fullmatch(word.rstrip(",")) for word in words)
        and _AUXILIARY.search(item) is None
        and not _word_takes_a_number(words[-1])
    )


def _line_break_splits_a_sentence(before: str) -> bool:
    """Refusal only: the text before a label that opens a line takes its number (`a
    unit of`, a blank line, `3. The office`).

    The conjunction of the list itself takes none (`report income; and`, a blank
    line, `3. The office`). With no separator before it, the word before it is read,
    as between two labels on one line.
    """

    flat = " ".join(before.split()) + " "
    if re.search(r"[.!?;][)\]\"”’]? (?i:and|or) \Z", flat):
        return False
    if joined := _LIST_CONJUNCTION_BEFORE.search(flat):
        return (
            _word_takes_a_number(joined["before"])
            or _NUMBER_CONTINUES_ITEM.search(flat) is not None
        )
    return _ENDS_NO_ITEM.search(flat) is not None


@dataclass(frozen=True)
class _RunToken:
    label: _InlineLabel
    #: The text before the label on its line.
    line: str
    #: The label follows an item separator or the end of a sentence, on its own line
    #: or the line before, or a blank line. The full stop of a listed abbreviation
    #: (`pp. 4.`) ends no sentence.
    ended: bool
    #: The item starts with a word that a number counts (`2. Children`).
    counted: bool
    #: The item starts with a number word.
    numbered: bool


def _quantity_opens_item(after: str) -> bool:
    """Refusal only: `after`, the text after a label, opens with a quantity in words."""

    first_sentence = re.split(r"[.!?;]", after, maxsplit=1)[0]
    return _NUMBER_OPENS_ITEM.match(after) is not None or (
        _LIMIT_OPENS_ITEM.match(after) is not None
        and len(first_sentence.split()) <= FRAGMENT_ITEM_WORDS
    )


def _run_tokens(text: str) -> list[_RunToken]:
    """Every `N.` token of the unit, in a list position or not."""

    from axiom_encode.harness.source_completeness import (
        _MORE_VALUE_AFTER,
        _US_MANUAL_ABBREVIATION_BEFORE,
    )

    tokens = []
    for match in _LIST_FORMS["dot"].finditer(text):
        line = text[text.rfind("\n", 0, match.start()) + 1 : match.start()]
        position = _inline_position(line)
        # The text before the label, also on the lines before.
        before = text[max(0, match.start() - 200) : match.start()]
        # `etc.` ends a series of things, it takes no number.
        abbreviation = (
            _US_MANUAL_ABBREVIATION_BEFORE.search(before.rstrip()[-12:]) is not None
            and _ETC_BEFORE.search(before) is None
        ) or _REFERENCE_ABBREVIATION.search(before.rstrip()[-12:]) is not None
        after = _plain_text(text[match.end() : match.end() + 80])
        tokens.append(
            _RunToken(
                _inline_label(text, match, position or "other"),
                line,
                not abbreviation
                and (
                    position in {"semicolon", "stop"}
                    or (
                        position == "line"
                        and _ENDS_BEFORE_LINE.search(before) is not None
                        and not _line_break_splits_a_sentence(before)
                    )
                ),
                _MORE_VALUE_AFTER.match(after) is not None,
                _quantity_opens_item(after),
            )
        )
    return tokens


def _items_share_their_first_word(words: Sequence[str]) -> bool:
    """Refusal only: one content word opens every item (`1. Disqualify for one
    month. 2. Disqualify for three months. 3. Disqualify for good.`), so the numbers
    can key the steps of one schedule."""

    return len(set(words)) == 1 and words[0] not in _FOOTNOTE_FUNCTION_WORDS


def _numbers_belong_to_the_items(run: Sequence[_RunToken]) -> bool:
    """Refusal only: the numbers of the run can count or key its items."""

    words = [token.label.word for token in run]
    return (
        any(token.numbered or not token.label.item for token in run)
        or _inline_run_counts_its_items([token.label for token in run])
        or _words_agree_in_number(words)
        or _items_share_their_first_word(words)
    )


def _whole_run_is_proven(text: str, run: Sequence[_RunToken]) -> bool:
    if len(run) < WHOLE_RUN_MINIMUM or _numbers_belong_to_the_items(run):
        return False
    lead = _lead_opens_run(run[0].line)
    if not lead and not _heading_opens_run(run[0].line):
        return False
    # The series needs a label that is no quantity by its own position. It proves the
    # labels before it: a quantity among them would repeat or skip a number. After
    # it, a phrase can end in the next number (`2. Children ages birth through 3.`).
    last_ended = max((token.label.value for token in run[1:] if token.ended), default=0)
    if not last_ended:
        return False
    bare_ends = []
    for before, token in zip(run, run[1:], strict=False):
        if token.ended:
            continue
        item = text[before.label.label[1] : token.label.label[0]]
        if (
            not lead
            or token.counted
            or not _fragment_ends_item(item, phrase=token.label.value < last_ended)
        ):
            return False
        bare_ends.append(item.split()[-1].lower())
    # Items that end in one word (`sleeps 2. ... sleeps 3. ...`) state its values.
    return len(set(bare_ends)) == len(bare_ends)


def _sentence_opens_run(token: _RunToken) -> bool:
    """Label 1 follows the end of a sentence that names no quantity and no key."""

    return token.label.position == "stop" and not (
        _lead_names_quantity(token.line)
        or _NAMES_A_SCHEDULE_KEY.search(" ".join(token.line.split()[-4:]))
    )


def _last_sentence(line: str) -> str:
    return re.split(r"[.!?][)\]\"”’]?[ \t]+", _plain_text(line).rstrip())[-1]


def _announced_by_a_sentence(token: _RunToken) -> bool:
    """That sentence also announces rules (`The rules below apply.`). As in a heading,
    no word of it names a quantity or a key (`apply by the number of children here`)."""

    sentence = _last_sentence(token.line)
    return (
        _sentence_opens_run(token)
        and _ANNOUNCES_RULES.search(sentence) is not None
        and not _names_a_quantity_or_key(sentence)
        and _HOW_MANY.search(sentence) is None
    )


def _long_run_is_proven(run: Sequence[_RunToken]) -> bool:
    """A run with a longer item: every later label is one by its own position."""

    first = run[0]
    return (
        len(run) >= WHOLE_RUN_MINIMUM
        and not _numbers_belong_to_the_items(run)
        and all(token.ended and not token.counted for token in run[1:])
        and any(
            not _in_reach(before, token, INLINE_RUN_WINDOW)
            for before, token in zip(run, run[1:], strict=False)
        )
        and (
            _lead_opens_run(first.line)
            or _heading_opens_run(first.line)
            or _announced_by_a_sentence(first)
        )
    )


def _opens_with_a_title(item: str) -> bool:
    """`item` opens with two title case words that name no quantity and no key
    (`Special Issuance The county ...`). An article or a small word is neither."""

    from axiom_encode.harness.source_completeness import _US_LOCATOR_QUANTITY_WORD

    title: list[str] = []
    for word in _plain_text(item).split():
        if word in _HEADING_SMALL_WORDS and title:
            continue
        bare = word.rstrip(".:;,–—")
        if (
            not _PLAIN_WORD.fullmatch(bare)
            or not bare[0].isupper()
            or bare.lower() in _FOOTNOTE_FUNCTION_WORDS
            or _word_takes_a_number(bare)
            or _US_LOCATOR_QUANTITY_WORD.search(bare)
            or _NAMES_A_SCHEDULE_KEY.search(bare)
            or _KEYS_TWO_ITEMS.search(bare)
        ):
            return False
        title.append(bare)
        if len(title) == 2:
            return True
        if bare != word:
            return False
    return False


def _headed_pair_is_proven(text: str, run: Sequence[_RunToken]) -> bool:
    """Two items that each open with a title, under a name for a body of rules."""

    if (
        len(run) != 2
        or not run[1].ended
        or any(token.counted for token in run)
        or _numbers_belong_to_the_items(run)
    ):
        return False
    first, second = run
    before = _last_sentence(first.line)
    if not (
        (
            _heading_opens_run(first.line)
            and re.search(rf"[ \t]{_BODY_OF_RULES}\Z", before) is not None
        )
        or _announced_by_a_sentence(first)
    ) or _KEYS_TWO_ITEMS.search(before):
        return False
    items = (
        text[first.label.label[1] : second.label.label[0]],
        text[second.label.label[1] :][:400].partition("\n\n")[0],
    )
    return all(map(_opens_with_a_title, items)) and not all(
        map(_MONEY_OR_RATE.search, items)
    )


def _closed_runs(tokens: Sequence[_RunToken], window: int) -> Iterable[list[_RunToken]]:
    """The runs `1..k`. A token in reach that neither continues the run nor starts a
    new one (a gap, a repeat, a sentence that ends in a number) voids the run."""

    index = 0
    while index < len(tokens):
        end = index + 1
        while (
            end < len(tokens)
            and tokens[end].label.value == tokens[end - 1].label.value + 1
            and _in_reach(tokens[end - 1], tokens[end], window)
        ):
            end += 1
        if tokens[index].label.value == 1 and (
            end == len(tokens)
            or tokens[end].label.value == 1
            or not _in_reach(tokens[end - 1], tokens[end], window)
        ):
            yield list(tokens[index:end])
        index = end


def whole_run_ordinal_discharges(text: str) -> tuple[StructuralLabelDischarge, ...]:
    """The labels of the whole flattened runs `1..k` (`N.`) of the unit."""

    tokens = _run_tokens(text)
    proven = []
    for run in _closed_runs(tokens, INLINE_RUN_WINDOW):
        if _whole_run_is_proven(text, run):
            proven.append((RULE_WHOLE_LIST_ORDINAL, run))
        elif _headed_pair_is_proven(text, run):
            proven.append((RULE_HEADED_PAIR, run))
    for run in _closed_runs(tokens, LONG_RUN_WINDOW):
        if _long_run_is_proven(run):
            proven.append((RULE_WHOLE_LIST_ORDINAL, run))
    return tuple(
        StructuralLabelDischarge(rule, token.label.digits, token.label.label)
        for rule, run in proven
        for token in run
    )


def _in_reach(before: _RunToken, after: _RunToken, window: int) -> bool:
    return after.label.label[0] - before.label.label[0] <= window


# -- R8: chart and table captions -----------------------------------------------------
#
# `Chart 7` as a paragraph of its own, with a pipe table in one of the next two
# paragraphs (after an optional title paragraph), numbers the table, it states
# no value. A caption with any other word, a reference inside a sentence
# (`shown in Chart 6.`) and a caption with no table under it keep their demand.

_CAPTION_PARAGRAPH = re.compile(
    r"(?:Chart|CHART|Table|TABLE|Exhibit|EXHIBIT) (?P<n>[1-9][0-9]{0,2})[A-Z]?"
)


def _paragraph_spans(text: str) -> list[tuple[int, int]]:
    spans = []
    start = 0
    for separator in re.finditer(r"\n[ \t]*\n\s*", text):
        spans.append((start, separator.start()))
        start = separator.end()
    spans.append((start, len(text)))
    return [
        (start + len(text[start:end]) - len(text[start:end].lstrip()), end)
        for start, end in spans
        if text[start:end].strip()
    ]


def caption_label_discharges(text: str) -> tuple[StructuralLabelDischarge, ...]:
    paragraphs = _paragraph_spans(text)
    found = []
    for index, (start, end) in enumerate(paragraphs):
        body = text[start:end].rstrip()
        caption = _CAPTION_PARAGRAPH.fullmatch(body)
        if caption is None:
            continue
        if not any(
            line.count("|") >= 2
            for next_start, next_end in paragraphs[index + 1 : index + 3]
            for line in text[next_start:next_end].splitlines()
        ):
            continue
        found.append(
            StructuralLabelDischarge(
                RULE_CAPTION_LABEL,
                (start + caption.start("n"), start + caption.end("n")),
                (start, start + len(body)),
            )
        )
    return tuple(found)


# -- R9: form codes split after their dash -------------------------------------------
#
# `Form (ABC) Q- 512` and `Form K- 377`: a form code whose extraction put one
# space after the dash. The code needs the cue `Form` or `Forms`, an optional
# parenthesized issuer acronym, a prefix of one to three capitals, the dash and
# exactly one space. Digits that a decimal point, a comma group, `%` or a unit
# word follows are no code. The unsplit code (`Form K-377`) is read by
# `source_completeness` already.


def _form_split_token_pattern() -> re.Pattern[str]:
    from axiom_encode.harness.source_completeness import (
        _RECALL_UNIT_WORD,
        _US_MANUAL_QUANTITY_WORD,
    )

    return re.compile(
        r"(?<![A-Za-z])Forms?[ \t]+(?:\([A-Z]{2,5}\)[ \t]+)?"
        r"[A-Z]{1,3}- (?P<number>[0-9]{1,6})"
        r"(?![0-9]|[.,][0-9]|[ \t]*%"
        rf"|[ \t]+(?:{_RECALL_UNIT_WORD}|{_US_MANUAL_QUANTITY_WORD})(?![A-Za-z]))"
    )


_FORM_CODE = (
    r"(?P<code>[A-Z]{1,5}-(?P<number>[0-9]{1,6})[A-Z]?)(?!\w|[-–./,][0-9A-Za-z])"
)
_NAMED_FORM_CODE = re.compile(
    rf"(?<![A-Za-z])Forms?[ \t]+(?:\([A-Z]{{2,5}}\)[ \t]+)?{_FORM_CODE}"
)
_REPEATED_FORM_CODE = re.compile(rf"(?<![\w.,/$¢£€%&+=×*#§-]){_FORM_CODE}")


def labelled_form_repeat_discharges(text: str) -> tuple[StructuralLabelDischarge, ...]:
    """The bare repeats of each code that the unit names with the word `Form`."""

    from axiom_encode.harness.source_completeness import _us_locator_is_bound

    named = {match["code"] for match in _NAMED_FORM_CODE.finditer(text)}
    return tuple(
        StructuralLabelDischarge(
            RULE_LABELLED_FORM_REPEAT, match.span("number"), match.span()
        )
        for match in _REPEATED_FORM_CODE.finditer(text)
        if match["code"] in named
        and not _us_locator_is_bound(text, match.start(), match.end("number"))
    )


def form_split_token_discharges(text: str) -> tuple[StructuralLabelDischarge, ...]:
    return tuple(
        StructuralLabelDischarge(
            RULE_FORM_SPLIT_TOKEN, match.span("number"), match.span()
        )
        for match in _form_split_token_pattern().finditer(text)
    )


# -- digit joiner records --------------------------------------------------------

_DIGIT_JOINER_DASHES = "-\u2010\u2011\u2012\u2013\u2212"


def digit_joiner_records(
    source_text: str, spans: Iterable[tuple[int, int] | None]
) -> tuple[dict[str, Any], ...]:
    """Records of the occurrences that follow a dash between two digit groups.

    The tokenizer (`_blank_orphaned_digit_joiners`) never reads such a dash as
    a minus sign; each occurrence it applies to is recorded for audit, with
    the dash and the digit group before it as the matched span.
    """

    records = []
    for span in spans:
        if span is None:
            continue
        start, end = span
        if not (
            2 <= start < len(source_text)
            and source_text[start - 1] in _DIGIT_JOINER_DASHES
            and source_text[start - 2].isdigit()
            and source_text[start].isdigit()
        ):
            continue
        left = start - 2
        while left > 0 and source_text[left - 1].isdigit():
            left -= 1
        records.append(
            {
                "rule": RULE_DIGIT_JOINER,
                "span": [start, end],
                "matched": [left, end],
                "text": source_text[left:end],
            }
        )
    return tuple(records)


# -- entry point ---------------------------------------------------------------


def structural_label_discharges(
    source_text: str,
    *,
    corpus_citation_path: str,
) -> tuple[StructuralLabelDischarge, ...]:
    """Every proven structural label of a US unit, in source order.

    ``source_text`` is the stripped authoritative text; spans are positions in
    it. Units outside the US have none.
    """

    if not _is_us(corpus_citation_path):
        return ()
    section_labels = section_label_discharges(
        source_text, corpus_citation_path=corpus_citation_path
    )
    ordinals = [
        *list_ordinal_discharges(source_text),
        *inline_list_ordinal_discharges(
            source_text, corpus_citation_path=corpus_citation_path
        ),
        *sentence_enumeration_discharges(source_text, section_labels=section_labels),
    ]
    # A label that one of these rules discharges keeps that rule's record.
    covered = {item.span for item in ordinals}
    for item in whole_run_ordinal_discharges(source_text):
        if item.span not in covered:
            covered.add(item.span)
            ordinals.append(item)
    for digits, label in paragraph_run_labels(
        source_text, corpus_citation_path=corpus_citation_path
    ):
        if digits not in covered:
            covered.add(digits)
            ordinals.append(StructuralLabelDischarge(RULE_PARAGRAPH_RUN, digits, label))
    found = [
        *ordinals,
        *(
            StructuralLabelDischarge(RULE_ENGLISH_ARTICLE, span, span, whole=True)
            for span in english_article_spans(source_text)
        ),
        *(
            StructuralLabelDischarge(rule, span, matched)
            for rule, span, matched in citation_and_address_spans(
                source_text, corpus_citation_path=corpus_citation_path
            )
        ),
        *(
            StructuralLabelDischarge(rule, span, matched)
            for rule, span, matched in reference_number_spans(
                source_text, corpus_citation_path=corpus_citation_path
            )
        ),
        *(
            StructuralLabelDischarge(rule, span, matched)
            for rule, span, matched in page_reference_spans(
                source_text, corpus_citation_path=corpus_citation_path
            )
        ),
        *(
            StructuralLabelDischarge(rule, span, matched)
            for rule, span, matched in rhode_island_rule_spans(
                source_text, corpus_citation_path=corpus_citation_path
            )
        ),
        *(
            StructuralLabelDischarge(rule, span, matched)
            for rule, span, matched in old_amount_spans(
                source_text, corpus_citation_path=corpus_citation_path
            )
        ),
        *(
            StructuralLabelDischarge(rule, span, matched)
            for rule, span, matched in maryland_regulation_spans(
                source_text, corpus_citation_path=corpus_citation_path
            )
        ),
        *(
            StructuralLabelDischarge(rule, span, matched)
            for rule, span, matched in hawaii_rule_spans(
                source_text, corpus_citation_path=corpus_citation_path
            )
        ),
        *(
            StructuralLabelDischarge(rule, span, matched)
            for rule, span, matched in california_letter_spans(
                source_text, corpus_citation_path=corpus_citation_path
            )
        ),
        *register_history_discharges(
            source_text, corpus_citation_path=corpus_citation_path
        ),
        *history_block_discharges(
            source_text, corpus_citation_path=corpus_citation_path
        ),
        *us_code_discharges(source_text, corpus_citation_path=corpus_citation_path),
        *section_labels,
        *footnote_marker_discharges(source_text),
        *caption_label_discharges(source_text),
        *form_split_token_discharges(source_text),
        *labelled_form_repeat_discharges(source_text),
        *running_header_discharges(
            source_text, corpus_citation_path=corpus_citation_path
        ),
    ]
    return tuple(sorted(found, key=lambda item: (item.span, item.rule)))
