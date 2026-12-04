"""Numbers of the source that the encoder declares as locators, not values.

Complete-source numeric recall demands every number of the source unit
(`complete-source-unit:numeric-recall/value-unnamed`, and the positional
occurrence count of the encode eval). Some numbers are document furniture: a
section heading, a list marker, a citation, a register history line, a form,
page or telephone number. Text shapes for each State's furniture do not scale
(#2431, #2434), so a candidate may claim such a number instead:

    module:
      locator_numbers:
        - value: '21'
          role: register_citation
          excerpt: 21 ZZ Reg. 340
          reason: register history line   # optional

The claim does not choose its own context. ``value`` and ``excerpt`` only
select one occurrence: the excerpt matches exactly one place of the unit's
source text, and the value is exactly one COMPLETE numeric token of the
source inside it (the token's boundaries are read in the whole source, so
`2` never selects the `2` of `2026`). Every other check reads the context
unit that the validator derives itself (:func:`context_unit`): the sentence
that holds the number, inside its line, where a line that continues an open
sentence (the line before ends in a lower-case word or a comma, or the next
line starts lower case) is joined to it.

A declaration is confirmed only when all of these hold:

1. Form: the closed key set, ``value`` as written (digits, at most one
   decimal part), ``role`` from :data:`ROLES`, an excerpt of
   :data:`MIN_EXCERPT_CHARS` to :data:`MAX_EXCERPT_CHARS` characters.
2. The occurrence: as above; the context unit has at most
   :data:`MAX_UNIT_CHARS` characters.
3. Quantity guard: the number is not bound as a quantity
   (``_us_locator_is_bound``: currency, sign, operator, dash before it;
   percent, unit or quantity word after it). Except for a list marker, the
   whole unit holds no currency sign, percent sign or money or percent word,
   and no policy predicate (``_POLICY_PREDICATE``: maximum, limit, cap, at
   least, no more than, is required, must, shall, comparison words).
4. Back reference: neither the unit nor the next sentence refers back to a
   number (``_BACK_REFERENCE``: "this number", "the number above", "shown
   above", "the number of this section", "this limit", ...).
5. The role's structure, read on the whole unit (``_ROLE_STRUCTURE``):

   - ``section_heading``: the unit is a heading: no finite verb from a closed
     list, no sentence end, no quantity word, at most
     :data:`MAX_HEADING_CHARS` characters; before the number only heading
     labels (capital words, dashes, numbers, `Section`, `§`, ...); after it
     a capitalised title word.
   - ``list_marker``: the unit starts with the marker (`N.`, `N)` or `(N)`)
     and a capitalised item, and the source has a sibling item `N-1` or
     `N+1` of the same style at the start of a line or sentence.
   - ``page_number``: the unit is its own line and holds only the number,
     other numbers and the words `Page`, `of`, `Pg.`, `p.`.
   - ``register_citation``: the number is the volume or page of a complete
     register citation `<vol> [abbrev] Reg.|Register|FR <page>`.
   - ``legal_citation``: a citation word or symbol (section, §, CFR, U.S.C.,
     rule, provision, ...) stands next to the number, across connectors and
     other cited numbers; an upper-case code (`ZZSM 1042.2`) counts only for
     a dotted section number.
   - ``form_identifier``: the number is attached to a form label (`Form`,
     `Schedule`, `Worksheet`, `Publication`, optional `No.`) or joined by a
     hyphen to an upper-case series (`XYZ- 4410`); a count of forms is not.
   - ``contact_number``: the number is part of one complete telephone
     number in a unit with a contact word; a parenthesised number after it
     belongs to it only when it spells the number's letters on a telephone
     keypad.

6. Same value: every other demanded occurrence of the same value that no
   confirmed declaration claims is matched by a named value of the module.
7. Bounds: at most :data:`MAX_DECLARATIONS` declarations, at most
   :data:`MAX_DECLARED_SHARE` of the unit's numbers (never fewer than
   :data:`MIN_SHARE_LIMIT`), one declaration per occurrence.

Everything else is rejected, with a reason. Evaluation is linear in the
source length: each check reads one bounded unit, the same-value test reads
an index built once, and a module without declarations costs one substring
test.

Mode (:data:`LOCATOR_NUMBER_MODE`, read at call time): ``off`` reads
nothing; ``report`` (default) changes no verdict and records the decisions in
``details["locator_number_report"]``; ``enforce`` releases confirmed
occurrences from both numeric-recall readings, makes each rejected
declaration a blocking finding (:data:`CHECK_DECLARATION_REJECTED`) and puts
:func:`locator_number_review_block` before the module in every reviewer
prompt.
"""

from __future__ import annotations

import bisect
import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Final, Iterable, Mapping, Sequence

import yaml

from ..checks import IssueSubject, ValidationIssue, declare_check
from . import source_completeness as sc

MODE_OFF: Final = "off"
MODE_REPORT: Final = "report"
MODE_ENFORCE: Final = "enforce"
MODES: Final = (MODE_OFF, MODE_REPORT, MODE_ENFORCE)
LOCATOR_NUMBER_MODE: Final[str] = MODE_REPORT

#: The module key that holds the declarations.
DECLARATION_KEY: Final = "locator_numbers"

ROLE_SECTION_HEADING: Final = "section_heading"
ROLE_LIST_MARKER: Final = "list_marker"
ROLE_LEGAL_CITATION: Final = "legal_citation"
ROLE_REGISTER_CITATION: Final = "register_citation"
ROLE_FORM_IDENTIFIER: Final = "form_identifier"
ROLE_PAGE_NUMBER: Final = "page_number"
ROLE_CONTACT_NUMBER: Final = "contact_number"
#: The closed list of roles. A role not listed here is rejected.
ROLES: Final = (
    ROLE_SECTION_HEADING,
    ROLE_LIST_MARKER,
    ROLE_LEGAL_CITATION,
    ROLE_REGISTER_CITATION,
    ROLE_FORM_IDENTIFIER,
    ROLE_PAGE_NUMBER,
    ROLE_CONTACT_NUMBER,
)

MAX_DECLARATIONS: Final = 12
MAX_DECLARED_SHARE: Final = 2 / 3
MIN_SHARE_LIMIT: Final = 4
MIN_EXCERPT_CHARS: Final = 3
MAX_EXCERPT_CHARS: Final = 300
MAX_REASON_CHARS: Final = 300
#: The longest context unit (a sentence, or joined lines) that is read.
MAX_UNIT_CHARS: Final = 400
MAX_HEADING_CHARS: Final = 160
#: The reviewer block's own budget; it stands before the module content.
MAX_REVIEW_BLOCK_CHARS: Final = 4000
_ITEM_KEYS: Final = frozenset({"value", "role", "excerpt", "reason"})
_REQUIRED_KEYS: Final = frozenset({"value", "role", "excerpt"})

STATUS_RELEASE: Final = "would-release"
STATUS_NOT_DEMANDED: Final = "confirmed-not-demanded"
STATUS_REJECTED: Final = "rejected"

_SITE = (
    "axiom_encode/harness/locator_number_declarations.py:"
    "evaluate_locator_number_declarations"
)

CHECK_DECLARATION_REJECTED = declare_check(
    "complete-source-unit:numeric-recall/locator-declaration-rejected",
    title="Declared locator number that the guard does not confirm",
    requires=(
        "Each item of `module.locator_numbers` has only the keys `value`, "
        "`role`, `excerpt` and optional `reason`; `role` is one of "
        + ", ".join(f"`{role}`" for role in ROLES)
        + "; `excerpt` matches exactly one place of the unit's source text "
        "and holds the written `value` once as a complete numeric token; the "
        "line or sentence that holds the number has the role's structure, "
        "binds the number as no quantity, states no policy predicate, and "
        "neither it nor the next sentence refers back to the number; every "
        "other demanded occurrence of the value is named; and the module "
        f"makes at most {MAX_DECLARATIONS} declarations, one per occurrence."
    ),
    why=(
        "A declaration removes a source number from the numeric-recall "
        "demand. A declaration that the text does not support could hide a "
        "real amount, percent, count, age, period or date."
    ),
    fix=(
        "Remove the declaration, or correct its value, excerpt and role. If "
        "the number is a policy value, encode it as a named scalar instead."
    ),
    cause="encoder_output",
    gate="ci",
    site=_SITE,
)

_DECLARED_VALUE = re.compile(r"[0-9]{1,7}(?:\.[0-9]{1,4})?")
_WHITE = re.compile(r"\s+")


@dataclass(frozen=True)
class LocatorNumberDecision:
    """What the validator does with one declaration."""

    index: int
    value: str
    role: str
    status: str
    reason: str = ""
    #: Positions of the declared number in the stripped source text.
    span: tuple[int, int] | None = None
    #: The context unit the validator read (source text; never in a report).
    context: str = ""

    def record(self) -> dict[str, Any]:
        record: dict[str, Any] = {
            "index": self.index,
            "value": self.value,
            "role": self.role,
            "status": self.status,
        }
        if self.reason:
            record["reason"] = self.reason
        if self.span is not None:
            record["source_span"] = f"{self.span[0]}:{self.span[1]}"
        return record


@dataclass(frozen=True)
class LocatorNumberEvaluation:
    """All decisions of one candidate, in declaration order."""

    declared: bool
    decisions: tuple[LocatorNumberDecision, ...] = ()
    unit_reason: str = ""
    #: SHA-256 of the module text that was evaluated.
    content_sha256: str = ""
    extra: Mapping[str, Any] = field(default_factory=dict)

    @property
    def released_spans(self) -> tuple[tuple[int, int], ...]:
        return tuple(
            decision.span
            for decision in self.decisions
            if decision.status == STATUS_RELEASE and decision.span is not None
        )

    @property
    def rejected(self) -> tuple[LocatorNumberDecision, ...]:
        return tuple(
            decision
            for decision in self.decisions
            if decision.status == STATUS_REJECTED
        )

    def report(self) -> dict[str, Any]:
        """The bounded JSON record of the CI result (no source text)."""

        counts = Counter(decision.status for decision in self.decisions)
        report: dict[str, Any] = {
            "mode": locator_number_mode(),
            "declarations": len(self.decisions),
            "would_release": counts[STATUS_RELEASE],
            "confirmed_not_demanded": counts[STATUS_NOT_DEMANDED],
            "rejected": counts[STATUS_REJECTED],
            "decisions": [decision.record() for decision in self.decisions],
        }
        if self.unit_reason:
            report["unit_reason"] = self.unit_reason
        report.update(self.extra)
        return report


def locator_number_mode() -> str:
    """The current mode; an unknown value counts as ``off``."""

    return LOCATOR_NUMBER_MODE if LOCATOR_NUMBER_MODE in MODES else MODE_OFF


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def locator_number_declarations(content: str) -> list[Any] | None:
    """The raw `module.locator_numbers` value, or None when absent.

    A module whose text does not contain the key costs one substring test.
    """

    if DECLARATION_KEY not in content:
        return None
    try:
        payload = yaml.safe_load(content)
    except (yaml.YAMLError, TypeError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    module = payload.get("module")
    if not isinstance(module, dict) or DECLARATION_KEY not in module:
        return None
    declarations = module[DECLARATION_KEY]
    return declarations if isinstance(declarations, list) else [declarations]


# ---------------------------------------------------------------------------
# Locating the declared occurrence.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _CollapsedSource:
    """The source with each white-space run as one space, and an origin map."""

    text: str
    collapsed: str
    origins: tuple[int, ...]

    @classmethod
    def of(cls, text: str) -> _CollapsedSource:
        out: list[str] = []
        origins: list[int] = []
        index = 0
        for match in _WHITE.finditer(text):
            out.append(text[index : match.start()])
            origins.extend(range(index, match.start()))
            out.append(" ")
            origins.append(match.start())
            index = match.end()
        out.append(text[index:])
        origins.extend(range(index, len(text)))
        return cls(text, "".join(out), tuple(origins))

    def matches(self, excerpt: str, limit: int = 2) -> list[tuple[int, int]]:
        """Source spans of up to ``limit`` matches (overlaps counted)."""

        needle = _WHITE.sub(" ", excerpt.strip())
        spans: list[tuple[int, int]] = []
        if not needle:
            return spans
        start = self.collapsed.find(needle)
        while start >= 0 and len(spans) < limit:
            end = start + len(needle)
            spans.append((self.origins[start], self.origins[end - 1] + 1))
            start = self.collapsed.find(needle, start + 1)
        return spans


def _complete_tokens(
    text: str, start: int, end: int, value: str
) -> list[tuple[int, int]]:
    """Complete numeric tokens equal to ``value`` inside ``text[start:end]``.

    The boundaries are read in the whole text, not the excerpt: a token that
    continues past the excerpt (`2` of `2026`) is not complete.
    """

    pattern = re.compile(
        rf"(?<![0-9])(?<![0-9][.,]){re.escape(value)}(?![0-9])(?![.,][0-9])"
    )
    spans = []
    for match in pattern.finditer(text, start):
        if match.start() >= end:
            break
        if match.end() <= end:
            spans.append(match.span())
    return spans


# ---------------------------------------------------------------------------
# The context unit.
# ---------------------------------------------------------------------------

_SENTENCE_END = re.compile(r"[.!?:](?=\s+[A-Z0-9(\[“\"'‘§•])")
_ABBREVIATION = re.compile(
    r"(?:\A|(?<=[\s(]))(?:[A-Za-z]|[A-Za-z]\.(?:[A-Za-z]\.)*[A-Za-z]|"
    r"(?i:reg|no|nos|sec|secs|pub|fed|stat|seq|et|al|e\.g|i\.e|mr|ms|mrs|dr|"
    r"st|vs|v|pp|pg|p|art|ch|para|subpara|par|ann|rev|supp|cf|ibid|id|"
    r"jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec|inc|corp|co|dept))\Z"
)
_LABEL_ONLY = re.compile(r"\(?(?:[0-9]{1,3}|[A-Za-z]|[ivxIVX]{1,4})[.)]\)?")


def _line_block(text: str, position: int) -> tuple[int, int]:
    """The line of ``position``, joined with lines that continue its sentence.

    The line before is joined when it ends in a lower-case letter, a comma
    or an opening bracket (blank lines between do not end it); the line after
    is joined when it starts with a lower-case letter. Bounded by
    :data:`MAX_UNIT_CHARS` on each side.
    """

    start = text.rfind("\n", 0, position) + 1
    end = text.find("\n", position)
    end = len(text) if end < 0 else end
    lowest = max(0, position - MAX_UNIT_CHARS)
    while start > lowest:
        previous_end = start - 1
        while previous_end > lowest and text[previous_end - 1] in "\n\r \t":
            previous_end -= 1
        if previous_end <= lowest:
            break
        last = text[previous_end - 1]
        if not (last.islower() or last in ",(["):
            break
        start = text.rfind("\n", lowest, previous_end) + 1
        if start <= lowest:
            start = lowest
            break
    highest = min(len(text), position + MAX_UNIT_CHARS)
    while end < highest:
        following = end
        while following < highest and text[following] in "\n\r \t":
            following += 1
        if following >= highest or not text[following].islower():
            break
        end = text.find("\n", following, highest)
        end = highest if end < 0 else end
    return start, end


def _sentences(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """Sentence spans of ``text[start:end]``.

    A sentence ends at `.`, `!`, `?` or `:` before white space and a capital,
    digit, bracket, quote, `§` or bullet; not after an abbreviation. A list
    label (`2.`, `B.`, `iv.`) before such a break opens the next sentence,
    and a piece that is only a label joins the next one.
    """

    cuts = [start]
    for match in _SENTENCE_END.finditer(text, start, end):
        word_start = max(
            text.rfind(" ", cuts[-1], match.start()),
            text.rfind("\n", cuts[-1], match.start()),
            cuts[-1] - 1,
        )
        word = text[word_start + 1 : match.start()]
        if text[match.start()] == "." and _LABEL_ONLY.fullmatch(word + "."):
            # A list label (`1.`, `B.`, `iv.`) opens the next sentence: cut
            # before the label, not after it.
            if word_start + 1 > cuts[-1]:
                cuts.append(word_start + 1)
            continue
        if text[match.start()] == "." and _ABBREVIATION.search(word):
            continue
        cuts.append(match.end())
    cuts.append(end)
    spans = []
    pending: int | None = None
    for left, right in zip(cuts, cuts[1:]):
        if pending is not None:
            left = pending
            pending = None
        piece = text[left:right].strip()
        if _LABEL_ONLY.fullmatch(piece) and right < end:
            pending = left
            continue
        spans.append((left, right))
    if pending is not None:
        spans.append((pending, end))
    return spans


def _trimmed(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def context_unit(
    text: str, start: int, end: int
) -> tuple[tuple[int, int], tuple[int, int] | None, tuple[int, int]] | None:
    """The unit of the number at ``start:end``, the next sentence, the line block.

    None when the unit is longer than :data:`MAX_UNIT_CHARS`.
    """

    block_start, block_end = _line_block(text, start)
    sentences = _sentences(text, block_start, block_end)
    for index, (left, right) in enumerate(sentences):
        if not (left <= start < right or index == len(sentences) - 1):
            continue
        unit = _trimmed(text, left, max(right, end))
        if unit[1] - unit[0] > MAX_UNIT_CHARS:
            return None
        following: tuple[int, int] | None
        if index + 1 < len(sentences):
            following = _trimmed(text, *sentences[index + 1])
        else:
            after = block_end
            while after < len(text) and text[after].isspace():
                after += 1
            following = None
            if after < len(text):
                next_end = text.find("\n", after)
                next_end = len(text) if next_end < 0 else next_end
                next_sentences = _sentences(
                    text, after, min(next_end, after + MAX_UNIT_CHARS)
                )
                if next_sentences:
                    following = _trimmed(text, *next_sentences[0])
        return unit, following, (block_start, block_end)
    return None


# ---------------------------------------------------------------------------
# Closed word lists.
# ---------------------------------------------------------------------------

_POLICY_PREDICATE = re.compile(
    r"(?i)\b(?:maximum|minimum|limit(?:s|ed|ation)?|caps?|capped|at\s+least|"
    r"at\s+most|no\s+more\s+than|not\s+more\s+than|no\s+less\s+than|"
    r"not\s+less\s+than|more\s+than|less\s+than|fewer\s+than|greater\s+than|"
    r"exceed(?:s|ed|ing)?|not\s+to\s+exceed|up\s+to|(?:is|are)\s+required|"
    r"must|shall|equal\s+to|threshold)\b"
)
_BACK_REFERENCE = re.compile(
    r"(?i)\b(?:(?:this|that|the\s+same)\s+(?:number|figure|limit|amount|value|"
    r"count|cap)|the\s+(?:number|figure|amount|value)\s+(?:above|below|shown|"
    r"stated|listed|given|printed|in\s+th(?:e|is)\s+(?:heading|title|line|"
    r"section))|the\s+number\s+of\s+this\s+(?:section|rule|part|paragraph|"
    r"heading|item|page)|(?:shown|stated|listed|given|printed)\s+above|"
    r"parenthesi[sz]ed)\b"
)
_MONEY_OR_PERCENT = re.compile(
    r"[$¢£€¥%]|(?i:\b(?:dollars?|cents?|percent|per\s*cent|percentage)\b)"
)
_FINITE_VERB = re.compile(
    r"(?i)\b(?:is|are|was|were|be|been|being|has|have|had|will|shall|must|may|"
    r"can|cannot|does|do|did|should|would|could|means|includes|applies|"
    r"receives|requires|provides|states)\b"
)
_HEADING_LABEL = re.compile(
    r"(?:[-–—]?[A-Z][A-Z&/'’]*|[-–—§]|§§|[0-9][0-9A-Za-z.()\-]*|"
    r"(?i:sections?|chapters?|parts?|articles?|rules?|titles?|subchapter))"
)


_TITLE_WORD = re.compile(r"[A-Z][a-z'’&/-]*|of|and|the|for|to|in|on")


def _quantity_free(unit: str) -> str | None:
    if _MONEY_OR_PERCENT.search(unit):
        return "the line or sentence states money or a percent"
    if _POLICY_PREDICATE.search(unit):
        return "the line or sentence states a policy predicate"
    return None


# ---------------------------------------------------------------------------
# Role structures, read on the whole unit. Each returns the identifier span
# that the quantity guard reads, or a rejection reason.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Context:
    text: str
    start: int
    end: int
    unit: tuple[int, int]
    block: tuple[int, int]

    @property
    def unit_text(self) -> str:
        return self.text[self.unit[0] : self.unit[1]]

    def before(self) -> list[str]:
        return self.text[self.unit[0] : self.start].split()

    def after(self) -> list[str]:
        return self.text[self.end : self.unit[1]].split()


def _section_heading(context: _Context) -> tuple[int, int] | str:
    unit = context.unit_text
    if len(unit) > MAX_HEADING_CHARS:
        return "a heading line is at most 160 characters"
    if unit.rstrip()[-1:] in ".!?;" or _FINITE_VERB.search(unit):
        return "a heading has no finite verb and no sentence end"
    if sc._US_LOCATOR_QUANTITY_WORD.search(unit):
        return "the heading holds a quantity, unit, currency or percent word"
    before = context.before()
    if before and not (
        _HEADING_LABEL.fullmatch(before[0])
        and all(
            _HEADING_LABEL.fullmatch(token) or _TITLE_WORD.fullmatch(token)
            for token in before
        )
    ):
        return (
            "a heading line starts with a heading label or the number, and "
            "holds only labels, numbers and title words before it"
        )
    after = context.after()
    if not after or not (after[0][0].isupper() or after[0][0] == "["):
        return "a heading number is followed by a capitalised title"
    return (context.start, context.end)


def _list_style(text: str, start: int, end: int) -> tuple[str, str] | None:
    if start > 0 and text[start - 1] == "(" and text[end : end + 1] == ")":
        return "(", ")"
    if text[end : end + 1] in (".", ")"):
        return "", text[end]
    return None


def _list_marker(context: _Context) -> tuple[int, int] | str:
    text, start, end = context.text, context.start, context.end
    number = text[start:end]
    if not re.fullmatch(r"[1-9][0-9]{0,2}", number):
        return "a list marker is a whole number of one to three digits"
    style = _list_style(text, start, end)
    if style is None:
        return "a list marker is written `N.`, `N)` or `(N)`"
    label_start = start - len(style[0])
    label_end = end + 1
    if label_start != context.unit[0]:
        return "a list marker opens its line or sentence"
    if not re.match(r"[ \t]+[A-Z(“\"‘']", text[label_end : label_end + 3]):
        return "a list marker is followed by an item with a capital letter"
    value = int(number)
    siblings = [str(sibling) for sibling in (value - 1, value + 1) if sibling > 0]
    sibling = re.compile(
        r"(?:\A|\n|[.!?:;][ \t]+)[ \t]*"
        + re.escape(style[0])
        + "(?:"
        + "|".join(siblings)
        + ")"
        + re.escape(style[1])
        + r"[ \t]+[A-Z(“\"‘']"
    )
    if not sibling.search(text):
        return "a list marker has a sibling item N-1 or N+1 of the same style"
    return (start, end)


_PAGE_WORDS = frozenset({"page", "pg.", "p.", "of", "-", "–", "—"})


def _page_number(context: _Context) -> tuple[int, int] | str:
    if context.unit != _trimmed(context.text, *context.block):
        return "a page number stands on its own line"
    tokens = context.unit_text.split()
    if not all(
        token.casefold() in _PAGE_WORDS or re.fullmatch(r"[0-9]{1,4}", token)
        for token in tokens
    ):
        return "a page-number line holds only numbers and `Page`, `of`, `p.`"
    return (context.start, context.end)


_REGISTER = re.compile(
    r"(?<![\w.])(?P<volume>[0-9]{1,4})[ \t]+(?:[A-Z][A-Za-z.]{0,10}[ \t]+){0,2}"
    r"(?:Reg\.|Register|FR)[ \t]+(?P<page>[0-9]{1,6})(?![0-9])"
)


def _register_citation(context: _Context) -> tuple[int, int] | str:
    for match in _REGISTER.finditer(context.text, *context.unit):
        if (context.start, context.end) in (match.span("volume"), match.span("page")):
            return (context.start, context.end)
    return "a register citation is `<volume> [abbrev] Reg.|Register|FR <page>`"


_CITATION_WORDS = frozenset(
    word.casefold()
    for word in (
        "§",
        "§§",
        "section",
        "sections",
        "sec.",
        "secs.",
        "subsection",
        "subsections",
        "paragraph",
        "paragraphs",
        "subparagraph",
        "chapter",
        "chapters",
        "part",
        "parts",
        "title",
        "titles",
        "article",
        "articles",
        "rule",
        "rules",
        "regulation",
        "regulations",
        "provision",
        "provisions",
        "u.s.c.",
        "usc",
        "c.f.r.",
        "cfr",
        "stat.",
        "code",
    )
)
_CITATION_AFTER = frozenset(
    word.casefold() for word in ("U.S.C.", "USC", "C.F.R.", "CFR", "Stat.", "§", "§§")
)
_CITATION_CONNECTORS = frozenset(
    {"or", "and", "to", "through", "of", "the", "under", "in", "&", "-", "–"}
)
_OUTLINE_NUMBER = re.compile(r"[0-9][0-9A-Za-z.()\-]*")
_ACRONYM = re.compile(r"[A-Z]{2,6}")


def _bare(token: str) -> str:
    return token.strip(",;:[]").casefold()


def _legal_citation(context: _Context) -> tuple[int, int] | str:
    after = context.after()
    if after and _bare(after[0]) in _CITATION_AFTER:
        return (context.start, context.end)
    dotted = "." in context.text[context.start : context.end]
    for token in list(reversed(context.before()))[:6]:
        bare = _bare(token)
        if not bare:
            continue
        if bare in _CITATION_WORDS or (
            dotted and _ACRONYM.fullmatch(token.strip(",;:[]"))
        ):
            return (context.start, context.end)
        if bare in _CITATION_CONNECTORS or _OUTLINE_NUMBER.fullmatch(bare):
            continue
        break
    return (
        "a cited number stands next to a citation word or symbol (section, "
        "§, CFR, U.S.C., ...), or a dotted section number after an "
        "upper-case code"
    )


_FORM_LABEL = re.compile(
    r"(?:(?<![A-Za-z])(?:Forms?|Schedule|Worksheet|Publication|Pub\.)"
    r"[ \t]+(?:No\.[ \t]*)?|(?<![\w-])[A-Z]{2,6}-[ \t]?)\Z"
)


def _form_identifier(context: _Context) -> tuple[int, int] | str:
    label = _FORM_LABEL.search(
        context.text, max(context.unit[0], context.start - 24), context.start
    )
    if label is None:
        return (
            "a form number is attached to a form label (Form, Schedule, ...) "
            "or by a hyphen to an upper-case series"
        )
    return (label.start(), context.end)


_PHONE = re.compile(
    r"(?<![\w$])(?:1[-. ])?(?:\([0-9]{3}\)[ ]?|[0-9]{3}[-.])"
    r"[0-9A-Z]{3}[-.](?P<line>[0-9A-Z]{4})(?![\w-])"
    r"(?:[ ]\((?P<spelled>[0-9]{4})\))?"
)
_KEYPAD = {
    letter: str(digit)
    for digit, letters in (
        (2, "ABC"),
        (3, "DEF"),
        (4, "GHI"),
        (5, "JKL"),
        (6, "MNO"),
        (7, "PQRS"),
        (8, "TUV"),
        (9, "WXYZ"),
    )
    for letter in letters
}
_CONTACT_WORD = re.compile(
    r"(?i)\b(?:call|phone|telephone|tel\.|tty|tdd|hotline|helpline|toll[- ]free|"
    r"fax|contact)\b"
)


def _contact_number(context: _Context) -> tuple[int, int] | str:
    for match in _PHONE.finditer(context.text, *context.unit):
        end = match.end()
        spelled = match["spelled"]
        if spelled is not None:
            line = match["line"]
            if not (line.isalpha() and "".join(_KEYPAD[c] for c in line) == spelled):
                end = match.start("spelled") - 2
        if match.start() <= context.start and context.end <= end:
            if not _CONTACT_WORD.search(context.unit_text):
                return "a telephone number follows a contact word (call, phone, ...)"
            return (match.start(), end)
    return "a contact number is part of one complete telephone number"


_ROLE_STRUCTURE: Final[Mapping[str, Callable[[_Context], tuple[int, int] | str]]] = {
    ROLE_SECTION_HEADING: _section_heading,
    ROLE_LIST_MARKER: _list_marker,
    ROLE_LEGAL_CITATION: _legal_citation,
    ROLE_REGISTER_CITATION: _register_citation,
    ROLE_FORM_IDENTIFIER: _form_identifier,
    ROLE_PAGE_NUMBER: _page_number,
    ROLE_CONTACT_NUMBER: _contact_number,
}


# ---------------------------------------------------------------------------
# Evaluation.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Located:
    index: int
    value: str
    role: str
    span: tuple[int, int]
    context: str

    def decision(self, status: str, reason: str = "") -> LocatorNumberDecision:
        return LocatorNumberDecision(
            self.index, self.value, self.role, status, reason, self.span, self.context
        )


def _item_label(item: Any) -> tuple[str, str]:
    if not isinstance(item, Mapping):
        return "", ""
    value = item.get("value")
    role = item.get("role")
    return (
        str(value)[:16] if isinstance(value, (str, int, float)) else "",
        str(role)[:40] if isinstance(role, str) else "",
    )


def _value_key(value: float) -> float:
    return round(float(value), 9)


class _DemandIndex:
    """Demanded occurrences, sorted by start, for logarithmic lookups."""

    def __init__(self, occurrences: Iterable[Any]) -> None:
        ordered = sorted(
            (item.start, item.end, _value_key(item.value)) for item in occurrences
        )
        self.starts = [start for start, _end, _value in ordered]
        self.items = ordered
        self.counts = Counter(value for _start, _end, value in ordered)

    def find(self, span: tuple[int, int]) -> tuple[int, int, float] | None:
        """The demanded occurrence that overlaps ``span``, if any."""

        position = bisect.bisect_right(self.starts, span[0])
        for index in (position - 1, position):
            if 0 <= index < len(self.items):
                start, end, value = self.items[index]
                if start < span[1] and span[0] < end:
                    return self.items[index]
        return None


def _locate(
    index: int, item: Any, source: _CollapsedSource
) -> _Located | LocatorNumberDecision:
    """Steps 1 to 5 of the module docstring for one declaration."""

    value, role = _item_label(item)

    def reject(
        reason: str, span: tuple[int, int] | None = None, context: str = ""
    ) -> LocatorNumberDecision:
        return LocatorNumberDecision(
            index, value, role, STATUS_REJECTED, reason, span, context
        )

    if not isinstance(item, Mapping):
        return reject("a declaration is a mapping")
    keys = set(item)
    if not _REQUIRED_KEYS <= keys or not keys <= _ITEM_KEYS:
        return reject("keys are `value`, `role`, `excerpt` and optional `reason`")
    written = item["value"]
    if not isinstance(written, str) or not _DECLARED_VALUE.fullmatch(written):
        return reject(
            "`value` is the number as written, quoted, such as '21' or '1042.2'"
        )
    if role not in ROLES or item["role"] != role:
        return reject("`role` is not in the closed list")
    excerpt = item["excerpt"]
    if not isinstance(excerpt, str) or not (
        MIN_EXCERPT_CHARS <= len(excerpt.strip()) <= MAX_EXCERPT_CHARS
    ):
        return reject(
            f"`excerpt` is a string of {MIN_EXCERPT_CHARS} to "
            f"{MAX_EXCERPT_CHARS} characters"
        )
    reason = item.get("reason")
    if reason is not None and not (
        isinstance(reason, str) and len(reason) <= MAX_REASON_CHARS
    ):
        return reject(f"`reason` is a string of at most {MAX_REASON_CHARS} characters")
    matches = source.matches(excerpt)
    if len(matches) != 1:
        return reject(
            "the excerpt matches no place of the source"
            if not matches
            else "the excerpt matches more than one place of the source"
        )
    text = source.text
    tokens = _complete_tokens(text, *matches[0], written)
    if len(tokens) != 1:
        return reject(
            "the value is not a complete number of the source in the excerpt"
            if not tokens
            else "the value occurs more than once in the excerpt"
        )
    start, end = tokens[0]
    located = context_unit(text, start, end)
    if located is None:
        return reject("the line or sentence of the number is too long", (start, end))
    unit, following, block = located
    context = _Context(text, start, end, unit, block)
    unit_text = context.unit_text
    if role != ROLE_LIST_MARKER:
        problem = _quantity_free(unit_text)
        if problem is not None:
            return reject(problem, (start, end), unit_text)
    if _BACK_REFERENCE.search(unit_text) or (
        following is not None
        and _BACK_REFERENCE.search(text[following[0] : following[1]])
    ):
        return reject(
            "the line, sentence or next sentence refers back to a number",
            (start, end),
            unit_text,
        )
    structure = _ROLE_STRUCTURE[role](context)
    if isinstance(structure, str):
        return reject(structure, (start, end), unit_text)
    if sc._us_locator_is_bound(text, *structure):
        return reject("the number is bound as a quantity", (start, end), unit_text)
    return _Located(index, value, role, (start, end), unit_text)


def _all_rejected(raw: Sequence[Any], reason: str, sha: str) -> LocatorNumberEvaluation:
    decisions = []
    for index, item in enumerate(raw[:MAX_DECLARATIONS]):
        value, role = _item_label(item)
        decisions.append(
            LocatorNumberDecision(index, value, role, STATUS_REJECTED, "too-many")
        )
    return LocatorNumberEvaluation(
        declared=True,
        decisions=tuple(decisions),
        unit_reason=reason,
        content_sha256=sha,
    )


def evaluate_locator_number_declarations(
    content: str,
    source_text: str,
    *,
    extract_numeric_occurrences: Callable[[str], Iterable[Any]],
    named_values: Sequence[float] = (),
    demanded_occurrences: Sequence[Any] | None = None,
) -> LocatorNumberEvaluation:
    """Decide every declaration of ``content`` against ``source_text``.

    ``source_text`` is the stripped unit text that numeric recall reads, and
    every span is a position in it. ``named_values`` are the numeric values
    the module names (with multiplicity). ``demanded_occurrences`` are the
    occurrences numeric recall demands (``start``, ``end``, ``value``); with
    None, every tokenizer occurrence counts as demanded.
    """

    raw = locator_number_declarations(content)
    sha = _sha256(content)
    if raw is None:
        return LocatorNumberEvaluation(declared=False, content_sha256=sha)
    if len(raw) > MAX_DECLARATIONS:
        return _all_rejected(
            raw, f"{len(raw)} declarations; at most {MAX_DECLARATIONS} are allowed", sha
        )
    occurrences = tuple(extract_numeric_occurrences(source_text))
    share_limit = max(MIN_SHARE_LIMIT, math.ceil(MAX_DECLARED_SHARE * len(occurrences)))
    if len(raw) > share_limit:
        return _all_rejected(
            raw,
            f"{len(raw)} declarations for {len(occurrences)} numbers of the unit; "
            f"at most {share_limit} are allowed",
            sha,
        )
    source = _CollapsedSource.of(source_text)
    demand = _DemandIndex(
        demanded_occurrences if demanded_occurrences is not None else occurrences
    )
    named = Counter(_value_key(value) for value in named_values)
    claimed_demand: Counter[float] = Counter()
    claimed_spans: set[tuple[int, int]] = set()
    entries: list[_Located | LocatorNumberDecision] = []
    for index, item in enumerate(raw):
        entry = _locate(index, item, source)
        if isinstance(entry, _Located):
            if entry.span in claimed_spans:
                entry = entry.decision(
                    STATUS_REJECTED, "another declaration claims the same occurrence"
                )
            else:
                claimed_spans.add(entry.span)
                hit = demand.find(entry.span)
                if hit is not None:
                    claimed_demand[hit[2]] += 1
        entries.append(entry)
    decisions: list[LocatorNumberDecision] = []
    for entry in entries:
        if isinstance(entry, LocatorNumberDecision):
            decisions.append(entry)
            continue
        key = _value_key(float(entry.value))
        if demand.counts[key] - claimed_demand[key] > named[key]:
            decisions.append(
                entry.decision(
                    STATUS_REJECTED,
                    "another demanded occurrence of the same value is not encoded",
                )
            )
        elif demand.find(entry.span) is None:
            decisions.append(
                entry.decision(
                    STATUS_NOT_DEMANDED,
                    "numeric recall does not demand this occurrence",
                )
            )
        else:
            decisions.append(entry.decision(STATUS_RELEASE))
    return LocatorNumberEvaluation(
        declared=True, decisions=tuple(decisions), content_sha256=sha
    )


def locator_number_issues(
    evaluation: LocatorNumberEvaluation, *, corpus_citation_path: str
) -> list[ValidationIssue]:
    """One blocking finding per rejected declaration (enforce mode only)."""

    issues = []
    for decision in evaluation.rejected:
        found = decision.reason or evaluation.unit_reason
        issues.append(
            ValidationIssue(
                "[complete-source-unit:numeric-recall] Declared locator number "
                f"{decision.value or '?'} (`module.{DECLARATION_KEY}"
                f"[{decision.index}]`, role {decision.role or '?'}) is not "
                f"confirmed: {found}. Remove the declaration or correct it; "
                "encode a policy value as a named scalar.",
                check=CHECK_DECLARATION_REJECTED,
                subject=IssueSubject(
                    citation=corpus_citation_path or None,
                    field=f"module.{DECLARATION_KEY}[{decision.index}]",
                    span=(
                        f"{decision.span[0]}:{decision.span[1]}"
                        if decision.span is not None
                        else None
                    ),
                ),
                expected="a confirmed locator declaration",
                found=found,
            )
        )
    return issues


#: Instruction to every reviewer (enforce mode only).
REVIEW_INSTRUCTION: Final = (
    "## Declared locator numbers (check these first)\n"
    "The module declares the source numbers below as locators (headings, list "
    "markers, citations, register lines, form, page or telephone numbers), "
    "not policy values, and numeric recall no longer demands them. Each line "
    "gives the number and the source line or sentence the validator read. "
    "Challenge each one: is this number, at this place, an amount, rate, "
    "percent, count, age, period, date, threshold or limit, or does any "
    "sentence of the source give it such a role? If so, report a blocking "
    "issue that names the value."
)


def locator_number_review_block(
    evaluation: LocatorNumberEvaluation | None, content: str
) -> str:
    """The reviewer block for the confirmed declarations of ``content``.

    Empty unless the mode is enforce, the evaluation is of exactly this
    module text, and a declaration is confirmed. Bounded by
    :data:`MAX_REVIEW_BLOCK_CHARS`; a declaration that does not fit is
    counted and makes the block say so.
    """

    if (
        locator_number_mode() != MODE_ENFORCE
        or evaluation is None
        or not evaluation.declared
        or evaluation.content_sha256 != _sha256(content)
    ):
        return ""
    confirmed = [
        decision
        for decision in evaluation.decisions
        if decision.status in (STATUS_RELEASE, STATUS_NOT_DEMANDED)
    ]
    if not confirmed:
        return ""
    lines = [REVIEW_INSTRUCTION]
    size = len(REVIEW_INSTRUCTION)
    left_out = 0
    for decision in confirmed:
        unit = _WHITE.sub(" ", decision.context).strip()
        line = f"- value {decision.value!r}, role {decision.role}, source: {unit!r}"
        if size + len(line) + 1 > MAX_REVIEW_BLOCK_CHARS - 120:
            left_out += 1
            continue
        lines.append(line)
        size += len(line) + 1
    if left_out:
        lines.append(
            f"- {left_out} more confirmed declaration(s) did not fit; report a "
            "blocking issue: the declarations cannot be reviewed."
        )
    return "\n".join(lines)
