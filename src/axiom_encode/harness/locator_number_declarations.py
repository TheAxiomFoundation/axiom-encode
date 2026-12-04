"""Numbers of the source that the encoder declares as locators, not values.

Complete-source numeric recall demands every number of the source unit
(`complete-source-unit:numeric-recall/value-unnamed`, and the positional
occurrence count of the encode eval). Some numbers of a unit are document
furniture: a section heading, a list marker, a citation, a register history
line, a form number, a page number or a telephone number. Text shapes for
each State's furniture do not scale (#2431, #2434), so a candidate may claim
such a number instead, in `module.locator_numbers`:

    module:
      locator_numbers:
        - value: '21'
          role: register_citation
          excerpt: 21 ZZ Reg. 340 (03/01/18)
          reason: register history line of the unit   # optional

The claim is visible in the module (and to the reviewer), and the validator
accepts it only when a generic guard agrees. A declaration is confirmed when
all of these hold:

1. It is well formed: the closed key set, `value` as written (ASCII digits
   with at most one decimal part), `role` from :data:`ROLES`, and `excerpt` of
   :data:`MIN_EXCERPT_CHARS` to :data:`MAX_EXCERPT_CHARS` characters.
2. The excerpt matches exactly one position of the unit's source text (white
   space runs compare equal), and the written value occurs exactly once in
   that match as a whole number. That occurrence is the declared one.
3. The number is not bound as a quantity: `_us_locator_is_bound` of #2431 on
   the role's identifier span (no currency, sign, operator or dash before it;
   no percent, unit or quantity word after it; not part of a longer number).
4. The role's own structure holds (see ``_ROLE_STRUCTURE``). The structures
   are jurisdiction neutral: they read line starts, punctuation, capital
   letters and a few closed English word lists, never a State's layout.
5. No other occurrence of the same value that numeric recall demands is
   bound as a quantity, unless the candidate names that value at least as
   often as such bound occurrences exist (the real value is encoded). The
   digits of another confirmed declaration's identifier (one telephone
   number) are not "other" occurrences.
6. The candidate makes at most :data:`MAX_DECLARATIONS` declarations, and no
   two declarations claim the same occurrence.

Everything else is rejected, with a reason. A confirmed declaration of an
occurrence that numeric recall demands would be released; a confirmed one
that recall does not demand releases nothing.

Mode (:data:`LOCATOR_NUMBER_MODE`, read at call time):

``off``
    Declarations are not read.
``report`` (default)
    No verdict changes. The CI result records, in
    ``details["locator_number_report"]``, what each declaration would do.
``enforce``
    A confirmed declaration removes its occurrence from both numeric-recall
    readings; a rejected declaration is a blocking CI finding
    (:data:`CHECK_DECLARATION_REJECTED`); the generalist reviewer is asked to
    challenge every confirmed declaration
    (:func:`locator_number_review_context_from_report`).

The text shapes of #2431 stay as they are. This module adds no shape: a
number is released here only when the candidate claims it and the guard
agrees.
"""

from __future__ import annotations

import bisect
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

#: Per-unit bounds. More declarations reject all of them: at most
#: :data:`MAX_DECLARATIONS`, and at most :data:`MAX_DECLARED_SHARE` of the
#: unit's numeric occurrences (never fewer than :data:`MIN_SHARE_LIMIT`; many
#: units hold one number only, their register line or heading).
MAX_DECLARATIONS: Final = 12
MAX_DECLARED_SHARE: Final = 2 / 3
MIN_SHARE_LIMIT: Final = 4
MIN_EXCERPT_CHARS: Final = 3
MAX_EXCERPT_CHARS: Final = 300
MAX_REASON_CHARS: Final = 300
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
        + "; `excerpt` matches exactly one place of the unit's source text and "
        "contains the written `value` once as a whole number; that number is "
        "not bound as a quantity (currency, sign, percent, unit word); the "
        "role's structure holds at that place; no other occurrence of the "
        "same value is a quantity that the module leaves unnamed; and the "
        f"module makes at most {MAX_DECLARATIONS} declarations, one per "
        "occurrence."
    ),
    why=(
        "A declaration removes a source number from the numeric-recall "
        "demand. A declaration that the text does not support could hide a "
        "real amount, percent, count, age, period or date."
    ),
    fix=(
        "Remove the declaration, or correct its excerpt and role. If the "
        "number is a policy value, encode it as a named scalar instead."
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
    error: str | None = None
    #: The unit-level reason when every declaration is rejected at once.
    unit_reason: str = ""
    extra: Mapping[str, Any] = field(default_factory=dict)

    @property
    def confirmed_spans(self) -> tuple[tuple[int, int], ...]:
        return tuple(
            decision.span
            for decision in self.decisions
            if decision.status in (STATUS_RELEASE, STATUS_NOT_DEMANDED)
            and decision.span is not None
        )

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
        if self.error:
            report["error"] = self.error
        report.update(self.extra)
        return report


def locator_number_mode() -> str:
    """The current mode; an unknown value counts as ``off``."""

    return LOCATOR_NUMBER_MODE if LOCATOR_NUMBER_MODE in MODES else MODE_OFF


def locator_number_declarations(content: str) -> list[Any] | None:
    """The raw `module.locator_numbers` value, or None when absent."""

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


def _collapsed(text: str) -> tuple[str, list[int]]:
    """``text`` with each white-space run as one space, and the origin map."""

    out: list[str] = []
    origins: list[int] = []
    index = 0
    for match in _WHITE.finditer(text):
        for position in range(index, match.start()):
            out.append(text[position])
            origins.append(position)
        out.append(" ")
        origins.append(match.start())
        index = match.end()
    for position in range(index, len(text)):
        out.append(text[position])
        origins.append(position)
    return "".join(out), origins


@dataclass(frozen=True)
class _CollapsedSource:
    text: str
    collapsed: str
    origins: list[int]

    @classmethod
    def of(cls, text: str) -> _CollapsedSource:
        collapsed, origins = _collapsed(text)
        return cls(text, collapsed, origins)

    def matches(self, excerpt: str) -> list[tuple[int, int]]:
        """Source spans of every match of ``excerpt`` (overlaps counted)."""

        needle = _WHITE.sub(" ", excerpt.strip())
        if not needle:
            return []
        spans = []
        start = self.collapsed.find(needle)
        while start >= 0:
            end = start + len(needle)
            spans.append((self.origins[start], self.origins[end - 1] + 1))
            start = self.collapsed.find(needle, start + 1)
        return spans


def _value_spans(text: str, start: int, end: int, value: str) -> list[tuple[int, int]]:
    """Whole-number occurrences of ``value`` as written in ``text[start:end]``."""

    pattern = re.compile(
        rf"(?<![0-9])(?<![0-9][.,]){re.escape(value)}(?![0-9])(?![.,][0-9])"
    )
    return [match.span() for match in pattern.finditer(text, start, end)]


# ---------------------------------------------------------------------------
# Tokens of one line.
# ---------------------------------------------------------------------------


def _line_start(text: str, position: int) -> int:
    return max(text.rfind("\n", 0, position), text.rfind("\r", 0, position)) + 1


def _line_end(text: str, position: int) -> int:
    ends = [
        index
        for index in (text.find("\n", position), text.find("\r", position))
        if index >= 0
    ]
    return min(ends) if ends else len(text)


def _tokens_before(text: str, start: int, limit: int = 8) -> list[str]:
    """Up to ``limit`` white-space tokens before ``start`` on its line, nearest first."""

    line = text[_line_start(text, start) : start]
    return list(reversed(line.split()))[:limit]


def _tokens_after(text: str, end: int, limit: int = 8) -> list[str]:
    """Up to ``limit`` white-space tokens after ``end`` on its line."""

    return text[end : _line_end(text, end)].split()[:limit]


def _opens_line(text: str, start: int) -> bool:
    return not text[_line_start(text, start) : start].strip()


_SENTENCE_PUNCTUATION = ".:;)]"
_DASHES = "-–—"


def _token_allows_label(token: str) -> bool:
    """A preceding token after which a heading number or list marker may stand.

    Sentence or clause punctuation, a number of an outline, a dash, or a word
    with a capital initial (the end of a heading title). A lower-case word
    (``age 18``, ``of 46``, ``than 5``) never allows it.
    """

    if not token:
        return True
    if token[-1] in _SENTENCE_PUNCTUATION:
        return True
    if token in _DASHES or re.fullmatch(r"[0-9][0-9.]*", token):
        return True
    return token[0].isupper() and token[0].isalpha()


_QUANTITY_TITLE = sc._US_LOCATOR_QUANTITY_WORD
#: Words of a heading title read for a quantity, unit, currency or percent
#: word (`250 Hours of ...`, `15 Calendar Days`); later words belong to the
#: title's own sentence.
_TITLE_WORDS_READ = 3


def _title_is_name(tokens: Sequence[str]) -> bool:
    return _QUANTITY_TITLE.search(" ".join(tokens)) is None


# ---------------------------------------------------------------------------
# Role structures. Each returns the identifier span the guard reads, or a
# rejection reason (a string).
# ---------------------------------------------------------------------------


def _section_heading(text: str, start: int, end: int) -> tuple[int, int] | str:
    if text[end : end + 1] not in (" ", "\t"):
        return "a heading number is followed by a space and its title"
    following = _tokens_after(text, end, _TITLE_WORDS_READ)
    if not following or not (following[0][0].isupper() or following[0][0] == "["):
        return "a heading number is followed by a title with a capital letter"
    if not _title_is_name(following):
        return "the heading title holds a quantity, unit, currency or percent word"
    previous = _tokens_before(text, start, 1)
    if previous and not _token_allows_label(previous[0]):
        return "a heading number opens a line, follows punctuation or another heading"
    return (start, end)


_LIST_VALUE = re.compile(r"[1-9][0-9]{0,2}")


def _list_marker(text: str, start: int, end: int) -> tuple[int, int] | str:
    if not _LIST_VALUE.fullmatch(text[start:end]):
        return "a list marker is a whole number of one to three digits"
    enclosed = start > 0 and text[start - 1] == "(" and text[end : end + 1] == ")"
    if enclosed:
        label_start, label_end = start - 1, end + 1
    elif text[end : end + 1] in (".", ")"):
        label_start, label_end = start, end + 1
    else:
        return "a list marker is written `N.`, `N)` or `(N)`"
    if not re.match(r"[ \t]+[A-Z(\"“‘']", text[label_end : label_end + 3]):
        return "a list marker is followed by a space and an item with a capital letter"
    previous = _tokens_before(text, label_start, 1)
    if previous and not _token_allows_label(previous[0]):
        return "a list marker opens a line or follows punctuation or a heading"
    return (start, end)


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
        "subparagraphs",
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


def _legal_citation(text: str, start: int, end: int) -> tuple[int, int] | str:
    following = _tokens_after(text, end, 1)
    if following and _bare(following[0]) in _CITATION_AFTER:
        return (start, end)
    for token in _tokens_before(text, start, 6):
        bare = _bare(token)
        if not bare:
            continue
        if bare in _CITATION_WORDS or _ACRONYM.fullmatch(token.strip(",;:[]")):
            return (start, end)
        if bare in _CITATION_CONNECTORS or _OUTLINE_NUMBER.fullmatch(bare):
            continue
        break
    return (
        "a cited number stands next to a citation word or symbol (section, "
        "§, CFR, U.S.C., ...) or an upper-case code, across other cited numbers"
    )


_REGISTER_WORD = re.compile(r"(?:Reg\.?|Register|FR|Fed\.)[,;]?")
_REGISTER_PART = re.compile(r"[A-Z][A-Za-z.]{0,10}")


def _register_citation(text: str, start: int, end: int) -> tuple[int, int] | str:
    for token in _tokens_after(text, end, 3):
        if _REGISTER_WORD.fullmatch(token):
            return (start, end)
        if not _REGISTER_PART.fullmatch(token):
            break
    previous = _tokens_before(text, start, 1)
    if previous and _REGISTER_WORD.fullmatch(previous[0]):
        return (start, end)
    return "a register citation names a register (`Reg.`, `Register`, `FR`) beside the number"


_FORM_WORDS = frozenset(
    word.casefold()
    for word in (
        "Form",
        "Forms",
        "Schedule",
        "Worksheet",
        "Publication",
        "Pub.",
        "Notice",
        "Memo",
        "Report",
        "Circular",
        "Bulletin",
    )
)
_FORM_AFTER = frozenset({"form", "forms", "return", "returns", "schedule", "worksheet"})
_FORM_SERIES_BEFORE = re.compile(r"(?<![A-Za-z0-9])[A-Z]{2,6}-[ \t]?\Z")


def _form_identifier(text: str, start: int, end: int) -> tuple[int, int] | str:
    series = _FORM_SERIES_BEFORE.search(text, max(0, start - 8), start)
    if series is not None:
        return (series.start(), end)
    previous = [_bare(token) for token in _tokens_before(text, start, 2)]
    if previous and (
        previous[0] in _FORM_WORDS
        or (
            previous[0] in {"no.", "#", "number"}
            and len(previous) == 2
            and previous[1] in _FORM_WORDS
        )
    ):
        return (start, end)
    following = _tokens_after(text, end, 1)
    if following and _bare(following[0]) in _FORM_AFTER:
        return (start, end)
    return (
        "a form number follows a form word (Form, Schedule, ...), is joined "
        "to an upper-case series by a hyphen, or precedes `form` or `return`"
    )


_PAGE_WORDS = frozenset({"page", "pg.", "p.", "pp."})
_PAGE_VALUE = re.compile(r"[1-9][0-9]{0,3}")
_RUNNING_TITLE_WINDOW = 300


def _page_number(text: str, start: int, end: int) -> tuple[int, int] | str:
    if not _PAGE_VALUE.fullmatch(text[start:end]):
        return "a page number is a whole number of one to four digits"
    line = text[_line_start(text, start) : _line_end(text, end)]
    if line.strip() == text[start:end]:
        return (start, end)
    previous = _tokens_before(text, start, 1)
    if previous and _bare(previous[0]) in _PAGE_WORDS:
        return (start, end)
    following = _tokens_after(text, end, 3)
    if len(following) == 3 and all(token[:1].isalpha() for token in following):
        title = " ".join(following)
        window = _WHITE.sub(" ", text[max(0, start - _RUNNING_TITLE_WINDOW) : start])
        if title in window:
            return (start, end)
    return (
        "a page number stands alone on its line, follows `Page`, or sits "
        "between two copies of the page's running title"
    )


_PHONE = re.compile(
    r"(?<![\w$])(?:1[-. ])?(?:\([0-9]{3}\)[ ]?|[0-9]{3}[-.])"
    r"[0-9A-Z]{3}[-.][0-9A-Z]{4}(?![\w-])(?:[ ]\([0-9]{4}\))?"
)
_CONTACT_WORD = re.compile(
    r"(?i)\b(?:call|phone|telephone|tel\.|tty|tdd|hotline|helpline|toll[- ]free|fax|contact)\b"
)
_CONTACT_WINDOW = 120


def _contact_number(text: str, start: int, end: int) -> tuple[int, int] | str:
    line_start = _line_start(text, start)
    for match in _PHONE.finditer(text, line_start, _line_end(text, end)):
        if match.start() <= start and end <= match.end():
            if not _CONTACT_WORD.search(
                text, max(0, match.start() - _CONTACT_WINDOW), match.start()
            ):
                return (
                    "a telephone number follows a contact word (call, phone, TTY, ...)"
                )
            return match.span()
    return "a contact number is part of a telephone number"


_ROLE_STRUCTURE: Final[
    Mapping[str, Callable[[str, int, int], tuple[int, int] | str]]
] = {
    ROLE_SECTION_HEADING: _section_heading,
    ROLE_LIST_MARKER: _list_marker,
    ROLE_LEGAL_CITATION: _legal_citation,
    ROLE_REGISTER_CITATION: _register_citation,
    ROLE_FORM_IDENTIFIER: _form_identifier,
    ROLE_PAGE_NUMBER: _page_number,
    ROLE_CONTACT_NUMBER: _contact_number,
}


# ---------------------------------------------------------------------------
# The same value elsewhere.
# ---------------------------------------------------------------------------


def _occurrence_is_bound(text: str, occurrence: Any) -> bool:
    """Whether a tokenizer occurrence reads as a quantity (fails closed)."""

    raw = text[occurrence.start : occurrence.end]
    digits = [index for index, character in enumerate(raw) if character.isdigit()]
    if not digits or any(character in raw for character in "$%¢£€"):
        return True
    return sc._us_locator_is_bound(
        text, occurrence.start + digits[0], occurrence.start + digits[-1] + 1
    )


def _same_value(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=0.0, abs_tol=1e-9)


# ---------------------------------------------------------------------------
# Evaluation.
# ---------------------------------------------------------------------------


def evaluate_locator_number_declarations(
    content: str,
    source_text: str,
    *,
    extract_numeric_occurrences: Callable[[str], Iterable[Any]],
    named_values: Sequence[float] = (),
    demanded_spans: Sequence[tuple[int, int]] | None = None,
) -> LocatorNumberEvaluation:
    """Decide every declaration of ``content`` against ``source_text``.

    ``source_text`` is the stripped unit text that numeric recall reads, and
    every span is a position in it. ``named_values`` are the numeric values
    the candidate names (with multiplicity). ``demanded_spans`` are the
    occurrences numeric recall demands; with None, every confirmed
    declaration counts as would-release.
    """

    raw = locator_number_declarations(content)
    if raw is None:
        return LocatorNumberEvaluation(declared=False)
    if len(raw) > MAX_DECLARATIONS:
        return _all_rejected(
            raw, f"{len(raw)} declarations; at most {MAX_DECLARATIONS} are allowed"
        )
    source = _CollapsedSource.of(source_text)
    occurrences = tuple(extract_numeric_occurrences(source_text))
    share_limit = max(MIN_SHARE_LIMIT, math.ceil(MAX_DECLARED_SHARE * len(occurrences)))
    if len(raw) > share_limit:
        return _all_rejected(
            raw,
            f"{len(raw)} declarations for {len(occurrences)} numbers of the unit; "
            f"at most {share_limit} are allowed",
        )
    located = [_locate(index, item, source) for index, item in enumerate(raw)]
    # Occurrences inside the identifier span of any structurally confirmed
    # declaration (the digits of one telephone number, for example) are not
    # "elsewhere" for the same-value test.
    identifier_spans = [
        entry.identifier for entry in located if isinstance(entry, _Located)
    ]
    named = Counter(round(float(value), 9) for value in named_values)
    claimed: set[tuple[int, int]] = set()
    demanded = sorted(demanded_spans) if demanded_spans is not None else None
    decisions: list[LocatorNumberDecision] = []
    for entry in located:
        if isinstance(entry, LocatorNumberDecision):
            decisions.append(entry)
            continue
        decision = entry.decision(STATUS_RELEASE)
        number = float(entry.value)
        bound_elsewhere = sum(
            1
            for occurrence in occurrences
            if _same_value(float(occurrence.value), number)
            and not any(
                occurrence.start < end and start < occurrence.end
                for start, end in identifier_spans
            )
            and (
                demanded is None
                or _overlaps_any((occurrence.start, occurrence.end), demanded)
            )
            and _occurrence_is_bound(source.text, occurrence)
        )
        if bound_elsewhere > named[round(number, 9)]:
            decision = entry.decision(
                STATUS_REJECTED,
                "the same value is a quantity elsewhere in the unit and is not encoded",
            )
        elif entry.span in claimed:
            decision = entry.decision(
                STATUS_REJECTED, "another declaration claims the same occurrence"
            )
        else:
            claimed.add(entry.span)
            if demanded is not None and not _overlaps_any(entry.span, demanded):
                decision = entry.decision(
                    STATUS_NOT_DEMANDED,
                    "numeric recall does not demand this occurrence",
                )
        decisions.append(decision)
    return LocatorNumberEvaluation(declared=True, decisions=tuple(decisions))


def _all_rejected(raw: Sequence[Any], reason: str) -> LocatorNumberEvaluation:
    decisions = []
    for index, item in enumerate(raw[:MAX_DECLARATIONS]):
        value, role = _item_label(item)
        decisions.append(
            LocatorNumberDecision(index, value, role, STATUS_REJECTED, "too-many")
        )
    return LocatorNumberEvaluation(
        declared=True, decisions=tuple(decisions), unit_reason=reason
    )


def _overlaps_any(span: tuple[int, int], spans: Sequence[tuple[int, int]]) -> bool:
    position = bisect.bisect_left(spans, (span[1], -1))
    return any(start < span[1] and span[0] < end for start, end in spans[:position])


def _item_label(item: Any) -> tuple[str, str]:
    if not isinstance(item, Mapping):
        return "", ""
    value = item.get("value")
    role = item.get("role")
    return (
        str(value)[:16] if isinstance(value, (str, int, float)) else "",
        str(role)[:40] if isinstance(role, str) else "",
    )


@dataclass(frozen=True)
class _Located:
    """A declaration whose place, role structure and guard hold."""

    index: int
    value: str
    role: str
    span: tuple[int, int]
    identifier: tuple[int, int]

    def decision(self, status: str, reason: str = "") -> LocatorNumberDecision:
        return LocatorNumberDecision(
            self.index, self.value, self.role, status, reason, self.span
        )


def _locate(
    index: int, item: Any, source: _CollapsedSource
) -> _Located | LocatorNumberDecision:
    """Steps 1 to 4 of the module docstring for one declaration."""

    value, role = _item_label(item)

    def reject(
        reason: str, span: tuple[int, int] | None = None
    ) -> LocatorNumberDecision:
        return LocatorNumberDecision(index, value, role, STATUS_REJECTED, reason, span)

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
    match_start, match_end = matches[0]
    spans = _value_spans(source.text, match_start, match_end, written)
    if len(spans) != 1:
        return reject(
            "the value is not in the excerpt as a whole number"
            if not spans
            else "the value occurs more than once in the excerpt"
        )
    start, end = spans[0]
    structure = _ROLE_STRUCTURE[role](source.text, start, end)
    if isinstance(structure, str):
        return reject(structure, (start, end))
    if sc._us_locator_is_bound(source.text, *structure):
        return reject("the number is bound as a quantity", (start, end))
    return _Located(index, value, role, (start, end), structure)


def locator_number_issues(
    evaluation: LocatorNumberEvaluation, *, corpus_citation_path: str
) -> list[ValidationIssue]:
    """One blocking finding per rejected declaration (enforce mode only)."""

    issues = []
    for decision in evaluation.rejected:
        issues.append(
            ValidationIssue(
                "[complete-source-unit:numeric-recall] Declared locator number "
                f"{decision.value or '?'} (`module.{DECLARATION_KEY}[{decision.index}]`, "
                f"role {decision.role or '?'}) is not confirmed: "
                f"{decision.reason or evaluation.unit_reason}. Remove the "
                "declaration or correct it; encode a policy value as a named scalar.",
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
                found=decision.reason or evaluation.unit_reason,
            )
        )
    return issues


#: Instruction to the generalist reviewer (enforce mode only).
REVIEW_INSTRUCTION: Final = (
    "## Declared locator numbers\n"
    "The candidate declares the source numbers below as locators (headings, "
    "list markers, citations, register lines, form, page or telephone "
    "numbers), not policy values. Numeric recall does not demand a confirmed "
    "declaration. Challenge each one: is this number, at this place, an "
    "amount, rate, percent, count, age, period, date, threshold or limit, or "
    "does any sentence of the source give it such a role (for example 'the "
    "limit is the number shown above')? If so, report a blocking issue that "
    "names the value and the excerpt."
)


def locator_number_review_context_from_report(content: str, report: Any) -> str:
    """Reviewer text from a CI ``locator_number_report``; empty unless enforce.

    The report holds the validator's decisions; the excerpts come from the
    reviewed module itself. Empty when the report was made in another mode,
    or when no declaration is confirmed.
    """

    if (
        locator_number_mode() != MODE_ENFORCE
        or not isinstance(report, Mapping)
        or report.get("mode") != MODE_ENFORCE
    ):
        return ""
    decisions = report.get("decisions")
    if not isinstance(decisions, list):
        return ""
    raw = locator_number_declarations(content) or []
    lines = []
    for decision in decisions:
        if not isinstance(decision, Mapping):
            continue
        index = decision.get("index")
        if (
            decision.get("status") not in (STATUS_RELEASE, STATUS_NOT_DEMANDED)
            or type(index) is not int
            or not 0 <= index < len(raw)
            or not isinstance(raw[index], Mapping)
        ):
            continue
        item = raw[index]
        excerpt = _WHITE.sub(" ", str(item.get("excerpt", ""))).strip()
        lines.append(
            f"- value {str(item.get('value'))!r}, role {item.get('role')}, "
            f"excerpt: {excerpt!r}"
        )
    if not lines:
        return ""
    return "\n".join([REVIEW_INSTRUCTION, *lines])
